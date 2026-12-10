"""`pm.py secret set|ls|rm|rotate|run|export|check|scrub|doctor`: reference-based secrets CLI. Layer 4.

Strict invariants:
- No command output (except human-TTY-confirmed `secret export`) ever prints a secret plaintext value.
- Agent callers may use `secret set/rotate --stdin` (D4), may run `secret run` (always redacted), and are
  unconditionally refused for interactive TTY prompts, `--no-redact`, and `secret export`.
"""
from __future__ import annotations

import argparse
import getpass
import json
import os
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

from .. import osutil
from ..context import Context
from ..errors import NotFound, PmError, Refused
from ..messaging.principal import Principal, resolve_local_principal
from ..osutil import shell_quote
from ..project.approvals import SECRET_USE_TOOL, Approvals
from ..project.project import ProjectRegistry
from ..project.services import process_started
from ..secrets.handles import (
    SecretHandle,
    parse_env_spec,
    parse_handle,
    parse_secrets_toml,
    validate_machine_name,
)
from ..secrets.perms import audit_permissions
from ..secrets.redact import Redactor
from ..secrets.runner import run_with_secrets
from ..secrets.scan import _iter_regular_files, sanitize_path, scan_file, scan_text, scrub_dry_run
from ..secrets.store import SecretStore, sanitize_metadata_entry
from ._spec import add_subcommands
from ..store import file_lock, valid_slug
from . import approvals as approvals_cmd
from .emit import exit_with
from .timers import Actor, _wake_deliverer

DEFAULT_REMOTE_PM = "python3 ~/.claude/skills/pm/scripts/pm.py"


def _resolve_project_slug(ctx: Context, raw_project: str | None) -> str:
    text = str(raw_project or "").strip()
    if text:
        reg = ProjectRegistry(ctx)
        resolved = reg.resolve_project_slug(text)
        if resolved:
            return resolved
        if valid_slug(text):
            return text
        raise Refused(f"invalid project slug {text!r}")
    caller = getattr(ctx, "caller", None)
    if caller is not None and getattr(ctx, "pane", ""):
        try:
            rec = caller.own_pm_record()
            if rec and not rec.get("archived"):
                slug = str(rec.get("slug") or "")
                if valid_slug(slug):
                    return slug
            task = caller.own_task
            if isinstance(task, Mapping) and task.get("id"):
                slug = ctx.store._task_slug(task, ctx.store._reg_index())
                if valid_slug(slug):
                    return slug
        except Exception:  # noqa: BLE001
            pass
    return ""


def _caller_identity(ctx: Context, project: str = "") -> tuple[Principal, bool, dict[str, Any]]:
    """Unified caller identity `(principal, is_agent, requester_dict)`.

    Any process inside an agent terminal or carrying agent session env vars is classified as an agent
    (`is_agent=True`) and NEVER downgraded to `role="user"` even when not bound to a task or PM.
    """
    principal = resolve_local_principal(ctx, project=project)
    env = getattr(ctx, "env", None) or {}
    has_agent_env = any(str(env.get(k) or "") for k in approvals_cmd.AGENT_ENV)
    pane = str(getattr(ctx, "pane", "") or "")
    hc_term = str(getattr(ctx, "hc_terminal", "") or "")
    is_agent = principal.role != "user" or bool(pane) or bool(hc_term) or has_agent_env
    if is_agent and principal.role == "user":
        ident = pane or (f"hc:{hc_term}" if hc_term else "unbound")
        requester = {
            "role": "agent",
            "actor_id": f"agent:{ident}",
            "project": project or principal.project,
            "task_id": "",
        }
    else:
        req = principal.to_dict()
        requester = {
            "role": str(req.get("role") or "user"),
            "actor_id": str(req.get("actor_id") or "user:cli"),
            "project": str(req.get("project") or project or ""),
            "task_id": str(req.get("task_id") or ""),
        }
    return principal, is_agent, requester


def _caller_principal_and_agent_flag(ctx: Context, project: str = "") -> tuple[Principal, bool]:
    principal, is_agent, _req = _caller_identity(ctx, project=project)
    return principal, is_agent


def _read_service_record(ctx: Context, *, project: str, service: str) -> dict[str, Any] | None:
    """Read the authoritative service ledger entry from `projects/<slug>/services.json` under `services.lock`.

    Acquiring `services.lock` synchronizes with `Services.start`, which spawns the service and writes
    `services.json` before releasing the lock. Never reads untrusted environment variables.
    """
    if not project or not valid_slug(project) or not service:
        return None
    proj_root = ctx.home.project(project).root
    svc_path = proj_root / "services.json"
    lock_path = proj_root / "services.lock"
    if not svc_path.is_file() and not lock_path.exists():
        return None
    try:
        with file_lock(lock_path):
            if not svc_path.is_file():
                return None
            data = json.loads(svc_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    items = data.get("services") if isinstance(data, Mapping) else None
    if not isinstance(items, list):
        return None
    for item in items:
        if isinstance(item, Mapping) and item.get("name") == service:
            return dict(item)
    return None


def _verify_managed_service(
    ctx: Context,
    *,
    project: str,
    service: str,
) -> tuple[dict[str, Any], set[str]] | None:
    """Verify from the trusted `services.json` ledger record that this process is the registered `service`.

    Returns `(started_by, authorized_handles)` ONLY when:
    - For `host == "hc"`: `ctx.hc_terminal == rec["terminal"]`, current hc core ID matches `rec["core"]`,
      terminal is `live` with matching `pid == rec["pid"]`, AND labels match `pm.service == service`
      (and `pm.project == project` if set).
    - For `host == "detached"`: process is NOT inside an interactive agent terminal (`not ctx.pane` and
      `not ctx.hc_terminal`; inherited `AI_AGENT=1` is tolerated once the ledger record verifies),
      `os.getpid() == rec["pid"]` (or on POSIX, `os.getpgrp() == rec["pid"]`), AND
      `process_started(rec["pid"]) == rec["since"]` (rejecting stale/reused PIDs).
    Never trusts environment variables such as `PM_SERVICE_STARTER`.
    """
    rec = _read_service_record(ctx, project=project, service=service)
    if rec is None:
        return None
    host = str(rec.get("host") or "")
    rec_pid = rec.get("pid")
    if type(rec_pid) is not int or rec_pid <= 1:
        return None
    if host == "hc":
        term = str(getattr(ctx, "hc_terminal", "") or "")
        if not term or term != str(rec.get("terminal") or ""):
            return None
        rec_core = str(rec.get("core") or "").strip()
        status = ctx.hc.server_status() or {}
        core_obj = status.get("core") if isinstance(status.get("core"), Mapping) else {}
        cur_core = str(core_obj.get("id") or "").strip()
        if not rec_core or not cur_core or cur_core != rec_core:
            return None
        info = ctx.hc.get_raw(term) or {}
        if info.get("state") != "live" or info.get("pid") != rec_pid:
            return None
        labels = info.get("labels") if isinstance(info.get("labels"), Mapping) else {}
        if labels.get("pm.service") != service:
            return None
        lbl_proj = str(labels.get("pm.project") or "").strip()
        if project and lbl_proj and lbl_proj != project:
            return None
    elif host == "detached":
        # Detached services never run in an interactive agent terminal, though they may legitimately
        # inherit non-session env vars such as `AI_AGENT=1` from an authorized agent starter.
        if getattr(ctx, "pane", "") or getattr(ctx, "hc_terminal", ""):
            return None
        cur_pid = os.getpid()
        same_proc = cur_pid == rec_pid
        if not same_proc and not osutil.WINDOWS:
            try:
                same_proc = os.getpgrp() == rec_pid
            except OSError:
                same_proc = False
        if not same_proc:
            return None
        rec_since = str(rec.get("since") or "").strip()
        actual_since = process_started(rec_pid)
        if not rec_since or not actual_since or actual_since != rec_since:
            return None
    else:
        return None

    sb = rec.get("started_by")
    if not isinstance(sb, Mapping) or not sb.get("role"):
        return None
    started_by = {
        "role": str(sb.get("role") or "user"),
        "actor_id": str(sb.get("actor_id") or ""),
        "project": str(sb.get("project") or project),
        "task_id": str(sb.get("task_id") or ""),
    }
    authorized_handles: set[str] = set()
    for field in ("env_refs", "file_refs"):
        mapping = rec.get(field)
        if isinstance(mapping, Mapping):
            for ref_val in mapping.values():
                if isinstance(ref_val, str) and ref_val.strip():
                    authorized_handles.add(ref_val.strip())
    return started_by, authorized_handles


def _has_interactive_tty() -> bool:
    try:
        reader, writer = approvals_cmd._open_tty()
    except OSError:
        return False
    for fh in (reader, writer):
        try:
            fh.close()
        except OSError:
            pass
    return True


def _read_hidden_tty(prompt: str) -> str:
    """Read a secret value from an interactive TTY with echo disabled."""
    if not _has_interactive_tty():
        raise Refused("interactive TTY required (or pass --stdin)")
    try:
        return getpass.getpass(prompt)
    except (EOFError, OSError, getpass.GetPassWarning) as err:
        raise Refused(f"could not read secret from interactive TTY: {err}") from err


def _read_secret_value(ctx: Context, *, use_stdin: bool, prompt: str, is_agent: bool) -> str:
    if use_stdin:
        raw = sys.stdin.read()
        value = raw.rstrip("\r\n")
        if not value:
            raise Refused("secret value from --stdin cannot be empty")
        return value
    if is_agent:
        raise Refused(
            "agent callers must pass --stdin to `pm.py secret set/rotate` "
            "(interactive TTY hidden input is for human users only)"
        )
    ancestors = approvals_cmd.agent_ancestors()
    if ancestors:
        raise Refused(
            "agent callers must pass --stdin to `pm.py secret set/rotate` "
            f"(started by agent: {', '.join(ancestors)})"
        )
    raw = _read_hidden_tty(prompt)
    value = raw.rstrip("\r\n")
    if not value:
        raise Refused("secret value cannot be empty")
    return value


def _approval_requester_for(principal: Principal, ctx: Context) -> tuple[str, str]:
    """Return `(approval_requester, slug)` (`pm` or `task:<id>`) for filing a `secret.use` approval, or `('', '')`."""
    if principal.role == "pm":
        return "pm", principal.project
    if principal.role in ("worker", "reviewer") and principal.task_id:
        return f"task:{principal.task_id}", principal.project
    if principal.role == "helper" and principal.task_id:
        return f"task:{principal.task_id}", principal.project
    caller = getattr(ctx, "caller", None)
    if caller is not None and getattr(ctx, "pane", ""):
        try:
            rec = caller.own_pm_record()
            if rec and not rec.get("archived"):
                return "pm", str(rec.get("slug") or "")
            task = caller.own_task
            if isinstance(task, Mapping) and task.get("id"):
                slug = ctx.store._task_slug(task, ctx.store._reg_index())
                return f"task:{task['id']}", slug
        except Exception:  # noqa: BLE001
            pass
    return "", ""


def ensure_secret_use_allowed(
    ctx: Context,
    store: SecretStore,
    resolved_items: Sequence[tuple[SecretHandle, dict[str, Any]]],
    *,
    principal: Principal,
    is_agent: bool,
    requester_dict: Mapping[str, Any] | None = None,
    project: str = "",
    service: str = "",
) -> None:
    """Enforce `allow` rules for agent callers; when uncovered, file a `secret.use` approval and refuse.

    Unbound agents (`is_agent=True` without a PM/task binding) are NEVER treated as `user` and are
    strictly refused unless covered by `allow.tasks` (or `allow.services` for a service).
    """
    if not is_agent:
        return
    eff_role = str((requester_dict or {}).get("role") or ("agent" if principal.role == "user" else principal.role))
    eff_actor = str((requester_dict or {}).get("actor_id") or principal.actor_id)
    requester, req_slug = _approval_requester_for(principal, ctx)
    who = f"service {service}" if service else (requester or eff_actor)
    for handle, entry in resolved_items:
        if store.is_allowed(entry, role=eff_role, is_agent=True, service=service):
            continue
        eff_slug = project or req_slug or (handle.scope_target if handle.scope_kind == "project" else "")
        if requester and eff_slug and valid_slug(eff_slug) and ctx.store.has_project(eff_slug):
            box = Approvals(ctx, eff_slug)
            args_obj: dict[str, Any] = {"handle": handle.canonical}
            if service:
                args_obj["service"] = service
            else:
                args_obj["tasks"] = True
            reason = (
                f"allow service {service!r} to use {handle.canonical}"
                if service
                else f"allow {requester} to use {handle.canonical} via secret run"
            )
            created_by = f"hc:{ctx.hc_terminal}" if getattr(ctx, "hc_terminal", "") else (ctx.pane or eff_actor)
            ap = box.request(
                requester=requester,
                tool=SECRET_USE_TOOL,
                args=args_obj,
                risk="high",
                reason=reason,
                created_by=created_by,
            )
            _wake_deliverer(ctx, eff_slug)
            raise Refused(
                f"secret {handle.canonical} is not allowed for {who}: approval {ap['id']} ({ap['state']}) "
                f"requested for `secret.use`. End your turn and wait for user approval."
            )
        grant_hint = f"--allow-service {service}" if service else "--allow-task"
        raise Refused(
            f"secret {handle.canonical} is not allowed for {who} (unbound agent requires `secret.use` approval "
            f"or explicit grant): grant with `pm.py secret set {handle.canonical} {grant_hint}`"
        )


def _format_meta_line(row: Mapping[str, Any]) -> str:
    used = ",".join(row.get("used_by") or ()) or "-"
    allow = row.get("allow") if isinstance(row.get("allow"), Mapping) else {}
    allow_parts: list[str] = []
    if allow.get("tasks"):
        allow_parts.append("tasks")
    if allow.get("services"):
        allow_parts.append("services=" + ",".join(allow["services"]))
    if allow.get("machines"):
        allow_parts.append("machines=" + ",".join(allow["machines"]))
    allow_str = ";".join(allow_parts) or "-"
    return "\t".join((
        str(row.get("handle") or ""),
        str(row.get("scope") or ""),
        str(row.get("backend") or ""),
        str(row.get("fp8") or ""),
        str(row.get("rotated") or ""),
        used,
        allow_str,
    ))


def _cmd_secret_set(a: Any, ctx: Context) -> None:
    proj = _resolve_project_slug(ctx, getattr(a, "project", None))
    principal, is_agent, requester = _caller_identity(ctx, project=proj)
    handle = parse_handle(a.ref, default_project=proj)
    value = _read_secret_value(
        ctx,
        use_stdin=bool(getattr(a, "stdin", False)),
        prompt=f"Secret value for {handle.canonical}: ",
        is_agent=is_agent,
    )
    store = SecretStore(ctx)
    allow_task = True if getattr(a, "allow_task", False) else None
    meta = store.set(
        handle,
        value,
        backend_name=str(getattr(a, "backend", None) or "keychain"),
        allow_task=allow_task,
        allow_services=list(getattr(a, "allow_service", None) or ()),
        allow_machines=list(getattr(a, "allow_machine", None) or ()),
        requester=requester,
        task_id=principal.task_id,
    )
    if getattr(a, "json", False):
        ctx.out.line(json.dumps(meta, ensure_ascii=False))
    else:
        ctx.out.line(f"set {meta['handle']} (backend={meta['backend']}, fp8={meta['fp8']})")
        if meta.get("orphan_chunks"):
            ctx.out.err_line(
                f"warning: {len(meta['orphan_chunks'])} orphan chunk(s) pending cleanup for {meta['handle']}; "
                "run `pm.py secret doctor --fix` or retry rotate/rm"
            )


def _remote_secret_ls(ctx: Context, machine: str, project: str) -> list[dict[str, Any]]:
    machine_name = validate_machine_name(machine)
    machines_cfg = ctx.config.get("machines") if ctx.config is not None else None
    row_cfg = (machines_cfg or {}).get(machine_name) if isinstance(machines_cfg, Mapping) else None
    remote_pm = str((row_cfg or {}).get("pm") or DEFAULT_REMOTE_PM).strip() if isinstance(row_cfg, Mapping) else DEFAULT_REMOTE_PM
    cmd_str = f"{remote_pm} secret ls --json"
    if project:
        cmd_str += f" --project {shell_quote(project)}"
    res = ctx.hc.exec(["sh", "-c", cmd_str], on=machine_name, timeout=30)
    if not isinstance(res, Mapping):
        raise Refused(f"failed to query remote secrets on {machine_name}: no response from hc exec")
    if res.get("error"):
        err = res["error"]
        detail = err.get("message") or err.get("kind") if isinstance(err, Mapping) else str(err)
        raise Refused(f"failed to query remote secrets on {machine_name}: {detail}")
    if int(res.get("code", 1)) != 0:
        stderr = str(res.get("stderr") or "").strip()
        raise Refused(f"remote secret ls on {machine_name} failed (exit {res.get('code')}): {stderr or 'unknown error'}")
    try:
        parsed = json.loads(str(res.get("stdout") or "{}"))
    except ValueError as err:
        raise Refused(f"remote secret ls on {machine_name} returned invalid JSON") from err
    raw_items = parsed.get("secrets") if isinstance(parsed, Mapping) else None
    if not isinstance(raw_items, list):
        raise Refused(f"remote secret ls on {machine_name} returned unexpected payload")
    return [sanitize_metadata_entry(item) for item in raw_items if isinstance(item, Mapping)]


def _cmd_secret_ls(a: Any, ctx: Context) -> None:
    proj = _resolve_project_slug(ctx, getattr(a, "project", None)) if getattr(a, "project", None) else ""
    machine = str(getattr(a, "on", None) or "").strip()
    if machine:
        rows = _remote_secret_ls(ctx, machine, proj)
        if getattr(a, "json", False):
            ctx.out.line(json.dumps({"machine": machine, "secrets": rows}, ensure_ascii=False))
        elif rows:
            for row in rows:
                ctx.out.line(_format_meta_line(row))
        else:
            ctx.out.line(f"no secrets registered on {machine}")
        return

    store = SecretStore(ctx)
    rows = store.list(project=proj)
    if getattr(a, "json", False):
        ctx.out.line(json.dumps({"secrets": rows}, ensure_ascii=False))
    elif rows:
        for row in rows:
            ctx.out.line(_format_meta_line(row))
    else:
        suffix = f" for project {proj}" if proj else ""
        ctx.out.line(f"no secrets registered{suffix}")


def _cmd_secret_rm(a: Any, ctx: Context) -> None:
    proj = _resolve_project_slug(ctx, getattr(a, "project", None))
    principal, _is_agent, requester = _caller_identity(ctx, project=proj)
    store = SecretStore(ctx)
    removed = store.rm(a.ref, default_project=proj, requester=requester, task_id=principal.task_id)
    if getattr(a, "json", False):
        ctx.out.line(json.dumps(removed, ensure_ascii=False))
    else:
        ctx.out.line(f"removed {removed['handle']} (fp8={removed['fp8']})")


def _cmd_secret_rotate(a: Any, ctx: Context) -> None:
    proj = _resolve_project_slug(ctx, getattr(a, "project", None))
    principal, is_agent, requester = _caller_identity(ctx, project=proj)
    store = SecretStore(ctx)
    handle, _existing = store.resolve(a.ref, default_project=proj)
    value = _read_secret_value(
        ctx,
        use_stdin=bool(getattr(a, "stdin", False)),
        prompt=f"New secret value for {handle.canonical}: ",
        is_agent=is_agent,
    )
    updated = store.rotate(handle, value, requester=requester, task_id=principal.task_id)
    if getattr(a, "json", False):
        ctx.out.line(json.dumps(updated, ensure_ascii=False))
    else:
        ctx.out.line(f"rotated {updated['handle']} (fp8={updated['fp8']})")
        if updated.get("orphan_chunks"):
            ctx.out.err_line(
                f"warning: {len(updated['orphan_chunks'])} orphan chunk(s) pending cleanup for {updated['handle']}; "
                "run `pm.py secret doctor --fix` or retry rotate/rm"
            )


def _cmd_secret_run(a: Any, ctx: Context) -> None:
    cmd = list(getattr(a, "argv", None) or ())
    if cmd[:1] == ["--"]:
        cmd = cmd[1:]
    if not cmd or not str(cmd[0]).strip():
        raise Refused("give a command after --: pm.py secret run [options] -- <cmd...>")

    proj = _resolve_project_slug(ctx, getattr(a, "project", None))
    principal, is_agent, requester = _caller_identity(ctx, project=proj)
    no_redact = bool(getattr(a, "no_redact", False))
    service_name = str(getattr(a, "service", None) or "").strip()

    if no_redact and service_name:
        raise Refused("--no-redact is not permitted when running a managed service")

    verified_service: tuple[dict[str, Any], set[str]] | None = None
    if service_name:
        verified_service = _verify_managed_service(ctx, project=proj, service=service_name)
        if verified_service is None:
            raise Refused(
                f"unverified --service {service_name!r}: caller does not match any active service record "
                "in `services.json` (terminal/pid and labels must match the trusted ledger record)"
            )
        service_starter, _auth_handles = verified_service
        requester = service_starter
        is_agent = service_starter.get("role") != "user"

    if no_redact:
        if is_agent or approvals_cmd.agent_ancestors() or not _has_interactive_tty():
            raise Refused(
                "--no-redact is only permitted for a human user in an interactive TTY "
                "(agent callers and non-TTY invocations always redact output)"
            )

    store = SecretStore(ctx)
    env_bindings: dict[str, tuple[SecretHandle, dict[str, Any]]] = {}
    file_bindings: dict[str, tuple[SecretHandle, dict[str, Any]]] = {}

    from_path = getattr(a, "from_file", None)
    env_specs = list(getattr(a, "env", None) or ())

    if not from_path and not env_specs and proj:
        default_toml = ctx.home.project(proj).secrets_toml
        if default_toml.is_file():
            from_path = str(default_toml)

    if from_path:
        toml_env, toml_files = parse_secrets_toml(from_path, default_project=proj)
        for env_key, handle in toml_env.items():
            resolved_h, meta = store.resolve(handle, default_project=proj)
            env_bindings[env_key] = (resolved_h, meta)
        for env_key, handle in toml_files.items():
            resolved_h, meta = store.resolve(handle, default_project=proj)
            file_bindings[env_key] = (resolved_h, meta)

    for raw_spec in env_specs:
        env_key, candidates = parse_env_spec(raw_spec, default_project=proj, require_scheme=False)
        resolved_pair: tuple[SecretHandle, dict[str, Any]] | None = None
        last_err: NotFound | None = None
        for cand in candidates:
            try:
                resolved_pair = store.resolve(cand, default_project=proj)
                break
            except NotFound as err:
                last_err = err
        if resolved_pair is None:
            if last_err is not None:
                raise last_err
            raise NotFound(f"secret not registered for --env {env_key}")
        env_bindings[env_key] = resolved_pair

    if not env_bindings and not file_bindings:
        raise Refused(
            "no secrets selected; pass --env NAME=secret://..., --from secrets.toml, "
            "or declare projects/<slug>/secrets.toml"
        )

    unique_resolved: list[tuple[SecretHandle, dict[str, Any]]] = []
    seen_keys: set[str] = set()
    for handle, meta in (*env_bindings.values(), *file_bindings.values()):
        if handle.key not in seen_keys:
            seen_keys.add(handle.key)
            unique_resolved.append((handle, meta))

    if verified_service is not None:
        _service_starter, authorized_handles = verified_service
        for handle, _meta in unique_resolved:
            if handle.canonical not in authorized_handles:
                raise Refused(
                    f"secret {handle.canonical} is not in service {service_name}'s authorized ledger record "
                    "(env_refs/file_refs)"
                )

    ensure_secret_use_allowed(
        ctx,
        store,
        unique_resolved,
        principal=principal,
        is_agent=is_agent,
        requester_dict=requester,
        project=proj,
        service=service_name,
    )

    val_cache: dict[str, str] = {}
    redact_pairs: list[tuple[str, str]] = []
    seen_handles: set[str] = set()
    for handle, _meta in unique_resolved:
        _h, _m, val = store.get_value(handle)
        val_cache[handle.key] = val
        redact_pairs.append((handle.canonical, val))
        seen_handles.add(handle.canonical)

    if not no_redact:
        # Merge all registered secrets (project -> global -> other) so non-injected registered
        # secrets can never leak unredacted into stdout/stderr/service logs (fail-closed on backend error).
        for reg_handle, reg_val in store.load_exact_pairs(project=proj, strict=True):
            if reg_handle not in seen_handles:
                seen_handles.add(reg_handle)
                redact_pairs.append((reg_handle, reg_val))

    env_map = {k: val_cache[h.key] for k, (h, _m) in env_bindings.items()}
    file_map = {k: val_cache[h.key] for k, (h, _m) in file_bindings.items()}

    eff_task_id = str(requester.get("task_id") or principal.task_id or "")
    if service_name:
        used_by = f"service:{proj}/{service_name}" if proj else f"service:{service_name}"
    elif eff_task_id:
        used_by = f"task:{eff_task_id}"
    else:
        used_by = ""

    for handle, _meta in unique_resolved:
        store.record_use(
            handle,
            used_by=used_by,
            requester=requester,
            task_id=eff_task_id,
            argv0=str(cmd[0]),
            action="run",
        )

    rc = run_with_secrets(
        ctx,
        cmd,
        env_map=env_map,
        file_map=file_map,
        redact_pairs=redact_pairs,
        redact=not no_redact,
    )
    if rc != 0:
        sys.exit(rc)


def _cmd_secret_export(a: Any, ctx: Context) -> None:
    proj = _resolve_project_slug(ctx, getattr(a, "project", None))
    principal, is_agent = _caller_principal_and_agent_flag(ctx, project=proj)
    if is_agent:
        raise Refused("agent callers are never allowed to run `pm.py secret export`")
    approvals_cmd.require_user(ctx, Actor("user"))
    store = SecretStore(ctx)
    handle, meta = store.resolve(a.ref, default_project=proj)
    tr = ctx.config.tr
    prompt_body = (
        tr(f"EXPORT plaintext secret {handle.canonical}", f"导出明文密钥 {handle.canonical}")
        + f"\n  {tr('scope', '作用域')}: {meta['scope']}"
        + f"\n  {tr('backend', '后端')}: {meta['backend']}"
        + f"\n  {tr('fingerprint', '指纹')}: {meta['fp8']}\n"
    )
    approvals_cmd.confirm_tty_code(ctx, prompt_body, "export")
    _h, _m, value = store.get_value(handle)
    store.append_audit(action="export", handle=handle, fp8=meta["fp8"], requester=principal)
    ctx.out.line(value)


def _exact_redactor_for_check(ctx: Context) -> Redactor | None:
    store = SecretStore(ctx)
    if not store.index_path.exists() and not store.index_path.is_symlink():
        return None
    pairs = store.load_exact_pairs(strict=True)
    return Redactor(pairs) if pairs else None


def _merge_findings(pattern_hits: list[dict[str, Any]], exact_hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not exact_hits:
        return pattern_hits
    seen = {(int(h["line"]), int(h["col"])) for h in pattern_hits}
    merged = list(pattern_hits)
    for item in exact_hits:
        pos = (int(item["line"]), int(item["col"]))
        if pos not in seen:
            seen.add(pos)
            merged.append(item)
    merged.sort(key=lambda h: (int(h["line"]), int(h["col"])))
    return merged


def _scan_file_with_exact(path: Path, redactor: Redactor | None) -> list[dict[str, Any]]:
    findings = scan_file(path, scope="global")
    if redactor is None or not redactor.active:
        return findings
    if path.is_symlink() or not path.is_file():
        return findings
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return findings
    return _merge_findings(findings, redactor.scan_text(text))


def _cmd_secret_check(a: Any, ctx: Context) -> None:
    paths = list(getattr(a, "paths", ()) or ())
    use_stdin = bool(getattr(a, "stdin", False))
    as_json = bool(getattr(a, "json", False))
    if use_stdin and paths:
        raise Refused("pass either paths or --stdin, not both")
    if not use_stdin and not paths:
        raise Refused("give one or more paths or pass --stdin")

    redactor = _exact_redactor_for_check(ctx)

    if use_stdin:
        text = sys.stdin.read()
        findings = scan_text(text, scope="global")
        if redactor is not None and redactor.active:
            findings = _merge_findings(findings, redactor.scan_text(text))
        if as_json:
            ctx.out.line(json.dumps({"ok": not findings, "count": len(findings), "findings": findings}, ensure_ascii=False))
        elif findings:
            for item in findings:
                ctx.out.line(f"stdin:{item['line']}:{item['col']} {item['kind']} -> {item['suggested_ref']}")
        else:
            ctx.out.line("ok: no secrets detected")
        if findings:
            sys.exit(1)
        return

    file_reports: list[dict[str, Any]] = []
    scanned = 0
    total = 0
    for raw_path in paths:
        target = Path(raw_path)
        if not target.exists():
            raise NotFound(f"no such path: {sanitize_path(raw_path)}")
        if target.is_dir():
            candidates = list(_iter_regular_files(target))
        else:
            candidates = [target]
        for cand in candidates:
            scanned += 1
            findings = _scan_file_with_exact(cand, redactor)
            if findings:
                total += len(findings)
                file_reports.append({"path": sanitize_path(cand), "findings": findings})

    if as_json:
        ctx.out.line(json.dumps({
            "ok": total == 0,
            "count": total,
            "scanned_files": scanned,
            "files": file_reports,
        }, ensure_ascii=False))
    elif total:
        for entry in file_reports:
            for item in entry["findings"]:
                ctx.out.line(f"{entry['path']}:{item['line']}:{item['col']} {item['kind']} -> {item['suggested_ref']}")
    else:
        ctx.out.line(f"ok: no secrets detected ({scanned} file(s) scanned)")
    if total:
        sys.exit(1)


def _cmd_secret_scrub(a: Any, ctx: Context) -> None:
    if not getattr(a, "dry_run", False):
        raise Refused(
            "P0 only supports read-only `--dry-run`; pass `--dry-run` to inspect suspected secrets without modifying files"
        )
    report = scrub_dry_run(ctx, since=getattr(a, "since", None))
    if getattr(a, "json", False):
        ctx.out.line(json.dumps(report, ensure_ascii=False, indent=2))
        return

    ledger = report["ledger"]
    transcripts = report["transcripts"]
    summary = report["summary"]
    since_part = f" (since {report['since']})" if report.get("since") else ""
    ctx.out.line(f"secret scrub --dry-run{since_part} (read-only, no files modified):")
    ctx.out.line(
        f"  ledger (sent/helpers/conversation): {ledger['matched_files']}/{ledger['scanned_files']} file(s) matched, "
        f"{ledger['total_findings']} finding(s)"
    )
    for entry in ledger["files"]:
        kinds = ", ".join(dict.fromkeys(str(f["kind"]) for f in entry["findings"]))
        ctx.out.line(f"    - [{entry['category']}] {entry['path']}: {len(entry['findings'])} finding(s) ({kinds})")
    ctx.out.line(
        f"  transcripts (report-only, never rewritten): {transcripts['matched_files']}/{transcripts['scanned_files']} "
        f"file(s) matched, {transcripts['total_findings']} finding(s)"
    )
    for entry in transcripts["files"]:
        kinds = ", ".join(dict.fromkeys(str(f["kind"]) for f in entry["findings"]))
        ctx.out.line(f"    - [report-only] {entry['path']}: {len(entry['findings'])} finding(s) ({kinds})")
    if summary["total_findings"] == 0:
        ctx.out.line("ok: no suspected secrets found")
    else:
        ctx.out.line(f"total findings: {summary['total_findings']}")
        if summary["recommended_rotations"]:
            ctx.out.line("recommended rotations / handles: " + ", ".join(summary["recommended_rotations"]))


def _cmd_secret_doctor(a: Any, ctx: Context) -> None:
    fix = bool(getattr(a, "fix", False))
    report = audit_permissions(ctx.home, fix=fix)
    orphan_report = SecretStore(ctx).audit_orphan_chunks(fix=fix)
    if orphan_report["pending"] or orphan_report["cleaned"]:
        report = dict(report)
        report["orphan_chunks"] = orphan_report
        report["ok"] = bool(report["ok"]) and bool(orphan_report["ok"])
    if getattr(a, "json", False):
        ctx.out.line(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        for item in report["fixed"]:
            ctx.out.line(f"fixed {item['kind']} {item['path']} ({item['mode']} -> {item['expected']})")
        for item in report["issues"]:
            extra = f" ({item['error']})" if item.get("error") else ""
            ctx.out.line(
                f"loose {item['kind']} {item['path']}: mode {item['mode']} (expected {item['expected']}){extra}"
            )
        for row in orphan_report["cleaned"]:
            ctx.out.line(f"cleaned {len(row['chunks'])} orphan chunk(s) for {row['handle']}")
        for row in orphan_report["pending"]:
            ctx.out.line(f"orphan chunks pending for {row['handle']}: {', '.join(row['chunks'])}")
        if report["ok"]:
            if report["fixed"] or orphan_report["cleaned"]:
                ctx.out.line(
                    f"ok: tightened {len(report['fixed'])} path(s), cleaned {len(orphan_report['cleaned'])} orphan group(s) "
                    f"({report['checked']} checked)"
                )
            else:
                ctx.out.line(f"ok: permissions are tight ({report['checked']} checked)")
        else:
            ctx.out.line(
                f"found {len(report['issues'])} permission issue(s) and {len(orphan_report['pending'])} orphan chunk group(s); "
                "run `pm.py secret doctor --fix` to repair"
            )
    if not report["ok"]:
        sys.exit(1)


def cmd_secret(a: Any, ctx: Context | None = None) -> None:
    """Reference-based secret management, scanning, dry-run scrub, and permission doctor."""
    ctx = Context.from_env() if ctx is None else ctx
    try:
        sub = a.secret_cmd
        if sub == "set":
            _cmd_secret_set(a, ctx)
        elif sub == "ls":
            _cmd_secret_ls(a, ctx)
        elif sub == "rm":
            _cmd_secret_rm(a, ctx)
        elif sub == "rotate":
            _cmd_secret_rotate(a, ctx)
        elif sub == "run":
            _cmd_secret_run(a, ctx)
        elif sub == "export":
            _cmd_secret_export(a, ctx)
        elif sub == "check":
            _cmd_secret_check(a, ctx)
        elif sub == "scrub":
            _cmd_secret_scrub(a, ctx)
        elif sub == "doctor":
            _cmd_secret_doctor(a, ctx)
        else:
            raise Refused(f"unknown secret subcommand: {sub}")
    except PmError as err:
        exit_with(ctx, err)


def register_secret_command(sub: Any) -> None:
    sec = sub.add_parser("secret", help="manage reference-based secrets, run with injected env, scan, and audit permissions")
    _proj = ("--project", "default project slug when <ref> omits scope")
    _j = ("--json", True, "output structured JSON")
    add_subcommands(sec, "secret_cmd", [
        ("set", "store a secret in the backend and register its handle metadata", [
            ("ref", "secret handle or shorthand"), ("--stdin", True, "read value from stdin"), _proj,
            ("--backend", "storage backend", {"default": "keychain"}), ("--allow-task", True, "allow agent tasks"),
            ("--allow-service", "allow named service", {"action": "append", "metavar": "NAME"}),
            ("--allow-machine", "allow named machine", {"action": "append", "metavar": "MACHINE"}), _j,
        ]),
        ("ls", "list registered secret metadata", [("--project", "filter to project:<slug>"), ("--on", "remote machine", {"metavar": "MACHINE"}), _j]),
        ("rm", "delete a secret from its backend and metadata index", [("ref", "secret handle or shorthand"), _proj, _j]),
        ("rotate", "replace a secret's value and update fingerprint/audit log", [("ref", "secret handle"), ("--stdin", True, "read from stdin"), _proj, _j]),
        ("run", "run a command with secrets injected into child env and output redacted", [
            _proj, ("--from", "secrets.toml path", {"dest": "from_file", "metavar": "PATH"}),
            ("--env", "inject NAME=REF", {"action": "append", "metavar": "NAME=REF"}),
            ("--no-redact", True, "disable redaction"), ("--service", "service name", {"metavar": "NAME"}),
            ("argv", "-- <command> [args...]", {"nargs": argparse.REMAINDER}),
        ]),
        ("export", "export a secret's plaintext value (interactive TTY only)", [("ref", "secret handle"), _proj]),
        ("check", "scan files or stdin for suspected plaintext secrets", [("paths", "paths to scan", {"nargs": "*"}), ("--stdin", True, "read from stdin"), _j]),
        ("scrub", "scan ledger and transcript dirs for suspected secrets", [("--dry-run", True, "read-only report"), ("--since", "window"), _j]),
        ("doctor", "audit or tighten permissions on sensitive files", [("--fix", True, "tighten permissions"), _j]),
    ])
