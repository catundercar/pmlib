"""Resident services of a project (dev servers, HTTP servers, file watchers), hosted outside any agent's process tree.

A service started from an agent's shell lives in that agent's subtree: it holds the agent's terminal, it is counted as
the agent's background work, and it goes down with the agent's terminal. `pm.py service start` hosts it instead in a
terminal of its own that hc owns (`hc run --bg --no-parent`), or, outside hc, in a detached session of its own whose
output goes to a log file. Either way it belongs to the project, which keeps a record of it in `services.json`.

A record is acted on only while it is provably still what it started: a detached service by its PID and the time that
process started (a reused PID started later), or by the live members of its own process group once the leader is gone
(a PID is not reused while a group of that ID exists); a hosted one by its labelled terminal on the same hc core.
Layer 3."""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import signal
import subprocess
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from .. import osutil
from ..errors import NotFound, Refused, SecretDetected
from ..home import project_slug
from ..secrets.handles import SecretHandle, parse_env_spec, parse_secrets_toml
from ..secrets.perms import tighten_private_file
from ..secrets.scan import scan_argv
from ..secrets.store import SecretStore
from ..store import file_lock, valid_slug, write_atomic

NAME_RE = re.compile(r"[a-z0-9][a-z0-9_-]{0,23}")
TERM_GRACE = 5.0  # seconds a service's whole group has to leave after SIGTERM before SIGKILL
KILL_GRACE = 3.0


def process_started(pid: int) -> str:
    """When a process started, which together with the PID identifies it; "" where it cannot be read.
    POSIX: `ps -o lstart=`. Windows: the process creation time (UTC) from Win32_Process."""
    if type(pid) is not int or pid <= 0:
        return ""
    if osutil.WINDOWS:
        argv = ["powershell", "-NoProfile", "-Command",
                f"$p = Get-CimInstance Win32_Process -Filter 'ProcessId={pid}'; "
                "if ($p) { $p.CreationDate.ToUniversalTime().ToString('o') }"]
    else:
        argv = ["ps", "-o", "lstart=", "-p", str(pid)]
    try:
        out = subprocess.run(argv, capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return " ".join((out.stdout or "").split()) if out.returncode == 0 else ""


def group_members(pgid: int) -> set[int]:
    """Live (not zombie) processes in process group `pgid` (POSIX; empty elsewhere)."""
    if osutil.WINDOWS or type(pgid) is not int or pgid <= 1:
        return set()
    try:
        out = subprocess.run(["ps", "-A", "-o", "pid=,pgid=,stat="], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return set()
    members = set()
    for line in (out.stdout or "").splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[0].isdigit() and parts[1] == str(pgid) and not parts[2].startswith("Z"):
            members.add(int(parts[0]))
    return members


def hc_terminal_name(slug: str, name: str) -> str:
    """A terminal name unique per project and service within one hc core (1-32 of a-z 0-9 - _)."""
    digest = hashlib.sha256(f"{slug}/{name}".encode()).hexdigest()[:8]
    return f"svc-{digest}-{name[:19]}"


class Services:
    """The service records of one project (`projects/<slug>/services.json`, guarded by `services.lock`)."""

    def __init__(self, ctx: Any, repo: str | Path, *, slug: str | None = None) -> None:
        self.ctx = ctx
        self.repo = str(repo)
        eff_slug = str(slug or "").strip() if (slug and valid_slug(str(slug).strip())) else ""
        if not eff_slug and getattr(ctx, "store", None) is not None and self.repo:
            eff_slug = ctx.store.folder_project_slug(self.repo)
        self.files = ctx.home.project(eff_slug) if (eff_slug and valid_slug(eff_slug)) else ctx.home.project_for(self.repo)
        self.slug = self.files.root.name
        self.path = self.files.root / "services.json"
        self.lock = self.files.root / "services.lock"
        self.logs = self.files.root / "services"

    @staticmethod
    def _read_path(path: Path) -> list[dict[str, Any]]:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        items = data.get("services") if isinstance(data, dict) else None
        return [s for s in items if isinstance(s, dict) and s.get("name")] if isinstance(items, list) else []

    @staticmethod
    def _write_path(path: Path, items: list[dict[str, Any]]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        write_atomic(path, json.dumps({"services": items}, ensure_ascii=False, indent=1).encode("utf-8"))

    def _read_primary(self) -> list[dict[str, Any]]:
        return self._read_path(self.path)

    def _legacy_sources(self) -> list[tuple[str, Path, Path]]:
        """Pre-upgrade `projects/<folder-or-git-root>/services.json` locations when `self.slug` differs."""
        if not self.repo:
            return []
        seen = {self.slug}
        candidates: list[str] = []
        repo_slug = project_slug(self.repo)
        if repo_slug and repo_slug not in seen:
            seen.add(repo_slug)
            candidates.append(repo_slug)
        git = getattr(self.ctx, "git", None)
        if git is not None:
            with contextlib.suppress(Exception):
                git_root = git.project_root(self.repo)
                if git_root:
                    git_slug = project_slug(git_root)
                    if git_slug and git_slug not in seen:
                        seen.add(git_slug)
                        candidates.append(git_slug)
        out: list[tuple[str, Path, Path]] = []
        for cand_slug in candidates:
            root = self.ctx.home.project(cand_slug).root
            path = root / "services.json"
            if path.is_file():
                out.append((cand_slug, path, root / "services.lock"))
        return out

    def _owns_legacy_record(self, rec: dict[str, Any], legacy_slug: str) -> bool:
        """Whether a service record in a pre-upgrade folder belongs to `self.repo` (never another project)."""
        raw_cwd = str(rec.get("cwd") or "").strip()
        if raw_cwd:
            try:
                repo_res = str(Path(self.repo).resolve())
            except OSError:
                repo_res = self.repo
            try:
                cwd_res = str(Path(raw_cwd).resolve())
            except OSError:
                cwd_res = raw_cwd
            return cwd_res == repo_res or cwd_res.startswith(repo_res + "/") or cwd_res.startswith(repo_res + os.sep)
        store = getattr(self.ctx, "store", None)
        return store is None or store.registration(legacy_slug) is None

    def _read_all(self) -> list[tuple[dict[str, Any], str]]:
        rows: list[tuple[dict[str, Any], str]] = [(rec, self.slug) for rec in self._read_primary()]
        seen = {rec["name"] for rec, _ in rows}
        for legacy_slug, legacy_path, _ in self._legacy_sources():
            for rec in self._read_path(legacy_path):
                if rec["name"] not in seen and self._owns_legacy_record(rec, legacy_slug):
                    seen.add(rec["name"])
                    rows.append((rec, legacy_slug))
        return rows

    def _read(self) -> list[dict[str, Any]]:
        return [rec for rec, _ in self._read_all()]

    def _write(self, items: list[dict[str, Any]]) -> None:
        self._write_path(self.path, items)

    def core_id(self) -> str:
        status = self.ctx.hc.server_status() or {}
        core = status.get("core") if isinstance(status.get("core"), dict) else {}
        return str(core.get("id") or "")

    def state(self, rec: dict[str, Any], *, owner_slug: str | None = None) -> str:
        """`running` (the process it started), `leftover` (its group outlived the leader), `gone` (nothing left),
        `stale` (its PID or terminal now belongs to something else), or `unverified` (that cannot be told here)."""
        pid = rec.get("pid")
        if type(pid) is not int or pid <= 1:
            return "gone"
        if rec.get("host") == "hc":
            core = self.core_id()
            if not core or not rec.get("core") or core != rec["core"]:
                return "unverified"  # Another hc core can neither see nor end that terminal.
            info = self.ctx.hc.get_raw(rec.get("terminal") or "") or {}
            if info.get("state") != "live":
                return "gone"
            labels = info.get("labels") or {}
            expected_slug = owner_slug or self.slug
            ours = (info.get("pid") == pid and labels.get("pm.service") == rec["name"]
                    and labels.get("pm.project") == expected_slug)
            return "running" if ours else "stale"
        if osutil.pid_alive(pid):
            since, now = rec.get("since") or "", process_started(pid)
            if not since or not now:
                return "unverified"
            return "running" if since == now else "stale"
        return "leftover" if group_members(pid) else "gone"

    def alive(self, rec: dict[str, Any]) -> bool:
        return self.state(rec) in ("running", "leftover")

    def list(self) -> list[dict[str, Any]]:
        out = []
        for rec, owner_slug in self._read_all():
            state = self.state(rec, owner_slug=owner_slug)
            out.append(dict(rec, state=state, alive=state in ("running", "leftover")))
        return out

    def live_pids(self) -> set[int]:
        pids: set[int] = set()
        for rec, owner_slug in self._read_all():
            state = self.state(rec, owner_slug=owner_slug)
            if state == "running":
                pids.add(rec["pid"])
            if state in ("running", "leftover") and rec.get("host") != "hc":
                pids |= group_members(rec["pid"])
        return pids

    def resolve_secret_bindings(
        self,
        *,
        workdir: Path,
        secrets_file: str | Path | None = None,
        env_specs: Sequence[str] = (),
    ) -> tuple[list[tuple[SecretHandle, dict[str, Any]]], dict[str, str], dict[str, str], dict[str, str], Path | None]:
        """Resolve `--secrets` and `--env` handle bindings against `SecretStore` (metadata only, never values).

        Returns `(unique_resolved, merged_env_refs, explicit_env_refs, file_refs, resolved_secrets_path)`.
        """
        store = SecretStore(self.ctx)
        resolved_map: dict[str, tuple[SecretHandle, dict[str, Any]]] = {}
        merged_env_refs: dict[str, str] = {}
        explicit_env_refs: dict[str, str] = {}
        file_refs: dict[str, str] = {}
        resolved_secrets_path: Path | None = None

        if secrets_file:
            cand = Path(secrets_file).expanduser()
            if not cand.is_absolute() and not cand.is_file():
                alt = workdir / cand
                if alt.is_file():
                    cand = alt
            resolved_secrets_path = cand.resolve()
            toml_env, toml_files = parse_secrets_toml(resolved_secrets_path, default_project=self.slug)
            for env_key, handle in toml_env.items():
                h, meta = store.resolve(handle, default_project=self.slug)
                resolved_map[h.key] = (h, meta)
                merged_env_refs[env_key] = h.canonical
            for env_key, handle in toml_files.items():
                h, meta = store.resolve(handle, default_project=self.slug)
                resolved_map[h.key] = (h, meta)
                file_refs[env_key] = h.canonical

        for raw_spec in env_specs or ():
            env_key, candidates = parse_env_spec(raw_spec, default_project=self.slug, require_scheme=True)
            h, meta = store.resolve(candidates[0], default_project=self.slug)
            resolved_map[h.key] = (h, meta)
            merged_env_refs[env_key] = h.canonical
            explicit_env_refs[env_key] = h.canonical

        return (
            list(resolved_map.values()),
            merged_env_refs,
            explicit_env_refs,
            file_refs,
            resolved_secrets_path,
        )

    def _secret_run_argv(
        self,
        name: str,
        argv: list[str],
        *,
        secrets_path: Path | None,
        explicit_env_refs: dict[str, str],
    ) -> list[str]:
        run_args: list[str] = [
            "--home", str(self.ctx.home.root),
            "secret", "run",
            "--project", self.slug,
            "--service", name,
        ]
        if secrets_path is not None:
            run_args.extend(["--from", str(secrets_path)])
        for env_key, handle_uri in sorted(explicit_env_refs.items()):
            run_args.extend(["--env", f"{env_key}={handle_uri}"])
        run_args.append("--")
        run_args.extend(argv)
        return self.ctx.procs.pm_argv(run_args)

    def _default_starter(self, starter: Mapping[str, Any] | None) -> dict[str, Any]:
        if isinstance(starter, Mapping) and starter.get("role"):
            return {
                "role": str(starter.get("role") or "user"),
                "actor_id": str(starter.get("actor_id") or ""),
                "project": str(starter.get("project") or self.slug),
                "task_id": str(starter.get("task_id") or ""),
            }
        pane = str(getattr(self.ctx, "pane", "") or "")
        hc_term = str(getattr(self.ctx, "hc_terminal", "") or "")
        if pane or hc_term:
            ident = pane or f"hc:{hc_term}"
            return {"role": "agent", "actor_id": f"agent:{ident}", "project": self.slug, "task_id": ""}
        return {"role": "user", "actor_id": "user:cli", "project": self.slug, "task_id": ""}

    def start(
        self,
        name: str,
        argv: Sequence[str],
        *,
        cwd: str | Path | None = None,
        secrets_file: str | Path | None = None,
        env_specs: Sequence[str] = (),
        starter: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not NAME_RE.fullmatch(name or ""):
            raise Refused("service name must be 1-24 of a-z 0-9 _ - (starting with a letter or digit)")
        argv = [str(a) for a in argv]
        if not argv or not argv[0]:
            raise Refused("service command is empty: pm.py service start <name> -- <command> [args...]")
        findings = scan_argv(argv, scope=f"project:{self.slug}")
        if findings:
            refs = ", ".join(dict.fromkeys(str(f["suggested_ref"]) for f in findings))
            raise SecretDetected(
                findings,
                f"suspected secret detected in service argv ({len(findings)} match(es); suggested: {refs}). "
                "Do not pass secrets on the command line; store with `pm.py secret set` and pass via `--env`.",
            )
        workdir = Path(cwd or self.repo).expanduser().resolve()
        if not workdir.is_dir():
            raise Refused(f"service working directory does not exist: {workdir}")
        starter_rec = self._default_starter(starter)
        resolved_items, env_refs, explicit_env_refs, file_refs, resolved_secrets_path = self.resolve_secret_bindings(
            workdir=workdir,
            secrets_file=secrets_file,
            env_specs=env_specs,
        )
        has_secrets = bool(env_refs or file_refs)
        if has_secrets and starter_rec["role"] != "user":
            store_check = SecretStore(self.ctx)
            for handle, entry in resolved_items:
                if not store_check.is_allowed(entry, role=starter_rec["role"], is_agent=True, service=name):
                    raise Refused(
                        f"secret {handle.canonical} is not allowed for service {name} "
                        f"(started by {starter_rec['actor_id']}); grant with "
                        f"`pm.py secret set {handle.canonical} --allow-service {name}` or approve `secret.use`"
                    )
        launch_argv = (
            self._secret_run_argv(
                name,
                argv,
                secrets_path=resolved_secrets_path,
                explicit_env_refs=explicit_env_refs,
            )
            if has_secrets
            else argv
        )
        with file_lock(self.lock):
            items = self._read_primary()
            for old, owner_slug in self._read_all():
                if old["name"] != name:
                    continue
                state = self.state(old, owner_slug=owner_slug)
                if state in ("running", "leftover"):
                    raise Refused(f"service {name} is already running (pid {old['pid']}); stop it first")
                if state == "unverified":
                    raise Refused(f"service {name} has a record that cannot be verified here (pid {old['pid']}, "
                                  f"{old.get('host')}); stop it where it was started")
            env = self.ctx.procs.clean_session_env()
            rec: dict[str, Any] = {
                "name": name,
                "argv": argv,
                "cwd": str(workdir),
                "started_at": self.ctx.clock.now(),
                "started_by": starter_rec,
            }
            if env_refs:
                rec["env_refs"] = dict(sorted(env_refs.items()))
            if file_refs:
                rec["file_refs"] = dict(sorted(file_refs.items()))
            if self.ctx.env.get("HC_SCOPE"):
                rec.update(self._start_in_hc(name, launch_argv, workdir, env))
            else:
                rec.update(self._start_detached(name, launch_argv, workdir, env, private_log=has_secrets))
            try:
                self._write([r for r in items if r["name"] != name] + [rec])
            except BaseException:
                self._end(rec)  # An unrecorded service could be neither found nor stopped later.
                raise
            if resolved_items:
                store = SecretStore(self.ctx)
                used_label = f"service:{self.slug}/{name}"
                for handle, _meta in resolved_items:
                    store.record_use(
                        handle,
                        used_by=used_label,
                        requester=starter_rec,
                        task_id=str(starter_rec.get("task_id") or ""),
                        argv0=argv[0],
                        action="service_start",
                    )
            return rec

    def _start_in_hc(self, name: str, argv: list[str], cwd: Path, env: dict[str, str]) -> dict[str, Any]:
        core = self.core_id()
        if not core:
            raise Refused("the hc core does not say which core it is, so a service it hosts could not be verified")
        labels = (f"pm.service={name}", f"pm.project={self.slug}")
        started = self.ctx.hc.run(argv, name=hc_terminal_name(self.slug, name), cwd=cwd, labels=labels, bg=True,
                                  no_parent=True, placement=["--no-notify"], env=env)
        address = (started or {}).get("address")
        info = (self.ctx.hc.get_raw(address) or {}) if address else {}
        pid = info.get("pid")
        if not address or type(pid) is not int or pid <= 1:
            if address:
                self.ctx.hc.kill(address)
                self.ctx.hc.remove(address)
            raise Refused("hc could not start the service terminal, or its process could not be verified")
        return {"host": "hc", "core": core, "terminal": address, "pid": pid}

    def _start_detached(
        self,
        name: str,
        argv: list[str],
        cwd: Path,
        env: dict[str, str],
        *,
        private_log: bool = False,
    ) -> dict[str, Any]:
        self.logs.mkdir(parents=True, exist_ok=True)
        log = self.logs / f"{name}.log"
        proc = self.ctx.procs.spawn_detached(argv, cwd=cwd, env=env, log=log)
        if proc is None:
            raise Refused(f"service could not start: {argv[0]}")
        if private_log:
            tighten_private_file(log, within=self.ctx.home.root)
        rec = {"host": "detached", "pid": proc.pid, "since": process_started(proc.pid), "log": str(log)}
        if not rec["since"]:
            left = self._end(rec)
            raise Refused(f"service started but its process could not be identified (pid {proc.pid}), so it was "
                          f"ended{'; still running: ' + str(left) if left else ''}")
        return rec

    def _end(self, rec: dict[str, Any]) -> list[int]:
        """End everything `rec` started; return the PIDs still alive afterwards (empty: all gone)."""
        if rec.get("host") == "hc":
            self.ctx.hc.kill(rec["terminal"])
            self.ctx.hc.remove(rec["terminal"])
            return []
        pid = rec["pid"]
        if osutil.WINDOWS:
            osutil.stop_pid_group(pid)  # taskkill /T /F: the process and its tree
            deadline = time.monotonic() + TERM_GRACE
            while osutil.pid_alive(pid) and time.monotonic() < deadline:
                time.sleep(0.1)
            return [pid] if osutil.pid_alive(pid) else []
        for sig, grace in ((signal.SIGTERM, TERM_GRACE), (signal.SIGKILL, KILL_GRACE)):
            try:
                os.killpg(pid, sig)
            except ProcessLookupError:
                return []
            except OSError:
                pass
            deadline = time.monotonic() + grace
            while group_members(pid) and time.monotonic() < deadline:
                time.sleep(0.1)
            if not group_members(pid):
                return []
        return sorted(group_members(pid))

    def _stop_record(self, rec: dict[str, Any], *, owner_slug: str) -> dict[str, Any]:
        name = rec["name"]
        state = self.state(rec, owner_slug=owner_slug)
        if state == "unverified":
            raise Refused(f"service {name} (pid {rec['pid']}) cannot be verified from here, so nothing was "
                          f"ended; the record is kept")
        stopped = False
        if state in ("running", "leftover"):
            left = self._end(rec)
            if left:
                raise Refused(f"service {name} still has processes after SIGKILL: {left}; the record is kept")
            stopped = True
        elif rec.get("host") == "hc" and state == "gone":
            self.ctx.hc.remove(rec["terminal"])
        return dict(rec, state="gone" if stopped or state == "gone" else state, alive=False, stopped=stopped)

    def stop(self, name: str) -> dict[str, Any]:
        with file_lock(self.lock):
            items = self._read_primary()
            rec = next((r for r in items if r["name"] == name), None)
            if rec is not None:
                result = self._stop_record(rec, owner_slug=self.slug)
                self._write([r for r in items if r["name"] != name])
                return result
        for legacy_slug, legacy_path, legacy_lock in self._legacy_sources():
            with file_lock(legacy_lock):
                legacy_items = self._read_path(legacy_path)
                hit_idx = next(
                    (i for i, r in enumerate(legacy_items)
                     if r["name"] == name and self._owns_legacy_record(r, legacy_slug)),
                    None,
                )
                if hit_idx is None:
                    continue
                result = self._stop_record(legacy_items[hit_idx], owner_slug=legacy_slug)
                self._write_path(legacy_path, [r for i, r in enumerate(legacy_items) if i != hit_idx])
                return result
        raise NotFound(f"no service named {name}")
