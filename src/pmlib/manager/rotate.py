"""Rotation: swapping a project's PM session for a fresh one (in the herdr TUI, or inside the seat), naming the
new agent, falling back when it does not start, and ending the outgoing session once its turn is over. Layer 3."""
from __future__ import annotations

import contextlib
import json
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

from ..agents.base import normalize_session_kind
from ..agents.foreground import host_command
from ..agents.profiles import profiles as agent_profiles
from ..agents.sessions import claude_folder, opening, pm_session
from ..context import Context
from ..errors import Refused
from ..events.agy_watch import active_agy_transcript_session_id, invalidate_agy_transcript
from ..events.supervisor import deliver_under_typist_lock
from ..home import project_slug
from ..messaging.address import LogicalAddress, parse_legacy_endpoint
from ..messaging.envelope import P4_BATCH, Envelope, new_env_id
from ..messaging.principal import Principal
from ..osutil import shell_join, unfailing
from ..procs import background_work
from ..project.conversation import Conversation
from ..project.project import ProjectRegistry, project_display_name
from ..project.rotation import Rotation, epoch, start_hc_retirement, terminal_root_pid
from ..project.turn_reducer import record_endpoint
from ..project.turn_state import TurnTracker
from ..store import registration_slug, valid_slug
from .launch import (AGY_COMPACT_ENV, is_host_command, pm_argv, pm_compact_env, pm_model, pm_start_argv,
                     seat_argv, seat_prompt, successor_argv)
from .seat import RETIRE_WAIT, record_swap_notice, swap_reason_text


def resolve_rotate_target(
    profile: str | None,
    model: str | None,
    fallback_kind: str,
    *,
    ctx: Context | None = None,
    kind: str | None = None,
) -> tuple[str, str, str]:
    """Resolve `(agent_kind, model, effort)` for `pm.py rotate [--profile P] [--model M]`."""
    c = Context.from_env() if ctx is None else ctx
    if kind is not None and kind not in ("agy", "claude", "codex", "pi"):
        raise Refused("unknown_rotation_kind")
    eff_kind = str(kind or fallback_kind or "claude").strip().lower() or "claude"
    eff_model = str(model or "").strip()
    eff_profile = str(profile or "").strip()
    if not eff_profile:
        return eff_kind, eff_model, ""
    table = agent_profiles(c.config.read())
    entry = table.get(eff_profile)
    if not isinstance(entry, Mapping):
        raise Refused(c.config.tr(
            f"unknown rotation profile {eff_profile!r}; known: {', '.join(table) or '(none)'}",
            f"未知的轮换档位 {eff_profile!r}；可用：{', '.join(table) or '（无）'}",
        ))
    kind_val = str(entry.get("kind") or eff_kind or "claude").strip().lower()
    if kind and kind_val != kind:
        raise Refused("rotation_profile_mismatch")
    model_val = eff_model or str(entry.get("model") or "").strip()
    effort_val = str(entry.get("effort") or "").strip()
    return kind_val, model_val, effort_val


def _apply_claude_effort(argv: list[str], effort: str) -> list[str]:
    if not effort:
        return list(argv)
    out = list(argv)
    cut = out.index("--") if "--" in out else len(out)
    head = out[:cut]
    cleaned: list[str] = []
    i = 0
    while i < len(head):
        if head[i] == "--effort" and i + 1 < len(head):
            i += 2
            continue
        cleaned.append(head[i])
        i += 1
    cleaned.extend(["--effort", effort])
    return cleaned + out[cut:]


def _tui_outgoing_agent_args(info: Mapping[str, Any], kind: str, program: str, *, ctx: Context) -> list[str]:
    for proc in info.get("foreground_processes", []):
        p_argv = proc.get("argv") or []
        if not p_argv:
            continue
        unwrapped = ctx.agents.unwrap_launcher_args(kind, p_argv)
        if unwrapped is not None:
            return unwrapped
        if Path(str(p_argv[0])).name == program:
            return [str(x) for x in p_argv[1:]]
    return []


def _rotate_herdr_impl(
    a: Any,
    repo: str,
    rec: dict[str, Any],
    previous: dict[str, Any],
    prompt: str,
    is_self: bool,
    *,
    ctx: Context,
) -> list[str]:
    """In herdr (TUI): the new PM starts in a new tab of the outgoing PM's workspace. Returns status lines."""
    c = ctx
    slug, name, old = registration_slug(rec) or project_slug(repo), rec["name"], rec.get("pane") or ""
    pane_info = c.tui.pane_get(old) or {}
    workspace = pane_info.get("workspace_id")
    info = c.tui.pane_process_info(old)
    prev_kind = rec.get("agent") or "claude"
    profile_arg = getattr(a, "profile", None)
    model_arg = getattr(a, "model", None)
    kind, target_model, target_effort = resolve_rotate_target(profile_arg, model_arg, prev_kind, kind=getattr(a, "kind", None), ctx=c)
    if kind != prev_kind:
        argv = pm_start_argv(repo, kind, pm_model(kind, target_model or None, ctx=c), prompt, slug=slug, wrap=False, ctx=c)
    else:
        program = Path(c.agents.start_argv(kind)[0]).name
        args = _tui_outgoing_agent_args(info, kind, program, ctx=c)
        argv = pm_argv(
            kind,
            successor_argv(kind, args, pm_model(kind, target_model or None, ctx=c), prompt, ctx=c),
            repo,
            slug=slug,
            wrap=False,
            ctx=c,
        )
    if target_effort and kind == "claude":
        argv = _apply_claude_effort(argv, target_effort)
    managed = is_host_command(argv)
    if not managed:
        argv = c.agents.launch_wrap(kind, argv)
    if managed:
        session = c.tui.socket_session()
        if rec.get("session") and rec["session"] != session:
            raise Refused("active_seat_unverified")
    made = re.search(r'"pane_id": "([^"]+)"', json.dumps(
        c.tui.tab_create("--workspace", workspace, "--cwd", repo, "--label", "pm", "--no-focus") or {})
    ) if workspace else None
    if not made:
        raise Refused(
            f"handover notes saved, but no tab could be opened beside {old or 'the old PM'}. Start a fresh "
            f"session by hand (references/hub.md, \"Restart a PM\", without --resume) and give it this prompt:\n{prompt}"
        )
    new = made.group(1)
    # The name must be free for the new session, and the registration names its pane before it starts.
    holder = next((x.get("pane_id") for x in c.tui.agents() if x.get("name") == name), None)
    if holder and not retire_name(holder, name, ctx=c):
        c.tui.pane_close(new)
        raise Refused(
            f"handover notes saved, but {holder} keeps the name {name} (no free ex-{name} name for it), so no new "
            f"PM was started. Rename or close {holder}, then rotate again."
        )

    def _switch(cur: dict[str, Any] | None) -> dict[str, Any]:
        if not cur or cur.get("archived") or cur.get("pane") != old or epoch(cur) != epoch(rec):
            raise Refused("target_version_changed")
        fresh = dict(cur)
        fresh["agent_session"] = None
        cur_ep = record_endpoint(fresh)
        next_epoch = int((cur_ep.epoch if cur_ep else 1) or 1) + 1
        ep_dict = {**(cur_ep.to_dict() if cur_ep else {"runtime": "tui", "machine": None}),
                   "workspace": workspace, "terminal": new, "epoch": next_epoch}
        fresh.update({"pane": new, "workspace": workspace, "agent": kind, "claimed": c.clock.now(), "previous": previous,
                      "endpoint": ep_dict, "epoch": next_epoch,
                      "rotations": fresh.get("rotations", 0) + 1})
        if managed:
            fresh.update(seat=True, runtime="tui", session=session, terminal="")
            fresh["endpoint"].update(runtime="tui", workspace=session, agent_kind=kind)
        return fresh

    rotation = Rotation(c, slug, repo)
    try:
        with rotation.migration(rec):
            target = _switch(rec)
            rotation.stage_candidate(target)
            if managed:
                argv = seat_argv(repo, argv, kind=kind, slug=slug, prompt=prompt, ctx=c)
            if getattr(c, "agents", None) is not None and kind and repo:
                unfailing(c.agents.ensure_workspace_trusted, kind, repo, repo=repo)
            if c.tui.bootstrap_pane_exec(new, shell_join(argv, powershell=True)) is None:
                raise Refused(f"handover notes saved, but the new PM could not be started in {new}; {old} stays the PM")
            if managed:
                rotation.wait_candidate(target)
            else:
                named = name_agent(new, name, ctx=c)
                seen = named and c.tui.agent_wait(name, "--until", "working", "--until", "idle", "--until", "done",
                                                  "--timeout", "30000")
                foreground = (c.tui.pane_process_info(new) or {}).get("foreground_processes") or []
                if not seen or not any(c.agents.kind_from_argv(p.get("argv") or []) == kind for p in foreground):
                    raise Refused("successor foreground did not become ready")
            current = c.store.change_registration(slug, _switch)
    except Exception:
        c.tui.pane_close(new)
        if holder:
            c.tui.agent_rename(holder, name)
        raise
    TurnTracker(c, repo, slug=slug).pm_mailbox.requeue_unconsumed_on_epoch_change(current["epoch"])
    record_swap_notice(repo, swap_reason_text(a, ctx=c), by=new, slug=slug, ctx=c)
    if managed:
        return [f"restricted seat requested in {new}"]
    lines = [
        f"new PM session started in {new}; {old} is retired"
        + (": stop acting as PM in this session and tell the user to continue there." if is_self else ".")
    ]
    return lines


def rotate_herdr(
    a: Any,
    repo: str,
    rec: dict[str, Any],
    previous: dict[str, Any],
    prompt: str,
    is_self: bool,
) -> list[str]:
    """Legacy wrapper for `rotate_herdr` using `Context.from_env()`."""
    return _rotate_herdr_impl(a, repo, rec, previous, prompt, is_self, ctx=Context.from_env())


_DEFAULT_ROTATE_HERDR = rotate_herdr


def retire_name(pane: str, name: str, *, ctx: Context | None = None) -> bool:
    """Rename the agent in pane, a PM that is handing over, so its name is free: ex-<name>, else ex2-<name> and so on
    while earlier retired sessions still hold those (herdr names are unique among live agents, at most 32
    characters). True once renamed."""
    c = Context.from_env() if ctx is None else ctx
    for n in range(1, 10):
        if c.tui.agent_rename(pane, (("ex-" if n == 1 else f"ex{n}-") + name)[:32]):
            return True
    return False


NAME_WAIT = 30  # seconds to wait for herdr to see a new agent in its pane before it can be named
RETIRE_LOOK = 5  # seconds between `end-session` checks


def name_agent(pane: str, name: str, wait: float = NAME_WAIT, *, ctx: Context | None = None) -> bool:
    """Give the agent that is starting in this herdr TUI pane its name, once herdr sees it there (an agent's name is
    cleared when it exits, and a session's SessionStart hook runs before herdr sees it). True when named."""
    c = Context.from_env() if ctx is None else ctx
    deadline = c.clock.time() + wait
    while True:
        if any(x.get("pane_id") == pane for x in c.tui.agents()) and c.tui.agent_rename(pane, name):
            return True
        if c.clock.time() >= deadline:
            return False
        c.clock.sleep(1)


def name_later(pane: str, name: str, *, ctx: Context | None = None) -> None:
    """name_agent from a process of its own (`pm.py name-agent`), so the session-start hook does not wait for it."""
    c = Context.from_env() if ctx is None else ctx
    c.procs.spawn_pm(["name-agent", pane, name])


def takeover_prompt(name: str, handover: str, reason: str = "", *, ctx: Context | None = None) -> str:
    """What a rotated-in PM is told in the desktop app: take over transparently from the ledger."""
    c = Context.from_env() if ctx is None else ctx
    why = f" ({reason})" if reason else ""
    why_zh = f"（原因：{reason}）" if reason else ""
    return c.config.tr(
        f"You are the PM of the {name} project (pm skill), taking over in the PM seat after a session swap{why}. "
        f"Run `{handover}` and take over from what it prints, nothing else. Start no `wait` or `watch`: reports "
        "are delivered to you. A one-line swap notice has already been posted in the project conversation. "
        "If the handover shows something the user said that is not answered yet, answer it as the previous PM "
        "would have (if it points back to earlier talk, run `pm.py conversation --last 40` first). Otherwise "
        "confirm briefly in one or two sentences what is open and what is waiting.",
        f"你是 {name} 项目的 PM（pm skill），因换会话{why_zh}在 PM 座位里接手上一任。"
        f"运行 `{handover}`，只按它给出的内容接手。不要起 `wait` 或 `watch`：汇报会自动送到你这里。"
        "项目对话里已经写了一行换会话说明。"
        "如果交接里显示用户有尚未答复的话，先像上一任那样回答它（如果指代前文，先运行 `pm.py conversation --last 40`）；"
        "否则用一两句话简短说明当前在办与待定的事项即可。")


def successor_env(kind: str = "", argv: Sequence[str] = (), *, ctx: Context | None = None) -> dict[str, str]:
    """This environment without the outgoing session's own variables, plus per-agent PM compaction env (for `agy`,
    `AGY_CLI_AUTO_COMPACT_OVERRIDE` aligned with `pm_compact_tokens`)."""
    c = Context.from_env() if ctx is None else ctx
    env = c.procs.clean_session_env()
    extra = pm_compact_env(kind, argv, ctx=c)
    if extra:
        env.update(extra)
    elif kind or argv:
        env.pop(AGY_COMPACT_ENV, None)
    return env


def retire_session_for_fallback(
    ctx: Context,
    repo: str,
    slug: str,
    *,
    kind: str,
    rec: Mapping[str, Any] | None = None,
    extra_sids: Sequence[Any] = (),
    agent_override: str | None = None,
    suppress_reg_error: bool = False,
) -> list[str]:
    """Retire any outgoing PM session in `pms/<slug>.json`, advance `claimed`/`rotations`, clear `agent_session`,
    and invalidate `projects/<slug>/agy-transcript.json` before starting a fresh fallback session."""
    is_agy = [
        normalize_session_kind(kind) == "agy"
        or normalize_session_kind((rec or {}).get("agent")) == "agy"
    ]
    seed_sids: list[str] = []
    for raw in (
        *extra_sids,
        active_agy_transcript_session_id(ctx, repo, slug=slug) if is_agy[0] else "",
    ):
        sid = str(raw or "").strip()
        if sid and sid not in seed_sids:
            seed_sids.append(sid)
    retired_sids: list[str] = list(seed_sids)

    def _retire_and_clear(cur: dict[str, Any] | None) -> dict[str, Any] | None:
        if cur is None:
            return None
        if normalize_session_kind(cur.get("agent")) == "agy":
            is_agy[0] = True
        cur_sess = cur.get("agent_session")
        cur_sid = str(cur_sess.get("id") or "").strip() if isinstance(cur_sess, Mapping) else ""
        to_retire = list(seed_sids)
        if cur_sid and cur_sid not in to_retire:
            to_retire.append(cur_sid)
        if cur_sid and cur_sid not in retired_sids:
            retired_sids.append(cur_sid)
        retired = list(cur.get("retired_sessions") or [])
        existing_ids = {
            (s.strip() if isinstance(s, str) else str(s.get("id") or "").strip())
            for s in retired
            if isinstance(s, (str, Mapping))
        }
        for sid in to_retire:
            if sid not in existing_ids:
                retired.append(sid)
                existing_ids.add(sid)
        if retired:
            cur["retired_sessions"] = retired[-8:]
        cur["agent_session"] = None
        if agent_override is not None:
            cur["agent"] = agent_override
        cur["claimed"] = ctx.clock.now()
        raw_rot = cur.get("rotations")
        if isinstance(raw_rot, bool):
            cur_rot = 0
        else:
            try:
                cur_rot = int(raw_rot or 0)
            except (TypeError, ValueError):
                cur_rot = 0
        cur["rotations"] = cur_rot + 1
        return cur

    if suppress_reg_error:
        with contextlib.suppress(Exception):
            ctx.store.change_registration(slug, _retire_and_clear)
    else:
        ctx.store.change_registration(slug, _retire_and_clear)
    with contextlib.suppress(Exception):
        invalidate_agy_transcript(
            ctx,
            repo,
            slug=slug,
            retire_ids=retired_sids,
            create_if_missing=is_agy[0],
        )
    return retired_sids


def build_fallback_spec(
    repo: str,
    failed_spec: Mapping[str, Any],
    reason: str,
    *,
    slug: str = "",
    ctx: Context | None = None,
) -> dict[str, Any]:
    """Restart the previous engine in a fresh seat using the project handover."""
    c = Context.from_env() if ctx is None else ctx
    tr = c.config.tr
    hint_slug = str(slug or failed_spec.get("project") or "").strip()
    eff_slug = hint_slug if (hint_slug and valid_slug(hint_slug)) else ""
    rec = (c.store.registration(eff_slug) if eff_slug else None) or ProjectRegistry(c).pm_record(repo) or {}
    eff_slug = eff_slug or registration_slug(rec) or project_slug(repo)
    name = project_display_name(rec, repo)
    prev = failed_spec.get("previous") if isinstance(failed_spec.get("previous"), dict) else (
        rec.get("previous") if isinstance(rec.get("previous"), dict) else {})
    prev_sess = prev.get("agent_session") if isinstance(prev.get("agent_session"), dict) else {}
    prev_kind = (prev.get("agent") or prev_sess.get("kind") or rec.get("agent")
                 or failed_spec.get("kind") or "claude")
    by_pane = f"hc:{c.hc_terminal}" if c.hc_terminal else rec.get("pane", "")
    fresh_prompt = tr(f"Read the handover for {name} and continue the project conversation.",
                      f"读取 {name} 的交接，继续项目对话。")
    fresh_argv = pm_start_argv(repo, prev_kind, pm_model(prev_kind, ctx=c), fresh_prompt, slug=eff_slug, wrap=False, ctx=c)

    if is_host_command(failed_spec.get("argv") or []) and not is_host_command(fresh_argv):
        fresh_argv = host_command(c.home.root, eff_slug, fresh_argv, prev_kind)
    if not is_host_command(fresh_argv):
        fresh_argv = c.agents.launch_wrap(prev_kind, fresh_argv)

    if not failed_spec.get("rotation_id"):
        retire_session_for_fallback(
            c,
            repo,
            eff_slug,
            kind=prev_kind,
            rec=rec,
            extra_sids=(prev_sess.get("id") if isinstance(prev_sess, Mapping) else None,),
            agent_override=prev_kind,
        )
    said = tr(f"After rotation failed ({reason}), a {prev_kind} seat was requested from handover.",
              f"轮换失败（{reason}），已请求由 {prev_kind} 席位从交接继续。")
    Conversation(c, repo, slug=eff_slug).record("pm", text=said, by=by_pane, notice=True)
    return {**{k: failed_spec[k] for k in ("project", "rotation_id") if k in failed_spec},
            "argv": fresh_argv, "kind": prev_kind,
            "prompt": seat_prompt(prev_kind, fresh_argv, fresh_prompt, c),
            "rotated_in": False, "is_fallback": True}


def _end_session_later_impl(
    repo: str,
    term: str,
    agent_pid: int | None = None,
    kill_terminal: bool = False,
    *,
    force: bool = False,
    after_migration: tuple[str, str] | None = None,
    ctx: Context,
) -> str | None:
    """End the outgoing PM session from a detached background process once its turn and background work finish.
    For an in-seat rotation (`kill_terminal=False`), only the outgoing session's process group (`agent_pid`) ends,
    never the PM's terminal; for the one-time legacy transition (`kill_terminal=True`), the old terminal is killed.
    Returns a warning line if spawning failed, else None."""
    args = ["end-session", term, "--repo", repo]
    if agent_pid:
        args += ["--agent-pid", str(agent_pid)]
    if kill_terminal:
        args.append("--kill-terminal")
    if force:
        args.append("--force")
    cwd = ctx.home.root if ctx.home.root.is_dir() else None
    if ctx.env.get("HC_SCOPE"):
        if after_migration:
            args.extend(["--after-migration", *after_migration])
        address = start_hc_retirement(ctx, args)
        if after_migration and terminal_root_pid(ctx, address) is None:
            raise Refused("legacy end-session could not start; keeping the registered PM")
        started = bool(address)
    else:
        started = ctx.procs.spawn_pm(args, cwd=cwd) is not None
    if not started:
        tr = ctx.config.tr
        if kill_terminal:
            return tr(f"hc:{term} could not be ended for you; end it once it is idle: hc kill {term}",
                      f"没能自动结束 hc:{term}；等它空闲后手动结束：hc kill {term}")
        return tr(f"the outgoing PM session in hc:{term} could not be ended automatically; exit it once idle",
                  f"没能自动结束座位 hc:{term} 里的当前会话；等它空闲后手动退出即可")
    return None


def end_session_later(
    repo: str,
    term: str,
    agent_pid: int | None = None,
    kill_terminal: bool = False,
    *,
    force: bool = False,
) -> str | None:
    """Legacy wrapper for `end_session_later` using `Context.from_env()`."""
    return _end_session_later_impl(repo, term, agent_pid=agent_pid, kill_terminal=kill_terminal, force=force, ctx=Context.from_env())


_DEFAULT_END_SESSION_LATER = end_session_later


_DEFAULT_BACKGROUND_WORK = background_work


def still_running(old: str, work: list[str], *, ctx: Context | None = None, services: bool = False) -> None:
    """A legacy retired PM terminal still works after RETIRE_WAIT, or (`services`) hosts resident services that will
    never finish: it is left running, and the PM now in charge is told, so neither the work nor the services are cut
    off and the session is not forgotten."""
    c = Context.from_env() if ctx is None else ctx
    rec = next((r for r in ProjectRegistry(c).pm_records() if (r.get("previous") or {}).get("terminal") == old), None)
    if not rec or not rec.get("terminal"):
        return
    tr = c.config.tr
    what = "; ".join(work) or tr("its turn", "它这一轮")
    if services:
        cmd = c.procs.pm_command()
        msg = "[from pm.py end-session] " + tr(
            f"The previous PM session hc:{old} hosts resident services ({what}), so it was not ended: ending it would "
            f"take them down. Have a worker restart them with `{cmd} service start <name> -- <command>`, then end it: "
            f"`hc kill {old}`.",
            f"上一任 PM 会话 hc:{old} 下挂着常驻服务（{what}），关掉它会连带结束这些服务，所以没有关。"
            f"请让 worker 用 `{cmd} service start <名称> -- <命令>` 在独立终端重启后，再关：`hc kill {old}`。",
        )
    else:
        msg = "[from pm.py end-session] " + tr(
            f"The previous PM session hc:{old} still runs ({what}) {RETIRE_WAIT // 60} min after the rotation, so it "
            f"was not ended. Once that is done, end it: `hc kill {old}`.",
            f"上一任 PM 会话 hc:{old} 轮换 {RETIRE_WAIT // 60} 分钟后还在跑（{what}），所以没有关掉它。"
            f"那些活做完后再关：`hc kill {old}`。",
        )
    ep = record_endpoint(rec) or parse_legacy_endpoint(str(rec["terminal"]), runtime_hint="hc")
    if ep is None:
        return
    now_ms = int(float(c.clock.time()) * 1000)
    proj_slug = registration_slug(rec) or project_slug(rec.get("repo") or rec.get("name") or "project")
    env = Envelope(
        env_id=new_env_id(now_ms),
        idempotency_key="",
        schema_version=1,
        created_ms=now_ms,
        kind="event.notify",
        sender=Principal.supervisor(proj_slug),
        recipient=LogicalAddress.pm(proj_slug),
        project=proj_slug,
        cause={"kind": "end_session_still_running", "old_terminal": old},
        priority=P4_BATCH,
        body={"text": msg},
    )
    repo = str(rec.get("repo") or "")
    deliver_under_typist_lock(c, ep, env, repo=repo, if_idle=False)
