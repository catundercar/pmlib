"""Per-project observation supervisor, heartbeat, throttled screen/process probing, and unified reader contract.

Layer 3 (`events/`). Implements §3.2 (sampling & throttling), §3.3 (supervisor loop, heartbeat `pm-turn.beat`,
and reader contract), and non-blocking observation reduction into `pm-turn.json` v2.
"""
from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import signal
from typing import Any, Callable, Mapping

from ..agents.base import HOOKED_KINDS
from ..agents.trust import safe_workspace_dir
from ..agents.turn_adapters import adapter_for
from ..context import Context
from ..home import project_slug
from ..messaging.address import Endpoint, LogicalAddress, parse_legacy_endpoint, safe_endpoint_uid
from ..messaging.envelope import (
    P2_RESUME,
    P4_BATCH,
    Envelope,
    extract_env_ids,
    is_slash_command,
    new_env_id,
    strip_internal_protocol,
    uses_user_anchor,
)
from ..messaging.mailbox import MailboxItem, MailboxStore
from ..messaging.principal import Principal
from ..messaging.router import (
    UNDELIVERED_P1_P3_ALERT_MS,
    UNDELIVERED_P4_ALERT_MS,
    EndpointSnapshot,
    Router,
    RoutingSnapshot,
)
from ..messaging.transport import PM_SEND_TIMEOUT_S, AsyncDeliverHandle, DeliverOutcome
from ..messaging.transports.local_hc import LocalHcTransport
from ..messaging.transports.remote_hc import RemoteHcTransport
from ..messaging.typist import close_if_no_reply, now_ms_of, transport_for, typed_meta
from ..osutil import clip, unfailing
from ..procs import supervisor_env
from ..project import dormancy as dormancy_mod
from ..project.conversation import Conversation
from ..project.operations import seat_snapshot
from ..project.project import ProjectRegistry
from ..project.turn_reducer import (
    ACTIVE_TURN_PHASES,
    OCCUPATION_HINT_COOLDOWN_MS,
    Endpoint,
    build_turn2_payload,
    default_state_v2,
    incident_holds_batch,
    project_v1_turn,
    record_endpoint,
    reduce as reduce_observation,
    sync_compat_fields,
    tick as tick_state,
    turn_config_from_dict,
)
from ..project.turn_state import TurnTracker
from ..project.rotation import Rotation
from ..project.rotation_marker import waiting as rotation_waiting
from ..store import project_folders, registration_slug
from ..terminals.screen import (
    BLOCKING_PROMPT_KINDS,
    NON_DIALOG_ERROR_KINDS,
    classify_stuck_screen,
    composer_box_state,
    composer_input_text,
    is_non_dialog_api_error_screen,
    known_prompt_action,
    screen_has_unsubmitted_input,
)
from .deliver import Delivery

HEARTBEAT_INTERVAL_S = 3.0
_BG_SHELL_MSG_RE = re.compile(r"(?:(\d+)\s+)?shells?\s+still\s+running\b", re.I)
# {(beat_path_str, pid): (st_ino, st_size, last_touch_s)}
_HEARTBEAT_CACHE: dict[tuple[str, int], tuple[int, int, float]] = {}
_HEARTBEAT_CACHE_MAX = 128


def touch_heartbeat(
    beat_path: Path,
    now_s: float,
    *,
    pid: int | None = None,
    min_interval_s: float = 0.0,
) -> None:
    """Update `pm-turn.beat` mtime (and pid metadata if missing/changed) without rewriting large files.

    When `min_interval_s > 0`, skips redundant `os.utime()`/reads if this PID already touched the same
    inode within `min_interval_s` seconds, avoiding unnecessary FSEvents churn on frequent ticks.
    """
    cur_pid = int(pid if pid is not None else os.getpid())
    key = (str(beat_path), cur_pid)
    try:
        st = beat_path.stat()
    except OSError:
        st = None

    cached = _HEARTBEAT_CACHE.get(key)
    same_file = st is not None and cached is not None and cached[0] == st.st_ino and cached[1] == st.st_size
    if same_file and min_interval_s > 0.0:
        elapsed = now_s - cached[2]
        if 0.0 <= elapsed < min_interval_s:
            return

    beat_path.parent.mkdir(parents=True, exist_ok=True)
    need_write = st is None
    if not need_write and not same_file:
        try:
            raw = json.loads(beat_path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict) or raw.get("pid") != cur_pid:
                need_write = True
        except (OSError, ValueError):
            need_write = True
    if need_write:
        with contextlib.suppress(OSError):
            beat_path.write_text(
                json.dumps({"pid": cur_pid, "t": int(now_s * 1000)}, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
    with contextlib.suppress(OSError):
        os.utime(beat_path, (now_s, now_s))
    try:
        st_after = beat_path.stat()
        if key not in _HEARTBEAT_CACHE and len(_HEARTBEAT_CACHE) >= _HEARTBEAT_CACHE_MAX:
            _HEARTBEAT_CACHE.pop(next(iter(_HEARTBEAT_CACHE)))
        _HEARTBEAT_CACHE[key] = (st_after.st_ino, st_after.st_size, now_s)
    except OSError:
        _HEARTBEAT_CACHE.pop(key, None)


def heartbeat_age_ms(beat_path: Path, now_ms: int) -> int | None:
    """Return age in ms of `pm-turn.beat` relative to `now_ms`, or `None` if absent."""
    try:
        st = beat_path.stat()
    except OSError:
        return None
    beat_ms = int(st.st_mtime * 1000)
    return max(0, int(now_ms) - beat_ms)


def _endpoint_with_live(reg: Mapping[str, Any], info: Mapping[str, Any] | None) -> Endpoint | None:
    ep = record_endpoint(reg)
    if ep is None:
        return None
    if not isinstance(info, Mapping):
        return ep
    fg = info.get("foreground")
    fg_pid = fg.get("pid") if isinstance(fg, Mapping) else None
    clean_fg = int(fg_pid) if isinstance(fg_pid, int) and not isinstance(fg_pid, bool) and fg_pid > 0 else ep.fg_pid
    status_raw = info.get("status")
    app = str(status_raw.get("app") or "").strip().lower() if isinstance(status_raw, Mapping) else ""
    kind = ep.agent_kind or app
    if app in ("claude-code",):
        kind = "claude"
    elif app in ("antigravity",):
        kind = "agy"
    return Endpoint(
        runtime=ep.runtime,
        machine=ep.machine,
        terminal=ep.terminal,
        workspace=ep.workspace,
        session_id=ep.session_id,
        agent_kind=kind,
        fg_pid=clean_fg,
        epoch=ep.epoch,
    )


def _status_parts(info: Mapping[str, Any] | None, live_pm: Mapping[str, Any] | None = None) -> tuple[str, str, str, int, int, bool]:
    """Return `(term_state, agent_status, status_msg, status_ms, hc_turn, reported)`."""
    if isinstance(info, Mapping):
        t_state = str(info.get("state") or "live").strip().lower()
        raw_s = info.get("status")
        if isinstance(raw_s, Mapping):
            a_state = str(raw_s.get("state") or "").strip().lower()
            s_msg = str(raw_s.get("msg") or raw_s.get("message") or "").strip()
            reported = bool(a_state)
        elif isinstance(raw_s, str):
            a_state = raw_s.strip().lower()
            s_msg = ""
            reported = bool(a_state)
        else:
            a_state = ""
            s_msg = ""
            reported = False
        if info.get("reported") is False:
            reported = False
        s_ms = int(info.get("status_ms") or 0)
        hc_turn = int(info.get("turn") or 0)
        return t_state, a_state, s_msg, s_ms, hc_turn, reported
    if isinstance(live_pm, Mapping):
        a_state = str(live_pm.get("agent_status") or live_pm.get("status") or "").strip().lower()
        if a_state == "offline":
            return "offline", "", "", 0, 0, False
        return "live", a_state, "", 0, 0, bool(a_state)
    return "offline", "", "", 0, 0, False


def _read_beat_pid(beat_path: Path) -> int:
    try:
        raw = json.loads(beat_path.read_text(encoding="utf-8"))
        pid = raw.get("pid") if isinstance(raw, Mapping) else None
        return int(pid) if isinstance(pid, int) and not isinstance(pid, bool) and pid > 1 else 0
    except (OSError, ValueError):
        return 0


def _incident_reason_text(ctx: Context, inc: Mapping[str, Any]) -> str:
    tr = ctx.config.tr
    cls = str(inc.get("class") or "W2")
    reason = str(inc.get("reason") or "").strip()
    err = str(inc.get("error") or "").strip()
    if err:
        return clip(err, 80)
    mapping = {
        "no_step_timeout": tr("model stream silent for 4m", "模型响应连续 4 分钟无推进"),
        "upstream_timeout": tr("upstream retry timed out", "模型服务重试超时"),
        "errored": tr("turn ended with error", "这一轮因错误中止"),
        "silent": tr("turn ended without reply", "这一轮未回复即结束"),
        "tool_hard_budget": tr("foreground command exceeded hard budget", "前台命令超过硬预算"),
        "tool_waiting_input": tr("foreground command waiting for input", "前台命令可能在等输入"),
        "pty_frozen": tr("terminal screen stopped updating", "终端屏幕持续无变化"),
        "submitted_timeout": tr("submitted prompt did not start turn", "消息发出后未开始执行"),
        "exited": tr("coordinator process exited", "协调者进程已退出"),
        "offline": tr("coordinator session went offline", "协调者会话离线"),
        "api_error": tr("API request failed", "API 请求出错"),
        "quota": tr("API quota or rate limit reached", "触发模型配额或限流"),
    }
    if reason in mapping:
        return mapping[reason]
    return f"{cls} ({reason or 'stalled'})"


def _step_label_text(ctx: Context, step_name: str, inc: Mapping[str, Any]) -> str:
    tr = ctx.config.tr
    suggested = str(inc.get("suggested_profile") or "").strip()
    mapping = {
        "classify_screen": tr("checking terminal screen", "正在检查终端屏幕"),
        "interrupt_tool": tr("interrupting hung command", "正在中断卡住的命令"),
        "interrupt_turn": tr("interrupting stuck turn", "正在打断卡住的轮次"),
        "continue_turn": tr("resuming interrupted turn", "正在续上未完成的轮次"),
        "nudge_enter": tr("sending Enter to start turn", "正在补按回车触发执行"),
        "retype_submitted": tr("re-sending unstarted message", "正在重新发送未接住的消息"),
        "restart_seat": tr("restarting coordinator session", "正在重启协调者会话接手"),
        "switch_profile": tr("switching to fallback model profile", "正在切换备用档位接手"),
        "waiting_draft": tr("waiting for terminal draft to clear", "等待终端草稿清除"),
        "notify_user": (
            tr(f"needs your attention (suggest profile: {suggested})", f"需要你介入处理（建议切档：{suggested}）")
            if suggested
            else tr("needs your attention", "需要你介入处理")
        ),
    }
    return mapping.get(step_name, step_name or tr("recovering", "自动恢复中"))


def _format_incident_text(ctx: Context, inc: Mapping[str, Any]) -> str:
    tr = ctx.config.tr
    why = _incident_reason_text(ctx, inc)
    status = str(inc.get("status") or "open")
    step_name = str(inc.get("step_name") or "")
    step_txt = _step_label_text(ctx, step_name, inc)
    if status == "resolved":
        if inc.get("folded"):
            return tr(f"Auto-recovered ({why}).", f"已自动恢复（{why}）。")
        return tr(f"Recovered from {why}.", f"已从「{why}」中恢复。")
    if status == "notified":
        return tr(
            f"Recovery stopped ({why}): {step_txt}.",
            f"自动恢复需要人工介入（{why}）：{step_txt}。",
        )
    return tr(
        f"Recovering ({why}): {step_txt}…",
        f"正在自动恢复（{why}）：{step_txt}…",
    )


def _format_continue_prompt(
    ctx: Context,
    tracker: TurnTracker,
    act: Mapping[str, Any],
    cfg: Any,
) -> str:
    tr = ctx.config.tr
    why = _incident_reason_text(ctx, act)
    summary = ""
    if tracker.files.pm_mailbox.is_dir():
        unanswered = tracker.pm_mailbox.unanswered_user_items()
        if unanswered:
            raw_u = str((unanswered[-1].envelope.body or {}).get("text") or "").strip()
            summary = clip(strip_internal_protocol(raw_u) or raw_u, 120)
    if not summary and tracker.repo:
        for ev in reversed(Conversation(ctx, tracker.repo).events()):
            if ev.get("type") == "user" and str(ev.get("text") or "").strip():
                cleaned_u = strip_internal_protocol(str(ev["text"]))
                if cleaned_u:
                    summary = clip(cleaned_u, 120)
                    break
    summary_en = summary or "(recent user message)"
    summary_zh = summary or "（最近一条用户消息）"

    tool_note_en = ""
    tool_note_zh = ""
    if act.get("tool_note"):
        cmd = clip(str(act.get("tool_cmd") or "command"), 60)
        hard_s = max(1, int(round(int(getattr(cfg, "tool_hard_ms", 180_000)) / 1000.0)))
        tool_note_en = (
            f" Foreground command `{cmd}` exceeded {hard_s}s and was interrupted; "
            "run long commands in the background or delegate to a helper."
        )
        tool_note_zh = f" 前台命令「{cmd}」超过 {hard_s} 秒已被中断；长命令请放后台或交给 helper。"

    return "[from pm.py supervisor] " + tr(
        f"The previous turn was interrupted before replying (reason: {why}). "
        f"The user's message has not been answered yet: \"{summary_en}\".{tool_note_en} "
        "First run `pm.py status` to check what actions are already done, then continue replying without repeating completed actions.",
        f"上一轮在答复之前中断了（原因：{why}）。"
        f"用户的这条消息还没有得到答复：「{summary_zh}」。{tool_note_zh} "
        "请先用 `pm.py status` 核对已经做完的动作，然后继续答复，不要重复已完成的动作。",
    )


def _stale_batch_reason(ctx: Context, repo: str, item: MailboxItem) -> str:
    """Return a non-empty hold reason when an `event.batch` is already answered, acknowledged, or superseded
    by subsequent PM actions/task transitions, so retries never wake the PM for duplicate confirmation."""
    if not repo or item.envelope.kind != "event.batch":
        return ""
    body = item.envelope.body if isinstance(item.envelope.body, Mapping) else {}
    b_start, b_end = body.get("start"), body.get("end")
    if not (
        isinstance(b_start, int) and not isinstance(b_start, bool)
        and isinstance(b_end, int) and not isinstance(b_end, bool)
        and 0 <= b_start < b_end
    ):
        return ""
    dlv = Delivery(ctx, repo, settle=0)
    if dlv.batch_already_answered(b_start, b_end):
        return "already_answered"
    # W2 retries (`retry_after_interrupted` / `retry_after_silent`) re-send a batch whose turn crashed after
    # `took_delivery` may have recorded `received`; never suppress those purely on `received_ranges`.
    if item.hold_reason not in ("retry_after_interrupted", "retry_after_silent") and dlv.is_received(b_start, b_end):
        return "already_received"
    log_path = ctx.home.project_for(repo).conversation
    try:
        log_grew = log_path.exists() and log_path.stat().st_size > b_end
    except OSError:
        log_grew = False
    if (item.attempts >= 1 or bool(item.hold_reason) or log_grew) and not dlv.batch_has_live_news(b_start, b_end):
        return "events_superseded"
    return ""


_COMPOSER_CLEAR_COOLDOWN_MS = 3_000


def _last_turn_refill_candidate(state: Mapping[str, Any] | None) -> tuple[bool, int]:
    """True + `turn_seq` when the last turn ended with zero steps (`interrupted`/`errored`/`silent`),
    the exact condition under which Claude Code / Codex auto-refills the failed prompt back into the composer."""
    if not isinstance(state, Mapping):
        return False, 0
    lt = state.get("last_turn")
    if not isinstance(lt, Mapping):
        return False, 0
    seq = int(lt.get("seq") or 0)
    if seq <= 0:
        return False, 0
    outcome = str(lt.get("outcome") or "").strip().lower()
    steps = int(lt.get("steps") or 0)
    cause = str(lt.get("cause") or "").strip().lower()
    if steps == 0 and outcome in ("interrupted", "errored", "silent") and cause in ("user", "deliver", "recovery", ""):
        return True, seq
    return False, seq


def _composer_clear_keys(ep: Endpoint | None, info: Mapping[str, Any] | None) -> tuple[str, ...]:
    """Safe key sequence to clear a stale auto-refilled composer draft across Claude / Codex / Agy / Pi.

    Claude Code and Codex TUIs clear a multi-line composer atomically on a single `ctrl+c` (without exiting,
    which requires a second `ctrl+c` on an empty buffer). For `agy`, `pi`, or any terminal that does not report
    status, never send `ctrl+c` (which could terminate the process); use readline `ctrl+e`, `ctrl+u` instead.
    """
    kind = ((ep.agent_kind if ep is not None else "") or "").strip().lower()
    _, a_state, _, _, _, reported = _status_parts(info)
    if kind in ("claude", "codex") and reported and a_state in ("idle", "done", "error"):
        return ("ctrl+c",)
    return ("ctrl+e", "ctrl+u")


def _unsubmitted_input_state(
    ctx: Context,
    mailbox: MailboxStore,
    ep: Endpoint | None,
    info: Mapping[str, Any] | None,
    *,
    term: str = "",
    state: Mapping[str, Any] | None = None,
) -> tuple[str, list[MailboxItem], tuple[bool, int]]:
    """Classify the terminal composer state into:
      - `"unconsumed_prompt"`: our own `typed` (never consumed) `chat.user` sits unsubmitted in the composer.
      - `"stale_refill"`: an already-consumed/archived `#env_...` (or zero-output refilled prompt) sits in the composer.
      - `"draft"` / `"input_text"`: a genuine human-typed draft sits in the composer.
      - `""`: the composer appears clean.

    Returns `(composer_state, unconsumed_users, (last_turn_refill, last_turn_seq))`.
    """
    unconsumed_users = [
        it for it in mailbox.active_items(("typed",))
        if it.envelope.kind == "chat.user"
        and (ep is None or not it.target_endpoint_uid or it.target_endpoint_uid == ep.uid)
    ]
    unconsumed_ids = {it.envelope.env_id for it in unconsumed_users}
    has_draft = isinstance(info, Mapping) and bool(info.get("has_draft") or info.get("draft"))
    refill_flag, refill_seq = _last_turn_refill_candidate(state)
    screen = ""
    if term:
        with contextlib.suppress(Exception):
            screen = ctx.hc.read(term) or ""
    env_ids = [it.envelope.env_id for it in unconsumed_users]
    snippets: list[str] = []
    for it in unconsumed_users:
        body = it.envelope.body if isinstance(it.envelope.body, Mapping) else {}
        raw_txt = str(body.get("text") or "").strip()
        if raw_txt:
            first_line = raw_txt.splitlines()[0].strip()
            if first_line:
                snippets.append(first_line[:80])
    screen_state = screen_has_unsubmitted_input(screen, env_ids=env_ids, prompt_snippets=snippets)
    if screen_state == "env_anchor":
        composer_txt = composer_input_text(screen) or screen
        seen_ids = set(extract_env_ids(composer_txt))
        if seen_ids & unconsumed_ids:
            return "unconsumed_prompt", unconsumed_users, (refill_flag, refill_seq)
        # All `#env_...` anchors in the composer belong to already-consumed/prior turns: TUI auto-refill draft!
        return "stale_refill", unconsumed_users, (refill_flag, refill_seq)
    if screen_state == "pending_prompt":
        return "unconsumed_prompt", unconsumed_users, (refill_flag, refill_seq)
    if has_draft:
        return "draft", unconsumed_users, (refill_flag, refill_seq)
    if screen_state == "input_text":
        if refill_flag:
            return "stale_refill", unconsumed_users, (refill_flag, refill_seq)
        return "input_text", unconsumed_users, (refill_flag, refill_seq)
    found_prompt, box_text = composer_box_state(screen)
    if found_prompt and not box_text:
        return "empty", unconsumed_users, (refill_flag, refill_seq)
    return "", unconsumed_users, (refill_flag, refill_seq)


def probe_pty_and_proc_signals(
    ctx: Context,
    *,
    term: str,
    info: Mapping[str, Any] | None,
    adapter: Any,
    turn: Mapping[str, Any],
    cfg: TurnConfig,
    now_ms: int,
    sc_state: dict[str, Any],
    pr_state: dict[str, Any],
    emit: Callable[[dict[str, Any]], Any],
    allow_screen: bool = True,
    allow_proc: bool = True,
    proc_phases: tuple[str, ...] = ("tool",),
    a_state: str = "",
) -> bool:
    """Throttled PTY screen and process activity probe shared by `ProjectSupervisor` and `StallWatcher`."""
    phase = str(turn.get("phase") or "idle")
    health = str(turn.get("health") or "ok")
    cur_turn_id = str(turn.get("id") or "")
    started_ms = int(turn.get("started_ms") or 0)
    phase_since_ms = int(turn.get("phase_since_ms") or started_ms)
    step_ev = (turn.get("evidence") or {}).get("step") or {}
    step_quiet_ms = max(0, now_ms - max(started_ms, int(step_ev.get("last_ms") or 0)))
    phase_age_ms = max(0, now_ms - phase_since_ms)

    appended = False
    screen_interval_ms = 0
    if phase in ACTIVE_TURN_PHASES:
        if health == "suspect" or (phase == "submitted" and phase_age_ms >= cfg.submitted_suspect_ms):
            screen_interval_ms = 1_000
        elif phase == "generating" and step_quiet_ms >= cfg.generating_pty_probe_after_ms:
            screen_interval_ms = cfg.generating_pty_probe_interval_ms
        elif (phase == "tool" and phase_age_ms >= cfg.tool_soft_ms) or phase == "waiting_upstream":
            screen_interval_ms = 5_000

    if allow_screen and screen_interval_ms > 0 and term and (now_ms - int(sc_state["last_ms"])) >= screen_interval_ms:
        sc_state["last_ms"] = now_ms
        screen_text = ctx.hc.read(term)
        if isinstance(screen_text, str):
            digest = hashlib.sha256(screen_text.encode("utf-8", errors="replace")).hexdigest()[:16]
            hint = adapter.screen_hint(screen_text)
            dialog_kind = ""
            if phase == "submitted" or health == "suspect":
                dk = str(classify_stuck_screen(screen_text).get("kind") or "")
                if dk in BLOCKING_PROMPT_KINDS:
                    dialog_kind = dk
            first_for_turn = sc_state["turn_id"] != cur_turn_id
            changed = first_for_turn or (digest != sc_state["digest"])
            should_emit = (
                first_for_turn or changed or (changed != sc_state["changed"])
                or (hint != sc_state["hint"]) or (dialog_kind != sc_state["dialog"])
            )
            sc_state.update(turn_id=cur_turn_id, digest=digest, changed=changed, hint=hint, dialog=dialog_kind)
            if should_emit:
                emit({"src": "probe:pty", "kind": "pty_probe", "t": now_ms,
                      "changed": changed, "digest": digest, "hint": hint, "dialog_kind": dialog_kind})
                appended = True

    need_proc = allow_proc and info is not None and (
        phase in proc_phases or (a_state == "working" and (phase == "idle" or bool(step_ev.get("ended"))))
    )
    if need_proc and (now_ms - int(pr_state["last_ms"])) >= 5_000:
        pr_state["last_ms"] = now_ms
        info_dict = dict(info)
        probe_fn = getattr(ctx.procs, "probe_process_activity", None)
        if callable(probe_fn):
            fg_stat, bg_cmds = probe_fn(info_dict)
        else:
            fg_stat = ctx.procs.foreground_tool_stat(info_dict)
            bg_cmds = ctx.procs.background_work(info_dict)
        tool_pid = int(fg_stat.get("tool_pid") or 0)
        cmd = str(fg_stat.get("cmd") or "")
        cpu_ms = int(fg_stat.get("cpu_ms") or 0)
        sig = (tool_pid, cmd, cpu_ms, tuple(bg_cmds))
        if sig != pr_state["sig"]:
            pr_state["sig"] = sig
            emit({"src": "probe:proc", "kind": "proc_probe", "t": now_ms,
                  "tool_pid": tool_pid, "cmd": cmd, "cpu_ms": cpu_ms, "bg_commands": list(bg_cmds)})
            appended = True
    return appended


class ProjectSupervisor:
    """Co-located per-project observation sampler, heartbeater, journal reducer, and recovery executor (§3.2-3.6)."""

    def __init__(
        self,
        ctx: Context,
        repo: str | Path,
        *,
        transport: Any = None,
        rotate_fn: Any = None,
    ) -> None:
        self.ctx = ctx
        self.repo = str(repo)
        self.slug = project_slug(self.repo) if self.repo else "project"
        self.tracker = TurnTracker(ctx, self.repo or self.slug)
        self._transport = transport
        self._rotate_fn = rotate_fn
        self._lease_owner = f"{os.getpid()}:supervisor:{os.urandom(4).hex()}"
        self._last_hc_sig: tuple[Any, ...] | None = None
        self._transcript_path: str = ""
        self._transcript_offset: int = 0
        self._screen_probe: dict[str, Any] = {"last_ms": 0, "turn_id": "", "digest": None, "changed": None, "hint": "", "dialog": ""}
        self._proc_probe: dict[str, Any] = {"last_ms": 0, "sig": None}
        self._last_incident_sig: tuple[Any, ...] | None = None
        self._open_incident: dict[str, Any] | None = None
        self._reconciled_dangling_incidents: bool = False
        self._logged_stall_turn_seq: int = 0

    def _transport_for(self, endpoint: Endpoint) -> Any:
        if self._transport is not None:
            return self._transport
        return transport_for(self.ctx, endpoint)

    def _pm_trust_dir(self, rec: Mapping[str, Any]) -> str:
        folders = project_folders(rec)
        candidates: list[Any] = [
            rec.get("repo"),
            folders[0]["path"] if folders else None,
            self.repo,
        ]
        if "folders" in rec and not folders:
            slug = registration_slug(rec) or self.slug
            if slug:
                candidates.append(self.ctx.home.project(slug).root)
        for cand in candidates:
            safe = safe_workspace_dir(cand)
            if safe:
                return safe
        return ""

    def _pm_agent_kind(
        self,
        rec: Mapping[str, Any],
        info: Mapping[str, Any] | None,
        ep: Endpoint | None,
    ) -> str:
        def _norm(raw: Any) -> str:
            val = str(raw or "").strip().lower()
            if val == "antigravity":
                return "agy"
            if val == "claude-code":
                return "claude"
            return val

        if isinstance(info, Mapping) and getattr(self.ctx, "agents", None) is not None:
            live_kind = _norm(self.ctx.agents.terminal_kind(info))
            if live_kind:
                return live_kind
        slug = registration_slug(rec) or self.slug
        if slug:
            seat = seat_snapshot(self.ctx, slug, rec)
            seat_kind = _norm(seat.get("kind"))
            if seat_kind:
                return seat_kind
        return _norm((ep.agent_kind if ep is not None else "") or rec.get("agent"))

    def _record_incident_row(self, state: Mapping[str, Any], inc: Mapping[str, Any]) -> None:
        if not self.repo:
            return
        ep = record_endpoint({"session": state.get("session")}) if isinstance(state.get("session"), Mapping) else None
        term = str((state.get("session") or {}).get("terminal") or state.get("terminal") or "")
        by = f"hc:{term}" if term and (ep is None or ep.runtime == "hc") else term
        Conversation(self.ctx, self.repo).record(
            "event",
            source="pm-incident",
            wake=False,
            by=by,
            key=str(inc.get("key") or ""),
            incident_id=str(inc.get("id") or ""),
            incident_class=str(inc.get("class") or ""),
            status=str(inc.get("status") or "open"),
            stage=int(inc.get("stage") or 0),
            step=str(inc.get("step_name") or ""),
            folded=bool(inc.get("folded")),
            reason=str(inc.get("reason") or ""),
            error=str(inc.get("error") or ""),
            suggested_profile=str(inc.get("suggested_profile") or ""),
            text=_format_incident_text(self.ctx, inc),
        )

    def _reconcile_dangling_incidents(self, state: Mapping[str, Any]) -> None:
        """Close any pre-existing open/recovering `pm-incident` rows in `conversation.jsonl` once the
        coordinator is healthy idle with no active incident (e.g. left behind after a crash or older code)."""
        if self._reconciled_dangling_incidents or not self.repo:
            return
        turn = state.get("turn") if isinstance(state.get("turn"), Mapping) else {}
        inc = state.get("incident")
        has_active_inc = isinstance(inc, Mapping) and str(inc.get("status") or "") in ("open", "recovering")
        if str(turn.get("phase") or "idle") != "idle" or str(turn.get("health") or "ok") != "ok" or has_active_inc:
            return
        self._reconciled_dangling_incidents = True
        latest_by_key: dict[str, Mapping[str, Any]] = {}
        for ev in Conversation(self.ctx, self.repo).events():
            if not isinstance(ev, Mapping):
                continue
            if ev.get("type") != "event" or (ev.get("source") != "pm-incident" and not ev.get("incident_id")):
                continue
            k = str(ev.get("key") or ev.get("incident_id") or "").strip()
            if k:
                latest_by_key[k] = ev
        for k, ev in latest_by_key.items():
            if str(ev.get("status") or "open") not in ("open", "recovering"):
                continue
            closed = {
                "key": k,
                "id": str(ev.get("incident_id") or ""),
                "class": str(ev.get("incident_class") or ev.get("class") or "W2"),
                "status": "resolved",
                "stage": int(ev.get("stage") or 0),
                "step_name": str(ev.get("step") or ""),
                "folded": True,
                "reason": str(ev.get("reason") or ""),
                "error": str(ev.get("error") or ""),
                "suggested_profile": str(ev.get("suggested_profile") or ""),
            }
            self._record_incident_row(state, closed)

    def _sync_incident_row(self, state: Mapping[str, Any]) -> None:
        inc = state.get("incident")
        cur_key = str(inc.get("key") or "") if isinstance(inc, Mapping) else ""
        if self._open_incident is not None and cur_key != str(self._open_incident.get("key") or ""):
            closed = {**self._open_incident, "status": "resolved", "folded": True}
            self._record_incident_row(state, closed)
            self._open_incident = None
            self._last_incident_sig = None
        self._reconcile_dangling_incidents(state)
        if not isinstance(inc, Mapping) or not cur_key:
            return
        status = str(inc.get("status") or "open")
        sig = (
            cur_key,
            str(inc.get("class") or ""),
            status,
            int(inc.get("stage") or 0),
            str(inc.get("step_name") or ""),
            bool(inc.get("folded")),
        )
        if sig == self._last_incident_sig:
            return
        self._last_incident_sig = sig
        self._record_incident_row(state, inc)
        self._open_incident = dict(inc) if status in ("open", "recovering") else None

    def _emit_incident_alert(self, inc_or_act: Mapping[str, Any], now_ms: int, detail: str = "") -> None:
        alert = {
            "kind": "recovery.notify_user",
            "class": str(inc_or_act.get("class") or ""),
            "incident_id": str(inc_or_act.get("incident_id") or inc_or_act.get("id") or ""),
            "reason": str(inc_or_act.get("reason") or ""),
            "error": str(inc_or_act.get("error") or ""),
            "suggested_profile": str(inc_or_act.get("suggested_profile") or ""),
            "detail": detail,
            "at_ms": now_ms,
        }
        for sink in tuple(getattr(self.ctx, "alert_sinks", ()) or ()):
            unfailing(sink, self.slug, self.repo, alert)

    def _requeue_batch_for_continue(
        self,
        act: Mapping[str, Any],
        state: Mapping[str, Any],
        ep: Endpoint | None,
        now_ms: int,
    ) -> bool:
        if not self.tracker.files.pm_mailbox.is_dir():
            return False
        mailbox = self.tracker.pm_mailbox
        batch_range = act.get("batch")
        cur_turn = state.get("turn") if isinstance(state.get("turn"), Mapping) else {}
        cur_phase = str(cur_turn.get("phase") or "idle")
        cur_tid = str(cur_turn.get("id") or "")
        cur_seq = int(cur_turn.get("seq") or 0)
        requeued = False
        for item in mailbox.active_items(("consumed", "typed", "accepted")):
            if item.envelope.kind != "event.batch":
                continue
            body = item.envelope.body if isinstance(item.envelope.body, Mapping) else {}
            if isinstance(batch_range, list) and len(batch_range) == 2:
                b_start, b_end = body.get("start"), body.get("end")
                if not (isinstance(b_start, int) and isinstance(b_end, int) and b_start == batch_range[0] and b_end >= batch_range[1]):
                    continue
            if item.state == "consumed" and cur_phase in ACTIVE_TURN_PHASES:
                active_refs = {r for r in (cur_tid, f"seq:{cur_seq}" if cur_seq > 0 else "") if r}
                if not item.bound_turn_id or item.bound_turn_id in active_refs or item.meta.get("turn_seq") == cur_seq:
                    continue
            if item.state == "accepted":
                requeued = True
                continue
            mailbox.transition(
                item.envelope.env_id,
                "accepted",
                now_ms=now_ms,
                attempts=item.attempts + 1,
                hold_reason="retry_after_interrupted",
                clear_intent=True,
                meta={**item.meta, "attempts_preincremented": True},
            )
            requeued = True
        if not requeued and isinstance(batch_range, list) and len(batch_range) == 2 and self.repo:
            b_start, b_end = int(batch_range[0]), int(batch_range[1])
            dlv = Delivery(self.ctx, self.repo, settle=0)
            _, _, items = dlv.pending_batch(offset=b_start, settle=False)
            items = [it for it in items if int(it.get("offset", b_start)) < b_end] or items
            if items:
                inc_id = str(act.get("incident_id") or "")
                stage = int(act.get("stage") or 0)
                attempt_num = max(2, int(act.get("attempt") or 1) + 1)
                new_id = new_env_id(now_ms)
                payload_text = dlv.batch_text(b_start, b_end, items, env_id=new_id)
                rec_env = Envelope(
                    env_id=new_id,
                    idempotency_key=f"batch:{self.slug}:{b_start}-{b_end}:w2:{inc_id}:{stage}",
                    schema_version=1,
                    created_ms=now_ms,
                    kind="event.batch",
                    sender=Principal.supervisor(self.slug),
                    recipient=LogicalAddress.pm(self.slug),
                    project=self.slug,
                    cause={"kind": "deliver_batch", "start": b_start, "end": b_end},
                    priority=P4_BATCH,
                    body={"text": payload_text, "start": b_start, "end": b_end},
                    require_reply=True,
                )
                enq_item, _ = mailbox.enqueue(
                    rec_env,
                    initial_state="accepted",
                    now_ms=now_ms,
                    target_endpoint_uid=ep.uid if ep is not None else "",
                    endpoint_epoch=int(ep.epoch or 1) if ep is not None else 1,
                )
                if enq_item.attempts < attempt_num:
                    mailbox.transition(
                        enq_item.envelope.env_id,
                        "accepted",
                        now_ms=now_ms,
                        attempts=attempt_num,
                        hold_reason="retry_after_silent",
                        meta={**enq_item.meta, "attempts_preincremented": True},
                    )
                requeued = True
        if requeued:
            self.tracker.sync_mailbox_projection(now_ms)
        return requeued

    def _requeue_submitted_for_retype(self, act: Mapping[str, Any], ep: Endpoint | None, now_ms: int) -> str:
        """Requeue typed-but-unstarted envelopes for W6 retry. Returns `'requeued'`, `'superseded'`, or `'failed'`."""
        if not self.tracker.files.pm_mailbox.is_dir():
            return "failed"
        mailbox = self.tracker.pm_mailbox
        msg_ids = {str(m) for m in (act.get("msg_ids") or []) if m}
        batch_range = act.get("batch")
        candidates = [
            it for it in mailbox.active_items(("typed",))
            if not ep or not it.target_endpoint_uid or it.target_endpoint_uid == ep.uid
        ]
        matched: list[MailboxItem] = []
        for it in candidates:
            body = it.envelope.body if isinstance(it.envelope.body, Mapping) else {}
            mid = str(body.get("msg_id") or "")
            if msg_ids and mid in msg_ids:
                matched.append(it)
            elif isinstance(batch_range, list) and len(batch_range) == 2 and [body.get("start"), body.get("end")] == batch_range:
                matched.append(it)
        if not matched and candidates:
            candidates.sort(key=lambda x: x.seq)
            matched = [candidates[-1]]
        if not matched:
            return "failed"
        requeued_any = False
        superseded_any = False
        for it in matched:
            stale = _stale_batch_reason(self.ctx, self.repo, it)
            if stale:
                mailbox.transition(
                    it.envelope.env_id,
                    "superseded",
                    now_ms=now_ms,
                    hold_reason=stale,
                    clear_intent=True,
                )
                body = it.envelope.body if isinstance(it.envelope.body, Mapping) else {}
                b_end = body.get("end")
                if self.repo and isinstance(b_end, int) and not isinstance(b_end, bool) and b_end > 0:
                    Delivery(self.ctx, self.repo).advance_delivered(b_end)
                superseded_any = True
                continue
            mailbox.transition(
                it.envelope.env_id,
                "accepted",
                now_ms=now_ms,
                hold_reason="retry_unstarted",
                clear_intent=True,
            )
            requeued_any = True
        self.tracker.sync_mailbox_projection(now_ms)
        if requeued_any:
            return "requeued"
        return "superseded" if superseded_any else "failed"

    def _execute_recovery_actions(
        self,
        rec: Mapping[str, Any],
        info: Mapping[str, Any] | None,
        ep: Endpoint | None,
        state: dict[str, Any],
        due_actions: list[dict[str, Any]],
        cfg: Any,
        now_ms: int,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        rec_actions = [a for a in due_actions if a.get("kind") == "recovery_action"]
        if not rec_actions:
            return state, due_actions
        term = ep.hc_target if ep is not None else str(rec.get("terminal") or "")
        transport = self._transport_for(ep) if ep is not None else None
        self.tracker.ensure_mailbox_migrated()
        mailbox = self.tracker.pm_mailbox
        owner_pid = os.getpid()

        for act in rec_actions:
            cls = str(act.get("class") or "")
            action = str(act.get("action") or "")
            inc_id = str(act.get("incident_id") or "")
            stage = int(act.get("stage") or 0)

            if cls == "W3":
                screen = self.ctx.hc.read(term) if term else ""
                if action == "notify_user" or act.get("auto") == "off":
                    api_err = is_non_dialog_api_error_screen(screen) if screen else None
                    if api_err is not None:
                        self.tracker.append_observation(
                            {
                                "src": "supervisor",
                                "kind": "recovery_result",
                                "t": now_ms,
                                "class": "W3",
                                "stage": stage,
                                "action": "notify_user",
                                "outcome": "api_error",
                                "error_kind": api_err["kind"],
                                "detail": api_err["summary"],
                            },
                            reduce_now=True,
                        )
                        continue
                    self.tracker.append_observation(
                        {
                            "src": "supervisor",
                            "kind": "recovery_result",
                            "t": now_ms,
                            "class": "W3",
                            "stage": stage,
                            "action": "notify_user",
                            "outcome": "notified",
                            "detail": str(act.get("dialog_kind") or ""),
                        },
                        reduce_now=True,
                    )
                    self._emit_incident_alert(act, now_ms, detail=str(act.get("dialog_kind") or "blocked"))
                    continue
                trust_dir = self._pm_trust_dir(rec)
                agent_kind = self._pm_agent_kind(rec, info, ep)
                pkind, keys = (
                    known_prompt_action(
                        screen,
                        allow_trust=bool(act.get("allow_trust", True) and trust_dir),
                        trust_dir=trust_dir or None,
                        agent_kind=agent_kind,
                        require_trust_dir=True,
                    )
                    if screen
                    else (None, None)
                )
                if keys and ep is not None and transport is not None:
                    if not mailbox.acquire_typist_lease(ep.uid, owner_pid, ttl_ms=10_000, now_ms=now_ms, owner=self._lease_owner):
                        continue
                    try:
                        if self.ctx.hc.read(term) != screen:
                            continue
                        ok = bool(transport.unblock_prompt(ep, keys))
                    finally:
                        mailbox.release_typist_lease(ep.uid, owner_pid, owner=self._lease_owner)
                    self.tracker.append_observation(
                        {
                            "src": "supervisor",
                            "kind": "recovery_result",
                            "t": now_ms,
                            "class": "W3",
                            "stage": stage,
                            "action": action,
                            "outcome": "unblocked" if ok else "failed",
                            "detail": str(pkind or ""),
                        },
                        reduce_now=True,
                    )
                else:
                    api_err = is_non_dialog_api_error_screen(screen) if screen else None
                    if api_err is not None:
                        self.tracker.append_observation(
                            {
                                "src": "supervisor",
                                "kind": "recovery_result",
                                "t": now_ms,
                                "class": "W3",
                                "stage": stage,
                                "action": action,
                                "outcome": "api_error",
                                "error_kind": api_err["kind"],
                                "detail": api_err["summary"],
                            },
                            reduce_now=True,
                        )
                        continue
                    dk = str(act.get("dialog_kind") or (classify_stuck_screen(screen).get("kind") if screen else "unknown"))
                    self.tracker.append_observation(
                        {
                            "src": "supervisor",
                            "kind": "recovery_result",
                            "t": now_ms,
                            "class": "W3",
                            "stage": stage,
                            "action": action,
                            "outcome": "unsafe_dialog",
                            "detail": dk,
                        },
                        reduce_now=True,
                    )
                    self._emit_incident_alert(act, now_ms, detail=dk)
                continue

            # All incident ladder actions (`W1`, `W2`, `W4`, `W5`, `W6`, `W7`):
            self.tracker.append_observation(
                {
                    "src": "supervisor",
                    "kind": "recovery_started",
                    "t": now_ms,
                    "incident_id": inc_id,
                    "class": cls,
                    "stage": stage,
                    "action": action,
                },
                reduce_now=True,
            )
            res_obs: dict[str, Any] = {
                "src": "supervisor",
                "kind": "recovery_result",
                "t": now_ms,
                "incident_id": inc_id,
                "class": cls,
                "stage": stage,
                "action": action,
                "outcome": "unknown",
                "detail": "",
            }

            if action == "classify_screen":
                screen = self.ctx.hc.read(term) if term else ""
                classified = classify_stuck_screen(screen) if screen else {"kind": "unknown", "summary": ""}
                trust_dir = self._pm_trust_dir(rec)
                agent_kind = self._pm_agent_kind(rec, info, ep)
                pkind, _ = (
                    known_prompt_action(
                        screen,
                        allow_trust=bool(cfg.recovery_allow_trust and trust_dir),
                        trust_dir=trust_dir or None,
                        agent_kind=agent_kind,
                        require_trust_dir=True,
                    )
                    if screen
                    else (None, None)
                )
                dk = str(classified.get("kind") or "unknown")
                has_draft = isinstance(info, Mapping) and bool(info.get("has_draft") or info.get("draft"))
                if pkind or dk in BLOCKING_PROMPT_KINDS:
                    res_obs["outcome"] = "dialog"
                    res_obs["dialog_kind"] = str(pkind or dk)
                    res_obs["detail"] = str(classified.get("summary") or "")
                elif dk in NON_DIALOG_ERROR_KINDS and is_non_dialog_api_error_screen(screen) is not None:
                    res_obs["outcome"] = "api_error"
                    res_obs["error_kind"] = dk
                    res_obs["detail"] = str(classified.get("summary") or "")
                elif cls in ("W5", "W6") and has_draft:
                    res_obs["outcome"] = "draft"
                    res_obs["detail"] = "unsent_draft"
                else:
                    res_obs["outcome"] = "no_dialog"
                    res_obs["detail"] = str(classified.get("summary") or "")

            elif action == "interrupt_tool":
                tool_pid = int(act.get("tool_pid") or 0)
                sig_name = str(act.get("signal") or "SIGINT")
                sig_num = int(getattr(signal, sig_name, getattr(signal, "SIGINT", 2)))
                agent_pid = ep.fg_pid if ep is not None else None
                if tool_pid > 1:
                    self.ctx.procs.signal_foreground_tool(tool_pid, sig_num, agent_pid=agent_pid)
                    alive = self.ctx.procs.is_tool_alive(tool_pid, agent_pid=agent_pid)
                    res_obs["outcome"] = "exited" if not alive else "sent"
                    res_obs["tool_alive"] = alive
                    res_obs["detail"] = sig_name
                else:
                    res_obs["outcome"] = "failed"
                    res_obs["tool_alive"] = False
                    res_obs["detail"] = "no_tool_pid"

            elif action == "interrupt_turn":
                if ep is not None and transport is not None:
                    if not mailbox.acquire_typist_lease(ep.uid, owner_pid, ttl_ms=10_000, now_ms=now_ms, owner=self._lease_owner):
                        continue
                    try:
                        int_res = transport.interrupt(ep, timeout_s=2.0)
                    finally:
                        mailbox.release_typist_lease(ep.uid, owner_pid, owner=self._lease_owner)
                    res_obs["outcome"] = str(int_res.status or "unknown")
                    res_obs["detail"] = str(int_res.detail or int_res.key_sent or "")
                else:
                    res_obs["outcome"] = "endpoint_gone"

            elif action == "nudge_enter":
                if ep is not None and transport is not None:
                    if not mailbox.acquire_typist_lease(ep.uid, owner_pid, ttl_ms=10_000, now_ms=now_ms, owner=self._lease_owner):
                        continue
                    try:
                        # A prompt that never started may sit in a terminal left cooked under the agent, where
                        # Enter only adds a newline: restore raw mode first (no-op when the terminal is fine).
                        healer = getattr(transport, "heal_tty", None)
                        healed = healer(ep) if callable(healer) else ""
                        ok = bool(transport.unblock_prompt(ep, ["enter"]))
                    finally:
                        mailbox.release_typist_lease(ep.uid, owner_pid, owner=self._lease_owner)
                    res_obs["outcome"] = "sent" if ok else "failed"
                    res_obs["detail"] = "tty_raw_restored+enter" if healed == "healed" else "enter"
                else:
                    res_obs["outcome"] = "endpoint_gone"

            elif action == "retype_submitted":
                retype_res = self._requeue_submitted_for_retype(act, ep, now_ms)
                res_obs["outcome"] = retype_res
                res_obs["detail"] = "already_handled" if retype_res == "superseded" else "retry_unstarted"

            elif action == "continue_turn":
                cause_kind = str(act.get("cause_kind") or "user")
                if cause_kind == "deliver":
                    if self._requeue_batch_for_continue(act, state, ep, now_ms):
                        res_obs["outcome"] = "queued"
                        res_obs["detail"] = "batch_requeued"
                    else:
                        res_obs["outcome"] = "failed"
                        res_obs["detail"] = "no_pending_batch"
                else:
                    act_mids = {str(m) for m in (act.get("msg_ids") or []) if m}
                    already_queued_user = bool(act_mids) and any(
                        it.envelope.kind == "chat.user"
                        and str((it.envelope.body or {}).get("msg_id") or "") in act_mids
                        and (ep is None or not it.target_endpoint_uid or it.target_endpoint_uid == ep.uid)
                        for it in mailbox.active_items(("accepted",))
                    )
                    input_state, _, _ = _unsubmitted_input_state(
                        self.ctx, mailbox, ep, info, term=term, state=state,
                    )
                    if already_queued_user:
                        res_obs["outcome"] = "queued"
                        res_obs["detail"] = "user_already_queued"
                    elif input_state == "unconsumed_prompt" and ep is not None and transport is not None:
                        # Our own unconsumed user prompt is still sitting in the composer: submit it cleanly
                        # with Enter instead of gluing `[from pm.py supervisor ...]` onto its tail.
                        if not mailbox.acquire_typist_lease(ep.uid, owner_pid, ttl_ms=10_000, now_ms=now_ms, owner=self._lease_owner):
                            continue
                        try:
                            healer = getattr(transport, "heal_tty", None)
                            healed = healer(ep) if callable(healer) else ""
                            ok = bool(transport.unblock_prompt(ep, ["enter"]))
                        finally:
                            mailbox.release_typist_lease(ep.uid, owner_pid, owner=self._lease_owner)
                        res_obs["outcome"] = "sent" if ok else "failed"
                        res_obs["detail"] = (
                            "tty_raw_restored+unsubmitted_input_enter"
                            if healed == "healed"
                            else "unsubmitted_input_enter"
                        )
                    elif input_state in ("draft", "input_text", "unconsumed_prompt"):
                        # Human draft or unrecognized unsubmitted text sits in the terminal composer: never concatenate
                        # `[from pm.py supervisor ...]` onto it; defer in `waiting_draft`.
                        res_obs["outcome"] = "draft"
                        res_obs["detail"] = "unsent_draft" if input_state == "draft" else "unsubmitted_input_text"
                    else:
                        # Clean composer OR stale TUI auto-refill (EndpointDriver clears the stale refill atomically
                        # under typist.lock immediately before typing `cmd.resume_turn`).
                        prompt_text = _format_continue_prompt(self.ctx, self.tracker, act, cfg)
                        env = Envelope(
                            env_id=new_env_id(now_ms),
                            idempotency_key=f"resume:{inc_id}:{stage}",
                            schema_version=1,
                            created_ms=now_ms,
                            kind="cmd.resume_turn",
                            sender=Principal.supervisor(self.slug),
                            recipient=LogicalAddress.pm(self.slug),
                            project=self.slug,
                            cause={
                                "kind": "recovery",
                                "original_cause": cause_kind,
                                "msg_ids": list(act.get("msg_ids") or []),
                                "incident_id": inc_id,
                            },
                            priority=P2_RESUME,
                            body={
                                "text": prompt_text,
                                "original_cause": cause_kind,
                                "msg_ids": list(act.get("msg_ids") or []),
                            },
                            require_reply=True,
                        )
                        mailbox.enqueue(
                            env,
                            initial_state="accepted",
                            now_ms=now_ms,
                            target_endpoint_uid=ep.uid if ep is not None else "",
                            endpoint_epoch=int(ep.epoch or 1) if ep is not None else 1,
                        )
                        self.tracker.sync_mailbox_projection(now_ms)
                        res_obs["outcome"] = "queued"
                        res_obs["detail"] = env.env_id

            elif action in ("restart_seat", "switch_profile"):
                profile = str(act.get("profile") or "").strip()
                force_rotate = True
                reason_text = f"recovery {cls}: {_incident_reason_text(self.ctx, act)}"
                ok = False
                if callable(self._rotate_fn):
                    try:
                        sig = inspect.signature(self._rotate_fn)
                        has_force = "force" in sig.parameters or any(
                            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                        )
                        kw_rot: dict[str, Any] = {"repo": self.repo, "reason": reason_text, "profile": profile or None}
                        if has_force:
                            kw_rot["force"] = force_rotate
                        res_rot = self._rotate_fn(**kw_rot)
                        ok = res_rot is not False
                    except Exception as exc:  # noqa: BLE001
                        res_obs["detail"] = str(exc)[:160]
                        ok = False
                else:
                    args = ["rotate", "--repo", self.repo, "--reason", reason_text]
                    if profile:
                        args.extend(["--profile", profile])
                    if force_rotate:
                        args.append("--force")
                    proc = self.ctx.procs.spawn_pm(
                        args,
                        env=supervisor_env(self.ctx.env),
                        cwd=self.ctx.home.root if self.ctx.home.root.is_dir() else None,
                    )
                    ok = proc is not None
                res_obs["outcome"] = "started" if ok else "failed"
                if not res_obs["detail"]:
                    res_obs["detail"] = profile or reason_text

            elif action == "notify_user":
                res_obs["outcome"] = "notified"
                res_obs["detail"] = str(act.get("suggested_profile") or act.get("error") or act.get("reason") or "")
                self._emit_incident_alert(act, now_ms, detail=res_obs["detail"])

            self.tracker.append_observation(res_obs, reduce_now=True)

        state, due_actions = self.tracker.sync_journal(tick_now=True, cfg=cfg)
        self._sync_incident_row(state)
        return state, due_actions

    def observe_and_reduce(
        self,
        rec: Mapping[str, Any],
        info: Mapping[str, Any],
    ) -> tuple[dict[str, Any], float | None]:
        """Sample terminal/transcript/screen/process signals with §3.2 throttling, append journal
        observations, touch `pm-turn.beat`, and return `(reduced_state, next_due_seconds)`."""
        now_s = float(self.ctx.clock.time())
        now_ms = int(now_s * 1000)
        touch_heartbeat(
            self.tracker.files.pm_turn_beat,
            now_s,
            min_interval_s=HEARTBEAT_INTERVAL_S * 0.8,
        )

        ep = _endpoint_with_live(rec, info)
        term = ep.hc_target if ep is not None else str(rec.get("terminal") or "")
        t_state, a_state, s_msg, s_ms, hc_turn, reported = _status_parts(info)
        fg_pid = ep.fg_pid if ep is not None else None
        agent_kind = (ep.agent_kind if ep is not None else "") or str(rec.get("agent") or "").strip().lower()

        seat_starting = rotation_waiting(self.tracker.files, self.ctx.clock.time())
        has_unanswered = bool(
            t_state in ("exited", "finished", "removed", "offline")
            and self.tracker.files.pm_mailbox.is_dir()
            and self.tracker.pm_mailbox.unanswered_user_items()
        )
        hc_sig = (
            ep.uid if ep else term,
            fg_pid,
            ep.epoch if ep else 1,
            t_state,
            a_state,
            s_msg,
            s_ms,
            hc_turn,
            reported,
            seat_starting,
            has_unanswered,
        )
        if hc_sig != self._last_hc_sig:
            obs_status = a_state
            obs_status_msg = s_msg
            if t_state == "live" and a_state == "blocked" and term:
                blocked_screen = ""
                with contextlib.suppress(Exception):
                    blocked_screen = self.ctx.hc.read(term) or ""
                api_err = is_non_dialog_api_error_screen(blocked_screen) if blocked_screen else None
                if api_err is not None:
                    obs_status = "error"
                    obs_status_msg = api_err["summary"] or s_msg
            obs_hc: dict[str, Any] = {
                "src": "supervisor",
                "kind": "hc_state",
                "t": now_ms,
                "state": t_state,
                "status": obs_status,
                "status_msg": obs_status_msg,
                "status_ms": s_ms,
                "turn": hc_turn,
                "reported": reported,
                "seat_starting": seat_starting,
            }
            if t_state in ("exited", "finished", "removed", "offline"):
                obs_hc["has_unanswered"] = has_unanswered
            if ep is not None:
                obs_hc["endpoint"] = ep.to_dict()
            # T4 pre-check: if terminal reports `working` while snapshot is `idle` (no active turn),
            # check process tree for background shells so T4 does not open a spurious turn.
            if t_state == "live" and a_state == "working":
                cur_snap = self.tracker.read()
                if cur_snap.get("phase") == "idle":
                    bg_cmds = self.ctx.procs.background_work(info)
                    if bg_cmds:
                        obs_hc["bg_only"] = True
                        obs_hc["bg_count"] = len(bg_cmds)
                        obs_hc["bg_commands"] = list(bg_cmds)
            self.tracker.append_observation(obs_hc, reduce_now=False)
            self._last_hc_sig = hc_sig

        # Non-agy adapters: incrementally tail transcript into step observations.
        # (`agy` transcripts are synced by AgyTranscriptWatcher, which also feeds the journal.)
        adapter = adapter_for(agent_kind)
        if adapter.kind != "agy":
            tpath = adapter.transcript_path(
                rec,
                self.tracker.files,
                claude_projects=getattr(self.ctx.agents, "claude_projects", None),
                codex_sessions=getattr(self.ctx, "codex_sessions", None),
            )
            if tpath is not None:
                tpath_str = str(tpath)
                if tpath_str != self._transcript_path:
                    self._transcript_path = tpath_str
                    # Seed at EOF on first attach to an existing transcript so historical turns aren't replayed.
                    try:
                        self._transcript_offset = tpath.stat().st_size
                    except OSError:
                        self._transcript_offset = 0
                step_obs, new_off = adapter.steps(tpath, self._transcript_offset)
                self._transcript_offset = new_off
                for item in step_obs:
                    self.tracker.append_observation(item, reduce_now=False)

        cfg = self.tracker.turn_config()
        state, due_actions = self.tracker.sync_journal(tick_now=True, cfg=cfg)
        turn = state.get("turn") or {}
        phase = str(turn.get("phase") or "idle")
        health = str(turn.get("health") or "ok")

        appended_probe = probe_pty_and_proc_signals(
            self.ctx, term=term, info=info, adapter=adapter, turn=turn, cfg=cfg, now_ms=now_ms,
            sc_state=self._screen_probe, pr_state=self._proc_probe,
            emit=lambda obs: self.tracker.append_observation(obs, reduce_now=False),
            proc_phases=("tool",), a_state=a_state,
        )

        if appended_probe:
            state, due_actions = self.tracker.sync_journal(tick_now=True, cfg=cfg)
            turn = state.get("turn") or {}
            phase = str(turn.get("phase") or "idle")
            health = str(turn.get("health") or "ok")

        if health == "stalled":
            cur_seq = int(turn.get("seq") or 0)
            if cur_seq > 0 and self._logged_stall_turn_seq < cur_seq:
                idle_ms = max(0, now_ms - int(turn.get("last_progress_ms") or turn.get("started_ms") or now_ms))
                detail = str((turn.get("activity") or {}).get("summary") or turn.get("health_reason") or "").strip()
                self.tracker.log_stall_diagnostic(term, cur_seq, idle_ms, detail)
                self._logged_stall_turn_seq = cur_seq

        self._sync_incident_row(state)
        if due_actions:
            state, due_actions = self._execute_recovery_actions(rec, info, ep, state, due_actions, cfg, now_ms)
            turn = state.get("turn") or {}
            phase = str(turn.get("phase") or "idle")
            health = str(turn.get("health") or "ok")

        heartbeat_due = max(0.5, min(HEARTBEAT_INTERVAL_S, (cfg.heartbeat_stale_ms / 1000.0) / 3.0))
        inc_now = state.get("incident")
        inc_due_s: float | None = None
        if isinstance(inc_now, Mapping) and inc_now.get("status") in ("open", "recovering"):
            nd_ms = int(inc_now.get("next_due_ms") or 0)
            if nd_ms > 0:
                inc_due_s = max(0.5, (nd_ms - now_ms) / 1000.0)
        if phase in ACTIVE_TURN_PHASES or phase == "recovering":
            if health == "suspect" or any(a.get("interval_ms") == 1_000 for a in due_actions):
                base_due = min(1.0, heartbeat_due)
                return state, min(base_due, inc_due_s) if inc_due_s is not None else base_due
            active_due = max(0.5, min(5.0, (cfg.heartbeat_stale_ms / 1000.0) / 2.0))
            return state, min(active_due, inc_due_s) if inc_due_s is not None else active_due
        return state, inc_due_s


WAIT_DRAFT_FLAG_MS = 5_000
# A typist lease outlives the longest send it covers (async `hc send` is killed at 70 s) and is renewed on every
# driver pass while that send is in flight; a holder that dies stops renewing and the lease lapses on its own.
TYPIST_LEASE_TTL_MS = 75_000


class EndpointDriver:
    """Single-typist endpoint delivery loop (`typist.lock`, C3 intent reconciliation, non-blocking async send, G4/G5)."""

    def __init__(
        self,
        ctx: Context,
        repo: str | Path,
        *,
        transport: Any = None,
        router: Router | None = None,
    ) -> None:
        self.ctx = ctx
        self.repo = str(repo)
        self.slug = project_slug(self.repo) if self.repo else "project"
        self.tracker = TurnTracker(ctx, self.repo or self.slug)
        self._transport = transport
        self._router = router if router is not None else Router()
        self._active: dict[str, tuple[MailboxItem, AsyncDeliverHandle, Endpoint, int, int, Any, dict[str, Any]]] = {}
        # Lease owner token of this driver: unique per driver, so an in-process `deliver_under_typist_lock`
        # (same pid) is still excluded while this driver's send is in flight.
        self._lease_owner = f"{os.getpid()}:driver:{os.urandom(4).hex()}"
        # Per-endpoint composer-clear tracking so we clear a zero-output TUI auto-refill at most once per turn
        # and never send consecutive `ctrl+c` keys within `_COMPOSER_CLEAR_COOLDOWN_MS`.
        self._cleared_refill_seq: dict[str, int] = {}
        self._last_clear_ms: dict[str, int] = {}

    def _clear_stale_composer_draft(
        self,
        ep: Endpoint,
        transport: Any,
        info: Mapping[str, Any] | None,
        *,
        now_ms: int,
        refill_seq: int = 0,
    ) -> bool:
        """Clear a stale auto-refilled composer draft once per turn, respecting the `ctrl+c` cooldown."""
        if transport is None:
            return False
        keys = _composer_clear_keys(ep, info)
        if not keys:
            return False
        last_ms = int(self._last_clear_ms.get(ep.uid) or 0)
        if "ctrl+c" in keys and last_ms > 0 and (now_ms - last_ms) < _COMPOSER_CLEAR_COOLDOWN_MS:
            return False
        healer = getattr(transport, "heal_tty", None)
        if callable(healer):
            healer(ep)
        ok = bool(transport.unblock_prompt(ep, list(keys)))
        if ok:
            self._last_clear_ms[ep.uid] = now_ms
            if refill_seq > 0:
                self._cleared_refill_seq[ep.uid] = refill_seq
        return ok

    def has_inflight(self) -> bool:
        """True while an async send started by this driver has not settled (its lease must keep being renewed)."""
        return bool(self._active)

    def cancel_stale_sends(self, current: Endpoint | None) -> bool:
        """Retire our outstanding hc send before a different session can use its mailbox/lease."""
        for uid, (pending, handle, old, _, _, _, _) in list(self._active.items()):
            if current is not None and (uid, old.epoch) == (current.uid, current.epoch):
                continue
            handle.cancel()
            if handle.poll() is None:
                return False
            mailbox = self.tracker.pm_mailbox
            # A result obtained after losing ownership cannot confirm delivery in the replacement session.
            # Only clear our own unresolved intent: hooks or another typist may already have advanced it.
            if pending.intent:
                mailbox.clear_intent(pending.envelope.env_id, expected_intent=pending.intent)
            self._active.pop(uid)
            mailbox.release_typist_lease(uid, os.getpid(), owner=self._lease_owner)
        return True

    def _transport_for(self, endpoint: Endpoint) -> Any:
        if self._transport is not None:
            return self._transport
        return transport_for(self.ctx, endpoint)

    def _settle_deliver_outcome(
        self,
        mailbox: MailboxStore,
        item: MailboxItem,
        endpoint: Endpoint,
        outcome: DeliverOutcome,
        *,
        attempt: int,
        now_ms: int,
        on_typed: Any = None,
        extra_meta: Mapping[str, Any] | None = None,
    ) -> DeliverOutcome:
        env_id = item.envelope.env_id
        if outcome.status == "typed":
            body = item.envelope.body if isinstance(item.envelope.body, Mapping) else {}
            env_cause = item.envelope.cause if isinstance(item.envelope.cause, Mapping) else {}
            msg_id = str(body.get("msg_id") or "")
            if item.envelope.kind == "chat.user":
                cause = "user"
            elif item.envelope.kind == "cmd.resume_turn":
                cause = str(body.get("original_cause") or env_cause.get("original_cause") or "user")
            else:
                cause = "deliver"
            raw_mids = body.get("msg_ids") or env_cause.get("msg_ids") or []
            all_msg_ids = [str(m) for m in raw_mids if m]
            if msg_id and msg_id not in all_msg_ids:
                all_msg_ids.append(msg_id)
            cur = mailbox.get(env_id)
            if cur is None or cur.state != "accepted":
                # While `hc send` was in flight the hook already took the input (`consumed`/`answered`) or a wider
                # batch superseded it: keep that later state (`consumed -> typed` is illegal), only drop the
                # attempt's intent/hold. The hook already opened the turn, so no `send_submitted` here.
                if cur is not None and not cur.is_terminal():
                    mailbox.update_hold_reason(env_id, "", now_ms=now_ms, clear_intent=True)
                if callable(on_typed) and cur is not None:
                    on_typed(cur, outcome)
                return outcome
            final_meta = typed_meta(cur, outcome)
            if extra_meta:
                final_meta.update(extra_meta)
            typed_item = mailbox.transition(
                env_id,
                "typed",
                from_states=("accepted",),
                now_ms=now_ms,
                attempts=attempt,
                endpoint_epoch=int(endpoint.epoch or 1),
                target_endpoint_uid=endpoint.uid,
                hold_reason="",
                clear_intent=True,
                meta=final_meta,
            )
            if typed_item.state != "typed":
                if callable(on_typed):
                    on_typed(typed_item, outcome)
                return outcome
            typed_item = close_if_no_reply(mailbox, typed_item, outcome, now_ms)
            obs: dict[str, Any] = {
                "src": "supervisor",
                "kind": "send_submitted",
                "t": now_ms,
                "terminal": endpoint.terminal,
                "agent_kind": endpoint.agent_kind,
                "cause": cause,
                "msg_ids": all_msg_ids,
                "hc_turn": int(outcome.observed_turn or 0),
                "started": bool(outcome.started_turn is not False),
                "endpoint": endpoint.to_dict(),
            }
            batch = (int(body["start"]), int(body["end"])) if ("start" in body and "end" in body) else None
            if batch:
                obs["batch"] = list(batch)
            self.tracker.append_observation(obs, reduce_now=True)
            if callable(on_typed):
                on_typed(typed_item, outcome)
            return outcome

        if outcome.status == "timeout_uncertain":
            # Keep C3 intent intact so the next tick checks turn/status_ms progression before retrying.
            mailbox.update_hold_reason(env_id, "timeout_uncertain", now_ms=now_ms, clear_intent=False)
            return outcome

        reason_map = {
            "status_mismatch": "pm_working",
            "blocked_prompt": "blocked_prompt",
            "endpoint_gone": "endpoint_gone",
            "partitioned": "machine_disconnected",
            "rejected": outcome.detail or "rejected",
        }
        reason = reason_map.get(outcome.status, outcome.status)
        mailbox.update_hold_reason(env_id, reason, now_ms=now_ms, clear_intent=True)
        return outcome

    def _reconcile_stale_intents(
        self,
        mailbox: MailboxStore,
        endpoint: Endpoint,
        info: Mapping[str, Any] | None,
        *,
        now_ms: int,
    ) -> None:
        _, a_state, _, cur_sms, cur_turn, _ = _status_parts(info)
        for item in mailbox.active_items(("accepted",)):
            intent = item.intent
            if not isinstance(intent, Mapping):
                continue
            intent_uid = str(intent.get("endpoint_uid") or "")
            if intent_uid and intent_uid != endpoint.uid:
                continue
            pre_turn = int(intent.get("pre_turn") or 0)
            pre_sms = int(intent.get("pre_status_ms") or 0)
            # Older mailbox snapshots stored the epoch on the item, before it was included in each intent.
            intent_epoch = int(intent.get("endpoint_epoch") or item.endpoint_epoch or 0)
            advanced = intent_uid == endpoint.uid and intent_epoch == endpoint.epoch and (
                (pre_turn > 0 and cur_turn > pre_turn) or (pre_sms > 0 and cur_sms > pre_sms and a_state == "working")
            )
            if advanced:
                mailbox.transition(
                    item.envelope.env_id,
                    "typed",
                    from_states=("accepted",),
                    now_ms=now_ms,
                    attempts=int(intent.get("attempt") or item.next_attempt()),
                    endpoint_epoch=int(endpoint.epoch or 1),
                    target_endpoint_uid=endpoint.uid,
                    hold_reason="",
                    clear_intent=True,
                    meta={**item.meta, "attempts_preincremented": False},
                )
            else:
                mailbox.clear_intent(item.envelope.env_id, now_ms=now_ms)

    def _reap_stale_typed_batches(
        self,
        mailbox: MailboxStore,
        endpoint: Endpoint,
        state: Mapping[str, Any],
        *,
        now_ms: int,
    ) -> None:
        """Retire orphaned `typed` `event.batch` items once the coordinator is idle and later turns/batches moved past them."""
        if not self.repo:
            return
        typed_batches = [
            it for it in mailbox.active_items(("typed",))
            if it.envelope.kind == "event.batch"
            and (not it.target_endpoint_uid or it.target_endpoint_uid == endpoint.uid)
        ]
        if not typed_batches:
            return
        turn_cur = state.get("turn") if isinstance(state.get("turn"), Mapping) else {}
        phase_cur = str(turn_cur.get("phase") or state.get("phase") or "idle")
        if phase_cur != "idle" or incident_holds_batch(state):
            return
        lt = state.get("last_turn") if isinstance(state.get("last_turn"), Mapping) else {}
        lt_ended = int(lt.get("ended_ms") or 0)
        dlv = Delivery(self.ctx, self.repo, settle=0)
        received_ranges: list[tuple[int, int]] | None = None
        for item in typed_batches:
            body = item.envelope.body if isinstance(item.envelope.body, Mapping) else {}
            b_start, b_end = body.get("start"), body.get("end")
            if not (
                isinstance(b_start, int) and not isinstance(b_start, bool)
                and isinstance(b_end, int) and not isinstance(b_end, bool)
                and 0 <= b_start < b_end
            ):
                continue
            typed_ms = int(item.typed_ms or item.updated_ms or 0)
            stale = _stale_batch_reason(self.ctx, self.repo, item)
            if stale == "events_superseded" and not (
                lt_ended > typed_ms or (typed_ms > 0 and now_ms - typed_ms >= 30_000)
            ):
                stale = ""
            if not stale and lt_ended > typed_ms:
                if received_ranges is None:
                    received_ranges = dlv.received_ranges()
                if any(r_start >= b_end for r_start, _ in received_ranges):
                    stale = "superseded_by_later_batch"
            if not stale:
                continue
            mailbox.transition(
                item.envelope.env_id,
                "superseded",
                now_ms=now_ms,
                hold_reason=stale,
                clear_intent=True,
            )
            dlv.advance_delivered(b_end)

    def _check_undelivered_alerts(
        self,
        mailbox: MailboxStore,
        now_ms: int,
        on_undelivered_alert: Any = None,
    ) -> None:
        for item in mailbox.active_items(("accepted",)):
            if item.meta.get("undelivered_alerted"):
                continue
            threshold = UNDELIVERED_P1_P3_ALERT_MS if item.envelope.priority <= 3 else UNDELIVERED_P4_ALERT_MS
            age_ms = max(0, now_ms - int(item.accepted_ms or item.envelope.created_ms or now_ms))
            if age_ms < threshold:
                continue
            alert_env = Envelope(
                env_id=new_env_id(now_ms),
                idempotency_key=f"alert_undelivered:{item.envelope.env_id}",
                schema_version=1,
                created_ms=now_ms,
                kind="alert.undelivered",
                sender=Principal.supervisor(self.slug),
                recipient=LogicalAddress.ui(self.slug),
                project=self.slug,
                cause={"kind": "undelivered_sla", "env_id": item.envelope.env_id},
                priority=item.envelope.priority,
                body={
                    "env_id": item.envelope.env_id,
                    "wait_seconds": int(age_ms // 1000),
                    "reason": item.hold_reason or item.last_error or "queued",
                },
            )
            decision = self._router.route(alert_env, RoutingSnapshot(project=self.slug, now_ms=now_ms))
            self.tracker.append_observation(
                {
                    "src": "supervisor",
                    "kind": "undelivered_alert",
                    "t": now_ms,
                    "env_id": item.envelope.env_id,
                    "wait_seconds": int(age_ms // 1000),
                    "targets": list(decision.targets),
                },
                reduce_now=False,
            )
            if callable(on_undelivered_alert):
                # A human channel that fails (Discord down) never keeps this alert from being marked sent.
                unfailing(on_undelivered_alert, item, alert_env, decision)
            new_meta = dict(item.meta)
            new_meta["undelivered_alerted"] = True
            new_meta["undelivered_alert"] = {
                "at_ms": now_ms,
                "wait_seconds": int(age_ms // 1000),
                "reason": item.hold_reason or item.last_error or "queued",
                "targets": list(decision.targets),
            }
            mailbox.transition(item.envelope.env_id, item.state, now_ms=now_ms, meta=new_meta)

    def drive_pm_endpoint(
        self,
        rec: Mapping[str, Any],
        info: Mapping[str, Any] | None,
        *,
        held: bool = False,
        ep_snap_override: EndpointSnapshot | None = None,
        on_typed: Any = None,
        on_undelivered_alert: Any = None,
        passive_piggyback: tuple[int, int, str] | None = None,
    ) -> tuple[DeliverOutcome | None, float | None]:
        """Run one non-blocking single-typist pass on the project's PM endpoint."""
        rotation_hold = ep_snap_override.rotation_hold if ep_snap_override else ""
        if ep_snap_override is None:
            rotation = Rotation(self.ctx, registration_slug(rec) or self.slug, rec.get("repo") or self.repo)
            rotation_hold = rotation.reconcile()
            if rotation_hold == "changed":
                return None, 0
        now_ms = int(float(self.ctx.clock.time()) * 1000)
        self.tracker.ensure_mailbox_migrated()
        mailbox = self.tracker.pm_mailbox

        ep = _endpoint_with_live(rec, info)
        if ep is None:
            raw_term = str(rec.get("terminal") or rec.get("pane") or "").strip()
            ep = parse_legacy_endpoint(raw_term, runtime_hint="hc") if raw_term else None
        if ep is None:
            self.tracker.sync_mailbox_projection(now_ms)
            return None, None

        # G4: automatically re-queue any typed-but-unconsumed envelopes from an older session epoch.
        mailbox.requeue_unconsumed_on_epoch_change(int(ep.epoch or 1), now_ms=now_ms, endpoint_uid=ep.uid)

        # Single typist: the lease covers the whole send, from the intent until the async `hc send` settles, not
        # just this pass. Take it, or renew it while our own send is still in flight; release it (in `finally`)
        # only once nothing of ours is in flight, so `deliver_under_typist_lock` (notify, still_running, the seat
        # opening prompt) can never type into the terminal while `hc send` still waits on it.
        owner_pid = os.getpid()
        have_lease = mailbox.acquire_typist_lease(
            ep.uid, owner_pid, ttl_ms=TYPIST_LEASE_TTL_MS, now_ms=now_ms, owner=self._lease_owner
        )
        active_entry = self._active.get(ep.uid)
        if active_entry is None and not have_lease:
            return None, 0.5

        try:
            if active_entry is not None:
                # Our own send is in flight: poll it (even if the lease could not be renewed, settling types nothing).
                pending_item, handle, act_ep, started_ms, attempt, act_on_typed, act_extra_meta = active_entry
                act_env_id = pending_item.envelope.env_id
                outcome = handle.poll()
                if outcome is None:
                    if (now_ms - started_ms) >= WAIT_DRAFT_FLAG_MS:
                        mailbox.update_hold_reason(act_env_id, "waiting_quiet_or_draft", now_ms=now_ms)
                    self.tracker.sync_mailbox_projection(now_ms)
                    return None, 0.5
                self._active.pop(ep.uid, None)
                item = mailbox.get(act_env_id)
                if item is not None:
                    # Report to this pass's caller: the callback stored when the send started belongs to a pass
                    # that already returned (its collector is gone), so the deliverer would never see the typed batch.
                    now_ms = now_ms_of(self.ctx)
                    settled = self._settle_deliver_outcome(
                        mailbox, item, act_ep, outcome, attempt=attempt, now_ms=now_ms,
                        on_typed=on_typed if callable(on_typed) else act_on_typed,
                        extra_meta=act_extra_meta,
                    )
                    self.tracker.sync_mailbox_projection(now_ms)
                    if settled.status == "typed":
                        return settled, 0
                    return settled, None
                if not have_lease:
                    return None, 0.5

            if not rotation_hold:
                self._reconcile_stale_intents(mailbox, ep, info, now_ms=now_ms)
            self._check_undelivered_alerts(mailbox, now_ms, on_undelivered_alert=on_undelivered_alert)
            st_cur = self.tracker.read()
            if not rotation_hold:
                self._reap_stale_typed_batches(mailbox, ep, st_cur, now_ms=now_ms)

            pending = mailbox.pending_for_endpoint(ep.uid)
            if not pending:
                self.tracker.sync_mailbox_projection(now_ms)
                return None, None

            t_state, a_state, s_msg, cur_sms, cur_turn, reported = _status_parts(info)
            phase_cur = str((st_cur.get("turn") or {}).get("phase") or st_cur.get("phase") or "")
            if phase_cur == "working" and isinstance(st_cur.get("activity"), Mapping) and st_cur["activity"].get("kind") == "recovering":
                phase_cur = "recovering"
            last_stopped: bool | None = True if phase_cur == "idle" else (False if phase_cur in ("working", "stalled") else None)
            transport = self._transport_for(ep)
            if ep_snap_override is not None:
                ep_snap = ep_snap_override
            else:
                if isinstance(transport, (LocalHcTransport, RemoteHcTransport)):
                    caps = transport.capabilities(ep, pre_info=info)
                else:
                    caps = transport.capabilities(ep)
                can_report = bool(reported and caps.can_report_status)
                ep_snap = EndpointSnapshot(
                    endpoint=ep,
                    live_state=t_state or "live",
                    agent_state=a_state,
                    status_msg=s_msg,
                    can_report_status=can_report,
                    can_interrupt=caps.can_interrupt,
                    link_state="connected" if t_state == "live" else "disconnected",
                    turn_phase=phase_cur,
                    last_turn_stopped=last_stopped,
                    seat_starting=rotation_hold == "starting",
                    rotation_hold=rotation_hold,
                    recovery_hold=incident_holds_batch(st_cur),
                    blocking_dialog=(a_state == "blocked"),
                    has_draft=bool(isinstance(info, Mapping) and (info.get("has_draft") or info.get("draft"))),
                )

            tasks_map = {}
            read_tasks = getattr(self.ctx.store, "tasks_readonly", self.ctx.store.tasks)
            for raw_t in read_tasks():
                if isinstance(raw_t, dict) and raw_t.get("id"):
                    tasks_map[str(raw_t["id"])] = raw_t

            snap = RoutingSnapshot(
                project=self.slug,
                now_ms=now_ms,
                endpoints={f"pm://{self.slug}": ep},
                endpoint_states={f"pm://{self.slug}": ep_snap},
                tasks=tasks_map,
            )

            for item in pending:
                if item.envelope.kind == "event.batch":
                    stale = _stale_batch_reason(self.ctx, self.repo, item)
                    if stale:
                        mailbox.transition(
                            item.envelope.env_id,
                            "superseded",
                            now_ms=now_ms,
                            hold_reason=stale,
                            clear_intent=True,
                        )
                        sb = item.envelope.body if isinstance(item.envelope.body, Mapping) else {}
                        b_end = sb.get("end")
                        if self.repo and isinstance(b_end, int) and not isinstance(b_end, bool) and b_end > 0:
                            Delivery(self.ctx, self.repo).advance_delivered(b_end)
                        continue
                if held and item.envelope.kind == "event.batch":
                    mailbox.update_hold_reason(item.envelope.env_id, "held", now_ms=now_ms)
                    continue
                dec = self._router.route(item.envelope, snap)
                if dec.action == "drop_duplicate":
                    mailbox.transition(item.envelope.env_id, "superseded", now_ms=now_ms, hold_reason=dec.hold_reason)
                    continue
                if dec.action == "hold":
                    mailbox.update_hold_reason(item.envelope.env_id, dec.hold_reason, now_ms=now_ms)
                    continue
                if dec.action != "deliver":
                    continue

                if item.envelope.kind in ("cmd.resume_turn", "chat.user", "event.batch"):
                    term_for_probe = ep.hc_target if ep.runtime == "hc" else ""
                    input_state, unconsumed_users, (refill_flag, refill_seq) = _unsubmitted_input_state(
                        self.ctx, mailbox, ep, info, term=term_for_probe, state=st_cur,
                    )
                    if item.envelope.kind == "cmd.resume_turn":
                        if input_state in ("draft", "input_text", "unconsumed_prompt"):
                            mailbox.update_hold_reason(item.envelope.env_id, "waiting_draft", now_ms=now_ms)
                            continue
                        if input_state == "stale_refill" or (
                            input_state == ""
                            and refill_flag
                            and refill_seq != int(self._cleared_refill_seq.get(ep.uid) or 0)
                        ):
                            self._clear_stale_composer_draft(
                                ep, transport, info, now_ms=now_ms, refill_seq=refill_seq,
                            )
                    elif item.envelope.kind == "chat.user":
                        if input_state == "stale_refill" or (
                            refill_flag
                            and input_state == ""
                            and refill_seq != int(self._cleared_refill_seq.get(ep.uid) or 0)
                        ):
                            self._clear_stale_composer_draft(
                                ep, transport, info, now_ms=now_ms, refill_seq=refill_seq,
                            )
                        elif input_state == "unconsumed_prompt" and unconsumed_users:
                            prev_item = unconsumed_users[-1]
                            nudged_at = int(prev_item.meta.get("nudged_before_next") or 0)
                            if not nudged_at:
                                healer = getattr(transport, "heal_tty", None)
                                if callable(healer):
                                    healer(ep)
                                transport.unblock_prompt(ep, ["enter"])
                                mailbox.transition(
                                    prev_item.envelope.env_id,
                                    prev_item.state,
                                    now_ms=now_ms,
                                    meta={**prev_item.meta, "nudged_before_next": now_ms},
                                )
                                mailbox.update_hold_reason(item.envelope.env_id, "waiting_prev_submit", now_ms=now_ms)
                                self.tracker.sync_mailbox_projection(now_ms)
                                return None, 0.5
                            if (now_ms - nudged_at) < 5_000:
                                mailbox.update_hold_reason(item.envelope.env_id, "waiting_prev_submit", now_ms=now_ms)
                                self.tracker.sync_mailbox_projection(now_ms)
                                return None, 0.5
                    elif item.envelope.kind == "event.batch" and input_state == "stale_refill":
                        self._clear_stale_composer_draft(
                            ep, transport, info, now_ms=now_ms, refill_seq=refill_seq,
                        )

                attempt = item.next_attempt()
                retry_note = f"retry #{attempt}" if attempt > 1 else ""
                occ_hint = ""
                if item.envelope.kind == "event.batch":
                    hint_line = attach_occupation_hint(self.ctx, self.tracker, "")
                    if hint_line:
                        occ_hint = hint_line

                pending_item = mailbox.record_intent(
                    item.envelope.env_id,
                    user_anchor=uses_user_anchor(item.envelope),
                    pre_turn=cur_turn,
                    pre_status_ms=cur_sms,
                    pre_working=(a_state == "working"),
                    attempt=attempt,
                    endpoint_uid=ep.uid,
                    endpoint_epoch=ep.epoch,
                    now_ms=now_ms,
                )

                kw: dict[str, Any] = {
                    "if_idle": bool(dec.if_idle_only and a_state not in ("done", "error")),
                    "timeout_s": PM_SEND_TIMEOUT_S,
                }
                pb_meta: dict[str, Any] = {}
                attach_pb = (
                    passive_piggyback is not None
                    and item.envelope.kind in ("chat.user", "event.timer", "event.approval")
                    and ep.agent_kind not in HOOKED_KINDS
                    and (
                        item.envelope.kind != "chat.user"
                        or not is_slash_command(str((item.envelope.body or {}).get("text") or ""))
                    )
                    and isinstance(transport, (LocalHcTransport, RemoteHcTransport))
                )
                if isinstance(transport, (LocalHcTransport, RemoteHcTransport)):
                    kw["occupation_hint"] = occ_hint
                    kw["retry_note"] = retry_note
                    kw["pre_info"] = info
                    if attach_pb and passive_piggyback is not None:
                        kw["piggyback"] = passive_piggyback[2]
                        pb_meta = {
                            "piggyback_start": int(passive_piggyback[0]),
                            "piggyback_end": int(passive_piggyback[1]),
                        }

                start_fn = getattr(transport, "start_deliver_async", None)
                if callable(start_fn):
                    handle = start_fn(ep, item, **kw)
                    outcome = handle.poll()
                    if outcome is None:
                        self._active[ep.uid] = (pending_item, handle, ep, now_ms, attempt, on_typed, pb_meta)
                        if item.hold_reason == "":
                            mailbox.update_hold_reason(item.envelope.env_id, "typing", now_ms=now_ms)
                        self.tracker.sync_mailbox_projection(now_ms)
                        return None, 0.5
                else:
                    outcome = transport.deliver(ep, item, **kw)

                now_ms = now_ms_of(self.ctx)
                settled = self._settle_deliver_outcome(
                    mailbox, item, ep, outcome, attempt=attempt, now_ms=now_ms, on_typed=on_typed,
                    extra_meta=pb_meta,
                )
                self.tracker.sync_mailbox_projection(now_ms)
                if settled.status == "typed":
                    return settled, 0
                return settled, None

            self.tracker.sync_mailbox_projection(now_ms)
            return None, None
        finally:
            if have_lease and ep.uid not in self._active:
                mailbox.release_typist_lease(ep.uid, owner_pid, owner=self._lease_owner)


def _registration_endpoint(rec: Mapping[str, Any]) -> Endpoint | None:
    rec_ep = record_endpoint(rec)
    if rec_ep is None and rec.get("terminal"):
        rec_ep = parse_legacy_endpoint(str(rec["terminal"]), runtime_hint="hc")
    elif rec_ep is None and rec.get("pane"):
        pane = str(rec["pane"])
        rec_ep = parse_legacy_endpoint(pane, str(rec.get("session") or ""),
                                       runtime_hint="hc" if pane.startswith("hc:") else "tui")
    return rec_ep


def _pm_dormant(ctx: Context, repo: str | Path, ep: Endpoint) -> bool:
    """Whether the PM of `repo` that `ep` is sleeps or is being woken (P4), asking for its wake when it sleeps. Once
    it is known to sleep the answer stays yes whatever happens next: a wake that cannot be asked for now (its lock
    busy) is asked again by the deliverer, which sees the held envelope; nothing is typed into the empty terminal."""
    try:
        rec = ProjectRegistry(ctx).pm_record(repo)
        reg_ep = _registration_endpoint(rec) if rec else None
        if reg_ep is None or reg_ep.uid != ep.uid:
            return False
        dorm = dormancy_mod.for_registration(ctx, registration_slug(rec) or str(repo), rec)
        if not dorm.path.exists() or not dorm.dormant():
            return False
    except Exception:  # noqa: BLE001 - no readable registration or dormancy state: not a sleeping PM that we know of
        return False
    try:
        dorm.request_wake("message for the PM", by="typist", timeout=dormancy_mod.WAKE_LOCK_TIMEOUT_S)
    except Exception:  # noqa: BLE001 - dormancy.lock busy: hold the envelope; the deliverer asks for the wake
        pass
    return True


def _endpoint_home(ctx: Context, ep: Endpoint, repo: str | Path = "") -> tuple[str, bool, int]:
    """`(repo, drained, epoch)` for `ep`: the project whose PM `ep` is (the given `repo`, else found by endpoint
    uid); whether that project's deliverer (`EndpointDriver`) drains its PM mailbox into `ep` (only a desktop-app
    PM's is: an envelope left `accepted` anywhere else would never be typed); and the registration's session epoch
    for `ep` (0 when unknown). Callers that only know a terminal (`parse_legacy_endpoint` -> epoch 1) must stamp
    this epoch, or the driver's G4 pass takes what they type for an old session's."""
    projects = ProjectRegistry(ctx)
    found = str(repo or "")
    rec_found: Mapping[str, Any] | None = None
    try:
        if found:
            rec_found = projects.pm_record(found)
        else:
            for rec in projects.pm_records():
                if rec.get("archived"):
                    continue
                rec_ep = _registration_endpoint(rec)
                if rec_ep is not None and rec_ep.uid == ep.uid:
                    found, rec_found = str(rec.get("repo") or registration_slug(rec)), rec
                    break
    except Exception:  # noqa: BLE001 - a half-written registration: no epoch, not drained (bounded wait path)
        rec_found = None
    epoch = 0
    if isinstance(rec_found, Mapping):
        reg_ep = _registration_endpoint(rec_found)
        if reg_ep is not None and reg_ep.uid == ep.uid:
            epoch = int(reg_ep.epoch or 1)
    if not found or ep.runtime != "hc":
        return found, False, epoch
    try:
        app = projects.app_pm(found) or {}
    except Exception:  # noqa: BLE001
        app = {}
    return found, str(app.get("terminal") or "") == ep.hc_target, epoch


def _turn_started_since(info: Mapping[str, Any] | None, pre_turn: int, pre_status_ms: int) -> bool:
    """True when the terminal moved on since a send (`turn` counts finished turns; `working` with a newer
    `status_ms` is a turn still running)."""
    _, a_state, _, cur_sms, cur_turn, _ = _status_parts(info)
    return cur_turn > pre_turn or (a_state == "working" and cur_sms > pre_status_ms)


def _known_outcome(item: MailboxItem) -> DeliverOutcome:
    """What is already known about an envelope that is past `accepted` (no fake `started_turn=True`)."""
    if item.state == "typed":
        started = item.meta.get("typed_started")
        return DeliverOutcome(status="typed", started_turn=started if isinstance(started, bool) else None,
                              detail="already_typed")
    if item.state in ("consumed", "answered"):
        started = item.meta.get("typed_started")
        return DeliverOutcome(status="typed", started_turn=started if isinstance(started, bool) else True,
                              detail=f"already_{item.state}")
    return DeliverOutcome(status="rejected", detail=f"already_{item.state}")


def deliver_under_typist_lock(
    ctx: Context,
    ep: Endpoint,
    env: Envelope,
    *,
    repo: str | Path = "",
    if_idle: bool = False,
    timeout_s: float = 30.0,
    attempts: int = 1,
    transport: Any | None = None,
    retry_unstarted: bool = False,
) -> DeliverOutcome | None:
    """Enqueue `env` and type it only while holding the endpoint's `typist.lock` (shared by every mailbox).

    Returns None when another typist holds the lease and this endpoint's deliverer drains the mailbox: the envelope
    stays `accepted` for that single typist. Where nothing drains it, waits (bounded) for the lease and, if it never
    frees, fails the envelope and says so (`rejected`/`typist_busy`) instead of leaving it queued forever.
    Records the C3 `intent` before typing and moves the item to `typed`, so `EndpointDriver` never types it again.

    An envelope already past `accepted` (same idempotency key) is not typed again and its real outcome is returned;
    with `retry_unstarted`, one that was typed without its turn starting (and whose terminal has not moved on since)
    goes back to `accepted` and is typed again (the seat opening prompt's retry)."""
    now_ms = int(float(ctx.clock.time()) * 1000)
    found_repo, drained, reg_epoch = _endpoint_home(ctx, ep, repo)
    if reg_epoch and reg_epoch != int(ep.epoch or 1):
        ep = dataclasses.replace(ep, epoch=reg_epoch)
    tracker: TurnTracker | None = None
    if found_repo:
        tracker = TurnTracker(ctx, found_repo)
        tracker.ensure_mailbox_migrated()
        mailbox = tracker.pm_mailbox
    else:
        mailbox = MailboxStore(
            ctx.home.endpoint_mailbox(safe_endpoint_uid(ep)), clock=ctx.clock, typist_dir=ctx.home.typists
        )

    item, _ = mailbox.enqueue(
        env,
        initial_state="accepted",
        now_ms=now_ms,
        target_endpoint_uid=ep.uid,
        endpoint_epoch=int(ep.epoch or 1),
    )
    if item.state == "typed" and retry_unstarted and item.meta.get("typed_started") is False:
        if item.endpoint_epoch != ep.epoch or item.target_endpoint_uid != ep.uid:
            return _known_outcome(item)
        live = ctx.hc.get_raw(ep.hc_target, errors=True) if ep.runtime == "hc" and ep.hc_target else None
        if not isinstance(live, Mapping) or live.get("error"):
            return _known_outcome(item)
        if _turn_started_since(live, int(item.meta.get("typed_pre_turn") or 0),
                               int(item.meta.get("typed_pre_status_ms") or 0)):
            late = mailbox.transition(item.envelope.env_id, "typed", now_ms=now_ms, meta={"typed_started": True})
            out_late = DeliverOutcome(status="typed", started_turn=True, detail="started_late")
            close_if_no_reply(mailbox, late, out_late, now_ms)
            return out_late
        item = mailbox.transition(item.envelope.env_id, "accepted", now_ms=now_ms, hold_reason="retry_unstarted",
                                  clear_intent=True)
    if item.state != "accepted":
        return _known_outcome(item)

    owner_pid = os.getpid()
    owner = f"{owner_pid}:{os.urandom(4).hex()}"
    lease_ttl_ms = int((float(timeout_s) + 10.0) * 1000)
    have_lease = mailbox.acquire_typist_lease(ep.uid, owner_pid, ttl_ms=lease_ttl_ms, now_ms=now_ms, owner=owner)
    if not have_lease and drained:
        mailbox.update_hold_reason(item.envelope.env_id, "typist_busy", now_ms=now_ms)
        if tracker is not None:
            tracker.sync_mailbox_projection(now_ms)
        unfailing(Delivery(ctx, found_repo).ensure_running)
        return None
    if not have_lease:
        # Nobody drains this mailbox: whoever types holds the lease for one short send; wait it out, bounded.
        deadline = ctx.clock.monotonic() + float(timeout_s) + 5.0
        while not have_lease and ctx.clock.monotonic() < deadline:
            ctx.clock.sleep(0.5)
            have_lease = mailbox.acquire_typist_lease(
                ep.uid, owner_pid, ttl_ms=lease_ttl_ms, now_ms=int(float(ctx.clock.time()) * 1000), owner=owner
            )
        if not have_lease:
            gave_up_ms = int(float(ctx.clock.time()) * 1000)
            cur_busy = mailbox.get(item.envelope.env_id)
            if cur_busy is not None and cur_busy.state == "accepted":
                mailbox.transition(item.envelope.env_id, "failed", now_ms=gave_up_ms, error="typist_busy",
                                   hold_reason="typist_busy")
            if tracker is not None:
                tracker.sync_mailbox_projection(gave_up_ms)
            return DeliverOutcome(status="rejected", detail="typist_busy")

    try:
        cur = mailbox.get(item.envelope.env_id)
        if cur is None or cur.state != "accepted":
            return _known_outcome(cur) if cur is not None else DeliverOutcome(status="rejected", detail="gone")
        if found_repo and tracker is not None and drained and _pm_dormant(ctx, found_repo, ep):
            # Always-on PM P4: the PM sleeps (its seat holds no agent). Typing now would reach no one; keep the
            # envelope queued, ask for the one wake, and let the deliverer type it once the PM has resumed.
            mailbox.update_hold_reason(cur.envelope.env_id, "pm_dormant", now_ms=now_ms)
            tracker.sync_mailbox_projection(now_ms)
            unfailing(Delivery(ctx, found_repo).ensure_running)
            return None

        pre_turn = 0
        pre_sms = 0
        pre_a_state = ""
        pre_info: Mapping[str, Any] | None = None
        if ep.runtime == "hc" and ep.hc_target:
            raw_info = ctx.hc.get_raw(ep.hc_target)
            if isinstance(raw_info, Mapping) and not raw_info.get("error"):
                pre_info = raw_info
                _, pre_a_state, _, pre_sms, pre_turn, _ = _status_parts(raw_info)
            if found_repo:
                projects = ProjectRegistry(ctx)
                reg = projects.pm_record(found_repo)
                if reg is not None:
                    registered = record_endpoint(reg)
                    if (reg.get("archived") or registered is None or registered.uid != ep.uid
                            or registered.epoch != ep.epoch
                            or not projects.owns_pm_label(reg, (pre_info or {}).get("labels"))):
                        return DeliverOutcome(status="rejected", detail="PM terminal ownership unconfirmed")

        attempt_num = max(int(attempts or 1), cur.next_attempt())
        cur = mailbox.record_intent(
            cur.envelope.env_id,
            pre_turn=pre_turn,
            pre_status_ms=pre_sms,
            pre_working=(pre_a_state == "working"),
            attempt=attempt_num,
            endpoint_uid=ep.uid,
            endpoint_epoch=ep.epoch,
            now_ms=now_ms,
        )

        if transport is None:
            transport = transport_for(ctx, ep)
        kw: dict[str, Any] = {"if_idle": bool(if_idle), "timeout_s": float(timeout_s)}
        if isinstance(transport, (LocalHcTransport, RemoteHcTransport)) and pre_info is not None:
            kw["pre_info"] = pre_info
        outcome = transport.deliver(ep, cur, **kw)

        done_ms = int(float(ctx.clock.time()) * 1000)
        after = mailbox.get(cur.envelope.env_id)
        if outcome.status == "typed":
            if after is not None and after.state == "accepted":
                typed_now = mailbox.transition(
                    cur.envelope.env_id,
                    "typed",
                    now_ms=done_ms,
                    attempts=attempt_num,
                    endpoint_epoch=int(ep.epoch or 1),
                    target_endpoint_uid=ep.uid,
                    hold_reason="",
                    clear_intent=True,
                    meta=typed_meta(cur, outcome),
                )
                close_if_no_reply(mailbox, typed_now, outcome, done_ms)
            elif after is not None and not after.is_terminal():
                mailbox.update_hold_reason(cur.envelope.env_id, "", now_ms=done_ms, clear_intent=True)
            if tracker is not None:
                cause = str((cur.envelope.cause or {}).get("kind") or cur.envelope.kind or "cmd")
                tracker.append_observation(
                    {
                        "src": "deliverer",
                        "kind": "deliver_typed",
                        "t": done_ms,
                        "env_id": cur.envelope.env_id,
                        "terminal": ep.terminal,
                        "agent_kind": ep.agent_kind,
                        "cause": cause,
                        "msg_ids": [],
                        "hc_turn": int(outcome.observed_turn or 0),
                        "started": bool(outcome.started_turn is not False),
                        "endpoint": ep.to_dict(),
                    },
                    reduce_now=True,
                )
        elif outcome.status == "timeout_uncertain":
            mailbox.update_hold_reason(cur.envelope.env_id, "timeout_uncertain", now_ms=done_ms, clear_intent=False)
        else:
            mailbox.update_hold_reason(
                cur.envelope.env_id,
                outcome.detail or outcome.status or "held",
                now_ms=done_ms,
                clear_intent=True,
            )

        if tracker is not None:
            tracker.sync_mailbox_projection(done_ms)
        return outcome
    finally:
        mailbox.release_typist_lease(ep.uid, owner_pid, owner=owner)


def _degraded_state_from_terminal(
    base_state: Mapping[str, Any],
    reg: Mapping[str, Any],
    info: Mapping[str, Any] | None,
    live_pm: Mapping[str, Any] | None,
    now_ms: int,
    files: Any,
    procs: Any,
    cfg: Any,
) -> dict[str, Any]:
    """Build a degraded read-only snapshot when supervisor heartbeat is stale (§3.3, I4)."""
    ep = _endpoint_with_live(reg, info)
    t_state, a_state, s_msg, s_ms, hc_turn, reported = _status_parts(info, live_pm)
    degraded = default_state_v2(cfg)
    degraded["outbox"] = list(base_state.get("outbox") or [])
    # The mailbox projection does not depend on the supervisor: the UI still shows where each message is.
    if isinstance(base_state.get("inbox"), list):
        degraded["inbox"] = list(base_state["inbox"])
    if isinstance(base_state.get("undelivered"), Mapping):
        degraded["undelivered"] = dict(base_state["undelivered"])
    if ep is not None:
        degraded["session"] = ep.to_dict()
    turn = degraded["turn"]
    turn["seq"] = int(base_state.get("turn_seq") or 0)
    turn["hc_turn"] = hc_turn
    turn["health"] = "unknown"
    turn["health_reason"] = "supervisor_stale"

    if t_state in ("offline", "exited", "finished", "removed"):
        turn["phase"] = "starting" if rotation_waiting(files, now_ms / 1000) else "offline"
        return sync_compat_fields(degraded)

    m_bg = _BG_SHELL_MSG_RE.search(s_msg)
    bg_cmds: list[str] = []
    if m_bg:
        bg_count = int(m_bg.group(1) or 1)
    elif a_state == "working" and str(base_state.get("phase") or "idle") == "idle" and isinstance(info, Mapping):
        bg_cmds = list(procs.background_work(info))
        bg_count = len(bg_cmds)
    else:
        bg_count = 0
    degraded["bg_shells"] = {"count": bg_count, "commands": bg_cmds}

    if a_state == "blocked":
        turn["phase"] = "blocked"
        turn["started_ms"] = s_ms or now_ms
        turn["phase_since_ms"] = s_ms or now_ms
        return sync_compat_fields(degraded)

    if a_state == "error":
        turn["phase"] = "idle"
        turn["health_reason"] = s_msg or "api_error"
        return sync_compat_fields(degraded)

    if a_state == "working" and bg_count > 0 and (m_bg or str(base_state.get("phase") or "idle") == "idle"):
        turn["phase"] = "idle"
        return sync_compat_fields(degraded)

    if a_state == "working" or (not a_state and str(base_state.get("phase") or "idle") in ("working", "stalled")):
        obs_start = s_ms if s_ms > 0 else (int(base_state.get("started_ms") or 0) or now_ms)
        turn["phase"] = "generating"
        turn["started_ms"] = obs_start
        turn["phase_since_ms"] = obs_start
        turn["last_progress_ms"] = obs_start
        turn["evidence"]["hc"] = {
            "state": a_state,
            "status_ms": s_ms,
            "obs_ms": now_ms,
            "turn": hc_turn,
            "reported": reported,
        }
        return sync_compat_fields(degraded)

    turn["phase"] = "idle"
    return sync_compat_fields(degraded)


def format_occupation_hint(ctx: Context, hint: Mapping[str, Any]) -> str:
    """Format a one-line occupation feedback hint when a user turn exceeded soft budget (§3.8 O-c, D7)."""
    total_s = max(1, round(int(hint.get("total_ms") or 0) / 1000.0))
    soft_s = max(1, round(int(hint.get("soft_ms") or 45_000) / 1000.0))
    action_ms = hint.get("action_ms") if isinstance(hint.get("action_ms"), Mapping) else {}
    parts_en: list[str] = []
    parts_zh: list[str] = []
    ranked = sorted(
        ((str(k), int(v)) for k, v in action_ms.items() if isinstance(v, (int, float)) and not isinstance(v, bool) and int(v) >= 1000),
        key=lambda kv: (-kv[1], kv[0]),
    )[:3]
    for cat, ms in ranked:
        sec = max(1, round(ms / 1000.0))
        if cat == "generate":
            parts_en.append(f"generating {sec}s")
            parts_zh.append(f"生成 {sec} 秒")
        else:
            parts_en.append(f"{cat} {sec}s")
            parts_zh.append(f"{cat} {sec} 秒")
    detail_en = f": {', '.join(parts_en)}" if parts_en else ""
    detail_zh = f"：{'、'.join(parts_zh)}" if parts_zh else ""
    return ctx.config.tr(
        f"[Occupation hint] Last foreground turn took {total_s}s (budget {soft_s}s){detail_en}. "
        "Use `pm.py dispatch --ask` for delegation and offload investigation to threads.",
        f"〔占用提示〕上一轮前台 {total_s} 秒（预算 {soft_s} 秒）{detail_zh}。"
        "派活用 `pm.py dispatch --ask`，调查交给线程。",
    )


def attach_occupation_hint(
    ctx: Context,
    tracker: TurnTracker,
    payload: str,
    *,
    now_ms: int | None = None,
    cooldown_ms: int = OCCUPATION_HINT_COOLDOWN_MS,
) -> str:
    """Attach a rate-limited one-line occupation hint before the next delivered payload if over budget (§3.8 O-c)."""
    hint = tracker.consume_occupation_hint(now_ms=now_ms, cooldown_ms=cooldown_ms)
    if not hint:
        return payload
    line = format_occupation_hint(ctx, hint)
    return f"{line}\n{payload}" if payload else line


def read_pm_turn_view(
    ctx: Context,
    slug_or_repo: str | Path,
    reg: Mapping[str, Any] | None,
    *,
    term_info: Mapping[str, Any] | None = None,
    live_pm: Mapping[str, Any] | None = None,
    revive: bool = True,
) -> dict[str, Any]:
    """Unified reader contract (§3.3, §4.8) used by BOTH `pm.py state` and `pm.py project events`.

    Returns `{"turn": <v1_projection>, "turn2": <v2_payload>, "supervised": bool}`.
    """
    now_ms = int(ctx.clock.time() * 1000)
    raw_cfg = None
    if ctx.config is not None:
        reader = getattr(ctx.config, "read", None)
        if callable(reader):
            raw_cfg = reader()
        if not isinstance(raw_cfg, Mapping):
            raw_cfg = getattr(ctx.config, "data", None)
    cfg = turn_config_from_dict(raw_cfg if isinstance(raw_cfg, Mapping) else None)
    tracker = TurnTracker(ctx, slug_or_repo)
    if not isinstance(reg, Mapping):
        empty = default_state_v2(cfg)
        empty["turn"]["phase"] = "offline"
        empty["turn"]["health"] = "unknown"
        return {
            "turn": project_v1_turn(empty, now_ms, supervised=False),
            "turn2": build_turn2_payload(empty, now_ms, supervised=False, beat_age_ms=None),
            "supervised": False,
        }

    # 1. Catch up any unreduced journal lines under lock before reading snapshot (§3.3 step 1).
    state, _ = tracker.sync_journal(tick_now=True, cfg=cfg)
    beat_age = heartbeat_age_ms(tracker.files.pm_turn_beat, now_ms)
    supervised = beat_age is not None and beat_age <= cfg.heartbeat_stale_ms

    # 2. Supervised path: return snapshot directly (I3), reconciling basic hc offline/bg edge only if needed.
    if supervised:
        return {
            "turn": project_v1_turn(state, now_ms, supervised=True),
            "turn2": build_turn2_payload(state, now_ms, supervised=True, beat_age_ms=beat_age),
            "supervised": True,
        }

    # 3. Stale/missing heartbeat path: non-blocking supervisor revival + degraded terminal-only view (I4).
    ep = record_endpoint(reg)
    is_hc = bool((ep is not None and ep.runtime == "hc") or reg.get("runtime") == "hc" or str(reg.get("pane") or "").startswith("hc:"))
    term_addr = (ep.hc_target if ep is not None else "") or str(reg.get("terminal") or "")
    info = term_info
    if info is None and is_hc and term_addr:
        raw_info = ctx.hc.get_raw(term_addr, errors=True)
        if isinstance(raw_info, Mapping) and not raw_info.get("error"):
            info = raw_info

    is_offline = (
        (isinstance(info, Mapping) and info.get("state") in ("exited", "finished", "removed"))
        or (isinstance(live_pm, Mapping) and live_pm.get("agent_status") == "offline")
    )
    repo = str(reg.get("repo") or "")
    if revive and is_hc and repo and not reg.get("archived") and not is_offline:
        if beat_age is not None and beat_age > cfg.w7_stale_kill_ms:
            dlv = Delivery(ctx, repo)
            if dlv.is_running():
                beat_pid = _read_beat_pid(tracker.files.pm_turn_beat)
                if beat_pid > 1 and beat_pid != os.getpid():
                    repo_name = Path(repo).name
                    expected_tokens = ("pm.py", "deliver", repo_name) if repo_name else ("pm.py", "deliver")
                    ctx.procs.terminate_pid(beat_pid, expected_substrings=expected_tokens)
        unfailing(Delivery(ctx, repo).ensure_running)

    effective_info = info
    if is_hc and term_addr and isinstance(info, Mapping):
        t_st, a_st, _, _, _, _ = _status_parts(info, live_pm)
        if t_st == "live" and a_st == "blocked":
            deg_screen = ""
            with contextlib.suppress(Exception):
                deg_screen = ctx.hc.read(term_addr) or ""
            api_err = is_non_dialog_api_error_screen(deg_screen) if deg_screen else None
            if api_err is not None:
                raw_s = info.get("status")
                new_status = (
                    {**raw_s, "state": "error", "msg": api_err["summary"]}
                    if isinstance(raw_s, Mapping)
                    else {"state": "error", "msg": api_err["summary"]}
                )
                effective_info = {**info, "status": new_status}

    degraded = _degraded_state_from_terminal(
        state,
        reg,
        effective_info,
        live_pm,
        now_ms,
        tracker.files,
        ctx.procs,
        cfg,
    )
    return {
        "turn": project_v1_turn(degraded, now_ms, supervised=False),
        "turn2": build_turn2_payload(degraded, now_ms, supervised=False, beat_age_ms=beat_age),
        "supervised": False,
    }
