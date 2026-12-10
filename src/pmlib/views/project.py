"""Project session transcript view (`pm.py project session`). Layer 4; the sibling `pm_project.py` stays beside pm.py."""
from __future__ import annotations

import datetime
import json
import re
import sys
from typing import Any, Mapping, Sequence

from ..agents.base import normalize_session_kind
from ..agents.sessions import (
    PENDING_PROMPT_IDLE_GRACE_MS,
    extract_pending_question,
    pm_sessions,
    sessions_reader,
)
from ..commands.emit import exit_with
from ..context import Context
from ..errors import IdentityError, PmError, StoreError
from ..ledger.ledger import Ledger
from ..ledger.task import hc_terminal_of, parse_task_num_ref
from ..messaging.envelope import is_bare_hc_notice, strip_internal_protocol
from ..messaging.mailbox import MailboxItem
from ..messaging.typist import endpoint_mailbox
from ..store import local_tz_offset
from ..workers.lifecycle import term_status
from ..workers.send import worker_endpoint
from ..workers.sessions import dispatched_with, find_session_for, task_workdirs_for, valid_recorded_session

_STAMP_RE = re.compile(
    r"^(\d{4}-\d{2}-\d{2})[T ](\d{2}:\d{2}:\d{2})(?:\.(\d+))?(Z|z|[+-]\d{2}:?\d{2})?$"
)


def _parse_stamp_ms(val: Any) -> int | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        if val <= 0:
            return None
        return int(val if val >= 1e11 else val * 1000)
    if not isinstance(val, str):
        return None
    raw = val.strip()
    if not raw:
        return None
    m = _STAMP_RE.fullmatch(raw)
    if not m:
        return None
    try:
        dt = datetime.datetime.strptime(f"{m.group(1)} {m.group(2)}", "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return None
    micro = int(((m.group(3) or "") + "000000")[:6])
    dt = dt.replace(microsecond=micro)
    zone = m.group(4)
    if zone:
        if zone in ("Z", "z"):
            tz = datetime.timezone.utc
        else:
            sign = -1 if zone[0] == "-" else 1
            digits = zone[1:].replace(":", "")
            minutes = int(digits[:2]) * 60 + int(digits[2:4])
            tz = datetime.timezone(datetime.timedelta(minutes=sign * minutes))
        dt = dt.replace(tzinfo=tz)
    return int(dt.timestamp() * 1000)


def _task_blocked_reason(task: Mapping[str, Any]) -> str:
    if task.get("status") != "blocked":
        return ""
    explicit = str(task.get("blocked_reason") or "").strip()
    if explicit:
        return explicit
    if task.get("question"):
        return "question"
    if task.get("escalating"):
        return "escalating"
    if task.get("adopting"):
        return "adopting"
    if task.get("held"):
        return "held"
    return "blocked"


def _sanitize_transcript_items(items: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Strip internal `pm.py` protocol anchors/headers from user items and filter pure-internal rows."""
    cleaned: list[dict[str, Any]] = []
    for it in items:
        if not isinstance(it, Mapping):
            continue
        is_user = it.get("type") == "user" or it.get("role") == "user"
        if is_user and isinstance(it.get("text"), str):
            raw_txt = it["text"]
            if is_bare_hc_notice(raw_txt):
                continue
            if "#env_" in raw_txt or "[from" in raw_txt.lower():
                stripped = strip_internal_protocol(raw_txt, strip_leading_wrapper=True)
                if not stripped or is_bare_hc_notice(stripped):
                    continue
                if stripped != raw_txt:
                    cleaned.append({**it, "text": stripped})
                    continue
        cleaned.append(dict(it))
    return cleaned


def _worker_prompts_pending(
    ctx: Context,
    task: Mapping[str, Any],
    waterline_items: Sequence[Mapping[str, Any]],
    *,
    now_ms: int,
) -> list[dict[str, Any]]:
    """Project pending / failed worker sends from the worker endpoint's mailbox against the transcript waterline."""
    term = hc_terminal_of(task)
    if not term:
        return []
    ep = worker_endpoint(term)
    if ep is None:
        return []
    mb = endpoint_mailbox(ctx, ep)
    if not mb.root.is_dir() or (not mb.state_path.is_file() and not mb._segments()):
        return []
    snap = mb._readonly_snapshot()
    if not isinstance(snap, Mapping):
        return []

    task_id = str(task.get("id") or "")
    candidates: list[tuple[int, int, MailboxItem]] = []
    seen_ids: set[str] = set()
    for pool_name in ("active", "recent_completed"):
        pool = snap.get(pool_name)
        if not isinstance(pool, Mapping):
            continue
        for raw in pool.values():
            if not isinstance(raw, Mapping):
                continue
            try:
                item = MailboxItem.from_dict(raw)
            except (KeyError, TypeError, ValueError):
                continue
            env = item.envelope
            if env.env_id in seen_ids:
                continue
            seen_ids.add(env.env_id)
            if env.kind != "chat.user" and not (
                env.kind in ("cmd.send", "cmd.brief") and item.state in ("failed", "expired")
            ):
                continue
            cause = env.cause if isinstance(env.cause, Mapping) else {}
            env_task_id = str(cause.get("task_id") or "")
            if env_task_id and task_id and env_task_id != task_id:
                continue
            ts_ms = int(item.typed_ms or item.accepted_ms or env.created_ms or 0)
            candidates.append((ts_ms, int(item.seq or 0), item))
    if not candidates:
        return []

    candidates.sort(key=lambda t: (t[0], t[1]))
    candidates = candidates[-20:]

    seen_user_texts: list[str] = []
    latest_turn_ms: int | None = None
    for it in waterline_items:
        if not isinstance(it, Mapping):
            continue
        itype = it.get("type")
        role = it.get("role")
        is_user = itype == "user" or role == "user"
        is_reply = itype == "text" or role == "assistant"
        item_ms = _parse_stamp_ms(it.get("at") or it.get("ts") or it.get("ts_ms"))
        if is_user:
            seen_user_texts.append(str(it.get("text") or "").strip())
        if (is_user or is_reply) and item_ms is not None:
            if latest_turn_ms is None or item_ms > latest_turn_ms:
                latest_turn_ms = item_ms

    consumed_indices: set[int] = set()

    def _consume_in_transcript(txt: str) -> bool:
        for idx, s in enumerate(seen_user_texts):
            if idx in consumed_indices:
                continue
            if s == txt or s.endswith("\n\n" + txt):
                consumed_indices.add(idx)
                return True
        return False

    # Lazy terminal probe only when there are non-failed candidates.
    term_live = True
    term_state = ""
    if any(it.state not in ("failed", "expired") for _, _, it in candidates):
        info = ctx.hc.get_raw(term, errors=True)
        if isinstance(info, Mapping) and not info.get("error"):
            state = str(info.get("state") or "").strip()
            if state == "live":
                term_live = True
                term_state = term_status(dict(info))
            elif state:
                term_live = False
                term_state = state
        elif isinstance(info, Mapping) and isinstance(info.get("error"), Mapping):
            if str(info["error"].get("kind") or "").strip() == "not_found":
                term_live = False
                term_state = "gone"
    is_idle = term_state in ("idle", "done")

    out: list[dict[str, Any]] = []
    for ts_ms, seq, item in candidates:
        env = item.envelope
        body = env.body if isinstance(env.body, Mapping) else {}
        txt = str(body.get("text") or "").strip()
        if not txt or _consume_in_transcript(txt):
            continue
        cause = env.cause if isinstance(env.cause, Mapping) else {}
        msg_id = str(cause.get("msg_id") or env.idempotency_key or "").strip()
        is_failed = item.state in ("failed", "expired")
        if ts_ms > 0 and latest_turn_ms is not None and latest_turn_ms > ts_ms:
            continue
        if is_failed:
            err_txt = str(item.last_error or item.hold_reason or item.state or "delivery failed").strip()
            out.append({
                "seq": seq,
                "msg_id": msg_id,
                "env_id": env.env_id,
                "text": txt,
                "terminal": term,
                "ts_ms": ts_ms,
                "delivery_status": "failed",
                "delivery_error": err_txt,
                "error": err_txt,
            })
            continue
        if not term_live:
            continue
        if is_idle and ts_ms > 0 and (now_ms - ts_ms) >= PENDING_PROMPT_IDLE_GRACE_MS:
            continue
        status_label = "queued" if item.state == "accepted" else "delivered"
        out.append({
            "seq": seq,
            "msg_id": msg_id,
            "env_id": env.env_id,
            "text": txt,
            "terminal": term,
            "ts_ms": ts_ms,
            "delivery_status": status_label,
        })
    return out


def cmd_project_session(a, ctx=None):
    """Print one window of a task agent's conversation transcript as JSON (SessionAnswer shape)."""
    ctx = Context.from_env() if ctx is None else ctx
    if pm_sessions is None:
        sys.exit("pm_sessions.py is missing beside pm.py; reinstall the pm skill")
    ledger = Ledger(ctx)
    try:
        if parse_task_num_ref(a.id) is not None:
            a.id = ledger.resolve_id(a.id)
        if not a.id or not re.fullmatch(r"[^/\\\s.][^/\\\s]*", a.id) or ".." in a.id:
            sys.exit(f"not a task id: {a.id}")
        task = ledger.load(a.id).raw
    except (StoreError, IdentityError):
        raise
    except PmError as exc:
        exit_with(ctx, exc)
    reader = sessions_reader(
        home=ctx.home,
        claude_projects=ctx.agents.claude_projects,
        agy_dir=ctx.agents.agy_dir,
        codex_sessions=ctx.agents.codex_sessions,
        pi_sessions=ctx.agents.pi_sessions,
    )
    supported = reader.supported_kinds
    hints = task_workdirs_for(ctx, task)
    # Check dispatched_with first: a stale recorded session of another kind never overrides the current worker.
    dispatched_raw = dispatched_with(task)[0]
    dispatched_kind = normalize_session_kind(dispatched_raw)
    if dispatched_kind and dispatched_kind not in supported:
        sys.exit(f"session kind {dispatched_raw!r} is not supported")
    kept = valid_recorded_session(task)
    if kept is not None:
        # Recorded session: never fall back to scanning other transcripts when its file is missing.
        raw_kind = kept["kind"]
        kind = normalize_session_kind(raw_kind)
        if kind not in supported:
            sys.exit(f"session kind {raw_kind!r} is not supported")
        sid = kept["id"]
        lookup = {"kind": kind, "id": sid, "hints": hints}
        if kept.get("path"):
            lookup["path"] = kept["path"]
        path = reader.transcript(lookup)
        if path is None:
            sys.exit(f"transcript not found for task {a.id} (session {sid})")
        session = {"kind": kind, "id": sid, "path": str(path), "hints": hints}
    else:
        # No recorded session for the current worker: scan via find_session, requiring unambiguous match.
        found = find_session_for(ctx, task)
        if found is None:
            sys.exit(f"no session found for task {a.id}")
        raw_kind = found.get("kind") or ""
        kind = normalize_session_kind(raw_kind)
        if kind not in supported:
            sys.exit(f"session kind {raw_kind!r} is not supported")
        if found.get("score", 0) < 2:
            sys.exit(f"no unambiguous {kind} session found for task {a.id}")
        session = {"kind": kind, "id": found["id"], "path": found["path"], "hints": hints}
    try:
        turns = reader.turns(session, before=a.before, limit=a.limit, after=a.after)
    except pm_sessions.SessionError as exc:
        sys.exit(str(exc))
    out = turns.to_dict()
    if isinstance(out.get("items"), list):
        out["items"] = _sanitize_transcript_items(out["items"])
    now_ms = int(float(ctx.clock.time()) * 1000)
    out["server_now_ms"] = now_ms
    out["server_tz"] = local_tz_offset(ctx.clock.datetime_now())
    out["pending_grace_ms"] = PENDING_PROMPT_IDLE_GRACE_MS
    blocked_reason = _task_blocked_reason(task)
    if blocked_reason:
        out["blocked_reason"] = blocked_reason
    if a.before is None and not out.get("more"):
        waterline_items = (
            _sanitize_transcript_items(reader.turns(session, limit=24).items)
            if (a.after is not None and not out.get("reset"))
            else (out.get("items") or [])
        )
        out["prompts_pending"] = _worker_prompts_pending(ctx, task, waterline_items, now_ms=now_ms)
        detected = extract_pending_question(waterline_items)
        if detected is not None:
            out["pending_question"] = detected
    else:
        out["prompts_pending"] = []
    ctx.out.line(json.dumps(out, ensure_ascii=False))


def register_project_session_view(within):
    ps = within.add_parser("session", help="a thread agent's conversation transcript as JSON")
    ps.add_argument("id", help="task id")
    ps.add_argument("--before", type=int, help="byte offset to read the window before (previous answer's `from`)")
    ps.add_argument("--after", type=int, help="byte offset to read what came after (previous answer's `offset`)")
    ps.add_argument("--limit", type=int, default=200, help="max items in one window (default 200)")
