"""Storage & external facade for per-project PM turn state (`pm-turn.json` v2) and observation journal
(`pm-turn-journal.jsonl`). Pure turn state logic lives in `turn_reducer.py` (I1-I5). Layer 2.
"""
from __future__ import annotations

import contextlib
import datetime
import json
import os
from pathlib import Path
import re
from typing import Any, Callable, Mapping

from ..agents.turn_adapters import adapter_for, summarize_tool_input
from ..context import Context
from ..errors import NotFound, Refused, SecretDetected, VersionConflict
from ..home import project_slug
from ..messaging.address import Endpoint, LogicalAddress, parse_legacy_endpoint, safe_endpoint_uid
from ..messaging.envelope import (
    _ENV_ID,
    P1_USER,
    Envelope,
    extract_env_id,
    new_env_id,
    split_trailing_internal_block,
    user_anchors,
)
from ..messaging.mailbox import PENDING_TURN, MailboxItem, MailboxStore, merge_receipts_compat
from ..messaging.principal import Principal, resolve_local_principal
from ..messaging.transport import PM_SEND_TIMEOUT_S
from ..messaging.transports.local_hc import LocalHcTransport
from ..project.rotation_marker import waiting as rotation_waiting
from ..secrets.scan import scan_text
from ..store import (
    _clone_json,
    _read_json_dict_cached,
    file_lock,
    local_tz_offset,
    lock_file,
    replace_task_file,
    unlock_file,
    valid_slug,
    write_atomic,
)
from .conversation import Conversation, read_receipts
from .operations import Operations, input_category, seat_snapshot, submitted_intent
from .project import ProjectRegistry
from .turn_reducer import (
    OCCUPATION_HINT_COOLDOWN_MS,
    TurnConfig,
    default_state_v2,
    project_v1_turn,
    record_endpoint,
    reduce as reduce_observation,
    sync_compat_fields,
    tick as tick_state,
    turn_config_from_dict,
    upgrade_state_v1_to_v2,
    worker_turn_config_from_dict,
)

SOFT_STALL_MS = 90_000          # legacy v1 constant kept for Phase 0 callers/tests
HARD_STALL_MS = 300_000         # legacy v1 constant kept for Phase 0 callers/tests
RECENT_MSG_LIMIT = 64           # bounded idempotency table size in pm-turn.json
UNHOOKED_UI_LIMIT = 24          # bounded list of UI-logged prompts awaiting hook/transcript consumption
UNHOOKED_TTL_MS = 15 * 60_000   # 15 min TTL on unconsumed UI prompt markers
DIRECT_ECHO_WINDOW_MS = 15_000  # live prompt hook; queued input may be read later at a tool boundary
PREFIX_ECHO_WINDOW_MS = 5_000  # short-lived evidence for a terminal draft fragment before the payload
OUTBOX_LIMIT = 40               # max queued user messages per project
TURN_CAUSE_LIMIT = 8            # recent turn_seq -> deliver-batch cause map
TRANSCRIPT_TAIL_BYTES = 65_536  # 64 KiB tail probe for live tool-call observability
JOURNAL_ROTATE_BYTES = 1 << 20  # 1 MiB rotation threshold for pm-turn-journal.jsonl (§3.3)

MSG_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")
_IMAGE_MARK_RE = re.compile(r"(?:\[Image #\d+\]\s*)+")
_GLUED_NEXT_ANCHOR_RE = re.compile(rf"^#({_ENV_ID})(?:\r?\n|$)")
_BG_SHELL_MSG_RE = re.compile(r"(?:(\d+)\s+)?shells?\s+still\s+running\b", re.I)
_FILES_HEADER_SET = frozenset({"Attachments:", "附件："})
_OCCUPATION_HINT_RE = re.compile(r"^(?:〔占用提示〕|\[Occupation hint\])[^\n]*(?:\n+|$)")


def _strip_occupation_hint(text: str) -> str:
    s = str(text or "")
    while True:
        nxt = _OCCUPATION_HINT_RE.sub("", s, count=1)
        if nxt == s:
            return s
        s = nxt

# In-process cache `(path_str, size, mtime_ns) -> dict` so repeated probes in one process skip unchanged tails.
_PROBE_CACHE: dict[str, tuple[int, int, dict[str, Any]]] = {}


def _squash(text: str) -> str:
    return " ".join(str(text or "").split())


def _is_path_line(line: str) -> bool:
    s = line.strip()
    if not s:
        return False
    return s.startswith("/") or bool(re.match(r"^[A-Za-z]:[\\/]", s)) or s.startswith("\\\\")


def _prompt_parts(text: str) -> tuple[str, tuple[str, ...]]:
    """Keep attachment paths and image markers literal, including spaces inside filenames."""
    lines = text.splitlines()
    attachments = []
    while lines:
        line = lines[-1].strip()
        if line and not (_is_path_line(line) or _IMAGE_MARK_RE.fullmatch(line)):
            break
        lines.pop()
        if line:
            attachments.append(line)
    if attachments and lines and lines[-1].strip() in _FILES_HEADER_SET:
        lines.pop()
    return _squash("\n".join(lines)), tuple(reversed(attachments))


def same_user_prompt(logged_text: str, sent_text: str) -> bool:
    """Match an entire UI prompt, preserving the number, type and identity of its attachments."""
    logged = _strip_occupation_hint(logged_text).strip()
    sent = _strip_occupation_hint(sent_text).strip()
    return bool(logged and sent) and (logged == sent or _prompt_parts(logged) == _prompt_parts(sent))


def _has_terminal_prefix(text: str, sent: str) -> bool:
    """A short fragment on the same input line, followed by the entire unmodified payload."""
    text = text.replace("\r\n", "\n")
    sent = sent.replace("\r\n", "\n")
    extra = len(text) - len(sent)
    if not (1 <= extra <= 2 and text[:extra].isprintable() and text.endswith(sent)):
        return False
    # A leading "C:" before a POSIX path changes the attachment itself.
    return _prompt_parts(text)[1] == _prompt_parts(sent)[1]


def match_coalesced_prompt_prefix(
    raw_text: str,
    candidates: list[dict[str, Any]],
    *,
    prefix_candidates: tuple[int, ...] = (),
) -> tuple[list[int], str] | None:
    """Match delivered segments in order. Only the first can start with an anchored draft fragment."""
    if not raw_text or not candidates:
        return None
    texts = [str(item.get("text") or "") for item in candidates]

    def matches(segment: str, start: int, first: bool) -> list[int]:
        hits = [i for i in range(start, len(texts)) if same_user_prompt(segment, texts[i])]
        if hits:
            return [i for i in hits if segment == texts[i]] or hits
        if first:
            noisy = [i for i in prefix_candidates if _has_terminal_prefix(segment, texts[i])]
            if len(noisy) == 1:
                return noisy
        return []

    whole = matches(raw_text, 0, True)
    if whole:
        return [whole[0]], ""

    norm_lines = [ln for ln in raw_text.replace("\r\n", "\n").split("\n")]
    while norm_lines and not norm_lines[0].strip():
        norm_lines.pop(0)
    while norm_lines and not norm_lines[-1].strip():
        norm_lines.pop()
    n = len(norm_lines)
    if n < 2 or n > 240:
        return None

    # Splitting just before a path could consume a caption and leave a different attachment as loose text.
    boundaries = {n}
    for idx, line in enumerate(norm_lines):
        if (line.strip() and not _is_path_line(line) and line.strip() not in _FILES_HEADER_SET
                and not _IMAGE_MARK_RE.match(line.strip())):
            boundaries.add(idx)

    memo: dict[tuple[int, int], list[int] | None] = {}

    def solve_exact(line_idx: int, cand_start: int) -> list[int] | None:
        while line_idx < n and not norm_lines[line_idx].strip():
            line_idx += 1
        if line_idx >= n:
            return []
        state = (line_idx, cand_start)
        if state in memo:
            return memo[state]
        for end_line in range(line_idx + 1, n + 1):
            seg = "\n".join(norm_lines[line_idx:end_line]).strip()
            if not seg:
                continue
            for ci in matches(seg, cand_start, line_idx == 0):
                rest = solve_exact(end_line, ci + 1)
                if rest is not None:
                    ans = [ci, *rest]
                    memo[state] = ans
                    return ans
        memo[state] = None
        return None

    exact = solve_exact(0, 0)
    if exact and len(exact) >= 1:
        return exact, ""

    best_indices: list[int] = []
    best_end_line = 0
    cur_line = 0
    cand_from = 0
    while cur_line < n and cand_from < len(candidates):
        while cur_line < n and not norm_lines[cur_line].strip():
            cur_line += 1
        if cur_line >= n:
            break
        matched_here = False
        for end_line in range(n, cur_line, -1):
            if end_line not in boundaries:
                continue
            seg = "\n".join(norm_lines[cur_line:end_line]).strip()
            if not seg:
                continue
            hits = matches(seg, cand_from, cur_line == 0)
            if hits:
                hit_ci = hits[0]
                best_indices.append(hit_ci)
                best_end_line = end_line
                cur_line = end_line
                cand_from = hit_ci + 1
                matched_here = True
                break
        if not matched_here:
            break

    if best_indices and best_end_line < n:
        remainder = "\n".join(norm_lines[best_end_line:]).strip()
        if remainder:
            return best_indices, remainder
    return None


def probe_transcript_activity(path: Path | None, agent_kind: str = "", *, home_str: str = "") -> dict[str, Any]:
    """Read at most the trailing 64 KiB of a PM transcript (`claude`, `codex`, `agy`) to extract live progress."""
    if path is None:
        return {"mtime_ms": 0, "size": 0, "activity": None, "ended": False}
    try:
        st = path.stat()
    except OSError:
        return {"mtime_ms": 0, "size": 0, "activity": None, "ended": False}
    size = st.st_size
    mtime_ns = getattr(st, "st_mtime_ns", int(st.st_mtime * 1_000_000_000))
    mtime_ms = int(mtime_ns // 1_000_000)
    key = str(path)
    cached = _PROBE_CACHE.get(key)
    if cached is not None and cached[0] == size and cached[1] == mtime_ns:
        return dict(cached[2])

    start = max(0, size - TRANSCRIPT_TAIL_BYTES)
    try:
        with open(path, "rb") as f:
            f.seek(start)
            raw = f.read(TRANSCRIPT_TAIL_BYTES)
    except OSError:
        return {"mtime_ms": mtime_ms, "size": size, "activity": None, "ended": False}

    nl = raw.rfind(b"\n")
    if nl < 0:
        return {"mtime_ms": mtime_ms, "size": size, "activity": None, "ended": False}
    chunk = raw[:nl]
    if start > 0:
        first_nl = chunk.find(b"\n")
        chunk = chunk[first_nl + 1:] if first_nl >= 0 else b""

    kind_low = (agent_kind or "").strip().lower()
    open_tools: dict[str, tuple[str, str]] = {}
    tool_steps = 0
    ended = False

    for line in chunk.split(b"\n"):
        if not line.strip():
            continue
        try:
            row = json.loads(line.decode("utf-8", errors="replace"))
        except ValueError:
            continue
        if not isinstance(row, Mapping):
            continue

        rtype = str(row.get("type") or "")
        if rtype in ("USER_INPUT", "PLANNER_RESPONSE", "GENERIC", "ERROR_MESSAGE") or kind_low in ("agy", "antigravity"):
            if rtype == "USER_INPUT":
                open_tools.clear()
                ended = False
            elif rtype == "PLANNER_RESPONSE":
                tcalls = row.get("tool_calls")
                if isinstance(tcalls, list) and tcalls:
                    ended = False
                    for tc in tcalls:
                        if not isinstance(tc, Mapping):
                            continue
                        tname = str(tc.get("name") or tc.get("tool_name") or "tool")
                        targs = tc.get("args") if isinstance(tc.get("args"), Mapping) else tc.get("arguments")
                        if isinstance(targs, str):
                            with contextlib.suppress(ValueError):
                                targs = json.loads(targs)
                        summary = summarize_tool_input(tname, targs, home_str)
                        tool_steps += 1
                        tid = str(tc.get("id") or tool_steps)
                        open_tools[tid] = (tname, summary)
                elif str(row.get("status") or "DONE") == "DONE" and str(row.get("content") or "").strip():
                    open_tools.clear()
                    ended = True
            elif rtype in ("GENERIC", "ERROR_MESSAGE"):
                open_tools.clear()
            continue

        payload = row.get("payload")
        if rtype in ("response_item", "event_msg") and isinstance(payload, Mapping):
            ptype = str(payload.get("type") or "")
            if ptype in ("user_message", "turn_started"):
                open_tools.clear()
                ended = False
            elif ptype in ("function_call", "custom_tool_call", "local_shell_call"):
                ended = False
                tname = str(payload.get("name") or ("Bash" if ptype == "local_shell_call" else "tool"))
                raw_args = payload.get("arguments") or payload.get("action") or payload.get("input") or {}
                if isinstance(raw_args, str):
                    with contextlib.suppress(ValueError):
                        raw_args = json.loads(raw_args)
                summary = summarize_tool_input(tname, raw_args, home_str)
                tool_steps += 1
                cid = str(payload.get("call_id") or tool_steps)
                open_tools[cid] = (tname, summary)
            elif ptype in ("function_call_output", "custom_tool_call_output", "local_shell_call_output"):
                cid = str(payload.get("call_id") or "")
                if cid:
                    open_tools.pop(cid, None)
                else:
                    open_tools.clear()
            elif ptype in ("task_complete", "turn_complete"):
                open_tools.clear()
                ended = True
            continue

        if row.get("isSidechain"):
            continue
        if rtype == "user":
            msg = row.get("message")
            content = msg.get("content") if isinstance(msg, Mapping) else None
            if isinstance(content, list):
                has_user_text = False
                for blk in content:
                    if isinstance(blk, Mapping) and blk.get("type") == "tool_result":
                        tu_id = str(blk.get("tool_use_id") or "")
                        if tu_id:
                            open_tools.pop(tu_id, None)
                    elif isinstance(blk, Mapping) and blk.get("type") == "text" and str(blk.get("text") or "").strip():
                        has_user_text = True
                if has_user_text:
                    ended = False
            elif isinstance(content, str) and content.strip():
                open_tools.clear()
                ended = False
        elif rtype == "assistant":
            msg = row.get("message")
            content = msg.get("content") if isinstance(msg, Mapping) else None
            stop_reason = str(msg.get("stop_reason") or "") if isinstance(msg, Mapping) else ""
            saw_tool_use = False
            if isinstance(content, list):
                for blk in content:
                    if isinstance(blk, Mapping) and blk.get("type") == "tool_use":
                        saw_tool_use = True
                        tname = str(blk.get("name") or "tool")
                        summary = summarize_tool_input(tname, blk.get("input"), home_str)
                        tool_steps += 1
                        tu_id = str(blk.get("id") or tool_steps)
                        open_tools[tu_id] = (tname, summary)
            if saw_tool_use:
                ended = False
            elif stop_reason == "end_turn":
                open_tools.clear()
                ended = True

    activity: dict[str, Any] | None = None
    if not ended:
        if open_tools:
            tname, summary = next(reversed(open_tools.values()))
            activity = {"kind": "tool", "tool": tname, "summary": summary, "steps": tool_steps}
        elif tool_steps > 0:
            activity = {"kind": "thinking", "tool": "", "summary": "", "steps": tool_steps}

    result = {"mtime_ms": mtime_ms, "size": size, "activity": activity, "ended": ended}
    if len(_PROBE_CACHE) >= 128:
        _PROBE_CACHE.pop(next(iter(_PROBE_CACHE)), None)
    _PROBE_CACHE[key] = (size, mtime_ns, result)
    return dict(result)


def _read_jsonl_lines_from(path: Path, offset: int) -> tuple[list[dict[str, Any]], int]:
    try:
        size = path.stat().st_size
    except OSError:
        return [], 0
    if size == 0:
        return [], 0
    if offset < 0 or offset > size:
        offset = 0
    if size == offset:
        return [], offset
    try:
        with open(path, "rb") as f:
            f.seek(offset)
            raw = f.read()
    except OSError:
        return [], offset
    nl = raw.rfind(b"\n")
    if nl < 0:
        return [], offset
    complete = raw[:nl + 1]
    new_offset = offset + len(complete)
    rows: list[dict[str, Any]] = []
    for line in complete.split(b"\n")[:-1]:
        if not line.strip():
            continue
        try:
            obj = json.loads(line.decode("utf-8", errors="replace"))
        except ValueError:
            continue
        if isinstance(obj, dict):
            rows.append(obj)
    return rows, new_offset


def _read_jsonl_tail_rows(
    path: Path,
    *,
    limit: int,
    since_ms: int | None,
    seen_seq: set[int],
) -> list[dict[str, Any]]:
    """Read up to `limit` newest matching JSONL object rows from `path` by scanning backwards in 64 KiB chunks."""
    if limit <= 0:
        return []
    try:
        size = path.stat().st_size
    except OSError:
        return []
    if size <= 0:
        return []
    out: list[dict[str, Any]] = []
    chunk_size = 65_536
    pos = size
    carry = b""
    found_eol = False
    try:
        with open(path, "rb") as f:
            while pos > 0 and len(out) < limit:
                read_len = min(chunk_size, pos)
                pos -= read_len
                f.seek(pos)
                buf = f.read(read_len) + carry
                if not found_eol:
                    nl = buf.rfind(b"\n")
                    if nl < 0:
                        # Incomplete final line spans past this chunk: keep searching earlier for a newline.
                        carry = b""
                        continue
                    found_eol = True
                    buf = buf[:nl]
                parts = buf.split(b"\n")
                if pos > 0:
                    carry = parts[0]
                    lines = parts[1:]
                else:
                    carry = b""
                    lines = parts
                for line in reversed(lines):
                    if not line.strip():
                        continue
                    try:
                        obj = json.loads(line.decode("utf-8", errors="replace"))
                    except ValueError:
                        continue
                    if not isinstance(obj, dict):
                        continue
                    seq = obj.get("seq")
                    if isinstance(seq, int) and not isinstance(seq, bool):
                        if seq in seen_seq:
                            continue
                        seen_seq.add(seq)
                    if since_ms is not None:
                        t_val = obj.get("t")
                        if isinstance(t_val, (int, float)) and not isinstance(t_val, bool) and int(t_val) < since_ms:
                            continue
                    out.append(obj)
                    if len(out) >= limit:
                        break
    except OSError:
        return out
    return out


def _read_journal_entries(
    prev_path: Path,
    cur_path: Path,
    *,
    since_ms: int | None = None,
    limit: int = 2000,
) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    seen_seq: set[int] = set()
    if limit > 0:
        entries.extend(_read_jsonl_tail_rows(cur_path, limit=limit, since_ms=since_ms, seen_seq=seen_seq))
        rem = limit - len(entries)
        if rem > 0:
            entries.extend(_read_jsonl_tail_rows(prev_path, limit=rem, since_ms=since_ms, seen_seq=seen_seq))
    else:
        for path in (prev_path, cur_path):
            rows, _ = _read_jsonl_lines_from(path, 0)
            for row in rows:
                seq = row.get("seq")
                if isinstance(seq, int) and not isinstance(seq, bool):
                    if seq in seen_seq:
                        continue
                    seen_seq.add(seq)
                if since_ms is not None:
                    t_val = row.get("t")
                    if isinstance(t_val, (int, float)) and not isinstance(t_val, bool) and int(t_val) < since_ms:
                        continue
                entries.append(row)
    entries.sort(key=lambda r: (int(r.get("seq") or 0), int(r.get("t") or 0)))
    if limit > 0 and len(entries) > limit:
        entries = entries[-limit:]
    return entries


def _last_journal_seq(path: Path) -> int:
    try:
        size = path.stat().st_size
    except OSError:
        return 0
    if size <= 0:
        return 0
    start = max(0, size - 32_768)
    try:
        with open(path, "rb") as f:
            f.seek(start)
            raw = f.read(32_768)
    except OSError:
        return 0
    for line in reversed(raw.splitlines()):
        if not line.strip():
            continue
        try:
            obj = json.loads(line.decode("utf-8", errors="replace"))
        except ValueError:
            continue
        if isinstance(obj, Mapping) and isinstance(obj.get("seq"), int) and not isinstance(obj["seq"], bool):
            return int(obj["seq"])
    return 0


def stored_undelivered(summary: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """The mailbox backlog as kept in `pm-turn.json`: only what changes when the mailbox does. `waiting_seconds`
    ticks every second; a reader derives it from `oldest_ms`, else each sync would rewrite the file."""
    if not isinstance(summary, Mapping):
        return None
    return {k: v for k, v in summary.items() if k != "waiting_seconds"}


def _tick_signature(state: Mapping[str, Any]) -> tuple[Any, ...]:
    t = state.get("turn") or {}
    return (t.get("health"), t.get("health_reason"), t.get("phase"), (t.get("budget") or {}).get("over"), state.get("incident"))


def _append_journal_entry_unlocked(
    cur: dict[str, Any],
    jpath: Path,
    prev_jpath: Path,
    obs: Mapping[str, Any],
    now_ms: int,
    default_src: str,
) -> tuple[dict[str, Any], bool]:
    """Rotate journal at 1 MiB if needed, assign strictly monotonic seq, and append one JSONL record."""
    rotated = False
    last_seq = max(int(cur.get("journal_seq") or 0), _last_journal_seq(jpath))
    if jpath.is_file():
        try:
            jsize = jpath.stat().st_size
        except OSError:
            jsize = 0
        if jsize >= JOURNAL_ROTATE_BYTES:
            replace_task_file(jpath, prev_jpath)
            cur["journal_offset"] = 0
            rotated = True
    record: dict[str, Any] = {"seq": last_seq + 1, "t": now_ms, "src": str(obs.get("src") or default_src)}
    for k, v in obs.items():
        if k not in ("seq", "t", "src"):
            record[k] = v
    with open(jpath, "ab") as f:
        f.write((json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8"))
    return record, rotated


def _catch_up_journal_file(
    jpath: Path,
    st: dict[str, Any],
    cfg: TurnConfig,
    *,
    post_row: Any = None,
) -> tuple[dict[str, Any], bool]:
    if not jpath.is_file():
        return st, False
    offset = int(st.get("journal_offset") or 0)
    rows, new_offset = _read_jsonl_lines_from(jpath, offset)
    if not rows and new_offset == offset:
        return st, False
    cur = st
    for row in rows:
        cur = reduce_observation(cur, row, cfg)
        if post_row is not None:
            post_row(cur, row)
    cur["journal_offset"] = new_offset
    return cur, True


class TurnTracker:
    """Storage & facade for per-project PM turn snapshots (`pm-turn.json` v2) and observation journal."""

    def __init__(self, ctx: Context, repo_or_slug: str | Path, *, slug: str | None = None) -> None:
        self.ctx = ctx
        raw = str(repo_or_slug or "").strip()
        if slug and valid_slug(slug):
            self.slug = slug
            reg = ctx.store.registration(slug) or {}
            self.repo = str(reg.get("repo") or (raw if raw != slug else "") or "")
        elif valid_slug(raw) and ((reg := ctx.store.registration(raw)) is not None or ctx.home.project(raw).root.is_dir()):
            self.slug = raw
            self.repo = str((reg or {}).get("repo") or "")
        else:
            self.repo = raw
            self.slug = (ctx.store.folder_project_slug(raw) or project_slug(raw)) if raw else "project"
        self.files = ctx.home.project(self.slug)
        self.lock_path = self.files.pm_turn_lock
        self.pm_mailbox = MailboxStore(self.files.pm_mailbox, clock=ctx.clock, typist_dir=ctx.home.typists)
        self._logged_stall_seqs: set[int] = set()

    def _legacy_inbox_path(self) -> Path | None:
        reg = self.ctx.store.registration(self.slug)
        name = str((reg or {}).get("name") or f"pm-{self.slug}")
        cand = self.ctx.home.root / "inbox" / f"{name}.jsonl"
        return cand if cand.is_file() else None

    def ensure_mailbox_migrated(self) -> int:
        snap = _read_json_dict_cached(self.pm_mailbox.state_path, copy=False)
        if isinstance(snap, dict) and snap.get("legacy_migrated"):
            return 0
        return self.pm_mailbox.migrate_legacy_pm_state(
            self.files.pm_turn,
            self._legacy_inbox_path(),
            project=self.slug,
            now_ms=self._now_ms(),
        )

    def sync_mailbox_projection(self, now_ms: int | None = None) -> None:
        ts = self._now_ms() if now_ms is None else int(now_ms)
        inbox, summary, _ = self.pm_mailbox.turn_projection(ts)
        undelivered = stored_undelivered(summary)
        cur_cached = _read_json_dict_cached(self.files.pm_turn, copy=False)
        if (
            isinstance(cur_cached, dict)
            and cur_cached.get("version") == 2
            and cur_cached.get("inbox") == inbox
            and cur_cached.get("undelivered") == undelivered
        ):
            return

        def _sync(st: dict[str, Any]) -> dict[str, Any] | None:
            inbox2, summary2, _ = self.pm_mailbox.turn_projection(ts)
            undelivered2 = stored_undelivered(summary2)
            if st.get("inbox") == inbox2 and st.get("undelivered") == undelivered2:
                return None
            st["inbox"] = inbox2
            st["undelivered"] = undelivered2
            return st

        self._mutate(_sync)

    def receipts_projection(self, *, limit: int = 20) -> list[dict[str, Any]]:
        """1-version compat receipts projection from `pm_mailbox`, merging read-only fallback from `receipts.json`."""
        primary = self.pm_mailbox.receipts_projection(limit=limit) if self.files.pm_mailbox.is_dir() else []
        legacy = read_receipts(self.files.receipts)[-max(1, int(limit)):]
        return merge_receipts_compat(primary, legacy, limit=limit)

    def _now_ms(self) -> int:
        return int(self.ctx.clock.time() * 1000)

    def turn_config(self) -> TurnConfig:
        raw_cfg = None
        if self.ctx.config is not None:
            reader = getattr(self.ctx.config, "read", None)
            if callable(reader):
                raw_cfg = reader()
            if not isinstance(raw_cfg, Mapping):
                raw_cfg = getattr(self.ctx.config, "data", None)
        if isinstance(raw_cfg, Mapping):
            return turn_config_from_dict(raw_cfg)
        return TurnConfig()

    def _default_state(self) -> dict[str, Any]:
        return sync_compat_fields(default_state_v2(self.turn_config()))

    def _read_raw_unlocked(self) -> tuple[dict[str, Any], bool]:
        """Read `pm-turn.json` and normalize/upgrade to v2 in memory, returning `(state, needs_write)`."""
        path = self.files.pm_turn
        raw = _read_json_dict_cached(path, copy=False)
        if not isinstance(raw, dict):
            return self._default_state(), False
        needs_upgrade = raw.get("version") != 2
        if not needs_upgrade and isinstance(raw.get("turn"), dict) and isinstance(raw["turn"].get("evidence"), dict):
            return _clone_json(raw), False
        return upgrade_state_v1_to_v2(raw, cfg=self.turn_config()), needs_upgrade

    def _bound_collections(self, nxt: dict[str, Any], now_ms: int) -> dict[str, Any]:
        if isinstance(nxt.get("recent_msg_ids"), dict) and len(nxt["recent_msg_ids"]) > RECENT_MSG_LIMIT:
            nxt["recent_msg_ids"] = dict(list(nxt["recent_msg_ids"].items())[-RECENT_MSG_LIMIT:])
        if isinstance(nxt.get("unhooked_ui_prompts"), list):
            cutoff = now_ms - UNHOOKED_TTL_MS
            nxt["unhooked_ui_prompts"] = [
                p for p in nxt["unhooked_ui_prompts"]
                if isinstance(p, dict) and int(p.get("at_ms") or 0) >= cutoff
            ][-UNHOOKED_UI_LIMIT:]
        if isinstance(nxt.get("outbox"), list) and len(nxt["outbox"]) > OUTBOX_LIMIT:
            nxt["outbox"] = nxt["outbox"][-OUTBOX_LIMIT:]
        if isinstance(nxt.get("turn_causes"), dict) and len(nxt["turn_causes"]) > TURN_CAUSE_LIMIT:
            nxt["turn_causes"] = dict(list(nxt["turn_causes"].items())[-TURN_CAUSE_LIMIT:])
        if isinstance(nxt.get("session_turns"), dict) and len(nxt["session_turns"]) > TURN_CAUSE_LIMIT:
            nxt["session_turns"] = dict(list(nxt["session_turns"].items())[-TURN_CAUSE_LIMIT:])
        return nxt

    def _write_state_unlocked(self, st: dict[str, Any], now_ms: int) -> dict[str, Any]:
        st["updated_ms"] = max(int(st.get("updated_ms") or 0), now_ms)
        self._bound_collections(st, now_ms)
        sync_compat_fields(st)
        payload = (json.dumps(st, ensure_ascii=False) + "\n").encode("utf-8")
        write_atomic(self.files.pm_turn, payload, replace_fn=replace_task_file)
        return st

    def _append_summary_if_new_unlocked(self, st: dict[str, Any], now_ms: int) -> bool:
        """Write one `turn_summary` line into `pm-turn-journal.jsonl` whenever a new turn completes (§3.8 O-a)."""
        lt = st.get("last_turn")
        if not isinstance(lt, dict):
            return False
        lt_seq = int(lt.get("seq") or 0)
        if lt_seq <= 0 or lt_seq <= int(st.get("last_summary_seq") or 0):
            return False
        self.files.ensure()
        jpath = self.files.pm_turn_journal
        last_jseq = max(int(st.get("journal_seq") or 0), _last_journal_seq(jpath))
        next_seq = last_jseq + 1
        split = lt.get("split") if isinstance(lt.get("split"), Mapping) else {}
        budget = lt.get("budget") if isinstance(lt.get("budget"), Mapping) else {}
        total_ms = int(lt.get("total_ms") if lt.get("total_ms") is not None else (lt.get("duration_ms") or 0))
        record: dict[str, Any] = {
            "seq": next_seq,
            "t": int(lt.get("ended_ms") or now_ms),
            "src": "supervisor",
            "kind": "turn_summary",
            "turn_id": str(lt.get("id") or ""),
            "turn_seq": lt_seq,
            "cause": str(lt.get("cause") or ""),
            "outcome": str(lt.get("outcome") or ""),
            "total_ms": total_ms,
            "generate_ms": int(split.get("generate_ms") or 0),
            "tool_ms": int(split.get("tool_ms") or 0),
            "steps": int(lt.get("steps") or 0),
            "longest_step": dict(lt.get("longest_step") or {}) if isinstance(lt.get("longest_step"), Mapping) else {},
            "action_ms": dict(lt.get("action_ms") or {}) if isinstance(lt.get("action_ms"), Mapping) else {},
            "over_soft": bool(budget.get("over_soft")),
            "over_hard": bool(budget.get("over_hard")),
            "budget_soft_ms": int(budget.get("soft_ms") or 0),
            "budget_hard_ms": int(budget.get("hard_ms") or 0),
        }
        line_bytes = (json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8")
        with open(jpath, "ab") as f:
            f.write(line_bytes)
        st["journal_seq"] = next_seq
        try:
            st["journal_offset"] = jpath.stat().st_size
        except OSError:
            st["journal_offset"] = int(st.get("journal_offset") or 0) + len(line_bytes)
        st["last_summary_seq"] = lt_seq
        if self._settle_closed_turn(lt, now_ms):
            self._refresh_mailbox_projection_in_state(st, now_ms)
        return True

    def _refresh_mailbox_projection_in_state(self, st: dict[str, Any], now_ms: int) -> None:
        if not self.files.pm_mailbox.is_dir():
            return
        with contextlib.suppress(Exception):
            inbox, summary, _ = self.pm_mailbox.turn_projection(now_ms)
            st["inbox"] = inbox
            st["undelivered"] = stored_undelivered(summary)

    def _lacks_prompt_receipt(self, agent_kind: str, hook_confirmed: bool) -> bool:
        eff_kind = str(agent_kind or "").strip().lower()
        if not eff_kind:
            reg = self.ctx.store.registration(self.slug) or {}
            eff_kind = str(reg.get("agent") or "").strip().lower()
        return (not adapter_for(eff_kind).consumes_prompts) or (not bool(hook_confirmed))

    def _mark_typed_turn_opened(self, turn: Mapping[str, Any] | None, agent_kind: str, now_ms: int) -> bool:
        if not isinstance(turn, Mapping) or not self.files.pm_mailbox.is_dir():
            return False
        phase = str(turn.get("phase") or "idle")
        if phase not in ("generating", "tool", "waiting_upstream") or bool(turn.get("provisional")):
            return False
        if not self._lacks_prompt_receipt(agent_kind, bool(turn.get("hook_confirmed"))):
            return False
        seq = int(turn.get("seq") or 0)
        if seq <= 0:
            return False
        started_ms = int(turn.get("started_ms") or 0)
        opened_ms = max(started_ms, int(turn.get("opened_ms") or started_ms))
        try:
            changed = self.pm_mailbox.mark_typed_turn_opened(
                seq,
                turn_started_ms=started_ms,
                turn_opened_ms=opened_ms,
                now_ms=now_ms,
            )
            return bool(changed)
        except Exception:  # noqa: BLE001
            return False

    def settle_turn_if_closed(self, turn_seq: int | None) -> None:
        """Settle what turn `turn_seq` read when that turn has already closed: its summary settled the mailbox before
        a Stop hook caught up with the words it took in mid-turn (`record_taken_in`), or the supervisor closed it on
        hc idle before the Stop hook came. No-op while the turn is still open (its own closure settles it)."""
        seq = int(turn_seq or 0)
        if seq <= 0 or not self.files.pm_mailbox.is_dir():
            return
        st = self.read()
        if int(st.get("last_summary_seq") or 0) < seq:
            return
        lt = st.get("last_turn") if isinstance(st.get("last_turn"), Mapping) else {}
        now_ms = self._now_ms()
        if int(lt.get("seq") or 0) == seq:
            if self._settle_closed_turn(lt, now_ms):
                self.sync_mailbox_projection(now_ms)
        else:  # a newer turn already closed too: this one's outcome is gone, settle without a guess
            if self._settle_closed_turn({"seq": seq, "id": "", "outcome": "closed", "ended_ms": now_ms}, now_ms):
                self.sync_mailbox_projection(now_ms)

    def _settle_closed_turn(self, lt: Mapping[str, Any], now_ms: int) -> bool:
        """G5 for the turn that just closed, on every closing path (Stop hook, agy transcript, hc idle, Esc): its
        consumed messages become answered (a batch whose turn did not reply goes back for another attempt), and on
        clean live-session closures (`replied`, `silent`, or Esc `interrupted`, not `errored` or crash/reset `aborted`)
        any pre-turn `typed` items on unhooked/pi sessions also settle as `answered` (B4)."""
        if not self.files.pm_mailbox.is_dir():
            return False
        try:
            seq = int(lt.get("seq") or 0)
            started_ms = int(lt.get("started_ms") or 0)
            opened_ms = max(started_ms, int(lt.get("opened_ms") or started_ms))
            fallback_typed = (
                bool(lt.get("confirmed"))
                and not bool(lt.get("aborted"))
                and self._lacks_prompt_receipt(
                    str(lt.get("agent_kind") or ""),
                    bool(lt.get("hook_confirmed")),
                )
            )
            if fallback_typed and seq > 0 and (started_ms > 0 or opened_ms > 0):
                self.pm_mailbox.mark_typed_turn_opened(
                    seq,
                    turn_started_ms=started_ms,
                    turn_opened_ms=opened_ms,
                    now_ms=now_ms,
                )
            changed = self.pm_mailbox.settle_closed_turn(
                seq,
                str(lt.get("id") or ""),
                str(lt.get("outcome") or "silent"),
                ended_ms=int(lt.get("ended_ms") or now_ms),
                turn_started_ms=started_ms if fallback_typed else 0,
                turn_opened_ms=opened_ms if fallback_typed else 0,
                settle_typed_on_reply=fallback_typed,
                now_ms=now_ms,
            )
            return bool(changed)
        except Exception:  # noqa: BLE001 - settling is retried by the next closure's catch-all; never fail the turn
            return False

    def _catch_up_journal_unlocked(self, st: dict[str, Any], cfg: TurnConfig) -> tuple[dict[str, Any], bool]:
        jpath = self.files.pm_turn_journal
        if not jpath.is_file():
            return st, False
        offset = int(st.get("journal_offset") or 0)
        rows, new_offset = _read_jsonl_lines_from(jpath, offset)
        if not rows and new_offset == offset:
            return st, False
        prev_lt = st.get("last_turn") if isinstance(st.get("last_turn"), Mapping) else {}
        prev_lt_seq = int(prev_lt.get("seq") or 0)
        prev_lt_outcome = str(prev_lt.get("outcome") or "")
        cur = st
        now_ms = self._now_ms()
        for row in rows:
            cur = reduce_observation(cur, row, cfg)
            cur_kind = str(((cur.get("session") or {}) if isinstance(cur.get("session"), Mapping) else {}).get("agent_kind") or cur.get("agent_kind") or "")
            self._mark_typed_turn_opened(cur.get("turn"), cur_kind, now_ms)
        cur["journal_offset"] = new_offset
        summary_added = self._append_summary_if_new_unlocked(cur, now_ms)
        cur_lt = cur.get("last_turn") if isinstance(cur.get("last_turn"), Mapping) else {}
        cur_lt_seq = int(cur_lt.get("seq") or 0)
        cur_lt_outcome = str(cur_lt.get("outcome") or "")
        if not summary_added and cur_lt_seq > 0 and cur_lt_seq == prev_lt_seq and cur_lt_outcome != prev_lt_outcome:
            if self._settle_closed_turn(cur_lt, now_ms):
                self._refresh_mailbox_projection_in_state(cur, now_ms)
        return cur, True

    def read(self) -> dict[str, Any]:
        """Read `pm-turn.json` (auto-upgrading v1->v2 and catching up unreduced journal lines if present)."""
        st, _ = self._read_raw_unlocked()
        jpath = self.files.pm_turn_journal
        if jpath.is_file():
            try:
                jsize = jpath.stat().st_size
            except OSError:
                jsize = 0
            if jsize != int(st.get("journal_offset") or 0):
                st, _ = self.sync_journal(tick_now=False)
        return st

    def _mutate(self, fn: Callable[[dict[str, Any]], dict[str, Any] | None], *, timeout: float = 5.0) -> dict[str, Any]:
        self.files.ensure()
        cfg = self.turn_config()
        with file_lock(self.lock_path, timeout=timeout, lock_fn=lock_file, unlock_fn=unlock_file):
            cur, upgraded = self._read_raw_unlocked()
            cur, caught_up = self._catch_up_journal_unlocked(cur, cfg)
            nxt = fn(cur)
            if nxt is None:
                if upgraded or caught_up:
                    return self._write_state_unlocked(cur, self._now_ms())
                return cur
            return self._write_state_unlocked(nxt, self._now_ms())

    def append_observation(
        self,
        obs: Mapping[str, Any],
        *,
        reduce_now: bool = True,
        timeout: float = 5.0,
    ) -> dict[str, Any]:
        """Append one observation line with a strictly monotonic `seq` to `pm-turn-journal.jsonl`."""
        self.files.ensure()
        cfg = self.turn_config()
        now_ms = int(obs.get("t") or self._now_ms())
        with file_lock(self.lock_path, timeout=timeout, lock_fn=lock_file, unlock_fn=unlock_file):
            cur, upgraded = self._read_raw_unlocked()
            cur, caught_up = self._catch_up_journal_unlocked(cur, cfg)
            record, rotated = _append_journal_entry_unlocked(
                cur, self.files.pm_turn_journal, self.files.pm_turn_journal_prev, obs, now_ms, "pm",
            )
            if reduce_now:
                cur, _ = self._catch_up_journal_unlocked(cur, cfg)
                self._write_state_unlocked(cur, now_ms)
            elif upgraded or caught_up or rotated:
                self._write_state_unlocked(cur, now_ms)
            return record

    def sync_journal(
        self,
        *,
        tick_now: bool = True,
        cfg: TurnConfig | None = None,
        timeout: float = 5.0,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Catch up any unreduced lines in `pm-turn-journal.jsonl` and optionally advance `tick()`."""
        pm_turn = self.files.pm_turn
        jpath = self.files.pm_turn_journal
        raw_cached = _read_json_dict_cached(pm_turn, copy=False)
        try:
            j_size = os.stat(jpath).st_size
        except OSError:
            j_size = -1
        if raw_cached is None and j_size < 0:
            return self._default_state(), []
        now_ms = self._now_ms()
        if (
            isinstance(raw_cached, dict)
            and raw_cached.get("version") == 2
            and isinstance(raw_cached.get("turn"), dict)
            and isinstance(raw_cached["turn"].get("evidence"), dict)
            and raw_cached["turn"].get("phase") == "idle"
            and raw_cached["turn"].get("health") == "ok"
            and not raw_cached["turn"].get("health_reason")
            and not raw_cached["turn"].get("suspect_since_ms")
            and raw_cached.get("incident") is None
            and (j_size < 0 or j_size == int(raw_cached.get("journal_offset") or 0))
        ):
            lt = raw_cached.get("last_turn")
            lt_seq = int(lt.get("seq") or 0) if isinstance(lt, dict) else 0
            if lt_seq <= int(raw_cached.get("last_summary_seq") or 0):
                cur_fast = _clone_json(raw_cached)
                if tick_now:
                    cur_fast["updated_ms"] = max(int(cur_fast.get("updated_ms") or 0), now_ms)
                return cur_fast, []
        c = cfg or self.turn_config()
        with file_lock(self.lock_path, timeout=timeout, lock_fn=lock_file, unlock_fn=unlock_file):
            cur, upgraded = self._read_raw_unlocked()
            cur, caught_up = self._catch_up_journal_unlocked(cur, c)
            due_actions: list[dict[str, Any]] = []
            tick_changed = False
            if tick_now:
                prev_sig = _tick_signature(cur)
                cur, due_actions = tick_state(cur, now_ms, c)
                tick_changed = _tick_signature(cur) != prev_sig
                if self._append_summary_if_new_unlocked(cur, now_ms):
                    tick_changed = True
            if upgraded or caught_up or tick_changed:
                cur = self._write_state_unlocked(cur, now_ms)
            return cur, due_actions

    def consume_occupation_hint(self, *, now_ms: int | None = None, cooldown_ms: int = OCCUPATION_HINT_COOLDOWN_MS) -> dict[str, Any] | None:
        """Atomically pop a pending over-budget occupation hint if not rate-limited (§3.8 O-c)."""
        if not self.files.pm_turn.is_file() and not self.files.pm_turn_journal.is_file():
            return None
        ts = self._now_ms() if now_ms is None else int(now_ms)
        popped: dict[str, Any] | None = None

        def _take(st: dict[str, Any]) -> dict[str, Any] | None:
            nonlocal popped
            pending = st.get("pending_occupation_hint")
            if not isinstance(pending, dict):
                return None
            last_ms = int(st.get("last_occupation_hint_ms") or 0)
            st["pending_occupation_hint"] = None
            if last_ms > 0 and (ts - last_ms) < cooldown_ms:
                return st
            st["last_occupation_hint_ms"] = ts
            popped = dict(pending)
            return st

        self._mutate(_take)
        return popped

    def read_journal_entries(
        self,
        *,
        since_ms: int | None = None,
        limit: int = 2000,
    ) -> list[dict[str, Any]]:
        """Read journal entries across rotated `.1.jsonl` + active `.jsonl`, filtered by `since_ms`."""
        return _read_journal_entries(
            self.files.pm_turn_journal_prev,
            self.files.pm_turn_journal,
            since_ms=since_ms,
            limit=limit,
        )

    def begin_turn(
        self,
        *,
        terminal: str = "",
        agent_kind: str = "",
        cause: str = "user",
        batch: list[int] | None = None,
        msg_ids: list[str] | tuple[str, ...] = (),
        terminal_turn: int = 0,
        session_id: str = "",
        from_hook: bool = False,
        fg_pid: int | None = None,
    ) -> int:
        """Emit a turn-start observation (`hook_prompt` or `send_submitted`) and return `turn.seq`."""
        clean_term = terminal[3:] if terminal.startswith("hc:") else terminal
        obs: dict[str, Any] = {
            "src": "hook" if from_hook else "pm",
            "kind": "hook_prompt" if from_hook else "send_submitted",
            "terminal": clean_term,
            "agent_kind": str(agent_kind or ""),
            "cause": str(cause or "user"),
            "msg_ids": [str(m) for m in msg_ids if m],
            "hc_turn": int(terminal_turn or 0),
            "session_id": str(session_id or ""),
        }
        if fg_pid is not None:
            obs["fg_pid"] = int(fg_pid)
        if batch:
            obs["batch"] = list(batch)
        if not from_hook:
            obs["started"] = True
        self.append_observation(obs, reduce_now=True)
        st = self.read()
        tseq = max(1, int(st.get("turn_seq") or 0))
        # What a hook read for this turn (consumed, `PENDING_TURN`) now belongs to it, whichever agent or path
        # started it (Claude/Codex hooks, the agy transcript, a typed batch), so its closure settles it (G5).
        try:
            self.bind_turn_to_consumed(f"seq:{tseq}", turn_seq=tseq)
        except Exception:  # noqa: BLE001 - a mailbox hiccup never fails the turn record
            pass
        return tseq

    def note_activity(
        self,
        *,
        kind: str = "tool",
        tool: str = "",
        summary: str = "",
        terminal_working: bool = False,
        status_ms: int = 0,
        preamble: str = "",
        src: str = "watcher",
    ) -> None:
        """Emit a step-level activity observation into the journal."""
        now_ms = self._now_ms()
        if terminal_working:
            cur = self.read()
            if cur.get("phase") == "idle":
                self.append_observation(
                    {
                        "src": src,
                        "kind": "hc_state",
                        "state": "live",
                        "status": "working",
                        "status_ms": int(status_ms or now_ms),
                        "reported": True,
                        "t": now_ms,
                    },
                    reduce_now=True,
                )
        is_tool = kind == "tool" and bool(str(tool or "").strip() or str(summary or "").strip())
        if is_tool:
            obs: dict[str, Any] = {
                "src": src,
                "kind": "step_tool_start",
                "tool": str(tool or ""),
                "summary": str(summary or "").strip()[:80],
                "t": now_ms,
            }
            if preamble:
                obs["preamble"] = str(preamble).strip()[:120]
        else:
            obs = {"src": src, "kind": "step_tool_end", "t": now_ms}
        self.append_observation(obs, reduce_now=True)

    @staticmethod
    def reply_cause(st: Mapping[str, Any], seq: int, *, current: bool) -> dict[str, Any]:
        cause = (st.get("turn_causes") or {}).get(str(seq))
        if isinstance(cause, dict):
            return {k: cause[k] for k in ("after", "batch") if k in cause}
        if current and st.get("cause") == "deliver" and st.get("batch"):
            return {"after": "deliver", "batch": list(st["batch"])}
        return {}

    def end_turn(self, *, expected_seq: int | None = None, has_reply: bool | None = None) -> dict[str, Any]:
        """Close the active turn (unless a newer `turn_seq` already started) and return any `after`/`batch` cause."""
        if not self.files.pm_turn.is_file() and not self.files.pm_turn_journal.is_file():
            return {}
        cause_out: dict[str, Any] = {}

        def _pop_cause(st: dict[str, Any]) -> dict[str, Any]:
            nonlocal cause_out
            cur_seq = int(st.get("turn_seq") or 0)
            target_seq = cur_seq if expected_seq is None else int(expected_seq)
            causes = dict(st.get("turn_causes") or {})
            cause_out = self.reply_cause(st, target_seq, current=expected_seq is None)
            causes.pop(str(target_seq), None)
            st["turn_causes"] = causes
            return st

        self._mutate(_pop_cause)
        obs: dict[str, Any] = {"src": "hook", "kind": "hook_stop"}
        if expected_seq is not None:
            obs["expected_seq"] = int(expected_seq)
        if has_reply is not None:
            obs["has_reply"] = bool(has_reply)
        self.append_observation(obs, reduce_now=True)
        return cause_out

    def turn_state(self, term: str) -> tuple[str, int]:
        """Return `("stopped"|"working"|"", turn_seq)` for `term` from `pm-turn.json`."""
        if not self.files.pm_turn.is_file() and not self.files.pm_turn_journal.is_file():
            return "", 0
        st = self.read()
        clean_term = term[3:] if term.startswith("hc:") else term
        if "/" in clean_term:
            clean_term = clean_term.rsplit("/", 1)[-1]
        sess_term = str((st.get("session") or {}).get("terminal") or st.get("terminal") or "")
        if "/" in sess_term:
            sess_term = sess_term.rsplit("/", 1)[-1]
        if sess_term and clean_term and sess_term != clean_term:
            return "", 0
        seq = int(st.get("turn_seq") or 0)
        if st.get("inflight"):
            return "working", seq
        if seq <= 0:
            return "", 0
        if st.get("phase") == "idle":
            return "stopped", seq
        if st.get("phase") in ("working", "stalled"):
            return "working", seq
        return "", seq

    def is_turn_stopped(self, term: str) -> bool:
        """True when `pm-turn.json` has explicitly observed at least one completed turn for `term` and is now `idle`."""
        return self.turn_state(term)[0] == "stopped"

    def _consume_anchored_prompts(self, text: str, turn_id: str, env_id: str, msg_id: str) -> list[tuple[str, str]]:
        """Return (matched message ID, unmatched text) parts in transcript order, or [] for no anchors."""
        remaining = text.replace("\r\n", "\n")
        parts: list[tuple[str, str]] = []
        archived = None
        markers = user_anchors(remaining)
        while marker := next(markers, None):
            anchor = marker.group(1)
            if env_id and env_id != anchor:
                continue
            item = self.pm_mailbox.get(anchor)
            if item is None:
                # Completed envelope bodies age out of the mailbox. The original conversation row is durable.
                if archived is None:
                    archived = {e["env_id"]: e for e in self.ctx.store.all_events(self.slug)
                                if e.get("type") == "user" and e.get("env_id") and e.get("msg_id")}
                body = archived.get(anchor)
            elif item.envelope.kind == "chat.user":
                body = item.envelope.body
            else:
                continue
            if not body or not body.get("msg_id") or (msg_id and msg_id != body["msg_id"]):
                continue
            payload = remaining[marker.end():].strip()
            sent = str(body["text"]).replace("\r\n", "\n").strip()
            # Match the complete literal body first, even when a coalesced turn spans hundreds of lines.
            if payload.startswith(sent + "\n"):
                rest = payload[len(sent):].strip()
                first = rest.partition("\n")[0]
                if _is_path_line(first) or _IMAGE_MARK_RE.fullmatch(first) or first in _FILES_HEADER_SET:
                    continue
            elif payload.startswith(sent) and _GLUED_NEXT_ANCHOR_RE.match(payload[len(sent):]):
                # A second user envelope was pasted onto the end of this line without a newline.
                rest = payload[len(sent):].strip()
            elif (
                payload.startswith(sent)
                and payload[len(sent):]
                and not split_trailing_internal_block(payload[len(sent):])[0].strip()
                and bool(split_trailing_internal_block(payload[len(sent):])[1])
            ):
                # An internal `[from pm.py supervisor|deliver ...]` block was glued directly to the end of this line.
                rest = ""
            else:
                match = match_coalesced_prompt_prefix(payload, [body])
                if not match:
                    continue
                _, rest = match
            if item and item.state in ("accepted", "typed"):
                if item.state == "accepted" and not (item.intent or item.meta.get("user_anchor")):
                    continue
                self.pm_mailbox.transition(anchor, "consumed", from_states=("accepted", "typed"),
                                           turn_id=turn_id or PENDING_TURN, clear_intent=True)
            before = remaining[:marker.start()].strip()
            if before:
                parts.append(("", before))
            parts.append((str(body["msg_id"]), ""))
            remaining = rest
            markers = user_anchors(remaining)
        if parts and remaining:
            parts.append(("", remaining))
        return parts

    def consume_ui_prompt(
        self, raw_text: str, *, turn_id: str = "", env_id: str = "", msg_id: str = "",
        observed_ms: int | None = None, observed_precision_ms: int = 1,
    ) -> tuple[bool, list[str], str]:
        """Associate a hook/transcript prompt with already logged UI sends and return any terminal remainder."""
        text = str(raw_text or "").strip()
        if not text:
            return False, [], text
        parts = []
        if "#env_" in text and self.files.pm_mailbox.is_dir():
            parts = self._consume_anchored_prompts(text, turn_id, env_id, msg_id)
        if parts:
            # Structured IDs describe the anchored send. A neighbouring plain segment can be an older send.
            env_id = msg_id = ""
        ids = []
        remainder = []
        for anchored_id, fragment in parts or [("", text)]:
            if anchored_id:
                ids.append(anchored_id)
            else:
                matched, rest = self._consume_unmarked_prompt(
                    fragment, turn_id, env_id, msg_id, observed_ms, observed_precision_ms,
                )
                ids.extend(matched)
                if rest:
                    remainder.append(rest)
        return not remainder, ids, "\n".join(remainder)

    def _consume_unmarked_prompt(
        self, text: str, turn_id: str, env_id: str, msg_id: str,
        observed_ms: int | None, observed_precision_ms: int,
    ) -> tuple[list[str], str]:
        now_ms = self._now_ms()
        seen_ms = now_ms if observed_ms is None else observed_ms
        remainder = text
        matched_ids: list[str] = []
        mailbox = self.pm_mailbox
        anchor_match = None
        if not env_id and not msg_id and self.files.pm_mailbox.is_dir():
            # A standalone terminal anchor must accompany its own payload. A reference to an envelope
            # in an ordinary user question must still be logged.
            anchor = extract_env_id(text)
            token = "#" + anchor
            if anchor and token in (text.split(maxsplit=1)[0], text.rsplit(maxsplit=1)[-1]):
                entry = mailbox.get(anchor)
                if entry and entry.envelope.kind == "chat.user":
                    payload = (text[len(token):] if text.startswith(token) else text[:-len(token)]).strip()
                    anchor_match = match_coalesced_prompt_prefix(payload, [entry.envelope.body], prefix_candidates=(0,))
                    if anchor_match:
                        env_id = anchor

        hits = []
        if env_id or msg_id:
            if not self.files.pm_mailbox.is_dir():
                return [], text
            item = mailbox.get(env_id) if env_id else mailbox.get_by_key(f"ui:{self.slug}:{msg_id}")
            if item is None or item.envelope.kind != "chat.user":
                return [], text
            mid = str(item.envelope.body.get("msg_id") or "")
            if msg_id and mid != msg_id:
                return [], text
            match = anchor_match or match_coalesced_prompt_prefix(text, [item.envelope.body], prefix_candidates=(0,))
            if match is None:
                return [], text
            _, remainder = match
            if item.state in ("consumed", "answered"):
                return [mid], remainder
            if item.state != "typed" and not (item.state == "accepted" and item.intent):
                return [], text
            hits = [item]
        elif self.files.pm_mailbox.is_dir():
            items = []
            recent = []
            # An older unmarked prompt may have a timestamp truncated to a whole second.
            latest_ms = seen_ms + observed_precision_ms - 1
            for item in mailbox.active_items(("typed", "accepted")):
                if item.envelope.kind != "chat.user" or item.meta.get("user_anchor"):
                    continue
                sent_ms = item.typed_ms or int((item.intent or {}).get("at_ms") or 0)
                age = seen_ms - sent_ms
                deferred = turn_id or item.intent or item.meta.get("typed_while_working")
                window = UNHOOKED_TTL_MS if deferred else DIRECT_ECHO_WINDOW_MS
                if (not sent_ms or latest_ms < item.accepted_ms
                        or latest_ms < sent_ms - PREFIX_ECHO_WINDOW_MS or age > window):
                    continue
                # While hc is waiting on a draft the paste can occur anywhere in this send attempt.
                # Once hc acknowledges it, measure from completion, including a hook just before the ack.
                if item.state == "accepted":
                    if latest_ms < sent_ms:
                        continue
                    near_paste = age <= PM_SEND_TIMEOUT_S * 1000
                else:
                    near_paste = abs(age) <= PREFIX_ECHO_WINDOW_MS
                if near_paste:
                    recent.append(len(items))
                items.append(item)
            bodies = [it.envelope.body for it in items]
            # Only a concrete path unique to one pending message anchors a noisy echo without an ID.
            owners: dict[str, set[int]] = {}
            for i, body in enumerate(bodies):
                for path in _prompt_parts(str(body.get("text") or ""))[1]:
                    if _is_path_line(path):
                        owners.setdefault(path, set()).add(i)
            unique = {next(iter(indices)) for indices in owners.values() if len(indices) == 1}
            match = match_coalesced_prompt_prefix(text, bodies, prefix_candidates=tuple(i for i in recent if i in unique))
            if match is not None:
                indices, remainder = match
                hits = [items[i] for i in indices]

        for item in hits:
            mailbox.transition(item.envelope.env_id, "consumed", now_ms=now_ms,
                               from_states=("accepted", "typed"), turn_id=turn_id or PENDING_TURN, clear_intent=True)
            mid = item.envelope.body.get("msg_id")
            if mid:
                matched_ids.append(str(mid))

        if self.files.pm_turn.is_file():
            def _apply(st: dict[str, Any]) -> dict[str, Any] | None:
                nonlocal matched_ids, remainder
                pool = [p for p in st.get("unhooked_ui_prompts") or [] if isinstance(p, dict)
                        and int(p.get("at_ms") or 0) >= now_ms - UNHOOKED_TTL_MS]
                # Older installations tracked sends in pm-turn.json. Retire only the corresponding markers.
                if hits:
                    indices = [i for i, p in enumerate(pool) if p.get("msg_id") in matched_ids]
                else:
                    match = match_coalesced_prompt_prefix(text, pool)
                    if not match:
                        return None
                    indices, remainder = match
                    matched_ids = [str(pool[i]["msg_id"]) for i in indices if pool[i].get("msg_id")]
                if not indices:
                    return None
                st["unhooked_ui_prompts"] = [p for i, p in enumerate(pool) if i not in indices]
                return st

            self._mutate(_apply)
        return matched_ids, remainder

    def bind_turn_to_consumed(self, turn_id: str, *, turn_seq: int = 0) -> None:
        """Bind `turn_id` onto any recently `consumed` mailbox items lacking a `bound_turn_id`."""
        if not self.files.pm_mailbox.is_dir():
            return
        now_ms = self._now_ms()
        for item in self.pm_mailbox.active_items(("consumed",)):
            if item.bound_turn_id and item.bound_turn_id != PENDING_TURN:
                continue
            self.pm_mailbox.transition(
                item.envelope.env_id,
                "consumed",
                now_ms=now_ms,
                turn_id=turn_id,
                meta={**item.meta, **({"turn_seq": int(turn_seq)} if turn_seq > 0 else {})},
            )

    def _user_event_receipt(self, item: MailboxItem, msg_id: str, now_ms: int) -> dict[str, Any]:
        """Publish the original envelope, or recover its event if a concurrent/retried send wrote it."""
        accepted_ms = item.envelope.created_ms or now_ms
        stamp = datetime.datetime.fromtimestamp(accepted_ms / 1000).astimezone()
        fields = {
            "at": stamp.strftime("%Y-%m-%d %H:%M:%S"), "at_ms": accepted_ms, "tz": local_tz_offset(stamp),
            "type": "user", "source": "ui", "msg_id": msg_id, "env_id": item.envelope.env_id,
            "text": item.envelope.body.get("text", ""),
        }
        if item.envelope.body.get("question"):
            fields["question"] = item.envelope.body["question"]
        offset, stored = self.ctx.store.append_event_receipt(
            self.slug, fields, dedup_since=0, dedup_field="msg_id", lookup_only=bool(item.meta.get("compacted")),
        )
        if offset:
            return {"offset": offset, **{k: stored[k] for k in ("seq", "at_ms") if k in stored}}
        return {k: item.meta[k] for k in ("seq", "offset", "at_ms") if k in item.meta}

    def send_user_message(
        self,
        *,
        msg_id: str,
        text: str,
        question: str = "",
        expected_target: str = "",
    ) -> dict[str, Any]:
        """G1 lock-and-enqueue a UI user message into `pm://<slug>` `MailboxStore` and return immediately."""
        clean_id = str(msg_id or "").strip()
        if not MSG_ID_RE.match(clean_id):
            raise ValueError(f"invalid msg_id: {msg_id!r}")
        body = str(text or "").strip()
        if not body:
            raise ValueError("message text must not be empty")
        scope = f"project:{self.slug}"
        findings = scan_text(body, scope=scope)
        if not findings and question:
            findings = scan_text(str(question), scope=scope)
        if findings:
            refs = ", ".join(dict.fromkeys(str(f["suggested_ref"]) for f in findings))
            raise SecretDetected(
                findings,
                self.ctx.config.tr(
                    f"suspected secret detected ({len(findings)} match(es); suggested: {refs}). "
                    "Use `pm.py secret set` or the app secret form instead.",
                    f"检测到疑似密钥（{len(findings)} 处；建议句柄：{refs}）。"
                    "请改用 `pm.py secret set` 或 app 安全表单录入后再用句柄引用。",
                ),
                stream="stdout",
            )

        reg = self.ctx.store.registration(self.slug)
        if reg is None:
            raise NotFound(f"no project {self.slug}")
        if reg.get("archived"):
            raise Refused(f"project {self.slug} is archived")
        repo = str(reg.get("repo") or self.repo or "")
        self.repo = repo
        ep = record_endpoint(reg)
        pane = str(reg.get("pane") or "")
        term = str((ep.hc_target if ep else "") or reg.get("terminal") or (pane[3:] if pane.startswith("hc:") else ""))
        if expected_target and not term and reg.get("runtime") != "tui":
            term = expected_target[3:] if expected_target.startswith("hc:") else expected_target
        if ep is None and term:
            ep = parse_legacy_endpoint(term, runtime_hint="hc")

        now_ms = self._now_ms()
        self.ensure_mailbox_migrated()

        should_queue_reason = ""
        seat = seat_snapshot(self.ctx, self.slug, reg)
        managed = bool(seat.get("foreground_host") and seat.get("agent_pid")
                       and seat.get("terminal") == (term or pane) and not reg.get("machine"))
        info = None if managed or not term else self.ctx.hc.get_raw(term, errors=True)
        term_live = isinstance(info, Mapping) and info.get("state") == "live"
        raw_status = info.get("status") if isinstance(info, Mapping) else None
        live_state = str(raw_status.get("state") or "") if isinstance(raw_status, Mapping) else str(raw_status or "")
        seat_busy = rotation_waiting(self.files, self.ctx.clock.time())

        idem_key = f"ui:{self.slug}:{clean_id}"
        offline_retry = None
        if not term_live and not managed:
            err = info.get("error") if isinstance(info, Mapping) else None
            gone = isinstance(info, Mapping) and (
                info.get("state") in ("finished", "exited", "removed")
                or isinstance(err, Mapping) and err.get("kind") in ("finished", "not_found")
            )
            should_queue_reason = "endpoint_gone" if gone and not seat_busy else "starting"
            if not (seat_busy or (term and self.files.seat_state.is_file())):
                offline_retry = self.pm_mailbox.get_by_key(idem_key)
                if offline_retry is None:
                    raise Refused("PM session is offline")
        elif live_state == "working" and info.get("reported") is not False:
            should_queue_reason = "pre_working"
        elif live_state == "blocked":
            should_queue_reason = "blocked_prompt"
        elif live_state == "error":
            should_queue_reason = "pm is error"

        sender = Principal.user(self.slug)
        if managed and (self.ctx.pane or self.ctx.hc_terminal):
            sender = resolve_local_principal(self.ctx, self.slug)
        env = Envelope(
            env_id=new_env_id(now_ms),
            idempotency_key=idem_key,
            schema_version=1,
            created_ms=now_ms,
            kind="chat.user",
            sender=sender,
            recipient=LogicalAddress.pm(self.slug),
            project=self.slug,
            cause={"kind": "ui_composer", "msg_id": clean_id, "question": question,
                   "local_user": not (self.ctx.pane or self.ctx.hc_terminal)},
            priority=P1_USER,
            body={"text": body, "msg_id": clean_id, "question": question},
            require_reply=True,
        )
        if offline_retry is not None:
            item, created = offline_retry, False
        else:
            item, created = self.pm_mailbox.enqueue(
                env,
                initial_state="accepted",
                now_ms=now_ms,
                hold_reason=should_queue_reason,
                target_endpoint_uid=ep.uid if ep is not None else "",
                endpoint_epoch=int(ep.epoch or 1) if ep is not None else 1,
                meta={"event_floor": self.files.conversation.stat().st_size if self.files.conversation.exists() else 0}
                if managed else None,
            )
        if managed:
            Operations(self.ctx, self.slug).record_ingress(clean_id, reg.get("agent"),
                input_category(item.envelope.body.get("text", body), self.slug), item.envelope.created_ms)

        if not created:
            if managed or (self.files.root / "operations.sqlite3").exists():
                previous = item.envelope.body.get("text")
                if previous != body:
                    try:
                        parsed = json.loads(body)
                    except ValueError:
                        parsed = None
                    if isinstance(parsed, dict) and parsed.get("action") == "submit":
                        requested = submitted_intent(parsed, clean_id)
                        ops = Operations(self.ctx, self.slug)
                        saved = ops.row(ops.operation_id(clean_id))
                        if saved is not None and json.loads(saved["intent"]) != requested:
                            raise VersionConflict("idempotency_conflict")
                        if previous and not saved:
                            try:
                                equivalent = json.loads(previous) == parsed
                            except ValueError:
                                equivalent = False
                            if not equivalent:
                                raise VersionConflict("idempotency_conflict")
                    elif previous:
                        raise VersionConflict("idempotency_conflict")
        # A retry can arrive between the durable enqueue and the first sender's turn commit.
        # Publish the original envelope under turn -> event/mailbox locks. On recovery its
        # project msg_id identifies the same user row across envelope migrations.
        receipt = {}
        queued_count = 0

        def _commit_enqueue(st: dict[str, Any]) -> dict[str, Any] | None:
            nonlocal queued_count
            # Wake the reader now. Its turn lock acquisition orders delivery after this publication.
            if item.state == "accepted":
                with contextlib.suppress(OSError):
                    self.ctx.home.deliver_wake(self.slug).touch()
            recent = st["recent_msg_ids"]
            previous = recent.get(clean_id)
            if not created and isinstance(previous, dict) and previous.get("offset"):
                receipt.update(previous)
                queued_count = len(self.pm_mailbox.active_items(("accepted",)))
                return None
            receipt.update(self._user_event_receipt(item, clean_id, now_ms))
            if receipt:
                recent[clean_id] = receipt
            if repo and created:
                self.files.turn_cause.unlink(missing_ok=True)
            inbox, summary, queued_count = self.pm_mailbox.turn_projection(now_ms)
            st["inbox"] = inbox
            st["undelivered"] = stored_undelivered(summary)
            return st

        self._mutate(_commit_enqueue)
        reason = item.hold_reason or item.last_error
        if item.state == "accepted" and should_queue_reason == "endpoint_gone":
            reason = "endpoint_gone"
        elif item.state == "accepted" and reason in ("", "typing") and (item.intent or {}).get("pre_working"):
            reason = "pre_working"
        elif item.state == "typed" and item.meta.get("typed_while_working"):
            reason = "pre_working"
        delivered = item.state in ("typed", "consumed", "answered")
        return {
            "ok": True,
            "status": "delivered" if delivered else ("queued" if reason else "accepted"),
            "state": item.state,
            **({"deduped": True} if not created else {}),
            "env_id": item.envelope.env_id,
            "mailbox_seq": item.seq,
            "msg_id": clean_id,
            **receipt,
            "reason": reason,
            "queued_count": queued_count,
            "server_now_ms": now_ms,
        }

    def record_recent_receipt(self, msg_id: str, receipt: Mapping[str, Any]) -> None:
        """Store an idempotent receipt entry in `pm-turn.json` without enqueuing or waking the PM."""
        clean_id = str(msg_id or "").strip()
        if not clean_id:
            return
        entry = dict(receipt)

        def _store(st: dict[str, Any]) -> dict[str, Any]:
            st.setdefault("recent_msg_ids", {})[clean_id] = entry
            return st

        self._mutate(_store)

    def interrupt_pm(self) -> dict[str, Any]:
        """Send an interrupt (`SIGINT` via `LocalHcTransport.interrupt`) to the active PM terminal."""
        reg = self.ctx.store.registration(self.slug)
        if reg is None:
            raise NotFound(f"no project {self.slug}")
        ep = record_endpoint(reg)
        pane = str(reg.get("pane") or "")
        term = str((ep.hc_target if ep else "") or reg.get("terminal") or (pane[3:] if pane.startswith("hc:") else ""))
        if not term:
            raise Refused("PM has no desktop terminal to interrupt")
        target_ep = ep or parse_legacy_endpoint(term, runtime_hint="hc")
        if target_ep is None:
            raise Refused("PM has no desktop terminal to interrupt")
        res = LocalHcTransport(self.ctx).interrupt(target_ep, timeout_s=5.0)
        if res.status == "endpoint_gone":
            raise Refused(f"hc:{term} is offline")
        if res.status in ("partitioned", "rejected"):
            raise Refused(res.detail or f"could not interrupt hc:{term}")
        outcome = res.status or "unknown"
        now_ms = self._now_ms()
        self.append_observation(
            {
                "src": "ui",
                "kind": "interrupt_sent",
                "t": now_ms,
                "terminal": term,
                "outcome": outcome,
            },
            reduce_now=True,
        )
        return {
            "ok": True,
            "terminal": term,
            "outcome": outcome,
            "key_sent": res.key_sent,
            "interrupted_ms": now_ms,
            "server_now_ms": now_ms,
        }

    def log_stall_diagnostic(self, term: str, cur_seq: int, idle_ms: int, detail: str = "") -> None:
        """Append a diagnostic stall line to `pm-stall.log` (never `conversation.jsonl`)."""
        stamp = self.ctx.clock.now_sec()
        mins = max(1, int(idle_ms // 60_000))
        extra = f" detail={detail}" if detail else ""
        line = f"{stamp} [{self.slug}] hc:{term} turn_seq={cur_seq} idle_min={mins}{extra}\n"
        with contextlib.suppress(OSError):
            self.ctx.home.pm_stall_log.parent.mkdir(parents=True, exist_ok=True)
            with open(self.ctx.home.pm_stall_log, "a", encoding="utf-8") as f:
                f.write(line)

    def drain_outbox_and_check_stall(self, term: str, info: Mapping[str, Any]) -> float | None:
        """Migrate legacy outbox entries into `pm_mailbox`, sync UI projection, and advance stall clock via `tick()`."""
        if not self.files.pm_turn.is_file() and not self.files.pm_turn_journal.is_file() and not self.repo and not self.files.pm_mailbox.is_dir():
            return None
        now_ms = self._now_ms()
        self.ensure_mailbox_migrated()
        self.sync_mailbox_projection(now_ms)
        st = self.read()
        cur_term_turn = int(info.get("turn") or 0) if isinstance(info, Mapping) else 0
        raw_status = info.get("status") if isinstance(info, Mapping) else None
        live_state = str(raw_status.get("state") or "") if isinstance(raw_status, Mapping) else str(raw_status or "")

        # Feed current hc status into journal if it changed since last observation, then tick.
        st_cur = st
        hc_ev = ((st_cur.get("turn") or {}).get("evidence") or {}).get("hc") or {}
        term_status_ms = int(info.get("status_ms") or 0) if isinstance(info, Mapping) else 0
        if (
            live_state
            and (
                str(hc_ev.get("state") or "") != live_state
                or int(hc_ev.get("status_ms") or 0) != term_status_ms
                or int(hc_ev.get("turn") or 0) != cur_term_turn
            )
            and (st_cur.get("phase") != "idle" or live_state != "working")
        ):
            self.append_observation(
                {
                    "src": "supervisor",
                    "kind": "hc_state",
                    "t": now_ms,
                    "state": str(info.get("state") or "live") if isinstance(info, Mapping) else "live",
                    "status": live_state,
                    "status_ms": term_status_ms,
                    "turn": cur_term_turn,
                    "reported": bool(raw_status),
                },
                reduce_now=True,
            )

        st_after, due_actions = self.sync_journal(tick_now=True)
        turn_v2 = st_after.get("turn") or {}
        cur_seq = int(turn_v2.get("seq") or 0)
        if turn_v2.get("health") == "stalled" and self.repo:
            if cur_seq > 0 and cur_seq not in self._logged_stall_seqs:
                idle_ms = max(0, now_ms - int(turn_v2.get("last_progress_ms") or turn_v2.get("started_ms") or now_ms))
                act_sum = str((turn_v2.get("activity") or {}).get("summary") or turn_v2.get("health_reason") or "").strip()
                self.log_stall_diagnostic(term, cur_seq, idle_ms, act_sum)
                self._logged_stall_seqs.add(cur_seq)
        elif str(turn_v2.get("phase") or "idle") != "idle":
            if any(a.get("kind") == "probe_screen" and a.get("interval_ms") == 1_000 for a in due_actions):
                return 1.0
            return 5.0
        if any(it.envelope.priority < 4 for it in self.pm_mailbox.pending_for_endpoint()):
            return 0.5
        return None

    def _resolve_pm_transcript(self, reg: Mapping[str, Any]) -> tuple[Path | None, str]:
        agent_kind = str(reg.get("agent") or "").strip().lower()
        adapter = adapter_for(agent_kind)
        tpath = adapter.transcript_path(
            reg,
            self.files,
            claude_projects=self.ctx.agents.claude_projects,
            codex_sessions=getattr(self.ctx, "codex_sessions", None),
        )
        if tpath is not None:
            return tpath, adapter.kind if adapter.kind != "other" else agent_kind
        # Fallback when `agent` is unset on registration: check `agent_session.path` directly.
        sess = reg.get("agent_session") if isinstance(reg.get("agent_session"), Mapping) else {}
        raw_p = str(sess.get("path") or sess.get("transcript") or "").strip()
        if raw_p and Path(raw_p).is_file():
            return Path(raw_p), str(sess.get("kind") or agent_kind or "claude")
        return None, agent_kind

    def live_snapshot(
        self,
        reg: Mapping[str, Any] | None,
        live_pm: Mapping[str, Any] | None = None,
        *,
        term_info: Mapping[str, Any] | None = None,
        supervised: bool = True,
    ) -> dict[str, Any]:
        """Compute a read-only v1-shaped live PM turn snapshot (compatibility wrapper over reducer + v1 projection)."""
        now_ms = self._now_ms()
        st = self.read() if (self.files.pm_turn.is_file() or self.files.pm_turn_journal.is_file()) else self._default_state()
        outbox_len = len(st.get("outbox") or [])
        if not isinstance(reg, Mapping):
            return {"phase": "offline", "queued_count": outbox_len}

        live_status = ""
        status_msg = ""
        if isinstance(term_info, Mapping):
            raw_s = term_info.get("status")
            if isinstance(raw_s, Mapping):
                live_status = str(raw_s.get("state") or "")
                status_msg = str(raw_s.get("msg") or raw_s.get("message") or "")
            elif isinstance(raw_s, str):
                live_status = raw_s
        elif isinstance(live_pm, Mapping):
            live_status = str(live_pm.get("agent_status") or live_pm.get("status") or "")

        if live_status == "offline":
            return {
                "phase": "starting" if rotation_waiting(self.files, self.ctx.clock.time()) else "offline",
                "turn_seq": int(st.get("turn_seq") or 0),
                "queued_count": outbox_len,
            }

        bg_shells = 0
        m_bg = _BG_SHELL_MSG_RE.search(status_msg)
        if m_bg:
            bg_shells = int(m_bg.group(1) or 1)
        elif live_status == "working" and st.get("phase") == "idle" and isinstance(term_info, Mapping):
            bg_cmds = self.ctx.procs.background_work(term_info)
            if bg_cmds:
                bg_shells = len(bg_cmds)

        if live_status == "blocked":
            return {
                "phase": "blocked",
                "turn_seq": int(st.get("turn_seq") or 0),
                "bg_shells": bg_shells,
                "queued_count": outbox_len,
            }

        if live_status == "error":
            return {
                "phase": "idle",
                "turn_seq": int(st.get("turn_seq") or 0),
                "bg_shells": bg_shells,
                "queued_count": outbox_len,
            }

        if live_status in ("idle", "done"):
            started_ms = int(st.get("started_ms") or 0)
            if st.get("phase") == "working" and started_ms > 0 and (now_ms - started_ms) < 2500:
                v1 = project_v1_turn(st, now_ms, supervised=supervised)
                v1["bg_shells"] = bg_shells
                return v1
            return {
                "phase": "idle",
                "turn_seq": int(st.get("turn_seq") or 0),
                "bg_shells": bg_shells,
                "queued_count": outbox_len,
            }

        if live_status == "working" and bg_shells > 0 and (m_bg or st.get("phase") == "idle"):
            return {
                "phase": "idle",
                "turn_seq": int(st.get("turn_seq") or 0),
                "bg_shells": bg_shells,
                "queued_count": outbox_len,
            }

        if live_status != "working" and st.get("phase") not in ("working", "stalled"):
            return {
                "phase": "idle",
                "turn_seq": int(st.get("turn_seq") or 0),
                "bg_shells": bg_shells,
                "queued_count": outbox_len,
            }

        # Reconcile with live transcript tail & term status_ms in memory, then project v1.
        tpath, detected_kind = self._resolve_pm_transcript(reg)
        probe = probe_transcript_activity(tpath, detected_kind)
        term_status_ms = int(term_info.get("status_ms") or 0) if isinstance(term_info, Mapping) else 0
        term_turn = int(term_info.get("turn") or 0) if isinstance(term_info, Mapping) else 0

        sim = upgrade_state_v1_to_v2(st, cfg=self.turn_config())
        if live_status == "working":
            sim = reduce_observation(
                sim,
                {
                    "kind": "hc_state",
                    "t": term_status_ms or now_ms,
                    "state": "live",
                    "status": "working",
                    "status_ms": term_status_ms,
                    "turn": term_turn,
                    "reported": True,
                },
                self.turn_config(),
            )
        if probe["ended"] and bg_shells > 0 and probe["mtime_ms"] >= int((sim.get("turn") or {}).get("started_ms") or 0):
            return {
                "phase": "idle",
                "turn_seq": int(sim.get("turn_seq") or 0),
                "bg_shells": bg_shells,
                "queued_count": outbox_len,
            }
        started_ms = int((sim.get("turn") or {}).get("started_ms") or 0)
        if probe["mtime_ms"] >= max(0, started_ms - 2000):
            raw_act = probe["activity"]
            if isinstance(raw_act, Mapping) and raw_act.get("kind") == "tool":
                sim = reduce_observation(
                    sim,
                    {
                        "kind": "step_tool_start",
                        "t": probe["mtime_ms"],
                        "tool": str(raw_act.get("tool") or ""),
                        "summary": str(raw_act.get("summary") or ""),
                    },
                    self.turn_config(),
                )
            elif isinstance(raw_act, Mapping):
                sim = reduce_observation(
                    sim,
                    {"kind": "step_tool_end", "t": probe["mtime_ms"]},
                    self.turn_config(),
                )
        sim, _ = tick_state(sim, now_ms, self.turn_config())
        v1 = project_v1_turn(sim, now_ms, supervised=supervised)
        v1["bg_shells"] = bg_shells
        return v1


class EndpointTurnStore:
    """Per-endpoint turn observation journal (`obs-journal.jsonl`) and snapshot (`turn.state.json`) for
    worker terminals and remote endpoints (§4.6, §7 of pm-message-routing.md). Layer 2."""

    def __init__(
        self,
        ctx: Context,
        endpoint: Endpoint | str,
        *,
        repo: str | Path | None = None,
    ) -> None:
        self.ctx = ctx
        if isinstance(endpoint, Endpoint):
            self.endpoint = endpoint
        else:
            parsed = parse_legacy_endpoint(str(endpoint or ""), runtime_hint="hc")
            self.endpoint = parsed if parsed is not None else Endpoint(runtime="hc", machine=None, terminal=str(endpoint or ""))
        self.repo = str(repo or "")
        safe_uid = safe_endpoint_uid(self.endpoint)
        if self.repo:
            self.endpoint_dir = ctx.home.project_for(self.repo).endpoint_mailbox(safe_uid)
        else:
            self.endpoint_dir = ctx.home.endpoint_mailbox(safe_uid)
        self.state_path = self.endpoint_dir / "turn.state.json"
        self.journal_path = self.endpoint_dir / "obs-journal.jsonl"
        self.journal_prev_path = self.endpoint_dir / "obs-journal.0001.jsonl"
        self.lock_path = self.endpoint_dir / "turn.lock"

    def _now_ms(self) -> int:
        return int(self.ctx.clock.time() * 1000)

    def turn_config(self) -> TurnConfig:
        raw_cfg = None
        if self.ctx.config is not None:
            reader = getattr(self.ctx.config, "read", None)
            if callable(reader):
                raw_cfg = reader()
            if not isinstance(raw_cfg, Mapping):
                raw_cfg = getattr(self.ctx.config, "data", None)
        if isinstance(raw_cfg, Mapping):
            return worker_turn_config_from_dict(raw_cfg)
        return worker_turn_config_from_dict(None)

    def _default_state(self) -> dict[str, Any]:
        st = sync_compat_fields(default_state_v2(self.turn_config()))
        st["session"] = self.endpoint.to_dict()
        return st

    def _read_raw_unlocked(self, cfg: TurnConfig) -> tuple[dict[str, Any], bool]:
        try:
            raw = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return self._default_state(), False
        if not isinstance(raw, dict):
            return self._default_state(), False
        needs_upgrade = raw.get("version") != 2
        st = upgrade_state_v1_to_v2(raw, cfg=cfg)
        sess = st.get("session")
        if not (isinstance(sess, Mapping) and sess.get("terminal")):
            st["session"] = self.endpoint.to_dict()
        return st, needs_upgrade

    def _write_state_unlocked(self, st: dict[str, Any], now_ms: int) -> dict[str, Any]:
        st["updated_ms"] = max(int(st.get("updated_ms") or 0), now_ms)
        sync_compat_fields(st)
        self.endpoint_dir.mkdir(parents=True, exist_ok=True)
        payload = (json.dumps(st, ensure_ascii=False) + "\n").encode("utf-8")
        write_atomic(self.state_path, payload, replace_fn=replace_task_file)
        return st

    def _catch_up_journal_unlocked(self, st: dict[str, Any], cfg: TurnConfig) -> tuple[dict[str, Any], bool]:
        return _catch_up_journal_file(self.journal_path, st, cfg)

    def read(self) -> dict[str, Any]:
        cfg = self.turn_config()
        st, _ = self._read_raw_unlocked(cfg)
        if self.journal_path.is_file():
            try:
                jsize = self.journal_path.stat().st_size
            except OSError:
                jsize = 0
            if jsize != int(st.get("journal_offset") or 0):
                st, _ = self.sync_journal(tick_now=False, cfg=cfg)
        return st

    def append_observation(
        self,
        obs: Mapping[str, Any],
        *,
        reduce_now: bool = False,
        cfg: TurnConfig | None = None,
        timeout: float = 5.0,
    ) -> dict[str, Any]:
        self.endpoint_dir.mkdir(parents=True, exist_ok=True)
        c = cfg or self.turn_config()
        now_ms = int(obs.get("t") or self._now_ms())
        with file_lock(self.lock_path, timeout=timeout, lock_fn=lock_file, unlock_fn=unlock_file):
            cur, upgraded = self._read_raw_unlocked(c)
            cur, caught_up = self._catch_up_journal_unlocked(cur, c)
            record, rotated = _append_journal_entry_unlocked(
                cur, self.journal_path, self.journal_prev_path, obs, now_ms, "supervisor",
            )
            if reduce_now:
                cur, _ = self._catch_up_journal_unlocked(cur, c)
                self._write_state_unlocked(cur, now_ms)
            elif upgraded or caught_up or rotated:
                self._write_state_unlocked(cur, now_ms)
            return record

    def sync_journal(
        self,
        *,
        tick_now: bool = True,
        now_ms: int | None = None,
        cfg: TurnConfig | None = None,
        timeout: float = 5.0,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        c = cfg or self.turn_config()
        if not self.state_path.is_file() and not self.journal_path.is_file():
            return self._default_state(), []
        ts = self._now_ms() if now_ms is None else int(now_ms)
        self.endpoint_dir.mkdir(parents=True, exist_ok=True)
        with file_lock(self.lock_path, timeout=timeout, lock_fn=lock_file, unlock_fn=unlock_file):
            cur, upgraded = self._read_raw_unlocked(c)
            cur, caught_up = self._catch_up_journal_unlocked(cur, c)
            due_actions: list[dict[str, Any]] = []
            tick_changed = False
            if tick_now:
                prev_sig = _tick_signature(cur)
                cur, due_actions = tick_state(cur, ts, c)
                tick_changed = _tick_signature(cur) != prev_sig
            if upgraded or caught_up or tick_changed:
                cur = self._write_state_unlocked(cur, ts)
            return cur, due_actions

    def read_journal_entries(
        self,
        *,
        since_ms: int | None = None,
        limit: int = 2000,
    ) -> list[dict[str, Any]]:
        return _read_journal_entries(
            self.journal_prev_path,
            self.journal_path,
            since_ms=since_ms,
            limit=limit,
        )
