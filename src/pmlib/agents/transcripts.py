"""Agent session transcript reading and context-token measurement. Standard library only.

Implements the Sessions interface (transcript, context_tokens, turns) for Claude Code
transcripts (~/.claude/projects/<folder>/<id>.jsonl), Antigravity CLI (agy) transcripts
(~/.gemini/antigravity-cli/brain/<id>/.system_generated/logs/transcript[_full].jsonl),
Codex CLI transcripts (~/.codex/sessions/YYYY/MM/DD/rollout-*.jsonl), and
pi transcripts (~/.pi/agent/sessions/--<encoded-cwd>--/<ts>_<id>.jsonl).
Other agent kinds are not guessed: unknown kinds return None / 0 / UnsupportedSessionError.

All transcript reads are bounded:
- context_tokens scans backwards from EOF in 64 KiB blocks (capped at CONTEXT_SCAN_MAX),
  stopping at the first non-sidechain assistant row with usage, and caches results by
  (inode, size, mtime_ns) in memory and optionally in a small JSON cache file on disk.
- turns reads one byte-offset window at a time (before / after / newest end), never
  loading an entire multi-hundred-MB transcript into memory.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
from typing import Any, Callable, Iterable, Iterator, Mapping, Protocol, Sequence

from ..osutil import normalize_session_kind
from .agy_prompt import extract_agy_user_text


def claude_folder(path: str | Path) -> str:
    """Folder name under ~/.claude/projects where Claude Code stores sessions for path."""
    return re.sub(r"[^A-Za-z0-9]", "-", str(path))


def pi_folder(path: str | Path) -> str:
    """Folder name under ~/.pi/agent/sessions where pi stores sessions for path."""
    raw = str(path).lstrip("/\\")
    encoded = re.sub(r"[/\\:]", "-", raw)
    return f"--{encoded}--"


from ..store import BLOCK_SIZE, LINE_MAX  # noqa: E402 - after claude_folder so sessions can import it during cycles

# Window and scan bounds (matching app:service/session.go & scan.go).
DEFAULT_LIMIT = 200          # default max items per turns window
MAX_LIMIT = 2000             # upper bound on --limit
SESSION_BACK = 8 << 20       # max raw bytes walked back for one turns window
SESSION_HEAD = 1 << 20       # max raw bytes scanned from start for `started`
SESSION_TAIL = LINE_MAX      # max bytes searched back from EOF for the last newline
SINCE_MAX = 4 << 20          # max raw bytes scanned forward for `after`
CONTEXT_SCAN_MAX = 8 << 20   # max raw bytes walked back for context_tokens
SUMMARY_MAX = 300            # max chars for tool input/output one-line summary
BODY_MAX = 256_000           # max chars for user/assistant text body (preserves 10KB-100KB+ Markdown replies)
KINDS_MOST = 8               # max unknown row types reported
CACHE_MAX_ENTRIES = 256      # max cached transcript entries kept on disk

# Claude Code housekeeping row types that say nothing to a reader.
QUIET_ROWS = frozenset({
    "summary", "file-history-snapshot", "system", "queue-operation", "progress", "attachment",
})

SESSION_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
REFUSAL_WORD_RE = re.compile(r"^[A-Za-z0-9_ .-]{1,60}$")
WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:/")
ASCII_LOWER = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")

# Interactive question tools whose full question/options payload must survive transcript summarization.
QUESTION_TOOLS = frozenset({"AskUserQuestion", "request_user_input", "ask_user", "ask_question"})

# Tool input fields summarized as a single line; other tools fall back to compact JSON.
INPUT_FIELDS = {
    "Bash": ("command",),
    "Read": ("file_path",),
    "Edit": ("file_path",),
    "Write": ("file_path",),
    "NotebookEdit": ("file_path", "notebook_path"),
    "Grep": ("pattern",),
    "Glob": ("pattern",),
    "Agent": ("description", "prompt"),
    "Task": ("description", "prompt"),
    # Antigravity (agy) native tool names
    "run_command": ("CommandLine", "command"),
    "read_file": ("Path", "path"),
    "write_file": ("Path", "path"),
    "edit_file": ("Path", "path"),
    "search_web": ("query",),
    "invoke_subagent": ("Role", "Prompt"),
    "grep_search": ("Query", "query"),
    "find_by_name": ("Pattern", "pattern"),
    # Codex CLI native tool names
    "exec_command": ("cmd", "command"),
    "shell_command": ("command", "cmd"),
    "shell": ("command", "cmd"),
    "exec": ("cmd", "command", "code"),
    "apply_patch": ("patch", "input"),
    "write_stdin": ("chars",),
    "update_plan": ("explanation",),
    "send_message": ("message", "target"),
    "spawn_agent": ("task_name", "message"),
    "web_search": ("query", "queries"),
    # pi native tool names
    "bash": ("command",),
    "read": ("path", "file_path"),
    "edit": ("path", "file_path"),
    "write": ("path", "file_path"),
    "grep": ("pattern",),
    "find": ("pattern",),
    "ls": ("path",),
}


class SessionError(Exception):
    """Base error for session transcript operations."""
    code = "error"


class SessionNotFoundError(SessionError):
    code = "not_found"


class UnsupportedSessionError(SessionError):
    code = "unsupported"


class SessionChangedError(SessionError):
    code = "changed"


class InvalidOffsetError(SessionError):
    code = "invalid"


@dataclass
class Turns:
    """One window of an agent's session conversation (SessionAnswer-compatible JSON)."""
    kind: str
    id: str
    started: str
    ended: str
    items: list[dict[str, Any]]
    from_: int
    offset: int
    earlier: bool
    more: bool = False
    reset: bool = False
    context: int = 0
    unknown: list[str] | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "kind": self.kind,
            "id": self.id,
            "started": self.started,
            "ended": self.ended,
            "items": self.items,
            "from": self.from_,
            "offset": self.offset,
            "earlier": self.earlier,
            "more": self.more,
            "reset": self.reset,
        }
        if self.context > 0:
            out["context"] = self.context
        if self.unknown:
            out["unknown"] = list(self.unknown)
        return out


class Sessions(Protocol):
    def transcript(self, session: dict[str, Any] | Path | str | None) -> Path | None: ...
    def context_tokens(self, session: dict[str, Any] | Path | str | None) -> int: ...
    def turns(self, session: dict[str, Any] | Path | str | None, before: int | None = None,
              limit: int = DEFAULT_LIMIT, after: int | None = None) -> Turns: ...


def valid_session_id(sid: Any) -> bool:
    """True when sid is a safe single-segment filename stem (no separators, globs or '..')."""
    return isinstance(sid, str) and bool(SESSION_ID_RE.fullmatch(sid)) and ".." not in sid


def default_claude_projects() -> Path:
    base = Path(os.environ.get("CLAUDE_CONFIG_DIR") or (Path.home() / ".claude"))
    return base / "projects"


def default_agy_dir() -> Path:
    return Path(os.environ.get("AGY_DATA_DIR") or (Path.home() / ".gemini" / "antigravity-cli"))


def default_codex_sessions() -> Path:
    codex_home = os.environ.get("CODEX_HOME")
    if codex_home:
        return Path(codex_home) / "sessions"
    return Path.home() / ".codex" / "sessions"


def default_pi_sessions() -> Path:
    pi_dir = os.environ.get("PI_CODING_AGENT_DIR")
    if pi_dir:
        return Path(pi_dir) / "sessions"
    return Path.home() / ".pi" / "agent" / "sessions"


# ---- text tidying (home path shortening and length bounds) ------------------

def home_spellings(home: str, is_windows: bool) -> list[str]:
    seps = "\\/" if is_windows else "/"
    home = home.rstrip(seps)
    if not home:
        return []
    if not is_windows:
        return [home]
    slashed = home.replace("\\", "/")
    out = [home.replace("\\", "\\\\"), home, slashed]
    if WINDOWS_DRIVE_RE.match(slashed):
        out.append("/" + slashed[0].lower() + slashed[2:])
    return out


class Tidier:
    """Shorten the user's home directory to ~ and bound body/summary lengths."""

    def __init__(self, home: str | None = None, is_windows: bool | None = None):
        self.fold = (os.name == "nt") if is_windows is None else bool(is_windows)
        if home is None:
            try:
                home = str(Path.home())
            except RuntimeError:
                home = ""
        self.homes = home_spellings(home, self.fold)

    def short(self, text: str) -> str:
        if not self.homes or not text:
            return text
        # ASCII-only case folding keeps character indices 1:1 with `text`.
        look = text.translate(ASCII_LOWER) if self.fold else text
        wants = [h.translate(ASCII_LOWER) if self.fold else h for h in self.homes]
        out: list[str] = []
        pos = 0
        at = 0
        length = len(text)
        while at < length:
            hit = -1
            size = 0
            for want in wants:
                idx = look.find(want, at)
                if idx >= 0 and (hit < 0 or idx < hit or (idx == hit and len(want) > size)):
                    hit = idx
                    size = len(want)
            if hit < 0:
                break
            after = hit + size
            if after < length:
                nxt = text[after]
                if nxt.isalnum() or nxt in "_-.":
                    at = after
                    continue
            out.append(text[pos:hit])
            out.append("~")
            pos = at = after
        out.append(text[pos:])
        return "".join(out)

    def body(self, text: str) -> str:
        shortened = self.short(text)
        if len(shortened) > BODY_MAX:
            return shortened[:BODY_MAX] + "…"
        return shortened

    def line(self, text: str) -> str:
        squashed = self.short(" ".join(text.split()))
        return squashed[:SUMMARY_MAX] if len(squashed) > SUMMARY_MAX else squashed


# ---- bounded low-level file scanning ----------------------------------------

def line_start(f: Any, at: int) -> bool:
    """True when byte offset `at` is 0 or immediately follows a '\\n' byte."""
    if at == 0:
        return True
    if at < 0:
        return False
    f.seek(at - 1)
    return f.read(1) == b"\n"


def last_line_end(f: Any, size: int, max_tail: int = SESSION_TAIL) -> int:
    """Byte offset immediately after the last '\\n' in the final `max_tail` bytes of f, or 0."""
    end = size
    while end > 0 and size - end <= max_tail:
        n = min(BLOCK_SIZE, end)
        f.seek(end - n)
        chunk = f.read(n)
        if not chunk:
            return 0
        idx = chunk.rfind(b"\n")
        if idx >= 0:
            return end - n + idx + 1
        end -= n
    return 0


def each_line_back(f: Any, end: int, include_partial: bool = False) -> Iterator[tuple[bytes | None, int, int]]:
    """Yield (raw_line_or_None, start_offset, next_offset) walking backwards from `end` to 0.

    Holds at most one BLOCK_SIZE buffer and one line in memory. A line longer than LINE_MAX
    yields raw=None so callers can advance past it without allocating memory for it.
    """
    if end <= 0:
        return
    block = b""
    bstart = 0
    bend = 0

    def newline_before(pos: int) -> int:
        nonlocal block, bstart, bend
        while pos > 0:
            if not (bstart < pos <= bend):
                n = min(BLOCK_SIZE, pos)
                f.seek(pos - n)
                block = f.read(n)
                bstart = pos - len(block)
                bend = pos
                if not block:
                    return -1
            idx = block.rfind(b"\n", 0, pos - bstart)
            if idx >= 0:
                return bstart + idx
            pos = bstart
        return -1

    next_off = end
    # Optional trailing line without '\n' (e.g., synthetic fixtures or active write).
    if include_partial:
        f.seek(end - 1)
        if f.read(1) != b"\n":
            nl = newline_before(end)
            at = nl + 1
            length = end - at
            if length > LINE_MAX:
                raw: bytes | None = None
            elif bstart <= at and end <= bend:
                raw = block[at - bstart:end - bstart]
            else:
                f.seek(at)
                raw = f.read(length)
            yield raw, at, end
            next_off = at

    while next_off > 0:
        nl = newline_before(next_off - 1)
        at = nl + 1
        length = next_off - 1 - at
        if length > LINE_MAX:
            raw = None
        elif bstart <= at and next_off - 1 <= bend:
            raw = block[at - bstart:next_off - 1 - bstart]
        else:
            f.seek(at)
            raw = f.read(length)
        yield raw, at, next_off
        next_off = at


def read_lines_forward(f: Any, start: int, size: int, budget: int) -> tuple[list[tuple[bytes | None, int]], int, bool]:
    """Read complete '\\n'-terminated lines from `start` up to `budget` bytes (negative: to EOF).

    Returns ([(raw_or_None, end_offset), ...], final_offset, more_remaining).
    """
    f.seek(start)
    at = start
    lines: list[tuple[bytes | None, int]] = []
    more = False
    while at < size:
        if budget >= 0 and at - start >= budget:
            more = True
            break
        # Read line in bounded chunks so a 100 MB line never consumes 100 MB RAM.
        buf = bytearray()
        total = 0
        too_long = False
        found_nl = False
        while at + total < size:
            chunk = f.readline(min(BLOCK_SIZE, size - (at + total)))
            if not chunk:
                break
            total += len(chunk)
            if chunk.endswith(b"\n"):
                found_nl = True
                if not too_long:
                    buf.extend(chunk[:-1])
                    if len(buf) > LINE_MAX:
                        too_long = True
                        buf.clear()
                break
            if not too_long:
                if len(buf) + len(chunk) > LINE_MAX:
                    too_long = True
                    buf.clear()
                else:
                    buf.extend(chunk)
        if not found_nl:
            # Unterminated final line (still being written): stop before it.
            break
        at += total
        lines.append((None if too_long else bytes(buf), at))
    return lines, at, more


# ---- Claude Code transcript parsing -----------------------------------------

def _int_token(val: Any) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return 0
    return int(val) if val > 0 else 0


def _usage_tokens(usage: Any) -> int:
    if not isinstance(usage, dict) or not usage:
        return 0
    return (_int_token(usage.get("input_tokens"))
            + _int_token(usage.get("cache_read_input_tokens"))
            + _int_token(usage.get("cache_creation_input_tokens")))


def _scan_context_tokens_back(
    path: str | Path,
    extract: Callable[[dict[str, Any]], int | None],
    *,
    need_bytes: tuple[bytes, ...] = (),
    include_partial: bool = True,
    max_scan: int = CONTEXT_SCAN_MAX,
) -> int:
    """Bounded backwards JSONL scan for context tokens; `extract(row)` returns int to stop or None to continue."""
    if not path:
        return 0
    try:
        with open(path, "rb") as f:
            size = os.fstat(f.fileno()).st_size
            if size <= 0:
                return 0
            end = size if include_partial else last_line_end(f, size)
            for raw, at, _ in each_line_back(f, end, include_partial=include_partial):
                if not include_partial and max_scan >= 0 and end - at > max_scan:
                    break
                if raw is not None and (not need_bytes or any(tok in raw for tok in need_bytes)):
                    try:
                        row = json.loads(raw.decode("utf-8", "replace"))
                    except ValueError:
                        row = None
                    if isinstance(row, dict):
                        val = extract(row)
                        if val is not None:
                            return val
                if include_partial and max_scan >= 0 and size - at >= max_scan:
                    break
    except (OSError, TypeError, ValueError):
        return 0
    return 0


def _iter_head_json(f: Any, size: int, need_bytes: tuple[bytes, ...] = ()) -> Iterator[dict[str, Any]]:
    lines, _, _ = read_lines_forward(f, 0, size, SESSION_HEAD)
    for raw, _ in lines:
        if raw is None or not raw.strip():
            continue
        if need_bytes and not any(tok in raw for tok in need_bytes):
            continue
        try:
            row = json.loads(raw.decode("utf-8", "replace"))
        except ValueError:
            continue
        if isinstance(row, dict):
            yield row


def _claude_row_tokens(row: dict[str, Any]) -> int | None:
    if row.get("isSidechain"):
        return None
    if row.get("type") == "system" and row.get("subtype") == "compact_boundary":
        meta = row.get("compactMetadata")
        return _int_token(meta.get("postTokens")) if isinstance(meta, dict) else 0
    if row.get("type") == "assistant":
        msg = row.get("message")
        if isinstance(msg, dict):
            tokens = _usage_tokens(msg.get("usage"))
            if tokens > 0:
                return tokens
    return None


def context_tokens_file(path: str | Path, max_scan: int = CONTEXT_SCAN_MAX) -> int:
    """Context tokens held by a Claude Code transcript: input side of its latest non-sidechain
    assistant call with usage, stopping at any compact_boundary (where postTokens holds the compacted
    context size). Scans backwards from EOF, bounded by `max_scan` bytes."""
    return _scan_context_tokens_back(
        path, _claude_row_tokens,
        need_bytes=(b'"usage"', b'"compact_boundary"', b"\\u"),
        include_partial=True, max_scan=max_scan,
    )


def _block_text(blocks: list[Any]) -> str:
    parts = [b["text"] for b in blocks if isinstance(b, dict) and b.get("type") == "text"
             and isinstance(b.get("text"), str) and b["text"]]
    return "\n".join(parts)


def _extract_transcript_questions(inp: Any, tidy: Tidier) -> list[dict[str, Any]]:
    """Extract structured questions/options from interactive question tool input without 300-char truncation."""
    if not isinstance(inp, dict):
        return []
    raw_list = inp.get("questions")
    if not isinstance(raw_list, list) or not raw_list:
        q_text = str(inp.get("question") or inp.get("prompt") or "").strip()
        opts = inp.get("options") if isinstance(inp.get("options"), list) else []
        if not q_text and not opts:
            return []
        raw_list = [{"header": inp.get("header") or inp.get("title") or "", "question": q_text, "options": opts}]
    out: list[dict[str, Any]] = []
    for item in raw_list:
        if not isinstance(item, dict):
            continue
        header = tidy.line(str(item.get("header") or item.get("title") or "").strip())
        question = tidy.body(str(item.get("question") or item.get("prompt") or "").strip())
        opts: list[dict[str, str]] = []
        for raw_opt in (item.get("options") if isinstance(item.get("options"), list) else []):
            if isinstance(raw_opt, dict):
                label = tidy.line(str(raw_opt.get("label") or raw_opt.get("title") or raw_opt.get("text") or "").strip())
                desc = tidy.line(str(raw_opt.get("description") or raw_opt.get("why") or "").strip())
            elif isinstance(raw_opt, str):
                label, desc = tidy.line(raw_opt.strip()), ""
            else:
                continue
            if not label:
                continue
            opt: dict[str, str] = {"label": label}
            if desc:
                opt["description"] = desc
            opts.append(opt)
        if header or question or opts:
            q_obj: dict[str, Any] = {"header": header, "question": question or header, "options": opts}
            if bool(item.get("multiSelect") or item.get("is_multi_select") or item.get("multi_select")):
                q_obj["multiSelect"] = True
            out.append(q_obj)
    return out


def extract_pending_question(items: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    """Scan flat transcript `items` backwards for a trailing unanswered interactive question tool call.

    Single source of truth shared by Quick and Project/Worker session views (returns both top-level
    `questions` for Herdr mod compatibility and `input.questions` for desktop/mobile app compatibility).
    """
    for item in reversed(items):
        if not isinstance(item, Mapping):
            continue
        item_type = str(item.get("type") or "").strip()
        role = str(item.get("role") or "").strip()
        if item_type == "thinking":
            continue
        if item_type == "user" or role == "user":
            return None
        if item_type == "text":
            if str(item.get("text") or "").strip():
                return None
            continue
        if item_type == "tool":
            name = str(item.get("name") or "").strip()
            if name not in QUESTION_TOOLS:
                continue
            if str(item.get("output") or "").strip():
                return None
            questions = item.get("questions")
            if not isinstance(questions, list) or not questions:
                continue
            out: dict[str, Any] = {
                "tool": name,
                "source": "transcript",
                "questions": questions,
                "input": {"questions": questions},
            }
            call_id = str(item.get("id") or "").strip()
            if call_id:
                out["id"] = call_id
            return out
    return None


def _unquote_arg_value(val: str) -> str:
    s = val.strip()
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        try:
            decoded = json.loads(s)
            if isinstance(decoded, str):
                return decoded
        except ValueError:
            pass
    return val


def _input_summary(name: str, inp: Any) -> str:
    if isinstance(inp, dict):
        for key in INPUT_FIELDS.get(name, ()):
            val = inp.get(key)
            if isinstance(val, str) and val.strip():
                return _unquote_arg_value(val)
    if inp is None:
        return ""
    try:
        return json.dumps(inp, ensure_ascii=False, separators=(",", ":"))
    except (TypeError, ValueError):
        return str(inp)


@dataclass
class _ParsedLine:
    talk: bool = False
    at: str = ""
    items: list[dict[str, Any]] = None  # type: ignore[assignment]
    results: list[dict[str, Any]] = None  # type: ignore[assignment]
    kind: str = ""
    understood: bool = False
    context: int = 0
    compact_boundary: bool = False

    def __post_init__(self) -> None:
        if self.items is None:
            self.items = []
        if self.results is None:
            self.results = []


def _parse_transcript_line(raw: bytes | None, end: int, tidy: Tidier) -> _ParsedLine:
    out = _ParsedLine()
    if raw is None or not raw.strip():
        return out
    try:
        row = json.loads(raw.decode("utf-8", "replace"))
    except ValueError:
        out.kind = "?"
        return out
    if not isinstance(row, dict):
        out.kind = "?"
        return out
    rtype = row.get("type")
    if not isinstance(rtype, str) or not rtype:
        out.kind = "?"
        return out
    out.kind = rtype
    if (row.get("isMeta") or row.get("isSidechain")
            or row.get("isCompactSummary") or row.get("isVisibleInTranscriptOnly")):
        out.understood = True
        return out
    if rtype == "system" and row.get("subtype") == "compact_boundary":
        out.understood = True
        out.compact_boundary = True
        meta = row.get("compactMetadata")
        if isinstance(meta, dict):
            out.context = _int_token(meta.get("postTokens"))
        return out

    at = row.get("timestamp") if isinstance(row.get("timestamp"), str) else ""

    def add_said(kind: str, body: str) -> None:
        if body.strip():
            out.items.append({"type": kind, "at": at, "text": tidy.body(body), "offset": end})

    # Words typed while the agent worked are recorded as a queued_command attachment.
    if rtype == "attachment":
        att = row.get("attachment")
        if isinstance(att, dict) and att.get("type") == "queued_command":
            out.understood = True
            prompt = att.get("prompt")
            if isinstance(prompt, str):
                add_said("user", prompt)
            return out
        return out

    if rtype not in ("user", "assistant"):
        return out

    out.talk = True
    out.at = at
    msg = row.get("message")
    if not isinstance(msg, dict):
        return out
    content = msg.get("content")
    out.understood = isinstance(content, (str, list))
    if rtype == "assistant":
        out.context = _usage_tokens(msg.get("usage"))

    whole = content if isinstance(content, str) else ""
    blocks = content if isinstance(content, list) else []

    if rtype == "user":
        for blk in blocks:
            if not isinstance(blk, dict) or blk.get("type") != "tool_result":
                continue
            call_id = blk.get("tool_use_id")
            if not isinstance(call_id, str) or not call_id:
                continue
            rc = blk.get("content")
            if isinstance(rc, str):
                result_text = rc
            elif isinstance(rc, list):
                result_text = _block_text(rc)
            else:
                result_text = ""
            out.results.append({
                "type": "result",
                "at": at,
                "id": call_id,
                "output": tidy.line(result_text),
                "error": bool(blk.get("is_error")),
                "offset": end,
            })
        add_said("user", whole + _block_text(blocks))
        return out

    # Assistant row
    if whole:
        add_said("text", whole)
    for blk in blocks:
        if not isinstance(blk, dict):
            continue
        btype = blk.get("type")
        if btype == "thinking":
            ttext = blk.get("thinking") if isinstance(blk.get("thinking"), str) else blk.get("text")
            if isinstance(ttext, str) and ttext.strip():
                add_said("thinking", ttext)
        elif btype == "text" and isinstance(blk.get("text"), str):
            add_said("text", blk["text"])
        elif btype == "tool_use":
            name = blk.get("name") if isinstance(blk.get("name"), str) else ""
            call_id = blk.get("id") if isinstance(blk.get("id"), str) else ""
            raw_inp = blk.get("input")
            qs = _extract_transcript_questions(raw_inp, tidy) if name in QUESTION_TOOLS else []
            summary_text = (qs[0]["question"] or qs[0]["header"]) if qs else _input_summary(name, raw_inp)
            item: dict[str, Any] = {
                "type": "tool",
                "at": at,
                "name": name,
                "input": tidy.line(summary_text),
                "output": "",
                "error": False,
                "offset": end,
            }
            if qs:
                item["questions"] = qs
            if call_id:
                item["id"] = call_id
            out.items.append(item)
    return out


def _unknown_kinds(lines: list[_ParsedLine], quiet: frozenset[str] = QUIET_ROWS) -> list[str] | None:
    kinds: list[str] = []
    seen: set[str] = set()
    strange = False
    for line in lines:
        if line.understood:
            return None
        kind = line.kind
        if not kind:
            continue
        if not REFUSAL_WORD_RE.fullmatch(kind):
            kind = "?"
        if kind not in quiet:
            strange = True
        if kind not in seen and len(kinds) < KINDS_MOST:
            seen.add(kind)
            kinds.append(kind)
    return kinds if strange else None


def _context_of(lines: list[_ParsedLine]) -> int:
    for line in reversed(lines):
        if line.context > 0 or line.compact_boundary:
            return line.context
    return 0


def _join_lines(lines: list[_ParsedLine], orphans: bool) -> tuple[list[dict[str, Any]], str]:
    items: list[dict[str, Any]] = []
    calls: dict[str, dict[str, Any]] = {}
    ended = ""
    for line in lines:
        for res_idx, res in enumerate(line.results):
            call = calls.pop(res["id"], None)
            if call is not None:
                call["output"] = res["output"]
                call["error"] = res["error"]
            elif orphans:
                if res.get("offset") is not None:
                    res["item_seq"] = f"{res['offset']}:r{res_idx}"
                items.append(res)
        for sub_idx, item in enumerate(line.items):
            if item.get("offset") is not None:
                item["item_seq"] = f"{item['offset']}:{sub_idx}"
            items.append(item)
            if item.get("type") == "tool" and item.get("id"):
                calls[item["id"]] = item
        if line.talk and line.at:
            ended = line.at
    return items, ended


def _session_started(f: Any, size: int) -> str:
    """Timestamp of the first non-meta, non-sidechain user/assistant row in the first SESSION_HEAD bytes."""
    for row in _iter_head_json(f, size):
        if (not row.get("isMeta")
                and not row.get("isSidechain")
                and not row.get("isCompactSummary")
                and not row.get("isVisibleInTranscriptOnly")
                and row.get("type") in ("user", "assistant")):
            ts = row.get("timestamp")
            if isinstance(ts, str) and ts:
                return ts
    return ""


# ---- stat-keyed cache (in-memory + optional atomic JSON file) ---------------

class _ContextCache:
    """Cache transcript context_tokens by (ino, size, mtime_ns), plus id->path hints."""

    def __init__(self, cache_path: Path | Callable[[], Path | None] | None = None):
        self._path_source = cache_path
        self._loaded = False
        self._dirty = False
        self._entries: dict[str, list[int]] = {}     # path -> [ino, size, mtime_ns, tokens]
        self._by_id: dict[str, str] = {}             # session_id -> path
        self._by_task: dict[str, list[Any]] = {}     # task_id -> [folder, dir_mtime_ns, max_file_mtime_ns, sid_or_empty]

    def _resolve_path(self) -> Path | None:
        if self._path_source is None:
            return None
        return self._path_source() if callable(self._path_source) else self._path_source

    def _load(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        path = self._resolve_path()
        if not path:
            return
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(data, dict):
            return
        raw_entries = data.get("entries") if data.get("version") == 2 else None
        if isinstance(raw_entries, dict):
            for k, v in raw_entries.items():
                if (isinstance(k, str) and isinstance(v, list) and len(v) == 4
                        and all(isinstance(x, int) and not isinstance(x, bool) for x in v)):
                    self._entries[k] = v
        raw_ids = data.get("by_id")
        if isinstance(raw_ids, dict):
            for k, v in raw_ids.items():
                if isinstance(k, str) and isinstance(v, str):
                    self._by_id[k] = v
        raw_tasks = data.get("by_task")
        if isinstance(raw_tasks, dict):
            for k, v in raw_tasks.items():
                if (isinstance(k, str) and isinstance(v, list) and len(v) == 4
                        and isinstance(v[0], str)
                        and isinstance(v[1], int) and not isinstance(v[1], bool)
                        and isinstance(v[2], int) and not isinstance(v[2], bool)
                        and isinstance(v[3], str)):
                    self._by_task[k] = v

    def cached_task(self, task_id: str, folder: str, dir_mtime_ns: int, max_file_mtime_ns: int) -> tuple[bool, str]:
        self._load()
        hit = self._by_task.get(task_id)
        if hit is not None and hit[0] == folder and hit[1] == dir_mtime_ns and hit[2] == max_file_mtime_ns:
            return True, hit[3]
        return False, ""

    def remember_task(self, task_id: str, folder: str, dir_mtime_ns: int, max_file_mtime_ns: int, sid: str) -> None:
        self._load()
        val = [folder, dir_mtime_ns, max_file_mtime_ns, sid]
        if self._by_task.get(task_id) != val:
            self._by_task.pop(task_id, None)
            self._by_task[task_id] = val
            self._dirty = True

    def cached_path(self, sid: str) -> Path | None:
        self._load()
        hit = self._by_id.get(sid)
        if not hit:
            return None
        p = Path(hit)
        try:
            if p.is_file():
                return p
        except OSError:
            pass
        self._by_id.pop(sid, None)
        self._dirty = True
        return None

    def remember_path(self, sid: str, path: Path) -> None:
        self._load()
        s = str(path)
        if self._by_id.get(sid) != s:
            self._by_id.pop(sid, None)
            self._by_id[sid] = s
            self._dirty = True

    def get_tokens(self, path: Path, reader: Callable[[str | Path], int] | None = None) -> int:
        self._load()
        key = str(path)
        try:
            st = os.stat(path)
        except OSError:
            return 0
        mark = [st.st_ino, st.st_size, st.st_mtime_ns]
        hit = self._entries.get(key)
        if hit is not None and hit[:3] == mark:
            return hit[3]
        tokens = context_tokens_file(path) if reader is None else reader(path)
        self._entries.pop(key, None)
        self._entries[key] = [*mark, tokens]
        self._dirty = True
        return tokens

    def flush(self) -> None:
        if not self._dirty:
            return
        path = self._resolve_path()
        if not path:
            self._dirty = False
            return
        # Trim oldest entries to keep the cache tiny.
        if len(self._entries) > CACHE_MAX_ENTRIES:
            items = list(self._entries.items())[-CACHE_MAX_ENTRIES:]
            self._entries = dict(items)
        if len(self._by_id) > CACHE_MAX_ENTRIES:
            items = list(self._by_id.items())[-CACHE_MAX_ENTRIES:]
            self._by_id = dict(items)
        if len(self._by_task) > CACHE_MAX_ENTRIES:
            items = list(self._by_task.items())[-CACHE_MAX_ENTRIES:]
            self._by_task = dict(items)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
            payload = {"version": 2, "entries": self._entries, "by_id": self._by_id, "by_task": self._by_task}
            tmp.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")
            os.replace(tmp, path)
        except OSError:
            pass
        self._dirty = False


# ---- Claude Code Sessions implementation ------------------------------------

class _BaseJsonlSessions:
    """Shared pagination, caching, and path-validation base for JSONL transcript backends."""

    kind: str = ""
    _quiet_rows: frozenset[str] = QUIET_ROWS
    _use_token_cache: bool = True
    _skip_raw_after_ctx: tuple[bytes, ...] = ()

    def _init_common(
        self,
        root_source: Path | Callable[[], Path] | None,
        home: str | Path | Callable[[], str] | None,
        cache_path: Path | Callable[[], Path | None] | None,
        is_windows: bool | None,
    ) -> None:
        self._root_source = root_source
        self._home_source = home
        self._is_windows = is_windows
        self._cache = _ContextCache(cache_path)

    def _default_root(self) -> Path:
        raise NotImplementedError

    def _root_dir(self) -> Path:
        if self._root_source is None:
            return self._default_root()
        return Path(self._root_source() if callable(self._root_source) else self._root_source)

    def _tidier(self) -> Tidier:
        if self._home_source is None:
            return Tidier(is_windows=self._is_windows)
        home = self._home_source() if callable(self._home_source) else str(self._home_source)
        return Tidier(home=str(home), is_windows=self._is_windows)

    @staticmethod
    def _validate_under(candidate: Path, resolved_root: Path, *, require_subdir: bool = False) -> Path | None:
        try:
            rp = candidate.resolve()
            if not rp.is_relative_to(resolved_root) or not rp.is_file():
                return None
            if require_subdir and rp.parent == resolved_root:
                return None
            return rp
        except OSError:
            return None

    @staticmethod
    def _newest_valid(candidates: Iterable[Path], check: Callable[[Path], Path | None]) -> Path | None:
        best: Path | None = None
        best_mtime = -1
        for cand in candidates:
            ok = check(cand)
            if ok is None:
                continue
            try:
                st = ok.stat()
            except OSError:
                continue
            if best is None or st.st_mtime_ns > best_mtime:
                best = ok
                best_mtime = st.st_mtime_ns
        return best

    @staticmethod
    def _recent_valid(candidates: Iterable[Path], check: Callable[[Path], Path | None], limit: int) -> list[Path]:
        recent: list[tuple[int, Path]] = []
        for cand in candidates:
            ok = check(cand)
            if ok is None:
                continue
            try:
                recent.append((ok.stat().st_mtime_ns, ok))
            except OSError:
                continue
        recent.sort(key=lambda item: item[0], reverse=True)
        return [ok for _, ok in recent[:limit]]

    @staticmethod
    def _target_path(session: dict[str, Any] | Path | str | None, path: Path | None = None) -> Path | None:
        if path is not None:
            return path
        if isinstance(session, (Path, str)) and str(session):
            return Path(session)
        if isinstance(session, dict):
            raw_path = session.get("path")
            if isinstance(raw_path, (Path, str)) and str(raw_path):
                return Path(raw_path)
        return None

    def _tokens_for_path(self, path: Path) -> int:
        fn = self._context_tokens_fn
        return self._cache.get_tokens(path, fn) if self._use_token_cache else fn(path)

    def context_tokens(self, session: dict[str, Any] | Path | str | None) -> int:
        path = self.transcript(session)
        return 0 if path is None else self._tokens_for_path(path)

    def flush(self) -> None:
        self._cache.flush()

    def _join(self, lines: list[_ParsedLine], orphans: bool) -> tuple[list[dict[str, Any]], str]:
        return _join_lines(lines, orphans=orphans)

    def turns(
        self,
        session: dict[str, Any] | Path | str | None,
        before: int | None = None,
        limit: int = DEFAULT_LIMIT,
        after: int | None = None,
    ) -> Turns:
        if isinstance(session, dict):
            raw_kind = session.get("kind")
            norm_kind = normalize_session_kind(raw_kind)
            if norm_kind and norm_kind != self.kind:
                raise UnsupportedSessionError(f"session kind {raw_kind!r} is not supported")
        if before is not None and after is not None:
            raise InvalidOffsetError("cannot specify both before and after")
        if limit is None:
            limit = DEFAULT_LIMIT
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0 or limit > MAX_LIMIT:
            raise InvalidOffsetError(f"limit must be between 1 and {MAX_LIMIT}")
        if before is not None and (isinstance(before, bool) or not isinstance(before, int) or before < 0):
            raise InvalidOffsetError("before must be a non-negative byte offset")
        if after is not None and (isinstance(after, bool) or not isinstance(after, int) or after < 0):
            raise InvalidOffsetError("after must be a non-negative byte offset")

        path = self.transcript(session)
        if path is None:
            raise SessionNotFoundError("session transcript not found")
        sid = self._extract_id(session, path=path)
        tidy = self._tidier()

        try:
            with open(path, "rb") as f:
                size = os.fstat(f.fileno()).st_size
                if before is not None:
                    if before > size:
                        raise SessionChangedError("the transcript is shorter than that: it was replaced")
                    if not line_start(f, before):
                        raise InvalidOffsetError(f"no line of the transcript starts at byte {before}")
                    return self._window(f, sid, before, limit, tidy, fresh=False, reset=False)
                if after is not None and after <= size and line_start(f, after):
                    return self._since(f, sid, size, after, tidy)
                end = last_line_end(f, size)
                out = self._window(f, sid, end, limit, tidy, fresh=True, reset=(after is not None))
                out.started = self._started_fn(f, size)
                if out.context == 0 and out.from_ > 0:
                    out.context = self._tokens_for_path(path)
                return out
        except SessionError:
            raise
        except OSError as exc:
            raise SessionNotFoundError(f"the transcript could not be read: {exc}") from exc

    def _window(
        self,
        f: Any,
        sid: str,
        end: int,
        limit: int,
        tidy: Tidier,
        *,
        fresh: bool,
        reset: bool,
    ) -> Turns:
        lines: list[_ParsedLine] = []
        count = 0
        from_off = end
        found_ctx = False
        skip_toks = self._skip_raw_after_ctx
        parse_line = self._parse_line_fn
        for raw, at, nxt in each_line_back(f, end, include_partial=False):
            if found_ctx and skip_toks and raw is not None and any(tok in raw for tok in skip_toks):
                from_off = at
                if end - at >= SESSION_BACK:
                    break
                continue
            parsed = parse_line(raw, nxt, tidy)
            if parsed.context > 0:
                found_ctx = True
            lines.append(parsed)
            count += len(parsed.items)
            from_off = at
            if count >= limit or end - at >= SESSION_BACK:
                break
        lines.reverse()
        items, ended = self._join(lines, orphans=(from_off > 0))
        ctx = _context_of(lines)
        unknown = _unknown_kinds(lines, quiet=self._quiet_rows) if (fresh and not items) else None
        return Turns(
            kind=self.kind, id=sid, started="", ended=ended, items=items,
            from_=from_off, offset=end, earlier=(from_off > 0), more=False,
            reset=reset, context=ctx, unknown=unknown,
        )

    def _since(self, f: Any, sid: str, size: int, after: int, tidy: Tidier) -> Turns:
        raw_lines, at, more = read_lines_forward(f, after, size, SINCE_MAX)
        parse_line = self._parse_line_fn
        lines = [parse_line(raw, end, tidy) for raw, end in raw_lines]
        items, ended = self._join(lines, orphans=(after > 0))
        return Turns(
            kind=self.kind, id=sid, started="", ended=ended, items=items,
            from_=after, offset=at, earlier=(after > 0), more=more,
            reset=False, context=_context_of(lines), unknown=None,
        )


class ClaudeSessions(_BaseJsonlSessions):
    """Sessions implementation for Claude Code JSONL transcripts."""

    kind = "claude"
    _context_tokens_fn = staticmethod(context_tokens_file)
    _parse_line_fn = staticmethod(_parse_transcript_line)
    _started_fn = staticmethod(_session_started)

    def __init__(
        self,
        projects_dir: Path | Callable[[], Path] | None = None,
        home: str | Path | Callable[[], str] | None = None,
        cache_path: Path | Callable[[], Path | None] | None = None,
        is_windows: bool | None = None,
    ):
        self._init_common(projects_dir, home, cache_path, is_windows)

    def _default_root(self) -> Path:
        return default_claude_projects()

    def _projects_dir(self) -> Path:
        return self._root_dir()

    def _extract_id(self, session: dict[str, Any] | Path | str | None, path: Path | None = None) -> str:
        if isinstance(session, dict):
            sid = session.get("id")
            return sid if isinstance(sid, str) else ""
        if isinstance(session, (Path, str)) and str(session):
            return Path(session).stem
        return ""

    def _validated_path(self, candidate: Path, resolved_pdir: Path, sid: str) -> Path | None:
        """Accept `candidate` only when it resolves to a regular file `<projects_dir>/<folder>/<sid>.jsonl`."""
        if candidate.name != f"{sid}.jsonl":
            return None
        return self._validate_under(candidate, resolved_pdir, require_subdir=True)

    def transcript(self, session: dict[str, Any] | Path | str | None) -> Path | None:
        if session is None:
            return None
        pdir = self._projects_dir()
        try:
            resolved_pdir = pdir.resolve()
        except OSError:
            return None
        if not resolved_pdir.is_dir():
            return None
        if isinstance(session, (Path, str)):
            if not str(session):
                return None
            p = Path(session)
            if p.suffix != ".jsonl" or not valid_session_id(p.stem):
                return None
            return self._validated_path(p, resolved_pdir, p.stem)
        if not isinstance(session, dict):
            return None
        kind = normalize_session_kind(session.get("kind"))
        if kind and kind != self.kind:
            return None
        sid = session.get("id")
        if not valid_session_id(sid):
            return None
        explicit = session.get("path")
        if isinstance(explicit, (Path, str)) and str(explicit):
            ok = self._validated_path(Path(explicit), resolved_pdir, sid)
            if ok is not None:
                return ok
        cached = self._cache.cached_path(sid)
        if cached is not None:
            ok = self._validated_path(cached, resolved_pdir, sid)
            if ok is not None:
                return ok
        hints = session.get("hints") or ()
        if isinstance(hints, (str, Path)):
            hints = (hints,)
        for hint in hints:
            if not hint:
                continue
            ok = self._validated_path(pdir / claude_folder(hint) / f"{sid}.jsonl", resolved_pdir, sid)
            if ok is not None:
                self._cache.remember_path(sid, ok)
                return ok
        try:
            entries = list(pdir.iterdir())
        except OSError:
            return None
        best = self._newest_valid(
            (folder / f"{sid}.jsonl" for folder in entries),
            lambda c: self._validated_path(c, resolved_pdir, sid),
        )
        if best is not None:
            self._cache.remember_path(sid, best)
        return best

    def discover_task_session(
        self,
        task_id: str,
        folder_hint: str,
        since_ts: float,
        matcher: Callable[[str], bool],
        head_bytes: int = 128 << 10,
        exclude_ids: set[str] | frozenset[str] = frozenset(),
    ) -> dict[str, Any] | None:
        """Bounded head-only lookup for an active Claude task whose session was not recorded yet."""
        if not task_id or not folder_hint:
            return None
        pdir = self._projects_dir()
        try:
            resolved_pdir = pdir.resolve()
        except OSError:
            return None
        folder = pdir / claude_folder(folder_hint)
        try:
            dir_st = folder.stat()
        except OSError:
            return None
        if not folder.is_dir():
            return None
        candidates: list[tuple[int, float, Path]] = []
        max_file_mtime = 0
        try:
            for cand in folder.iterdir():
                if cand.suffix != ".jsonl" or not valid_session_id(cand.stem) or cand.stem in exclude_ids:
                    continue
                try:
                    st = cand.stat()
                except OSError:
                    continue
                if st.st_mtime_ns > max_file_mtime:
                    max_file_mtime = st.st_mtime_ns
                if st.st_mtime >= since_ts:
                    candidates.append((st.st_mtime_ns, st.st_mtime, cand))
        except OSError:
            return None
        folder_key = str(folder)
        hit, cached_sid = self._cache.cached_task(task_id, folder_key, dir_st.st_mtime_ns, max_file_mtime)
        if hit:
            if not cached_sid:
                return None
            if cached_sid not in exclude_ids:
                ok = self._validated_path(folder / f"{cached_sid}.jsonl", resolved_pdir, cached_sid)
                if ok is not None:
                    try:
                        if ok.stat().st_mtime >= since_ts:
                            return {"kind": self.kind, "id": cached_sid, "path": str(ok), "hints": [folder_hint]}
                    except OSError:
                        pass
        candidates.sort(key=lambda item: item[0], reverse=True)
        for _, _, cand in candidates:
            ok = self._validated_path(cand, resolved_pdir, cand.stem)
            if ok is None:
                continue
            try:
                with open(ok, "rb") as f:
                    head = f.read(head_bytes).decode("utf-8", "replace")
            except OSError:
                continue
            if matcher(head):
                self._cache.remember_task(task_id, folder_key, dir_st.st_mtime_ns, max_file_mtime, ok.stem)
                self._cache.remember_path(ok.stem, ok)
                return {"kind": self.kind, "id": ok.stem, "path": str(ok), "hints": [folder_hint]}
        self._cache.remember_task(task_id, folder_key, dir_st.st_mtime_ns, max_file_mtime, "")
        return None


# ---- Antigravity (agy) transcript parsing & Sessions implementation ---------

_AGY_TRANSCRIPT_NAMES = ("transcript_full.jsonl", "transcript.jsonl")


def _agy_row_context_tokens(row: dict[str, Any]) -> int:
    return _int_token(row.get("input_tokens")) + _int_token(row.get("cache_read_tokens"))


def _agy_extract_tokens(row: dict[str, Any]) -> int | None:
    if row.get("type") in ("PLANNER_RESPONSE", "CHECKPOINT") and row.get("status") in ("DONE", None, ""):
        tokens = _agy_row_context_tokens(row)
        if tokens > 0:
            return tokens
    return None


def agy_context_tokens_file(path: str | Path, max_scan: int = CONTEXT_SCAN_MAX) -> int:
    """Context tokens held by an agy transcript: input + cache_read of its latest DONE PLANNER_RESPONSE or CHECKPOINT."""
    return _scan_context_tokens_back(
        path, _agy_extract_tokens,
        need_bytes=(b'"PLANNER_RESPONSE"', b'"CHECKPOINT"'),
        include_partial=True, max_scan=max_scan,
    )


def _parse_agy_tool_args(raw_args: Any) -> Any:
    if isinstance(raw_args, str):
        try:
            return json.loads(raw_args)
        except ValueError:
            return raw_args
    return raw_args


def _agy_thinking_text(row: Mapping[str, Any]) -> str:
    """Extract readable thinking/reasoning text from an agy PLANNER_RESPONSE row."""
    for key in ("thinking", "thought", "reasoning"):
        val = row.get(key)
        if isinstance(val, str):
            clean = val.strip()
            if clean:
                return clean
        elif isinstance(val, list):
            parts: list[str] = []
            for blk in val:
                if isinstance(blk, str) and blk.strip():
                    parts.append(blk.strip())
                elif isinstance(blk, Mapping):
                    txt = blk.get("thinking") if isinstance(blk.get("thinking"), str) else blk.get("text")
                    if isinstance(txt, str) and txt.strip():
                        parts.append(txt.strip())
            if parts:
                return "\n".join(parts)
        elif isinstance(val, Mapping):
            txt = val.get("thinking") if isinstance(val.get("thinking"), str) else val.get("text")
            if isinstance(txt, str) and txt.strip():
                return txt.strip()
    return ""


def _parse_agy_transcript_line(raw: bytes | None, end: int, tidy: Tidier) -> _ParsedLine:
    out = _ParsedLine()
    if raw is None or not raw.strip():
        return out
    try:
        row = json.loads(raw.decode("utf-8", "replace"))
    except ValueError:
        out.kind = "?"
        return out
    if not isinstance(row, dict):
        out.kind = "?"
        return out
    rtype = row.get("type")
    if not isinstance(rtype, str) or not rtype:
        out.kind = "?"
        return out
    out.kind = rtype
    at = row.get("created_at") if isinstance(row.get("created_at"), str) else ""
    status = row.get("status")

    if rtype == "SYSTEM_MESSAGE":
        out.understood = True
        return out

    if rtype == "CHECKPOINT":
        out.understood = True
        out.compact_boundary = True
        if status in ("DONE", None, ""):
            out.context = _agy_row_context_tokens(row)
        return out

    if rtype == "ERROR_MESSAGE":
        out.understood = True
        return out

    if rtype == "USER_INPUT":
        out.understood = True
        source = row.get("source")
        if source not in ("USER_EXPLICIT", None, "") or status not in ("DONE", None, ""):
            return out
        content = row.get("content")
        if isinstance(content, str):
            text = extract_agy_user_text(content)
            if text:
                out.talk = True
                out.at = at
                out.items.append({"type": "user", "at": at, "text": tidy.body(text), "offset": end})
        return out

    if rtype == "PLANNER_RESPONSE":
        out.understood = True
        source = row.get("source")
        if source not in ("MODEL", None, "") or status not in ("DONE", None, ""):
            return out
        out.talk = True
        out.at = at
        out.context = _agy_row_context_tokens(row)
        thinking = _agy_thinking_text(row)
        if thinking:
            out.items.append({"type": "thinking", "at": at, "text": tidy.body(thinking), "offset": end})
        content = row.get("content")
        if isinstance(content, str) and content.strip():
            out.items.append({"type": "text", "at": at, "text": tidy.body(content.strip()), "offset": end})
        tcalls = row.get("tool_calls")
        step_idx = row.get("step_index")
        if isinstance(tcalls, list):
            for idx, tc in enumerate(tcalls):
                if not isinstance(tc, dict):
                    continue
                name = str(tc.get("name") or tc.get("tool_name") or "").strip()
                if not name:
                    continue
                call_id = tc.get("id") if isinstance(tc.get("id"), str) and tc.get("id") else f"agy:{step_idx if step_idx is not None else end}:{idx}"
                raw_inp = _parse_agy_tool_args(tc.get("args") if "args" in tc else tc.get("arguments"))
                qs = _extract_transcript_questions(raw_inp, tidy) if name in QUESTION_TOOLS else []
                summary_text = (qs[0]["question"] or qs[0]["header"]) if qs else _input_summary(name, raw_inp)
                item: dict[str, Any] = {
                    "type": "tool",
                    "at": at,
                    "name": name,
                    "input": tidy.line(summary_text),
                    "output": "",
                    "error": False,
                    "offset": end,
                    "id": call_id,
                }
                if qs:
                    item["questions"] = qs
                out.items.append(item)
        return out

    if rtype == "GENERIC":
        out.understood = True
        if status not in ("DONE", None, ""):
            return out
        content = row.get("content")
        result_text = content if isinstance(content, str) else ""
        call_id = str(row.get("tool_call_id") or row.get("call_id") or "")
        is_error = bool(row.get("is_error") or row.get("error"))
        out.results.append({
            "type": "result",
            "at": at,
            "id": call_id,
            "output": tidy.line(result_text),
            "error": is_error,
            "offset": end,
        })
        return out

    return out


def _join_agy_lines(lines: list[_ParsedLine], orphans: bool) -> tuple[list[dict[str, Any]], str]:
    items: list[dict[str, Any]] = []
    calls_by_id: dict[str, dict[str, Any]] = {}
    pending_calls: list[dict[str, Any]] = []
    ended = ""
    for line in lines:
        for res_idx, res in enumerate(line.results):
            call = calls_by_id.pop(res["id"], None) if res.get("id") else None
            if call is not None:
                if call in pending_calls:
                    pending_calls.remove(call)
                call["output"] = res["output"]
                call["error"] = res["error"]
            elif pending_calls:
                call = pending_calls.pop(0)
                if call.get("id"):
                    calls_by_id.pop(call["id"], None)
                call["output"] = res["output"]
                call["error"] = res["error"]
            elif orphans and res.get("id"):
                if res.get("offset") is not None:
                    res["item_seq"] = f"{res['offset']}:r{res_idx}"
                items.append(res)
        for sub_idx, item in enumerate(line.items):
            if item.get("offset") is not None:
                item["item_seq"] = f"{item['offset']}:{sub_idx}"
            items.append(item)
            if item.get("type") == "tool":
                if item.get("id"):
                    calls_by_id[item["id"]] = item
                pending_calls.append(item)
        if line.talk and line.at:
            ended = line.at
    return items, ended


def _agy_session_started(f: Any, size: int) -> str:
    for row in _iter_head_json(f, size):
        if row.get("type") in ("USER_INPUT", "PLANNER_RESPONSE"):
            ts = row.get("created_at")
            if isinstance(ts, str) and ts:
                return ts
    return ""


class AgySessions(_BaseJsonlSessions):
    """Sessions implementation for Antigravity CLI (`agy`) JSONL transcripts."""

    kind = "agy"
    _use_token_cache = False
    _context_tokens_fn = staticmethod(agy_context_tokens_file)
    _parse_line_fn = staticmethod(_parse_agy_transcript_line)
    _started_fn = staticmethod(_agy_session_started)

    def __init__(
        self,
        agy_dir: Path | Callable[[], Path] | None = None,
        home: str | Path | Callable[[], str] | None = None,
        cache_path: Path | Callable[[], Path | None] | None = None,
        is_windows: bool | None = None,
    ):
        self._init_common(agy_dir, home, cache_path, is_windows)

    def _default_root(self) -> Path:
        return default_agy_dir()

    def _agy_dir(self) -> Path:
        return self._root_dir()

    def _join(self, lines: list[_ParsedLine], orphans: bool) -> tuple[list[dict[str, Any]], str]:
        return _join_agy_lines(lines, orphans=orphans)

    def _extract_id(self, session: dict[str, Any] | Path | str | None, path: Path | None = None) -> str:
        if isinstance(session, dict):
            sid = session.get("id")
            if isinstance(sid, str) and sid:
                return sid
        p = self._target_path(session, path)
        if p is None:
            return ""
        if len(p.parts) >= 4 and p.parent.name == "logs" and p.parent.parent.name == ".system_generated":
            return p.parent.parent.parent.name
        return p.stem

    def _validated_path(self, candidate: Path, resolved_root: Path) -> Path | None:
        if candidate.name not in _AGY_TRANSCRIPT_NAMES:
            return None
        return self._validate_under(candidate, resolved_root, require_subdir=False)

    def _prefer_full(self, path: Path, resolved_root: Path) -> Path:
        """Upgrade compact `transcript.jsonl` to sibling `transcript_full.jsonl` when available and non-empty."""
        if path.name != "transcript.jsonl":
            return path
        full = self._validated_path(path.with_name("transcript_full.jsonl"), resolved_root)
        if full is None:
            return path
        try:
            if full.stat().st_size > 0 or path.stat().st_size == 0:
                return full
        except OSError:
            return path
        return path

    def transcript(self, session: dict[str, Any] | Path | str | None) -> Path | None:
        if isinstance(session, dict):
            kind = normalize_session_kind(session.get("kind"))
            if kind and kind != self.kind:
                return None
        adir = self._agy_dir()
        try:
            resolved_root = adir.resolve()
        except OSError:
            return None
        if isinstance(session, (Path, str)):
            raw_path = str(session)
            if not raw_path:
                return None
            ok = self._validated_path(Path(raw_path), resolved_root)
            return self._prefer_full(ok, resolved_root) if ok is not None else None
        if not isinstance(session, dict):
            return None
        raw_path = session.get("path")
        if isinstance(raw_path, (Path, str)) and str(raw_path):
            ok = self._validated_path(Path(raw_path), resolved_root)
            if ok is not None:
                return self._prefer_full(ok, resolved_root)
        sid = session.get("id")
        if not valid_session_id(sid):
            return None
        logs = adir / "brain" / sid / ".system_generated" / "logs"
        first_empty_full: Path | None = None
        for name in _AGY_TRANSCRIPT_NAMES:
            ok = self._validated_path(logs / name, resolved_root)
            if ok is None:
                continue
            if name == "transcript_full.jsonl":
                try:
                    if ok.stat().st_size == 0:
                        first_empty_full = ok
                        continue
                except OSError:
                    continue
            if first_empty_full is not None:
                try:
                    if ok.stat().st_size == 0:
                        return first_empty_full
                except OSError:
                    pass
            return ok
        return first_empty_full


# ---- Codex CLI transcript parsing & Sessions implementation -----------------

_CODEX_QUIET_ROWS = frozenset({
    "session_meta", "turn_context", "world_state", "event_msg",
    "token_usage_record", "compacted", "inter_agent_communication_metadata",
})
_CODEX_BOILERPLATE_TAGS = (
    "environment_context",
    "permissions instructions",
    "collaboration_mode",
    "turn_aborted",
    "skill",
    "instructions",
)
_CODEX_EXIT_ERR_RE = re.compile(r"(?:^|\n)\s*(?:Process exited with code|Exit code:)\s*([1-9]\d*)\b")
_CODEX_ROLLOUT_ID_RE = re.compile(r"^rollout-\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2}-([A-Za-z0-9][A-Za-z0-9_.-]{0,127})$")
_CODEX_META_HEAD_BYTES = 256 << 10
_CODEX_META_HEAD_LINES = 16
_CODEX_META_LINE_MAX_BYTES = 8 << 20
_CODEX_META_ID_RE = re.compile(r'"(?:id|session_id)"\s*:\s*"((?:[^"\\]|\\.)*)"')
_CODEX_FALLBACK_SCAN_MAX = 200


def _codex_usage_context_tokens(payload: dict[str, Any]) -> int:
    """Context window tokens for a Codex `token_usage_record` or `event_msg/token_count` payload.

    In OpenAI/Codex Responses API usage, `input_tokens` already includes `cached_input_tokens`.
    """
    usage = payload.get("usage")
    if isinstance(usage, dict):
        tok = _int_token(usage.get("input_tokens"))
        return tok if tok > 0 else _int_token(usage.get("cached_input_tokens"))
    info = payload.get("info")
    if isinstance(info, dict):
        last_u = info.get("last_token_usage")
        if isinstance(last_u, dict):
            tok = _int_token(last_u.get("input_tokens"))
            return tok if tok > 0 else _int_token(last_u.get("cached_input_tokens"))
    if "input_tokens" in payload or "cached_input_tokens" in payload:
        tok = _int_token(payload.get("input_tokens"))
        return tok if tok > 0 else _int_token(payload.get("cached_input_tokens"))
    return 0


def _codex_extract_tokens(row: dict[str, Any]) -> int | None:
    rtype = row.get("type")
    if rtype == "compacted":
        return 0
    payload = row.get("payload")
    if isinstance(payload, dict) and (
        rtype == "token_usage_record" or (rtype == "event_msg" and payload.get("type") == "token_count")
    ):
        tokens = _codex_usage_context_tokens(payload)
        if tokens > 0:
            return tokens
    return None


def codex_context_tokens_file(path: str | Path, max_scan: int = CONTEXT_SCAN_MAX) -> int:
    """Context tokens held by a Codex rollout JSONL: latest `token_count` or `token_usage_record`
    input token count, stopping at any `compacted` boundary. Bounded backwards scan from EOF."""
    return _scan_context_tokens_back(
        path, _codex_extract_tokens,
        need_bytes=(b'"token_count"', b'"token_usage_record"', b'"compacted"'),
        include_partial=True, max_scan=max_scan,
    )


def _codex_is_boilerplate_user_block(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return True
    if stripped.startswith("# AGENTS.md instructions"):
        return True
    low = stripped.lower()
    for tag in _CODEX_BOILERPLATE_TAGS:
        if low.startswith(f"<{tag}") and low.endswith(f"</{tag}>"):
            return True
    return False


def _codex_message_text(content: Any, *, filter_user_boilerplate: bool = False) -> str:
    if isinstance(content, str):
        if filter_user_boilerplate and _codex_is_boilerplate_user_block(content):
            return ""
        return content.strip()
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for blk in content:
        if isinstance(blk, str):
            text = blk
        elif isinstance(blk, dict):
            btype = blk.get("type")
            if btype not in ("input_text", "output_text", "text", None, ""):
                continue
            raw = blk.get("text")
            if not isinstance(raw, str):
                continue
            text = raw
        else:
            continue
        if not text.strip():
            continue
        if filter_user_boilerplate and _codex_is_boilerplate_user_block(text):
            continue
        parts.append(text)
    return "\n".join(parts).strip()


def _codex_reasoning_text(payload: dict[str, Any]) -> str:
    summary = payload.get("summary")
    parts: list[str] = []
    if isinstance(summary, str) and summary.strip():
        parts.append(summary.strip())
    elif isinstance(summary, list):
        for blk in summary:
            if isinstance(blk, str) and blk.strip():
                parts.append(blk.strip())
            elif isinstance(blk, dict):
                txt = blk.get("text")
                if isinstance(txt, str) and txt.strip():
                    parts.append(txt.strip())
    if parts:
        return "\n".join(parts)
    for key in ("text", "content"):
        val = payload.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
        if isinstance(val, list):
            txt = _codex_message_text(val)
            if txt:
                return txt
    return ""


def _codex_format_cmd_list(cmd: list[Any]) -> str:
    strs = [str(x) for x in cmd if isinstance(x, (str, int, float))]
    if not strs:
        return ""
    if (
        len(strs) == 3
        and strs[0] in ("bash", "sh", "zsh", "/bin/bash", "/bin/sh", "/bin/zsh")
        and strs[1] in ("-c", "-lc")
    ):
        return strs[2]
    return " ".join(strs)


def _codex_parse_tool_input(raw_inp: Any) -> Any:
    if isinstance(raw_inp, str):
        s = raw_inp.strip()
        if s.startswith("{") or s.startswith("["):
            try:
                return json.loads(s)
            except ValueError:
                return raw_inp
    return raw_inp


def _codex_tool_input_summary(name: str, parsed_inp: Any) -> str:
    if isinstance(parsed_inp, str):
        return parsed_inp
    if isinstance(parsed_inp, dict):
        for key in INPUT_FIELDS.get(name, ()):
            val = parsed_inp.get(key)
            if isinstance(val, str) and val.strip():
                return _unquote_arg_value(val)
            if isinstance(val, list):
                joined = _codex_format_cmd_list(val)
                if joined.strip():
                    return joined
        # web_search_call / local_shell_call action variants
        queries = parsed_inp.get("queries")
        if isinstance(queries, list):
            q_strs = [str(q).strip() for q in queries if isinstance(q, str) and q.strip()]
            if q_strs:
                return "; ".join(q_strs)
    return _input_summary(name, parsed_inp)


def _codex_tool_output_text(output: Any) -> tuple[str, bool]:
    """Extract (text, inferred_error) from Codex function_call_output / custom_tool_call_output."""
    if isinstance(output, list):
        text = _codex_message_text(output)
        return text, bool(_CODEX_EXIT_ERR_RE.search(text))
    if isinstance(output, dict):
        meta = output.get("metadata") if isinstance(output.get("metadata"), dict) else {}
        exit_code = meta.get("exit_code") if "exit_code" in meta else output.get("exit_code")
        is_err = isinstance(exit_code, int) and not isinstance(exit_code, bool) and exit_code != 0
        body = output.get("output")
        if body is None:
            body = output.get("text") if output.get("text") is not None else output.get("content")
        text = body if isinstance(body, str) else (_codex_message_text(body) if isinstance(body, list) else str(body or ""))
        return text, is_err or bool(_CODEX_EXIT_ERR_RE.search(text))
    if isinstance(output, str):
        s = output.strip()
        if s.startswith("{"):
            try:
                decoded = json.loads(s)
            except ValueError:
                decoded = None
            if isinstance(decoded, dict) and any(k in decoded for k in ("output", "metadata", "exit_code")):
                return _codex_tool_output_text(decoded)
        return output, bool(_CODEX_EXIT_ERR_RE.search(output))
    return "", False


def _parse_codex_transcript_line(raw: bytes | None, end: int, tidy: Tidier) -> _ParsedLine:
    out = _ParsedLine()
    if raw is None or not raw.strip():
        return out
    try:
        row = json.loads(raw.decode("utf-8", "replace"))
    except ValueError:
        out.kind = "?"
        return out
    if not isinstance(row, dict):
        out.kind = "?"
        return out
    rtype = row.get("type")
    if not isinstance(rtype, str) or not rtype:
        out.kind = "?"
        return out
    out.kind = rtype
    at = row.get("timestamp") if isinstance(row.get("timestamp"), str) else ""
    payload = row.get("payload")

    if rtype in ("session_meta", "turn_context", "world_state", "inter_agent_communication_metadata"):
        out.understood = True
        return out

    if rtype == "compacted":
        out.understood = True
        out.compact_boundary = True
        return out

    if rtype == "token_usage_record":
        out.understood = True
        if isinstance(payload, dict):
            out.context = _codex_usage_context_tokens(payload)
        return out

    if rtype == "event_msg":
        out.understood = True
        if isinstance(payload, dict) and payload.get("type") == "token_count":
            out.context = _codex_usage_context_tokens(payload)
        return out

    if rtype != "response_item" or not isinstance(payload, dict):
        return out

    ptype = payload.get("type")
    if not isinstance(ptype, str) or not ptype:
        return out

    if ptype in ("additional_tools", "configuration_update", "agent_message", "ghost_snapshot"):
        out.understood = True
        return out

    if ptype == "message":
        role = payload.get("role")
        if role in ("developer", "system"):
            out.understood = True
            return out
        if role == "user":
            out.understood = True
            text = _codex_message_text(payload.get("content"), filter_user_boilerplate=True)
            if text:
                out.talk = True
                out.at = at
                out.items.append({"type": "user", "at": at, "text": tidy.body(text), "offset": end})
            return out
        if role == "assistant":
            out.understood = True
            text = _codex_message_text(payload.get("content"))
            if text:
                out.talk = True
                out.at = at
                out.items.append({"type": "text", "at": at, "text": tidy.body(text), "offset": end})
            return out
        out.understood = True
        return out

    if ptype == "reasoning":
        out.understood = True
        rtext = _codex_reasoning_text(payload)
        if rtext:
            out.talk = True
            out.at = at
            out.items.append({"type": "thinking", "at": at, "text": tidy.body(rtext), "offset": end})
        return out

    if ptype in ("function_call", "custom_tool_call", "local_shell_call", "web_search_call"):
        out.understood = True
        out.talk = True
        out.at = at
        if ptype == "local_shell_call":
            name = str(payload.get("name") or "shell").strip()
            raw_inp = payload.get("action") if "action" in payload else payload.get("arguments")
        elif ptype == "web_search_call":
            name = str(payload.get("name") or "web_search").strip()
            raw_inp = payload.get("action") if "action" in payload else payload.get("query")
        elif ptype == "custom_tool_call":
            name = str(payload.get("name") or "tool").strip()
            raw_inp = payload.get("input") if "input" in payload else payload.get("arguments")
        else:
            name = str(payload.get("name") or "tool").strip()
            raw_inp = payload.get("arguments") if "arguments" in payload else payload.get("input")
        call_id = payload.get("call_id") or payload.get("id")
        call_id_str = call_id if isinstance(call_id, str) else ""
        parsed_inp = _codex_parse_tool_input(raw_inp)
        qs = _extract_transcript_questions(parsed_inp, tidy) if name in QUESTION_TOOLS else []
        summary_text = (qs[0]["question"] or qs[0]["header"]) if qs else _codex_tool_input_summary(name, parsed_inp)
        item: dict[str, Any] = {
            "type": "tool",
            "at": at,
            "name": name,
            "input": tidy.line(summary_text),
            "output": "",
            "error": False,
            "offset": end,
        }
        if qs:
            item["questions"] = qs
        if call_id_str:
            item["id"] = call_id_str
        out.items.append(item)
        return out

    if ptype in ("function_call_output", "custom_tool_call_output", "local_shell_call_output"):
        out.understood = True
        call_id = payload.get("call_id")
        if isinstance(call_id, str) and call_id:
            text, inferred_err = _codex_tool_output_text(payload.get("output"))
            is_err = bool(payload.get("is_error") or payload.get("error") or inferred_err)
            out.results.append({
                "type": "result",
                "at": at,
                "id": call_id,
                "output": tidy.line(text),
                "error": is_err,
                "offset": end,
            })
        return out

    return out


def _codex_session_started(f: Any, size: int) -> str:
    """Timestamp of the first real conversation item in the first SESSION_HEAD bytes,
    falling back to session_meta's timestamp."""
    meta_ts = ""
    for row in _iter_head_json(f, size, need_bytes=(b'"response_item"', b'"session_meta"')):
        rtype = row.get("type")
        payload = row.get("payload") if isinstance(row.get("payload"), dict) else {}
        ts = row.get("timestamp") if isinstance(row.get("timestamp"), str) else ""
        if rtype == "session_meta" and not meta_ts:
            meta_ts = ts or (payload.get("timestamp") if isinstance(payload.get("timestamp"), str) else "")
            continue
        if rtype == "response_item" and ts:
            ptype = payload.get("type")
            if ptype == "message":
                role = payload.get("role")
                if (role == "user" and _codex_message_text(payload.get("content"), filter_user_boilerplate=True)) or (
                    role == "assistant" and _codex_message_text(payload.get("content"))
                ):
                    return ts
            elif ptype in ("function_call", "custom_tool_call", "local_shell_call", "web_search_call"):
                return ts
    return meta_ts


def _codex_head_session_id(path: Path) -> str:
    """Read session_meta id/session_id from the opening bytes of a Codex rollout JSONL.

    Real Codex `session_meta` lines embed `base_instructions` (~30+ KiB), so we read up to
    `_CODEX_META_HEAD_BYTES`. A head that ends inside one of the opening lines takes the rest of that line (up to
    `_CODEX_META_LINE_MAX_BYTES`): JSON does not fix the order of keys, so the id may follow the large field.
    A line that is longer still falls back to prefix regex extraction.
    """
    try:
        with open(path, "rb") as f:
            raw = f.read(_CODEX_META_HEAD_BYTES)
            if len(raw) == _CODEX_META_HEAD_BYTES and raw.count(b"\n") < _CODEX_META_HEAD_LINES:
                raw += f.readline(_CODEX_META_LINE_MAX_BYTES)
            head = raw.decode("utf-8", "replace")
    except OSError:
        return ""
    for line in head.split("\n")[:_CODEX_META_HEAD_LINES]:
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            if '"session_meta"' in line[:512]:
                m = _CODEX_META_ID_RE.search(line[:4096])
                if m:
                    try:
                        val = json.loads(f'"{m.group(1)}"')
                        if isinstance(val, str) and val:
                            return val
                    except ValueError:
                        pass
            continue
        if isinstance(row, dict) and row.get("type") == "session_meta":
            payload = row.get("payload")
            if isinstance(payload, dict):
                sid = payload.get("id") or payload.get("session_id")
                if isinstance(sid, str) and sid:
                    return sid
            break
    return ""


def _codex_matches_id(path: Path, sid: str) -> bool:
    meta_id = _codex_head_session_id(path)
    if meta_id:
        return meta_id == sid
    # Older files may only identify their session by their canonical filename.
    match = _CODEX_ROLLOUT_ID_RE.match(path.stem)
    return path.stem == sid or bool(match and match.group(1) == sid)


class CodexSessions(_BaseJsonlSessions):
    """Sessions implementation for Codex CLI (`~/.codex/sessions/YYYY/MM/DD/rollout-*.jsonl`) transcripts."""

    kind = "codex"
    _quiet_rows = _CODEX_QUIET_ROWS
    _skip_raw_after_ctx = (b'"token_count"', b'"token_usage_record"', b'"turn_context"', b'"session_meta"')
    _context_tokens_fn = staticmethod(codex_context_tokens_file)
    _parse_line_fn = staticmethod(_parse_codex_transcript_line)
    _started_fn = staticmethod(_codex_session_started)

    def __init__(
        self,
        sessions_dir: Path | Callable[[], Path] | None = None,
        home: str | Path | Callable[[], str] | None = None,
        cache_path: Path | Callable[[], Path | None] | None = None,
        is_windows: bool | None = None,
    ):
        self._init_common(sessions_dir, home, cache_path, is_windows)

    def _default_root(self) -> Path:
        return default_codex_sessions()

    def _sessions_dir(self) -> Path:
        return self._root_dir()

    def _extract_id(self, session: dict[str, Any] | Path | str | None, path: Path | None = None) -> str:
        if isinstance(session, dict):
            sid = session.get("id")
            if isinstance(sid, str) and sid:
                return sid
        target = self._target_path(session, path)
        if target is None:
            return ""
        m = _CODEX_ROLLOUT_ID_RE.match(target.stem)
        if m:
            return m.group(1)
        return _codex_head_session_id(target) or target.stem

    def _validated_path(self, candidate: Path, resolved_root: Path) -> Path | None:
        if candidate.suffix != ".jsonl" or ".." in candidate.name:
            return None
        return self._validate_under(candidate, resolved_root, require_subdir=False)

    def transcript(self, session: dict[str, Any] | Path | str | None) -> Path | None:
        if session is None:
            return None
        sdir = self._sessions_dir()
        try:
            resolved_root = sdir.resolve()
        except OSError:
            return None
        if not resolved_root.is_dir():
            return None
        if isinstance(session, (Path, str)):
            raw_path = str(session)
            return self._validated_path(Path(raw_path), resolved_root) if raw_path else None
        if not isinstance(session, dict):
            return None
        kind = normalize_session_kind(session.get("kind"))
        if kind and kind != self.kind:
            return None
        sid = session.get("id")
        if sid is not None and sid != "" and not valid_session_id(sid):
            return None
        explicit = session.get("path")
        if isinstance(explicit, (Path, str)) and str(explicit):
            ok = self._validated_path(Path(explicit), resolved_root)
            if ok is not None and (not sid or _codex_matches_id(ok, sid)):
                if valid_session_id(sid):
                    self._cache.remember_path(sid, ok)
                return ok
        if not valid_session_id(sid):
            return None
        cached = self._cache.cached_path(sid)
        if cached is not None:
            ok = self._validated_path(cached, resolved_root)
            if ok is not None and _codex_matches_id(ok, sid):
                return ok
        try:
            direct_hits = list(sdir.rglob(f"*{sid}.jsonl"))
        except OSError:
            return None
        best = self._newest_valid(
            (c for c in direct_hits if c.name == f"{sid}.jsonl" or c.name.endswith(f"-{sid}.jsonl")),
            lambda c: (ok if (ok := self._validated_path(c, resolved_root)) is not None and _codex_matches_id(ok, sid) else None),
        )
        if best is not None:
            self._cache.remember_path(sid, best)
            return best
        try:
            rollouts = list(sdir.rglob("rollout-*.jsonl"))
        except OSError:
            return None
        for ok in self._recent_valid(rollouts, lambda c: self._validated_path(c, resolved_root), _CODEX_FALLBACK_SCAN_MAX):
            if _codex_head_session_id(ok) == sid:
                self._cache.remember_path(sid, ok)
                return ok
        return None


# ---- pi transcript parsing & Sessions implementation ------------------------

_PI_QUIET_ROWS = frozenset({
    "session", "model_change", "thinking_level_change", "context_edit",
    "custom", "compaction", "branch_summary", "label", "session_info",
})
_PI_FILENAME_ID_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2}(?:-\d+)?Z?_([A-Za-z0-9][A-Za-z0-9_.-]{0,127})$")
_PI_META_HEAD_BYTES = 16 << 10
_PI_FALLBACK_SCAN_MAX = 200


def pi_read_meta_head(path: Path, max_bytes: int = _PI_META_HEAD_BYTES) -> tuple[str, str]:
    """Read `(session_id, cwd)` from the opening `session` header of a pi JSONL transcript."""
    sid = ""
    cwd = ""
    try:
        with open(path, "rb") as f:
            head = f.read(max_bytes).decode("utf-8", "replace")
    except OSError:
        return "", ""
    for line in head.split("\n")[:16]:
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if not isinstance(row, dict):
            continue
        if row.get("type") == "session":
            raw_id = row.get("id")
            if isinstance(raw_id, str) and raw_id:
                sid = raw_id
            raw_cwd = row.get("cwd")
            if isinstance(raw_cwd, str) and raw_cwd:
                cwd = raw_cwd
            break
    return sid, cwd


def _pi_usage_context_tokens(usage: Any) -> int:
    """Context window tokens (input side) from a pi assistant message `usage` dict."""
    if not isinstance(usage, dict):
        return 0
    return (
        _int_token(usage.get("input"))
        + _int_token(usage.get("cacheRead"))
        + _int_token(usage.get("cacheWrite"))
    )


def _pi_extract_tokens(row: dict[str, Any]) -> int | None:
    rtype = row.get("type")
    if rtype == "compaction":
        return 0
    if rtype == "message":
        msg = row.get("message")
        if isinstance(msg, dict) and msg.get("role") == "assistant":
            tokens = _pi_usage_context_tokens(msg.get("usage"))
            if tokens > 0:
                return tokens
    return None


def pi_context_tokens_file(path: str | Path, max_scan: int = CONTEXT_SCAN_MAX) -> int:
    """Context size of a pi transcript: latest assistant message input+cache tokens (stopping at compaction)."""
    return _scan_context_tokens_back(
        path, _pi_extract_tokens, include_partial=False, max_scan=max_scan,
    )


def _pi_content_text(content: Any) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for blk in content:
            if isinstance(blk, dict) and blk.get("type") == "text" and isinstance(blk.get("text"), str):
                parts.append(blk["text"])
            elif isinstance(blk, str):
                parts.append(blk)
        return "\n".join(p for p in parts if p).strip()
    return ""


def _parse_pi_transcript_line(raw: bytes | None, end: int, tidy: Tidier) -> _ParsedLine:
    out = _ParsedLine()
    if raw is None or not raw.strip():
        return out
    try:
        row = json.loads(raw.decode("utf-8", "replace"))
    except ValueError:
        out.kind = "?"
        return out
    if not isinstance(row, dict):
        out.kind = "?"
        return out
    rtype = row.get("type")
    if not isinstance(rtype, str) or not rtype:
        out.kind = "?"
        return out
    out.kind = rtype
    at = row.get("timestamp") if isinstance(row.get("timestamp"), str) else ""

    if rtype == "compaction":
        out.understood = True
        out.compact_boundary = True
        return out

    if rtype in _PI_QUIET_ROWS:
        out.understood = True
        return out

    if rtype != "message":
        return out

    msg = row.get("message")
    if not isinstance(msg, dict):
        return out
    role = msg.get("role")
    if role == "system":
        out.understood = True
        return out

    if role == "user":
        out.understood = True
        text = _pi_content_text(msg.get("content"))
        if text:
            out.talk = True
            out.at = at
            out.items.append({"type": "user", "at": at, "text": tidy.body(text), "offset": end})
        return out

    if role == "toolResult":
        out.understood = True
        call_id = msg.get("toolCallId") or msg.get("tool_call_id") or msg.get("id")
        if isinstance(call_id, str) and call_id:
            result_text = _pi_content_text(msg.get("content"))
            out.results.append({
                "type": "result",
                "at": at,
                "id": call_id,
                "output": tidy.line(result_text),
                "error": bool(msg.get("isError") or msg.get("is_error")),
                "offset": end,
            })
        return out

    if role == "assistant":
        out.understood = True
        out.talk = True
        out.at = at
        out.context = _pi_usage_context_tokens(msg.get("usage"))
        content = msg.get("content")
        if isinstance(content, str):
            if content.strip():
                out.items.append({"type": "text", "at": at, "text": tidy.body(content), "offset": end})
            return out
        if isinstance(content, list):
            for blk in content:
                if not isinstance(blk, dict):
                    continue
                btype = blk.get("type")
                if btype == "thinking":
                    ttext = blk.get("thinking") if isinstance(blk.get("thinking"), str) else blk.get("text")
                    if isinstance(ttext, str) and ttext.strip():
                        out.items.append({"type": "thinking", "at": at, "text": tidy.body(ttext), "offset": end})
                elif btype == "text" and isinstance(blk.get("text"), str) and blk["text"].strip():
                    out.items.append({"type": "text", "at": at, "text": tidy.body(blk["text"]), "offset": end})
                elif btype == "toolCall":
                    name = blk.get("name") if isinstance(blk.get("name"), str) else ""
                    call_id = blk.get("id") if isinstance(blk.get("id"), str) else ""
                    raw_inp = blk.get("arguments") if "arguments" in blk else blk.get("input")
                    qs = _extract_transcript_questions(raw_inp, tidy) if name in QUESTION_TOOLS else []
                    summary_text = (qs[0]["question"] or qs[0]["header"]) if qs else _input_summary(name, raw_inp)
                    item: dict[str, Any] = {
                        "type": "tool",
                        "at": at,
                        "name": name,
                        "input": tidy.line(summary_text),
                        "output": "",
                        "error": False,
                        "offset": end,
                    }
                    if qs:
                        item["questions"] = qs
                    if call_id:
                        item["id"] = call_id
                    out.items.append(item)
        return out

    return out


def _pi_session_started(f: Any, size: int) -> str:
    """Timestamp of the first user/assistant message in the first SESSION_HEAD bytes,
    falling back to the opening `session` row's timestamp."""
    meta_ts = ""
    for row in _iter_head_json(f, size):
        ts = row.get("timestamp") if isinstance(row.get("timestamp"), str) else ""
        rtype = row.get("type")
        if rtype == "session" and ts and not meta_ts:
            meta_ts = ts
            continue
        if rtype == "message":
            msg = row.get("message")
            if isinstance(msg, dict) and msg.get("role") in ("user", "assistant") and ts:
                return ts
    return meta_ts


class PiSessions(_BaseJsonlSessions):
    """Sessions implementation for pi (`~/.pi/agent/sessions/--<encoded-cwd>--/<ts>_<id>.jsonl`) transcripts."""

    kind = "pi"
    _quiet_rows = _PI_QUIET_ROWS
    _context_tokens_fn = staticmethod(pi_context_tokens_file)
    _parse_line_fn = staticmethod(_parse_pi_transcript_line)
    _started_fn = staticmethod(_pi_session_started)

    def __init__(
        self,
        sessions_dir: Path | Callable[[], Path] | None = None,
        home: str | Path | Callable[[], str] | None = None,
        cache_path: Path | Callable[[], Path | None] | None = None,
        is_windows: bool | None = None,
    ):
        self._init_common(sessions_dir, home, cache_path, is_windows)

    def _default_root(self) -> Path:
        return default_pi_sessions()

    def _sessions_dir(self) -> Path:
        return self._root_dir()

    def _extract_id(self, session: dict[str, Any] | Path | str | None, path: Path | None = None) -> str:
        if isinstance(session, dict):
            sid = session.get("id")
            if isinstance(sid, str) and sid:
                return sid
        target = self._target_path(session, path)
        if target is None:
            return ""
        meta_id, _ = pi_read_meta_head(target)
        if meta_id:
            return meta_id
        m = _PI_FILENAME_ID_RE.match(target.stem)
        return m.group(1) if m else target.stem

    def _validated_path(self, candidate: Path, resolved_root: Path) -> Path | None:
        if candidate.suffix != ".jsonl" or ".." in candidate.name:
            return None
        return self._validate_under(candidate, resolved_root, require_subdir=True)

    @staticmethod
    def _matches_sid(path: Path, sid: str) -> bool:
        name = path.name
        if name == f"{sid}.jsonl" or name.endswith(f"_{sid}.jsonl"):
            return True
        meta_id, _ = pi_read_meta_head(path)
        return meta_id == sid

    def transcript(self, session: dict[str, Any] | Path | str | None) -> Path | None:
        if session is None:
            return None
        sdir = self._sessions_dir()
        try:
            resolved_root = sdir.resolve()
        except OSError:
            return None
        if not resolved_root.is_dir():
            return None
        if isinstance(session, (Path, str)):
            raw_path = str(session)
            return self._validated_path(Path(raw_path), resolved_root) if raw_path else None
        if not isinstance(session, dict):
            return None
        kind = normalize_session_kind(session.get("kind"))
        if kind and kind != self.kind:
            return None
        sid = session.get("id")
        if sid is not None and sid != "" and not valid_session_id(sid):
            return None
        explicit = session.get("path")
        if isinstance(explicit, (Path, str)) and str(explicit):
            ok = self._validated_path(Path(explicit), resolved_root)
            if ok is not None and (not valid_session_id(sid) or self._matches_sid(ok, sid)):
                if valid_session_id(sid):
                    self._cache.remember_path(sid, ok)
                return ok
        if not valid_session_id(sid):
            return None
        cached = self._cache.cached_path(sid)
        if cached is not None:
            ok = self._validated_path(cached, resolved_root)
            if ok is not None and self._matches_sid(ok, sid):
                return ok
        hints = session.get("hints") or ()
        if isinstance(hints, (str, Path)):
            hints = (hints,)
        hint_folders: list[Path] = []
        seen_folders: set[str] = set()
        for hint in hints:
            if not hint:
                continue
            variants = [str(hint)]
            try:
                hp = Path(hint)
                if hp.exists():
                    resolved_h = str(hp.resolve())
                    if resolved_h not in variants:
                        variants.append(resolved_h)
            except OSError:
                pass
            for variant in variants:
                fname = pi_folder(variant)
                if fname not in seen_folders:
                    seen_folders.add(fname)
                    hint_folders.append(sdir / fname)
        for folder in hint_folders:
            if not folder.is_dir():
                continue
            try:
                cands = list(folder.glob("*.jsonl"))
            except OSError:
                continue
            best_hint = self._newest_valid(
                cands,
                lambda c: (ok if (ok := self._validated_path(c, resolved_root)) is not None and self._matches_sid(ok, sid) else None),
            )
            if best_hint is not None:
                self._cache.remember_path(sid, best_hint)
                return best_hint
        try:
            direct_hits = list(sdir.rglob(f"*{sid}.jsonl"))
        except OSError:
            return None
        best = self._newest_valid(
            (c for c in direct_hits if c.name == f"{sid}.jsonl" or c.name.endswith(f"_{sid}.jsonl")),
            lambda c: self._validated_path(c, resolved_root),
        )
        if best is not None:
            self._cache.remember_path(sid, best)
            return best
        try:
            all_jsonl = list(sdir.rglob("*.jsonl"))
        except OSError:
            return None
        for ok in self._recent_valid(all_jsonl, lambda c: self._validated_path(c, resolved_root), _PI_FALLBACK_SCAN_MAX):
            meta_id, _ = pi_read_meta_head(ok)
            if meta_id == sid:
                self._cache.remember_path(sid, ok)
                return ok
        return None


# ---- Multi-agent registry (Claude Code + agy + Codex + pi implemented; others unsupported) -----

class SessionRegistry:
    """Dispatch Sessions calls by session['kind']; unknown kinds degrade safely."""

    def __init__(self, backends: dict[str, Any]):
        self.backends = dict(backends)

    @property
    def supported_kinds(self) -> frozenset[str]:
        return frozenset(self.backends.keys())

    def _backend(self, session: dict[str, Any] | Path | str | None) -> tuple[str, Any | None]:
        if isinstance(session, dict):
            raw_kind = str(session.get("kind") or "")
            norm_kind = normalize_session_kind(raw_kind)
            if not norm_kind:
                return "", None
            backend = self.backends.get(norm_kind)
            return (norm_kind if backend is not None else raw_kind), backend
        if isinstance(session, (Path, str)) and str(session):
            return "claude", self.backends.get("claude")
        return "", None

    def transcript(self, session: dict[str, Any] | Path | str | None) -> Path | None:
        _, backend = self._backend(session)
        return backend.transcript(session) if backend is not None else None

    def context_tokens(self, session: dict[str, Any] | Path | str | None) -> int:
        _, backend = self._backend(session)
        return backend.context_tokens(session) if backend is not None else 0

    def turns(
        self,
        session: dict[str, Any] | Path | str | None,
        before: int | None = None,
        limit: int = DEFAULT_LIMIT,
        after: int | None = None,
    ) -> Turns:
        kind, backend = self._backend(session)
        if backend is None:
            if kind:
                raise UnsupportedSessionError(f"session kind {kind!r} is not supported")
            raise SessionNotFoundError("no session recorded")
        return backend.turns(session, before=before, limit=limit, after=after)

    def flush(self) -> None:
        for backend in self.backends.values():
            flush = getattr(backend, "flush", None)
            if callable(flush):
                flush()

    def discover_claude_task(
        self,
        task_id: str,
        folder_hint: str,
        since_ts: float,
        matcher: Callable[[str], bool],
        exclude_ids: set[str] | frozenset[str] = frozenset(),
    ) -> dict[str, Any] | None:
        backend = self.backends.get("claude")
        if backend is None or not hasattr(backend, "discover_task_session"):
            return None
        return backend.discover_task_session(task_id, folder_hint, since_ts, matcher, exclude_ids=exclude_ids)


def default_sessions(
    projects_dir: Path | Callable[[], Path] | None = None,
    home: str | Path | Callable[[], str] | None = None,
    cache_path: Path | Callable[[], Path | None] | None = None,
    agy_dir: Path | Callable[[], Path] | None = None,
    codex_sessions: Path | Callable[[], Path] | None = None,
    pi_sessions: Path | Callable[[], Path] | None = None,
) -> SessionRegistry:
    """Default Sessions registry: Claude Code, agy, Codex, and pi enabled; other kinds unsupported."""
    return SessionRegistry({
        "claude": ClaudeSessions(projects_dir=projects_dir, home=home, cache_path=cache_path),
        "agy": AgySessions(agy_dir=agy_dir, home=home, cache_path=cache_path),
        "codex": CodexSessions(sessions_dir=codex_sessions, home=home, cache_path=cache_path),
        "pi": PiSessions(sessions_dir=pi_sessions, home=home, cache_path=cache_path),
    })
