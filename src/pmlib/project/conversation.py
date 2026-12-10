"""A project's conversation log, projects/<slug>/conversation.jsonl: `Conversation` domain object plus legacy wrappers
for appending an event, reading them all, reading what came after a byte offset, and the last exchanges between the
user and the PM. Layer 2."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any

from ..context import Context
from ..home import project_slug
from ..osutil import clip, is_bare_hc_notice, strip_internal_protocol
from ..store import (
    _CACHE_LOCK,
    _EVENTS_AFTER_CACHE,
    _EVENTS_AFTER_CACHE_MAX,
    _racy_stat_window_ns,
    _stamp_to_ms,
    file_lock,
    local_tz_offset,
    lock_file,
    replace_task_file,
    unlock_file,
    valid_slug,
    write_atomic,
)


RECEIPT_LIMIT = 50
RECEIPT_TEXT_LIMIT = 4000


def read_receipts(path: str | Path) -> list[dict[str, Any]]:
    """Recent PM user-message receipts at `path`, oldest first; empty when absent or unreadable."""
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    items = raw.get("receipts") if isinstance(raw, dict) else raw
    if not isinstance(items, list):
        return []
    return [r for r in items if isinstance(r, dict) and r.get("at") and (r.get("text") or r.get("digest"))]


def conversation_events(path: str | Path) -> list[dict[str, Any]]:
    """The events of the conversation log at `path`, oldest first; none when it cannot be read."""
    try:  # lines end at "\n" only: the user's words may hold U+2028 and the like, which splitlines() also breaks at
        raw = Path(path).read_bytes()
    except OSError:
        return []
    non_empty = [line for line in raw.split(b"\n") if line]
    if not non_empty:
        return []
    try:
        parsed = json.loads(b"[" + b",".join(non_empty) + b"]")
        if isinstance(parsed, list):
            return [e for e in parsed if isinstance(e, dict)]
    except (UnicodeDecodeError, ValueError):
        pass
    events = []
    for line in raw.decode("utf-8", errors="replace").split("\n"):
        if not line:
            continue
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict):  # a stray `null` or `[]` line is not an event
            events.append(event)
    return events


class Conversation:
    """One project's conversation log (`projects/<slug>/conversation.jsonl`) over an explicit `Context`."""

    def __init__(self, ctx: Context, repo: str | Path = "", *, slug: str | None = None) -> None:
        self.ctx = ctx
        self.repo = str(repo) if repo else ""
        if slug and valid_slug(slug):
            self.slug = slug
        elif repo:
            self.slug = ctx.store.folder_project_slug(repo) or project_slug(repo)
        else:
            self.slug = "project"
        self.files = ctx.home.project(self.slug)

    @property
    def path(self) -> Path:
        return self.files.conversation

    def events_after(self, offset: int, *, readonly: bool = False) -> tuple[int, list[tuple[int, dict[str, Any]]]]:
        """(end, [(start, event), ...]): the complete lines of the conversation log after byte offset, each with the
        byte it starts at, and the byte after the last of them. A half-written last line waits for the next look."""
        path = self.files.conversation
        p_str = str(path)
        try:
            st = os.stat(path)
        except OSError:
            with _CACHE_LOCK:
                _EVENTS_AFTER_CACHE.pop(p_str, None)
            return 0, []
        size = st.st_size
        eff_offset = 0 if size < offset else offset
        if size == eff_offset:
            return eff_offset, []

        if readonly:
            with _CACHE_LOCK:
                cached = _EVENTS_AFTER_CACHE.get(p_str)
            if (
                cached is not None
                and cached[4]
                and cached[0] == st.st_ino
                and cached[1] == size
                and cached[2] == st.st_mtime_ns
                and cached[3] == st.st_ctime_ns
                and cached[5] == eff_offset
            ):
                return cached[6], list(cached[7])

        read_started_ns = time.time_ns()
        try:
            with open(path, "rb") as f:
                st_before = os.fstat(f.fileno())
                if st_before.st_size < eff_offset:
                    eff_offset = 0
                if st_before.st_size == eff_offset:
                    return eff_offset, []
                f.seek(eff_offset)
                data = f.read(st_before.st_size - eff_offset)
                st_after = os.fstat(f.fileno())
        except OSError:
            return 0, []

        nl = data.rfind(b"\n")
        if nl < 0:
            return eff_offset, []
        raw_lines = data[:nl + 1].split(b"\n")[:-1]
        out: list[tuple[int, dict[str, Any]]] = []
        non_empty: list[bytes] = []
        offsets: list[int] = []
        at = eff_offset
        for line in raw_lines:
            if line:
                non_empty.append(line)
                offsets.append(at)
            at += len(line) + 1

        if non_empty:
            try:
                parsed = json.loads(b"[" + b",".join(non_empty) + b"]")
                if isinstance(parsed, list) and len(parsed) == len(offsets):
                    out = [(pos, ev) for pos, ev in zip(offsets, parsed) if isinstance(ev, dict)]
                else:
                    raise ValueError("unexpected batch shape")
            except (UnicodeDecodeError, ValueError):
                for pos, line in zip(offsets, non_empty):
                    try:
                        event = json.loads(line)
                    except ValueError:
                        event = None
                    if isinstance(event, dict):
                        out.append((pos, event))

        if readonly:
            stable = (
                st_before.st_ino == st_after.st_ino
                and st_before.st_size == st_after.st_size
                and st_before.st_mtime_ns == st_after.st_mtime_ns
                and st_before.st_ctime_ns == st_after.st_ctime_ns
                and len(data) == (st_after.st_size - eff_offset)
            )
            latest_stat_ns = max(st_after.st_mtime_ns, st_after.st_ctime_ns)
            is_clean = stable and (read_started_ns - latest_stat_ns >= _racy_stat_window_ns(st_after.st_mtime_ns, st_after.st_ctime_ns))
            with _CACHE_LOCK:
                if p_str not in _EVENTS_AFTER_CACHE and len(_EVENTS_AFTER_CACHE) >= _EVENTS_AFTER_CACHE_MAX:
                    _EVENTS_AFTER_CACHE.pop(next(iter(_EVENTS_AFTER_CACHE)))
                _EVENTS_AFTER_CACHE[p_str] = (
                    st_after.st_ino,
                    st_after.st_size,
                    st_after.st_mtime_ns,
                    st_after.st_ctime_ns,
                    is_clean,
                    eff_offset,
                    at,
                    out,
                )
            return at, list(out)
        return at, out

    def _record_impl(self, kind: str, at: str | None = None, **fields: Any) -> Any:
        try:
            stamp = at or self.ctx.clock.now_sec()
            extra = dict(fields)
            if kind in ("user", "pm", "agent"):
                now_ms = int(self.ctx.clock.time() * 1000)
                if "at_ms" not in extra:
                    extra["at_ms"] = now_ms if at is None else _stamp_to_ms(stamp, now_ms)
                if "tz" not in extra:
                    extra["tz"] = local_tz_offset(self.ctx.clock.datetime_now())
            return self.ctx.store.append_event(self.slug, {"at": stamp, "type": kind, **extra})
        except (OSError, TypeError, ValueError):
            return None

    def record(self, kind: str, at: str | None = None, **fields: Any) -> Any:
        """Append one event to the project's conversation log, projects/<project>/conversation.jsonl.

        Nothing may fail because of it, so errors are swallowed.
        """
        if getattr(self.ctx, "_legacy", False) and record is not _DEFAULT_RECORD:
            if at is None:
                return record(self.repo, kind, **fields)
            return record(self.repo, kind, at=at, **fields)
        return self._record_impl(kind, at=at, **fields)

    def events(self) -> list[dict[str, Any]]:
        """The events of the project's conversation log, oldest first."""
        return self.ctx.store.all_events(self.slug)


    def receipts(self) -> list[dict[str, Any]]:
        """Recent user-message receipts for this project, oldest first."""
        return read_receipts(self.files.receipts)

    def tail(self, turns: int = 6, width: int = 700) -> list[dict[str, str]]:
        """The last exchanges in the conversation log: what the user said and the PM's reply to it.

        The reply to a user turn is the first `pm` event after it. Later ones answer something else (a finished
        background wait, the next session taking over), and so does any reply after an `agent` event. What the user said
        again before that reply (words a turn took in while it worked) is one exchange with what came first.
        """
        out: list[dict[str, str]] = []
        awaiting_reply = False
        for event in self.events():
            kind = event.get("type")
            if kind == "user":
                raw_txt = str(event.get("text") or "")
                if is_bare_hc_notice(raw_txt):
                    continue
                txt = strip_internal_protocol(raw_txt) if ("#env_" in raw_txt or "[from" in raw_txt.lower()) else raw_txt
                if not txt or is_bare_hc_notice(txt):
                    continue
                if awaiting_reply:
                    # Words said before the reply came (taken in while the turn worked, or after a stopped turn): one reply
                    # answers them all.
                    out[-1]["user"] += "\n" + txt
                else:
                    out.append({"user": txt, "pm": ""})
                    awaiting_reply = True
            elif kind == "agent" and not event.get("wake"):  # one with `wake` is written where it was sent, not read
                awaiting_reply = False
            elif kind == "pm" and event.get("after") == "deliver":
                pass  # the reply to a batch of events
            elif kind == "pm" and awaiting_reply and not event.get("notice"):  # a notice of rotate's answers nothing
                out[-1]["pm"] = str(event.get("text") or "")
                awaiting_reply = False
        return [{"user": clip(t["user"], width), "pm": clip(t["pm"], width)} for t in out[-turns:]]

    def turn_cause(self) -> dict[str, Any]:
        """{"after": "deliver", "batch": [start, end]} when the turn ending now was started by a delivered batch."""
        try:
            snap = json.loads(self.files.pm_turn.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            snap = None
        if isinstance(snap, dict):
            turn = snap.get("turn")
            if isinstance(turn, dict):
                phase = str(turn.get("phase") or "idle")
                if phase not in ("idle", "offline", "starting"):
                    cause_obj = turn.get("cause")
                    if isinstance(cause_obj, dict):
                        kind = str(cause_obj.get("kind") or "")
                        if kind == "deliver":
                            batch = cause_obj.get("batch")
                            return {"after": "deliver", **({"batch": list(batch)} if isinstance(batch, list) else {})}
                        if kind:
                            return {}
        # 1-version read-only fallback for unupgraded peers/migrations (§4.8).
        try:
            cause = json.loads(self.files.turn_cause.read_text())
        except (OSError, ValueError):
            return {}
        return {k: cause[k] for k in ("after", "batch") if k in cause} if isinstance(cause, dict) else {}


def events_after(repo: str | Path, offset: int) -> tuple[int, list[tuple[int, dict[str, Any]]]]:
    """(end, [(start, event), ...]): the complete lines of the conversation log after byte offset."""
    return Conversation(Context.from_env(), repo).events_after(offset)


def record(repo: str | Path, kind: str, at: str | None = None, **fields: Any) -> Any:
    """Append one event to the project's conversation log, projects/<project>/conversation.jsonl."""
    return Conversation(Context.from_env(), repo)._record_impl(kind, at=at, **fields)


_DEFAULT_RECORD = record


def conversation(repo: str | Path) -> list[dict[str, Any]]:
    """The events of the project's conversation log, oldest first."""
    return Conversation(Context.from_env(), repo).events()


def log_tail(repo: str | Path, turns: int = 6, width: int = 700) -> list[dict[str, str]]:
    """The last exchanges in the conversation log: what the user said and the PM's reply to it."""
    return Conversation(Context.from_env(), repo).tail(turns=turns, width=width)


def turn_cause(repo: str | Path) -> dict[str, Any]:
    """{"after": "deliver", "batch": [start, end]} when the turn ending now was started by a delivered batch."""
    return Conversation(Context.from_env(), repo).turn_cause()
