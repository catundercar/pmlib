"""Disk persistence, idempotency prompts, and safe `work/` sandbox file operations for `QuickSession`. Layer 3."""
from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path
import re
import shutil
from typing import Any, Callable, Sequence

from ..errors import NotFound, Refused
from ..home import Home, QuickSessionFiles
from ..osutil import clip
from ..store import _read_json_dict_cached, file_lock, update_quick_prompt_receipt, write_atomic
from ..terminals.events import replace_task_file


QUICK_ID_RE = re.compile(r"^q-[a-z0-9][a-z0-9-]{2,60}$")
DEFAULT_IDLE_TTL_HOURS = 12.0
SCRATCH_FILES_COUNT_CAP = 50
SCRATCH_FILE_READ_MAX = 1_000_000
ATTACHMENT_MAX_BYTES = 25 << 20
ARCHIVED_STATE_LIMIT = 20
QUICK_MSG_ID_RE = re.compile(r"^[A-Za-z0-9._:@-]{1,128}$")
_SKIP_DIRS = frozenset({"__pycache__", ".git", ".venv", "node_modules"})


def valid_quick_id(qid: str) -> bool:
    """True when `qid` is a safe quick session identifier."""
    return isinstance(qid, str) and bool(QUICK_ID_RE.match(qid))


def validate_msg_id(msg_id: str) -> str:
    """Validate client-provided `msg_id` for idempotency."""
    clean = str(msg_id or "").strip()
    if not clean or not QUICK_MSG_ID_RE.match(clean):
        raise ValueError(f"invalid msg_id: {msg_id!r}")
    return clean


def new_quick_id(clock: Any, quick_root: Path) -> str:
    """Generate a unique quick session ID (`q-YYYYMMDD-<4 hex>`)."""
    stamp = clock.datetime_now().strftime("%Y%m%d")
    for _ in range(32):
        cand = f"q-{stamp}-{os.urandom(2).hex()}"
        if not (quick_root / cand).exists():
            return cand
    return f"q-{stamp}-{os.urandom(4).hex()}"


def derive_title(text: str, fallback: str = "New quick session") -> str:
    """Derive a concise single-line title from prompt text."""
    collapsed = " ".join(str(text or "").split())
    if not collapsed:
        return fallback
    return clip(collapsed, 64)


def read_session(qf: QuickSessionFiles, *, readonly: bool = False) -> dict[str, Any] | None:
    """Read `<home>/quick/<id>/session.json` if present and valid JSON."""
    return _read_json_dict_cached(qf.session, copy=not readonly)


def write_session(qf: QuickSessionFiles, data: dict[str, Any]) -> None:
    """Atomically write `<home>/quick/<id>/session.json` under its per-session lock."""
    qf.ensure()
    payload = (json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    with file_lock(qf.session_lock):
        write_atomic(qf.session, payload, replace_fn=replace_task_file)


def change_session(
    qf: QuickSessionFiles,
    fn: Callable[[dict[str, Any] | None], dict[str, Any] | None],
) -> dict[str, Any] | None:
    """Locked read-modify-write for `<home>/quick/<id>/session.json`."""
    qf.root.mkdir(parents=True, exist_ok=True)
    with file_lock(qf.session_lock):
        cur = read_session(qf)
        updated = fn(dict(cur) if isinstance(cur, dict) else None)
        if updated is None:
            return cur
        payload = (json.dumps(updated, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
        write_atomic(qf.session, payload, replace_fn=replace_task_file)
        return updated


def list_session_ids(home: Home) -> list[str]:
    """List valid quick session IDs under `home.quick`, sorted deterministically."""
    if not home.quick.is_dir():
        return []
    out: list[str] = []
    try:
        entries = sorted(home.quick.iterdir())
    except OSError:
        return []
    for entry in entries:
        if entry.is_dir() and valid_quick_id(entry.name) and (entry / "session.json").is_file():
            out.append(entry.name)
    return out


def load_all_sessions(home: Home, *, readonly: bool = False) -> list[dict[str, Any]]:
    """Load every valid `session.json` under `home.quick`."""
    rows: list[dict[str, Any]] = []
    for qid in list_session_ids(home):
        data = read_session(home.quick_session(qid), readonly=readonly)
        if data is not None:
            if not data.get("id"):
                data = dict(data) if readonly else data
                data["id"] = qid
            rows.append(data)
    return rows


def read_prompts(qf: QuickSessionFiles, *, limit: int = 200) -> list[dict[str, Any]]:
    """Read prompt records from `prompts.jsonl` (up to trailing `limit` entries)."""
    if not qf.prompts.is_file():
        return []
    rows: list[dict[str, Any]] = []
    try:
        text = qf.prompts.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    for line in text.split("\n"):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        if isinstance(obj, dict):
            rows.append(obj)
    if limit > 0 and len(rows) > limit:
        return rows[-limit:]
    return rows


def append_prompt(qf: QuickSessionFiles, entry: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    """Append a prompt entry to `prompts.jsonl`, deduplicating on non-empty `msg_id` under lock.

    A prior entry whose `delivery_status == "failed"` never blocks retrying with the same `msg_id`.
    Returns `(created, stored_entry)`.
    """
    qf.ensure()
    msg_id = str(entry.get("msg_id") or "").strip()
    with file_lock(qf.session_lock):
        existing = read_prompts(qf, limit=0)
        if msg_id:
            for item in existing:
                if (
                    str(item.get("msg_id") or "").strip() == msg_id
                    and str(item.get("delivery_status") or "").strip() != "failed"
                ):
                    return False, item
        row = dict(entry)
        row.setdefault("seq", len(existing) + 1)
        line = json.dumps(row, ensure_ascii=False) + "\n"
        with open(qf.prompts, "a", encoding="utf-8") as f:
            f.write(line)
            f.flush()
            os.fsync(f.fileno())
        return True, row


def find_prompt_by_msg_id(qf: QuickSessionFiles, msg_id: str) -> dict[str, Any] | None:
    """Return the active/delivered prompt entry matching `msg_id` in `prompts.jsonl`, or None.

    Entries marked `delivery_status == "failed"` are ignored so retrying with the same `msg_id`
    is never silently swallowed as `deduped`.
    """
    clean = str(msg_id or "").strip()
    if not clean:
        return None
    for item in reversed(read_prompts(qf, limit=0)):
        if (
            str(item.get("msg_id") or "").strip() == clean
            and str(item.get("delivery_status") or "").strip() != "failed"
        ):
            return item
    return None


def count_failed_prompts_by_msg_id(qf: QuickSessionFiles, msg_id: str) -> int:
    """Count prior failed delivery attempts for `msg_id` in `prompts.jsonl`."""
    clean = str(msg_id or "").strip()
    if not clean:
        return 0
    return sum(
        1
        for item in read_prompts(qf, limit=0)
        if (
            str(item.get("msg_id") or "").strip() == clean
            and str(item.get("delivery_status") or "").strip() == "failed"
        )
    )


def update_prompt_delivery(
    home: Home,
    qid: str,
    *,
    msg_id: str = "",
    delivery_id: str = "",
    terminal: str = "",
    status: str,
    error: str = "",
    blocked_reason: str = "",
    now_ms: int = 0,
) -> dict[str, Any] | None:
    """Update a QuickSession prompt's delivery receipt (`delivered` / `failed`) atomically in `prompts.jsonl`."""
    return update_quick_prompt_receipt(
        home,
        qid,
        msg_id=msg_id,
        delivery_id=delivery_id,
        terminal=terminal,
        status=status,
        error=error,
        blocked_reason=blocked_reason,
        now_ms=now_ms,
    )


def find_session_by_msg_id(home: Home, msg_id: str) -> dict[str, Any] | None:
    """Find an existing quick session created with `msg_id` (for idempotent `quick new`/`start`)."""
    clean = str(msg_id or "").strip()
    if not clean:
        return None
    for data in load_all_sessions(home):
        if str(data.get("first_msg_id") or "").strip() == clean:
            return data
        qid = str(data.get("id") or "")
        if not qid:
            continue
        for item in read_prompts(home.quick_session(qid), limit=10):
            if str(item.get("msg_id") or "").strip() == clean:
                return data
    return None


def copy_attachments(qf: QuickSessionFiles, sources: Sequence[str | Path]) -> list[dict[str, Any]]:
    """Copy local attachment files into `quick/<id>/attachments/` and return metadata dicts."""
    if not sources:
        return []
    qf.ensure()
    qf.attachments.mkdir(parents=True, exist_ok=True)
    copied: list[dict[str, Any]] = []
    for raw_src in sources:
        src = Path(raw_src).expanduser()
        if not src.is_file():
            raise NotFound(f"attachment not found: {raw_src}")
        size = src.stat().st_size
        if size > ATTACHMENT_MAX_BYTES:
            raise Refused(f"attachment exceeds {ATTACHMENT_MAX_BYTES} bytes: {src.name}")
        safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", src.name).strip("._") or "attachment"
        if "." in src.name and "." not in safe_name:
            safe_name = f"{safe_name}.{src.suffix.lstrip('.')}"
        dest = qf.attachments / safe_name
        if dest.exists():
            stem = dest.stem
            suffix = dest.suffix
            idx = 2
            while dest.exists():
                dest = qf.attachments / f"{stem}-{idx}{suffix}"
                idx += 1
        shutil.copy2(src, dest)
        copied.append({
            "name": dest.name,
            "path": str(dest),
            "size": size,
            "source_name": src.name,
        })
    return copied


def _is_hidden_name(name: str) -> bool:
    return name.startswith(".") or name in _SKIP_DIRS


def _walk_work_files(work_dir: Path, *, limit: int) -> list[tuple[str, Path]]:
    """Return sorted `(rel_posix, path)` for non-hidden regular files strictly inside `work_dir`."""
    if not work_dir.is_dir():
        return []
    try:
        work_real = work_dir.resolve()
    except OSError:
        return []
    out: list[tuple[str, Path]] = []
    for root_str, dirs, files in os.walk(work_dir, followlinks=False):
        dirs[:] = sorted(d for d in dirs if not _is_hidden_name(d))
        root_p = Path(root_str)
        for fname in sorted(files):
            if _is_hidden_name(fname):
                continue
            cand = root_p / fname
            if cand.is_symlink():
                try:
                    cand_real = cand.resolve()
                except OSError:
                    continue
                if cand_real == work_real or work_real not in cand_real.parents:
                    continue
            if not cand.is_file():
                continue
            rel = cand.relative_to(work_dir).as_posix()
            out.append((rel, cand))
            if len(out) >= limit:
                return out
    return out


def count_scratch_files(work_dir: Path, *, cap: int = SCRATCH_FILES_COUNT_CAP) -> int:
    """Count non-hidden regular files in `work_dir`, bounded by `cap`."""
    limit = max(1, int(cap))
    stack: list[str] = [str(work_dir)]
    work_real: Path | None = None
    count = 0
    while stack:
        cur = stack.pop()
        try:
            with os.scandir(cur) as it:
                for e in it:
                    name = e.name
                    if name.startswith(".") or name in _SKIP_DIRS:
                        continue
                    try:
                        if e.is_symlink():
                            if work_real is None:
                                work_real = work_dir.resolve()
                            cand_real = Path(e.path).resolve()
                            if cand_real == work_real or work_real not in cand_real.parents:
                                continue
                            if cand_real.is_file():
                                count += 1
                                if count >= limit:
                                    return count
                            continue
                        if e.is_dir(follow_symlinks=False):
                            stack.append(e.path)
                        elif e.is_file(follow_symlinks=False):
                            count += 1
                            if count >= limit:
                                return count
                    except OSError:
                        continue
        except OSError:
            continue
    return count


def list_scratch_files(work_dir: Path, *, limit: int = 500) -> list[dict[str, Any]]:
    """List non-hidden regular files in `work_dir` with size and mtime."""
    rows: list[dict[str, Any]] = []
    for rel, cand in _walk_work_files(work_dir, limit=max(1, int(limit))):
        try:
            st = cand.stat()
        except OSError:
            continue
        rows.append({
            "path": rel,
            "size": int(st.st_size),
            "mtime_ms": int(st.st_mtime * 1000),
        })
    return rows


def validate_rel_path(rel_path: str) -> str:
    """Validate and normalize a relative path inside `work/`, rejecting any traversal."""
    raw = str(rel_path or "").strip()
    if not raw or "\x00" in raw or "\\" in raw:
        raise Refused(f"invalid scratch file path: {rel_path!r}")
    if raw.startswith("/") or (len(raw) >= 2 and raw[1] == ":"):
        raise Refused(f"path must be relative to work/: {rel_path!r}")
    parts = [p for p in raw.split("/") if p != ""]
    if not parts or any(p in (".", "..") for p in parts):
        raise Refused(f"path traversal is forbidden: {rel_path!r}")
    return "/".join(parts)


def resolve_scratch_file(work_dir: Path, rel_path: str) -> Path:
    """Safely resolve a relative path inside `work_dir`, blocking `..` and symlink escapes."""
    clean = validate_rel_path(rel_path)
    if not work_dir.is_dir():
        raise NotFound(f"scratch file not found: {clean}")
    try:
        work_real = work_dir.resolve()
    except OSError as err:
        raise NotFound(f"scratch directory unavailable: {err}") from err
    cand = work_dir / clean
    # Check symlink components lexically before resolving.
    probe = work_dir
    for part in clean.split("/"):
        probe = probe / part
        if probe.is_symlink():
            try:
                resolved_probe = probe.resolve()
            except OSError as err:
                raise Refused(f"cannot read symlink {clean}: {err}") from err
            if resolved_probe != work_real and work_real not in resolved_probe.parents:
                raise Refused(f"symlink escapes work sandbox: {clean}")
    try:
        target = cand.resolve()
    except OSError as err:
        raise NotFound(f"scratch file not found: {clean}") from err
    if target == work_real or work_real not in target.parents:
        raise Refused(f"path escapes work sandbox: {clean}")
    if not target.exists() or not target.is_file():
        raise NotFound(f"scratch file not found: {clean}")
    return target


def read_scratch_file(
    work_dir: Path,
    rel_path: str,
    *,
    max_bytes: int = SCRATCH_FILE_READ_MAX,
) -> dict[str, Any]:
    """Safely read a file from `work_dir`, returning metadata and text (or `binary: True`)."""
    clean = validate_rel_path(rel_path)
    target = resolve_scratch_file(work_dir, clean)
    st = target.stat()
    size = int(st.st_size)
    if size > max_bytes:
        raise Refused(f"scratch file {clean} is {size} bytes (max {max_bytes})")
    raw = target.read_bytes()
    if b"\x00" in raw:
        return {"path": clean, "size": size, "mtime_ms": int(st.st_mtime * 1000), "binary": True, "text": ""}
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return {"path": clean, "size": size, "mtime_ms": int(st.st_mtime * 1000), "binary": True, "text": ""}
    return {"path": clean, "size": size, "mtime_ms": int(st.st_mtime * 1000), "binary": False, "text": text}
