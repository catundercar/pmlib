"""Pre-launch local workspace trust configuration for coding agents (`agy`, `claude`, `codex`) and shared workspace
path matching helpers. Layer 1."""
from __future__ import annotations

import contextlib
import json
import logging
import os
from pathlib import Path
import re
import stat
import tempfile
import time
from typing import Any, Callable, Iterable, Mapping, Sequence

try:
    import fcntl
except ImportError:
    fcntl = None  # type: ignore[assignment]
try:
    import msvcrt
except ImportError:
    msvcrt = None  # type: ignore[assignment]

from ..osutil import workspace_trust_allowed
from . import _tomllib as tomllib
from . import base as base_mod
from .reads import wide_folder

_LOG = logging.getLogger(__name__)
_CODEX_PROJECT_HEADER_RE = re.compile(r"^\s*\[projects\.([^\]]+)\]\s*(?:#.*)?$")
_PROGRAM_ALIASES = {"antigravity": "agy", "claude-code": "claude"}
_WRITE_RETRIES = 2


def _raw_path_str(val: str | Path | None) -> str:
    """Convert a path value to string without stripping spaces (trailing spaces can be part of real dir names)."""
    if val is None:
        return ""
    text = os.fspath(val) if isinstance(val, (str, os.PathLike)) else str(val)
    if not text or any(ch in text for ch in ("\0", "\n", "\r")):
        return ""
    return text


def same_workspace_dir(a: str | Path | None, b: str | Path | None) -> bool:
    """True when `a` and `b` denote the same absolute workspace directory (handling symlinks/normalization without
    stripping significant spaces)."""
    sa = _raw_path_str(a)
    sb = _raw_path_str(b)
    if not sa or not sb:
        return False
    pa, pb = Path(sa), Path(sb)
    if ".." in pa.parts or ".." in pb.parts:
        return False
    if os.path.normpath(sa) == os.path.normpath(sb):
        return True
    if pa.is_absolute() and pb.is_absolute():
        with contextlib.suppress(OSError):
            return pa.resolve() == pb.resolve()
    return False


def safe_workspace_dir(path: str | Path | None) -> str:
    """Return `path` string when it is a safe, non-wide absolute directory path (no `..`), else empty string."""
    raw = _raw_path_str(path)
    if not raw:
        return ""
    p = Path(raw)
    if not p.is_absolute() or ".." in p.parts or wide_folder(p):
        return ""
    return raw


def task_workspace_dir(task: Mapping[str, Any] | None, *, store: Any = None) -> str:
    """Recorded local workspace directory for a dispatched task (`worktree`, `in_place`, or a reviewer's target)."""
    if not isinstance(task, Mapping):
        return ""
    direct = _raw_path_str(task.get("worktree")) or _raw_path_str(task.get("in_place"))
    if direct:
        return direct
    review_of = str(task.get("review_of") or "").strip()
    if review_of and store is not None:
        parent = store.task(review_of) or {}
        if isinstance(parent, Mapping):
            parent_dir = (
                _raw_path_str(parent.get("worktree"))
                or _raw_path_str(parent.get("in_place"))
                or _raw_path_str(parent.get("repo"))
            )
            if parent_dir:
                return parent_dir
    return ""


def _candidate_paths(cwd: str | Path | None, *, extra: Iterable[str | Path | None] = ()) -> list[str]:
    """Return normalized absolute directory spellings safe to pre-trust (excluding `wide_folder` and non-dirs,
    preserving significant spaces)."""
    out: list[str] = []
    for raw in (cwd, *extra):
        text = _raw_path_str(raw)
        if not text:
            continue
        p = Path(text)
        if not p.is_absolute() or ".." in p.parts:
            continue
        try:
            if not p.is_dir():
                continue
            abs_p = Path(os.path.normpath(str(p.absolute())))
            res_p = Path(os.path.normpath(str(p.resolve())))
        except OSError:
            continue
        for candidate in (abs_p, res_p):
            if wide_folder(candidate):
                continue
            s = str(candidate)
            if s not in out:
                out.append(s)
    return out


def _safe_config_file(path: Path) -> bool:
    """Refuse symlinks and non-regular files before reading or modifying a user's agent config."""
    try:
        if path.is_symlink():
            return False
        if path.exists() and not path.is_file():
            return False
    except OSError:
        return False
    return True


def _file_sig(path: Path) -> tuple[int, int, int] | None:
    """Identity + mtime + size snapshot for optimistic external-write detection."""
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return None
    except OSError:
        return (-1, -1, -1)
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        return (-1, -1, -1)
    return (st.st_ino, st.st_mtime_ns, st.st_size)


def _write_config_cas(
    path: Path,
    data: bytes,
    *,
    expected_sig: tuple[int, int, int] | None,
    private: bool = False,
) -> bool:
    """Atomically write `data` to `path` only if `path` has not changed since `expected_sig`.
    Returns True when replaced, False when a concurrent external write was detected."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = 0o600 if private else 0o644
    if expected_sig is not None and os.name != "nt":
        with contextlib.suppress(OSError):
            mode = stat.S_IMODE(os.lstat(path).st_mode)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=path.parent,
            prefix=f".{path.name}.{os.getpid()}.",
            suffix=".tmp",
            delete=False,
        ) as f:
            tmp_path = Path(f.name)
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        if os.name != "nt":
            with contextlib.suppress(OSError):
                os.chmod(tmp_path, mode)
        if _file_sig(path) != expected_sig:
            return False
        os.replace(tmp_path, path)
        tmp_path = None
        return True
    finally:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                tmp_path.unlink(missing_ok=True)


@contextlib.contextmanager
def _maybe_lock(lock_path: Path | None, *, timeout: float = 5.0):
    if lock_path is None or (fcntl is None and msvcrt is None):
        yield
        return
    lock_path = Path(lock_path)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "a+b") as fh:
        deadline = time.monotonic() + timeout
        acquired = False
        while True:
            try:
                if fcntl is not None:
                    fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                else:
                    assert msvcrt is not None
                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                acquired = True
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.02)
        try:
            yield
        finally:
            if acquired:
                with contextlib.suppress(OSError):
                    if fcntl is not None:
                        fcntl.flock(fh, fcntl.LOCK_UN)
                    else:
                        assert msvcrt is not None
                        fh.seek(0)
                        msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)


def _merge_update(
    path: Path,
    plan_fn: Callable[[str | None], tuple[str, bytes | None]],
    *,
    lock_path: Path | None,
    private: bool,
    label: str,
) -> bool:
    """Two-phase config updater:
    1. Unlocked read-only fast path: skip locking & writing entirely when already satisfied.
    2. Locked minimal-delta merge with pre-replace stat check (retries once on concurrent external write).
    `plan_fn(raw_text_or_none)` returns `("ok", None)` when already satisfied, `("write", bytes)` to update,
    or `("fail", None)` when the config is malformed/unsupported."""
    if not _safe_config_file(path):
        _LOG.warning("workspace pre-trust skipped for %s: unsafe config target", label)
        return False

    # Phase 1: unlocked read-only check so already-trusted workspaces do zero locking and zero disk writes.
    try:
        raw_ro = path.read_text(encoding="utf-8") if path.is_file() else None
    except (OSError, UnicodeError) as exc:
        _LOG.warning("workspace pre-trust skipped for %s: %s", label, exc)
        return False
    status_ro, _ = plan_fn(raw_ro)
    if status_ro == "ok":
        return True
    if status_ro == "fail":
        _LOG.warning("workspace pre-trust skipped for %s: malformed config", label)
        return False

    # Phase 2: locked minimal-delta re-read, merge, and atomic CAS replace.
    with _maybe_lock(lock_path):
        for _ in range(_WRITE_RETRIES):
            if not _safe_config_file(path):
                _LOG.warning("workspace pre-trust skipped for %s: unsafe config target", label)
                return False
            sig = _file_sig(path)
            if sig == (-1, -1, -1):
                _LOG.warning("workspace pre-trust skipped for %s: unsafe config stat", label)
                return False
            try:
                raw_latest = path.read_text(encoding="utf-8") if sig is not None else None
            except (OSError, UnicodeError) as exc:
                _LOG.warning("workspace pre-trust skipped for %s: %s", label, exc)
                return False
            status, payload = plan_fn(raw_latest)
            if status == "ok":
                return True
            if status != "write" or payload is None:
                _LOG.warning("workspace pre-trust skipped for %s: malformed config", label)
                return False
            if _write_config_cas(path, payload, expected_sig=sig, private=private):
                return True
        _LOG.warning("workspace pre-trust skipped for %s: concurrent external modification", label)
        return False


def trust_agy_workspace(
    paths: Sequence[str],
    settings_path: Path,
    *,
    lock_path: Path | None = None,
) -> bool:
    """Add `paths` to Antigravity CLI's `settings.json` `trustedWorkspaces` list (read-only fast path, atomic)."""
    if not paths:
        return False

    def _plan(raw: str | None) -> tuple[str, bytes | None]:
        data: dict[str, Any] = {}
        if raw is not None:
            try:
                loaded = json.loads(raw)
            except ValueError:
                return "fail", None
            if not isinstance(loaded, dict):
                return "fail", None
            data = loaded
        trusted = data.get("trustedWorkspaces")
        if trusted is None:
            trusted_list: list[Any] = []
        elif isinstance(trusted, list):
            trusted_list = list(trusted)
        else:
            return "fail", None
        existing = {x for x in trusted_list if isinstance(x, str)}
        missing = [p for p in paths if p not in existing]
        if not missing:
            return "ok", None
        data["trustedWorkspaces"] = trusted_list + missing
        return "write", (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode("utf-8")

    return _merge_update(settings_path, _plan, lock_path=lock_path, private=True, label="agy")


def trust_claude_workspace(
    paths: Sequence[str],
    state_path: Path,
    *,
    lock_path: Path | None = None,
) -> bool:
    """Set `projects[<path>].hasTrustDialogAccepted = true` in Claude Code's `.claude.json` (read-only fast path, atomic)."""
    if not paths:
        return False

    def _plan(raw: str | None) -> tuple[str, bytes | None]:
        data: dict[str, Any] = {}
        if raw is not None:
            try:
                loaded = json.loads(raw)
            except ValueError:
                return "fail", None
            if not isinstance(loaded, dict):
                return "fail", None
            data = loaded
        projects_raw = data.get("projects")
        if projects_raw is None:
            projects: dict[str, Any] = {}
        elif isinstance(projects_raw, dict):
            projects = dict(projects_raw)
        else:
            return "fail", None
        changed = False
        for p in paths:
            entry = projects.get(p)
            if isinstance(entry, dict):
                if entry.get("hasTrustDialogAccepted") is True:
                    continue
                projects[p] = {**entry, "hasTrustDialogAccepted": True}
                changed = True
            elif entry is None:
                projects[p] = {"hasTrustDialogAccepted": True}
                changed = True
        if not changed:
            return "ok", None
        data["projects"] = projects
        return "write", (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode("utf-8")

    return _merge_update(state_path, _plan, lock_path=lock_path, private=True, label="claude")


def _codex_header_project_key(line: str) -> str | None:
    """If `line` is a `[projects.<key>]` TOML table header, return the decoded project path key, else None."""
    m = _CODEX_PROJECT_HEADER_RE.match(line)
    if not m:
        return None
    try:
        parsed = tomllib.loads(f"[projects.{m.group(1).strip()}]\n_probe = 1\n")
    except tomllib.TOMLDecodeError:
        return None
    projects = parsed.get("projects")
    if isinstance(projects, dict) and len(projects) == 1:
        key = next(iter(projects.keys()))
        if isinstance(projects.get(key), dict) and projects[key].get("_probe") == 1:
            return str(key)
    return None


def trust_codex_workspace(
    paths: Sequence[str],
    config_path: Path,
    *,
    lock_path: Path | None = None,
) -> bool:
    """Ensure `[projects."<path>"] trust_level = "trusted"` in Codex's `config.toml` without disturbing comments,
    unrelated tables, or explicit user `trust_level = "untrusted"` settings (read-only fast path, atomic)."""
    if not paths:
        return False

    def _plan(raw: str | None) -> tuple[str, bytes | None]:
        text = "" if raw is None else raw
        try:
            parsed = tomllib.loads(text) if text.strip() else {}
        except tomllib.TOMLDecodeError:
            return "fail", None
        projects_raw = parsed.get("projects")
        if projects_raw is not None and not isinstance(projects_raw, dict):
            return "fail", None
        projects = projects_raw if isinstance(projects_raw, dict) else {}

        to_insert: list[str] = []
        to_append: list[str] = []
        for p in paths:
            entry = projects.get(p)
            if isinstance(entry, dict):
                if "trust_level" in entry:
                    # Already trusted, or explicitly set by the user (e.g. "untrusted") — never overwrite.
                    continue
                to_insert.append(p)
            elif entry is None:
                to_append.append(p)

        if not to_insert and not to_append:
            return "ok", None

        candidate = text
        inserted_ok: set[str] = set()
        if to_insert:
            lines = candidate.splitlines(keepends=True)
            out_lines: list[str] = []
            want = set(to_insert)
            for line in lines:
                out_lines.append(line)
                key = _codex_header_project_key(line.rstrip("\r\n"))
                if key in want and key not in inserted_ok:
                    nl = "\r\n" if line.endswith("\r\n") else "\n"
                    if not line.endswith(("\n", "\r")):
                        out_lines[-1] = line + nl
                    out_lines.append(f'trust_level = "trusted"{nl}')
                    inserted_ok.add(key)
            candidate = "".join(out_lines)
            missing_insert = [p for p in to_insert if p not in inserted_ok]
            if missing_insert:
                prefix_lines = [f'projects.{json.dumps(p)}.trust_level = "trusted"\n' for p in missing_insert]
                candidate = "".join(prefix_lines) + candidate

        if to_append:
            chunks = [f'[projects.{json.dumps(p)}]\ntrust_level = "trusted"\n' for p in to_append]
            sep = ""
            if candidate:
                if not candidate.endswith("\n"):
                    sep = "\n\n"
                elif not candidate.endswith("\n\n"):
                    sep = "\n"
            candidate = candidate + sep + "\n".join(chunks)

        try:
            verified = tomllib.loads(candidate)
        except tomllib.TOMLDecodeError:
            return "fail", None
        v_projects = verified.get("projects") if isinstance(verified.get("projects"), dict) else {}
        for p in (*to_insert, *to_append):
            if not isinstance(v_projects.get(p), dict) or v_projects[p].get("trust_level") != "trusted":
                return "fail", None
        return "write", candidate.encode("utf-8")

    return _merge_update(config_path, _plan, lock_path=lock_path, private=False, label="codex")


def _resolve_program(kind: str, kinds: Mapping[str, Mapping[str, Any]] | None = None) -> str:
    raw_kind = str(kind or "").strip().lower()
    if not raw_kind:
        return ""
    table = base_mod.agent_kinds() if kinds is None else kinds
    spec = table.get(raw_kind)
    argv = (spec or {}).get("argv") if isinstance(spec, Mapping) else None
    program = Path(str(argv[0])).name.lower() if isinstance(argv, (list, tuple)) and argv else raw_kind
    return _PROGRAM_ALIASES.get(program, program)


def ensure_workspace_trusted(
    kind: str,
    cwd: str | Path | None,
    *,
    repo: str | Path | None = None,
    agy_dir: Path | None = None,
    claude_state_file: Path | None = None,
    codex_dir: Path | None = None,
    lock_dir: Path | None = None,
    cfg: Mapping[str, Any] | None = None,
    kinds: Mapping[str, Mapping[str, Any]] | None = None,
) -> bool:
    """Pre-trust `cwd` (and `repo` for Codex worktrees/subdirectories) in the agent's local trust store before launch.
    Best-effort fail-safe: logs a warning and returns False instead of raising on unreadable/corrupt configs."""
    if not workspace_trust_allowed(cfg):
        return False
    program = _resolve_program(kind, kinds=kinds)
    if program not in ("agy", "claude", "codex"):
        return False
    extra = (repo,) if (program == "codex" and repo) else ()
    paths = _candidate_paths(cwd, extra=extra)
    if not paths:
        return False
    lock_path = (Path(lock_dir) / f"trust-{program}.lock") if lock_dir is not None else None
    try:
        if program == "agy":
            target = (Path(agy_dir) if agy_dir is not None else (Path.home() / ".gemini" / "antigravity-cli")) / "settings.json"
            return trust_agy_workspace(paths, target, lock_path=lock_path)
        if program == "claude":
            target = Path(claude_state_file) if claude_state_file is not None else (Path.home() / ".claude.json")
            return trust_claude_workspace(paths, target, lock_path=lock_path)
        if program == "codex":
            target = (Path(codex_dir) if codex_dir is not None else (Path.home() / ".codex")) / "config.toml"
            return trust_codex_workspace(paths, target, lock_path=lock_path)
    except (OSError, UnicodeError, ValueError, RuntimeError) as exc:
        _LOG.warning("workspace pre-trust failed for %s: %s", program, exc)
        return False
    return False
