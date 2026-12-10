"""The seat process and its state: `pm.py seat` hosts one PM session after another in the project's fixed PM
terminal; seat.json and next-session.json are what it shares with `rotate`, `end-session` and an older seat
still running. Layer 3."""
from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
from typing import Any, Callable, Mapping, Sequence

try:
    import termios
except ImportError:
    termios = None

try:
    import ctypes
    from ctypes import wintypes as _wintypes
except ImportError:
    ctypes = None
    _wintypes = None

from .. import osutil
from ..agents.base import READY_MARKS, is_seat_argv, unwrap_seat_argv
from ..agents.sessions import sessions_reader
from ..context import Context
from ..contracts.build import _source_sha, runtime_identity
from ..events.supervisor import _status_parts, deliver_under_typist_lock, transport_for
from ..home import ProjectFiles, project_slug
from ..messaging.address import LogicalAddress, parse_legacy_endpoint
from ..messaging.envelope import P0_CONTROL, P4_BATCH, Envelope, new_env_id
from ..messaging.principal import Principal
from ..messaging.transports import LocalHcTransport, RemoteHcTransport
from ..messaging.typist import close_if_no_reply, typed_meta
from ..project import dormancy as dormancy_mod
from ..project.conversation import Conversation
from ..project.operations import legacy_seat_files
from ..project.project import ProjectRegistry
from ..project.rotation_marker import MAX_AGE, START_WAIT, fresh, read
from ..project.turn_reducer import record_endpoint
from ..project.turn_state import TurnTracker
from ..store import lock_file, registration_slug, replace_task_file, unlock_file, valid_slug, write_atomic
from ..terminals import hc as hc_mod
from ..terminals.hc import TerminalInfo
from ..terminals.screen import classify_stuck_screen
from ..workers.sessions import pm_session_info_for
from .launch import (
    AGY_COMPACT_ENV,
    is_agy_kind,
    pm_auto_reload_seat,
    pm_compact_env,
    pm_compact_tokens,
    pm_idle_compact_config,
)


def _is_real_hc(ctx: Context) -> bool:
    """Whether `ctx.hc` talks to the real `hc` binary (as opposed to a mocked `pm.hc` or `FakeHc`)."""
    if getattr(ctx, "_legacy", False):
        return hc_mod.hc is hc_mod._DEFAULT_HC
    return isinstance(ctx.hc, hc_mod.HcHost) and ctx.hc._runner is None


def seat_project_files(
    repo: str | Path = "",
    *,
    slug: str | None = None,
    rec: Mapping[str, Any] | None = None,
    ctx: Context | None = None,
) -> ProjectFiles:
    """Resolve `projects/<slug>/` for seat.lock, seat.json and next-session.json.

    Always honors an explicit `slug` or registration slug, and when given a directory path checks exact folder
    registrations without ever climbing to an enclosing Git repository's toplevel.
    """
    c = Context.from_env() if ctx is None else ctx
    eff_slug = str(slug or "").strip()
    if eff_slug and valid_slug(eff_slug):
        return c.home.project(eff_slug)
    if isinstance(rec, Mapping):
        rslug = registration_slug(rec)
        if rslug and valid_slug(rslug):
            return c.home.project(rslug)
    if repo:
        if isinstance(repo, str) and valid_slug(repo):
            if c.store is not None and c.store.registration(repo) is not None:
                return c.home.project(repo)
            if not Path(repo).is_dir():
                return c.home.project(repo)
        if c.store is not None:
            exact = ProjectRegistry(c).exact_folder_registration(repo)
            if isinstance(exact, Mapping):
                rslug = registration_slug(exact)
                if rslug and valid_slug(rslug):
                    return c.home.project(rslug)
        return c.home.project_for(repo)
    return c.home.project("project")


def _seat_registration(
    c: Context,
    repo: str | Path,
    slug: str | None,
    rec: Mapping[str, Any] | None,
) -> tuple[str, dict[str, Any] | None]:
    eff_slug = str(slug or "").strip()
    if eff_slug and not valid_slug(eff_slug):
        eff_slug = ""
    reg: dict[str, Any] | None = dict(rec) if isinstance(rec, Mapping) else None
    if not eff_slug and reg is not None:
        rslug = registration_slug(reg)
        if rslug and valid_slug(rslug):
            eff_slug = rslug
    if not eff_slug and repo:
        if isinstance(repo, str) and valid_slug(repo):
            if c.store is not None and c.store.registration(repo) is not None:
                eff_slug = repo
        if not eff_slug and c.store is not None:
            exact = ProjectRegistry(c).exact_folder_registration(repo)
            if isinstance(exact, Mapping):
                rslug = registration_slug(exact)
                if rslug and valid_slug(rslug):
                    eff_slug = rslug
                    if reg is None:
                        reg = dict(exact)
    if reg is None and eff_slug and c.store is not None:
        loaded = c.store.registration(eff_slug)
        if isinstance(loaded, dict):
            reg = loaded
    return eff_slug, reg


def _lock_held(path: Path) -> bool:
    if not path.exists():
        return False
    try:
        with open(path, "a+") as f:
            lock_file(f)
            unlock_file(f)
    except OSError:
        return True
    return False


def seat_running(
    repo: str | Path = "",
    *,
    slug: str | None = None,
    rec: Mapping[str, Any] | None = None,
    ctx: Context | None = None,
) -> bool:
    """Whether a live `pm.py seat` process currently holds projects/<slug>/seat.lock (or a verified
    pre-upgrade legacy seat lock belonging to the same registered terminal)."""
    c = Context.from_env() if ctx is None else ctx
    path = seat_project_files(repo, slug=slug, rec=rec, ctx=c).seat_lock
    if _lock_held(path):
        return True
    eff_slug, reg = _seat_registration(c, repo, slug, rec)
    if reg is not None and legacy_seat_files(c, eff_slug, reg, require_lock=True) is not None:
        return True
    return False


def seat_alive(
    repo: str | Path,
    rec: Mapping[str, Any] | None,
    term: Mapping[str, Any] | None = None,
    *,
    slug: str | None = None,
    ctx: Context | None = None,
) -> bool:
    """Whether a seated PM registration has a live seat process (or is mocked in tests)."""
    if not (rec or {}).get("seat"):
        return True
    c = Context.from_env() if ctx is None else ctx
    if seat_running(repo, slug=slug, rec=rec, ctx=c):
        return True
    if _is_real_hc(c):
        return False
    return not bool((term or {}).get("seat_dead"))


SEAT_START_WAIT = START_WAIT
SEAT_POLL = 0.2          # seconds between `seat` child/startup polls
SEAT_PATROL_INTERVAL = 30.0  # seconds between health/upgrade/idle-compact checks inside `seat`
SEAT_RELOAD_MAX_AGE = 120.0  # seconds a `seat-reload.json` handoff file stays valid across execv
SEAT_RELOAD_REQUEST_MAX_AGE = 3600.0  # seconds an explicit reload request file stays valid
REEXEC_BACKOFF_BASE_S = 60.0  # initial backoff after an `os.execv` failure
REEXEC_MAX_FAILURES = 2       # cap automatic re-exec retries within one seat process
IDLE_COMPACT_GRACE_MS = 120_000  # max time to wait for a `/compact` turn to settle
RETIRE_WAIT = MAX_AGE       # seconds `end-session` waits for the outgoing PM to finish its turn and background work
SEAT_NEXT_MAX_AGE = RETIRE_WAIT  # aligned with RETIRE_WAIT so next-session.json never expires while end-session waits


# ANSI reset sequences emitted between sessions in `pm.py seat`: turn off bracketed paste, X10/button/any-event/SGR
# mouse tracking, focus reporting and kitty keyboard protocol, and show the cursor.
SEAT_ANSI_RESET = b"\033[?2004l\033[?1000l\033[?1002l\033[?1003l\033[?1006l\033[?1004l\033[<u\033[?25h"
# Erase the visible viewport (preserving scrollback) and home the cursor so stale READY_MARKS from the outgoing
# session cannot fool the successor's readiness check.
SEAT_ANSI_CLEAR_SCREEN = b"\033[2J\033[H"


def is_seat_terminal(info: TerminalInfo | Mapping[str, Any] | None) -> bool:
    if isinstance(info, TerminalInfo):
        return info.labels.get("pm.seat") == "1" or is_seat_argv(info.argv)
    if not isinstance(info, Mapping):
        return False
    return (info.get("labels") or {}).get("pm.seat") == "1" or is_seat_argv(info.get("argv") or [])


def in_seat(
    repo: str | Path,
    rec: Mapping[str, Any] | None,
    info: TerminalInfo | Mapping[str, Any] | None,
    *,
    slug: str | None = None,
    ctx: Context | None = None,
) -> bool:
    """Whether the project's PM currently runs inside `pm.py seat` (so `rotate` swaps only the session)."""
    if not ((rec or {}).get("seat") or is_seat_terminal(info)):
        return False
    state = info.state if isinstance(info, TerminalInfo) else (info or {}).get("state")
    if state != "live":
        return False
    c = Context.from_env() if ctx is None else ctx
    if seat_running(repo, slug=slug, rec=rec, ctx=c):
        return True
    return not _is_real_hc(c)


def read_seat_state(
    repo: str | Path = "",
    *,
    slug: str | None = None,
    rec: Mapping[str, Any] | None = None,
    ctx: Context | None = None,
) -> dict[str, Any]:
    c = Context.from_env() if ctx is None else ctx
    path = seat_project_files(repo, slug=slug, rec=rec, ctx=c).seat_state
    try:
        data = json.loads(path.read_text()) if path.exists() else {}
    except (OSError, ValueError):
        data = {}
    if isinstance(data, dict) and data:
        return data
    eff_slug, reg = _seat_registration(c, repo, slug, rec)
    if reg is not None:
        legacy = legacy_seat_files(c, eff_slug, reg, require_lock=False)
        if legacy is not None:
            try:
                legacy_data = json.loads(legacy.seat_state.read_text()) if legacy.seat_state.exists() else {}
            except (OSError, ValueError):
                legacy_data = {}
            if isinstance(legacy_data, dict) and legacy_data:
                return legacy_data
    return {}


def write_seat_state(
    repo: str | Path,
    data: Mapping[str, Any],
    *,
    slug: str | None = None,
    rec: Mapping[str, Any] | None = None,
    ctx: Context | None = None,
) -> None:
    c = Context.from_env() if ctx is None else ctx
    path = seat_project_files(repo, slug=slug, rec=rec, ctx=c).ensure() / "seat.json"
    with contextlib.suppress(OSError):
        write_atomic(path, (json.dumps(data, ensure_ascii=False) + "\n").encode("utf-8"),
                     replace_fn=replace_task_file)


def outgoing_agent_args(
    repo: str | Path,
    term: Mapping[str, Any],
    kind: str,
    *,
    slug: str | None = None,
    rec: Mapping[str, Any] | None = None,
    ctx: Context | None = None,
) -> list[str]:
    """Flags of the outgoing PM session (after argv[0]), whether read from seat.json or `hc get`."""
    c = Context.from_env() if ctx is None else ctx
    program = Path(c.agents.start_argv(kind)[0]).name

    def _extract_args(argv: Sequence[Any]) -> list[str] | None:
        if not argv:
            return None
        unwrapped = c.agents.unwrap_launcher_args(kind, argv)
        if unwrapped is not None:
            return unwrapped
        if Path(str(argv[0])).name == program:
            return [str(x) for x in argv[1:]]
        return None

    seat = read_seat_state(repo, slug=slug, rec=rec, ctx=c)
    if seat.get("terminal") == (term.get("address") or "") or seat.get("argv"):
        extracted = _extract_args(seat.get("argv") or [])
        if extracted is not None:
            return extracted
    fg = (term.get("foreground") or {}).get("argv") or []
    _, fg_inner = unwrap_seat_argv(fg)
    extracted = _extract_args(fg_inner)
    if extracted is not None:
        return extracted
    _, raw_inner = unwrap_seat_argv(term.get("argv") or [])
    extracted = _extract_args(raw_inner)
    if extracted is not None:
        return extracted
    for i, arg in enumerate(raw_inner):
        if Path(str(arg)).name == program:
            return [str(x) for x in raw_inner[i + 1:]]
    return []


def swap_reason_text(a: Any = None, *, reason: str | None = None, model: str | None = None,
                     profile: str | None = None, ctx: Context | None = None) -> str:
    """Human-readable reason for replacing the PM session (recorded in the project conversation)."""
    c = Context.from_env() if ctx is None else ctx
    tr = c.config.tr
    explicit = (reason if reason is not None else (getattr(a, "reason", None) or "")).strip()
    if explicit:
        return explicit
    eff_profile = (profile if profile is not None else (getattr(a, "profile", None) or "")).strip()
    if eff_profile:
        return tr(f"switch profile to {eff_profile}", f"切换档位至 {eff_profile}")
    eff_model = (model if model is not None else (getattr(a, "model", None) or "")).strip()
    if eff_model:
        return tr(f"switch model to {eff_model}", f"切换模型至 {eff_model}")
    return tr("manual session swap", "手动换会话")


def record_swap_notice(repo: str | Path, reason: str, by: str = "", *, slug: str | None = None, ctx: Context | None = None) -> None:
    """Append a transparent one-line notice to conversation.jsonl explaining why the PM session swapped."""
    c = Context.from_env() if ctx is None else ctx
    text = c.config.tr(
        f"PM session swapped ({reason}); taken over from the ledger.",
        f"PM 会话已切换（原因：{reason}），已从台账接手。",
    )
    Conversation(c, repo, slug=slug).record("pm", text=text, **({"by": by} if by else {}), notice=True)


def _next_session_ready_impl(repo: str | Path = "", *, slug: str | None = None, ctx: Context) -> bool:
    """Whether a fresh (non-expired) `next-session.json` is waiting for `pm.py seat`."""
    path = seat_project_files(repo, slug=slug, ctx=ctx).next_session
    try:
        if path.is_file() and fresh(path, ctx.clock.time(), read(path)):
            return True
    except OSError:
        pass
    eff_slug, reg = _seat_registration(ctx, repo, slug, None)
    if reg is not None:
        legacy = legacy_seat_files(ctx, eff_slug, reg, require_lock=True)
        if legacy is not None:
            try:
                return legacy.next_session.is_file() and fresh(legacy.next_session, ctx.clock.time(), read(legacy.next_session))
            except OSError:
                return False
    return False


def next_session_ready(repo: str | Path = "", *, slug: str | None = None, ctx: Context | None = None) -> bool:
    """Whether a fresh (non-expired) `next-session.json` is waiting for `pm.py seat`."""
    return _next_session_ready_impl(repo, slug=slug, ctx=Context.from_env() if ctx is None else ctx)


_DEFAULT_NEXT_SESSION_READY = next_session_ready


def pop_next_session(
    repo: str | Path = "",
    *,
    slug: str | None = None,
    ctx: Context | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Atomically consume `next-session.json`. Returns `(fresh_spec, expired_spec)`:
    - `(dict, None)` when fresh and valid;
    - `(None, dict)` when present on disk past `SEAT_NEXT_MAX_AGE` (so `seat` runs fallback instead of dropping to shell);
    - `(None, None)` when no `next-session.json` exists."""
    c = Context.from_env() if ctx is None else ctx
    path = seat_project_files(repo, slug=slug, ctx=c).next_session
    try:
        if not path.exists():
            return None, None
        data = read(path)
        valid_age = fresh(path, c.clock.time(), data)
        path.unlink(missing_ok=True)
    except OSError:
        return None, None
    if not valid_age:
        return None, data
    if not isinstance(data.get("argv"), list) or not data["argv"]:
        return None, data
    return data, None


def session_started_work(term: str, base_turn: int, start_ms: int, *, ctx: Context | None = None) -> bool:
    """Whether the newly spawned PM session in `term` has started or completed its first turn."""
    c = Context.from_env() if ctx is None else ctx
    info = c.hc.get_raw(term) or {}
    if info and info.get("state") != "live":
        return False
    if (info.get("turn") or 0) > base_turn:
        return True
    status = info.get("status") or {}
    if status.get("state") == "working":
        status_ms = info.get("status_ms") or 0
        return status_ms == 0 or status_ms >= start_ms - 500
    return False


def _drain_seat_child(proc_pid: int | None, tty_fd: int | None, *, force_stop: bool = False) -> None:
    """Ensure every descendant, split foreground PGID, and PTY holder of an exiting seat child
    has completely exited before the seat reclaims/resets the TTY or launches a successor.
    When `proc_pid` is None, drains any residual non-ancestor foreground PGID / PTY holders on `tty_fd`
    (for example right after an older seat `os.execv`s into a newer seat without reaping a split-PGID child)."""
    if osutil.WINDOWS:
        if force_stop and proc_pid and proc_pid > 1 and proc_pid != os.getpid():
            osutil.stop_pid_group(proc_pid)
        return
    valid_pid: int | None = None
    if proc_pid is not None:
        pid_int = int(proc_pid)
        if pid_int <= 1 or pid_int == os.getpid() or pid_int == os.getppid():
            return
        valid_pid = pid_int
    elif tty_fd is None:
        return
    self_pgid = -1
    with contextlib.suppress(OSError):
        self_pgid = os.getpgrp()
    protected_pids: set[int] | None = None
    protected_pgids: set[int] | None = None
    extra_pgids: list[int] = []
    seat_tty = ""
    if tty_fd is not None:
        with contextlib.suppress(OSError):
            fg_pgid = os.tcgetpgrp(tty_fd)
            if fg_pgid > 1 and fg_pgid != self_pgid and fg_pgid != valid_pid:
                protected_pids, protected_pgids = osutil._protected_lineage()
                if fg_pgid not in protected_pgids:
                    extra_pgids.append(fg_pgid)
        with contextlib.suppress(OSError):
            if os.getsid(0) == os.getpid():
                seat_tty = os.ttyname(tty_fd) or ""
    if valid_pid is None and not extra_pgids and not seat_tty:
        return
    if not force_stop:
        any_alive = False
        check_pgids = [pg for pg in (valid_pid, *extra_pgids) if pg is not None and pg > 1 and pg != self_pgid]
        for pg in check_pgids:
            try:
                os.killpg(pg, 0)
                any_alive = True
                break
            except ProcessLookupError:
                pass
            except OSError:
                any_alive = True
                break
        if not any_alive and seat_tty:
            if protected_pids is None or protected_pgids is None:
                protected_pids, protected_pgids = osutil._protected_lineage()
            for member in osutil.tty_member_pids(seat_tty):
                if member in protected_pids:
                    continue
                mpg = -1
                with contextlib.suppress(OSError):
                    mpg = os.getpgid(member)
                if mpg in protected_pgids:
                    continue
                if osutil.pid_alive(member):
                    any_alive = True
                    break
        if not any_alive:
            return
    if extra_pgids or seat_tty:
        osutil.stop_pid_group(valid_pid, extra_pgids=tuple(extra_pgids), tty=seat_tty)
    elif valid_pid is not None:
        osutil.stop_pid_group(valid_pid)


def _reclaim_tty(tty_fd: int | None) -> None:
    if tty_fd is not None and not osutil.WINDOWS:
        with contextlib.suppress(OSError):
            os.tcsetpgrp(tty_fd, os.getpgrp())


def _hand_tty_to_child(tty_fd: int | None, child_pid: int) -> None:
    if tty_fd is not None and not osutil.WINDOWS and child_pid > 0:
        with contextlib.suppress(OSError):
            os.setpgid(child_pid, child_pid)
        with contextlib.suppress(OSError):
            os.tcsetpgrp(tty_fd, child_pid)
        sig_cont = getattr(signal, "SIGCONT", None)
        if sig_cont is not None:
            with contextlib.suppress(OSError):
                os.killpg(child_pid, sig_cont)


def _reset_seat_tty(
    tty_fd: int | None,
    saved_attrs: Any,
    flush_input: bool = False,
    clear_screen: bool = False,
) -> None:
    """Restore cooked terminal modes, turn off residual TUI mouse/paste/focus/kitty modes, optionally clear
    the active viewport (`clear_screen=True`), and when rotating between sessions (`flush_input=True`),
    discard unread PTY input bytes typed during the handoff gap (TCIFLUSH)."""
    if tty_fd is None or osutil.WINDOWS:
        return
    sig_ttou = getattr(signal, "SIGTTOU", None)
    prev_ttou = None
    if sig_ttou is not None:
        with contextlib.suppress(OSError, ValueError):
            prev_ttou = signal.getsignal(sig_ttou)
            signal.signal(sig_ttou, signal.SIG_IGN)
    try:
        if saved_attrs is not None and termios is not None:
            with contextlib.suppress(termios.error, OSError):
                termios.tcsetattr(tty_fd, termios.TCSANOW, saved_attrs)
        with contextlib.suppress(OSError):
            os.write(tty_fd, SEAT_ANSI_RESET + (SEAT_ANSI_CLEAR_SCREEN if clear_screen else b""))
        if flush_input and termios is not None:
            with contextlib.suppress(termios.error, OSError):
                termios.tcflush(tty_fd, termios.TCIFLUSH)
    finally:
        if sig_ttou is not None and prev_ttou is not None:
            with contextlib.suppress(OSError, ValueError):
                signal.signal(sig_ttou, prev_ttou)


def _seat_child_preexec() -> None:
    os.setpgid(0, 0)
    with contextlib.suppress(OSError):
        os.tcsetpgrp(0, os.getpid())
    for sig_name in ("SIGINT", "SIGTTOU", "SIGTTIN", "SIGHUP", "SIGTERM"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            with contextlib.suppress(OSError, ValueError):
                signal.signal(sig, signal.SIG_DFL)


def _create_win_kill_job() -> int | None:
    """Create a Windows Job Object with JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE so child processes never outlive `seat`."""
    if not osutil.WINDOWS or ctypes is None or _wintypes is None:
        return None
    try:
        class _IO_COUNTERS(ctypes.Structure):
            _fields_ = [(n, ctypes.c_uint64) for n in (
                "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                "ReadTransferCount", "WriteTransferCount", "OtherTransferCount",
            )]

        class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", _wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", _wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", _wintypes.DWORD),
                ("SchedulingClass", _wintypes.DWORD),
            ]

        class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
                ("IoInfo", _IO_COUNTERS),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        kernel32 = ctypes.windll.kernel32
        kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, _wintypes.LPCWSTR]
        kernel32.CreateJobObjectW.restype = _wintypes.HANDLE
        kernel32.SetInformationJobObject.argtypes = [_wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, _wintypes.DWORD]
        kernel32.SetInformationJobObject.restype = _wintypes.BOOL
        kernel32.CloseHandle.argtypes = [_wintypes.HANDLE]
        kernel32.CloseHandle.restype = _wintypes.BOOL

        job = kernel32.CreateJobObjectW(None, None)
        if not job:
            return None
        info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not kernel32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)):
            kernel32.CloseHandle(job)
            return None
        return int(job)
    except Exception:
        return None


def _assign_win_job(job: int | None, proc: subprocess.Popen[Any]) -> None:
    if not job or not osutil.WINDOWS or ctypes is None or _wintypes is None:
        return
    with contextlib.suppress(Exception):
        kernel32 = ctypes.windll.kernel32
        kernel32.AssignProcessToJobObject.argtypes = [_wintypes.HANDLE, _wintypes.HANDLE]
        kernel32.AssignProcessToJobObject.restype = _wintypes.BOOL
        handle = getattr(proc, "_handle", None)
        if handle:
            kernel32.AssignProcessToJobObject(_wintypes.HANDLE(job), _wintypes.HANDLE(int(handle)))


def _close_win_job(job: int | None) -> None:
    if not job or not osutil.WINDOWS or ctypes is None or _wintypes is None:
        return
    with contextlib.suppress(Exception):
        kernel32 = ctypes.windll.kernel32
        kernel32.CloseHandle.argtypes = [_wintypes.HANDLE]
        kernel32.CloseHandle.restype = _wintypes.BOOL
        kernel32.CloseHandle(_wintypes.HANDLE(job))


def _spawn_seat_child(argv: list[str], cwd: str, env: Mapping[str, str],
                      win_job: int | None = None) -> subprocess.Popen[Any]:
    if osutil.WINDOWS:
        # CreateProcess uses the parent PATH when searching for the program.
        if not os.path.dirname(argv[0]):
            program = shutil.which(argv[0], path=env.get("PATH", os.defpath))
            if program:
                argv = [program, *argv[1:]]
        proc = subprocess.Popen(argv, cwd=cwd, env=env, **osutil.own_group(background=False))
        _assign_win_job(win_job, proc)
        return proc
    return subprocess.Popen(argv, cwd=cwd, env=env, preexec_fn=_seat_child_preexec)


def agy_interactive_prompt(argv, env, repo):
    """Probe the selected executable before using the interactive opening-prompt option."""
    if Path(argv[0]).stem.lower() != "agy":
        return False
    binary = shutil.which(argv[0], path=env["PATH"])
    if not binary:
        return False
    try:
        help_text = subprocess.run([binary, "--help"], cwd=repo, env=env, stdin=subprocess.DEVNULL,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=2)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return help_text.returncode == 0 and b"--prompt-interactive" in help_text.stdout.split()


def _seat_prompt_sender(
    proc: subprocess.Popen[Any],
    term: str,
    kind: str,
    prompt: str,
    *,
    repo: str | Path = "",
    slug: str = "",
    ctx: Context | None = None,
) -> threading.Thread:
    """Type `prompt` into `term` once the child agent is ready, aborting immediately if `proc` exits."""
    c = Context.from_env() if ctx is None else ctx
    prompt_key = f"seat_opening:{term}:{new_env_id(int(float(c.clock.time()) * 1000))}"

    def _run() -> None:
        attempted = False
        for attempt in range(20):
            if proc.poll() is not None:
                return
            c.clock.sleep(2)
            if proc.poll() is not None:
                return
            info = c.hc.get_raw(term) or {}
            if info.get("state") not in (None, "live"):
                return
            status = info.get("status")
            ready = status.get("state") in ("idle", "done") if status else attempt >= 1
            marked = False
            if not ready and kind and not (status or {}).get("state"):
                marked = any(m in c.hc.read(term) for m in READY_MARKS.get(kind, ()))
            if ready or marked:
                now_ms = int(float(c.clock.time()) * 1000)
                ep = parse_legacy_endpoint(term, runtime_hint="hc")
                if ep is not None:
                    proj = slug or (project_slug(repo) if repo else "seat")
                    env = Envelope(
                        env_id=new_env_id(now_ms),
                        idempotency_key=prompt_key,
                        schema_version=1,
                        created_ms=now_ms,
                        kind="cmd.send",
                        sender=Principal.supervisor(proj),
                        recipient=LogicalAddress.pm(proj),
                        project=proj,
                        # Its sender retries a send whose turn never started: keep it typed for that (not closed).
                        cause={"kind": "seat_opening_prompt", "retry_unstarted": True},
                        priority=P0_CONTROL,
                        body={"text": prompt},
                    )
                    # The same envelope on every attempt: typed but its turn never started (and the terminal has
                    # not moved on since) is typed again, as before mailboxes; a late start is not retyped.
                    attempted = True
                    out = deliver_under_typist_lock(
                        c, ep, env, repo=repo, if_idle=False, attempts=attempt + 1, retry_unstarted=True
                    )
                    if out is not None and out.status == "typed" and (out.started_turn is True or not status or marked):
                        return

        if attempted:
            text = c.config.tr("Opening message delivery could not be confirmed. Check the PM terminal before retrying.",
                               "无法确认开场消息是否送达，请查看 PM 终端后再决定是否重试。")
        else:
            text = c.config.tr("Opening message was not sent because the PM terminal did not report ready. "
                               "Check its startup screen, then send a project message.",
                               "PM 终端未报告就绪，开场消息尚未发送。请查看启动界面，待就绪后发送项目消息。")
        Conversation(c, repo, slug=slug).record("pm", text=text, notice=True)

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    return t


def _check_next_session_ready(repo: str | Path, ctx: Context, *, slug: str | None = None) -> bool:
    if getattr(ctx, "_legacy", False) and next_session_ready is not _DEFAULT_NEXT_SESSION_READY:
        return bool(next_session_ready(repo))
    return _next_session_ready_impl(repo, slug=slug, ctx=ctx)


def _wait_seat_session(
    repo: str | Path,
    proc: subprocess.Popen[Any],
    kind: str,
    base_turn: int,
    rotated_in: bool,
    stopping: list[bool],
    *,
    slug: str | None = None,
    on_tick: Callable[[], bool] | None = None,
    ctx: Context | None = None,
    baseline_screen: str | None = None,
) -> tuple[bool, str]:
    """Wait for `proc` while verifying startup if `rotated_in`. Returns (started_ok, failure_reason)."""
    c = Context.from_env() if ctx is None else ctx
    if not rotated_in:
        while proc.poll() is None and not stopping[0]:
            if on_tick is not None and on_tick():
                return True, ""
            c.clock.sleep(SEAT_POLL)
        return True, ""
    start_mono = c.clock.monotonic()
    start_ms = int(c.clock.time() * 1000)
    started = False
    hc_term = c.hc_terminal
    tr = c.config.tr
    marks = READY_MARKS.get(kind, ())
    norm_base = "\n".join(line.rstrip() for line in (baseline_screen or "").splitlines()).strip() if baseline_screen is not None else ""
    stale_base = norm_base if (norm_base and marks and any(m in norm_base for m in marks)) else ""
    saw_cleared = not bool(stale_base)
    while True:
        if stopping[0]:
            return True, ""
        if not started and _check_next_session_ready(repo, c, slug=slug):
            started = True
        rc = proc.poll()
        if rc is not None:
            if started:
                return True, ""
            if hc_term and session_started_work(hc_term, base_turn, start_ms, ctx=c):
                return True, ""
            if not hc_term and rc == 0:
                return True, ""
            screen = c.hc.screen_line(hc_term) if hc_term else ""
            why = tr(f"exited with code {rc}" + (f" (screen: {screen})" if screen else ""),
                     f"退出码 {rc}" + (f"（屏幕：{screen}）" if screen else ""))
            return False, why
        if not started:
            if hc_term and session_started_work(hc_term, base_turn, start_ms, ctx=c):
                started = True
            elif (
                hc_term
                and getattr(c, "agents", None) is not None
                and c.agents.has_launcher(kind)
                and marks
            ):
                if not saw_cleared:
                    pre_scr = "\n".join(line.rstrip() for line in (c.hc.read(hc_term) or "").splitlines()).strip()
                    if not any(m in pre_scr for m in marks):
                        saw_cleared = True
                if c.clock.monotonic() - start_mono >= 2.0:
                    cur_info = c.hc.get_raw(hc_term) or {}
                    cur_status = cur_info.get("status") if isinstance(cur_info.get("status"), Mapping) else None
                    if (
                        cur_info.get("state") in (None, "live")
                        and not (cur_status or {}).get("state")
                        and cur_info.get("reported") is not False
                    ):
                        cur_scr = "\n".join(line.rstrip() for line in (c.hc.read(hc_term) or "").splitlines()).strip()
                        if not any(m in cur_scr for m in marks):
                            saw_cleared = True
                        elif (
                            classify_stuck_screen(cur_scr)["kind"] == "unknown"
                            and (saw_cleared or cur_scr != stale_base)
                        ):
                            started = True
            if not started and c.clock.monotonic() - start_mono >= SEAT_START_WAIT:
                if kind != "claude" and (not hc_term or (c.hc.get_raw(hc_term) or {}).get("state") == "live"):
                    started = True
                else:
                    screen = c.hc.screen_line(hc_term) if hc_term else ""
                    osutil.stop_pid_group(proc.pid)
                    why = tr(f"did not start work within {SEAT_START_WAIT}s"
                             + (f" (screen: {screen})" if screen else ""),
                             f"{SEAT_START_WAIT} 秒内没有开始工作" + (f"（屏幕：{screen}）" if screen else ""))
                    return False, why
        elif on_tick is not None and on_tick():
            return True, ""
        c.clock.sleep(SEAT_POLL)


# ── seat health check, upgrade reload handoff & pre-idle /compact patrol ─────────────────────────────────────────


def live_source_sha(ctx: Context | None = None) -> str:
    """Compute the current on-disk `pmlib` content SHA-256 (fresh from disk, never cached across upgrades)."""
    c = Context.from_env() if ctx is None else ctx
    try:
        pkg_dir = c.procs.launcher().parent / "pmlib"
        if pkg_dir.is_dir():
            return _source_sha(pkg_dir)
    except OSError:
        pass
    return str(runtime_identity().get("source_sha") or "")


def _seat_health_message(
    ctx: Context,
    warnings: Sequence[str],
    *,
    slug: str = "",
    expected_env: str = "",
    actual_env: str | None = None,
) -> str:
    if not warnings:
        return ""
    tr = ctx.config.tr
    parts_en: list[str] = []
    parts_zh: list[str] = []
    if "missing_compact_env" in warnings:
        parts_en.append(f"running agy PM is missing {AGY_COMPACT_ENV} (expected {expected_env})")
        parts_zh.append(f"运行中的 agy PM 缺失 {AGY_COMPACT_ENV}（期望 {expected_env}）")
    elif "compact_env_mismatch" in warnings:
        parts_en.append(f"running agy PM has {AGY_COMPACT_ENV}={actual_env} (expected {expected_env})")
        parts_zh.append(f"运行中的 agy PM 环境变量 {AGY_COMPACT_ENV}={actual_env}（期望 {expected_env}）")
    if "stale_seat_code" in warnings:
        parts_en.append("seat process code lags behind on-disk pmlib")
        parts_zh.append("seat 进程代码版本落后于磁盘 pmlib")
    hint_en = f"run `pm.py seat upgrade --project {slug}`" if slug else "smooth seat reload recommended"
    hint_zh = f"请运行 `pm.py seat upgrade --project {slug}` 无损升级" if slug else "建议平滑重载 seat"
    return tr("; ".join(parts_en) + "; " + hint_en, "；".join(parts_zh) + "；" + hint_zh)


def inspect_seat_health(
    ctx: Context,
    repo: str | Path,
    rec: Mapping[str, Any],
    *,
    slug: str = "",
    seat: Mapping[str, Any] | None = None,
    term_info: Mapping[str, Any] | None = None,
    disk_sha: str | None = None,
) -> dict[str, Any] | None:
    """Inspect a live local hc PM seat for stale pmlib code or missing/mismatched `AGY_CLI_AUTO_COMPACT_OVERRIDE`.

    Returns a structured `seat_health` dict when a local seat or live `agy` process is inspectable, else None."""
    if not isinstance(rec, Mapping) or rec.get("archived") or rec.get("machine"):
        return None
    pane_val = str(rec.get("pane") or "")
    if rec.get("runtime") != "hc" and not pane_val.startswith("hc:"):
        return None
    seat_data = dict(seat) if isinstance(seat, Mapping) else read_seat_state(repo, slug=slug or None, rec=rec, ctx=ctx)
    has_seat = bool(seat_data) and not bool(seat_data.get("foreground_host"))
    kind = str(seat_data.get("kind") or rec.get("agent") or "").strip().lower()
    argv = list(seat_data.get("argv") or [])
    is_agy = is_agy_kind(kind, argv)
    raw_seat_pid = seat_data.get("pid")
    seat_pid = int(raw_seat_pid) if isinstance(raw_seat_pid, int) and not isinstance(raw_seat_pid, bool) and raw_seat_pid > 1 else None
    raw_agent_pid = seat_data.get("agent_pid")
    agent_pid = int(raw_agent_pid) if isinstance(raw_agent_pid, int) and not isinstance(raw_agent_pid, bool) and raw_agent_pid > 1 else None
    dormant = bool(seat_data.get("dormant"))
    if agent_pid is None and not dormant and isinstance(term_info, Mapping):
        fg = term_info.get("foreground") if isinstance(term_info.get("foreground"), Mapping) else {}
        cand = fg.get("pid") or term_info.get("pid")
        if isinstance(cand, int) and not isinstance(cand, bool) and cand > 1:
            agent_pid = int(cand)
    if not has_seat and not (is_agy and agent_pid):
        return None

    warnings: list[str] = []
    seat_sha = str(seat_data.get("source_sha") or "").strip() if has_seat else ""
    cur_disk_sha = ""
    if has_seat and seat_pid:
        if callable(disk_sha):
            cur_disk_sha = str(disk_sha() or "")
        elif disk_sha is not None:
            cur_disk_sha = str(disk_sha)
        else:
            cur_disk_sha = live_source_sha(ctx)
        if not seat_sha or (cur_disk_sha and seat_sha != cur_disk_sha):
            warnings.append("stale_seat_code")

    expected_env = ""
    env_status = "unknown"
    actual_val: str | None = None
    if is_agy and not dormant:
        expected_limit = pm_compact_tokens("agy", ctx=ctx)
        expected_env = str(expected_limit) if expected_limit > 0 else ""
        if expected_env and agent_pid:
            probe = getattr(ctx.procs, "process_env_var", None)
            if callable(probe):
                env_status, actual_val = probe(agent_pid, AGY_COMPACT_ENV)
            if env_status == "unknown" and has_seat and seat_sha and isinstance(seat_data.get("compact_env"), Mapping):
                recorded = seat_data["compact_env"]
                if AGY_COMPACT_ENV in recorded:
                    env_status, actual_val = "present", str(recorded[AGY_COMPACT_ENV])
                else:
                    env_status, actual_val = "missing", None
            if env_status == "missing":
                warnings.append("missing_compact_env")
            elif env_status == "present" and actual_val != expected_env:
                warnings.append("compact_env_mismatch")

    eff_slug = str(slug or registration_slug(rec) or "").strip()
    out: dict[str, Any] = {
        "ok": not warnings,
        "warnings": warnings,
        "reload_recommended": bool(warnings),
        "message": _seat_health_message(ctx, warnings, slug=eff_slug, expected_env=expected_env, actual_env=actual_val),
    }
    if seat_pid is not None:
        out["seat_pid"] = seat_pid
    if agent_pid is not None:
        out["agent_pid"] = agent_pid
    if has_seat:
        out["seat_source_sha"] = seat_sha
        if cur_disk_sha:
            out["disk_source_sha"] = cur_disk_sha
    if is_agy:
        out["expected_compact_env"] = expected_env
        if env_status == "present":
            out["actual_compact_env"] = actual_val
        elif env_status == "missing":
            out["actual_compact_env"] = None
    return out


def seat_reload_path(
    repo: str | Path = "",
    *,
    slug: str | None = None,
    ctx: Context | None = None,
) -> Path:
    return seat_project_files(repo, slug=slug, ctx=ctx).root / "seat-reload.json"


def seat_reload_request_path(
    repo: str | Path = "",
    *,
    slug: str | None = None,
    ctx: Context | None = None,
) -> Path:
    return seat_project_files(repo, slug=slug, ctx=ctx).root / "seat-reload.request"


def write_seat_reload(
    repo: str | Path,
    data: Mapping[str, Any],
    *,
    slug: str | None = None,
    ctx: Context | None = None,
) -> Path:
    c = Context.from_env() if ctx is None else ctx
    path = seat_project_files(repo, slug=slug, ctx=c).ensure() / "seat-reload.json"
    payload = {**dict(data), "created_ts": float(data.get("created_ts") or c.clock.time())}
    write_atomic(path, (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8"),
                 replace_fn=replace_task_file)
    return path


def pop_seat_reload(
    repo: str | Path = "",
    *,
    slug: str | None = None,
    terminal: str = "",
    ctx: Context | None = None,
) -> dict[str, Any] | None:
    """Atomically consume a fresh `seat-reload.json` handoff written right before `os.execv`."""
    c = Context.from_env() if ctx is None else ctx
    path = seat_reload_path(repo, slug=slug, ctx=c)
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        path.unlink(missing_ok=True)
    except (OSError, ValueError):
        with contextlib.suppress(OSError):
            path.unlink(missing_ok=True)
        return None
    if not isinstance(raw, dict):
        return None
    created = raw.get("created_ts")
    if isinstance(created, (int, float)) and not isinstance(created, bool):
        if c.clock.time() - float(created) > SEAT_RELOAD_MAX_AGE:
            return None
    rec_term = str(raw.get("terminal") or "")
    if terminal and rec_term and rec_term != terminal:
        return None
    return raw


def request_seat_reload(
    repo: str | Path,
    *,
    slug: str | None = None,
    reason: str = "manual reload",
    reexec: bool = True,
    ctx: Context | None = None,
) -> Path:
    """Drop an explicit smooth-reload request file watched by `pm.py seat`."""
    c = Context.from_env() if ctx is None else ctx
    path = seat_project_files(repo, slug=slug, ctx=c).ensure() / "seat-reload.request"
    payload = {"reason": str(reason or "manual reload"), "reexec": bool(reexec), "created_ts": float(c.clock.time())}
    write_atomic(path, (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8"),
                 replace_fn=replace_task_file)
    return path


def peek_seat_reload_request(
    repo: str | Path = "",
    *,
    slug: str | None = None,
    ctx: Context | None = None,
) -> dict[str, Any] | None:
    c = Context.from_env() if ctx is None else ctx
    path = seat_reload_request_path(repo, slug=slug, ctx=c)
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(raw, dict):
        return None
    created = raw.get("created_ts")
    if isinstance(created, (int, float)) and not isinstance(created, bool):
        if c.clock.time() - float(created) > SEAT_RELOAD_REQUEST_MAX_AGE:
            with contextlib.suppress(OSError):
                path.unlink(missing_ok=True)
            return None
    return raw


def clear_seat_reload_request(
    repo: str | Path = "",
    *,
    slug: str | None = None,
    ctx: Context | None = None,
) -> None:
    c = Context.from_env() if ctx is None else ctx
    with contextlib.suppress(OSError):
        seat_reload_request_path(repo, slug=slug, ctx=c).unlink(missing_ok=True)


def reexec_seat(argv: Sequence[str], *, env: Mapping[str, str] | None = None) -> None:
    """Replace the current `pm.py seat` process in place via `os.execv` (POSIX)."""
    cmd = list(argv)
    if env is not None:
        os.execve(cmd[0], cmd, dict(env))
    os.execv(cmd[0], cmd)


_DEFAULT_REEXEC_SEAT = reexec_seat


def can_reexec_seat(ctx: Context) -> bool:
    """Whether in-place `os.execv` seat reload can actually execute in this process & environment."""
    if reexec_seat is not _DEFAULT_REEXEC_SEAT:
        return True
    if osutil.WINDOWS or threading.current_thread() is not threading.main_thread():
        return False
    try:
        launcher_path = ctx.procs.launcher()
        if not Path(launcher_path).is_file():
            return False
    except OSError:
        return False
    return bool(sys.executable) and os.access(sys.executable, os.X_OK)


class SeatPatrol:
    """Periodic patrol inside `pm.py seat`: detects pmlib upgrades, `agy` compact env drift, smooth reload readiness,
    and sends pre-idle `/compact` to idle `agy` PMs (P2-8) before cache expiry / P4 dormancy."""

    def __init__(
        self,
        ctx: Context,
        repo: str | Path,
        slug: str,
        *,
        interval_s: float | None = None,
    ) -> None:
        self.ctx = ctx
        self.repo = str(repo)
        self.slug = slug
        self._interval_override = interval_s
        self.initial_code_mark = ctx.procs.code_mark()
        self._seen_changed_mark: Any = None
        self._current_stale_mark: Any = None
        self.code_stale: bool = False
        self._next_check_mono: float = 0.0
        self._reload_quiet_looks: int = 0
        self._reload_attempted_pid: int | None = None
        self._reexec_failed_mark: Any = None
        self._reexec_failures: int = 0
        self._reexec_retry_after_mono: float = 0.0
        self._env_reload_attempted_value: str | None = None
        self._idle_since_ms: int | None = None
        self._idle_quiet_looks: int = 0
        self._idle_mark: tuple[Any, ...] | None = None
        self._compacted_mark: tuple[Any, ...] | None = None
        self._awaiting_compact_finish: bool = False
        self._compact_sent_ms: int = 0
        self._compact_sent_conv_size: int = 0
        self._compact_sent_turn: int = 0
        self._compact_sent_status_ms: int = 0

    @property
    def interval_s(self) -> float:
        return SEAT_PATROL_INTERVAL if self._interval_override is None else float(self._interval_override)

    def reset_session(self) -> None:
        self._reload_quiet_looks = 0
        self._idle_since_ms = None
        self._idle_quiet_looks = 0
        self._idle_mark = None
        self._compacted_mark = None
        self._awaiting_compact_finish = False

    def record_reexec_failure(self, mark: Any = None) -> None:
        """Record an `os.execv` failure so the seat backs off and never enters a child-restart loop."""
        self._reexec_failed_mark = self._current_stale_mark if mark is None else mark
        self._reexec_failures += 1
        delay = REEXEC_BACKOFF_BASE_S * (2 ** min(self._reexec_failures - 1, 4))
        self._reexec_retry_after_mono = self.ctx.clock.monotonic() + delay
        self._reload_quiet_looks = 0

    def can_attempt_reexec(self, *, explicit: bool = False) -> bool:
        """Pre-check whether an in-place `os.execv` may be attempted now without looping."""
        if not can_reexec_seat(self.ctx):
            return False
        if explicit:
            return True
        if self._reexec_failures >= REEXEC_MAX_FAILURES:
            return False
        if self._reexec_failed_mark is not None and self._reexec_failed_mark == self._current_stale_mark:
            return False
        if self.ctx.clock.monotonic() < self._reexec_retry_after_mono:
            return False
        return True

    def due(self) -> bool:
        now = self.ctx.clock.monotonic()
        if now < self._next_check_mono:
            return False
        self._next_check_mono = now + self.interval_s
        return True

    def check_code_upgrade(self) -> bool:
        """True once on-disk `pmlib`/`pm.py` files changed and stabilized for two consecutive checks."""
        now_mark = self.ctx.procs.code_mark()
        if self.initial_code_mark and now_mark and now_mark != self.initial_code_mark:
            if now_mark == self._seen_changed_mark:
                self._current_stale_mark = now_mark
                self.code_stale = True
                return True
            self._seen_changed_mark = now_mark
            return self.code_stale
        self._seen_changed_mark = None
        return self.code_stale

    def check_compact_env_issue(self, proc_pid: int, cur_kind: str, cur_argv: Sequence[str]) -> str:
        """Check whether a running `agy` child is missing or mismatched on `AGY_CLI_AUTO_COMPACT_OVERRIDE`."""
        if not is_agy_kind(cur_kind, cur_argv) or proc_pid <= 1:
            return ""
        expected = pm_compact_env(cur_kind, cur_argv, ctx=self.ctx).get(AGY_COMPACT_ENV, "")
        if not expected:
            return ""
        probe = getattr(self.ctx.procs, "process_env_var", None)
        if not callable(probe):
            return ""
        status, actual = probe(proc_pid, AGY_COMPACT_ENV)
        if status == "missing":
            return "missing_compact_env"
        if status == "present" and actual != expected:
            return "compact_env_mismatch"
        return ""

    def _registration(self) -> dict[str, Any]:
        rec = self.ctx.store.registration(self.slug) if self.slug else None
        if isinstance(rec, dict):
            return rec
        found = ProjectRegistry(self.ctx).pm_record(self.repo)
        return dict(found) if isinstance(found, dict) else {}

    def _rotation_active(self, rotation: Any) -> bool:
        if any(Path(p).exists() for p in (rotation.pending, rotation.marker, rotation.candidate)):
            return True
        return _check_next_session_ready(self.repo, self.ctx, slug=self.slug)

    def _pm_context_tokens(self, rec: Mapping[str, Any]) -> int:
        try:
            reader = sessions_reader(
                cache=False,
                home=self.ctx.home,
                claude_projects=self.ctx.agents.claude_projects,
                agy_dir=self.ctx.agents.agy_dir,
                codex_sessions=self.ctx.agents.codex_sessions,
                pi_sessions=self.ctx.agents.pi_sessions,
            )
            if reader is None:
                return 0
            sess = rec.get("agent_session")
            if isinstance(sess, Mapping) and sess.get("id") and sess.get("kind"):
                info = dict(sess)
                if self.repo:
                    info.setdefault("hints", [self.repo])
                return int(reader.context_tokens(info) or 0)
            return int(reader.context_tokens(pm_session_info_for(self.ctx, rec)) or 0)
        except Exception:  # noqa: BLE001 - unreadable transcript must never break patrol
            return 0

    def _conv_size(self) -> int:
        try:
            conv = self.ctx.home.project(self.slug).conversation
            return int(conv.stat().st_size) if conv.is_file() else 0
        except OSError:
            return 0

    def _terminal_idle_snapshot(self, term: str, *, allow_done: bool = True) -> tuple[bool, dict[str, Any], int, bool]:
        """Return `(is_idle, hc_info, turn_seq, mailbox_busy)` for `term`."""
        info = self.ctx.hc.get_raw(term) or {}
        if not isinstance(info, Mapping) or info.get("state") != "live":
            return False, {}, 0, False
        status = info.get("status") if isinstance(info.get("status"), Mapping) else {}
        allowed = ("idle", "done") if allow_done else ("idle",)
        if status.get("state") not in allowed:
            return False, dict(info), 0, False
        if not allow_done and info.get("reported") is False:
            return False, dict(info), 0, False
        tracker = TurnTracker(self.ctx, self.repo, slug=self.slug)
        tr_state, tr_seq = tracker.turn_state(term)
        mailbox_busy = bool(
            tracker.files.pm_mailbox.is_dir()
            and tracker.pm_mailbox.active_items(("accepted", "queued", "typed"))
        )
        if tr_state == "working" or mailbox_busy:
            return False, dict(info), int(tr_seq), mailbox_busy
        return True, dict(info), int(tr_seq), False

    def check_idle_compact(
        self,
        proc_pid: int,
        cur_kind: str,
        cur_argv: Sequence[str],
        *,
        term: str,
        managed: bool,
        rotation: Any,
        dorm: Any,
    ) -> bool:
        """Send proactive `/compact` to an `agy` PM after ~50m continuous idle (P2-8). Returns True when sent."""
        cfg = pm_idle_compact_config(cur_kind, cur_argv, ctx=self.ctx)
        if not cfg["enabled"] or not term or managed or dorm.dormant() or self._rotation_active(rotation):
            self._idle_since_ms = None
            self._idle_quiet_looks = 0
            return False
        rec = self._registration()
        if rec.get("archived") or rec.get("machine"):
            self._idle_since_ms = None
            self._idle_quiet_looks = 0
            return False

        now_ms = int(float(self.ctx.clock.time()) * 1000)
        is_idle, info, tr_seq, _ = self._terminal_idle_snapshot(term, allow_done=False)
        if not is_idle:
            if not self._awaiting_compact_finish:
                self._compacted_mark = None
            self._idle_since_ms = None
            self._idle_quiet_looks = 0
            return False

        conv_size = self._conv_size()
        hc_turn = int(info.get("turn") or 0)
        status_ms = int(info.get("status_ms") or 0)
        mark = (conv_size, tr_seq, hc_turn, proc_pid)

        if self._awaiting_compact_finish:
            if conv_size > self._compact_sent_conv_size:
                self._awaiting_compact_finish = False
                self._compacted_mark = None
            elif (
                hc_turn > self._compact_sent_turn
                or status_ms > self._compact_sent_status_ms
                or now_ms >= self._compact_sent_ms + IDLE_COMPACT_GRACE_MS
            ):
                self._awaiting_compact_finish = False
                self._compacted_mark = mark
                self._idle_since_ms = None
                self._idle_quiet_looks = 0
                return False
            else:
                return False

        if self._compacted_mark is not None:
            if mark == self._compacted_mark:
                return False
            self._compacted_mark = None

        if self._idle_since_ms is None or mark != self._idle_mark:
            self._idle_since_ms = now_ms
            self._idle_quiet_looks = 0
            self._idle_mark = mark
        if status_ms > self._idle_since_ms:
            self._idle_since_ms = min(now_ms, status_ms)
        self._idle_quiet_looks += 1

        target_s = dormancy_mod.effective_idle_compact_s(cfg["idle_s"], dorm, explicit=cfg["explicit"])
        elapsed_s = (now_ms - self._idle_since_ms) / 1000.0
        if elapsed_s < target_s or self._idle_quiet_looks < dormancy_mod.QUIET_LOOKS:
            return False

        try:
            if self.ctx.procs.background_jobs({"pid": proc_pid}):
                self._idle_quiet_looks = 0
                return False
        except Exception:  # noqa: BLE001 - unreadable process table: skip compacting
            return False

        ctx_tokens = self._pm_context_tokens(rec)
        if ctx_tokens > 0 and cfg["min_tokens"] > 0 and ctx_tokens < cfg["min_tokens"]:
            self._compacted_mark = mark
            self._idle_since_ms = None
            self._idle_quiet_looks = 0
            return False

        ep = record_endpoint(rec) or parse_legacy_endpoint(term, runtime_hint="hc")
        if ep is None:
            return False
        tracker = TurnTracker(self.ctx, self.repo, slug=self.slug)
        tracker.ensure_mailbox_migrated()
        mailbox = tracker.pm_mailbox
        owner_pid = os.getpid()
        owner = f"{owner_pid}:idle_compact:{os.urandom(4).hex()}"
        # Acquire the exclusive typist lease BEFORE touching the mailbox so another typist / EndpointDriver
        # can NEVER observe or drain a queued `/compact` into a working terminal.
        if not mailbox.acquire_typist_lease(ep.uid, owner_pid, ttl_ms=30_000, now_ms=now_ms, owner=owner):
            self._idle_since_ms = None
            self._idle_quiet_looks = 0
            return False
        try:
            if dorm.dormant() or self._rotation_active(rotation):
                self._idle_since_ms = None
                self._idle_quiet_looks = 0
                return False
            if mailbox.active_items(("accepted", "queued", "typed")):
                self._idle_since_ms = None
                self._idle_quiet_looks = 0
                return False
            live_info = self.ctx.hc.get_raw(term, errors=True)
            if not isinstance(live_info, Mapping) or live_info.get("error") or live_info.get("state") != "live":
                self._idle_since_ms = None
                self._idle_quiet_looks = 0
                return False
            _, cur_a_state, _, cur_sms, cur_turn, _ = _status_parts(live_info)
            if cur_a_state != "idle" or live_info.get("reported") is False or tracker.turn_state(term)[0] == "working":
                self._idle_since_ms = None
                self._idle_quiet_looks = 0
                return False
            if not ProjectRegistry(self.ctx).owns_pm_label(rec, live_info.get("labels")):
                self._idle_since_ms = None
                self._idle_quiet_looks = 0
                return False

            send_ms = int(float(self.ctx.clock.time()) * 1000)
            env_id = new_env_id(send_ms)
            env = Envelope(
                env_id=env_id,
                idempotency_key=f"idle_compact:{self.slug}:{proc_pid}:{cur_turn}:{send_ms}",
                schema_version=1,
                created_ms=send_ms,
                kind="cmd.send",
                sender=Principal.supervisor(self.slug),
                recipient=LogicalAddress.pm(self.slug),
                project=self.slug,
                cause={"kind": "idle_compact"},
                priority=P4_BATCH,
                body={"text": "/compact"},
                require_reply=False,
            )
            item, _ = mailbox.enqueue(
                env,
                initial_state="accepted",
                now_ms=send_ms,
                target_endpoint_uid=ep.uid,
                endpoint_epoch=int(ep.epoch or 1),
            )
            item = mailbox.record_intent(
                item.envelope.env_id,
                pre_turn=cur_turn,
                pre_status_ms=cur_sms,
                pre_working=False,
                attempt=1,
                endpoint_uid=ep.uid,
                endpoint_epoch=ep.epoch,
                now_ms=send_ms,
            )
            transport = transport_for(self.ctx, ep)
            # Strictly require atomic `hc send --if idle`: `hc send --if` only accepts `idle|working`, so we
            # never send an unguarded `/compact` in `"done"` state that could race into an active user turn.
            kw: dict[str, Any] = {"if_idle": True, "timeout_s": 15.0}
            if isinstance(transport, (LocalHcTransport, RemoteHcTransport)):
                kw["pre_info"] = live_info
            outcome = transport.deliver(ep, item, **kw)
            done_ms = int(float(self.ctx.clock.time()) * 1000)
            if outcome.status == "typed":
                typed_now = mailbox.transition(
                    env_id,
                    "typed",
                    now_ms=done_ms,
                    attempts=1,
                    endpoint_epoch=int(ep.epoch or 1),
                    target_endpoint_uid=ep.uid,
                    hold_reason="",
                    clear_intent=True,
                    meta=typed_meta(item, outcome),
                )
                close_if_no_reply(mailbox, typed_now, outcome, done_ms)
                tracker.append_observation(
                    {
                        "src": "deliverer",
                        "kind": "deliver_typed",
                        "t": done_ms,
                        "env_id": env_id,
                        "terminal": ep.terminal,
                        "agent_kind": ep.agent_kind,
                        "cause": "idle_compact",
                        "msg_ids": [],
                        "hc_turn": int(outcome.observed_turn or 0),
                        "started": bool(outcome.started_turn is not False),
                        "endpoint": ep.to_dict(),
                    },
                    reduce_now=True,
                )
                tracker.sync_mailbox_projection(done_ms)
                self._awaiting_compact_finish = True
                self._compact_sent_ms = done_ms
                self._compact_sent_conv_size = conv_size
                self._compact_sent_turn = cur_turn
                self._compact_sent_status_ms = cur_sms
                self._idle_since_ms = None
                self._idle_quiet_looks = 0
                with contextlib.suppress(Exception):
                    dorm.record_idle_compact(
                        agent_pid=proc_pid,
                        idle_s=int(elapsed_s),
                        context_tokens=ctx_tokens if ctx_tokens > 0 else None,
                    )
                return True

            # Non-typed outcome: expire immediately BEFORE releasing the typist lease.
            mailbox.transition(
                env_id,
                "expired",
                now_ms=done_ms,
                hold_reason=outcome.detail or outcome.status or "idle_compact_skipped",
                clear_intent=True,
            )
            tracker.sync_mailbox_projection(done_ms)
            self._idle_since_ms = None
            self._idle_quiet_looks = 0
            return False
        finally:
            mailbox.release_typist_lease(ep.uid, owner_pid, owner=owner)

    def check_smooth_reload(
        self,
        proc_pid: int,
        cur_kind: str,
        cur_argv: Sequence[str],
        *,
        term: str,
        managed: bool,
        rotation: Any,
        dorm: Any,
    ) -> dict[str, Any] | None:
        """Check whether this seat should smoothly reload now without losing the session.

        Returns `{"reason": str, "reexec": bool, "session": dict}` once quiet & safe to stop and resume, else None."""
        self.check_code_upgrade()
        req = peek_seat_reload_request(self.repo, slug=self.slug, ctx=self.ctx)
        env_issue = self.check_compact_env_issue(proc_pid, cur_kind, cur_argv)
        expected_env = pm_compact_env(cur_kind, cur_argv, ctx=self.ctx).get(AGY_COMPACT_ENV, "") if env_issue else ""
        reason = ""
        reexec = False
        if req is not None:
            reason = str(req.get("reason") or "requested_reload")
            reexec = bool(req.get("reexec", True)) or self.code_stale
            if reexec and not self.can_attempt_reexec(explicit=True):
                clear_seat_reload_request(self.repo, slug=self.slug, ctx=self.ctx)
                if env_issue:
                    reason, reexec = env_issue, False
                else:
                    self._reload_quiet_looks = 0
                    return None
        elif self.code_stale and self.can_attempt_reexec(explicit=False):
            reason = "code_upgrade"
            reexec = True
        elif env_issue:
            if self._env_reload_attempted_value == expected_env:
                self._reload_quiet_looks = 0
                return None
            reason = env_issue
            reexec = False
        if not reason:
            self._reload_quiet_looks = 0
            return None
        if req is None and not pm_auto_reload_seat(ctx=self.ctx):
            self._reload_quiet_looks = 0
            return None
        if req is None and self._reload_attempted_pid == proc_pid:
            return None
        if managed or dorm.dormant() or self._rotation_active(rotation):
            self._reload_quiet_looks = 0
            return None
        rec = self._registration()
        if rec.get("archived") or rec.get("machine"):
            self._reload_quiet_looks = 0
            return None
        sess = dormancy_mod.resumable_session(self.ctx, rec, cur_kind)
        if sess is None:
            self._reload_quiet_looks = 0
            return None
        if term:
            is_idle, _, _, _ = self._terminal_idle_snapshot(term)
            if not is_idle:
                self._reload_quiet_looks = 0
                return None
        try:
            if self.ctx.procs.background_jobs({"pid": proc_pid}):
                self._reload_quiet_looks = 0
                return None
        except Exception:  # noqa: BLE001 - process table unavailable: defer reload
            self._reload_quiet_looks = 0
            return None
        if dormancy_mod.services_sharing_group(self.ctx, self.repo, proc_pid):
            self._reload_quiet_looks = 0
            return None

        self._reload_quiet_looks += 1
        if self._reload_quiet_looks < dormancy_mod.QUIET_LOOKS:
            return None
        return {
            "reason": reason,
            "reexec": reexec,
            "session": sess,
            "rec": rec,
            "expected_env": expected_env,
        }

    def execute_smooth_stop(
        self,
        proc_pid: int,
        plan: Mapping[str, Any],
        *,
        term: str,
        rotation: Any,
        stop: Callable[[int], Any] | None = None,
    ) -> bool:
        """Stop the idle agent under the PM endpoint's typist lease after a final re-check. Returns True if stopped."""
        stop_fn = osutil.stop_pid_group if stop is None else stop
        rec = plan.get("rec") if isinstance(plan.get("rec"), Mapping) else self._registration()
        if term:
            ep = record_endpoint(rec) or parse_legacy_endpoint(term, runtime_hint="hc")
            tracker = TurnTracker(self.ctx, self.repo, slug=self.slug)
            mailbox = tracker.pm_mailbox
            now_ms = int(float(self.ctx.clock.time()) * 1000)
            owner_pid = os.getpid()
            owner = f"{owner_pid}:seat_reload:{os.urandom(4).hex()}"
            if ep is not None:
                if not mailbox.acquire_typist_lease(ep.uid, owner_pid, ttl_ms=30_000, now_ms=now_ms, owner=owner):
                    self._reload_quiet_looks = 0
                    return False
            try:
                if self._rotation_active(rotation):
                    self._reload_quiet_looks = 0
                    return False
                is_idle, _, _, _ = self._terminal_idle_snapshot(term)
                if not is_idle:
                    self._reload_quiet_looks = 0
                    return False
                self._reload_attempted_pid = proc_pid
                if not plan.get("reexec") and plan.get("expected_env"):
                    self._env_reload_attempted_value = str(plan["expected_env"])
                self._reload_quiet_looks = 0
                clear_seat_reload_request(self.repo, slug=self.slug, ctx=self.ctx)
                stop_fn(proc_pid)
                return True
            finally:
                if ep is not None:
                    mailbox.release_typist_lease(ep.uid, owner_pid, owner=owner)
        if self._rotation_active(rotation):
            self._reload_quiet_looks = 0
            return False
        self._reload_attempted_pid = proc_pid
        if not plan.get("reexec") and plan.get("expected_env"):
            self._env_reload_attempted_value = str(plan["expected_env"])
        self._reload_quiet_looks = 0
        clear_seat_reload_request(self.repo, slug=self.slug, ctx=self.ctx)
        stop_fn(proc_pid)
        return True
