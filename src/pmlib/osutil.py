"""System tools that know nothing of the ledger: the platform, command lines, process groups, small text helpers.
Standard library only (layer 0)."""
from __future__ import annotations

from collections.abc import Mapping
import contextlib
try:
    import ctypes
except ImportError:
    ctypes = None
from functools import lru_cache
import ntpath
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path, PurePath, PureWindowsPath

try:
    import termios
except ImportError:  # Windows
    termios = None  # type: ignore[assignment]

# The UTF-8 re-run on Windows and `pm.py --home <dir>` happen in the launcher (scripts/pm.py), before this is imported.
WINDOWS = os.name == "nt"
VERSION = "0.1.0"


def engine_search_path(env):
    """Include standard CLI and interpreter installs omitted by a non-login process."""
    path = ntpath if WINDOWS else os.path
    if WINDOWS:
        env = {key.upper(): value for key, value in env.items()}
    paths = env.get("PATH", path.defpath).split(path.pathsep)
    user_dir = env.get("HOME") or env.get("USERPROFILE")
    if user_dir:
        paths.append(path.join(user_dir, ".local", "bin"))
    if WINDOWS:
        if env.get("APPDATA"):
            paths.append(path.join(env["APPDATA"], "npm"))
        if env.get("PROGRAMFILES"):
            paths.append(path.join(env["PROGRAMFILES"], "nodejs"))
    else:
        if sys.platform == "darwin":
            paths.append("/opt/homebrew/bin")
        paths.append("/usr/local/bin")
    return path.pathsep.join(dict.fromkeys(p for p in paths if path.isabs(p)))


def resolve_hc_bin(configured=None, env=None) -> str:
    """Honor explicit configuration and PATH first, then the per-user POSIX install for non-login callers."""
    if configured or WINDOWS:
        return str(configured or "hc")
    environ = os.environ if env is None else env
    if shutil.which("hc", path=environ.get("PATH", os.defpath)):
        return "hc"
    home = environ.get("HOME") or Path.home()
    candidate = Path(home) / ".local" / "bin" / "hc"
    return str(candidate) if candidate.is_file() and os.access(candidate, os.X_OK) else "hc"


def python_command(windows=None):
    """How a command line names a Python 3 that runs this script: python3 on macOS and Linux; on Windows the
    py launcher, else this interpreter's path (python3 there may be the Microsoft Store stub). setup.py has a copy."""
    is_win = WINDOWS if windows is None else windows
    if not is_win:
        return "python3"
    if shutil.which("py"):
        return "py -3"
    exe = PureWindowsPath(sys.executable).as_posix()
    return f'"{exe}"' if " " in exe else exe


def shell_quote(arg, powershell=False):
    """One argument of a command line that a person or an agent runs on this machine. macOS and Linux: shlex. Windows
    has no quoting that cmd, PowerShell and Git Bash all read the same; double quotes as subprocess.list2cmdline
    writes them come closest, and a path is written with forward slashes (as setup.py writes the hooks), so it
    reads the same in all three. powershell: a line for PowerShell, whose double quotes take ` escapes."""
    if isinstance(arg, PurePath):
        arg = PureWindowsPath(arg).as_posix() if WINDOWS else str(arg)
    if not WINDOWS:
        return shlex.quote(arg)
    if powershell:
        if arg and not re.search(r"[\s\"'`$&|;,<>(){}@#]", arg):
            return arg
        return '"' + re.sub(r'([`"$])', r"`\1", arg) + '"'
    if arg and not re.search(r'[\s"&|<>^()]', arg):
        return arg
    # list2cmdline's rules, with cmd's metacharacters quoted too: backslashes before a quote and at the end double.
    arg = re.sub(r'(\\*)"', lambda m: m.group(1) * 2 + '\\"', arg)
    return '"' + re.sub(r"(\\+)$", r"\1\1", arg) + '"'


def shell_join(args, powershell=False):
    """A whole command line from its arguments, quoted by shell_quote. PowerShell runs a program whose name is in
    quotes only after `&`."""
    line = " ".join(shell_quote(arg, powershell) for arg in args)
    return f"& {line}" if WINDOWS and powershell and line.startswith('"') else line


def file_text(path):
    """A file's text as one argument, in a "send it by hand" line. It reads the same in Git Bash and PowerShell
    (PowerShell joins the lines with spaces); cmd has no way to say it."""
    return f'"$(cat {shell_quote(path)})"'



def own_group(background=False):
    """Popen arguments that start a child in a process group of its own, so stop_group ends it with what it started
    and it outlives the session that started it. POSIX: a session of its own. Windows has no setsid: a new process
    group, and for a background child also a console of its own without a window, so closing the starting
    console does not end it."""
    if not WINDOWS:
        return {"start_new_session": True}
    flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x200)
    if background:
        flags |= getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    return {"creationflags": flags}



def process_name(pid):
    """The command name of a process (POSIX), or ""."""
    try:
        return Path(f"/proc/{pid}/comm").read_text().strip()
    except OSError:
        pass
    try:
        out = subprocess.run(["ps", "-o", "comm=", "-p", str(pid)], capture_output=True, text=True, timeout=10)
        return Path(out.stdout.strip()).name if out.returncode == 0 else ""
    except (OSError, subprocess.TimeoutExpired):
        return ""



def unfailing(step, *args, **kwargs):
    """Run a step of a hook that must never fail the session it runs in: a broken task file or an hc that does
    not answer costs that step, not the turn."""
    try:
        step(*args, **kwargs)
    except Exception:  # noqa: BLE001
        pass



def stop_group(proc):
    """Kill a check and everything it started (it runs in a process group of its own, see own_group)."""
    if proc and proc.poll() is None:
        if WINDOWS:  # no killpg or SIGKILL there: taskkill ends the shell's whole process tree
            try:
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True, timeout=30)
            except (OSError, subprocess.TimeoutExpired):
                pass
            if proc.poll() is None:
                with contextlib.suppress(OSError):
                    proc.kill()
        else:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
        proc.wait()



def clip(text, width):
    return text if not width or len(text) <= width else text[:width] + " …"


def slugify(text):
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug[:40].strip("-")



def _is_zombie(pid):
    """Whether a POSIX process is a zombie (exited, awaiting waitpid) so pid_alive/stop_pid_group do not spin."""
    try:
        stat_text = Path(f"/proc/{pid}/stat").read_text()
        rparen = stat_text.rfind(")")
        if rparen >= 0:
            fields = stat_text[rparen + 1:].split()
            return bool(fields) and fields[0] == "Z"
    except OSError:
        pass
    try:
        out = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True, timeout=5)
        if out.returncode == 0:
            st = out.stdout.strip()
            return not st or st.startswith("Z")
    except (OSError, subprocess.TimeoutExpired):
        pass
    return False


_WIN_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_WIN_STILL_ACTIVE = 259
_WIN_ERROR_ACCESS_DENIED = 5
_WIN_ERROR_INVALID_PARAMETER = 87


def _windows_pid_state(pid: int) -> str:
    """Windows PID liveness probe returning `'alive'`, `'dead'`, or `'unknown'` (fail-closed on errors/timeouts)."""
    if ctypes is not None and hasattr(ctypes, "WinDLL"):
        try:
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            handle = kernel32.OpenProcess(_WIN_PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
            if handle:
                try:
                    code = ctypes.c_uint32(0)
                    if kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                        return "alive" if code.value == _WIN_STILL_ACTIVE else "dead"
                    return "unknown"
                finally:
                    kernel32.CloseHandle(handle)
            err = ctypes.get_last_error()
            if err == _WIN_ERROR_ACCESS_DENIED:
                return "alive"
            if err == _WIN_ERROR_INVALID_PARAMETER:
                return "dead"
            return "unknown"
        except (OSError, AttributeError):
            pass
    try:
        out = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"
    if out.returncode != 0:
        return "unknown"
    text = (out.stdout or "").strip()
    if not text:
        return "unknown"
    pid_str = str(pid)
    has_csv_row = False
    for line in text.splitlines():
        row = line.strip()
        if not row:
            continue
        if row.startswith('"'):
            has_csv_row = True
            cols = [c.strip().strip('"') for c in row.split('","')]
            if len(cols) >= 2 and cols[1] == pid_str:
                return "alive"
    if has_csv_row:
        return "dead"
    if ":" in text or "：" in text:
        return "dead"
    return "unknown"


def pid_state(pid) -> str:
    """Return `'alive'`, `'dead'`, or `'unknown'` for `pid` on this host.

    Fail-closed: returns `'dead'` only when the OS positively confirms the process no longer exists (or is a POSIX
    zombie). Errors, timeouts, and ambiguous output return `'unknown'` so lease reclamation falls back to TTL.
    """
    try:
        pid_int = int(pid)
    except (TypeError, ValueError):
        return "unknown"
    if pid_int <= 0:
        return "unknown"
    if WINDOWS:
        return _windows_pid_state(pid_int)
    try:
        os.kill(pid_int, 0)
        return "dead" if _is_zombie(pid_int) else "alive"
    except ProcessLookupError:
        return "dead"
    except PermissionError:
        return "alive"
    except OSError:
        return "unknown"


def pid_alive(pid):
    if not pid or pid <= 0:
        return False
    if WINDOWS:
        try:
            out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"],
                                 capture_output=True, text=True, errors="replace", timeout=10)
            return str(pid) in (out.stdout or "")
        except (OSError, subprocess.TimeoutExpired):
            return False
    try:
        os.kill(pid, 0)
        return not _is_zombie(pid)
    except ProcessLookupError:
        return False
    except OSError:
        return True


_HAS_PROC = (not WINDOWS) and Path("/proc").is_dir()
_DARWIN_PROC_TTY_ONLY = 3
_DARWIN_PROC_PIDTBSDINFO = 3


if ctypes is not None:
    class _DarwinProcBsdInfo(ctypes.Structure):
        """macOS `<sys/proc_info.h>` `struct proc_bsdinfo` (136 bytes) for zero-subprocess ppid/pgid lookup."""

        _fields_ = [
            ("pbi_flags", ctypes.c_uint32),
            ("pbi_status", ctypes.c_uint32),
            ("pbi_xstatus", ctypes.c_uint32),
            ("pbi_pid", ctypes.c_uint32),
            ("pbi_ppid", ctypes.c_uint32),
            ("pbi_uid", ctypes.c_uint32),
            ("pbi_gid", ctypes.c_uint32),
            ("pbi_ruid", ctypes.c_uint32),
            ("pbi_rgid", ctypes.c_uint32),
            ("pbi_svuid", ctypes.c_uint32),
            ("pbi_svgid", ctypes.c_uint32),
            ("rfu_1", ctypes.c_uint32),
            ("pbi_comm", ctypes.c_char * 16),
            ("pbi_name", ctypes.c_char * 32),
            ("pbi_nfiles", ctypes.c_uint32),
            ("pbi_pgid", ctypes.c_uint32),
            ("pbi_pjobc", ctypes.c_uint32),
            ("e_tdev", ctypes.c_uint32),
            ("e_tpgid", ctypes.c_uint32),
            ("pbi_nice", ctypes.c_int32),
            ("pbi_start_tvsec", ctypes.c_uint64),
            ("pbi_start_tvusec", ctypes.c_uint64),
        ]
else:
    _DarwinProcBsdInfo = None


@lru_cache(maxsize=1)
def _darwin_libproc():
    """Load macOS libproc for zero-subprocess child/pgrp/tty/ancestor PID lookups, or None elsewhere."""
    if sys.platform != "darwin" or ctypes is None:
        return None
    try:
        lib = ctypes.CDLL("/usr/lib/libproc.dylib")
        lib.proc_listchildpids.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
        lib.proc_listchildpids.restype = ctypes.c_int
        lib.proc_listpgrppids.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
        lib.proc_listpgrppids.restype = ctypes.c_int
        lib.proc_listpids.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_int]
        lib.proc_listpids.restype = ctypes.c_int
        lib.proc_pidinfo.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_int]
        lib.proc_pidinfo.restype = ctypes.c_int
        return lib
    except (OSError, AttributeError):
        return None


def _darwin_call_pid_count(fn, arg):
    cap = 256
    while cap <= 4096:
        buf = (ctypes.c_int * cap)()
        count = fn(int(arg), buf, ctypes.sizeof(buf))
        if count <= 0:
            return []
        if count < cap:
            return [int(buf[i]) for i in range(count) if buf[i] > 1]
        cap *= 4
    return [int(buf[i]) for i in range(min(count, cap)) if buf[i] > 1]


def _darwin_call_pid_bytes(fn, kind, arg):
    cap = 256
    while cap <= 4096:
        buf = (ctypes.c_int * cap)()
        nbytes = fn(int(kind), int(arg), buf, ctypes.sizeof(buf))
        if nbytes <= 0:
            return []
        count = nbytes // ctypes.sizeof(ctypes.c_int)
        if count < cap:
            return [int(buf[i]) for i in range(count) if buf[i] > 1]
        cap *= 4
    return [int(buf[i]) for i in range(min(count, cap)) if buf[i] > 1]


def _proc_stat_info(pid):
    """Parse `/proc/<pid>/stat` on Linux -> `(state, ppid, pgid, tty_nr)` or None."""
    try:
        stat_text = Path(f"/proc/{int(pid)}/stat").read_text()
    except OSError:
        return None
    rparen = stat_text.rfind(")")
    if rparen < 0:
        return None
    fields = stat_text[rparen + 1:].split()
    if len(fields) < 5:
        return None
    try:
        return fields[0], int(fields[1]), int(fields[2]), int(fields[4])
    except ValueError:
        return None


def _proc_scan_pids(*, ppid=None, pgid=None, tty_nr=None):
    """Scan Linux `/proc/<pid>/stat` directly without spawning `ps`."""
    found = []
    try:
        entries = os.listdir("/proc")
    except OSError:
        return found
    for name in entries:
        if not name.isdigit():
            continue
        p = int(name)
        if p <= 1:
            continue
        info = _proc_stat_info(p)
        if not info or info[0] == "Z":
            continue
        if ppid is not None and info[1] != ppid:
            continue
        if pgid is not None and info[2] != pgid:
            continue
        if tty_nr is not None and info[3] != tty_nr:
            continue
        found.append(p)
    return found


def direct_child_pids(ppid):
    """Direct child PIDs of `ppid` without calling `ps -A` (libproc on macOS, /proc on Linux)."""
    if WINDOWS or not ppid or int(ppid) <= 0:
        return []
    target = int(ppid)
    lib = _darwin_libproc()
    if lib is not None:
        return _darwin_call_pid_count(lib.proc_listchildpids, target)
    if _HAS_PROC:
        task_dir = Path(f"/proc/{target}/task")
        saw_children_file = False
        kids = set()
        try:
            for tid in task_dir.iterdir():
                cpath = tid / "children"
                try:
                    text = cpath.read_text()
                    saw_children_file = True
                except OSError:
                    continue
                for tok in text.split():
                    if tok.isdigit() and int(tok) > 1:
                        kids.add(int(tok))
        except OSError:
            return []
        if saw_children_file:
            return sorted(kids)
        return _proc_scan_pids(ppid=target)
    try:
        out = subprocess.run(
            ["pgrep", "-P", str(target)],
            capture_output=True, text=True, timeout=5,
        ).stdout or ""
        return [int(tok) for tok in out.split() if tok.isdigit() and int(tok) > 1]
    except (OSError, subprocess.TimeoutExpired):
        return []


def pgrp_member_pids(pgid):
    """Member PIDs of POSIX process group `pgid` without calling `ps -A`."""
    if WINDOWS or not pgid or int(pgid) <= 1:
        return []
    target = int(pgid)
    try:
        os.killpg(target, 0)
    except ProcessLookupError:
        return []
    except OSError:
        pass
    lib = _darwin_libproc()
    if lib is not None:
        return _darwin_call_pid_count(lib.proc_listpgrppids, target)
    if _HAS_PROC:
        return _proc_scan_pids(pgid=target)
    try:
        proc = subprocess.Popen(
            ["ps", "-g", str(target), "-o", "pid=,stat="],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
        )
        ps_pid = proc.pid
        out, _ = proc.communicate(timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        with contextlib.suppress(Exception):
            proc.kill()
            proc.wait(timeout=2)
        return []
    found = []
    for line in (out or "").splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0].isdigit() and not parts[1].startswith("Z"):
            p = int(parts[0])
            if p > 1 and p != ps_pid:
                found.append(p)
    return found


def tty_member_pids(tty):
    """Live PIDs attached to controlling terminal `tty` without calling `ps -A`."""
    if WINDOWS:
        return []
    raw = (tty or "").strip()
    if not raw or raw in ("?", "??", "-"):
        return []
    dev_path = raw if raw.startswith("/dev/") else f"/dev/{raw}"
    clean_tty = raw[5:] if raw.startswith("/dev/") else raw
    if not clean_tty or clean_tty in ("?", "??", "-"):
        return []
    rdev = None
    with contextlib.suppress(OSError):
        rdev = os.stat(dev_path).st_rdev
    lib = _darwin_libproc()
    if lib is not None and rdev is not None:
        return _darwin_call_pid_bytes(lib.proc_listpids, _DARWIN_PROC_TTY_ONLY, rdev)
    if _HAS_PROC and rdev is not None:
        return _proc_scan_pids(tty_nr=rdev)
    try:
        proc = subprocess.Popen(
            ["ps", "-t", clean_tty, "-o", "pid=,stat="],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
        )
        ps_pid = proc.pid
        out, _ = proc.communicate(timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        with contextlib.suppress(Exception):
            proc.kill()
            proc.wait(timeout=2)
        return []
    found = []
    for line in (out or "").splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0].isdigit() and not parts[1].startswith("Z"):
            p = int(parts[0])
            if p > 1 and p != ps_pid:
                found.append(p)
    return found


def descendant_pids(root_pid, *, max_nodes=2048):
    """Return `root_pid` and all recursive descendant PIDs using targeted OS lookups (no `ps -A`)."""
    if WINDOWS or not root_pid or int(root_pid) <= 1:
        return []
    seen = set()
    order = []
    queue = [int(root_pid)]
    while queue and len(order) < max_nodes:
        cur = queue.pop(0)
        if cur <= 1 or cur in seen:
            continue
        seen.add(cur)
        order.append(cur)
        for kid in direct_child_pids(cur):
            if kid > 1 and kid not in seen:
                queue.append(kid)
    return order


def _pid_ppid_pgid(pid):
    """Return `(ppid, pgid)` for POSIX `pid` without calling `ps -A` (libproc on macOS, /proc on Linux,
    falling back to targeted `ps -o ppid=,pgid= -p <pid>`)."""
    if WINDOWS or not pid or int(pid) <= 1:
        return None
    target = int(pid)
    if _HAS_PROC:
        info = _proc_stat_info(target)
        if info:
            return info[1], info[2]
    lib = _darwin_libproc()
    if lib is not None and _DarwinProcBsdInfo is not None:
        bsd = _DarwinProcBsdInfo()
        size = ctypes.sizeof(bsd)
        if lib.proc_pidinfo(target, _DARWIN_PROC_PIDTBSDINFO, 0, ctypes.byref(bsd), size) >= size and int(bsd.pbi_pid) == target:
            return int(bsd.pbi_ppid), int(bsd.pbi_pgid)
    try:
        out = subprocess.run(
            ["ps", "-o", "ppid=,pgid=", "-p", str(target)],
            capture_output=True, text=True, timeout=5,
        ).stdout or ""
    except (OSError, subprocess.TimeoutExpired):
        return None
    parts = out.split()
    if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
        return int(parts[0]), int(parts[1])
    return None


def _protected_lineage():
    """PIDs and PGIDs that `stop_pid_group` must never signal: self, every ancestor up to PID 1,
    the enclosing session leader, and all of their process groups."""
    self_pid = os.getpid()
    self_ppid = os.getppid()
    protected_pids = {0, 1, self_pid}
    protected_pgids = {0, 1}
    with contextlib.suppress(OSError):
        protected_pgids.add(os.getpgrp())
    with contextlib.suppress(OSError):
        sid = os.getsid(0)
        if sid > 1:
            protected_pids.add(sid)
            protected_pgids.add(sid)
            with contextlib.suppress(OSError):
                pg = os.getpgid(sid)
                if pg > 1:
                    protected_pgids.add(pg)
    # Climb the full ancestor chain up to PID 1 so stop_pid_group(tty=...) can never signal
    # a parent, grandparent, or higher ancestor sharing the same controlling terminal.
    cur = self_pid
    visited = set()
    for _ in range(128):
        if cur <= 1 or cur in visited:
            break
        visited.add(cur)
        protected_pids.add(cur)
        hop = _pid_ppid_pgid(cur)
        if hop is None:
            if cur == self_pid and self_ppid > 1:
                cur = self_ppid
                continue
            break
        ppid, pgid = hop
        if pgid > 1:
            protected_pgids.add(pgid)
        if ppid <= 1 or ppid in visited:
            break
        cur = ppid
    if self_ppid > 1:
        protected_pids.add(self_ppid)
    for p in list(protected_pids):
        if p > 1:
            with contextlib.suppress(OSError):
                pg = os.getpgid(p)
                if pg > 1:
                    protected_pgids.add(pg)
    return protected_pids, protected_pgids


def _collect_stop_targets(seed_pids, seed_pgids, protected_pids, protected_pgids, *, tty=""):
    """Fixpoint collection of all safe descendant PIDs and distinct PGIDs using targeted lookups (no `ps -A`)."""
    target_pids = {int(p) for p in seed_pids if p and int(p) > 1 and int(p) not in protected_pids}
    target_pgids = {int(pg) for pg in seed_pgids if pg and int(pg) > 1 and int(pg) not in protected_pgids}
    pid_pgids = {}
    queue = list(target_pids)
    visited = set()
    expanded_pgids = set()

    def _enqueue_pid(cand):
        if cand > 1 and cand not in protected_pids:
            target_pids.add(cand)
            if cand not in visited:
                queue.append(cand)

    def _enqueue_pgid_members(pg):
        if pg <= 1 or pg in protected_pgids or pg in expanded_pgids:
            return
        expanded_pgids.add(pg)
        target_pgids.add(pg)
        for member in pgrp_member_pids(pg):
            pid_pgids[member] = pg
            _enqueue_pid(member)

    for pg in list(target_pgids):
        _enqueue_pgid_members(pg)
    if tty:
        for member in tty_member_pids(tty):
            if member in protected_pids:
                continue
            mpg = -1
            with contextlib.suppress(OSError):
                mpg = os.getpgid(member)
            if mpg in protected_pgids:
                continue
            if mpg > 1:
                pid_pgids[member] = mpg
            _enqueue_pid(member)

    while queue:
        cur = queue.pop()
        if cur in visited or cur in protected_pids:
            continue
        visited.add(cur)
        pg = pid_pgids.get(cur, -1)
        if pg <= 1:
            with contextlib.suppress(OSError):
                pg = os.getpgid(cur)
                if pg > 1:
                    pid_pgids[cur] = pg
        if pg > 1 and pg not in protected_pgids:
            _enqueue_pgid_members(pg)
        for kid in direct_child_pids(cur):
            _enqueue_pid(kid)

    return target_pids, target_pgids, pid_pgids


def _signal_posix_targets(pids, pgids, pid_pgids, sig, *, root_pid=0):
    """Send `sig` to `pgids` and unsignaled `pids` (descendants/split pgids before `root_pid`)."""
    sent_any = False
    signaled_pgids = set()
    pgids_ordered = [pg for pg in sorted(pgids) if pg != root_pid]
    if root_pid in pgids:
        pgids_ordered.append(root_pid)
    for pg in pgids_ordered:
        try:
            os.killpg(pg, sig)
            signaled_pgids.add(pg)
            sent_any = True
        except (ProcessLookupError, OSError):
            pass
    pids_ordered = [p for p in sorted(pids) if p != root_pid]
    if root_pid in pids:
        pids_ordered.append(root_pid)
    for p in pids_ordered:
        if pid_pgids.get(p, -1) in signaled_pgids:
            continue
        try:
            os.kill(p, sig)
            sent_any = True
        except (ProcessLookupError, OSError):
            pass
    return sent_any


def _any_pgid_live(pgids, protected_pids):
    for pg in pgids:
        try:
            os.killpg(pg, 0)
        except ProcessLookupError:
            continue
        except OSError:
            return True
        members = pgrp_member_pids(pg)
        if not members:
            continue
        if any(m not in protected_pids and pid_alive(m) for m in members):
            return True
    return False


def stop_pid_group(pid, grace=3.0, *, kill_grace=2.0, extra_pgids=(), tty=""):
    """Terminate `pid`, all of its recursive descendants, and every distinct process group they belong to
    (never signaling self, ancestors, or the enclosing seat terminal), escalating to SIGKILL after `grace`
    and waiting until the entire process tree has exited. When `pid` is None or <= 0 on POSIX, still reaps
    any safe targets supplied via `extra_pgids` or attached to `tty`."""
    root_pid = int(pid) if pid and int(pid) > 0 else 0
    if WINDOWS:
        if root_pid > 0:
            with contextlib.suppress(OSError, subprocess.TimeoutExpired):
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(root_pid)], capture_output=True, timeout=15)
        return
    if root_pid <= 0 and not extra_pgids and not tty:
        return
    protected_pids, protected_pgids = _protected_lineage()
    seed_pids = {root_pid} if root_pid > 1 and root_pid not in protected_pids else set()
    seed_pgids = {int(pg) for pg in (root_pid, *extra_pgids) if pg and int(pg) > 1 and int(pg) not in protected_pgids}
    tracked_pids, tracked_pgids, pid_pgids = _collect_stop_targets(
        seed_pids, seed_pgids, protected_pids, protected_pgids, tty=tty,
    )
    if not tracked_pids and not tracked_pgids:
        return

    sent_any = _signal_posix_targets(tracked_pids, tracked_pgids, pid_pgids, signal.SIGTERM, root_pid=root_pid)
    if not sent_any and not any(pid_alive(p) for p in tracked_pids):
        return

    deadline = time.monotonic() + max(0.0, float(grace))
    last_scan = time.monotonic()
    while time.monotonic() < deadline:
        alive_now = {p for p in tracked_pids if pid_alive(p)}
        now = time.monotonic()
        if not alive_now or (now - last_scan) >= 0.25:
            last_scan = now
            new_pids, new_pgids, new_map = _collect_stop_targets(
                alive_now | seed_pids, tracked_pgids | seed_pgids,
                protected_pids, protected_pgids, tty=tty,
            )
            added_pids = new_pids - tracked_pids
            added_pgids = new_pgids - tracked_pgids
            tracked_pids |= new_pids
            tracked_pgids |= new_pgids
            pid_pgids.update(new_map)
            if added_pids or added_pgids:
                _signal_posix_targets(added_pids, added_pgids, pid_pgids, signal.SIGTERM, root_pid=root_pid)
                alive_now |= {p for p in added_pids if pid_alive(p)}
            if not alive_now and not _any_pgid_live(tracked_pgids, protected_pids):
                return
        time.sleep(0.05)

    new_pids, new_pgids, new_map = _collect_stop_targets(
        tracked_pids | seed_pids, tracked_pgids | seed_pgids,
        protected_pids, protected_pgids, tty=tty,
    )
    tracked_pids |= new_pids
    tracked_pgids |= new_pgids
    pid_pgids.update(new_map)
    remaining = {p for p in tracked_pids if pid_alive(p)}
    if not remaining and not _any_pgid_live(tracked_pgids, protected_pids):
        return

    kill_pgids = set(tracked_pgids)
    for p in remaining:
        pg = pid_pgids.get(p, -1)
        if pg <= 1:
            with contextlib.suppress(OSError):
                pg = os.getpgid(p)
        if pg > 1 and pg not in protected_pgids:
            kill_pgids.add(pg)
    _signal_posix_targets(remaining or tracked_pids, kill_pgids, pid_pgids, signal.SIGKILL, root_pid=root_pid)

    kill_deadline = time.monotonic() + max(0.0, float(kill_grace))
    while time.monotonic() < kill_deadline:
        still = {p for p in (remaining or tracked_pids) if pid_alive(p)}
        if not still:
            strag_pids, strag_pgids, strag_map = _collect_stop_targets(
                seed_pids, kill_pgids | seed_pgids, protected_pids, protected_pgids, tty=tty,
            )
            stragglers = {p for p in strag_pids if pid_alive(p)}
            if not stragglers and not _any_pgid_live(kill_pgids | strag_pgids, protected_pids):
                return
            pid_pgids.update(strag_map)
            kill_pgids |= strag_pgids
            if stragglers or strag_pgids:
                _signal_posix_targets(stragglers, kill_pgids, pid_pgids, signal.SIGKILL, root_pid=root_pid)
                remaining |= stragglers
        time.sleep(0.05)


def stale_lock(lock):
    """A reattach lock whose holder is gone: its process has ended, or it is older than five minutes. One
    without a pid yet is being written; it is stale only after a few seconds."""
    try:
        text, age = lock.read_text().split(), time.time() - lock.stat().st_mtime
    except OSError:
        return False
    if age > 300:
        return True
    if not text or not text[0].isdigit():
        return age > 5
    if WINDOWS:  # signal 0 there is CTRL_C_EVENT, sent to a process group: use tasklist via pid_alive
        return not pid_alive(int(text[0]))
    try:
        os.kill(int(text[0]), 0)
    except ProcessLookupError:
        return True
    except OSError:
        pass  # alive, another user's
    return False


class Options:
    """A command's options as one value: the class lists each name with its default (`name: type = default`, never a
    mutable default), the instance holds what was given. Unlike a dataclass it generates no code when the class is
    defined, which keeps the eagerly imported command modules cheap at startup; `required` names must be given."""

    required: tuple = ()

    def __init__(self, **given):
        names = self._names()
        for name in self.required:
            if name not in given:
                raise TypeError(f"{type(self).__name__} needs {name}")
        for name, value in given.items():
            if name not in names:
                raise TypeError(f"{type(self).__name__} has no option {name}")
            setattr(self, name, value)

    @classmethod
    def _names(cls):
        names = set()
        for klass in cls.__mro__:
            names.update(getattr(klass, "__annotations__", {}))
        return names - {"required"}

    def __repr__(self):
        shown = ", ".join(f"{n}={getattr(self, n, None)!r}" for n in sorted(self._names()))
        return f"{type(self).__name__}({shown})"


def workspace_trust_allowed(cfg, *, section="worker", default=True):
    """Single source of truth for whether automatic workspace trust is enabled by `config.json`.

    For `section == "pm"`: checks `pm.recovery.allow_trust` -> `pm.recovery_allow_trust` -> `pm.turn.recovery_allow_trust`
    (or top-level equivalents when `cfg` has no `pm` section).
    For `section != "pm"` (e.g. `"worker"`): checks `<section>.recovery.allow_trust` -> `<section>.recovery_allow_trust`
    -> `<section>.turn.recovery_allow_trust`, then falls back to the `pm` chain.
    """
    if not isinstance(cfg, Mapping):
        return bool(default)
    if section == "pm":
        sec = cfg["pm"] if isinstance(cfg.get("pm"), Mapping) else cfg
    elif isinstance(cfg.get(section), Mapping):
        sec = cfg[section]
    elif "pm" in cfg or "turn" in cfg or "recovery" in cfg:
        sec = {}
    else:
        sec = cfg
    rec = sec.get("recovery") if isinstance(sec.get("recovery"), Mapping) else {}
    turn = sec.get("turn") if isinstance(sec.get("turn"), Mapping) else sec
    raw = None
    if "allow_trust" in rec:
        raw = rec["allow_trust"]
    elif "recovery_allow_trust" in sec:
        raw = sec["recovery_allow_trust"]
    elif isinstance(turn, Mapping) and "recovery_allow_trust" in turn:
        raw = turn["recovery_allow_trust"]
    if raw is None and section != "pm" and isinstance(cfg.get("pm"), Mapping):
        pm_sec = cfg["pm"]
        pm_rec = pm_sec.get("recovery") if isinstance(pm_sec.get("recovery"), Mapping) else {}
        pm_turn = pm_sec.get("turn") if isinstance(pm_sec.get("turn"), Mapping) else pm_sec
        if "allow_trust" in pm_rec:
            raw = pm_rec["allow_trust"]
        elif "recovery_allow_trust" in pm_sec:
            raw = pm_sec["recovery_allow_trust"]
        elif isinstance(pm_turn, Mapping) and "recovery_allow_trust" in pm_turn:
            raw = pm_turn["recovery_allow_trust"]
    return bool(default) if raw is None else bool(raw)


_SESSION_KIND_ALIASES = {"claude-code": "claude", "antigravity": "agy"}
_EXE_SUFFIXES = (".exe", ".cmd", ".bat")
_WIN_FIRST_TOKEN_RE = re.compile(r'^(?:["\']?(?:[A-Za-z]:\\|\\\\)|[^"\'\s]*\\[^ \t])')
_SIMPLE_KIND_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_PATH_SPLIT_RE = re.compile(r"[/\\]")
_WS_RE = re.compile(r"\s+")


@lru_cache(maxsize=512)
def _normalize_session_kind_str(raw: str) -> str:
    text = raw.strip()
    if not text:
        return ""
    if _SIMPLE_KIND_RE.match(text):
        base = text.lower()
        for ext in _EXE_SUFFIXES:
            if len(base) > len(ext) and base.endswith(ext):
                base = base[:-len(ext)]
                break
        return _SESSION_KIND_ALIASES.get(base, base)
    posix = not bool(_WIN_FIRST_TOKEN_RE.match(text))
    try:
        tokens = shlex.split(text, posix=posix)
    except ValueError:
        tokens = text.split(None, 1)
    first = tokens[0] if tokens else text
    if not posix and len(first) >= 2 and first[0] == first[-1] and first[0] in ("'", '"'):
        first = first[1:-1]
    elif first and first[0] in ("'", '"') and not (len(first) >= 2 and first[-1] == first[0]):
        first = first.lstrip("'\"")
    base = _PATH_SPLIT_RE.split(first)[-1].strip().lower()
    if not base:
        return text.lower()
    if any(ch.isspace() for ch in base):
        base = _WS_RE.sub("_", base)
    for ext in _EXE_SUFFIXES:
        if len(base) > len(ext) and base.endswith(ext):
            base = base[:-len(ext)]
            break
    return _SESSION_KIND_ALIASES.get(base, base)


def normalize_session_kind(raw) -> str:
    """Normalize a session/worker kind or command string to its lowercase executable basename.

    Extracts the first command token (preserving quoted paths and Windows backslashes), takes its
    basename in lowercase, strips common Windows executable suffixes, and resolves known aliases
    (`claude-code` -> `claude`, `antigravity` -> `agy`). Empty/whitespace inputs return `""`;
    malformed non-empty inputs stay non-empty so callers fail closed.
    """
    if raw is None:
        return ""
    if type(raw) is str:
        return _normalize_session_kind_str(raw)
    return _normalize_session_kind_str(str(raw))


def pid_tty_path(pid):
    """The controlling terminal device path (`/dev/pts/N`, `/dev/ttysNNN`) of POSIX `pid`, or ""."""
    if WINDOWS or not pid or int(pid) <= 1:
        return ""
    if _HAS_PROC:
        for fd in (0, 1, 2):
            with contextlib.suppress(OSError):
                target = os.readlink(f"/proc/{int(pid)}/fd/{fd}")
                if target.startswith("/dev/pts/") or target.startswith("/dev/tty"):
                    return target
        return ""
    try:
        out = subprocess.run(["ps", "-o", "tty=", "-p", str(int(pid))], capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    name = out.stdout.strip() if out.returncode == 0 else ""
    if not name or name in ("?", "??", "-"):
        return ""
    return name if name.startswith("/dev/") else f"/dev/{name}"


def _owns_tty_foreground(pid):
    """Whether POSIX `pid`'s process group is the foreground group of its controlling terminal.

    `tcgetpgrp` only answers for the caller's own controlling terminal, so read the target's `tpgid` instead
    (`/proc/<pid>/stat` field 8 on Linux, `ps -o tpgid=` elsewhere)."""
    try:
        pgid = os.getpgid(int(pid))
    except OSError:
        return False
    tpgid = None
    if _HAS_PROC:
        with contextlib.suppress(OSError, ValueError, IndexError):
            stat_text = Path(f"/proc/{int(pid)}/stat").read_text()
            tpgid = int(stat_text[stat_text.rfind(")") + 1:].split()[5])
    else:
        with contextlib.suppress(OSError, ValueError, subprocess.TimeoutExpired):
            out = subprocess.run(["ps", "-o", "tpgid=", "-p", str(int(pid))], capture_output=True, text=True,
                                 timeout=5)
            tpgid = int(out.stdout.strip()) if out.returncode == 0 else None
    return tpgid is not None and tpgid > 0 and tpgid == pgid


# Bracketed paste on (`hc send` pastes multi-line text as one block only while the app has it enabled).
_BRACKETED_PASTE_ON = b"\x1b[?2004h"


def heal_cooked_agent_tty(pid, *, tty=""):
    """Put the terminal of a foreground raw-mode TUI agent (`pid`) back into raw mode when something left it cooked.

    A raw-mode TUI (Claude Code, via libuv `setRawMode`) never runs with ICANON on. When an older agent process
    on the same terminal exits after its successor started (a seat restart or code upgrade whose stop missed a
    process group), its exit handler restores the *cooked* termios it saved at its own start over the new agent's
    raw mode: Enter then arrives as "\\n" (a newline in the input box) and the echoed "^[[200~" shows on screen,
    so typed prompts never start a turn. This puts back exactly the flags libuv's raw mode sets and re-enables
    bracketed paste. Only acts when `pid`'s process group owns the terminal's foreground, so a shell or another
    program in front is never touched.

    Returns "healed", "" (already raw, or not applicable) or "error:<reason>"."""
    if WINDOWS or termios is None or not pid or int(pid) <= 1:
        return ""
    path = tty or pid_tty_path(pid)
    if not path:
        return ""
    if tty and pid_tty_path(pid) != tty:
        return ""
    if not _owns_tty_foreground(pid):
        return ""
    try:
        fd = os.open(path, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    except OSError as err:
        return f"error:open:{err.errno}"
    try:
        try:
            attrs = termios.tcgetattr(fd)
        except (OSError, termios.error) as err:
            return f"error:probe:{getattr(err, 'errno', '') or err}"
        iflag, oflag, cflag, lflag = attrs[0], attrs[1], attrs[2], attrs[3]
        if not lflag & termios.ICANON:
            return ""
        attrs[0] = iflag & ~(termios.BRKINT | termios.ICRNL | termios.INPCK | termios.ISTRIP | termios.IXON)
        attrs[1] = oflag | termios.ONLCR
        attrs[2] = cflag | termios.CS8
        attrs[3] = lflag & ~(termios.ECHO | termios.ICANON | termios.IEXTEN | termios.ISIG)
        cc = list(attrs[6])
        cc[termios.VMIN] = 1  # tcsetattr takes an int or a 1-byte string here; cooked mode reads them as bytes
        cc[termios.VTIME] = 0
        attrs[6] = cc
        try:
            termios.tcsetattr(fd, termios.TCSANOW, attrs)
        except (OSError, termios.error) as err:
            return f"error:set:{getattr(err, 'errno', '') or err}"
        with contextlib.suppress(OSError):
            os.write(fd, _BRACKETED_PASTE_ON)
        return "healed"
    finally:
        os.close(fd)


# ---- internal pm.py protocol header / envelope anchor stripping ----------------------------------------------

ENV_ID_PATTERN = r"env_[0-9a-f]{6,}_[0-9a-f]{6,}"
_STRICT_ENV_ID_PATTERN = r"env_[0-9a-f]{8,}_[0-9a-f]{6,}"
ENV_ID_RE = re.compile(rf"\b{ENV_ID_PATTERN}\b")
ENV_ANCHOR_TOKEN_RE = re.compile(rf"#{ENV_ID_PATTERN}(?![0-9a-fA-F_])")
_STRICT_ENV_ANCHOR_TOKEN_RE = re.compile(rf"#{_STRICT_ENV_ID_PATTERN}(?![0-9a-fA-F_])")
_STANDALONE_ENV_ANCHOR_LINE_RE = re.compile(rf"^[ \t]*#{ENV_ID_PATTERN}[ \t]*\r?$")
_SCREEN_ENV_ANCHOR_LINE_RE = re.compile(
    rf"^\s*(?:[│┃║]\s*)?(?:[❯›>]\s*)?#{_STRICT_ENV_ID_PATTERN}(?![0-9a-fA-F_])\s*(?:[│┃║]\s*)?$"
)
_CODE_FENCE_RE = re.compile(r"^ {0,3}(?P<list>(?:[-+*]|[0-9]{1,9}[.)])[ \t]+)?(?P<run>`{3,}|~{3,})(?P<tail>.*)$")
# Require a real `#env_<8+hex>_<6+hex>` anchor (inside the bracket header or on the deliver header line)
# so ordinary user prose mentioning literal `[from pm.py supervisor]` or `[from pm.py deliver]` is never truncated.
_INTERNAL_TAIL_HEADER_RE = re.compile(
    rf"\[from\s+pm\.py\s+(?:"
    rf"(?P<sup_kind>supervisor)\s+#{_STRICT_ENV_ID_PATTERN}\s*\]"
    rf"|(?P<dlv_in_kind>deliver)\s+#{_STRICT_ENV_ID_PATTERN}\s*\]"
    rf"|(?P<dlv_hdr_kind>deliver)\s*\][^\r\n]*#{_STRICT_ENV_ID_PATTERN}(?![0-9a-fA-F_])"
    rf")",
    re.I,
)
_LEADING_PM_WRAPPER_RE = re.compile(
    r"^\[from\s+pm\.py(?:\s+(?:cmd|send|quick))?(?:\s+#env_[0-9a-zA-Z_-]+)?\s*\](?:[ \t]*\r?\n+|[ \t]+|$)",
    re.I,
)
_HC_TAG_ATTR_FROM_RE = re.compile(r"\bfrom\s*=", re.I)
_BARE_HC_ONE_RE = re.compile(r"<hc(?:\s([^>]*))?>(?:(?!</hc>).)*</hc>", re.S | re.I)


def is_bare_hc_notice(text: str | None) -> bool:
    """Return True when `text` consists solely of one or more bare `<hc>...</hc>` internal notifications.

    Rejects `<hc from="...">...</hc>` peer messages (which carry an explicit `from` attribute) and rejects
    any text with leading, trailing, or interleaved prose so normal user messages mentioning `<hc>` are
    never filtered out.
    """
    s = (text or "").strip()
    if not s or not s.lower().startswith("<hc"):
        return False
    pos = 0
    n = len(s)
    matched = False
    while pos < n:
        while pos < n and s[pos].isspace():
            pos += 1
        if pos >= n:
            break
        m = _BARE_HC_ONE_RE.match(s, pos)
        if not m:
            return False
        attrs = m.group(1) or ""
        if attrs and _HC_TAG_ATTR_FROM_RE.search(attrs):
            return False
        matched = True
        pos = m.end()
    return matched


def _fenced_spans(text: str) -> list[tuple[int, int, bool]]:
    """Split `text` into contiguous `(start, end, in_code_fence)` spans respecting Markdown fences."""
    if not text:
        return []
    spans: list[tuple[int, int, bool]] = []
    offset = 0
    fence = ""
    for line in text.splitlines(keepends=True):
        start, offset = offset, offset + len(line)
        delimiter = _CODE_FENCE_RE.match(line)
        in_fence = bool(fence)
        if delimiter:
            list_marker, run, tail = delimiter.groups()
            if fence:
                if not list_marker and run.startswith(fence) and not tail.strip():
                    fence = ""
                    in_fence = True
            elif run[0] == "~" or "`" not in tail:
                fence = run
                in_fence = True
        if spans and spans[-1][2] == in_fence:
            prev_s, _, _ = spans[-1]
            spans[-1] = (prev_s, offset, in_fence)
        else:
            spans.append((start, offset, in_fence))
    return spans


def extract_env_ids(text: str | None) -> list[str]:
    """Extract all distinct embedded `env_<hex>_<hex>` IDs in order of appearance."""
    if not text:
        return []
    return list(dict.fromkeys(ENV_ID_RE.findall(str(text))))


def split_trailing_internal_block(text: str | None) -> tuple[str, str, str]:
    """Split `(before, internal_block, kind)` at the first non-fenced anchored `[from pm.py supervisor|deliver ...]` header.

    Requires a real `#env_<8+hex>_<6+hex>` anchor (inside the bracket or on the deliver header line) so
    ordinary user prose mentioning literal `[from pm.py supervisor]` / `[from pm.py deliver]` is preserved.
    Returns `(text, "", "")` when no anchored internal supervisor/deliver header is present outside Markdown code fences.
    """
    s = str(text or "")
    if not s or "[from" not in s.lower() or "#env_" not in s.lower():
        return s, "", ""
    for start, end, in_fence in _fenced_spans(s):
        if in_fence:
            continue
        m = _INTERNAL_TAIL_HEADER_RE.search(s, start, end)
        if m:
            kind = (m.group("sup_kind") or m.group("dlv_in_kind") or m.group("dlv_hdr_kind") or "").strip().lower()
            return s[:m.start()], s[m.start():], kind
    return s, "", ""


def _strip_env_tokens_in_line(body: str, pattern: re.Pattern[str] = ENV_ANCHOR_TOKEN_RE) -> str:
    """Remove `#env_<hex>_<hex>` tokens from a single line body while preserving surrounding prose."""
    if "#env_" not in body:
        return body
    out: list[str] = []
    pos = 0
    for m in pattern.finditer(body):
        before = body[pos:m.start()]
        after_char = body[m.end():m.end() + 1]
        if before.endswith((" ", "\t")) and after_char in (" ", "\t"):
            out.append(before.rstrip(" \t"))
            out.append(" ")
            pos = m.end()
            while pos < len(body) and body[pos] in (" ", "\t"):
                pos += 1
        elif not before and not out and after_char in (" ", "\t"):
            pos = m.end()
            while pos < len(body) and body[pos] in (" ", "\t"):
                pos += 1
        elif after_char == "" and before.endswith((" ", "\t")):
            out.append(before.rstrip(" \t"))
            pos = m.end()
        else:
            out.append(before)
            pos = m.end()
    out.append(body[pos:])
    return "".join(out)


def strip_screen_env_anchors(text: str | None) -> str:
    """Strip internal `#env_<8+hex>_<6+hex>` anchor lines/tokens from terminal screen previews and summaries.

    Drops standalone anchor lines (including prompt-prefixed `> #env_...` / `❯ #env_...` and box-framed rows)
    so internal envelope IDs never leak into UI cards or task log excerpts.
    """
    s = str(text or "")
    if not s or "#env_" not in s:
        return s
    kept: list[str] = []
    for line in s.splitlines():
        if _SCREEN_ENV_ANCHOR_LINE_RE.fullmatch(line):
            continue
        if "#env_" in line:
            cleaned = _strip_env_tokens_in_line(line, _STRICT_ENV_ANCHOR_TOKEN_RE)
            if not cleaned.strip().strip("│┃║❯›> "):
                continue
            kept.append(cleaned)
        else:
            kept.append(line)
    return "\n".join(kept)


def strip_env_anchors(text: str | None) -> str:
    """Strip `#env_<hex>_<hex>` anchors (leading, inline, or EOL) outside Markdown code fences.

    Standalone anchor lines are removed together with their newline; inline/EOL anchors glued onto user
    text are removed while preserving the line break so glued messages stay separated.
    """
    s = str(text or "")
    if not s or "#env_" not in s:
        return s.strip()
    out: list[str] = []
    for start, end, in_fence in _fenced_spans(s):
        chunk = s[start:end]
        if in_fence or "#env_" not in chunk:
            out.append(chunk)
            continue
        for line in chunk.splitlines(keepends=True):
            if line.endswith("\r\n"):
                body, eol = line[:-2], "\r\n"
            elif line.endswith("\n"):
                body, eol = line[:-1], "\n"
            else:
                body, eol = line, ""
            if _STANDALONE_ENV_ANCHOR_LINE_RE.fullmatch(body):
                continue
            if "#env_" in body:
                cleaned = _strip_env_tokens_in_line(body)
                if not cleaned.strip():
                    continue
                out.append(cleaned + eol)
            else:
                out.append(line)
    return "".join(out).strip()


def strip_internal_protocol(text: str | None, *, strip_leading_wrapper: bool = False) -> str:
    """Strip internal `pm.py` protocol leaks (`#env_...` anchors and glued `[from pm.py supervisor|deliver ...]`).

    Preserves user prose and ordinary square brackets (`[TODO]`, `arr[0]`, `[from alice]`).
    Returns `""` when the input consisted solely of internal protocol headers/payloads.
    """
    s = str(text or "")
    if not s:
        return ""
    head, _, _ = split_trailing_internal_block(s)
    if strip_leading_wrapper and head:
        head = head.strip()
        while True:
            nxt = _LEADING_PM_WRAPPER_RE.sub("", head, count=1)
            if nxt == head:
                break
            head = nxt.strip()
        if head:
            head, _, _ = split_trailing_internal_block(head)
    cleaned = strip_env_anchors(head)
    if strip_leading_wrapper and cleaned:
        while True:
            nxt = _LEADING_PM_WRAPPER_RE.sub("", cleaned, count=1)
            if nxt == cleaned:
                break
            cleaned = nxt.strip()
    return cleaned.strip()
