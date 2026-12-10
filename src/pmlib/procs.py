"""Processes: where the launcher is, the mark that tells the running code from the code an install puts in its
place, and `Processes` + context builder for `Context.from_env`. Layer 1.

`launcher()` is the one place that knows the path of scripts/pm.py. Everything that runs pm.py again (background
starts, the seat's argv, the command lines in briefs) or finds a file beside it (pm_pi_compact.js, assets/dash.html,
the skill folder) goes through it.
"""
from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
from typing import Any, Callable, Iterable, Mapping, Sequence

import pmlib.agents.reads
import pmlib.agents.registry
import pmlib.agents.sessions
import pmlib.config
import pmlib.gitrepo
import pmlib.home
import pmlib.store
from . import context, osutil
from .terminals import events as events_mod, hc as hc_mod, screen as screen_mod, tabs as tabs_mod, tui as tui_mod

def _keep_skill_symlink(path: Path) -> Path:
    """Resolve system symlinks (e.g. macOS /var -> /private/var), but preserve the logical path when the launcher,
    its `scripts/` folder, or the enclosing skill folder is itself a symlink (so replacing a symlinked install with
    a copied directory still changes `code_mark()` and restarts the new install)."""
    logical = Path(os.path.abspath(path))
    if any(p.is_symlink() for p in (logical, logical.parent, logical.parent.parent)):
        return logical
    return logical.resolve()


_LAUNCHER = _keep_skill_symlink(Path(os.path.abspath(__file__)).parent.parent / "pm.py")
_PACKAGE = _LAUNCHER.parent / "pmlib"
_SKILL_DATA = Path(os.path.abspath(__file__)).parent / "skill_data"


def launcher() -> Path:
    """The absolute path of scripts/pm.py (or installed sibling pm.py)."""
    return _LAUNCHER


def skill_dir(launcher_path: Path | None = None) -> Path:
    """Skill root holding SKILL.md, assets/, and references/: parent of scripts/ in a staged skill,
    or bundled pmlib/skill_data in an installed Python package."""
    base = (launcher_path if launcher_path is not None else _LAUNCHER).parent.parent
    if (base / "SKILL.md").is_file() or not (_SKILL_DATA / "SKILL.md").is_file():
        return base
    return _SKILL_DATA


def pi_compact_ext(launcher_path: Path | None = None) -> Path:
    """Path to pm_pi_compact.js beside pm.py in a staged skill, else inside pmlib/skill_data/scripts/."""
    cand = (launcher_path if launcher_path is not None else _LAUNCHER).parent / "pm_pi_compact.js"
    bundled = _SKILL_DATA / "scripts" / "pm_pi_compact.js"
    if cand.is_file() or not bundled.is_file():
        return cand
    return bundled


def code_files() -> tuple[Path, ...]:
    """The code files on disk now: pm.py, the pm_*.py modules beside it and every pmlib/**/*.py. Listed fresh each
    time so a newer version that adds or removes a module is seen."""
    scripts = _LAUNCHER.parent
    return (_LAUNCHER, *sorted(scripts.glob("pm_*.py")),
            *sorted(p for p in _PACKAGE.rglob("*.py")
                    if not {"__pycache__", "skill_data"}.intersection(p.relative_to(_PACKAGE).parts)))


def code_mark() -> list[tuple[str, int, int, int]] | None:
    """Relative path, inode, size and mtime of each of code_files(): it changes when an install replaces, adds or
    removes any of them. None only when the launcher pm.py itself is missing (the folder was just removed by an
    install in progress)."""
    scripts = _LAUNCHER.parent
    marks = []
    for path in code_files():
        try:
            st = path.stat()
        except OSError:
            if path == _LAUNCHER:
                return None
            continue
        marks.append((path.relative_to(scripts).as_posix(), st.st_ino, st.st_size, st.st_mtime_ns))
    return marks


def pm_script() -> str:
    """How a command line runs this script: the Python that runs it and its path."""
    return f"{osutil.python_command()} {osutil.shell_quote(launcher())}"


def pm_command() -> str:
    """How a worker runs this script: the installed copy, with the ledger home when it is not the default (on
    Windows as `--home`, which every shell there reads the same)."""
    if not os.environ.get("PM_HOME"):
        return pm_script()
    root = pmlib.home.Home.from_env().root
    if osutil.WINDOWS:
        return f"{pm_script()} --home {osutil.shell_quote(root)}"
    return f"PM_HOME={osutil.shell_quote(str(root))} {pm_script()}"


# What a Claude Code session sets for the commands it runs, about that session. `hc run` and `pm.py seat` hand the
# next PM session a clean environment without the outgoing session's own variables.
SESSION_ENV = ("CLAUDECODE", "CLAUDE_CODE_SESSION_ID", "CLAUDE_CODE_CHILD_SESSION", "CLAUDE_CODE_ENTRYPOINT",
               "CLAUDE_CODE_EXECPATH", "CLAUDE_CODE_MESSAGING_SOCKET", "CLAUDE_CODE_MESSAGING_TOKEN",
               "CLAUDE_CODE_SESSION_ATTENDED", "CLAUDE_PID", "CLAUDE_EFFORT", "DUDU_QUICK_SESSION")


_SHELL_PROGS = frozenset({"zsh", "bash", "sh", "dash", "fish", "pwsh", "powershell", "cmd"})
_BG_SIDECAR_RE = re.compile(
    r"(?:"
    r"(?:^|[\s/\\@._-])mcp(?:$|[\s/\\@._-])"
    r"|language_server"
    r"|\bgopls\b"
    r"|\brust-analyzer\b"
    r"|\bpyright\b"
    r"|\btsserver\b"
    r"|\beslint\b"
    r"|watchdog"
    r"|telemetry"
    r"|\bcaffeinate\b"
    r"|pm_pi_compact"
    r"|pm\.py\S*\s+wait\b"
    r"|\bhc\s+events\b"
    r")",
    re.I,
)
_SHELL_WRAPPER_RE = re.compile(
    r"^(?:\S*[/\\])?(?:zsh|bash|sh|dash|fish|pwsh|powershell)(?:\.exe)?\s+(?:-[a-zA-Z]*c|-Command)\s+",
    re.I,
)


def _cmd_prog(command: str) -> str:
    tok = (command or "").strip().split(None, 1)
    if not tok:
        return ""
    name = Path(tok[0].strip("\"'")).name.lower().lstrip("-")
    return name[:-4] if name.endswith(".exe") else name


def _is_shell_or_seat_cmd(command: str) -> bool:
    prog = _cmd_prog(command)
    if prog in _SHELL_PROGS:
        return True
    return bool(re.search(r"\bpm\.py\b.*\bseat\b", command or ""))


def _kind_from_cmd(command: str) -> str:
    prog = _cmd_prog(command)
    if prog in ("claude", "claude-code"):
        return "claude"
    if prog in ("agy", "antigravity"):
        return "agy"
    if prog in ("codex", "pi", "gemini", "opencode"):
        return prog
    return ""


def _kind_from_info(info: Mapping[str, Any] | Any) -> str:
    if isinstance(info, Mapping):
        status = info.get("status") if isinstance(info.get("status"), Mapping) else {}
        app = str(status.get("app") or "").lower()
        fg_argv = (info.get("foreground") or {}).get("argv") if isinstance(info.get("foreground"), Mapping) else ()
        argv = info.get("argv") or ()
    else:
        app = ""
        fg_argv = getattr(info, "foreground_argv", ()) or ()
        argv = getattr(info, "argv", ()) or ()
    if app in ("claude", "claude-code"):
        return "claude"
    if app in ("antigravity", "agy"):
        return "agy"
    if app in ("codex", "pi", "gemini", "opencode"):
        return app
    for seq in (fg_argv, argv):
        if seq:
            k = _kind_from_cmd(str(seq[0]))
            if k:
                return k
    return ""


def _process_table() -> tuple[dict[int, tuple[int, int, str]], dict[int, list[int]]]:
    rows: dict[int, tuple[int, int, str]] = {}
    children: dict[int, list[int]] = {}
    if osutil.WINDOWS:
        ps_cmd = (
            "[Console]::OutputEncoding=[System.Text.Encoding]::UTF8; "
            "Get-CimInstance Win32_Process | "
            "Select-Object ProcessId,ParentProcessId,CommandLine | ConvertTo-Json -Compress"
        )
        try:
            out = subprocess.run(
                ["powershell", "-NoProfile", "-Command", ps_cmd],
                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=10,
            ).stdout or ""
        except (OSError, subprocess.TimeoutExpired):
            return rows, children
        try:
            parsed = json.loads(out) if out.strip() else []
        except ValueError:
            return rows, children
        items = [parsed] if isinstance(parsed, dict) else (parsed if isinstance(parsed, list) else [])
        for item in items:
            if not isinstance(item, dict):
                continue
            pid = item.get("ProcessId")
            ppid = item.get("ParentProcessId")
            cmd = str(item.get("CommandLine") or "")
            if isinstance(pid, int) and isinstance(ppid, int):
                rows[pid] = (ppid, -1, cmd)
                children.setdefault(ppid, []).append(pid)
        return rows, children
    try:
        out = subprocess.run(
            ["ps", "-A", "-o", "pid=,ppid=,pgid=,command="],
            capture_output=True, text=True, timeout=10,
        ).stdout
    except (OSError, subprocess.TimeoutExpired):
        return rows, children
    for line in out.splitlines():
        parts4 = line.split(None, 3)
        if len(parts4) == 4 and parts4[0].isdigit() and parts4[1].isdigit() and parts4[2].isdigit():
            pid, ppid, pgid, cmd = int(parts4[0]), int(parts4[1]), int(parts4[2]), parts4[3]
            rows[pid] = (ppid, pgid, cmd)
            children.setdefault(ppid, []).append(pid)
            continue
        parts3 = line.split(None, 2)
        if len(parts3) == 3 and parts3[0].isdigit() and parts3[1].isdigit():
            pid, ppid, cmd = int(parts3[0]), int(parts3[1]), parts3[2]
            rows[pid] = (ppid, -1, cmd)
            children.setdefault(ppid, []).append(pid)
    return rows, children


_DEFAULT_PROCESS_TABLE = _process_table
_JS_RUNTIMES = frozenset({"node", "bun", "deno"})


def _commands_for_pids(pids: Sequence[int]) -> dict[int, str]:
    """Read command lines for a small set of POSIX PIDs without scanning the whole process table (`ps -A`)."""
    wanted = [int(p) for p in pids if isinstance(p, int) and p > 1]
    if not wanted or osutil.WINDOWS:
        return {}
    out: dict[int, str] = {}
    if osutil._HAS_PROC:
        for p in wanted:
            try:
                raw = Path(f"/proc/{p}/cmdline").read_bytes()
            except OSError:
                continue
            cmd = " ".join(part.decode("utf-8", "replace") for part in raw.split(b"\x00") if part).strip()
            if cmd:
                out[p] = cmd
        return out
    try:
        res = subprocess.run(
            ["ps", "-o", "pid=,command=", "-p", ",".join(str(p) for p in wanted)],
            capture_output=True, text=True, timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return out
    for line in (res.stdout or "").splitlines():
        parts = line.split(None, 1)
        if len(parts) == 2 and parts[0].isdigit():
            out[int(parts[0])] = parts[1].strip()
    return out


def _matches_target_agent_cmd(command: str, kind: str, *, program: str = "") -> bool:
    """True when `command` is the live target agent binary (never a wrapper shell or sidecar)."""
    if not command or _is_shell_or_seat_cmd(command) or _BG_SIDECAR_RE.search(command):
        return False
    norm_kind = osutil.normalize_session_kind(kind)
    if norm_kind and _kind_from_cmd(command) == norm_kind:
        return True
    prog = _cmd_prog(command)
    if program:
        want_prog = Path(str(program)).name.lower().lstrip("-")
        if want_prog.endswith(".exe"):
            want_prog = want_prog[:-4]
        if prog and prog == want_prog:
            return True
    if prog in _JS_RUNTIMES and norm_kind:
        aliases = ("claude", "claude-code") if norm_kind == "claude" else (norm_kind,)
        tokens = command.strip().split()
        for tok in tokens[1:4]:
            if tok.startswith("-"):
                continue
            low = tok.strip("\"'").lower().replace("\\", "/")
            segs = [s for s in low.split("/") if s]
            for alias in aliases:
                if any(s == alias or s.startswith(alias + ".") or s.endswith("-" + alias) for s in segs):
                    return True
            break
    return False


def launcher_agent_alive(
    root_pid: Any,
    kind: str,
    *,
    program: str = "",
    fg_pid: Any = None,
    fg_argv: Sequence[Any] = (),
) -> bool:
    """True once a shell launcher rooted at `root_pid` has actually handed off to a live target agent
    (either `root_pid` itself exec'd into the target agent, or a live descendant runs the target agent)."""
    if type(root_pid) is not int or root_pid < 1:
        return False
    if not osutil.WINDOWS and _process_table is _DEFAULT_PROCESS_TABLE:
        subtree = osutil.descendant_pids(root_pid)
        if subtree:
            if (
                fg_argv
                and type(fg_pid) is int
                and fg_pid in subtree
                and _matches_target_agent_cmd(" ".join(str(x) for x in fg_argv), kind, program=program)
                and osutil.pid_alive(fg_pid)
            ):
                return True
            cmds = _commands_for_pids(subtree)
            for p in subtree:
                cmd = cmds.get(p, "")
                if cmd and _matches_target_agent_cmd(cmd, kind, program=program) and osutil.pid_alive(p):
                    return True
            return False
        if fg_argv and pid_matches_or_descendant(fg_pid, root_pid):
            return _matches_target_agent_cmd(" ".join(str(x) for x in fg_argv), kind, program=program)
        return False
    rows, children = _process_table()
    if rows:
        kids: dict[int, list[int]] = {ppid: list(ch) for ppid, ch in children.items()}
        if not kids:
            for p, (ppid, _, _) in rows.items():
                kids.setdefault(ppid, []).append(p)
        stack = [root_pid]
        seen: set[int] = set()
        while stack:
            cur = stack.pop()
            if cur in seen or cur not in rows:
                continue
            seen.add(cur)
            cmd = rows[cur][2]
            if _matches_target_agent_cmd(cmd, kind, program=program) and osutil.pid_alive(cur):
                return True
            stack.extend(kids.get(cur, ()))
        return False
    if fg_argv and pid_matches_or_descendant(fg_pid, root_pid):
        return _matches_target_agent_cmd(" ".join(str(x) for x in fg_argv), kind, program=program)
    return False


def pid_matches_or_descendant(candidate_pid: Any, root_pid: Any) -> bool:
    """True when `candidate_pid` equals `root_pid` or is a live descendant of `root_pid` (such as an agent
    spawned beneath a shell launcher like `zsh -ic 'wrapper ...'`)."""
    if type(candidate_pid) is not int or candidate_pid < 1 or type(root_pid) is not int or root_pid < 1:
        return False
    if candidate_pid == root_pid:
        return True
    if not osutil.pid_alive(candidate_pid):
        return False
    if not osutil.WINDOWS and _process_table is _DEFAULT_PROCESS_TABLE:
        return candidate_pid in osutil.descendant_pids(root_pid)
    rows, _ = _process_table()
    cur = candidate_pid
    seen: set[int] = set()
    while cur in rows and cur not in seen and len(seen) < 32:
        seen.add(cur)
        ppid = rows[cur][0]
        if ppid == root_pid:
            return True
        if ppid <= 1 or ppid == cur:
            break
        cur = ppid
    return False


def _resolve_agent_root(
    root: int,
    fg_pid: int | None,
    rows: Mapping[int, tuple[int, int, str]],
    children: Mapping[int, list[int]],
    info: Mapping[str, Any] | Any,
) -> tuple[int, str]:
    cur = int(fg_pid) if fg_pid and int(fg_pid) in rows else int(root)
    visited: set[int] = set()
    while cur in rows and cur not in visited:
        visited.add(cur)
        _, _, cmd = rows[cur]
        if not _is_shell_or_seat_cmd(cmd):
            break
        kids = [c for c in children.get(cur, []) if c not in visited]
        if not kids:
            break
        non_shells = [c for c in kids if c in rows and not _is_shell_or_seat_cmd(rows[c][2])]
        if non_shells:
            cur = non_shells[0]
            break
        if len(kids) == 1:
            cur = kids[0]
        else:
            break
    kind = _kind_from_cmd(rows[cur][2]) if cur in rows else ""
    if not kind:
        kind = _kind_from_info(info)
    return cur, kind


def _background_candidates(
    info: Mapping[str, Any] | Any,
    rows: Mapping[int, tuple[int, int, str]],
    children: Mapping[int, list[int]],
) -> list[tuple[int, str]]:
    """(root PID, summary) of each background job the session in this terminal still runs."""
    if isinstance(info, Mapping):
        root = info.get("pid")
        fg = info.get("foreground")
        fg_pid = fg.get("pid") if isinstance(fg, Mapping) else None
    else:
        root = getattr(info, "pid", None)
        fg_pid = getattr(info, "foreground_pid", None)
    if not root and not fg_pid:
        return []
    start_pid = int(root or fg_pid)
    agent_pid, agent_kind = _resolve_agent_root(start_pid, int(fg_pid) if fg_pid else None, rows, children, info)
    # Claude (or unknown root absent from ps table): scan full subtree for Claude's shell-snapshots pattern.
    if agent_kind == "claude" or (not agent_kind and agent_pid not in rows):
        found, todo, seen = [], [agent_pid], set()
        while todo:
            cur = todo.pop()
            if cur in seen:
                continue
            seen.add(cur)
            for pid in children.get(cur, []):
                todo.append(pid)
                command = rows[pid][2] if pid in rows else ""
                if "shell-snapshots/snapshot-" in command and not re.search(r"pm\.py\S*\s+wait\b", command):
                    said = re.search(r"eval '(.*)' < /dev/null", command)
                    found.append((pid, osutil.clip(said.group(1) if said else command, 200)))
        return found
    # Non-Claude (`agy`, `codex`, `pi`, etc.): inspect direct children of `agent_pid`.
    agent_pgid = rows[agent_pid][1] if agent_pid in rows else -1
    found = []
    for child_pid in children.get(agent_pid, []):
        if child_pid not in rows:
            continue
        _, child_pgid, command = rows[child_pid]
        if not command.strip():
            continue
        if not osutil.WINDOWS and agent_pgid > 0 and child_pgid > 0 and child_pgid == agent_pgid:
            continue
        if _BG_SIDECAR_RE.search(command):
            continue
        summary = _SHELL_WRAPPER_RE.sub("", command).strip()
        if summary.startswith(("'", '"')) and summary.endswith(summary[0]) and len(summary) >= 2:
            summary = summary[1:-1].strip()
        found.append((child_pid, osutil.clip(summary or command, 200)))
    return found


def background_work(info: Mapping[str, Any] | Any) -> list[str]:
    """What a session in this terminal still runs in the background: Claude's Bash tool shells
    (`shell-snapshots/snapshot-`), or direct background child commands of `agy`/`codex`/`pi` (in their own
    process group on POSIX, excluding persistent MCP/LSP/watchdog sidecars and `pm.py wait`).

    Every job counts, resident services included: callers that only ask whether the terminal is still busy keep
    that answer. Rotation, which must tell a service from work, uses `background_jobs`."""
    if info is None:
        return []
    rows, children = _process_table()
    if not rows:
        return []
    return [summary for _, summary in _background_candidates(info, rows, children)]


# A background job that has run this long and listens on a TCP port (or runs a file watcher) is a resident
# service, not a turn's work that will end: a test suite's short-lived fixture server is younger than this.
SERVICE_MIN_AGE = 60.0
_WATCHER_RE = re.compile(r"(?:^|\s)--watch(?:[=\s]|$)|\bnodemon\b|\bwatchexec\b|\bcargo[- ]watch\b", re.I)
# A test run ends even when it listens on a port for its fixtures, however long it takes: it is work unless it watches.
_TEST_RUNNER_RE = re.compile(
    r"\b(?:pytest|py\.test|vitest|jest|mocha|karma|nose2|tox|nox|rspec|phpunit|ctest|unittest|run_checks)\b"
    r"|\b(?:playwright|cypress)\s+(?:test|run)\b"
    r"|\b(?:go|cargo|npm|pnpm|yarn|bun|deno|dotnet|mix|gradle|mvn|swift)\s+(?:run\s+)?test\b",
    re.I,
)


def _parse_etime(raw: str) -> float | None:
    """POSIX `ps -o etime=` (`[[DD-]HH:]MM:SS`) in seconds."""
    text = str(raw or "").strip()
    m = re.fullmatch(r"(?:(\d+)-)?(?:(\d+):)?(\d+):(\d+)", text)
    if not m:
        return None
    days, hours, mins, secs = (int(g) if g else 0 for g in m.groups())
    return float(((days * 24 + hours) * 60 + mins) * 60 + secs)


def _process_ages(pids: Iterable[int]) -> dict[int, float]:
    wanted = sorted({int(p) for p in pids if int(p) > 0})
    if not wanted or osutil.WINDOWS:
        return {}
    try:
        out = subprocess.run(["ps", "-o", "pid=,etime=", "-p", ",".join(map(str, wanted))],
                             capture_output=True, text=True, timeout=10).stdout or ""
    except (OSError, subprocess.TimeoutExpired):
        return {}
    ages: dict[int, float] = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0].isdigit():
            age = _parse_etime(parts[1])
            if age is not None:
                ages[int(parts[0])] = age
    return ages


def _listening_ports() -> dict[int, set[int]] | None:
    """PID -> TCP ports it listens on, or None when this platform gives no answer (then nothing is a service)."""
    if osutil.WINDOWS:
        return None
    try:
        res = subprocess.run(["lsof", "-nP", "-iTCP", "-sTCP:LISTEN", "-Fpn"],
                             capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        res = None
    if res is not None and (res.returncode == 0 or res.stdout):
        ports: dict[int, set[int]] = {}
        pid = 0
        for line in res.stdout.splitlines():
            if line.startswith("p") and line[1:].isdigit():
                pid = int(line[1:])
            elif line.startswith("n") and pid:
                m = re.search(r":(\d+)$", line)
                if m:
                    ports.setdefault(pid, set()).add(int(m.group(1)))
        return ports
    if res is not None and res.returncode == 1 and not res.stderr.strip():
        return {}  # lsof ran and found no listener
    try:
        out = subprocess.run(["ss", "-ltnpH"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if out.returncode != 0:
        return None
    ports = {}
    for line in out.stdout.splitlines():
        cols = line.split()
        if len(cols) < 4:
            continue
        m = re.search(r":(\d+)$", cols[3])
        for pid in re.findall(r"pid=(\d+)", line):
            if m:
                ports.setdefault(int(pid), set()).add(int(m.group(1)))
    return ports


def _subtree(pid: int, children: Mapping[int, list[int]]) -> set[int]:
    seen, todo = set(), [pid]
    while todo:
        cur = todo.pop()
        if cur not in seen:
            seen.add(cur)
            todo.extend(children.get(cur, []))
    return seen


def _group_orphans(
    info: Mapping[str, Any] | Any,
    rows: Mapping[int, tuple[int, int, str]],
    children: Mapping[int, list[int]],
) -> list[tuple[int, str]]:
    """Processes left in the session's process group outside its process tree: a shell that started a server with
    `&` and exited leaves the server re-parented (PPID 1) but still in the group that ending the session signals.
    Each such root (one whose parent is not another of them) is a job of its own."""
    if osutil.WINDOWS:
        return []
    root = info.get("pid") if isinstance(info, Mapping) else getattr(info, "pid", None)
    if not root or int(root) not in rows:
        return []
    root = int(root)
    groups = {root, rows[root][1]} - {-1, 0, 1}
    ancestors, cur = set(), rows[root][0]
    while cur in rows and cur not in ancestors and cur > 1:
        ancestors.add(cur)
        cur = rows[cur][0]
    inside = _subtree(root, children) | ancestors
    stray = {pid for pid, (_, pgid, cmd) in rows.items()
             if pgid in groups and pid not in inside and cmd.strip() and not _BG_SIDECAR_RE.search(cmd)}
    return [(pid, osutil.clip(rows[pid][2], 200)) for pid in sorted(stray) if rows[pid][0] not in stray]


def background_jobs(
    info: Mapping[str, Any] | Any,
    *,
    exclude_pids: Iterable[int] = (),
    min_service_age: float | None = None,
) -> list[dict[str, Any]]:
    """The jobs of `background_work`, each told apart as `work` (will end; rotation waits for it) or `service`
    (has run at least `min_service_age` seconds, default SERVICE_MIN_AGE, and runs a file watcher or listens on a
    TCP port without being a test run; it never ends).

    Jobs that include an excluded PID (a registered service) are left out. Where neither the age nor the listening
    sockets can be read (Windows, no `lsof`/`ss`), every job stays `work`, as before.

    Besides the jobs of `background_work`, processes left in the session's process group outside its tree count
    (`_group_orphans`): ending the session would signal them too. A test run that listens on a port stays `work`."""
    if info is None:
        return []
    if min_service_age is None:
        min_service_age = SERVICE_MIN_AGE
    rows, children = _process_table()
    if not rows:
        return []
    excluded = {int(p) for p in exclude_pids if p}
    jobs = []
    for pid, summary in _background_candidates(info, rows, children) + _group_orphans(info, rows, children):
        tree = _subtree(pid, children)
        if tree & excluded:
            continue
        jobs.append({"pid": pid, "command": summary, "kind": "work", "tree": tree})
    if not jobs:
        return []
    ages = _process_ages(j["pid"] for j in jobs)
    old = {j["pid"] for j in jobs if ages.get(j["pid"], 0.0) >= min_service_age}
    listening = _listening_ports() if old else None
    for job in jobs:
        job["age_s"] = int(ages[job["pid"]]) if job["pid"] in ages else None
        tree = job.pop("tree")
        if job["pid"] not in old:
            continue
        ports = sorted({port for p in tree for port in (listening or {}).get(p, ())})
        commands = [rows[p][2] for p in tree if p in rows]
        watcher = any(_WATCHER_RE.search(c) for c in commands)
        test_run = any(_TEST_RUNNER_RE.search(c) for c in commands)
        if watcher or (ports and not test_run):
            job["kind"] = "service"
            job["ports"] = ports
    return jobs


def _parse_ps_time_ms(raw: str) -> int:
    """Parse POSIX `ps -o time=` (`[DD-]HH:MM:SS` or `MM:SS.cc`) into milliseconds."""
    text = str(raw or "").strip()
    if not text:
        return 0
    days = 0
    if "-" in text:
        d_part, _, text = text.partition("-")
        if d_part.isdigit():
            days = int(d_part)
    parts = text.split(":")
    try:
        if len(parts) == 3:
            hrs, mins, secs = int(parts[0]), int(parts[1]), float(parts[2])
        elif len(parts) == 2:
            hrs, mins, secs = 0, int(parts[0]), float(parts[1])
        else:
            return 0
    except ValueError:
        return 0
    total_s = days * 86400 + hrs * 3600 + mins * 60 + secs
    return max(0, int(round(total_s * 1000)))


def _process_table_with_cpu() -> tuple[dict[int, tuple[int, int, str]], dict[int, int], dict[int, list[int]]]:
    rows: dict[int, tuple[int, int, str]] = {}
    cpu_by_pid: dict[int, int] = {}
    children: dict[int, list[int]] = {}
    if osutil.WINDOWS:
        return rows, cpu_by_pid, children
    try:
        out = subprocess.run(
            ["ps", "-A", "-o", "pid=,ppid=,pgid=,time=,command="],
            capture_output=True, text=True, timeout=1.5,
        ).stdout
    except (OSError, subprocess.TimeoutExpired):
        return rows, cpu_by_pid, children
    for line in out.splitlines():
        parts = line.split(None, 4)
        if len(parts) < 5 or not (parts[0].isdigit() and parts[1].isdigit() and parts[2].isdigit()):
            continue
        pid, ppid, pgid, cputime, cmd = int(parts[0]), int(parts[1]), int(parts[2]), parts[3], parts[4]
        rows[pid] = (ppid, pgid, cmd)
        cpu_by_pid[pid] = _parse_ps_time_ms(cputime)
        children.setdefault(ppid, []).append(pid)
    return rows, cpu_by_pid, children


def _foreground_tool_from_table(
    info: Mapping[str, Any] | Any,
    rows: Mapping[int, tuple[int, int, str]],
    cpu_by_pid: Mapping[int, int],
    children: Mapping[int, list[int]],
) -> dict[str, Any]:
    empty = {"tool_pid": 0, "cmd": "", "cpu_ms": 0}
    if info is None or not rows:
        return empty
    if isinstance(info, Mapping):
        root = info.get("pid")
        fg = info.get("foreground")
        fg_pid = fg.get("pid") if isinstance(fg, Mapping) else None
    else:
        root = getattr(info, "pid", None)
        fg_pid = getattr(info, "foreground_pid", None)
    if not root and not fg_pid:
        return empty
    start_pid = int(root or fg_pid)
    agent_pid, _ = _resolve_agent_root(start_pid, int(fg_pid) if fg_pid else None, rows, children, info)
    if agent_pid not in rows:
        return empty
    agent_pgid = rows[agent_pid][1]
    fg_child = 0
    fg_cmd = ""
    for child_pid in children.get(agent_pid, []):
        if child_pid not in rows:
            continue
        _, child_pgid, command = rows[child_pid]
        if not command.strip() or _BG_SIDECAR_RE.search(command):
            continue
        if agent_pgid > 0 and child_pgid > 0 and child_pgid != agent_pgid:
            continue
        fg_child = child_pid
        summary = _SHELL_WRAPPER_RE.sub("", command).strip()
        if summary.startswith(("'", '"')) and summary.endswith(summary[0]) and len(summary) >= 2:
            summary = summary[1:-1].strip()
        fg_cmd = osutil.clip(summary or command, 120)
    if not fg_child:
        return empty

    total_cpu = 0
    stack = [fg_child]
    seen: set[int] = set()
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        total_cpu += cpu_by_pid.get(cur, 0)
        stack.extend(children.get(cur, ()))
    return {"tool_pid": fg_child, "cmd": fg_cmd, "cpu_ms": total_cpu}


def foreground_tool_stat(info: Mapping[str, Any] | Any) -> dict[str, Any]:
    """Return `{"tool_pid": int, "cmd": str, "cpu_ms": int}` for an active foreground child command of an agent.

    Uses `ps` on POSIX (1.5s timeout); returns zeros on Windows or when no foreground tool process is active.
    """
    empty = {"tool_pid": 0, "cmd": "", "cpu_ms": 0}
    if info is None or osutil.WINDOWS:
        return empty
    if isinstance(info, Mapping):
        root = info.get("pid")
        fg = info.get("foreground")
        fg_pid = fg.get("pid") if isinstance(fg, Mapping) else None
    else:
        root = getattr(info, "pid", None)
        fg_pid = getattr(info, "foreground_pid", None)
    if not root and not fg_pid:
        return empty
    rows, cpu_by_pid, children = _process_table_with_cpu()
    return _foreground_tool_from_table(info, rows, cpu_by_pid, children)


def probe_process_activity(info: Mapping[str, Any] | Any) -> tuple[dict[str, Any], list[str]]:
    """Return `(foreground_tool_stat, background_work)` using a single `ps` snapshot on POSIX."""
    empty = {"tool_pid": 0, "cmd": "", "cpu_ms": 0}
    if info is None:
        return empty, []
    if osutil.WINDOWS:
        return empty, background_work(info)
    if isinstance(info, Mapping):
        root = info.get("pid")
        fg = info.get("foreground")
        fg_pid = fg.get("pid") if isinstance(fg, Mapping) else None
    else:
        root = getattr(info, "pid", None)
        fg_pid = getattr(info, "foreground_pid", None)
    if not root and not fg_pid:
        return empty, []
    rows, cpu_by_pid, children = _process_table_with_cpu()
    if not rows:
        return empty, []
    fg_stat = _foreground_tool_from_table(info, rows, cpu_by_pid, children)
    bg_cmds = [summary for _, summary in _background_candidates(info, rows, children)]
    return fg_stat, bg_cmds


_DEFAULT_BACKGROUND_WORK = background_work
_DEFAULT_FOREGROUND_TOOL_STAT = foreground_tool_stat


def is_descendant_of(
    pid: int,
    ancestor_pid: int,
    rows: Mapping[int, tuple[int, int, str]],
) -> bool:
    """True when `pid` descends from `ancestor_pid` in `rows` (or equals `ancestor_pid`)."""
    if pid <= 1 or ancestor_pid <= 1:
        return False
    cur = int(pid)
    seen: set[int] = set()
    for _ in range(128):
        if cur == ancestor_pid:
            return True
        if cur in seen or cur not in rows:
            return False
        seen.add(cur)
        ppid = rows[cur][0]
        if ppid <= 1 or ppid == cur:
            return False
        cur = ppid
    return False


def process_descendants(
    root_pid: int,
    *,
    rows: Mapping[int, tuple[int, int, str]] | None = None,
    children: Mapping[int, list[int]] | None = None,
    exclude_pids: Sequence[int] | set[int] | frozenset[int] = (),
) -> list[int]:
    """Return `root_pid` and all its descendant PIDs in leaves-first order, excluding `exclude_pids` and PID<=1."""
    if root_pid <= 1:
        return []
    if rows is None or children is None:
        rows, children = _process_table()
    if root_pid not in rows:
        return []
    excluded = {int(p) for p in exclude_pids if isinstance(p, int) and p > 0}
    excluded.add(os.getpid())
    order: list[int] = []
    seen: set[int] = set()

    def _visit(cur: int) -> None:
        if cur <= 1 or cur in seen or cur in excluded or cur not in rows:
            return
        seen.add(cur)
        for kid in children.get(cur, ()):
            _visit(kid)
        order.append(cur)

    _visit(int(root_pid))
    return order


def is_tool_alive(
    tool_pid: int,
    *,
    agent_pid: int | None = None,
    table_fn: Callable[[], tuple[dict[int, tuple[int, int, str]], dict[int, list[int]]]] | None = None,
) -> bool:
    """True while `tool_pid` is still live (and still descends from `agent_pid` if `agent_pid` is live)."""
    if tool_pid <= 1:
        return False
    rows, _ = (table_fn or _process_table)()
    if tool_pid not in rows:
        return False
    if agent_pid and agent_pid > 1 and agent_pid in rows:
        return is_descendant_of(tool_pid, int(agent_pid), rows)
    return True


def signal_foreground_tool(
    tool_pid: int,
    sig: int,
    *,
    agent_pid: int | None = None,
    kill_fn: Callable[[int, int], Any] | None = None,
    table_fn: Callable[[], tuple[dict[int, tuple[int, int, str]], dict[int, list[int]]]] | None = None,
) -> dict[str, Any]:
    """Send `sig` ONLY to `tool_pid` and its descendants — NEVER `-pgid` (`killpg`), because the foreground
    shell command shares the process group with the coordinator agent itself (§3.6 W4)."""
    if tool_pid <= 1 or tool_pid == os.getpid() or (agent_pid and int(tool_pid) == int(agent_pid)):
        return {"signaled": [], "root_alive": False}
    rows, children = (table_fn or _process_table)()
    if tool_pid not in rows:
        return {"signaled": [], "root_alive": False}
    if agent_pid and agent_pid > 1 and agent_pid in rows and not is_descendant_of(tool_pid, int(agent_pid), rows):
        return {"signaled": [], "root_alive": False}

    exclude = {os.getpid()}
    if agent_pid and agent_pid > 1:
        exclude.add(int(agent_pid))
    targets = process_descendants(tool_pid, rows=rows, children=children, exclude_pids=exclude)
    if not targets:
        return {"signaled": [], "root_alive": False}

    if osutil.WINDOWS:
        sigkill = getattr(signal, "SIGKILL", 9)
        sigterm = getattr(signal, "SIGTERM", 15)
        if sig in (sigkill, sigterm):
            with contextlib.suppress(OSError, subprocess.TimeoutExpired):
                subprocess.run(
                    ["taskkill", "/T", "/F", "/PID", str(int(tool_pid))],
                    capture_output=True, text=True, timeout=5,
                )
            return {"signaled": targets, "root_alive": True}

    sender = kill_fn or os.kill
    signaled: list[int] = []
    for pid in targets:
        if pid <= 1 or pid == os.getpid() or (agent_pid and pid == int(agent_pid)):
            continue
        try:
            sender(int(pid), int(sig))
            signaled.append(int(pid))
        except OSError:
            continue
    return {"signaled": signaled, "root_alive": True}


def interrupt_foreground_tool(
    tool_pid: int,
    *,
    agent_pid: int | None = None,
    clock: Any = None,
    sigterm_after_s: float = 5.0,
    sigkill_after_s: float = 5.0,
    kill_fn: Callable[[int, int], Any] | None = None,
    table_fn: Callable[[], tuple[dict[int, tuple[int, int, str]], dict[int, list[int]]]] | None = None,
) -> dict[str, Any]:
    """Escalate `SIGINT` -> 5s `SIGTERM` -> 5s `SIGKILL` against `tool_pid` subtree only."""
    stages: list[tuple[int, float]] = [
        (getattr(signal, "SIGINT", 2), max(0.0, float(sigterm_after_s))),
        (getattr(signal, "SIGTERM", 15), max(0.0, float(sigkill_after_s))),
        (getattr(signal, "SIGKILL", 9), 0.2),
    ]
    all_signaled: list[int] = []
    last_sig = 0
    sleep_fn = clock.sleep if (clock is not None and hasattr(clock, "sleep")) else time.sleep
    for sig, wait_s in stages:
        if not is_tool_alive(tool_pid, agent_pid=agent_pid, table_fn=table_fn):
            return {"alive": False, "last_signal": last_sig, "signaled": all_signaled}
        res = signal_foreground_tool(
            tool_pid, sig, agent_pid=agent_pid, kill_fn=kill_fn, table_fn=table_fn,
        )
        last_sig = int(sig)
        all_signaled.extend(res["signaled"])
        if wait_s > 0:
            sleep_fn(wait_s)
        if not is_tool_alive(tool_pid, agent_pid=agent_pid, table_fn=table_fn):
            return {"alive": False, "last_signal": last_sig, "signaled": all_signaled}
    return {
        "alive": is_tool_alive(tool_pid, agent_pid=agent_pid, table_fn=table_fn),
        "last_signal": last_sig,
        "signaled": all_signaled,
    }


def terminate_pid(
    pid: int,
    *,
    expected_substrings: Sequence[str] = (),
    kill_fn: Callable[[int, int], Any] | None = None,
    table_fn: Callable[[], tuple[dict[int, tuple[int, int, str]], dict[int, list[int]]]] | None = None,
) -> bool:
    """Terminate a single stale supervisor process (`pid > 1`) with `SIGTERM` (W7a).

    When `expected_substrings` is provided (POSIX), verifies that `pid` exists in the live process table
    and its command line contains all expected tokens before signaling, preventing PID-reuse false kills.
    """
    if pid <= 1 or pid == os.getpid():
        return False
    tokens = [str(tok).lower() for tok in expected_substrings if str(tok).strip()]
    if tokens and not osutil.WINDOWS:
        rows, _ = (table_fn or _process_table)()
        row = rows.get(int(pid))
        if row is None:
            return False
        cmd_low = str(row[2] or "").lower()
        if any(tok not in cmd_low for tok in tokens):
            return False
    sender = kill_fn or os.kill
    try:
        sender(int(pid), int(getattr(signal, "SIGTERM", 15)))
        return True
    except OSError:
        return False


def pid_is_zombie(pid: int) -> bool:
    """Return True on POSIX when `pid` is a zombie (`Z` state) waiting to be reaped."""
    if osutil.WINDOWS or not isinstance(pid, int) or isinstance(pid, bool) or pid <= 1:
        return False
    try:
        out = subprocess.run(
            ["ps", "-o", "stat=", "-p", str(pid)],
            capture_output=True, text=True, timeout=2,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    if out.returncode != 0:
        return False
    stat = (out.stdout or "").strip()
    return bool(stat) and stat[0].upper() == "Z"


_ENV_PRESENT_RE = re.compile(r"(?:^|\s)(?:PATH|HOME|USER|LOGNAME|SHELL|TERM|LANG|TMPDIR|PM_HOME|PWD)=")


def _parse_ps_eww_env_var(output: str, name: str) -> tuple[str, str | None]:
    """Parse an environment variable from POSIX `ps eww -o command= -p <pid>` output.

    Returns `("present", value)`, `("missing", None)` when env pairs are visibly present but `name` is absent,
    or `("unknown", None)` when the environment block could not be observed."""
    text = (output or "").strip()
    if not text or not name:
        return "unknown", None
    pat = re.compile(rf"(?:^|\s){re.escape(name)}=(\S*)")
    m = pat.search(text)
    if m is not None:
        return "present", m.group(1)
    if _ENV_PRESENT_RE.search(text):
        return "missing", None
    return "unknown", None


def process_env_var(pid: int, name: str) -> tuple[str, str | None]:
    """Read environment variable `name` of live process `pid` without modifying it.

    Returns `("present", value)`, `("missing", None)`, or `("unknown", None)` (Windows, dead PID, or unreadable)."""
    if osutil.WINDOWS or not isinstance(pid, int) or isinstance(pid, bool) or pid <= 1 or not name:
        return "unknown", None
    proc_env = Path(f"/proc/{pid}/environ")
    if proc_env.is_file():
        try:
            raw = proc_env.read_bytes()
        except OSError:
            raw = b""
        if raw:
            prefix = f"{name}=".encode("utf-8")
            for chunk in raw.split(b"\x00"):
                if chunk.startswith(prefix):
                    return "present", chunk[len(prefix):].decode("utf-8", errors="replace")
            return "missing", None
    try:
        res = subprocess.run(
            ["ps", "eww", "-o", "command=", "-p", str(pid)],
            capture_output=True, text=True, timeout=1.5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return "unknown", None
    if res.returncode != 0:
        return "unknown", None
    return _parse_ps_eww_env_var(res.stdout or "", name)


class Processes:
    """Port for launching detached `pm.py` subprocesses, computing code marks, and building clean environments."""

    def __init__(
        self,
        home: pmlib.home.Home,
        *,
        env: Mapping[str, str] | None = None,
        launcher_path: Path | None = None,
        python_executable: str | None = None,
    ) -> None:
        self.home = home
        self._env = env
        self._launcher = _keep_skill_symlink(Path(launcher_path)) if launcher_path is not None else _LAUNCHER
        self._python = python_executable or sys.executable

    @property
    def env(self) -> Mapping[str, str]:
        return os.environ if self._env is None else self._env

    def launcher(self) -> Path:
        return self._launcher

    def code_files(self) -> tuple[Path, ...]:
        scripts = self._launcher.parent
        package = scripts / "pmlib"
        pkg_files = (
            sorted(p for p in package.rglob("*.py")
                   if not {"__pycache__", "skill_data"}.intersection(p.relative_to(package).parts))
            if package.is_dir() else []
        )
        return (self._launcher, *sorted(scripts.glob("pm_*.py")), *pkg_files)

    def code_mark(self) -> list[tuple[str, int, int, int]] | None:
        scripts = self._launcher.parent
        marks = []
        for path in self.code_files():
            try:
                st = path.stat()
            except OSError:
                if path == self._launcher:
                    return None
                continue
            marks.append((path.relative_to(scripts).as_posix(), st.st_ino, st.st_size, st.st_mtime_ns))
        return marks

    def pm_argv(self, args: Sequence[str] = ()) -> list[str]:
        """Argv to launch `pm.py <args>` (or `python -m pmlib <args>` in standalone package installs)."""
        if self._launcher.is_file():
            return [self._python, str(self._launcher), *args]
        return [self._python, "-m", "pmlib", *args]

    def pm_script(self) -> str:
        return f"{osutil.python_command()} {osutil.shell_quote(self._launcher)}"

    def pm_command(self) -> str:
        if not self.env.get("PM_HOME"):
            return self.pm_script()
        if osutil.WINDOWS:
            return f"{self.pm_script()} --home {osutil.shell_quote(self.home.root)}"
        return f"PM_HOME={osutil.shell_quote(str(self.home.root))} {self.pm_script()}"

    def clean_session_env(self, extra: Mapping[str, str] | None = None) -> dict[str, str]:
        cleaned = {k: v for k, v in self.env.items() if k not in SESSION_ENV}
        if extra:
            cleaned.update(extra)
        return cleaned

    def background_work(self, info: Mapping[str, Any] | Any) -> list[str]:
        return background_work(info)

    def background_jobs(self, info: Mapping[str, Any] | Any, *, exclude_pids: Iterable[int] = ()) -> list[dict[str, Any]]:
        return background_jobs(info, exclude_pids=exclude_pids)

    def foreground_tool_stat(self, info: Mapping[str, Any] | Any) -> dict[str, Any]:
        return foreground_tool_stat(info)

    def probe_process_activity(self, info: Mapping[str, Any] | Any) -> tuple[dict[str, Any], list[str]]:
        """Query both foreground tool stats and background work in one `ps` call unless individually patched."""
        if (
            type(self).foreground_tool_stat is Processes.foreground_tool_stat
            and type(self).background_work is Processes.background_work
            and "foreground_tool_stat" not in self.__dict__
            and "background_work" not in self.__dict__
            and foreground_tool_stat is _DEFAULT_FOREGROUND_TOOL_STAT
            and background_work is _DEFAULT_BACKGROUND_WORK
        ):
            return probe_process_activity(info)
        return self.foreground_tool_stat(info), self.background_work(info)

    def signal_foreground_tool(
        self,
        tool_pid: int,
        sig: int,
        *,
        agent_pid: int | None = None,
    ) -> dict[str, Any]:
        return signal_foreground_tool(tool_pid, sig, agent_pid=agent_pid)

    def is_tool_alive(self, tool_pid: int, *, agent_pid: int | None = None) -> bool:
        return is_tool_alive(tool_pid, agent_pid=agent_pid)

    def terminate_pid(self, pid: int, *, expected_substrings: Sequence[str] = ()) -> bool:
        return terminate_pid(pid, expected_substrings=expected_substrings)

    def process_env_var(self, pid: int, name: str) -> tuple[str, str | None]:
        return process_env_var(pid, name)

    def spawn_detached(
        self,
        argv: Sequence[str],
        *,
        cwd: str | Path,
        env: Mapping[str, str],
        log: Path,
    ) -> subprocess.Popen[Any] | None:
        """Start a resident service in a session of its own (POSIX) or a new process group with no console (Windows),
        so no agent terminal is its controlling terminal; stdin is closed and output goes to `log`."""
        try:
            with open(log, "ab", buffering=0) as out:
                return subprocess.Popen(
                    list(argv),
                    stdin=subprocess.DEVNULL,
                    stdout=out,
                    stderr=subprocess.STDOUT,
                    env=dict(env),
                    cwd=str(cwd),
                    close_fds=True,
                    **osutil.own_group(background=True),
                )
        except OSError:
            return None

    def spawn_pm(
        self,
        args: Sequence[str],
        *,
        env: Mapping[str, str] | None = None,
        cwd: str | Path | None = None,
    ) -> subprocess.Popen[Any] | None:
        """Start `pm.py <args>` detached in a background process group; returns None if spawning fails."""
        try:
            return subprocess.Popen(
                [self._python, str(self._launcher), *args],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                env=dict(self.env) if env is None else dict(env),
                cwd=str(cwd) if cwd is not None else None,
                **osutil.own_group(background=True),
            )
        except OSError:
            return None

    def run(
        self,
        argv: Sequence[str],
        *,
        env: Mapping[str, str] | None = None,
        cwd: str | Path | None = None,
        timeout: float | None = None,
        input: str | None = None,
        capture_output: bool = True,
        text: bool = True,
    ) -> subprocess.CompletedProcess[Any]:
        return subprocess.run(
            list(argv),
            env=dict(self.env) if env is None else dict(env),
            cwd=str(cwd) if cwd is not None else None,
            timeout=timeout,
            input=input,
            capture_output=capture_output,
            text=text,
        )


def _load_hook_module(name: str) -> Any:
    """Return an already-imported upper-layer module, or load it lazily when `Context.from_env()` is called
    without importing `pmlib.cli` first (keeping Layer 1 free of static upward imports)."""
    mod = sys.modules.get(name)
    if mod is not None:
        return mod
    try:
        return importlib.import_module(name)
    except Exception:  # noqa: BLE001
        return None


def _default_claude_dir(env_map: Mapping[str, str]) -> Path:
    return Path(env_map.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude")


def _default_codex_dir(env_map: Mapping[str, str]) -> Path:
    return Path(env_map.get("CODEX_HOME") or Path.home() / ".codex")


def _default_agy_dir(env_map: Mapping[str, str]) -> Path:
    return Path(env_map.get("AGY_DATA_DIR") or Path.home() / ".gemini" / "antigravity-cli")


def _default_pi_sessions(env_map: Mapping[str, str]) -> Path:
    return Path(env_map.get("PI_CODING_AGENT_DIR") or Path.home() / ".pi" / "agent") / "sessions"


def build_context(
    home_option: str | Path | None = None,
    *,
    env: Mapping[str, str] | None = None,
    after_save: tuple[Any, ...] | None = None,
    seat_alive: Any = None,
    caller_projects: Any = None,
    candidate_pruner: Any = None,
    deliver_watchers: tuple[Any, ...] | None = None,
    deliver_holds: tuple[Any, ...] | None = None,
) -> context.Context:
    """Construct a fresh `Context` from `--home` / environment variables."""
    env_map = dict(os.environ if env is None else env)
    home_obj = pmlib.home.Home.from_env(home_option, env=env_map)
    store_obj = pmlib.store.FileStore(home_obj)
    cfg = pmlib.config.Config(home_obj)
    clk = context.SystemClock()
    procs_port = Processes(home_obj, env=env_map)
    hc_port = hc_mod.HcHost(cfg, clock=clk)
    tui_port = tui_mod.TuiHost()
    git_port = pmlib.gitrepo.GitRepo()
    hc_term = env_map.get("HC_TERMINAL_ID", "")
    pane = env_map.get("HERDR_PANE_ID", "") or (f"hc:{hc_term}" if hc_term else "")
    workspace = env_map.get("HERDR_WORKSPACE_ID", "")
    c_dir = _default_claude_dir(env_map)
    c_projects = c_dir / "projects"
    c_sessions = _default_codex_dir(env_map) / "sessions"
    a_dir = _default_agy_dir(env_map)
    p_sessions = _default_pi_sessions(env_map)
    h_docs = Path.home() / ".config" / "herdr-app"
    ctx = context.Context(
        home=home_obj,
        store=store_obj,
        config=cfg,
        clock=clk,
        out=context.StdOutput(),
        procs=procs_port,
        hc=hc_port,
        tui=tui_port,
        git=git_port,
        env=env_map,
        pane=pane,
        hc_terminal=hc_term,
        workspace=workspace,
        claude_dir=c_dir,
        claude_projects=c_projects,
        codex_sessions=c_sessions,
        agy_dir=a_dir,
        pi_sessions=p_sessions,
        herdr_docs=h_docs,
        after_save=tuple(after_save) if after_save is not None else (),
        seat_alive=seat_alive,
        caller_projects=caller_projects,
        candidate_pruner=candidate_pruner,
        deliver_watchers=tuple(deliver_watchers) if deliver_watchers is not None else (),
        deliver_holds=tuple(deliver_holds) if deliver_holds is not None else (),
    )
    ctx.agents = pmlib.agents.registry.AgentRegistry.from_context(ctx)
    caller_mod = _load_hook_module("pmlib.caller")
    if caller_mod is not None:
        ctx.caller = caller_mod.Caller(ctx)
        if ctx.caller_projects is None:
            ctx.caller_projects = ctx.caller.caller_projects
    if after_save is None:
        after_hooks: list[Any] = []
        board_mod = _load_hook_module("pmlib.ledger.board")
        if board_mod is not None:
            after_hooks.append(lambda: board_mod.Board(ctx).write())
        discord_mod = _load_hook_module("pmlib.discord")
        if discord_mod is not None:
            after_hooks.append(lambda: discord_mod.DiscordMirror(ctx).post_board())
        ctx.after_save = tuple(after_hooks)
    seat_mod = _load_hook_module("pmlib.manager.seat")
    if seat_alive is None and seat_mod is not None:
        ctx.seat_alive = lambda repo, rec, term=None: seat_mod.seat_alive(repo, rec, term, ctx=ctx)
    if candidate_pruner is None:
        cand_mod = _load_hook_module("pmlib.memory.candidates")
        if cand_mod is not None:
            ctx.candidate_pruner = lambda repo: cand_mod.MemoryCandidates(ctx, repo).prune()
    if deliver_watchers is None:
        helpers_watch_mod = _load_hook_module("pmlib.helpers.watch")
        deps_watch_mod = _load_hook_module("pmlib.events.deps_watch")
        agy_watch_mod = _load_hook_module("pmlib.events.agy_watch")
        dream_mod = _load_hook_module("pmlib.memory.dream")
        flywheel_ops_mod = _load_hook_module("pmlib.project.flywheel_ops")
        reports_mod = _load_hook_module("pmlib.reports")
        watchers: list[Any] = []
        if helpers_watch_mod is not None:
            watchers.append(context.DeliverWatcher(
                name="helpers",
                terminals=lambda repo: helpers_watch_mod.HelperWatcher(ctx).active_terminals(repo),
                look=lambda repo, stops, bases: helpers_watch_mod.HelperWatcher(ctx).look(repo, stops, bases),
            ))
        if deps_watch_mod is not None:
            watchers.append(context.DeliverWatcher(
                name="dependencies",
                look=lambda repo, stops, bases: deps_watch_mod.DependencyWatcher(ctx).look(repo, stops, bases),
            ))
        if agy_watch_mod is not None:
            agy = agy_watch_mod.AgyTranscriptWatcher(ctx)
            watchers.append(context.DeliverWatcher(
                name="agy-transcript",
                look=agy.look,
                watched_files=agy.watched_files,
            ))
        if dream_mod is not None:
            watchers.append(context.DeliverWatcher(
                name="dream",
                look=lambda repo, stops, bases: dream_mod.DreamWatcher(ctx).look(repo, stops, bases),
            ))
        if flywheel_ops_mod is not None:
            watchers.append(context.DeliverWatcher(
                name="flywheel",
                look=lambda repo, stops, bases: flywheel_ops_mod.FlywheelWatcher(ctx).look(repo, stops, bases),
            ))
        if reports_mod is not None:
            # Remote `<machine>/t7` workers' report outboxes, pulled by `seq` with idle backoff (phase 6a).
            watchers.append(context.DeliverWatcher(
                name="remote-reports",
                look=lambda repo, stops, bases: reports_mod.RemoteReportSync(ctx).look(repo, stops, bases),
            ))
        ctx.deliver_watchers = tuple(watchers)
    if deliver_holds is None and seat_mod is not None:
        ctx.deliver_holds = (lambda repo: seat_mod.next_session_ready(repo, ctx=ctx),)
    landing_mod = _load_hook_module("pmlib.landing")
    if landing_mod is not None:
        def _land_handoff(task_id: str, approval: Any, principal: Any) -> Any:
            # The supervisor acts in a context of its own: no terminal identity taken from this process's
            # environment (a drain started from a helper's or the PM's terminal inherits theirs).
            sup = build_context(str(home_obj.root), env=supervisor_env(env_map))
            return landing_mod.Landing(sup).handoff_to_helper(task_id, approval, principal=principal)
        ctx.land_handoff = _land_handoff

        def _auto_triage_approve(
            task_id: str,
            *,
            principal: Any,
            via: str = "auto",
            note: str = "",
            expected_status: str | None = None,
            expected_commit: str | None = None,
        ) -> Any:
            sup = build_context(str(home_obj.root), env=supervisor_env(env_map))
            req = landing_mod.ApproveRequest(
                id=task_id,
                via=via,
                note=note or None,
                auto_triage=True,
                expected_status=expected_status,
                expected_commit=expected_commit,
            )
            return landing_mod.Landing(sup).approve(req, principal=principal)
        ctx.auto_triage_approve = _auto_triage_approve
    land_mod = _load_hook_module("pmlib.review.land")
    if land_mod is not None:
        def _auto_triage_verify(task: Mapping[str, Any], *, worktree: str, timeout: float = 120.0) -> tuple[bool, bool, str]:
            checks = land_mod.verify_commands_for(
                ctx,
                task.get("repo") or "",
                project_slug_val=task.get("project_slug") or None,
                folder_alias=task.get("folder_alias") or None,
            )
            if not checks:
                return True, False, ""
            running: list[Any] = []
            failed = land_mod.run_checks(worktree, checks, float(timeout), running, env=ctx.env, tr=ctx.config.tr)
            if failed is None:
                return True, True, ""
            check, why, _out = failed
            return False, True, f"{check} ({why})"
        ctx.auto_triage_verify = _auto_triage_verify
    handover_mod = _load_hook_module("pmlib.manager.handover")
    if handover_mod is not None:
        ctx.compact_sync = lambda repo: handover_mod.handover_compact_text(repo, ctx=ctx)
    lifecycle_mod = _load_hook_module("pmlib.workers.lifecycle")
    if lifecycle_mod is not None:
        ctx.finished_worker_reaper = lambda project=None, *, candidates=None: lifecycle_mod.reap_finished_workers_for(
            ctx, project=project, candidates=candidates,
        )
    discord_alert_mod = _load_hook_module("pmlib.discord")
    if discord_alert_mod is not None:
        ctx.alert_sinks = (lambda slug, repo, alert: discord_alert_mod.DiscordMirror(ctx).alert_undelivered(
            slug, repo, alert),)
    return ctx


def supervisor_env(env: Mapping[str, str]) -> dict[str, str]:
    """`env` without what names a terminal or a helper session: the environment of the project supervisor's own
    actions (its identity is an explicit `Principal`, never a terminal id it pretends to be)."""
    return {k: v for k, v in env.items()
            if k not in ("HC_TERMINAL_ID", "HERDR_PANE_ID", "HERDR_WORKSPACE_ID") and not k.startswith("PM_HELPER_")}
