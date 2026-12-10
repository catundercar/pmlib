"""Shell operations a registered PM can perform while coordinating a project."""
from __future__ import annotations

from pathlib import Path
import re
import shlex
import sys

from ..osutil import WINDOWS, file_text
from ..procs import launcher

# Keep quoted text together: a worker brief can contain entire shell programs.
# Match operators before decoding words so a quoted '&' remains an argument.
_PART = re.compile(
    r"""(?P<discard>(?:[12]?>[ \t]*/dev/null|2>&1)(?=$|[\s;&|]))|"""
    r"""(?P<word>(?:'[^']*'|"(?:\\[\s\S]|[^"\\])*"|\\[\s\S]|[^\s'"\\;&|()<>`])+)|"""
    r"""(?P<separator>\n|&&|\|\||[;|])|(?P<space>[^\S\n]+)|(?P<other>.)"""
)
_READ = frozenset("""
    basename cat cd cut date df diff dirname du echo false file grep head id jq ls lsof pgrep printf
    ps pwd readlink realpath rg stat sw_vers tail test tr true uname uptime wc which who whoami [
""".split())
_GIT_READ = frozenset("status diff log show rev-parse ls-files ls-tree cat-file diff-tree "
                      "diff-index merge-base describe for-each-ref show-ref shortlog".split())
_AGY_SEARCH_TOOLS = frozenset({"grep", "egrep", "fgrep", "rg", "find", "diff"})
_AGY_REMOTE_TOOLS = frozenset({"ssh", "scp", "rsync", "sshpass", "curl", "wget"})
_AGY_GIT_COORD = frozenset({"status", "rev-parse"})
_GIT_DIFF_STAT_FLAGS = frozenset({"--stat", "--shortstat", "--name-only", "--name-status", "--numstat"})
_ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_SERVICE_READ = {
    "monit": {"status", "summary", "report"},
    "systemctl": {"status", "show", "is-active", "is-enabled", "list-units", "list-unit-files"},
    "docker": {"ps", "inspect", "logs", "version", "info", "images"},
}
_SYSTEM_BIN = {"/bin", "/sbin", "/usr/bin", "/usr/sbin", "/usr/local/bin", "/usr/local/sbin",
               "/opt/homebrew/bin", "/opt/homebrew/sbin"}


def _program_name(program):
    directory, slash, name = program.rpartition("/")
    if not slash or directory in _SYSTEM_BIN:
        return name
    if name == "pm.py":
        if program == launcher().as_posix() or any(
            program == (Path.home() / agent / "skills/pm/scripts/pm.py").as_posix() for agent in (".claude", ".codex")
        ):
            return name
    if WINDOWS and program == Path(sys.executable).as_posix():
        return "python.exe"
    return None


def _is_brief_resend(command, sent_dir):
    # Match the entire recovery command printed by workers/service.py. Re-render the
    # argument with the producer's quoting so no other shell expression is admitted.
    match = re.fullmatch(r'hc send [\w][\w.:/-]* ("\$\(cat (.+)\)")', command)
    if not match:
        return False
    try:
        path_arg, = shlex.split(match[2])
    except ValueError:
        return False
    path = Path(path_arg)
    if WINDOWS and not re.fullmatch(r"[\w .:/-]+", path_arg):
        return False
    return path.parent == sent_dir and path.suffix == ".md" and file_text(path) == match[1]


def _shell_words_reason(words, *, nested=False, background=False, strict_investigation=False):
    if not words:
        return None
    while words and (words[0] in {"command", "exec", "env"} or words[0].startswith("PM_HOME=")):
        words = words[1:]
    if not words:
        return "execution"
    if strict_investigation and _ENV_ASSIGN_RE.match(words[0]):
        # Classify env-prefixed remote/search commands (e.g. SSHPASS=... sshpass -e ssh ...) clearly as investigate,
        # while still denying any other env-prefixed command as execution.
        rest = list(words)
        while rest and (_ENV_ASSIGN_RE.match(rest[0]) or rest[0] in {"command", "exec", "env"}):
            rest = rest[1:]
        if rest:
            rname = _program_name(rest[0])
            if rname in _AGY_REMOTE_TOOLS or rname in _AGY_SEARCH_TOOLS:
                return "investigate"
        return "execution"
    head, *args = words
    name = _program_name(head)
    if name in {"python", "python3", "python.exe", "py"}:
        script = args[1:] if args[:1] in (["-3"], ["-B"]) else args
        if script and _program_name(script[0]) == "pm.py":
            name, args = "pm.py", script[1:]
    if name in {"pm.py", "hc"}:
        if name == "pm.py" and args[:1] == ["--home"]:
            args = args[2:]
        if name == "hc" and args[:1] == ["--json"]:
            args = args[1:]
        if name == "hc" and args[:1] == ["events"] and args[1:] not in (["-h"], ["--help"]):
            return "wait"
        if (name == "hc" and args[:1] == ["wait"]) or args[:2] == ["helper", "wait"]:
            return "wait"
        if name == "pm.py" and args[:1] == ["watch"]:
            return None if background else "wait"
        if args[:1] in (["send"], ["update"]) and "--wait" in args:
            return "wait"
        if name == "pm.py" and args[:1] == ["land"] and "--delegate" not in args:
            return "pm_land"
        if name == "pm.py" and args[:2] == ["service", "start"]:
            return "execution"  # Starting a service runs its command: that belongs to a worker, as other execution.
        return None
    if name in {"sleep", "wait", "watch", "while", "until", "for", "read"}:
        return "wait"
    if name in {"nohup", "disown", "setsid"}:
        return "background"
    if name == "lsof":
        for arg in args:
            if arg == "--":
                break
            # No-argument flags may be bundled before the repeat option (-nPr2).
            # Text attached to an option like -c is a selector, not a flag group.
            if re.match(r"^[+-][?abfghlLMnNoOPRsStTUvVwXx]*r", arg):
                return "wait"
    if name in {"tail", "journalctl", "docker"} and any(
        a.startswith("--follow") or re.fullmatch(r"-[a-zA-Z]*[fF][a-zA-Z]*", a) for a in args
    ):
        return "wait"
    if name == "ssh":
        if strict_investigation:
            return "investigate"
        # A remote command is interpreted by a second shell, even if locally quoted.
        # Accept a simple inspection, leaving connection setup and interactive shells to workers.
        if not nested and len(args) >= 2 and not args[0].startswith("-"):
            return shell_reason(" ".join(args[1:]), nested=True) or "ssh_read"
        return "execution"
    if strict_investigation and name in _AGY_REMOTE_TOOLS:
        return "investigate"
    if name == "git":
        while args and args[0] in {"-C", "--no-pager"}:
            args = args[2:] if args[0] == "-C" else args[1:]
        if strict_investigation:
            if args and args[0] in _AGY_GIT_COORD and not any(
                a.startswith(("--output=", "--ext-diff", "--textconv", "--filters")) or a == "--output" for a in args
            ):
                return None
            if args in (["branch"], ["branch", "--list"], ["branch", "--show-current"], ["worktree", "list"],
                        ["worktree", "list", "--porcelain"], ["remote", "-v"]):
                return None
            if (args and args[0] == "diff"
                    and any(a in _GIT_DIFF_STAT_FLAGS for a in args[1:])
                    and not any(
                        a in {"-p", "--patch", "--output"}
                        or a.startswith(("--output=", "--ext-diff", "--textconv", "--filters"))
                        for a in args[1:]
                    )):
                return None
            if args and args[0] in (_GIT_READ | {"grep", "blame"}):
                return "investigate"
            return "execution"
        if args and args[0] in _GIT_READ and not any(
            a.startswith(("--output=", "--ext-diff", "--textconv", "--filters")) or a == "--output" for a in args
        ):
            return None
        if args in (["branch"], ["branch", "--list"], ["branch", "--show-current"], ["worktree", "list"],
                    ["worktree", "list", "--porcelain"], ["remote", "-v"]):
            return None
        return "execution"
    if strict_investigation and name in _AGY_SEARCH_TOOLS:
        return "investigate"
    if name == "service":
        return None if len(args) == 2 and args[-1] == "status" else "execution"
    if name in _SERVICE_READ:
        # Skip only switches known not to consume a value: the first positional
        # argument after an arbitrary option may be its value, not the operation.
        while args and args[0] in {"--user", "--system", "--no-pager", "--full", "--plain"}:
            args = args[1:]
        if name == "docker" and args[:1] in (["compose"], ["container"]):
            args = args[1:]
        return None if args and args[0] in _SERVICE_READ[name] else "execution"
    if name == "sed":
        # Address/range print expressions cover line inspection without sed's write/exec commands.
        return None if len(args) >= 2 and args[0] == "-n" and re.fullmatch(r"[\d,$;p\s]+", args[1]) and not any(
            arg.startswith("-") for arg in args[2:]) else "execution"
    if name == "find":
        return "execution" if set(args) & {"-exec", "-execdir", "-ok", "-okdir", "-delete", "-fprint",
                                           "-fprint0", "-fprintf", "-fls"} else None
    if name == "sort":
        return "execution" if any(a.startswith(("-o", "--output", "--compress-program")) for a in args) else None
    if name == "rg" and any(a == "--pre" or a.startswith("--pre=") for a in args):
        return "execution"
    if name == "uniq":
        return None if len(args) <= 1 else "execution"
    if name == "journalctl" and any(a.startswith(("--vacuum", "--rotate", "--flush", "--sync", "--setup-keys"))
                                    for a in args):
        return "execution"
    if name == "date" and any(a.startswith(("-s", "--set")) or re.fullmatch(r"\d{8,14}", a) for a in args):
        return "execution"
    if name == "file" and any(a in {"-C", "--compile"} for a in args):
        return "execution"
    if name in _READ or name == "journalctl":
        return None
    # setup.py's status and dry run are existing read-only installer checks.
    if name in {"python", "python3"} and len(args) == 2 and _program_name(args[0]) == "setup.py":
        if args[1] in {"--status", "--dry-run"}:
            return None
    return "execution"


def _words_is_coordination(words) -> bool:
    """Return True when a single command segment is `pm.py`, `hc`, or a leading `cd`."""
    if not words:
        return False
    cur = list(words)
    while cur and (cur[0] in {"command", "exec", "env"} or cur[0].startswith("PM_HOME=")):
        cur = cur[1:]
    if not cur:
        return False
    head, *args = cur
    name = _program_name(head)
    if name in {"python", "python3", "python.exe", "py"}:
        script = args[1:] if args[:1] in (["-3"], ["-B"]) else args
        if script and _program_name(script[0]) == "pm.py":
            return True
        return False
    return name in {"pm.py", "hc"}


def is_pm_coordination_command(command, *, sent_dir=None) -> bool:
    """Return True when `command` consists solely of allowed PM coordination commands (`pm.py` / `hc`, optional `cd`)."""
    if isinstance(command, list) and command and all(isinstance(arg, str) for arg in command):
        if _program_name(command[0]) in {"sh", "bash", "zsh", "dash"} and len(command) == 3 and (
            command[1] in {"-c", "-lc"}
        ):
            return is_pm_coordination_command(command[2], sent_dir=sent_dir)
        return _shell_words_reason(command) is None and _words_is_coordination(command)
    if not isinstance(command, str) or not command.strip():
        return False
    if sent_dir is not None and _is_brief_resend(command.strip(), sent_dir):
        return True
    if shell_reason(command, sent_dir=sent_dir) is not None:
        return False
    cleaned = re.sub(r"\$\(git[ \t]+rev-parse[ \t]+(?:--short[ \t]+)?HEAD\)", "revision", command)
    segments = []
    words = []
    for match in _PART.finditer(cleaned):
        kind, value = match.lastgroup, match.group()
        if kind == "word":
            word, = shlex.split(value)
            if value.startswith("~/"):
                word = Path.home().as_posix() + word[1:]
            words.append(word)
        elif kind == "separator":
            if words:
                segments.append(words)
                words = []
        elif kind == "other":
            return False
    if words:
        segments.append(words)
    if not segments:
        return False
    has_coord = False
    for seg in segments:
        if _words_is_coordination(seg):
            has_coord = True
        elif seg[0] == "cd":
            continue
        else:
            return False
    return has_coord


def shell_reason(command, *, nested=False, background=False, sent_dir=None, strict_investigation=False):
    """Inspect commands independently across pipelines and lists. Unknown execution goes to a worker."""
    if isinstance(command, list) and command and all(isinstance(arg, str) for arg in command):
        if _program_name(command[0]) in {"sh", "bash", "zsh", "dash"} and len(command) == 3 and (
            command[1] in {"-c", "-lc"}
        ):
            return shell_reason(
                command[2], background=background, sent_dir=sent_dir, strict_investigation=strict_investigation
            )
        return _shell_words_reason(command, background=background, strict_investigation=strict_investigation)
    if not isinstance(command, str) or not command.strip():
        return "execution"
    if sent_dir is not None and _is_brief_resend(command.strip(), sent_dir):
        return None
    # Dispatch/update commands often take the current revision as an argument.
    # It has a predictable value. Keep other shell substitutions out of the read-only subset.
    command = re.sub(r"\$\(git[ \t]+rev-parse[ \t]+(?:--short[ \t]+)?HEAD\)", "revision", command)
    words = []
    advisory = None
    for match in _PART.finditer(command):
        kind, value = match.lastgroup, match.group()
        if kind == "word":
            # Single quotes and backslash escapes make substitution markers literal.
            expandable = re.findall(r"""'[^']*'|"((?:\\[\s\S]|[^"\\])*)"|\\[\s\S]""", value)
            if any(re.search(r"\$\(|`", re.sub(r"\\[\s\S]", "", part)) for part in expandable):
                return "execution"
            word, = shlex.split(value)
            if value.startswith("~/"):  # An unquoted leading tilde names the installed coordinator.
                word = Path.home().as_posix() + word[1:]
            words.append(word)
        elif kind == "separator":
            reason = _shell_words_reason(
                words, nested=nested, background=background, strict_investigation=strict_investigation
            )
            if reason in {"pm_land", "ssh_read"}:
                advisory = reason
            elif reason:
                return reason
            words = []
        elif kind == "other":
            return "background" if value == "&" else "execution"
    return _shell_words_reason(
        words, nested=nested, background=background, strict_investigation=strict_investigation
    ) or advisory
