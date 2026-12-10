"""Session-scoped Codex trust for hook declarations produced by the Dudu installer."""
from __future__ import annotations

import fnmatch
import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
import shlex
import shutil
import sys

# This is the auto-approval policy. New installer hook types must be reviewed before joining it.
_DUDU_HOOKS = (
    ("session_start", "SessionStart", "hook-session-start", 10),
    ("pre_compact", "PreCompact", "hook-pre-compact", 10),
    ("pre_tool_use", "PreToolUse", "hook-pre-tool", 10),
    ("user_prompt_submit", "UserPromptSubmit", "hook-turn", 15),
    ("stop", "Stop", "hook-turn", 15),
)
_TOOL_MATCHER = "request_user_input|ask_user|AskUserQuestion|Bash|shell|local_shell_call|apply_patch|write_file|edit_file|Edit|Write"


def _installed_copy_matches(skill, expected):
    """Reproduce setup.fingerprint's receipt, refusing links inside the executable tree."""
    if not isinstance(expected, dict) or skill.is_symlink() or not (skill / "scripts/pm.py").is_file():
        return False
    digest = hashlib.sha256()
    size = 0
    for path in sorted(skill.rglob("*"), key=lambda p: p.relative_to(skill).as_posix()):
        rel = path.relative_to(skill)
        if any(part in ("tests", "__pycache__", ".DS_Store") or fnmatch.fnmatch(part, "test_*.py")
               for part in rel.parts):
            continue
        if path.is_symlink():
            return False
        if path.is_dir():
            continue
        if not path.is_file():
            return False
        data = path.read_bytes()
        digest.update(rel.as_posix().encode() + b"\0%d\0" % len(data) + data)
        size += len(data)
    return expected == {"size": size, "sha256": digest.hexdigest()}


def _command_prefix(home, default):
    script = home / "skills/pm/scripts/pm.py"
    if os.name == "nt":
        python = "py -3" if shutil.which("py") else PureWindowsPath(sys.executable).as_posix()
        if python != "py -3" and " " in python:
            python = f'"{python}"'
        return f'{python} "{PureWindowsPath(script).as_posix()}"'
    path = "~/.codex/skills/pm/scripts/pm.py" if home == default else shlex.quote(str(script))
    return f"python3 {path}"


def _compact(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def worker_hook_args(ctx, kind, cwd, repo):
    """Supply only exact user hooks.json identities. Codex decides whether anything else needs review."""
    if kind != "codex" or not cwd:
        return []
    return installed_hook_args(ctx.home.root, ctx.env, cwd, repo)


def installed_hook_args(ledger, env, cwd, repo):
    default = Path.home() / ".codex"
    home = Path(env.get("CODEX_HOME") or default)
    skill = home / "skills/pm"
    source = home / "hooks.json"
    receipt = ledger / "install/skill-codex.json"
    try:
        # A project can add a second hook source, including from the main checkout of a worktree.
        project_hooks = any(os.path.lexists(Path(path) / ".codex/hooks.json") for path in (cwd, repo) if path)
        if (not home.is_absolute() or source.is_symlink() or receipt.is_symlink()
                or not source.is_file() or not receipt.is_file()):
            return []
        record = json.loads(receipt.read_text(encoding="utf-8"))
        if not isinstance(record, dict) or record.get("path") != str(skill):
            return []
        hooks = json.loads(source.read_text(encoding="utf-8"))["hooks"]
        if not isinstance(hooks, dict):
            return []
        # A matching command string alone says nothing about the Python it would run.
        expected = record.get("fingerprint")
        intact = not (home / "skills").is_symlink() and _installed_copy_matches(skill, expected)
        if intact and project_hooks:
            return []
        return _session_flags(home, default, hooks, intact)
    except (OSError, ValueError, TypeError, KeyError, RecursionError):
        return []


def _session_flags(home, default, hooks, intact):
    prefix = _command_prefix(home, default)
    entries = []
    for label, event, action, timeout in _DUDU_HOOKS:
        handler = {"type": "command", "command": f"{prefix} {action}", "timeout": timeout}
        expected = {"hooks": [handler]}
        if event == "PreToolUse":
            expected["matcher"] = _TOOL_MATCHER
        if event == "Stop":
            handler["async"] = True
        # Codex 0.171 hashes a sorted JSON encoding of the normalized declaration.
        # It supplies async=false when omitted. The index is part of the key, not the digest.
        normalized = {"event_name": label, **expected, "hooks": [{"async": False, **expected["hooks"][0]}]}
        digest = "sha256:" + hashlib.sha256(_compact(normalized).encode()).hexdigest()
        for index, group in enumerate(hooks.get(event, [])):
            if _compact(group) != _compact(expected):
                continue
            key = f"{home / 'hooks.json'}:{label}:{index}:0"
            # Invalidate any earlier saved approval if the installed Python package changed.
            value = digest if intact else "requires-manual-review"
            entries.append(f"{json.dumps(key, ensure_ascii=False)}={{trusted_hash={json.dumps(value)}}}")
    return ["-c", "hooks.state={" + ",".join(entries) + "}"] if entries else []


if __name__ == "__main__":
    # RemoteWorkspace runs this standard-library module with python -I on the target host.
    legacy = Path.home() / ".claude/pm"
    ledger = Path(os.environ.get("PM_HOME") or (legacy if legacy.exists() else Path.home() / ".dudu"))
    json.dump(installed_hook_args(ledger, os.environ, *sys.argv[1:]), sys.stdout)
