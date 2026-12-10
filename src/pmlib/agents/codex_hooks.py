"""Session-scoped Codex trust for verified worker hooks."""
from __future__ import annotations

import fnmatch
import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
import re
import shlex
import shutil
import sys

# This is the auto-approval policy. New installer hook types must be reviewed before joining it.
_DUDU_HOOKS = (
    ("SessionStart", "hook-session-start", 10),
    ("PreCompact", "hook-pre-compact", 10),
    ("PreToolUse", "hook-pre-tool", 10),
    ("UserPromptSubmit", "hook-turn", 15),
    ("Stop", "hook-turn", 15),
)
_TOOL_MATCHER = "*"


def _files(root, *, omit=()):
    """Walk installer-owned files, rejecting links inside the executable tree."""
    if root.is_symlink() or not root.is_dir():
        raise ValueError("invalid skill directory")
    for path in root.rglob("*"):
        rel = path.relative_to(root)
        if rel.parts[0] in omit or any(
            part in ("tests", "__pycache__", ".DS_Store") or fnmatch.fnmatch(part, "test_*.py")
            for part in rel.parts
        ):
            continue
        if path.is_symlink() or not (path.is_dir() or path.is_file()):
            raise ValueError("invalid skill file")
        if path.is_file():
            yield rel.as_posix(), path


def _fingerprint(files):
    digest = hashlib.sha256()
    size = 0
    for rel, path in sorted(files):
        data = path.read_bytes()
        digest.update(rel.encode() + b"\0%d\0" % len(data) + data)
        size += len(data)
    return {"size": size, "sha256": digest.hexdigest()}


def runtime_scripts_hash():
    """Hash the running pm.py and its scripts, independently of the target receipt."""
    package = Path(__file__).resolve().parents[1]
    scripts = package.parent
    if scripts.name == "scripts" and (scripts / "pm.py").is_file():
        files = _files(scripts)
    elif (package / "skill_data/scripts/pm.py").is_file():
        # A wheel distributes the same scripts across its data, package and sibling modules.
        bundled = dict(_files(package / "skill_data/scripts"))
        for name in ("pm_events.py", "pm_project.py", "pm_sessions.py", "pm_store.py"):
            bundled.setdefault(name, scripts / name)
        bundled.update(("pmlib/" + rel, path) for rel, path in _files(package, omit=("skill_data",)))
        files = bundled.items()
    else:
        return ""
    return _fingerprint(files)["sha256"]


def _read_object(path):
    try:
        if not path.is_symlink() and path.is_file():
            value = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(value, dict):
                return value
    except (ValueError, OSError, RecursionError):
        pass
    return {}


def _installed_copy_matches(skill, expected):
    if not isinstance(expected, dict) or not (skill / "scripts/pm.py").is_file():
        return False
    try:
        return _fingerprint(_files(skill)) == expected
    except (ValueError, OSError):
        return False


def _installation_reference(ledger, skill, policy):
    receipt = _read_object(ledger / "install/skill-codex.json")
    reference = {}
    pin = policy.get("trusted_scripts_sha256")
    if isinstance(pin, str) and re.fullmatch(r"[0-9a-fA-F]{64}", pin):
        reference["scripts"] = pin.lower()
    recorded = receipt.get("fingerprint")
    if (receipt.get("path") == str(skill) and isinstance(recorded, dict)
            and set(recorded) == {"size", "sha256"} and type(recorded["size"]) is int
            and isinstance(recorded["sha256"], str) and re.fullmatch(r"[0-9a-f]{64}", recorded["sha256"])):
        reference["skill"] = recorded
    return reference


def _codex_policy(ledger):
    policy = _read_object(ledger / "config.json").get("codex")
    return policy if isinstance(policy, dict) else {}


def _runtime_reference(skill, installed):
    target = skill / "scripts"
    runtime = Path(__file__).resolve().parents[2]
    if target.resolve() == runtime or (target.is_dir() and target.samefile(runtime)):
        # Even during a directory swap, the target path cannot attest to its own contents.
        return installed
    return {"scripts": runtime_scripts_hash()}


def dispatch_reference(ledger, env):
    skill = Path(env.get("CODEX_HOME") or Path.home() / ".codex") / "skills/pm"
    return _runtime_reference(skill, _installation_reference(ledger, skill, _codex_policy(ledger)))


def _verified_scripts(home, references):
    skill = home / "skills/pm"
    scripts = skill / "scripts"
    if ((home / "skills").is_symlink() or skill.is_symlink() or scripts.is_symlink()
            or not (scripts / "pm.py").is_file()):
        return False
    try:
        hashes = [ref["scripts"] for ref in references if ref.get("scripts")]
        if hashes and _fingerprint(_files(scripts))["sha256"] in hashes:
            return True
        receipts = [ref["skill"] for ref in references if isinstance(ref.get("skill"), dict)]
        return any(_installed_copy_matches(skill, expected) for expected in receipts)
    except (ValueError, OSError):
        return False


def _command_prefixes(home, default):
    script = home / "skills/pm/scripts/pm.py"
    # Generate exact installer spellings for this path. Never parse a shell command as argv.
    paths = {script, home.resolve() / "skills/pm/scripts/pm.py"}
    if os.name == "nt":
        python = "py -3" if shutil.which("py") else PureWindowsPath(sys.executable).as_posix()
        if python != "py -3" and " " in python:
            python = f'"{python}"'
        return {f'{python} "{PureWindowsPath(path).as_posix()}"' for path in paths}
    prefixes = {f"python3 {shlex.quote(str(path))}" for path in paths}
    if home.resolve() == default.resolve():
        prefixes.add("python3 ~/.codex/skills/pm/scripts/pm.py")
    return prefixes


def _compact(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def worker_hook_args(ctx, kind, cwd, repo):
    """Supply only exact user hooks.json identities. Codex decides whether anything else needs review."""
    if kind != "codex" or not cwd:
        return []
    env = ctx.env
    if not env.get("CODEX_HOME") and getattr(ctx, "codex_sessions", None) is not None:
        env = {**env, "CODEX_HOME": str(Path(ctx.codex_sessions).parent)}
    return installed_hook_args(ctx.home.root, env, cwd, repo)


def inject_codex_hook_args(ctx, kind, argv, cwd, repo):
    """Attach fresh session-scoped Codex hook trust flags after `argv[0]` (idempotent across restarts)."""
    out = list(argv)
    if kind != "codex" or not out:
        return out
    cleaned = [out[0]]
    i = 1
    while i < len(out):
        if out[i] == "-c" and i + 1 < len(out) and str(out[i + 1]).startswith("hooks.state="):
            i += 2
            continue
        cleaned.append(out[i])
        i += 1
    flags = worker_hook_args(ctx, kind, cwd, repo)
    if flags:
        cleaned[1:1] = flags
    return cleaned


def installed_hook_args(ledger, env, cwd, repo, reference=None):
    default = Path.home() / ".codex"
    home = Path(env.get("CODEX_HOME") or default)
    source = home / "hooks.json"
    try:
        if not home.is_absolute() or home.is_symlink() or source.is_symlink() or not source.is_file():
            return []
        hooks = _read_object(source).get("hooks")
        if not isinstance(hooks, dict) or not hooks:
            return []
        config = _codex_policy(ledger)
        skill = home / "skills/pm"
        local = _installation_reference(ledger, skill, config)
        if reference is None:
            reference = _runtime_reference(skill, local)
        references = (local, reference) if isinstance(reference, dict) and reference != local else (local,)
        intact = _verified_scripts(home, references)
        policy = config.get("trusted_user_hooks")
        # Keys include the absolute user source. Codex reviews each project source independently.
        return _session_flags(source.resolve(), _command_prefixes(home, default), hooks, intact,
                              policy if isinstance(policy, dict) else {})
    except (OSError, ValueError, TypeError, RecursionError):
        return []


def _builtin_declarations(prefix):
    for event, action, timeout in _DUDU_HOOKS:
        handler = {"type": "command", "command": f"{prefix} {action}", "timeout": timeout}
        group = {"hooks": [handler]}
        if event == "PreToolUse":
            group["matcher"] = _TOOL_MATCHER
        if event == "Stop":
            handler["async"] = True
        yield event, _compact(group)


def _normalized_group(group):
    if isinstance(group, dict) and group.get("matcher", "") is None:
        return {key: value for key, value in group.items() if key != "matcher"}
    return group


def trust_entry(source, event, group, index=0, slot=0):
    handler, = group["hooks"]
    normalized = {"event_name": event, **_normalized_group(group),
                  "hooks": [{"async": False, "timeout": 600, **handler}]}
    digest = "sha256:" + hashlib.sha256(_compact(normalized).encode()).hexdigest()
    return json.dumps(f"{source}:{event}:{index}:{slot}", ensure_ascii=False), digest


def _declarations(hooks):
    for event, groups in hooks.items():
        if not re.fullmatch(r"[A-Z][A-Za-z]*", event) or not isinstance(groups, list):
            continue
        label = re.sub(r"(?<!^)([A-Z])", r"_\1", event).lower()
        for index, group in enumerate(groups):
            if not isinstance(group, dict) or group.keys() - {"hooks", "matcher"}:
                continue
            handlers = group.get("hooks")
            if not isinstance(handlers, list):
                continue
            # Match each handler with its own event and matcher, even in a shared group.
            for slot, handler in enumerate(handlers):
                if (not isinstance(handler, dict) or handler.get("type") != "command"
                        or not isinstance(handler.get("command"), str)):
                    continue
                yield event, label, index, slot, {**_normalized_group(group), "hooks": [handler]}


def _session_flags(source, prefixes, hooks, intact, policy):
    owned = {entry for prefix in prefixes for entry in _builtin_declarations(prefix)}
    script_commands = tuple(prefix + " " for prefix in prefixes)
    allowed = {(event, _compact(_normalized_group(group))) for event, groups in policy.items()
               if isinstance(groups, list) for group in groups}
    entries = []
    for event, label, index, slot, declaration in _declarations(hooks):
        entry = event, _compact(declaration)
        if entry not in owned and entry not in allowed:
            continue
        handler, = declaration["hooks"]
        key, value = trust_entry(source, label, declaration, index, slot)
        if not intact and handler["command"].startswith(script_commands):
            value = "requires-manual-review"
        entries.append(f"{key}={{trusted_hash={json.dumps(value)}}}")
    return ["-c", "hooks.state={" + ",".join(entries) + "}"] if entries else []


if __name__ == "__main__":
    # RemoteWorkspace sends an independently obtained reference over its transport.
    legacy = Path.home() / ".claude/pm"
    ledger = Path(os.environ.get("PM_HOME") or (legacy if legacy.exists() else Path.home() / ".dudu"))
    reference = json.loads(sys.argv[3]) if len(sys.argv) > 3 else None
    json.dump(installed_hook_args(ledger, os.environ, *sys.argv[1:3], reference), sys.stdout)
