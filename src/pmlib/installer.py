#!/usr/bin/env python3
"""Install the bundled PM skill and its hooks for your coding agents; --status never writes files. Layer 4."""
from __future__ import annotations

import argparse
import copy
import ctypes
from dataclasses import dataclass
import datetime
import fnmatch
import hashlib
import importlib.util
import json
import os
from pathlib import Path, PureWindowsPath
import secrets
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Sequence

# Where each coding agent keeps its skills and hooks: label, environment variable that moves its home,
# default home under ~, and the hooks file inside that home (None: the agent has no hooks).
AGENTS = {
    "claude": ("Claude Code", "CLAUDE_HOME", ".claude", "settings.json"),
    "codex": ("Codex", "CODEX_HOME", ".codex", "hooks.json"),
    "pi": ("pi", "PI_CODING_AGENT_DIR", ".pi/agent", None),
    "agy": ("Agy", None, ".gemini/config", "hooks.json"),
}
# Every agent with hooks gets all five. SessionStart syncs the ledger after compaction; PreCompact outputs
# PM preservation rules (Claude Code & Codex); PreToolUse redirects PM interactive question tools to ledger
# question cards; hook-turn logs conversation turns (UserPromptSubmit output is added to the session's
# context, so only Stop runs asynchronously).
HOOKS = [
    ("SessionStart", "hook-session-start", 10),
    ("PreCompact", "hook-pre-compact", 10),
    ("PreToolUse", "hook-pre-tool", 10),
    ("UserPromptSubmit", "hook-turn", 15),
    ("Stop", "hook-turn", 15),
]
PRE_TOOL_MATCHERS = {
    "claude": "*",
    "codex": "*",
}
SCRIPT = "skills/pm/scripts/pm.py"
WINDOWS = os.name == "nt"

# Sibling compatibility modules installed alongside `pmlib/` inside `<skill>/scripts/`.
SIBLING_MODULES = ("pm_store.py", "pm_project.py", "pm_sessions.py", "pm_events.py")

# What the skill install leaves out of the bundled skill/ or pmlib package, as fnmatch patterns matched against
# every part of a path: skill_data (unpacked at the root of the staged skill), test files and test folders,
# bytecode, Python's cache and Finder's file.
SKILL_EXCLUDED = ("skill_data", "test_*.py", "tests", "__pycache__", "*.pyc", "*.pyo", ".DS_Store")


@dataclass
class SetupArgs:
    """Typed options container for programmatic `Setup(...)` construction (e.g. RPC `setup_status`)."""

    agents: list[str] | None = None
    dry_run: bool = False
    uninstall: bool = False
    status: bool = False
    claude_home: str | None = None
    codex_home: str | None = None
    pi_home: str | None = None


def make_status_args(
    *,
    claude_home: str | None = None,
    codex_home: str | None = None,
    pi_home: str | None = None,
) -> SetupArgs:
    return SetupArgs(
        status=True,
        claude_home=claude_home,
        codex_home=codex_home,
        pi_home=pi_home,
    )


def python_command() -> str:
    """How a command line names a Python 3 that runs pm.py (a copy of pm.py's): python3 on macOS and Linux; on
    Windows the py launcher, else the Python running this setup (python3 there may be the Microsoft Store stub)."""
    if not WINDOWS:
        return "python3"
    if shutil.which("py"):
        return "py -3"
    exe = PureWindowsPath(sys.executable).as_posix()
    return f'"{exe}"' if " " in exe else exe


def restore_windows_acl(path: Path | str, recursive: bool = False) -> bool:
    """On Windows, reset path's NTFS DACL so it inherits permissions from its parent directory.
    Prevents elevated OpenSSH installs (running as Administrators) from leaving restricted ACLs that
    block non-elevated desktop apps such as herdr-app.exe with os error 5 (Access is denied)."""
    if sys.platform != "win32":
        return False
    target = Path(path)
    if not target.exists():
        return False
    cmd = ["icacls", str(target), "/reset"]
    if recursive:
        cmd.append("/T")
    cmd.append("/Q")
    try:
        result = subprocess.run(cmd, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return result.returncode == 0
    except OSError:
        return False


def _create_temp_file(parent: Path, prefix: str) -> tuple[Path, Any]:
    """Create a unique temporary file in parent. On Windows, avoid tempfile's restricted DACL
    so the file inherits its parent directory's NTFS ACL."""
    if sys.platform == "win32":
        for _ in range(64):
            candidate = parent / f"{prefix}{secrets.token_hex(8)}.tmp"
            try:
                stream = open(candidate, "x", encoding="utf-8")
                return candidate, stream
            except FileExistsError:
                continue
        raise FileExistsError(f"could not create temporary file in {parent}")
    stream = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=parent, prefix=prefix, delete=False)
    return Path(stream.name), stream


def _make_staging_dir(stage_dir: Path, prefix: str) -> Path:
    """Create a unique staging directory in stage_dir. On Windows, use normal os.mkdir instead of
    tempfile.mkdtemp (which applies a 0o700 protected DACL that strips inherited user permissions
    under elevated OpenSSH sessions)."""
    if sys.platform == "win32":
        for _ in range(64):
            candidate = stage_dir / f"{prefix}{secrets.token_hex(6)}"
            try:
                os.mkdir(candidate)
                return candidate
            except FileExistsError:
                continue
        raise FileExistsError(f"could not create staging directory in {stage_dir}")
    return Path(tempfile.mkdtemp(prefix=prefix, dir=stage_dir))


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        temporary, stream = _create_temp_file(path.parent, f".{path.name}.")
        with stream:
            json.dump(value, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        if path.exists():
            temporary.chmod(path.stat().st_mode & 0o777)
        _replace_file(temporary, path)
        temporary = None
        restore_windows_acl(path, recursive=False)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def remove_path(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink()


def _atomic_exchange_dirs(staging: Path, target: Path) -> bool:
    """Atomically exchange two directories on the same filesystem via a single kernel syscall.
    Returns True on success, False if unsupported on this platform or filesystem."""
    try:
        if sys.platform == "darwin":
            libc = ctypes.CDLL(None, use_errno=True)
            fn = libc.renameatx_np
            fn.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
            fn.restype = ctypes.c_int
            # AT_FDCWD = -2 on macOS, RENAME_SWAP = 0x00000002
            return fn(-2, os.fsencode(staging), -2, os.fsencode(target), 0x00000002) == 0
        if sys.platform.startswith("linux"):
            libc = ctypes.CDLL(None, use_errno=True)
            fn = getattr(libc, "renameat2", None)
            if fn is None:
                return False
            fn.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
            fn.restype = ctypes.c_int
            # AT_FDCWD = -100 on Linux, RENAME_EXCHANGE = 2
            return fn(-100, os.fsencode(staging), -100, os.fsencode(target), 2) == 0
    except (OSError, AttributeError):
        return False
    return False


def _replace_file(source: Path, target: Path, attempts: int = 6) -> None:
    """os.replace, retried briefly: on Windows a reader holding the file open can refuse the swap for a moment."""
    for attempt in range(attempts):
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(0.05 * (attempt + 1))


# Written last, so the reload their change triggers sees every other new file already in place.
ENTRY_FILES = ("mod.json", "main.js")


def _sync_tree_in_place(staging: Path, target: Path) -> None:
    """Make target hold exactly staging's files while target itself stays the same folder: each file moves in
    with an atomic same-filesystem replace (a watcher never reads half a file), the mod's entry files last,
    then what the new tree no longer has is removed. Moves files out of staging; the caller removes the rest."""
    moves = []
    keep = set()
    for root, dirs, files in os.walk(staging):
        rel = Path(root).relative_to(staging)
        for name in dirs:
            keep.add(rel / name)
            dest = target / rel / name
            if dest.is_symlink() or (dest.exists() and not dest.is_dir()):
                remove_path(dest)
            dest.mkdir(exist_ok=True)
        for name in files:
            keep.add(rel / name)
            moves.append((Path(root) / name, target / rel / name, rel == Path(".") and name in ENTRY_FILES))
    for source, dest, _entry in sorted(
        moves, key=lambda move: (move[2], ENTRY_FILES.index(move[1].name) if move[2] else 0)
    ):
        if dest.is_dir() and not dest.is_symlink():
            shutil.rmtree(dest)
        _replace_file(source, dest)
    for root, dirs, files in os.walk(target, topdown=False):
        rel = Path(root).relative_to(target)
        for name in files + dirs:
            if rel / name not in keep:
                try:
                    remove_path(Path(root) / name)
                except FileNotFoundError:
                    pass


def _staging_parent(target: Path, staging_root: Path | str | None = None) -> tuple[Path, bool]:
    """Choose a same-filesystem directory outside target.parent (e.g. ~/.config/herdr-app/.dudu-staging
    instead of mods/, or ~/.claude/.dudu-staging instead of skills/) so file watchers and mod/skill
    scanners never see temporary staging or backup folders inside target.parent.
    Returns (directory, should_prune_if_empty)."""
    target_parent_dev = os.stat(target.parent).st_dev
    if staging_root is not None:
        candidate = Path(staging_root)
        candidate.mkdir(parents=True, exist_ok=True)
        if os.stat(candidate).st_dev == target_parent_dev:
            return candidate, False
        raise OSError(f"staging_root {candidate} is not on the same filesystem as {target.parent}")
    grandparent = target.parent.parent
    if grandparent != target.parent:
        candidate = grandparent / ".dudu-staging"
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            if os.stat(candidate).st_dev == target_parent_dev:
                return candidate, True
            try:
                candidate.rmdir()
            except OSError:
                pass
        except OSError:
            pass
    return target.parent, False


def replace_tree(
    source: Path | None,
    target: Path,
    excluded: Sequence[str],
    staging_root: Path | str | None = None,
    *,
    package_dir: Path | None = None,
) -> None:
    """Copy source (or bundled pmlib skill when source is None) into a same-filesystem staging directory
    outside target.parent, then atomically swap it into target (or update in place when atomic exchange is
    unavailable, e.g. on Windows). Avoids exposing half-copied, missing, or temporary directories inside
    mods/ or skills/ to file watchers."""
    target.parent.mkdir(parents=True, exist_ok=True)
    stage_dir, prune_stage_dir = _staging_parent(target, staging_root=staging_root)
    staging = _make_staging_dir(stage_dir, f".{target.name}.staging-")
    backup = None
    try:
        if source is not None:
            shutil.copytree(source, staging, ignore=shutil.ignore_patterns(*excluded), dirs_exist_ok=True)
        else:
            stage_skill(staging, source=None, package_dir=package_dir, excluded=excluded)
        if not (target.exists() or target.is_symlink()):
            os.replace(staging, target)
            staging = None
        elif target.is_dir() and not target.is_symlink() and _atomic_exchange_dirs(staging, target):
            # Atomic swap succeeded: staging now holds the previous target tree, removed in finally.
            pass
        elif target.is_dir() and not target.is_symlink():
            # No atomic exchange (Windows, or a filesystem without RENAME_EXCHANGE): update the folder in
            # place, never renaming it. A running Herdr on Windows watches each mod folder by handle; when
            # the folder is renamed aside its reload fails with "cannot read <mod>: Access is denied
            # (os error 5)" and later edits are never seen, so the window keeps the old code until restart.
            _sync_tree_in_place(staging, target)
        else:
            # Fallback for a symlink or file target: move target aside into stage_dir on the same
            # filesystem, rename staging into place, and roll back if the second rename fails.
            backup = _make_staging_dir(stage_dir, f".{target.name}.old-")
            backup.rmdir()
            os.rename(target, backup)
            try:
                os.rename(staging, target)
                staging = None
            except BaseException:
                if not (target.exists() or target.is_symlink()) and (backup.exists() or backup.is_symlink()):
                    try:
                        os.rename(backup, target)
                        backup = None
                    except OSError:
                        pass
                raise
        restore_windows_acl(target, recursive=True)
    finally:
        if staging is not None and (staging.exists() or staging.is_symlink()):
            remove_path(staging)
        if backup is not None and (backup.exists() or backup.is_symlink()):
            remove_path(backup)
        if prune_stage_dir:
            try:
                stage_dir.rmdir()
            except OSError:
                pass


def unreadable_reason(path: Path) -> str | None:
    """Why this user cannot read the folder at path (a sentence), or None when it reads (or is absent).
    Walks it the way fingerprint() does, opening every file, so a folder that lists but whose files are
    denied counts too. Uses os.scandir, not Path.rglob: rglob skips a folder it may not list without a word."""
    def walk(folder: Path | str) -> None:
        with os.scandir(folder) as entries:
            for entry in entries:
                if entry.is_dir(follow_symlinks=False):
                    walk(entry.path)
                elif entry.is_file():
                    with open(entry.path, "rb"):
                        pass

    try:
        if path.is_symlink() or not path.is_dir():
            return None
        walk(path)
    except PermissionError as error:
        return f"Cannot read {path}: {error}."
    except OSError:
        return None
    return None


def repair_hint(path: Path) -> str:
    """How a person repairs a folder an elevated install left unreadable."""
    if WINDOWS:
        return f'Repair it from an administrator prompt: icacls "{path}" /reset /T /Q'
    return f'Repair it: sudo chown -R "$USER" "{path}"'


def agent_list(text: str) -> list[str]:
    """argparse type for --agents."""
    names = [name.strip() for name in text.split(",") if name.strip()]
    unknown = [name for name in names if name not in AGENTS]
    if unknown or not names:
        raise argparse.ArgumentTypeError(f"choose from {', '.join(AGENTS)} (got {text!r})")
    return list(dict.fromkeys(names))


def ledger_home() -> Path:
    """The rule pm.py uses: PM_HOME, else ~/.claude/pm where an earlier install keeps it (unless it links to ~/.dudu),
    else ~/.dudu."""
    env = os.environ.get("PM_HOME")
    if env:
        return Path(env)
    canonical = Path.home() / ".dudu"
    earlier = Path.home() / ".claude" / "pm"
    if earlier.exists():
        try:
            if canonical.exists() and earlier.samefile(canonical):
                return canonical
        except OSError:
            pass
        return earlier
    return canonical


def legacy_ledger_path() -> Path | None:
    """Return ~/.claude/pm when it is an unmigrated legacy ledger directory (not a symlink to ~/.dudu and PM_HOME is unset)."""
    if os.environ.get("PM_HOME"):
        return None
    canonical = Path.home() / ".dudu"
    earlier = Path.home() / ".claude" / "pm"
    if not earlier.is_dir() or earlier.is_symlink():
        return None
    try:
        if canonical.exists() and earlier.samefile(canonical):
            return None
    except OSError:
        pass
    return earlier


def _is_excluded(parts: Sequence[str]) -> bool:
    return any(fnmatch.fnmatch(part, pattern) for part in parts for pattern in SKILL_EXCLUDED)


def _locate_sibling_module(filename: str, package_dir: Path) -> Path | None:
    beside = package_dir.parent / filename
    if beside.is_file():
        return beside
    stem = Path(filename).stem
    spec = importlib.util.find_spec(stem)
    if spec is not None and spec.origin:
        origin = Path(spec.origin)
        if origin.is_file():
            return origin
    return None


def bundled_skill_files(package_dir: Path | None = None) -> dict[str, Path]:
    """Map relative POSIX paths inside a self-contained `skills/pm/` bundle to their installed source files.

    Works both from an installed `pmlib` package (`src/` editable or `site-packages/` wheel via `skill_data/`)
    and from an already-staged `skills/pm/scripts/pmlib/` copy.
    """
    pkg = (package_dir if package_dir is not None else Path(__file__).resolve().parent).resolve()
    skill_data = pkg / "skill_data"
    staged_root = pkg.parent.parent
    files: dict[str, Path] = {}

    if (skill_data / "SKILL.md").is_file():
        for path in sorted(skill_data.rglob("*"), key=lambda p: p.relative_to(skill_data).as_posix()):
            if not path.is_file():
                continue
            parts = path.relative_to(skill_data).parts
            if any(fnmatch.fnmatch(part, pat) for part in parts for pat in SKILL_EXCLUDED if pat != "skill_data"):
                continue
            files["/".join(parts)] = path
    elif (staged_root / "SKILL.md").is_file():
        for path in sorted(staged_root.rglob("*"), key=lambda p: p.relative_to(staged_root).as_posix()):
            if not path.is_file():
                continue
            parts = path.relative_to(staged_root).parts
            if _is_excluded(parts):
                continue
            files["/".join(parts)] = path

    # Ensure launcher pm.py and all 4 compatibility sibling modules are included under scripts/.
    if "scripts/pm.py" not in files:
        pm_src = _locate_sibling_module("pm.py", pkg)
        if pm_src is not None:
            files["scripts/pm.py"] = pm_src
    for mod_name in SIBLING_MODULES:
        rel = f"scripts/{mod_name}"
        if rel not in files:
            mod_src = _locate_sibling_module(mod_name, pkg)
            if mod_src is not None:
                files[rel] = mod_src

    # Include the entire pmlib package under scripts/pmlib/ (excluding skill_data, tests, caches).
    for path in sorted(pkg.rglob("*"), key=lambda p: p.relative_to(pkg).as_posix()):
        if not path.is_file():
            continue
        parts = path.relative_to(pkg).parts
        if _is_excluded(parts):
            continue
        files["scripts/pmlib/" + "/".join(parts)] = path

    return files


def fingerprint_files(file_map: dict[str, Path]) -> dict[str, Any] | None:
    """Compute `{size, sha256}` from `{relative_posix_path: Path}`, or None when `scripts/pm.py` is absent."""
    pm_entry = file_map.get("scripts/pm.py")
    if pm_entry is None or not pm_entry.is_file():
        return None
    digest = hashlib.sha256()
    size = 0
    for rel_posix in sorted(file_map):
        parts = rel_posix.split("/")
        if _is_excluded(parts):
            continue
        data = file_map[rel_posix].read_bytes()
        size += len(data)
        digest.update(b"%s\0%d\0" % (rel_posix.encode("utf-8"), len(data)) + data)
    return {"size": size, "sha256": digest.hexdigest()}


def fingerprint(skill: Path) -> dict[str, Any] | None:
    """{size, sha256} of a skill folder on disk: every non-excluded file by path and content. None without scripts/pm.py."""
    if not (skill / "scripts/pm.py").is_file():
        return None
    file_map: dict[str, Path] = {}
    for path in skill.rglob("*"):
        if not path.is_file():
            continue
        parts = path.relative_to(skill).parts
        if _is_excluded(parts):
            continue
        file_map["/".join(parts)] = path
    return fingerprint_files(file_map)


def bundled_fingerprint(package_dir: Path | None = None) -> dict[str, Any] | None:
    """{size, sha256} of the bundled skill assembled from the installed `pmlib` package."""
    return fingerprint_files(bundled_skill_files(package_dir))


def stage_skill(
    target: Path,
    *,
    source: Path | None = None,
    package_dir: Path | None = None,
    excluded: Sequence[str] = SKILL_EXCLUDED,
) -> None:
    """Write a complete self-contained skill directory to `target`."""
    if source is not None:
        shutil.copytree(source, target, ignore=shutil.ignore_patterns(*excluded))
        return
    file_map = bundled_skill_files(package_dir)
    if "scripts/pm.py" not in file_map or "SKILL.md" not in file_map:
        raise ValueError("bundled skill/scripts/pm.py or SKILL.md is missing from pmlib package")
    target.mkdir(parents=True, exist_ok=True)
    for rel_posix, src_path in sorted(file_map.items()):
        parts = rel_posix.split("/")
        if any(fnmatch.fnmatch(part, pat) for part in parts for pat in excluded):
            continue
        dest = target.joinpath(*parts)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_path, dest)


def strip_hooks(value: dict[str, Any], drop: Any) -> None:
    """Remove every hook for which drop(command) is true; drop entries and events left empty."""
    hooks = value.get("hooks", {})
    for event, entries in list(hooks.items()):
        kept = []
        for entry in entries:
            inner = entry.get("hooks", [])
            remaining = [hook for hook in inner if not drop(str(hook.get("command", "")))]
            if len(remaining) == len(inner):
                kept.append(entry)
            elif remaining:
                kept.append(dict(entry, hooks=remaining))
        if kept or not entries:
            hooks[event] = kept
        else:
            del hooks[event]


class Agent:
    def __init__(self, name: str, home: str | Path | None = None) -> None:
        self.name = name
        self.label, variable, default_rel, hooks_file = AGENTS[name]
        default = Path.home() / default_rel
        self.home = Path(home or (os.environ.get(variable) if variable else None) or default).expanduser().absolute()
        self.skill = self.home / "skills/pm"
        self.hooks_path = self.home / hooks_file if hooks_file else None
        script = self.skill / "scripts/pm.py"
        # Hook commands run through a shell; the default home is written as ~/... like the docs show it.
        # Windows: the shell may be cmd, PowerShell or Git Bash, and only an absolute path in double quotes
        # reads the same in all three; forward slashes, so Git Bash keeps them.
        if WINDOWS:
            self.script_command = f'"{PureWindowsPath(script).as_posix()}"'
        else:
            self.script_command = (
                f"~/{script.relative_to(Path.home())}"
                if self.home == default
                else shlex.quote(str(script))
            )
        self.hooks: dict[str, Any] | None = None
        self.original: dict[str, Any] | None = None

    @property
    def detected(self) -> bool:
        return self.home.is_dir()

    def command(self, action: str) -> str:
        return f"{python_command()} {self.script_command} {action}"

    def read_hooks(self) -> dict[str, Any]:
        path = self.hooks_path
        assert path is not None
        value = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        if not isinstance(value, dict) or not isinstance(value.get("hooks", {}), dict):
            raise ValueError(f"{path.name} and its hooks must be JSON objects")
        for entries in value.get("hooks", {}).values():
            if not isinstance(entries, list) or any(
                not isinstance(entry, dict)
                or not isinstance(entry.get("hooks", []), list)
                or any(not isinstance(hook, dict) for hook in entry.get("hooks", []))
                for entry in entries
            ):
                raise ValueError(f"{path} contains an unsupported hook structure; left unchanged")
        return value

    def hooks_present(self, value: dict[str, Any]) -> bool:
        return all(
            any(
                hook.get("command") == self.command(action)
                for entry in value.get("hooks", {}).get(event, [])
                for hook in entry.get("hooks", [])
            )
            for event, action, _ in HOOKS
        )

    def separate_pre_tool_hook(self, entries, action, matcher):
        command = self.command(action)
        separated = []
        for group in entries:
            hooks = group.get("hooks", [])
            own = [hook for hook in hooks if hook.get("command") == command]
            if own:
                others = [hook for hook in hooks if hook.get("command") != command]
                if others:
                    group["hooks"] = others
                    separated.append({**group, "matcher": matcher, "hooks": own})
                else:
                    group["matcher"] = matcher
        # Codex includes declaration indices in trust keys. Keep unrelated groups in place.
        entries.extend(separated)

    def plan(self, uninstall: bool) -> None:
        """Compute the new hooks file in memory; nothing is written here."""
        value = self.read_hooks()
        original = copy.deepcopy(value)
        if uninstall:
            strip_hooks(value, lambda command: SCRIPT in command)
            if original.get("hooks") and not value.get("hooks"):
                del value["hooks"]
        else:
            # `hook-mirror` was the turn hook's earlier name; `hook-turn` replaces it.
            strip_hooks(value, lambda command: SCRIPT in command and command.split()[-1:] == ["hook-mirror"])
            if WINDOWS:
                # The Python found may differ from the last setup's (py installed since): replace, not add.
                current = {self.command(action): action for _, action, _ in HOOKS}
                strip_hooks(
                    value,
                    lambda command: SCRIPT in command
                    and command not in current
                    and command.split()[-1:] in ([action] for action in current.values()),
                )
            hooks = value.setdefault("hooks", {})
            for event, action, timeout in HOOKS:
                entries = hooks.setdefault(event, [])
                wanted_matcher = PRE_TOOL_MATCHERS.get(self.name) if event == "PreToolUse" else None
                if wanted_matcher:
                    self.separate_pre_tool_hook(entries, action, wanted_matcher)
                existing = next(
                    (entry for entry in entries
                     if any(hook.get("command") == self.command(action) for hook in entry.get("hooks", []))),
                    None,
                )
                if existing is not None:
                    print(f"Skip {self.label} {event}: PM command already installed.")
                    continue
                hook: dict[str, Any] = {"type": "command", "command": self.command(action), "timeout": timeout}
                entry: dict[str, Any] = {"hooks": [hook]}
                if event == "SessionStart" and self.name == "claude":
                    entry["matcher"] = "^(startup|resume|clear|compact)$"
                if event == "PreToolUse" and self.name in PRE_TOOL_MATCHERS:
                    entry["matcher"] = PRE_TOOL_MATCHERS[self.name]
                if event == "Stop":
                    hook["async"] = True  # both Claude Code and Codex accept the key
                entries.append(entry)
        self.hooks, self.original = value, original


class AgyAgent(Agent):
    """Agy stores named hook groups directly at the top level of hooks.json."""

    group = "dudu-pm"
    hook_group = None

    def read_hooks(self):
        value = json.loads(self.hooks_path.read_text(encoding="utf-8")) if self.hooks_path.exists() else {}
        if not isinstance(value, dict):
            raise ValueError(f"{self.hooks_path} contains invalid Agy hook groups")
        for name in filter(self.managed_name, value):
            if not isinstance(value[name], dict):
                raise ValueError(f"{self.hooks_path} contains an invalid Agy hook group")
            entries = value[name].get("PreToolUse", [])
            if not isinstance(entries, list) or any(not isinstance(entry, dict)
                    or not isinstance(entry.get("hooks", []), list)
                    or any(not isinstance(hook, dict) for hook in entry.get("hooks", [])) for entry in entries):
                raise ValueError(f"{self.hooks_path} contains invalid PreToolUse entries")
        return value

    def managed_name(self, name):
        return isinstance(name, str) and (name == self.group or
                (name.startswith(self.group + "-") and name[len(self.group) + 1:].isdigit()))

    def contains_hook(self, group):
        return any(entry.get("matcher") == "*" and any(hook.get("command") == self.command("hook-pre-tool")
                                                       for hook in entry.get("hooks", []))
                   for entry in group.get("PreToolUse", []))

    def active_group(self, value):
        return next((name for name in filter(self.managed_name, value)
                     if value[name].get("enabled") is True and self.contains_hook(value[name])), None)

    def hooks_present(self, value):
        return self.active_group(value) is not None

    def plan(self, uninstall):
        self.original = self.read_hooks()
        self.hooks = copy.deepcopy(self.original)
        command = self.command("hook-pre-tool")
        if uninstall:
            # Legacy receipts have no group name; those installers only wrote the unsuffixed group.
            name = self.hook_group or self.group
            group = self.hooks.get(name, {})
            if "PreToolUse" in group:
                events = {"PreToolUse": group["PreToolUse"]}
                strip_hooks({"hooks": events}, lambda cmd: cmd == command)
                if events:
                    group.update(events)
                else:
                    del group["PreToolUse"]
                    if not (group.keys() - {"enabled"}):
                        del self.hooks[name]
            return
        if self.hook_group and self.contains_hook(self.hooks.get(self.hook_group, {})):
            return  # Honor a user who disabled our previously installed group.
        self.hook_group = self.active_group(self.hooks)
        if self.hook_group is None:
            name = self.group
            index = 1
            while name in self.hooks:
                name = f"{self.group}-{index}"
                index += 1
            self.hooks[name] = {"enabled": True, "PreToolUse": [{"matcher": "*", "hooks": [
                {"type": "command", "command": command, "timeout": 10}]}]}
            self.hook_group = name


class Setup:
    def __init__(
        self,
        args: Any,
        repo: Path | None = None,
        *,
        source: Path | None = None,
        package_dir: Path | None = None,
    ) -> None:
        self.args = args
        self._package_dir = (package_dir if package_dir is not None else Path(__file__).resolve().parent).resolve()
        self.source = Path(source).resolve() if source is not None else None
        self.repo = repo or (self.source.parent if self.source is not None else self._package_dir.parent)
        homes = {name: getattr(args, f"{name}_home", None) for name in AGENTS}
        self.all = [(AgyAgent if name == "agy" else Agent)(name, homes[name]) for name in AGENTS]
        self.prefix = "Would " if getattr(args, "dry_run", False) else ""
        self.notes: list[str] = []
        chosen = getattr(args, "agents", None)
        if chosen:
            self.agents = [agent for agent in self.all if agent.name in chosen]
        elif getattr(args, "uninstall", False):
            self.agents = list(self.all)
        else:
            self.agents = [agent for agent in self.all if agent.detected]
            if not self.agents:
                self.agents = [self.all[0]]
                self.notes.append(
                    f"No coding agent home found ({', '.join(str(a.home) for a in self.all)}); "
                    f"installing for {self.all[0].label}."
                )

    def _source_fingerprint(self) -> dict[str, Any] | None:
        if self.source is not None:
            return fingerprint(self.source)
        return bundled_fingerprint(self._package_dir)

    def _same_as_source(self, target: Path) -> bool:
        if self.source is not None:
            return self.source.resolve() == target.resolve()
        staged_root = self._package_dir.parent.parent
        if not (self._package_dir / "skill_data" / "SKILL.md").is_file() and (staged_root / "SKILL.md").is_file():
            return staged_root.resolve() == target.resolve()
        return False

    def copy_files(self, target: Path, excluded: Sequence[str]) -> None:
        if self._same_as_source(target):
            print(f"Skip copy: {target} already points to the repository source.")
            return
        label = str(self.source.relative_to(self.repo)) if self.source is not None else "pmlib skill bundle"
        if target.exists() or target.is_symlink():
            print(f"{self.prefix}Replace {target} with {label}")
        else:
            print(f"{self.prefix}Copy {label} to {target}")
        if not self.args.dry_run:
            replace_tree(self.source, target, excluded, package_dir=self._package_dir)

    def prepare(self) -> None:
        """Read and plan every hooks file first, so an invalid one aborts the install before anything is written."""
        for note in self.notes:
            print(note)
        if not self.args.uninstall:
            for agent in self.agents:
                self.repair_unreadable(agent)
        for agent in self.agents:
            if agent.hooks_path is None:
                continue
            try:
                if isinstance(agent, AgyAgent):
                    try:
                        receipt = json.loads(self.manifest_path(agent).read_text(encoding="utf-8"))
                    except (OSError, ValueError):
                        receipt = {}
                    if isinstance(receipt, dict) and receipt.get("path") == str(agent.skill):
                        name = receipt.get("hook_group")
                        if agent.managed_name(name):
                            agent.hook_group = name
                agent.plan(self.args.uninstall)
            except (OSError, ValueError) as error:
                if not self.args.uninstall:
                    raise
                print(f"Warning: skip hook cleanup for {agent.label}: {error}")
                agent.hooks = agent.original = None

    def save_settings(self) -> None:
        for agent in self.agents:
            if agent.hooks is None or agent.hooks_path is None:
                continue
            if agent.hooks == agent.original:
                print(f"Skip {agent.hooks_path}: no hook changes needed.")
                if not self.args.dry_run and agent.hooks_path.exists():
                    restore_windows_acl(agent.hooks_path, recursive=False)
                continue
            backup = agent.hooks_path.with_name(agent.hooks_path.name + ".pm-backup")
            if agent.hooks_path.exists() and not backup.exists():
                print(f"{self.prefix}Back up {agent.hooks_path.name} to {backup}")
                if not self.args.dry_run:
                    shutil.copy2(agent.hooks_path, backup)
                    restore_windows_acl(backup, recursive=False)
            print(f"{self.prefix}Update hooks in {agent.hooks_path}")
            if not self.args.dry_run:
                write_json(agent.hooks_path, agent.hooks)

    def manifest_path(self, agent: Agent) -> Path:
        return ledger_home() / "install" / f"skill-{agent.name}.json"

    def keep_local_changes(self, agent: Agent) -> None:
        """Before the installed skill is replaced or removed: when its files differ from what the last install
        copied (or, with no record of one, from the bundle), copy the folder to the ledger home and say so."""
        target = agent.skill
        if target.is_symlink() and not self._same_as_source(target):
            print(f"  {target} links to {target.resolve()}: the link goes, that folder is left as it is.")
        if not target.is_dir() or target.is_symlink() or self._same_as_source(target):
            return
        try:
            record = json.loads(self.manifest_path(agent).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            record = None
        known = isinstance(record, dict) and record.get("path") == str(target) and "fingerprint" in record
        expected = record["fingerprint"] if known else self._source_fingerprint()
        if fingerprint(target) == expected or not any(path.is_file() for path in target.rglob("*")):
            return
        stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        backup = ledger_home() / "install" / "backups" / f"{agent.name}-skill-{stamp}"
        what = (
            "it differs from what the last install copied"
            if known
            else "it differs from the version being installed (no record of the last install, so it may hold local edits)"
        )
        print(f"{self.prefix}Back up local changes in {target} to {backup}: {what}")
        print(
            "  The skill's source is the pmlib repository: change it there and install again, "
            "or open a pull request; an edit to the installed copy is replaced by the next install."
        )
        if not self.args.dry_run:
            backup.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(target, backup, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store"))
            restore_windows_acl(backup, recursive=True)

    def record_install(self, agent: Agent) -> None:
        if self.args.dry_run or not agent.skill.is_dir():
            return
        receipt = {"path": str(agent.skill)}
        if not agent.skill.is_symlink():
            receipt["fingerprint"] = fingerprint(agent.skill)
        if isinstance(agent, AgyAgent):
            # Hook ownership matters even when the skill is linked to its source.
            receipt["hook_group"] = agent.hook_group
        elif agent.skill.is_symlink():
            return
        write_json(self.manifest_path(agent), receipt)

    def repair_unreadable(self, agent: Agent) -> None:
        """A skill folder this user cannot read (an elevated install left it owned by Administrators with a DACL
        that grants the user nothing) fails the install at its first read. Reset its ACL, which works when this
        install is elevated; otherwise stop before anything is written and say how to repair it. A non-elevated
        process cannot take the folder back, nor move it aside: Windows refuses the rename as well (checked
        on Windows 11 with a non-elevated token)."""
        target = agent.skill
        if self.args.dry_run or unreadable_reason(target) is None:
            return
        restore_windows_acl(target, recursive=True)
        reason = unreadable_reason(target)
        if reason is not None:
            raise OSError(f"{reason} {repair_hint(target)}")

    def install_skill(self) -> None:
        for agent in self.agents:
            if not self._same_as_source(agent.skill):
                self.keep_local_changes(agent)
            self.copy_files(agent.skill, SKILL_EXCLUDED)
            self.record_install(agent)

    def remove_skill(self) -> None:
        for agent in self.agents:
            if agent.skill.exists() or agent.skill.is_symlink():
                self.keep_local_changes(agent)
                print(f"{self.prefix}Remove {agent.skill}")
                if not self.args.dry_run:
                    remove_path(agent.skill)
                    self.manifest_path(agent).unlink(missing_ok=True)
            else:
                print(f"Skip removal: {agent.skill} is absent.")

    def kept(self) -> None:
        print(f"Keep the ledger and configuration: {ledger_home()}.")
        print("Keep the *.pm-backup copies of hooks files.")

    def finish(self) -> None:
        names = ", ".join(agent.label for agent in self.agents)
        first = self.agents[0]
        print(f'Next, start {names} in your project inside Herdr and say "act as PM for this project",')
        print(f"or start a PM from a terminal: {python_command()} {first.script_command} start --repo <project> --kind {first.name}")
        if any(agent.name == "codex" for agent in self.agents):
            print(
                "Codex runs these hooks once you trust them (it asks at its next start) and while `hooks` is on "
                "under [features] in ~/.codex/config.toml (the default; check with `codex features list`)."
            )
        legacy = legacy_ledger_path()
        if legacy is not None:
            print(f"Note: legacy ledger found at {legacy} (default is now {Path.home() / '.dudu'}).")
            print("  To migrate it with a full backup and compatibility symlink:")
            print(f"    {python_command()} {first.script_command} home --migrate --dry-run")
            print(f"    {python_command()} {first.script_command} home --migrate")
        if self.args.dry_run:
            print("Dry run complete; no files written.")
        else:
            print(f"Installation complete. Restart running sessions of {names} to load the skill and hooks.")

    def status(self) -> dict[str, Any]:
        bundled = self._source_fingerprint()
        if bundled is None:
            raise ValueError("bundled skill/scripts/pm.py is missing")
        result: dict[str, Any] = {
            "agents": {},
            "bundled": bundled,
            "summary": {"detected": [], "installed": [], "ready": [], "outdated": []},
        }
        errors: list[str] = []
        for agent in self.all:
            # One agent's unreadable folder must not hide the others (nor fail the whole status): it
            # counts as not installed, with the reason and the repair, and Set up moves it aside.
            unreadable = unreadable_reason(agent.skill)
            installed = None if unreadable else fingerprint(agent.skill)
            facts: dict[str, Any] = {
                "label": agent.label,
                "home": str(agent.home),
                "detected": agent.detected,
                "skill_present": not unreadable and installed is not None and (agent.skill / "SKILL.md").is_file(),
                "script_matches": installed == bundled,
                "installed": installed,
            }
            if unreadable:
                facts["unreadable"] = True
                facts["error"] = f"{unreadable} {repair_hint(agent.skill)}"
                errors.append(facts["error"])
            if agent.hooks_path is not None:
                facts["hooks_present"] = False
                try:
                    facts["hooks_present"] = agent.hooks_present(agent.read_hooks())
                except (OSError, ValueError) as error:
                    facts["error"] = f"Install failed: {error}"
                    errors.append(facts["error"])
            result["agents"][agent.name] = facts
            summary = result["summary"]
            if facts["detected"]:
                summary["detected"].append(agent.name)
            if facts["skill_present"]:
                summary["installed"].append(agent.name)
            if installed is not None and not facts["script_matches"]:
                summary["outdated"].append(agent.name)
            if facts["skill_present"] and facts["script_matches"] and facts.get("hooks_present", True):
                summary["ready"].append(agent.name)
        if errors:
            result["error"] = "; ".join(errors)
        return result


def add_agent_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--agents",
        type=agent_list,
        metavar=",".join(AGENTS),
        help="agents to set up (default: every one whose home exists; Claude Code when none does)",
    )


def add_setup_arguments(parser: argparse.ArgumentParser) -> None:
    add_agent_arguments(parser)
    parser.add_argument("--dry-run", action="store_true", help="print planned changes without writing files")
    parser.add_argument("--uninstall", action="store_true", help="remove PM hooks and skills; keep the ledger")
    parser.add_argument("--status", action="store_true", help="print read-only setup facts per agent as JSON")
    parser.add_argument("--claude-home", help="Claude Code home (default: CLAUDE_HOME, else ~/.claude)")
    parser.add_argument("--codex-home", help="Codex home (default: CODEX_HOME, else ~/.codex)")
    parser.add_argument("--pi-home", help="pi agent folder (default: PI_CODING_AGENT_DIR, else ~/.pi/agent)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    add_setup_arguments(parser)
    return parser


def register_setup_command(sub: Any) -> None:
    sp = sub.add_parser("setup", help="install, check (--status), or remove the bundled PM skill and agent hooks")
    add_setup_arguments(sp)


def _execute_setup(args: Any) -> None:
    setup = Setup(args)
    if args.status:
        print(json.dumps(setup.status()))
        return
    setup.prepare()
    if args.uninstall:
        setup.save_settings()
        setup.remove_skill()
        setup.kept()
    else:
        setup.install_skill()
        setup.save_settings()
        setup.finish()


def run(action: Any) -> None:
    try:
        action()
    except shutil.Error as error:
        details = error.args[0]
        for detail in details if isinstance(details, list) else [details]:
            if isinstance(detail, tuple) and len(detail) == 3:
                print(f"Copy failed: {detail[0]} -> {detail[1]}: {detail[2]}", file=sys.stderr)
            else:
                print(f"Copy failed: {detail}", file=sys.stderr)
        sys.exit(1)
    except (OSError, ValueError) as error:
        sys.exit(f"Install failed: {error}")


def cmd_setup(a: Any, ctx: Any = None) -> None:
    del ctx
    run(lambda: _execute_setup(a))


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    run(lambda: _execute_setup(args))


if __name__ == "__main__":
    main()
