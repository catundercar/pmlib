"""Private directory/file permission helpers and doctor audit/fix for sensitive ledger paths. Layer 1."""
from __future__ import annotations

import contextlib
import os
from pathlib import Path
import stat
from typing import Any

from .. import osutil

PRIVATE_DIR_MODE = 0o700
PRIVATE_FILE_MODE = 0o600


def is_within_root(path: Path | str, root: Path | str) -> bool:
    """Return True iff `path` resolves strictly inside `root` (never equal to `root`, never outside)."""
    try:
        resolved_root = Path(root).resolve(strict=False)
        resolved_path = Path(path).resolve(strict=False)
    except (OSError, ValueError):
        return False
    return resolved_path != resolved_root and resolved_path.is_relative_to(resolved_root)


def ensure_private_dir(
    path: Path | str,
    *,
    within: Path | str | None = None,
    parents_under: Path | str | None = None,
) -> Path:
    """Create `path` (and missing parents), tightening ONLY directories strictly inside `within` / `parents_under`.

    Never chmods any directory outside `within` (e.g. `pm_home`) or `parents_under`, and never chmods symlinks.
    """
    target = Path(path)
    boundary = within if within is not None else parents_under
    inside_boundary = True if boundary is None else is_within_root(target, boundary)

    if osutil.WINDOWS or not inside_boundary:
        target.mkdir(parents=True, exist_ok=True)
        return target

    old_umask = os.umask(0o077)
    try:
        target.mkdir(mode=PRIVATE_DIR_MODE, parents=True, exist_ok=True)
    finally:
        os.umask(old_umask)

    dirs: list[Path] = []
    if not target.is_symlink():
        dirs.append(target)

    if parents_under is not None and is_within_root(target, parents_under):
        stop_resolved = Path(parents_under).resolve(strict=False)
        cur = target.parent
        while cur != cur.parent:
            try:
                cur_res = cur.resolve(strict=False)
            except OSError:
                break
            if cur_res == stop_resolved or not cur_res.is_relative_to(stop_resolved):
                break
            if not cur.is_symlink():
                dirs.append(cur)
            cur = cur.parent

    for directory in reversed(dirs):
        if directory.is_symlink():
            continue
        if boundary is not None and not is_within_root(directory, boundary):
            continue
        with contextlib.suppress(OSError):
            os.chmod(directory, PRIVATE_DIR_MODE)
    return target


def tighten_private_file(path: Path | str, *, within: Path | str) -> bool:
    """Tighten an existing non-symlink file to 0600 iff it lies strictly inside `within` (e.g. `pm_home`)."""
    if osutil.WINDOWS:
        return False
    target = Path(path)
    if target.is_symlink() or not target.is_file():
        return False
    if not is_within_root(target, within):
        return False
    try:
        os.chmod(target, PRIVATE_FILE_MODE)
        return True
    except OSError:
        return False


def _collect_sensitive_entries(home: Any) -> list[tuple[Path, str, int]]:
    """Return `(path, kind, expected_mode)` for `sent/`, `projects/*/helpers`, `conversation.jsonl`, `secrets/`."""
    entries: list[tuple[Path, str, int]] = []

    def _walk_tree(root: Path) -> None:
        if root.is_symlink() or not root.is_dir():
            return
        entries.append((root, "dir", PRIVATE_DIR_MODE))
        stack = [root]
        while stack:
            cur = stack.pop()
            try:
                children = sorted(cur.iterdir(), key=lambda p: p.name)
            except OSError:
                continue
            subdirs: list[Path] = []
            for child in children:
                if child.is_symlink():
                    continue
                if child.is_dir():
                    entries.append((child, "dir", PRIVATE_DIR_MODE))
                    subdirs.append(child)
                elif child.is_file():
                    entries.append((child, "file", PRIVATE_FILE_MODE))
            stack.extend(reversed(subdirs))

    _walk_tree(Path(home.sent_dir))
    _walk_tree(Path(home.root) / "secrets")

    projects_dir = Path(home.projects)
    if projects_dir.is_dir() and not projects_dir.is_symlink():
        try:
            proj_dirs = sorted(projects_dir.iterdir(), key=lambda p: p.name)
        except OSError:
            proj_dirs = []
        for pdir in proj_dirs:
            if pdir.is_symlink() or not pdir.is_dir():
                continue
            conv = pdir / "conversation.jsonl"
            if conv.is_file() and not conv.is_symlink():
                entries.append((conv, "file", PRIVATE_FILE_MODE))
            _walk_tree(pdir / "helpers")

    return entries


def audit_permissions(home: Any, *, fix: bool = False) -> dict[str, Any]:
    """Check (and optionally tighten with `fix=True`) permissions under `home`."""
    if osutil.WINDOWS:
        return {
            "ok": True,
            "supported": False,
            "home": str(home.root),
            "checked": 0,
            "issues": [],
            "fixed": [],
        }

    entries = _collect_sensitive_entries(home)
    issues: list[dict[str, Any]] = []
    fixed: list[dict[str, Any]] = []
    checked = 0

    for path, kind, expected in entries:
        try:
            actual = stat.S_IMODE(os.lstat(path).st_mode)
        except OSError:
            continue
        checked += 1
        if actual == expected:
            continue
        item = {
            "path": str(path),
            "kind": kind,
            "mode": f"{actual:04o}",
            "expected": f"{expected:04o}",
        }
        if fix:
            try:
                os.chmod(path, expected)
                after = stat.S_IMODE(os.lstat(path).st_mode)
            except OSError as err:
                issues.append({**item, "error": str(err)})
                continue
            if after == expected:
                fixed.append(item)
            else:
                issues.append({**item, "mode": f"{after:04o}"})
        else:
            issues.append(item)

    return {
        "ok": len(issues) == 0,
        "supported": True,
        "home": str(home.root),
        "checked": checked,
        "issues": issues,
        "fixed": fixed,
    }
