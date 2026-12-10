"""Node-local authority, worktree identity and task repository registration."""
from __future__ import annotations

from collections.abc import Mapping
from contextvars import ContextVar
from functools import wraps
import hashlib
import json
import mmap
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile
import time
from typing import Any

from ..errors import Refused
from ..store import project_folders
from .git_read import _git_run, _plain_ref


def as_mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def task_session(task: Mapping[str, Any] | None) -> Mapping[str, Any]:
    return as_mapping(task.get("session")) if isinstance(task, Mapping) else {}


def task_session_id(task: Mapping[str, Any] | None) -> str | None:
    sid = task_session(task).get("id")
    return sid if isinstance(sid, str) and sid else None


def task_prior_session_ids(task: Mapping[str, Any] | None) -> set[str]:
    if not isinstance(task, Mapping):
        return set()
    raw = task.get("prior_sessions")
    if isinstance(raw, str):
        return {raw} if raw else set()
    if not isinstance(raw, (list, tuple, set, frozenset)):
        return set()
    out: set[str] = set()
    for item in raw:
        if isinstance(item, str) and item:
            out.add(item)
        elif isinstance(item, Mapping):
            sid = item.get("id")
            if isinstance(sid, str) and sid:
                out.add(sid)
    return out


def task_repos_entries(task: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    if not isinstance(task, Mapping):
        return []
    raw = task.get("repos")
    if not isinstance(raw, list):
        return []
    return [e if isinstance(e, dict) else dict(e) for e in raw if isinstance(e, Mapping)]


class DiffError(ValueError):
    def __init__(self, code):
        super().__init__(code)
        self.code = code


def key(prefix, *parts):
    data = json.dumps(parts, sort_keys=True, separators=(",", ":")).encode()
    return prefix + "_" + hashlib.sha256(data).hexdigest()[:32]


def identity(path):
    st = path.stat()
    return [st.st_dev, st.st_ino]


def safe_root(path):
    return path.is_absolute() and not Path.home().resolve().is_relative_to(path) and path not in {
        Path(path.anchor), Path.home().resolve(), Path(tempfile.gettempdir()).resolve(), Path("/tmp").resolve()
    }


def dispatch_grant(path, kind):
    path = Path(path).resolve()
    if path.is_dir() and safe_root(path):
        return {"root": str(path), "identity": identity(path), "kind": kind}
    return None


def roots(task, reg):
    allowed = []
    for folder in project_folders(reg):
        path = Path(folder["path"])
        if path.is_absolute():
            real = path.resolve()
            if real == path and safe_root(real):
                allowed.append(real)
    grant = as_mapping(task.get("diff_workspace"))
    grant_root = grant.get("root")
    if isinstance(grant_root, str) and grant_root:
        path = Path(grant_root)
        try:
            if path.resolve() == path and identity(path) == grant.get("identity") and safe_root(path):
                allowed.append(path)
        except OSError:
            pass
    elif (isinstance(task.get("worktree"), str) and task["worktree"]
          and not task.get("diff_epoch") and not task.get("worktree_reassigned") and not task.get("remote")
          and not task.get("self_hosted")):
        checkout = Path(task["worktree"])
        branch = task.get("branch") if isinstance(task.get("branch"), str) else None
        if safe_root(checkout) and not inside(checkout, allowed):
            try:
                if _registered_worktree(checkout, branch, allowed):
                    allowed.append(checkout)
            except OSError:
                pass
    return list(dict.fromkeys(allowed))


def _registered_worktree(checkout, branch, allowed):
    """The authorized main repository must point back to exactly this checkout's .git file."""
    marker = checkout / ".git"
    for root in allowed:
        worktrees = root / ".git/worktrees"
        if worktrees.resolve() != worktrees or not worktrees.is_dir():
            continue
        for gd in worktrees.iterdir():
            try:
                if _admin_bytes(gd / "gitdir").rstrip(b"\n") != os.fsencode(marker):
                    continue
                if branch and _admin_bytes(gd / "HEAD").rstrip(b"\n") != os.fsencode("ref: refs/heads/" + branch):
                    continue
                pointer = os.fsdecode(_admin_bytes(marker)).rstrip("\n")
                if (pointer.startswith("gitdir: ") and (checkout / pointer[8:]).resolve() == gd
                        and _admin_bytes(gd / "commondir").strip() == b"../.."):
                    return True
            except (DiffError, OSError):
                continue
    return False


def inside(path, allowed):
    return any(path.is_relative_to(root) for root in allowed)


_views = ContextVar("task_git_views", default=None)


def git_session(fn):
    @wraps(fn)
    def scoped(*args, **kwargs):
        if _views.get() is not None:
            return fn(*args, **kwargs)
        with tempfile.TemporaryDirectory() as tmp:
            token = _views.set((Path(tmp), {}, time.monotonic() + 8))
            try:
                return fn(*args, **kwargs)
            finally:
                _views.reset(token)
    return scoped


def _copy_split_base(index, private, oid_size):
    # The link extension stores the base index's object ID immediately after its eight-byte header.
    # Git refreshes the base file's mtime even with optional locks disabled. Give it a private copy.
    if not index.is_file() or not index.stat().st_size or not any(index.parent.glob("sharedindex.*")):
        return
    with index.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        pos = data.rfind(b"link", 12)
        while pos >= 0:
            size = int.from_bytes(data[pos + 4:pos + 8], "big")
            if oid_size <= size and pos + 8 + size <= len(data) - oid_size:
                name = "sharedindex." + data[pos + 8:pos + 8 + oid_size].hex()
                base = index.parent / name
                if base.is_file() and not base.is_symlink():
                    fd = os.open(base, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
                    with os.fdopen(fd, "rb") as src, (private / name).open("wb") as dest:
                        if not stat.S_ISREG(os.fstat(fd).st_mode):
                            raise DiffError("untrusted_gitdir")
                        shutil.copyfileobj(src, dest)
                    return
            pos = data.rfind(b"link", 12, pos)


def _read_view(root, gd, common, allowed):
    """Use the verified objects, refs and index without ever loading a worktree's executable configuration."""
    directory, views, _ = _views.get()
    if root in views:
        return
    private = directory / str(len(views))
    private.mkdir()
    (private / "info").mkdir()
    for source, names in ((gd, ("HEAD", "index")), (common, ("objects", "refs", "packed-refs", "shallow")),
                          (common, ("info/exclude", "info/attributes"))):
        for name in names:
            actual = source / name
            if actual.is_symlink() or actual.resolve() != actual:
                raise DiffError("untrusted_gitdir")
            if name == "HEAD":
                head = _admin_bytes(actual)
                if len(head) > 1024:
                    raise DiffError("untrusted_gitdir")
                (private / name).write_bytes(head)
            elif actual.exists():
                (private / name).symlink_to(actual)
    views[root] = private
    config = common / "config"
    # Only copy settings that affect the representation of objects or working files.
    data = git(root, "config", "--no-includes", "--file", str(config), "-z", "--list")
    sections = {}
    oid_size = 20
    for item in data.split(b"\0"):
        name, _, value = item.partition(b"\n")
        if name.lower() in (b"core.repositoryformatversion", b"extensions.objectformat", b"core.filemode",
                            b"core.ignorecase", b"core.symlinks", b"core.autocrlf", b"core.eol",
                            b"core.precomposeunicode"):
            if not re.fullmatch(b"[a-zA-Z0-9]+", value):
                raise DiffError("unsupported_config")
            if name.lower() == b"extensions.objectformat" and value.lower() == b"sha256":
                oid_size = 32
            section, option = name.decode().split(".", 1)
            sections.setdefault(section, []).append(f"{option} = {value.decode()}")
    (private / "config").write_text("".join("[" + group + "]\n" + "\n".join(values) + "\n"
                                            for group, values in sections.items()))
    _copy_split_base(gd / "index", private, oid_size)
    # Ask Git for this single path in the original config context (including conditional user includes).
    # All status and diff commands still use only the restricted view's configuration.
    data, cut, rc = _git_run(root, ["config", "--includes", "--show-scope", "--null", "--type=path",
                                    "--get", "core.excludesFile"], restricted=True, read_user_config=True,
                              max_bytes=8192, timeout=2)
    if rc == 1 and not cut:
        return  # Git uses its default XDG ignore file.
    if rc != 0 or cut:
        raise DiffError("unsupported_config")
    scope, raw, end = data.split(b"\0")
    exclude = os.fsdecode(raw)
    if end or scope in (b"local", b"worktree") and exclude and not inside((root / exclude).resolve(), allowed):
        raise DiffError("unsupported_config")
    git(root, "config", "--file", str(private / "config"), "core.excludesFile", exclude)


def git(path, *args, limit=2 << 20, optional=False, partial=False):
    session = _views.get()
    private = session[1].get(Path(path)) if session else None
    if private:
        args = ("--git-dir", str(private), "--work-tree", str(path), *args)
    elif args[:1] != ("config",):
        raise DiffError("untrusted_gitdir")
    remaining = session[2] - time.monotonic() if session else 2
    if remaining <= 0:
        raise DiffError("collection_timeout")
    data, cut, rc = _git_run(path, list(args), max_bytes=limit, timeout=min(2, remaining),
                             literal_pathspecs=True, restricted=True)
    if cut and not partial:
        raise DiffError("index_limit")
    if rc != 0 and not (cut and partial):
        if optional and rc in (1, 128):
            return b""
        raise DiffError("git_unavailable")
    return (data, cut) if partial else data


def _admin_bytes(path):
    if not hasattr(os, "O_NOFOLLOW"):
        raise DiffError("unsupported_file_platform")
    if path.is_symlink() or path.resolve() != path:
        raise DiffError("untrusted_gitdir")
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as stream:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size > 8192:
            raise DiffError("untrusted_gitdir")
        return stream.read(8193)


def metadata(root, allowed):
    marker = root / ".git"
    if marker.is_symlink():
        raise DiffError("untrusted_gitdir")
    if marker.is_dir():
        gd = common = marker
    else:
        if not marker.is_file() or marker.stat().st_size > 8192:
            raise DiffError("untrusted_gitdir")
        text = os.fsdecode(_admin_bytes(marker)).rstrip("\n")
        if not text.startswith("gitdir: "):
            raise DiffError("untrusted_gitdir")
        gd = (root / text[8:]).resolve()
        common = gd.parent.parent
        if (gd.parent.name != "worktrees" or common.name != ".git"
                or not inside(common, allowed)
                or not (gd / "gitdir").is_file()
                or _admin_bytes(gd / "gitdir").rstrip(b"\n") != os.fsencode(marker)
                or _admin_bytes(gd / "commondir").strip() != b"../.."):
            raise DiffError("untrusted_gitdir")
    for path in (common / "objects", common / "objects/info", common / "refs", gd / "HEAD",
                 gd / "index", common / "config", gd / "config.worktree", common / "info"):
        if path.is_symlink() or path.resolve() != path:
            raise DiffError("untrusted_gitdir")
    if any((common / "objects/info" / f).exists() for f in ("alternates", "http-alternates")):
        raise DiffError("untrusted_gitdir")
    for config in (common / "config", gd / "config.worktree"):
        if config.is_file():
            names = git(root, "config", "--no-includes", "--file", str(config), "-z", "--name-only", "--list")
            for name in names.lower().split(b"\0"):
                if name.startswith((b"filter.", b"include.", b"includeif.", b"diff.",
                                    b"core.worktree", b"core.attributesfile",
                                    b"core.alternaterefscommand", b"extensions.partialclone")):
                    raise DiffError("unsupported_config")
    _read_view(root, gd, common, allowed)
    return gd, common


def locate(seed, allowed):
    if not isinstance(seed, (str, os.PathLike)) or not str(seed) or not Path(seed).is_absolute():
        return None
    path = Path(seed).resolve()
    if not inside(path, allowed):
        return None
    boundary = max((r for r in allowed if path.is_relative_to(r)), key=lambda p: len(p.parts))
    if ".git" in path.relative_to(boundary).parts:
        return None
    while path.is_relative_to(boundary):
        if (path / ".git").exists() or (path / ".git").is_symlink():
            gd, common = metadata(path, allowed)
            top = git(path, "rev-parse", "--show-toplevel").removesuffix(b"\n")
            if os.fsencode(path) != top:
                raise DiffError("untrusted_gitdir")
            return path, gd, common
        if path.parent == path:
            break
        path = path.parent
    return None


@git_session
def legacy_fallback(candidates, task, reg):
    allowed = roots(task, reg)
    for candidate in candidates:
        try:
            found = locate(candidate, allowed)
        except (DiffError, OSError, RuntimeError):
            continue
        if found:
            return found[0]
    return None


def oid(root, ref):
    if not _plain_ref(ref):
        return None
    value = git(root, "rev-parse", "--verify", "--end-of-options", ref + "^{commit}", optional=True).strip()
    return value.decode() if re.fullmatch(b"[0-9a-f]{40}|[0-9a-f]{64}", value) else None


def epoch_of(task):
    endpoint = as_mapping(task.get("endpoint")) if isinstance(task, Mapping) else {}
    return (task.get("diff_epoch") if isinstance(task, Mapping) else None) or endpoint.get("epoch") or 1


def entry_for(task, found, *, source, alias=None):
    root, gd, _ = found
    epoch = epoch_of(task)
    rid = key("r", "local", epoch, str(root), identity(root), str(gd), identity(gd))
    if task.get("id"):
        rid = key("r", task["id"], rid)
    branch = git(root, "symbolic-ref", "--short", "-q", "HEAD", optional=True).decode(errors="replace").strip()
    return {"repo_id": rid, "node": "local", "epoch": epoch, "root": str(root), "alias": alias or root.name,
            "source": source, "base_ref": None, "base_oid": None, "branch": branch or None,
            "head": oid(root, "HEAD"), "ownership": "shared"}


def merge_entries(task, entries):
    by_id = {e["repo_id"]: e for e in task_repos_entries(task) if isinstance(e.get("repo_id"), str) and e["repo_id"]}
    for entry in entries:
        old = by_id.get(entry["repo_id"], {})
        merged = {**old, **entry}
        if old and entry["alias"] == Path(entry["root"]).name and old.get("alias"):
            merged["alias"] = old["alias"]
        if old and old.get("branch") != entry["branch"]:
            raise Refused("branch_mismatch")
        if old.get("base_oid"):
            if entry.get("base_oid") and old["base_oid"] != entry["base_oid"]:
                raise Refused("base_mismatch")
            merged.update(base_oid=old["base_oid"], base_ref=old.get("base_ref"))
        if old.get("ownership") == "exclusive":
            merged["ownership"] = "exclusive"
        if old.get("commits") or entry.get("commits"):
            merged["commits"] = sorted(set(old.get("commits", []) + entry.get("commits", [])))
        by_id[entry["repo_id"]] = merged
    if entries:
        task["repos"] = list(by_id.values())


@git_session
def registrations(task, reg, values, source):
    if task.get("remote") or task.get("self_hosted"):
        raise Refused("node_collection_unsupported")
    if not isinstance(values, list) or len(values) > 32:
        raise Refused("invalid_repo_entry")
    allowed = roots(task, reg)
    result = []
    for value in values:
        try:
            spec = json.loads(value)
            if (not isinstance(spec, dict) or not isinstance(spec.get("root"), str)
                    or set(spec) - {"root", "alias", "base_ref", "base_oid", "branch", "commit"}
                    or not all(isinstance(v, str) and 0 < len(v) <= 4096 for v in spec.values())):
                raise DiffError("invalid_repo_entry")
            found = locate(spec["root"], allowed)
            if not found:
                raise DiffError("repo_outside_scope")
            alias = spec.get("alias")
            if alias and (len(alias) > 128 or re.search(r"[/\\\x00-\x1f]", alias)):
                raise DiffError("invalid_alias")
            entry = entry_for(task, found, source=source, alias=alias)
            if spec.get("branch", entry["branch"]) != entry["branch"]:
                raise DiffError("branch_mismatch")
            for field in ("base_ref", "base_oid", "commit"):
                if field not in spec:
                    continue
                ref = spec[field]
                if field != "base_ref" and not re.fullmatch("[0-9a-fA-F]{7,64}", ref):
                    raise DiffError("invalid_object")
                commit = oid(found[0], ref)
                if not commit or (field != "base_ref" and not commit.startswith(ref.lower())) or (field == "commit" and (not entry["head"] or
                        git(found[0], "merge-base", commit, entry["head"], optional=True).strip() != commit.encode())):
                    raise DiffError("invalid_object")
                if field == "commit":
                    entry["commits"] = [commit]
                elif entry["base_oid"] and entry["base_oid"] != commit:
                    raise DiffError("base_mismatch")
                else:
                    entry["base_oid"] = commit
            entry["base_ref"] = spec.get("base_ref")
            if source == "dispatch" and not entry["base_oid"]:
                entry["base_oid"] = entry["head"]
            result.append(entry)
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            raise Refused(exc.code if isinstance(exc, DiffError) else "invalid_repo_entry") from None
    return result


@git_session
def dispatch_snapshot(task, reg, path, kind, values):
    """Sample before the worker starts, including the cleanliness of a newly created checkout."""
    grant = dispatch_grant(path, kind) if kind else None
    scope = {**task, "diff_workspace": grant}
    entries = registrations(scope, reg, values, "dispatch") if values else []
    try:
        found = locate(path, roots(scope, reg))
        if found:
            item = entry_for(scope, found, source="dispatch")
            item["base_oid"] = item["head"]
            if kind == "new_worktree" and not git(found[0], "status", "--porcelain=v1", "-uall",
                                                   "--ignore-submodules=all"):
                item["ownership"] = "exclusive"
            if not any(e["repo_id"] == item["repo_id"] for e in entries):
                entries.append(item)
            else:
                for entry in entries:
                    if entry["repo_id"] == item["repo_id"]:
                        entry["ownership"] = item["ownership"]
    except (DiffError, OSError):
        pass  # Unsupported metadata must not prevent an otherwise valid dispatch.
    return grant, entries


def bind_dispatch(task, snapshot):
    if snapshot is None:
        return
    grant, entries = snapshot
    task["diff_epoch"] = task.get("diff_epoch", 0) + 1
    if grant:
        task["diff_workspace"] = grant
    else:
        task.pop("diff_workspace", None)
    for entry in entries:
        entry["repo_id"] = key("r", task["id"], entry["repo_id"])
    merge_entries(task, entries)
