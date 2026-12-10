"""Discover authorized working copies and index the three diff layers."""
from __future__ import annotations

from bisect import insort
from collections.abc import Mapping
import os
from pathlib import Path
import re
import stat

from ..store import project_folders
from .task_evidence import bound_events
from .task_repos import DiffError, as_mapping, entry_for, epoch_of, git, inside, key, locate, oid, roots

SCOPES = ("committed", "working", "untracked")
TEXT_LIMIT = 256 << 10
DIFF = ["--no-ext-diff", "--no-textconv", "--ignore-submodules=dirty", "--submodule=short", "--find-renames"]


def visible(path):
    parts = Path(path).parts
    return bool(parts) and not Path(path).is_absolute() and all(
        p not in (".", "..", ".git", ".ssh", ".aws", ".gnupg", ".config", ".claude", ".codex",
                  ".dudu", ".npmrc", ".netrc", "credentials", "credentials.json", "auth.json",
                  "id_rsa", "id_ed25519") and not p.startswith(".env")
        and not p.lower().endswith((".pem", ".key", ".p12", ".pfx")) for p in parts)


def fingerprint(path):
    try:
        st = path.lstat()
        return [st.st_dev, st.st_ino, st.st_mode, st.st_nlink, st.st_size, st.st_ctime_ns, st.st_mtime_ns]
    except FileNotFoundError:
        return None


def warning(code, repo_id=None, scope="discovery"):
    return dict(code=code, repo_id=repo_id, scope=scope, retryable=code in (
        "git_unavailable", "evidence_partial", "worktree_missing", "stale_snapshot"))


def discover(task, reg, sessions, others, cache):
    allowed = roots(task, reg)
    repos, touched, warnings = {}, {}, []
    offsite = bool(task.get("remote") or task.get("self_hosted"))
    grant = as_mapping(task.get("diff_workspace"))
    grant_root = grant.get("root")
    scratch = (Path(grant_root)
               if grant.get("kind") == "scratchpad" and isinstance(grant_root, str) and grant_root
               and Path(grant_root) in allowed else None)
    probes = {}
    def probe(path):
        if path not in probes:
            if len(probes) >= 64:
                raise DiffError("discovery_limit")
            probes[path] = locate(path, allowed)
        return probes[path]

    def add(seed, source, alias=None, explicit=None):
        found = probe(seed)
        if not found:
            if explicit:
                warnings.append(warning("worktree_missing", explicit.get("repo_id")))
            return None
        root = str(found[0])
        if root not in repos:
            if len(repos) >= 32:
                raise DiffError("discovery_limit")
            entry = entry_for(task, found, source=source, alias=alias)
            if explicit:
                if explicit.get("repo_id") and explicit["repo_id"] != entry["repo_id"]:
                    warnings.append(warning("worktree_replaced", explicit["repo_id"]))
                    return None
                entry.update({k: explicit[k] for k in (
                    "base_ref", "base_oid", "ownership", "source", "commits") if k in explicit})
                if explicit.get("branch") != entry["branch"] and explicit.get("base_oid"):
                    warnings.append(warning("branch_changed", entry["repo_id"], "committed"))
                    entry.update(base_oid=None, ownership="shared")
            if scratch and found[0].is_relative_to(scratch):
                entry["ownership"] = "exclusive"
            entry.update(writes=[], gitdir=str(found[1]))
            repos[root] = entry
        return repos[root]

    def attempt(seed, source, alias=None, explicit=None):
        try:
            return add(seed, source, alias, explicit)
        except (OSError, RuntimeError, ValueError) as exc:
            warnings.append(warning(exc.code if isinstance(exc, DiffError) else "git_unavailable",
                                    explicit.get("repo_id") if explicit else None))
            return None

    raw_repos = task.get("repos")
    repo_items = [raw_repos] if isinstance(raw_repos, str) else raw_repos if isinstance(raw_repos, list) else []
    for entry in repo_items:
        if isinstance(entry, str):
            if entry:
                attempt(entry, "registered")
            continue
        if not isinstance(entry, Mapping):
            continue
        if entry.get("node") != "local":
            warnings.append(warning("node_collection_unsupported", entry.get("repo_id")))
        elif entry.get("epoch") == epoch_of(task):
            root = entry.get("root")
            if isinstance(root, str) and root:
                attempt(root, "registered", entry.get("alias"), entry)
            else:
                warnings.append(warning("worktree_missing", entry.get("repo_id")))
        else:
            warnings.append(warning("earlier_epoch", entry.get("repo_id")))
    if offsite:
        if not any(w["code"] == "node_collection_unsupported" for w in warnings):
            warnings.append(warning("node_collection_unsupported"))
        for entry in repos.values():
            entry["ownership"] = "shared"
        return {r["repo_id"]: r for r in repos.values()}, [], warnings
    legacy = None
    for field in ("worktree", "in_place", "repo"):
        val = task.get(field)
        if isinstance(val, str) and val:
            hit = attempt(val, "dispatch")
            legacy = legacy or hit
            if field == "worktree" and not hit:
                warnings.append(warning("worktree_unverified"))
    base = task.get("base")
    branch = task.get("branch")
    commit_ref = task.get("commit")
    if (legacy and isinstance(base, str) and base and isinstance(branch, str)
            and branch == legacy["branch"] and not legacy["base_oid"]):
        legacy["base_oid"] = oid(Path(legacy["root"]), base)
        legacy["base_ref"] = base if legacy["base_oid"] else None
    if legacy and isinstance(branch, str) and branch and branch != legacy["branch"]:
        legacy["commit_tip"] = oid(Path(legacy["root"]), "refs/heads/" + branch)
    if legacy and isinstance(commit_ref, str) and re.fullmatch("[a-fA-F0-9]{7,64}", commit_ref):
        legacy.setdefault("commits", []).append(commit_ref)
    for folder in project_folders(reg):
        attempt(folder["path"], "folder", folder["alias"])
    if scratch:
        pending = [(scratch, 0)]
        visited = 0
        while pending and visited < 128:
            parent, depth = pending.pop(0)
            if attempt(str(parent), "scratchpad") or depth == 3:
                continue
            with os.scandir(parent) as children:
                for child in children:
                    visited += 1
                    if visited >= 128:
                        warnings.append(warning("discovery_limit"))
                        break
                    if visible(child.name) and child.is_dir(follow_symlinks=False):
                        pending.append((Path(child.path), depth + 1))
    def permitted(op, path):
        if path is None or not path.is_absolute():
            return False
        here = Path(os.path.abspath(path))
        if not inside(here, allowed) or path.resolve() != here:
            return False
        boundary = max((p for p in allowed if here.is_relative_to(p)), key=lambda p: len(p.parts))
        return here == boundary and op in ("probe", "commit") or visible(str(here.relative_to(boundary)))

    try:
        events, partial = bound_events(task, sessions, others, cache, [str(p) for p in allowed], permitted)
    except (OSError, ValueError, RuntimeError):
        events, partial = [], True
    if partial:
        warnings.append(warning("evidence_partial"))
    for op, path, commit in events:
        lexical = Path(os.path.abspath(path))
        if not inside(lexical, allowed) or path.resolve() != lexical:
            continue
        boundary = max((p for p in allowed if lexical.is_relative_to(p)), key=lambda p: len(p.parts))
        relative = str(lexical.relative_to(boundary))
        is_file = op not in ("probe", "commit")
        if is_file and (not visible(relative) or lexical.is_dir()):
            continue
        entry = attempt(str(lexical.parent if is_file else lexical), "tool")
        if entry:
            if is_file:
                rel = str(lexical.relative_to(entry["root"]))
                if visible(rel) and rel not in entry["writes"]:
                    entry["writes"].append(rel)
            elif commit:
                entry.setdefault("commits", []).append(commit)
        elif is_file and not (lexical.parent / ".git").exists():
            touched[(relative, op)] = dict(path=relative, operation=op, evidence="tool_success",
                                           availability="metadata_only" if lexical.exists() else "deleted")
    if not repos and not touched and not warnings:
        warnings.append(warning("no_evidence"))
    warnings = [dict(items) for items in dict.fromkeys(tuple(w.items()) for w in warnings)]
    return {r["repo_id"]: r for r in repos.values()}, [touched[k] for k in sorted(touched)], warnings


def records(data, porcelain=False):
    fields = iter(data.split(b"\0"))
    for field in fields:
        if not field:
            continue
        if porcelain:
            status, name = field[:2].decode("ascii"), os.fsdecode(field[3:])
        else:
            raw = next(fields, None)
            if not raw:
                break
            status, name = field.decode("ascii"), os.fsdecode(raw)
        old = None
        if "R" in status or "C" in status:
            raw = next(fields, None)
            if not raw:
                break
            old = os.fsdecode(raw)
            if not porcelain:
                old, name = name, old
        yield status, name, old


def numstats(data):
    fields = iter(data.split(b"\0"))
    result = {}
    for field in fields:
        if not field:
            continue
        plus, minus, path = field.split(b"\t", 2)
        if not path:
            next(fields, None)
            path = next(fields, None)
            if not path:
                break
        result[os.fsdecode(path)] = (None, None) if plus == b"-" else (int(plus), int(minus))
    return result


def comparison(root, commit):
    parents = git(root, "rev-list", "--parents", "-n1", commit).split()
    if len(parents) > 1:
        return ["diff", parents[1].decode(), commit]
    return ["diff-tree", "--root", "-r", "--no-commit-id", commit]


def index_repo(entry, observed=False, single=None):
    root = Path(entry["root"])
    rid, head = entry["repo_id"], entry["head"]
    exclusive = entry["ownership"] == "exclusive"
    selected = sorted(entry["writes"], key=os.fsencode)
    whole_tree = exclusive or observed
    files, commits, warnings = {}, [], []
    limited = set()
    ordered = []

    def index_data(scope, *args):
        data, cut = git(root, *args, partial=True)
        if cut:
            limited.add(scope)
            data = data[:data.rfind(b"\0") + 1]
        return data

    segments = []
    base = entry["base_oid"]
    if (exclusive or observed) and base and head:
        span = base + "..." + head
        if git(root, "merge-base", base, head, optional=True):
            segments = [(["diff", span], None)]
            commits = git(root, "rev-list", "--topo-order", "--max-count=2001", base + ".." + head).decode().split()
            if len(commits) > 2000:
                warnings.append(warning("index_limit", rid, "committed"))
                commits = commits[:2000]
        else:
            warnings.append(warning("invalid_base", rid, "committed"))
    else:
        verified_tip = entry.get("commit_tip") or head
        for ref in entry.get("commits", []):
            obj = oid(root, ref)
            if obj and verified_tip and git(root, "merge-base", obj, verified_tip, optional=True).strip() == obj.encode():
                if obj not in commits:
                    commits.append(obj)
                    segments.append((comparison(root, obj), obj))
            else:
                warnings.append(warning("invalid_object", rid, "committed"))
        if exclusive and head and not base:
            warnings.append(warning("missing_base", rid, "committed"))
    if single:
        if single not in commits:
            raise DiffError("not_found")
        segments = [(comparison(root, single), single)]

    def add(scope, stage, status, path, old, cmd, stats=None, commit=None):
        if not visible(path) or old and not visible(old):
            return
        sort_key = SCOPES.index(scope), os.fsencode(path)
        if sort_key not in files:
            if len(ordered) == 2000:
                if sort_key >= ordered[-1]:
                    limited.add(scope)
                    return
                last = ordered.pop()
                limited.add(files.pop(last)["scope"])
            insort(ordered, sort_key)
        row = files.setdefault(sort_key, dict(path_key=key("p", rid, path), path=path, old_path=old,
            scope=scope, status=status, attribution="task" if exclusive or (scope == "committed" and commit)
            else "observed", parts=[]))
        preview = "binary" if cmd and stats == (None, None) else "text"
        plus, minus = stats or (None, None)
        fp = None
        if scope != "committed":
            fp = fingerprint(root / path)
            if scope == "untracked":
                if not fp or not stat.S_ISREG(fp[2]) or fp[3] != 1:
                    preview = "special_file"
                elif fp[4] > TEXT_LIMIT:
                    preview = "too_large"
                elif fp[4] == 0:
                    preview = "empty"
            if status in ("DD", "AU", "UD", "UA", "DU", "AA", "UU"):
                preview = "unmerged"
        part = dict(file_id=key("f", rid, scope, stage, old, path, commit, observed), stage=stage,
                    preview=preview, plus=plus, minus=minus, commit=commit,
                    _cmd=cmd, _fp=fp)
        row["parts"].append(part)

    for cmd, commit in segments:
        counts = numstats(index_data("committed", *cmd, *DIFF, "--numstat", "-z", "--"))
        for status, path, old in records(index_data("committed", *cmd, *DIFF, "--name-status", "-z", "--")):
            add("committed", "committed", status, path, old, cmd, counts.get(path), commit)
    if not single and (whole_tree or selected):
        paths = [] if whole_tree else selected
        state = list(records(index_data("index", "status", "--porcelain=v1", "-z", "-uall", "--ignore-submodules=dirty",
                                 "--", *paths), porcelain=True))
        for stage, col, cmd in (("staged", 0, ["diff", "--cached"]), ("unstaged", 1, ["diff"])):
            dirty = [r for r in state if r[0] != "??" and r[0][col] != " "]
            if dirty:
                counts = numstats(index_data("working", *cmd, *DIFF, "--numstat", "-z", "--", *paths))
                for status, path, old in dirty:
                    if whole_tree or path in selected:
                        add("working", stage, status, path, old, cmd, counts.get(path))
        for status, path, old in state:
            if status == "??" and (whole_tree or path in selected):
                add("untracked", "untracked", status, path, old, None)
    rows = [files[k] for k in ordered]
    warnings.extend(warning("index_limit", rid, scope) for scope in sorted(limited))
    return rows, commits, warnings
