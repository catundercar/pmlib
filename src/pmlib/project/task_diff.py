"""Task-diff/v1 manifests and paged file previews shared by both CLI entry points."""
from __future__ import annotations

from collections.abc import Mapping
import contextlib
import errno
import json
import os
from pathlib import Path
import re
import secrets
import stat
import time
import tempfile

from .task_diff_index import DIFF, SCOPES, TEXT_LIMIT, discover, fingerprint, index_repo, warning
from ..agents.sessions import sessions_reader
from ..store import write_atomic
from .task_repos import (
    DiffError,
    epoch_of,
    git,
    git_session,
    key,
    oid,
    roots,
    task_prior_session_ids,
    task_repos_entries,
    task_session_id,
)

SCHEMA = "task-diff/v1"
TTL = 300


def options(parser):
    parser.add_argument("--view", choices=("summary", "files", "patch"), default="summary")
    for name in ("snapshot", "repo-id", "file-id", "cursor"):
        parser.add_argument("--" + name)
    parser.add_argument("--stage", choices=("committed", "staged", "unstaged", "untracked"))
    parser.add_argument("--scope", choices=SCOPES)
    parser.add_argument("--list", dest="list_kind", choices=("commits",))
    parser.add_argument("--attribution", choices=("observed",))


def selectors(args):
    return {k: getattr(args, k, None) for k in
            ("view", "snapshot", "repo_id", "file_id", "scope", "stage", "cursor", "list_kind", "attribution")}


def error(code):
    return {"schema": SCHEMA, "error": {"code": code, "retryable": code in ("expired", "stale_snapshot")}}


def _page(rows, context, cursor, limit, budget=60 << 10):
    start = 0
    if cursor:
        m = re.fullmatch(r"(\d{1,9})\.(c_[a-f0-9]{32})", cursor)
        if not m or m[2] != key("c", context, int(m[1])):
            raise DiffError("invalid_cursor")
        start = int(m[1])
    page, used, count = [], 0, 0
    next_cursor = None
    for count, row in enumerate(rows, 1):
        if count <= start:
            continue
        size = len(json.dumps(row, ensure_ascii=True)) + 2
        if size > budget:
            raise DiffError("page_budget")
        if len(page) >= limit or used + size > budget:
            offset = count - 1
            next_cursor = str(offset) + "." + key("c", context, offset)
            break
        page.append(row)
        used += size
    if start > count:
        raise DiffError("invalid_cursor")
    return page, next_cursor


def _write(path, value):
    data = json.dumps(value, separators=(",", ":")).encode()
    if len(data) > 16 << 20:
        raise DiffError("index_limit")
    write_atomic(path, data)


def _prune(directory):
    files = []
    for path in directory.iterdir():
        try:
            st = path.stat()
            if time.time() - st.st_mtime > TTL:
                path.unlink(missing_ok=True)
            else:
                files.append((st.st_mtime, st.st_size, path))
        except FileNotFoundError:
            continue
    used = 0
    for _, size, path in sorted(files, reverse=True):
        used += size
        if used > 48 << 20:
            path.unlink(missing_ok=True)


def _version(entry):
    return [oid(Path(entry["root"]), "HEAD"), fingerprint(Path(entry["gitdir"]) / "HEAD"), fingerprint(Path(entry["gitdir"]) / "index")]


def _sample(entry, *, observed=False, single=None):
    for _ in range(2):
        version = _version(entry)
        rows, commits, warnings = index_repo(entry, observed, single)
        if version == _version(entry):
            return dict(rows=rows, commits=commits, version=version,
                        truncated=any(w["code"] == "index_limit" for w in warnings)), warnings
    raise DiffError("stale_snapshot")


def _card(entry, rows, failed):
    parts = [p for row in rows for p in row["parts"]]
    card = {k: entry[k] for k in ("repo_id", "alias", "ownership", "branch", "base_oid", "head", "source")}
    card.update(files=len({row["path_key"] for row in rows}),
                counts={s: sum(row["scope"] == s for row in rows) for s in SCOPES},
                stats_complete=not failed and all(p["plus"] is not None for p in parts),
                unconfirmed=sum(row["attribution"] == "observed" for row in rows))
    for k in ("plus", "minus"):
        known = [p[k] for p in parts if p[k] is not None]
        card[k] = sum(known) if known or not parts else None
    card["state"] = ("partial" if failed else "detected_only" if entry["ownership"] == "shared"
                     and not entry["writes"] and not entry.get("commits") else "ok")
    return card


def _untracked(root, path, fp):
    if not hasattr(os, "O_NOFOLLOW") or os.open not in os.supports_dir_fd:
        raise DiffError("unsupported_file_platform")
    if not fp or fp[4] > TEXT_LIMIT or not stat.S_ISREG(fp[2]) or fp[3] != 1:
        raise DiffError("special_file")
    with contextlib.ExitStack() as stack:
        def opened(name, flags, parent=None):
            try:
                fd = os.open(name, flags | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
            except OSError as exc:
                if exc.errno in (errno.ENOENT, errno.ENOTDIR, errno.ELOOP, errno.ESTALE):
                    raise DiffError("stale_snapshot") from None
                raise DiffError("file_unavailable") from None
            stack.callback(os.close, fd)
            return fd
        parent = opened(root, os.O_RDONLY | os.O_DIRECTORY)
        for component in Path(path).parts[:-1]:
            parent = opened(component, os.O_RDONLY | os.O_DIRECTORY, parent)
        fd = opened(Path(path).name, os.O_RDONLY, parent)
        st = os.fstat(fd)
        if [st.st_dev, st.st_ino, st.st_mode, st.st_nlink, st.st_size, st.st_ctime_ns, st.st_mtime_ns] != fp:
            raise DiffError("stale_snapshot")
        with os.fdopen(fd, "rb", closefd=False) as stream:
            data = stream.read(TEXT_LIMIT + 1)
        if len(data) != fp[4]:
            raise DiffError("stale_snapshot")
        if b"\0" in data:
            raise DiffError("binary")
        try:
            return data.decode("utf-8")
        except UnicodeError:
            raise DiffError("binary") from None


def _lines(text, untracked):
    old, new = 0, 0
    in_hunk = False
    raw_lines = text.split("\n")
    for i, raw in enumerate(raw_lines):
        terminated = i < len(raw_lines) - 1
        if not terminated and not raw:
            break
        eol = "none" if not terminated else "crlf" if raw.endswith("\r") else "lf"
        line = raw[:-1] if eol == "crlf" else raw
        a = b = None
        if untracked:
            kind, b = "add", i + 1
        elif line.startswith("@@ "):
            m = re.match(r"@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@", line)
            if m:
                old, new = int(m[1]), int(m[2])
                in_hunk = True
            kind = "hunk"
        elif in_hunk and line.startswith(("+", "-", " ")):
            sign, line = line[0], line[1:]
            kind = {"+": "add", "-": "del", " ": "context"}[sign]
            if sign != "+":
                a, old = old, old + 1
            if sign != "-":
                b, new = new, new + 1
        else:
            kind = "meta"
        for pos in range(0, max(1, len(line)), 2048):
            more = pos + 2048 < len(line)
            item = dict(kind=kind, old_line=a, new_line=b, text=line[pos:pos + 2048])
            if pos or more:
                item.update(part_index=pos // 2048, continued=more)
            if not more:
                item["eol"] = eol
            yield item


def _require_untracked(root, paths):
    if paths:
        data = git(root, "ls-files", "--others", "--exclude-standard", "-z", "--", *paths)
        if set(data.split(b"\0")[:-1]) != {os.fsencode(path) for path in paths}:
            raise DiffError("stale_snapshot")


def _patch(entry, row, part, version, frozen):
    root = Path(entry["root"])
    def validate():
        if part["stage"] == "committed":
            return
        if part["stage"] == "untracked":
            _require_untracked(root, [row["path"]])
        if _version(entry) != version or fingerprint(root / row["path"]) != part["_fp"]:
            raise DiffError("stale_snapshot")
    validate()
    if frozen.is_file():
        with frozen.open("rb") as stream:
            cut = stream.read(1) == b"1"
            text = stream.read((8 << 20) * 3).decode()
        validate()
        return text, cut, None
    if part["preview"] not in ("text", "empty"):
        return "", False, part["preview"]
    if part["stage"] == "untracked":
        try:
            text = _untracked(root, row["path"], part["_fp"])
        except DiffError as exc:
            if exc.code == "binary":
                return "", False, "binary"
            raise
        cut = False
    else:
        paths = [row["path"]] + ([row["old_path"]] if row["old_path"] else [])
        data, cut = git(root, *part["_cmd"], *DIFF, "--patch", "--", *paths, limit=8 << 20, partial=True)
        if cut:
            data = data.rpartition(b"\n")[0] + b"\n"
        text = data.decode("utf-8", errors="replace")
    validate()
    with tempfile.NamedTemporaryFile(dir=frozen.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write((b"1" if cut else b"0") + text.encode())
            stream.flush()
            try:
                os.link(tmp, frozen)
            except FileExistsError:
                return _patch(entry, row, part, version, frozen)
        finally:
            tmp.unlink(missing_ok=True)
    return text, cut, None


def _public(row):
    display = {k: os.fsencode(v).decode(errors="backslashreplace") for k, v in row.items()
               if k in ("path", "old_path") and v is not None}
    return {**row, **display, "parts": [{k: v for k, v in p.items() if not k.startswith("_")} for p in row["parts"]]}


@git_session
def query(store, sessions, slug, task, reg, *, view="summary", snapshot=None, repo_id=None, file_id=None,
          scope=None, stage=None, cursor=None, commit=None, limit=200, list_kind=None, attribution=None):
    if (view not in ("summary", "files", "patch") or scope not in (*SCOPES, None)
            or list_kind not in ("commits", None) or attribution not in ("observed", None)
            or type(limit) is not int or not 1 <= limit <= 400 or (scope or list_kind) and view != "files"
            or stage is not None and (view != "patch" or stage not in ("committed", "staged", "unstaged", "untracked"))
            or view == "patch" and not file_id or file_id and view != "patch"
            or view != "summary" and not (snapshot and repo_id) or view == "summary" and (attribution or commit)
            or cursor and not snapshot):
        raise DiffError("invalid_request")
    tid = task["id"]
    directory = store.diff_cache_dir()
    directory.mkdir(parents=True, mode=0o700, exist_ok=True)
    sid = task_session_id(task)
    if sid and sessions is None:
        sessions = sessions_reader()
    others = set()
    for t in store.tasks():
        if not isinstance(t, Mapping) or t.get("id") == tid:
            continue
        other_sid = task_session_id(t)
        if other_sid:
            others.add(other_sid)
        others.update(task_prior_session_ids(t))
    entries, touched, warnings = discover(task, reg, sessions, others, directory)
    authority = key("a", slug, tid, epoch_of(task), [str(p) for p in roots(task, reg)], task.get("diff_workspace"),
                    task.get("session"), task.get("repos"), task.get("remote"), task.get("self_hosted"),
                    sorted(others & ({sid} if sid else set())))
    _prune(directory)
    if snapshot:
        if not re.fullmatch(r"s_[0-9a-f]{32}", snapshot):
            raise DiffError("not_found")
        try:
            manifest = json.loads((directory / snapshot).read_bytes())
        except FileNotFoundError:
            raise DiffError("expired") from None
        if manifest["authority"] != authority:
            raise DiffError("not_found")
        if time.time() - manifest["at"] > TTL:
            raise DiffError("expired")
    else:
        snapshot = "s_" + secrets.token_hex(16)
        samples, cards = {}, []
        for rid, entry in entries.items():
            try:
                sample, issues = _sample(entry)
                samples[rid] = sample
            except (DiffError, OSError) as exc:
                issues = [warning(exc.code if isinstance(exc, DiffError) else "git_unavailable", rid, "index")]
            warnings.extend(issues)
            card = _card(entry, samples.get(rid, {}).get("rows", []), bool(issues))
            card["truncated"] = any(w["code"] == "index_limit" for w in issues)
            cards.append(card)
        known = {c["repo_id"] for c in cards}
        for recorded in task_repos_entries(task):
            rid = recorded.get("repo_id")
            if rid and rid not in known and any(w["repo_id"] == rid for w in warnings):
                card = {k: recorded.get(k) for k in ("repo_id", "alias", "ownership", "branch", "source")}
                cards.append({**card, "files": None, "state": "unavailable", "stats_complete": False,
                              "plus": None, "minus": None, "counts": dict.fromkeys(SCOPES)})
        manifest = dict(at=time.time(), authority=authority, samples=samples, cards=cards,
                        touched=touched, warnings=warnings)
        _write(directory / snapshot, manifest)
    env = dict(schema=SCHEMA, view=view, project=slug, task=tid, snapshot=snapshot, state="ok",
               collected_at=manifest["at"])
    ctx = [snapshot, view, repo_id, file_id, scope, commit, attribution, list_kind]
    if view == "summary":
        cards = [c for c in manifest["cards"] if not repo_id or c["repo_id"] == repo_id]
        if repo_id and not cards:
            raise DiffError("not_found")
        used = len(json.dumps({**env, "repos": cards, "warnings": manifest["warnings"]}))
        touched, nxt = _page(manifest["touched"], ctx, cursor, min(100, limit), budget=(63 << 10) - used)
        if manifest["warnings"]:
            state = "partial"
        elif manifest["touched"]:
            state = "ok" if cards else "touched_only"
        else:
            state = "ok" if any(c["files"] for c in cards) else "empty"
        return {**env, "state": state, "repos": cards, "touched": touched,
                "warnings": manifest["warnings"], "next_cursor": nxt}
    entry = entries.get(repo_id)
    sample = manifest["samples"].get(repo_id)
    if not entry or not sample:
        raise DiffError("not_found")
    if _version(entry) != sample["version"]:
        raise DiffError("stale_snapshot")
    env["repo_id"] = repo_id
    if attribution or commit:
        variant = directory / (snapshot + "-" + repo_id + "-" + key("v", repo_id, attribution, commit))
        if variant.exists():
            sample = json.loads(variant.read_bytes())
        else:
            sample, _ = _sample(entry, observed=bool(attribution), single=commit)
            _write(variant, sample)
    if view == "files":
        env["truncated"] = sample.get("truncated", False)
        if list_kind:
            rows, nxt = _page(({"oid": c} for c in sample["commits"]), ctx, cursor, min(limit, 100))
            return {**env, "commits": rows, "next_cursor": nxt}
        rows, nxt = _page((_public(r) for r in sample["rows"] if not scope or r["scope"] == scope),
                          ctx, cursor, min(limit, 100))
        # Determine preview eligibility only for untracked files on the requested page.
        by_id = {p["file_id"]: (r["path"], p["_fp"]) for r in sample["rows"] if r["scope"] == "untracked"
                 for p in r["parts"]}
        page_paths = [by_id[p["file_id"]][0] for row in rows for p in row["parts"] if p["file_id"] in by_id]
        _require_untracked(Path(entry["root"]), page_paths)
        for row in rows:
            for part in row["parts"]:
                if part["file_id"] in by_id and part["preview"] == "text":
                    path, fp = by_id[part["file_id"]]
                    try:
                        _untracked(Path(entry["root"]), path, fp)
                    except DiffError as exc:
                        if exc.code != "binary":
                            raise
                        part["preview"] = "binary"
        return {**env, "files": rows, "next_cursor": nxt}
    if not attribution and not commit and not any(p["file_id"] == file_id for row in sample["rows"] for p in row["parts"]):
        # A file ID obtained from a filtered files page is sufficient to open it.
        for variant in directory.glob(snapshot + "-" + repo_id + "-*"):
            cached = json.loads(variant.read_bytes())
            if any(p["file_id"] == file_id for row in cached["rows"] for p in row["parts"]):
                sample = cached
                break
    for row in sample["rows"]:
        for part in row["parts"]:
            if part["file_id"] == file_id and (not stage or part["stage"] == stage):
                frozen = directory / (snapshot + "-patch-" + file_id)
                text, cut, reason = _patch(entry, row, part, sample["version"], frozen)
                lines, nxt = _page(_lines(text, part["stage"] == "untracked"), ctx, cursor, limit)
                return {**env, "file_id": file_id, "stage": part["stage"], "lines": lines,
                        "next_cursor": nxt, "truncated": cut and not nxt,
                        "reason": reason or ("patch_budget" if cut and not nxt else None)}
    raise DiffError("not_found")
