"""Content identity of the shared producer, including installations without Git metadata."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import threading
import time

_ADAPTERS = frozenset({"__init__.py", "__main__.py", "rpc.py", "installer.py"})
_SKIP_DIRS = frozenset({"__pycache__", "skill_data", ".git"})
_SHA_LOCK = threading.Lock()
# Per-file content digest cache: path_str -> (ino, mtime_ns, ctime_ns, size, safe_cached, sha256_bytes)
_FILE_DIGEST_CACHE: dict[str, tuple[int, int, int, int, bool, bytes]] = {}
# Per-package tree digest cache: pkg_str -> (dir_checks, file_checks, hex_digest)
# dir_checks: tuple[(dir_path_str, ino, mtime_ns)]
# file_checks: tuple[(file_path_str, ino, mtime_ns, ctime_ns, size)]
_PKG_DIGEST_CACHE: dict[
    str,
    tuple[
        tuple[tuple[str, int, int], ...],
        tuple[tuple[str, int, int, int, int], ...],
        str,
    ],
] = {}
_RACY_NS = 50_000_000
_RACY_SEC_NS = 1_050_000_000


def _racy_window_ns(mtime_ns: int, ctime_ns: int) -> int:
    if max(mtime_ns, ctime_ns) % 1_000_000_000 == 0:
        return _RACY_SEC_NS
    return _RACY_NS


def _file_sha256(path_str: str, st: os.stat_result, now_ns: int) -> bytes:
    ino, mtime_ns, ctime_ns, size = st.st_ino, st.st_mtime_ns, st.st_ctime_ns, st.st_size
    with _SHA_LOCK:
        hit = _FILE_DIGEST_CACHE.get(path_str)
    if hit is not None and hit[4] and hit[0] == ino and hit[1] == mtime_ns and hit[2] == ctime_ns and hit[3] == size:
        return hit[5]
    with open(path_str, "rb") as f:
        data = f.read().replace(b"\r\n", b"\n")
    d = hashlib.sha256(data).digest()
    safe = (now_ns - max(mtime_ns, ctime_ns)) >= _racy_window_ns(mtime_ns, ctime_ns)
    with _SHA_LOCK:
        if len(_FILE_DIGEST_CACHE) > 2048:
            _FILE_DIGEST_CACHE.clear()
        _FILE_DIGEST_CACHE[path_str] = (ino, mtime_ns, ctime_ns, size, safe, d)
    return d


def _source_sha(package: Path) -> str:
    # The standalone package adds its own metadata, entry point, RPC and installer.
    # Include all shared Python sources and wire schemas, independent of checkout path or EOL.
    pkg_str = str(package)
    stat_fn = os.stat
    with _SHA_LOCK:
        cached = _PKG_DIGEST_CACHE.get(pkg_str)
    if cached is not None:
        dir_checks, file_checks, hex_cached = cached
        hit = True
        try:
            for dpath, dino, dmt in dir_checks:
                st = stat_fn(dpath)
                if st.st_ino != dino or st.st_mtime_ns != dmt:
                    hit = False
                    break
            if hit:
                for fpath, fino, fmt, fct, fsz in file_checks:
                    st = stat_fn(fpath)
                    if st.st_mtime_ns != fmt or st.st_size != fsz or st.st_ino != fino or st.st_ctime_ns != fct:
                        hit = False
                        break
        except OSError:
            hit = False
        if hit:
            return hex_cached

    now_ns = time.time_ns()
    dir_checks_list: list[tuple[str, int, int]] = []
    entries: list[tuple[str, str, os.stat_result]] = []
    contracts_dir = os.path.join(pkg_str, "contracts")
    stack: list[tuple[str, str]] = [(pkg_str, "")]

    while stack:
        cur_dir, rel_prefix = stack.pop()
        try:
            dst = stat_fn(cur_dir)
            dir_checks_list.append((cur_dir, dst.st_ino, dst.st_mtime_ns))
            with os.scandir(cur_dir) as it:
                for e in it:
                    name = e.name
                    if e.is_dir(follow_symlinks=False):
                        if name not in _SKIP_DIRS:
                            sub_rel = f"{rel_prefix}/{name}" if rel_prefix else name
                            stack.append((e.path, sub_rel))
                        continue
                    if name.startswith("test_"):
                        continue
                    if name.endswith(".py"):
                        rel = f"{rel_prefix}/{name}" if rel_prefix else name
                        if rel in _ADAPTERS:
                            continue
                    elif cur_dir == contracts_dir and name.endswith(".schema.json"):
                        rel = f"{rel_prefix}/{name}" if rel_prefix else name
                    else:
                        continue
                    try:
                        st = e.stat()
                    except OSError:
                        continue
                    entries.append((rel, e.path, st))
        except OSError:
            continue

    entries.sort(key=lambda x: x[0])
    all_safe = all(
        (now_ns - max(st.st_mtime_ns, st.st_ctime_ns)) >= _racy_window_ns(st.st_mtime_ns, st.st_ctime_ns)
        for _, _, st in entries
    )

    digest = hashlib.sha256()
    for rel, path_str, st in entries:
        digest.update(rel.encode("utf-8") + b"\0" + _file_sha256(path_str, st, now_ns))
    hex_out = digest.hexdigest()
    if all_safe:
        dir_t = tuple(dir_checks_list)
        file_t = tuple((p, st.st_ino, st.st_mtime_ns, st.st_ctime_ns, st.st_size) for _, p, st in entries)
        with _SHA_LOCK:
            if len(_PKG_DIGEST_CACHE) > 32:
                _PKG_DIGEST_CACHE.clear()
            _PKG_DIGEST_CACHE[pkg_str] = (dir_t, file_t, hex_out)
    return hex_out


# A long-running RPC/CLI process keeps the identity of the version it loaded at startup.
_SOURCE_SHA = _source_sha(Path(__file__).resolve().parents[1])


def runtime_identity() -> dict:
    """Return comparable v1 state fields. source_sha hashes core contents, not a repository HEAD."""
    return {"source_sha": _SOURCE_SHA, "build_id": f"sha256:{_SOURCE_SHA}",
            "capabilities": ["advisor", "task_archive", "operations", "quick_project_link", "approval_policy"]}
