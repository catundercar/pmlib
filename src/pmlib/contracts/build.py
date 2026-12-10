"""Content identity of the shared producer, including installations without Git metadata."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path


def _source_sha(package: Path) -> str:
    # The standalone package adds its own metadata, entry point, RPC and installer.
    # Include all shared Python sources and wire schemas, independent of checkout path or EOL.
    adapters = {"__init__.py", "__main__.py", "rpc.py", "installer.py"}
    sources = []
    for directory, dirs, files in os.walk(package):
        dirs[:] = [d for d in dirs if d not in {"__pycache__", "skill_data", ".git"}]
        for name in files:
            path = Path(directory) / name
            rel = path.relative_to(package).as_posix()
            if rel in adapters or name.startswith("test_"):
                continue
            if name.endswith(".py") or (path.parent == package / "contracts" and name.endswith(".schema.json")):
                sources.append(rel)
    digest = hashlib.sha256()
    for rel in sorted(sources):
        data = (package / rel).read_bytes().replace(b"\r\n", b"\n")
        digest.update(rel.encode("utf-8") + b"\0" + hashlib.sha256(data).digest())
    return digest.hexdigest()


# A long-running RPC/CLI process keeps the identity of the version it loaded at startup.
_SOURCE_SHA = _source_sha(Path(__file__).resolve().parents[1])


def runtime_identity() -> dict:
    """Return comparable v1 state fields. source_sha hashes core contents, not a repository HEAD."""
    return {"source_sha": _SOURCE_SHA, "build_id": f"sha256:{_SOURCE_SHA}",
            "capabilities": ["advisor", "task_archive"]}
