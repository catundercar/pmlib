"""Bounded Git reads shared by the change viewers."""
from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
import threading

DIFF_READ_MAX_BYTES = 2 * 1024 * 1024
GIT_TIMEOUT = 15
_REF_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._/+-]*$")
_STRIP_GIT_ENV = frozenset({
    "GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_COMMON_DIR",
    "GIT_OBJECT_DIRECTORY", "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_NAMESPACE", "GIT_PREFIX", "GIT_EXTERNAL_DIFF",
})


def _plain_ref(name: object) -> bool:
    return (
        isinstance(name, str)
        and bool(_REF_RE.match(name))
        and ".." not in name
        and "//" not in name
        and not name.endswith("/")
        and not name.endswith(".lock")
        and len(name) <= 255
    )


def _git_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k.upper() not in _STRIP_GIT_ENV}
    env["GIT_OPTIONAL_LOCKS"] = "0"
    env["GIT_TERMINAL_PROMPT"] = "0"
    env["LC_ALL"] = "C"
    return env


def _git_run(
    repo: Path,
    args: list[str],
    *,
    max_bytes: int = DIFF_READ_MAX_BYTES,
    timeout: float = GIT_TIMEOUT,
    literal_pathspecs: bool = False,
    restricted: bool = False,
    read_user_config: bool = False,
) -> tuple[bytes, bool, int | None]:
    cmd = [
        "git",
        *(["--literal-pathspecs"] if literal_pathspecs else []),
        "-C",
        str(repo),
        "-c",
        "core.fsmonitor=false",
        "-c",
        "core.quotepath=false",
        *args,
    ]
    env = _git_env()
    if restricted:
        env = {k: v for k, v in env.items() if not k.upper().startswith("GIT_")}
        env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull, GIT_ATTR_NOSYSTEM="1",
                   GIT_OPTIONAL_LOCKS="0", GIT_TERMINAL_PROMPT="0", GIT_NO_LAZY_FETCH="1",
                   GIT_ALLOW_PROTOCOL="", GIT_NO_REPLACE_OBJECTS="1", GIT_CEILING_DIRECTORIES=str(repo.parent))
        if read_user_config:
            for name in ("GIT_CONFIG_NOSYSTEM", "GIT_CONFIG_SYSTEM", "GIT_CONFIG_GLOBAL"):
                if name in os.environ:
                    env[name] = os.environ[name]
                else:
                    env.pop(name, None)
        cmd[1:1] = ["--no-pager", "-c", "core.hooksPath=" + os.devnull,
                    "-c", "core.attributesFile=" + os.devnull,
                    "-c", "submodule.recurse=false", "-c", "core.untrackedCache=false"]
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        stdin=subprocess.DEVNULL,
        env=env,
    )
    assert proc.stdout is not None
    timed_out = False

    def _on_timeout() -> None:
        nonlocal timed_out
        timed_out = True
        try:
            proc.kill()
        except OSError:
            pass

    timer = threading.Timer(timeout, _on_timeout)
    timer.daemon = True
    timer.start()
    buf = bytearray()
    truncated = False
    try:
        while True:
            need = (max_bytes + 1) - len(buf)
            if need <= 0:
                truncated = True
                try:
                    proc.terminate()
                except OSError:
                    pass
                break
            chunk = proc.stdout.read(min(65536, need))
            if not chunk:
                break
            buf.extend(chunk)
        if len(buf) > max_bytes:
            truncated = True
            del buf[max_bytes:]
            try:
                proc.terminate()
            except OSError:
                pass
    finally:
        try:
            proc.stdout.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            try:
                proc.kill()
            except OSError:
                pass
            proc.wait()
        timer.cancel()
    if timed_out:
        return bytes(buf), truncated, None
    return bytes(buf), truncated, (0 if truncated else proc.returncode)
