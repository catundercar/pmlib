"""Subprocess runner for `pm.py secret run`: env/0600-tempfile injection + streaming redaction. Layer 1.

Invariants:
- Secret plaintext is injected ONLY via child `env` (or 0600 temp files for `[files]` declarations), NEVER in `argv`.
- When `redact=True` (default and mandatory for agents/services), child stdout and stderr are piped through
  independent `StreamRedactor` instances before writing to parent streams.
- Child exit code is propagated verbatim (signals map to `128 + signum` on POSIX).
- Temporary secret files are always cleaned up on normal exit, exception, or SIGTERM/SIGINT.
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass
import os
from pathlib import Path
import signal
import stat
import subprocess
import sys
import tempfile
import threading
from typing import Any, Callable, Mapping, Sequence

from .. import osutil
from ..errors import Refused
from .redact import Redactor

READ_CHUNK_BYTES = 4096


@dataclass
class _TempSecretFile:
    """Owned temporary secret file tracked by its original open fd and `(st_dev, st_ino)` identity."""

    path: Path
    fd: int
    dev: int
    ino: int
    size: int


def _make_private_temp_dir() -> Path:
    old_umask = None if osutil.WINDOWS else os.umask(0o077)
    try:
        raw_dir = tempfile.mkdtemp(prefix="dudu-secrets-")
    finally:
        if old_umask is not None:
            os.umask(old_umask)
    path = Path(raw_dir)
    if not osutil.WINDOWS:
        with contextlib.suppress(OSError):
            os.chmod(path, 0o700)
    return path


def _write_temp_secret_file(value: str, *, temp_dir: Path) -> _TempSecretFile:
    payload = value.encode("utf-8")
    old_umask = None if osutil.WINDOWS else os.umask(0o077)
    try:
        fd, raw_path = tempfile.mkstemp(prefix="secret-", suffix=".tmp", dir=str(temp_dir))
    finally:
        if old_umask is not None:
            os.umask(old_umask)
    path = Path(raw_path)
    try:
        os.set_inheritable(fd, False)
        if not osutil.WINDOWS:
            with contextlib.suppress(OSError):
                os.fchmod(fd, 0o600)
        view = memoryview(payload)
        written = 0
        while written < len(view):
            n = os.write(fd, view[written:])
            if n <= 0:
                raise OSError("short write to temporary secret file")
            written += n
        with contextlib.suppress(OSError):
            os.fsync(fd)
        st = os.fstat(fd)
    except BaseException:
        with contextlib.suppress(OSError):
            os.close(fd)
        with contextlib.suppress(OSError):
            path.unlink()
        raise
    return _TempSecretFile(path=path, fd=fd, dev=st.st_dev, ino=st.st_ino, size=len(payload))


def _cleanup_temp_files(entries: Sequence[_TempSecretFile], temp_dir: Path | None) -> None:
    """Zero-overwrite strictly via the retained original fd and unlink only if `lstat` matches `(dev, ino)`."""
    for item in entries:
        try:
            st = os.fstat(item.fd)
            if st.st_dev == item.dev and st.st_ino == item.ino:
                zero_len = max(item.size, st.st_size)
                if zero_len > 0:
                    os.lseek(item.fd, 0, os.SEEK_SET)
                    rem = zero_len
                    buf = b"\x00" * min(zero_len, 4096)
                    while rem > 0:
                        chunk = buf if rem >= len(buf) else b"\x00" * rem
                        n = os.write(item.fd, chunk)
                        if n <= 0:
                            break
                        rem -= n
                    with contextlib.suppress(OSError):
                        os.fsync(item.fd)
        except OSError:
            pass
        finally:
            with contextlib.suppress(OSError):
                os.close(item.fd)

        try:
            lst = os.lstat(item.path)
            if not stat.S_ISLNK(lst.st_mode) and lst.st_dev == item.dev and lst.st_ino == item.ino:
                os.unlink(item.path)
        except OSError:
            pass

    if temp_dir is not None:
        with contextlib.suppress(OSError):
            temp_dir.rmdir()


def _pump_stream(
    pipe: Any,
    writer: Callable[[bytes], None],
    redactor: Redactor,
) -> None:
    stream = redactor.stream()
    fd = pipe.fileno() if hasattr(pipe, "fileno") else None
    try:
        while True:
            if fd is not None:
                chunk = os.read(fd, READ_CHUNK_BYTES)
            else:
                chunk = pipe.read(READ_CHUNK_BYTES)
            if not chunk:
                break
            out = stream.feed(chunk)
            if out:
                writer(out)
        tail = stream.flush()
        if tail:
            writer(tail)
    except OSError:
        pass
    finally:
        with contextlib.suppress(OSError):
            pipe.close()


def _make_byte_writer(target: Any, *, is_stderr: bool = False) -> Callable[[bytes], None]:
    """Adapt either a raw binary stream, `BufferOutput`, or `StdOutput` into a thread-safe byte writer."""
    if hasattr(target, "write") and hasattr(target, "flush") and not hasattr(target, "err_line"):
        def _write_raw(data: bytes) -> None:
            target.write(data)
            target.flush()
        return _write_raw

    # `Context.out` (`StdOutput` or `BufferOutput`)
    if hasattr(target, "_out") and hasattr(target, "_err"):
        stream = target._err() if is_stderr else target._out()
        buf = getattr(stream, "buffer", None)
        if buf is not None:
            def _write_buf(data: bytes) -> None:
                buf.write(data)
                buf.flush()
            return _write_buf
        def _write_std_text(data: bytes) -> None:
            stream.write(data.decode("utf-8", errors="replace"))
            stream.flush()
        return _write_std_text

    def _write_port(data: bytes) -> None:
        text = data.decode("utf-8", errors="replace")
        if is_stderr:
            target.err(text)
        else:
            target.write(text)
    return _write_port


def _exit_code(returncode: int) -> int:
    if returncode < 0:
        return 128 + (-returncode)
    return int(returncode)


def run_with_secrets(
    ctx: Any,
    argv: Sequence[str],
    *,
    env_map: Mapping[str, str],
    file_map: Mapping[str, str] | None = None,
    redact_pairs: Sequence[tuple[str, str]] = (),
    redact: bool = True,
    cwd: str | Path | None = None,
    base_env: Mapping[str, str] | None = None,
    stdout_target: Any = None,
    stderr_target: Any = None,
) -> int:
    """Execute `argv` with secret env vars injected, streaming redacted stdout/stderr and returning exit code."""
    cmd = [str(a) for a in argv]
    if not cmd or not cmd[0]:
        raise Refused("command cannot be empty")

    child_env = dict(base_env if base_env is not None else ctx.procs.clean_session_env())
    child_env.update({str(k): str(v) for k, v in env_map.items()})

    temp_files: list[_TempSecretFile] = []
    temp_dir: Path | None = None
    file_items = dict(file_map) if file_map else {}
    redactor = Redactor(redact_pairs) if redact else Redactor(())

    proc: subprocess.Popen[Any] | None = None
    prev_handlers: dict[int, Any] = {}
    is_main_thread = threading.current_thread() is threading.main_thread()

    def _forward_signal(signum: int, _frame: Any) -> None:
        if proc is not None and proc.poll() is None:
            with contextlib.suppress(OSError):
                proc.send_signal(signum)

    try:
        if file_items:
            temp_dir = _make_private_temp_dir()
        for env_key, secret_val in file_items.items():
            assert temp_dir is not None
            tmp = _write_temp_secret_file(str(secret_val), temp_dir=temp_dir)
            temp_files.append(tmp)
            child_env[str(env_key)] = str(tmp.path)

        if is_main_thread:
            for sig_name in ("SIGTERM", "SIGINT"):
                sig = getattr(signal, sig_name, None)
                if sig is not None:
                    with contextlib.suppress(OSError, ValueError):
                        prev_handlers[sig] = signal.getsignal(sig)
                        signal.signal(sig, _forward_signal)

        inherit_stdio = (
            not redact
            and stdout_target is None
            and stderr_target is None
            and hasattr(ctx.out, "_out")
        )
        try:
            if inherit_stdio:
                proc = subprocess.Popen(
                    cmd,
                    env=child_env,
                    cwd=str(cwd) if cwd is not None else None,
                )
                return _exit_code(proc.wait())

            proc = subprocess.Popen(
                cmd,
                env=child_env,
                cwd=str(cwd) if cwd is not None else None,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        except FileNotFoundError as err:
            raise Refused(f"command not found: {cmd[0]}") from err
        except OSError as err:
            raise Refused(f"failed to start command {cmd[0]}: {err}") from err

        out_writer = _make_byte_writer(stdout_target if stdout_target is not None else ctx.out, is_stderr=False)
        err_writer = _make_byte_writer(stderr_target if stderr_target is not None else ctx.out, is_stderr=True)

        assert proc.stdout is not None and proc.stderr is not None
        t_out = threading.Thread(target=_pump_stream, args=(proc.stdout, out_writer, redactor), daemon=True)
        t_err = threading.Thread(target=_pump_stream, args=(proc.stderr, err_writer, redactor), daemon=True)
        t_out.start()
        t_err.start()
        rc = proc.wait()
        t_out.join()
        t_err.join()
        return _exit_code(rc)
    finally:
        for sig, prev in prev_handlers.items():
            with contextlib.suppress(OSError, ValueError):
                signal.signal(sig, prev)
        _cleanup_temp_files(temp_files, temp_dir)
