"""Persistent line-delimited JSON-RPC 2.0 server over stdio (`pm rpc` / `python3 -m pmlib.rpc`). Layer 4."""
from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Mapping, Sequence, TextIO

from . import cli, context, home as home_mod, installer, osutil
from .contracts.build import runtime_identity
from .errors import IdentityError, PmError, StoreError
from .views import state as state_view

PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603

# Terminal identity variables stripped when `strip_terminal_env` is True (default) so desktop UI / RPC callers
# never masquerade as a live worker, coordinator, or quick-session pane unless explicitly requested.
TERMINAL_IDENTITY_VARS = ("HC_TERMINAL_ID", "HERDR_PANE_ID", "HERDR_WORKSPACE_ID", "DUDU_QUICK_SESSION")

# Commands that call `os.execvp` or run long-lived loops / terminal session swaps: always isolated in a clean
# child process so the persistent RPC server process never exits or replaces itself.
SUBPROCESS_COMMANDS = frozenset({
    "claim",
    "dash",
    "deliver",
    "end-session",
    "mailbox-sync",
    "name-agent",
    "restore",
    "rotate",
    "seat",
    "start",
    "wait",
    "watch",
    "worker-agent",
    "worker-hub",
    "_deliver-ready",
    "_drain-endpoint",
})


class RpcParamsError(Exception):
    """Raised when RPC method parameters fail validation (`-32602`)."""


def try_parse_json(text: str) -> Any:
    """Parse `text` as JSON when non-empty and valid; otherwise return `None`."""
    stripped = (text or "").strip()
    if not stripped:
        return None
    try:
        return json.loads(stripped)
    except ValueError:
        return None


@contextlib.contextmanager
def _isolated_process_state(
    env_map: Mapping[str, str],
    *,
    cwd: str | Path | None = None,
    stdin_text: str = "",
    stdout_buf: io.StringIO | None = None,
    stderr_buf: io.StringIO | None = None,
):
    """Temporarily replace `os.environ`, working directory, and Python stdio streams for a single RPC call."""
    saved_env = dict(os.environ)
    saved_cwd: str | None = None
    if cwd is not None:
        saved_cwd = os.getcwd()
    out_stream = stdout_buf if stdout_buf is not None else io.StringIO()
    err_stream = stderr_buf if stderr_buf is not None else io.StringIO()
    saved_stdin, saved_stdout, saved_stderr = sys.stdin, sys.stdout, sys.stderr
    try:
        os.environ.clear()
        os.environ.update(env_map)
        if cwd is not None:
            os.chdir(cwd)
        sys.stdin = io.StringIO(stdin_text)
        sys.stdout = out_stream
        sys.stderr = err_stream
        yield out_stream, err_stream
    finally:
        sys.stdin = saved_stdin
        sys.stdout = saved_stdout
        sys.stderr = saved_stderr
        if saved_cwd is not None:
            with contextlib.suppress(OSError):
                os.chdir(saved_cwd)
        os.environ.clear()
        os.environ.update(saved_env)


def _build_request_env(params: Mapping[str, Any]) -> tuple[dict[str, str], str | None]:
    """Construct a fresh environment dict for an RPC request, reflecting current `os.environ` and `params`."""
    req_env = dict(os.environ)
    strip_term = params.get("strip_terminal_env", True)
    if not isinstance(strip_term, bool):
        raise RpcParamsError("strip_terminal_env must be a boolean")
    if strip_term:
        for key in TERMINAL_IDENTITY_VARS:
            req_env.pop(key, None)

    extra_env = params.get("env")
    if extra_env is not None:
        if not isinstance(extra_env, Mapping):
            raise RpcParamsError("env must be an object mapping variable names to strings")
        for k, v in extra_env.items():
            if v is None:
                req_env.pop(str(k), None)
            else:
                req_env[str(k)] = str(v)

    home_param = params.get("home")
    home_opt: str | None = None
    if home_param is not None:
        if not isinstance(home_param, str):
            raise RpcParamsError("home must be a string path")
        if home_param.strip():
            home_opt = home_param
            req_env["PM_HOME"] = home_opt
    return req_env, home_opt


def _should_run_in_subprocess(args: Sequence[str]) -> bool:
    """Return True if `args` invokes a command that calls `os.exec*`, runs a server/daemon, or blocks."""
    idx = 0
    if args[:1] == ["--home"] and len(args) > 2:
        idx = 2
    if idx >= len(args):
        return False
    cmd = args[idx]
    rest = args[idx + 1:]
    if any(tok in ("-h", "--help") for tok in args):
        return False
    if cmd == "deliver" and "--dry-run" in rest:
        return False
    if cmd == "helper" and rest[:1] == ["wait"]:
        return True
    if cmd == "quick" and rest[:1] and rest[0] in ("new", "start", "send", "promote"):
        return True
    return cmd in SUBPROCESS_COMMANDS


def _run_cli_subprocess(
    args: list[str],
    *,
    env: Mapping[str, str],
    cwd: str | None,
    stdin_text: str,
    timeout: float,
) -> dict[str, Any]:
    cmd = [sys.executable, "-m", "pmlib", *args]
    proc: subprocess.Popen[str] | None = None
    try:
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE if stdin_text else subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=dict(env),
            cwd=cwd,
            **osutil.own_group(background=True),
        )
        out_str, err_str = proc.communicate(input=stdin_text if stdin_text else None, timeout=timeout)
        code = int(proc.returncode if proc.returncode is not None else 0)
    except subprocess.TimeoutExpired as exc:
        if proc is not None:
            osutil.stop_group(proc)
        partial_out = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        partial_err = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        msg = f"RPC subprocess timed out after {timeout:g}s: {' '.join(args)}\n"
        out_str = partial_out
        err_str = (partial_err + msg) if partial_err else msg
        code = 124
    except OSError as exc:
        out_str = ""
        err_str = f"{exc}\n"
        code = 1
    return {
        "code": code,
        "stdout": out_str,
        "stderr": err_str,
        "json": try_parse_json(out_str),
    }


def _run_cli_in_process(
    args: list[str],
    *,
    home_opt: str | None,
    env: dict[str, str],
    cwd: str | None,
    stdin_text: str,
) -> dict[str, Any]:
    out_buf = io.StringIO()
    err_buf = io.StringIO()
    exit_code = 0
    try:
        with _isolated_process_state(
            env,
            cwd=cwd,
            stdin_text=stdin_text,
            stdout_buf=out_buf,
            stderr_buf=err_buf,
        ):
            eff_args = list(args)
            eff_home = home_opt
            if eff_args[:1] == ["--home"] and len(eff_args) > 2:
                eff_home = eff_args[1]
                os.environ["PM_HOME"] = eff_home
                env = {**env, "PM_HOME": eff_home}
                del eff_args[:2]
            ctx = context.Context.from_env(eff_home, env=env)
            ctx.out = context.StdOutput(out_buf, err_buf)
            try:
                cli.main(eff_args, ctx=ctx)
            except IdentityError as err:
                err_buf.write(f"PM identity check failed: {err}\n")
                exit_code = 2
            except StoreError as err:
                err_buf.write(f"ledger store error: {err}\n")
                exit_code = 1
            except PmError as err:
                if err.payload is not None:
                    ctx.out.json(err.payload, stream="stdout" if err.stream == "stdout" else "stderr")
                elif err.stream == "stdout":
                    if str(err):
                        out_buf.write(f"{err}\n")
                elif str(err):
                    err_buf.write(f"{err}\n")
                exit_code = int(err.code)
            except SystemExit as stop:
                if stop.code is None:
                    exit_code = 0
                elif isinstance(stop.code, int):
                    exit_code = int(stop.code)
                else:
                    err_buf.write(f"{stop.code}\n")
                    exit_code = 1
    except OSError as exc:
        err_buf.write(f"{exc}\n")
        exit_code = 1

    out_str = out_buf.getvalue()
    err_str = err_buf.getvalue()
    return {
        "code": exit_code,
        "stdout": out_str,
        "stderr": err_str,
        "json": try_parse_json(out_str),
    }


class RpcServer:
    """Stateless-per-request JSON-RPC 2.0 dispatcher over `pmlib`."""

    def handle_method(self, method: str, params: Mapping[str, Any]) -> Any:
        if method == "ping":
            return {"ok": True, "version": osutil.VERSION, **runtime_identity()}

        if method == "home":
            req_env, home_opt = _build_request_env(params)
            with _isolated_process_state(req_env):
                resolved = home_mod.Home.from_env(home_opt, env=req_env).root
                return {"home": str(resolved)}

        if method == "state":
            req_env, home_opt = _build_request_env(params)
            out_buf, err_buf = io.StringIO(), io.StringIO()
            with _isolated_process_state(req_env, stdout_buf=out_buf, stderr_buf=err_buf):
                ctx = context.Context.from_env(home_opt, env=req_env)
                ctx.out = context.StdOutput(out_buf, err_buf)
                return state_view.dash_state(ctx=ctx)

        if method == "cli":
            raw_args = params.get("args")
            if not isinstance(raw_args, list) or any(isinstance(x, (dict, list)) for x in raw_args):
                raise RpcParamsError("cli requires params.args as a list of string arguments")
            args = [str(x) for x in raw_args]
            cwd_raw = params.get("cwd")
            if cwd_raw is not None and not isinstance(cwd_raw, str):
                raise RpcParamsError("cwd must be a string path")
            cwd = cwd_raw if (cwd_raw and cwd_raw.strip()) else None
            if cwd is not None and not Path(cwd).is_dir():
                return {
                    "code": 1,
                    "stdout": "",
                    "stderr": f"{cwd} is not a directory\n",
                    "json": None,
                }
            stdin_raw = params.get("stdin", "")
            if stdin_raw is not None and not isinstance(stdin_raw, str):
                raise RpcParamsError("stdin must be a string")
            stdin_text = stdin_raw or ""
            timeout_raw = params.get("timeout", 30.0)
            if not isinstance(timeout_raw, (int, float)) or isinstance(timeout_raw, bool) or timeout_raw <= 0:
                raise RpcParamsError("timeout must be a positive number")
            req_env, home_opt = _build_request_env(params)
            if _should_run_in_subprocess(args):
                return _run_cli_subprocess(
                    args,
                    env=req_env,
                    cwd=cwd,
                    stdin_text=stdin_text,
                    timeout=float(timeout_raw),
                )
            return _run_cli_in_process(
                args,
                home_opt=home_opt,
                env=req_env,
                cwd=cwd,
                stdin_text=stdin_text,
            )

        if method == "setup_status":
            for key in ("claude_home", "codex_home", "pi_home"):
                val = params.get(key)
                if val is not None and not isinstance(val, str):
                    raise RpcParamsError(f"{key} must be a string path")
            req_env, _ = _build_request_env(params)
            with _isolated_process_state(req_env):
                args_obj = installer.make_status_args(
                    claude_home=params.get("claude_home"),
                    codex_home=params.get("codex_home"),
                    pi_home=params.get("pi_home"),
                )
                return installer.Setup(args_obj).status()

        raise KeyError(method)

    def handle_line(self, line: str) -> dict[str, Any] | None:
        """Process a single line of JSON-RPC 2.0 input and return a response dict (or None for notifications/blanks)."""
        text = line.strip()
        if not text:
            return None
        try:
            req = json.loads(text)
        except ValueError as exc:
            return {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": PARSE_ERROR, "message": f"Parse error: {exc}"},
            }

        if not isinstance(req, dict):
            return {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": INVALID_REQUEST, "message": "Invalid Request: expected JSON object"},
            }

        is_notification = "id" not in req
        req_id = req.get("id")
        jsonrpc_ver = req.get("jsonrpc")
        method = req.get("method")
        if jsonrpc_ver not in (None, "2.0") or not isinstance(method, str) or not method:
            if is_notification:
                return None
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": INVALID_REQUEST, "message": "Invalid Request: missing or invalid method/jsonrpc"},
            }

        params = req.get("params")
        if params is None:
            params = {}
        elif not isinstance(params, Mapping):
            if is_notification:
                return None
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": INVALID_PARAMS, "message": "Invalid params: expected JSON object"},
            }

        try:
            result = self.handle_method(method, params)
        except KeyError:
            if is_notification:
                return None
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": METHOD_NOT_FOUND, "message": f"Method not found: {method}"},
            }
        except RpcParamsError as exc:
            if is_notification:
                return None
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": INVALID_PARAMS, "message": str(exc)},
            }
        except Exception as exc:  # noqa: BLE001
            if is_notification:
                return None
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {
                    "code": INTERNAL_ERROR,
                    "message": str(exc) or type(exc).__name__,
                    "data": {"type": type(exc).__name__},
                },
            }

        if is_notification:
            return None
        return {"jsonrpc": "2.0", "id": req_id, "result": result}


@contextlib.contextmanager
def _preserve_rpc_stdout(explicit_stdout: TextIO | None):
    """Duplicate real stdout fd to a private non-inheritable stream and redirect fd 1 + `sys.stdout` away so
    neither Python `print()` nor child processes can corrupt the JSON-RPC 2.0 framing."""
    if explicit_stdout is not None:
        saved_py_stdout = sys.stdout
        sys.stdout = io.StringIO()
        try:
            yield explicit_stdout
        finally:
            sys.stdout = saved_py_stdout
        return

    real_stdout = sys.__stdout__ if sys.__stdout__ is not None else sys.stdout
    rpc_fd: int | None = None
    try:
        orig_fd = real_stdout.fileno()
        real_stdout.flush()
        rpc_fd = os.dup(orig_fd)
        os.set_inheritable(rpc_fd, False)
        devnull_fd = os.open(os.devnull, os.O_WRONLY)
        try:
            os.dup2(devnull_fd, orig_fd)
        finally:
            os.close(devnull_fd)
    except (AttributeError, OSError, ValueError, io.UnsupportedOperation):
        rpc_fd = None

    saved_py_stdout = sys.stdout
    sys.stdout = io.StringIO()
    if rpc_fd is not None:
        rpc_stream = os.fdopen(rpc_fd, "w", encoding="utf-8", buffering=1)
        try:
            yield rpc_stream
        finally:
            with contextlib.suppress(OSError):
                rpc_stream.flush()
            with contextlib.suppress(OSError):
                rpc_stream.close()
            sys.stdout = saved_py_stdout
    else:
        try:
            yield real_stdout
        finally:
            sys.stdout = saved_py_stdout


def serve_stdio(stdin: TextIO | None = None, stdout: TextIO | None = None) -> None:
    """Run the persistent line-delimited JSON-RPC 2.0 server until EOF on `stdin`."""
    in_stream = stdin if stdin is not None else (sys.__stdin__ if sys.__stdin__ is not None else sys.stdin)
    server = RpcServer()
    with _preserve_rpc_stdout(stdout) as rpc_out:
        try:
            for line in in_stream:
                reply = server.handle_line(line)
                if reply is not None:
                    rpc_out.write(json.dumps(reply, ensure_ascii=False) + "\n")
                    rpc_out.flush()
        except (BrokenPipeError, KeyboardInterrupt):
            return


def register_rpc_command(sub: Any) -> None:
    sub.add_parser("rpc", help="run persistent line-delimited JSON-RPC 2.0 server over stdio")


def cmd_rpc(a: Any, ctx: Any = None) -> None:
    del a, ctx
    serve_stdio()


def main(argv: Sequence[str] | None = None) -> None:
    import_args = list(sys.argv[1:] if argv is None else argv)
    if import_args:
        parser = cli.build_parser()
        parser.parse_args(["rpc", *import_args])
    serve_stdio()


if __name__ == "__main__":
    main()
