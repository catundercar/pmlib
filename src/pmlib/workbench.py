"""WPP v1 (Workbench Page Protocol) NDJSON Unix-socket client for `pm.py workbench`. Layer 3.

Talks to `dudu-app` / `dudu-daemon` over `<PM_HOME>/run/workbench.sock` using line-delimited
JSON (NDJSON) matching `dudu-app/src-tauri/src/workbench/{protocol,socket,mod,policy}.rs`.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import socket
import time
from typing import Any, Mapping, Sequence
import uuid

from .context import Context
from .errors import PmError, Refused
from .project.project import ProjectRegistry
from .store import registration_slug

WPP_PROTOCOL_VERSION = 1
MAX_NDJSON_LINE_BYTES = 256 * 1024
MAX_RESPONSE_LINE_BYTES = 4 * 1024 * 1024
DEFAULT_TIMEOUT_S = 5.0
DEFAULT_LAYER2_TIMEOUT_MS = 10_000
MAX_LAYER2_TIMEOUT_MS = 60_000
DEFAULT_SCROLL_AMOUNT_PX = 480
SCROLL_DIRECTIONS = frozenset({"up", "down", "left", "right"})
CONSOLE_LEVELS = frozenset({"log", "info", "warn", "error", "debug"})

_SCHEME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9+.-]*:")
_LOOPBACK_SHORTHAND_RE = re.compile(
    r"^(?::\d+(?:[/?#].*)?|(?:localhost|127\.0\.0\.1|\[::1\])(?::\d+)?(?:[/?#].*)?)$",
    re.IGNORECASE,
)


class WorkbenchError(PmError):
    """Structured failure from the workbench WPP v1 client or host."""

    def __init__(
        self,
        error_code: str,
        message: str,
        *,
        details: Mapping[str, Any] | None = None,
        hint: str = "",
        socket_path: str = "",
        exit_code: int = 1,
        request_id: str = "",
    ) -> None:
        self.error_code = str(error_code or "unknown_error")
        self.error_message = str(message or self.error_code)
        self.details = dict(details) if isinstance(details, Mapping) else {}
        self.hint = str(hint or "")
        self.socket_path = str(socket_path or "")
        self.request_id = str(request_id or "")
        super().__init__(self.error_message, code=exit_code)

    def to_payload(self) -> dict[str, Any]:
        err: dict[str, Any] = {
            "code": self.error_code,
            "message": self.error_message,
        }
        if self.details:
            err["details"] = self.details
        if self.hint:
            err["hint"] = self.hint
        if self.socket_path:
            err["socket"] = self.socket_path
        payload: dict[str, Any] = {
            "wpp": WPP_PROTOCOL_VERSION,
            "ok": False,
            "error": err,
        }
        if self.request_id:
            payload["id"] = self.request_id
        return payload


def classify_target(target: str, *, cwd: Path | None = None) -> dict[str, str]:
    """Classify a CLI `<url_or_path>` into WPP `args` (`{"url": ...}` or `{"path": ...}`)."""
    raw = str(target or "").strip()
    if not raw:
        raise Refused("target URL or file path must not be empty")
    if raw.startswith(("/", "~/")) or raw == "~":
        return {"path": raw}
    if raw.lower() == "about:blank" or _SCHEME_RE.match(raw) or _LOOPBACK_SHORTHAND_RE.match(raw):
        return {"url": raw}
    base = cwd if cwd is not None else Path.cwd()
    if raw.startswith(("./", "../")):
        return {"path": str((base / raw).resolve())}
    candidate = base / raw
    try:
        if candidate.exists():
            return {"path": str(candidate.resolve())}
    except OSError:
        pass
    return {"url": raw}


def resolve_actor(ctx: Context, *, timeout_s: float | None = None) -> dict[str, Any]:
    """Build the WPP v1 `actor` envelope from caller identity without failing on missing metadata."""
    pane = str(getattr(ctx, "pane", "") or "")
    hc_term = str(getattr(ctx, "hc_terminal", "") or "")
    terminal = f"hc:{hc_term}" if hc_term else pane

    if not pane and not hc_term:
        return {"kind": "user"}

    actor: dict[str, Any] = {"kind": "agent"}
    if terminal:
        actor["terminal"] = terminal

    caller = getattr(ctx, "caller", None)
    if caller is None:
        return actor

    deadline = (time.monotonic() + max(0.005, float(timeout_s))) if timeout_s is not None else None

    try:
        if deadline is not None:
            rem = deadline - time.monotonic()
            if rem <= 0:
                return actor
            prime = getattr(caller, "prime_terminal_info", None)
            if callable(prime):
                prime(timeout=max(0.005, rem))
            if time.monotonic() >= deadline:
                return actor

        helper = caller.helper
        if isinstance(helper, Mapping) and (helper.get("of") or helper.get("name")):
            actor["kind"] = "helper"
            proj = str(helper.get("project") or "").strip()
            if proj:
                actor["project"] = proj
            return actor

        if deadline is not None:
            rem = deadline - time.monotonic()
            if rem <= 0:
                return actor
            try:
                rec = caller.own_pm_record(timeout=max(0.005, rem))
            except TypeError:
                rec = caller.own_pm_record()
            if time.monotonic() >= deadline:
                return actor
        else:
            rec = caller.own_pm_record()
        if isinstance(rec, Mapping) and not rec.get("archived"):
            actor["kind"] = "pm"
            slug = registration_slug(rec)
            if slug:
                actor["project"] = slug
            return actor

        if deadline is not None and time.monotonic() >= deadline:
            return actor
        task = caller.own_task
        if isinstance(task, Mapping) and task.get("id"):
            actor["kind"] = "worker"
            actor["task"] = str(task["id"])
            slug = ctx.store._task_slug(task, ctx.store._reg_index())
            if slug:
                actor["project"] = slug
            return actor
    except Exception:  # noqa: BLE001 - best-effort enrichment; host enforces D3 policy
        pass
    return actor


def _resolve_explicit_project_slug(ctx: Context, raw: str) -> str:
    """Resolve an explicit `--project` slug or registered project/PM name without filesystem guessing."""
    text = raw.strip()
    if ctx.store.has_project(text):
        return text
    if text.startswith("pm-") and ctx.store.has_project(text[3:]):
        return text[3:]
    text_cf = text.casefold()
    for rec in ctx.store.registrations():
        names = [str(rec.get(k) or "") for k in ("slug", "display_name", "space_name", "project", "name")]
        if text in names or any(n and n.casefold() == text_cf for n in names):
            rslug = registration_slug(rec)
            if rslug:
                return rslug
    return text


def _match_registered_project_by_path(ctx: Context, cwd: Path | None = None) -> str | None:
    """Resolve a registered project slug strictly by exact or enclosing registered folder path.

    Never falls back to directory basename matching (e.g. an unrelated `/b/demo` must never match
    a registered `/a/demo`).
    """
    base = cwd if cwd is not None else Path.cwd()
    try:
        resolved = base.resolve()
    except OSError:
        return None
    reg = ProjectRegistry(ctx)
    hit = reg._best_folder_match(resolved)
    if hit is None:
        git_root = ctx.git.project_root(resolved)
        if git_root:
            try:
                git_resolved = Path(git_root).resolve()
            except OSError:
                git_resolved = None
            if git_resolved is not None and git_resolved != resolved:
                hit = reg._best_folder_match(git_resolved)
    if hit is None:
        return None
    slug = registration_slug(hit[0])
    return slug or None


def resolve_project_slug(
    ctx: Context,
    explicit: str | None = None,
    *,
    actor: Mapping[str, Any] | None = None,
    infer_cwd: bool = True,
    cwd: Path | None = None,
) -> str | None:
    """Resolve a project slug from explicit `--project`, caller identity, or registered folder path."""
    raw = str(explicit or "").strip()
    if raw:
        try:
            return _resolve_explicit_project_slug(ctx, raw)
        except Exception:  # noqa: BLE001
            return raw
    if isinstance(actor, Mapping):
        actor_proj = str(actor.get("project") or "").strip()
        if actor_proj:
            return actor_proj
    if infer_cwd:
        try:
            return _match_registered_project_by_path(ctx, cwd=cwd)
        except Exception:  # noqa: BLE001
            pass
    return None


def _hint_for_host_error(code: str, details: Mapping[str, Any]) -> str:
    if code == "needs_confirmation":
        action = str(details.get("action") or "").strip().lower()
        if action == "click":
            label = str(details.get("label") or "").strip()
            target = f"'{label}'" if label else "this target"
            return (
                f"Clicking {target} is gated as a dangerous action under D3 policy; "
                "confirm with the user before proceeding."
            )
        if action == "type":
            return (
                "Typing into a sensitive field (password, OTP, payment, or secret) "
                "requires explicit user confirmation under D3 policy."
            )
        host = str(details.get("host") or "").strip()
        target = f"'{host}'" if host else "this external domain"
        return (
            f"External domain {target} requires user confirmation under D3 policy; "
            "the current workbench host version does not expose an external-domain confirmation/allow flow yet."
        )
    if code == "stale_ref":
        cur_epoch = details.get("currentEpoch")
        suffix = f" (current epoch={cur_epoch})" if cur_epoch is not None else ""
        return (
            f"Target ref or epoch is stale{suffix}. "
            "Run `pm.py workbench snapshot <session_id>` to capture fresh refs and epoch."
        )
    if code == "l2_unsupported" or (
        code == "host_unsupported" and str(details.get("reason") or "").strip() == "l2_unsupported"
    ):
        return (
            "The attached dudu-app GUI does not support Layer 2 page automation ('l2'). "
            "Upgrade or restart dudu-app GUI on a supported desktop platform."
        )
    if code == "no_session":
        return "Run `pm.py workbench ls` to list active workbench sessions."
    if code == "policy_denied":
        return (
            "D3 policy allows loopback URLs, about:blank, approved external domains, "
            "and non-sensitive files inside the owning project root."
        )
    if code == "no_viewer":
        return "Open dudu-app GUI and reveal the browser tab so a workbench viewer is attached."
    if code == "human_took_over":
        return (
            "A human user took over this workbench session; "
            "release control in the dudu-app UI before resuming automated actions."
        )
    if code == "not_visible":
        return "Target element is not visible; scroll or run `pm.py workbench snapshot <session_id>` to re-inspect."
    if code == "not_enabled":
        return "Target element is disabled and cannot accept this action."
    if code == "obscured":
        return "Target element is obscured by another element (such as a modal or overlay)."
    if code == "navigated":
        return "The page navigated during the operation; run `pm.py workbench snapshot <session_id>` to inspect the new page."
    if code == "untrusted_event_blocked":
        return "The page rejected a synthetic event (`isTrusted=false`); ask the user to perform this step manually."
    if code == "host_unsupported":
        return "This WPP operation is not supported by the running workbench host."
    if code == "storage_error":
        return "Workbench host failed to read or write local storage (session state or screenshot output)."
    if code == "timeout":
        return "The workbench host timed out processing the request; retry or inspect dudu-app."
    return ""


def _require_session_id(session_id: str) -> str:
    sid = str(session_id or "").strip()
    if not sid:
        raise Refused("session_id must not be empty")
    return sid


def _require_ref(ref: str, *, label: str = "ref") -> str:
    norm = str(ref or "").strip()
    if not norm:
        raise Refused(f"{label} must not be empty")
    return norm


def _validate_epoch(epoch: int | None) -> int | None:
    if epoch is None:
        return None
    if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
        raise Refused("epoch must be a non-negative integer")
    return epoch


def _resolve_out_path(out: str, *, cwd: Path | None = None) -> str:
    raw = out if isinstance(out, str) else str(out or "")
    if not raw or not raw.strip():
        raise Refused("screenshot --out path must not be empty")
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F or 0x80 <= ord(ch) <= 0x9F for ch in raw):
        raise Refused("screenshot --out path must not contain control characters")
    if raw != raw.strip():
        raise Refused("screenshot --out path must not have leading or trailing whitespace")
    if ".." in re.split(r"[/\\]+", raw):
        raise Refused("screenshot --out path must not contain '..' parent traversal segments")
    if raw.startswith(("/", "~/")) or raw == "~":
        return raw
    base = cwd if cwd is not None else Path.cwd()
    if not base.is_absolute():
        base = Path.cwd() / base
    return str(base / Path(raw))


def _parse_console_levels(level: str | Sequence[str] | None) -> list[str]:
    if level is None:
        return []
    raw_items = [level] if isinstance(level, str) else list(level)
    out: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        for piece in str(item).split(","):
            tok = piece.strip().lower()
            if not tok:
                continue
            if tok not in CONSOLE_LEVELS:
                allowed = ", ".join(sorted(CONSOLE_LEVELS))
                raise Refused(f"invalid console level {tok!r}; expected one of: {allowed}")
            if tok not in seen:
                seen.add(tok)
                out.append(tok)
    if not out:
        raise Refused("console --level must not be empty")
    return out


def _remaining_timeout(deadline: float, sock_path: str, timeout_s: float) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise WorkbenchError(
            "timeout",
            f"timed out waiting for workbench host response ({timeout_s:.1f}s)",
            hint="Check whether dudu-app or dudu-daemon is running and responsive.",
            socket_path=sock_path,
        )
    return remaining


def _read_ndjson_line(
    sock: socket.socket,
    *,
    deadline: float,
    timeout_s: float,
    sock_path: str,
    request_id: str,
    max_bytes: int = MAX_NDJSON_LINE_BYTES,
) -> bytes:
    buf = bytearray()
    while True:
        nl = buf.find(b"\n")
        if nl != -1:
            line = bytes(buf[:nl])
            if len(line) + 1 > max_bytes:
                raise WorkbenchError(
                    "protocol_error",
                    f"workbench response exceeds {max_bytes} bytes",
                    socket_path=sock_path,
                    request_id=request_id,
                )
            return line
        if len(buf) > max_bytes:
            raise WorkbenchError(
                "protocol_error",
                f"workbench response exceeds {max_bytes} bytes",
                socket_path=sock_path,
                request_id=request_id,
            )
        sock.settimeout(_remaining_timeout(deadline, sock_path, timeout_s))
        chunk = sock.recv(4096)
        if not chunk:
            break
        buf.extend(chunk)
    return bytes(buf)


class WorkbenchClient:
    """Synchronous WPP v1 NDJSON client over `<PM_HOME>/run/workbench.sock`."""

    def __init__(
        self,
        ctx: Context,
        *,
        socket_path: Path | str | None = None,
        timeout_s: float | None = None,
    ) -> None:
        self.ctx = ctx
        self.socket_path = Path(socket_path) if socket_path is not None else ctx.home.workbench_socket
        self._explicit_timeout = timeout_s is not None
        self.timeout_s = max(0.05, float(DEFAULT_TIMEOUT_S if timeout_s is None else timeout_s))

    def _layer2_timeouts(self, *, host_timeout_ms: int | None = None) -> tuple[float, int]:
        if self._explicit_timeout:
            eff_deadline = (
                int(self.timeout_s * 1000)
                if host_timeout_ms is None
                else max(500, min(MAX_LAYER2_TIMEOUT_MS, int(host_timeout_ms)))
            )
            return self.timeout_s, eff_deadline
        eff_deadline = (
            DEFAULT_LAYER2_TIMEOUT_MS
            if host_timeout_ms is None
            else max(500, min(MAX_LAYER2_TIMEOUT_MS, int(host_timeout_ms)))
        )
        return (eff_deadline / 1000.0) + 2.0, eff_deadline

    def request(
        self,
        op: str,
        *,
        session: str | None = None,
        args: Mapping[str, Any] | None = None,
        actor: Mapping[str, Any] | None = None,
        timeout_s: float | None = None,
        deadline_ms: int | None = None,
    ) -> dict[str, Any]:
        """Send one WPP v1 request line and return the strictly validated response envelope."""
        sock_str = str(self.socket_path)
        if getattr(socket, "AF_UNIX", None) is None:
            raise WorkbenchError(
                "host_unsupported",
                "workbench Unix domain socket IPC is not supported on this platform",
                hint="WPP v1 Unix socket IPC requires a POSIX host (macOS/Linux).",
                socket_path=sock_str,
            )

        eff_timeout_s = max(0.005, float(self.timeout_s if timeout_s is None else timeout_s))
        eff_deadline_ms = int(eff_timeout_s * 1000) if deadline_ms is None else max(1, int(deadline_ms))
        req_id = f"wb-{uuid.uuid4().hex[:12]}"
        req_session = str(session).strip() if session is not None and str(session).strip() else ""
        payload: dict[str, Any] = {
            "wpp": WPP_PROTOCOL_VERSION,
            "id": req_id,
            "op": op,
            "args": dict(args) if args else {},
            "deadlineMs": eff_deadline_ms,
        }
        if req_session:
            payload["session"] = req_session
        resolved_actor = dict(actor) if actor is not None else resolve_actor(self.ctx)
        if resolved_actor:
            payload["actor"] = resolved_actor

        encoded = (json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        if len(encoded) > MAX_NDJSON_LINE_BYTES:
            raise WorkbenchError(
                "invalid_request",
                f"WPP request exceeds {MAX_NDJSON_LINE_BYTES} bytes",
                socket_path=sock_str,
                request_id=req_id,
            )

        if not self.socket_path.exists():
            raise WorkbenchError(
                "socket_unavailable",
                f"workbench control socket not found at {sock_str}",
                hint="Start dudu-app or dudu-daemon so the workbench host listens on workbench.sock.",
                socket_path=sock_str,
                request_id=req_id,
            )

        deadline = time.monotonic() + eff_timeout_s
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            sock.settimeout(_remaining_timeout(deadline, sock_str, eff_timeout_s))
            sock.connect(sock_str)
            sock.settimeout(_remaining_timeout(deadline, sock_str, eff_timeout_s))
            sock.sendall(encoded)
            raw_line = _read_ndjson_line(
                sock,
                deadline=deadline,
                timeout_s=eff_timeout_s,
                sock_path=sock_str,
                request_id=req_id,
                max_bytes=MAX_RESPONSE_LINE_BYTES,
            )
        except WorkbenchError:
            raise
        except FileNotFoundError:
            raise WorkbenchError(
                "socket_unavailable",
                f"workbench control socket not found at {sock_str}",
                hint="Start dudu-app or dudu-daemon so the workbench host listens on workbench.sock.",
                socket_path=sock_str,
                request_id=req_id,
            ) from None
        except ConnectionRefusedError:
            raise WorkbenchError(
                "socket_unavailable",
                f"workbench control socket at {sock_str} refused connection (host not running or stale socket)",
                hint="Start or restart dudu-app or dudu-daemon to listen on workbench.sock.",
                socket_path=sock_str,
                request_id=req_id,
            ) from None
        except PermissionError:
            raise WorkbenchError(
                "socket_unavailable",
                f"permission denied connecting to workbench socket {sock_str}",
                hint="Check ownership and 0600 permissions on workbench.sock.",
                socket_path=sock_str,
                request_id=req_id,
            ) from None
        except (TimeoutError, socket.timeout):
            raise WorkbenchError(
                "timeout",
                f"timed out waiting for workbench host response ({eff_timeout_s:.1f}s)",
                hint="Check whether dudu-app or dudu-daemon is running and responsive.",
                socket_path=sock_str,
                request_id=req_id,
            ) from None
        except OSError as exc:
            raise WorkbenchError(
                "socket_unavailable",
                f"failed communicating with workbench socket {sock_str}: {exc}",
                hint="Ensure dudu-app or dudu-daemon is running and PM_HOME points to the active ledger home.",
                socket_path=sock_str,
                request_id=req_id,
            ) from None
        finally:
            try:
                sock.close()
            except OSError:
                pass

        if not raw_line.strip():
            raise WorkbenchError(
                "protocol_error",
                "workbench host closed connection before sending a WPP response",
                hint="Check whether dudu-app or dudu-daemon restarted during the request.",
                socket_path=sock_str,
                request_id=req_id,
            )

        try:
            resp = json.loads(raw_line.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise WorkbenchError(
                "protocol_error",
                f"invalid WPP JSON response from workbench host: {exc}",
                socket_path=sock_str,
                request_id=req_id,
            ) from None

        if not isinstance(resp, dict):
            raise WorkbenchError(
                "protocol_error",
                "unexpected non-object WPP response from workbench host",
                socket_path=sock_str,
                request_id=req_id,
            )

        wpp_ver = resp.get("wpp")
        if type(wpp_ver) is not int or wpp_ver != WPP_PROTOCOL_VERSION:
            raise WorkbenchError(
                "protocol_error",
                f"invalid WPP response version: got {wpp_ver!r}, expected {WPP_PROTOCOL_VERSION}",
                socket_path=sock_str,
                request_id=req_id,
            )

        resp_id = resp.get("id")
        if not isinstance(resp_id, str) or resp_id != req_id:
            raise WorkbenchError(
                "protocol_error",
                f"mismatched WPP response id: got {resp_id!r}, expected {req_id!r}",
                socket_path=sock_str,
                request_id=req_id,
            )

        ok_val = resp.get("ok")
        if not isinstance(ok_val, bool):
            raise WorkbenchError(
                "protocol_error",
                f"invalid WPP response 'ok' field: expected bool, got {type(ok_val).__name__}",
                socket_path=sock_str,
                request_id=req_id,
            )

        if not ok_val:
            err = resp.get("error")
            if not isinstance(err, dict):
                raise WorkbenchError(
                    "protocol_error",
                    "missing or malformed 'error' object in WPP error response",
                    socket_path=sock_str,
                    request_id=req_id,
                )
            raw_code = err.get("code")
            if not isinstance(raw_code, str) or not raw_code.strip():
                raise WorkbenchError(
                    "protocol_error",
                    "missing or invalid error code in WPP error response",
                    socket_path=sock_str,
                    request_id=req_id,
                )
            code = raw_code.strip()
            message = str(err.get("message") or code)
            details = err.get("details") if isinstance(err.get("details"), dict) else {}
            if req_session and details:
                for key in ("sessionId", "session_id"):
                    if key in details:
                        det_sid = details[key]
                        if not isinstance(det_sid, str) or det_sid != req_session:
                            raise WorkbenchError(
                                "protocol_error",
                                f"{op} error details.{key} mismatch: got {det_sid!r}, expected {req_session!r}",
                                socket_path=sock_str,
                                request_id=req_id,
                            )
            hint = _hint_for_host_error(code, details)
            exit_code = 2 if code == "needs_confirmation" else 1
            raise WorkbenchError(
                code,
                message,
                details=details,
                hint=hint,
                socket_path=sock_str,
                exit_code=exit_code,
                request_id=resp_id,
            )

        result = resp.get("result")
        if not isinstance(result, dict):
            raise WorkbenchError(
                "protocol_error",
                "missing or malformed 'result' object in WPP success response",
                socket_path=sock_str,
                request_id=req_id,
            )

        if req_session:
            if "sessionId" not in result and "session_id" not in result:
                raise WorkbenchError(
                    "protocol_error",
                    f"{op} response missing sessionId: expected {req_session!r}",
                    socket_path=sock_str,
                    request_id=req_id,
                )
            for key in ("sessionId", "session_id"):
                if key in result:
                    returned_sid = result[key]
                    if not isinstance(returned_sid, str) or returned_sid != req_session:
                        raise WorkbenchError(
                            "protocol_error",
                            f"{op} response {key} mismatch: got {returned_sid!r}, expected {req_session!r}",
                            socket_path=sock_str,
                            request_id=req_id,
                        )
            sess_obj = result.get("session")
            if sess_obj is not None:
                if not isinstance(sess_obj, dict):
                    raise WorkbenchError(
                        "protocol_error",
                        f"{op} response 'session' must be an object",
                        socket_path=sock_str,
                        request_id=req_id,
                    )
                sess_id = sess_obj.get("id")
                if not isinstance(sess_id, str) or sess_id != req_session:
                    raise WorkbenchError(
                        "protocol_error",
                        f"{op} response session.id mismatch: got {sess_id!r}, expected {req_session!r}",
                        socket_path=sock_str,
                        request_id=req_id,
                    )

        return resp

    def open(
        self,
        target: str,
        *,
        project: str | None = None,
        title: str | None = None,
        session: str | None = None,
        background: bool = False,
        focus: bool = False,
        cwd: Path | None = None,
    ) -> dict[str, Any]:
        actor = resolve_actor(self.ctx)
        explicit_session = str(session).strip() if session is not None and str(session).strip() else None
        explicit_project = str(project or "").strip() or None
        if explicit_session:
            # When reusing an explicit session without `--project`, let the host authorize against the
            # session's own project instead of injecting cwd's projectSlug (which causes false conflicts).
            project_slug = (
                resolve_project_slug(self.ctx, explicit_project, actor=actor, infer_cwd=False, cwd=cwd)
                if explicit_project
                else None
            )
        else:
            project_slug = resolve_project_slug(self.ctx, explicit_project, actor=actor, infer_cwd=True, cwd=cwd)
            if not project_slug:
                raise Refused(
                    "cannot determine target project from current directory or caller identity; pass --project <slug>"
                )
        args: dict[str, Any] = classify_target(target, cwd=cwd)
        if project_slug:
            args["projectSlug"] = project_slug
        if title is not None and str(title).strip():
            args["title"] = str(title).strip()
        args["focus"] = bool(focus) and not bool(background)
        return self.request(
            "open",
            session=explicit_session,
            args=args,
            actor=actor,
        )

    def navigate(
        self,
        session_id: str,
        target: str,
        *,
        title: str | None = None,
        focus: bool = False,
        cwd: Path | None = None,
    ) -> dict[str, Any]:
        sid = str(session_id or "").strip()
        if not sid:
            raise Refused("session_id must not be empty")
        actor = resolve_actor(self.ctx)
        args: dict[str, Any] = classify_target(target, cwd=cwd)
        if title is not None and str(title).strip():
            args["title"] = str(title).strip()
        if focus:
            args["focus"] = True
        return self.request("navigate", session=sid, args=args, actor=actor)

    def reload(self, session_id: str, *, hard: bool = False, focus: bool = False) -> dict[str, Any]:
        sid = str(session_id or "").strip()
        if not sid:
            raise Refused("session_id must not be empty")
        actor = resolve_actor(self.ctx)
        args: dict[str, Any] = {}
        if hard:
            args["hard"] = True
        if focus:
            args["focus"] = True
        return self.request("reload", session=sid, args=args, actor=actor)

    def show(self, session_id: str, *, focus: bool = False) -> dict[str, Any]:
        sid = str(session_id or "").strip()
        if not sid:
            raise Refused("session_id must not be empty")
        actor = resolve_actor(self.ctx)
        args: dict[str, Any] = {}
        if focus:
            args["focus"] = True
        return self.request("show", session=sid, args=args, actor=actor)

    def ls(self, *, project: str | None = None) -> dict[str, Any]:
        actor = resolve_actor(self.ctx)
        args: dict[str, Any] = {}
        if project is not None and str(project).strip():
            slug = resolve_project_slug(self.ctx, project, actor=actor, infer_cwd=False)
            if slug:
                args["projectSlug"] = slug
        return self.request("ls", args=args, actor=actor)

    def close(self, session_id: str) -> dict[str, Any]:
        sid = _require_session_id(session_id)
        actor = resolve_actor(self.ctx)
        return self.request("close", session=sid, args={}, actor=actor)

    # --- Layer 2 automated page operations (WPP v1 P0-c) ---

    def snapshot(self, session_id: str) -> dict[str, Any]:
        sid = _require_session_id(session_id)
        actor = resolve_actor(self.ctx)
        timeout_s, deadline_ms = self._layer2_timeouts()
        return self.request("snapshot", session=sid, args={}, actor=actor, timeout_s=timeout_s, deadline_ms=deadline_ms)

    def click(self, session_id: str, ref: str, *, epoch: int | None = None) -> dict[str, Any]:
        sid = _require_session_id(session_id)
        target_ref = _require_ref(ref)
        checked_epoch = _validate_epoch(epoch)
        actor = resolve_actor(self.ctx)
        args: dict[str, Any] = {"ref": target_ref}
        if checked_epoch is not None:
            args["epoch"] = checked_epoch
        timeout_s, deadline_ms = self._layer2_timeouts()
        return self.request("click", session=sid, args=args, actor=actor, timeout_s=timeout_s, deadline_ms=deadline_ms)

    def type_text(
        self,
        session_id: str,
        ref: str,
        text: str,
        *,
        clear: bool = False,
        submit: bool = False,
        epoch: int | None = None,
    ) -> dict[str, Any]:
        sid = _require_session_id(session_id)
        target_ref = _require_ref(ref)
        if text is None:
            raise Refused("type requires text")
        checked_epoch = _validate_epoch(epoch)
        actor = resolve_actor(self.ctx)
        args: dict[str, Any] = {"ref": target_ref, "text": str(text)}
        if clear:
            args["clear"] = True
        if submit:
            args["submit"] = True
        if checked_epoch is not None:
            args["epoch"] = checked_epoch
        timeout_s, deadline_ms = self._layer2_timeouts()
        return self.request("type", session=sid, args=args, actor=actor, timeout_s=timeout_s, deadline_ms=deadline_ms)

    def press(
        self,
        session_id: str,
        key: str,
        *,
        ref: str | None = None,
        epoch: int | None = None,
    ) -> dict[str, Any]:
        sid = _require_session_id(session_id)
        norm_key = str(key or "").strip()
        if not norm_key:
            raise Refused("press requires a non-empty key")
        checked_epoch = _validate_epoch(epoch)
        actor = resolve_actor(self.ctx)
        args: dict[str, Any] = {"key": norm_key}
        if ref is not None:
            args["ref"] = _require_ref(ref, label="--ref")
        if checked_epoch is not None:
            args["epoch"] = checked_epoch
        timeout_s, deadline_ms = self._layer2_timeouts()
        return self.request("press", session=sid, args=args, actor=actor, timeout_s=timeout_s, deadline_ms=deadline_ms)

    def select(
        self,
        session_id: str,
        ref: str,
        value: str,
        *,
        epoch: int | None = None,
    ) -> dict[str, Any]:
        sid = _require_session_id(session_id)
        target_ref = _require_ref(ref)
        if value is None:
            raise Refused("select requires a value")
        checked_epoch = _validate_epoch(epoch)
        actor = resolve_actor(self.ctx)
        args: dict[str, Any] = {"ref": target_ref, "value": str(value)}
        if checked_epoch is not None:
            args["epoch"] = checked_epoch
        timeout_s, deadline_ms = self._layer2_timeouts()
        return self.request("select", session=sid, args=args, actor=actor, timeout_s=timeout_s, deadline_ms=deadline_ms)

    def hover(self, session_id: str, ref: str, *, epoch: int | None = None) -> dict[str, Any]:
        sid = _require_session_id(session_id)
        target_ref = _require_ref(ref)
        checked_epoch = _validate_epoch(epoch)
        actor = resolve_actor(self.ctx)
        args: dict[str, Any] = {"ref": target_ref}
        if checked_epoch is not None:
            args["epoch"] = checked_epoch
        timeout_s, deadline_ms = self._layer2_timeouts()
        return self.request("hover", session=sid, args=args, actor=actor, timeout_s=timeout_s, deadline_ms=deadline_ms)

    def scroll(
        self,
        session_id: str,
        *,
        direction: str | None = None,
        amount: int | None = None,
        ref: str | None = None,
        epoch: int | None = None,
    ) -> dict[str, Any]:
        sid = _require_session_id(session_id)
        checked_epoch = _validate_epoch(epoch)
        norm_dir: str | None = None
        if direction is not None:
            norm_dir = str(direction).strip().lower()
            if norm_dir not in SCROLL_DIRECTIONS:
                allowed = ", ".join(sorted(SCROLL_DIRECTIONS))
                raise Refused(f"invalid scroll direction {direction!r}; expected one of: {allowed}")
        if amount is not None:
            if isinstance(amount, bool) or not isinstance(amount, int) or amount <= 0:
                raise Refused("scroll --amount must be a positive integer number of pixels")
        if ref is not None and (norm_dir is not None or amount is not None):
            raise Refused(
                "scroll --ref scrolls the element into view and cannot be combined with --direction or --amount"
            )
        actor = resolve_actor(self.ctx)
        args: dict[str, Any] = {}
        if ref is not None:
            args["ref"] = _require_ref(ref, label="--ref")
        elif norm_dir is not None or amount is not None:
            px = DEFAULT_SCROLL_AMOUNT_PX if amount is None else amount
            eff_dir = norm_dir or "down"
            if eff_dir == "down":
                args["dy"] = px
            elif eff_dir == "up":
                args["dy"] = -px
            elif eff_dir == "right":
                args["dx"] = px
            elif eff_dir == "left":
                args["dx"] = -px
        if checked_epoch is not None:
            args["epoch"] = checked_epoch
        timeout_s, deadline_ms = self._layer2_timeouts()
        return self.request("scroll", session=sid, args=args, actor=actor, timeout_s=timeout_s, deadline_ms=deadline_ms)

    def wait(
        self,
        session_id: str,
        *,
        ref: str | None = None,
        text: str | None = None,
        ms: int | None = None,
        timeout_ms: int | None = None,
    ) -> dict[str, Any]:
        sid = _require_session_id(session_id)
        specified = sum(x is not None for x in (ref, text, ms))
        if specified > 1:
            raise Refused("wait accepts at most one of --ref, --text, or --ms")
        if timeout_ms is not None:
            if (
                isinstance(timeout_ms, bool)
                or not isinstance(timeout_ms, int)
                or timeout_ms <= 0
                or timeout_ms > MAX_LAYER2_TIMEOUT_MS
            ):
                raise Refused(f"wait --timeout must be between 1 and {MAX_LAYER2_TIMEOUT_MS} ms")
        norm_ref: str | None = None
        if ms is not None:
            if isinstance(ms, bool) or not isinstance(ms, int) or ms < 0 or ms > MAX_LAYER2_TIMEOUT_MS:
                raise Refused(f"wait --ms must be between 0 and {MAX_LAYER2_TIMEOUT_MS} ms")
        elif ref is not None:
            norm_ref = _require_ref(ref, label="--ref")
        elif text is not None:
            if not isinstance(text, str) or not text:
                raise Refused("wait --text must not be empty")

        started = time.monotonic()
        budget_deadline = started + (timeout_ms / 1000.0) if timeout_ms is not None else None

        def _budget_timeout_error(msg: str, *, req_id: str = "") -> WorkbenchError:
            elapsed_ms = int((time.monotonic() - started) * 1000)
            details: dict[str, Any] = {
                "timeoutMs": timeout_ms,
                "elapsedMs": elapsed_ms,
                "sessionId": sid,
            }
            if ms is not None:
                details["requestedMs"] = ms
            return WorkbenchError(
                "timeout",
                msg,
                details=details,
                hint="Increase --timeout or reduce --ms so the total wait fits within the timeout budget.",
                socket_path=str(self.socket_path),
                request_id=req_id,
            )

        # Start total `--timeout` budget BEFORE caller identity lookup (`hc get`) and forward remaining budget.
        actor_timeout_s: float | None = None
        if budget_deadline is not None:
            rem_for_actor = max(0.005, budget_deadline - time.monotonic())
            actor_timeout_s = min(self.timeout_s, rem_for_actor) if self._explicit_timeout else rem_for_actor
        actor = resolve_actor(self.ctx, timeout_s=actor_timeout_s)

        if budget_deadline is not None and (budget_deadline - time.monotonic()) <= 0:
            raise _budget_timeout_error(
                f"wait exceeded --timeout budget ({timeout_ms}ms) while resolving caller identity"
            )

        if ms is not None:
            if budget_deadline is not None:
                rem_s = budget_deadline - time.monotonic()
                if rem_s <= 0:
                    raise _budget_timeout_error(
                        f"wait --ms {ms} exceeded --timeout budget ({timeout_ms}ms) before host preflight"
                    )
                sock_timeout = min(self.timeout_s, rem_s) if self._explicit_timeout else rem_s
                deadline_ms = max(1, int(rem_s * 1000))
            else:
                sock_timeout, deadline_ms = self._layer2_timeouts()
            # Preflight on host so session, D3 policy, viewer, and L2 capability are strictly verified
            # before sleeping (`dudu-app` WaitArgs has no fixed-ms field).
            resp = self.request(
                "wait",
                session=sid,
                args={},
                actor=actor,
                timeout_s=sock_timeout,
                deadline_ms=deadline_ms,
            )
            if budget_deadline is not None:
                now = time.monotonic()
                remaining_s = budget_deadline - now
                if remaining_s <= 0 or (ms / 1000.0) > remaining_s:
                    raise _budget_timeout_error(
                        f"wait --ms {ms} exceeded --timeout budget ({timeout_ms}ms; elapsed {int((now - started) * 1000)}ms)",
                        req_id=str(resp.get("id") or ""),
                    )
            if ms > 0:
                t0 = time.monotonic()
                time.sleep(ms / 1000.0)
                now = time.monotonic()
                if budget_deadline is not None and now > budget_deadline:
                    raise _budget_timeout_error(
                        f"wait --ms {ms} exceeded --timeout budget ({timeout_ms}ms; elapsed {int((now - started) * 1000)}ms)",
                        req_id=str(resp.get("id") or ""),
                    )
                slept_ms = max(ms, int((now - t0) * 1000))
                res = resp.get("result")
                if isinstance(res, dict):
                    prev = res.get("waitedMs")
                    prev_int = prev if isinstance(prev, int) and not isinstance(prev, bool) else 0
                    res["waitedMs"] = max(prev_int, slept_ms)
            return resp

        args: dict[str, Any] = {}
        if norm_ref is not None:
            args["ref"] = norm_ref
        elif text is not None:
            args["text"] = text
        else:
            args["idle"] = True

        if timeout_ms is not None and budget_deadline is not None:
            now = time.monotonic()
            rem_s = budget_deadline - now
            elapsed_ms = int((now - started) * 1000)
            rem_ms = timeout_ms - elapsed_ms
            if rem_ms <= 0 or rem_s <= 0:
                raise _budget_timeout_error(
                    f"wait exceeded --timeout budget ({timeout_ms}ms) before host wait"
                )
            args["timeoutMs"] = rem_ms
            deadline_ms = rem_ms
            sock_timeout = min(self.timeout_s, rem_s) if self._explicit_timeout else rem_s
        else:
            sock_timeout, deadline_ms = self._layer2_timeouts()
        resp = self.request(
            "wait",
            session=sid,
            args=args,
            actor=actor,
            timeout_s=sock_timeout,
            deadline_ms=deadline_ms,
        )
        if budget_deadline is not None and time.monotonic() > budget_deadline:
            raise _budget_timeout_error(
                f"wait exceeded --timeout budget ({timeout_ms}ms; elapsed {int((time.monotonic() - started) * 1000)}ms)",
                req_id=str(resp.get("id") or ""),
            )
        return resp

    def screenshot(
        self,
        session_id: str,
        *,
        out: str | None = None,
        cwd: Path | None = None,
    ) -> dict[str, Any]:
        sid = _require_session_id(session_id)
        args: dict[str, Any] = {}
        if out is not None:
            args["out"] = _resolve_out_path(out, cwd=cwd)
        actor = resolve_actor(self.ctx)
        timeout_s, deadline_ms = self._layer2_timeouts()
        return self.request(
            "screenshot",
            session=sid,
            args=args,
            actor=actor,
            timeout_s=timeout_s,
            deadline_ms=deadline_ms,
        )

    def console(
        self,
        session_id: str,
        *,
        level: str | Sequence[str] | None = None,
        limit: int | None = None,
    ) -> dict[str, Any]:
        sid = _require_session_id(session_id)
        actor = resolve_actor(self.ctx)
        args: dict[str, Any] = {}
        if level is not None:
            args["level"] = _parse_console_levels(level)
        if limit is not None:
            if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
                raise Refused("console --limit must be a positive integer")
            args["limit"] = limit
        timeout_s, deadline_ms = self._layer2_timeouts()
        return self.request(
            "console",
            session=sid,
            args=args,
            actor=actor,
            timeout_s=timeout_s,
            deadline_ms=deadline_ms,
        )
