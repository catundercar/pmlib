"""`pm.py workbench`: WPP v1 Layer 1 + Layer 2 CLI over `<PM_HOME>/run/workbench.sock`. Layer 4."""
from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Mapping

from ..context import Context
from ..errors import PmError, Refused
from ..workbench import WPP_PROTOCOL_VERSION, WorkbenchClient, WorkbenchError
from ._spec import add_subcommands
from .emit import exit_with


def _format_meta(items: list[tuple[str, Any]]) -> str:
    parts = [f"{k}={v}" for k, v in items if v is not None and v != "" and v is not False]
    return f"  [{' '.join(parts)}]" if parts else ""


def _sanitize_terminal_text(raw: Any) -> str:
    """Escape C0/DEL/C1 control characters and line separators so page text cannot inject terminal sequences."""
    out: list[str] = []
    for ch in str(raw):
        code = ord(ch)
        if ch == "\r":
            out.append("\\r")
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\t":
            out.append("\\t")
        elif code < 0x20 or code == 0x7F or 0x80 <= code <= 0x9F:
            out.append(f"\\x{code:02x}")
        elif code in (0x2028, 0x2029):
            out.append(f"\\u{code:04x}")
        else:
            out.append(ch)
    return "".join(out)


def _format_human_success(sub: str, resp: Mapping[str, Any], *, project_filter: str | None = None) -> list[str]:
    res = resp.get("result") if isinstance(resp.get("result"), Mapping) else {}
    sess = res.get("session") if isinstance(res.get("session"), Mapping) else {}
    sid = str(res.get("sessionId") or sess.get("id") or "")
    url = str(sess.get("url") or "")
    proj = sess.get("projectSlug") or res.get("projectSlug")
    viewer = res.get("viewer")
    queued = bool(res.get("queued"))

    if sub == "open":
        verb = "reused" if res.get("reused") else "opened"
        meta = _format_meta([
            ("project", proj),
            ("title", sess.get("title")),
            ("viewer", viewer),
            ("queued", "true" if queued else ""),
        ])
        lines = [f"{verb} {sid}  {url}{meta}".rstrip()]
        if res.get("previewUrl"):
            lines.append(f"  preview: {res['previewUrl']}")
        return lines

    if sub == "navigate":
        meta = _format_meta([
            ("epoch", res.get("epoch") or sess.get("epoch")),
            ("viewer", viewer),
            ("queued", "true" if queued else ""),
        ])
        lines = [f"navigated {sid}  {url}{meta}".rstrip()]
        if res.get("previewUrl"):
            lines.append(f"  preview: {res['previewUrl']}")
        return lines

    if sub == "reload":
        meta = _format_meta([
            ("epoch", res.get("epoch") or sess.get("epoch")),
            ("reload", res.get("reloadNonce")),
            ("hard", "true" if res.get("hard") else ""),
            ("viewer", viewer),
            ("queued", "true" if queued else ""),
        ])
        return [f"reloaded {sid}{meta}".rstrip()]

    if sub == "show":
        meta = _format_meta([
            ("project", proj),
            ("viewer", viewer),
            ("queued", "true" if queued else ""),
        ])
        return [f"shown {sid}  {url}{meta}".rstrip()]

    if sub == "close":
        meta = _format_meta([
            ("project", proj),
            ("viewer", viewer),
        ])
        return [f"closed {sid}{meta}".rstrip()]

    if sub == "ls":
        sessions = res.get("sessions") if isinstance(res.get("sessions"), list) else []
        if not sessions:
            if project_filter:
                return [f"no workbench sessions for project {project_filter}"]
            return ["no workbench sessions"]
        lines = []
        for item in sessions:
            if not isinstance(item, Mapping):
                continue
            item_id = str(item.get("id") or "")
            item_proj = str(item.get("projectSlug") or "-")
            item_title = str(item.get("title") or "-")
            item_url = str(item.get("url") or "")
            epoch = item.get("epoch")
            epoch_tag = f"epoch={epoch}" if epoch is not None else ""
            cols = [item_id, item_proj, item_title, item_url]
            if epoch_tag:
                cols.append(epoch_tag)
            lines.append("\t".join(cols))
        return lines

    if sub == "snapshot":
        tree = res.get("tree")
        if isinstance(tree, str) and tree.strip():
            lines = tree.splitlines()
            if res.get("truncated"):
                lines.append("# truncated=true")
            return lines
        elements = res.get("elements") if isinstance(res.get("elements"), list) else []
        meta = _format_meta([
            ("epoch", res.get("epoch")),
            ("elements", len(elements)),
        ])
        return [f"snapshot {sid}  {res.get('url') or ''}{meta}".rstrip()]

    if sub == "click":
        ref = str(res.get("ref") or "")
        meta = _format_meta([
            ("role", res.get("role")),
            ("name", res.get("name")),
            ("epoch", res.get("epoch")),
        ])
        return [f"clicked {sid} {ref}{meta}".rstrip()]

    if sub == "type":
        ref = str(res.get("ref") or "")
        meta = _format_meta([
            ("length", res.get("length")),
            ("submitted", "true" if res.get("submitted") else ""),
            ("sensitive", "true" if res.get("sensitive") else ""),
            ("epoch", res.get("epoch")),
        ])
        return [f"typed {sid} {ref}{meta}".rstrip()]

    if sub == "press":
        key = str(res.get("key") or "")
        meta = _format_meta([
            ("ref", res.get("ref")),
            ("epoch", res.get("epoch")),
        ])
        return [f"pressed {sid} {key}{meta}".rstrip()]

    if sub == "select":
        ref = str(res.get("ref") or "")
        selected = res.get("selected") if isinstance(res.get("selected"), list) else []
        sel_text = ",".join(str(x) for x in selected)
        meta = _format_meta([
            ("selected", sel_text),
            ("epoch", res.get("epoch")),
        ])
        return [f"selected {sid} {ref}{meta}".rstrip()]

    if sub == "hover":
        ref = str(res.get("ref") or "")
        meta = _format_meta([
            ("epoch", res.get("epoch")),
        ])
        return [f"hovered {sid} {ref}{meta}".rstrip()]

    if sub == "scroll":
        meta = _format_meta([
            ("ref", res.get("ref")),
            ("x", res.get("scrollX")),
            ("y", res.get("scrollY")),
            ("maxY", res.get("maxScrollY")),
            ("epoch", res.get("epoch")),
        ])
        return [f"scrolled {sid}{meta}".rstrip()]

    if sub == "wait":
        meta = _format_meta([
            ("matched", "true" if res.get("matched") else ""),
            ("waitedMs", res.get("waitedMs")),
            ("epoch", res.get("epoch")),
        ])
        return [f"waited {sid}{meta}".rstrip()]

    if sub == "screenshot":
        path = str(res.get("path") or "")
        w, h = res.get("width"), res.get("height")
        size = f"{w}x{h}" if w is not None and h is not None else ""
        meta = _format_meta([
            ("size", size),
            ("bytes", res.get("bytes")),
            ("epoch", res.get("epoch")),
        ])
        return [f"screenshot {sid}  {path}{meta}".rstrip()]

    if sub == "console":
        entries = res.get("entries") if isinstance(res.get("entries"), list) else []
        if not entries:
            return [f"no console entries for {sid}"]
        lines = []
        for entry in entries:
            if not isinstance(entry, Mapping):
                continue
            seq = entry.get("seq")
            seq_tag = f"#{seq}" if seq is not None else "#-"
            lvl = _sanitize_terminal_text(entry.get("level") or "log")
            text = _sanitize_terminal_text(entry.get("text") or "")
            lines.append(f"{seq_tag}\t{lvl}\t{text}")
        return lines

    return [json.dumps(resp, ensure_ascii=False)]


def _emit_workbench_error(ctx: Context, err: WorkbenchError, *, as_json: bool) -> None:
    if as_json:
        ctx.out.line(json.dumps(err.to_payload(), ensure_ascii=False))
        sys.exit(err.code)
    ctx.out.err_line(f"workbench error [{err.error_code}]: {err.error_message}")
    if err.details:
        for key, label in (
            ("url", "url"),
            ("host", "host"),
            ("projectSlug", "project"),
            ("sessionId", "session"),
            ("reason", "reason"),
            ("ref", "ref"),
            ("requestedEpoch", "requestedEpoch"),
            ("refEpoch", "refEpoch"),
            ("startEpoch", "startEpoch"),
            ("currentEpoch", "currentEpoch"),
            ("action", "action"),
            ("label", "label"),
            ("requiredCapability", "requiredCapability"),
            ("path", "path"),
        ):
            val = err.details.get(key)
            if val not in (None, ""):
                ctx.out.err_line(f"  {label}: {val}")
    if err.socket_path and err.error_code in ("socket_unavailable", "timeout", "host_unsupported", "l2_unsupported"):
        ctx.out.err_line(f"  socket: {err.socket_path}")
    if err.hint:
        ctx.out.err_line(f"  hint: {err.hint}")
    sys.exit(err.code)


def cmd_workbench(a: Any, ctx: Context | None = None) -> None:
    """Control dudu-app's host-owned right workbench sessions via WPP v1 over workbench.sock."""
    ctx = Context.from_env() if ctx is None else ctx
    as_json = bool(getattr(a, "json", False))
    sub = getattr(a, "workbench_cmd", "")
    client = WorkbenchClient(ctx)
    try:
        if sub == "open":
            resp = client.open(
                a.target,
                project=getattr(a, "project", None),
                title=getattr(a, "title", None),
                session=getattr(a, "session", None),
                background=bool(getattr(a, "background", False)),
                focus=bool(getattr(a, "focus", False)),
            )
        elif sub == "navigate":
            resp = client.navigate(
                a.session_id,
                a.target,
                title=getattr(a, "title", None),
                focus=bool(getattr(a, "focus", False)),
            )
        elif sub == "reload":
            resp = client.reload(
                a.session_id,
                hard=bool(getattr(a, "hard", False)),
                focus=bool(getattr(a, "focus", False)),
            )
        elif sub == "show":
            resp = client.show(
                a.session_id,
                focus=bool(getattr(a, "focus", False)),
            )
        elif sub == "ls":
            resp = client.ls(project=getattr(a, "project", None))
        elif sub == "close":
            resp = client.close(a.session_id)
        elif sub == "snapshot":
            resp = client.snapshot(a.session_id)
        elif sub == "click":
            resp = client.click(a.session_id, a.ref, epoch=getattr(a, "epoch", None))
        elif sub == "type":
            resp = client.type_text(
                a.session_id,
                a.ref,
                a.text,
                clear=bool(getattr(a, "clear", False)),
                submit=bool(getattr(a, "submit", False)),
                epoch=getattr(a, "epoch", None),
            )
        elif sub == "press":
            resp = client.press(
                a.session_id,
                a.key,
                ref=getattr(a, "ref", None),
                epoch=getattr(a, "epoch", None),
            )
        elif sub == "select":
            resp = client.select(
                a.session_id,
                a.ref,
                a.value,
                epoch=getattr(a, "epoch", None),
            )
        elif sub == "hover":
            resp = client.hover(a.session_id, a.ref, epoch=getattr(a, "epoch", None))
        elif sub == "scroll":
            resp = client.scroll(
                a.session_id,
                direction=getattr(a, "direction", None),
                amount=getattr(a, "amount", None),
                ref=getattr(a, "ref", None),
                epoch=getattr(a, "epoch", None),
            )
        elif sub == "wait":
            resp = client.wait(
                a.session_id,
                ref=getattr(a, "ref", None),
                text=getattr(a, "text", None),
                ms=getattr(a, "ms", None),
                timeout_ms=getattr(a, "timeout", None),
            )
        elif sub == "screenshot":
            resp = client.screenshot(
                a.session_id,
                out=getattr(a, "out", None),
            )
        elif sub == "console":
            resp = client.console(
                a.session_id,
                level=getattr(a, "level", None),
                limit=getattr(a, "limit", None),
            )
        else:
            raise Refused(f"unknown workbench subcommand: {sub}")
    except WorkbenchError as err:
        _emit_workbench_error(ctx, err, as_json=as_json)
        return
    except PmError as err:
        if as_json:
            payload = {
                "wpp": WPP_PROTOCOL_VERSION,
                "ok": False,
                "error": {"code": "invalid_request", "message": str(err)},
            }
            ctx.out.line(json.dumps(payload, ensure_ascii=False))
            sys.exit(err.code)
        if str(err):
            ctx.out.err_line(f"workbench error [invalid_request]: {err}")
            sys.exit(err.code)
        exit_with(ctx, err)
        return

    if as_json:
        ctx.out.line(json.dumps(resp, ensure_ascii=False))
        return
    for line in _format_human_success(sub, resp, project_filter=getattr(a, "project", None)):
        ctx.out.line(line)


def register_workbench_command(sub: Any) -> None:
    wb = sub.add_parser("workbench", help="control dudu-app right-side workbench browser sessions via WPP v1 over workbench.sock")
    wb.add_argument("--json", action="store_true", help="output structured WPP v1 JSON")
    _ep = ("--epoch", "expected page navigation epoch for stale-ref guard", {"type": int, "metavar": "N"})
    _focus = ("--focus", True, "focus the target project and expand the workbench")
    add_subcommands(wb, "workbench_cmd", [
        ("open", "open a URL or project-local file in the right-side workbench", [
            ("target", "URL (http/https/about:blank/:port) or local file path", {"metavar": "URL_OR_PATH"}),
            ("--project", "target project slug (default: caller's project)", {"metavar": "SLUG"}),
            ("--title", "optional tab title", {"metavar": "TITLE"}),
            ("--session", "reuse and navigate an existing workbench session ID", {"metavar": "ID"}),
            ("mutex", [("--background", True, "open without stealing focus"), _focus]),
        ]),
        ("navigate", "navigate an existing workbench session to a new URL or local file", [
            ("session_id", "workbench session ID"), ("target", "target URL or local file path", {"metavar": "URL_OR_PATH"}),
            ("--title", "optional updated tab title", {"metavar": "TITLE"}), _focus,
        ]),
        ("reload", "reload an existing workbench session", [("session_id", "workbench session ID"), ("--hard", True, "request a hard reload"), _focus]),
        ("show", "reveal and activate an existing workbench session tab", [("session_id", "workbench session ID"), _focus]),
        ("ls", "list active workbench sessions", [("--project", "filter sessions by project slug", {"metavar": "SLUG"})]),
        ("close", "close an active workbench session", [("session_id", "workbench session ID")]),
        ("snapshot", "capture an accessibility snapshot and element refs of a workbench page", [("session_id", "workbench session ID")]),
        ("click", "click an element by ref in a workbench page", [("session_id", "workbench session ID"), ("ref", "element ref"), _ep]),
        ("type", "type text into an input element by ref in a workbench page", [
            ("session_id", "workbench session ID"), ("ref", "element ref"), ("text", "text to input"),
            ("--clear", True, "clear existing value"), ("--submit", True, "press Enter and submit"), _ep,
        ]),
        ("press", "press a keyboard key or shortcut in a workbench page", [
            ("session_id", "workbench session ID"), ("key", "key or chord"),
            ("--ref", "optional element ref to focus first", {"metavar": "REF"}), _ep,
        ]),
        ("select", "select an option value in a <select> element by ref", [("session_id", "workbench session ID"), ("ref", "element ref"), ("value", "option value or label"), _ep]),
        ("hover", "hover over an element by ref in a workbench page", [("session_id", "workbench session ID"), ("ref", "element ref"), _ep]),
        ("scroll", "scroll a workbench page by direction/amount or scroll an element into view", [
            ("session_id", "workbench session ID"), ("--direction", "scroll direction", {"choices": ("up", "down", "left", "right")}),
            ("--amount", "scroll distance in pixels", {"type": int, "metavar": "PX"}), ("--ref", "element ref", {"metavar": "REF"}), _ep,
        ]),
        ("wait", "wait for a ref, text, duration, or DOM idle in a workbench page", [
            ("session_id", "workbench session ID"),
            ("mutex", [("--ref", "wait for ref", {"metavar": "REF"}), ("--text", "wait for text", {"metavar": "TEXT"}), ("--ms", "wait ms", {"type": int, "metavar": "N"})]),
            ("--timeout", "max timeout in ms", {"type": int, "metavar": "MS"}),
        ]),
        ("screenshot", "capture a secret-masked PNG screenshot of a workbench page", [
            ("session_id", "workbench session ID"), ("--out", "output PNG path", {"metavar": "PATH"}),
        ]),
        ("console", "read redacted console/error entries from a workbench page", [
            ("session_id", "workbench session ID"), ("--level", "filter by console level", {"action": "append", "metavar": "LEVEL"}),
            ("--limit", "max recent entries", {"type": int, "metavar": "N"}),
        ]),
    ], common=[("--json", "output structured WPP v1 JSON", {"action": "store_true", "default": argparse.SUPPRESS})])
