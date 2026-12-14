"""Isolated unit tests for `pm.py workbench` (WPP v1 NDJSON client, CLI, and PM hook guardrail).

All sockets and ledger homes live under short temporary directories in `/tmp` (respecting macOS's
104-byte Unix socket `sun_path` limit) and never touch the user's real `~/.dudu`.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent / "src"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from pmlib import cli, context, hooks  # noqa: E402
from pmlib.agents.pm_shell import is_pm_coordination_command, shell_reason  # noqa: E402
from pmlib.gitrepo import GitRepo  # noqa: E402
from pmlib.terminals.hc import HcHost, TerminalInfo  # noqa: E402
from pmlib.workbench import WorkbenchClient, WorkbenchError, classify_target, resolve_actor  # noqa: E402


class _MockWorkbenchServer:
    """Minimal threaded WPP v1 NDJSON Unix-socket server for isolated tests."""

    def __init__(self, sock_path: Path, handler=None) -> None:
        self.sock_path = sock_path
        self.sock_path.parent.mkdir(parents=True, exist_ok=True)
        self.requests: list[dict] = []
        self._handler = handler
        self._stop = threading.Event()
        self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._sock.bind(str(self.sock_path))
        self._sock.listen(16)
        self._sock.settimeout(0.05)
        self._sessions: dict[str, dict] = {}
        self._order: list[str] = []
        self._ref_epochs: dict[str, dict[str, int]] = {}
        self._console_entries: dict[str, list[dict]] = {}
        self._seq = 0
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                self._handle_conn(conn)
            except OSError:
                pass
            finally:
                try:
                    conn.close()
                except OSError:
                    pass

    def _handle_conn(self, conn: socket.socket) -> None:
        conn.settimeout(2.0)
        buf = bytearray()
        while b"\n" not in buf:
            chunk = conn.recv(4096)
            if not chunk:
                break
            buf.extend(chunk)
        line = bytes(buf).split(b"\n", 1)[0].strip()
        if not line:
            return
        req = json.loads(line.decode("utf-8"))
        self.requests.append(req)
        if self._handler is not None:
            raw = self._handler(req, conn)
            if raw is None:
                return
            if isinstance(raw, (bytes, bytearray)):
                conn.sendall(bytes(raw))
                return
            resp = raw
        else:
            resp = self._default_dispatch(req)
        conn.sendall((json.dumps(resp, ensure_ascii=False) + "\n").encode("utf-8"))

    def _default_dispatch(self, req: dict) -> dict:
        op = req.get("op")
        req_id = req.get("id", "")
        args = req.get("args") or {}
        if op == "open":
            raw_target = args.get("url") or args.get("path") or ""
            if "example.com" in raw_target:
                return {
                    "wpp": 1,
                    "id": req_id,
                    "ok": False,
                    "error": {
                        "code": "needs_confirmation",
                        "message": "external domain 'example.com' requires user confirmation under D3 policy",
                        "details": {
                            "url": raw_target,
                            "host": "example.com",
                            "domainClass": "external",
                            "needsConfirmation": True,
                            "projectSlug": args.get("projectSlug"),
                        },
                    },
                }
            if raw_target.startswith("javascript:"):
                return {
                    "wpp": 1,
                    "id": req_id,
                    "ok": False,
                    "error": {
                        "code": "policy_denied",
                        "message": "URL scheme 'javascript:' is denied by policy",
                    },
                }
            sid = req.get("session")
            reused = False
            if sid:
                if sid not in self._sessions:
                    return {
                        "wpp": 1,
                        "id": req_id,
                        "ok": False,
                        "error": {"code": "no_session", "message": f"workbench session '{sid}' not found"},
                    }
                sess = self._sessions[sid]
                sess["url"] = raw_target
                if args.get("title"):
                    sess["title"] = args["title"]
                sess["epoch"] += 1
                sess["reloadNonce"] += 1
                reused = True
            else:
                self._seq += 1
                sid = f"wb_{self._seq:08x}"
                sess = {
                    "id": sid,
                    "projectSlug": args.get("projectSlug"),
                    "tabId": sid,
                    "url": raw_target,
                    "localPath": args.get("path"),
                    "previewUrl": f"dudu-wb://localhost/session/{sid}/index.html" if args.get("path") else None,
                    "title": args.get("title"),
                    "epoch": 1,
                    "reloadNonce": 0,
                    "owner": (req.get("actor") or {}).get("kind", "agent"),
                }
                self._sessions[sid] = sess
                self._order.append(sid)
            return {
                "wpp": 1,
                "id": req_id,
                "ok": True,
                "result": {
                    "sessionId": sid,
                    "tabId": sess["tabId"],
                    "reused": reused,
                    "viewer": "gui",
                    "queued": False,
                    "previewUrl": sess["previewUrl"],
                    "session": sess,
                },
            }

        if op == "navigate":
            sid = req.get("session")
            if sid not in self._sessions:
                return {
                    "wpp": 1,
                    "id": req_id,
                    "ok": False,
                    "error": {"code": "no_session", "message": f"workbench session '{sid}' not found"},
                }
            sess = self._sessions[sid]
            sess["url"] = args.get("url") or args.get("path") or ""
            if args.get("title"):
                sess["title"] = args["title"]
            sess["epoch"] += 1
            return {
                "wpp": 1,
                "id": req_id,
                "ok": True,
                "result": {
                    "sessionId": sid,
                    "epoch": sess["epoch"],
                    "viewer": "gui",
                    "queued": False,
                    "session": sess,
                },
            }

        if op == "reload":
            sid = req.get("session")
            if sid not in self._sessions:
                return {
                    "wpp": 1,
                    "id": req_id,
                    "ok": False,
                    "error": {"code": "no_session", "message": f"workbench session '{sid}' not found"},
                }
            sess = self._sessions[sid]
            sess["epoch"] += 1
            sess["reloadNonce"] += 1
            return {
                "wpp": 1,
                "id": req_id,
                "ok": True,
                "result": {
                    "sessionId": sid,
                    "epoch": sess["epoch"],
                    "reloadNonce": sess["reloadNonce"],
                    "hard": bool(args.get("hard")),
                    "viewer": "gui",
                    "queued": False,
                    "session": sess,
                },
            }

        if op == "show":
            sid = req.get("session")
            if sid not in self._sessions:
                return {
                    "wpp": 1,
                    "id": req_id,
                    "ok": False,
                    "error": {"code": "no_session", "message": f"workbench session '{sid}' not found"},
                }
            sess = self._sessions[sid]
            return {
                "wpp": 1,
                "id": req_id,
                "ok": True,
                "result": {
                    "sessionId": sid,
                    "viewer": "gui",
                    "queued": False,
                    "session": sess,
                },
            }

        if op == "ls":
            proj = args.get("projectSlug")
            items = [
                self._sessions[sid]
                for sid in self._order
                if sid in self._sessions and (not proj or self._sessions[sid].get("projectSlug") == proj)
            ]
            return {
                "wpp": 1,
                "id": req_id,
                "ok": True,
                "result": {"sessions": items, "count": len(items), "viewer": "gui"},
            }

        if op == "close":
            sid = req.get("session")
            if sid not in self._sessions:
                return {
                    "wpp": 1,
                    "id": req_id,
                    "ok": False,
                    "error": {"code": "no_session", "message": f"workbench session '{sid}' not found"},
                }
            removed = self._sessions.pop(sid)
            self._ref_epochs.pop(sid, None)
            self._console_entries.pop(sid, None)
            self._order = [x for x in self._order if x != sid]
            return {
                "wpp": 1,
                "id": req_id,
                "ok": True,
                "result": {
                    "closed": True,
                    "sessionId": removed["id"],
                    "tabId": removed["tabId"],
                    "projectSlug": removed["projectSlug"],
                    "viewer": "gui",
                },
            }

        if op in ("snapshot", "click", "type", "press", "select", "hover", "scroll", "wait", "screenshot", "console"):
            return self._dispatch_layer2(op, req_id, req.get("session"), args)

        return {
            "wpp": 1,
            "id": req_id,
            "ok": False,
            "error": {"code": "invalid_request", "message": f"unknown op {op!r}"},
        }

    def _validate_l2_ref_epoch(self, sid: str, sess: dict, args: dict) -> dict | None:
        req_epoch = args.get("epoch")
        if req_epoch is not None and req_epoch != sess["epoch"]:
            return {
                "code": "stale_ref",
                "message": f"requested epoch {req_epoch} does not match current session epoch {sess['epoch']}",
                "details": {
                    "requestedEpoch": req_epoch,
                    "currentEpoch": sess["epoch"],
                    "sessionId": sid,
                },
            }
        raw_ref = args.get("ref") or args.get("targetRef")
        if isinstance(raw_ref, str) and raw_ref.strip():
            norm = raw_ref.strip()
            if not norm.startswith("@") and norm.lower().startswith("e") and norm[1:].isdigit():
                norm = "@" + norm.lower()
            ref_map = self._ref_epochs.get(sid)
            if ref_map is not None:
                issued = ref_map.get(norm)
                if issued is None or issued != sess["epoch"]:
                    details: dict = {
                        "ref": norm,
                        "currentEpoch": sess["epoch"],
                        "sessionId": sid,
                    }
                    if issued is not None:
                        details["refEpoch"] = issued
                    return {
                        "code": "stale_ref",
                        "message": f"ref {norm} is stale; current epoch is {sess['epoch']}",
                        "details": details,
                    }
        return None

    def _dispatch_layer2(self, op: str, req_id: str, sid: str | None, args: dict) -> dict:
        if not sid or sid not in self._sessions:
            return {
                "wpp": 1,
                "id": req_id,
                "ok": False,
                "error": {"code": "no_session", "message": f"workbench session '{sid}' not found"},
            }
        sess = self._sessions[sid]

        if op not in ("snapshot", "console"):
            err = self._validate_l2_ref_epoch(sid, sess, args)
            if err is not None:
                return {"wpp": 1, "id": req_id, "ok": False, "error": err}

        if op == "snapshot":
            ep = sess["epoch"]
            ref_map = self._ref_epochs.setdefault(sid, {})
            for r in ("@e1", "@e2", "@e3", "@e4"):
                ref_map[r] = ep
            tree = "\n".join([
                f'- page: url={sess["url"]} title="Demo" epoch={ep} viewport=1280x800',
                '- button "Submit" [ref=@e1]',
                '- textbox "Query" [ref=@e2] value=""',
                '- combobox "Mode" [ref=@e3] value="opt-a"',
                '- link "Docs" [ref=@e4]',
            ])
            return {
                "wpp": 1,
                "id": req_id,
                "ok": True,
                "result": {
                    "sessionId": sid,
                    "url": sess["url"],
                    "title": "Demo",
                    "epoch": ep,
                    "maxRefNum": 4,
                    "viewport": {"width": 1280, "height": 800},
                    "elements": [
                        {"ref": "@e1", "role": "button", "name": "Submit", "interactive": True},
                        {"ref": "@e2", "role": "textbox", "name": "Query", "interactive": True},
                        {"ref": "@e3", "role": "combobox", "name": "Mode", "interactive": True},
                        {"ref": "@e4", "role": "link", "name": "Docs", "interactive": True},
                    ],
                    "interactiveCount": 4,
                    "tree": tree,
                    "truncated": False,
                    "tookMs": 12,
                },
            }

        if op == "click":
            return {
                "wpp": 1,
                "id": req_id,
                "ok": True,
                "result": {
                    "sessionId": sid,
                    "clicked": True,
                    "ref": args.get("ref"),
                    "role": "button",
                    "name": "Submit",
                    "bounds": {"x": 10, "y": 20, "w": 80, "h": 32},
                    "epoch": sess["epoch"],
                    "url": sess["url"],
                    "tookMs": 8,
                },
            }

        if op == "type":
            text = args.get("text", "")
            return {
                "wpp": 1,
                "id": req_id,
                "ok": True,
                "result": {
                    "sessionId": sid,
                    "typed": True,
                    "ref": args.get("ref"),
                    "length": len(text),
                    "sensitive": False,
                    "submitted": bool(args.get("submit")),
                    "epoch": sess["epoch"],
                    "tookMs": 9,
                },
            }

        if op == "press":
            return {
                "wpp": 1,
                "id": req_id,
                "ok": True,
                "result": {
                    "sessionId": sid,
                    "pressed": True,
                    "key": args.get("key"),
                    "ref": args.get("ref"),
                    "epoch": sess["epoch"],
                    "tookMs": 5,
                },
            }

        if op == "select":
            val = args.get("value")
            return {
                "wpp": 1,
                "id": req_id,
                "ok": True,
                "result": {
                    "sessionId": sid,
                    "selected": [val],
                    "ref": args.get("ref"),
                    "epoch": sess["epoch"],
                    "tookMs": 6,
                },
            }

        if op == "hover":
            return {
                "wpp": 1,
                "id": req_id,
                "ok": True,
                "result": {
                    "sessionId": sid,
                    "hovered": True,
                    "ref": args.get("ref"),
                    "bounds": {"x": 100, "y": 40, "w": 60, "h": 24},
                    "epoch": sess["epoch"],
                    "tookMs": 4,
                },
            }

        if op == "scroll":
            dx = int(args.get("dx") or 0)
            dy = int(args.get("dy") or (480 if not args.get("ref") and not dx else 0))
            return {
                "wpp": 1,
                "id": req_id,
                "ok": True,
                "result": {
                    "sessionId": sid,
                    "scrolled": True,
                    "ref": args.get("ref"),
                    "scrollX": max(0, dx),
                    "scrollY": max(0, dy),
                    "maxScrollX": 200,
                    "maxScrollY": 1600,
                    "epoch": sess["epoch"],
                    "tookMs": 4,
                },
            }

        if op == "wait":
            return {
                "wpp": 1,
                "id": req_id,
                "ok": True,
                "result": {
                    "sessionId": sid,
                    "matched": True,
                    "waitedMs": 0,
                    "epoch": sess["epoch"],
                    "tookMs": 3,
                },
            }

        if op == "screenshot":
            out_path = args.get("out") or f"/tmp/{sid}-shot.png"
            if "/etc/" in out_path:
                return {
                    "wpp": 1,
                    "id": req_id,
                    "ok": False,
                    "error": {
                        "code": "policy_denied",
                        "message": "screenshot output path is outside allowed project roots",
                        "details": {"path": out_path},
                    },
                }
            return {
                "wpp": 1,
                "id": req_id,
                "ok": True,
                "result": {
                    "sessionId": sid,
                    "path": out_path,
                    "width": 1280,
                    "height": 800,
                    "bytes": 4096,
                    "mimeType": "image/png",
                    "epoch": sess["epoch"],
                    "tookMs": 45,
                },
            }

        if op == "console":
            # Enforce exact Rust ConsoleArgs schema: `level` MUST be a JSON array when present.
            if "level" in args and not isinstance(args["level"], list):
                return {
                    "wpp": 1,
                    "id": req_id,
                    "ok": False,
                    "error": {
                        "code": "invalid_request",
                        "message": "invalid console args: level must be a sequence",
                    },
                }
            entries = self._console_entries.get(
                sid,
                [
                    {"seq": 1, "level": "log", "text": "boot ok", "ts": 1000, "source": "console"},
                    {"seq": 2, "level": "warn", "text": "slow query", "ts": 1010, "source": "console"},
                    {"seq": 3, "level": "error", "text": "boom [REDACTED]", "ts": 1020, "source": "onerror"},
                ],
            )
            wanted = {str(lv).lower() for lv in args["level"]} if args.get("level") else None
            filtered = [e for e in entries if wanted is None or e["level"] in wanted]
            limit = args.get("limit")
            if isinstance(limit, int) and limit > 0 and len(filtered) > limit:
                filtered = filtered[-limit:]
            return {
                "wpp": 1,
                "id": req_id,
                "ok": True,
                "result": {
                    "sessionId": sid,
                    "entries": filtered,
                    "cursor": entries[-1]["seq"] if entries else 0,
                    "total": len(entries),
                    "tookMs": 3,
                },
            }

        return {
            "wpp": 1,
            "id": req_id,
            "ok": False,
            "error": {"code": "invalid_request", "message": f"unknown op {op!r}"},
        }

    def close(self) -> None:
        self._stop.set()
        try:
            self._sock.close()
        except OSError:
            pass
        self._thread.join(timeout=1.0)
        try:
            if self.sock_path.exists():
                self.sock_path.unlink()
        except OSError:
            pass


def _run_cli(home: Path, argv: list[str], *, env_extra: dict[str, str] | None = None, cwd: Path | None = None) -> tuple[int, str, str]:
    out_buf = io.StringIO()
    err_buf = io.StringIO()
    env = {"PM_HOME": str(home), "HOME": str(home), "PM_NO_DISCORD": "1"}
    if env_extra:
        env.update(env_extra)
    ctx = context.Context.from_env(str(home), env=env)
    ctx.out = context.StdOutput(out_buf, err_buf)
    prev_cwd = os.getcwd()
    try:
        if cwd is not None:
            os.chdir(cwd)
        try:
            cli.main(argv, ctx=ctx)
            rc = 0
        except SystemExit as exc:
            rc = exc.code if isinstance(exc.code, int) else 1
    finally:
        if cwd is not None:
            os.chdir(prev_cwd)
    return rc, out_buf.getvalue(), err_buf.getvalue()


class WorkbenchCliTests(unittest.TestCase):
    def setUp(self) -> None:
        # Short /tmp path keeps Unix domain socket path well below macOS's 104-byte sun_path limit.
        self._tmp = tempfile.TemporaryDirectory(dir="/tmp", prefix="wb_")
        self.addCleanup(self._tmp.cleanup)
        self.home = Path(self._tmp.name)
        self.sock_path = self.home / "run" / "workbench.sock"

    def _start_server(self, handler=None) -> _MockWorkbenchServer:
        srv = _MockWorkbenchServer(self.sock_path, handler=handler)
        self.addCleanup(srv.close)
        return srv

    def test_classify_target_urls_and_paths(self) -> None:
        work = self.home / "work"
        work.mkdir()
        demo = work / "report.html"
        demo.write_text("<h1>ok</h1>", encoding="utf-8")

        self.assertEqual(classify_target("http://localhost:5173/app", cwd=work), {"url": "http://localhost:5173/app"})
        self.assertEqual(classify_target("https://example.com", cwd=work), {"url": "https://example.com"})
        self.assertEqual(classify_target(":5173", cwd=work), {"url": ":5173"})
        self.assertEqual(classify_target("localhost:3000/ui", cwd=work), {"url": "localhost:3000/ui"})
        self.assertEqual(classify_target("about:blank", cwd=work), {"url": "about:blank"})
        self.assertEqual(classify_target("javascript:alert(1)", cwd=work), {"url": "javascript:alert(1)"})
        self.assertEqual(classify_target("/abs/index.html", cwd=work), {"path": "/abs/index.html"})
        self.assertEqual(classify_target("~/demo.html", cwd=work), {"path": "~/demo.html"})
        self.assertEqual(classify_target("./report.html", cwd=work), {"path": str(demo.resolve())})
        self.assertEqual(classify_target("report.html", cwd=work), {"path": str(demo.resolve())})
        self.assertEqual(classify_target("example.com", cwd=work), {"url": "example.com"})

    def test_full_lifecycle_all_subcommands_and_json(self) -> None:
        srv = self._start_server()

        # 1. open with --project, --title, --background, --json
        rc, out, err = _run_cli(
            self.home,
            [
                "workbench",
                "open",
                "http://localhost:5173",
                "--project",
                "demo",
                "--title",
                "Dev App",
                "--background",
                "--json",
            ],
        )
        self.assertEqual(rc, 0, err)
        data = json.loads(out)
        self.assertTrue(data["ok"])
        self.assertEqual(data["wpp"], 1)
        sid = data["result"]["sessionId"]
        self.assertTrue(sid.startswith("wb_"))
        self.assertEqual(srv.requests[-1]["op"], "open")
        self.assertEqual(srv.requests[-1]["args"]["url"], "http://localhost:5173")
        self.assertEqual(srv.requests[-1]["args"]["projectSlug"], "demo")
        self.assertEqual(srv.requests[-1]["args"]["title"], "Dev App")
        self.assertIs(srv.requests[-1]["args"]["focus"], False)
        self.assertEqual(srv.requests[-1]["actor"], {"kind": "user"})

        # 2. open reusing explicit --session and human output + --focus
        rc, out, err = _run_cli(
            self.home,
            ["workbench", "open", "http://localhost:5173/v2", "--session", sid, "--focus"],
        )
        self.assertEqual(rc, 0, err)
        self.assertIn(f"reused {sid}", out)
        self.assertEqual(srv.requests[-1]["session"], sid)
        self.assertIs(srv.requests[-1]["args"]["focus"], True)

        # 3. open with local file path
        local_html = self.home / "preview.html"
        local_html.write_text("<p>hi</p>", encoding="utf-8")
        rc, out, err = _run_cli(
            self.home,
            ["workbench", "open", str(local_html), "--project", "demo"],
        )
        self.assertEqual(rc, 0, err)
        self.assertIn("preview: dudu-wb://localhost/session/", out)
        self.assertEqual(srv.requests[-1]["args"]["path"], str(local_html))

        # 4. navigate
        rc, out, err = _run_cli(
            self.home,
            ["workbench", "navigate", sid, "http://localhost:5173/settings", "--title", "Settings", "--json"],
        )
        self.assertEqual(rc, 0, err)
        nav = json.loads(out)
        self.assertTrue(nav["ok"])
        self.assertEqual(nav["result"]["session"]["url"], "http://localhost:5173/settings")
        self.assertEqual(srv.requests[-1]["op"], "navigate")
        self.assertEqual(srv.requests[-1]["session"], sid)
        self.assertEqual(srv.requests[-1]["args"]["title"], "Settings")

        # 5. reload (human + --hard)
        rc, out, err = _run_cli(self.home, ["workbench", "reload", sid, "--hard"])
        self.assertEqual(rc, 0, err)
        self.assertIn(f"reloaded {sid}", out)
        self.assertIn("hard=true", out)
        self.assertEqual(srv.requests[-1]["op"], "reload")
        self.assertEqual(srv.requests[-1]["session"], sid)
        self.assertIs(srv.requests[-1]["args"]["hard"], True)

        # 6. show (with top-level --json before subcommand)
        rc, out, err = _run_cli(self.home, ["workbench", "--json", "show", sid, "--focus"])
        self.assertEqual(rc, 0, err)
        shown = json.loads(out)
        self.assertTrue(shown["ok"])
        self.assertEqual(shown["result"]["sessionId"], sid)
        self.assertEqual(srv.requests[-1]["op"], "show")
        self.assertEqual(srv.requests[-1]["session"], sid)
        self.assertIs(srv.requests[-1]["args"]["focus"], True)

        # 7. ls (unfiltered + --project filter)
        rc, out, err = _run_cli(self.home, ["workbench", "ls"])
        self.assertEqual(rc, 0, err)
        self.assertIn(sid, out)
        self.assertEqual(srv.requests[-1]["args"], {})

        rc, out, err = _run_cli(self.home, ["workbench", "ls", "--project", "other", "--json"])
        self.assertEqual(rc, 0, err)
        listed = json.loads(out)
        self.assertEqual(listed["result"]["count"], 0)
        self.assertEqual(srv.requests[-1]["args"], {"projectSlug": "other"})

        rc, out, err = _run_cli(self.home, ["workbench", "ls", "--project", "other"])
        self.assertEqual(rc, 0, err)
        self.assertIn("no workbench sessions for project other", out)

        # 8. close
        rc, out, err = _run_cli(self.home, ["workbench", "close", sid, "--json"])
        self.assertEqual(rc, 0, err)
        closed = json.loads(out)
        self.assertTrue(closed["result"]["closed"])
        self.assertEqual(srv.requests[-1]["op"], "close")
        self.assertEqual(srv.requests[-1]["session"], sid)

    def test_needs_confirmation_truthful_hint_and_no_confirm_flag(self) -> None:
        self._start_server()

        # --json mode -> exit code 2, truthful D3 hint (never claims a nonexistent UI approval flow)
        rc, out, err = _run_cli(
            self.home,
            ["workbench", "open", "https://example.com/docs", "--project", "demo", "--json"],
        )
        self.assertEqual(rc, 2)
        self.assertEqual(err, "")
        payload = json.loads(out)
        self.assertFalse(payload["ok"])
        self.assertEqual(payload["error"]["code"], "needs_confirmation")
        self.assertEqual(payload["error"]["details"]["host"], "example.com")
        hint_low = payload["error"]["hint"].lower()
        self.assertIn("does not expose", hint_low)
        self.assertNotIn("approve this domain in dudu-app", hint_low)

        # Human mode -> exit code 2 with host & truthful hint on stderr
        rc, out, err = _run_cli(
            self.home,
            ["workbench", "open", "https://example.com/docs", "--project", "demo"],
        )
        self.assertEqual(rc, 2)
        self.assertEqual(out, "")
        self.assertIn("needs_confirmation", err)
        self.assertIn("host: example.com", err)
        self.assertIn("hint:", err)
        self.assertIn("does not expose", err.lower())

        # --confirm is not implemented in dudu-app d10654e OpenArgs and must not be exposed as a dead flag
        parser = cli.build_parser()
        parse_err = io.StringIO()
        with contextlib.redirect_stderr(parse_err), self.assertRaises(SystemExit) as parse_exc:
            parser.parse_args(["workbench", "open", "https://example.com/docs", "--project", "demo", "--confirm"])
        self.assertEqual(parse_exc.exception.code, 2)
        self.assertIn("--confirm", parse_err.getvalue())

    def test_socket_missing_and_refused_structured_errors(self) -> None:
        # 1. Socket missing -> human mode
        rc, out, err = _run_cli(self.home, ["workbench", "ls"])
        self.assertEqual(rc, 1)
        self.assertEqual(out, "")
        self.assertIn("socket_unavailable", err)
        self.assertIn(str(self.sock_path), err)
        self.assertIn("hint:", err)

        # 2. Socket missing -> --json mode
        rc, out, err = _run_cli(self.home, ["workbench", "open", "http://localhost:5173", "--project", "demo", "--json"])
        self.assertEqual(rc, 1)
        self.assertEqual(err, "")
        payload = json.loads(out)
        self.assertFalse(payload["ok"])
        self.assertEqual(payload["error"]["code"], "socket_unavailable")
        self.assertEqual(payload["error"]["socket"], str(self.sock_path))
        self.assertIn("dudu-app", payload["error"]["hint"])

        # 3. Stale socket (bound then closed without unlink -> ConnectionRefusedError)
        self.sock_path.parent.mkdir(parents=True, exist_ok=True)
        stale = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        stale.bind(str(self.sock_path))
        stale.close()
        rc, out, err = _run_cli(self.home, ["workbench", "ls", "--json"])
        self.assertEqual(rc, 1)
        payload = json.loads(out)
        self.assertFalse(payload["ok"])
        self.assertEqual(payload["error"]["code"], "socket_unavailable")
        self.assertIn("refused", payload["error"]["message"])

    def test_timeout_and_protocol_errors_do_not_hang_or_crash(self) -> None:
        # 1. Silent server that never replies -> bounded timeout
        release = threading.Event()

        def hang_handler(_req, _conn):
            release.wait(2.0)
            return None

        srv = self._start_server(handler=hang_handler)
        self.addCleanup(release.set)
        ctx = context.Context.from_env(str(self.home), env={"PM_HOME": str(self.home), "HOME": str(self.home)})
        client = WorkbenchClient(ctx, timeout_s=0.15)
        t0 = time.monotonic()
        with self.assertRaises(WorkbenchError) as raised:
            client.ls()
        elapsed = time.monotonic() - t0
        self.assertLess(elapsed, 1.5)
        self.assertEqual(raised.exception.error_code, "timeout")
        release.set()
        srv.close()

        # 2. Malformed JSON response -> protocol_error
        srv_bad = self._start_server(handler=lambda _req, _conn: b"not-json\n")
        rc, out, err = _run_cli(self.home, ["workbench", "ls", "--json"])
        self.assertEqual(rc, 1)
        payload = json.loads(out)
        self.assertFalse(payload["ok"])
        self.assertEqual(payload["error"]["code"], "protocol_error")
        srv_bad.close()

    def test_strict_wpp_v1_response_validation(self) -> None:
        bad_cases = [
            ("wrong_version_int", lambda req: {"wpp": 2, "id": req["id"], "ok": True, "result": {}}),
            ("missing_version", lambda req: {"id": req["id"], "ok": True, "result": {}}),
            ("bool_version", lambda req: {"wpp": True, "id": req["id"], "ok": True, "result": {}}),
            ("str_version", lambda req: {"wpp": "1", "id": req["id"], "ok": True, "result": {}}),
            ("wrong_id", lambda _req: {"wpp": 1, "id": "wb-mismatch", "ok": True, "result": {}}),
            ("missing_id", lambda _req: {"wpp": 1, "ok": True, "result": {}}),
            ("non_str_id", lambda _req: {"wpp": 1, "id": 123, "ok": True, "result": {}}),
            ("int_ok_1", lambda req: {"wpp": 1, "id": req["id"], "ok": 1, "result": {}}),
            ("int_ok_0", lambda req: {"wpp": 1, "id": req["id"], "ok": 0, "error": {"code": "no_session"}}),
            ("str_ok", lambda req: {"wpp": 1, "id": req["id"], "ok": "true", "result": {}}),
            ("none_ok", lambda req: {"wpp": 1, "id": req["id"], "ok": None, "result": {}}),
            ("missing_ok", lambda req: {"wpp": 1, "id": req["id"], "result": {}}),
            ("non_dict_result", lambda req: {"wpp": 1, "id": req["id"], "ok": True, "result": []}),
            ("missing_error_obj", lambda req: {"wpp": 1, "id": req["id"], "ok": False}),
            ("missing_error_code", lambda req: {"wpp": 1, "id": req["id"], "ok": False, "error": {"message": "x"}}),
        ]
        for label, build_resp in bad_cases:
            with self.subTest(case=label):
                srv = self._start_server(handler=lambda req, _conn, _b=build_resp: _b(req))
                rc, out, err = _run_cli(self.home, ["workbench", "ls", "--json"])
                srv.close()
                self.assertEqual(rc, 1, f"{label}: expected non-zero exit")
                payload = json.loads(out)
                self.assertFalse(payload["ok"])
                self.assertEqual(payload["error"]["code"], "protocol_error", f"{label}: {payload}")

        # Every session-targeted op (open --session, navigate, reload, show, close) must reject
        # missing or mismatched `sessionId` / `session.id` with `protocol_error`.
        session_mismatch_cases = [
            ("open_session_wrong_sid", ["workbench", "open", "http://localhost:5173", "--session", "wb_target1", "--json"],
             {"sessionId": "wb_other999", "session": {"id": "wb_other999", "url": "http://localhost:5173"}}),
            ("open_session_wrong_nested_id", ["workbench", "open", "http://localhost:5173", "--session", "wb_target1", "--json"],
             {"sessionId": "wb_target1", "session": {"id": "wb_other999", "url": "http://localhost:5173"}}),
            ("open_session_missing_sid", ["workbench", "open", "http://localhost:5173", "--session", "wb_target1", "--json"],
             {"session": {"id": "wb_target1", "url": "http://localhost:5173"}}),
            ("show_wrong_sid", ["workbench", "show", "wb_target1", "--json"],
             {"sessionId": "wb_other999", "session": {"id": "wb_other999", "url": "http://localhost:5173"}}),
            ("show_wrong_nested_id", ["workbench", "show", "wb_target1", "--json"],
             {"sessionId": "wb_target1", "session": {"id": "wb_other999", "url": "http://localhost:5173"}}),
            ("show_missing_sid", ["workbench", "show", "wb_target1", "--json"],
             {"viewer": "gui"}),
            ("navigate_wrong_sid", ["workbench", "navigate", "wb_target1", "http://localhost:5173/x", "--json"],
             {"sessionId": "wb_other999", "session": {"id": "wb_other999", "url": "http://localhost:5173/x"}}),
            ("reload_wrong_nested_id", ["workbench", "reload", "wb_target1", "--json"],
             {"sessionId": "wb_target1", "session": {"id": "wb_other999"}}),
            ("close_wrong_session", ["workbench", "close", "wb_target1", "--json"],
             {"closed": True, "sessionId": "wb_other999"}),
            ("close_missing_session", ["workbench", "close", "wb_target1", "--json"],
             {"closed": True}),
        ]
        for label, argv, result_obj in session_mismatch_cases:
            with self.subTest(case=label):
                srv = self._start_server(
                    handler=lambda req, _conn, _r=result_obj: {"wpp": 1, "id": req["id"], "ok": True, "result": _r}
                )
                rc, out, err = _run_cli(self.home, argv)
                srv.close()
                self.assertEqual(rc, 1, f"{label}: expected non-zero exit")
                payload = json.loads(out)
                self.assertFalse(payload["ok"])
                self.assertEqual(payload["error"]["code"], "protocol_error", f"{label}: {payload}")

    def test_policy_denied_and_no_session_errors(self) -> None:
        self._start_server()

        rc, out, err = _run_cli(self.home, ["workbench", "open", "javascript:alert(1)", "--project", "demo", "--json"])
        self.assertEqual(rc, 1)
        payload = json.loads(out)
        self.assertEqual(payload["error"]["code"], "policy_denied")
        self.assertIn("D3 policy", payload["error"]["hint"])

        rc, out, err = _run_cli(self.home, ["workbench", "close", "wb_missing", "--json"])
        self.assertEqual(rc, 1)
        payload = json.loads(out)
        self.assertEqual(payload["error"]["code"], "no_session")
        self.assertIn("pm.py workbench ls", payload["error"]["hint"])

    def test_actor_and_project_inference_for_pm_and_worker(self) -> None:
        srv = self._start_server()
        repo = self.home / "repo-alpha"
        repo.mkdir()
        (self.home / "pms").mkdir(parents=True, exist_ok=True)
        (self.home / "pms" / "alpha.json").write_text(
            json.dumps({"slug": "alpha", "project": "alpha", "repo": str(repo), "pane": "hc:t10", "runtime": "hc"}),
            encoding="utf-8",
        )
        (self.home / "tasks").mkdir(parents=True, exist_ok=True)
        (self.home / "tasks" / "alpha-task-1.json").write_text(
            json.dumps({
                "id": "alpha-task-1",
                "status": "in_progress",
                "project_slug": "alpha",
                "repo": str(repo),
                "pane": "hc:t11",
                "dispatched": True,
            }),
            encoding="utf-8",
        )

        # PM terminal infers kind=pm and project=alpha
        pm_ctx = context.Context.from_env(
            str(self.home),
            env={"PM_HOME": str(self.home), "HOME": str(self.home), "HC_TERMINAL_ID": "t10"},
        )
        pm_ctx.hc = mock.Mock()
        pm_ctx.hc.get.return_value = TerminalInfo(address="t10", labels={"pm": "alpha"})
        self.assertEqual(resolve_actor(pm_ctx), {"kind": "pm", "terminal": "hc:t10", "project": "alpha"})
        WorkbenchClient(pm_ctx).open("http://localhost:5173")
        self.assertEqual(srv.requests[-1]["args"]["projectSlug"], "alpha")
        self.assertEqual(srv.requests[-1]["actor"]["kind"], "pm")

        # Worker terminal infers kind=worker, task=alpha-task-1, project=alpha
        w_ctx = context.Context.from_env(
            str(self.home),
            env={"PM_HOME": str(self.home), "HOME": str(self.home), "HC_TERMINAL_ID": "t11"},
        )
        w_ctx.hc = mock.Mock()
        w_ctx.hc.get.return_value = TerminalInfo(address="t11", labels={"task": "alpha-task-1"})
        self.assertEqual(
            resolve_actor(w_ctx),
            {"kind": "worker", "terminal": "hc:t11", "task": "alpha-task-1", "project": "alpha"},
        )
        WorkbenchClient(w_ctx).open("http://localhost:5173")
        self.assertEqual(srv.requests[-1]["args"]["projectSlug"], "alpha")
        self.assertEqual(srv.requests[-1]["actor"]["task"], "alpha-task-1")

    def test_pm_hook_pre_tool_allows_workbench_commands(self) -> None:
        pm_script = (SCRIPTS / "pm.py").as_posix()
        commands = [
            f"python3 {pm_script} workbench open http://localhost:5173 --project dudu --background --json",
            f"PM_HOME={self.home} python3 {pm_script} workbench open \"http://localhost:5173/?a=1&b=2\" --project dudu --focus",
            f"python3 {pm_script} workbench navigate wb_12345678 http://localhost:5173/app",
            f"python3 {pm_script} workbench reload wb_12345678",
            f"python3 {pm_script} workbench show wb_12345678",
            f"python3 {pm_script} workbench ls --project dudu --json",
            f"python3 {pm_script} workbench close wb_12345678",
            f"python3 {pm_script} workbench snapshot wb_12345678 --json",
            f"python3 {pm_script} workbench click wb_12345678 @e1 --epoch 1 --json",
            f'python3 {pm_script} workbench type wb_12345678 @e2 "hello sleep 60" --clear --submit --epoch 1',
            f"python3 {pm_script} workbench press wb_12345678 Enter --ref @e2 --epoch 1",
            f"python3 {pm_script} workbench select wb_12345678 @e3 opt-b --epoch 1",
            f"python3 {pm_script} workbench hover wb_12345678 @e4 --epoch 1",
            f"python3 {pm_script} workbench scroll wb_12345678 --direction down --amount 400 --epoch 1",
            f'python3 {pm_script} workbench wait wb_12345678 --text "Loaded" --timeout 5000 --json',
            f"python3 {pm_script} workbench screenshot wb_12345678 --out ./shot.png --json",
            f"python3 {pm_script} workbench console wb_12345678 --level error --limit 20 --json",
        ]
        for cmd in commands:
            with self.subTest(cmd=cmd):
                self.assertIsNone(shell_reason(cmd, strict_investigation=False))
                self.assertIsNone(shell_reason(cmd, strict_investigation=True))
                self.assertTrue(is_pm_coordination_command(cmd))

        # End-to-end hook-pre-tool in a registered PM terminal with max_turn_tools=1 (both Claude & Agy).
        repo = self.home / "repo-pm"
        repo.mkdir()
        (self.home / "pms").mkdir(parents=True, exist_ok=True)
        (self.home / "pms" / "pm-demo.json").write_text(
            json.dumps({"slug": "pm-demo", "project": "pm-demo", "repo": str(repo), "pane": "hc:t99", "runtime": "hc"}),
            encoding="utf-8",
        )
        (self.home / "config.json").write_text(
            json.dumps({"pm": {"max_turn_tools": 1, "turn_tool_guard": "deny", "slow_cmd_guard": "deny"}}),
            encoding="utf-8",
        )

        for label, payload in (
            (
                "claude",
                {
                    "tool_name": "Bash",
                    "tool_input": {"command": commands[0]},
                    "cwd": str(repo),
                    "turn_id": "turn-1",
                },
            ),
            (
                "claude-wait-l2",
                {
                    "tool_name": "Bash",
                    "tool_input": {"command": commands[-3]},
                    "cwd": str(repo),
                    "turn_id": "turn-2",
                },
            ),
            (
                "agy",
                {
                    "toolCall": {"name": "run_command", "args": {"CommandLine": commands[1]}},
                    "cwd": str(repo),
                    "conversationId": "conv-1",
                    "stepIdx": 5,
                },
            ),
            (
                "agy-snapshot-l2",
                {
                    "toolCall": {"name": "run_command", "args": {"CommandLine": commands[7]}},
                    "cwd": str(repo),
                    "conversationId": "conv-1",
                    "stepIdx": 6,
                },
            ),
        ):
            with self.subTest(engine=label):
                out_buf = io.StringIO()
                err_buf = io.StringIO()
                ctx = context.Context.from_env(
                    str(self.home),
                    env={"PM_HOME": str(self.home), "HOME": str(self.home), "HC_TERMINAL_ID": "t99"},
                )
                ctx.out = context.StdOutput(out_buf, err_buf)
                ctx.hc = mock.Mock()
                ctx.hc.get.return_value = TerminalInfo(address="t99", labels={"pm": "pm-demo"})
                with mock.patch.object(hooks, "read_hook_stdin", return_value=payload):
                    hooks.cmd_hook_pre_tool(None, ctx=ctx)
                self.assertEqual(out_buf.getvalue().strip(), "", f"{label} hook unexpectedly emitted: {out_buf.getvalue()}")
                self.assertEqual(err_buf.getvalue().strip(), "")

    def test_cwd_project_inference_never_guesses_by_basename(self) -> None:
        srv = self._start_server()

        # Register /a/demo as project `demo`
        reg_demo = self.home / "a" / "demo"
        nested_demo = reg_demo / "src" / "pages"
        nested_demo.mkdir(parents=True)
        unrelated_same_basename = self.home / "b" / "demo"
        unrelated_same_basename.mkdir(parents=True)
        (self.home / "pms").mkdir(parents=True, exist_ok=True)
        (self.home / "pms" / "demo.json").write_text(
            json.dumps({"slug": "demo", "project": "demo", "repo": str(reg_demo), "pane": "hc:t20"}),
            encoding="utf-8",
        )

        # 1. Unrelated /b/demo with identical basename MUST NOT match registered /a/demo -> fails asking for --project
        rc, out, err = _run_cli(
            self.home,
            ["workbench", "open", "http://localhost:5173", "--json"],
            cwd=unrelated_same_basename,
        )
        self.assertEqual(rc, 1)
        payload = json.loads(out)
        self.assertFalse(payload["ok"])
        self.assertEqual(payload["error"]["code"], "invalid_request")
        self.assertIn("--project", payload["error"]["message"])
        self.assertEqual(srv.requests, [])

        # Human mode in /b/demo also fails clearly asking for --project
        rc, out, err = _run_cli(
            self.home,
            ["workbench", "open", "http://localhost:5173"],
            cwd=unrelated_same_basename,
        )
        self.assertEqual(rc, 1)
        self.assertIn("--project", err)
        self.assertEqual(srv.requests, [])

        # 2. Exact registered path /a/demo resolves `demo`
        rc, out, err = _run_cli(self.home, ["workbench", "open", "http://localhost:5173", "--json"], cwd=reg_demo)
        self.assertEqual(rc, 0, err)
        self.assertEqual(srv.requests[-1]["args"].get("projectSlug"), "demo")
        sid = json.loads(out)["result"]["sessionId"]

        # 3. Subdirectory /a/demo/src/pages resolves parent registered `demo`
        rc, out, err = _run_cli(self.home, ["workbench", "open", "http://localhost:5173/sub", "--json"], cwd=nested_demo)
        self.assertEqual(rc, 0, err)
        self.assertEqual(srv.requests[-1]["args"].get("projectSlug"), "demo")

        # 4. Reusing explicit --session from /b/demo works without --project (host uses session's owning project)
        rc, out, err = _run_cli(
            self.home,
            ["workbench", "open", "http://localhost:5173/v2", "--session", sid, "--json"],
            cwd=unrelated_same_basename,
        )
        self.assertEqual(rc, 0, err)
        self.assertEqual(srv.requests[-1]["session"], sid)
        self.assertNotIn("projectSlug", srv.requests[-1]["args"])

    def test_open_session_from_registered_project_b_omits_cwd_project_slug(self) -> None:
        srv = self._start_server()
        proj_a = self.home / "proj-a"
        proj_b = self.home / "proj-b"
        proj_a.mkdir()
        proj_b.mkdir()
        (self.home / "pms").mkdir(parents=True, exist_ok=True)
        (self.home / "pms" / "proj-a.json").write_text(
            json.dumps({"slug": "proj-a", "project": "proj-a", "repo": str(proj_a), "pane": "hc:t30"}),
            encoding="utf-8",
        )
        (self.home / "pms" / "proj-b.json").write_text(
            json.dumps({"slug": "proj-b", "project": "proj-b", "repo": str(proj_b), "pane": "hc:t31"}),
            encoding="utf-8",
        )

        # Create session in project A
        rc, out, err = _run_cli(self.home, ["workbench", "open", "http://localhost:5173/a", "--json"], cwd=proj_a)
        self.assertEqual(rc, 0, err)
        sid_a = json.loads(out)["result"]["sessionId"]
        self.assertEqual(srv.requests[-1]["args"].get("projectSlug"), "proj-a")

        # From registered directory B, reusing session A without --project MUST NOT attach cwd's proj-b
        rc, out, err = _run_cli(
            self.home,
            ["workbench", "open", "http://localhost:5173/a2", "--session", sid_a, "--json"],
            cwd=proj_b,
        )
        self.assertEqual(rc, 0, err)
        self.assertEqual(srv.requests[-1]["session"], sid_a)
        self.assertNotIn("projectSlug", srv.requests[-1]["args"])

        # Explicit --project alongside --session is still forwarded as requested
        rc, out, err = _run_cli(
            self.home,
            ["workbench", "open", "http://localhost:5173/a3", "--session", sid_a, "--project", "proj-a", "--json"],
            cwd=proj_b,
        )
        self.assertEqual(rc, 0, err)
        self.assertEqual(srv.requests[-1]["args"].get("projectSlug"), "proj-a")

    def test_empty_args_eof_queued_viewer_and_unsupported_platform(self) -> None:
        # 1. Empty target / empty session -> invalid_request JSON without touching socket
        rc, out, err = _run_cli(self.home, ["workbench", "open", "   ", "--project", "demo", "--json"])
        self.assertEqual(rc, 1)
        self.assertEqual(json.loads(out)["error"]["code"], "invalid_request")

        rc, out, err = _run_cli(self.home, ["workbench", "navigate", "   ", "http://localhost:5173", "--json"])
        self.assertEqual(rc, 1)
        self.assertEqual(json.loads(out)["error"]["code"], "invalid_request")

        # 2. Immediate EOF before response -> protocol_error
        srv_eof = self._start_server(handler=lambda _req, _conn: b"")
        rc, out, err = _run_cli(self.home, ["workbench", "ls", "--json"])
        self.assertEqual(rc, 1)
        self.assertEqual(json.loads(out)["error"]["code"], "protocol_error")
        srv_eof.close()

        # 3. Daemon-only viewer=none, queued=true human output
        def queued_handler(req, _conn):
            return {
                "wpp": 1,
                "id": req["id"],
                "ok": True,
                "result": {
                    "sessionId": "wb_queued01",
                    "tabId": "wb_queued01",
                    "reused": False,
                    "viewer": "none",
                    "queued": True,
                    "session": {
                        "id": "wb_queued01",
                        "projectSlug": "demo",
                        "url": "http://localhost:5173/",
                        "epoch": 1,
                    },
                },
            }

        self._start_server(handler=queued_handler)
        rc, out, err = _run_cli(self.home, ["workbench", "open", "http://localhost:5173/", "--project", "demo"])
        self.assertEqual(rc, 0, err)
        self.assertIn("viewer=none", out)
        self.assertIn("queued=true", out)

        # 4. Non-Unix platform (AF_UNIX unavailable) -> host_unsupported
        with mock.patch.object(socket, "AF_UNIX", None):
            rc, out, err = _run_cli(self.home, ["workbench", "ls", "--json"])
        self.assertEqual(rc, 1)
        self.assertEqual(json.loads(out)["error"]["code"], "host_unsupported")

    def test_subprocess_cli_isolated_never_touches_real_dudu(self) -> None:
        srv = self._start_server()
        env = {
            "PATH": os.environ.get("PATH", ""),
            "HOME": str(self.home),
            "PM_HOME": str(self.home),
            "PM_NO_DISCORD": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        proc = subprocess.run(
            [sys.executable, str(SCRIPTS / "pm.py"), "workbench", "open", "http://localhost:4173", "--project", "demo", "--json"],
            cwd=str(self.home),
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        parsed = json.loads(proc.stdout)
        self.assertTrue(parsed["ok"])
        self.assertEqual(len(srv.requests), 1)

    def test_layer2_all_ten_subcommands_wire_and_human(self) -> None:
        srv = self._start_server()
        rc, out, err = _run_cli(
            self.home,
            ["workbench", "open", "http://localhost:5173/app", "--project", "demo", "--json"],
        )
        self.assertEqual(rc, 0, err)
        sid = json.loads(out)["result"]["sessionId"]

        # 1. snapshot (--json + human tree)
        rc, out, err = _run_cli(self.home, ["workbench", "snapshot", sid, "--json"])
        self.assertEqual(rc, 0, err)
        snap = json.loads(out)
        self.assertTrue(snap["ok"])
        self.assertEqual(snap["result"]["epoch"], 1)
        self.assertEqual(srv.requests[-1]["op"], "snapshot")
        self.assertEqual(srv.requests[-1]["session"], sid)
        self.assertEqual(srv.requests[-1]["args"], {})
        self.assertEqual(srv.requests[-1]["deadlineMs"], 10000)

        rc, out, err = _run_cli(self.home, ["workbench", "snapshot", sid])
        self.assertEqual(rc, 0, err)
        self.assertIn('- button "Submit" [ref=@e1]', out)

        # 2. click
        rc, out, err = _run_cli(self.home, ["workbench", "click", sid, "@e1", "--epoch", "1", "--json"])
        self.assertEqual(rc, 0, err)
        self.assertTrue(json.loads(out)["result"]["clicked"])
        self.assertEqual(srv.requests[-1]["op"], "click")
        self.assertEqual(srv.requests[-1]["args"], {"ref": "@e1", "epoch": 1})

        rc, out, err = _run_cli(self.home, ["workbench", "click", sid, "@e1"])
        self.assertEqual(rc, 0, err)
        self.assertIn(f"clicked {sid} @e1", out)
        self.assertEqual(srv.requests[-1]["args"], {"ref": "@e1"})

        # 3. type (preserves trailing whitespace in text, passes --clear / --submit / --epoch)
        rc, out, err = _run_cli(
            self.home,
            ["workbench", "type", sid, "@e2", "hello world ", "--clear", "--submit", "--epoch", "1", "--json"],
        )
        self.assertEqual(rc, 0, err)
        typed = json.loads(out)
        self.assertTrue(typed["result"]["submitted"])
        self.assertEqual(typed["result"]["length"], 12)
        self.assertEqual(
            srv.requests[-1]["args"],
            {"ref": "@e2", "text": "hello world ", "clear": True, "submit": True, "epoch": 1},
        )

        rc, out, err = _run_cli(self.home, ["workbench", "type", sid, "@e2", ""])
        self.assertEqual(rc, 0, err)
        self.assertIn("length=0", out)

        # 4. press (with and without --ref)
        rc, out, err = _run_cli(
            self.home,
            ["workbench", "press", sid, "Meta+k", "--ref", "@e2", "--epoch", "1", "--json"],
        )
        self.assertEqual(rc, 0, err)
        self.assertEqual(srv.requests[-1]["op"], "press")
        self.assertEqual(srv.requests[-1]["args"], {"key": "Meta+k", "ref": "@e2", "epoch": 1})

        rc, out, err = _run_cli(self.home, ["workbench", "press", sid, "Escape"])
        self.assertEqual(rc, 0, err)
        self.assertIn(f"pressed {sid} Escape", out)
        self.assertEqual(srv.requests[-1]["args"], {"key": "Escape"})

        # 5. select (non-empty and empty string option value)
        rc, out, err = _run_cli(self.home, ["workbench", "select", sid, "@e3", "opt-b", "--epoch", "1", "--json"])
        self.assertEqual(rc, 0, err)
        self.assertEqual(json.loads(out)["result"]["selected"], ["opt-b"])
        self.assertEqual(srv.requests[-1]["op"], "select")
        self.assertEqual(srv.requests[-1]["args"], {"ref": "@e3", "value": "opt-b", "epoch": 1})

        rc, out, err = _run_cli(self.home, ["workbench", "select", sid, "@e3", ""])
        self.assertEqual(rc, 0, err)
        self.assertIn(f"selected {sid} @e3", out)
        self.assertEqual(srv.requests[-1]["args"], {"ref": "@e3", "value": ""})

        # 6. hover
        rc, out, err = _run_cli(self.home, ["workbench", "hover", sid, "@e4", "--epoch", "1", "--json"])
        self.assertEqual(rc, 0, err)
        self.assertTrue(json.loads(out)["result"]["hovered"])
        self.assertEqual(srv.requests[-1]["op"], "hover")
        self.assertEqual(srv.requests[-1]["args"], {"ref": "@e4", "epoch": 1})

        rc, out, err = _run_cli(self.home, ["workbench", "hover", sid, "@e4"])
        self.assertEqual(rc, 0, err)
        self.assertIn(f"hovered {sid} @e4", out)

        # 7. scroll (default, directions -> dx/dy, amount only, and --ref)
        rc, out, err = _run_cli(self.home, ["workbench", "scroll", sid])
        self.assertEqual(rc, 0, err)
        self.assertEqual(srv.requests[-1]["op"], "scroll")
        self.assertEqual(srv.requests[-1]["args"], {})
        self.assertIn("x=0", out)
        self.assertIn("y=480", out)

        scroll_cases = [
            (["--direction", "up", "--amount", "300", "--epoch", "1"], {"dy": -300, "epoch": 1}),
            (["--direction", "down"], {"dy": 480}),
            (["--direction", "left", "--amount", "120"], {"dx": -120}),
            (["--direction", "right", "--amount", "200"], {"dx": 200}),
            (["--amount", "250"], {"dy": 250}),
            (["--ref", "@e4", "--epoch", "1"], {"ref": "@e4", "epoch": 1}),
        ]
        for extra_flags, expected_args in scroll_cases:
            with self.subTest(scroll=extra_flags):
                rc, out, err = _run_cli(self.home, ["workbench", "scroll", sid, *extra_flags, "--json"])
                self.assertEqual(rc, 0, err)
                self.assertEqual(srv.requests[-1]["args"], expected_args)

        # 8. wait (--ref, --text, --ms, default idle)
        rc, out, err = _run_cli(
            self.home,
            ["workbench", "wait", sid, "--ref", "@e1", "--timeout", "2500", "--json"],
        )
        self.assertEqual(rc, 0, err)
        self.assertEqual(srv.requests[-1]["op"], "wait")
        self.assertEqual(srv.requests[-1]["args"], {"ref": "@e1", "timeoutMs": 2500})

        rc, out, err = _run_cli(
            self.home,
            ["workbench", "wait", sid, "--text", "Loaded", "--timeout", "15000", "--json"],
        )
        self.assertEqual(rc, 0, err)
        self.assertEqual(srv.requests[-1]["args"], {"text": "Loaded", "timeoutMs": 15000})
        self.assertEqual(srv.requests[-1]["deadlineMs"], 15000)

        t0 = time.monotonic()
        rc, out, err = _run_cli(self.home, ["workbench", "wait", sid, "--ms", "30", "--json"])
        elapsed_ms = int((time.monotonic() - t0) * 1000)
        self.assertEqual(rc, 0, err)
        self.assertGreaterEqual(elapsed_ms, 25)
        self.assertGreaterEqual(json.loads(out)["result"]["waitedMs"], 30)
        self.assertEqual(srv.requests[-1]["op"], "wait")
        self.assertEqual(srv.requests[-1]["args"], {})

        rc, out, err = _run_cli(self.home, ["workbench", "wait", sid])
        self.assertEqual(rc, 0, err)
        self.assertIn(f"waited {sid}", out)
        self.assertIn("waitedMs=0", out)
        self.assertEqual(srv.requests[-1]["args"], {"idle": True})

        # 9. screenshot (default, relative --out, human)
        work_dir = self.home / "proj"
        work_dir.mkdir()
        rc, out, err = _run_cli(
            self.home,
            ["workbench", "screenshot", sid, "--out", "./shots/page.png", "--json"],
            cwd=work_dir,
        )
        self.assertEqual(rc, 0, err)
        shot = json.loads(out)
        expected_out = str(work_dir.resolve() / "shots" / "page.png")
        self.assertEqual(srv.requests[-1]["op"], "screenshot")
        self.assertEqual(srv.requests[-1]["args"], {"out": expected_out})
        self.assertEqual(shot["result"]["path"], expected_out)

        rc, out, err = _run_cli(self.home, ["workbench", "screenshot", sid])
        self.assertEqual(rc, 0, err)
        self.assertIn(f"screenshot {sid}", out)
        self.assertIn("size=1280x800", out)
        self.assertEqual(srv.requests[-1]["args"], {})

        # 10. console (--level array encoding, comma + repeated dedup, --limit, human)
        rc, out, err = _run_cli(
            self.home,
            ["workbench", "console", sid, "--level", "error", "--limit", "5", "--json"],
        )
        self.assertEqual(rc, 0, err)
        cons = json.loads(out)
        self.assertEqual(srv.requests[-1]["op"], "console")
        self.assertEqual(srv.requests[-1]["args"], {"level": ["error"], "limit": 5})
        self.assertEqual(len(cons["result"]["entries"]), 1)
        self.assertEqual(cons["result"]["entries"][0]["level"], "error")

        rc, out, err = _run_cli(
            self.home,
            ["workbench", "console", sid, "--level", "warn,error", "--level", "error"],
        )
        self.assertEqual(rc, 0, err)
        self.assertEqual(srv.requests[-1]["args"], {"level": ["warn", "error"]})
        self.assertIn("#2\twarn\tslow query", out)
        self.assertIn("#3\terror\tboom [REDACTED]", out)

        srv._console_entries[sid] = []
        rc, out, err = _run_cli(self.home, ["workbench", "console", sid])
        self.assertEqual(rc, 0, err)
        self.assertIn(f"no console entries for {sid}", out)

    def test_layer2_errors_stale_ref_l2_unsupported_policy_denied_and_confirm(self) -> None:
        srv = self._start_server()
        rc, out, err = _run_cli(
            self.home,
            ["workbench", "open", "http://localhost:5173/a", "--project", "demo", "--json"],
        )
        self.assertEqual(rc, 0, err)
        sid = json.loads(out)["result"]["sessionId"]
        rc, _, err = _run_cli(self.home, ["workbench", "snapshot", sid, "--json"])
        self.assertEqual(rc, 0, err)

        # Navigate bumps epoch 1 -> 2, making @e1 from epoch 1 stale
        rc, _, err = _run_cli(self.home, ["workbench", "navigate", sid, "http://localhost:5173/b", "--json"])
        self.assertEqual(rc, 0, err)

        # 1a. stale_ref via old ref (JSON + human)
        rc, out, err = _run_cli(self.home, ["workbench", "click", sid, "@e1", "--json"])
        self.assertEqual(rc, 1)
        payload = json.loads(out)
        self.assertEqual(payload["error"]["code"], "stale_ref")
        self.assertEqual(payload["error"]["details"]["refEpoch"], 1)
        self.assertEqual(payload["error"]["details"]["currentEpoch"], 2)
        self.assertIn("pm.py workbench snapshot", payload["error"]["hint"])

        rc, out, err = _run_cli(self.home, ["workbench", "click", sid, "@e1", "--epoch", "1"])
        self.assertEqual(rc, 1)
        self.assertEqual(out, "")
        self.assertIn("stale_ref", err)
        self.assertIn("requestedEpoch: 1", err)
        self.assertIn("currentEpoch: 2", err)
        self.assertIn("pm.py workbench snapshot", err)

        # 2. policy_denied on screenshot --out outside project root
        rc, out, err = _run_cli(self.home, ["workbench", "screenshot", sid, "--out", "/etc/passwd", "--json"])
        self.assertEqual(rc, 1)
        payload = json.loads(out)
        self.assertEqual(payload["error"]["code"], "policy_denied")
        self.assertIn("D3 policy", payload["error"]["hint"])
        srv.close()

        # 3a. l2_unsupported as emitted by dudu-app 3dbb8ec (`host_unsupported` + `details.reason="l2_unsupported"`)
        srv_l2 = self._start_server(
            handler=lambda req, _conn: {
                "wpp": 1,
                "id": req["id"],
                "ok": False,
                "error": {
                    "code": "host_unsupported",
                    "message": "attached GUI subscriber does not support Layer 2 capability ('l2'); upgrade dudu-app GUI",
                    "details": {
                        "reason": "l2_unsupported",
                        "requiredCapability": "l2",
                        "sessionId": req.get("session"),
                    },
                },
            }
        )
        rc, out, err = _run_cli(self.home, ["workbench", "snapshot", sid, "--json"])
        self.assertEqual(rc, 1)
        payload = json.loads(out)
        self.assertEqual(payload["error"]["code"], "host_unsupported")
        self.assertEqual(payload["error"]["details"]["reason"], "l2_unsupported")
        self.assertIn("Layer 2", payload["error"]["hint"])

        rc, out, err = _run_cli(self.home, ["workbench", "snapshot", sid])
        self.assertEqual(rc, 1)
        self.assertIn("reason: l2_unsupported", err)
        self.assertIn("requiredCapability: l2", err)
        self.assertIn("Layer 2", err)

        # wait --ms must fail fast on l2_unsupported without sleeping
        t0 = time.monotonic()
        rc, out, err = _run_cli(self.home, ["workbench", "wait", sid, "--ms", "2000", "--json"])
        self.assertEqual(rc, 1)
        self.assertLess(time.monotonic() - t0, 1.0)
        srv_l2.close()

        # 3b. Direct `code: "l2_unsupported"`
        srv_l2_direct = self._start_server(
            handler=lambda req, _conn: {
                "wpp": 1,
                "id": req["id"],
                "ok": False,
                "error": {"code": "l2_unsupported", "message": "GUI does not support Layer 2"},
            }
        )
        rc, out, err = _run_cli(self.home, ["workbench", "hover", sid, "@e1", "--json"])
        self.assertEqual(rc, 1)
        payload = json.loads(out)
        self.assertEqual(payload["error"]["code"], "l2_unsupported")
        self.assertIn("Layer 2", payload["error"]["hint"])
        srv_l2_direct.close()

        # 4. Dangerous click & sensitive type `needs_confirmation` -> exit code 2 with action-specific hints
        confirm_cases = [
            (
                ["workbench", "click", sid, "@e9", "--json"],
                {"action": "click", "ref": "@e9", "label": "Delete Account"},
                "dangerous action",
            ),
            (
                ["workbench", "type", sid, "@e8", "secret", "--json"],
                {"action": "type", "ref": "@e8", "sensitive": True},
                "sensitive field",
            ),
        ]
        for argv, details, expected_hint in confirm_cases:
            with self.subTest(confirm_case=details["action"]):
                srv_c = self._start_server(
                    handler=lambda req, _conn, _d=details: {
                        "wpp": 1,
                        "id": req["id"],
                        "ok": False,
                        "error": {
                            "code": "needs_confirmation",
                            "message": "requires confirmation",
                            "details": _d,
                        },
                    }
                )
                rc, out, err = _run_cli(self.home, argv)
                srv_c.close()
                self.assertEqual(rc, 2)
                payload = json.loads(out)
                self.assertEqual(payload["error"]["code"], "needs_confirmation")
                self.assertIn(expected_hint, payload["error"]["hint"].lower())

        # 5. Additional L2 host error codes (human_took_over, obscured, not_visible, not_enabled, navigated)
        for code, hint_needle in (
            ("human_took_over", "human user"),
            ("obscured", "obscured"),
            ("not_visible", "not visible"),
            ("not_enabled", "disabled"),
            ("navigated", "navigated"),
            ("untrusted_event_blocked", "istrusted=false"),
            ("storage_error", "local storage"),
        ):
            with self.subTest(error_code=code):
                srv_e = self._start_server(
                    handler=lambda req, _conn, _c=code: {
                        "wpp": 1,
                        "id": req["id"],
                        "ok": False,
                        "error": {"code": _c, "message": f"mock {_c}"},
                    }
                )
                rc, out, err = _run_cli(self.home, ["workbench", "click", sid, "@e1", "--json"])
                srv_e.close()
                self.assertEqual(rc, 1)
                payload = json.loads(out)
                self.assertEqual(payload["error"]["code"], code)
                self.assertIn(hint_needle, payload["error"]["hint"].lower())

    def test_layer2_protocol_validation_large_response_and_input_guards(self) -> None:
        # 1. Strict sessionId / wpp / id / ok validation across Layer 2 ops
        bad_l2_responses = [
            ("snapshot_wrong_sid", ["workbench", "snapshot", "wb_target1", "--json"],
             lambda req: {"wpp": 1, "id": req["id"], "ok": True, "result": {"sessionId": "wb_other", "tree": ""}}),
            ("click_missing_sid", ["workbench", "click", "wb_target1", "@e1", "--json"],
             lambda req: {"wpp": 1, "id": req["id"], "ok": True, "result": {"clicked": True}}),
            ("console_wrong_wpp", ["workbench", "console", "wb_target1", "--json"],
             lambda req: {"wpp": 2, "id": req["id"], "ok": True, "result": {"sessionId": "wb_target1", "entries": []}}),
            ("screenshot_wrong_id", ["workbench", "screenshot", "wb_target1", "--json"],
             lambda _req: {"wpp": 1, "id": "wb-wrong", "ok": True, "result": {"sessionId": "wb_target1", "path": "/a.png"}}),
            ("wait_non_bool_ok", ["workbench", "wait", "wb_target1", "--text", "ok", "--json"],
             lambda req: {"wpp": 1, "id": req["id"], "ok": 1, "result": {"sessionId": "wb_target1", "matched": True}}),
        ]
        for label, argv, build_resp in bad_l2_responses:
            with self.subTest(case=label):
                srv = self._start_server(handler=lambda req, _conn, _b=build_resp: _b(req))
                rc, out, err = _run_cli(self.home, argv)
                srv.close()
                self.assertEqual(rc, 1, label)
                payload = json.loads(out)
                self.assertFalse(payload["ok"])
                self.assertEqual(payload["error"]["code"], "protocol_error", label)

        # 2. Large snapshot (> 256 KiB, e.g. CJK tree) succeeds under bounded response cap
        big_tree = "- page: url=http://localhost:5173\n" + ("- button \"按钮文本\" [ref=@e1]\n" * 10000)
        self.assertGreater(len(big_tree.encode("utf-8")), 256 * 1024)
        srv_big = self._start_server(
            handler=lambda req, _conn: {
                "wpp": 1,
                "id": req["id"],
                "ok": True,
                "result": {"sessionId": req["session"], "epoch": 1, "tree": big_tree, "elements": []},
            }
        )
        rc, out, err = _run_cli(self.home, ["workbench", "snapshot", "wb_big001", "--json"])
        srv_big.close()
        self.assertEqual(rc, 0, err)
        self.assertEqual(json.loads(out)["result"]["tree"], big_tree)

        # 3. Client-side input guards fail cleanly with invalid_request without touching socket
        invalid_cli_cases = [
            ["workbench", "snapshot", "   ", "--json"],
            ["workbench", "click", "wb_1", "   ", "--json"],
            ["workbench", "click", "wb_1", "@e1", "--epoch", "-1", "--json"],
            ["workbench", "press", "wb_1", "   ", "--json"],
            ["workbench", "scroll", "wb_1", "--ref", "@e1", "--direction", "down", "--json"],
            ["workbench", "scroll", "wb_1", "--amount", "0", "--json"],
            ["workbench", "wait", "wb_1", "--ms", "-5", "--json"],
            ["workbench", "wait", "wb_1", "--ms", "60001", "--json"],
            ["workbench", "wait", "wb_1", "--timeout", "0", "--json"],
            ["workbench", "wait", "wb_1", "--timeout", "70000", "--json"],
            ["workbench", "wait", "wb_1", "--text", "", "--json"],
            ["workbench", "screenshot", "wb_1", "--out", "   ", "--json"],
            ["workbench", "console", "wb_1", "--level", "bogus", "--json"],
            ["workbench", "console", "wb_1", "--level", " , ", "--json"],
            ["workbench", "console", "wb_1", "--limit", "0", "--json"],
        ]
        for argv in invalid_cli_cases:
            with self.subTest(invalid_argv=argv):
                rc, out, err = _run_cli(self.home, argv)
                self.assertEqual(rc, 1, f"{argv}: {out} {err}")
                payload = json.loads(out)
                self.assertFalse(payload["ok"])
                self.assertEqual(payload["error"]["code"], "invalid_request")

        # Mutually exclusive wait flags fail at argparse level (exit 2)
        parser = cli.build_parser()
        parse_err = io.StringIO()
        with contextlib.redirect_stderr(parse_err), self.assertRaises(SystemExit) as parse_exc:
            parser.parse_args(["workbench", "wait", "wb_1", "--ref", "@e1", "--text", "ok"])
        self.assertEqual(parse_exc.exception.code, 2)

        # --full-page is not implemented by dudu-app 3dbb8ec and must not be exposed as a dead flag
        parse_err = io.StringIO()
        with contextlib.redirect_stderr(parse_err), self.assertRaises(SystemExit) as parse_exc:
            parser.parse_args(["workbench", "screenshot", "wb_1", "--full-page"])
        self.assertEqual(parse_exc.exception.code, 2)
        self.assertIn("--full-page", parse_err.getvalue())

    def test_screenshot_out_rejects_parent_traversal_without_lexical_collapse(self) -> None:
        srv = self._start_server()
        proj = self.home / "proj-trv"
        album = proj / "album" / "2026"
        album.mkdir(parents=True)
        shortcut = proj / "shortcut"
        shortcut.symlink_to(album)

        bad_out_paths = [
            "shortcut/../shot.png",
            "../escape.png",
            "sub/../../escape.png",
            "/tmp/a/../b.png",
            "~/../shot.png",
            "a\\..\\b.png",
            "bad\x00name.png",
            "\tshot.png",
            "shot.png\n",
            "shot.png\r",
            " shot.png",
            "shot.png ",
            "\x1bshot.png",
            "shot\x9b.png",
        ]
        for raw_out in bad_out_paths:
            with self.subTest(out=raw_out):
                rc, out, err = _run_cli(
                    self.home,
                    ["workbench", "screenshot", "wb_trv1", "--out", raw_out, "--json"],
                    cwd=proj,
                )
                self.assertEqual(rc, 1, f"{raw_out}: {out} {err}")
                payload = json.loads(out)
                self.assertFalse(payload["ok"])
                self.assertEqual(payload["error"]["code"], "invalid_request")
        self.assertEqual(srv.requests, [])

    def test_wait_ms_strictly_honors_total_timeout_budget(self) -> None:
        srv = self._start_server()
        rc, out, err = _run_cli(
            self.home,
            ["workbench", "open", "http://localhost:5173/w", "--project", "demo", "--json"],
        )
        self.assertEqual(rc, 0, err)
        sid = json.loads(out)["result"]["sessionId"]

        # 1. wait --ms 350 --timeout 100 MUST fail with non-zero timeout within budget (never sleep 350ms)
        t0 = time.monotonic()
        rc, out, err = _run_cli(
            self.home,
            ["workbench", "wait", sid, "--ms", "350", "--timeout", "100", "--json"],
        )
        elapsed = time.monotonic() - t0
        self.assertEqual(rc, 1)
        self.assertLess(elapsed, 0.25, f"wait --ms 350 --timeout 100 slept too long: {elapsed:.3f}s")
        payload = json.loads(out)
        self.assertFalse(payload["ok"])
        self.assertEqual(payload["error"]["code"], "timeout")
        self.assertEqual(payload["error"]["details"]["requestedMs"], 350)
        self.assertEqual(payload["error"]["details"]["timeoutMs"], 100)

        # 2. wait --ms 30 --timeout 500 fits comfortably inside total budget and succeeds
        rc, out, err = _run_cli(
            self.home,
            ["workbench", "wait", sid, "--ms", "30", "--timeout", "500", "--json"],
        )
        self.assertEqual(rc, 0, err)
        self.assertGreaterEqual(json.loads(out)["result"]["waitedMs"], 30)
        srv.close()

        # 3. Slow host preflight (70ms) + local wait (60ms) exceeds total --timeout 100 -> timeout within budget
        def slow_preflight(req, _conn):
            time.sleep(0.07)
            return {
                "wpp": 1,
                "id": req["id"],
                "ok": True,
                "result": {"sessionId": req["session"], "matched": True, "waitedMs": 0, "epoch": 1},
            }

        srv_slow = self._start_server(handler=slow_preflight)
        t0 = time.monotonic()
        rc, out, err = _run_cli(
            self.home,
            ["workbench", "wait", sid, "--ms", "60", "--timeout", "100", "--json"],
        )
        elapsed = time.monotonic() - t0
        srv_slow.close()
        self.assertEqual(rc, 1)
        self.assertLess(elapsed, 0.25)
        self.assertEqual(json.loads(out)["error"]["code"], "timeout")

    def test_wait_timeout_budget_covers_slow_hc_get_and_forwards_remaining_budget(self) -> None:
        srv = self._start_server()
        rc, out, err = _run_cli(
            self.home,
            ["workbench", "open", "http://localhost:5173/w2", "--project", "demo", "--json"],
        )
        self.assertEqual(rc, 0, err)
        sid = json.loads(out)["result"]["sessionId"]
        before_reqs = len(srv.requests)

        # 1. Slow `hc get` exceeding `--timeout` MUST fail with `timeout` (never proceed to socket/sleep/exit 0)
        seen_timeouts: list[float] = []

        def slow_hc_runner(*args, **kwargs):
            if "timeout" in kwargs:
                seen_timeouts.append(float(kwargs["timeout"]))
            time.sleep(0.11)
            return None

        ctx_slow = context.Context.from_env(
            str(self.home),
            env={"PM_HOME": str(self.home), "HOME": str(self.home), "HC_TERMINAL_ID": "t42"},
        )
        ctx_slow.hc = HcHost(runner=slow_hc_runner)
        with self.assertRaises(WorkbenchError) as raised:
            WorkbenchClient(ctx_slow).wait(sid, ms=10, timeout_ms=80)
        self.assertEqual(raised.exception.error_code, "timeout")
        self.assertEqual(len(seen_timeouts), 1)
        self.assertLessEqual(seen_timeouts[0], 0.085)
        self.assertEqual(len(srv.requests), before_reqs)

        # Same for `--text` wait when `hc get` exhausts the `--timeout` budget
        ctx_slow_text = context.Context.from_env(
            str(self.home),
            env={"PM_HOME": str(self.home), "HOME": str(self.home), "HC_TERMINAL_ID": "t42"},
        )
        ctx_slow_text.hc = HcHost(runner=slow_hc_runner)
        with self.assertRaises(WorkbenchError) as raised_text:
            WorkbenchClient(ctx_slow_text).wait(sid, text="Ready", timeout_ms=80)
        self.assertEqual(raised_text.exception.error_code, "timeout")
        self.assertEqual(len(srv.requests), before_reqs)

        # 2. Moderately slow `hc get` (550ms) leaves only ~350ms of 900ms budget -> preflight gets remaining budget,
        #    and `--ms 600` fails with `timeout` without sleeping 600ms. (Hundreds of milliseconds, not tens: on a
        #    loaded machine a 55 ms sleep can take 100 ms and eat a 90 ms budget before the preflight.)
        partial_timeouts: list[float] = []

        def partial_hc_runner(*args, **kwargs):
            if "timeout" in kwargs:
                partial_timeouts.append(float(kwargs["timeout"]))
            time.sleep(0.55)
            return {"address": "t42", "labels": {"pm": "demo"}}

        ctx_partial = context.Context.from_env(
            str(self.home),
            env={"PM_HOME": str(self.home), "HOME": str(self.home), "HC_TERMINAL_ID": "t42"},
        )
        ctx_partial.hc = HcHost(runner=partial_hc_runner)
        t0 = time.monotonic()
        with self.assertRaises(WorkbenchError) as raised_partial:
            WorkbenchClient(ctx_partial).wait(sid, ms=600, timeout_ms=900)
        elapsed = time.monotonic() - t0
        self.assertEqual(raised_partial.exception.error_code, "timeout")
        self.assertLess(elapsed, 2.5)
        self.assertEqual(len(partial_timeouts), 1)
        self.assertLessEqual(partial_timeouts[0], 0.95)
        self.assertEqual(len(srv.requests), before_reqs + 1)
        self.assertLessEqual(srv.requests[-1]["deadlineMs"], 500)
        srv.close()

    def test_conditional_wait_bounds_deadline_and_socket_timeout(self) -> None:
        release = threading.Event()
        self.addCleanup(release.set)

        def delayed_wait_handler(req, _conn):
            release.wait(0.30)
            return {
                "wpp": 1,
                "id": req["id"],
                "ok": True,
                "result": {"sessionId": req["session"], "matched": True, "waitedMs": 300, "epoch": 1},
            }

        srv = self._start_server(handler=delayed_wait_handler)
        for label, extra_args in (
            ("text", ["--text", "Loaded", "--timeout", "60", "--json"]),
            ("ref", ["--ref", "@e1", "--timeout", "60", "--json"]),
            ("idle", ["--timeout", "60", "--json"]),
        ):
            with self.subTest(wait_kind=label):
                t0 = time.monotonic()
                rc, out, err = _run_cli(self.home, ["workbench", "wait", "wb_cond1", *extra_args])
                elapsed = time.monotonic() - t0
                self.assertEqual(rc, 1, f"{label}: expected timeout exit 1, got {rc} {out} {err}")
                self.assertLess(elapsed, 0.22, f"{label}: waited {elapsed:.3f}s instead of timing out at ~60ms")
                payload = json.loads(out)
                self.assertFalse(payload["ok"])
                self.assertEqual(payload["error"]["code"], "timeout")
                self.assertLessEqual(srv.requests[-1]["deadlineMs"], 60)
                self.assertLessEqual(srv.requests[-1]["args"]["timeoutMs"], 60)
        release.set()
        srv.close()

    def test_wait_timeout_budget_forwards_to_own_pm_record_git_rev_parse(self) -> None:
        srv = self._start_server()
        repo = self.home / "repo-git-slow"
        repo.mkdir()
        (self.home / "pms").mkdir(parents=True, exist_ok=True)
        (self.home / "pms" / "alpha.json").write_text(
            json.dumps({"slug": "alpha", "project": "alpha", "repo": str(repo), "pane": "hc:t42", "runtime": "hc"}),
            encoding="utf-8",
        )
        rc, out, err = _run_cli(
            self.home,
            ["workbench", "open", "http://localhost:5173/g", "--project", "alpha", "--json"],
        )
        self.assertEqual(rc, 0, err)
        sid = json.loads(out)["result"]["sessionId"]
        before_reqs = len(srv.requests)

        git_timeouts: list[float] = []

        def slow_git_raw_runner(path, *args, timeout=30):
            if timeout is not None:
                git_timeouts.append(float(timeout))
            time.sleep(0.11)
            return None

        for label, wait_kwargs in (
            ("text", {"text": "Ready", "timeout_ms": 70}),
            ("ms", {"ms": 10, "timeout_ms": 70}),
        ):
            with self.subTest(wait_kind=label):
                git_timeouts.clear()
                ctx = context.Context.from_env(
                    str(self.home),
                    env={"PM_HOME": str(self.home), "HOME": str(self.home), "HC_TERMINAL_ID": "t42"},
                )
                ctx.hc = HcHost(runner=lambda *a, **kw: {"address": "t42", "labels": {"pm": "alpha"}})
                ctx.git = GitRepo(raw_runner=slow_git_raw_runner)
                with self.assertRaises(WorkbenchError) as raised:
                    WorkbenchClient(ctx).wait(sid, **wait_kwargs)
                self.assertEqual(raised.exception.error_code, "timeout")
                self.assertEqual(len(git_timeouts), 1, f"{label}: git rev-parse should have been invoked once")
                self.assertLessEqual(git_timeouts[0], 0.075, f"{label}: git timeout was not bounded: {git_timeouts}")
                self.assertEqual(len(srv.requests), before_reqs, f"{label}: must abort before touching socket")
        srv.close()

    def test_exact_session_id_validation_no_strip_and_error_details_check(self) -> None:
        # 1. Leading/trailing spaces on success sessionId or session.id MUST raise protocol_error
        padded_success_cases = [
            ("leading_space_sid", {"sessionId": " wb_target1", "epoch": 1, "tree": ""}),
            ("trailing_space_sid", {"sessionId": "wb_target1 ", "epoch": 1, "tree": ""}),
            ("both_space_sid", {"sessionId": " wb_target1\n", "epoch": 1, "tree": ""}),
            ("padded_nested_session_id", {"sessionId": "wb_target1", "session": {"id": " wb_target1 "}}),
            ("mismatched_snake_sid", {"sessionId": "wb_target1", "session_id": "wb_other"}),
        ]
        for label, result_obj in padded_success_cases:
            with self.subTest(case=label):
                srv = self._start_server(
                    handler=lambda req, _conn, _r=result_obj: {"wpp": 1, "id": req["id"], "ok": True, "result": _r}
                )
                rc, out, err = _run_cli(self.home, ["workbench", "snapshot", "wb_target1", "--json"])
                srv.close()
                self.assertEqual(rc, 1, label)
                payload = json.loads(out)
                self.assertEqual(payload["error"]["code"], "protocol_error", label)

        # 2. Error response with mismatched/padded details.sessionId MUST raise protocol_error (exit 1, NEVER exit 2)
        bad_err_cases = [
            (
                "needs_confirmation_wrong_details_sid",
                {
                    "code": "needs_confirmation",
                    "message": "confirm delete",
                    "details": {"action": "click", "sessionId": "wb_other"},
                },
            ),
            (
                "stale_ref_padded_details_sid",
                {
                    "code": "stale_ref",
                    "message": "stale",
                    "details": {"sessionId": " wb_target1 "},
                },
            ),
            (
                "policy_denied_wrong_snake_details_sid",
                {
                    "code": "policy_denied",
                    "message": "denied",
                    "details": {"session_id": "wb_other"},
                },
            ),
        ]
        for label, err_obj in bad_err_cases:
            with self.subTest(case=label):
                srv = self._start_server(
                    handler=lambda req, _conn, _e=err_obj: {"wpp": 1, "id": req["id"], "ok": False, "error": _e}
                )
                rc, out, err = _run_cli(self.home, ["workbench", "click", "wb_target1", "@e1", "--json"])
                srv.close()
                self.assertEqual(rc, 1, f"{label}: must exit 1 (protocol_error), not 2")
                payload = json.loads(out)
                self.assertEqual(payload["error"]["code"], "protocol_error", label)

        # 3. Error response with exact matching details.sessionId still returns needs_confirmation (exit 2)
        srv_ok_err = self._start_server(
            handler=lambda req, _conn: {
                "wpp": 1,
                "id": req["id"],
                "ok": False,
                "error": {
                    "code": "needs_confirmation",
                    "message": "confirm delete",
                    "details": {"action": "click", "label": "Delete", "sessionId": "wb_target1"},
                },
            }
        )
        rc, out, err = _run_cli(self.home, ["workbench", "click", "wb_target1", "@e1", "--json"])
        srv_ok_err.close()
        self.assertEqual(rc, 2)
        self.assertEqual(json.loads(out)["error"]["code"], "needs_confirmation")

    def test_console_human_output_escapes_terminal_control_sequences(self) -> None:
        evil_text = "\x1b[31mRED\x1b[0m\rOVERWRITE\x1b]0;pwn\x07\x9b2J\nSECOND\tTAB\x7f\u2028END"
        srv = self._start_server(
            handler=lambda req, _conn: {
                "wpp": 1,
                "id": req["id"],
                "ok": True,
                "result": {
                    "sessionId": req["session"],
                    "entries": [
                        {"seq": 7, "level": "warn\x1b[1m", "text": evil_text, "ts": 1000, "source": "console"},
                    ],
                    "cursor": 7,
                    "total": 1,
                },
            }
        )

        # Human output MUST NOT contain raw ANSI ESC, CR, BEL, C1 CSI, DEL, or embedded newlines
        rc, out, err = _run_cli(self.home, ["workbench", "console", "wb_ansi1"])
        self.assertEqual(rc, 0, err)
        lines = out.splitlines()
        self.assertEqual(len(lines), 1, f"expected single sanitized line, got: {out!r}")
        line = lines[0]
        for forbidden in ("\x1b", "\r", "\x07", "\x9b", "\x7f", "\u2028"):
            self.assertNotIn(forbidden, line, f"raw control char {forbidden!r} leaked into human output")
        self.assertIn("\\x1b[31mRED\\x1b[0m", line)
        self.assertIn("\\rOVERWRITE", line)
        self.assertIn("\\x07", line)
        self.assertIn("\\x9b2J", line)
        self.assertIn("\\nSECOND\\tTAB\\x7f\\u2028END", line)
        self.assertIn("warn\\x1b[1m", line)

        # --json mode preserves standard JSON escaping and exact round-trip value
        rc, out, err = _run_cli(self.home, ["workbench", "console", "wb_ansi1", "--json"])
        self.assertEqual(rc, 0, err)
        self.assertNotIn("\x1b", out)
        self.assertIn("\\u001b", out)
        parsed = json.loads(out)
        self.assertEqual(parsed["result"]["entries"][0]["text"], evil_text)
        srv.close()


if __name__ == "__main__":
    unittest.main()
