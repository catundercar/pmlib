"""Run the shipped agy CLI against a loopback-only Gemini stream and a private settings home."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))
from pmlib.agents.foreground import prepare
from pmlib.errors import Refused
from pmlib.manager.foreground import VERIFIED_VERSIONS, request_model
from test_codex_foreground import pinned_cli

# `request_model` and the seat refuse any agy but the version they verified, so a live round-trip through them
# needs exactly that one; a different agy on PATH would only report `restricted_engine_version_unverified`.
PINNED_AGY = pinned_cli("agy")
NEEDS_PINNED_AGY = f"needs agy CLI {VERIFIED_VERSIONS['agy'].decode()} (the version request_model verifies)"


class LocalModel:
    def __init__(self):
        self.calls = []
        self.actions = []
        self.default_action = {"text": "answer"}
        self.stall = threading.Event()
        model = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_args):
                pass

            def do_POST(self):
                request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                model.calls.append(request)
                action = model.actions.pop(0) if model.actions else model.default_action
                if action is None:
                    model.stall.wait(3)
                    return
                event = {"candidates": [{"content": {"role": "model", "parts": [action]}, "finishReason": "STOP"}]}
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(b"data: " + json.dumps(event).encode() + b"\n\n")

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def close(self):
        self.stall.set()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()

    def tool(self, name, args):
        return {"functionCall": {"name": name, "args": args}}

    def tool_result(self):
        return self.calls[-1]["contents"][-1]["parts"][0]["functionResponse"]["response"]


@unittest.skipUnless(shutil.which("agy"), "agy CLI unavailable")
class NativeAgyTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.paths = prepare(self.root, api_key=True)
        self.work, self.profile, _ = self.paths
        self.server = LocalModel()
        self.addCleanup(self.server.close)
        self.env = {"PATH": os.environ["PATH"], "GEMINI_API_KEY": "fixture",
                    "GOOGLE_GEMINI_BASE_URL": f"http://127.0.0.1:{self.server.server.server_port}",
                    "HTTPS_PROXY": "http://127.0.0.1:1", "HTTP_PROXY": "http://127.0.0.1:1", "NO_PROXY": "127.0.0.1"}
        self.options = ["--model", "gemini-api://models/probe"]

    def ask(self, timeout=5):
        action, model = request_model(self.paths, self.options, self.env, "fixture request", timeout)
        self.assertEqual(model, self.options[1])
        return action

    @unittest.skipUnless(PINNED_AGY, NEEDS_PINNED_AGY)
    def test_real_engine_enforces_hook_and_registry_while_worker_can_execute(self):
        args = {"CommandLine": "echo fixture > marker", "toolSummary": "write a marker", "WaitMsBeforeAsync": 1000}
        command = self.server.tool("run_command", args)
        self.server.actions = [self.server.tool("manage_task", {"Action": "list"})]
        self.ask()
        self.assertIn("denied by pre-tool hook", self.server.tool_result()["error"])

        # Give the native executor a valid command tool and require the hook alone to refuse it.
        agent = self.profile / ".gemini/config/agents/pm-foreground.md"
        definition = agent.read_text()
        agent.write_text(definition.replace("tools: []", "tools: [run_command]"))
        self.server.actions = [command]
        self.ask()
        self.assertIn("denied by pre-tool hook", self.server.tool_result()["error"])
        self.assertFalse((self.work / "marker").exists())

        # Losing the hook cannot restore a command removed from the managed tool registry.
        agent.write_text(definition)
        (self.profile / ".gemini/config/hooks.json").unlink()
        self.server.actions = [command]
        self.ask()
        self.assertIn("unknown tool", self.server.tool_result()["error"])
        self.assertFalse((self.work / "marker").exists())

        self.server.actions = [command]
        subprocess.run(["agy", *self.options, "--dangerously-skip-permissions", "-p", "fixture request"],
                       env={**self.env, "HOME": str(self.profile), "USERPROFILE": str(self.profile)},
                       cwd=self.work, check=True, capture_output=True, timeout=5)
        self.assertEqual((self.work / "marker").read_text().strip(), "fixture")

    def test_installed_hook_denies_normal_pm_selfwork_and_allows_the_worker(self):
        hooks = self.profile / ".gemini/config/hooks.json"
        other = {"project-a": {"enabled": True, "PostToolUse": []}}
        hooks.write_text(json.dumps(other))
        env = {**self.env, "HOME": str(self.profile), "USERPROFILE": str(self.profile),
               "PM_HOME": str(self.root / "ledger")}
        # The documented entry point: run by path, the file's folder leads sys.path and pmlib/secrets hides stdlib secrets.
        subprocess.run([sys.executable, "-m", "pmlib.installer", "--agents", "agy"],
                       env={**env, "PYTHONPATH": str(HERE.parent / "src")}, cwd=self.work,
                       check=True, capture_output=True, timeout=15)
        self.assertEqual(json.loads(hooks.read_text())["project-a"], other["project-a"])
        ledger = Path(env["PM_HOME"])
        registry = ledger / "pms"
        registry.mkdir(exist_ok=True)
        (registry / "project-a.json").write_text(json.dumps({"slug": "project-a", "agent": "agy",
            "pane": "hc:task-1", "terminal": "task-1", "runtime": "hc", "repo": str(self.work)}))
        tasks = ledger / "tasks"
        tasks.mkdir(exist_ok=True)
        (tasks / "task-2.json").write_text(json.dumps({"id": "task-2", "project_slug": "project-a",
            "repo": str(self.work), "pane": "hc:task-2", "dispatched": True, "status": "in_progress"}))
        # Answer only the terminal lookup; the PM and its dispatched worker have distinct labels.
        hc = self.root / "hc"
        hc.write_text(f"#!{sys.executable}\n" + """import json, sys
labels = {"task-1": {"pm": "project-a"}, "task-2": {"task": "task-2"}}
args = [arg for arg in sys.argv[1:] if arg != "--json"]
if len(args) != 2 or args[0] != "get" or args[1] not in labels:
    sys.exit(1)
print(json.dumps({"address": args[1], "state": "live", "labels": labels[args[1]]}))
""")
        hc.chmod(0o755)
        (ledger / "config.json").write_text(json.dumps({"hc": str(hc)}))
        args = {"CommandLine": "echo fixture > marker", "toolSummary": "build output", "WaitMsBeforeAsync": 1000}
        for terminal in ("task-1", "task-2"):
            self.server.actions = [self.server.tool("run_command", args)]
            subprocess.run(["agy", *self.options, "--dangerously-skip-permissions", "-p", "fixture"],
                           env={**env, "HC_TERMINAL_ID": terminal}, cwd=self.work, check=True,
                           capture_output=True, timeout=12)
            marker = self.work / "marker"
            if terminal == "task-1":
                self.assertIn("denied by pre-tool hook", self.server.tool_result()["error"])
                self.assertFalse(marker.exists())
            else:
                self.assertEqual(marker.read_text().strip(), "fixture")

    @unittest.skipUnless(PINNED_AGY, NEEDS_PINNED_AGY)
    def test_native_background_write_and_wait_requests(self):
        for name, args in (
            ("write_to_file", {"TargetFile": str(self.work / "marker"), "CodeContent": "one"}),
            ("run_command", {"CommandLine": "(echo one > marker) & wait", "WaitMsBeforeAsync": 1}),
            ("command_status", {"CommandId": "task-1"}), ("mcp__sample__write", {}), ("parallel", {}),
        ):
            with self.subTest(tool=name):
                self.server.actions = [self.server.tool(name, args)]
                self.ask()
                error = self.server.tool_result()["error"].lower()
                self.assertTrue(any(reason in error for reason in ("unknown", "denied", "not found")))
                self.assertFalse((self.work / "marker").exists())

    @unittest.skipUnless(PINNED_AGY, NEEDS_PINNED_AGY)
    def test_host_ends_repeated_denials_and_silent_inference(self):
        action = self.server.tool("manage_task", {"Action": "list"})
        self.server.actions = [action, action]
        with self.assertRaisesRegex(Refused, "foreground_tool_budget_exhausted"):
            self.ask()
        # Late follow-ups and retries must also stay silent throughout the timeout check.
        self.server.default_action = None
        started = time.monotonic()
        with self.assertRaisesRegex(Refused, "foreground_deadline"):
            self.ask(timeout=0.5)
        self.assertLess(time.monotonic() - started, 2)
        self.server.default_action = {"text": "answer"}
        self.server.stall.set()
        self.assertEqual(self.ask()["text"].strip(), "answer")

    @unittest.skipUnless(PINNED_AGY, NEEDS_PINNED_AGY)
    def test_live_seat_consumes_next_question_while_operation_is_queued(self):
        from fakes import make_ctx
        from pmlib.project.turn_state import TurnTracker
        from pmlib.manager.launch import build_pm_seat_parts
        from pmlib.manager.operation_worker import SeatBackend, drain

        # A private executable search path prevents the seat from contacting a running terminal service.
        bin_dir = self.root / "bin"
        bin_dir.mkdir()
        for name in ("agy", "git", "python3"):
            (bin_dir / name).symlink_to(shutil.which(name) or sys.executable)
        ctx = make_ctx(self.root / "coordinator")
        repo = self.root / "folder-a"
        repo.mkdir()
        tracker = TurnTracker(ctx, "project-a")
        ctx.home.config.parent.mkdir(exist_ok=True, parents=True)
        ctx.home.config.write_text(json.dumps({"pm": {"restricted_agy_projects": ["project-a"]}}))
        _, inner, _ = build_pm_seat_parts(str(repo), "agy", self.options[1], slug="project-a", ctx=ctx)
        argv = [sys.executable, str(HERE.parent / "src" / "pm.py"), "seat", "--repo", str(repo), "--no-shell",
                "--kind", "agy", "--prompt", "opening handover fixture", "--", *inner]
        env = {**self.env, "PATH": str(bin_dir), "HOME": str(self.root), "USERPROFILE": str(self.root),
               "PM_HOME": str(ctx.home.root), "HC_TERMINAL_ID": "seat-a"}
        with subprocess.Popen(argv, env=env, stdin=subprocess.DEVNULL,
                              stdout=subprocess.DEVNULL, stderr=subprocess.PIPE) as proc:
            try:
                def until(check):
                    deadline = time.monotonic() + 5
                    while time.monotonic() < deadline:
                        if proc.poll() is not None:
                            self.fail(proc.stderr.read().decode())
                        if check():
                            return
                        time.sleep(0.02)
                    self.fail("seat failed to consume its input")
                # The parent can publish the canonical project registration after spawning the seat.
                until(lambda: ctx.home.project_for(repo).seat_state.exists())
                tracker.files.ensure()
                (tracker.files.root / "handover.md").write_text("previous seat note")
                ctx.store.change_registration("project-a", lambda _: {
                    "slug": "project-a", "repo": str(repo), "agent": "agy", "epoch": 1, "seat": True,
                    "name": "pm-project-a", "pane": "hc:seat-a", "terminal": "seat-a", "runtime": "hc"})
                until(lambda: (tracker.files.root / "foreground-ready.json").exists())
                def answered(mid):
                    item = tracker.pm_mailbox.get_by_key("ui:project-a:" + mid)
                    return item and item.state == "answered"
                def opened():
                    item = tracker.pm_mailbox.get_by_key("seat-opening:project-a:1")
                    return item and item.state == "answered"
                until(opened)
                self.assertIn("opening handover fixture", json.dumps(self.server.calls[0]["contents"]))
                self.assertIn("previous seat note", json.dumps(self.server.calls[0]["contents"]))
                ctx.hc.terminals["seat-a"] = {"labels": {"pm": "project-a"}, "status": {"state": "idle"}}
                backend = SeatBackend(ctx)
                target = {"machine": "local", "project": "project-a"}
                until(lambda: backend.observe(target)["ready"])
                self.assertEqual(backend.observe(target)["model"], self.options[1])
                tracker.send_user_message(msg_id="m1", text="把 PM 切到 Codex")
                until(lambda: answered("m1"))
                self.assertEqual(ctx.store.all_events("project-a")[-1]["state"], "accepted")
                tracker.send_user_message(msg_id="m2", text="another question")
                until(lambda: answered("m2"))
                self.assertEqual(ctx.store.all_events("project-a")[-1]["text"].strip(), "answer")
                tracker.send_user_message(msg_id="m3", text=json.dumps({
                    "action": "submit", "operation": "pm.set_agent", "target": target,
                    "desired": {"agent_kind": "agy", "model": self.options[1]}}))
                until(lambda: answered("m3") and backend.observe(target)["ready"])
                # Cancel the earlier queued switch before verifying the current engine.
                from pmlib.project.operations import Operations
                queue = Operations(ctx, "project-a")
                queue.accept("cancel-1", 0, {"operation": "operation.cancel", "target": target,
                             "desired": {"operation_id": queue.operation_id("m1")}}, 0)
                drain(ctx, "project-a")
                result = queue.lookup(queue.operation_id("m3"), 0.5)
                self.assertEqual(result["state"], "succeeded")
                self.assertEqual(result["evidence"]["model"], self.options[1])
            finally:
                proc.terminate()
                proc.wait(timeout=5)
