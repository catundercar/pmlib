"""Owner-side rollout, TUI handoff and host-clock measurement."""
import json
import os
import sqlite3
import subprocess
from contextlib import closing
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "src"), str(HERE)]
from fakes import with_ready_migration, FakeChangeWaiter, FakeTui, make_ctx
from test_orchestration_actions import context, expire, intent, PROJECT, LOCAL, DISPATCH
from pmlib.agents.base import unwrap_seat_argv
from pmlib.agents.foreground import is_host_command
from pmlib.commands.foreground_host import drain
from pmlib.agents.transcripts import pi_folder
from pmlib.events.deliverer import Deliverer
from pmlib.errors import Refused
from pmlib.workers.send import acknowledge_tui_prompt, tui_operation_mailbox
from pmlib.manager.foreground import ForegroundSeat, VERIFIED_VERSIONS, request_model, verified_engine
from pmlib.osutil import engine_search_path
from pmlib.manager.seat import _seat_prompt_sender
from pmlib.manager.launch import build_pm_seat_parts, sync_pm_folder_settings
from pmlib.manager.operation_worker import SeatBackend
from pmlib.manager.service import ManagerSessions
from pmlib.views.state import dash_state
from pmlib.project.operations import Operations
from pmlib.project.turn_state import TurnTracker


class ForegroundDeployment(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.ctx = context(temp.name)
        self.queue = Operations(self.ctx, PROJECT)
        self.repo = self.ctx.store.registration(PROJECT)["repo"]
        self.ctx.home.config.write_text(json.dumps({"pm": {"restricted_pm_projects": [PROJECT]},
                                                   "profiles": {"profile-a": {"kind": "pi"}}}))

    def test_rollout_and_unknown_version_never_launch_an_unrestricted_engine(self):
        for kind in ("agy", "claude", "codex", "pi", "unknown"):
            with self.subTest(kind=kind):
                seat, inner, _ = build_pm_seat_parts(self.repo, kind, "model-a", slug=PROJECT, ctx=self.ctx)
                self.assertTrue(is_host_command(inner))
                self.assertIn(kind, inner)
                self.assertIn("--prompt", seat)
                _, inactive, _ = build_pm_seat_parts(self.repo, kind, "model-a", slug="project-b", ctx=self.ctx)
                self.assertFalse(is_host_command(inactive))
        with patch("shutil.which", return_value="engine"), patch("subprocess.run") as version, patch("subprocess.Popen") as execute:
            version.return_value.returncode = 0
            version.return_value.stdout = b"old"
            for engine in ("agy", "claude", "codex", "pi", "unknown"):
                with self.assertRaisesRegex(Refused, "restricted_engine_version_unverified"):
                    request_model((self.root, self.root, self.root / "settings"), [], {}, "fixture", 1, engine=engine)
            execute.assert_not_called()

    @unittest.skipIf(os.name == "nt", "uses a POSIX executable fixture")
    def test_new_project_starts_native_child_with_non_login_path(self):
        for kind in VERIFIED_VERSIONS:
            with self.subTest(kind=kind):
                root = self.root / kind
                binary = root / ".local" / "bin" / kind
                binary.parent.mkdir(parents=True)
                binary.write_text(f"#!{sys.executable}\nimport json, pathlib, sys\n"
                                  "if sys.argv[1:] == ['--help']:\n"
                                  "    print('--prompt-interactive', file=sys.stderr)\n    sys.exit(0)\n"
                                  "(pathlib.Path.home() / 'started').write_text(json.dumps(sys.argv[1:]))\n")
                binary.chmod(0o755)
                env = {"HOME": str(root), "PATH": os.defpath}
                ctx = make_ctx(root, env=env)
                folders = []
                if kind == "claude":
                    folder = root / "folder-a"
                    folder.mkdir()
                    folders.append(folder)
                    previous = root / "old" / folder.name
                    previous.mkdir(parents=True)
                    ctx.store.change_registration("folder-a", lambda _: {
                        "slug": "folder-a", "name": "pm-folder-a", "repo": str(previous),
                        "runtime": "hc", "terminal": "old-seat", "agent": "claude"})
                    ctx.home.project("folder-a").memory.mkdir(parents=True)
                    ctx.home.config.write_text(json.dumps({"pm": {"restricted_pm_projects": ["folder-a"]}}))
                result = ManagerSessions(ctx).start(folders=folders, name="project-a", slug="project-a", kind=kind,
                                                    no_app_space=True, prompt="opening message")
                argv = ctx.hc.get_raw(result.terminal)["argv"]
                _, inner = unwrap_seat_argv(argv)
                self.assertEqual(inner[0], kind)
                self.assertIn("opening message", argv)
                self.assertEqual(ctx.store.registration(result.slug)["agent"], kind)
                if folders:
                    settings = Path(inner[inner.index("--settings") + 1])
                    self.assertNotIn("autoMemoryDirectory", json.loads(settings.read_text()))
                    # The terminal can start before the parent publishes its registration.
                    ctx.home.registration(result.slug).unlink()
                run = subprocess.run([sys.executable, str(HERE.parent / "src" / "pm.py"), *argv[argv.index("seat"):]],
                                     cwd=result.cwd, env={**env, "PM_HOME": str(ctx.home.root)},
                                     stdin=subprocess.DEVNULL, capture_output=True, timeout=10)
                self.assertEqual(run.returncode, 0, run.stderr)
                args = json.loads((root / "started").read_text())
                expected = inner[1:]
                if kind == "agy":
                    expected += ["--prompt-interactive", "opening message"]
                self.assertEqual(args, expected)

    def test_first_claude_process_gets_both_folder_rules_before_registration(self):
        folders = [self.root / "folder-a", self.root / "folder-b"]
        for folder in folders:
            folder.mkdir()
        ctx = make_ctx(self.root / "new")
        start = ctx.hc.run

        def inspect(argv, **kwargs):
            _, inner = unwrap_seat_argv(argv)
            settings = Path(inner[inner.index("--settings") + 1])
            self.assertEqual(settings, ctx.home.project("project-b").pm_settings)
            perms = json.loads(settings.read_text())["permissions"]
            for folder in folders:
                self.assertIn(str(folder.resolve()), perms["blockReadsExemptPaths"])
                self.assertTrue(any(rule.endswith("/" + folder.name + "/**)") for rule in perms["allow"]))
            self.assertIsNone(ctx.store.registration("project-b"))
            return start(argv, **kwargs)

        with patch.object(ctx.hc, "run", side_effect=inspect) as launch:
            ManagerSessions(ctx).start(folders=folders, name="project-b", kind="claude", no_app_space=True)
        launch.assert_called_once()
        updated = sync_pm_folder_settings(ctx, "project-b", {"agent": "claude", "folders": []})
        self.assertEqual(updated, ctx.home.project("project-b").pm_settings)
        self.assertNotIn("permissions", json.loads(updated.read_text()))

    def test_unknown_terminal_reports_opening_delivery_timeout(self):
        ctx = make_ctx(self.root / "new")
        ctx.hc.terminals["seat-b"] = {"state": "live", "status": {"state": "unknown"}}
        proc = Mock()
        proc.poll.return_value = None
        thread = _seat_prompt_sender(proc, "seat-b", "agy", "opening message",
                                     repo=self.repo, slug="project-b", ctx=ctx)
        thread.join(timeout=3)
        self.assertFalse(thread.is_alive())
        self.assertFalse(ctx.hc.sent)
        notice, = ctx.store.all_events("project-b")
        self.assertTrue(notice["notice"])
        self.assertIn("Opening message was not sent", notice["text"])

    def test_windows_engine_path_uses_case_insensitive_environment(self):
        with patch("pmlib.osutil.WINDOWS", True):
            for key in ("PROGRAMFILES", "ProgramFiles", "programfiles"):
                with self.subTest(key=key):
                    path = engine_search_path({"Path": r"C:\bin-a;C:\bin-b", key: r"C:\Program Files",
                                               "AppData": r"C:\data", "UserProfile": r"C:\profile"})
                    self.assertEqual(path.split(";"), [r"C:\bin-a", r"C:\bin-b", r"C:\profile\.local\bin",
                                                       r"C:\data\npm", r"C:\Program Files\nodejs"])

    @unittest.skipIf(os.name == "nt", "uses a POSIX executable fixture")
    def test_verified_versions_resolve_from_owner_install_in_private_profile(self):
        directory = self.root / ".local" / "bin"
        directory.mkdir(parents=True)
        env = {"HOME": str(self.root), "PATH": os.defpath}
        private = {"HOME": str(self.root / "profile"), "PATH": engine_search_path(env)}
        for kind, version in VERIFIED_VERSIONS.items():
            with self.subTest(kind=kind):
                binary = directory / kind
                binary.write_text("#!/bin/sh\necho '" + version.decode() + "'\n")
                binary.chmod(0o755)
                self.assertEqual(verified_engine(kind, self.root, private, 2), str(binary))
                binary.write_text("#!/bin/sh\necho unknown\n")
                with self.assertRaisesRegex(Refused, "version_unverified"):
                    verified_engine(kind, self.root, private, 2)

    def test_header_uses_only_the_current_restricted_seat_report(self):
        self.ctx.hc.terminals["seat-a"]["status"] = {"state": "unknown"}
        files = self.ctx.home.project(PROJECT)
        seat = {"terminal": "seat-a", "kind": "agy", "agent_pid": os.getpid(), "foreground_host": True}
        files.seat_state.write_text(json.dumps(seat))
        report = {"pid": os.getpid(), "epoch": 1, "agent_kind": "agy"}
        for state, failed, epoch, expected in (("ready", False, 1, "idle"), ("working", False, 1, "working"),
                                              ("ready", True, 1, "error"), ("ready", True, 2, "unknown")):
            with self.subTest(expected=expected):
                (files.root / "foreground-ready.json").write_text(json.dumps(
                    {**report, "state": state, "epoch": epoch, "inference_failed": failed}))
                self.assertEqual(dash_state(self.ctx)["pms"][0]["status"], expected)

    def test_engine_failure_publishes_readable_message(self):
        seat_ctx = make_ctx(self.root, pane="hc:seat-a", clock=self.ctx.clock)
        seat = ForegroundSeat(seat_ctx, PROJECT, 1, None)
        tracker = TurnTracker(self.ctx, PROJECT)
        for reason, phrase in (("restricted_engine_unavailable", "model request failed"),
                               ("restricted_engine_auth_failed", "Authentication failed"),
                               ("restricted_engine_missing", "CLI was not found"),
                               ("restricted_engine_version_unverified", "has not been verified")):
            with self.subTest(reason=reason):
                def fail(*args):
                    raise Refused(reason)
                seat.infer = fail
                tracker.send_user_message(msg_id=reason, text="opening message")
                self.assertTrue(seat.next())
                reply = self.ctx.store.all_events(PROJECT)[-1]["text"]
                self.assertIn(phrase, reply)
                self.assertNotIn(reason, reply)

    def test_metrics_retain_missing_phases_and_only_first_consume(self):
        self.ctx.home.project(PROJECT).seat_state.write_text(json.dumps(
            {"terminal": "seat-a", "agent_pid": os.getpid(), "foreground_host": True}))
        tracker = TurnTracker(self.ctx, PROJECT)
        seat_ctx = make_ctx(self.root, pane="hc:seat-a", clock=self.ctx.clock)
        seat = ForegroundSeat(seat_ctx, PROJECT, 1, lambda *_: {"action": "reply", "text": "answer"})
        for _ in range(2):
            tracker.send_user_message(msg_id="m1", text="switch the PM to codex")
        self.ctx.clock.advance(0.1)
        seat.next()
        tracker.send_user_message(msg_id="m2", text="private discussion")
        self.ctx.clock.advance(0.3)
        seat.next()
        tracker.send_user_message(msg_id="m3", text='{"action":"submit"}')
        before = self.queue.latency_report()
        self.ctx.clock.advance(1)
        tracker.send_user_message(msg_id="m2", text="private discussion")
        self.assertEqual(self.queue.latency_report(), before)
        rows = {(v["category"], v["load"]): v for v in before}
        self.assertEqual(rows["submit", "normal"]["receipt_and_ready"]["p95_ms"], 100)
        self.assertEqual(rows["message", "queued"]["consume"]["p95_ms"], 300)
        self.assertEqual(rows["submit", "queued"]["accepted_rate"], 0)
        with self.queue.transaction() as db:
            timings = [dict(r) for r in db.execute("SELECT * FROM foreground_latency ORDER BY message")]
        self.assertEqual(len(timings), 3)
        self.assertNotIn("private discussion", json.dumps(timings))
        self.assertIsNone(timings[2]["t3"])

    def make_tui(self):
        self.ctx.tui = FakeTui(panes=[{"pane_id": "pane-a", "workspace_id": "space-a"}],
                               sessions=[{"name": "session-a", "running": True, "socket_path": "/socket-a"}],
                               current_session="session-a", wait_results=[True] * 8)
        self.ctx.store.change_registration(PROJECT, lambda r: {
            **r, "runtime": "tui", "terminal": "", "pane": "pane-a", "workspace": "space-a",
            "agent": "pi", "session": "session-a", "endpoint": {"runtime": "tui", "terminal": "pane-a", "epoch": 1}})
        self.ctx.home.project(PROJECT).seat_state.write_text(json.dumps({
            "foreground_host": True, "agent_pid": os.getpid(), "terminal": "pane-a", "kind": "pi"}))
        (self.ctx.home.project(PROJECT).root / "foreground-ready.json").write_text(json.dumps({
            "pid": os.getpid(), "epoch": 1, "agent_kind": "pi", "state": "ready", "inference_verified": True}))

    def test_no_hc_parent_dispatches_to_formal_worker_and_binds_owner_session(self):
        self.make_tui()
        seat_ctx = make_ctx(self.root, pane="pane-a", workspace="space-a", tui=self.ctx.tui)
        seat = ForegroundSeat(seat_ctx, PROJECT, 1, lambda *_: self.fail("unexpected inference"))
        tracker = TurnTracker(self.ctx, PROJECT)
        with patch.object(self.ctx.hc, "start_terminal", side_effect=AssertionError("unexpected hc start")):
            tracker.send_user_message(msg_id="m1", text=json.dumps({"action":"submit", **intent("worker.dispatch", DISPATCH)}))
            self.assertTrue(seat.next())
            drain(self.ctx, PROJECT)
            row = self.queue.row(self.queue.operation_id("m1"))
            self.assertEqual(row["state"], "succeeded", row["evidence"])
            self.assertTrue(self.ctx.tui.prompts)
            self.assertNotEqual(self.ctx.tui.prompts[0][0], "pane-a")
            self.assertFalse(self.ctx.tui.ran)
            self.assertEqual(SeatBackend(self.ctx).observe(LOCAL)["agent_kind"], "pi")
            self.ctx.tui.current_session = "session-b"
            self.queue.accept("m2", 0, intent("worker.dispatch", DISPATCH), 0)
            drain(self.ctx, PROJECT)
            self.assertEqual(self.queue.row(self.queue.operation_id("m2"))["state"], "failed")
            self.assertEqual(len(self.ctx.tui.prompts), 1)

    def test_full_pool_reuses_only_the_original_task_for_pinned_merge(self):
        branch = "dev/task-1"
        commit = "a" * 40
        self.ctx.store.change_task("task-1", lambda _: {
            "id": "task-1", "project_slug": PROJECT, "repo": self.repo, "project": PROJECT, "owner": "pm",
            "title": "Task one", "status": "review", "base": "main", "branch": branch, "commit": commit,
            "pane": "hc:worker-a", "agent": "worker-a", "worker": {"kind": "pi"}, "worktree": self.repo})
        self.ctx.git.git_results[("rev-parse", "--verify", "--quiet", branch + "^{commit}")] = commit
        self.ctx.git.git_results[("rev-parse", "--verify", "--quiet", commit + "^{commit}")] = commit
        op = self.queue.accept("m1", 0, intent("worker.approve", {"task_id": "task-1"}), 0)["operation_id"]
        with patch("pmlib.helpers.service.project_active_counts_for", return_value=(10, [])):
            drain(self.ctx, PROJECT)
        row = self.queue.row(op)
        self.assertEqual(row["state"], "succeeded", row["evidence"])
        grant = self.ctx.store.task("task-1")["land_approved"]
        self.assertEqual((grant["executor"], grant["commit"], grant["by"]), ("worker", commit, "operation:" + op))
        replacement = self.ctx.hc.get_raw(grant["executor_pane"][3:])
        self.assertEqual((replacement["labels"]["task"], replacement["labels"]["operation"]), ("task-1", op))

    def test_tui_handoff_checks_worker_identity_and_approval_pin(self):
        self.make_tui()
        op = self.queue.accept("m1", 0, intent("worker.dispatch", DISPATCH), 0)["operation_id"]
        drain(self.ctx, PROJECT)
        task_id = json.loads(self.queue.row(op)["evidence"])["task_id"]
        task = self.ctx.store.task(task_id)
        self.ctx.git.git_results[("rev-parse", "--verify", "--quiet", task["branch"] + "^{commit}")] = "b" * 40
        approve = self.queue.accept("m2", 0, intent("worker.approve", {"task_id": task_id}), 0)["operation_id"]
        drain(self.ctx, PROJECT)
        result = self.queue.row(approve)
        self.assertEqual(result["state"], "succeeded", result["evidence"])
        approved = self.ctx.store.task(task_id)["land_approved"]
        self.assertEqual(approved["executor_session"], "session-a")
        self.assertEqual(approved["executor_pane"], task["pane"])
        self.assertEqual(approved["commit"], "b" * 40)
        self.assertEqual(len(self.ctx.tui.prompts), 2)
        self.ctx.store.change_task(task_id, lambda cur: {**cur, "pane": "pane-a"})
        self.queue.accept("m3", 0, intent("worker.send", {"task_id": task_id, "text": "sample"}), 0)
        drain(self.ctx, PROJECT)
        self.assertEqual(len(self.ctx.tui.prompts), 2)
        self.assertFalse(self.ctx.tui.ran)

    def test_t1_lock_after_commit_preserves_receipt_and_single_dispatch(self):
        self.queue.record_ingress("m1", "pi", "submit", 0)
        mark = self.queue.mark_message
        def inject(message, field):
            self.assertEqual(field, "t1")
            with closing(sqlite3.connect(self.queue.path, timeout=0)) as lock:
                self.assertEqual(lock.execute("SELECT state FROM operations WHERE message=?", (message,)).fetchone()[0], "accepted")
                lock.execute("BEGIN IMMEDIATE")
                mark(message, field)
        request = intent("worker.dispatch", DISPATCH)
        with patch.object(self.queue, "mark_message", side_effect=inject):
            first = self.queue.accept("m1", 0, request, 0, seat_epoch=1)
        self.assertEqual(first["state"], "accepted")
        self.assertEqual(self.queue.accept("m1", 0, request, 0, seat_epoch=1), first)
        drain(self.ctx, PROJECT)
        drain(self.ctx, PROJECT)
        self.assertEqual(self.queue.row(first["operation_id"])["state"], "succeeded")
        receipts = [e for e in self.ctx.store.all_events(PROJECT) if e.get("state") == "accepted"]
        self.assertEqual([e["operation_id"] for e in receipts], [first["operation_id"]])
        self.assertEqual(sum(t.label("operation") == first["operation_id"] for t in self.ctx.hc.ls(all=True)), 1)
        with self.queue.transaction() as db:
            self.assertIsNone(db.execute("SELECT t1 FROM foreground_latency WHERE message='m1'").fetchone()[0])

    def tui_task(self):
        self.make_tui()
        op = self.queue.accept("dispatch", 0, intent("worker.dispatch", DISPATCH), 0)["operation_id"]
        drain(self.ctx, PROJECT)
        return self.ctx.store.task(json.loads(self.queue.row(op)["evidence"])["task_id"])

    def test_tui_send_requires_matching_user_input_and_recovers_without_retyping(self):
        task = self.tui_task()
        op = self.queue.accept("m1", 0, intent("worker.send", {"task_id": task["id"], "text": "sample"}), 0)["operation_id"]
        drain(self.ctx, PROJECT)
        self.assertEqual(self.queue.row(op)["state"], "verifying")
        prompt = self.ctx.tui.prompts[-1][1]
        folder = self.ctx.pi_sessions / pi_folder(Path(task["worktree"]).resolve())
        folder.mkdir(parents=True)
        transcript = folder / "session-a.jsonl"
        header = {"type": "session", "id": "session-a", "cwd": task["worktree"]}
        def write_message(role, text):
            with transcript.open("a") as f:
                f.write(json.dumps({"type": "message", "message": {"role": role, "content": text}}) + "\n")
        transcript.write_text(json.dumps(header) + "\n")
        write_message("assistant", prompt)
        write_message("user", "another message")
        expire(self.queue)
        drain(self.ctx, PROJECT)
        self.assertEqual(self.queue.row(op)["state"], "verifying")
        write_message("user", prompt)
        expire(self.queue)
        drain(self.ctx, PROJECT)
        self.assertEqual(self.queue.row(op)["state"], "succeeded")
        self.assertEqual(self.ctx.tui.prompts.count((task["agent"], prompt)), 1)

    def test_tui_prompt_hook_can_consume_before_transport_returns(self):
        task = self.tui_task()
        worker = make_ctx(self.root, pane=task["pane"], workspace=task["workspace"], tui=self.ctx.tui)
        send = self.ctx.tui.agent_prompt
        def consume(pane, prompt, **kw):
            acknowledge_tui_prompt(worker, prompt, task["worktree"])
            return send(pane, prompt, **kw)
        op = self.queue.accept("m1", 0, intent("worker.send", {"task_id": task["id"], "text": "sample"}), 0)["operation_id"]
        with patch.object(self.ctx.tui, "agent_prompt", side_effect=consume):
            drain(self.ctx, PROJECT)
        self.assertEqual(self.queue.row(op)["state"], "succeeded")

    def test_missing_worker_pane_does_not_interrupt_drain(self):
        self.make_tui()
        self.ctx.store.change_task("task-1", lambda _: {"id":"task-1","repo":self.repo,"project_slug":PROJECT})
        missing = self.queue.accept("m1", 0, intent("worker.send", {"task_id":"task-1", "text":"sample"}), 0)
        next_op = self.queue.accept("m2", 0, intent("worker.dispatch", DISPATCH), 0)
        drain(self.ctx, PROJECT)
        row = self.queue.row(missing["operation_id"])
        self.assertEqual((row["state"], json.loads(row["evidence"])["reason"]), ("failed", "worker_unavailable"))
        self.assertEqual(self.queue.row(next_op["operation_id"])["state"], "succeeded")

    def test_tui_approval_busy_before_enqueue_cannot_publish_grant(self):
        task = self.tui_task()
        self.ctx.git.git_results[("rev-parse", "--verify", "--quiet", task["branch"] + "^{commit}")] = "b" * 40
        op = self.queue.accept("m1", 0, intent("worker.approve", {"task_id":task["id"]}), 0)["operation_id"]
        with patch("pmlib.workers.send.TypistLease.try_acquire", return_value=False):
            drain(self.ctx, PROJECT)
        after = self.ctx.store.task(task["id"])
        self.assertIsNone(tui_operation_mailbox(self.ctx, task, self.ctx.store.registration(PROJECT)).get_by_key(op))
        self.assertNotIn("land_approved", after)
        self.assertEqual(after["log"], task["log"])
        self.assertEqual(len(self.ctx.tui.prompts), 1)

    def test_tui_worker_report_survives_enqueue_failure_and_wakes_seat_once(self):
        self.make_tui()
        self.ctx.store.append_event(PROJECT, {"type":"thread", "task":"task-1", "status":"review", "source":"worker",
                                              "by":"worker-a","text":"status=review","at":self.ctx.clock.now_sec()})
        delivery = Deliverer(self.ctx, self.repo, slug=PROJECT, settle=0, coalesce_seconds=0)
        tracker = TurnTracker(self.ctx, PROJECT)
        with patch.object(type(tracker.pm_mailbox), "enqueue", side_effect=OSError("unavailable")):
            with self.assertRaises(OSError):
                delivery.look(FakeChangeWaiter(), {})
        self.assertEqual(delivery.delivered_offset(), 0)
        for _ in range(2):
            delivery.look(FakeChangeWaiter(), {})
        batches = [i for i in tracker.pm_mailbox.active_items(("accepted",)) if i.envelope.kind == "event.batch"]
        self.assertEqual(len(batches), 1)
        self.assertIn("task-1", batches[0].envelope.body["text"])
        seat_ctx = make_ctx(self.root, pane="pane-a", workspace="space-a", tui=self.ctx.tui)
        seat = ForegroundSeat(seat_ctx, PROJECT, 1, lambda *_: {"action":"reply","text":"report received"})
        self.assertTrue(seat.next())
        self.assertEqual(seat.mailbox.get(batches[0].envelope.env_id).state, "answered")
        self.assertFalse(self.ctx.tui.ran)

    @with_ready_migration
    def test_legacy_tui_rotation_registers_the_owner_for_the_operation_pump(self):
        self.make_tui()
        self.ctx.store.change_registration(PROJECT, lambda r: {
            k: v for k, v in r.items() if k not in ("runtime", "endpoint", "seat", "session")})
        self.ctx.home.project(PROJECT).seat_state.unlink()
        ManagerSessions(self.ctx).rotate(self.repo, kind="claude")
        reg = self.ctx.store.registration(PROJECT)
        self.assertTrue(reg["seat"])
        self.assertEqual((reg["runtime"], reg["session"], reg["agent"]), ("tui", "session-a", "claude"))
        self.assertEqual(len(self.ctx.tui.ran), 1)
        self.assertIn("foreground_host.py", self.ctx.tui.ran[0][1])

    def test_tui_rotation_uses_existing_supervisor(self):
        self.make_tui()
        ManagerSessions(self.ctx).rotate(self.repo, kind="codex")
        reg = self.ctx.store.registration(PROJECT)
        self.assertEqual((reg["epoch"], reg["pane"], reg["agent"]), (1, "pane-a", "pi"))
        successor = json.loads(self.ctx.home.project(PROJECT).next_session.read_text())
        self.assertTrue(is_host_command(successor["argv"]))
        self.assertFalse(self.ctx.tui.ran)
