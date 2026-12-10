"""Restricted-seat actions through the mailbox, durable queue and detached services."""
import argparse
from contextlib import closing
import io
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))
from fakes import finish_fake_rotation, make_ctx
from pmlib.agents.foreground import prepare
from pmlib.commands.foreground_host import drain
from pmlib.commands.manager import cmd_rotate, register_manager_session_commands
from pmlib.errors import Refused, VersionConflict
from pmlib.landing import Landing
from pmlib.manager.foreground import ForegroundSeat, TurnBudget, request_model
from pmlib.manager.operation_worker import SeatBackend, drain as drain_seats, remote_seat_request
from pmlib.messaging.typist import endpoint_mailbox
from pmlib.project.operations import Operations
from pmlib.project.turn_state import TurnTracker
from pmlib.workers.send import worker_endpoint
from pmlib.workers.service import Workers
from test_agy_foreground import NEEDS_PINNED_AGY, PINNED_AGY, LocalModel

PROJECT = "project-a"
LOCAL = {"machine": "local", "project": PROJECT}
REMOTE = {"machine": "remote-a", "project": "project-b"}
DISPATCH = {"title": "Task one", "brief": "Implement the agreed change", "profile": "profile-a"}


def context(root, slug=PROJECT, *, active=True):
    ctx = make_ctx(root)
    repo = Path(root, slug).resolve()
    repo.mkdir(exist_ok=True)
    ctx.git.roots[str(repo)] = str(repo)
    ctx.hc.terminals["seat-a"] = {"labels": {"pm": slug, "pm.seat": "1"},
                                   "foreground": {"argv": ["agy"], "pid": os.getpid()},
                                   "status": {"state": "idle"}}
    ctx.home.root.mkdir(exist_ok=True)
    ctx.home.config.write_text(json.dumps({"profiles": {"profile-a": {"kind": "pi"}},
                                           "machines": {"remote-a": {"pm": "pm"}}}))
    if not ctx.store.registration(slug):
        ctx.store.change_registration(slug, lambda _: {
            "slug": slug, "repo": str(repo), "project": slug, "name": "pm-" + slug,
            "agent": "agy", "runtime": "hc", "pane": "hc:seat-a", "terminal": "seat-a", "seat": True,
            "epoch": 1, "operation_targets": [REMOTE]})
    files = ctx.home.project(slug)
    files.ensure()
    if active:
        files.seat_state.write_text(json.dumps({"terminal": "seat-a", "kind": "agy", "agent_pid": os.getpid()}))
    return ctx


def intent(kind, desired, target=LOCAL):
    return {"operation": kind, "target": target, "desired": desired}


def expire(queue):
    with closing(sqlite3.connect(queue.path, isolation_level=None)) as db:
        db.execute("UPDATE operations SET lease=0 WHERE pending=0")


def crash(root, point):
    ctx = context(root, active=False)
    queue = Operations(ctx, PROJECT)
    if point == "accepted":
        queue.accept("m1", 0, intent("worker.dispatch", DISPATCH), 0)
        os._exit(71)
    if point == "terminal":
        start = ctx.hc.start_terminal

        def launch(*args, **kwargs):
            term = start(*args, **kwargs)
            Path(root, "terminal.json").write_text(json.dumps(ctx.hc.terminals[term]))
            os._exit(71)
        ctx.hc.start_terminal = launch
    if point in ("changed", "result"):
        owner_dir = Path(root, "owner")
        owner_dir.mkdir(exist_ok=True)
        owner = context(owner_dir, REMOTE["project"])
        files = owner.home.project(REMOTE["project"])
        effect = owner_dir / "effect"
        if effect.exists():
            kind = effect.read_text()
            owner.hc.terminals["seat-a"]["foreground"]["argv"] = [kind]
            files.seat_state.write_text(json.dumps({"terminal": "seat-a", "kind": kind, "agent_pid": os.getpid()}))

        def remote(argv, *, on, stdin, **kwargs):
            request = json.loads(stdin)
            if request["verb"] == "change" and effect.exists():
                raise AssertionError("duplicate rotation")
            result = remote_seat_request(owner, REMOTE["project"], request)
            if request["verb"] == "change":
                effect.write_text(json.loads(files.next_session.read_text())["kind"])
                finish_fake_rotation(owner, owner_dir / REMOTE["project"])
                os._exit(71)
            return {"code": 0, "stdout": json.dumps({"protocol": 1, "project": REMOTE["project"], "result": result})}
        ctx.hc.exec = remote
    if point == "result":
        publish = Operations.publish

        def stop(self, row, receipt=False):
            if not receipt:
                os._exit(71)
            return publish(self, row, receipt)
        Operations.publish = stop
    drain(ctx, PROJECT)


class Orchestration(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.ctx = context(temp.name)
        self.queue = Operations(self.ctx, PROJECT)
        self.user = TurnTracker(self.ctx, PROJECT, slug=PROJECT)
        seat_ctx = make_ctx(temp.name, pane="hc:seat-a", hc=self.ctx.hc)
        self.seat = ForegroundSeat(seat_ctx, PROJECT, 1, lambda *_: {"action": "reply", "text": "answer"})

    def submit(self, mid, kind, desired, target=LOCAL):
        self.user.send_user_message(msg_id=mid, text=json.dumps(dict(intent(kind, desired, target), action="submit")))
        self.assertTrue(self.seat.next())
        return self.queue.operation_id(mid)

    def row_after_drain(self, op):
        drain(self.ctx, PROJECT)
        return self.queue.row(op)

    def crash_at(self, point):
        proc = subprocess.run([sys.executable, __file__, "crash", str(self.root), point], capture_output=True,
                              text=True, timeout=12)
        self.assertEqual(71, proc.returncode, proc.stderr)
        expire(self.queue)

    def test_terminal_before_reference_recovers_dispatch(self):
        self.crash_at("accepted")
        op = self.queue.operation_id("m1")
        self.assertFalse(self.queue.row(op)["receipt"])
        self.assertEqual(op, self.queue.accept("m1", 0, intent("worker.dispatch", DISPATCH), 0)["operation_id"])
        self.crash_at("terminal")
        terminal = json.loads((self.root / "terminal.json").read_text())
        self.ctx.hc.terminals[terminal["address"]] = terminal
        row = self.row_after_drain(op)
        self.assertEqual("succeeded", row["state"], row["evidence"])
        self.assertEqual(len(self.ctx.hc.terminals), 2)
        tid = json.loads(row["evidence"])["task_id"]
        task = self.ctx.store.task(tid)
        self.assertEqual(task["pane"], "hc:" + terminal["address"])
        self.assertEqual(terminal["parent"], "seat-a")
        self.assertEqual(len(self.ctx.hc.terminals[terminal["address"]]["received"]), 1)

    @unittest.skipUnless(PINNED_AGY, NEEDS_PINNED_AGY)
    def test_restricted_native_discussion_then_dispatch_send_review_approve_rotate(self):
        server = LocalModel()
        self.addCleanup(server.close)
        env = {"PATH": os.environ["PATH"], "GEMINI_API_KEY": "fixture", "NO_PROXY": "127.0.0.1",
               "HTTPS_PROXY": "http://127.0.0.1:1", "HTTP_PROXY": "http://127.0.0.1:1",
               "GOOGLE_GEMINI_BASE_URL": f"http://127.0.0.1:{server.server.server_port}"}
        paths = prepare(self.root / "policy", api_key=True)
        self.seat.infer = lambda p, t: request_model(paths, ["--model", "gemini-api://models/probe"], env, p, t)[0]
        self.user.send_user_message(msg_id="discussion", text="How should we review the change?")
        self.seat.next()
        self.assertTrue(server.calls)
        self.assertEqual("answer", self.ctx.store.all_events(PROJECT)[-1]["text"].strip())
        self.assertFalse(self.queue.has_work())
        dispatch = self.submit("m1", "worker.dispatch", DISPATCH)
        row = self.row_after_drain(dispatch)
        self.assertEqual("succeeded", row["state"], row["evidence"])
        tid = json.loads(row["evidence"])["task_id"]
        task = self.ctx.store.task(tid)
        term = task["pane"].removeprefix("hc:")

        send = self.submit("m2", "worker.send", {"task_id": tid, "text": "Check the result"})
        self.assertEqual("verifying", self.row_after_drain(send)["state"])
        mailbox = endpoint_mailbox(self.ctx, worker_endpoint(term))
        item = mailbox.get_by_key(send)
        self.assertEqual(item.envelope.sender.role, "pm")
        Workers(self.ctx).drain_sends(term, [item.envelope.env_id], timeout=5)
        self.assertIn("Check the result", self.ctx.hc.terminals[term]["received"][-1])
        expire(self.queue)
        self.assertEqual("succeeded", self.row_after_drain(send)["state"])

        Path(task["worktree"]).mkdir(parents=True, exist_ok=True)
        review = self.submit("m3", "worker.review", {"task_id": tid})
        row = self.row_after_drain(review)
        self.assertEqual("succeeded", row["state"], row["evidence"])
        reviewer = self.ctx.store.task(json.loads(row["evidence"])["task_id"])
        self.assertEqual(reviewer["review_of"], tid)
        self.assertNotEqual(reviewer["pane"], task["pane"])
        self.ctx.git.git_results[("rev-parse", "--verify", "--quiet", task["branch"] + "^{commit}")] = "a" * 40
        approve = self.submit("m4", "worker.approve", {"task_id": tid})
        row = self.row_after_drain(approve)
        self.assertEqual("succeeded", row["state"], row["evidence"])
        self.assertEqual(self.ctx.store.task(tid)["land_approved"]["executor"], "worker")
        rotation = self.submit("m5", "pm.set_agent", {"agent_kind": "pi"})
        self.finish_rotation(rotation, self.ctx, PROJECT)

    def finish_rotation(self, op, owner, slug):
        files = owner.home.project(slug)
        original = SeatBackend.observe

        def observe(backend, target):
            if files.next_session.exists():
                spec = finish_fake_rotation(owner, owner.store.registration(slug)["repo"])
                self.assertEqual(spec["kind"], "pi")
            return original(backend, target)

        with patch.object(SeatBackend, "observe", observe):
            row = self.row_after_drain(op)
        self.assertEqual("succeeded", row["state"], row["evidence"])
        observed = json.loads(row["evidence"])
        self.assertTrue(observed["effective"] and observed["ready"])
        self.assertEqual((observed["project"], observed["agent_kind"]), (slug, "pi"))

    def test_remote_protocol_and_old_peer(self):
        root = self.root / "owner"
        root.mkdir()
        owner = context(root, REMOTE["project"])
        calls = []
        def remote(argv, *, on, stdin, **kwargs):
            self.assertEqual(on, REMOTE["machine"])
            self.assertEqual(argv, ["pm", "rotate", "--repo", REMOTE["project"], "--operation-stdio"])
            request = json.loads(stdin)
            calls.append(request["verb"])
            parser = argparse.ArgumentParser()
            register_manager_session_commands(parser.add_subparsers(dest="command"))
            with patch("sys.stdin", io.StringIO(stdin)):
                cmd_rotate(parser.parse_args(argv[1:]), ctx=owner)
            return {"code": 0, "stdout": owner.out.stdout.splitlines()[-1]}

        self.ctx.hc.exec = lambda *a, **k: {"code": 2, "stderr": "unrecognized arguments: --operation-stdio"}
        old = self.submit("old", "pm.set_agent", {"agent_kind": "pi"}, REMOTE)
        row = self.row_after_drain(old)
        self.assertEqual((row["state"], json.loads(row["evidence"])["reason"]),
                         ("failed", "target_rotation_protocol_unsupported"))
        self.assertEqual(owner.store.registration(REMOTE["project"])["epoch"], 1)
        self.ctx.hc.exec = remote
        op = self.submit("new", "pm.set_agent", {"agent_kind": "pi"}, REMOTE)
        self.finish_rotation(op, owner, REMOTE["project"])
        self.assertEqual(calls.count("change"), 1)
        self.assertEqual(calls[-1], "observe")

    def test_killed_after_effect_and_after_terminal_commit(self):
        op = self.submit("change", "pm.set_agent", {"agent_kind": "pi"}, REMOTE)
        self.crash_at("changed")
        self.assertEqual((self.root / "owner" / "effect").read_text(), "pi")
        self.crash_at("result")
        row = self.queue.row(op)
        self.assertEqual("succeeded", row["state"], row["evidence"])
        self.assertTrue(row["pending"])
        with patch.object(SeatBackend, "change", side_effect=AssertionError("duplicate effect")):
            drain(self.ctx, PROJECT)
            drain(self.ctx, PROJECT)
        events = [e["state"] for e in self.ctx.store.all_events(PROJECT) if e.get("operation_id") == op]
        self.assertEqual(events, ["accepted", row["state"]])

    def test_cancel_pending_claimed_and_in_flight(self):
        desired = {"agent_kind": "pi"}
        for stage in ("pending", "claimed", "running"):
            op = self.submit(stage, "pm.set_agent", desired)
            if stage != "pending":
                old = self.queue.claim(self.queue.row(op), "executor-a")
                if stage == "running":
                    old = self.queue.transition(old, "running", {"plan": desired})
            cancel = self.submit("cancel-" + stage, "operation.cancel", {"operation_id": op})
            record = json.loads(self.queue.row(cancel)["evidence"])
            if stage == "running":
                self.assertEqual(record["reason"], "cancel_requested")
                self.assertEqual(self.queue.row(op)["state"], "running")
                expire(self.queue)
                self.assertEqual("uncertain", self.row_after_drain(op)["state"])
            else:
                self.assertEqual(self.queue.row(op)["state"], "cancelled")
                if stage == "claimed":
                    with self.assertRaises(VersionConflict):
                        self.queue.transition(old, "running")

    def test_question_and_late_epoch(self):
        self.seat.infer = lambda *_: {"action": "ask", "question": "Which target?", "options": ["First", "Second"],
                                      "recommend": True}
        self.user.send_user_message(msg_id="ask", text="Please choose a target")
        self.seat.next()
        event = self.ctx.store.all_events(PROJECT)[-1]
        self.assertEqual((event["type"], event["status"]), ("thread", "blocked"))
        self.assertEqual(self.ctx.store.task(event["task"])["options"], ["First", "Second"])
        budget = TurnBudget()
        budget.reserve("lookup")
        budget.reserve("ask")
        with self.assertRaises(Refused):
            budget.reserve("submit")
        self.ctx.store.change_registration(PROJECT, lambda r: dict(r, epoch=2))
        self.assertFalse(self.seat.next())

    def test_cancel_in_flight_preserves_verified_remote_effect(self):
        op = self.submit("change", "pm.set_agent", {"agent_kind": "pi"}, REMOTE)
        self.assertEqual(self.queue.row(op)["seat_epoch"], 1)
        with self.assertRaisesRegex(VersionConflict, "idempotency_conflict"):
            self.queue.accept("change", 0, intent("worker.dispatch", DISPATCH), 0, seat_epoch=2)

        class RemoteSeat:
            writes = 0

            def observe(inner, target):
                return dict(target, ready=True, effective=True, agent_kind="pi" if inner.writes else "agy")

            def plan(inner, desired, before):
                return desired

            def change(inner, target, plan, before):
                inner.writes += 1
                cancel = self.submit("cancel", "operation.cancel", {"operation_id": op}, REMOTE)
                notice = json.loads(self.queue.row(cancel)["evidence"])
                self.assertEqual(notice["reason"], "cancel_requested")

        backend = RemoteSeat()
        drain_seats(self.ctx, PROJECT, backend)
        row = self.queue.row(op)
        self.assertTrue(row["cancel_requested"])
        self.assertEqual((row["state"], json.loads(row["evidence"])["agent_kind"]), ("succeeded", "pi"))
        self.assertEqual(backend.writes, 1)

    def test_cancel_after_terminal_start_stops_at_brief_boundary_and_reports_terminal(self):
        op = self.submit("launch", "worker.dispatch", DISPATCH)
        start = self.ctx.hc.start_terminal
        def launch(*args, **kwargs):
            term = start(*args, **kwargs)
            self.submit("stop", "operation.cancel", {"operation_id": op})
            return term
        with patch.object(self.ctx.hc, "start_terminal", side_effect=launch):
            row = self.row_after_drain(op)
        evidence = json.loads(row["evidence"])
        self.assertEqual((row["state"], evidence["reason"]), ("uncertain", "cancel_effect_unverified"))
        info = self.ctx.hc.terminals[evidence["terminal"]]
        self.assertEqual(info["labels"]["operation"], op)
        self.assertFalse(info.get("received"))

    def test_cancel_queued_worker_message_withdraws_mailbox_item(self):
        self.ctx.store.change_task("task-1", lambda _: {"id": "task-1", "project_slug": PROJECT,
            "repo": self.ctx.store.registration(PROJECT)["repo"], "status": "in_progress", "pane": "hc:worker-a"})
        self.ctx.hc.terminals["worker-a"] = {"labels": {"task": "task-1"}, "status": {"state": "idle"}}
        op = self.submit("message", "worker.send", {"task_id": "task-1", "text": "Check the result"})
        self.assertEqual("verifying", self.row_after_drain(op)["state"])
        self.submit("stop", "operation.cancel", {"operation_id": op})
        expire(self.queue)
        self.assertEqual("cancelled", self.row_after_drain(op)["state"])
        item = endpoint_mailbox(self.ctx, worker_endpoint("worker-a")).get_by_key(op)
        Workers(self.ctx).drain_sends("worker-a", [item.envelope.env_id], timeout=1)
        self.assertEqual(item.state, "superseded")
        self.assertFalse(self.ctx.hc.terminals["worker-a"].get("received"))

    def approval_task(self, live):
        task = {"id": "task-1", "project_slug": PROJECT, "repo": self.ctx.store.registration(PROJECT)["repo"],
                "project": PROJECT, "title": "Task", "owner": "pm", "status": "review",
                "base": "main", "branch": "dev/task-1", "pane": "hc:worker-a" if live else ""}
        self.ctx.store.change_task(task["id"], lambda _: task)
        self.ctx.hc.terminals["worker-a"] = {"labels": {"task": task["id"]}, "status": {"state": "idle"}}
        self.ctx.git.git_results[("rev-parse", "--verify", "--quiet", task["branch"] + "^{commit}")] = "a" * 40
        return task

    def test_cancel_approval_during_git_check(self):
        for live in (True, False):
            with self.subTest(worker_live=live):
                task = self.approval_task(live)
                op = self.submit("approve-" + str(live), "worker.approve", {"task_id": task["id"]})
                run = self.ctx.git.run

                def cancel_during_git(repo, *args, **kwargs):
                    if args[-1] == task["branch"] + "^{commit}":
                        self.assertNotIn("land_approved", self.ctx.store.task(task["id"]))
                        self.submit("cancel-" + str(live), "operation.cancel", {"operation_id": op})
                    return run(repo, *args, **kwargs)

                with patch.object(self.ctx.git, "run", side_effect=cancel_during_git), patch.object(Landing, "_start") as start:
                    row = self.row_after_drain(op)
                self.assertEqual(row["state"], "cancelled", row["evidence"])
                self.assertEqual(self.ctx.store.task(task["id"]), task)
                self.assertIsNone(endpoint_mailbox(self.ctx, worker_endpoint("worker-a")).get_by_key(op))
                start.assert_not_called()

    def test_cancel_between_approval_and_handoff(self):
        for live in (True, False):
            with self.subTest(worker_live=live):
                task = self.approval_task(live)
                op = self.submit("approve-" + str(live), "worker.approve", {"task_id": task["id"]})
                change = Landing._change

                def cancel_after_record(service, *args, **kwargs):
                    updated = change(service, *args, **kwargs)
                    if updated.get("land_approved", {}).get("by") == "operation:" + op:
                        self.submit("cancel-" + str(live), "operation.cancel", {"operation_id": op})
                    return updated

                with patch.object(Landing, "_change", cancel_after_record), patch.object(Landing, "_start") as start:
                    row = self.row_after_drain(op)
                self.assertEqual(row["state"], "uncertain", row["evidence"])
                self.assertTrue(json.loads(row["evidence"])["approval_was_published"])
                self.assertFalse(json.loads(row["evidence"])["approval_present"])
                self.assertNotIn("land_approved", self.ctx.store.task(task["id"]))
                self.assertEqual(self.ctx.store.task(task["id"])["status"], "review")
                self.assertIsNone(endpoint_mailbox(self.ctx, worker_endpoint("worker-a")).get_by_key(op))
                start.assert_not_called()

    def test_unconfirmed_typed_send_follows_retry_outcome(self):
        self.approval_task(live=True)
        op = self.submit("message", "worker.send", {"task_id": "task-1", "text": "Check the result"})
        self.assertEqual("verifying", self.row_after_drain(op)["state"])
        mailbox = endpoint_mailbox(self.ctx, worker_endpoint("worker-a"))
        item = mailbox.get_by_key(op)
        observed = []

        def sample_during_backoff(delay):
            self.ctx.clock.advance(delay)
            current = mailbox.get_by_key(op)
            if current.state == "typed" and current.meta.get("typed_started") is False:
                expire(self.queue)
                observed.append(self.row_after_drain(op)["state"])

        with patch.object(self.ctx.clock, "sleep", side_effect=sample_during_backoff), patch.object(
                self.ctx.hc, "send", return_value={"ok": True, "started": False, "status": {"state": "idle"}}):
            Workers(self.ctx).drain_sends("worker-a", [item.envelope.env_id], timeout=5)
        self.assertEqual(mailbox.get_by_key(op).state, "failed")
        self.assertTrue(observed)
        self.assertEqual(set(observed), {"verifying"})
        expire(self.queue)
        row = self.row_after_drain(op)
        self.assertEqual(row["state"], "failed", row["evidence"])
        self.assertEqual(json.loads(row["evidence"])["delivery_error"], "started_false")

    def test_send_recovers_confirmed_start_and_reports_ambiguous_timeout(self):
        self.approval_task(live=True)
        mailbox = endpoint_mailbox(self.ctx, worker_endpoint("worker-a"))
        for state, meta, expected in (("typed", {"typed_started": True}, "succeeded"),
                                      ("failed", {}, "uncertain")):
            with self.subTest(state=state):
                op = self.submit(state, "worker.send", {"task_id": "task-1", "text": "Check the result"})
                self.assertEqual(self.row_after_drain(op)["state"], "verifying")
                item = mailbox.get_by_key(op)
                mailbox.transition(item.envelope.env_id, state, meta=meta,
                                   error="timeout_uncertain" if state == "failed" else "")
                expire(self.queue)
                self.assertEqual(self.row_after_drain(op)["state"], expected)

    def test_live_native_done_seat_can_rotate_and_verify(self):
        self.ctx.hc.terminals["seat-a"]["status"] = {"state": "done"}
        op = self.submit("rotate", "pm.set_agent", {"agent_kind": "pi"})
        self.finish_rotation(op, self.ctx, PROJECT)

    def test_full_helper_pool_retries_until_deadline_without_leaving_approval(self):
        repo = self.ctx.store.registration(PROJECT)["repo"]
        self.ctx.store.change_task("task-1", lambda _: {"id": "task-1", "project_slug": PROJECT,
            "repo": repo, "project": PROJECT, "title": "Task", "owner": "pm", "status": "review",
            "base": "main", "branch": "dev/task-1", "pane": ""})
        self.ctx.git.git_results[("rev-parse", "--verify", "--quiet", "dev/task-1^{commit}")] = "a" * 40
        op = self.submit("approve", "worker.approve", {"task_id": "task-1"})
        with patch("pmlib.helpers.service.project_active_counts_for", return_value=(10, [])):
            row = self.row_after_drain(op)
            self.assertEqual(("accepted", "helper_pool_full"), (row["state"], json.loads(row["evidence"])["reason"]))
            self.assertGreater(row["lease"], time.time())
            self.assertFalse(self.queue.has_work())
            self.assertNotIn("land_approved", self.ctx.store.task("task-1"))
            self.assertEqual("review", self.ctx.store.task("task-1")["status"])
            with closing(sqlite3.connect(self.queue.path, isolation_level=None)) as db:
                db.execute("UPDATE operations SET lease=0, created=created-301 WHERE id=?", (op,))
            self.assertEqual("failed", self.row_after_drain(op)["state"])
            self.assertFalse(self.queue.has_work())

    def test_old_inference_returns_while_next_seat_is_handling_a_new_turn(self):
        started = threading.Event()
        release = threading.Event()
        def infer(prompt, timeout):
            started.set()
            if not release.wait(3):
                raise AssertionError("new turn did not start")
            return {"action": "ask", "question": "Old question?"}
        self.seat.infer = infer
        self.user.send_user_message(msg_id="old", text="Old message")
        old = threading.Thread(target=self.seat.next)
        old.start()
        try:
            self.assertTrue(started.wait(2))
            self.ctx.store.change_registration(PROJECT, lambda reg: dict(reg, epoch=2))
            tracker = self.seat.tracker
            seq = tracker.begin_turn(terminal="seat-a", agent_kind="agy", session_id="foreground-2",
                                     msg_ids=["new"], from_hook=True)
            release.set()
            old.join(2)
            self.assertFalse(old.is_alive())
            self.assertEqual(tracker.read()["turn_seq"], seq)
            self.assertIsNone(self.queue.row(self.queue.operation_id("old")))
            self.assertFalse(any(e.get("type") == "thread" for e in self.ctx.store.all_events(PROJECT)))
        finally:
            release.set()
            old.join(3)

    def test_cli_kind_without_unique_profile_and_conflicting_profile(self):
        parser = argparse.ArgumentParser()
        register_manager_session_commands(parser.add_subparsers(dest="command"))
        for i, kind in enumerate(("pi", "claude", "codex", "agy")):
            root = self.root / ("owner-" + str(i))
            root.mkdir()
            ctx = context(root)
            files = ctx.home.project(PROJECT)
            cfg = {"profiles": {"profile-a": {"kind": "pi"}, "profile-b": {"kind": "pi"}}} if i % 2 else {}
            ctx.home.config.write_text(json.dumps(cfg))
            if i == 1:
                with self.assertRaisesRegex(SystemExit, "rotation_profile_mismatch"):
                    cmd_rotate(parser.parse_args(["rotate", "--repo", PROJECT, "--kind", kind,
                                                  "--profile", "profile-a"]), ctx=ctx)
                self.assertEqual(ctx.store.registration(PROJECT)["epoch"], 1)
                self.assertFalse(files.next_session.exists())
            cmd_rotate(parser.parse_args(["rotate", "--repo", PROJECT, "--kind", kind, "--model", "model-a"]), ctx=ctx)
            spec = json.loads(files.next_session.read_text())
            self.assertEqual(spec["kind"], kind)
            self.assertTrue(any("model-a" in arg for arg in spec["argv"]))

    def test_cross_project_task_denied(self):
        self.ctx.store.change_task("task-1", lambda _: {"id": "task-1", "project_slug": "project-b"})
        for kind in ("worker.send", "worker.review", "worker.approve"):
            op = self.submit(kind, kind, {"task_id": "task-1", **({"text": "test"} if kind == "worker.send" else {})})
            self.assertIsNone(self.queue.row(op))


if __name__ == "__main__" and sys.argv[1:2] == ["crash"]:
    crash(sys.argv[2], sys.argv[3])
