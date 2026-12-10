"""Isolated foreground admission, recovery, fencing, and verified background effects."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import threading
import time
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))
from fakes import make_ctx, run_main
from pmlib.agents.foreground import agy_decision, is_host_command
from pmlib.manager.launch import build_pm_seat_parts, pm_argv
from pmlib.errors import Refused, VersionConflict
from pmlib.manager.foreground import ForegroundSeat, TurnBudget
from pmlib.manager.operation_worker import SeatBackend, drain, renew_during_execution
from pmlib.project.operations import Operations, operation_snapshot, set_claims_paused
from pmlib.project.turn_state import TurnTracker


SOURCE = "project-a"
TARGET = {"machine": "remote-a", "project": "project-b"}
INTENT = {"operation": "pm.set_agent", "target": TARGET, "desired": {"agent_kind": "codex"}}


class Target:
    def __init__(self):
        self.kind = "agy"
        self.writes = 0
        self.started = threading.Event()
        self.release = threading.Event()

    def observe(self, target):
        return dict(target, agent_kind=self.kind, model="", ready=True, epoch=self.writes + 1)

    def plan(self, desired, before):
        return desired

    def change(self, target, plan, before):
        self.started.set()
        if not self.release.wait(5):
            raise RuntimeError("test target timed out")
        self.writes += 1
        self.kind = plan["agent_kind"]


class ForegroundOperations(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.ctx = make_ctx(root.name, pane="hc:seat-a")
        self.ctx.store.change_registration(SOURCE, lambda _: {
            "slug": SOURCE, "repo": root.name, "terminal": "seat-a", "pane": "hc:seat-a",
            "runtime": "hc", "agent": "agy", "epoch": 3, "operation_targets": [TARGET]})
        self.ingress = TurnTracker(make_ctx(root.name), SOURCE, slug=SOURCE)
        self.queue = Operations(self.ctx, SOURCE)
        self.seat = ForegroundSeat(self.ctx, SOURCE, 3, lambda p, t: {"action": "reply", "text": "answer"})
        self.ctx.home.project_for(root.name).ensure()
        self.ctx.home.project_for(root.name).seat_state.write_text(json.dumps(
            {"foreground_host": True, "agent_pid": 42, "terminal": "seat-a"}))
        self.backend = Target()

    def send(self, message, text):
        return self.ingress.send_user_message(msg_id=message, text=text)

    def test_slow_worker_does_not_hold_next_user_message(self):
        started = time.monotonic()
        self.send("m1", "帮我把 remote-a 上 project-b 的 PM 切到 Codex")
        self.assertTrue(self.seat.next())
        op = self.queue.operation_id("m1")
        receipt = self.ctx.store.all_events(SOURCE)[-1]
        self.assertEqual((op, "accepted"), (receipt["operation_id"], receipt["state"]))
        self.assertLess(time.monotonic() - started, 3)
        with ThreadPoolExecutor() as pool:
            work = pool.submit(drain, self.ctx, SOURCE, self.backend)
            try:
                self.assertTrue(self.backend.started.wait(2))
                self.send("m2", "another question")
                self.assertTrue(self.seat.next())
                second = self.seat.mailbox.get_by_key("ui:project-a:m2")
                self.assertEqual(second.state, "answered")
                self.assertGreater(second.consumed_ms, 0)
                self.assertEqual(self.ctx.store.all_events(SOURCE)[-1]["text"], "answer")
                self.assertFalse(work.done())
            finally:
                self.backend.release.set()
            work.result(timeout=3)
        drain(self.ctx, SOURCE, self.backend)
        result = self.ctx.store.all_events(SOURCE)[-1]
        self.assertEqual((result["state"], result["evidence"]["project"]), ("succeeded", TARGET["project"]))
        self.assertTrue(result["evidence"]["ready"])
        self.assertEqual(self.backend.writes, 1)
        self.assertFalse(self.queue.has_work())

    def test_concurrent_acceptance_and_parameter_conflict(self):
        def accept(_):
            return Operations(self.ctx, SOURCE).accept("m1", 0, INTENT, 0)
        with ThreadPoolExecutor(8) as pool:
            rows = list(pool.map(accept, range(16)))
        self.assertEqual(len({r["operation_id"] for r in rows}), 1)
        self.assertEqual(len(self.queue.pending()), 1)
        changed = dict(INTENT, desired={"agent_kind": "pi"})
        with self.assertRaisesRegex(VersionConflict, "idempotency_conflict"):
            self.queue.accept("m1", 0, changed, 0)
        self.assertNotEqual(rows[0]["operation_id"], self.queue.accept("m1", 1, changed, 0)["operation_id"])
        self.assertNotEqual(rows[0]["operation_id"], self.queue.accept("m2", 0, changed, 0)["operation_id"])

    def test_normal_entry_rejects_conflicting_retry_and_old_epoch(self):
        body = dict(INTENT, action="submit")
        self.send("m1", json.dumps(body))
        self.seat.next()
        self.send("m1", json.dumps(body, sort_keys=True))
        with self.assertRaisesRegex(VersionConflict, "idempotency_conflict"):
            self.send("m1", json.dumps(dict(body, desired={"agent_kind": "pi"})))
        self.send("m2", json.dumps(body))
        item = self.seat.mailbox.get_by_key("ui:project-a:m2")
        self.ctx.store.change_registration(SOURCE, lambda r: dict(r, epoch=4))
        with self.assertRaisesRegex(Refused, "scope_denied"):
            self.seat.handle(item)
        self.assertFalse(self.seat.next())
        self.assertIsNone(self.queue.row(self.queue.operation_id("m2")))

    def test_recover_effect_without_repeating_it_and_publish_once(self):
        for message, expected, actual in (("m1", "uncertain", "agy"), ("m2", "succeeded", "codex")):
            op = self.queue.accept(message, 0, INTENT, 0)["operation_id"]
            row = self.queue.row(op)
            self.queue.publish(row, receipt=True)
            old = self.queue.claim(row, "executor-a")
            old = self.queue.transition(old, "running", {"plan": INTENT["desired"]})
            with closing(sqlite3.connect(self.queue.path, isolation_level=None)) as db:
                db.execute("UPDATE operations SET lease=0 WHERE id=?", (op,))
            self.backend.kind = actual
            drain(self.ctx, SOURCE, self.backend)
            final = self.queue.row(op)
            self.assertEqual(final["state"], expected)
            with self.assertRaisesRegex(VersionConflict, "stale_operation_lease"):
                self.queue.transition(old, "failed")
            # Crash after the result event append, before clearing its outbox bit.
            with closing(sqlite3.connect(self.queue.path, isolation_level=None)) as db:
                db.execute("UPDATE operations SET pending=1 WHERE id=?", (op,))
            drain(self.ctx, SOURCE, self.backend)
            events = [e["state"] for e in self.ctx.store.all_events(SOURCE) if e["operation_id"] == op]
            self.assertEqual(events, ["accepted", expected])
        self.assertEqual(self.backend.writes, 0)

    def test_budget_slots_and_deadline(self):
        clock = [1.0]
        budget = TurnBudget(clock=lambda: clock[0])
        def reserve(_):
            try:
                return budget.reserve("lookup")
            except Refused:
                return 0
        with ThreadPoolExecutor(3) as pool:
            self.assertEqual(sorted(pool.map(reserve, range(3))), [0, 0.5, 0.5])
        with self.assertRaises(Refused):
            budget.reserve("submit")
        budget = TurnBudget(clock=lambda: clock[0])
        clock[0] += 5.875
        self.assertEqual(budget.reserve("lookup"), 0.125)
        clock[0] += 0.125
        with self.assertRaises(Refused):
            budget.reserve("submit")

    def test_unknown_authority_and_native_tools_are_denied(self):
        self.ctx.store.change_registration(SOURCE, lambda r: dict(r, operation_targets=[]))
        self.send("m1", json.dumps(dict(INTENT, action="submit")))
        self.seat.next()
        self.assertFalse(self.queue.has_work())
        self.assertIn("outside the authorized scope", self.ctx.store.all_events(SOURCE)[-1]["text"])
        for name in ("run_command", "write_file", "wait_agent", "call_mcp_tool", "mcp_other_submit", "parallel"):
            self.assertEqual(agy_decision({"toolCall": {"id": "a", "name": name, "args": {
                "run_in_background": True}}})["decision"], "deny")
        self.assertEqual(agy_decision({})["decision"], "deny")


    def test_agent_message_cannot_authorize_a_rotation(self):
        self.seat.tracker.send_user_message(msg_id="from-seat", text=json.dumps(dict(INTENT, action="submit")))
        self.seat.next()
        self.assertFalse(self.queue.has_work())


    def test_local_executor_resolves_profile_queues_rotation_and_requires_readback(self):
        slug = "project-b"
        target = {"machine": "local", "project": slug}
        repo = self.ctx.home.root.parent / slug
        repo.mkdir()
        self.ctx.store.change_registration(slug, lambda _: {
            "slug": slug, "repo": str(repo), "runtime": "hc", "terminal": "seat-b", "pane": "hc:seat-b",
            "name": "pm-project-b", "agent": "claude", "seat": True, "epoch": 1})
        self.ctx.home.config.write_text(json.dumps({"profiles": {"profile-a": {"kind": "codex", "model": "model-a"}}}))
        self.ctx.hc.terminals["seat-b"] = {"labels": {"pm": slug, "pm.seat": "1"},
                                          "foreground": {"argv": ["claude"], "pid": os.getpid()}, "status": {"state": "idle"}}
        files = self.ctx.home.project(slug)
        files.ensure()
        files.seat_state.write_text(json.dumps({"terminal": "seat-b", "kind": "claude", "agent_pid": os.getpid()}))
        backend = SeatBackend(self.ctx)
        before = backend.observe(target)
        self.assertTrue(before["ready"])
        with self.assertRaises(Refused):
            backend.plan({"agent_kind": "pi", "profile": "profile-a"}, before)
        plan = backend.plan({"agent_kind": "codex", "profile": "profile-a"}, before)
        backend.change(target, plan, before)
        spec = json.loads(files.next_session.read_text())
        self.assertEqual(spec["kind"], "codex")
        self.assertIn("model-a", spec["argv"])
        self.assertFalse(backend.observe(target)["ready"])
        with self.assertRaisesRegex(Refused, "target_version_changed"):
            backend.change(target, plan, before)


    def test_active_executor_retains_lease_across_slow_io(self):
        self.queue.lease_seconds = 0.6
        op = self.queue.accept("slow", 0, INTENT, 0)["operation_id"]
        row = self.queue.row(op)
        self.queue.publish(row, receipt=True)
        claim = self.queue.claim(row, "executor-a")
        with renew_during_execution(self.queue, claim):
            time.sleep(0.8)
            self.assertIsNone(self.queue.claim(self.queue.row(op), "executor-b"))
            self.queue.transition(claim, "succeeded", self.backend.observe(TARGET))
        self.assertFalse(self.queue.renew(op, "executor-a"))


    def test_lookup_returns_a_new_reply_even_when_the_operation_is_still_accepted(self):
        self.send("m1", json.dumps(dict(INTENT, action="submit", source_message_id="m1")))
        self.seat.next()
        oid = self.queue.operation_id("m1")
        self.send("m2", json.dumps({"action": "lookup", "operation_id": oid}))
        self.seat.next()
        event = self.ctx.store.all_events(SOURCE)[-1]
        self.assertEqual(event["msg_id"], "m2")
        self.assertEqual(json.loads(event["text"])["state"], "accepted")
        self.send("m3", json.dumps(dict(INTENT, action="submit", source_message_id="m1")))
        self.seat.next()
        self.assertIsNone(self.queue.row(self.queue.operation_id("m3")))

    def test_discussion_json_never_authorizes_a_model_proposal(self):
        self.seat.infer = lambda _prompt, _timeout: dict(INTENT, action="submit")
        for i, discussion in enumerate(({"example": INTENT}, ["switch"], True, 42, "switch")):
            mid = f"discussion-{i}"
            self.send(mid, json.dumps(discussion))
            self.seat.next()
            self.assertIsNone(self.queue.row(self.queue.operation_id(mid)))
            reply = self.ctx.store.all_events(SOURCE)[-1]
            self.assertNotIn("operation_id", reply)
            self.assertIn("pm.set_agent", reply["text"])

    def test_busy_target_requeues_then_changes_once_after_idle(self):
        class BusyTarget(Target):
            ready = False

            def observe(self, target):
                return dict(super().observe(target), ready=self.ready, busy=not self.ready)

        backend = BusyTarget()
        backend.release.set()
        op = self.queue.accept("switch", 0, INTENT, 0)["operation_id"]
        drain(self.ctx, SOURCE, backend)
        waiting = self.queue.row(op)
        self.assertEqual(waiting["state"], "accepted")
        self.assertIsNone(waiting["owner"])
        self.assertGreater(waiting["lease"], time.time())
        self.assertFalse(self.queue.has_work())
        self.assertEqual(backend.writes, 0)
        backend.ready = True
        with closing(sqlite3.connect(self.queue.path, isolation_level=None)) as db:
            db.execute("UPDATE operations SET lease=0 WHERE id=?", (op,))
        drain(self.ctx, SOURCE, backend)
        drain(self.ctx, SOURCE, backend)
        self.assertEqual(backend.writes, 1)
        self.assertEqual(self.queue.row(op)["state"], "succeeded")
        self.assertEqual([e["state"] for e in self.ctx.store.all_events(SOURCE)], ["accepted", "succeeded"])


    def test_legacy_allowlist_restricts_only_selected_agy_seats(self):
        repo = self.ctx.store.registration(SOURCE)["repo"]
        for projects in (None, ["project-b"], [SOURCE]):
            cfg = {"pm": {"restricted_agy_projects": projects}} if projects else {}
            self.ctx.home.config.write_text(json.dumps(cfg))
            seat, inner, _ = build_pm_seat_parts(repo, "agy", "model-a", "opening-a", slug=SOURCE, ctx=self.ctx)
            self.assertEqual(is_host_command(inner), projects == [SOURCE])
            self.assertIn("opening-a", seat)
            successor = pm_argv("agy", ["agy", "--model", "model-b"], repo, ctx=self.ctx)
            self.assertEqual(is_host_command(successor), projects == [SOURCE])
            self.assertIn("model-b", successor)

    def test_received_and_queued_share_an_id_without_predicting_admission(self):
        self.send("message-a", json.dumps({"action": "submit", **INTENT}))
        reg = self.ctx.store.registration(SOURCE)
        before, = operation_snapshot(self.ctx, SOURCE, reg)
        self.assertEqual((before["state"], before["result_version"]), ("received", 0))
        self.seat.next()
        after, = operation_snapshot(self.ctx, SOURCE, reg)
        self.assertEqual((after["state"], after["result_version"]), ("accepted", 1))
        self.assertEqual(after["operation_id"], before["operation_id"])

    def test_ui_switch_cancel_and_resume_through_public_cli(self):
        ui = self.ingress.ctx

        def submit(source, intent):
            action = {"action": "submit", "source_message_id": source, **intent}
            return run_main(ui, "project", "submit", SOURCE, "--msg-id", source, "--intent", json.dumps(action))

        code, status, _ = run_main(ui, "project", "operation-claims", "pause")
        self.assertEqual((code, json.loads(status)["operation_claims"]), (0, "paused"))
        code, result, _ = submit("message-1", INTENT)
        self.assertEqual(code, 0, result)
        oid = json.loads(result)["operation_id"]
        self.assertEqual(json.loads(submit("message-1", INTENT)[1])["operation_id"], oid)
        self.assertNotEqual(submit("message-1", dict(INTENT, desired={"agent_kind": "pi"}))[0], 0)
        self.assertNotEqual(submit("message-2", dict(INTENT, target=dict(TARGET, project="project-c")))[0], 0)
        self.assertNotEqual(run_main(self.ctx, "project", "operation-claims", "resume")[0], 0)
        self.assertNotEqual(run_main(self.ctx, "project", "submit", SOURCE, "--msg-id", "message-2",
                                     "--intent", json.dumps({"action": "submit", **INTENT}))[0], 0)
        drain(self.ctx, SOURCE, self.backend)
        self.assertEqual(self.queue.row(oid)["state"], "accepted")
        self.assertFalse(self.queue.has_work())
        self.assertEqual(self.backend.writes, 0)
        self.assertEqual(self.ingress.pm_mailbox.active_items(("accepted",)), [])
        self.assertEqual(submit("cancel-1", {"operation": "operation.cancel", "target": TARGET,
                                            "desired": {"operation_id": oid}})[0], 0)
        drain(self.ctx, SOURCE, self.backend)
        rows = operation_snapshot(ui, SOURCE, ui.store.registration(SOURCE))
        self.assertEqual({r["state"] for r in rows}, {"cancelled", "succeeded"})
        self.assertEqual(len([e for e in self.ctx.store.all_events(SOURCE)
                              if e.get("operation_id") == oid and e["state"] == "cancelled"]), 1)
        next_id = json.loads(submit("message-3", INTENT)[1])["operation_id"]
        self.assertEqual(run_main(ui, "project", "operation-claims", "resume")[0], 0)
        self.backend.release.set()
        drain(self.ctx, SOURCE, self.backend)
        self.assertEqual(self.queue.row(next_id)["state"], "succeeded")
        self.assertEqual(self.backend.writes, 1)
        groups = self.queue.latency_report()
        self.assertTrue(all(group["category"] == "ui-submit" and not group["seat_required"] for group in groups))
        self.assertEqual(sum(group["receipt_visible"]["n"] for group in groups), 3)

    def test_concurrent_claims_share_project_capacity_and_pause_preserves_owner(self):
        ids = [self.queue.accept(f"message-{i}", 0, INTENT, 0)["operation_id"] for i in range(2)]
        for oid in ids:
            self.queue.publish(self.queue.row(oid), receipt=True)
        with ThreadPoolExecutor(2) as pool:
            claims = list(pool.map(lambda oid: self.queue.claim(self.queue.row(oid), oid), ids))
        claimed, = [r for r in claims if r]
        set_claims_paused(self.ctx.home, True)
        done = self.queue.transition(claimed, "failed", {"reason": "scope_denied"})
        self.queue.publish(done)
        self.assertFalse(self.queue.has_work())
        waiting, = [oid for oid in ids if oid != claimed["id"]]
        self.assertIsNone(self.queue.claim(self.queue.row(waiting), waiting))
        self.assertEqual(self.queue.lookup(claimed["id"], 0.5)["state"], "failed")
        set_claims_paused(self.ctx.home, False)
        self.assertEqual(self.queue.claim(self.queue.row(waiting), waiting)["state"], "claimed")

    def test_ui_receipt_is_visible_before_slow_executor_finishes(self):
        ui = self.ingress.ctx
        self.queue.accept("slow-1", 0, INTENT, 0)
        with ThreadPoolExecutor(1) as pool:
            work = pool.submit(drain, self.ctx, SOURCE, self.backend)
            try:
                self.assertTrue(self.backend.started.wait(3))
                for _ in range(2):
                    code, result, _ = run_main(ui, "project", "submit", SOURCE, "--msg-id", "message-2",
                                               "--intent", json.dumps({"action": "submit", **INTENT}))
                    self.assertEqual(code, 0, result)
                op = json.loads(result)["operation_id"]
                self.assertFalse(work.done())
                accepted = [e for e in ui.store.all_events(SOURCE) if e.get("operation_id") == op]
                self.assertEqual([e["state"] for e in accepted], ["accepted"])
                self.assertTrue(self.queue.row(op)["receipt"])
            finally:
                self.backend.release.set()
            work.result(timeout=5)

    def test_running_cancel_advances_public_revision_and_preserves_worker_fence(self):
        op = self.queue.accept("message-1", 0, INTENT, 0)["operation_id"]
        self.queue.publish(self.queue.row(op), receipt=True)
        claimed = self.queue.claim(self.queue.row(op), "worker-a")
        running = self.queue.transition(claimed, "running")
        before = self.queue.lookup(op, 0.5)["version"]
        for key in ("cancel-1", "cancel-1", "cancel-2"):
            self.queue.accept(key, 0, {"operation": "operation.cancel", "target": TARGET,
                                       "desired": {"operation_id": op}}, 0)
            snapshot = operation_snapshot(self.ctx, SOURCE, self.ctx.store.registration(SOURCE))
            row = next(r for r in snapshot if r["operation_id"] == op)
            self.assertEqual((row["cancel_requested"], row["result_version"]), (True, before + 1))
        end = self.queue.transition(running, "uncertain")
        self.queue.publish(end)
        self.assertEqual(self.queue.lookup(op, 0.5)["version"], before + 2)
        self.assertEqual(self.ctx.store.all_events(SOURCE)[-1]["event_key"], f"{op}/result/{before + 2}")

    def test_lookup_only_policy_allows_lookup_and_never_invokes_the_model(self):
        ui = self.ingress.ctx
        op = self.queue.accept("message-1", 0, INTENT, 0)["operation_id"]
        code, status, _ = run_main(ui, "project", "foreground-policy", "lookup-only")
        self.assertEqual((code, json.loads(status)["launch_policy"]), (0, "lookup-only"))
        self.seat.infer = lambda *_: self.fail("lookup-only invoked inference")
        for i, cmd in enumerate(("a question", json.dumps({"action": "submit", **INTENT}))):
            self.send(f"input-{i}", cmd)
            self.seat.next()
            self.assertIn("only operation lookups", ui.store.all_events(SOURCE)[-1]["text"])
        self.send("lookup-1", json.dumps({"action": "lookup", "operation_id": op}))
        self.seat.next()
        self.assertEqual(json.loads(ui.store.all_events(SOURCE)[-1]["text"])["operation_id"], op)
        self.assertNotEqual(run_main(ui, "project", "submit", SOURCE, "--msg-id", "new-1",
                                     "--intent", json.dumps({"action": "submit", **INTENT}))[0], 0)
        self.assertEqual(ForegroundSeat(self.ctx, SOURCE, 3, self.seat.infer).policy, "lookup-only")
        self.assertNotEqual(run_main(self.ctx, "project", "foreground-policy", "foreground-v2")[0], 0)
        self.assertEqual(run_main(ui, "project", "foreground-policy", "foreground-v2")[0], 0)
        self.assertEqual(run_main(ui, "project", "submit", SOURCE, "--msg-id", "new-1",
                                  "--intent", json.dumps({"action": "submit", **INTENT}))[0], 0)

    def test_direct_rotation_ignores_absent_and_ambiguous_profiles(self):
        for i, profiles in enumerate(({}, {"a": {"kind": "codex", "model": "one"},
                                           "b": {"kind": "codex", "model": "two"}})):
            slug = f"project-{i}"
            repo = self.ctx.home.root.parent / slug
            repo.mkdir()
            self.ctx.store.change_registration(slug, lambda _: {
                "slug": slug, "repo": str(repo), "runtime": "hc", "terminal": "seat-b", "pane": "hc:seat-b",
                "name": "pm-" + slug, "agent": "agy", "seat": True, "epoch": 1})
            self.ctx.home.config.write_text(json.dumps({"profiles": profiles}))
            self.ctx.hc.terminals["seat-b"] = {"labels": {"pm": slug, "pm.seat": "1"},
                "foreground": {"argv": ["agy"], "pid": os.getpid()}, "status": {"state": "idle"}}
            files = self.ctx.home.project(slug)
            files.ensure()
            files.seat_state.write_text(json.dumps({"terminal": "seat-b", "kind": "agy", "agent_pid": os.getpid()}))
            backend = SeatBackend(self.ctx)
            target = {"project": slug, "machine": "local"}
            before = backend.observe(target)
            desired = {"agent_kind": "codex", **({"model": "model-b"} if i else {})}
            plan = backend.plan(desired, before)
            self.assertIsNone(plan["profile"])
            backend.change(target, plan, before)
            spec = json.loads(files.next_session.read_text())
            self.assertEqual(spec["kind"], "codex")
            if i:
                self.assertIn("model-b", spec["argv"])


    def test_busy_after_a_write_only_retries_readback(self):
        class BusyAfterWrite(Target):
            ready = False

            def observe(self, target):
                busy = bool(self.writes and not self.ready)
                return dict(super().observe(target), ready=not busy, busy=busy)

        backend = BusyAfterWrite()
        backend.release.set()
        op = self.queue.accept("switch", 0, INTENT, 0)["operation_id"]
        drain(self.ctx, SOURCE, backend)
        self.assertEqual(self.queue.row(op)["state"], "verifying")
        self.assertEqual(backend.writes, 1)
        with closing(sqlite3.connect(self.queue.path, isolation_level=None)) as db:
            db.execute("UPDATE operations SET lease=0 WHERE id=?", (op,))
        backend.ready = True
        drain(self.ctx, SOURCE, backend)
        self.assertEqual(self.queue.row(op)["state"], "succeeded")
        self.assertEqual(backend.writes, 1)
