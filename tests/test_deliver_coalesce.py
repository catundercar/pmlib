"""Unit tests for PM token delivery optimizations:
- P0-2: Non-urgent event coalescing window (default 180s / 4 items) & urgent interruption
- P1-4: Passive/silent confirmations (routine merged/done, helper NO_NEW_FEEDBACK) piggybacking on next real wake
- P1-3: Configurable rule-based review auto-triage (`delivery.auto_triage_review`, global & per-project)
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest

SCRIPTS = Path(__file__).resolve().parent.parent / "src"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

from fakes import FakeChangeWaiter, FakeClock, FakeHc, FakeProcs, FakeTui, make_ctx  # noqa: E402
from pmlib.caller import Caller  # noqa: E402
from pmlib.errors import CapacityFull, Refused  # noqa: E402
from pmlib.events.agy_watch import AgyTranscriptWatcher  # noqa: E402
from pmlib.events.deliver import (  # noqa: E402
    DEFAULT_COALESCE_MAX,
    DEFAULT_COALESCE_SECONDS,
    Delivery,
    DeliveryPolicy,
    classify_item,
    delivery_policy_for,
    split_piggyback_batch,
)
from pmlib.events.deliverer import Deliverer  # noqa: E402
from pmlib.gitrepo import GitRepo  # noqa: E402
from pmlib.home import project_slug  # noqa: E402
from pmlib.landing import ApproveRequest, Landing  # noqa: E402
from pmlib.ledger.ledger import Ledger  # noqa: E402
from pmlib.manager.foreground import ForegroundSeat  # noqa: E402
from pmlib.messaging.address import LogicalAddress  # noqa: E402
from pmlib.messaging.envelope import P4_BATCH, Envelope, new_env_id  # noqa: E402
from pmlib.messaging.principal import Principal  # noqa: E402
from pmlib.messaging.router import pending_items  # noqa: E402
from pmlib.project import dormancy as dormancy_mod  # noqa: E402
from pmlib.project.conversation import Conversation  # noqa: E402
from pmlib.project.diff_policy import inspect_branch_diff, risk_paths, risk_text_reasons, task_brief_body  # noqa: E402
from pmlib.project.turn_state import TurnTracker  # noqa: E402
from pmlib.review.land import run_checks, verify_commands_for  # noqa: E402


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


def _init_git_repo(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    _git(path, "init", "-b", "main")
    _git(path, "config", "user.email", "test@example.invalid")
    _git(path, "config", "user.name", "Test User")
    (path / "app.py").write_text("def greet():\n    return 'hi'\n", encoding="utf-8")
    _git(path, "add", "app.py")
    _git(path, "commit", "-q", "-m", "initial")


class DeliveryPolicyConfigTests(unittest.TestCase):
    def test_defaults_and_overrides(self) -> None:
        default = delivery_policy_for({}, slug="demo", repo="/tmp/demo")
        self.assertEqual(default.coalesce_seconds, DEFAULT_COALESCE_SECONDS)
        self.assertEqual(default.coalesce_max, DEFAULT_COALESCE_MAX)
        self.assertTrue(default.passive_confirmations)
        self.assertEqual(default.passive_helper_markers, ("NO_NEW_FEEDBACK",))
        self.assertFalse(default.auto_triage_review)

        disabled = delivery_policy_for(
            {
                "delivery": {
                    "coalesce_seconds": False,
                    "coalesce_max": 1,
                    "passive_confirmations": False,
                    "auto_triage_review": False,
                }
            },
            slug="demo",
        )
        self.assertEqual(disabled.coalesce_seconds, 0.0)
        self.assertEqual(disabled.coalesce_max, 1)
        self.assertFalse(disabled.passive_confirmations)
        self.assertFalse(disabled.auto_triage_review)

    def test_auto_triage_per_project_switches(self) -> None:
        # Project allowlist form
        cfg_list = {"delivery": {"auto_triage_review": ["proj-a"]}}
        self.assertTrue(delivery_policy_for(cfg_list, slug="proj-a").auto_triage_review)
        self.assertFalse(delivery_policy_for(cfg_list, slug="proj-b").auto_triage_review)

        # Dict form with projects + exclude_projects + thresholds
        cfg_dict = {
            "delivery": {
                "auto_triage_review": {
                    "enabled": True,
                    "exclude_projects": ["proj-locked"],
                    "max_source_lines": 25,
                    "max_total_lines": 80,
                    "run_verify": False,
                    "via": "helper",
                },
                "projects": {
                    "proj-custom": {
                        "coalesce_seconds": 60,
                        "coalesce_max": 2,
                        "auto_triage_review": False,
                    }
                },
            }
        }
        pa = delivery_policy_for(cfg_dict, slug="proj-a")
        self.assertTrue(pa.auto_triage_review)
        self.assertEqual(pa.auto_triage_max_source, 25)
        self.assertEqual(pa.auto_triage_max_total, 80)
        self.assertFalse(pa.auto_triage_run_verify)
        self.assertEqual(pa.auto_triage_via, "helper")

        pl = delivery_policy_for(cfg_dict, slug="proj-locked")
        self.assertFalse(pl.auto_triage_review)

        pc = delivery_policy_for(cfg_dict, slug="proj-custom")
        self.assertEqual(pc.coalesce_seconds, 60.0)
        self.assertEqual(pc.coalesce_max, 2)
        self.assertFalse(pc.auto_triage_review)

    def test_project_slug_disable_strictly_outranks_folder_name_regardless_of_key_order(self) -> None:
        cfg_folder_first = {
            "delivery": {
                "projects": {
                    "demo": {"auto_triage_review": True, "coalesce_seconds": 30},
                    "custom-slug": {"auto_triage_review": False, "coalesce_seconds": 90},
                }
            }
        }
        cfg_slug_first = {
            "delivery": {
                "projects": {
                    "custom-slug": {"auto_triage_review": False, "coalesce_seconds": 90},
                    "demo": {"auto_triage_review": True, "coalesce_seconds": 30},
                }
            }
        }
        for cfg in (cfg_folder_first, cfg_slug_first):
            pol = delivery_policy_for(cfg, slug="custom-slug", repo="/tmp/work/demo")
            self.assertFalse(pol.auto_triage_review)
            self.assertEqual(pol.coalesce_seconds, 90.0)

        # Reverse: explicit slug True outranks folder name False in either order.
        cfg_enable_slug_first = {
            "delivery": {
                "projects": {
                    "custom-slug": {"auto_triage_review": True},
                    "demo": {"auto_triage_review": False},
                }
            }
        }
        pol_en = delivery_policy_for(cfg_enable_slug_first, slug="custom-slug", repo="/tmp/work/demo")
        self.assertTrue(pol_en.auto_triage_review)
        # Default require_verify is strictly True.
        self.assertTrue(pol_en.auto_triage_require_verify)

    def test_project_slug_first_lookup_prevents_folder_case_variant_override(self) -> None:
        # Folder name "Demo" with auto_triage_review=True must NEVER override explicit slug "demo"=False
        # regardless of JSON key order.
        for projects in (
            {"Demo": {"auto_triage_review": True}, "demo": {"auto_triage_review": False}},
            {"demo": {"auto_triage_review": False}, "Demo": {"auto_triage_review": True}},
        ):
            pol = delivery_policy_for({"delivery": {"projects": projects}}, slug="demo", repo="/tmp/work/Demo")
            self.assertFalse(pol.auto_triage_review)

        # When explicit slug does not match any entry, falls back to repo_slug / folder name.
        pol_fb = delivery_policy_for(
            {"delivery": {"projects": {"Demo": {"auto_triage_review": True}}}},
            slug="other-slug",
            repo="/tmp/work/Demo",
        )
        self.assertTrue(pol_fb.auto_triage_review)


class CoalesceAndPassiveTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="pm-deliver-coalesce-")
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name).resolve()
        self.repo_path = self.base / "demo"
        self.repo_path.mkdir()
        self.repo = str(self.repo_path)
        self.slug = project_slug(self.repo)
        self.clock = FakeClock()
        self.hc = FakeHc(
            terminals={
                "t7": {"state": "live", "labels": {"pm": self.slug}, "status": {"state": "idle"}},
                "t20": {"state": "live", "status": {"state": "working"}},
            },
            clock=self.clock,
        )
        self.ctx = make_ctx(self.base, pane="hc:t20", hc=self.hc, tui=FakeTui(agents=[]), clock=self.clock)
        self.ctx.caller = Caller(self.ctx)
        self._register_pm()

    def _register_pm(self) -> None:
        self.ctx.home.registrations.mkdir(parents=True, exist_ok=True)
        self.ctx.home.registration(self.slug).write_text(json.dumps({
            "name": f"pm-{self.slug}",
            "project": self.repo_path.name,
            "repo": self.repo,
            "runtime": "hc",
            "terminal": "t7",
            "pane": "hc:t7",
            "agent": "agy",
        }))

    def _set_config(self, data: dict) -> None:
        self.ctx.home.config.parent.mkdir(parents=True, exist_ok=True)
        self.ctx.home.config.write_text(json.dumps(data), encoding="utf-8")

    def _add_task(self, tid: str, status: str = "review", **extra) -> dict:
        task = {
            "id": tid,
            "title": tid,
            "project": self.repo_path.name,
            "repo": self.repo,
            "status": status,
            "owner": "pm",
            "base": "main",
            "pane": "hc:t20",
            "dispatched": True,
            "created": self.clock.now(),
            "log": [],
            **extra,
        }
        Ledger(self.ctx).save(task)
        return task

    def _record_thread(self, tid: str, status: str, text: str, *, source: str = "worker", wake: bool = True, **extra) -> None:
        Conversation(self.ctx, self.repo).record(
            "thread",
            task=tid,
            title=tid,
            status=status,
            by="hc:t20",
            source=source,
            wake=wake,
            text=text,
            **extra,
        )

    def _deliverer(self, **kw) -> Deliverer:
        return Deliverer(self.ctx, self.repo, watchers=(), holds=(), settle=0, **kw)

    def test_coalesce_window_holds_non_urgent_until_180s_and_batches_them(self) -> None:
        d = self._deliverer()
        changes = FakeChangeWaiter()

        self._add_task("demo-a", status="review")
        self._record_thread("demo-a", "review", "status=review; first ready")

        due1 = d.look(changes, {}, {})
        self.assertEqual(self.hc.sent, [])
        self.assertGreater(due1, 0)
        self.assertLessEqual(due1, 180.0)
        self.assertEqual(d.delivered_offset(), 0)

        # Second review arrives at +60s -> still held; due is capped at RECONCILE (60s) while remaining=120s.
        self.clock.advance(60.0)
        self._add_task("demo-b", status="review")
        self._record_thread("demo-b", "review", "status=review; second ready")
        due2 = d.look(changes, {}, {})
        self.assertEqual(self.hc.sent, [])
        self.assertEqual(due2, 60.0)

        # At +150s -> remaining is 30s (< RECONCILE), so due equals remaining window!
        self.clock.advance(90.0)
        due2b = d.look(changes, {}, {})
        self.assertEqual(self.hc.sent, [])
        self.assertAlmostEqual(due2b, 30.0, delta=1.0)

        # At +179s -> still held.
        self.clock.advance(29.0)
        d.look(changes, {}, {})
        self.assertEqual(self.hc.sent, [])

        # At +181s -> flushes both in ONE single batch!
        self.clock.advance(2.0)
        due3 = d.look(changes, {}, {})
        self.assertEqual(due3, 0)
        self.assertEqual(len(self.hc.sent), 1)
        payload = self.hc.sent[0][1]
        self.assertIn("first ready", payload)
        self.assertIn("second ready", payload)
        self.assertEqual(d.delivered_offset(), self.ctx.home.project(self.slug).conversation.stat().st_size)

    def test_coalesce_flushes_immediately_when_count_reaches_4(self) -> None:
        d = self._deliverer()
        changes = FakeChangeWaiter()

        for i in range(1, 4):
            tid = f"demo-t{i}"
            self._add_task(tid, status="review")
            self._record_thread(tid, "review", f"status=review; task {i} ready")
            self.clock.advance(5.0)
            d.look(changes, {}, {})
            self.assertEqual(self.hc.sent, [], f"should hold at {i} items")

        # 4th item triggers immediate flush!
        self._add_task("demo-t4", status="review")
        self._record_thread("demo-t4", "review", "status=review; task 4 ready")
        due = d.look(changes, {}, {})
        self.assertEqual(due, 0)
        self.assertEqual(len(self.hc.sent), 1)
        payload = self.hc.sent[0][1]
        for i in range(1, 5):
            self.assertIn(f"task {i} ready", payload)

    def test_coalesce_disabled_via_config_delivers_immediately(self) -> None:
        self._set_config({"delivery": {"coalesce_seconds": 0}})
        d = self._deliverer()
        self._add_task("demo-a", status="review")
        self._record_thread("demo-a", "review", "status=review; instant")
        due = d.look(FakeChangeWaiter(), {}, {})
        self.assertEqual(due, 0)
        self.assertEqual(len(self.hc.sent), 1)
        self.assertIn("instant", self.hc.sent[0][1])

    def test_urgent_event_breaks_coalesce_and_piggybacks_non_urgent_and_passive(self) -> None:
        d = self._deliverer()
        changes = FakeChangeWaiter()

        # 1. Passive merged confirmation (does not wake)
        self._add_task("demo-m", status="merged", commit="111aaaa")
        self._record_thread("demo-m", "merged", "status=merged; landed cleanly")
        # 2. Passive NO_NEW_FEEDBACK helper report (does not wake)
        Conversation(self.ctx, self.repo).record(
            "helper", by="hc:t30", source="helper", helper="poll-fb", status="done",
            text="helper poll-fb done: NO_NEW_FEEDBACK", wake=True,
        )
        # 3. Non-urgent review (held in coalesce window)
        self._add_task("demo-r", status="review")
        self._record_thread("demo-r", "review", "status=review; review waiting")

        d.look(changes, {}, {})
        self.assertEqual(self.hc.sent, [])

        # 4. Urgent blocked event arrives -> flushes ALL FOUR in ONE single wake!
        self.clock.advance(10.0)
        self._add_task("demo-b", status="blocked")
        self._record_thread("demo-b", "blocked", "status=blocked; need API decision")

        due = d.look(changes, {}, {})
        self.assertEqual(due, 0)
        self.assertEqual(len(self.hc.sent), 1)
        payload = self.hc.sent[0][1]
        self.assertIn("need API decision", payload)
        self.assertIn("review waiting", payload)
        self.assertIn("Passive updates (logged, no separate reply needed):", payload)
        self.assertIn("landed cleanly", payload)
        self.assertIn("NO_NEW_FEEDBACK", payload)

    def test_harness_stall_and_external_alerts_deliver_immediately(self) -> None:
        d = self._deliverer()
        self._add_task("demo-r", status="review")
        self._record_thread("demo-r", "review", "status=review; queued review")
        d.look(FakeChangeWaiter(), {}, {})
        self.assertEqual(self.hc.sent, [])

        Conversation(self.ctx, self.repo).record(
            "stall", task="demo-s", by="hc:t20", source="harness", wake=True, text="worker stopped unreported",
        )
        due = d.look(FakeChangeWaiter(), {}, {})
        self.assertEqual(due, 0)
        self.assertEqual(len(self.hc.sent), 1)
        self.assertIn("worker stopped unreported", self.hc.sent[0][1])
        self.assertIn("queued review", self.hc.sent[0][1])

    def test_mailbox_timer_approval_and_user_message_break_coalesce_immediately(self) -> None:
        for kind, priority in (("event.timer", P4_BATCH), ("event.approval", P4_BATCH), ("chat.user", 1)):
            with self.subTest(kind=kind):
                self.setUp()
                d = self._deliverer()
                self._add_task("demo-r", status="review")
                self._record_thread("demo-r", "review", "status=review; coalesced review")
                d.look(FakeChangeWaiter(), {}, {})
                self.assertEqual(self.hc.sent, [])

                tracker = TurnTracker(self.ctx, self.repo)
                now_ms = int(self.clock.time() * 1000)
                env = Envelope(
                    env_id=new_env_id(now_ms),
                    idempotency_key=f"test:{kind}:{now_ms}",
                    schema_version=1,
                    created_ms=now_ms,
                    kind=kind,
                    sender=Principal.user() if kind == "chat.user" else Principal.supervisor(self.slug),
                    recipient=LogicalAddress.pm(self.slug),
                    project=self.slug,
                    cause={"kind": "ui_composer"} if kind == "chat.user" else {"kind": kind},
                    priority=priority,
                    body={"text": f"trigger {kind}"},
                )
                tracker.pm_mailbox.enqueue(env, initial_state="accepted", now_ms=now_ms)

                # First look sends the urgent mailbox envelope AND has already flushed event.batch into mailbox.
                d.look(FakeChangeWaiter(), {}, {})
                self.assertGreaterEqual(len(self.hc.sent), 1)
                queued_kinds = [it.envelope.kind for it in tracker.pm_mailbox.active_items(("accepted", "typed"))]
                self.assertIn("event.batch", queued_kinds)

    def test_passive_events_never_wake_pm_or_trigger_stall_alert_and_ride_with_bring_pending(self) -> None:
        d = self._deliverer()
        changes = FakeChangeWaiter()

        self._add_task("demo-m", status="merged", commit="aaa111")
        self._record_thread("demo-m", "merged", "status=merged; routine merge")
        Conversation(self.ctx, self.repo).record(
            "helper", by="hc:t30", source="helper", helper="poll", status="done",
            text="helper poll done: NO_NEW_FEEDBACK", wake=True,
        )

        # Even after 1 hour, passive-only events must NOT wake PM or trigger undelivered_status alert!
        for _ in range(3):
            d.look(changes, {}, {})
            self.clock.advance(1200.0)
        d.look(changes, {}, {})
        self.assertEqual(self.hc.sent, [])
        self.assertEqual(d.delivered_offset(), 0)
        self.assertIsNone(d.undelivered_status(live_state="idle", warn_seconds=60))

        # A user turn arriving via bring_pending() picks up all passive confirmations and advances offset!
        brought = d.bring_pending()
        self.assertIsNotNone(brought)
        assert brought is not None
        self.assertIn("routine merge", brought)
        self.assertIn("NO_NEW_FEEDBACK", brought)
        self.assertEqual(d.delivered_offset(), self.ctx.home.project(self.slug).conversation.stat().st_size)

    def test_normal_task_done_is_not_passive_and_wakes_pm(self) -> None:
        self._set_config({"delivery": {"coalesce_seconds": 0}})
        d = self._deliverer()
        self._add_task("demo-research", status="done", brief_mode="readonly")
        self._record_thread("demo-research", "done", "status=done; research report complete")
        self.assertEqual(
            classify_item({"event": {"type": "thread", "task": "demo-research", "status": "done", "text": "done"}}),
            "coalesced",
        )
        due = d.look(FakeChangeWaiter(), {}, {})
        self.assertEqual(due, 0)
        self.assertEqual(len(self.hc.sent), 1)
        self.assertIn("research report complete", self.hc.sent[0][1])

    def test_passive_only_events_do_not_wake_dormant_pm_and_piggyback_on_unhooked_agy_chat_user(self) -> None:
        d = self._deliverer()
        self._add_task("demo-m", status="merged")
        self._record_thread("demo-m", "merged", "status=merged; silent merge")
        Conversation(self.ctx, self.repo).record(
            "helper", by="hc:t30", source="helper", helper="poll", status="done",
            text="helper poll done: NO_NEW_FEEDBACK", wake=True,
        )

        # Dormant PM must NOT be woken for passive-only events.
        dorm = dormancy_mod.Dormancy(self.ctx, self.slug)
        dorm.configure(enabled=True, idle_s=60)
        dorm.begin_sleep(
            agent_pid=999999, kind="claude", argv=["claude"],
            session={"kind": "claude", "id": "s1"}, terminal="t7",
        )
        d.dormant_look(dorm, [], {}, {})
        self.assertEqual(dorm.state(), "sleeping")

        # chat.user on unhooked agy PM attaches passive items to the user prompt, advances delivered_offset,
        # and does NOT enqueue a separate event.batch.
        tracker = TurnTracker(self.ctx, self.repo)
        now_ms = int(self.clock.time() * 1000)
        user_env = Envelope(
            env_id=new_env_id(now_ms),
            idempotency_key="ui:u1",
            schema_version=1,
            created_ms=now_ms,
            kind="chat.user",
            sender=Principal.user(),
            recipient=LogicalAddress.pm(self.slug),
            project=self.slug,
            cause={"kind": "ui_composer"},
            priority=1,
            body={"text": "status?"},
        )
        tracker.pm_mailbox.enqueue(user_env, initial_state="accepted", now_ms=now_ms)
        d.look(FakeChangeWaiter(), {}, {})
        self.assertEqual(len(self.hc.sent), 1)
        sent_payload = self.hc.sent[0][1]
        self.assertIn("status?", sent_payload)
        self.assertIn("[from pm.py deliver]", sent_payload)
        self.assertIn("silent merge", sent_payload)
        self.assertIn("NO_NEW_FEEDBACK", sent_payload)
        self.assertEqual(
            [it for it in tracker.pm_mailbox.active_items(("accepted", "typed")) if it.envelope.kind == "event.batch"],
            [],
        )
        conv_size = self.ctx.home.project(self.slug).conversation.stat().st_size
        self.assertEqual(d.delivered_offset(), conv_size)

        # AgyTranscriptWatcher strips the piggyback cleanly, records received_ranges, and logs no fake user text.
        user_part, pb_part = split_piggyback_batch(sent_payload)
        self.assertIn("status?", user_part)
        self.assertNotIn("[from pm.py deliver]", user_part)
        self.assertTrue(pb_part.startswith("[from pm.py deliver]"))

        agy_dir = self.base / "agy"
        conv_id = "conv-agy-pb"
        tpath = agy_dir / "brain" / conv_id / ".system_generated" / "logs" / "transcript_full.jsonl"
        tpath.parent.mkdir(parents=True, exist_ok=True)
        row = {
            "step_index": 1,
            "type": "USER_INPUT",
            "created_at": "2026-04-06T12:00:00Z",
            "content": sent_payload,
            "workspace_uris": [f"file://{self.repo}"],
        }
        tpath.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
        state_path = self.ctx.home.project(self.slug).agy_transcript
        state_path.write_text(json.dumps({
            "version": 2,
            "session": {"id": conv_id, "pane": "hc:t7", "claimed": "", "rotations": 0},
            "cursors": {conv_id: {"path": str(tpath), "offset": 0, "last_step": None}},
        }), encoding="utf-8")
        AgyTranscriptWatcher(self.ctx, agy_dir=agy_dir).sync(self.repo)
        self.assertEqual(d.received_ranges(), [[0, conv_size]])
        conv_rows = [
            json.loads(line)
            for line in self.ctx.home.project(self.slug).conversation.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        fake_user_rows = [r for r in conv_rows if r.get("type") == "user" and "[from pm.py deliver]" in str(r.get("text") or "")]
        self.assertEqual(fake_user_rows, [])

    def test_managed_agy_seat_piggybacks_passive_events_on_chat_user_and_advances_cursor(self) -> None:
        # Configure a managed (seat-hosted foreground_host) agy PM on terminal t7.
        proj = self.ctx.home.project(self.slug)
        proj.ensure()
        proj.seat_state.write_text(json.dumps({
            "terminal": "t7", "kind": "agy", "agent_pid": os.getpid(), "foreground_host": True,
        }), encoding="utf-8")
        d = self._deliverer()
        self._add_task("demo-m", status="merged")
        self._record_thread("demo-m", "merged", "status=merged; managed quiet merge")
        Conversation(self.ctx, self.repo).record(
            "helper", by="hc:t30", source="helper", helper="poll", status="done",
            text="helper poll done: NO_NEW_FEEDBACK", wake=True,
        )
        conv_size = self.ctx.home.project(self.slug).conversation.stat().st_size

        # Deliverer.look() takes deliver_managed_batch(): passive-only events must NOT enqueue event.batch or move cursor.
        d.look(FakeChangeWaiter(), {}, {})
        tracker = TurnTracker(self.ctx, self.repo)
        self.assertEqual(
            [it for it in tracker.pm_mailbox.active_items(("accepted", "typed")) if it.envelope.kind == "event.batch"],
            [],
        )
        self.assertEqual(d.delivered_offset(), 0)

        # On inference error, passive events must NOT be acknowledged (preserved for next real turn).
        seat_ctx = make_ctx(self.base, pane="hc:t7", hc=self.hc, tui=FakeTui(agents=[]), clock=self.clock)
        seat_ctx.caller = Caller(seat_ctx)
        failing_seat = ForegroundSeat(seat_ctx, self.slug, 1, lambda *_: (_ for _ in ()).throw(Refused("restricted_engine_unavailable")))
        tracker.send_user_message(msg_id="m-fail", text="check status")
        self.assertTrue(failing_seat.next())
        self.assertEqual(d.delivered_offset(), 0)
        self.assertEqual(d.received_ranges(), [])

        # On successful user turn, ForegroundSeat attaches passive_updates in the model prompt AND advances cursor.
        seen_prompts: list[str] = []

        def _capture_infer(prompt: str, _timeout: float):
            seen_prompts.append(prompt)
            return {"action": "reply", "text": "all good"}

        ok_seat = ForegroundSeat(seat_ctx, self.slug, 1, _capture_infer)
        tracker.send_user_message(msg_id="m-ok", text="any updates?")
        conv_size_before_ok = proj.conversation.stat().st_size
        self.assertTrue(ok_seat.next())
        self.assertEqual(len(seen_prompts), 1)
        self.assertIn("passive_updates", seen_prompts[0])
        self.assertIn("managed quiet merge", seen_prompts[0])
        self.assertIn("NO_NEW_FEEDBACK", seen_prompts[0])
        self.assertEqual(d.delivered_offset(), conv_size_before_ok)
        self.assertEqual(d.received_ranges(), [[0, conv_size_before_ok]])

    def test_passive_confirmations_can_be_disabled_via_config(self) -> None:
        self._set_config({"delivery": {"passive_confirmations": False, "coalesce_seconds": 0}})
        d = self._deliverer()
        self._add_task("demo-m", status="merged")
        self._record_thread("demo-m", "merged", "status=merged; wake when disabled")
        due = d.look(FakeChangeWaiter(), {}, {})
        self.assertEqual(due, 0)
        self.assertEqual(len(self.hc.sent), 1)
        self.assertIn("wake when disabled", self.hc.sent[0][1])

    def test_review_thread_done_and_auto_approved_merged_are_not_passive(self) -> None:
        pol = DeliveryPolicy()
        rev_item = {"event": {"type": "thread", "task": "demo-a-review", "review_of": "demo-a", "status": "done", "text": "no blockers"}}
        self.assertEqual(classify_item(rev_item, {}, pol), "coalesced")

        auto_merged = {"event": {"type": "thread", "task": "demo-a", "status": "merged", "auto_approved": True, "text": "landed"}}
        self.assertEqual(classify_item(auto_merged, {}, pol), "coalesced")

        routine_merged = {"event": {"type": "thread", "task": "demo-a", "status": "merged", "text": "landed"}}
        self.assertEqual(classify_item(routine_merged, {}, pol), "passive")

    def test_dormant_pm_waits_out_coalesce_window_before_waking(self) -> None:
        d = self._deliverer()
        dorm = dormancy_mod.Dormancy(self.ctx, self.slug)
        dorm.configure(enabled=True, idle_s=60)
        dorm.begin_sleep(
            agent_pid=999999, kind="claude", argv=["claude"],
            session={"kind": "claude", "id": "s1"}, terminal="t7",
        )
        self._add_task("demo-r", status="review")
        self._record_thread("demo-r", "review", "status=review; small work")

        due1 = d.dormant_look(dorm, [], {}, {})
        self.assertEqual(dorm.state(), "sleeping")
        self.assertLessEqual(due1, 180.0)

        self.clock.advance(181.0)
        d.dormant_look(dorm, [], {}, {})
        self.assertEqual(dorm.state(), "waking")


class AutoTriageReviewTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="pm-auto-triage-")
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name).resolve()
        self.repo_path = self.base / "demo"
        _init_git_repo(self.repo_path)
        self.repo = str(self.repo_path)
        self.slug = project_slug(self.repo)
        self.clock = FakeClock()
        self.git = GitRepo(worktree_base=self.base / "worktrees")
        self.hc = FakeHc(
            terminals={
                "t7": {"state": "live", "labels": {"pm": self.slug}, "status": {"state": "idle"}},
                "t20": {"state": "live", "status": {"state": "idle"}, "turn": 1},
            },
            clock=self.clock,
        )
        self.procs = FakeProcs(make_ctx(self.base).home, env={"PM_HOME": str(self.base / "ledger")})
        self.ctx = make_ctx(
            self.base,
            pane="hc:t20",
            hc=self.hc,
            tui=FakeTui(agents=[]),
            git=self.git,
            procs=self.procs,
            clock=self.clock,
        )
        self.ctx.caller = Caller(self.ctx)
        self.ctx.home.registrations.mkdir(parents=True, exist_ok=True)
        self.ctx.home.registration(self.slug).write_text(json.dumps({
            "name": f"pm-{self.slug}",
            "project": self.repo_path.name,
            "repo": self.repo,
            "runtime": "hc",
            "terminal": "t7",
            "pane": "hc:t7",
            "agent": "agy",
        }))
        self.verify_calls: list[str] = []
        self._wire_auto_triage_hooks()

    def _wire_auto_triage_hooks(self) -> None:
        def _approve(
            task_id: str,
            *,
            principal: Principal,
            via: str = "auto",
            note: str = "",
            expected_status: str | None = None,
            expected_commit: str | None = None,
        ):
            sup_ctx = make_ctx(
                self.base,
                pane="",
                hc=self.hc,
                tui=FakeTui(agents=[]),
                git=self.git,
                procs=self.procs,
                clock=self.clock,
            )
            sup_ctx.caller = Caller(sup_ctx)
            req = ApproveRequest(
                id=task_id,
                via=via,
                note=note or None,
                auto_triage=True,
                expected_status=expected_status,
                expected_commit=expected_commit,
            )
            return Landing(sup_ctx).approve(req, principal=principal)

        def _verify(task: dict, *, worktree: str, timeout: float = 120.0):
            self.verify_calls.append(task["id"])
            checks = verify_commands_for(self.ctx, task["repo"], project_slug_val=self.slug)
            if not checks:
                return True, False, ""
            running: list = []
            failed = run_checks(worktree, checks, float(timeout), running, env=self.ctx.env, tr=self.ctx.config.tr)
            if failed is None:
                return True, True, ""
            return False, True, f"{failed[0]} ({failed[1]})"

        self.ctx.auto_triage_approve = _approve
        self.ctx.auto_triage_verify = _verify

    def _look_and_settle_triage(self, d: Deliverer, *, timeout: float = 5.0) -> None:
        """Run `d.look`, wait for any async auto-triage verify threads to finish, then run a second `d.look`."""
        d.look(FakeChangeWaiter(), {}, {})
        deadline = time.monotonic() + timeout
        while d._triage_inflight and time.monotonic() < deadline:
            jobs = list(d._triage_inflight.values())
            if all(j["done"].is_set() for j in jobs):
                break
            time.sleep(0.01)
        if d._triage_inflight:
            d.look(FakeChangeWaiter(), {}, {})

    def _set_config(self, data: dict) -> None:
        self.ctx.home.config.parent.mkdir(parents=True, exist_ok=True)
        self.ctx.home.config.write_text(json.dumps(data), encoding="utf-8")

    def _set_verify(self, commands: str) -> None:
        proj = self.ctx.home.project(self.slug)
        proj.ensure()
        proj.verify.write_text(commands, encoding="utf-8")

    def _make_branch_task(
        self,
        tid: str,
        branch: str,
        edits: dict[str, bytes | str | None],
        *,
        title: str = "small fix",
        note: str = "status=review; fixed typo, tests pass",
        **extra,
    ) -> tuple[dict, Path, str]:
        wt = self.base / "worktrees" / self.repo_path.name / tid
        wt.parent.mkdir(parents=True, exist_ok=True)
        _git(self.repo_path, "worktree", "add", str(wt), "-b", branch, "main")
        for rel, content in edits.items():
            target = wt / rel
            if content is None:
                if target.exists():
                    target.unlink()
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                if isinstance(content, bytes):
                    target.write_bytes(content)
                else:
                    target.write_text(content, encoding="utf-8")
        _git(wt, "add", "-A")
        _git(wt, "commit", "-q", "-m", f"change for {tid}")
        sha = _git(wt, "rev-parse", "--short", "HEAD")
        task = {
            "id": tid,
            "title": title,
            "project": self.repo_path.name,
            "project_slug": self.slug,
            "repo": self.repo,
            "worktree": str(wt),
            "branch": branch,
            "base": "main",
            "status": "review",
            "commit": sha,
            "owner": "pm",
            "pane": "hc:t20",
            "dispatched": True,
            "created": self.clock.now(),
            "log": [],
            **extra,
        }
        Ledger(self.ctx).save(task)
        Conversation(self.ctx, self.repo).record(
            "thread",
            task=tid,
            title=title,
            status="review",
            by="hc:t20",
            source="worker",
            wake=True,
            text=note,
        )
        return task, wt, sha

    def test_auto_triage_disabled_by_default_wakes_pm(self) -> None:
        self._set_config({"delivery": {"coalesce_seconds": 0}})
        self._set_verify("python3 -c 'exit(0)'\n")
        self._make_branch_task("demo-s0", "feat/s0", {"app.py": "def greet():\n    return 'hello'\n"})

        d = Deliverer(self.ctx, self.repo, watchers=(), holds=(), settle=0)
        d.look(FakeChangeWaiter(), {}, {})
        self.assertEqual(len(self.hc.sent), 1)
        self.assertEqual(Ledger(self.ctx).load("demo-s0").raw["status"], "review")
        self.assertEqual(self.verify_calls, [])

    def test_auto_triage_approves_safe_small_diff_with_green_verify_without_waking_pm(self) -> None:
        self._set_config({"delivery": {"coalesce_seconds": 0, "auto_triage_review": [self.slug]}})
        # -B: a check that leaves files in the worktree (here __pycache__) makes it dirty, and a dirty worktree
        # is never approved automatically. Apple's python3 keeps bytecode elsewhere; others write it beside app.py.
        self._set_verify("python3 -B -c 'import app; assert app.greet() == \"hello\"'\n")

        # Also plant an earlier passive merged event to confirm auto-triage does NOT skip past it!
        Ledger(self.ctx).save({
            "id": "demo-prev", "title": "prev", "project": self.repo_path.name, "repo": self.repo,
            "status": "merged", "owner": "pm", "base": "main", "pane": "hc:t20", "created": self.clock.now(), "log": [],
        })
        Conversation(self.ctx, self.repo).record(
            "thread", task="demo-prev", title="prev", status="merged", by="hc:t20", source="worker", wake=True,
            text="status=merged; earlier quiet merge",
        )

        self._make_branch_task("demo-ok", "feat/ok", {"app.py": "def greet():\n    return 'hello'\n"})

        d = Deliverer(self.ctx, self.repo, watchers=(), holds=(), settle=0)
        self._look_and_settle_triage(d)

        # PM was NOT woken for demo-ok!
        self.assertEqual(self.hc.sent, [])
        self.assertEqual(self.verify_calls, ["demo-ok"])
        updated = Ledger(self.ctx).load("demo-ok").raw
        self.assertEqual(updated["status"], "in_progress")
        self.assertTrue(updated["land_approved"]["auto_approved"])
        self.assertEqual(updated["land_approved"]["executor"], "worker")

        # Earlier passive merged event is still preserved for the next real wake!
        self.assertEqual(d.delivered_offset(), 0)
        _, _, rem_items = d.pending_batch()
        self.assertEqual([it["event"]["task"] for it in rem_items], ["demo-prev"])

    def test_auto_triage_skips_when_other_project_not_in_allowlist(self) -> None:
        self._set_config({"delivery": {"coalesce_seconds": 0, "auto_triage_review": ["other-project"]}})
        self._make_branch_task("demo-other", "feat/other", {"app.py": "def greet():\n    return 'hello'\n"})

        d = Deliverer(self.ctx, self.repo, watchers=(), holds=(), settle=0)
        d.look(FakeChangeWaiter(), {}, {})
        self.assertEqual(len(self.hc.sent), 1)
        self.assertEqual(Ledger(self.ctx).load("demo-other").raw["status"], "review")

    def test_auto_triage_rejects_unsafe_cases_and_caches_per_commit(self) -> None:
        cases = [
            ("large_diff", {"app.py": "\n".join(f"x{i} = {i}" for i in range(60)) + "\n"}, {}, "small fix", "status=review; done", "python3 -c 'exit(0)'\n"),
            ("ui_file", {"style.css": "body { color: red; }\n"}, {}, "small fix", "status=review; done", "python3 -c 'exit(0)'\n"),
            ("binary_file", {"icon.bin": b"\x00\x01\x02\xff\xfe"}, {}, "small fix", "status=review; done", "python3 -c 'exit(0)'\n"),
            ("deleted_file", {"app.py": None, "new.py": "x = 1\n"}, {}, "small fix", "status=review; done", "python3 -c 'exit(0)'\n"),
            ("risk_path", {"auth_helper.py": "def ok():\n    return True\n"}, {}, "small fix", "status=review; done", "python3 -c 'exit(0)'\n"),
            ("risk_text", {"app.py": "def greet():\n    return 'hello'\n"}, {}, "fix", "status=review; 未验证边界情况", "python3 -c 'exit(0)'\n"),
            ("risk_tag", {"app.py": "def greet():\n    return 'hello'\n"}, {"tags": ["security"]}, "fix", "status=review; done", "python3 -c 'exit(0)'\n"),
            ("pending_review_step", {"app.py": "def greet():\n    return 'hello'\n"}, {"plan": [{"text": "独立审查", "state": "todo", "anchor": "review"}]}, "fix", "status=review; done", "python3 -c 'exit(0)'\n"),
            ("post_merge_steps", {"app.py": "def greet():\n    return 'hello'\n"}, {"plan": [{"text": "合进 main", "state": "todo", "anchor": "merge"}, {"text": "部署生产", "state": "todo", "anchor": "custom"}]}, "fix", "status=review; done", "python3 -c 'exit(0)'\n"),
            ("verify_failed", {"app.py": "def greet():\n    return 'hello'\n"}, {}, "small fix", "status=review; done", "python3 -c 'exit(1)'\n"),
        ]
        for name, edits, task_extra, title, note, verify_cmd in cases:
            with self.subTest(case=name):
                self.setUp()
                self._set_config({"delivery": {"coalesce_seconds": 0, "auto_triage_review": True}})
                self._set_verify(verify_cmd)
                tid = f"demo-{name}"
                self._make_branch_task(tid, f"feat/{name}", edits, title=title, note=note, **task_extra)
                d = Deliverer(self.ctx, self.repo, watchers=(), holds=(), settle=0)
                self._look_and_settle_triage(d)
                self.assertEqual(len(self.hc.sent), 1, f"{name} must fall back to PM")
                self.assertEqual(Ledger(self.ctx).load(tid).raw["status"], "review")
                # Calling look again for the same commit (if still pending) must hit cache and not re-run verify.
                prev_calls = len(self.verify_calls)
                d._try_auto_triage([{"event": {"type": "thread", "task": tid, "status": "review", "text": note}}], d._effective_policy())
                self.assertEqual(len(self.verify_calls), prev_calls)

    def test_auto_triage_skips_merge_conflict_and_falls_back_to_pm(self) -> None:
        self._set_config({"delivery": {"coalesce_seconds": 0, "auto_triage_review": True}})
        self._set_verify("python3 -c 'exit(0)'\n")
        self._make_branch_task("demo-conf", "feat/conf", {"app.py": "def greet():\n    return 'branch'\n"})
        # Create a conflicting edit on main so merge-tree detects CONFLICT.
        (self.repo_path / "app.py").write_text("def greet():\n    return 'main-conflict'\n", encoding="utf-8")
        _git(self.repo_path, "add", "app.py")
        _git(self.repo_path, "commit", "-q", "-m", "main conflict")

        d = Deliverer(self.ctx, self.repo, watchers=(), holds=(), settle=0)
        d.look(FakeChangeWaiter(), {}, {})
        self.assertEqual(len(self.hc.sent), 1)
        self.assertEqual(Ledger(self.ctx).load("demo-conf").raw["status"], "review")

    def test_auto_triage_end_to_end_land_marks_auto_approved_and_wakes_pm_once_on_merged(self) -> None:
        from pmlib.landing import LandRequest

        self._set_config({"delivery": {"coalesce_seconds": 0, "auto_triage_review": True}})
        self._set_verify("python3 -c 'exit(0)'\n")
        self._make_branch_task("demo-e2e", "feat/e2e", {"app.py": "def greet():\n    return 'hello'\n"})

        d = Deliverer(self.ctx, self.repo, watchers=(), holds=(), settle=0)
        # Step 1: review -> auto-approved silently (async verify), PM not woken.
        self._look_and_settle_triage(d)
        self.assertEqual(self.hc.sent, [])
        t = Ledger(self.ctx).load("demo-e2e").raw
        self.assertEqual(t["status"], "in_progress")
        self.assertTrue(t["land_approved"]["auto_approved"])

        # Step 2: worker executes `pm.py land` -> status=merged with auto_approved=True.
        Landing(self.ctx).land(LandRequest(id="demo-e2e", keep=True))
        t_after = Ledger(self.ctx).load("demo-e2e").raw
        self.assertEqual(t_after["status"], "merged")
        self.assertTrue(t_after["landed"]["auto_approved"])

        # Step 3: PM gets ONE summary wake on final merged (not passive because PM never saw the review)!
        d.look(FakeChangeWaiter(), {}, {})
        self.assertEqual(len(self.hc.sent), 1)
        self.assertIn("demo-e2e", self.hc.sent[0][1])
        self.assertIn("merged", self.hc.sent[0][1])

    def test_auto_triage_approves_passed_review_thread_without_waking_pm(self) -> None:
        self._set_config({"delivery": {"coalesce_seconds": 0, "auto_triage_review": True}})
        self._set_verify("python3 -c 'exit(0)'\n")
        task, _wt, sha = self._make_branch_task(
            "demo-revp", "feat/revp", {"app.py": "def greet():\n    return 'hello'\n"},
            plan=[{"text": "独立审查", "state": "done", "anchor": "review"}],
        )
        # Advance past the initial worker review line so only the passed review-thread done event is pending.
        d = Deliverer(self.ctx, self.repo, watchers=(), holds=(), settle=0)
        d.advance_delivered(self.ctx.home.project(self.slug).conversation.stat().st_size)

        Ledger(self.ctx).save({
            "id": "demo-revp-review", "title": "Review: demo-revp", "project": self.repo_path.name,
            "repo": self.repo, "status": "done", "review_of": "demo-revp", "owner": "pm",
            "base": "main", "pane": "hc:t25", "created": self.clock.now(), "log": [],
        })
        Conversation(self.ctx, self.repo).record(
            "thread", task="demo-revp-review", review_of="demo-revp", title="Review: demo-revp",
            status="done", by="hc:t25", source="worker", wake=True,
            worker_commit=sha, worker_note="done", text="status=done; 无阻塞",
        )
        self._look_and_settle_triage(d)
        self.assertEqual(self.hc.sent, [])
        updated = Ledger(self.ctx).load("demo-revp").raw
        self.assertEqual(updated["status"], "in_progress")
        self.assertTrue(updated["land_approved"]["auto_approved"])

    def test_auto_triage_offline_worker_falls_back_to_helper_for_supervisor(self) -> None:
        self._set_config({"delivery": {"coalesce_seconds": 0, "auto_triage_review": True}})
        self._set_verify("python3 -c 'exit(0)'\n")
        self.hc.terminals.pop("t20", None)  # worker is offline
        self._make_branch_task("demo-off", "feat/off", {"app.py": "def greet():\n    return 'hello'\n"})

        # Verify Landing.approve chooses executor="helper" (not "manual") when supervisor approves with via="auto".
        chosen: list[str] = []
        orig_approve = self.ctx.auto_triage_approve

        def _spy_approve(task_id: str, **kw):
            # Capture executor resolution via Landing.approve when helper start runs or stubbed.
            sup_ctx = make_ctx(
                self.base, pane="", hc=self.hc, tui=FakeTui(agents=[]),
                git=self.git, procs=self.procs, clock=self.clock,
            )
            sup_ctx.caller = Caller(sup_ctx)
            landing = Landing(sup_ctx)
            landing._start = lambda fields, done: (chosen.append(fields["name"]), "t88")[1]
            req = ApproveRequest(
                id=task_id,
                via=kw.get("via", "auto"),
                note=kw.get("note"),
                auto_triage=True,
                expected_status=kw.get("expected_status"),
                expected_commit=kw.get("expected_commit"),
            )
            return landing.approve(req, principal=kw["principal"])

        self.ctx.auto_triage_approve = _spy_approve
        d = Deliverer(self.ctx, self.repo, watchers=(), holds=(), settle=0)
        self._look_and_settle_triage(d)
        self.assertEqual(self.hc.sent, [])
        self.assertEqual(len(chosen), 1)
        updated = Ledger(self.ctx).load("demo-off").raw
        self.assertEqual(updated["land_approved"]["executor"], "helper")
        self.assertEqual(updated["land_approved"]["executor_pane"], "hc:t88")
        self.assertTrue(updated["land_approved"]["auto_approved"])

    def test_async_verify_does_not_block_user_message_delivery(self) -> None:
        self._set_config({"delivery": {"coalesce_seconds": 0, "auto_triage_review": True}})
        self._make_branch_task("demo-slow", "feat/slow", {"app.py": "def greet():\n    return 'hello'\n"})

        started = threading.Event()
        release = threading.Event()

        def _slow_verify(task: dict, *, worktree: str, timeout: float = 120.0):
            started.set()
            release.wait(timeout=5.0)
            return True, True, ""

        self.ctx.auto_triage_verify = _slow_verify
        d = Deliverer(self.ctx, self.repo, watchers=(), holds=(), settle=0)

        t0 = time.monotonic()
        due = d.look(FakeChangeWaiter(), {}, {})
        self.assertLess(time.monotonic() - t0, 1.0)
        self.assertEqual(due, 0.5)
        self.assertTrue(started.wait(timeout=2.0))
        self.assertEqual(self.hc.sent, [])

        # Enqueue an urgent user message while verify is still blocked in the background!
        tracker = TurnTracker(self.ctx, self.repo)
        now_ms = int(self.clock.time() * 1000)
        user_env = Envelope(
            env_id=new_env_id(now_ms),
            idempotency_key="ui:urgent-during-verify",
            schema_version=1,
            created_ms=now_ms,
            kind="chat.user",
            sender=Principal.user(),
            recipient=LogicalAddress.pm(self.slug),
            project=self.slug,
            cause={"kind": "ui_composer"},
            priority=1,
            body={"text": "urgent question"},
        )
        tracker.pm_mailbox.enqueue(user_env, initial_state="accepted", now_ms=now_ms)

        t1 = time.monotonic()
        d.look(FakeChangeWaiter(), {}, {})
        self.assertLess(time.monotonic() - t1, 1.0)
        self.assertEqual(len(self.hc.sent), 1)
        self.assertIn("urgent question", self.hc.sent[0][1])
        self.assertEqual(d.delivered_offset(), 0)  # verifying review was NOT skipped

        # Now release verify -> next look approves demo-slow without waking PM again.
        release.set()
        self._look_and_settle_triage(d)
        self.assertEqual(len(self.hc.sent), 1)
        self.assertEqual(Ledger(self.ctx).load("demo-slow").raw["status"], "in_progress")

    def test_async_verify_race_worker_switches_to_blocked_never_clobbered(self) -> None:
        self._set_config({"delivery": {"coalesce_seconds": 0, "auto_triage_review": True}})
        task, wt, _sha = self._make_branch_task("demo-race", "feat/race", {"app.py": "def greet():\n    return 'hello'\n"})

        started = threading.Event()
        release = threading.Event()

        def _gated_verify(t: dict, *, worktree: str, timeout: float = 120.0):
            started.set()
            release.wait(timeout=5.0)
            return True, True, ""

        self.ctx.auto_triage_verify = _gated_verify
        d = Deliverer(self.ctx, self.repo, watchers=(), holds=(), settle=0)
        d.look(FakeChangeWaiter(), {}, {})
        self.assertTrue(started.wait(timeout=2.0))

        # Worker concurrently reports blocked BEFORE verify finishes!
        cur = Ledger(self.ctx).load("demo-race").raw
        cur["status"] = "blocked"
        Ledger(self.ctx).save(cur)
        Conversation(self.ctx, self.repo).record(
            "thread",
            task="demo-race",
            title="small fix",
            status="blocked",
            by="hc:t20",
            source="worker",
            wake=True,
            text="status=blocked; discovered production blocker",
        )
        release.set()
        # Wait for the background verify thread to finish, then run look.
        for job in list(d._triage_inflight.values()):
            job["done"].wait(timeout=2.0)

        d.look(FakeChangeWaiter(), {}, {})
        after = Ledger(self.ctx).load("demo-race").raw
        self.assertEqual(after["status"], "blocked")
        self.assertNotIn("land_approved", after)
        self.assertEqual(len(self.hc.sent), 1)
        self.assertIn("discovered production blocker", self.hc.sent[0][1])

        # Also test Landing.approve atomic check directly under stale status and stale commit.
        sup_ctx = make_ctx(
            self.base, pane="", hc=self.hc, tui=FakeTui(agents=[]),
            git=self.git, procs=self.procs, clock=self.clock,
        )
        sup_ctx.caller = Caller(sup_ctx)
        with self.assertRaises(Refused):
            Landing(sup_ctx).approve(
                ApproveRequest(
                    id="demo-race", auto_triage=True,
                    expected_status="review", expected_commit=_git(wt, "rev-parse", "HEAD"),
                ),
                principal=Principal.supervisor(self.slug),
            )

        # Restore status=review, advance branch HEAD -> expected_commit mismatch must refuse!
        old_head = _git(wt, "rev-parse", "HEAD")
        cur2 = Ledger(self.ctx).load("demo-race").raw
        cur2["status"] = "review"
        Ledger(self.ctx).save(cur2)
        (wt / "app.py").write_text("def greet():\n    return 'newer'\n", encoding="utf-8")
        _git(wt, "add", "app.py")
        _git(wt, "commit", "-q", "-m", "second commit")
        with self.assertRaises(Refused):
            Landing(sup_ctx).approve(
                ApproveRequest(
                    id="demo-race", auto_triage=True,
                    expected_status="review", expected_commit=old_head,
                ),
                principal=Principal.supervisor(self.slug),
            )
        self.assertEqual(Ledger(self.ctx).load("demo-race").raw["status"], "review")

    def test_helper_capacity_full_rollback_does_not_supersede_review_or_drop_notification(self) -> None:
        self._set_config({"delivery": {"coalesce_seconds": 0, "auto_triage_review": True}})
        self._set_verify("python3 -c 'exit(0)'\n")
        self.hc.terminals.pop("t20", None)  # worker offline -> helper executor
        self._make_branch_task("demo-cap", "feat/cap", {"app.py": "def greet():\n    return 'hello'\n"})

        def _cap_full_approve(task_id: str, **kw):
            sup_ctx = make_ctx(
                self.base, pane="", hc=self.hc, tui=FakeTui(agents=[]),
                git=self.git, procs=self.procs, clock=self.clock,
            )
            sup_ctx.caller = Caller(sup_ctx)
            landing = Landing(sup_ctx)

            def _raise_full(_fields, _done):
                raise CapacityFull("helper pool full")

            landing._start = _raise_full
            req = ApproveRequest(
                id=task_id,
                via=kw.get("via", "auto"),
                note=kw.get("note"),
                auto_triage=True,
                expected_status=kw.get("expected_status"),
                expected_commit=kw.get("expected_commit"),
            )
            return landing.approve(req, principal=kw["principal"])

        self.ctx.auto_triage_approve = _cap_full_approve
        d = Deliverer(self.ctx, self.repo, watchers=(), holds=(), settle=0)
        self._look_and_settle_triage(d)

        # Task must have rolled back cleanly to review, with NO auto_triage entry in conversation.jsonl,
        # and the original review notification MUST have been delivered to the PM (not dropped!).
        after = Ledger(self.ctx).load("demo-cap").raw
        self.assertEqual(after["status"], "review")
        self.assertNotIn("land_approved", after)
        conv_rows = [
            json.loads(line)
            for line in self.ctx.home.project(self.slug).conversation.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertEqual([r for r in conv_rows if r.get("auto_triage") is True], [])
        self.assertEqual(len(self.hc.sent), 1)
        self.assertIn("demo-cap", self.hc.sent[0][1])
        self.assertIn("fixed typo", self.hc.sent[0][1])

        # Defense-in-depth: even if a historical auto_triage line existed while task is still review,
        # pending_items() must NOT supersede the review report!
        events = [
            (0, {"type": "thread", "task": "demo-cap", "status": "review", "by": "hc:t20", "source": "worker", "wake": True, "text": "status=review; ready"}),
            (100, {"type": "thread", "task": "demo-cap", "status": "in_progress", "by": "pm.py", "source": "harness", "wake": False, "auto_triage": True, "text": "rolled back"}),
        ]
        _, kept = pending_items(events, {"hc:t7"}, {"demo-cap": {"id": "demo-cap", "status": "review"}}, 200)
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0]["event"]["status"], "review")

    def test_auto_triage_tightened_gates_verify_worktree_branch_only_tui_manual_and_rename(self) -> None:
        # 1. Missing verify file -> rejected by default (require_verify defaults to True).
        self._set_config({"delivery": {"coalesce_seconds": 0, "auto_triage_review": True}})
        self._make_branch_task("demo-noverify", "feat/noverify", {"app.py": "def greet():\n    return 'hello'\n"})
        d1 = Deliverer(self.ctx, self.repo, watchers=(), holds=(), settle=0)
        self._look_and_settle_triage(d1)
        self.assertEqual(len(self.hc.sent), 1)
        self.assertEqual(Ledger(self.ctx).load("demo-noverify").raw["status"], "review")

        # 2. Missing worktree or main checkout as worktree -> rejected without running verify on main!
        for case_name, wt_val in (("missing_wt", ""), ("main_checkout_wt", self.repo)):
            with self.subTest(case=case_name):
                self.setUp()
                self._set_config({"delivery": {"coalesce_seconds": 0, "auto_triage_review": True}})
                self._set_verify("python3 -c 'exit(0)'\n")
                self._make_branch_task("demo-wt", f"feat/{case_name}", {"app.py": "def greet():\n    return 'hello'\n"})
                t = Ledger(self.ctx).load("demo-wt").raw
                t["worktree"] = wt_val
                Ledger(self.ctx).save(t)
                d = Deliverer(self.ctx, self.repo, watchers=(), holds=(), settle=0)
                self._look_and_settle_triage(d)
                self.assertEqual(self.verify_calls, [], f"{case_name} must never run verify on main checkout")
                self.assertEqual(len(self.hc.sent), 1)
                self.assertEqual(Ledger(self.ctx).load("demo-wt").raw["status"], "review")

        # 3. Branch-only / do-not-merge-to-main instructions in brief file -> rejected!
        #    Standard boilerplate ("Red lines:\n- No git add -A, no push, no merge.") -> still allowed!
        self.setUp()
        self._set_config({"delivery": {"coalesce_seconds": 0, "auto_triage_review": True}})
        self._set_verify("python3 -c 'exit(0)'\n")
        brief_blocked = self.base / "brief-branch-only.md"
        brief_blocked.write_text(
            "Task: implement helper\n\n仅分支交付，不要合入 main，完成后报 review。\n\n"
            "Red lines:\n- No git add -A, no push, no merge.\n",
            encoding="utf-8",
        )
        self._make_branch_task(
            "demo-branchonly", "feat/branchonly", {"app.py": "def greet():\n    return 'hello'\n"},
            brief=str(brief_blocked),
        )
        d3 = Deliverer(self.ctx, self.repo, watchers=(), holds=(), settle=0)
        self._look_and_settle_triage(d3)
        self.assertEqual(len(self.hc.sent), 1)
        self.assertEqual(Ledger(self.ctx).load("demo-branchonly").raw["status"], "review")

        self.setUp()
        self._set_config({"delivery": {"coalesce_seconds": 0, "auto_triage_review": True}})
        self._set_verify("python3 -c 'exit(0)'\n")
        brief_normal = self.base / "brief-normal.md"
        brief_normal.write_text(
            "Task: fix greeting typo in app.py\n\n"
            "Investigation & working rules:\n- Stay within scope.\n\n"
            "Red lines:\n- No git add -A, no push, no merge.\n",
            encoding="utf-8",
        )
        self.assertNotIn("no merge", task_brief_body(str(brief_normal)).lower())
        self._make_branch_task(
            "demo-briefok", "feat/briefok", {"app.py": "def greet():\n    return 'hello'\n"},
            brief=str(brief_normal),
        )
        d3b = Deliverer(self.ctx, self.repo, watchers=(), holds=(), settle=0)
        self._look_and_settle_triage(d3b)
        self.assertEqual(self.hc.sent, [])
        self.assertEqual(Ledger(self.ctx).load("demo-briefok").raw["status"], "in_progress")

        # 4. Managed TUI registration / manual land executor -> rejected!
        self.setUp()
        self._set_config({"delivery": {"coalesce_seconds": 0, "auto_triage_review": True}})
        self._set_verify("python3 -c 'exit(0)'\n")
        self._make_branch_task("demo-manual", "feat/manual", {"app.py": "def greet():\n    return 'hello'\n"})
        # Remove app_pm registration & worker terminal -> executor would be "manual" -> Landing.approve must refuse!
        self.ctx.home.registration(self.slug).unlink()
        self.hc.terminals.pop("t20", None)
        sup_ctx = make_ctx(
            self.base, pane="", hc=self.hc, tui=FakeTui(agents=[]),
            git=self.git, procs=self.procs, clock=self.clock,
        )
        sup_ctx.caller = Caller(sup_ctx)
        with self.assertRaises(Refused):
            Landing(sup_ctx).approve(
                ApproveRequest(id="demo-manual", via="auto", auto_triage=True),
                principal=Principal.supervisor(self.slug),
            )
        # Managed TUI registration: _try_auto_triage must return False immediately.
        self.ctx.home.registration(self.slug).write_text(json.dumps({
            "name": f"pm-{self.slug}", "project": self.repo_path.name, "repo": self.repo,
            "runtime": "tui", "pane": "pane-1", "session": "sess-1", "agent": "claude",
        }))
        d_tui = Deliverer(self.ctx, self.repo, watchers=(), holds=(), settle=0)
        _, _, items = d_tui.pending_batch(settle=False)
        triaged, inflight, _ = d_tui._try_auto_triage(items, d_tui._effective_policy())
        self.assertFalse(triaged)
        self.assertEqual(inflight, set())

        # 5. Rename diff moving a CI workflow or UI file to a benign path -> rejected (checks BOTH old and new paths)!
        for rname, src_path, dst_path in (
            ("rename_ci", ".github/workflows/ci.yml", "notes/ci_backup.txt"),
            ("rename_ui", "style.css", "notes/style_backup.txt"),
        ):
            with self.subTest(case=rname):
                self.setUp()
                self._set_config({"delivery": {"coalesce_seconds": 0, "auto_triage_review": True}})
                self._set_verify("python3 -c 'exit(0)'\n")
                # Seed src_path on main first.
                seed = self.repo_path / src_path
                seed.parent.mkdir(parents=True, exist_ok=True)
                seed.write_text("name: ci\non: push\n", encoding="utf-8")
                _git(self.repo_path, "add", src_path)
                _git(self.repo_path, "commit", "-q", "-m", f"seed {src_path}")

                wt = self.base / "worktrees" / self.repo_path.name / rname
                wt.parent.mkdir(parents=True, exist_ok=True)
                _git(self.repo_path, "worktree", "add", str(wt), "-b", f"feat/{rname}", "main")
                dst = wt / dst_path
                dst.parent.mkdir(parents=True, exist_ok=True)
                _git(wt, "mv", src_path, dst_path)
                _git(wt, "commit", "-q", "-m", f"rename {src_path} to {dst_path}")
                sha = _git(wt, "rev-parse", "--short", "HEAD")

                diff = inspect_branch_diff(self.git, self.repo, f"feat/{rname}", "main", worktree=str(wt), require_worktree=True)
                self.assertIsNotNone(diff)
                assert diff is not None
                self.assertFalse(diff["small"], f"{rname} must not be classified small")

                Ledger(self.ctx).save({
                    "id": f"demo-{rname}", "title": "rename note", "project": self.repo_path.name,
                    "project_slug": self.slug, "repo": self.repo, "worktree": str(wt),
                    "branch": f"feat/{rname}", "base": "main", "status": "review", "commit": sha,
                    "owner": "pm", "pane": "hc:t20", "dispatched": True, "created": self.clock.now(), "log": [],
                })
                Conversation(self.ctx, self.repo).record(
                    "thread", task=f"demo-{rname}", title="rename note", status="review",
                    by="hc:t20", source="worker", wake=True, text="status=review; reorganized",
                )
                d_ren = Deliverer(self.ctx, self.repo, watchers=(), holds=(), settle=0)
                self._look_and_settle_triage(d_ren)
                self.assertEqual(len(self.hc.sent), 1)
                self.assertEqual(Ledger(self.ctx).load(f"demo-{rname}").raw["status"], "review")

    def test_auto_triage_rejects_branch_only_instructions_in_plan_or_outer_plan(self) -> None:
        plan_cases = [
            ("plan_zh", {"plan": [{"text": "仅分支交付，不要合入 main", "state": "todo", "anchor": "custom"}]}),
            ("outer_plan_en", {"outer_plan": [{"text": "keep on branch, do not merge", "state": "todo"}]}),
            ("plan_hold_zh", {"plan": [{"text": "挂分支待验收", "state": "todo"}]}),
        ]
        for cname, extra in plan_cases:
            with self.subTest(case=cname):
                self.setUp()
                self._set_config({"delivery": {"coalesce_seconds": 0, "auto_triage_review": True}})
                self._set_verify("python3 -c 'exit(0)'\n")
                self._make_branch_task(
                    f"demo-{cname}", f"feat/{cname}", {"app.py": "def greet():\n    return 'hello'\n"},
                    title="small fix", note="status=review; done", **extra,
                )
                d = Deliverer(self.ctx, self.repo, watchers=(), holds=(), settle=0)
                self._look_and_settle_triage(d)
                self.assertEqual(self.verify_calls, [], f"{cname} must be rejected before running verify")
                self.assertEqual(len(self.hc.sent), 1)
                self.assertEqual(Ledger(self.ctx).load(f"demo-{cname}").raw["status"], "review")

    def test_auto_triage_rejects_worktree_head_mismatch_and_unconditionally_requires_verify_checks(self) -> None:
        # 1. Worktree checked out on main (HEAD != branch commit SHA) -> rejected BEFORE running verify!
        self._set_config({"delivery": {"coalesce_seconds": 0, "auto_triage_review": True}})
        self._set_verify("python3 -c 'exit(0)'\n")
        _task, wt, _sha = self._make_branch_task(
            "demo-wthead", "feat/wthead", {"app.py": "def greet():\n    return 'hello'\n"},
        )
        _git(wt, "checkout", "--detach", "main")
        d1 = Deliverer(self.ctx, self.repo, watchers=(), holds=(), settle=0)
        self._look_and_settle_triage(d1)
        self.assertEqual(self.verify_calls, [], "must not run verify when worktree HEAD is on main")
        self.assertEqual(len(self.hc.sent), 1)
        self.assertEqual(Ledger(self.ctx).load("demo-wthead").raw["status"], "review")

        # 2. Missing verify commands -> rejected EVEN WHEN config sets require_verify=False!
        self.setUp()
        self._set_config({
            "delivery": {
                "coalesce_seconds": 0,
                "auto_triage_review": {"enabled": True, "require_verify": False},
            }
        })
        self._make_branch_task("demo-nocheck", "feat/nocheck", {"app.py": "def greet():\n    return 'hello'\n"})
        d2 = Deliverer(self.ctx, self.repo, watchers=(), holds=(), settle=0)
        self._look_and_settle_triage(d2)
        self.assertEqual(len(self.hc.sent), 1)
        self.assertEqual(Ledger(self.ctx).load("demo-nocheck").raw["status"], "review")

    def test_auto_triage_aborts_on_unresolvable_commit_sha_in_lock_and_after_verify(self) -> None:
        self._set_config({"delivery": {"coalesce_seconds": 0, "auto_triage_review": True}})
        _task, wt, _sha = self._make_branch_task(
            "demo-badsha", "feat/badsha", {"app.py": "def greet():\n    return 'hello'\n"},
        )
        valid_head = _git(wt, "rev-parse", "HEAD")

        # Direct locked check in Landing.approve: unresolvable task commit SHA must refuse (never reuse old commit!).
        cur = Ledger(self.ctx).load("demo-badsha").raw
        cur["commit"] = "deadbeef00001111"
        Ledger(self.ctx).save(cur)
        sup_ctx = make_ctx(
            self.base, pane="", hc=self.hc, tui=FakeTui(agents=[]),
            git=self.git, procs=self.procs, clock=self.clock,
        )
        sup_ctx.caller = Caller(sup_ctx)
        with self.assertRaises(Refused):
            Landing(sup_ctx).approve(
                ApproveRequest(
                    id="demo-badsha", auto_triage=True,
                    expected_status="review", expected_commit=valid_head,
                ),
                principal=Principal.supervisor(self.slug),
            )
        self.assertEqual(Ledger(self.ctx).load("demo-badsha").raw["status"], "review")
        self.assertNotIn("land_approved", Ledger(self.ctx).load("demo-badsha").raw)

        # Async verify race: task commit turns into an unresolvable SHA while verify is in flight -> falls back to PM!
        cur["commit"] = valid_head[:7]
        Ledger(self.ctx).save(cur)
        started = threading.Event()
        release = threading.Event()

        def _gated_verify(t: dict, *, worktree: str, timeout: float = 120.0):
            started.set()
            release.wait(timeout=5.0)
            return True, True, ""

        self.ctx.auto_triage_verify = _gated_verify
        d = Deliverer(self.ctx, self.repo, watchers=(), holds=(), settle=0)
        d.look(FakeChangeWaiter(), {}, {})
        self.assertTrue(started.wait(timeout=2.0))

        cur_mid = Ledger(self.ctx).load("demo-badsha").raw
        cur_mid["commit"] = "cafebabe99998888"
        Ledger(self.ctx).save(cur_mid)
        release.set()
        for job in list(d._triage_inflight.values()):
            job["done"].wait(timeout=2.0)

        d.look(FakeChangeWaiter(), {}, {})
        after = Ledger(self.ctx).load("demo-badsha").raw
        self.assertEqual(after["status"], "review")
        self.assertNotIn("land_approved", after)
        self.assertEqual(len(self.hc.sent), 1)
        self.assertIn("demo-badsha", self.hc.sent[0][1])

    def test_diff_policy_risk_helpers(self) -> None:
        self.assertEqual(risk_paths(["pmlib/events/deliver.py", "tests/test_auth.py"]), [])
        self.assertEqual(risk_paths(["pmlib/hooks.py", ".github/workflows/ci.yml"]), ["pmlib/hooks.py", ".github/workflows/ci.yml"])
        self.assertTrue(risk_text_reasons(["fix breaking API change"]))
        self.assertTrue(risk_text_reasons(["改动涉及权限需确认"]))
        self.assertEqual(risk_text_reasons(["fix typo in docstring"]), [])
        self.assertEqual(risk_text_reasons(["status=done; no blockers", "status=done; 无阻塞"]), [])
        self.assertTrue(risk_text_reasons(["status=done; 1. 阻塞问题：权限绕过"]))


if __name__ == "__main__":
    unittest.main()
