"""Durable timers (`pm.py timer`, `project.timers`) and their delivery by the project's deliverer (Always-On PM P1).

Every test runs in its own temporary ledger with a fake clock; the race tests use real threads and real processes on
a temporary SQLite table and mailbox, and nothing here touches a real ledger, hc or terminal.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime
import io
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import sqlite3
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

SCRIPTS = Path(__file__).resolve().parent.parent / "src"
TESTS_DIR = Path(__file__).resolve().parent
for _p in (SCRIPTS, TESTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

if "pmlib.context" not in sys.modules:
    _saved_pm_home = os.environ.get("PM_HOME")
    os.environ["PM_HOME"] = str(Path(tempfile.gettempdir()) / "pm-home-for-test-timers")
    try:
        import pmlib.context  # noqa: F401, E402
    finally:
        if _saved_pm_home is None:
            os.environ.pop("PM_HOME", None)
        else:
            os.environ["PM_HOME"] = _saved_pm_home

from fakes import FakeClock, FakeTui, make_ctx  # noqa: E402
from pmlib import hooks  # noqa: E402
from pmlib.caller import Caller  # noqa: E402
from pmlib.commands import events as events_cmds  # noqa: E402
from pmlib.commands import timers as timers_cmd  # noqa: E402
from pmlib.context import StdOutput  # noqa: E402
from pmlib.errors import NotFound, Refused  # noqa: E402
from pmlib.events.deliverer import Deliverer  # noqa: E402
from pmlib.gitrepo import GitRepo  # noqa: E402
from pmlib.home import project_slug  # noqa: E402
from pmlib.ledger.ledger import Ledger  # noqa: E402
from pmlib.manager.foreground import ForegroundSeat  # noqa: E402
from pmlib.messaging.mailbox import MailboxStore  # noqa: E402
from pmlib.project import timers as timers_mod  # noqa: E402
from pmlib.project.project import pm_name  # noqa: E402
from pmlib.project.timers import (  # noqa: E402
    Timers,
    enqueue_timer_event,
    idempotency_key,
    parse_at,
    parse_duration,
    plan_fire,
)
from test_deliverer import _EventsFakeHc, _MarkFakeProcs  # noqa: E402

SLUG = "project-a"
MIN = 60_000
HOUR = 3_600_000


class Crash(BaseException):
    """A process dying in the middle of a fire (not an error the timer code handles)."""


def _mailbox(ctx, slug=SLUG) -> MailboxStore:
    return MailboxStore(ctx.home.project(slug).pm_mailbox, clock=ctx.clock)


def _timer_items(mailbox: MailboxStore, states=None) -> list:
    return [it for it in mailbox.active_items(states) if it.envelope.kind == "event.timer"]


def _all_timer_envelopes(mailbox: MailboxStore) -> list[dict]:
    """Every `event.timer` ever enqueued, from the mailbox's own journal (whatever state each reached)."""
    out = []
    for seg in sorted(mailbox.root.glob("*.jsonl")):
        for line in seg.read_text().splitlines():
            rec = json.loads(line)
            if rec.get("rec") == "enq" and rec["env"]["kind"] == "event.timer":
                out.append(rec["env"])
    return out


class StoreBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="pm-timers-")
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name).resolve()
        self.clock = FakeClock(datetime.datetime(2026, 12, 5, 9, 0, 0))
        self.ctx = make_ctx(self.base, clock=self.clock)
        self.ctx.home.project(SLUG).ensure()
        self.timers = Timers(self.ctx, SLUG)
        self.mailbox = _mailbox(self.ctx)

    def now(self) -> int:
        return int(self.clock.time() * 1000)

    def emit(self, row, occ, missed):
        enqueue_timer_event(self.ctx, self.mailbox, SLUG, row, occ, missed, now_ms=self.now())


class Parsing(unittest.TestCase):
    def test_durations(self):
        self.assertEqual(parse_duration("90s"), 90)
        self.assertEqual(parse_duration("15m"), 900)
        self.assertEqual(parse_duration("1h30m"), 5400)
        self.assertEqual(parse_duration("2d"), 172800)
        self.assertEqual(parse_duration("1w"), 604800)
        self.assertEqual(parse_duration("45"), 45)
        for bad in ("", "5x", "m15", "1h 3", "1.5h", "15m later"):
            with self.subTest(bad=bad), self.assertRaises(Refused):
                parse_duration(bad)

    def test_times(self):
        local = datetime.datetime(2026, 12, 6, 9, 0).timestamp() * 1000
        self.assertEqual(parse_at("2026-12-06T09:00"), int(local))
        self.assertEqual(parse_at("2026-12-06T01:00Z"), int(datetime.datetime(2026, 12, 6, 1, tzinfo=datetime.timezone.utc).timestamp() * 1000))
        self.assertEqual(parse_at("2026-12-06T09:00+08:00"), parse_at("2026-12-06T01:00Z"))
        with self.assertRaises(Refused):
            parse_at("tomorrow")

    def test_a_schedule_fires_its_latest_occurrence_on_its_own_grid(self):
        row = {"kind": "schedule", "due_ms": 1_000_000, "interval_ms": HOUR}
        self.assertEqual(plan_fire(row, 1_000_000), (1_000_000, 0, 1_000_000 + HOUR))
        self.assertEqual(plan_fire(row, 1_000_000 + HOUR - 1), (1_000_000, 0, 1_000_000 + HOUR))
        # late by 5.5 intervals: the 5th later occurrence is the one sent, 5 are counted as missed, the grid holds
        self.assertEqual(plan_fire(row, 1_000_000 + 5 * HOUR + HOUR // 2),
                         (1_000_000 + 5 * HOUR, 5, 1_000_000 + 6 * HOUR))
        self.assertEqual(plan_fire({"kind": "follow_up", "due_ms": 7, "interval_ms": None}, 99), (7, 0, None))


class Store(StoreBase):
    def test_set_validates_and_lists_only_armed_by_default(self):
        for kwargs, msg in (
            ({"due_ms": self.now() + MIN, "note": "  "}, "--note"),
            ({"due_ms": self.now() - 10 * MIN, "note": "x"}, "in the past"),
            ({"due_ms": self.now() + 500 * 86400_000, "note": "x"}, "days ahead"),
            ({"due_ms": self.now() + MIN, "note": "x", "interval_s": 30}, "at least 60s"),
            ({"due_ms": self.now() + MIN, "note": "x" * 1001}, "longer than"),
        ):
            with self.subTest(msg=msg), self.assertRaisesRegex(Refused, msg):
                self.timers.set(**kwargs)
        a = self.timers.set(due_ms=self.now() + 15 * MIN, note="check task-1", context={"task": "task-1"})
        b = self.timers.set(due_ms=self.now() + HOUR, note="daily", interval_s=86400)
        self.assertRegex(a["id"], r"^tm-[a-f0-9]{10}$")
        self.assertEqual((a["kind"], b["kind"]), ("follow_up", "schedule"))
        self.assertEqual(a["context"], {"task": "task-1"})
        self.assertEqual([r["id"] for r in self.timers.list()], [a["id"], b["id"]])
        self.timers.cancel(a["id"])
        self.assertEqual([r["id"] for r in self.timers.list()], [b["id"]])
        self.assertEqual({r["state"] for r in self.timers.list(include_done=True)}, {"armed", "cancelled"})

    def test_the_number_of_armed_timers_is_bounded(self):
        with mock.patch.object(timers_mod, "MAX_ARMED", 2):
            self.timers.set(due_ms=self.now() + MIN, note="1")
            self.timers.set(due_ms=self.now() + MIN, note="2")
            with self.assertRaisesRegex(Refused, "already has 2 armed"):
                self.timers.set(due_ms=self.now() + MIN, note="3")

    def test_reading_a_project_without_timers_creates_nothing(self):
        other = Timers(self.ctx, "project-b")
        self.assertEqual(other.list(), [])
        self.assertIsNone(other.next_due_ms())
        self.assertIsNone(other.wait_seconds())
        self.assertEqual(other.fire_due(self.emit), [])
        self.assertFalse(other.path.exists())
        with self.assertRaises(Refused):
            Timers(self.ctx, "../project-a")

    def test_a_follow_up_fires_once_with_its_pointers_and_is_marked_fired(self):
        t = self.timers.set(due_ms=self.now() + 15 * MIN, note="has task-1 reported?",
                            context={"task": "task-1", "conversation_offset": 42}, owner="pm")
        self.assertEqual(self.timers.fire_due(self.emit), [])            # not yet due
        self.clock.advance(15 * 60)
        fired, = self.timers.fire_due(self.emit)
        self.assertEqual(fired["occurrence_ms"], t["due_ms"])
        self.assertEqual(self.timers.fire_due(self.emit), [])            # never twice
        row = self.timers.get(t["id"])
        self.assertEqual((row["state"], row["fired_count"], row["fired_through_ms"]), ("fired", 1, t["due_ms"]))
        item, = _timer_items(self.mailbox)
        env = item.envelope
        self.assertEqual(env.idempotency_key, f"timer:{SLUG}:{t['id']}:{t['due_ms']}")
        self.assertEqual(env.recipient.to_uri(), f"pm://{SLUG}")
        self.assertEqual(env.body["timer_id"], t["id"])
        self.assertEqual(env.body["reason"], "has task-1 reported?")
        self.assertEqual(env.body["context"], {"task": "task-1", "conversation_offset": 42})
        self.assertNotIn("task_id", env.body)  # the router must not drop it as `moved_on` when the task moves on
        self.assertIn(f"Timer {t['id']} is due", env.body["text"])
        self.assertIn("task=task-1", env.body["text"])
        self.assertIsNone(self.timers.next_due_ms())

    def test_a_schedule_is_late_by_hours_sends_one_event_and_keeps_its_grid(self):
        t = self.timers.set(due_ms=self.now() + HOUR, note="hourly sweep", interval_s=3600)
        self.clock.advance(5.5 * 3600)                                   # the machine slept through 5 occurrences
        fired, = self.timers.fire_due(self.emit)
        self.assertEqual((fired["missed"], fired["occurrence_ms"]), (4, t["due_ms"] + 4 * HOUR))
        row = self.timers.get(t["id"])
        self.assertEqual((row["state"], row["due_ms"], row["missed_total"]), ("armed", t["due_ms"] + 5 * HOUR, 4))
        self.assertEqual(row["due_ms"] % HOUR, t["due_ms"] % HOUR)        # no drift: still on the hour grid
        item, = _timer_items(self.mailbox)
        self.assertEqual(item.envelope.body["missed"], 4)
        self.assertIn("missed=4", item.envelope.body["text"])

    def test_an_undelivered_fire_is_folded_into_the_next_instead_of_piling_up(self):
        t = self.timers.set(due_ms=self.now() + HOUR, note="hourly", interval_s=3600)
        for _ in range(3):                                               # the PM stays busy for three hours
            self.clock.advance(3600)
            self.timers.fire_due(self.emit)
        waiting = _timer_items(self.mailbox, ("accepted", "queued"))
        self.assertEqual(len(waiting), 1)
        self.assertEqual(waiting[0].envelope.body["coalesced"], 2)
        envs = _all_timer_envelopes(self.mailbox)
        self.assertEqual(len(envs), 3)
        for env in envs[:-1]:
            item = self.mailbox.get(env["env_id"])
            self.assertEqual((item.state, item.hold_reason), ("superseded", "timer_coalesced"))
        self.assertEqual(waiting[0].envelope.env_id, envs[-1]["env_id"])
        self.assertEqual(self.timers.get(t["id"])["fired_count"], 3)

    def test_a_fire_already_being_typed_is_left_alone(self):
        self.timers.set(due_ms=self.now() + HOUR, note="hourly", interval_s=3600)
        self.clock.advance(3600)
        self.timers.fire_due(self.emit)
        first, = _timer_items(self.mailbox)
        self.mailbox.record_intent(first.envelope.env_id, pre_turn=1, pre_status_ms=self.now(), now_ms=self.now())
        self.clock.advance(3600)
        self.timers.fire_due(self.emit)
        self.assertEqual(self.mailbox.get(first.envelope.env_id).state, "accepted")
        self.assertEqual(len(_timer_items(self.mailbox, ("accepted",))), 2)

    def test_a_crash_between_enqueue_and_commit_fires_the_same_occurrence_exactly_once(self):
        t = self.timers.set(due_ms=self.now() + MIN, note="x")
        self.clock.advance(60)

        def crash_after_enqueue(row, occ, missed):
            self.emit(row, occ, missed)
            raise Crash()

        with self.assertRaises(Crash):
            self.timers.fire_due(crash_after_enqueue)
        row = self.timers.get(t["id"])                                   # the state was committed before the send
        self.assertEqual((row["state"], row["pending_ms"], row["fired_count"]), ("fired", t["due_ms"], 1))
        restarted = Timers(make_ctx(self.base, clock=self.clock), SLUG)  # a new deliverer process
        fired, = restarted.fire_due(self.emit)                           # it only finishes the pending send
        self.assertEqual(fired["id"], t["id"])
        self.assertEqual(len(_all_timer_envelopes(self.mailbox)), 1)    # the mailbox answered with what it held
        row = restarted.get(t["id"])
        self.assertEqual((row["state"], row["pending_ms"], row["fired_count"]), ("fired", None, 1))
        self.assertEqual(restarted.fire_due(self.emit), [])

    def test_a_crash_before_the_send_leaves_the_occurrence_pending_and_it_is_sent_once(self):
        t = self.timers.set(due_ms=self.now() + MIN, note="x")
        self.clock.advance(60)

        def crash_before_enqueue(row, occ, missed):
            raise Crash()

        with self.assertRaises(Crash):
            self.timers.fire_due(crash_before_enqueue)
        self.assertEqual(_all_timer_envelopes(self.mailbox), [])
        self.assertEqual(self.timers.next_due_ms(), 0)                   # a pending send is due at once
        fired, = self.timers.fire_due(self.emit)
        self.assertEqual(fired["occurrence_ms"], t["due_ms"])
        self.assertEqual(len(_all_timer_envelopes(self.mailbox)), 1)

    def test_a_schedule_crash_restarted_one_interval_later_counts_two_occurrences(self):
        t = self.timers.set(due_ms=self.now(), note="x", interval_s=60)

        def crash_after_enqueue(row, occ, missed):
            self.emit(row, occ, missed)
            raise Crash()

        with self.assertRaises(Crash):
            self.timers.fire_due(crash_after_enqueue)
        # T0+60: one more is due (2 in all); T0+210: T0+180 is due and T0+120 was missed (4 in all)
        for later, total in ((60, 2), (150, 4)):
            with self.subTest(later=later):
                self.clock.advance(later)
                self.timers.fire_due(self.emit)
                item, = _timer_items(self.mailbox, ("accepted",))
                body = item.envelope.body
                self.assertEqual(1 + body["coalesced"] + body["missed"], total, body)
        self.assertEqual(self.timers.get(t["id"])["fired_count"], 3)

    def test_a_failing_mailbox_is_retried_with_backoff_then_the_timer_fails(self):
        t = self.timers.set(due_ms=self.now() + MIN, note="x")
        self.clock.advance(60)
        calls = []

        def broken(row, occ, missed):
            calls.append(occ)
            raise OSError("disk full")

        self.timers.fire_due(broken)
        row = self.timers.get(t["id"])
        self.assertEqual((row["state"], row["attempts"], row["pending_ms"]), ("fired", 1, t["due_ms"]))
        self.assertIn("disk full", row["last_error"])
        self.assertEqual(self.timers.next_due_ms(), self.now() + 30_000)
        self.timers.fire_due(broken)                                     # still backing off
        self.assertEqual(len(calls), 1)
        self.clock.advance(30)
        self.timers.fire_due(broken)
        self.clock.advance(60)
        self.timers.fire_due(broken)
        self.assertEqual(len(calls), 3)
        self.assertEqual(self.timers.get(t["id"])["state"], "failed")
        self.assertIsNone(self.timers.next_due_ms())

    def test_cancel_withdraws_an_unsent_fire_and_refuses_a_delivered_or_claimed_one(self):
        t = self.timers.set(due_ms=self.now() + MIN, note="x")
        self.clock.advance(60)
        self.timers.fire_due(self.emit)
        item, = _timer_items(self.mailbox)
        out = self.timers.cancel(t["id"])                                # fired but not yet sent: withdrawn
        self.assertEqual((out["state"], out["withdrawn"]), ("cancelled", 1))
        self.assertEqual(self.mailbox.get(item.envelope.env_id).state, "superseded")
        with self.assertRaisesRegex(Refused, "already cancelled"):
            self.timers.cancel(t["id"])

        claimed = self.timers.set(due_ms=self.now() + MIN, note="being typed")
        self.clock.advance(60)
        self.timers.fire_due(self.emit)
        item = next(it for it in _timer_items(self.mailbox) if it.envelope.body["timer_id"] == claimed["id"])
        self.mailbox.record_intent(item.envelope.env_id, pre_turn=1, pre_status_ms=self.now())
        with self.assertRaisesRegex(Refused, "being delivered"):
            self.timers.cancel(claimed["id"])
        self.assertEqual(self.mailbox.get(item.envelope.env_id).state, "accepted")   # the sender keeps it
        self.assertEqual(self.timers.get(claimed["id"])["state"], "fired")

        delivered = self.timers.set(due_ms=self.now() + MIN, note="read")
        self.clock.advance(60)
        self.timers.fire_due(self.emit)
        item = next(it for it in _timer_items(self.mailbox) if it.envelope.body["timer_id"] == delivered["id"])
        self.mailbox.transition(item.envelope.env_id, "typed")
        self.mailbox.transition(item.envelope.env_id, "answered")
        with self.assertRaisesRegex(Refused, "already fired"):
            self.timers.cancel(delivered["id"])

    def test_a_cancelled_schedule_withdraws_its_unsent_fires_and_counts_the_ones_on_their_way(self):
        t = self.timers.set(due_ms=self.now() + HOUR, note="x", interval_s=3600)
        self.clock.advance(3600)
        self.timers.fire_due(self.emit)
        first, = _timer_items(self.mailbox)
        self.mailbox.record_intent(first.envelope.env_id, pre_turn=1, pre_status_ms=self.now())
        self.clock.advance(3600)
        self.timers.fire_due(self.emit)
        out = self.timers.cancel(t["id"])
        self.assertEqual((out["state"], out["withdrawn"], out["in_flight"]), ("cancelled", 1, 1))
        self.assertEqual([it.envelope.env_id for it in _timer_items(self.mailbox, ("accepted",))],
                         [first.envelope.env_id])

    def test_cancel_refuses_what_belongs_elsewhere_or_to_another_owner(self):
        t = self.timers.set(due_ms=self.now() + MIN, note="x", owner="pm")
        with self.assertRaisesRegex(Refused, "belongs to pm"):
            self.timers.cancel(t["id"], owner="task:task-1")
        mine = self.timers.set(due_ms=self.now() + MIN, note="x", owner="task:task-1")
        self.assertEqual(self.timers.cancel(mine["id"], owner="task:task-1")["state"], "cancelled")
        with self.assertRaises(NotFound):
            self.timers.cancel("tm-0000000000")
        with self.assertRaises(Refused):
            self.timers.cancel("../../etc")
        with self.assertRaises(NotFound):
            Timers(self.ctx, "project-b").cancel(t["id"])               # another project's table: not there

    def test_a_table_copied_into_another_project_is_not_fired_there(self):
        t = self.timers.set(due_ms=self.now() + MIN, note="x")
        other = Timers(self.ctx, "project-b")
        other.files.root.mkdir(parents=True, exist_ok=True)
        shutil.copy(self.timers.path, other.path)
        self.clock.advance(60)
        self.assertEqual(other.fire_due(self.emit), [])
        self.assertEqual(other.list(), [])
        self.assertIsNone(other.get(t["id"]))
        with self.assertRaises(NotFound):
            other.cancel(t["id"])

    def test_wait_is_until_the_next_due_but_at_most_a_minute(self):
        self.assertIsNone(self.timers.wait_seconds())
        self.timers.set(due_ms=self.now() + 20_000, note="soon")
        self.assertAlmostEqual(self.timers.wait_seconds(), 20.0)
        self.timers.set(due_ms=self.now() + 10_000, note="sooner")
        self.assertAlmostEqual(self.timers.wait_seconds(), 10.0)
        later = Timers(make_ctx(self.base / "b", clock=self.clock), SLUG)
        later.files.root.mkdir(parents=True, exist_ok=True)
        later.set(due_ms=self.now() + 3 * HOUR, note="later")
        self.assertEqual(later.wait_seconds(), timers_mod.RECHECK_S)
        self.clock.advance(30)
        self.assertEqual(self.timers.wait_seconds(), 0.0)


class Races(StoreBase):
    """Real threads on one SQLite table: the lock decides, never a guess."""

    def test_two_deliverers_firing_at_once_send_one_event(self):
        t = self.timers.set(due_ms=self.now() + MIN, note="x")
        self.clock.advance(60)
        started = threading.Barrier(2)
        results = []

        def deliverer():
            ctx = make_ctx(self.base, clock=self.clock)
            mailbox = _mailbox(ctx)

            def slow_emit(row, occ, missed):
                time.sleep(0.2)                                          # hold the row's lock a while
                enqueue_timer_event(ctx, mailbox, SLUG, row, occ, missed, now_ms=self.now())

            started.wait()
            results.append(Timers(ctx, SLUG).fire_due(slow_emit))

        threads = [threading.Thread(target=deliverer) for _ in range(2)]
        for th in threads:
            th.start()
        for th in threads:
            th.join(10)
        self.assertEqual(sorted(len(r) for r in results), [0, 1])
        self.assertEqual(len(_all_timer_envelopes(self.mailbox)), 1)
        self.assertEqual(self.timers.get(t["id"])["fired_count"], 1)

    def test_a_cancel_during_a_fire_waits_for_it_then_withdraws_the_unsent_event(self):
        t = self.timers.set(due_ms=self.now() + MIN, note="x")
        self.clock.advance(60)
        in_emit, release = threading.Event(), threading.Event()
        outcome = {}

        def emit(row, occ, missed):
            in_emit.set()
            release.wait(5)
            self.emit(row, occ, missed)

        fire = threading.Thread(target=lambda: self.timers.fire_due(emit))
        fire.start()
        self.assertTrue(in_emit.wait(5))

        def cancel():
            try:
                outcome["row"] = Timers(make_ctx(self.base, clock=self.clock), SLUG).cancel(t["id"])
            except Refused as err:
                outcome["refused"] = str(err)

        canceller = threading.Thread(target=cancel)
        canceller.start()
        time.sleep(0.2)
        self.assertNotIn("row", outcome)                                 # it waits for the fire's transaction
        release.set()
        fire.join(5)
        canceller.join(5)
        self.assertEqual(outcome.get("row", {}).get("withdrawn"), 1, outcome)
        env, = _all_timer_envelopes(self.mailbox)
        self.assertEqual(self.mailbox.get(env["env_id"]).state, "superseded")
        self.assertEqual(self.timers.fire_due(self.emit), [])            # and no deliverer brings it back

    def test_a_fold_never_takes_an_occurrence_a_sender_claims_meanwhile(self):
        """A sender claiming the older fire races the fold of the next: whichever lock wins, the old one is either
        claimed and kept, or unclaimed and superseded, and the new envelope counts exactly the ones it replaced."""
        outcomes = set()
        for round_ in range(25):
            ctx = make_ctx(self.base / f"r{round_}", clock=self.clock)
            ctx.home.project(SLUG).ensure()
            timers, mailbox = Timers(ctx, SLUG), _mailbox(ctx)
            timers.set(due_ms=self.now(), note="x", interval_s=60)
            emit = lambda row, occ, missed: enqueue_timer_event(ctx, mailbox, SLUG, row, occ, missed,
                                                                now_ms=self.now())
            timers.fire_due(emit)
            old, = _timer_items(mailbox)
            self.clock.advance(60)
            go = threading.Barrier(2)

            def claim(delay=(round_ % 5) * 0.01):  # staggered: some rounds the claim lands first, some the fold
                go.wait()
                time.sleep(delay)
                with contextlib.suppress(KeyError):
                    mailbox.record_intent(old.envelope.env_id, pre_turn=1, pre_status_ms=self.now())

            th = threading.Thread(target=claim)
            th.start()
            go.wait()
            timers.fire_due(emit)
            th.join(5)
            after = mailbox.get(old.envelope.env_id)
            outcomes.add(after.state)
            new = next(it for it in _timer_items(mailbox, ("accepted",)) if it.envelope.env_id != old.envelope.env_id)
            if after.state == "superseded":
                self.assertEqual(new.envelope.body["coalesced"], 1)
            else:
                self.assertEqual((after.state, after.intent is not None), ("accepted", True))
                self.assertEqual(new.envelope.body["coalesced"], 0)
        self.assertEqual(outcomes, {"accepted", "superseded"})              # both orders were exercised

    def test_a_failed_append_of_the_new_fire_supersedes_nothing(self):
        self.timers.set(due_ms=self.now(), note="x", interval_s=60)
        self.timers.fire_due(self.emit)
        old, = _timer_items(self.mailbox)
        self.clock.advance(60)
        real = MailboxStore._append_record_unlocked

        def fail_on_enqueue(store, snap, rec):
            if rec.get("rec") == "enq":
                raise OSError("disk full")
            return real(store, snap, rec)

        with mock.patch.object(MailboxStore, "_append_record_unlocked", fail_on_enqueue):
            self.timers.fire_due(self.emit)
        self.assertEqual(self.mailbox.get(old.envelope.env_id).state, "accepted")   # the older fire is not lost
        self.clock.advance(30)                                                   # the retry after the backoff
        self.timers.fire_due(self.emit)
        new, = _timer_items(self.mailbox, ("accepted",))
        self.assertEqual(new.envelope.body["coalesced"], 1)
        self.assertEqual(self.mailbox.get(old.envelope.env_id).state, "superseded")

    def test_a_cancel_that_wins_sends_nothing(self):
        t = self.timers.set(due_ms=self.now() + MIN, note="x")
        self.clock.advance(60)
        self.timers.cancel(t["id"])
        self.assertEqual(self.timers.fire_due(self.emit), [])
        self.assertEqual(_all_timer_envelopes(self.mailbox), [])

    def test_a_cancel_of_a_schedule_between_fires_stops_the_next(self):
        t = self.timers.set(due_ms=self.now() + HOUR, note="x", interval_s=3600)
        self.clock.advance(3600)
        self.assertEqual(len(self.timers.fire_due(self.emit)), 1)
        self.timers.cancel(t["id"])
        self.clock.advance(3600)
        self.assertEqual(self.timers.fire_due(self.emit), [])
        self.assertEqual(len(_all_timer_envelopes(self.mailbox)), 1)


def _race_proc(base: str, now: float, go, out):
    """One real process firing the table (spawned: a fresh interpreter, its own SQLite connection and locks)."""
    sys.path[:0] = [str(SCRIPTS), str(TESTS_DIR)]
    from fakes import FakeClock as _Clock, make_ctx as _make_ctx
    from pmlib.messaging.mailbox import MailboxStore as _Mailbox
    from pmlib.project.timers import Timers as _Timers, enqueue_timer_event as _enqueue

    clock = _Clock(datetime.datetime.fromtimestamp(now))
    ctx = _make_ctx(base, clock=clock)
    mailbox = _Mailbox(ctx.home.project(SLUG).pm_mailbox, clock=clock)
    go.wait(10)
    fired = _Timers(ctx, SLUG).fire_due(
        lambda row, occ, missed: _enqueue(ctx, mailbox, SLUG, row, occ, missed, now_ms=int(now * 1000)))
    out.put([r["id"] for r in fired])


class ProcessRace(StoreBase):
    def test_four_processes_fire_twenty_timers_each_exactly_once(self):
        ids = {self.timers.set(due_ms=self.now() + MIN, note=f"n{i}")["id"] for i in range(20)}
        self.clock.advance(60)
        mp = multiprocessing.get_context("spawn")
        go, out = mp.Event(), mp.Queue()
        procs = [mp.Process(target=_race_proc, args=(str(self.base), self.clock.time(), go, out)) for _ in range(4)]
        for p in procs:
            p.start()
        go.set()
        fired = [out.get(timeout=60) for _ in procs]
        for p in procs:
            p.join(30)
        flat = [i for part in fired for i in part]
        self.assertEqual(sorted(flat), sorted(ids))                     # each one by exactly one process
        envs = _all_timer_envelopes(self.mailbox)
        self.assertEqual(len(envs), 20)
        self.assertEqual(len({e["idempotency_key"] for e in envs}), 20)
        self.assertEqual({r["state"] for r in self.timers.list(include_done=True)}, {"fired"})


class _FakeCaller:
    def __init__(self, *, pm=None, task=None, broken=False):
        self._pm, self._task, self._broken = pm, task, broken

    def own_pm_record(self, cwd=None):
        if self._broken:
            raise OSError("herdr sessions unreadable")
        return {"slug": self._pm, "name": f"pm-{self._pm}", "repo": "x"} if self._pm else None

    @property
    def own_task(self):
        return self._task


class Cli(StoreBase):
    def setUp(self):
        super().setUp()
        self.ctx.home.project("project-b").ensure()
        ledger = Ledger(self.ctx)
        for tid, proj in (("task-1", SLUG), ("task-3", SLUG), ("task-2", "project-b")):
            ledger.save({"id": tid, "title": "t", "project": proj, "status": "in_progress", "log": [],
                         "repo": str(self.base / proj)})

    def run_cmd(self, caller=None, pane="hc:t9", **kw):
        ctx = make_ctx(self.base, clock=self.clock, out=StdOutput(), pane=pane if caller else "")
        ctx.caller = caller or _FakeCaller()
        ns = {"project": None, "repo": ".", "json": True, "in_": None, "at": None, "every": None, "task": None,
              "note": None, "all": False, "id": None, **kw}
        out = io.StringIO()
        code = 0
        with contextlib.redirect_stdout(out):
            try:
                timers_cmd.cmd_timer(argparse.Namespace(**ns), ctx=ctx)
            except SystemExit as err:
                code = err.code if isinstance(err.code, int) else 1
                out.write(str(err.code if not isinstance(err.code, int) else ""))
        return code, out.getvalue()

    def test_a_pm_sets_lists_and_cancels_any_timer_of_its_project(self):
        pm = _FakeCaller(pm=SLUG)
        code, out = self.run_cmd(pm, timer_cmd="set", in_="15m", note="has task-1 reported?", task="task-1")
        self.assertEqual(code, 0, out)
        rec = json.loads(out)
        # --task points the timer at a task; the owner is who set it, never the task named
        self.assertEqual((rec["project"], rec["owner"], rec["context"]["task"]), (SLUG, "pm", "task-1"))
        self.assertEqual(rec["due_ms"], self.now() + 15 * MIN)
        self.assertTrue(self.ctx.home.deliver_wake(SLUG).exists())       # the running deliverer re-reads its wait
        code, out = self.run_cmd(_FakeCaller(task={"id": "task-3", "project": SLUG}), timer_cmd="set", in_="1h",
                                 note="worker's")
        theirs = json.loads(out)
        code, out = self.run_cmd(pm, timer_cmd="ls")
        self.assertEqual(len(json.loads(out)["timers"]), 2)
        for t in (rec, theirs):
            code, out = self.run_cmd(pm, timer_cmd="cancel", id=t["id"])
            self.assertEqual(json.loads(out)["state"], "cancelled", out)

    def test_a_worker_acts_only_on_its_own_timers_and_task(self):
        worker = _FakeCaller(task={"id": "task-1", "project": SLUG})
        other = _FakeCaller(task={"id": "task-3", "project": SLUG})
        code, out = self.run_cmd(worker, timer_cmd="set", in_="1m", note="x")
        mine = json.loads(out)
        self.assertEqual((mine["owner"], mine["context"]["task"]), ("task:task-1", "task-1"))
        code, out = self.run_cmd(worker, timer_cmd="set", in_="1m", note="x", task="task-3")
        self.assertEqual(code, 1)                                       # no owner forged through --task
        self.assertIn("its own task (task-1)", out)
        pm_timer = Timers(self.ctx, SLUG).set(due_ms=self.now() + MIN, note="pm's", owner="pm")
        code, out = self.run_cmd(other, timer_cmd="set", in_="1m", note="theirs")
        theirs = json.loads(out)
        for t in (pm_timer, theirs):
            code, out = self.run_cmd(worker, timer_cmd="cancel", id=t["id"])
            self.assertEqual(code, 1, out)
            self.assertIn("only its owner or the PM", out)
            self.assertEqual(Timers(self.ctx, SLUG).get(t["id"])["state"], "armed")
        code, out = self.run_cmd(worker, timer_cmd="cancel", id=mine["id"])
        self.assertEqual(json.loads(out)["state"], "cancelled")

    def test_a_worker_or_pm_cannot_reach_into_another_project(self):
        worker = _FakeCaller(task={"id": "task-1", "project": SLUG})
        code, out = self.run_cmd(worker, timer_cmd="set", in_="1m", note="x", project="project-b")
        self.assertEqual(code, 1)
        self.assertIn("cannot touch the timers of project project-b", out)
        code, out = self.run_cmd(_FakeCaller(pm=SLUG), timer_cmd="set", in_="1m", note="x", task="task-2")
        self.assertEqual(code, 1)
        self.assertIn("not in project project-a", out)
        b = Timers(self.ctx, "project-b").set(due_ms=self.now() + MIN, note="b's")
        for caller in (worker, _FakeCaller(pm=SLUG)):
            code, out = self.run_cmd(caller, timer_cmd="cancel", id=b["id"], project="project-b")
            self.assertEqual(code, 1)
            code, out = self.run_cmd(caller, timer_cmd="cancel", id=b["id"])
            self.assertEqual(code, 1)                                   # not in its own project's table
            code, out = self.run_cmd(caller, timer_cmd="ls", project="project-b")
            self.assertEqual(code, 1)
        self.assertEqual(Timers(self.ctx, "project-b").get(b["id"])["state"], "armed")

    def test_an_unknown_or_unreadable_identity_is_refused(self):
        b = Timers(self.ctx, "project-b").set(due_ms=self.now() + MIN, note="b's")
        for caller, msg in ((_FakeCaller(broken=True), "cannot tell whose terminal"),
                            (_FakeCaller(), "neither a project's PM nor a task's worker")):
            for kw in ({"timer_cmd": "set", "in_": "1m", "note": "x", "project": "project-b"},
                       {"timer_cmd": "cancel", "id": b["id"], "project": "project-b"},
                       {"timer_cmd": "ls", "project": "project-b"}):
                with self.subTest(msg=msg, cmd=kw["timer_cmd"]):
                    code, out = self.run_cmd(caller, **kw)
                    self.assertEqual(code, 1)
                    self.assertIn(msg, out)
        self.assertEqual(Timers(self.ctx, "project-b").get(b["id"])["state"], "armed")

    def test_bad_input_is_refused_with_a_reason(self):
        for kw, msg in (({"in_": "1m", "at": "2026-12-06T09:00"}, "not both"),
                        ({}, "say when"),
                        ({"in_": "soon"}, "bad duration"),
                        ({"at": "2026-12-01T09:00"}, "in the past"),
                        ({"in_": "1m", "project": "nope"}, "no project")):
            with self.subTest(msg=msg):
                code, out = self.run_cmd(timer_cmd="set", note="x", **{"project": "project-b", **kw})
                self.assertEqual(code, 1)
                self.assertIn(msg, out)

    def test_the_user_outside_agent_terminals_names_the_project_and_may_cancel_anything(self):
        code, out = self.run_cmd(timer_cmd="set", at="2026-12-05T18:00", note="x", project="project-b")
        rec = json.loads(out)
        self.assertEqual((rec["project"], rec["owner"]), ("project-b", "user"))
        self.assertEqual(rec["due_ms"], parse_at("2026-12-05T18:00"))
        pm_timer = Timers(self.ctx, "project-b").set(due_ms=self.now() + MIN, note="pm's", owner="pm")
        code, out = self.run_cmd(timer_cmd="cancel", id=pm_timer["id"], project="project-b")
        self.assertEqual(json.loads(out)["state"], "cancelled")


class Guard(unittest.TestCase):
    """#592: a PM that sleeps or waits is refused and told to set a timer instead."""

    def test_the_wait_refusal_points_to_timer_set(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx = make_ctx(tmp, out=StdOutput())
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                hooks.deny_pm_selfwork(ctx, "wait")
            reason = json.loads(out.getvalue())["hookSpecificOutput"]["permissionDecisionReason"]
            self.assertIn("timer set --in 15m", reason)
            self.assertIn("end this turn", reason)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                hooks.deny_pm_selfwork(ctx, "edit")
            self.assertNotIn("timer set", out.getvalue())
            for cat in ("wait", "long_sleep"):
                self.assertIn("timer set --in 15m", hooks.format_pm_slow_command_notice(cat, "sleep 900", ctx=ctx))

    def test_the_pm_shell_may_run_the_timer_commands(self):
        from pmlib.agents.pm_shell import shell_reason
        for cmd in ('pm.py timer set --in 15m --note "x"', "pm.py timer ls", "pm.py timer cancel tm-0123456789"):
            self.assertIsNone(shell_reason(cmd), cmd)
        self.assertEqual(shell_reason("sleep 900"), "wait")


class DelivererTimers(unittest.TestCase):
    """The project's deliverer fires due timers into the PM's mailbox and types them once the PM is idle."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="pm-timers-deliver-")
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name).resolve()
        repo_dir = self.base / "project-a"
        repo_dir.mkdir()
        self.git = GitRepo(worktree_base=self.base / "worktrees")
        self.repo = self.git.project_root(str(repo_dir))
        self.slug = project_slug(self.repo)
        self.clock = FakeClock(datetime.datetime(2026, 12, 5, 9, 0, 0))
        self.hc = _EventsFakeHc(Path(self.repo).name, clock=self.clock)
        self.procs = _MarkFakeProcs(make_ctx(self.base).home, env={"PM_HOME": str(self.base / "ledger")})
        c = self.ctx()
        c.home.registrations.mkdir(parents=True, exist_ok=True)
        c.home.registration(self.slug).write_text(json.dumps(
            {"name": pm_name(self.repo), "project": Path(self.repo).name, "repo": self.repo, "pane": "hc:t7",
             "runtime": "hc", "terminal": "t7", "agent": "claude"}))
        c.home.project(self.slug).ensure()

    def ctx(self):
        c = make_ctx(self.base, pane="hc:t20", hc=self.hc, tui=FakeTui(agents=[]), git=self.git, procs=self.procs,
                     clock=self.clock, out=StdOutput())
        c.caller = Caller(c)
        return c

    def now(self) -> int:
        return int(self.clock.time() * 1000)

    def deliver(self, *pm_states):
        self.hc.pm_states[:] = [*pm_states, "gone"]
        events_cmds.cmd_deliver(argparse.Namespace(project=self.repo, dry_run=False, since=None), ctx=self.ctx())

    def timer_sends(self):
        return [c for c in self.hc.hc_calls if c[0] == "send" and "[from pm.py timer" in c[-1]]

    def test_a_due_timer_wakes_an_idle_pm_once(self):
        t = Timers(self.ctx(), self.slug).set(due_ms=self.now() + 15 * MIN, note="has task-1 reported?")
        self.deliver("idle", "idle")
        self.assertEqual(self.timer_sends(), [])                         # not due: nothing typed
        self.clock.advance(15 * 60)
        self.deliver("working", "idle", "idle", "idle")
        send, = self.timer_sends()
        self.assertEqual(send[1:3], ("--if", "idle"))                    # typed only while the PM is idle
        self.assertIn(f"Timer {t['id']} is due", send[-1])
        self.assertIn("has task-1 reported?", send[-1])
        self.assertEqual(Timers(self.ctx(), self.slug).get(t["id"])["state"], "fired")
        self.deliver("idle", "idle", "idle")                             # a restarted deliverer: nothing again
        self.assertEqual(len(self.timer_sends()), 1)

    def test_a_timer_that_fell_due_while_no_deliverer_ran_is_sent_by_the_next(self):
        t = Timers(self.ctx(), self.slug).set(due_ms=self.now() + HOUR, note="hourly", interval_s=3600)
        self.clock.advance(4.5 * 3600)                                   # PM away, deliverer gone, machine asleep
        self.deliver("idle", "idle", "idle")
        send, = self.timer_sends()
        self.assertIn("missed=3", send[-1])
        row = Timers(self.ctx(), self.slug).get(t["id"])
        self.assertEqual((row["state"], row["due_ms"]), ("armed", t["due_ms"] + 4 * HOUR))

    def test_a_cancelled_timer_is_never_sent(self):
        timers = Timers(self.ctx(), self.slug)
        t = timers.set(due_ms=self.now() + MIN, note="x")
        timers.cancel(t["id"])
        self.clock.advance(120)
        self.deliver("idle", "idle", "idle")
        self.assertEqual(self.timer_sends(), [])

    def test_a_cancel_after_a_crash_mid_fire_means_nothing_reaches_the_pm(self):
        ctx = self.ctx()
        timers = Timers(ctx, self.slug)
        t = timers.set(due_ms=self.now(), note="check task-1")

        def crash_after_enqueue(row, occ, missed):
            enqueue_timer_event(ctx, _mailbox(ctx, self.slug), self.slug, row, occ, missed, now_ms=self.now())
            raise Crash()

        with self.assertRaises(Crash):
            timers.fire_due(crash_after_enqueue)
        self.assertEqual(timers.cancel(t["id"])["withdrawn"], 1)
        self.deliver("idle", "idle", "idle")
        self.assertEqual(self.timer_sends(), [])
        self.assertEqual(Timers(ctx, self.slug).get(t["id"])["state"], "cancelled")

    def test_the_deliverer_sleeps_until_the_next_timer_not_in_a_busy_loop(self):
        timers = Timers(self.ctx(), self.slug)
        timers.set(due_ms=self.now() + 20_000, note="soon")
        d = Deliverer(self.ctx(), self.repo, slug=self.slug)
        self.assertAlmostEqual(d.timers_look(), 20.0)
        timers.set(due_ms=self.now() + 3 * HOUR, note="later")
        self.assertAlmostEqual(d.timers_look(), 20.0)
        self.clock.advance(20)
        # fired; the later one is beyond the cap, and the hourly stale scan the deliverer armed (P2) runs first at
        # +60 s from its first look
        self.assertEqual(d.timers_look(), 40.0)
        self.clock.advance(40)
        self.assertEqual(d.timers_look(), timers_mod.RECHECK_S)
        self.assertEqual(len(_timer_items(_mailbox(self.ctx(), self.slug))), 1)

        # In the run loop, an idle PM with nothing else to do: every wait is bounded by the timer, none is zero.
        waits = []
        real = self.hc.change_waiter

        def recording(*a, **kw):
            w = real(*a, **kw)
            orig = w.wait

            def wait(dt):
                waits.append(dt)
                return orig(dt)
            w.wait = wait
            return w

        self.hc.change_waiter = recording
        timers.set(due_ms=self.now() + 7_000, note="seven")
        self.deliver("idle", "idle", "idle", "idle", "idle")
        self.assertTrue(waits)
        self.assertLessEqual(max(waits), timers_mod.RECHECK_S)
        # Zero waits are the loop's own (a look right after a send); the timer never asks for one: no busy loop.
        self.assertLessEqual(waits.count(0), 2, waits)
        self.assertEqual(len(_all_timer_envelopes(_mailbox(self.ctx(), self.slug))), 2)
        self.assertEqual(len(self.timer_sends()), 2)

    def test_a_broken_timer_table_does_not_stop_delivery(self):
        path = Timers(self.ctx(), self.slug).path
        path.write_bytes(b"not a database")
        d = Deliverer(self.ctx(), self.repo, slug=self.slug)
        self.assertEqual(d.timers_look(), float(d._pause))

    def test_the_foreground_seat_takes_timer_events(self):
        ctx = make_ctx(self.base, pane="hc:t7", clock=self.clock)
        timer = Timers(ctx, self.slug).set(due_ms=self.now(), note="check task-1")
        Deliverer(ctx, self.repo, slug=self.slug).timers_look()
        infer = mock.Mock(return_value={"action": "reply", "text": "checked task-1"})
        seat = ForegroundSeat(ctx, self.slug, 1, infer)
        item, = _timer_items(seat.mailbox)
        self.assertTrue(seat.next())
        infer.assert_called_once()
        self.assertIn(timer["id"], infer.call_args.args[0])
        self.assertIn(timer["note"], infer.call_args.args[0])
        self.assertEqual(seat.mailbox.get(item.envelope.env_id).state, "answered")
        self.assertEqual(ctx.store.all_events(self.slug)[-1]["text"], "checked task-1")
        self.assertFalse(seat.next())


if __name__ == "__main__":
    unittest.main()
