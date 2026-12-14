"""The paced user outbox (`project.outbox`, `pm.py outbox`) and the 24h stale-item reminder (`project.stale`) that is
its first producer (Always-On PM P2).

Every test runs in its own temporary ledger with a fake clock (local time, as the ledger's stamps are); the race test
uses real threads on a temporary SQLite table, and nothing here touches a real ledger, hc or terminal.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest import mock

SCRIPTS = Path(__file__).resolve().parent.parent / "src"
TESTS_DIR = Path(__file__).resolve().parent
for _p in (SCRIPTS, TESTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

if "pmlib.context" not in sys.modules:
    _saved_pm_home = os.environ.get("PM_HOME")
    os.environ["PM_HOME"] = str(Path(tempfile.gettempdir()) / "pm-home-for-test-outbox")
    try:
        import pmlib.context  # noqa: F401, E402
    finally:
        if _saved_pm_home is None:
            os.environ.pop("PM_HOME", None)
        else:
            os.environ["PM_HOME"] = _saved_pm_home

from fakes import FakeClock, FakeTui, make_ctx  # noqa: E402
from pmlib.caller import Caller  # noqa: E402
from pmlib.commands import outbox as outbox_cmd  # noqa: E402
from pmlib.context import StdOutput  # noqa: E402
from pmlib.errors import Refused  # noqa: E402
from pmlib.events.deliverer import Deliverer  # noqa: E402
from pmlib.gitrepo import GitRepo  # noqa: E402
from pmlib.home import project_slug  # noqa: E402
from pmlib.ledger.ledger import Ledger  # noqa: E402
from pmlib.messaging.mailbox import MailboxStore  # noqa: E402
from pmlib.messaging.router import is_news, pending_items  # noqa: E402
from pmlib.project import stale  # noqa: E402
from pmlib.project.outbox import MAX_ATTEMPTS, Outbox, Policy, parse_quiet  # noqa: E402
from pmlib.project.project import pm_name  # noqa: E402
from pmlib.project import timers as timers_mod  # noqa: E402
from pmlib.project.timers import SystemTimers, Timers  # noqa: E402
from test_deliverer import _EventsFakeHc, _MarkFakeProcs  # noqa: E402
from test_pm_timers import _FakeCaller  # noqa: E402

SLUG = "project-a"
MIN = 60_000
HOUR = 3_600_000


class Crash(BaseException):
    """A process dying in the middle of a send (not an error the outbox handles)."""


def local_ms(text: str) -> int:
    return int(datetime.datetime.strptime(text, "%Y-%m-%d %H:%M").timestamp() * 1000)


class Base(unittest.TestCase):
    start = datetime.datetime(2026, 12, 5, 10, 0, 0)  # a Saturday morning, outside the default quiet hours

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="pm-outbox-")
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name).resolve()
        self.clock = FakeClock(self.start)
        self.ctx = make_ctx(self.base, clock=self.clock)
        self.ctx.home.project(SLUG).ensure()
        self.box = Outbox(self.ctx, SLUG)

    def now(self) -> int:
        return int(self.clock.time() * 1000)

    def at(self, text: str) -> None:
        self.clock.set(text)

    def reminders(self) -> list[dict]:
        path = self.ctx.home.project(SLUG).conversation
        if not path.is_file():
            return []
        return [e for e in (json.loads(line) for line in path.read_text().splitlines() if line.strip())
                if e.get("type") == "reminder"]

    def notice(self, item: str, *, priority: str = "digest", topic: str = "news", key: str | None = None,
               dispatch: bool = True) -> dict:
        return self.box.submit(topic=topic, priority=priority, item_key=item, body={"title": item, "text": item},
                               dedupe_key=key or f"{topic}:{item}:{self.box.policy().day(self.now())}",
                               dispatch=dispatch)

    def state(self, rec: dict) -> tuple[str, str]:
        cur = self.box.get_item(rec["id"])
        return cur["state"], cur["reason"]


class PolicyRules(unittest.TestCase):
    def test_quiet_hours_parse_and_may_cross_midnight(self):
        self.assertEqual(parse_quiet("22:00-09:00"), (22 * 60, 9 * 60))
        self.assertEqual(parse_quiet(" 13:30 - 14:00 "), (13 * 60 + 30, 14 * 60))
        self.assertIsNone(parse_quiet("off"))
        for bad in ("22-09", "25:00-09:00", "10:00-10:00", "soon"):
            with self.subTest(bad=bad), self.assertRaises(Refused):
                parse_quiet(bad)
        p = Policy()
        self.assertTrue(p.in_quiet(local_ms("2026-12-05 23:30")))
        self.assertTrue(p.in_quiet(local_ms("2026-12-06 08:59")))
        self.assertFalse(p.in_quiet(local_ms("2026-12-06 09:00")))
        self.assertFalse(p.in_quiet(local_ms("2026-12-05 21:59")))
        self.assertEqual(p.quiet_end(local_ms("2026-12-05 23:30")), local_ms("2026-12-06 09:00"))
        self.assertEqual(p.quiet_end(local_ms("2026-12-06 02:00")), local_ms("2026-12-06 09:00"))
        self.assertEqual(p.next_day(local_ms("2026-12-05 15:00")), local_ms("2026-12-06 00:00"))
        day = Policy(quiet="13:00-14:00")
        self.assertTrue(day.in_quiet(local_ms("2026-12-05 13:10")))
        self.assertFalse(day.in_quiet(local_ms("2026-12-05 14:00")))

    def test_the_time_zone_decides_the_quiet_hours_and_the_day(self):
        # 2026-12-05 15:00 UTC is 23:00 in Shanghai (quiet, and still Dec 5) and 15:00 in UTC (not quiet)
        ms = int(datetime.datetime(2026, 12, 5, 15, 0, tzinfo=datetime.timezone.utc).timestamp() * 1000)
        sh, utc = Policy(tz="Asia/Shanghai"), Policy(tz="UTC")
        self.assertTrue(sh.in_quiet(ms))
        self.assertFalse(utc.in_quiet(ms))
        self.assertEqual(sh.quiet_end(ms),
                         int(datetime.datetime(2026, 12, 6, 1, 0, tzinfo=datetime.timezone.utc).timestamp() * 1000))
        ms2 = ms + 2 * HOUR  # 01:00 Dec 6 in Shanghai, 17:00 Dec 5 in UTC
        self.assertEqual((sh.day(ms2), utc.day(ms2)), ("2026-12-06", "2026-12-05"))
        with self.assertRaises(Refused):
            Policy(tz="Mars/Olympus")


class Priorities(Base):
    def test_an_urgent_answer_goes_at_once_even_in_quiet_hours_muted_and_over_the_cap(self):
        self.box.mute("project", by="test")
        self.at("2026-12-05 23:30")                                       # quiet hours
        rec = self.box.submit(topic="answer", priority="urgent", body={"text": "the build passed"},
                              dedupe_key="answer:q-1")
        self.assertEqual(rec["state"], "merged")                          # on a card before submit returned
        cards = self.box.status()["cards"]
        self.assertEqual((cards[0]["state"], cards[0]["sent_ms"]), ("sent", self.now()))   # zero delay
        rec2 = self.box.submit(topic="answer", priority="urgent", body={"text": "and the tests"},
                               dedupe_key="answer:q-2")
        self.assertEqual(rec2["state"], "merged")                         # no daily cap on urgent
        self.assertEqual([r["text"] for r in self.reminders()], ["the build passed", "and the tests"])
        self.assertTrue(all(r["priority"] == "urgent" for r in self.reminders()))

    def test_the_same_dedupe_key_is_queued_and_told_once(self):
        first = self.notice("task:t-1", key="k-1")
        again = self.notice("task:t-1", key="k-1")
        self.assertTrue(first["created"])
        self.assertFalse(again["created"])
        self.assertEqual(first["id"], again["id"])
        self.assertEqual(len(self.reminders()), 1)
        urgent = self.box.submit(topic="answer", priority="urgent", body={"text": "x"}, dedupe_key="a-1")
        self.box.submit(topic="answer", priority="urgent", body={"text": "x"}, dedupe_key="a-1")
        self.assertTrue(urgent["created"])
        self.assertEqual(sum(r["topic"] == "answer" for r in self.reminders()), 1)

    def test_a_new_notice_about_a_queued_item_replaces_it(self):
        self.at("2026-12-05 23:00")
        old = self.notice("task:t-1", key="k-old")
        new = self.notice("task:t-1", key="k-new")
        self.assertEqual(self.state(old), ("dropped", "replaced"))
        self.assertEqual(self.state(new), ("queued", "quiet_hours"))


class QuietHoursAndCap(Base):
    def test_quiet_hours_hold_proactive_notices_until_they_end(self):
        self.at("2026-12-05 22:30")
        rec = self.notice("task:t-1")
        self.assertEqual(self.state(rec), ("queued", "quiet_hours"))
        self.assertEqual(self.box.get_item(rec["id"])["not_before_ms"], local_ms("2026-12-06 09:00"))
        self.at("2026-12-06 08:59")
        self.assertEqual(self.box.dispatch(), [])
        self.assertEqual(self.reminders(), [])
        self.at("2026-12-06 09:00")
        sent = self.box.dispatch()
        self.assertEqual(len(sent), 1)
        self.assertEqual(self.reminders()[0]["items"][0]["item"], "task:t-1")

    def test_one_merged_card_per_topic_a_day_the_rest_waits_for_tomorrow(self):
        for n in (1, 2, 3):
            self.notice(f"task:t-{n}", dispatch=False)
        sent = self.box.dispatch()
        self.assertEqual(len(sent), 1)                                    # three stale items, one card
        self.assertEqual([i["item"] for i in self.reminders()[0]["items"]], ["task:t-1", "task:t-2", "task:t-3"])
        self.clock.advance(3600)
        late = self.notice("task:t-4")
        self.assertEqual(self.state(late), ("queued", "daily_cap"))
        # midnight is in quiet hours: tomorrow's card waits for 09:00
        self.assertEqual(self.box.get_item(late["id"])["not_before_ms"], local_ms("2026-12-06 09:00"))
        self.at("2026-12-05 21:00")
        self.assertEqual(self.box.dispatch(), [])
        self.at("2026-12-06 09:00")
        self.assertEqual(len(self.box.dispatch()), 1)
        self.assertEqual(len(self.reminders()), 2)
        # another topic has its own cap
        other = self.notice("task:t-9", topic="digest.daily")
        self.assertEqual(self.state(other), ("merged", ""))

    def test_the_daily_cap_and_quiet_hours_follow_the_policy(self):
        self.box.set_policy(quiet="off", daily_cap=2)
        self.at("2026-12-05 23:00")
        self.assertEqual(self.state(self.notice("task:t-1")), ("merged", ""))
        self.assertEqual(self.state(self.notice("task:t-2")), ("merged", ""))
        self.assertEqual(self.state(self.notice("task:t-3")), ("queued", "daily_cap"))
        self.assertEqual(self.box.policy().as_dict(), {"quiet_hours": "off", "tz": "local", "daily_cap": 2})
        with self.assertRaises(Refused):
            self.box.set_policy(daily_cap=0)


class SnoozeAndMute(Base):
    def test_a_policy_or_mute_change_replans_what_the_old_rules_held(self):
        self.at("2026-12-05 23:00")
        a = self.notice("task:t-1")
        b = self.notice("task:t-2")
        self.assertEqual(self.state(a), ("queued", "quiet_hours"))
        self.box.mute("item", "task:t-2")                                 # no need to wait for 09:00 to drop it
        self.box.dispatch()
        self.assertEqual(self.state(b), ("dropped", "muted:item"))
        self.assertEqual(self.state(a), ("queued", "quiet_hours"))
        self.box.set_policy(quiet="off")                                  # held by the old quiet hours: goes now
        self.box.dispatch()
        self.assertEqual(self.state(a), ("merged", ""))
        self.assertEqual(len(self.reminders()), 1)

    def test_snoozing_one_item_holds_only_it(self):
        self.box.mute("item", "task:t-2", until_ms=self.now() + 2 * HOUR)
        a = self.notice("task:t-1", dispatch=False)
        b = self.notice("task:t-2", dispatch=False)
        self.box.dispatch()
        self.assertEqual(self.state(a), ("merged", ""))
        self.assertEqual(self.state(b), ("queued", "snoozed"))
        self.assertEqual(self.box.get_item(b["id"])["not_before_ms"], self.now() + 2 * HOUR)
        self.clock.advance(2 * 3600)
        self.box.dispatch()
        self.assertEqual(self.state(b), ("queued", "daily_cap"))          # free again, then paced as any other

    def test_snoozing_a_topic_or_the_project_holds_all_of_it_and_unmute_lifts_it(self):
        self.box.mute("topic", "news", until_ms=self.now() + 4 * HOUR)
        a = self.notice("task:t-1")
        other = self.notice("task:t-5", topic="other")
        self.assertEqual(self.state(a), ("queued", "snoozed"))
        self.assertEqual(self.state(other), ("merged", ""))
        self.assertTrue(self.box.unmute("topic", "news"))
        self.box.dispatch()
        self.assertEqual(self.state(a), ("merged", ""))
        self.box.mute("project", until_ms=self.now() + HOUR)
        b = self.notice("task:t-6", topic="third")
        self.assertEqual(self.state(b), ("queued", "snoozed"))

    def test_muting_an_item_drops_only_it_and_muting_the_project_drops_every_proactive_notice(self):
        self.box.mute("item", "t-2")                                      # a bare task id is task:<id>
        a = self.notice("task:t-1", dispatch=False)
        b = self.notice("task:t-2", dispatch=False)
        self.box.dispatch()
        self.assertEqual(self.state(a), ("merged", ""))
        self.assertEqual(self.state(b), ("dropped", "muted:item"))
        self.assertEqual([i["item"] for i in self.reminders()[0]["items"]], ["task:t-1"])
        self.box.mute("project")
        c = self.notice("task:t-3", topic="other")
        self.assertEqual(self.state(c), ("dropped", "muted:project"))
        self.assertEqual(self.box.status()["mutes"], [{"scope": "item", "key": "task:t-2", "until_ms": None},
                                                      {"scope": "project", "key": "", "until_ms": None}])
        with self.assertRaises(Refused):
            self.box.mute("item", "t-1", until_ms=self.now() - 1)


class RetryAndRecovery(Base):
    def test_a_failing_channel_backs_off_and_gives_up_after_three_attempts_then_the_digest_reports_it(self):
        calls = []

        def broken(card):
            calls.append(self.now())
            raise OSError("disk full")

        box = Outbox(self.ctx, SLUG, deliver=broken)
        rec = box.submit(topic="news", priority="digest", item_key="task:t-1", body={"title": "t-1"},
                         dedupe_key="news:task:t-1:d1")
        card = box.status()["cards"][0]
        self.assertEqual((card["state"], card["attempts"], card["retry_ms"]), ("sending", 1, self.now() + 30_000))
        self.clock.advance(29)
        box.dispatch()
        self.assertEqual(len(calls), 1)                                   # not before the backoff
        self.clock.advance(1)
        box.dispatch()
        card = box.status()["cards"][0]
        self.assertEqual((card["attempts"], card["retry_ms"]), (2, self.now() + 60_000))
        self.clock.advance(60)
        box.dispatch()
        card = box.status()["cards"][0]
        self.assertEqual((card["state"], card["attempts"]), ("failed", MAX_ATTEMPTS))
        self.assertEqual(len(calls), MAX_ATTEMPTS)
        self.clock.advance(3600)
        box.dispatch()
        self.assertEqual(len(calls), MAX_ATTEMPTS)                         # never retried forever
        self.assertEqual(self.state(rec), ("dropped", "abandoned"))       # and never queued again
        # the next card that goes reports the failure once
        self.at("2026-12-06 10:00")
        self.notice("task:t-2")
        event = self.reminders()[0]
        self.assertEqual([i["item"] for i in event["items"]], ["task:t-2"])
        self.assertEqual(event["failed"][0]["card"], card["id"])
        self.assertIn("disk full", event["failed"][0]["error"])
        self.at("2026-12-07 10:00")
        self.notice("task:t-3")
        self.assertEqual(self.reminders()[1]["failed"], [])                # reported once

    def test_a_crash_after_planning_is_finished_by_the_next_dispatch_once(self):
        def crash(card):
            raise Crash()

        box = Outbox(self.ctx, SLUG, deliver=crash)
        box.submit(topic="news", item_key="task:t-1", body={"title": "t-1"}, dedupe_key="k", dispatch=False)
        with self.assertRaises(Crash):
            box.dispatch()
        self.assertEqual(self.box.status()["cards"][0]["state"], "sending")
        self.assertEqual(self.reminders(), [])
        self.assertEqual(Outbox(self.ctx, SLUG).dispatch(), [])           # the dead sender's lease still holds
        self.clock.advance(61)
        self.assertEqual(len(Outbox(self.ctx, SLUG).dispatch()), 1)        # a new process finishes it
        self.assertEqual(len(self.reminders()), 1)
        self.assertEqual(Outbox(self.ctx, SLUG).dispatch(), [])

    def test_a_crash_after_the_append_does_not_append_it_twice(self):
        real = Outbox(self.ctx, SLUG)

        def append_then_crash(card):
            real._to_conversation(card)
            raise Crash()

        box = Outbox(self.ctx, SLUG, deliver=append_then_crash)
        box.submit(topic="news", item_key="task:t-1", body={"title": "t-1"}, dedupe_key="k", dispatch=False)
        with self.assertRaises(Crash):
            box.dispatch()
        self.clock.advance(61)                                            # the dead sender's lease runs out
        sent = Outbox(self.ctx, SLUG).dispatch()
        self.assertEqual(len(sent), 1)
        self.assertEqual(sent[0]["state"], "sent")
        self.assertEqual(len(self.reminders()), 1)                        # the event key found the first append

    def test_a_recheck_that_fails_holds_its_notices_instead_of_spinning(self):
        from pmlib.project import outbox as outbox_mod

        def broken(ctx, slug, rows):
            raise OSError("ledger busy")

        outbox_mod.register_topic("flaky", recheck=broken)
        self.addCleanup(outbox_mod.RECHECKS.pop, "flaky", None)
        rec = self.notice("task:t-1", topic="flaky")
        self.assertEqual(self.state(rec), ("queued", "recheck_failed"))
        self.assertEqual(self.box.wait_seconds(), 30.0)                   # the deliverer sleeps, not loops

    def test_racing_dispatchers_send_one_card(self):
        for n in range(5):
            self.notice(f"task:t-{n}", dispatch=False)
        barrier = threading.Barrier(4)
        errors = []

        def run():
            try:
                barrier.wait()
                Outbox(self.ctx, SLUG).dispatch(now_ms=self.now())
            except Exception as err:  # noqa: BLE001
                errors.append(err)

        threads = [threading.Thread(target=run) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])
        self.assertEqual(len(self.reminders()), 1)
        self.assertEqual(len(self.reminders()[0]["items"]), 5)


class ReviewRegressions(Base):
    """The nine findings of the P2 review (retries, concurrency, crash consistency, edges), each reproduced."""

    def failing_once(self):
        calls = []

        def deliver(card):
            calls.append(card)
            if len(calls) == 1:
                raise OSError("channel down")
            return Outbox(self.ctx, SLUG)._to_conversation(card)
        return calls, deliver

    def test_1_a_retry_rechecks_mutes_quiet_hours_and_resolved_items(self):
        from pmlib.project import outbox as outbox_mod
        resolved = set()
        outbox_mod.register_topic("checked", recheck=lambda ctx, slug, rows: {
            r["id"]: (None if r["item_key"] in resolved else r["body"]) for r in rows})
        self.addCleanup(outbox_mod.RECHECKS.pop, "checked", None)
        calls, deliver = self.failing_once()
        box = Outbox(self.ctx, SLUG, deliver=deliver)
        recs = [box.submit(topic="checked", item_key=f"task:t-{n}", body={"title": f"t-{n}"},
                           dedupe_key=f"c-{n}", dispatch=False) for n in (1, 2, 3)]
        box.dispatch()                                                    # first attempt fails
        self.assertEqual(len(calls), 1)
        box.mute("item", "task:t-1")                                      # muted meanwhile
        resolved.add("task:t-2")                                          # done meanwhile
        self.at("2026-12-05 23:00")                                       # and now it is night
        box.dispatch()
        self.assertEqual(len(calls), 1)                                   # no retry into quiet hours
        card = box.status()["cards"][0]
        self.assertEqual((card["state"], card["attempts"]), ("sending", 1))
        self.assertEqual(card["retry_ms"], local_ms("2026-12-06 09:00"))
        self.at("2026-12-06 09:00")
        box.dispatch()
        self.assertEqual([i["item"] for i in self.reminders()[0]["items"]], ["task:t-3"])
        self.assertEqual(self.state(recs[0]), ("dropped", "muted:item"))
        self.assertEqual(self.state(recs[1]), ("dropped", "resolved"))
        # nothing left to tell: the card is withdrawn instead of retried
        calls2 = []

        def broken(card):
            calls2.append(card)
            raise OSError("down")
        box2 = Outbox(self.ctx, SLUG, deliver=broken)
        r = box2.submit(topic="other", item_key="task:t-9", body={"title": "t-9"}, dedupe_key="o-9")
        box2.mute("topic", "other")
        self.clock.advance(60)
        box2.dispatch()
        self.assertEqual(len(calls2), 1)
        self.assertEqual(self.state(r), ("dropped", "muted:topic"))
        self.assertEqual([c["state"] for c in box2.status()["cards"] if c["topic"] == "other"], ["withdrawn"])

    def test_2_the_daily_cap_counts_the_day_a_card_is_delivered(self):
        def crash(card):
            raise Crash()
        box = Outbox(self.ctx, SLUG, deliver=crash)
        box.submit(topic="news", item_key="task:t-1", body={"title": "t-1"}, dedupe_key="n-1", dispatch=False)
        with self.assertRaises(Crash):
            box.dispatch()                                                # planned yesterday, never sent
        self.at("2026-12-06 10:00")
        late = self.notice("task:t-2", dispatch=False)
        self.box.dispatch()
        self.assertEqual(len(self.reminders()), 1)                        # yesterday's card, sent today
        self.assertEqual(self.state(late), ("queued", "daily_cap"))
        self.at("2026-12-07 10:00")
        self.box.dispatch()
        self.assertEqual(len(self.reminders()), 2)

    def test_3_a_half_written_tail_does_not_make_an_urgent_card_land_twice(self):
        conv = self.ctx.home.project(SLUG).conversation
        conv.write_text(json.dumps({"at": "2026-12-05 09:00:00", "type": "event", "text": "whole"}) + "\n"
                        + '{"at": "2026-12-05 09:59:00", "type": "event", "text": "cut sh')
        real = Outbox(self.ctx, SLUG)

        def append_then_crash(card):
            real._to_conversation(card)
            raise Crash()
        box = Outbox(self.ctx, SLUG, deliver=append_then_crash)
        with self.assertRaises(Crash):
            box.submit(topic="answer", priority="urgent", body={"text": "done"}, dedupe_key="u-1")
        self.clock.advance(61)
        Outbox(self.ctx, SLUG).dispatch()
        self.assertEqual(len(self.reminders()), 1)
        # a complete last line without its newline is just as safe
        conv.write_text(conv.read_text() + json.dumps({"type": "event", "text": "no newline"}))
        with self.assertRaises(Crash):
            box.submit(topic="answer", priority="urgent", body={"text": "again"}, dedupe_key="u-2")
        self.clock.advance(61)
        Outbox(self.ctx, SLUG).dispatch()
        self.assertEqual([r["text"] for r in self.reminders()], ["done", "again"])

    def test_4_one_sender_at_a_time_holds_a_card(self):
        def crash(card):
            raise Crash()
        box = Outbox(self.ctx, SLUG, deliver=crash)
        box.submit(topic="news", item_key="task:t-1", body={"title": "t-1"}, dedupe_key="n-1", dispatch=False)
        with self.assertRaises(Crash):
            box.dispatch()
        self.clock.advance(61)
        calls, lock = [], threading.Lock()
        started = threading.Event()

        def slow_then_fail(card):
            with lock:
                calls.append(card)
                first = len(calls) == 1
            if first:
                started.set()
                threading.Event().wait(0.3)
                return Outbox(self.ctx, SLUG)._to_conversation(card)
            raise OSError("second sender")
        barrier = threading.Barrier(4)

        def run():
            barrier.wait()
            Outbox(self.ctx, SLUG, deliver=slow_then_fail).dispatch(now_ms=self.now())
        threads = [threading.Thread(target=run) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(len(calls), 1)
        card = self.box.status()["cards"][0]
        self.assertEqual(card["state"], "sent")
        self.assertEqual(len(self.reminders()), 1)

    def test_5_a_card_that_keeps_failing_ends_and_its_notices_are_not_requeued(self):
        calls = []

        def broken(card):
            calls.append(card)
            raise OSError("down")
        box = Outbox(self.ctx, SLUG, deliver=broken)
        rec = box.submit(topic="news", item_key="task:t-1", body={"title": "t-1"}, dedupe_key="n-1")
        for day in ("2026-12-05", "2026-12-06", "2026-12-07"):
            for hhmm in ("10:00", "10:01", "10:03", "12:00", "15:00"):
                self.at(f"{day} {hhmm}")
                box.dispatch()
        self.assertEqual(len(calls), MAX_ATTEMPTS)
        self.assertEqual(self.state(rec), ("dropped", "abandoned"))
        self.assertEqual(box.status()["cards"][0]["state"], "failed")
        self.assertEqual(box.next_due_ms(), None)

    def test_6_a_long_backlog_rotates_so_no_item_starves(self):
        from pmlib.project import outbox as outbox_mod
        keys = [f"task:t-{n:02d}" for n in range(outbox_mod.MAX_ITEMS_PER_CARD + 1)]
        told = set()
        for day in ("2026-12-05", "2026-12-06"):
            self.at(f"{day} 10:00")
            for k in keys:
                self.notice(k, key=f"news:{k}:{day}", dispatch=False)
            self.box.dispatch()
            told |= {i["item"] for i in self.reminders()[-1]["items"]}
        self.assertEqual(told, set(keys))
        self.assertEqual(self.reminders()[-1]["items"][0]["item"], keys[-1])   # the one left out goes first


class StaleItems(Base):
    def setUp(self):
        super().setUp()
        self.ledger = Ledger(self.ctx)

    def task(self, tid: str, status: str, updated: str, *, log=None, title=None, **extra):
        # Written as the file it is: Ledger.save would stamp `updated` with the fake clock's now.
        self.ctx.home.tasks.mkdir(parents=True, exist_ok=True)
        self.ctx.home.task(tid).write_text(json.dumps({"id": tid, "title": title or f"title {tid}", "project": SLUG, "project_slug": SLUG,
                          "status": status, "created": updated, "updated": updated, "log": log or [],
                          "repo": str(self.base / SLUG), **extra}))

    def discussion(self, did: str, **fields):
        folder = self.ctx.home.project(SLUG).root / "discussions" / did
        folder.mkdir(parents=True, exist_ok=True)
        rec = {"discussion_id": did, "project_slug": SLUG, "title": f"discussion {did}", "lifecycle": "active",
               "runtime": "idle", "last_active_at": "2026-12-03T10:00:00Z", "archived_at": None, **fields}
        (folder / stale.DISCUSSION_META).write_text(json.dumps(rec))

    def seed(self):
        self.task("t-old", "proposed", "2026-12-04 09:00")                # 25 h: stale proposal
        self.task("t-new", "proposed", "2026-12-05 08:00")                # 2 h: not yet
        self.task("t-ask", "blocked", "2026-12-04 08:00",
                  log=[{"at": "2026-12-04 08:00", "by": "w", "text": "status=blocked which way?"}])
        self.task("t-said", "blocked", "2026-12-04 08:00", title="pick one",
                  log=[{"at": "2026-12-04 08:00", "by": "w", "text": "status=blocked pick one?"}])
        self.ctx.store.append_event(SLUG, {"at": "2026-12-04 12:00", "type": "user", "text": "【pick one】A"})
        self.task("t-run", "in_progress", "2026-12-01 09:00")              # working: never stale
        self.task("t-arch", "proposed", "2026-12-01 09:00", archived=True)
        self.discussion("d-1")                                            # idle 2 days
        self.discussion("d-2", runtime="working")
        self.discussion("d-3", lifecycle="archived")
        self.discussion("d-4", runtime="waiting_user")                    # a question is open: not stale
        self.discussion("d-5", outputs=[{"request_id": "r-1", "status": "pending_dispatch"}])   # handover open

    def test_what_is_stale(self):
        self.seed()
        items = stale.stale_items(self.ctx, SLUG, self.now())
        self.assertEqual([(i["item"], i["kind"]) for i in items], [
            ("discussion:d-1", "discussion"), ("task:t-ask", "pending_confirmation"), ("task:t-old", "proposal")])
        self.assertEqual(items[2]["idle_h"], 25)

    def test_one_scan_a_card_and_a_second_scan_the_same_day_adds_nothing(self):
        self.seed()
        created = stale.scan(self.ctx, SLUG, outbox=self.box)
        self.assertEqual(len(created), 3)
        self.assertEqual(len(self.reminders()), 1)
        card = self.reminders()[0]
        self.assertEqual((card["wake"], card["source"], card["topic"]), (False, "outbox", "stale"))
        self.assertIn("3", card["title"])
        self.assertIn("outbox snooze", card["text"])
        self.assertEqual([a["id"] for a in card["actions"]], ["snooze", "mute_item", "mute_project"])
        self.clock.advance(3600)
        self.assertEqual(stale.scan(self.ctx, SLUG, outbox=self.box), [])
        self.assertEqual(len(self.reminders()), 1)
        # the next morning the same items are told again, once, with t-new now stale too
        self.at("2026-12-06 09:30")
        self.assertEqual(len(stale.scan(self.ctx, SLUG, outbox=self.box)), 4)
        self.assertEqual(len(self.reminders()), 2)

    def test_an_item_resolved_before_the_card_goes_is_left_out(self):
        self.seed()
        self.at("2026-12-05 23:00")                                       # quiet: the scan only queues
        stale.scan(self.ctx, SLUG, outbox=self.box)
        self.assertEqual(self.reminders(), [])
        self.task("t-old", "in_progress", "2026-12-06 08:00")              # the user moved it on overnight
        self.at("2026-12-06 09:00")
        self.box.dispatch()
        items = [i["item"] for i in self.reminders()[0]["items"]]
        self.assertEqual(sorted(items), ["discussion:d-1", "task:t-ask"])
        reasons = {i["item_key"]: i["reason"] for i in self.box.status(include_done=True)["items"]}
        self.assertEqual(reasons["task:t-old"], "resolved")

    def test_a_card_is_not_news_for_the_pm(self):
        self.seed()
        stale.scan(self.ctx, SLUG, outbox=self.box)
        card = self.reminders()[0]
        self.assertFalse(is_news(card, set(), lambda _t: {}))
        events = list(enumerate(self.ctx.store.all_events(SLUG)))
        _, items = pending_items([(n, e) for n, e in events if e.get("type") == "reminder"], set(), {}, 0)
        self.assertEqual(items, [])


class DelivererRuns(unittest.TestCase):
    """The deliverer arms the hourly stale scan, runs it with no model and never puts it in the PM's mailbox."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="pm-outbox-deliver-")
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name).resolve()
        repo_dir = self.base / "project-a"
        repo_dir.mkdir()
        self.git = GitRepo(worktree_base=self.base / "worktrees")
        self.repo = self.git.project_root(str(repo_dir))
        self.slug = project_slug(self.repo)
        self.clock = FakeClock(datetime.datetime(2026, 12, 5, 10, 0, 0))
        self.hc = _EventsFakeHc(Path(self.repo).name, clock=self.clock)
        self.procs = _MarkFakeProcs(make_ctx(self.base).home, env={"PM_HOME": str(self.base / "ledger")})
        c = self.ctx()
        c.home.registrations.mkdir(parents=True, exist_ok=True)
        c.home.registration(self.slug).write_text(json.dumps(
            {"name": pm_name(self.repo), "project": Path(self.repo).name, "repo": self.repo, "pane": "hc:t7",
             "runtime": "hc", "terminal": "t7", "agent": "claude"}))
        c.home.project(self.slug).ensure()
        c.home.tasks.mkdir(parents=True, exist_ok=True)
        c.home.task("t-old").write_text(json.dumps({
            "id": "t-old", "title": "old proposal", "project": Path(self.repo).name, "project_slug": self.slug,
            "status": "proposed", "created": "2026-12-03 09:00", "updated": "2026-12-03 09:00", "log": [],
            "repo": self.repo}))

    def ctx(self):
        c = make_ctx(self.base, pane="hc:t20", hc=self.hc, tui=FakeTui(agents=[]), git=self.git, procs=self.procs,
                     clock=self.clock, out=StdOutput())
        c.caller = Caller(c)
        return c

    def test_the_hourly_scan_sends_one_card_and_wakes_no_one(self):
        d = Deliverer(self.ctx(), self.repo, slug=self.slug)
        self.assertEqual(d.timers_look(), 60.0)                           # armed: first scan in a minute
        rows = SystemTimers(self.ctx(), self.slug).list()
        self.assertEqual([(r["kind"], r["owner"]) for r in rows], [("system", stale.OWNER)])
        self.clock.advance(60)
        d.timers_look()
        conv = self.ctx().home.project(self.slug).conversation
        cards = [json.loads(x) for x in conv.read_text().splitlines() if '"reminder"' in x]
        self.assertEqual(len(cards), 1)
        self.assertEqual(cards[0]["items"][0]["task"], "t-old")
        mailbox = MailboxStore(self.ctx().home.project(self.slug).pm_mailbox, clock=self.clock)
        self.assertEqual(mailbox.active_items() if mailbox.root.is_dir() else [], [])   # zero model tokens
        # an hour later the scan runs again and the day's card is not repeated; a second deliverer arms nothing new
        self.clock.advance(3600)
        Deliverer(self.ctx(), self.repo, slug=self.slug).timers_look()
        self.assertEqual(len([x for x in conv.read_text().splitlines() if '"reminder"' in x]), 1)
        self.assertEqual(len(SystemTimers(self.ctx(), self.slug).list()), 1)
        self.assertEqual(SystemTimers(self.ctx(), self.slug).list()[0]["fired_count"], 2)

    def test_7_a_busy_table_at_first_arming_is_retried_next_round(self):
        import sqlite3
        path = self.ctx().home.project(self.slug).root / "system-timers.sqlite3"
        hold = sqlite3.connect(path, isolation_level=None)
        hold.execute("BEGIN IMMEDIATE")                                  # another deliverer arming it
        d = Deliverer(self.ctx(), self.repo, slug=self.slug)
        try:
            d.timers_look()                                              # busy: skipped, not given up
        finally:
            hold.execute("ROLLBACK")
            hold.close()
        self.assertEqual(SystemTimers(self.ctx(), self.slug).list(), [])
        d.timers_look()
        self.assertEqual([r["owner"] for r in SystemTimers(self.ctx(), self.slug).list()], [stale.OWNER])

    def test_8_a_p1_reader_of_the_timer_table_never_sees_the_system_scan(self):
        Deliverer(self.ctx(), self.repo, slug=self.slug).timers_look()
        self.clock.advance(3 * 3600)
        emitted = []
        plain = Timers(self.ctx(), self.slug)                             # what a P1 deliverer reads
        self.assertEqual(plain.list(include_done=True), [])
        plain.fire_due(lambda row, occ, missed: emitted.append(row))
        self.assertEqual(emitted, [])
        self.assertEqual(SystemTimers(self.ctx(), self.slug).list()[0]["state"], "armed")

    def test_the_system_timer_cannot_be_cancelled_from_the_cli(self):
        Deliverer(self.ctx(), self.repo, slug=self.slug).timers_look()
        row = SystemTimers(self.ctx(), self.slug).list()[0]
        with self.assertRaises(Refused):
            SystemTimers(self.ctx(), self.slug).cancel(row["id"])


class Cli(Base):
    def setUp(self):
        super().setUp()
        Ledger(self.ctx).save({"id": "task-1", "title": "t", "project": SLUG, "status": "in_progress", "log": [],
                               "repo": str(self.base / SLUG)})

    def run_cmd(self, caller=None, **kw):
        ctx = make_ctx(self.base, clock=self.clock, out=StdOutput(), pane="hc:t9" if caller else "")
        ctx.caller = caller or _FakeCaller()
        ns = {"project": None, "repo": ".", "json": True, "all": False, "item": None, "topic": None,
              "project_wide": False, "for_": None, "quiet": None, "tz": None, "daily_cap": None, "text": None,
              "title": None, "priority": "normal", "key": None, **kw}
        if ns["topic"] is None and kw.get("outbox_cmd") == "send":
            ns["topic"] = "notice"
        out = io.StringIO()
        code = 0
        with contextlib.redirect_stdout(out):
            try:
                outbox_cmd.cmd_outbox(argparse.Namespace(**ns), ctx=ctx)
            except SystemExit as err:
                code = err.code if isinstance(err.code, int) else 1
                out.write(str(err.code if not isinstance(err.code, int) else ""))
        return code, out.getvalue()

    def test_the_user_and_the_pm_tune_the_outbox_and_a_worker_only_reads_it(self):
        pm = _FakeCaller(pm=SLUG)
        code, out = self.run_cmd(pm, outbox_cmd="policy", quiet="23:00-08:00", tz="Asia/Shanghai", project=SLUG)
        self.assertEqual(code, 0, out)
        self.assertEqual(json.loads(out), {"quiet_hours": "23:00-08:00", "tz": "Asia/Shanghai", "daily_cap": 1})
        code, out = self.run_cmd(outbox_cmd="snooze", topic="stale", for_="1d", project=SLUG)
        self.assertEqual(json.loads(out)["until_ms"], self.now() + 86_400_000)
        code, out = self.run_cmd(outbox_cmd="mute", item="task-1", project=SLUG)
        self.assertEqual(json.loads(out)["key"], "task:task-1")
        code, out = self.run_cmd(outbox_cmd="mute", project=SLUG)
        self.assertNotEqual(code, 0)                                      # say what to mute
        worker = _FakeCaller(task={"id": "task-1", "project": SLUG})
        code, out = self.run_cmd(worker, outbox_cmd="mute", project_wide=True)
        self.assertNotEqual(code, 0)
        self.assertIn("worker", out)
        code, out = self.run_cmd(worker, outbox_cmd="ls")
        self.assertEqual(code, 0, out)
        status = json.loads(out)
        self.assertEqual({(m["scope"], m["key"]) for m in status["mutes"]}, {("topic", "stale"),
                                                                             ("item", "task:task-1")})
        code, out = self.run_cmd(outbox_cmd="unmute", topic="stale", project=SLUG)
        self.assertEqual(json.loads(out), {"removed": True})

    def test_send_urgent_is_told_now_and_ls_says_why_a_notice_waits(self):
        self.at("2026-12-05 23:30")
        code, out = self.run_cmd(_FakeCaller(pm=SLUG), outbox_cmd="send", text="merge failed on task-1",
                                 priority="urgent")
        self.assertEqual(code, 0, out)
        self.assertEqual(json.loads(out)["state"], "merged")
        code, out = self.run_cmd(_FakeCaller(pm=SLUG), outbox_cmd="send", text="weekly summary", priority="digest")
        self.assertEqual(json.loads(out)["reason"], "quiet_hours", out)
        code, out = self.run_cmd(outbox_cmd="ls", project=SLUG, json=False)
        self.assertIn("quiet_hours until 2026-12-06 09:00:00", out)
        self.assertEqual(len(self.reminders()), 1)


if __name__ == "__main__":
    unittest.main()
