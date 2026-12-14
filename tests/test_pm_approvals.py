"""Deferred approval of high-risk operations (`project.approvals`, `pm.py approval`, Always-On PM P3).

Every test runs in its own temporary ledger with a fake clock; worker delivery is a recording stub, the race tests use
real threads on a temporary SQLite table, and nothing here touches a real ledger, hc or terminal.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime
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
from unittest import mock

SCRIPTS = Path(__file__).resolve().parent.parent / "src"
TESTS_DIR = Path(__file__).resolve().parent
for _p in (SCRIPTS, TESTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

if "pmlib.context" not in sys.modules:
    _saved_pm_home = os.environ.get("PM_HOME")
    os.environ["PM_HOME"] = str(Path(tempfile.gettempdir()) / "pm-home-for-test-approvals")
    try:
        import pmlib.context  # noqa: F401, E402
    finally:
        if _saved_pm_home is None:
            os.environ.pop("PM_HOME", None)
        else:
            os.environ["PM_HOME"] = _saved_pm_home

from fakes import FakeClock, FakeTui, make_ctx  # noqa: E402
from pmlib.caller import Caller  # noqa: E402
from pmlib.commands import approvals as approvals_cmd  # noqa: E402
from pmlib.commands import events as events_cmd  # noqa: E402
from pmlib.commands import outbox as outbox_cmd  # noqa: E402
from pmlib import hooks  # noqa: E402
from pmlib.messaging.typist import endpoint_mailbox  # noqa: E402
from pmlib.workers.send import worker_endpoint  # noqa: E402
from pmlib.workers.service import Workers as WorkerService  # noqa: E402
from pmlib.context import StdOutput  # noqa: E402
from pmlib.errors import NotFound, Refused  # noqa: E402
from pmlib.events.deliverer import Deliverer  # noqa: E402
from pmlib.gitrepo import GitRepo  # noqa: E402
from pmlib.home import project_slug  # noqa: E402
from pmlib.ledger.ledger import Ledger  # noqa: E402
from pmlib.messaging.mailbox import MailboxStore  # noqa: E402
from pmlib.project import approvals as approvals_mod  # noqa: E402
from pmlib.project.approvals import (  # noqa: E402
    GRANT_TTL_S,
    NOTICE_TOPIC,
    NOTIFY_TTL_S,
    Approvals,
    WorkerChannel,
    canonical_args,
    fingerprint,
)
from pmlib.project.outbox import Outbox  # noqa: E402
from pmlib.project.project import pm_name  # noqa: E402
from test_deliverer import _EventsFakeHc, _MarkFakeProcs  # noqa: E402
from test_pm_timers import _FakeCaller  # noqa: E402

SLUG = "project-a"
MIN = 60_000
HOUR = 3_600_000
ARGS = '{"remote": "origin", "ref": "main", "force": true}'


class Crash(BaseException):
    """A process dying in the middle of a step (not an error the approval code handles)."""


def _pm_mailbox(ctx, slug=SLUG) -> MailboxStore:
    return MailboxStore(ctx.home.project(slug).pm_mailbox, clock=ctx.clock)


def _approval_envelopes(mailbox: MailboxStore) -> list[dict]:
    """Every `event.approval` ever enqueued, from the mailbox's own journal (whatever state each reached)."""
    out = []
    if not mailbox.root.is_dir():
        return out
    for seg in sorted(mailbox.root.glob("*.jsonl")):
        for line in seg.read_text().splitlines():
            rec = json.loads(line)
            if rec.get("rec") == "enq" and rec["env"]["kind"] == "event.approval":
                out.append(rec["env"])
    return out


class FakeChannel(WorkerChannel):
    """A worker's endpoints in memory: `current` is where the worker is now ("" = unreachable); each endpoint keeps
    envelopes by idempotency key (as an endpoint mailbox dedupes them) with the state a drain would give them."""

    def __init__(self, current="hc:t31"):
        self.current = current
        self.boxes = {}   # target -> {key: [state, env]}
        self.sends = []   # (target, env) of every send

    def target(self, ctx, slug, task_id):
        return self.current

    def send(self, ctx, slug, task_id, target, env):
        self.sends.append((target, env))
        self.boxes.setdefault(target, {}).setdefault(env.idempotency_key, ["accepted", env])

    def state(self, ctx, slug, task_id, target, key):
        got = self.boxes.get(target, {}).get(key)
        return got[0] if got else None

    def withdraw(self, ctx, slug, task_id, target, key):
        got = self.boxes.get(target, {}).get(key)
        if got is None or got[0] in ("failed", "expired", "superseded"):
            return "gone"
        if got[0] in ("typed", "consumed", "answered"):
            return "typed"
        if got[0] == "accepted":
            got[0] = "superseded"
            return "gone"
        return "in_flight"

    def drain(self, target=None, to="typed"):
        """What the endpoint's drain does to everything queued there."""
        for t, box in self.boxes.items():
            if target in (None, t):
                for got in box.values():
                    if got[0] == "accepted":
                        got[0] = to

    def typed(self):
        return [(t, got[1]) for t, box in self.boxes.items() for got in box.values() if got[0] == "typed"]


class FakeTty:
    """The controlling terminal of a person who reads the code and types it back (or `answer`)."""

    def __init__(self, answer=None):
        self.answer = answer
        self.shown = ""

    def open(self):
        tty = self

        class Reader(io.StringIO):
            def readline(self_inner):
                if tty.answer is not None:
                    return tty.answer + "\n"
                code = tty.shown.rsplit("Type ", 1)[1].split(" ", 1)[0]
                return code + "\n"

        class Writer(io.StringIO):
            def write(self_inner, text):
                tty.shown += text
                return len(text)

        return Reader(), Writer()


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="pm-approvals-")
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name).resolve()
        self.clock = FakeClock(datetime.datetime(2026, 12, 5, 10, 0, 0))
        self.ctx = make_ctx(self.base, clock=self.clock)
        self.ctx.home.project(SLUG).ensure()
        self.mailbox = _pm_mailbox(self.ctx)
        self.mailbox.root.mkdir(parents=True, exist_ok=True)
        self.worker = FakeChannel()
        saved = list(approvals_mod._CHANNEL)
        approvals_mod.set_worker_channel(self.worker)
        self.addCleanup(lambda: approvals_mod._CHANNEL.__setitem__(slice(None), saved))
        self.box = Approvals(self.ctx, SLUG)

    def now(self) -> int:
        return int(self.clock.time() * 1000)

    def ask(self, requester="pm", tool="git push", args=ARGS, **kw):
        kw.setdefault("reason", "publish the release branch")
        return self.box.request(requester=requester, tool=tool, args=args, **kw)

    def cards(self, topic=None) -> list[dict]:
        path = self.ctx.home.project(SLUG).conversation
        if not path.is_file():
            return []
        rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
        return [e for e in rows if e.get("type") == "reminder" and (topic is None or e.get("topic") == topic)]

    def raw(self, approval_id) -> dict:
        with sqlite3.connect(self.box.path) as db:
            db.row_factory = sqlite3.Row
            return dict(db.execute("SELECT * FROM approvals WHERE id=?", (approval_id,)).fetchone())

    def grant_of(self, approval_id) -> str:
        envs = [e for e in _approval_envelopes(self.mailbox) if e["body"]["approval_id"] == approval_id
                and e["body"]["decision"] == "approved"]
        self.assertEqual(len(envs), 1)
        return envs[0]["body"]["grant"]


class Requests(Base):
    def test_a_request_is_stored_and_one_urgent_card_shows_the_exact_operation(self):
        rec = self.ask(risk="critical")
        self.assertTrue(rec["created"])
        self.assertEqual((rec["state"], rec["requester"], rec["tool"], rec["risk"]),
                         ("pending", "pm", "git push", "critical"))
        self.assertEqual(rec["args"], {"remote": "origin", "ref": "main", "force": True})   # kept verbatim
        self.assertEqual(rec["expires_ms"], self.now() + 24 * HOUR)                         # default 24h
        self.assertEqual(rec["card_pending"], 0)
        self.assertNotIn("grant_token", rec)
        card, = self.cards("approval")
        self.assertEqual(card["priority"], "urgent")
        self.assertIn("git push", card["title"])
        self.assertIn('"force": true', card["text"])                                         # the arguments spelled out
        self.assertIn(f"approval approve {rec['id']}", card["text"])
        self.assertEqual([a["id"] for a in card["actions"]], ["approve", "deny"])
        self.assertEqual(card["items"][0]["item"], f"approval:{rec['id']}")
        # the file is per project: another project's table knows nothing of it
        self.ctx.home.project("project-b").ensure()
        self.assertIsNone(Approvals(self.ctx, "project-b").get(rec["id"]))
        with self.assertRaises(NotFound):
            Approvals(self.ctx, "project-b").decide(rec["id"], "approved", by="user")

    def test_an_urgent_card_goes_even_in_quiet_hours_and_when_the_project_is_muted(self):
        Outbox(self.ctx, SLUG).mute("project", "")
        self.clock.set(datetime.datetime(2026, 12, 5, 23, 30))
        self.ask()
        self.assertEqual(len(self.cards("approval")), 1)

    def test_asking_again_is_idempotent_and_a_key_names_one_request_for_good(self):
        a = self.ask()
        b = self.ask(args='{"ref":"main","remote":"origin","force":true}')   # same operation, other spelling
        self.assertEqual((b["id"], b["created"]), (a["id"], False))
        self.assertEqual(len(self.cards("approval")), 1)                        # no second card
        other = self.ask(args='{"remote": "origin", "ref": "dev"}')
        self.assertNotEqual(other["id"], a["id"])
        k = self.ask(tool="rm -rf", args="build/", key="clean-1")
        self.box.decide(k["id"], "denied", by="user")
        again = self.ask(tool="rm -rf", args="build/", key="clean-1")        # a retry gets the answer, not a new ask
        self.assertEqual((again["id"], again["state"], again["created"]), (k["id"], "denied", False))
        with self.assertRaises(Refused) as cm:
            self.ask(tool="rm -rf", args="/", key="clean-1")
        self.assertIn("another operation", str(cm.exception))
        # without a key, an answered request does not block asking again later
        self.box.decide(a["id"], "denied", by="user")
        fresh = self.ask()
        self.assertTrue(fresh["created"])
        self.assertNotEqual(fresh["id"], a["id"])

    def test_bad_requests_are_refused(self):
        for kw, msg in (({"requester": "user"}, "PM or a task's worker"),
                        ({"tool": ""}, "--tool"),
                        ({"tool": "a\nb"}, "--tool"),
                        ({"risk": "low"}, "bad risk"),
                        ({"reason": ""}, "--reason"),
                        ({"ttl_s": 10}, "--ttl"),
                        ({"ttl_s": 8 * 86400}, "--ttl"),
                        ({"args": "x" * 9000}, "--args")):
            with self.subTest(msg=msg), self.assertRaises(Refused) as cm:
                self.ask(**kw)
            self.assertIn(msg, str(cm.exception))

    def test_canonical_args_ignore_spelling_but_not_values(self):
        self.assertEqual(canonical_args('{"b": 1, "a": [1, 2]}'), canonical_args('{"a":[1,2],"b":1}'))
        self.assertNotEqual(canonical_args('{"a": 1}'), canonical_args('{"a": "1"}'))
        self.assertEqual(canonical_args("rm -rf build/"), json.dumps("rm -rf build/"))


class Answers(Base):
    def test_approval_wakes_the_pm_with_a_one_use_grant_for_exactly_that_operation(self):
        rec = self.ask()
        out = self.box.decide(rec["id"], "approved", by="user", note="ok for today")
        self.assertEqual((out["state"], out["notify_pending"], out["notified"]), ("approved", "", "approved:pm"))
        env, = _approval_envelopes(self.mailbox)
        self.assertEqual((env["kind"], env["recipient"], env["body"]["decision"]),
                         ("event.approval", f"pm://{SLUG}", "approved"))
        self.assertEqual(env["idempotency_key"], f"approval:{SLUG}:{rec['id']}:approved")
        token = env["body"]["grant"]
        self.assertIn(f"approval consume {rec['id']} --token {token}", env["body"]["text"])
        row = self.raw(rec["id"])
        self.assertEqual(row["grant_token"], "")                                 # only its hash is kept here
        self.assertNotEqual(row["grant_hash"], "")
        self.assertNotIn(token, json.dumps(self.box.list(include_done=True)))
        # tampered arguments, another tool, a wrong token or another requester: refused, nothing changes
        for kw, msg in (({"args": '{"remote": "origin", "ref": "main", "force": false}'}, "other arguments"),
                        ({"tool": "git push --mirror"}, "other arguments"),
                        ({"token": "forged"}, "not its grant"),
                        ({"requester": "task:task-1"}, "belongs to pm")):
            with self.subTest(msg=msg), self.assertRaises(Refused) as cm:
                self.box.consume(rec["id"], **{"requester": "pm", "token": token, "tool": "git push",
                                               "args": ARGS, **kw})
            self.assertIn(msg, str(cm.exception))
            self.assertEqual(self.box.get(rec["id"])["state"], "approved")
        used = self.box.consume(rec["id"], requester="pm", token=token, tool="git push",
                                args='{"force":true,"ref":"main","remote":"origin"}')
        self.assertEqual((used["state"], used["consumed_ms"]), ("consumed", self.now()))
        with self.assertRaises(Refused) as cm:                                  # replay
            self.box.consume(rec["id"], requester="pm", token=token, tool="git push", args=ARGS)
        self.assertIn("one use is spent", str(cm.exception))
        self.assertEqual(len(_approval_envelopes(self.mailbox)), 1)              # released once, told once

    def test_denial_tells_the_requester_without_a_grant_and_ends_it(self):
        rec = self.ask()
        self.box.decide(rec["id"], "denied", by="user", note="not on a Saturday")
        env, = _approval_envelopes(self.mailbox)
        self.assertEqual(env["body"]["decision"], "denied")
        self.assertNotIn("grant", env["body"])
        self.assertIn("not on a Saturday", env["body"]["text"])
        for decision in ("approved", "denied"):
            with self.assertRaises(Refused) as cm:
                self.box.decide(rec["id"], decision, by="user")
            self.assertIn("already denied", str(cm.exception))
        with self.assertRaises(Refused):
            self.box.consume(rec["id"], requester="pm", token="x", tool="git push", args=ARGS)
        self.assertEqual(len(_approval_envelopes(self.mailbox)), 1)

    def test_an_unanswered_request_expires_as_a_denial_and_the_user_is_told(self):
        rec = self.ask(ttl_s=3600)
        self.clock.advance(3599)
        self.assertEqual(self.box.sweep()["expired"], [])
        self.clock.advance(1)
        self.assertEqual(self.box.sweep()["expired"], [rec["id"]])
        cur = self.box.get(rec["id"])
        self.assertEqual((cur["state"], cur["note"]), ("expired", "unanswered"))
        env, = _approval_envelopes(self.mailbox)
        self.assertEqual(env["body"]["decision"], "expired")
        self.assertIn("treat it as denied", env["body"]["text"])
        notice, = [i for i in Outbox(self.ctx, SLUG).status(include_done=True)["queued"]
                   + Outbox(self.ctx, SLUG).status(include_done=True).get("items", []) if i["topic"] == NOTICE_TOPIC]
        self.assertEqual(notice["priority"], "normal")                           # paced, not urgent
        with self.assertRaises(Refused) as cm:
            self.box.decide(rec["id"], "approved", by="user")
        self.assertIn("already expired", str(cm.exception))
        self.box.sweep()
        self.assertEqual(len(_approval_envelopes(self.mailbox)), 1)

    def test_an_approval_after_the_deadline_is_refused_even_before_any_sweep(self):
        rec = self.ask(ttl_s=60)
        self.clock.advance(61)
        with self.assertRaises(Refused):
            self.box.decide(rec["id"], "approved", by="user")
        self.assertEqual(self.box.get(rec["id"])["state"], "expired")
        self.assertEqual([e["body"]["decision"] for e in _approval_envelopes(self.mailbox)], ["expired"])

    def test_an_unused_grant_lapses(self):
        rec = self.ask()
        self.box.decide(rec["id"], "approved", by="user")
        token = self.grant_of(rec["id"])
        self.clock.advance(GRANT_TTL_S)
        with self.assertRaises(Refused) as cm:
            self.box.consume(rec["id"], requester="pm", token=token, tool="git push", args=ARGS)
        self.assertIn("is expired", str(cm.exception))
        cur = self.box.get(rec["id"])
        self.assertEqual((cur["state"], cur["note"]), ("expired", "grant unused"))
        self.assertEqual([e["body"]["decision"] for e in _approval_envelopes(self.mailbox)], ["approved", "expired"])

    def test_cancel_withdraws_an_open_request_or_an_unused_grant(self):
        a = self.ask(requester="task:task-1")
        self.box.cancel(a["id"], by="task:task-1", only_requester="task:task-1")
        self.assertEqual(self.box.get(a["id"])["state"], "cancelled")
        self.assertEqual(self.worker.sends, [])                                 # it cancelled itself: no event
        b = self.ask(requester="task:task-1", args="{}")
        with self.assertRaises(Refused) as cm:
            self.box.cancel(b["id"], by="task:task-3", only_requester="task:task-3")
        self.assertIn("only its requester", str(cm.exception))
        self.box.decide(b["id"], "approved", by="user")
        token = self.worker.boxes["hc:t31"][f"approval:{SLUG}:{b['id']}:approved"][1].body["grant"]
        self.box.cancel(b["id"], by="pm")                                       # the PM withdraws it
        box = self.worker.boxes["hc:t31"]
        self.assertEqual(box[f"approval:{SLUG}:{b['id']}:approved"][0], "superseded")   # never typed now
        self.assertIn(f"approval:{SLUG}:{b['id']}:cancelled", box)
        with self.assertRaises(Refused):
            self.box.consume(b["id"], requester="task:task-1", token=token, tool="git push", args="{}")
        with self.assertRaises(Refused):
            self.box.cancel(b["id"], by="pm")


class Workers(Base):
    def test_the_answer_wakes_the_worker_that_asked_and_only_it_can_use_the_grant(self):
        rec = self.ask(requester="task:task-1")
        self.box.decide(rec["id"], "approved", by="user")
        (target, env), = self.worker.sends
        self.assertEqual((target, env.kind, env.recipient.kind, env.recipient.target),
                         ("hc:t31", "event.approval", "worker", "task-1"))
        self.assertEqual(_approval_envelopes(self.mailbox), [])                 # not the PM's inbox
        # queued is not delivered: owed until the worker's mailbox says it was typed
        row = self.raw(rec["id"])
        self.assertEqual((row["notify_pending"], row["delivery_target"]), ("approved", "hc:t31"))
        self.worker.drain()
        self.clock.advance(30)
        self.box.sweep()
        self.assertEqual(self.box.get(rec["id"])["notified"], "approved:task:task-1@hc:t31")
        self.assertEqual(self.raw(rec["id"])["grant_token"], "")
        token = env.body["grant"]
        for who in ("pm", "task:task-3"):
            with self.assertRaises(Refused):
                self.box.consume(rec["id"], requester=who, token=token, tool="git push", args=ARGS)
        self.box.consume(rec["id"], requester="task:task-1", token=token, tool="git push", args=ARGS)
        self.assertEqual(self.box.get(rec["id"])["state"], "consumed")

    def test_review_3_a_send_that_fails_after_queueing_is_sent_again_not_dropped(self):
        rec = self.ask(requester="task:task-1")
        self.box.decide(rec["id"], "denied", by="user")
        self.worker.drain(to="failed")                                           # the terminal exited mid-drain
        self.worker.current = "hc:t32"                                           # the worker came back elsewhere
        self.clock.advance(30)
        self.box.sweep()
        self.assertEqual([t for t, _ in self.worker.sends], ["hc:t31", "hc:t32"])
        self.worker.drain("hc:t32")
        self.clock.advance(30)
        self.box.sweep()
        self.assertEqual(self.box.get(rec["id"])["notified"], "denied:task:task-1@hc:t32")
        self.assertEqual(len(self.worker.typed()), 1)

    def test_review_4_a_move_after_a_crash_types_one_decision_at_most_once(self):
        rec = self.ask(requester="task:task-1")
        real = FakeChannel.send

        def send_then_die(ch, *a):
            real(ch, *a)
            raise Crash()

        with mock.patch.object(FakeChannel, "send", send_then_die), self.assertRaises(Crash):
            self.box.decide(rec["id"], "approved", by="user")
        self.assertEqual(self.raw(rec["id"])["delivery_target"], "hc:t31")     # committed before it was sent
        self.worker.current = "hc:t32"
        self.box.sweep()
        self.worker.drain()
        typed = self.worker.typed()
        self.assertEqual([t for t, _ in typed], ["hc:t32"], typed)
        self.assertEqual(self.worker.boxes["hc:t31"][f"approval:{SLUG}:{rec['id']}:approved"][0], "superseded")

    def test_a_claimed_send_on_the_old_terminal_settles_before_anything_is_sent_again(self):
        rec = self.ask(requester="task:task-1")
        self.box.decide(rec["id"], "denied", by="user")
        self.worker.drain(to="claimed")                                          # a drain holds it
        self.worker.current = "hc:t32"
        self.clock.advance(30)
        self.box.sweep()
        self.assertEqual(len(self.worker.sends), 1)                              # waits: it may still be typed
        self.worker.boxes["hc:t31"][f"approval:{SLUG}:{rec['id']}:denied"][0] = "typed"
        self.clock.advance(30)
        self.box.sweep()
        self.assertEqual(self.box.get(rec["id"])["notify_pending"], "")
        self.assertEqual(len(self.worker.sends), 1)

    def test_review_5_an_unreachable_worker_keeps_its_grant_and_the_pm_is_told_once(self):
        self.worker.current = ""                                                 # a TUI pane, or no terminal
        rec = self.ask(requester="task:task-1")
        self.box.decide(rec["id"], "approved", by="user")
        for _ in range(10):                                                      # 10 minutes, no revocation
            self.clock.advance(60)
            self.box.sweep()
        cur = self.box.get(rec["id"])
        self.assertEqual((cur["state"], cur["notify_pending"]), ("approved", "approved"))
        held, = _approval_envelopes(self.mailbox)                               # told once, without the grant
        self.assertTrue(held["body"]["held"])
        self.assertNotIn("grant", held["body"])
        self.assertEqual(self.worker.sends, [])
        # the worker runs its gated command again: the grant is used through the hook, by identity and fingerprint
        used = self.box.consume(rec["id"], requester="task:task-1", token=None, tool="git push", args=ARGS, gate=True)
        self.assertEqual((used["state"], used["notify_pending"]), ("consumed", ""))

    def test_an_unreachable_worker_gets_it_when_back_and_nothing_is_given_up_before_the_deadline(self):
        self.worker.current = ""
        rec = self.ask(requester="task:task-1")
        self.box.decide(rec["id"], "denied", by="user")
        self.clock.advance(3600)
        self.box.sweep()
        self.worker.current = "hc:t40"
        self.clock.advance(60)
        self.box.sweep()
        self.assertEqual([t for t, _ in self.worker.sends], ["hc:t40"])

    def test_past_its_deadline_an_undelivered_answer_goes_to_the_pm_and_the_user_without_the_grant(self):
        self.worker.current = ""
        rec = self.ask(requester="task:task-1")
        self.box.decide(rec["id"], "denied", by="user")
        self.clock.advance(NOTIFY_TTL_S)
        self.box.sweep()
        cur = self.box.get(rec["id"])
        self.assertEqual((cur["notify_pending"], cur["notified"]), ("", "denied:pm"))
        self.assertIn("could not be delivered", _approval_envelopes(self.mailbox)[-1]["body"]["text"])
        card, = self.cards(NOTICE_TOPIC)
        self.assertEqual(card["priority"], "urgent")
        self.clock.advance(3600)
        self.box.sweep()
        self.assertEqual(len(self.cards(NOTICE_TOPIC)), 1)                       # bounded: nothing more

    def test_an_unused_grant_of_an_unreachable_worker_lapses_and_is_withdrawn(self):
        self.worker.current = ""
        rec = self.ask(requester="task:task-1")
        self.box.decide(rec["id"], "approved", by="user")
        self.clock.advance(GRANT_TTL_S)
        self.box.sweep()
        cur = self.box.get(rec["id"])
        self.assertEqual((cur["state"], cur["note"], cur["notify_pending"]), ("expired", "grant unused", "expired"))
        self.assertEqual(self.raw(rec["id"])["grant_token"], "")


class CrashRecovery(Base):
    def test_a_crash_before_the_card_leaves_it_owed_and_the_next_sweep_sends_it_once(self):
        with mock.patch.object(Outbox, "submit", side_effect=Crash()):
            with self.assertRaises(Crash):
                self.ask()
        rec, = self.box.list()
        self.assertEqual(self.raw(rec["id"])["card_pending"], 1)
        self.assertEqual(self.cards("approval"), [])
        self.assertEqual(self.box.sweep()["cards"], [rec["id"]])
        self.box.sweep()
        self.assertEqual(len(self.cards("approval")), 1)

    def test_a_crash_after_the_card_but_before_its_flag_cleared_sends_no_second_card(self):
        real = Outbox.submit

        def submit_then_die(box, **kw):
            real(box, **kw)
            raise Crash()

        with mock.patch.object(Outbox, "submit", submit_then_die):
            with self.assertRaises(Crash):
                self.ask()
        self.box.sweep()
        self.box.sweep()
        self.assertEqual(len(self.cards("approval")), 1)

    def test_a_crash_between_the_decision_and_its_event_is_finished_once_with_the_same_grant(self):
        rec = self.ask()
        real = MailboxStore.enqueue

        def enqueue_then_die(mb, *a, **kw):
            real(mb, *a, **kw)
            raise Crash()

        with mock.patch.object(MailboxStore, "enqueue", enqueue_then_die):
            with self.assertRaises(Crash):
                self.box.decide(rec["id"], "approved", by="user")
        row = self.raw(rec["id"])
        self.assertEqual((row["state"], row["notify_pending"]), ("approved", "approved"))
        token = _approval_envelopes(self.mailbox)[0]["body"]["grant"]
        with self.assertRaises(Refused) as cm:                                  # not usable until delivery is settled
            self.box.consume(rec["id"], requester="pm", token=token, tool="git push", args=ARGS)
        self.assertIn("not reached you yet", str(cm.exception))
        self.assertEqual(self.box.sweep()["events"], [rec["id"]])
        envs = _approval_envelopes(self.mailbox)
        self.assertEqual(len(envs), 1)                                          # the mailbox kept the first
        self.box.consume(rec["id"], requester="pm", token=token, tool="git push", args=ARGS)

    def test_a_crash_before_the_event_is_enqueued_is_finished_by_the_deliverer_sweep(self):
        rec = self.ask()
        with mock.patch.object(MailboxStore, "enqueue", side_effect=Crash()):
            with self.assertRaises(Crash):
                self.box.decide(rec["id"], "denied", by="user")
        self.assertEqual(_approval_envelopes(self.mailbox), [])
        Approvals(self.ctx, SLUG).sweep(pm_mailbox=self.mailbox)
        self.assertEqual([e["body"]["decision"] for e in _approval_envelopes(self.mailbox)], ["denied"])


class Races(Base):
    def _race(self, fn, n=8):
        start = threading.Barrier(n)
        results = []

        def run():
            start.wait()
            try:
                results.append(("ok", fn()))
            except Refused as err:
                results.append(("refused", str(err)))

        threads = [threading.Thread(target=run) for _ in range(n)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        return results

    def test_racing_answers_settle_once(self):
        rec = self.ask()
        results = self._race(lambda: Approvals(self.ctx, SLUG).decide(
            rec["id"], "approved" if threading.get_ident() % 2 else "denied", by="user"))
        self.assertEqual(sum(1 for r in results if r[0] == "ok"), 1, results)
        self.assertEqual(len(_approval_envelopes(self.mailbox)), 1)

    def test_racing_uses_of_one_grant_release_it_once(self):
        rec = self.ask()
        self.box.decide(rec["id"], "approved", by="user")
        token = self.grant_of(rec["id"])
        results = self._race(lambda: Approvals(self.ctx, SLUG).consume(
            rec["id"], requester="pm", token=token, tool="git push", args=ARGS))
        self.assertEqual(sum(1 for r in results if r[0] == "ok"), 1, results)


class Cli(Base):
    def setUp(self):
        super().setUp()
        self.ctx.home.project("project-b").ensure()
        ledger = Ledger(self.ctx)
        for tid, proj in (("task-1", SLUG), ("task-3", SLUG), ("task-2", "project-b")):
            ledger.save({"id": tid, "title": "t", "project": proj, "status": "in_progress", "log": [],
                         "repo": str(self.base / proj)})
        self.tty = FakeTty()          # a person at the terminal, who types the code shown
        self.ancestors = []

    @staticmethod
    def _no_tty():
        raise OSError("no controlling terminal")

    def run_cmd(self, caller=None, pane="hc:t9", env=None, **kw):
        if caller is None:
            kw.setdefault("project", SLUG)  # the user names the project (no agent terminal to take it from)
        ctx = make_ctx(self.base, clock=self.clock, out=StdOutput(), pane=pane if caller else "", env=env)
        ctx.caller = caller or _FakeCaller()
        ns = {"project": None, "repo": ".", "json": True, "all": False, "id": None, "tool": None, "args": "",
              "risk": "high", "reason": None, "ttl": None, "key": None, "note": None, "token": None, **kw}
        out = io.StringIO()
        code = 0
        tty = self.tty
        with contextlib.redirect_stdout(out), \
                mock.patch.object(approvals_cmd, "agent_ancestors", lambda: list(self.ancestors)), \
                mock.patch.object(approvals_cmd, "_open_tty", tty.open if tty else self._no_tty):
            try:
                approvals_cmd.cmd_approval(argparse.Namespace(**ns), ctx=ctx)
            except SystemExit as err:
                code = err.code if isinstance(err.code, int) else 1
                out.write(str(err.code if not isinstance(err.code, int) else ""))
        return code, out.getvalue()

    def request(self, caller, **kw):
        code, out = self.run_cmd(caller, approval_cmd="request", tool="git push", args=ARGS,
                                 reason="ship it", **kw)
        self.assertEqual(code, 0, out)
        return json.loads(out)

    def test_the_requester_is_who_runs_it_and_only_the_user_answers(self):
        pm = _FakeCaller(pm=SLUG)
        worker = _FakeCaller(task={"id": "task-1", "project": SLUG})
        other = _FakeCaller(task={"id": "task-3", "project": SLUG})
        mine = self.request(worker)
        pms = self.request(pm)
        self.assertEqual((mine["requester"], pms["requester"]), ("task:task-1", "pm"))
        self.assertTrue(self.ctx.home.deliver_wake(SLUG).exists())
        # no agent answers: not a worker (its own, another's or the PM's), not the PM (not even for a worker)
        for caller, target, msg in ((worker, mine, "the worker of task-1"), (worker, pms, "the worker of task-1"),
                                    (other, mine, "the worker of task-3"), (pm, mine, "the PM"),
                                    (pm, pms, "the PM")):
            for verb in ("approve", "deny"):
                with self.subTest(verb=verb, msg=msg, target=target["requester"]):
                    code, out = self.run_cmd(caller, approval_cmd=verb, id=target["id"])
                    self.assertEqual(code, 1)
                    self.assertIn(msg, out)
        self.assertEqual([r["state"] for r in Approvals(self.ctx, SLUG).list()], ["pending", "pending"])
        code, out = self.run_cmd(approval_cmd="approve", id=f"approval:{mine['id']}")   # the card's item works
        self.assertEqual(code, 0, out)
        self.assertEqual(json.loads(out)["state"], "approved")
        code, out = self.run_cmd(approval_cmd="deny", id=pms["id"], note="no")
        self.assertEqual(json.loads(out)["state"], "denied")

    def test_a_shell_started_by_an_agent_session_is_not_the_user(self):
        rec = self.request(_FakeCaller(pm=SLUG))
        for var in ("CLAUDECODE", "HERDR_PANE_ID", "HC_TERMINAL_ID", "CODEX_THREAD_ID"):
            with self.subTest(var=var):
                code, out = self.run_cmd(env={var: "1"}, approval_cmd="approve", id=rec["id"])
                self.assertEqual(code, 1)
                self.assertIn("carries an agent session", out)
        self.assertEqual(Approvals(self.ctx, SLUG).get(rec["id"])["state"], "pending")

    def test_an_unknown_or_unreadable_identity_is_refused(self):
        rec = self.request(_FakeCaller(pm=SLUG))
        for caller, msg in ((_FakeCaller(broken=True), "cannot tell whose terminal"),
                            (_FakeCaller(), "neither a project's PM nor a task's worker")):
            for kw in ({"approval_cmd": "approve", "id": rec["id"], "project": SLUG},
                       {"approval_cmd": "request", "tool": "x", "reason": "y", "project": SLUG},
                       {"approval_cmd": "cancel", "id": rec["id"], "project": SLUG}):
                with self.subTest(msg=msg, cmd=kw["approval_cmd"]):
                    code, out = self.run_cmd(caller, **kw)
                    self.assertEqual(code, 1)
                    self.assertIn(msg, out)
        self.assertEqual(Approvals(self.ctx, SLUG).get(rec["id"])["state"], "pending")

    def test_no_reach_into_another_project_or_another_agents_request(self):
        worker = _FakeCaller(task={"id": "task-1", "project": SLUG})
        other = _FakeCaller(task={"id": "task-3", "project": SLUG})
        code, out = self.run_cmd(worker, approval_cmd="request", tool="x", reason="y", project="project-b")
        self.assertEqual(code, 1)
        self.assertIn("cannot touch", out)
        theirs = self.request(other)
        pms = self.request(_FakeCaller(pm=SLUG))
        for target in (theirs, pms):
            code, out = self.run_cmd(worker, approval_cmd="cancel", id=target["id"])
            self.assertEqual(code, 1)
            self.assertIn("only its requester", out)
        code, out = self.run_cmd(worker, approval_cmd="ls")
        self.assertEqual(json.loads(out)["approvals"], [])                       # a worker lists its own only
        code, out = self.run_cmd(_FakeCaller(pm=SLUG), approval_cmd="ls")
        self.assertEqual(len(json.loads(out)["approvals"]), 2)
        b = Approvals(self.ctx, "project-b").request(requester="pm", tool="x", args="", reason="y")
        code, out = self.run_cmd(approval_cmd="approve", id=b["id"], project=SLUG)
        self.assertEqual(code, 1)                                               # not in this project's table
        self.assertEqual(Approvals(self.ctx, "project-b").get(b["id"])["state"], "pending")
        # the PM may withdraw a worker's request
        code, out = self.run_cmd(_FakeCaller(pm=SLUG), approval_cmd="cancel", id=theirs["id"])
        self.assertEqual(json.loads(out)["state"], "cancelled")

    def test_the_user_needs_no_approval_and_cannot_use_a_grant(self):
        code, out = self.run_cmd(approval_cmd="request", tool="x", reason="y", project=SLUG)
        self.assertEqual(code, 1)
        self.assertIn("the user needs none", out)
        rec = self.request(_FakeCaller(pm=SLUG))
        self.run_cmd(approval_cmd="approve", id=rec["id"])
        token = self.grant_of(rec["id"])
        code, out = self.run_cmd(approval_cmd="consume", id=rec["id"], token=token, tool="git push", args=ARGS,
                                 project=SLUG)
        self.assertEqual(code, 1)
        code, out = self.run_cmd(_FakeCaller(task={"id": "task-1", "project": SLUG}), approval_cmd="consume",
                                 id=rec["id"], token=token, tool="git push", args=ARGS)
        self.assertEqual(code, 1)
        self.assertIn("belongs to pm", out)
        code, out = self.run_cmd(_FakeCaller(pm=SLUG), approval_cmd="consume", id=rec["id"], token=token,
                                 tool="git push", args=ARGS)
        self.assertEqual(json.loads(out)["state"], "consumed")
        code, out = self.run_cmd(_FakeCaller(pm=SLUG), approval_cmd="consume", id=rec["id"], token=token,
                                 tool="git push", args=ARGS)
        self.assertEqual(code, 1)

    def test_text_output_tells_the_requester_to_end_its_turn(self):
        code, out = self.run_cmd(_FakeCaller(pm=SLUG), json=False, approval_cmd="request", tool="git push",
                                 args=ARGS, reason="ship it")
        self.assertEqual(code, 0, out)
        self.assertIn("Do not run the operation. End your turn now", out)


class WorkerDelivery(Base):
    """`commands.approvals.deliver_to_worker` (`TerminalChannel`): the task's own live terminal, or nothing."""

    def setUp(self):
        super().setUp()
        Ledger(self.ctx).save({"id": "task-1", "title": "t", "project": SLUG, "status": "in_progress", "log": [],
                               "repo": str(self.base / SLUG)})

    def set_task(self, tid, **kw):
        ledger = Ledger(self.ctx)
        raw = ledger.load(tid)
        raw.update(kw)
        ledger.save(raw)

    def test_only_a_live_terminal_of_the_task_in_this_project_is_a_target(self):
        ch = approvals_cmd.deliver_to_worker
        self.assertEqual(ch.target(self.ctx, SLUG, "task-1"), "")                # no terminal (a TUI pane)
        self.set_task("task-1", terminal="t31", pane="hc:t31")
        hc = mock.Mock()
        self.ctx.hc = hc
        hc.get_raw.return_value = {"state": "live"}
        self.assertEqual(ch.target(self.ctx, SLUG, "task-1"), "hc:t31")
        hc.get_raw.return_value = {"state": "exited"}
        self.assertEqual(ch.target(self.ctx, SLUG, "task-1"), "")
        hc.get_raw.return_value = {"state": "live"}
        self.assertEqual(ch.target(self.ctx, "project-b", "task-1"), "")         # another project
        self.assertEqual(ch.target(self.ctx, SLUG, "task-9"), "")                # no such task
        self.set_task("task-1", closed=True)
        self.assertEqual(ch.target(self.ctx, SLUG, "task-1"), "")


class ReviewWakeup(Base):
    """The P3 review's reproduction (review 3 and 4) on real endpoint mailboxes and the production drain."""

    def setUp(self):
        super().setUp()
        approvals_mod.set_worker_channel(approvals_cmd.deliver_to_worker)
        self.ledger = Ledger(self.ctx)
        self.ledger.save({"id": "task-1", "title": "preview", "project": SLUG, "status": "in_progress", "log": [],
                          "repo": str(self.base / SLUG)})
        self.attach("t31")
        self.request = self.ask(requester="task:task-1", tool="preview", args=["document"])

    def attach(self, term):
        task = self.ledger.load("task-1")
        task.update(terminal=term, pane=f"hc:{term}")
        self.ledger.save(task)
        self.ctx.hc.terminals[term] = {"state": "live", "status": {"state": "idle"}, "reported": True, "turn": 3}

    def worker_mailbox(self, term):
        return endpoint_mailbox(self.ctx, worker_endpoint(term))

    def drain(self, term):
        for item in self.worker_mailbox(term).active_items():
            WorkerService(self.ctx).drain_sends(term, [item.envelope.env_id])

    def test_review_3_worker_exit_after_enqueue_keeps_a_delivery(self):
        self.box.decide(self.request["id"], "denied", by="user")
        item, = self.worker_mailbox("t31").active_items()
        self.ctx.hc.terminals["t31"]["state"] = "exited"
        self.drain("t31")
        self.assertEqual(self.worker_mailbox("t31").get(item.envelope.env_id).state, "failed")
        self.attach("t32")
        self.clock.advance(180)
        Approvals(self.ctx, SLUG).sweep()
        self.assertEqual(self.box.get(self.request["id"])["notify_pending"], "denied")   # still owed
        self.assertEqual(len(self.worker_mailbox("t32").active_items()), 1)               # sent again
        self.drain("t32")
        Approvals(self.ctx, SLUG).sweep()
        self.assertEqual(self.box.get(self.request["id"])["notified"], "denied:task:task-1@hc:t32")
        written = [term for term, message in self.ctx.hc.sent if self.request["id"] in message]
        self.assertEqual(len(written), 1, written)

    def test_review_4_reattach_during_crash_recovery_wakes_at_most_once(self):
        queue = approvals_cmd.queue_send_for

        def enqueue_then_stop(*args, **kwargs):
            queue(*args, **kwargs)
            raise Crash()

        with mock.patch.object(approvals_cmd, "queue_send_for", enqueue_then_stop), self.assertRaises(Crash):
            self.box.decide(self.request["id"], "denied", by="user")
        self.attach("t32")
        Approvals(self.ctx, SLUG).sweep()
        for term in ("t31", "t32"):
            self.drain(term)
        written = [term for term, message in self.ctx.hc.sent if self.request["id"] in message]
        self.assertEqual(len(written), 1, f"same decision typed into {written}")


class UserOnly(Cli):
    """Review 1: only a person at an interactive terminal answers; clearing the environment does not make one."""

    def test_no_controlling_terminal_no_answer(self):
        rec = self.request(_FakeCaller(pm=SLUG))
        self.tty = None
        code, out = self.run_cmd(approval_cmd="approve", id=rec["id"])
        self.assertEqual(code, 1)
        self.assertIn("no controlling terminal", out)
        self.assertEqual(Approvals(self.ctx, SLUG).get(rec["id"])["state"], "pending")

    def test_the_code_must_be_typed_back(self):
        rec = self.request(_FakeCaller(pm=SLUG))
        self.tty = FakeTty(answer="yes")
        code, out = self.run_cmd(approval_cmd="approve", id=rec["id"])
        self.assertEqual(code, 1)
        self.assertIn("did not match", out)
        self.assertEqual(Approvals(self.ctx, SLUG).get(rec["id"])["state"], "pending")
        self.tty = FakeTty()
        code, out = self.run_cmd(approval_cmd="approve", id=rec["id"])
        self.assertEqual(json.loads(out)["state"], "approved")
        self.assertIn('"force": true', self.tty.shown)                           # the stored arguments were shown
        self.assertIn(rec["fingerprint"][:16], self.tty.shown)

    def test_a_command_an_agent_started_is_refused_before_anything_is_shown(self):
        rec = self.request(_FakeCaller(pm=SLUG))
        self.ancestors = ["claude (pid 4242)"]
        code, out = self.run_cmd(approval_cmd="deny", id=rec["id"])
        self.assertEqual(code, 1)
        self.assertIn("started by an agent", out)
        self.assertEqual(self.tty.shown, "")
        self.assertEqual(Approvals(self.ctx, SLUG).get(rec["id"])["state"], "pending")

    def test_agent_ancestors_reads_the_process_chain_and_fails_closed(self):
        table = {500: (400, "python3 pm.py approval approve ap-1"), 400: (300, "/bin/zsh -c pm.py"),
                 300: (200, "node /opt/lib/node_modules/@x/claude --resume"), 200: (1, "/bin/zsh -l")}
        with mock.patch.object(approvals_cmd, "_process_table", lambda: table):
            self.assertEqual(approvals_cmd.agent_ancestors(500), ["claude (pid 300)"])
            self.assertEqual(approvals_cmd.agent_ancestors(400), ["claude (pid 300)"])
            self.assertEqual(approvals_cmd.agent_ancestors(300), [])
        with mock.patch.object(approvals_cmd, "_process_table", side_effect=OSError("no ps")):
            self.assertTrue(approvals_cmd.agent_ancestors(500))                  # unreadable: refused

    def test_a_real_subprocess_with_a_cleared_environment_cannot_approve(self):
        # The subprocess reads the real clock: request at real time so the approval is still pending when it
        # sweeps, and the refusal comes from the user-only gate rather than from expiry.
        self.clock.set(datetime.datetime.now())
        rec = self.request(_FakeCaller(pm=SLUG))
        env = {"PATH": "/usr/bin:/bin", "HOME": str(self.base), "PM_HOME": str(self.base / "ledger")}
        p = subprocess.run([sys.executable, str(SCRIPTS / "pm.py"), "approval", "approve", rec["id"],
                            "--project", SLUG], env=env, cwd=str(self.base), capture_output=True, text=True,
                           stdin=subprocess.DEVNULL, start_new_session=True, timeout=60)
        self.assertNotEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertRegex(p.stdout + p.stderr, "no controlling terminal|started by an agent")
        self.assertEqual(Approvals(self.ctx, SLUG).get(rec["id"])["state"], "pending")


class _GateCaller:
    """A worker or PM identity for the hook; what the rest of the hook asks of a caller answers 'not that'."""

    def __init__(self, inner):
        self._inner = inner

    def own_pm_record(self, cwd=None):
        return self._inner.own_pm_record(cwd)

    @property
    def own_task(self):
        return self._inner.own_task

    def __getattr__(self, name):
        return lambda *a, **k: None


class Gate(Base):
    """Review 2: a gated shell command of a PM or worker becomes a request and runs only on its approval, once."""

    def setUp(self):
        super().setUp()
        Ledger(self.ctx).save({"id": "task-1", "title": "t", "project": SLUG, "status": "in_progress", "log": [],
                               "repo": str(self.base / SLUG)})

    def hook(self, command, caller=None, config=None, tool="Bash"):
        ctx = make_ctx(self.base, clock=self.clock, out=StdOutput(), pane="hc:t9", env={"HERDR_ENV": "1"})
        ctx.caller = _GateCaller(caller or _FakeCaller(task={"id": "task-1", "project": SLUG}))
        if config is not None:
            ctx.config.get = lambda key, default=None: config.get(key, default)
        data = {"tool_name": tool, "tool_input": {"command": command, "description": "ship the fix"},
                "cwd": str(self.base)}
        out = io.StringIO()
        with contextlib.redirect_stdout(out), mock.patch.object(hooks, "read_hook_stdin", lambda: data):
            hooks.cmd_hook_pre_tool(argparse.Namespace(), ctx=ctx)
        text = out.getvalue().strip()
        if not text:
            return None
        return json.loads(text)["hookSpecificOutput"]

    def test_a_gated_command_is_asked_for_waits_and_then_passes_exactly_once(self):
        command = "git push --force origin feat/x"
        out = self.hook(command)
        self.assertEqual(out["permissionDecision"], "deny")
        self.assertIn("needs the user's approval", out["permissionDecisionReason"])
        rec, = self.box.list()
        self.assertEqual((rec["requester"], rec["tool"], rec["args"], rec["reason"]),
                         ("task:task-1", "shell", command, "ship the fix"))
        self.assertEqual(len(self.cards("approval")), 1)
        out = self.hook(command)                                                  # asked again: still waiting
        self.assertIn(f"waits for the user's approval {rec['id']}", out["permissionDecisionReason"])
        self.assertEqual(len(self.box.list()), 1)
        self.box.decide(rec["id"], "approved", by="user")
        self.assertIsNone(self.hook("git fetch origin"))                          # an ungated command ...
        self.assertEqual(len(self.box.list()), 1)                                 # ... asks nothing
        out = self.hook(command.replace("feat/x", "feat/y"))                     # another gated command: its own ask
        self.assertEqual(out["permissionDecision"], "deny")
        self.assertIsNone(self.hook(command))                                     # the approved one passes ...
        self.assertEqual(self.box.get(rec["id"])["state"], "consumed")
        out = self.hook(command)                                                  # ... once
        self.assertEqual(out["permissionDecision"], "deny")
        self.assertIn("needs the user's approval", out["permissionDecisionReason"])

    def test_a_denied_command_stays_refused_and_ungated_commands_are_untouched(self):
        self.assertIsNone(self.hook("git status && pytest -q"))
        self.assertIsNone(self.hook("rm -rf build/"))
        self.assertEqual(self.box.list(include_done=True), [])
        out = self.hook("git push origin main")
        rec, = self.box.list()
        self.box.decide(rec["id"], "denied", by="user")
        out = self.hook("git push origin main")                                   # a new ask, never a run
        self.assertEqual(out["permissionDecision"], "deny")

    def test_another_requester_cannot_use_the_grant_and_an_unknown_session_is_refused(self):
        command = "rm -rf ~"
        self.hook(command)
        rec, = self.box.list()
        self.box.decide(rec["id"], "approved", by="user")
        out = self.hook(command, caller=_FakeCaller(pm=SLUG))                    # the PM: its own ask, not task-1's
        self.assertEqual(out["permissionDecision"], "deny")
        self.assertEqual(self.box.get(rec["id"])["state"], "approved")
        out = self.hook(command, caller=_FakeCaller())
        self.assertEqual(out["permissionDecision"], "deny")
        self.assertIn("cannot ask for it", out["permissionDecisionReason"])

    def test_the_gate_follows_config(self):
        self.assertIsNone(self.hook("git push --force", config={"approval_gate": []}))
        out = self.hook("make deploy", config={"approval_gate": [r"\bmake\s+deploy\b"]})
        self.assertEqual(out["permissionDecision"], "deny")


class ReviewRegressions(Base):
    def test_review_6_deadlines_are_checked_with_the_clock_read_after_the_lock(self):
        rec = self.ask(ttl_s=60)
        hold = sqlite3.connect(self.box.path, isolation_level=None)
        hold.execute("BEGIN IMMEDIATE")
        result = []

        def answer():
            try:
                result.append(Approvals(self.ctx, SLUG).decide(rec["id"], "approved", by="user")["state"])
            except Refused as err:
                result.append(str(err))

        t = threading.Thread(target=answer)
        t.start()
        time.sleep(0.3)                     # the answer waits for the lock ...
        self.clock.advance(61)              # ... while the deadline passes
        hold.execute("ROLLBACK")
        hold.close()
        t.join(10)
        self.assertIn("already expired", result[0])
        self.assertEqual(self.box.get(rec["id"])["state"], "expired")

    def test_review_6_a_grant_used_after_its_expiry_while_waiting_for_the_lock_is_refused(self):
        rec = self.ask()
        self.box.decide(rec["id"], "approved", by="user")
        token = self.grant_of(rec["id"])
        self.clock.advance(GRANT_TTL_S - 1)
        hold = sqlite3.connect(self.box.path, isolation_level=None)
        hold.execute("BEGIN IMMEDIATE")
        result = []

        def use():
            try:
                result.append(Approvals(self.ctx, SLUG).consume(rec["id"], requester="pm", token=token,
                                                                tool="git push", args=ARGS)["state"])
            except Refused as err:
                result.append(str(err))

        t = threading.Thread(target=use)
        t.start()
        time.sleep(0.3)
        self.clock.advance(2)
        hold.execute("ROLLBACK")
        hold.close()
        t.join(10)
        self.assertIn("is expired", result[0])

    def test_review_7_numbers_are_never_rounded_into_one_fingerprint(self):
        a, b = '{"amount": 1.00000000000000001}', '{"amount": 1.0}'
        self.assertNotEqual(canonical_args(a), canonical_args(b))
        self.assertNotEqual(fingerprint(SLUG, "pm", "pay", canonical_args(a)),
                            fingerprint(SLUG, "pm", "pay", canonical_args(b)))
        self.assertEqual(canonical_args('{"n": 12345678901234567890123, "x": 1e400}'),
                         '{"n":12345678901234567890123,"x":1e400}')
        self.assertEqual(canonical_args('{"b": 0.1, "a": 2}'), canonical_args('{ "a":2,"b":0.1 }'))
        rec = self.ask(tool="pay", args=a)
        self.assertEqual(rec["args"], '{"amount":1.00000000000000001}')         # kept as text: no float
        card, = self.cards("approval")
        self.assertIn("1.00000000000000001", card["text"])
        other = self.ask(tool="pay", args=b)
        self.assertNotEqual(other["id"], rec["id"])
        self.box.decide(rec["id"], "approved", by="user")
        token = self.grant_of(rec["id"])
        with self.assertRaises(Refused):
            self.box.consume(rec["id"], requester="pm", token=token, tool="pay", args=b)
        self.box.consume(rec["id"], requester="pm", token=token, tool="pay", args=a)
        self.assertEqual(canonical_args("NaN"), json.dumps("NaN"))                # not a number: plain text

    def test_review_8_approval_cards_come_only_from_the_approval_module(self):
        box = Outbox(self.ctx, SLUG)
        for topic in ("approval", "approval.notice", "approval.anything"):
            with self.subTest(topic=topic), self.assertRaises(Refused) as cm:
                box.submit(topic=topic, priority="urgent", item_key="approval:ap-0000000000",
                           dedupe_key=f"forged:{topic}", body={"title": "Approve?", "text": "rm -rf /"})
            self.assertIn("reserved", str(cm.exception))
        self.assertEqual(self.cards(), [])
        # the PM's CLI cannot either
        ctx = make_ctx(self.base, clock=self.clock, out=StdOutput(), pane="hc:t9")
        ctx.caller = _FakeCaller(pm=SLUG)
        ns = argparse.Namespace(outbox_cmd="send", project=None, repo=".", json=True, text="approve me",
                                title=None, topic="approval", priority="urgent", item="approval:ap-0000000000",
                                key=None)
        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(SystemExit):
            outbox_cmd.cmd_outbox(ns, ctx=ctx)
        self.assertEqual(self.cards(), [])

    def test_review_8_a_request_card_is_rendered_from_its_record_not_its_notice(self):
        rec = self.ask()
        card, = self.cards("approval")
        box = Outbox(self.ctx, SLUG)
        # even a notice submitted internally with a forged text shows the stored operation
        box.submit(topic="approval", priority="urgent", item_key=f"approval:{rec['id']}", internal=True,
                   dedupe_key="test:forged", body={"approval": rec["id"], "title": "x", "text": "harmless"})
        forged = self.cards("approval")[-1]
        self.assertNotIn("harmless", forged["text"])
        self.assertIn('"force": true', forged["text"])
        self.assertEqual(forged["items"][0]["item"], f"approval:{rec['id']}")


class DelivererRuns(unittest.TestCase):
    """The deliverer expires approvals on time and types an answer into the idle PM: the PM resumes on it."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="pm-approvals-deliver-")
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

    def ctx(self):
        c = make_ctx(self.base, pane="hc:t20", hc=self.hc, tui=FakeTui(agents=[]), git=self.git, procs=self.procs,
                     clock=self.clock, out=StdOutput())
        c.caller = Caller(c)
        return c

    def deliver(self, *pm_states):
        self.hc.pm_states[:] = [*pm_states, "gone"]
        events_cmds = events_cmd
        events_cmds.cmd_deliver(argparse.Namespace(project=self.repo, dry_run=False, since=None), ctx=self.ctx())

    def approval_sends(self):
        return [c for c in self.hc.hc_calls if c[0] == "send" and "[from pm.py approval" in c[-1]]

    def test_an_approval_is_typed_into_the_idle_pm_once(self):
        box = Approvals(self.ctx(), self.slug)
        rec = box.request(requester="pm", tool="git push", args=ARGS, reason="ship it")
        self.deliver("idle", "idle")                                             # the card wakes no one
        self.assertEqual(self.approval_sends(), [])
        box.decide(rec["id"], "approved", by="user")
        self.deliver("working", "idle", "idle", "idle")
        send, = self.approval_sends()
        self.assertEqual(send[1:3], ("--if", "idle"))
        self.assertIn(f"Approval {rec['id']} APPROVED", send[-1])
        self.assertIn("--token", send[-1])
        self.deliver("idle", "idle", "idle")
        self.assertEqual(len(self.approval_sends()), 1)

    def test_the_deliverer_expires_a_request_on_time_and_waits_no_longer_than_its_deadline(self):
        box = Approvals(self.ctx(), self.slug)
        rec = box.request(requester="pm", tool="git push", args=ARGS, reason="ship it", ttl_s=120)
        d = Deliverer(self.ctx(), self.repo, slug=self.slug)
        self.assertLessEqual(d.timers_look(), 60.0)
        self.clock.advance(120)
        d.timers_look()
        self.assertEqual(Approvals(self.ctx(), self.slug).get(rec["id"])["state"], "expired")
        mb = _pm_mailbox(self.ctx(), self.slug)
        self.assertEqual([e["body"]["decision"] for e in _approval_envelopes(mb)], ["expired"])


if __name__ == "__main__":
    unittest.main()
