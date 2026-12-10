"""The agent hooks pm.py installs, and the herdr TUI paths they and the commands take (Stage 6a, wave 6a3).

Moved from test_pm.py's TakenIn (the turn hook records words a turn took in while it worked), TerminalUI (a PM in
the herdr terminal UI: reviewers in tabs, rotate, hooks that must not take another project's session for the PM)
and PmQuestionCardsAndStaleBlockedTest (the PreToolUse hook turning AskUserQuestion into a question card, and how
`send` / `update --send` unblock a worker's blocked task). Every test builds its own Context with make_ctx: FakeHc,
a FakeTui (or a subclass of it here), FakeProcs recording the background pm.py it would start, its own ledger home;
hooks and commands run on that Context through legacy_ctx.bound / run_main, so no module global of pm survives a
test. TakenIn's standalone failure (a CLAUDE_CODE_SESSION_ID in the environment of whoever ran the tests made the turn
hook write the registration lock) cannot happen here: the Context's environment is the test's own.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime
import io
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

SCRIPTS = Path(__file__).resolve().parent.parent / "src"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

from fakes import FakeClock, FakeHc, FakeTui, make_ctx  # noqa: E402
from fakes import run_main  # noqa: E402
from pmlib import cli, hooks  # noqa: E402
from pmlib.osutil import file_text  # noqa: E402
from pmlib.caller import Caller  # noqa: E402
from pmlib.context import StdOutput, SystemClock  # noqa: E402
from pmlib.discord import replied_on_discord  # noqa: E402
from pmlib.events.deliver import Delivery  # noqa: E402
from pmlib.gitrepo import GitRepo  # noqa: E402
from pmlib.home import project_slug  # noqa: E402
from pmlib.ledger.ledger import Ledger  # noqa: E402
from pmlib.ledger.question import QUESTION_FIELDS  # noqa: E402
from pmlib.manager.handover import conversation_tail, handover_talk, unanswered  # noqa: E402
from pmlib.manager.rotate import retire_name  # noqa: E402
from pmlib.project.conversation import Conversation, RECEIPT_LIMIT, RECEIPT_TEXT_LIMIT, read_receipts  # noqa: E402
from pmlib.project.project import ProjectRegistry, pm_name  # noqa: E402
from pmlib.project.readmodel import Projects, answered_tasks  # noqa: E402
from pmlib.views import state as state_view  # noqa: E402
from pmlib.terminals.tui import TuiHost  # noqa: E402
from pmlib.workers.lifecycle import end_worker_for  # noqa: E402


def command(ctx, *argv):
    """Run `pm.py <argv>`'s command function on ctx, as test_pm.py called pm.cmd_<x>(parsed args) directly: its
    return value, SystemExit propagates. Its stdout is dropped."""
    a = cli.build_parser().parse_args(list(argv))
    mod, fn_name = cli.COMMANDS[a.cmd]
    with contextlib.redirect_stdout(io.StringIO()):
        return getattr(mod, fn_name)(a, ctx=ctx)


class TakenIn(unittest.TestCase):
    """Words that came in while a turn worked: Claude Code takes them into the turn as queued_command rows of its
    transcript, which no hook sees. The turn hook records them when the turn ends, before the reply, once each."""

    BASE = datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0) - datetime.timedelta(hours=2)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="pm-hooks-taken-")
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name).resolve()
        self.git = GitRepo(worktree_base=self.base / "worktrees")
        self.repo = self.git.project_root(tempfile.mkdtemp(dir=self.base))
        self.dir = Path(tempfile.mkdtemp(dir=self.base))
        self.pane = "hc:t7"
        self.hc_terminal = ""
        self.hc = FakeHc()
        self.tail = mock.patch.multiple(hooks, TAKEN_IN_TAIL=hooks.TAKEN_IN_TAIL, TAKEN_IN_MORE=hooks.TAKEN_IN_MORE)
        self.tail.start()
        self.addCleanup(self.tail.stop)
        self.clock = SystemClock()
        self.ctx = self.make()
        self.ctx.home.registrations.mkdir(parents=True, exist_ok=True)
        self.reg = self.ctx.home.registration(project_slug(self.repo))
        self.reg.write_text(json.dumps({"name": pm_name(self.repo), "pane": "hc:t7",
                                        "project": Path(self.repo).name, "repo": self.repo}))
        self.n = 0

    def make(self, pane=None):
        """A Context for one hook process: terminal self.pane (no herdr-core terminal id unless self.hc_terminal),
        the real clock (the rows are timed from now), the test's ledger home."""
        ctx = make_ctx(self.base, pane=pane or self.pane, hc=self.hc, git=self.git, clock=self.clock,
                       out=StdOutput())
        ctx.hc_terminal = self.hc_terminal
        ctx.caller = Caller(ctx)
        return ctx

    def at(self, minute):
        return (self.BASE + datetime.timedelta(minutes=minute)).isoformat().replace("+00:00", ".123Z")

    def local(self, minute):
        return (self.BASE + datetime.timedelta(minutes=minute)).astimezone().strftime("%Y-%m-%d %H:%M:%S")

    def prompt(self, minute, text):
        self.n += 1
        return {"type": "user", "uuid": f"u{self.n}", "timestamp": self.at(minute), "isSidechain": False,
                "message": {"role": "user", "content": text}}

    def reply(self, minute, text="…"):
        self.n += 1
        return {"type": "assistant", "uuid": f"a{self.n}", "timestamp": self.at(minute), "isSidechain": False,
                "message": {"content": [{"type": "text", "text": text}]}}

    def queued(self, minute, prompt, uuid=None, kind="human", mode="prompt", **extra):
        self.n += 1
        attachment = {"type": "queued_command", "prompt": prompt, "commandMode": mode, "origin": {"kind": kind},
                      "source_uuid": f"s{self.n}", "timestamp": self.at(minute), **extra}
        return {"type": "attachment", "uuid": uuid or f"q{self.n}", "parentUuid": None, "timestamp": self.at(minute),
                "sessionId": "x", "isSidechain": False, "attachment": attachment}

    def write(self, rows, name="session.jsonl", append=False):
        path = self.dir / name
        with open(path, "a" if append else "w") as f:
            f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        return str(path)

    def hook_raw(self, stdin, pane=None):
        """The turn hook, in a process of its own (a fresh Context), with stdin as Claude Code gives it."""
        out = io.StringIO()
        with mock.patch.object(sys, 'stdin', io.StringIO(stdin)), contextlib.redirect_stdout(out):
            hooks.cmd_hook_turn(None, ctx=self.make(pane))
        return out.getvalue()

    def hook(self, event, pane=None, **payload):
        return self.hook_raw(json.dumps({"hook_event_name": event, **payload}), pane=pane)

    def conversation(self, repo=None):
        return Conversation(self.ctx, repo or self.repo).events()

    def record(self, kind, at=None, **fields):
        return Conversation(self.ctx, self.repo).record(kind, at=at, **fields)

    def said(self):
        return [(e["type"], e.get("text")) for e in self.conversation() if e.get("type") in ("user", "agent", "pm")]

    def project_dir(self):
        return self.ctx.home.project_for(self.repo).ensure()

    # What a Claude coordinator reads mid-turn (a queued_command row; no UserPromptSubmit) is caught up by the
    # Stop hook and belongs to the turn ending then: that turn's closure settles it (G5), not the next turn's.
    def mid_turn_pm(self):
        """An app PM in hc:t7 that reports status, for the mid-turn read tests below."""
        # Mailbox delivery and the queued_command rows refer to the same simulated turn.
        self.clock = FakeClock(self.BASE.astimezone().replace(tzinfo=None))
        self.hc = FakeHc(terminals={"t7": {"address": "t7", "state": "live", "agent": "claude",
                                           "status": {"state": "idle"}, "turn": 1}})
        self.ctx = self.make()
        rec = json.loads(self.reg.read_text())
        rec.update({"terminal": "t7", "runtime": "hc", "app_pm": True, "seat": True, "agent": "claude",
                    "endpoint": {"runtime": "hc", "machine": None, "terminal": "t7", "epoch": 1}, "epoch": 1})
        self.reg.write_text(json.dumps(rec))

    def mid_tracker(self):
        from pmlib.project.turn_state import TurnTracker
        return TurnTracker(self.make(), self.repo)

    def mid_drive(self):
        from pmlib.events.supervisor import EndpointDriver
        reg = self.ctx.store.registration(project_slug(self.repo)) or {}
        EndpointDriver(self.make(), self.repo).drive_pm_endpoint(reg, self.hc.get_raw("t7"))

    def mid_send(self, msg_id, text):
        env_id = self.mid_tracker().send_user_message(msg_id=msg_id, text=text)["env_id"]
        self.mid_drive()
        return env_id

    def mid_state(self, env_id):
        return self.mid_tracker().pm_mailbox.get(env_id).state

    def test_a_message_read_mid_turn_is_answered_when_that_turn_closes(self):
        self.mid_turn_pm()
        e1 = self.mid_send("u-1", "first question")
        opening = self.hc.sent[-1][1]
        path = self.write([self.prompt(0, opening)])
        self.hook("UserPromptSubmit", prompt=opening, transcript_path=path)
        e2 = self.mid_send("u-2", "and one more thing")  # typed while the turn works: read at a tool boundary
        self.write([self.reply(1), self.queued(2, self.hc.sent[-1][1]), self.reply(3, "answers to both")], append=True)
        self.hook("Stop", last_assistant_message="answers to both", transcript_path=path)
        self.assertEqual((self.mid_state(e1), self.mid_state(e2)), ("answered", "answered"))
        self.assertEqual([it.envelope.body.get("text") for it in self.mid_tracker().pm_mailbox.unanswered_user_items()], [])
        self.assertIn(("user", "and one more thing"), self.said())

    def test_mid_turn_terminal_repeat_beside_ui_echo(self):
        self.mid_turn_pm()
        self.mid_send("message-a", "好")
        payload = self.hc.sent[-1][1]
        path = self.write([self.prompt(0, "开始")])
        self.hook("UserPromptSubmit", prompt="开始", transcript_path=path)
        self.write([self.queued(0, "好"), self.queued(0, payload), self.reply(1)], append=True)
        self.hook("Stop", last_assistant_message="完成", transcript_path=path)
        same = [r for r in self.conversation() if r.get("type") == "user" and r["text"] == "好"]
        self.assertEqual([r.get("msg_id") for r in same], ["message-a", None])

    def test_the_supervisor_closing_the_turn_before_the_stop_hook_still_settles_it(self):
        self.mid_turn_pm()
        from pmlib.events.supervisor import ProjectSupervisor
        self.mid_send("u-1", "first question")
        opening = self.hc.sent[-1][1]
        path = self.write([self.prompt(0, opening)])
        self.hook("UserPromptSubmit", prompt=opening, transcript_path=path)
        e2 = self.mid_send("u-2", "and one more thing")
        reg = self.ctx.store.registration(project_slug(self.repo)) or {}
        sup = ProjectSupervisor(self.make(), self.repo)
        row = self.hc._mutable_dict("t7")
        row.update({"status": {"state": "working"}, "status_ms": 2_000})
        sup.observe_and_reduce(reg, self.hc.get_raw("t7"))
        row.update({"status": {"state": "idle"}, "turn": 2, "status_ms": 5_000})
        sup.observe_and_reduce(reg, self.hc.get_raw("t7"))  # hc idle closes the turn first
        self.assertEqual(self.mid_state(e2), "typed")  # not read yet: no hook has seen it
        self.write([self.reply(1), self.queued(2, self.hc.sent[-1][1]), self.reply(3, "answers to both")], append=True)
        self.hook("Stop", last_assistant_message="answers to both", transcript_path=path)
        self.assertEqual(self.mid_state(e2), "answered")

    def test_a_batch_read_mid_turn_is_settled_with_that_turn_not_the_next(self):
        self.mid_turn_pm()
        from pmlib.events.deliver import Delivery
        from pmlib.messaging.address import LogicalAddress
        from pmlib.messaging.envelope import P4_BATCH, Envelope, new_env_id
        from pmlib.messaging.principal import Principal
        slug = project_slug(self.repo)
        self.mid_send("u-1", "first question")
        opening = self.hc.sent[-1][1]
        path = self.write([self.prompt(0, opening)])
        self.hook("UserPromptSubmit", prompt=opening, transcript_path=path)
        self.record("event", by="worker-1", text="task #7 finished", source="worker", wake=True)
        dlv = Delivery(self.make(), self.repo, settle=0)
        start, end, items = dlv.pending_batch()
        now_ms = int(self.ctx.clock.time() * 1000)
        env_id = new_env_id(now_ms)
        text = dlv.batch_text(start, end, items, env_id=env_id)
        self.mid_tracker().pm_mailbox.enqueue(Envelope(
            env_id=env_id, idempotency_key=f"batch:{slug}:{start}-{end}", schema_version=1, created_ms=now_ms,
            kind="event.batch", sender=Principal.supervisor(slug), recipient=LogicalAddress.pm(slug), project=slug,
            cause={"kind": "deliver_batch"}, priority=P4_BATCH, body={"text": text, "start": start, "end": end},
            require_reply=True,
        ), initial_state="typed")
        self.write([self.reply(1), self.queued(2, text), self.reply(3, "noted #7")], append=True)
        self.hook("Stop", last_assistant_message="noted #7", transcript_path=path)
        self.assertEqual(self.mid_state(env_id), "answered")  # an interrupt of the next turn cannot send it back now
        item = self.mid_tracker().pm_mailbox.get(env_id)
        self.assertEqual(item.meta.get("turn_outcome"), "replied")

    def mid_turn_stopped_by_the_user(self, closed_by_supervisor):
        """A turn that read "and one more thing" mid-turn and was then stopped with Esc: no Stop hook comes."""
        self.mid_turn_pm()
        from pmlib.events.supervisor import ProjectSupervisor
        self.mid_send("u-1", "first question")
        opening = self.hc.sent[-1][1]
        path = self.write([self.prompt(0, opening)])
        self.hook("UserPromptSubmit", prompt=opening, transcript_path=path)
        e2 = self.mid_send("u-2", "and one more thing")
        self.write([self.reply(1), self.queued(2, self.hc.sent[-1][1])], append=True)
        if closed_by_supervisor:
            reg = self.ctx.store.registration(project_slug(self.repo)) or {}
            sup = ProjectSupervisor(self.make(), self.repo)
            row = self.hc._mutable_dict("t7")
            row.update({"status": {"state": "working"}, "status_ms": 2_000})
            sup.observe_and_reduce(reg, self.hc.get_raw("t7"))
            row.update({"status": {"state": "idle"}, "turn": 2, "status_ms": 5_000})
            sup.observe_and_reduce(reg, self.hc.get_raw("t7"))
        self.assertEqual(self.mid_state(e2), "typed")  # no hook has seen it read
        return path, e2

    def settled_at_the_next_prompt(self, closed_by_supervisor):
        # The next UserPromptSubmit catches up with what the stopped turn read: it belongs to that turn, which has
        # closed (the supervisor saw hc idle, or the new turn's start closes it), not to the turn starting now.
        path, e2 = self.mid_turn_stopped_by_the_user(closed_by_supervisor)
        self.write([self.prompt(4, "typed in the terminal")], append=True)
        self.hook("UserPromptSubmit", prompt="typed in the terminal", transcript_path=path)
        self.assertEqual(self.mid_tracker().read().get("phase"), "working")  # the new turn is running
        self.assertEqual(self.mid_state(e2), "answered")
        self.assertIn(("user", "and one more thing"), self.said())

    def test_what_a_turn_with_no_stop_hook_read_is_settled_at_the_next_prompt(self):
        self.settled_at_the_next_prompt(closed_by_supervisor=True)

    def test_what_a_turn_nobody_closed_read_is_settled_when_the_next_prompt_closes_it(self):
        self.settled_at_the_next_prompt(closed_by_supervisor=False)

    def test_a_message_that_starts_the_next_turn_is_not_settled_with_the_turn_that_just_closed(self):
        # Typed while the turn worked but not read by it: Claude Code submits it as the next prompt. Catching up
        # with the closed turn at that prompt must leave it for the turn it starts.
        self.mid_turn_pm()
        e1 = self.mid_send("u-1", "first question")
        opening = self.hc.sent[-1][1]
        path = self.write([self.prompt(0, opening)])
        self.hook("UserPromptSubmit", prompt=opening, transcript_path=path)
        e2 = self.mid_send("u-2", "and one more thing")
        self.write([self.reply(1, "answer one")], append=True)
        self.hook("Stop", last_assistant_message="answer one", transcript_path=path)
        self.assertEqual((self.mid_state(e1), self.mid_state(e2)), ("answered", "typed"))
        self.write([self.prompt(2, self.hc.sent[-1][1])], append=True)
        self.hook("UserPromptSubmit", prompt=self.hc.sent[-1][1], transcript_path=path)
        self.assertEqual(self.mid_state(e2), "consumed")  # read, and its turn is still working
        self.assertEqual([it.envelope.env_id for it in self.mid_tracker().pm_mailbox.unanswered_user_items()], [e2])
        self.write([self.reply(3, "answer two")], append=True)
        self.hook("Stop", last_assistant_message="answer two", transcript_path=path)
        self.assertEqual(self.mid_state(e2), "answered")

    def test_a_stop_hook_that_comes_after_a_newer_turn_closed_still_settles_what_its_turn_read(self):
        # The Stop hook is async. A session resumed in a transcript of its own runs a whole turn before the old
        # session's Stop hook catches up: the old turn's own outcome is gone by then, so what it read is closed.
        self.mid_turn_pm()
        self.mid_send("u-1", "first question")
        opening = self.hc.sent[-1][1]
        path = self.write([self.prompt(0, opening)])
        self.hook("UserPromptSubmit", prompt=opening, transcript_path=path, session_id="s-old")
        e2 = self.mid_send("u-2", "and one more thing")
        self.write([self.reply(1), self.queued(2, self.hc.sent[-1][1]), self.reply(3, "answers to both")], append=True)
        resumed = self.write([self.prompt(4, "typed in the terminal")], name="resumed.jsonl")
        self.hook("UserPromptSubmit", prompt="typed in the terminal", transcript_path=resumed, session_id="s-new")
        self.write([self.reply(5, "done")], name="resumed.jsonl", append=True)
        self.hook("Stop", last_assistant_message="done", transcript_path=resumed, session_id="s-new")
        st = self.mid_tracker().read()
        self.assertEqual((st.get("turn_seq"), (st.get("last_turn") or {}).get("seq")), (2, 2))
        self.assertEqual(self.mid_state(e2), "typed")  # the newer turn's closure did not see it read
        self.hook("Stop", last_assistant_message="answers to both", transcript_path=path, session_id="s-old")
        self.assertEqual(self.mid_state(e2), "answered")
        self.assertEqual(self.mid_tracker().pm_mailbox.get(e2).meta.get("turn_outcome"), "closed")
        self.assertEqual(self.mid_tracker().read().get("turn_seq"), 2)  # the late Stop did not touch the newer turn

    def test_what_came_in_mid_turn_stands_before_the_reply_as_the_prompt_rule_says(self):
        path = self.write([self.prompt(0, "先做看板")])
        self.hook("UserPromptSubmit", prompt="先做看板", transcript_path=path)
        self.write([self.reply(1),
                    self.queued(2, "先别合并"),
                    self.queued(3, '<hc from="t9">[from hc:t9] 做完了</hc>', kind="peer", isMeta=True),
                    self.queued(4, "[from hc:t3] task x is ready", kind="peer"),
                    self.queued(5, "能帮我看下吗", kind="peer"),           # another agent's, naming no sender
                    self.queued(6, "[from pm.py rotate] 接手"),
                    self.queued(7, "<task-notification>done</task-notification>", kind="task-notification",
                                mode="task-notification"),
                    self.queued(8, "/compact"),
                    self.queued(9, "<system-reminder>x</system-reminder>"),
                    self.queued(10, "ls", mode="bash"),
                    self.reply(11, "好的")], append=True)
        self.hook("Stop", last_assistant_message="好的，先不合并。", transcript_path=path)
        self.assertEqual(self.said(), [("user", "先做看板"), ("user", "先别合并"), ("agent", "做完了"),
                                       ("agent", "task x is ready"), ("agent", "能帮我看下吗"), ("pm", "好的，先不合并。")])
        events = self.conversation()
        self.assertEqual([e.get("by") for e in events[2:5]], ["hc:t9", "hc:t3", "peer"])
        # When the words were said, in this machine's time as every other `at`.
        self.assertEqual([e["at"] for e in events[1:5]], [self.local(2), self.local(3), self.local(4), self.local(5)])
        self.assertEqual(unanswered(events), [])  # the reply of the turn that took the words in answers them

    def test_bare_hc_exit_notification_mid_turn_is_ignored_while_user_hc_mention_is_recorded(self):
        path = self.write([self.prompt(0, "开始排查")])
        self.hook("UserPromptSubmit", prompt="开始排查", transcript_path=path)
        self.write([
            self.reply(1),
            self.queued(2, "<hc>t17m exited (exit 0). Read: hc read t17m</hc>"),
            self.queued(3, "<hc>t18n exited (exit 1). Read: hc read t18n</hc>", kind="peer"),
            self.queued(4, "为什么 <hc>t17m exited (exit 0)</hc> 之前会进气泡？"),
            self.reply(5, "已修复。"),
        ], append=True)
        self.hook("Stop", last_assistant_message="已修复。", transcript_path=path)
        self.assertEqual(
            self.said(),
            [
                ("user", "开始排查"),
                ("user", "为什么 <hc>t17m exited (exit 0)</hc> 之前会进气泡？"),
                ("pm", "已修复。"),
            ],
        )

    def test_each_row_is_recorded_once_however_often_the_turn_ends(self):
        path = self.write([self.prompt(0, "先做看板"), self.queued(1, "先别合并")])
        self.hook("Stop", last_assistant_message="一", transcript_path=path)
        self.hook("Stop", last_assistant_message="", transcript_path=path)       # a Stop hook made it go on
        self.write([self.reply(2), self.queued(3, "还有颜色")], append=True)
        self.hook("Stop", last_assistant_message="二", transcript_path=path)
        self.hook("UserPromptSubmit", prompt="下一个", transcript_path=path)
        self.hook("Stop", last_assistant_message="三", transcript_path=path)
        self.assertEqual(self.said(), [("user", "先别合并"), ("pm", "一"), ("user", "还有颜色"), ("pm", "二"),
                                       ("user", "下一个"), ("pm", "三")])

    def test_rows_of_turns_before_this_was_installed_are_not_replayed(self):
        old = [self.prompt(0, "旧的"), self.queued(1, "旧的插话"), self.reply(2), self.queued(3, "更旧的插话")]
        # The first hook after the change is a prompt: it only notes where the transcript stands.
        path = self.write(old + [self.prompt(10, "新的")])
        self.hook("UserPromptSubmit", prompt="新的", transcript_path=path)
        self.write([self.queued(11, "新的插话")], append=True)
        self.hook("Stop", last_assistant_message="好", transcript_path=path)
        self.assertEqual(self.said(), [("user", "新的"), ("user", "新的插话"), ("pm", "好")])

    def test_without_a_mark_a_stop_takes_the_turn_ending_now_only(self):
        path = self.write([self.prompt(0, "旧的"), self.queued(1, "旧的插话"), self.reply(2),
                           self.prompt(10, "新的"), self.queued(11, "新的插话")])
        self.hook("Stop", last_assistant_message="好", transcript_path=path)
        self.assertEqual(self.said(), [("user", "新的插话"), ("pm", "好")])
        # A broken mark is no mark: still not the whole transcript again.
        mark = self.project_dir() / "taken-in.json"
        for broken in ("not json", "[]", '{"at": "yesterday", "keys": 3, "offset": "x"}'):
            mark.write_text(broken)
            self.hook("Stop", last_assistant_message="", transcript_path=path)
        self.assertEqual(self.said(), [("user", "新的插话"), ("pm", "好")])

    def test_a_resumed_compacted_or_rotated_session_replays_nothing(self):
        first = [self.prompt(0, "先做看板"), self.queued(1, "先别合并")]
        path = self.write(first)
        self.hook("Stop", last_assistant_message="一", transcript_path=path)
        # The same session in a file of its own (resumed, compacted): the old rows again, with their ids or new ones.
        copied = [dict(r) for r in first] + [{**first[1], "uuid": "another-id"}]
        later = self.write(copied + [self.prompt(5, "继续"), self.queued(6, "加个图例")], name="resumed.jsonl")
        self.hook("Stop", last_assistant_message="二", transcript_path=later)
        # A rotation: a new session, a new transcript; the old one is finished.
        new = self.write([self.prompt(10, "[from pm.py rotate] 接手")], name="new.jsonl")
        self.hook("UserPromptSubmit", prompt="[from pm.py rotate] 接手", transcript_path=new)
        self.write([self.queued(11, "现在谁在做？")], name="new.jsonl", append=True)
        self.hook("Stop", last_assistant_message="三", transcript_path=new)
        self.hook("Stop", last_assistant_message="", transcript_path=path)  # the old session ends late: nothing new
        self.assertEqual(self.said(), [("user", "先别合并"), ("pm", "一"), ("user", "加个图例"), ("pm", "二"),
                                       ("user", "现在谁在做？"), ("pm", "三")])

    def test_words_a_hook_recorded_already_are_not_recorded_again(self):
        # Should Claude Code fire UserPromptSubmit for such words, with the row already written: the hook's own.
        path = self.write([self.prompt(0, "先做看板")])
        self.hook("UserPromptSubmit", prompt="先做看板", transcript_path=path)
        self.write([self.queued(self.ago(0), "先别合并")], append=True)
        self.hook("UserPromptSubmit", prompt="先别合并", transcript_path=path)
        self.hook("Stop", last_assistant_message="好", transcript_path=path)
        self.assertEqual(self.said(), [("user", "先做看板"), ("user", "先别合并"), ("pm", "好")])
        # Or the row written after the hook recorded them: the line in the log is theirs.
        self.hook("UserPromptSubmit", prompt="还有颜色", transcript_path=path)
        self.hook("UserPromptSubmit", prompt='<hc from="t9">[from hc:t9] 做完了</hc>', transcript_path=path)
        self.write([self.queued(self.ago(0), "还有颜色"),
                    self.queued(self.ago(1), '<hc from="t9">[from hc:t9] 做完了</hc>', kind="peer")], append=True)
        self.hook("Stop", last_assistant_message="好的", transcript_path=path)
        self.assertEqual(self.said()[3:], [("user", "还有颜色"), ("agent", "做完了"), ("pm", "好的")])
        # Another agent's words that name no sender: the hook took them for the user's; still the same words.
        self.hook("UserPromptSubmit", prompt="能帮我看下吗", transcript_path=path)
        self.write([self.queued(self.ago(0), "能帮我看下吗", kind="peer")], append=True)
        self.hook("Stop", last_assistant_message="看了", transcript_path=path)
        self.assertEqual(self.said()[6:], [("user", "能帮我看下吗"), ("pm", "看了")])

    def test_a_long_turn_is_read_on_from_the_mark(self):
        # A turn that wrote more than the tail since the mark: its early words are not lost.
        hooks.TAKEN_IN_TAIL, hooks.TAKEN_IN_MORE = 2000, 1 << 20
        path = self.write([self.prompt(0, "先做看板")])
        self.hook("UserPromptSubmit", prompt="先做看板", transcript_path=path)
        self.write([self.queued(1, "先别合并")] + [self.reply(2, "x" * 200) for _ in range(30)], append=True)
        self.hook("Stop", last_assistant_message="好", transcript_path=path)
        self.assertEqual(self.said(), [("user", "先做看板"), ("user", "先别合并"), ("pm", "好")])

    def test_a_turn_stopped_by_the_user_is_caught_up_at_the_next_prompt(self):
        path = self.write([self.prompt(0, "先做看板")])
        self.hook("UserPromptSubmit", prompt="先做看板", transcript_path=path)
        self.write([self.queued(1, "先别合并"), self.prompt(2, "停一下")], append=True)  # no Stop hook: interrupted
        self.hook("UserPromptSubmit", prompt="停一下", transcript_path=path)
        self.hook("Stop", last_assistant_message="停了", transcript_path=path)
        self.assertEqual(self.said(), [("user", "先做看板"), ("user", "先别合并"), ("user", "停一下"), ("pm", "停了")])

    def test_a_quick_answer_mid_turn_answers_the_question(self):
        name = Path(self.repo).name
        task = {"id": f"{name}-db", "title": "选数据库", "project": name, "repo": self.repo, "status": "blocked",
                "owner": "pm", "base": "main", "created": self.ctx.clock.now(), "log": []}
        Ledger(self.ctx).save(task)
        self.record("thread", task=task["id"], title="选数据库", status="blocked", text="status=blocked; 用哪个？",
                    options=["SQLite", "Postgres"])
        path = self.write([self.prompt(0, "看下状态"), self.queued(1, "【选数据库】SQLite")])
        self.assertEqual(answered_tasks(self.conversation()), set())
        # A turn a delivered batch started, which the user spoke into: its reply answers the user too.
        (self.project_dir() / "turn-cause.json").write_text(json.dumps({"after": "deliver", "batch": [0, 9]}))
        self.hook("Stop", last_assistant_message="好，用 SQLite。", transcript_path=path)
        self.assertEqual(answered_tasks(self.conversation()), {task["id"]})
        self.assertEqual(unanswered(self.conversation()), [])
        self.assertNotIn("after", self.conversation()[-1])
        self.assertEqual(Conversation(self.ctx, self.repo).tail()[-1],
                         {"user": "【选数据库】SQLite", "pm": "好，用 SQLite。"})

    def test_words_typed_during_swap_and_compact_summary_rows_are_handled_cleanly(self):
        self.hc_terminal = "t7"
        self.hc = FakeHc({"t7": {"state": "live", "labels": {}}})
        path = self.write([
            self.prompt(0, "[from pm.py rotate] 接手"),
            {"type": "user", "timestamp": self.at(0), "isCompactSummary": True, "isVisibleInTranscriptOnly": True,
             "message": {"role": "user", "content": "This session is being continued from a previous conversation."}},
        ])
        self.hook("UserPromptSubmit", prompt="[from pm.py rotate] 接手", transcript_path=path)
        self.write([self.queued(1, "先别合并")], append=True)
        self.hook("Stop", last_assistant_message="好，先不合并。", transcript_path=path)
        self.assertEqual(self.said(), [("user", "先别合并"), ("pm", "好，先不合并。")])
        self.assertFalse(any("pm.quiet" in str(c) for c in self.hc.calls))
        self.assertNotIn("pm.quiet", self.hc.terminals["t7"]["labels"])  # nor through the port's label()
        compact_row = {"type": "user", "isCompactSummary": True, "isVisibleInTranscriptOnly": True,
                       "message": {"role": "user", "content": "Compacted summary"}}
        self.assertFalse(hooks.prompt_row(compact_row))
        summary_path = self.write([compact_row, self.prompt(2, "真实问题"), self.reply(3, "真实回答")],
                                  name="compact-tail.jsonl")
        self.assertEqual(conversation_tail(summary_path), [{"user": "真实问题", "pm": "真实回答"}])
        discord_rows = [
            {"type": "user", "message": {"role": "user", "content": "真实提问"}},
            {"type": "user", "isCompactSummary": True, "isVisibleInTranscriptOnly": True,
             "message": {"role": "user", "content": "Compacted summary"}},
            {"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "mcp__discord__reply", "input": {}}]}},
        ]
        dpath = self.write(discord_rows, name="discord-compact.jsonl")
        self.assertTrue(replied_on_discord(dpath))

    def test_words_with_pictures(self):
        image = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="}}
        path = self.write([self.prompt(0, "先做看板"),
                           self.queued(1, [{"type": "text", "text": "这里不对"}, image]),
                           self.queued(2, [{"type": "text", "text": "[Image #2] 还有这里"}, image]),
                           self.queued(3, [image, image]),
                           self.queued(4, [{"type": "text", "text": "  "}])])
        self.hook("Stop", last_assistant_message="看到了", transcript_path=path)
        self.assertEqual(self.said(), [("user", "[Image #1] 这里不对"), ("user", "[Image #2] 还有这里"),
                                       ("user", "[Image #1] [Image #2]"), ("pm", "看到了")])

    def delivery(self):
        return Delivery(self.ctx, self.repo)

    def test_a_batch_that_came_mid_turn_moves_the_delivered_mark_only(self):
        self.delivery().advance_delivered(0)
        path = self.write([self.prompt(0, "先做看板"),
                           self.queued(1, '<hc from="t9">[from pm.py deliver] 1 event(s) (0-120)\n1. x</hc>', kind="peer")])
        self.hook("Stop", last_assistant_message="收到", transcript_path=path)
        self.assertEqual(self.said(), [("pm", "收到")])
        self.assertEqual(self.delivery().delivered_offset(), 120)
        self.assertNotIn("after", self.conversation()[-1])  # the user's turn, not the batch's

    def test_a_batch_without_an_hc_tag_that_came_mid_turn_is_still_a_batch(self):
        # The deliverer runs without a terminal of its own, so hc types its batch in untagged.
        self.delivery().advance_delivered(0)
        path = self.write([self.prompt(0, "先做看板"),
                           self.queued(1, "[from pm.py deliver] 1 event(s) (0-140)\n1. x")])
        self.hook("Stop", last_assistant_message="收到", transcript_path=path)
        self.assertEqual(self.said(), [("pm", "收到")])                # not recorded as the user's words
        self.assertEqual(self.delivery().delivered_offset(), 140)
        self.assertEqual(self.delivery().received_ranges(), [[0, 140]])

    def test_a_pasted_batch_that_came_mid_turn_is_recognized_and_acked(self):
        self.delivery().advance_delivered(0)
        # Real Claude Code pasted_content tags carry attributes on BOTH open and close tags (e.g. id="898f").
        pasted = '\n\n<pasted_content id="898f">\n[from pm.py deliver] 1 event(s) (0-180)\n1. long report\n</pasted_content id="898f">\n'
        path = self.write([self.prompt(0, "先做看板"), self.queued(1, pasted)])
        self.hook("Stop", last_assistant_message="收到", transcript_path=path)
        self.assertEqual(self.said(), [("pm", "收到")])
        self.assertEqual(self.delivery().delivered_offset(), 180)
        self.assertEqual(self.delivery().received_ranges(), [[0, 180]])
        # A subsequent duplicate of the same batch in UserPromptSubmit is caught as a repeat.
        out = self.hook("UserPromptSubmit", prompt=pasted)
        self.assertIn("repeat", out)

    def test_nothing_fails_and_nothing_is_read_twice(self):
        # No transcript, an unreadable one, another agent's: the reply is recorded all the same.
        for transcript in ("", str(self.dir / "missing.jsonl"), str(self.dir)):
            self.hook("Stop", last_assistant_message="一", transcript_path=transcript)
        codex = self.write([{"type": "response_item", "payload": {"type": "message", "role": "user"}}, "[]"], "c.jsonl")
        self.hook("Stop", last_assistant_message="二", transcript_path=codex)
        self.assertEqual(self.said(), [("pm", "一")] * 3 + [("pm", "二")])
        # A long transcript: only its end is read, and only what came after the mark.
        hooks.TAKEN_IN_TAIL = 2000
        rows = [self.prompt(0, "先做看板")] + [self.reply(1, "x" * 200) for _ in range(30)] + [self.queued(2, "先别合并")]
        path = self.write(rows, "long.jsonl")
        reads = []
        real = open

        def counting(file, mode="r", *args, **kw):
            f = real(file, mode, *args, **kw)
            if str(file) == path:
                seek = f.seek
                f.seek = lambda n, *a: reads.append(n) or seek(n, *a)
            return f
        with mock.patch("builtins.open", counting):
            self.hook("Stop", last_assistant_message="三", transcript_path=path)
            self.hook("Stop", last_assistant_message="", transcript_path=path)
        size = Path(path).stat().st_size
        self.assertEqual(reads, [size - 2000, size])
        self.assertEqual(self.said()[-1:], [("pm", "三")])  # the turn's prompt is out of view: nothing is guessed
        # The mark stays small however many rows came in.
        path = self.write([self.prompt(0, "先做看板")] + [self.queued(3, "x") for _ in range(300)], "many.jsonl")
        hooks.TAKEN_IN_TAIL = 4 << 20
        self.hook("Stop", last_assistant_message="", transcript_path=path)
        mark = json.loads((self.project_dir() / "taken-in.json").read_text())
        self.assertEqual(len(mark["keys"]), hooks.TAKEN_IN_KEYS)
        self.assertEqual(len([e for e in self.conversation() if e.get("text") == "x"]), 300)

    # ---- attacks: each one a way the record could go wrong ----

    def ago(self, seconds):
        """The minute (from BASE) of `seconds` before now, in whole seconds: rows said just now."""
        now = datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0)
        return (now - datetime.timedelta(seconds=seconds) - self.BASE).total_seconds() / 60

    def mark(self):
        return self.project_dir() / "taken-in.json"

    def test_a_stop_a_prompt_with_nothing_new_and_a_stop_again_add_nothing(self):
        path = self.write([self.prompt(0, "先做看板"), self.queued(1, "先别合并")])
        self.hook("Stop", last_assistant_message="一", transcript_path=path)
        self.hook("UserPromptSubmit", prompt="二", transcript_path=path)
        self.hook("Stop", last_assistant_message="", transcript_path=path)
        self.hook("Stop", last_assistant_message="", transcript_path=path)
        self.assertEqual(self.said(), [("user", "先别合并"), ("pm", "一"), ("user", "二")])

    def test_the_same_words_said_again_are_recorded_again(self):
        # The user really said "继续" twice while the turn worked, after saying it as the turn's prompt.
        self.record("user", at=self.local(self.ago(120)), text="继续")
        path = self.write([self.prompt(self.ago(120), "继续"), self.queued(self.ago(60), "继续"),
                           self.queued(self.ago(58), "继续")])
        self.hook("Stop", last_assistant_message="好", transcript_path=path)
        self.assertEqual(self.said(), [("user", "继续")] * 3 + [("pm", "好")])

    def test_words_taken_into_a_stopped_turn_and_said_again_as_the_next_prompt(self):
        path = self.write([self.prompt(self.ago(300), "先做看板")])
        self.hook("UserPromptSubmit", prompt="先做看板", transcript_path=path)
        # Taken in a minute ago; the user stopped that turn (no Stop hook) and now says the same as a prompt.
        self.write([self.queued(self.ago(60), "继续"), self.prompt(self.ago(0), "继续")], append=True)
        self.hook("UserPromptSubmit", prompt="继续", transcript_path=path)
        self.hook("Stop", last_assistant_message="好", transcript_path=path)
        self.assertEqual(self.said(), [("user", "先做看板"), ("user", "继续"), ("user", "继续"), ("pm", "好")])

    def test_a_rotation_whose_two_sessions_end_turns_close_together(self):
        old = self.write([self.prompt(self.ago(300), "先做看板")], name="old.jsonl")
        self.hook("UserPromptSubmit", prompt="先做看板", transcript_path=old)
        # The old session's last turn takes words in; the new session starts, takes words in and ends its turn first.
        self.write([self.queued(self.ago(100), "旧会话收下的话")], name="old.jsonl", append=True)
        new = self.write([self.prompt(self.ago(90), "[from pm.py rotate] 接手")], name="new.jsonl")
        self.hook("UserPromptSubmit", prompt="[from pm.py rotate] 接手", transcript_path=new)
        self.write([self.queued(self.ago(80), "新会话收下的话"), self.reply(self.ago(70))], name="new.jsonl", append=True)
        self.hook("Stop", last_assistant_message="新的回复", transcript_path=new)
        # The user says it again to the new PM: its own line, not the old session's.
        self.record("user", at=self.local(self.ago(60)), text="旧会话收下的话")
        self.hook("Stop", last_assistant_message="旧的回复", transcript_path=old)
        self.assertEqual(self.said(), [("user", "先做看板"), ("user", "新会话收下的话"), ("pm", "新的回复"),
                                       ("user", "旧会话收下的话"), ("user", "旧会话收下的话"), ("pm", "旧的回复")])
        # Each again: nothing new.
        self.hook("Stop", last_assistant_message="", transcript_path=new)
        self.hook("Stop", last_assistant_message="", transcript_path=old)
        self.assertEqual(len(self.said()), 6)

    def test_a_mark_or_a_row_from_the_future_does_not_silence_the_log(self):
        future = (datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(days=400)).isoformat()
        path = self.write([self.prompt(0, "先做看板"), self.queued(1, "先别合并")])
        self.mark().write_text(json.dumps({"transcript": path, "offset": 0, "at": future, "keys": ["not-there"]}))
        self.hook("Stop", last_assistant_message="一", transcript_path=path)
        self.assertEqual(self.said(), [("user", "先别合并"), ("pm", "一")])
        # A row written while the clock was a year ahead: words said after it, with the clock right again, count.
        self.write([self.prompt(2, "再看看"), self.queued(400 * 24 * 60, "钟快了"), self.queued(3, "颜色")], append=True)
        self.hook("Stop", last_assistant_message="二", transcript_path=path)
        self.write([self.prompt(self.ago(-2), "然后"), self.queued(self.ago(-3), "还有图例")], append=True)
        self.hook("Stop", last_assistant_message="三", transcript_path=path)
        self.assertEqual(self.said()[2:], [("user", "钟快了"), ("user", "颜色"), ("pm", "二"), ("user", "还有图例"),
                                           ("pm", "三")])
        self.assertLessEqual(self.conversation()[2]["at"], datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

    def test_a_lost_or_broken_mark_replays_nothing(self):
        # Hundreds of rows of turns before this was installed, a turn recorded since; then the mark goes bad.
        old = [r for i in range(300) for r in (self.prompt(0, f"旧{i}"), self.queued(0, f"旧插话{i}"))]
        path = self.write(old)
        self.hook("UserPromptSubmit", prompt="新的", transcript_path=path)
        self.write([self.prompt(10, "新的"), self.queued(11, "继续"), self.queued(12, "继续")], append=True)
        self.hook("Stop", last_assistant_message="好", transcript_path=path)
        self.assertEqual(self.said(), [("user", "新的"), ("user", "继续"), ("user", "继续"), ("pm", "好")])
        other = self.write([self.prompt(0, "别的会话")], name="other.jsonl")
        for broken in (None, "", "garbage", "null", '{"keys": [1, null], "files": 7, "at": 5}',
                       json.dumps({"transcript": other, "offset": 3, "at": self.at(0), "keys": ["x"]}),
                       json.dumps({"transcript": path, "offset": 10 ** 12, "at": "9999-12-31T00:00:00Z"})):
            if broken is None:
                self.mark().unlink()
            else:
                self.mark().write_text(broken)
            self.hook("Stop", last_assistant_message="", transcript_path=path)
            self.assertEqual(len(self.said()), 4, broken)

    def test_a_transcript_cut_short_rewritten_or_continued_in_another_file(self):
        rows = [self.prompt(0, "先做看板"), self.queued(1, "先别合并"), self.reply(2)]
        path = self.write(rows)
        self.hook("Stop", last_assistant_message="一", transcript_path=path)
        self.write(rows[:1], name="session.jsonl")                                 # cut short
        self.hook("Stop", last_assistant_message="", transcript_path=path)
        self.write(rows + [self.prompt(3, "再看"), self.queued(4, "加图例")])        # written again, longer
        self.hook("Stop", last_assistant_message="二", transcript_path=path)
        # Compacted or resumed into a file of its own: copies with new ids and none of their own, then new words.
        copies = [{**r, "uuid": f"copy-{i}", "attachment": {**r["attachment"], "source_uuid": None}}
                  if r["type"] == "attachment" else {**r, "uuid": f"copy-{i}"} for i, r in enumerate(rows)]
        later = self.write(copies + [self.prompt(5, "继续"), self.queued(6, "换个颜色")], name="compacted.jsonl")
        self.hook("Stop", last_assistant_message="三", transcript_path=later)
        self.assertEqual(self.said(), [("user", "先别合并"), ("pm", "一"), ("user", "加图例"), ("pm", "二"),
                                       ("user", "换个颜色"), ("pm", "三")])

    def test_two_projects_keep_their_own_record(self):
        repo2 = self.git.project_root(tempfile.mkdtemp(dir=self.base))
        reg2 = self.ctx.home.registration(project_slug(repo2))
        reg2.write_text(json.dumps({"name": pm_name(repo2), "pane": "hc:t8", "project": Path(repo2).name,
                                    "repo": repo2}))
        one = self.write([self.prompt(0, "一号"), self.queued(1, "给一号的话")], name="one.jsonl")
        two = self.write([self.prompt(0, "二号"), self.queued(1, "给二号的话")], name="two.jsonl")
        self.hook("Stop", last_assistant_message="一", transcript_path=one)
        self.hook("Stop", pane="hc:t8", last_assistant_message="二", transcript_path=two)
        self.hook("Stop", pane="hc:t7", last_assistant_message="", transcript_path=one)
        self.assertEqual(self.said(), [("user", "给一号的话"), ("pm", "一")])
        self.assertEqual([(e["type"], e["text"]) for e in self.conversation(repo2)], [("user", "给二号的话"), ("pm", "二")])

    def test_a_worker_session_records_nothing(self):
        path = self.write([self.prompt(0, "做任务"), self.queued(1, "先别合并")])
        # hc:t99: no PM registration names this terminal. (test_pm.py replaced worker_stopped with a no-op; here it
        # runs, on the Context's FakeHc, which knows no t99.)
        self.hook("UserPromptSubmit", pane="hc:t99", prompt="做任务", transcript_path=path)
        self.hook("Stop", pane="hc:t99", last_assistant_message="做完了", transcript_path=path)
        self.assertEqual(self.said(), [])
        self.assertFalse(self.mark().exists())

    def test_words_that_are_not_the_users_or_need_care(self):
        image = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="}}
        odd = "第一行\n第二行\t\"引号\" \\反斜杠  分隔 段 \x85 \x0c 😀 </hc> <b>"
        long = "长" * 100000
        side = self.queued(9, "旁支里的话")
        side["isSidechain"] = True
        path = self.write([self.prompt(0, "先做看板"),
                           self.queued(1, ""), self.queued(1, "   \n "), self.queued(1, {"text": "字典"}),
                           self.queued(1, 7), self.queued(1, None), self.queued(1, [image, "x", 3, None]),
                           self.queued(2, "<system-reminder>x</system-reminder>", kind="peer", isMeta=True),
                           self.queued(2, "/model opus", kind="peer"),
                           self.queued(3, odd), self.queued(4, long), side,
                           self.queued(5, '<hc from="t9">\n  [from hc:t9]  做完了\n</hc>', kind="peer", isMeta=True),
                           self.queued(6, "[from hc:t3]   ")])
        with open(path, "a") as f:  # lines that are no rows, and a last one still being written
            f.write('not json at all\n{"type": "attachment", "attachment": [1]}\n[]\n\n\x00\xff\n'
                    '{"type": "attachment", "uuid": "half", "attachment": {"type": "queued_command", "prompt": "半')
        self.hook("Stop", last_assistant_message="好", transcript_path=path)
        self.assertEqual(self.said(), [("user", "[Image #1]"), ("user", odd.strip()), ("user", long),
                                       ("agent", "做完了"), ("pm", "好")])

    def test_an_answer_taken_in_mid_turn_then_the_question_asked_again(self):
        name = Path(self.repo).name
        task = {"id": f"{name}-db", "title": "选数据库", "project": name, "repo": self.repo, "status": "blocked",
                "owner": "pm", "base": "main", "created": self.ctx.clock.now(), "log": []}
        Ledger(self.ctx).save(task)
        ask = lambda: self.record("thread", task=task["id"], title="选数据库", status="blocked",
                                  text="status=blocked; 用哪个？", options=["SQLite", "Postgres"])
        ask()
        path = self.write([self.prompt(self.ago(120), "看下状态")])
        self.hook("UserPromptSubmit", prompt="看下状态", transcript_path=path)
        self.assertEqual(answered_tasks(self.conversation()), set())
        self.write([self.queued(self.ago(60), "【选数据库】SQLite")], append=True)
        self.assertEqual(answered_tasks(self.conversation()), set())   # not before the turn ends
        self.hook("Stop", last_assistant_message="好，用 SQLite。", transcript_path=path)
        self.assertEqual(answered_tasks(self.conversation()), {task["id"]})
        self.assertEqual(unanswered(self.conversation()), [])
        ask()  # asked again: a new question, open until the user answers it
        self.assertEqual(answered_tasks(self.conversation()), set())
        self.assertEqual(unanswered(self.conversation()), [])
        self.write([self.prompt(self.ago(0), "【选数据库】Postgres")], append=True)
        self.hook("UserPromptSubmit", prompt="【选数据库】Postgres", transcript_path=path)
        self.assertEqual(answered_tasks(self.conversation()), {task["id"]})
        self.assertEqual([e["text"] for e in unanswered(self.conversation())], ["【选数据库】Postgres"])

    def test_the_order_and_time_of_a_turn_that_took_words_in(self):
        path = self.write([self.prompt(self.ago(300), "先做看板")])
        self.hook("UserPromptSubmit", prompt="先做看板", transcript_path=path)
        self.record("thread", task="t-1", title="看板", status="in_progress", text="dispatched to w1")
        said = self.ago(30)
        self.write([self.queued(said, "先别合并")], append=True)
        self.hook("Stop", last_assistant_message="好，先不合并。", transcript_path=path)
        events = self.conversation()
        self.assertEqual([e["type"] for e in events], ["user", "thread", "user", "pm"])
        self.assertEqual(events[2]["at"], self.local(said))  # when it was said: before the thread entry
        self.assertLessEqual(events[2]["at"], events[1]["at"])
        self.assertEqual(unanswered(events), [])
        # One reply answers both: the handover does not show the turn's prompt as unanswered.
        conv = Conversation(self.ctx, self.repo)
        self.assertEqual(conv.tail(), [{"user": "先做看板\n先别合并", "pm": "好，先不合并。"}])
        handover = "\n".join(handover_talk(self.repo, {}, 6, 700, ctx=self.ctx))
        self.assertNotIn("(no final text)", handover)
        self.assertNotIn("Not answered yet", handover)
        code, out, _ = run_main(self.make(), "conversation", "--repo", self.repo, "--last", "10", "--width", "100")
        self.assertEqual(code, 0)
        self.assertEqual([line.split(" ", 2)[2] for line in out.splitlines()],
                         ["User: 先做看板", "[t-1 · in_progress] None: dispatched to w1", "User: 先别合并",
                          "PM: 好，先不合并。"])
        self.assertEqual(conv.turn_cause(), {})

    def test_hook_input_of_any_shape_never_fails_nor_writes_elsewhere(self):
        state = self.ctx.home.root
        # The ledger has its projects folder (test_pm.py's shared ledger always had one): only what is in it is new.
        self.ctx.home.projects.mkdir(parents=True, exist_ok=True)
        before = {p for p in state.rglob("*")}
        unreadable = self.write([self.prompt(0, "x"), self.queued(1, "y")], name="locked.jsonl")
        if os.name == "nt":
            import msvcrt
            lock_fh = open(unreadable, "r+b")
            msvcrt.locking(lock_fh.fileno(), msvcrt.LK_NBLCK, 64)

            def _unlock_win() -> None:
                lock_fh.seek(0)
                msvcrt.locking(lock_fh.fileno(), msvcrt.LK_UNLCK, 64)
                lock_fh.close()

            self.addCleanup(_unlock_win)
        else:
            os.chmod(unreadable, 0)
            self.addCleanup(os.chmod, unreadable, 0o644)
        inputs = ["", "[]", '"Stop"', "null", "{}", '{"hook_event_name": "Stop"}',
                  json.dumps({"hook_event_name": "Stop", "transcript_path": 5, "last_assistant_message": ["x"]}),
                  json.dumps({"hook_event_name": "UserPromptSubmit", "prompt": ["a", 1], "transcript_path": ["p"]}),
                  json.dumps({"hook_event_name": "UserPromptSubmit", "prompt": 3, "cwd": 4}),
                  json.dumps({"hook_event_name": "Stop", "transcript_path": unreadable}),
                  json.dumps({"hook_event_name": "Stop", "transcript_path": str(self.dir)}),
                  json.dumps({"hook_event_name": "Stop", "transcript_path": "\x00"})]
        for stdin in inputs:
            self.hook_raw(stdin)
        written = {p for p in state.rglob("*")} - before
        allowed = self.project_dir()
        turn_log = self.ctx.home.turn_log
        self.assertEqual({p for p in written if allowed not in p.parents and p != allowed and p != turn_log
                          and p != turn_log.parent}, set())
        self.assertEqual(sorted(p.name for p in self.dir.iterdir()), ["locked.jsonl"])

    def test_a_turn_that_wrote_more_than_can_be_read_on_is_read_from_its_end(self):
        hooks.TAKEN_IN_TAIL, hooks.TAKEN_IN_MORE = 3000, 6000
        path = self.write([self.prompt(0, "先做看板")])
        self.hook("UserPromptSubmit", prompt="先做看板", transcript_path=path)
        self.write([self.queued(1, "早早说的")] + [self.reply(2, "x" * 200) for _ in range(40)]
                   + [self.queued(3, "最后说的")], append=True)
        self.hook("Stop", last_assistant_message="好", transcript_path=path)
        self.assertEqual(self.said(), [("user", "先做看板"), ("user", "最后说的"), ("pm", "好")])


def make_repo(base):
    """A throwaway repository with a main branch and a task branch dev/x that adds new.txt."""
    repo = Path(tempfile.mkdtemp(prefix="land-", dir=base)).resolve()
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@t"}
    git = lambda *args: subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *args],
                                       check=True, capture_output=True, text=True, env=env).stdout
    git("init", "-q", "-b", "main")
    (repo / "a.txt").write_text("one\n")
    git("add", "a.txt")
    git("commit", "-q", "-m", "init")
    git("checkout", "-q", "-b", "dev/x")
    (repo / "new.txt").write_text("hello\n")
    git("add", "new.txt")
    git("commit", "-q", "-m", "add new.txt")
    git("checkout", "-q", "main")
    return repo, git


class RunningTui(FakeTui):
    """The herdr TUI as test_pm.py's TerminalUI faked it: `running` (pane -> agent name) is every live agent; a tab
    opens as w2:t3 with root pane w2:p3; `agent rename` keeps herdr's rules (at most 32 characters, unique among
    live agents); commands in `refuse` fail. `calls` holds each call's arguments (sessions are not used here)."""

    def __init__(self, running):
        super().__init__(sessions=[{"name": "default", "running": True}])
        self.running = running
        self.refuse = set()
        self.herdr_calls = []
        self.answer = None  # (args) -> a result, or None to answer as above

    def herdr(self, *args, session=None):
        args = tuple(str(a) for a in args)
        self.herdr_calls.append(args)
        if self.answer is not None:
            res = self.answer(args)
            if res is not None:
                return res
        if args[:2] in self.refuse:
            return None
        if args[:2] == ("tab", "create"):
            return {"tab": {"tab_id": "w2:t3"}, "root_pane": {"pane_id": "w2:p3"}}
        if args[:2] == ("agent", "start"):
            self.running[args[args.index("--pane") + 1]] = args[2]
        if args[:2] == ("agent", "list"):
            return {"agents": [{"pane_id": p, "name": n, "agent_status": "idle"} for p, n in self.running.items()]}
        if args[:2] == ("agent", "rename"):
            if args[2] not in self.running and args[2] not in self.running.values():
                return None
            pane = args[2] if args[2] in self.running else next(p for p, n in self.running.items() if n == args[2])
            if len(args[3]) > 32 or any(n == args[3] and p != pane for p, n in self.running.items()):
                return None  # herdr: at most 32 characters, unique among live agents
            self.running[pane] = args[3]
        if args[:2] == ("pane", "close"):
            self.running.pop(args[2], None)
        return {"ok": True}

    def agents(self, *, session=None):
        return self.herdr("agent", "list")["agents"]

    def panes(self, *, session=None):
        res = self.herdr("pane", "list")
        return res.get("panes", []) if isinstance(res, dict) else None


class RecordingHc(FakeHc):
    """FakeHc that answers every call, as TerminalUI's hc did ({"address": "t99", "state": "live"}), and records
    each one, the port's methods too: TerminalUI asserts herdr-core is never used."""

    def __init__(self):
        super().__init__({"t99": {"state": "live"}})

    def __getattribute__(self, name):
        attr = super().__getattribute__(name)
        if callable(attr) and not name.startswith("_") and name not in ("calls",):
            def recorded(*args, **kw):
                object.__getattribute__(self, "used").append((name, args))
                return attr(*args, **kw)
            return recorded
        return attr

    @property
    def used(self):
        d = object.__getattribute__(self, "__dict__")
        return d.setdefault("_used", [])


class TerminalUI(unittest.TestCase):
    """A PM in the herdr terminal UI ($HERDR_PANE_ID): its workers and reviewers are herdr agents in tabs; herdr-core
    is never used, even on a computer where `hc` is installed."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="pm-hooks-tui-")
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name).resolve()
        self.tui = RunningTui({"w1:p0": "pm-x"})  # pane: agent name
        self.hc = RecordingHc()
        self.git = GitRepo(worktree_base=self.base / "worktrees")
        self.ctx = self.make()

    @property
    def running(self):
        return self.tui.running

    @running.setter
    def running(self, value):
        self.tui.running = value

    @property
    def herdr_calls(self):
        return self.tui.herdr_calls

    @property
    def hc_calls(self):
        return self.hc.used

    def make(self, *, extra_env=None):
        """A Context in the PM's TUI pane w1:p0 (workspace w1); the same ledger home, hosts and spawn log."""
        procs = getattr(self, "procs", None)
        env = {"HERDR_PANE_ID": "w1:p0", "HERDR_WORKSPACE_ID": "w1", **(extra_env or {})}
        ctx = make_ctx(self.base, pane="w1:p0", workspace="w1", hc=self.hc, tui=self.tui, git=self.git,
                       out=StdOutput(), procs=procs, env=env)
        self.procs = ctx.procs
        return ctx

    def run_cmd(self, name, a, *, extra_env=None):
        out = io.StringIO()
        ctx = self.make(extra_env=extra_env)
        mod = cli.COMMANDS[name][0]
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            try:
                getattr(mod, cli.COMMANDS[name][1])(a, ctx=ctx)
            except SystemExit as stop:
                out.write(f"\nexit: {stop.code}")
        return out.getvalue()

    def test_a_herdr_command_that_prints_nothing_has_succeeded(self):
        # The herdr port itself (TuiHost, which Context.from_env builds), not a fake: herdr's answers replaced.
        done = lambda code, out="", err="": subprocess.CompletedProcess([], code, out, err)
        answers = iter([done(0), done(1, err='{"error":{"code":"pane_not_found"}}'),
                        done(0, '{"id":"cli:pane:get","result":{"pane":{"workspace_id":"w1"}}}')])
        argvs = []
        host = TuiHost(raw_runner=lambda argv, timeout=30: argvs.append(argv) or next(answers))
        self.assertTrue(host("pane", "run", "w1:p4", "claude"))  # `pane run` answers nothing
        self.assertIsNone(host("pane", "run", "w9:p9", "claude"))
        self.assertEqual(host("pane", "get", "w1:p1"), {"pane": {"workspace_id": "w1"}})
        self.assertEqual(argvs[0], ["herdr", "pane", "run", "w1:p4", "claude"])

    def test_review_opens_a_tab_beside_the_worker_and_never_uses_herdr_core(self):
        repo, git = make_repo(self.base)
        git("branch", "-D", "dev/x")
        tree = Path(tempfile.mkdtemp(dir=self.base)).resolve() / "tree"
        git("worktree", "add", "-q", str(tree), "-b", "dev/x")
        Ledger(self.ctx).save({"id": "tui-r", "title": "加一行", "project": repo.name, "repo": str(repo),
                               "status": "review", "owner": "pm", "base": "main", "branch": "dev/x",
                               "worktree": str(tree), "workspace": "w2", "pane": "w2:p1",
                               "agent": "a-worker-with-a-rather-long-name", "worker_pane": "w2:p1",
                               "dispatched": True, "created": self.ctx.clock.now()})
        review = argparse.Namespace(id="tui-r", name=None, kind="claude", model="sonnet", effort=None)
        out = self.run_cmd("review", review)
        self.assertNotIn("exit:", out)
        self.assertEqual(self.hc_calls, [])
        tab = next(c for c in self.herdr_calls if c[:2] == ("tab", "create"))
        self.assertEqual((tab[tab.index("--workspace") + 1], tab[tab.index("--cwd") + 1]), ("w2", str(tree)))
        start = next(c for c in self.herdr_calls if c[:2] == ("agent", "start"))
        name = start[2]
        self.assertTrue(len(name) <= 32 and name.endswith("-review"), name)  # herdr's limit for agent names
        rev_flags = start[start.index("--", 3) + 1:]
        self.assertEqual(rev_flags[:2], ("--model", "sonnet"))
        self.assertIn("--settings", rev_flags)
        prompt = next(c for c in self.herdr_calls if c[:2] == ("agent", "prompt"))
        self.assertEqual(prompt[2], name)
        self.assertIn("update tui-r-review --status done", prompt[3])
        record = Ledger(self.ctx).load("tui-r-review")
        self.assertEqual((record["pane"], record["worker_pane"], record["workspace"]), ("w2:p3", "w2:p3", "w2"))
        self.assertIn("w2:p3", out)
        # Run again: the previous reviewer's pane is closed first, so its name is free for the new one.
        self.herdr_calls.clear()
        self.run_cmd("review", review)
        closes = [c for c in self.herdr_calls if c[:2] == ("pane", "close")]
        self.assertEqual(closes, [("pane", "close", "w2:p3")])
        self.assertLess(self.herdr_calls.index(closes[0]),
                        self.herdr_calls.index(next(c for c in self.herdr_calls if c[:2] == ("agent", "start"))))
        # Retiring the task closes its review, and that closes the reviewer's pane; never the PM's own.
        git("merge", "-q", "--no-ff", "-m", "m", "dev/x")
        self.herdr_calls.clear()
        self.run_cmd("retire", argparse.Namespace(id="tui-r", force=False))
        self.assertIn(("pane", "close", "w2:p3"), self.herdr_calls)
        self.assertNotIn(("pane", "close", "w1:p0"), self.herdr_calls)
        self.assertTrue(Ledger(self.ctx).load("tui-r-review").get("retired"))
        self.assertEqual(self.hc_calls, [])

    def register(self, pane="w1:p0", repo=None):
        repo = repo or self.git.project_root(tempfile.mkdtemp(dir=self.base))
        self.ctx.home.registrations.mkdir(parents=True, exist_ok=True)
        self.ctx.home.registration(project_slug(repo)).write_text(json.dumps(
            {"name": pm_name(repo), "project": Path(repo).name, "repo": repo, "pane": pane, "workspace": "w1",
             "agent": "claude"}))
        return repo

    def test_rotate_names_the_new_pm_once_herdr_sees_it(self):
        repo = self.register()
        name = pm_name(repo)
        self.running = {"w1:p0": name, "w1:p9": f"ex-{name}"}  # w1:p9: the PM before, retired and still open
        argv_seen, looks = [], []

        def answer(args):
            if args[:2] == ("pane", "process-info"):
                return {"process_info": {"foreground_processes": [{"argv": ["claude", "--model", "opus"]}]}}
            if args[:2] == ("pane", "get"):
                return {"pane": {"workspace_id": "w1"}}
            if args[:2] == ("pane", "run"):
                argv_seen.append(args[3])
            if args[:2] == ("agent", "list") and argv_seen:
                looks.append(args)
                if len(looks) >= 3:  # herdr sees the new agent in its pane only after a few looks
                    self.running.setdefault("w2:p3", "")
            return None
        self.tui.answer = answer
        rotate = argparse.Namespace(repo=repo, notes="n", model=None, transcript="/nonexistent/t.jsonl")
        out = self.run_cmd("rotate", rotate)
        self.assertNotIn("exit:", out)
        self.assertEqual(self.running["w1:p0"], f"ex2-{name}")
        self.assertEqual(self.running["w2:p3"], name)
        rec = ProjectRegistry(self.ctx).pm_record(repo)
        self.assertEqual((rec["pane"], rec["previous"]["pane"]), ("w2:p3", "w1:p0"))
        self.assertNotIn("startup dialog", out)
        # The words the outgoing PM gets agree: tell the user to continue in the new tab.
        self.assertIn("retired", out)
        self.assertIn("three or four sentences", argv_seen[0])  # the new PM says what it took over
        self.running["w2:p3"] = name
        self.assertEqual(retire_name("w2:p3", "pm-" + "x" * 29, ctx=self.make()), True)  # clipped to 32 characters
        self.assertEqual(self.running["w2:p3"], "ex-pm-" + "x" * 26)
        self.running["w2:p4"] = "pm-x_"  # a name may end in _ (project_slug keeps it): no other name comes of it
        self.assertTrue(retire_name("w2:p4", "pm-x_", ctx=self.make()))
        self.assertEqual(self.running["w2:p4"], "ex-pm-x_")

    def test_a_rotate_whose_new_pm_cannot_start_changes_nothing(self):
        repo = self.register()
        name = pm_name(repo)
        self.running = {"w1:p0": name}
        self.tui.answer = lambda args: {"pane": {"workspace_id": "w1"}} if args[:2] == ("pane", "get") else None
        self.tui.refuse.add(("pane", "run"))
        out = self.run_cmd("rotate", argparse.Namespace(repo=repo, notes="what is in flight", model=None,
                                                        transcript="/nonexistent/t.jsonl"))
        self.assertIn("exit:", out)
        self.assertIn("stays the PM", out)
        self.assertEqual(self.running, {"w1:p0": name})  # its name back; the new tab closed
        rec = ProjectRegistry(self.ctx).pm_record(repo)
        self.assertEqual(rec["pane"], "w1:p0")
        self.assertNotIn("rotations", rec)
        self.assertIn("what is in flight", (self.ctx.home.project_for(repo).ensure() / "handover.md").read_text())

    def hook(self, name, cwd, stdin=""):
        """Run a hook as Claude Code does: in the session's folder, with the event on stdin."""
        here = os.getcwd()
        os.chdir(cwd)
        try:
            with mock.patch.object(sys, "stdin", io.StringIO(stdin)):
                return self.run_cmd(name, argparse.Namespace(), extra_env={"HERDR_ENV": "1"})
        finally:
            os.chdir(here)

    def test_in_herdr_session_ignores_host_os_environ_when_ctx_env_omits_herdr_env(self):
        isolated = make_ctx(self.base, pane="w1:p0", env={"HERDR_PANE_ID": "w1:p0"})
        isolated.env.pop("HERDR_ENV", None)
        with mock.patch.dict(os.environ, {"HERDR_ENV": "1"}, clear=False):
            self.assertFalse(hooks.in_herdr_session(isolated))

    def named_later(self):
        """The `pm.py name-agent <pane> <name>` processes the hooks started (name_later), as (pane, name)."""
        return [tuple(s["args"][1:3]) for s in self.procs.spawned if s["args"][:1] == ["name-agent"]]

    def conversation(self, repo):
        return Conversation(self.ctx, repo).events()

    def test_hooks_ignore_a_registration_whose_pane_now_holds_another_project(self):
        repo = self.register(pane="w1:p0")
        name = pm_name(repo)
        elsewhere = self.git.project_root(tempfile.mkdtemp(dir=self.base))
        self.running = {"w1:p0": ""}  # a session of another project, in a pane id the server gave out again
        turn = lambda prompt, cwd: json.dumps({"hook_event_name": "UserPromptSubmit", "prompt": prompt, "cwd": cwd})
        self.assertEqual(self.hook("hook-session-start", elsewhere), "")
        self.hook("hook-turn", elsewhere, turn("你好", elsewhere))
        self.assertEqual(self.conversation(repo), [])
        self.assertEqual(self.running, {"w1:p0": ""})
        self.assertEqual(self.named_later(), [])
        # In its own project the same session is the PM: it is told so, and named once herdr sees it.
        self.tui.refuse.add(("agent", "rename"))  # too early: herdr does not see the agent yet
        out = self.hook("hook-session-start", repo)
        self.assertIn(f"You are {name}", out)
        self.assertEqual(self.named_later(), [("w1:p0", name)])
        self.hook("hook-turn", repo, turn("你好", repo))
        self.assertEqual([(e["type"], e["text"]) for e in self.conversation(repo)], [("user", "你好")])
        # A PM claimed with --repo from a folder above the project (pm-issues: ~ for ~/Desktop/…/issues): its log
        # goes on, and when it restarts it is told it is the PM and gets its name back.
        above = str(Path(repo).parent)
        self.hook("hook-turn", above, turn("上面", above))
        self.assertEqual(self.conversation(repo)[-1]["text"], "上面")
        self.tui.refuse.clear()
        out = self.hook("hook-session-start", above)
        self.assertIn(f"You are {name}", out)
        self.assertEqual(self.running, {"w1:p0": name})

    def test_hooks_skip_quietly_without_a_folder_or_a_repo(self):
        repo = self.register(pane="w1:p0")
        self.running = {"w1:p0": ""}
        gone = str(Path(tempfile.mkdtemp(dir=self.base)) / "removed")  # the session's folder no longer exists
        event = json.dumps({"hook_event_name": "UserPromptSubmit", "prompt": "你好", "cwd": gone})
        self.assertEqual(self.hook("hook-turn", repo, event), "")
        path = self.ctx.home.registration(project_slug(repo))
        rec = json.loads(path.read_text())
        rec.pop("repo")  # a registration without its repo
        path.write_text(json.dumps(rec))
        event = json.dumps({"hook_event_name": "UserPromptSubmit", "prompt": "你好", "cwd": repo})
        self.assertEqual(self.hook("hook-turn", repo, event), "")
        self.assertEqual(self.hook("hook-session-start", repo), "")
        self.assertEqual(self.conversation(repo), [])
        self.assertEqual(self.running, {"w1:p0": ""})

    def test_a_reviewer_pane_that_holds_another_agent_now_is_not_closed(self):
        review = {"id": "t-review", "pane": "w2:p3", "worker_pane": "w2:p3", "agent": "w-review"}
        for now in ({"w2:p3": "someone-else"}, {}):  # another agent came in; the reviewer exited, a shell is left
            self.running = {"w1:p0": "pm-x", **now}
            self.assertEqual(end_worker_for(self.make(), review), "")
            self.assertNotIn(("pane", "close", "w2:p3"), self.herdr_calls)
        self.running["w2:p3"] = "w-review"
        self.assertEqual(end_worker_for(self.make(), review), "pane w2:p3")


class PmQuestionCardsAndStaleBlockedTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.repo = str((self.root / "repo").resolve())
        Path(self.repo).mkdir(parents=True)
        subprocess.run(["git", "init", "-q", self.repo], check=True)
        self.hc = FakeHc()
        self.git = GitRepo(worktree_base=self.root / "worktrees")
        self.ctx = self.make()
        self.state = self.ctx.home.root
        slug = project_slug(self.repo)
        self.pm_rec = {"name": f"pm-{slug}", "project": "repo", "repo": self.repo, "pane": "hc:t160", "runtime": "hc"}
        self.ctx.home.registrations.mkdir(parents=True, exist_ok=True)
        self.ctx.home.registration(slug).write_text(json.dumps(self.pm_rec))

    def make(self, pane="hc:t160", hc_term="t160"):
        """A Context for one pm.py process in terminal `pane`; the same ledger home, herdr-core and spawn log."""
        procs = getattr(self, "procs", None)
        ctx = make_ctx(self.root, pane=pane, hc_terminal=hc_term, hc=self.hc, git=self.git, procs=procs,
                       out=StdOutput())
        self.procs = ctx.procs
        return ctx

    def run_pre_tool(self, payload, *, pane="hc:t160", hc_term="t160", lang="en"):
        (self.state / "config.json").write_text(json.dumps({"lang": lang}))
        out = io.StringIO()
        with mock.patch.object(sys, 'stdin', io.StringIO(json.dumps(payload))), contextlib.redirect_stdout(out):
            hooks.cmd_hook_pre_tool(argparse.Namespace(), ctx=self.make(pane, hc_term))
        return out.getvalue().strip()

    def test_pre_tool_hook_denies_ask_user_question_in_pm_and_generates_card_command(self):
        payload = {
            "hook_event_name": "PreToolUse",
            "tool_name": "AskUserQuestion",
            "cwd": self.repo,
            "tool_input": {
                "questions": [{
                    "header": "autoDream 设计稿",
                    "question": "那份未入台账的 autoDream 设计稿怎么处理？",
                    "options": [
                        {"label": "建任务继续做（推荐）", "description": "在台账新建任务并派 worker 实现"},
                        {"label": "先留在暂存", "description": "暂不处理，等之后再说"},
                    ],
                }],
            },
        }
        raw = self.run_pre_tool(payload, lang="zh")
        resp = json.loads(raw)
        hso = resp["hookSpecificOutput"]
        self.assertEqual(hso["hookEventName"], "PreToolUse")
        self.assertEqual(hso["permissionDecision"], "deny")
        reason = hso["permissionDecisionReason"]
        self.assertIn("AskUserQuestion", reason)
        self.assertIn("--status blocked", reason)
        self.assertIn("autoDream 设计稿", reason)
        self.assertIn("建任务继续做", reason)
        self.assertIn("--why", reason)
        self.assertIn("--recommend", reason)
        self.assertNotIn("（推荐）", reason.split("--option")[1].split("--why")[0])

        # Codex request_user_input with a non-first recommended option uses the same schema.
        codex_payload = {
            "hook_event_name": "PreToolUse",
            "tool_name": "request_user_input",
            "cwd": self.repo,
            "tool_input": {
                "questions": [{
                    "header": "Cache backend",
                    "question": "Which cache backend should we use?",
                    "options": [
                        {"label": "SQLite", "description": "single process"},
                        {"label": "Redis (Recommended)", "description": "shared across instances"},
                    ],
                }],
            },
        }
        codex_resp = json.loads(self.run_pre_tool(codex_payload, lang="en"))
        self.assertEqual(codex_resp["hookSpecificOutput"]["permissionDecision"], "deny")
        codex_reason = codex_resp["hookSpecificOutput"]["permissionDecisionReason"]
        self.assertIn("request_user_input", codex_reason)
        self.assertIn("Redis (Recommended)", codex_reason)

    def test_pre_tool_hook_ignores_workers_and_non_question_tools(self):
        ask = {
            "hook_event_name": "PreToolUse",
            "tool_name": "AskUserQuestion",
            "cwd": self.repo,
            "tool_input": {"questions": [{"header": "Q", "question": "Proceed?", "options": [{"label": "Yes"}]}]},
        }
        # Ordinary non-dispatched terminal (not PM and no active worker task): hook stays silent and allows through.
        self.assertEqual(self.run_pre_tool(ask, pane="hc:t22", hc_term="t22"), "")
        # Non-question tool in PM session: hook stays silent.
        self.assertEqual(self.run_pre_tool({
            "hook_event_name": "PreToolUse", "tool_name": "Bash", "cwd": self.repo, "tool_input": {"command": "ls"},
        }), "")

    def test_pre_tool_hook_denies_ask_user_question_in_dispatched_worker_and_redirects_to_update_blocked(self):
        tid = "repo-i18n-311"
        Ledger(self.ctx).save({
            "id": tid,
            "title": "web-i18n",
            "project": "repo",
            "repo": self.repo,
            "status": "in_progress",
            "owner": "pm",
            "pane": "hc:t311",
            "dispatched": True,
            "base": "main",
            "created": self.ctx.clock.now(),
            "log": [],
        })
        self.hc.terminals["t311"] = {"state": "live", "labels": {"task": tid}}
        ask_payload = {
            "hook_event_name": "PreToolUse",
            "tool_name": "AskUserQuestion",
            "cwd": self.repo,
            "tool_input": {
                "questions": [{
                    "header": "i18n fallback",
                    "question": "缺少翻译键时应回退到英文还是保留原键名？",
                    "options": [
                        {"label": "回退到英文（推荐）", "description": "与现有界面行为一致"},
                        {"label": "保留原键名", "description": "便于开发期暴露漏译"},
                    ],
                }],
            },
        }
        raw = self.run_pre_tool(ask_payload, pane="hc:t311", hc_term="t311", lang="zh")
        resp = json.loads(raw)
        hso = resp["hookSpecificOutput"]
        self.assertEqual(hso["hookEventName"], "PreToolUse")
        self.assertEqual(hso["permissionDecision"], "deny")
        reason = hso["permissionDecisionReason"]
        self.assertIn("AskUserQuestion", reason)
        self.assertIn(f"update {tid} --status blocked", reason)
        self.assertIn("--note", reason)
        self.assertIn("缺少翻译键时应回退到英文还是保留原键名？", reason)
        self.assertIn("--option", reason)
        self.assertIn("回退到英文", reason)
        self.assertNotIn("（推荐）", reason.split("--option")[1].split("--why")[0])
        self.assertIn("--why", reason)
        self.assertIn("--recommend", reason)
        self.assertNotIn(" new ", reason)

        # Codex request_user_input & ask_user are also intercepted for active dispatched workers.
        for tool_name in ("request_user_input", "ask_user"):
            codex_payload = {
                "hook_event_name": "PreToolUse",
                "tool_name": tool_name,
                "cwd": self.repo,
                "tool_input": {
                    "questions": [{
                        "header": "Locale file",
                        "question": "Split locale files by module?",
                        "options": [
                            {"label": "Single file"},
                            {"label": "Split by module (Recommended)", "description": "smaller diffs"},
                        ],
                    }],
                },
            }
            c_resp = json.loads(self.run_pre_tool(codex_payload, pane="hc:t311", hc_term="t311", lang="en"))
            self.assertEqual(c_resp["hookSpecificOutput"]["permissionDecision"], "deny")
            c_reason = c_resp["hookSpecificOutput"]["permissionDecisionReason"]
            self.assertIn(tool_name, c_reason)
            self.assertIn(f"update {tid} --status blocked", c_reason)
            self.assertIn("Split by module (Recommended)", c_reason)

        # Fallback by pane + dispatched=True (e.g. without hc task label) also intercepts active worker.
        self.hc.terminals.pop("t311", None)
        fallback_resp = json.loads(self.run_pre_tool(ask_payload, pane="hc:t311", hc_term="t311", lang="en"))
        self.assertEqual(fallback_resp["hookSpecificOutput"]["permissionDecision"], "deny")
        self.assertIn(f"update {tid} --status blocked", fallback_resp["hookSpecificOutput"]["permissionDecisionReason"])

        # Non-in_progress worker tasks (blocked/review/done) are not intercepted.
        self.hc.terminals["t311"] = {"state": "live", "labels": {"task": tid}}
        for st in ("blocked", "review", "done"):
            Ledger(self.ctx).save({
                "id": tid,
                "title": "web-i18n",
                "project": "repo",
                "repo": self.repo,
                "status": st,
                "owner": "pm",
                "pane": "hc:t311",
                "dispatched": True,
                "base": "main",
                "created": self.ctx.clock.now(),
                "log": [],
            })
            self.assertEqual(self.run_pre_tool(ask_payload, pane="hc:t311", hc_term="t311", lang="en"), "")

    def load(self, tid):
        return Ledger(self.ctx).load(tid)

    def conversation(self):
        return Conversation(self.ctx, self.repo).events()

    def test_inline_recommend_marker_on_any_option_and_cleanup(self):
        tid = "repo-rec"
        Ledger(self.ctx).save({"id": tid, "title": "选方案", "project": "repo", "repo": self.repo,
                               "status": "in_progress", "owner": "pm", "base": "main", "created": self.ctx.clock.now()})
        command(self.make(), "update", tid, "--status", "blocked", "--note", "选哪个？",
                "--option", "方案 A", "--why", "快",
                "--option", "方案 B（推荐）", "--why", "更稳")
        task = self.load(tid)
        ev = self.conversation()[-1]
        for rec in (task, ev):
            self.assertEqual(rec["options"], ["方案 A", "方案 B"])
            self.assertEqual(rec["option_notes"], ["快", "更稳"])
            self.assertIs(rec["recommended"], True)
            self.assertEqual(rec["recommended_index"], 1)
        # First option inline marker keeps exact legacy shape (no recommended_index key).
        command(self.make(), "update", tid, "--status", "blocked", "--note", "再问一次？",
                "--option", "First (Recommended)", "--option", "Second")
        task0 = self.load(tid)
        self.assertEqual(task0["options"], ["First", "Second"])
        self.assertIs(task0["recommended"], True)
        self.assertNotIn("recommended_index", task0)
        # Moving on clears all question fields including recommended_index.
        command(self.make(), "update", tid, "--status", "in_progress", "--note", "ok")
        done = self.load(tid)
        for gone in QUESTION_FIELDS:
            self.assertNotIn(gone, done)

    def sends(self):
        """How many background sends (send_async_later: `pm.py _drain-endpoint ...`) were started so far."""
        return len([s for s in self.procs.spawned if s["args"][:1] == ["_drain-endpoint"]])

    def test_pm_send_and_update_send_unblock_worker_blocked_task_and_mark_handled_by_pm(self):
        tid = "repo-at"
        Ledger(self.ctx).save({"id": tid, "title": "项目输入框 @", "project": "repo", "repo": self.repo,
                               "status": "in_progress", "owner": "pm", "pane": "hc:t22", "base": "main",
                               "created": self.ctx.clock.now(),
                               "log": [{"at": self.ctx.clock.now(), "by": "hc:t160", "text": "dispatched"}]})
        worker = lambda: self.make("hc:t22", "t22")
        manager = lambda: self.make("hc:t160", "t160")
        # Worker reports blocked (land blocked by dirty main checkout).
        command(worker(), "update", tid, "--status", "blocked", "--note", "land exit 2: 主检出有未提交改动")
        self.assertEqual(self.load(tid)["status"], "blocked")

        # 1. PM runs `pm.py send <task_id> "..."` -> task immediately moves to in_progress with handled_by="pm".
        self.hc.terminals["t22"] = {"state": "live", "turn": 3}
        command(manager(), "send", tid, "主检出已清理，重新 pm.py land")
        self.assertEqual(self.sends(), 1)
        self.assertEqual(self.load(tid)["status"], "in_progress")
        ev = self.conversation()[-1]
        self.assertEqual(ev["status"], "in_progress")
        self.assertEqual(ev.get("handled_by"), "pm")

        # 2. Worker blocks again; PM runs `pm.py send t22 "..."` (by terminal address) -> still resolves task & unblocks.
        command(worker(), "update", tid, "--status", "blocked", "--note", "blocked again")
        self.hc.terminals["t22"] = {"state": "live", "turn": 4}
        command(manager(), "send", "t22", "retry now")
        self.assertEqual(self.load(tid)["status"], "in_progress")
        self.assertEqual(self.conversation()[-1].get("handled_by"), "pm")

        # 3. Worker blocks again; PM runs `pm.py update <id> --note "..." --send` (without --status) -> auto-resumes!
        command(worker(), "update", tid, "--status", "blocked", "--note", "blocked 3")
        self.hc.terminals["t22"] = {"state": "live", "turn": 5}
        command(manager(), "update", tid, "--note", "继续合并", "--send")
        self.assertEqual(self.load(tid)["status"], "in_progress")
        self.assertEqual(self.conversation()[-1].get("handled_by"), "pm")

        # 4. PM-asked question ON a worker task must NOT be auto-unblocked by PM's subsequent `send` or `update --send`.
        command(manager(), "update", tid, "--status", "blocked", "--note", "选方案 A 还是 B？",
                "--option", "方案 A", "--option", "方案 B", "--recommend")
        self.assertFalse(Caller(manager()).blocked_by_worker(self.load(tid)))
        self.hc.terminals["t22"] = {"state": "live", "turn": 6}
        before = self.sends()
        command(manager(), "send", tid, "先别动，等用户拍板")
        command(manager(), "send", "t22", "继续等一下")
        command(manager(), "update", tid, "--note", "提醒 worker 暂缓", "--send")
        self.assertEqual(self.sends() - before, 3)
        kept = self.load(tid)
        self.assertEqual(kept["status"], "blocked")
        self.assertEqual(kept["options"], ["方案 A", "方案 B"])
        self.assertIs(kept["recommended"], True)
        self.assertNotIn("handled_by", self.conversation()[-1])

        # 5. PM-asked standalone question closed by PM after user answers does NOT spuriously tag handled_by="pm".
        qid = command(manager(), "new", "推送确认", "--repo", self.repo, "--status", "blocked", "--note", "推吗？",
                      "--option", "推", "--option", "先不", "--recommend")
        command(manager(), "update", qid, "--status", "done", "--note", "用户说先不")
        self.assertNotIn("handled_by", self.conversation()[-1])


class UserPromptReceiptTests(unittest.TestCase):
    """Phase 5 (§4.6): coordinator hooks no longer write legacy `receipts.json` or `turns.log`; user prompts
    are recorded in `pm-turn-journal.jsonl` / `pm-turn.json` and `pm_mailbox`, while `receipts.json` stays
    in `INTERNAL_PROJECT_FILES`."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="pm-hooks-receipt-")
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name).resolve()
        self.git = GitRepo(worktree_base=self.base / "worktrees")
        self.repo = self.git.project_root(tempfile.mkdtemp(dir=self.base))
        self.slug = project_slug(self.repo)
        self.hc = FakeHc(terminals={"t182": {"state": "live", "status": {"state": "working"}, "turn": 1}})
        self.ctx = make_ctx(self.base, pane="hc:t182", hc=self.hc, git=self.git, clock=SystemClock(), out=StdOutput())
        self.ctx.hc_terminal = "t182"
        self.ctx.caller = Caller(self.ctx)
        self.ctx.home.registrations.mkdir(parents=True, exist_ok=True)
        self.ctx.home.registration(self.slug).write_text(json.dumps({
            "name": pm_name(self.repo),
            "pane": "hc:t182",
            "runtime": "hc",
            "project": Path(self.repo).name,
            "repo": self.repo,
        }))

    def run_hook(self, payload, *, ctx=None):
        ctx = self.ctx if ctx is None else ctx
        with mock.patch.object(sys, "stdin", io.StringIO(json.dumps(payload))):
            hooks.cmd_hook_turn(argparse.Namespace(), ctx=ctx)

    def test_user_prompt_writes_journal_not_legacy_receipts_or_turns_log(self):
        """Even if conversation.jsonl append fails, pm-turn-journal.jsonl records the turn and legacy
        `receipts.json` / `turns.log` are not created."""
        from pmlib.project.turn_state import TurnTracker

        receipt_path = self.ctx.home.project(self.slug).receipts

        def failing_append(slug, event, *, timeout=None):
            raise OSError("simulated conversation.jsonl lock failure")

        with mock.patch.object(self.ctx.store, "append_event", side_effect=failing_append):
            self.run_hook({
                "hook_event_name": "UserPromptSubmit",
                "cwd": self.repo,
                "session_id": "sess-pm-1",
                "prompt": "帮我看下这个竞态问题",
            })

        self.assertFalse(receipt_path.exists())
        self.assertFalse(self.ctx.home.turn_log.exists())
        tracker = TurnTracker(self.ctx, self.slug)
        entries = tracker.read_journal_entries()
        self.assertTrue(any(e.get("kind") == "hook_prompt" and e.get("cause") == "user" for e in entries))

        proj_events = Projects(self.ctx.store).events(self.slug)
        self.assertEqual(proj_events["events"], [])
        self.assertNotIn("receipts", proj_events)

        state = state_view.dash_state(ctx=self.ctx)
        pm_row = next(p for p in state["pms"] if p["repo"] == self.repo)
        self.assertNotIn("receipts", pm_row)
        self.assertEqual(pm_row["turn"]["phase"], "working")

        # `receipts.json` remains an internal project file so pre-existing legacy files stay hidden.
        receipt_path.write_text(json.dumps({"receipts": [{"at": "2026-11-26 10:00:00", "text": "old"}]}))
        doc_paths = [d.get("path") for d in self.ctx.store.documents(self.slug)]
        self.assertNotIn("receipts.json", doc_paths)


class WorkerSubplanReminder(unittest.TestCase):
    """Fallback PreToolUse reminder: remind a dispatched worker once on its first edit/write without a subplan."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="pm-hooks-subplan-")
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name).resolve()
        self.repo = str(self.base / "repo")
        (self.base / "repo").mkdir()

    def make(self, pane="hc:t20", *, lang="en"):
        ctx = make_ctx(self.base, pane=pane, out=StdOutput(), config={"lang": lang})
        ctx.hc_terminal = pane[3:] if pane.startswith("hc:") else ""
        ctx.caller = Caller(ctx)
        return ctx

    def save_task(self, tid="repo-work", **fields):
        ctx = self.make()
        task = {
            "id": tid,
            "title": "work",
            "project": "repo",
            "repo": self.repo,
            "status": "in_progress",
            "owner": "pm",
            "pane": "hc:t20",
            "dispatched": True,
            "created": ctx.clock.now(),
            "log": [],
            **fields,
        }
        Ledger(ctx).save(task)
        return tid

    def fire_pre_tool(self, tool_name="Edit", pane="hc:t20", *, lang="en"):
        ctx = self.make(pane=pane, lang=lang)
        out = io.StringIO()
        payload = json.dumps({"hook_event_name": "PreToolUse", "tool_name": tool_name, "cwd": self.repo})
        with mock.patch.object(sys, "stdin", io.StringIO(payload)), contextlib.redirect_stdout(out):
            hooks.cmd_hook_pre_tool(argparse.Namespace(), ctx=ctx)
        return out.getvalue().strip()

    def test_reminds_once_on_first_edit_when_subplan_missing(self):
        tid = self.save_task("repo-nosub")
        # Read-only / non-edit tools stay silent and do not trigger or consume the reminder.
        self.assertEqual(self.fire_pre_tool("Read"), "")
        self.assertEqual(self.fire_pre_tool("Bash"), "")
        # First edit triggers a non-blocking additionalContext reminder once.
        raw = self.fire_pre_tool("Edit")
        resp = json.loads(raw)
        hso = resp["hookSpecificOutput"]
        self.assertEqual(hso["hookEventName"], "PreToolUse")
        self.assertNotIn("permissionDecision", hso)
        self.assertIn(f"update {tid} --plan", hso["additionalContext"])
        self.assertIn("sub-steps", hso["additionalContext"])
        saved = Ledger(self.make()).load(tid).raw
        self.assertTrue(saved.get("subplan_reminded"))
        # Subsequent edit/write calls never remind again.
        self.assertEqual(self.fire_pre_tool("Edit"), "")
        self.assertEqual(self.fire_pre_tool("Write"), "")

    def test_zh_reminder_and_codex_apply_patch(self):
        tid = self.save_task("repo-zh")
        resp = json.loads(self.fire_pre_tool("apply_patch", lang="zh"))
        ctx_msg = resp["hookSpecificOutput"]["additionalContext"]
        self.assertIn(f"update {tid} --plan", ctx_msg)
        self.assertIn("子步骤", ctx_msg)

    def test_does_not_remind_when_subplan_present(self):
        self.save_task("repo-hassub", subplan=[{"text": "step 1", "state": "doing"}])
        self.assertEqual(self.fire_pre_tool("Edit"), "")
        self.assertEqual(self.fire_pre_tool("Write"), "")

    def test_skips_review_manual_and_pm_sessions(self):
        self.save_task("repo-rev", pane="hc:t22", review_of="repo-other")
        self.save_task("repo-manual", pane="hc:t23", dispatched=False)
        for pane in ("hc:t22", "hc:t23"):
            self.assertEqual(self.fire_pre_tool("Edit", pane=pane), "")
        # The registered PM receives the delegation reason instead of a worker reminder.
        ctx = self.make(pane="hc:t7")
        ctx.home.registrations.mkdir(parents=True, exist_ok=True)
        ctx.home.registration(project_slug(self.repo)).write_text(json.dumps({
            "name": pm_name(self.repo), "pane": "hc:t7", "project": "repo", "repo": self.repo,
        }))
        self.save_task("repo-pm", pane="hc:t7", dispatched=True)
        self.assertEqual(json.loads(self.fire_pre_tool("Edit", pane="hc:t7"))["hookSpecificOutput"]["permissionDecision"], "deny")


class PmSlowCommandGuardTests(unittest.TestCase):
    """Phase 2 (`O-d`, D2): `PreToolUse` slow foreground command guard in coordinator sessions."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="pm-hooks-slow-")
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name).resolve()
        self.repo = str((self.base / "repo").resolve())
        Path(self.repo).mkdir(parents=True)
        self.hc = FakeHc()

    def make(self, *, pane="hc:t7", config=None):
        ctx = make_ctx(self.base / "ledger", pane=pane, hc=self.hc, out=StdOutput())
        ctx.hc_terminal = pane[3:] if pane.startswith("hc:") else ""
        ctx.env = {**dict(ctx.env), "HC_TERMINAL_ID": ctx.hc_terminal}
        ctx.caller = Caller(ctx)
        if config is not None:
            ctx.home.config.parent.mkdir(parents=True, exist_ok=True)
            ctx.home.config.write_text(json.dumps(config), encoding="utf-8")
        ctx.home.registrations.mkdir(parents=True, exist_ok=True)
        ctx.home.registration(project_slug(self.repo)).write_text(json.dumps({
            "name": pm_name(self.repo), "pane": "hc:t7", "project": "repo", "repo": self.repo,
        }), encoding="utf-8")
        return ctx

    def fire(self, tool, inputs, *, pane="hc:t7", config=None, pi=False):
        ctx = self.make(pane=pane, config=config)
        out = io.StringIO()
        payload = {"hook_event_name": "PreToolUse", "tool_name": tool, "tool_input": inputs, "cwd": self.repo}
        if pi:
            path = ctx.home.registration(project_slug(self.repo))
            path.write_text(json.dumps({**json.loads(path.read_text()), "agent": "pi"}))
            del payload["hook_event_name"]
        with mock.patch.object(sys, "stdin", io.StringIO(json.dumps(payload))), contextlib.redirect_stdout(out):
            hooks.cmd_hook_pre_tool(argparse.Namespace(), ctx=ctx)
        return json.loads(out.getvalue())["hookSpecificOutput"] if out.getvalue() else {}

    def check_roles(self, name, inputs):
        with self.subTest(name=name, inputs=inputs):
            result = self.fire(name, inputs, config={"pm": {"slow_cmd_guard": "off"}, "lang": "zh"})
            self.assertEqual(result.get("hookEventName"), "PreToolUse")
            self.assertEqual(result.get("permissionDecision"), "deny")
            self.assertIn("pm.py dispatch", result["permissionDecisionReason"])
            self.assertIn("--send", result["permissionDecisionReason"])
            self.assertEqual(self.fire(name, inputs, pane="hc:t99"), {})

    def test_native_tool_names_and_payloads(self):
        for name in ("clocksleep", "clock.sleep", "clock__sleep", "mcp__clock__sleep", "wait_agent"):
            self.check_roles(name, {"duration_ms": 1})
        for name in ("Edit", "Write", "MultiEdit", "NotebookEdit", "apply_patch", "functions.apply_patch"):
            self.check_roles(name, {"file_path": str(Path(self.repo) / "module.py")})
        for name in ("Bash", "shell_command", "functions.shell_command", "exec_command",
                     "functions.exec_command", "exec", "functions.exec"):
            self.check_roles(name, {"cmd": "sleep 30"})
        self.check_roles("shell", {"command": ["/bin/sh", "-lc", "sleep 30"]})
        self.check_roles("local_shell_call", {"action": {"command": ["sleep", "30"]}})
        self.check_roles("write_stdin", {"session_id": 1, "chars": "", "yield_time_ms": 60000})

    def test_coordinator_markdown_write_uses_same_paths_for_claude_and_agy(self):
        ctx = self.make()
        docs = ctx.home.project(project_slug(self.repo)).root / "docs"
        briefs = Path(self.repo) / "briefs"
        briefs.mkdir()
        hidden = briefs / "../module.md"
        if os.name != "nt":
            hidden = briefs / "redirect.md"
            hidden.symlink_to(Path(self.repo) / "module.md")
        for path, allowed in ((briefs / "task-1.md", True), (ctx.home.root / "briefs/plan.md", True),
                              (docs / "draft.md", True), (docs / ".history/draft.md", False),
                              (ctx.home.project("project-b").root / "docs/task-1.md", False),
                              (hidden, False), (briefs / "task.py", False),
                              (Path(self.repo) / "module.md", False)):
            for native in (False, True):
                with self.subTest(path=path.name, native=native):
                    data = {"cwd": self.repo}
                    if native:
                        data["toolCall"] = {"id": "task-1", "name": "write_to_file", "args": {"TargetFile": str(path)}}
                    else:
                        data.update(tool_name="Write", tool_input={"file_path": str(path)})
                    out = io.StringIO()
                    with mock.patch.object(sys, "stdin", io.StringIO(json.dumps(data))), contextlib.redirect_stdout(out):
                        hooks.cmd_hook_pre_tool(argparse.Namespace(), ctx=ctx)
                    self.assertEqual(not out.getvalue(), allowed)

    def test_agy_native_tool_policy_is_scoped_to_the_registered_terminal(self):
        for name, args, blocked in (("run_command", {"CommandLine": "git status"}, False),
                                    ("run_command", {"CommandLine": "make build"}, True),
                                    ("write_to_file", {}, True), ("replace_file_content", {}, True),
                                    ("command_status", {}, True), ("send_command_input", {}, True),
                                    ("read_file", {}, False)):
            for pane in ("hc:t7", "hc:task-1"):
                with self.subTest(name=name, args=args, pane=pane):
                    ctx = self.make(pane=pane)
                    data = {"cwd": self.repo, "hookEventName": "PreToolUse",
                            "toolCall": {"id": "task-1", "name": name, "args": args}}
                    out = io.StringIO()
                    with mock.patch.object(sys, "stdin", io.StringIO(json.dumps(data))), contextlib.redirect_stdout(out):
                        hooks.cmd_hook_pre_tool(argparse.Namespace(), ctx=ctx)
                    if blocked and pane == "hc:t7":
                        decision = json.loads(out.getvalue())
                        self.assertEqual(decision["decision"], "deny")
                        self.assertIn("dispatch", decision["reason"])
                    else:
                        self.assertEqual(out.getvalue(), "")

    def test_pm_shell_blocks_operations_including_background_and_compound_commands(self):
        for cmd in (
            "sleep 1", "while true; do sleep 2; done", "hc wait task-1", "python3 pm.py helper wait",
            "pm.py watch", "pm.py send task-1 sample --wait", "wait", "watch -n 1 date", "tail -F events.log", "docker logs -f project-a",
            "monit restart project-a", "sudo systemctl restart project-a", "service project-a restart",
            "docker restart project-a", "docker compose restart project-a", "ssh remote-a 'monit restart project-a'",
            "nohup python3 sample.py", "python3 sample.py &", "sh -c 'sleep 2'", "python3 sample.py",
            "sed -i.bak s/a/b/ module.py", "printf sample > module.py", "git checkout -- module.py",
            "apply_patch", "cat module.py | tee copy.py", "pm.py status && systemctl restart project-a",
            "pm.py status\n/bin/sleep 20", "pm.py land task-1; rm module.py",
            "docker --context ps restart project-a", "systemctl -H status restart project-a",
            "git diff --output=module.py", "find . -delete", "echo \"$(sleep 2)\"",
            "bash", "ssh remote-a", "python3 install.py", "python3 tests/run_checks.py",
        ):
            self.check_roles("Bash", {"command": cmd})
        self.check_roles("Bash", {"command": "python3 sample.py", "run_in_background": True})
        self.check_roles("exec_command", {"cmd": "python3 sample.py", "yield_time_ms": 1})

    def test_pm_coordination_and_read_only_checks(self):
        for cmd in (
            "python3 pm.py status", "pm.py land task-1 --delegate", "hc ls", "git -C repo-a status --short",
            self.make().procs.pm_command() + " dispatch --ask 'monit restart project-a'",
            "pm.py update task-1 --send --note 'sleep 30; nohup sample.sh &'", 'hc send task-1 "sleep 30"',
            "pm.py update task-1 --commit $(git rev-parse HEAD)", "git show HEAD | head -30", "cd repo-a && rg -n sleep .", "cat module.py 2>/dev/null",
            "ls -l >/dev/null 2>&1", "monit status project-a", "systemctl is-active project-a",
            "service project-a status", "docker ps", "find . -name '*.py'", "python3 setup.py --status",
        ):
            with self.subTest(cmd=cmd):
                self.assertEqual(self.fire("Bash", {"command": cmd}), {})
        self.assertEqual(self.fire("shell", {"command": ["/bin/sh", "-lc", "git status"]}), {})
        self.assertEqual(self.fire("clock.curr_time", {}), {})
        self.assertEqual(self.fire("Bash", {"command": "pm.py watch", "run_in_background": True}), {})
        self.check_roles("Bash", {"command": "pm.py watch; sleep 30", "run_in_background": True})
        self.assertEqual(self.fire("Write", {"file_path": str(Path(self.repo) / "briefs/task-1.md")}), {})
        self.check_roles("Write", {"file_path": str(Path(self.repo) / "briefs/../module.md")})

    def test_trust_only_standard_command_paths_and_the_pm_launcher(self):
        for cmd in ("./git status", "repo-a/ls", "/tmp/repo-a/git status", "/usr/bin/../local/project-a/ls",
                    "./python3 pm.py status", "python3 /tmp/repo-a/pm.py wait task-1",
                    "python3 ./setup.py --status", "hc ls && ./ls"):
            self.check_roles("Bash", {"command": cmd})
        for argv in (["/tmp/repo-a/bash", "-lc", "ls"], ["./git", "status"]):
            self.check_roles("shell", {"command": argv})
        for cmd in ("git status", "/usr/bin/git status", "/bin/ls", "/opt/homebrew/bin/rg --files"):
            self.assertEqual(self.fire("Bash", {"command": cmd}), {})
        self.assertEqual(self.fire("shell", {"command": ["/bin/sh", "-lc", "/bin/ls"]}), {})

    def test_streams_and_repeat_sampling_belong_to_workers(self):
        for cmd in ("hc events", "hc --json events --terminal t1", "lsof -r", "/usr/sbin/lsof +r2",
                    "lsof -r 5 -p 123", "lsof -nPr5", "lsof -nP +r 5"):
            self.check_roles("Bash", {"command": cmd})
        for cmd in ("hc ls", "hc events --help", "lsof -nP -p 123", "lsof -cworker", "lsof -- +r2"):
            self.assertEqual(self.fire("Bash", {"command": cmd}), {})

    def test_coordinator_wait_and_git_inspection(self):
        for cmd in ("pm.py wait task-1", "python3 pm.py --home ledger wait task-1 --timeout 30",
                    "python3 ~/.claude/skills/pm/scripts/pm.py wait task-1",
                    "git worktree list --porcelain", "git -C repo-a remote -v"):
            self.assertEqual(self.fire("Bash", {"command": cmd}), {})
        for cmd in ("wait", "hc wait t1", "pm.py helper wait", "pm.py wait task-1 && sleep 5",
                    "git worktree remove repo-a", "git remote remove remote-a"):
            self.check_roles("Bash", {"command": cmd})

    def test_generated_brief_resend_only_admits_the_local_sent_file(self):
        self.base = self.base / "ledger with spaces"
        home = self.make().home
        for path in (home.sent("task-1"), home.sent_escalated("task-1")):
            cmd = f"hc send t1 {file_text(path)}"
            self.assertEqual(self.fire("Bash", {"command": cmd}), {})
            self.assertEqual(self.fire("shell", {"command": ["/bin/sh", "-lc", cmd]}), {})
            for other in (cmd + " && sleep 10", cmd.replace("hc send", "echo"), "ssh remote-a " + shlex.quote(cmd),
                          cmd.replace("$(cat ", "$(cat -n "), cmd.replace(")", "; sleep 10)")):
                self.check_roles("Bash", {"command": other})
        for path in (home.root / "task-1.md", home.sent_dir / ".." / "task-1.md", home.sent_dir / "sample.py"):
            self.check_roles("Bash", {"command": f"hc send t1 {file_text(path)}"})

    def test_tui_session_owns_pane_independently_of_tool_workdir(self):
        pane = {"pane_id": "w1:p1", "workspace_id": "w1"}
        sessions = [{"name": "session-a", "running": True}, {"name": "session-b", "running": True}]
        for current in ("session-a", "session-b"):
            tui = FakeTui(sessions=sessions, current_session=current, panes=[pane],
                          agents=[{**pane, "session": "session-a", "name": "pm-project-a"}])
            ctx = make_ctx(self.base, pane="w1:p1", workspace="w1", tui=tui, env={"HERDR_ENV": "1"}, out=StdOutput())
            ctx.caller = Caller(ctx)
            ctx.home.registrations.mkdir(parents=True, exist_ok=True)
            ctx.home.registration("project-a").write_text(json.dumps({
                "pane": "w1:p1", "workspace": "w1", "session": "session-a", "repo": self.repo, "name": "pm-project-a"
            }))
            payload = {"hook_event_name": "PreToolUse", "tool_name": "Bash",
                       "tool_input": {"command": "sleep 20"}, "cwd": str(self.base / "other")}
            out = io.StringIO()
            with mock.patch.object(sys, "stdin", io.StringIO(json.dumps(payload))), contextlib.redirect_stdout(out):
                hooks.cmd_hook_pre_tool(argparse.Namespace(), ctx=ctx)
            if current == "session-a":
                self.assertEqual(json.loads(out.getvalue())["hookSpecificOutput"]["permissionDecision"], "deny")
            else:
                self.assertEqual(out.getvalue(), "")

    def test_pi_tool_call_keeps_its_existing_policy(self):
        self.assertIn("additionalContext", self.fire("bash", {"command": "sleep 30"}, pi=True))
        self.assertEqual(self.fire("bash", {"command": "sleep 30"}, pi=True,
                                   config={"pm": {"slow_cmd_guard": "off"}}), {})

    def test_existing_advisory_modes_and_pm_identity(self):
        for cmd in ("python3 pm.py land task-1", "ssh remote-a 'ls -la'"):
            for mode, key in (("warn", "additionalContext"), ("deny", "permissionDecision"), ("off", None)):
                with self.subTest(cmd=cmd, mode=mode):
                    result = self.fire("Bash", {"command": cmd}, config={"pm": {"slow_cmd_guard": mode}})
                    if key:
                        self.assertIn(key, result)
                    else:
                        self.assertEqual(result, {})
        for labels in ({"task": "task-1"}, {"helper": "helper-a"}, {"pm": "project-b"}):
            with self.subTest(labels=labels):
                self.hc.terminals["t7"] = {"address": "t7", "labels": labels}
                self.assertEqual(self.fire("clocksleep", {"duration_ms": 1}), {})
        self.assertEqual(self.fire("clocksleep", {"duration_ms": 1}, pane=""), {})

    def _fire_agy(self, name, args, *, pane="hc:t7", config=None, extra=None):
        ctx = self.make(pane=pane, config=config)
        data = {"cwd": self.repo, "hookEventName": "PreToolUse",
                "toolCall": {"id": "call-1", "name": name, "args": args}, **(extra or {})}
        out = io.StringIO()
        with mock.patch.object(sys, "stdin", io.StringIO(json.dumps(data))), contextlib.redirect_stdout(out):
            hooks.cmd_hook_pre_tool(argparse.Namespace(), ctx=ctx)
        return json.loads(out.getvalue()) if out.getvalue().strip() else {}

    def test_agy_pm_blocks_repo_edit_write_and_allows_brief_write_file(self):
        brief = Path(self.repo) / "briefs" / "task-1.md"
        brief.parent.mkdir(exist_ok=True)
        # write_file with agy's `Path` arg: repo files denied, briefs/*.md allowed; edit_file always denied.
        self.assertEqual(self._fire_agy("write_file", {"Path": str(Path(self.repo) / "app.py")}).get("decision"), "deny")
        self.assertEqual(self._fire_agy("write_file", {"Path": str(Path(self.repo) / "README.md")}).get("decision"), "deny")
        self.assertEqual(self._fire_agy("edit_file", {"Path": str(brief)}).get("decision"), "deny")
        self.assertEqual(self._fire_agy("write_file", {"Path": str(brief)}), {})
        # Worker terminal is unaffected.
        self.assertEqual(self._fire_agy("write_file", {"Path": str(Path(self.repo) / "app.py")}, pane="hc:t99"), {})
        self.assertEqual(self._fire_agy("edit_file", {"Path": str(Path(self.repo) / "app.py")}, pane="hc:t99"), {})

    def test_agy_pm_blocks_investigation_commands_schedule_and_daemon(self):
        for cmd in (
            "ssh remote-a 'ls -la'",
            "SSHPASS=secret sshpass -e ssh remote-a 'uptime'",
            "curl -s https://example.com/health",
            "grep -rn token mods/",
            "rg -n token mods/",
            "find . -name '*.py'",
            "git log -n 10 --oneline",
            "git show HEAD",
            "git diff main...HEAD",
            "git grep token",
            "python3 pm.py land task-1",
        ):
            with self.subTest(cmd=cmd):
                res = self._fire_agy("run_command", {"CommandLine": cmd})
                self.assertEqual(res.get("decision"), "deny", f"expected deny for {cmd}")
        # IsDaemon background run_command, native schedule, manage_task, and native search tools are denied.
        self.assertEqual(self._fire_agy("run_command", {"CommandLine": "git status", "IsDaemon": True}).get("decision"), "deny")
        sched = self._fire_agy("schedule", {"DurationSeconds": 60, "Prompt": "check"})
        self.assertEqual(sched.get("decision"), "deny")
        self.assertIn("timer set", sched.get("reason", ""))
        self.assertEqual(self._fire_agy("manage_task", {"Action": "status", "TaskId": "t1"}).get("decision"), "deny")
        self.assertEqual(self._fire_agy("grep_search", {"Query": "foo"}).get("decision"), "deny")
        self.assertEqual(self._fire_agy("find_by_name", {"Pattern": "*.py"}).get("decision"), "deny")
        # Coordination commands and lightweight git status/diff --stat stay allowed.
        for ok_cmd in (
            "git status",
            "git rev-parse HEAD",
            "git diff --stat main...HEAD",
            "python3 pm.py status",
            "python3 pm.py diff task-1",
            "python3 pm.py helper start --async 'inspect logs'",
        ):
            with self.subTest(ok_cmd=ok_cmd):
                self.assertEqual(self._fire_agy("run_command", {"CommandLine": ok_cmd}), {})

    def test_pm_per_turn_tool_threshold_enforces_handoff_and_preserves_coordination(self):
        turn_meta = {"conversationId": "conv-1", "lastUserInput": "check deployment"}
        ctx0 = self.make()
        slug = project_slug(self.repo)
        helper_report = ctx0.home.project(slug).root / "helpers" / "pm" / "probe.md"
        helper_report.parent.mkdir(parents=True, exist_ok=True)
        helper_report.write_text("# probe\n", encoding="utf-8")
        repo_src = Path(self.repo) / "src" / "app.py"
        repo_src.parent.mkdir(parents=True, exist_ok=True)
        repo_src.write_text("x = 1\n", encoding="utf-8")
        repo_brief = Path(self.repo) / "briefs" / "spec.md"
        repo_brief.parent.mkdir(parents=True, exist_ok=True)
        repo_brief.write_text("# spec\n", encoding="utf-8")
        repo_evidence = Path(self.repo) / "evidence" / "tok" / "README.md"
        repo_evidence.parent.mkdir(parents=True, exist_ok=True)
        repo_evidence.write_text("# evidence\n", encoding="utf-8")

        # Coordination commands & coordination reads (helpers/**, BOARD.md, briefs/, evidence/, /tmp report)
        # must NOT count toward the investigation tool threshold.
        for idx in range(1, 5):
            self.assertEqual(
                self._fire_agy("run_command", {"CommandLine": "python3 pm.py status"}, extra={**turn_meta, "stepIdx": idx}),
                {},
            )
        for idx, coord_path in enumerate(
            (helper_report, ctx0.home.board, repo_brief, repo_evidence, Path("/tmp/pm-analysis-report.md")),
            start=5,
        ):
            self.assertEqual(
                self._fire_agy("read_file", {"Path": str(coord_path)}, extra={**turn_meta, "stepIdx": idx}),
                {},
                f"coordination read {coord_path} should be exempt",
            )
        # 6 non-coordination investigation reads on repo source files are allowed.
        for step in range(10, 16):
            res = self._fire_agy("read_file", {"Path": str(repo_src)}, extra={**turn_meta, "stepIdx": step})
            self.assertEqual(res, {}, f"investigation call {step - 9} within limit should pass")
        # 7th non-coordination call (> default threshold 6) is denied with helper delegation prompt.
        blocked = self._fire_agy("read_file", {"Path": str(repo_src)}, extra={**turn_meta, "stepIdx": 16})
        self.assertEqual(blocked.get("decision"), "deny")
        self.assertIn("helper start", blocked.get("reason", ""))
        self.assertIn("7/6", blocked.get("reason", ""))
        # Even after exceeding threshold, coordination reads (helpers/**, /tmp) and pm.py commands stay allowed.
        self.assertEqual(
            self._fire_agy("read_file", {"Path": str(helper_report)}, extra={**turn_meta, "stepIdx": 17}),
            {},
        )
        self.assertEqual(
            self._fire_agy("read_file", {"Path": "/tmp/pm-analysis-report.md"}, extra={**turn_meta, "stepIdx": 18}),
            {},
        )
        self.assertEqual(
            self._fire_agy("run_command", {"CommandLine": "python3 pm.py helper start --async 'check'"},
                           extra={**turn_meta, "stepIdx": 19}),
            {},
        )
        # A new user turn resets the counter.
        self.assertEqual(
            self._fire_agy("read_file", {"Path": str(repo_src)},
                           extra={"conversationId": "conv-1", "lastUserInput": "next turn", "stepIdx": 20}),
            {},
        )
        # Disabling via config pm.max_turn_tools=0 allows >6 calls.
        for step in range(1, 9):
            self.assertEqual(
                self._fire_agy("read_file", {"Path": str(repo_src)},
                               config={"pm": {"max_turn_tools": 0}},
                               extra={"conversationId": "conv-2", "lastUserInput": "unbounded", "stepIdx": step}),
                {},
            )
        # Claude/Codex PM with session_id emits additionalContext warning past threshold on repo reads.
        for step in range(1, 7):
            ctx = self.make(config={"lang": "zh"})
            payload = {"hook_event_name": "PreToolUse", "tool_name": "Read", "session_id": "cc-s1",
                       "tool_input": {"file_path": str(repo_src)}, "cwd": self.repo}
            out = io.StringIO()
            with mock.patch.object(sys, "stdin", io.StringIO(json.dumps(payload))), contextlib.redirect_stdout(out):
                hooks.cmd_hook_pre_tool(argparse.Namespace(), ctx=ctx)
            self.assertEqual(out.getvalue().strip(), "")
        ctx = self.make(config={"lang": "zh"})
        payload = {"hook_event_name": "PreToolUse", "tool_name": "Read", "session_id": "cc-s1",
                   "tool_input": {"file_path": str(repo_src)}, "cwd": self.repo}
        out = io.StringIO()
        with mock.patch.object(sys, "stdin", io.StringIO(json.dumps(payload))), contextlib.redirect_stdout(out):
            hooks.cmd_hook_pre_tool(argparse.Namespace(), ctx=ctx)
        warn = json.loads(out.getvalue())["hookSpecificOutput"]
        self.assertIn("additionalContext", warn)
        self.assertIn("helper start", warn["additionalContext"])

    def test_pm_turn_hook_isolates_foreign_engines_and_custom_codex_home(self):
        # 1. Agy PM ignores UserPromptSubmit/Stop even from a custom CODEX_HOME outside ~/.codex/.
        custom_cx_home = self.base / "custom-cx-profile"
        custom_cx_tr = custom_cx_home / "sessions" / "2026" / "12" / "05" / "custom-session.jsonl"
        custom_cx_tr.parent.mkdir(parents=True, exist_ok=True)
        custom_cx_tr.write_text(
            json.dumps({"type": "session_meta", "payload": {"id": "cx-custom-1", "cwd": self.repo, "source": "cli"}}) + "\n",
            encoding="utf-8",
        )
        ctx = self.make()
        ctx.env = {**dict(ctx.env), "CODEX_HOME": str(custom_cx_home)}
        reg_path = ctx.home.registration(project_slug(self.repo))
        reg_path.write_text(json.dumps({**json.loads(reg_path.read_text()), "agent": "agy"}))
        payload = {
            "hook_event_name": "UserPromptSubmit",
            "cwd": self.repo,
            "session_id": "cx-custom-1",
            "transcript_path": str(custom_cx_tr),
            "prompt": "Reply with exactly OK",
        }
        with mock.patch.object(sys, "stdin", io.StringIO(json.dumps(payload))):
            hooks.cmd_hook_turn(argparse.Namespace(), ctx=ctx)
        proj_dir = ctx.home.project_for(self.repo).root
        self.assertFalse((proj_dir / "taken-in.json").exists())
        self.assertFalse((proj_dir / "pm-turn.json").exists())
        self.assertFalse((proj_dir / "conversation.jsonl").exists())

        # 2. Claude PM ignores Codex subprocess with custom CODEX_HOME (no /.codex/ in path).
        reg_path.write_text(json.dumps({**json.loads(reg_path.read_text()), "agent": "claude"}))
        with mock.patch.object(sys, "stdin", io.StringIO(json.dumps({**payload, "turn_id": "turn-1"}))):
            hooks.cmd_hook_turn(argparse.Namespace(), ctx=ctx)
        self.assertFalse((proj_dir / "taken-in.json").exists())
        self.assertFalse((proj_dir / "pm-turn.json").exists())
        self.assertFalse((proj_dir / "conversation.jsonl").exists())

        # 3. Codex PM ignores one-shot `codex exec` child (`source: "exec"`), even with a >22 KiB session_meta line.
        exec_tr = custom_cx_home / "sessions" / "2026" / "12" / "05" / "exec-probe.jsonl"
        large_meta = {
            "type": "session_meta",
            "payload": {
                "id": "cx-exec-1",
                "cwd": self.repo,
                "base_instructions": {"text": "x" * 32_768},
                "source": "exec",
                "originator": "codex_exec",
            },
        }
        exec_line = json.dumps(large_meta) + "\n"
        self.assertGreater(len(exec_line.encode("utf-8")), 32_768)
        exec_tr.write_text(exec_line, encoding="utf-8")
        reg_path.write_text(json.dumps({**json.loads(reg_path.read_text()), "agent": "codex"}))
        with mock.patch.object(sys, "stdin", io.StringIO(json.dumps({**payload, "session_id": "cx-exec-1", "transcript_path": str(exec_tr), "turn_id": "turn-2"}))):
            hooks.cmd_hook_turn(argparse.Namespace(), ctx=ctx)
        self.assertFalse((proj_dir / "taken-in.json").exists())
        self.assertFalse((proj_dir / "pm-turn.json").exists())
        self.assertFalse((proj_dir / "conversation.jsonl").exists())

        # 4. Codex PM ignores Claude subprocess with custom CLAUDE_CONFIG_DIR.
        custom_cl_home = self.base / "custom-cl-profile"
        custom_cl_tr = custom_cl_home / "projects" / "repo" / "cl-sub.jsonl"
        custom_cl_tr.parent.mkdir(parents=True, exist_ok=True)
        custom_cl_tr.write_text("", encoding="utf-8")
        ctx_cl = self.make()
        reg_path.write_text(json.dumps({**json.loads(reg_path.read_text()), "agent": "codex"}))
        ctx_cl.env = {**dict(ctx_cl.env), "CLAUDE_CONFIG_DIR": str(custom_cl_home)}
        with mock.patch.object(sys, "stdin", io.StringIO(json.dumps({**payload, "session_id": "cl-sub", "transcript_path": str(custom_cl_tr)}))):
            hooks.cmd_hook_turn(argparse.Namespace(), ctx=ctx_cl)
        self.assertFalse((proj_dir / "conversation.jsonl").exists())

        # 5. Real interactive Codex PM (`source: "cli"`) IS recorded normally.
        with mock.patch.object(sys, "stdin", io.StringIO(json.dumps({**payload, "prompt": "看下状态", "turn_id": "turn-3"}))):
            hooks.cmd_hook_turn(argparse.Namespace(), ctx=ctx)
        self.assertTrue((proj_dir / "conversation.jsonl").exists())
        self.assertIn("看下状态", (proj_dir / "conversation.jsonl").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
