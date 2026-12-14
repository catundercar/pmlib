"""Always-on PM P4: the project PM sleeps when idle and an inbox event wakes it in the same native session.

Each test runs in its own temporary ledger. The deliverer tests use a fake clock and a fake hc; the PM agent they put
to sleep, the services they must leave alone and the seat's sessions in the end-to-end tests are real processes in
their own process groups under the test's temporary folder. Nothing here touches a real ledger, hc, terminal or agent.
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
import signal
import subprocess
import sys
import tempfile
import textwrap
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
    os.environ["PM_HOME"] = str(Path(tempfile.gettempdir()) / "pm-home-for-test-dormancy")
    try:
        import pmlib.context  # noqa: F401, E402
    finally:
        if _saved_pm_home is None:
            os.environ.pop("PM_HOME", None)
        else:
            os.environ["PM_HOME"] = _saved_pm_home

from fakes import FakeClock, FakeHc, FakeTui, make_ctx  # noqa: E402
from pmlib import osutil  # noqa: E402
from pmlib.caller import Caller  # noqa: E402
from pmlib.commands import dormancy as dormancy_cmd  # noqa: E402
from pmlib.context import StdOutput, SystemClock  # noqa: E402
from pmlib.errors import Refused  # noqa: E402
from pmlib.events.deliverer import Deliverer  # noqa: E402
from pmlib.events.supervisor import deliver_under_typist_lock  # noqa: E402
from pmlib.gitrepo import GitRepo  # noqa: E402
from pmlib.home import project_slug  # noqa: E402
from pmlib.manager import seat as seat_mod  # noqa: E402
from pmlib.manager.service import ManagerSessions  # noqa: E402
from pmlib.messaging.address import LogicalAddress, parse_legacy_endpoint  # noqa: E402
from pmlib.messaging.envelope import P4_BATCH, Envelope, new_env_id  # noqa: E402
from pmlib.messaging.principal import Principal  # noqa: E402
from pmlib.project import dormancy as dormancy_mod  # noqa: E402
from pmlib.project.approvals import Approvals  # noqa: E402
from pmlib.project.conversation import Conversation  # noqa: E402
from pmlib.project.dormancy import Dormancy, for_registration  # noqa: E402
from pmlib.project.project import pm_name  # noqa: E402
from pmlib.project.timers import Timers  # noqa: E402
from pmlib.project.turn_state import TurnTracker  # noqa: E402
from pmlib.store import lock_file, unlock_file  # noqa: E402
from pmlib.views.state import dash_state  # noqa: E402  (pm.py state)
from test_deliverer import _EventsFakeHc, _MarkFakeProcs  # noqa: E402

MIN = 60


def _sleeper(tag: str = "agent") -> subprocess.Popen:
    """A real process in a process group of its own (as the seat starts its agent, as a service runs)."""
    return subprocess.Popen([sys.executable, "-c", f"import time; time.sleep(600)  # {tag}"],
                            start_new_session=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL)


def _reap(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        with contextlib.suppress(OSError):
            os.killpg(proc.pid, signal.SIGKILL)
    with contextlib.suppress(Exception):
        proc.wait(timeout=5)


def _wait_for(cond, timeout=15.0, step=0.05):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        value = cond()
        if value:
            return value
        time.sleep(step)
    return cond()


class _SeatLock:
    """Holds a project's seat.lock as a running `pm.py seat` does."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.fh = open(path, "a+")
        lock_file(self.fh)

    def release(self) -> None:
        with contextlib.suppress(OSError):
            unlock_file(self.fh)
        self.fh.close()


# ── the state machine ──────────────────────────────────────────────────────────────────────────────────────────────


def _race_wake(home: str, slug: str, start_at: float, out_q) -> None:
    ctx = make_ctx(home, clock=SystemClock())
    while time.time() < start_at:
        time.sleep(0.001)
    out_q.put(Dormancy(ctx, slug).request_wake("race", by=f"p{os.getpid()}"))


class StateMachine(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="pm-dormancy-")
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name).resolve()
        self.clock = FakeClock(datetime.datetime(2026, 12, 5, 9, 0, 0))
        self.ctx = make_ctx(self.base, clock=self.clock)
        self.slug = "project-a"
        self.ctx.home.project(self.slug).ensure()
        self.dorm = Dormancy(self.ctx, self.slug)

    def sleep_now(self, pid=4242):
        return self.dorm.begin_sleep(agent_pid=pid, kind="claude", argv=["claude"], terminal="t7",
                                     session={"kind": "claude", "id": "s-1"})

    def test_on_by_default_without_writing_a_setting(self):
        self.assertTrue(self.dorm.enabled())                    # no dormancy.json: on
        self.assertTrue(self.dorm.snapshot()["enabled"])
        self.assertEqual(self.dorm.state(), "awake")
        self.assertFalse(self.dorm.path.exists())               # reading the default writes nothing
        self.assertEqual(self.dorm.idle_s(), dormancy_mod.DEFAULT_IDLE_S)
        self.assertTrue(self.sleep_now())                       # and a sleep is allowed

    def test_an_explicit_off_is_respected(self):
        self.dorm.configure(enabled=False)
        self.assertFalse(self.dorm.enabled())
        self.assertFalse(self.dorm.snapshot()["enabled"])
        self.assertFalse(self.sleep_now())                      # off: a sleep is refused
        self.assertEqual(self.dorm.state(), "awake")

    def test_sleep_and_single_flight_wake(self):
        self.dorm.configure(enabled=True, idle_s=120)
        self.assertTrue(self.sleep_now())
        self.assertFalse(self.sleep_now())                      # not awake: a second sleep changes nothing
        self.assertTrue(self.dorm.slept(4242))
        self.assertFalse(self.dorm.slept(4243))
        moved, wid = self.dorm.request_wake("user message", by="deliverer")
        self.assertTrue(moved)
        for _ in range(5):                                      # every later request: the same wake, no new one
            self.assertEqual(self.dorm.request_wake("worker report", by="typist"), (False, wid))
        self.assertEqual(self.dorm.read()["wake"]["reason"], "user message")
        self.dorm.finish_wake(wid, mode="resumed", agent_pid=99)
        cur = self.dorm.read()
        self.assertEqual((cur["state"], cur["wakes"], cur["last_wake"]["mode"]), ("awake", 1, "resumed"))
        self.assertEqual(self.dorm.request_wake("late", by="x"), (False, ""))   # awake: nothing to wake
        events = [h["event"] for h in self.dorm.history()]
        self.assertEqual(events, ["configure", "sleep", "wake_requested", "wake_resumed"])

    def test_dormant_needs_a_live_seat(self):
        self.dorm.configure(enabled=True)
        self.sleep_now()
        self.assertFalse(self.dorm.dormant())                   # no seat holds seat.lock: stale, not dormant
        lock = _SeatLock(self.ctx.home.project(self.slug).seat_lock)
        self.addCleanup(lock.release)
        self.assertTrue(self.dorm.dormant())

    def test_turning_off_while_asleep_wakes_it(self):
        self.dorm.configure(enabled=True)
        self.sleep_now()
        self.dorm.configure(enabled=False)
        cur = self.dorm.read()
        self.assertEqual((cur["state"], cur["wake"]["by"]), ("waking", "user"))

    def test_reset_and_cancel(self):
        self.dorm.configure(enabled=True)
        self.sleep_now(pid=11)
        self.dorm.cancel_sleep(12, "other pid")                 # another agent: untouched
        self.assertEqual(self.dorm.state(), "sleeping")
        self.dorm.cancel_sleep(11, "stop failed")
        self.assertEqual(self.dorm.state(), "awake")
        self.sleep_now(pid=13)
        self.dorm.reset("rotation")
        self.assertEqual(self.dorm.state(), "awake")

    def test_concurrent_wake_requests_from_many_processes_wake_once(self):
        ctx = make_ctx(self.base, clock=SystemClock())
        dorm = Dormancy(ctx, self.slug)
        dorm.configure(enabled=True)
        dorm.begin_sleep(agent_pid=7, kind="claude", argv=["claude"], terminal="t7",
                         session={"kind": "claude", "id": "s-1"})
        mp = multiprocessing.get_context("spawn")
        q = mp.Queue()
        start_at = time.time() + 1.5
        procs = [mp.Process(target=_race_wake, args=(str(self.base), self.slug, start_at, q)) for _ in range(8)]
        for p in procs:
            p.start()
        results = [q.get(timeout=30) for _ in procs]
        for p in procs:
            p.join(timeout=30)
        threads_out = []
        ts = [threading.Thread(target=lambda: threads_out.append(dorm.request_wake("thread", by="t"))) for _ in range(8)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        moved = [r for r in results + threads_out if r[0]]
        self.assertEqual(len(moved), 1, results + threads_out)
        self.assertEqual({r[1] for r in results + threads_out}, {moved[0][1]})
        self.assertEqual([h["event"] for h in dorm.history()].count("wake_requested"), 1)


# ── the deliverer: deciding to sleep, asking for the wake ─────────────────────────────────────────────────────────


class DelivererBase(unittest.TestCase):
    """A project with a seated PM whose agent is a real process, a fake hc and a fake clock."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="pm-dormancy-deliver-")
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name).resolve()
        repo_dir = self.base / "repo-a"
        repo_dir.mkdir()
        self.git = GitRepo(worktree_base=self.base / "worktrees")
        self.repo = self.git.project_root(str(repo_dir))
        self.slug = project_slug(self.repo)
        self.clock = FakeClock(datetime.datetime(2026, 12, 5, 9, 0, 0))
        self.hc = _EventsFakeHc(Path(self.repo).name, clock=self.clock)
        self.procs = _MarkFakeProcs(make_ctx(self.base).home, env={"PM_HOME": str(self.base / "ledger")})
        c = self.ctx()
        c.home.registrations.mkdir(parents=True, exist_ok=True)
        self.reg = {"name": pm_name(self.repo), "project": Path(self.repo).name, "repo": self.repo, "pane": "hc:t7",
                    "runtime": "hc", "terminal": "t7", "agent": "claude", "seat": True,
                    "agent_session": {"kind": "claude", "id": "sess-1"}}
        c.home.registration(self.slug).write_text(json.dumps(self.reg))
        self.files = c.home.project_for(self.repo)
        self.files.ensure()
        self.agent = _sleeper()
        self.addCleanup(_reap, self.agent)
        self.seat_lock = _SeatLock(self.files.seat_lock)
        self.addCleanup(self.seat_lock.release)
        self.files.seat_state.write_text(json.dumps({
            "pid": os.getpid(), "terminal": "t7", "agent_pid": self.agent.pid, "kind": "claude",
            "argv": ["claude", "--model", "opus"], "foreground_host": False,
            "dormancy": dormancy_mod.SEAT_CAPABILITY}))
        self.dorm = for_registration(c, self.slug, self.reg)

    def ctx(self):
        c = make_ctx(self.base, pane="hc:t20", hc=self.hc, tui=FakeTui(agents=[]), git=self.git, procs=self.procs,
                     clock=self.clock, out=StdOutput())
        c.caller = Caller(c)
        return c

    def deliverer(self):
        return Deliverer(self.ctx(), self.repo, slug=self.slug)

    def look(self, d, n=1, state="idle"):
        self.hc.pm_states[:] = [state]
        changes = self.hc.change_waiter()
        out = None
        for _ in range(n):
            out = d.look(changes, {})
        return out

    def sends(self):
        return [c for c in self.hc.hc_calls if c[0] == "send"]

    def _blocked(self, why, prepare):
        self.dorm.configure(enabled=True, idle_s=MIN)
        prepare()
        d = self.deliverer()
        for _ in range(3):
            self.look(d, 2)
            self.clock.advance(2 * MIN)
        self.assertIsNone(self.agent.poll(), why)
        self.assertEqual(self.dorm.state(), "awake", why)

    def _sleep(self):
        self.dorm.configure(enabled=True, idle_s=MIN)
        d = self.deliverer()
        self.look(d, 2)
        self.clock.advance(2 * MIN)
        self.look(d)
        self.assertIsNotNone(_wait_for(lambda: self.agent.poll()))
        self.assertEqual(self.dorm.state(), "sleeping")
        return d


class DelivererDormancy(DelivererBase):
    """The project's deliverer puts an idle PM to sleep and asks for one wake when something is owed to it."""

    def test_turned_off_never_sleeps(self):
        self.dorm.configure(enabled=False)
        d = self.deliverer()
        for _ in range(4):
            self.look(d, 2)
            self.clock.advance(3 * 3600)
        self.assertIsNone(self.agent.poll())                        # the agent is never stopped
        self.assertEqual(self.dorm.state(), "awake")
        self.assertEqual([h["event"] for h in self.dorm.history()], ["configure"])

    def test_on_by_default_an_idle_pm_sleeps_after_the_default_idle_time(self):
        self.assertFalse(self.dorm.path.exists())                   # never configured
        d = self.deliverer()
        self.look(d, 2)
        self.clock.advance(dormancy_mod.DEFAULT_IDLE_S - MIN)
        self.look(d)
        self.assertIsNone(self.agent.poll())                        # not yet the default idle time
        self.clock.advance(2 * MIN)
        self.look(d)
        self.assertIsNotNone(_wait_for(lambda: self.agent.poll()))
        self.assertEqual(self.dorm.state(), "sleeping")

    def test_an_idle_pm_sleeps_after_the_idle_time_and_only_then(self):
        self.dorm.configure(enabled=True, idle_s=10 * MIN)
        d = self.deliverer()
        wait = self.look(d, 2)
        self.assertGreater(wait, 0)
        self.clock.advance(9 * MIN)
        self.look(d)
        self.assertIsNone(self.agent.poll())                        # 9 of 10 min: still awake
        self.clock.advance(2 * MIN)
        self.look(d)
        self.assertIsNotNone(_wait_for(lambda: self.agent.poll()))  # its own process group was stopped
        cur = self.dorm.read()
        self.assertEqual((cur["state"], cur["agent_pid"], cur["session"]), ("sleeping", self.agent.pid,
                                                                           {"kind": "claude", "id": "sess-1"}))
        self.assertIn("conversation_offset", cur["checkpoint"])
        self.assertEqual(self.sends(), [])

    def test_activity_restarts_the_idle_count(self):
        self.dorm.configure(enabled=True, idle_s=10 * MIN)
        d = self.deliverer()
        self.look(d, 2)
        self.clock.advance(8 * MIN)
        self.look(d, state="working")                               # the PM did something
        self.clock.advance(5 * MIN)
        self.look(d, 2)                                             # quiet again from here
        self.clock.advance(6 * MIN)
        self.look(d)
        self.assertIsNone(self.agent.poll())                        # 13 min after the start, 6 of quiet: not yet
        self.clock.advance(5 * MIN)
        self.look(d)
        self.assertIsNotNone(_wait_for(lambda: self.agent.poll()))

    def test_an_active_task_keeps_it_awake(self):
        def prepare():
            tdir = self.ctx().home.tasks
            tdir.mkdir(parents=True, exist_ok=True)
            (tdir / "task-1.json").write_text(json.dumps({
                "id": "task-1", "title": "t", "status": "in_progress", "project": Path(self.repo).name,
                "repo": self.repo, "created": "2026-12-05 08:00:00", "updated": "2026-12-05 08:00:00", "log": []}))
        self._blocked("active task", prepare)

    def test_background_work_under_the_agent_keeps_it_awake(self):
        self._blocked("background work", lambda: setattr(self.procs, "_background_work", lambda info: ["npm run dev"]))

    def test_a_registered_service_in_the_agent_group_keeps_it_awake(self):
        def prepare():
            (self.files.root / "services.json").write_text(json.dumps(
                {"services": [{"name": "web", "pid": self.agent.pid, "host": "detached"}]}))
        self._blocked("service in group", prepare)

    def test_no_resumable_session_keeps_it_awake(self):
        def prepare():
            reg = dict(self.reg, agent_session=None)
            self.ctx().home.registration(self.slug).write_text(json.dumps(reg))
        self._blocked("no session", prepare)

    def test_keep_warm_and_a_rotation_keep_it_awake(self):
        self._blocked("keep warm", lambda: self.dorm.configure(
            keep_warm_until_ms=int(self.clock.time() * 1000) + 3600_000))

    def test_a_queued_rotation_keeps_it_awake(self):
        self._blocked("rotation", lambda: (self.files.root / "rotation-pending.json").write_text("{}"))

    def test_a_restricted_foreground_seat_never_sleeps(self):
        def prepare():
            st = json.loads(self.files.seat_state.read_text())
            self.files.seat_state.write_text(json.dumps(dict(st, foreground_host=True)))
        self._blocked("foreground host", prepare)

    def test_an_envelope_owed_to_the_pm_keeps_it_awake(self):
        def prepare():
            TurnTracker(self.ctx(), self.repo).send_user_message(msg_id="u-1", text="hello")
        self.dorm.configure(enabled=True, idle_s=MIN)
        prepare()
        d = self.deliverer()
        # The deliverer types it first (the PM is idle); only then, once nothing is owed, can a sleep come.
        self.look(d, 2)
        self.assertTrue(any("hello" in c[-1] for c in self.sends()))
        self.assertIsNone(self.agent.poll())

    def test_events_owed_to_a_sleeping_pm_ask_for_one_wake_and_nothing_is_typed(self):
        d = self._sleep()
        sends_before = len(self.sends())
        ctx = self.ctx()
        tracker = TurnTracker(ctx, self.repo)
        # Four kinds of inbox event arrive close together: a user message, a worker report, a due P1 timer and a P3
        # approval decision.
        tracker.send_user_message(msg_id="u-1", text="what is the status?")
        Conversation(ctx, self.repo).record("agent", by="hc:t20", text="task-1 finished, commit abc123", wake=True)
        Timers(ctx, self.slug).set(due_ms=int(self.clock.time() * 1000), note="has task-1 reported?")
        approvals = Approvals(ctx, self.slug)
        req = approvals.request(requester="pm", tool="git push --force", args="origin feat", reason="rebase")
        approvals.decide(req["id"], "approved", by="user")
        d.timers_look()                                             # the deliverer fires the timer, files the answer
        for _ in range(6):
            wait = self.look(d)
            self.assertIsNotNone(wait)                              # it stays up while the seat lives
        cur = self.dorm.read()
        self.assertEqual(cur["state"], "waking")
        self.assertEqual([h["event"] for h in self.dorm.history()].count("wake_requested"), 1)
        self.assertEqual(len(self.sends()), sends_before)           # nothing typed into a terminal with no agent
        kinds = [it.envelope.kind for it in tracker.pm_mailbox.pending_for_endpoint()]
        self.assertIn("chat.user", kinds)
        self.assertIn("event.timer", kinds)
        self.assertIn("event.approval", kinds)

        # The seat resumes the session (here: the state moves on as the seat does); then everything is delivered,
        # the log events as one batch.
        self.dorm.finish_wake(cur["wake"]["id"], mode="resumed")
        for _ in range(10):
            self.clock.advance(5)                                   # the loop's own waits (events settle)
            self.look(d)
        texts = [c[-1] for c in self.sends()[sends_before:]]
        joined = "\n".join(texts)
        self.assertIn("what is the status?", joined)
        self.assertIn("task-1 finished", joined)
        self.assertIn("has task-1 reported?", joined)
        self.assertIn("git push --force", joined)
        self.assertEqual(sum("task-1 finished" in t for t in texts), 1)  # the batch is typed once

    def test_a_sender_never_types_into_a_sleeping_pm(self):
        self._sleep()
        ctx = self.ctx()
        now_ms = int(self.clock.time() * 1000)
        env = Envelope(env_id=new_env_id(now_ms), idempotency_key="notify-1", schema_version=1, created_ms=now_ms,
                       kind="event.notify", sender=Principal.supervisor(self.slug),
                       recipient=LogicalAddress.pm(self.slug), project=self.slug, cause={"kind": "notify"},
                       priority=P4_BATCH, body={"text": "[from hc:t20] ping"})
        ep = parse_legacy_endpoint("hc:t7", runtime_hint="hc")
        with mock.patch("pmlib.events.deliver.Delivery.ensure_running") as started:
            out = deliver_under_typist_lock(ctx, ep, env, repo=self.repo, if_idle=False)
        self.assertIsNone(out)                                      # queued for the deliverer, not typed
        self.assertTrue(started.called)
        self.assertEqual(self.sends(), [])
        item = TurnTracker(ctx, self.repo).pm_mailbox.get_by_key("notify-1")
        self.assertEqual((item.state, item.hold_reason), ("accepted", "pm_dormant"))
        self.assertEqual(self.dorm.state(), "waking")

    def test_state_shows_a_sleeping_pm_as_idle_not_offline(self):
        self._sleep()
        ctx = self.ctx()
        self.hc.terminals["t7"] = {"state": "live", "labels": {"pm": Path(self.repo).name}, "status": {}}
        with mock.patch.object(type(ctx.hc), "get_raw", lambda _s, term, *, errors=False, timeout=60: (
                {"state": "live", "address": "t7", "name": pm_name(self.repo), "labels": {"pm": Path(self.repo).name},
                 "status": {}} if term in ("t7", "hc:t7") else None)):
            state = dash_state(ctx)
        pm, = [p for p in state["pms"] if p.get("repo") == self.repo]
        self.assertNotEqual(pm["status"], "offline")
        self.assertEqual(pm["dormancy"]["state"], "sleeping")
        self.assertTrue(pm["dormancy"]["enabled"])


# ── the CLI ────────────────────────────────────────────────────────────────────────────────────────────────────────


class CliBase(unittest.TestCase):
    """A project registered in a temporary ledger, run through the CLI."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="pm-dormancy-cli-")
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name).resolve()
        self.repo = str(self.base / "repo-a")
        Path(self.repo).mkdir()
        self.slug = "repo-a"
        c = self.ctx()
        c.home.registrations.mkdir(parents=True, exist_ok=True)
        c.home.registration(self.slug).write_text(json.dumps(
            {"name": "pm-repo-a", "project": "repo-a", "repo": self.repo, "pane": "hc:t7", "runtime": "hc",
             "terminal": "t7", "agent": "claude", "slug": self.slug}))
        c.home.project_for(self.repo).ensure()

    def ctx(self, pane=""):
        return make_ctx(self.base, pane=pane, clock=FakeClock(datetime.datetime(2026, 12, 5, 9, 0, 0)))

    def run_cmd(self, *argv, pane=""):
        from pmlib import cli

        ctx = self.ctx(pane)
        a = cli.build_parser().parse_args(["dormancy", *argv])
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            try:
                dormancy_cmd.cmd_dormancy(a, ctx=ctx)
            except SystemExit as exc:
                if isinstance(exc.code, str):
                    err.write(exc.code)
        return ctx.out.stdout, ctx.out.stderr + err.getvalue()


class Cli(CliBase):
    def test_on_off_status_and_user_only(self):
        out, _ = self.run_cmd("--project", self.slug)
        self.assertIn("dormancy on", out)                          # on by default
        out, _ = self.run_cmd("on", "--idle", "30m", "--project", self.slug)
        self.assertIn("dormancy on", out)
        self.assertIn("sleeps after 30m", out)
        dorm = for_registration(self.ctx(), self.slug, {"repo": self.repo})
        self.assertEqual((dorm.enabled(), dorm.idle_s()), (True, 1800))
        out, _ = self.run_cmd("status", "--json", "--project", self.slug)
        self.assertEqual(json.loads(out.splitlines()[-1])["state"], "awake")
        _, err = self.run_cmd("on", "--idle", "10s", "--project", self.slug)
        self.assertIn("--idle must be between", err)
        # A PM terminal may read it but not change it: the user decides.
        _, err = self.run_cmd("off", "--project", self.slug, pane="hc:t7")
        self.assertTrue(err)
        self.assertTrue(dorm.enabled())
        out, _ = self.run_cmd("off", "--project", self.slug)
        self.assertIn("dormancy off", out)
        self.assertFalse(dorm.enabled())


# ── end to end: a real seat process tree, put to sleep and woken ───────────────────────────────────────────────────

FAKE_AGENT = textwrap.dedent("""
    import json, os, sys, time
    from pathlib import Path
    args = sys.argv[1:]
    sid = args[args.index("--resume") + 1] if "--resume" in args else ""
    with open(Path(__file__).with_suffix(".log"), "a") as f:
        f.write(json.dumps({"pid": os.getpid(), "pgid": os.getpgid(0), "resume": sid,
                            "fresh": "--resume" not in args}) + "\\n")
    if sid.startswith("bad"):
        sys.exit(1)  # as `claude --resume <unknown id>` does ("No conversation found with session ID")
    time.sleep(600)
""")


class SeatBase(unittest.TestCase):
    """A seat (as `pm.py seat` runs it) hosting a real fake-engine agent; FakeHc for the terminal."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="pm-dormancy-e2e-")
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name).resolve()
        repo_dir = self.base / "repo-a"
        repo_dir.mkdir()
        self.git = GitRepo(worktree_base=self.base / "worktrees")
        self.repo = self.git.project_root(str(repo_dir))
        self.slug = project_slug(self.repo)
        self.agent_py = self.base / "fake_agent.py"
        self.agent_py.write_text(FAKE_AGENT)
        self.agent_log = self.agent_py.with_suffix(".log")
        self.name = Path(self.repo).name
        self.hc = FakeHc(terminals={"t9": {"state": "live", "turn": 1, "labels": {"pm": self.name, "pm.seat": "1"},
                                           "status": {"state": "working"}}})
        self.config = {"agents": {"claude": {"argv": [sys.executable, str(self.agent_py)]}}}
        c = self.ctx()
        c.home.registrations.mkdir(parents=True, exist_ok=True)
        c.home.registration(self.slug).write_text(json.dumps({
            "name": pm_name(self.repo), "project": self.name, "repo": self.repo, "pane": "hc:t9", "runtime": "hc",
            "terminal": "t9", "agent": "claude", "seat": True, "agent_session": {"kind": "claude", "id": "good-1"}}))
        self.dorm = for_registration(c, self.slug, {"repo": self.repo})
        self.dorm.configure(enabled=True, idle_s=1)
        for name, value in (("RESUME_CONFIRM_S", 1.0), ("RESUME_GRACE_S", 0.2), ("WAKE_POLL_S", 0.05)):
            patcher = mock.patch.object(dormancy_mod, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.seat_thread = None
        self.seat_result = []
        self.addCleanup(self.stop_seat)

    def ctx(self, pane="hc:t9"):
        c = make_ctx(self.base, pane=pane, hc=self.hc, git=self.git, clock=SystemClock(), config=self.config,
                     out=StdOutput())
        c.caller = Caller(c)
        return c

    def agents(self):
        try:
            return [json.loads(x) for x in self.agent_log.read_text().splitlines()]
        except OSError:
            return []

    def start_seat(self):
        svc = ManagerSessions(self.ctx())
        argv = ["--", sys.executable, str(self.agent_py), "--model", "opus"]

        def run():
            self.seat_result.append(svc.seat(self.repo, argv, kind="claude", no_shell=True))

        self.seat_thread = threading.Thread(target=run, daemon=True)
        self.seat_thread.start()
        self.assertTrue(_wait_for(lambda: len(self.agents()) == 1))
        return self.agents()[0]

    def stop_seat(self):
        """End the seat the way a quit does: no sleep pending, its agent ends, the seat returns."""
        if self.seat_thread is None or not self.seat_thread.is_alive():
            return
        self.dorm.configure(enabled=False)
        for _ in range(3):
            pid = (seat_mod.read_seat_state(self.repo, ctx=self.ctx()) or {}).get("agent_pid")
            if pid:
                with contextlib.suppress(OSError):
                    os.killpg(pid, signal.SIGKILL)
            self.seat_thread.join(timeout=5)
            if not self.seat_thread.is_alive():
                break
        for rec in self.agents():
            with contextlib.suppress(OSError):
                os.killpg(rec["pgid"], signal.SIGKILL)

    def mark_ready(self):
        """The resumed session's terminal reports it idle (a status newer than its start), as Claude's hooks do."""
        self.hc.terminals["t9"]["status"] = {"state": "idle"}
        self.hc.terminals["t9"]["status_ms"] = int(time.time() * 1000) + 600_000

    def deliver_until(self, cond, state="idle", timeout=15.0):
        self.hc.terminals["t9"]["status"] = {"state": state}
        d = Deliverer(self.ctx(pane="hc:t20"), self.repo, slug=self.slug)
        changes = self.hc.change_waiter()
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            d.look(changes, {})
            if cond():
                return d
            time.sleep(0.3)
        self.fail("condition not reached")

    def sleep_pm(self):
        first = self.agents()[-1]
        self.deliver_until(lambda: self.dorm.state() == "sleeping")
        self.assertTrue(_wait_for(lambda: not osutil.pid_alive(first["pid"])))
        seat = _wait_for(lambda: (seat_mod.read_seat_state(self.repo, ctx=self.ctx()) or {}).get("dormant") and
                         seat_mod.read_seat_state(self.repo, ctx=self.ctx()))
        self.assertIsNone(seat["agent_pid"])                     # the seat waits with no agent; terminal kept
        self.assertTrue(self.seat_thread.is_alive())
        return first


class SeatEndToEnd(SeatBase):
    """A seat (as `pm.py seat` runs it) hosts a real agent process; the deliverer puts it to sleep, events wake it."""

    def test_sleep_then_an_event_resumes_the_same_session_once(self):
        first = self.start_seat()
        self.assertFalse(first["resume"])
        self.sleep_pm()
        # A worker reports while the PM sleeps: one wake, the seat resumes the stored session natively.
        Conversation(self.ctx(pane="hc:t20"), self.repo).record("agent", by="hc:t20", text="task-1 done", wake=True)
        self.mark_ready()
        self.deliver_until(lambda: self.dorm.state() == "awake")
        self.assertTrue(_wait_for(lambda: len(self.agents()) == 2))
        second = self.agents()[1]
        self.assertEqual(second["resume"], "good-1")
        last = self.dorm.read()["last_wake"]
        self.assertEqual((last["mode"], last["agent_pid"]), ("resumed", second["pid"]))
        time.sleep(1.0)
        self.assertEqual(len(self.agents()), 2)                  # one wake, one process: never a second PM

    def test_concurrent_events_and_senders_start_one_pm(self):
        self.start_seat()
        self.sleep_pm()
        ctx = self.ctx(pane="hc:t20")
        barrier = threading.Barrier(6)

        def wake(i):
            barrier.wait()
            Dormancy(ctx, self.dorm.slug).request_wake(f"event {i}", by=f"sender-{i}")

        self.mark_ready()
        ts = [threading.Thread(target=wake, args=(i,)) for i in range(6)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        self.assertTrue(_wait_for(lambda: self.dorm.state() == "awake"))
        time.sleep(1.0)
        self.assertEqual(len(self.agents()), 2)
        self.assertEqual([h["event"] for h in self.dorm.history()].count("wake_requested"), 1)

    def test_a_failed_native_resume_falls_back_to_a_new_session_and_says_so(self):
        self.start_seat()
        self.ctx().store.change_registration(self.slug, lambda r: dict(r, agent_session={"kind": "claude",
                                                                                         "id": "bad-1"}))
        self.sleep_pm()
        self.assertEqual(self.dorm.read()["session"]["id"], "bad-1")
        self.dorm.request_wake("user message", by="deliverer")
        self.assertTrue(_wait_for(lambda: len(self.agents()) == 3, timeout=20))
        resumed, fresh = self.agents()[1:]
        self.assertEqual(resumed["resume"], "bad-1")             # tried natively first
        self.assertTrue(fresh["fresh"])                          # then a new session
        self.assertTrue(_wait_for(lambda: self.dorm.state() == "awake"))
        cur = self.dorm.read()
        self.assertEqual((cur["last_wake"]["mode"], cur["fallbacks"]), ("fallback", 1))
        self.assertIn("exited with code 1", cur["last_wake"]["reason"])
        self.assertIn("resume_failed", [h["event"] for h in self.dorm.history()])
        notices = [e for e in Conversation(self.ctx(), self.repo).events() if e.get("notice")]
        self.assertTrue(any("could not be resumed natively" in e["text"] or "原生续接会话失败" in e["text"]
                            for e in notices))
        reg_after = self.ctx().store.registration(self.slug)
        self.assertIsNone(reg_after.get("agent_session"))
        self.assertIn("bad-1", reg_after.get("retired_sessions") or [])
        self.assertGreaterEqual(int(reg_after.get("rotations") or 0), 1)
        time.sleep(1.0)
        self.assertEqual(len(self.agents()), 3)

    def test_a_sleep_never_touches_a_registered_service_or_a_worker(self):
        service = _sleeper("service web")
        worker = _sleeper("worker task-1")
        self.addCleanup(_reap, service)
        self.addCleanup(_reap, worker)
        files = self.ctx().home.project_for(self.repo)
        (files.root / "services.json").write_text(json.dumps(
            {"services": [{"name": "web", "pid": service.pid, "host": "detached"}]}))
        self.start_seat()
        self.sleep_pm()
        time.sleep(0.5)
        self.assertIsNone(service.poll())
        self.assertIsNone(worker.poll())
        self.mark_ready()
        self.dorm.request_wake("user message", by="deliverer")
        self.assertTrue(_wait_for(lambda: self.dorm.state() == "awake"))
        self.assertIsNone(service.poll())
        self.assertIsNone(worker.poll())

    def test_a_new_seat_after_a_crash_while_asleep_starts_awake(self):
        self.dorm.begin_sleep(agent_pid=1, kind="claude", argv=["claude"], terminal="t9",
                              session={"kind": "claude", "id": "good-1"})
        self.assertEqual(self.dorm.state(), "sleeping")
        self.assertFalse(self.dorm.dormant())                    # no seat: a stale state, never holds messages
        self.start_seat()
        self.assertEqual(self.dorm.state(), "awake")
        self.assertIn("reset", [h["event"] for h in self.dorm.history()])


# ── review regressions (#649 review): one test per finding ────────────────────────────────────────────────────────


class ReviewDeliverer(DelivererBase):
    """Findings 2-5 and 7 at the deliverer and sender level (fake clock and hc, a real agent process)."""

    def test_r2_an_older_seat_without_the_capability_is_never_put_to_sleep(self):
        def prepare():
            st = json.loads(self.files.seat_state.read_text())
            st.pop("dormancy")                                      # what a P3 seat writes
            self.files.seat_state.write_text(json.dumps(st))
        self._blocked("old seat", prepare)

    def test_r2_an_older_seat_is_skipped_by_default_too(self):
        st = json.loads(self.files.seat_state.read_text())
        st.pop("dormancy")                                          # what a P3 seat writes
        self.files.seat_state.write_text(json.dumps(st))
        d = self.deliverer()                                        # no setting: on by default
        for _ in range(3):
            self.look(d, 2)
            self.clock.advance(dormancy_mod.DEFAULT_IDLE_S)
        self.assertIsNone(self.agent.poll())                        # never stopped
        self.assertEqual(self.dorm.state(), "awake")

    def test_r3_a_turn_that_begins_under_the_lease_is_never_stopped(self):
        from pmlib.messaging.mailbox import MailboxStore

        self.dorm.configure(enabled=True, idle_s=MIN)
        d = self.deliverer()
        self.look(d, 2)
        self.clock.advance(2 * MIN)
        tracker = TurnTracker(self.ctx(), self.repo)
        real = MailboxStore.acquire_typist_lease

        def lease(box, *args, **kwargs):
            ok = real(box, *args, **kwargs)
            if ok and "dormancy" in str(kwargs.get("owner", "")):
                tracker.begin_turn(terminal="t7", agent_kind="claude", from_hook=True)
            return ok

        with mock.patch.object(MailboxStore, "acquire_typist_lease", lease):
            self.look(d)
        time.sleep(0.3)
        self.assertIsNone(self.agent.poll())                        # the working PM keeps running
        self.assertEqual(self.dorm.state(), "awake")

    def test_r3_a_terminal_that_turns_busy_under_the_lease_is_never_stopped(self):
        self.dorm.configure(enabled=True, idle_s=MIN)
        d = self.deliverer()
        self.look(d, 2)
        self.clock.advance(2 * MIN)
        # The look sees idle; the fresh read under the lease sees the PM working.
        self.hc.pm_states[:] = ["idle", "working"]
        d.look(self.hc.change_waiter(), {})
        time.sleep(0.3)
        self.assertIsNone(self.agent.poll())
        self.assertEqual(self.dorm.state(), "awake")

    def test_r4_a_stop_interrupted_after_the_sleep_was_stored_leaves_it_awake(self):
        class Interrupted(BaseException):
            pass

        self.dorm.configure(enabled=True, idle_s=MIN)
        d = self.deliverer()
        self.look(d, 2)
        self.clock.advance(2 * MIN)
        with mock.patch.object(osutil, "stop_pid_group", side_effect=Interrupted):
            with self.assertRaises(Interrupted):
                self.look(d)
        self.assertIsNone(self.agent.poll())
        self.assertEqual(self.dorm.state(), "awake")
        self.assertIn("sleep_cancelled", [h["event"] for h in self.dorm.history()])

    def test_r4_a_sleep_stored_by_a_deliverer_that_died_before_the_stop_is_undone(self):
        self.dorm.configure(enabled=True, idle_s=MIN)
        # A deliverer stored the sleep and died before it signalled: the agent still runs in the seat.
        self.dorm.begin_sleep(agent_pid=self.agent.pid, kind="claude", argv=["claude"], terminal="t7",
                              session={"kind": "claude", "id": "sess-1"})
        TurnTracker(self.ctx(), self.repo).send_user_message(msg_id="u-crash", text="are you there?")
        d = self.deliverer()
        self.look(d)                                                # within the stop's grace: still sleeping
        self.assertNotEqual(self.dorm.state(), "awake")
        self.clock.advance(dormancy_mod.STOP_GRACE_S + 1)
        for _ in range(3):
            self.clock.advance(5)
            self.look(d)
        self.assertEqual(self.dorm.state(), "awake")                # never stuck waking
        self.assertIn("sleep_undone", [h["event"] for h in self.dorm.history()])
        self.assertTrue(any("are you there?" in c[-1] for c in self.sends()))
        self.assertIsNone(self.agent.poll())

    def test_r5_a_sender_holds_its_envelope_when_the_wake_lock_is_busy(self):
        from pmlib.store import file_lock

        self._sleep()
        ctx = self.ctx()
        now_ms = int(self.clock.time() * 1000)
        env = Envelope(env_id=new_env_id(now_ms), idempotency_key="held-1", schema_version=1, created_ms=now_ms,
                       kind="event.notify", sender=Principal.supervisor(self.slug),
                       recipient=LogicalAddress.pm(self.slug), project=self.slug, cause={"kind": "notify"},
                       priority=P4_BATCH, body={"text": "[from hc:t20] wake"})
        ep = parse_legacy_endpoint("hc:t7", runtime_hint="hc")
        with mock.patch.object(dormancy_mod, "WAKE_LOCK_TIMEOUT_S", 0.2), file_lock(self.dorm.lock), \
                mock.patch("pmlib.events.deliver.Delivery.ensure_running"):
            out = deliver_under_typist_lock(ctx, ep, env, repo=self.repo, if_idle=False)
        self.assertIsNone(out)
        self.assertEqual(self.sends(), [])                          # never typed into the empty terminal
        item = TurnTracker(ctx, self.repo).pm_mailbox.get_by_key("held-1")
        self.assertEqual((item.state, item.hold_reason), ("accepted", "pm_dormant"))
        self.assertEqual(self.dorm.state(), "sleeping")             # the wake could not be asked for yet...
        self.look(self.deliverer())
        self.assertEqual(self.dorm.state(), "waking")               # ...the deliverer asks for it

    def test_r7_the_checkpoint_summary_reads_the_log_as_it_is_written(self):
        ctx = self.ctx()
        conv = Conversation(ctx, self.repo)
        conv.record("user", text="user checkpoint")
        conv.record("pm", text="pm checkpoint")
        conv.record("pm", text="a notice", notice=True)
        self.assertEqual([e["type"] for e in conv.events()][:2], ["user", "pm"])
        summary = dormancy_mod.checkpoint_summary(ctx, self.dorm.slug, {"session": {"kind": "claude", "id": "s-1"}})
        self.assertIn("- user: user checkpoint", summary)
        self.assertIn("- pm: pm checkpoint", summary)
        self.assertNotIn("a notice", summary)


class ReviewIsolation(CliBase):
    """Finding 1: the setting belongs to one project, even when two projects' folders share a name."""

    def test_r1_two_projects_with_the_same_folder_name_do_not_share_the_setting(self):
        ctx = self.ctx()
        for slug in ("a", "b"):
            repo = self.base / slug / "same"
            repo.mkdir(parents=True)
            rec = {"name": "pm-" + slug, "project": slug, "slug": slug, "repo": str(repo),
                   "folders": [{"path": str(repo)}], "runtime": "hc", "terminal": "t" + slug}
            ctx.home.registration(slug).write_text(json.dumps(rec))
            ctx.home.project(slug).ensure()
        self.run_cmd("off", "--project", "a")
        a = json.loads(self.run_cmd("status", "--project", "a", "--json")[0])
        b = json.loads(self.run_cmd("status", "--project", "b", "--json")[0])
        self.assertFalse(a["enabled"])
        self.assertTrue(b["enabled"])                               # b keeps the default
        self.assertTrue((ctx.home.project("a").root / "dormancy.json").is_file())
        self.assertFalse((ctx.home.project("b").root / "dormancy.json").exists())
        self.assertFalse((ctx.home.project("same").root / "dormancy.json").exists())


class ReviewResume(SeatBase):
    """Finding 6: a resume counts only once the session shows it is up; otherwise a new session from the handover."""

    def _wake_into(self, session_id, status):
        self.start_seat()
        self.ctx().store.change_registration(self.slug, lambda r: dict(r, agent_session={"kind": "claude",
                                                                                         "id": session_id}))
        self.sleep_pm()
        self.hc.terminals["t9"]["status"] = status                  # no fresh ready status from the resumed one
        self.hc.terminals["t9"].pop("status_ms", None)
        self.dorm.request_wake("user message", by="deliverer")
        self.assertTrue(_wait_for(lambda: len(self.agents()) == 3, timeout=20))
        self.assertTrue(_wait_for(lambda: self.dorm.state() == "awake"))
        resumed, fresh = self.agents()[1:]
        self.assertEqual(resumed["resume"], session_id)
        self.assertTrue(fresh["fresh"])
        self.assertFalse(osutil.pid_alive(resumed["pid"]))           # the unready resume was ended, not kept
        last = self.dorm.read()["last_wake"]
        self.assertEqual(last["mode"], "fallback")
        return last

    def test_r6_a_resume_that_never_gets_ready_falls_back(self):
        last = self._wake_into("hang-1", {"state": "blocked"})
        self.assertIn("not ready within", last["reason"])

    def test_r6_a_stale_idle_status_from_before_the_sleep_is_no_ready_sign(self):
        last = self._wake_into("hang-2", {"state": "idle"})
        self.assertIn("not ready within", last["reason"])

    def test_r6_a_resume_that_reports_an_error_falls_back(self):
        last = self._wake_into("hang-3", {"state": "error"})
        self.assertIn("error", last["reason"])


class AgyResumableSessionFallback(unittest.TestCase):
    """Fallback to projects/<slug>/agy-transcript.json when an agy PM has agent_session=None."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="pm-dorm-agy-fb-")
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name).resolve()
        self.repo_dir = self.base / "dudu"
        self.repo_dir.mkdir()
        self.repo = str(self.repo_dir)
        self.slug = "dudu"
        self.ctx = make_ctx(self.base, pane="hc:t1k6")
        self.proj = self.ctx.home.project(self.slug)
        self.proj.ensure()
        self.reg = {
            "name": "pm-dudu",
            "project": "dudu",
            "slug": self.slug,
            "repo": self.repo,
            "pane": "hc:t1k6",
            "runtime": "hc",
            "terminal": "t1k6",
            "agent": "agy",
            "claimed": "2026-11-28 00:30",
            "rotations": 6,
            "agent_session": None,
        }

    def _write_transcript(self, cid: str) -> Path:
        tp = self.ctx.agents.agy_dir / "brain" / cid / ".system_generated" / "logs" / "transcript_full.jsonl"
        tp.parent.mkdir(parents=True, exist_ok=True)
        tp.write_text('{"type":"USER_INPUT","content":"hi"}\n', encoding="utf-8")
        return tp

    def _write_agy_state(self, payload: dict) -> None:
        self.proj.agy_transcript.write_text(json.dumps(payload), encoding="utf-8")

    def test_fallback_reads_valid_v2_agy_transcript(self):
        from pmlib.workers.sessions import pm_session_info_for

        cid = "b731c8fe-b8f5-47a1-8483-d7d89928f536"
        tp = self._write_transcript(cid)
        self._write_agy_state({
            "version": 2,
            "session": {
                "id": cid,
                "pane": "hc:t1k6",
                "claimed": "2026-11-28 00:30",
                "rotations": 6,
            },
            "retired": ["old-conv-1"],
            "cursors": {cid: {"path": str(tp), "offset": 42}},
        })

        self.assertEqual(dormancy_mod.resumable_session(self.ctx, self.reg, "agy"), {"kind": "agy", "id": cid})
        self.assertEqual(dormancy_mod.resumable_session(self.ctx, self.reg, "antigravity"), {"kind": "agy", "id": cid})
        info = pm_session_info_for(self.ctx, self.reg)
        self.assertEqual(info, {"kind": "agy", "id": cid, "path": str(tp), "hints": [self.repo]})
        # Non-agy engines must NEVER fall back to agy-transcript.json.
        self.assertIsNone(dormancy_mod.resumable_session(self.ctx, dict(self.reg, agent="claude"), "claude"))

    def test_fallback_reads_valid_v1_conversation_and_session_id(self):
        reg0 = dict(self.reg, rotations=0)
        self._write_agy_state({"conversation_id": "conv-v1-abc"})
        self.assertEqual(dormancy_mod.resumable_session(self.ctx, reg0, "agy"), {"kind": "agy", "id": "conv-v1-abc"})

        self._write_agy_state({"session_id": "sess-v1-xyz"})
        self.assertEqual(dormancy_mod.resumable_session(self.ctx, reg0, "agy"), {"kind": "agy", "id": "sess-v1-xyz"})

        # Bare v1 without pane/claimed/rotations is rejected once the PM has rotated.
        self.assertIsNone(dormancy_mod.resumable_session(self.ctx, self.reg, "agy"))

    def test_fallback_rejects_invalid_stale_retired_or_wrong_project_transcript(self):
        import sqlite3

        cid = "b731c8fe-b8f5-47a1-8483-d7d89928f536"
        base_v2 = {
            "version": 2,
            "session": {"id": cid, "pane": "hc:t1k6", "claimed": "2026-11-28 00:30", "rotations": 6},
            "retired": [],
            "cursors": {},
        }

        # Invalid id formats
        for bad_id in ("", "   ", "../escape", "-flag", "bad id"):
            st = json.loads(json.dumps(base_v2))
            st["session"]["id"] = bad_id
            self._write_agy_state(st)
            self.assertIsNone(dormancy_mod.resumable_session(self.ctx, self.reg, "agy"), bad_id)

        # Pane mismatch
        st = json.loads(json.dumps(base_v2))
        st["session"]["pane"] = "hc:old-pane"
        self._write_agy_state(st)
        self.assertIsNone(dormancy_mod.resumable_session(self.ctx, self.reg, "agy"))

        # Claimed mismatch
        st = json.loads(json.dumps(base_v2))
        st["session"]["claimed"] = "2026-11-20 00:00"
        self._write_agy_state(st)
        self.assertIsNone(dormancy_mod.resumable_session(self.ctx, self.reg, "agy"))

        # Rotations mismatch
        st = json.loads(json.dumps(base_v2))
        st["session"]["rotations"] = 5
        self._write_agy_state(st)
        self.assertIsNone(dormancy_mod.resumable_session(self.ctx, self.reg, "agy"))

        # Retired in agy-transcript.json or registration or previous.agent_session
        st = json.loads(json.dumps(base_v2))
        st["retired"] = [cid]
        self._write_agy_state(st)
        self.assertIsNone(dormancy_mod.resumable_session(self.ctx, self.reg, "agy"))

        self._write_agy_state(base_v2)
        self.assertIsNone(dormancy_mod.resumable_session(self.ctx, dict(self.reg, retired_sessions=[cid]), "agy"))
        self.assertIsNone(dormancy_mod.resumable_session(
            self.ctx, dict(self.reg, previous={"agent_session": {"kind": "agy", "id": cid}}), "agy",
        ))
        self.assertIsNone(dormancy_mod.resumable_session(self.ctx, dict(self.reg, archived="2026-12-05"), "agy"))

        # When agy brain directory exists, missing conversation dir is rejected.
        (self.ctx.agents.agy_dir / "brain").mkdir(parents=True, exist_ok=True)
        self.assertIsNone(dormancy_mod.resumable_session(self.ctx, self.reg, "agy"))

        # Create brain dir, then verify conversation_summaries.db repo mismatch is rejected.
        self._write_transcript(cid)
        self.assertEqual(dormancy_mod.resumable_session(self.ctx, self.reg, "agy"), {"kind": "agy", "id": cid})

        other_repo = self.base / "other-project"
        other_repo.mkdir()
        db_path = self.ctx.agents.agy_dir / "conversation_summaries.db"
        con = sqlite3.connect(db_path)
        try:
            con.execute(
                "CREATE TABLE conversation_summaries (conversation_id TEXT, workspace_uris TEXT)"
            )
            con.execute(
                "INSERT INTO conversation_summaries VALUES (?, ?)",
                (cid, json.dumps([f"file://{other_repo}"])),
            )
            con.commit()
        finally:
            con.close()
        self.assertIsNone(dormancy_mod.resumable_session(self.ctx, self.reg, "agy"))


class DormancyFallbackRetiresSessionAndInvalidatesAgyTranscript(unittest.TestCase):
    """_dormancy_fallback must retire the old session, advance claimed/rotations, invalidate agy-transcript.json,
    and prevent AgyTranscriptWatcher from stickily rebinding the retired session."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="pm-dorm-fb-retire-")
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name).resolve()
        self.repo_dir = self.base / "demo-proj"
        self.repo_dir.mkdir()
        self.repo = str(self.repo_dir)
        self.slug = project_slug(self.repo)
        self.agy_dir = self.base / "agy"
        self.base_utc = datetime.datetime(2026, 12, 8, 4, 0, 0, tzinfo=datetime.timezone.utc)
        local_start = self.base_utc.astimezone().replace(tzinfo=None)
        self.clock = FakeClock(local_start + datetime.timedelta(seconds=30))
        self.ctx = make_ctx(self.base, clock=self.clock, pane="hc:t182", agy_dir=self.agy_dir)
        self.ctx.home.registrations.mkdir(parents=True, exist_ok=True)
        self.proj = self.ctx.home.project(self.slug)
        self.proj.ensure()
        self.dorm = Dormancy(self.ctx, self.slug, seat_root=self.proj.root)

    def _utc_iso(self, offset_sec: int) -> str:
        return (self.base_utc + datetime.timedelta(seconds=offset_sec)).strftime("%Y-%m-%dT%H:%M:%SZ")

    def _local_claimed(self, offset_sec: int) -> str:
        return (self.base_utc + datetime.timedelta(seconds=offset_sec)).astimezone().strftime("%Y-%m-%d %H:%M")

    def _transcript_path(self, conv_id: str) -> Path:
        return self.agy_dir / "brain" / conv_id / ".system_generated" / "logs" / "transcript_full.jsonl"

    def _append_rows(self, path: Path, rows: list[dict]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def _write_summary_db(self, entries: list[tuple[str, str]]) -> None:
        import sqlite3

        self.agy_dir.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(self.agy_dir / "conversation_summaries.db")
        try:
            con.execute(
                "CREATE TABLE IF NOT EXISTS conversation_summaries ("
                "conversation_id TEXT PRIMARY KEY, "
                "workspace_uris TEXT NOT NULL, "
                "last_modified_time TEXT NOT NULL, "
                "app_data_dir TEXT NOT NULL DEFAULT 'antigravity-cli', "
                "nesting_depth INTEGER NOT NULL DEFAULT 0, "
                "parent_conversation_id TEXT NOT NULL DEFAULT '')"
            )
            for cid, mtime in entries:
                con.execute(
                    "INSERT OR REPLACE INTO conversation_summaries "
                    "(conversation_id, workspace_uris, last_modified_time, app_data_dir, nesting_depth, parent_conversation_id) "
                    "VALUES (?, ?, ?, 'antigravity-cli', 0, '')",
                    (cid, json.dumps([f"file://{self.repo}"]), mtime),
                )
            con.commit()
        finally:
            con.close()

    def _user_row(self, step: int, text: str, offset_sec: int) -> dict:
        ts = self._utc_iso(offset_sec)
        return {
            "step_index": step,
            "source": "USER_EXPLICIT",
            "type": "USER_INPUT",
            "status": "DONE",
            "created_at": ts,
            "content": f"<USER_REQUEST>\n{text}\n</USER_REQUEST>\n<ADDITIONAL_METADATA>\n{ts}\n</ADDITIONAL_METADATA>",
        }

    def _pm_row(self, step: int, text: str, offset_sec: int) -> dict:
        return {
            "step_index": step,
            "source": "MODEL",
            "type": "PLANNER_RESPONSE",
            "status": "DONE",
            "created_at": self._utc_iso(offset_sec),
            "content": text,
        }

    def test_dormancy_fallback_retires_old_session_invalidates_agy_transcript_and_switches_watcher(self):
        from pmlib.agents.turn_adapters import AgyTurnAdapter
        from pmlib.events.agy_watch import AgyTranscriptWatcher

        old_id = "conv-old-01"
        new_id = "conv-new-02"
        old_claimed = self._local_claimed(0)
        reg = {
            "name": f"pm-{self.slug}",
            "project": "demo-proj",
            "slug": self.slug,
            "repo": self.repo,
            "pane": "hc:t182",
            "runtime": "hc",
            "terminal": "t182",
            "agent": "agy",
            "seat": True,
            "claimed": old_claimed,
            "rotations": 2,
            "agent_session": None,
        }
        self.ctx.home.registration(self.slug).write_text(json.dumps(reg), encoding="utf-8")

        tp_old = self._transcript_path(old_id)
        self._append_rows(tp_old, [
            self._user_row(0, "[from pm.py start] You are the PM of the demo-proj project.", 5),
            self._user_row(1, "休眠前问题", 10),
            self._pm_row(2, "休眠前回复", 15),
        ])
        self._write_summary_db([(old_id, "2026-12-08 04:00:15+00:00")])

        watcher = AgyTranscriptWatcher(self.ctx)
        self.assertGreaterEqual(watcher.sync(self.repo), 2)
        self.assertEqual(self.ctx.store.registration(self.slug)["agent_session"]["id"], old_id)
        self.assertEqual(watcher.watched_files(self.repo), [tp_old])

        # Advance 5 minutes, enter dormancy with old_id, then fail native resume (>20s) -> _dormancy_fallback.
        self.clock.advance(300)
        self.dorm.begin_sleep(
            agent_pid=4242, kind="agy", argv=["agy"], terminal="t182",
            session={"kind": "agy", "id": old_id},
        )
        _, wake_id = self.dorm.request_wake("user message", by="deliverer")
        self.clock.advance(21)

        sessions = ManagerSessions(self.ctx)
        fb_spec = sessions._dormancy_fallback(
            self.repo,
            self.slug,
            self.dorm,
            {"kind": "agy", "wake_id": wake_id, "resume_of": old_id, "_checkpoint": self.dorm.read()},
            "not ready within 20s",
        )
        self.assertTrue(fb_spec["is_fallback"])

        # 1. Registration retired old_id, cleared agent_session, updated claimed, incremented rotations.
        reg_after = self.ctx.store.registration(self.slug)
        self.assertIsNone(reg_after.get("agent_session"))
        self.assertIn(old_id, reg_after.get("retired_sessions") or [])
        self.assertEqual(reg_after.get("rotations"), 3)
        self.assertEqual(reg_after.get("claimed"), self.clock.now())
        self.assertNotEqual(reg_after.get("claimed"), old_claimed)

        # 2. agy-transcript.json invalidated active session while preserving retired & historical cursors.
        agy_state = json.loads(self.proj.agy_transcript.read_text(encoding="utf-8"))
        self.assertEqual(agy_state["version"], 2)
        self.assertEqual(agy_state["session"], {})
        self.assertIn(old_id, agy_state["retired"])
        self.assertIn(old_id, agy_state["cursors"])

        # 3. No reader falls back to the retired session during the startup gap before conv-new-02 exists.
        self.assertIsNone(dormancy_mod.resumable_session(self.ctx, reg_after, "agy"))
        self.assertIsNone(AgyTurnAdapter().transcript_path(reg_after, self.proj))
        self.assertEqual(watcher.watched_files(self.repo), [])

        # Even if old_id's DB timestamp was refreshed during the failed resume attempt, watcher never rebinds it.
        self._write_summary_db([(old_id, "2026-12-08 04:05:45+00:00")])
        self.assertEqual(watcher.sync(self.repo), 0)
        self.assertIsNone(self.ctx.store.registration(self.slug).get("agent_session"))

        # 4. New fallback session starts -> watcher discovers it from offset 0 and syncs replies cleanly.
        tp_new = self._transcript_path(new_id)
        self._append_rows(tp_new, [
            self._user_row(0, "[from pm.py seat] This is a new session. Run `pm.py handover` for demo-proj.", 352),
            self._user_row(1, "唤醒后新问题", 355),
            self._pm_row(2, "唤醒后新回复", 358),
        ])
        self._write_summary_db([
            (old_id, "2026-12-08 04:05:45+00:00"),
            (new_id, "2026-12-08 04:05:58+00:00"),
        ])

        self.assertGreaterEqual(watcher.sync(self.repo), 2)
        self.assertEqual(self.ctx.store.registration(self.slug)["agent_session"]["id"], new_id)
        non_notice = [
            (e["type"], e.get("text"))
            for e in Conversation(self.ctx, self.repo).events()
            if e.get("type") in ("user", "pm") and not e.get("notice")
        ]
        self.assertEqual(non_notice, [
            ("user", "休眠前问题"),
            ("pm", "休眠前回复"),
            ("user", "唤醒后新问题"),
            ("pm", "唤醒后新回复"),
        ])

    def test_dormancy_fallback_retires_session_on_same_minute_reload_and_empty_agent_session(self):
        # Smooth-reload failure in the SAME minute (no wake_id) and with agent_session=None on registration
        # (only agy-transcript.json held the old id): must still retire old_id, bump rotations, and invalidate state.
        old_id = "conv-reload-same-min"
        same_claimed = self.clock.now()
        reg = {
            "name": f"pm-{self.slug}",
            "project": "demo-proj",
            "slug": self.slug,
            "repo": self.repo,
            "pane": "hc:t182",
            "runtime": "hc",
            "terminal": "t182",
            "agent": "agy",
            "seat": True,
            "claimed": same_claimed,
            "rotations": 4,
            "agent_session": None,
        }
        self.ctx.home.registration(self.slug).write_text(json.dumps(reg), encoding="utf-8")
        self.proj.agy_transcript.write_text(json.dumps({
            "version": 2,
            "session": {"id": old_id, "pane": "hc:t182", "claimed": same_claimed, "rotations": 4},
            "retired": [],
            "cursors": {old_id: {"path": str(self._transcript_path(old_id)), "offset": 10}},
        }), encoding="utf-8")

        ManagerSessions(self.ctx)._dormancy_fallback(
            self.repo,
            self.slug,
            self.dorm,
            {"kind": "agy", "reloaded_resume": True, "resume_of": "", "_checkpoint": {"kind": "agy"}},
            "not ready within 20s",
        )
        reg_after = self.ctx.store.registration(self.slug)
        self.assertIsNone(reg_after.get("agent_session"))
        self.assertIn(old_id, reg_after.get("retired_sessions") or [])
        self.assertEqual(reg_after.get("rotations"), 5)
        agy_state = json.loads(self.proj.agy_transcript.read_text(encoding="utf-8"))
        self.assertEqual(agy_state["session"], {})
        self.assertIn(old_id, agy_state["retired"])


if __name__ == "__main__":
    unittest.main()
