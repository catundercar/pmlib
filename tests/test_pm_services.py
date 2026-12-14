"""Resident services outside the PM's process tree, and a rotation that tells them from work.

Fakes drive the rotation and end-session decisions. Real processes, an isolated ledger home and a real PTY check
the process classification and that a hosted service outlives a hangup of the terminal it was started from."""
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pmlib import procs as procs_mod
from pmlib.agents.pm_shell import shell_reason
from pmlib.errors import NotFound, Refused
from pmlib.manager.service import ManagerSessions
from pmlib.project.rotation import Rotation, read, split_jobs, write
from pmlib.commands.services import split_start_argv
from pmlib.procs import Processes
from pmlib.project import services as services_mod
from pmlib.project.services import Services, group_members, hc_terminal_name, process_started
from tests.fakes import make_ctx

LAUNCHER = Path(__file__).resolve().parents[1] / "src" / "pm.py"
LISTENER = Path(__file__).resolve().parent / "http_listener.py"
POSIX = os.name == "posix"


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _wait(cond, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if cond():
            return True
        time.sleep(0.05)
    return cond()


def _alive(pid):
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    out = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    return bool(out) and not out.startswith("Z")


def _kill_group(pid):
    """End `pid` and everything left in its process group (a child may ignore SIGTERM)."""
    def gone():
        members = subprocess.run(["ps", "-A", "-o", "pgid=,stat="], capture_output=True, text=True).stdout.split("\n")
        return not _alive(pid) and not any(m.split()[:1] == [str(pid)] and not m.split()[1].startswith("Z")
                                           for m in members if len(m.split()) >= 2)
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(pid, sig)
        except OSError:
            try:
                os.kill(pid, sig)
            except OSError:
                pass
        if _wait(gone, 2):
            return


def _serves(port):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=2) as res:
            return res.status == 200
    except OSError:
        return False


def _why_not(port):
    """What one more request says, for the message of a failed wait."""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=2) as res:
            return f"port {port} answers {res.status} now"
    except OSError as exc:
        return f"port {port}: {exc!r}"


SERVICE = {"pid": 4242, "command": "npm run dev", "kind": "service", "age_s": 900, "ports": [5173]}
WORK = {"pid": 4343, "command": "python3 tests/run_checks.py", "kind": "work", "age_s": 30}


class SplitJobs(unittest.TestCase):
    def test_strings_stay_work_and_dicts_follow_their_kind(self):
        work, services = split_jobs(["pytest", WORK, SERVICE])
        self.assertEqual([j["command"] for j in work], ["pytest", WORK["command"]])
        self.assertEqual(services, [{k: SERVICE[k] for k in ("pid", "command", "age_s", "ports")}])
        self.assertEqual(split_jobs(None), ([], []))


class RetireTellsServicesFromWork(unittest.TestCase):
    """The fixed-seat rotation worker (`Rotation.retire`)."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.repo = Path(tmp.name) / "project-a"
        self.repo.mkdir()
        self.slug = self.repo.name
        self.ctx = make_ctx(tmp.name)
        self.term = "seat-a"
        self.pid = os.getpid()  # Liveness only: the stop primitive is intercepted.
        stop = mock.patch("pmlib.osutil.stop_pid_group")
        self.stop = stop.start()
        self.addCleanup(stop.stop)
        self.ctx.hc.terminals[self.term] = {
            "state": "live", "status": {"state": "idle", "app": "codex"}, "turn": 3,
            "foreground": {"pid": self.pid, "argv": ["codex"]}, "labels": {"pm": self.slug, "pm.seat": "1"},
        }
        self.reg = {"slug": self.slug, "repo": str(self.repo), "agent": "codex", "runtime": "hc",
                    "seat": True, "terminal": self.term, "pane": "hc:" + self.term, "epoch": 3,
                    "agent_session": {"kind": "codex", "id": "session-a"}}
        self.ctx.store.change_registration(self.slug, lambda _: self.reg)
        self.rotation = Rotation(self.ctx, self.slug, self.repo)
        self.rotation.files.ensure()
        write(self.rotation.files.seat_state, {"terminal": self.term, "agent_pid": self.pid, "kind": "codex",
                                               "session_seq": 1, "pid": 100})
        self.manager = ManagerSessions(self.ctx)
        self.manager.rotate(self.repo, kind="claude")
        self.txn = read(self.rotation.pending)
        write(self.rotation.pending, dict(self.txn, worker_pid=self.pid))

    def outcome(self):
        return read(self.rotation.files.root / "rotation-results" / (self.txn["rotation_id"] + ".json"))

    def retire(self, looks, *, timeout=3600, force=False):
        seq = iter(looks)
        last = [[]]

        def jobs(_info):
            last[0] = next(seq, last[0])
            return last[0]
        start = self.ctx.clock.time()
        self.rotation.retire(self.txn["rotation_id"], jobs, timeout, force, 5)
        return self.ctx.clock.time() - start

    def test_only_services_left_cancels_at_once_and_ends_nothing(self):
        with self.assertRaises(Refused) as caught:
            self.retire([[SERVICE]])
        self.assertIn("npm run dev", str(caught.exception))
        self.assertIn("5173", str(caught.exception))
        self.stop.assert_not_called()
        outcome = self.outcome()
        self.assertEqual(outcome["services"][0]["pid"], 4242)
        self.assertIn("service start", outcome["reason"])
        # The monitor cancels the swap, keeps the PM, and says why in the conversation.
        self.assertEqual(self.rotation.reconcile(), "changed")
        self.assertEqual(self.outcome()["state"], "cancelled")
        self.assertEqual(self.ctx.store.registration(self.slug)["epoch"], 3)
        notice = self.ctx.store.all_events(self.slug)[-1]["text"]
        self.assertIn("npm run dev", notice)

    def test_services_do_not_wait_out_the_deadline(self):
        start = self.ctx.clock.time()
        with self.assertRaises(Refused):
            self.retire([[SERVICE]], timeout=3600)
        # Two quiet looks, one poll apart: nowhere near the hour.
        self.assertLessEqual(self.ctx.clock.time() - start, 10)

    def test_work_beside_a_service_is_waited_for_first(self):
        start = self.ctx.clock.time()
        with self.assertRaises(Refused):
            self.retire([[WORK, SERVICE], [WORK, SERVICE], [WORK, SERVICE], [SERVICE]])
        self.stop.assert_not_called()
        self.assertGreaterEqual(self.ctx.clock.time() - start, 4 * 5)  # three busy looks, then two quiet ones
        self.assertEqual(self.outcome()["services"][0]["command"], "npm run dev")

    def test_work_alone_still_holds_the_rotation_until_it_ends(self):
        elapsed = self.retire([[WORK], [WORK], [WORK], [], []])
        self.stop.assert_called_once_with(self.pid)
        self.assertGreaterEqual(elapsed, 4 * 5)
        self.assertNotIn("reason", self.outcome())

    def test_unfinished_work_still_ends_in_the_deadline(self):
        with self.assertRaisesRegex(Refused, "end-session deadline expired"):
            self.retire([["until pm.py land x; do sleep 60; done"]], timeout=30)
        self.stop.assert_not_called()

    def test_a_turn_in_progress_is_not_a_quiet_look(self):
        self.ctx.hc.terminals[self.term]["status"]["state"] = "working"
        with self.assertRaisesRegex(Refused, "deadline"):
            self.retire([[SERVICE]], timeout=30)
        self.stop.assert_not_called()

    def test_force_ends_the_session_without_reading_jobs(self):
        def boom(_info):
            raise AssertionError("force reads no jobs")
        self.rotation.retire(self.txn["rotation_id"], boom, 60, True, 5)
        self.stop.assert_called_once_with(self.pid)


class EndSessionPaths(unittest.TestCase):
    """`end-session` for a legacy non-seat terminal and the project's registered services."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.repo = self.tmp / "project-a"
        self.repo.mkdir()
        self.ctx = make_ctx(tmp.name)
        self.manager = ManagerSessions(self.ctx)

    def test_legacy_terminal_with_services_is_left_running_and_reported(self):
        self.ctx.hc.terminals["t-old"] = {"state": "live", "status": {"state": "idle"}, "labels": {}}
        start = self.ctx.clock.time()
        with mock.patch.object(self.manager, "_background_jobs", return_value=[SERVICE]), \
                mock.patch("pmlib.manager.service.still_running") as told, \
                mock.patch.object(self.ctx.hc, "kill") as kill:
            self.manager.end_session("t-old", kill_terminal=True, timeout=600)
        kill.assert_not_called()
        told.assert_called_once()
        self.assertEqual(told.call_args.args[:2], ("t-old", ["npm run dev"]))
        self.assertTrue(told.call_args.kwargs["services"])
        self.assertLessEqual(self.ctx.clock.time() - start, 20)

    def test_legacy_terminal_with_work_only_is_killed_once_quiet(self):
        self.ctx.hc.terminals["t-old"] = {"state": "live", "status": {"state": "idle"}, "labels": {}}
        looks = iter([[WORK], [], []])
        with mock.patch.object(self.manager, "_background_jobs", side_effect=lambda *a: next(looks, [])), \
                mock.patch("pmlib.manager.service.still_running") as told:
            self.manager.end_session("t-old", kill_terminal=True, timeout=600)
        told.assert_not_called()
        self.assertEqual(self.ctx.hc.terminals["t-old"]["state"], "exited")

    def test_still_running_names_services_instead_of_the_hour(self):
        from pmlib.manager import rotate as rotate_mod
        rec = {"terminal": "t-new", "repo": str(self.repo), "previous": {"terminal": "t-old"}}
        sent = []
        with mock.patch.object(rotate_mod.ProjectRegistry, "pm_records", return_value=[rec]), \
                mock.patch.object(rotate_mod, "deliver_under_typist_lock",
                                  side_effect=lambda c, ep, env, **kw: sent.append(env.body["text"])):
            rotate_mod.still_running("t-old", ["npm run dev"], ctx=self.ctx, services=True)
            rotate_mod.still_running("t-old", ["pytest"], ctx=self.ctx)
        self.assertIn("service start", sent[0])
        self.assertNotIn("min after", sent[0])
        self.assertIn("min after", sent[1])

    def test_registered_service_pids_are_excluded_from_the_jobs(self):
        seen = {}

        def jobs(info, *, exclude_pids=()):
            seen["exclude"] = set(exclude_pids)
            return []
        with mock.patch.object(Services, "live_pids", return_value={777}), \
                mock.patch.object(self.ctx.procs, "background_jobs", side_effect=jobs):
            self.assertEqual(self.manager._background_jobs({"pid": 1}, str(self.repo)), [])
        self.assertEqual(seen["exclude"], {777})


class ServicesRegistry(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.repo = Path(tmp.name) / "repo-a"
        self.repo.mkdir()
        self.ctx = make_ctx(tmp.name)
        self.core = {"running": True, "core": {"id": "core-a"}}
        status = mock.patch.object(self.ctx.hc, "server_status", side_effect=lambda: self.core)
        status.start()
        self.addCleanup(status.stop)
        self.services = Services(self.ctx, self.repo)

    def test_names_and_commands_are_checked(self):
        for bad in ("", "Web", "-x", "a" * 25, "a/b"):
            with self.subTest(name=bad), self.assertRaises(Refused):
                self.services.start(bad, ["true"])
        with self.assertRaisesRegex(Refused, "empty"):
            self.services.start("web", [])
        with self.assertRaisesRegex(Refused, "does not exist"):
            self.services.start("web", ["true"], cwd=self.repo / "missing")
        with self.assertRaises(NotFound):
            self.services.stop("web")

    def test_outside_hc_it_starts_detached_with_a_clean_environment_and_a_log(self):
        self.ctx.procs.env.update({"CLAUDECODE": "1", "KEEP": "yes"})
        with mock.patch.object(services_mod, "process_started", return_value="T0"):  # a fake PID: never signal it
            rec = self.services.start("web", ["npm", "run", "dev"])
        spawned, = self.ctx.procs.detached
        self.assertEqual(spawned["argv"], ["npm", "run", "dev"])
        self.assertEqual(spawned["cwd"], str(self.repo.resolve()))
        self.assertNotIn("CLAUDECODE", spawned["env"])
        self.assertEqual(spawned["env"]["KEEP"], "yes")
        self.assertTrue(spawned["log"].endswith("services/web.log"))
        self.assertEqual((rec["host"], rec["pid"]), ("detached", spawned["pid"]))
        saved = json.loads(self.services.path.read_text())["services"]
        self.assertEqual([s["name"] for s in saved], ["web"])

    def test_spawn_failure_records_nothing(self):
        self.ctx.procs.spawn_ok = False
        with self.assertRaisesRegex(Refused, "could not start"):
            self.services.start("web", ["npm", "run", "dev"])
        self.assertFalse(self.services.path.exists())

    def test_in_hc_it_gets_a_terminal_of_its_own_without_a_parent(self):
        self.ctx.env["HC_SCOPE"] = "scope-a"
        run = self.ctx.hc.run
        calls = []

        def run_with_pid(argv, **kw):
            calls.append(kw)
            row = run(argv, **kw)
            self.ctx.hc.terminals[row["address"]]["pid"] = 5150
            return row
        with mock.patch.object(self.ctx.hc, "run", side_effect=run_with_pid):
            rec = self.services.start("web", ["npm", "run", "dev"])
        self.assertTrue(calls[0]["no_parent"])
        self.assertIn("--no-notify", calls[0]["placement"])
        self.assertIn("pm.service=web", calls[0]["labels"])
        self.assertIn("pm.project=repo-a", calls[0]["labels"])
        self.assertEqual(calls[0]["name"], hc_terminal_name("repo-a", "web"))
        self.assertEqual(rec["core"], "core-a")
        self.assertEqual((rec["host"], rec["pid"]), ("hc", 5150))
        self.assertTrue(self.services.alive(rec))
        self.assertEqual(self.services.live_pids(), {5150})
        with self.assertRaisesRegex(Refused, "already running"):
            self.services.start("web", ["npm", "run", "dev"])
        out = self.services.stop("web")
        self.assertTrue(out["stopped"])
        self.assertNotIn(rec["terminal"], self.ctx.hc.terminals)
        self.assertEqual(self.services.list(), [])

    def test_in_hc_an_unverified_terminal_is_not_recorded(self):
        self.ctx.env["HC_SCOPE"] = "scope-a"  # The fake core reports no program PID.
        with self.assertRaisesRegex(Refused, "could not be verified"):
            self.services.start("web", ["npm", "run", "dev"])
        self.assertFalse(self.services.path.exists())
        self.assertTrue(all(t["state"] == "exited" for t in self.ctx.hc.terminals.values()))

    def test_a_reused_pid_is_not_the_service(self):
        rec = {"name": "web", "argv": ["x"], "host": "detached", "pid": os.getpid(), "since": "Thu Jan  1 00:00:00 1970"}
        self.assertFalse(self.services.alive(rec))
        self.assertTrue(self.services.alive(dict(rec, since=process_started(os.getpid()))))


class PmShellBoundary(unittest.TestCase):
    def test_pm_lists_and_stops_services_but_a_worker_starts_them(self):
        pm = str(LAUNCHER)
        self.assertIsNone(shell_reason(f"python3 {pm} service ls"))
        self.assertIsNone(shell_reason(f"python3 {pm} service stop web"))
        self.assertEqual(shell_reason(f"python3 {pm} service start web -- npm run dev"), "execution")
        self.assertEqual(shell_reason("npm run dev &"), "background")


@unittest.skipUnless(POSIX and shutil.which("lsof"), "needs POSIX process groups and lsof")
class RealProcessClassification(unittest.TestCase):
    """An agent-like parent with background children in process groups of their own, as agy and codex start them."""

    def setUp(self):
        self.port = _free_port()
        script = (
            "import os, subprocess, sys, time\n"
            f"srv = subprocess.Popen([sys.executable, {str(LISTENER)!r}, '{self.port}'],"
            " stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)\n"
            "job = subprocess.Popen(['sleep', '300'], start_new_session=True)\n"
            "watch = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(300)', '--watch'],"
            " start_new_session=True)\n"
            "print(srv.pid, job.pid, watch.pid, flush=True)\n"
            "time.sleep(300)\n"
        )
        self.agent = subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE, text=True,
                                      start_new_session=True)
        self.addCleanup(self._cleanup)
        self.srv, self.job, self.watch = map(int, self.agent.stdout.readline().split())
        self.assertTrue(_wait(lambda: _serves(self.port)), _why_not(self.port))
        self.info = {"pid": self.agent.pid, "status": {"app": "codex", "state": "idle"}}

    def _cleanup(self):
        for pid in (getattr(self, "srv", 0), getattr(self, "job", 0), getattr(self, "watch", 0), self.agent.pid):
            if pid:
                _kill_group(pid)
        self.agent.wait(timeout=5)
        self.agent.stdout.close()

    def test_young_jobs_are_all_work(self):
        jobs = {j["pid"]: j for j in procs_mod.background_jobs(self.info)}
        self.assertEqual(set(jobs), {self.srv, self.job, self.watch})
        self.assertTrue(all(j["kind"] == "work" for j in jobs.values()))
        # Callers that only ask "still busy?" see every job, as before.
        self.assertEqual(len(procs_mod.background_work(self.info)), 3)

    def test_an_old_listener_and_an_old_watcher_are_services_and_a_plain_job_is_work(self):
        jobs = {j["pid"]: j for j in procs_mod.background_jobs(self.info, min_service_age=0)}
        self.assertEqual(jobs[self.srv]["kind"], "service")
        self.assertEqual(jobs[self.srv]["ports"], [self.port])
        self.assertEqual(jobs[self.watch]["kind"], "service")
        self.assertEqual(jobs[self.job]["kind"], "work")

    def test_registered_services_are_left_out(self):
        jobs = procs_mod.background_jobs(self.info, exclude_pids={self.srv}, min_service_age=0)
        self.assertNotIn(self.srv, [j["pid"] for j in jobs])

    def test_without_listener_data_nothing_is_a_service(self):
        with mock.patch.object(procs_mod, "_listening_ports", return_value=None):
            jobs = {j["pid"]: j for j in procs_mod.background_jobs(self.info, min_service_age=0)}
        self.assertEqual(jobs[self.srv]["kind"], "work")


@unittest.skipUnless(POSIX and hasattr(os, "openpty"), "needs a POSIX PTY")
class HostedServiceOutlivesTerminalHangup(unittest.TestCase):
    """A session leader on a real PTY starts one server inline (`&`) and one with `pm.py service start`.
    Closing the PTY's master side hangs the terminal up: the inline server goes with it, the hosted one stays."""

    def test_hangup(self):
        import pty
        tmp = Path(tempfile.mkdtemp(prefix="svc-pty-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        home, repo = tmp / "home", tmp / "repo-a"
        home.mkdir()
        repo.mkdir()
        inline_port, hosted_port = _free_port(), _free_port()
        env = {k: v for k, v in os.environ.items() if not k.startswith(("HC_", "HERDR", "CLAUDE", "PM_"))}
        env["PM_HOME"] = str(home)
        script = (
            f"{sys.executable} {LISTENER} {inline_port} >/dev/null 2>&1 &\n"
            f"echo $! > {tmp}/inline.pid\n"
            f"{sys.executable} {LAUNCHER} service start web --json -- "
            f"{sys.executable} {LISTENER} {hosted_port} > {tmp}/start.json 2> {tmp}/start.err\n"
            f"touch {tmp}/ready\n"
            "exec sleep 300\n"
        )
        pid, master = pty.fork()
        if pid == 0:  # Session leader with the PTY as its controlling terminal.
            try:
                os.chdir(repo)
                os.execve("/bin/sh", ["/bin/sh", "-c", script], env)
            finally:
                os._exit(127)
        hosted = inline = 0
        stop, reader = threading.Event(), threading.Thread()
        try:
            def drain():  # Poll, so that no read is pending when the master side is closed (macOS blocks then).
                import select
                while not stop.is_set():
                    try:
                        if select.select([master], [], [], 0.1)[0] and not os.read(master, 4096):
                            return
                    except OSError:
                        return
            reader = threading.Thread(target=drain, daemon=True)
            reader.start()
            self.assertTrue(_wait(lambda: (tmp / "ready").exists(), 20), "the PTY session did not start both")
            inline = int((tmp / "inline.pid").read_text())
            started = (tmp / "start.json").read_text()
            self.assertTrue(started, (tmp / "start.err").read_text())
            hosted = json.loads(started)["pid"]
            self.assertTrue(_wait(lambda: _serves(inline_port) and _serves(hosted_port)),
                            f"{_why_not(inline_port)}; {_why_not(hosted_port)}")
            sess_rows = subprocess.run(["ps", "-o", "pid=,ppid=,pgid=,tty=", "-p", f"{inline},{hosted}"],
                                       capture_output=True, text=True).stdout.split("\n")
            rows = {int(r.split()[0]): r.split() for r in sess_rows if r.strip()}
            no_tty = {"?", "??"}  # GNU ps and BSD ps spell an absent controlling terminal differently.
            self.assertNotIn(rows[inline][3], no_tty)
            self.assertIn(rows[hosted][3], no_tty)
            self.assertEqual(int(rows[hosted][2]), hosted)  # and a process group of its own
            stop.set()
            reader.join(2)
            os.close(master)
            master = -1
            self.assertTrue(_wait(lambda: not _alive(inline), 10), "the inline server survived the hangup")
            inline = 0
            self.assertTrue(_wait(lambda: os.waitpid(pid, os.WNOHANG)[0] == pid), "the PTY session survived the hangup")
            pid = None
            self.assertTrue(_alive(hosted))
            self.assertTrue(_serves(hosted_port))
            out = subprocess.run([sys.executable, str(LAUNCHER), "service", "stop", "web", "--json"], cwd=repo,
                                 env=env, capture_output=True, text=True, timeout=30)
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertTrue(json.loads(out.stdout)["stopped"])
            self.assertTrue(_wait(lambda: not _alive(hosted), 10))
            hosted = 0
        finally:
            if master >= 0:
                stop.set()
                if reader.is_alive():
                    reader.join(2)
                os.close(master)
            for p in (inline, hosted):
                if p and _alive(p):
                    _kill_group(p)
            if pid is not None and os.waitpid(pid, os.WNOHANG) == (0, 0):
                # Only signal our still-unreaped PTY child. Its PID cannot have been reused.
                os.kill(pid, signal.SIGKILL)
                os.waitpid(pid, 0)



def _start_hc(services, ctx, pid, name="web"):
    ctx.env["HC_SCOPE"] = "scope-a"
    run = ctx.hc.run

    def run_with_pid(argv, **kw):
        row = run(argv, **kw)
        ctx.hc.terminals[row["address"]]["pid"] = pid
        return row
    with mock.patch.object(ctx.hc, "run", side_effect=run_with_pid):
        return services.start(name, ["npm", "run", "dev"])


class ReviewFindings(unittest.TestCase):
    """Regressions for the review of 695dc73 (items 2-6; item 1 runs real processes below)."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.ctx = make_ctx(tmp.name)
        self.core = {"running": True, "core": {"id": "core-a"}}
        status = mock.patch.object(self.ctx.hc, "server_status", side_effect=lambda: self.core)
        status.start()
        self.addCleanup(status.stop)
        for name in ("project-a", "project-b"):
            (self.tmp / name).mkdir()

    # 4. Names and ownership across projects and hc cores.
    def test_two_projects_get_distinct_terminal_names_for_one_service_name(self):
        a, b = Services(self.ctx, self.tmp / "project-a"), Services(self.ctx, self.tmp / "project-b")
        ra, rb = _start_hc(a, self.ctx, 5001), _start_hc(b, self.ctx, 5002)
        names = {self.ctx.hc.terminals[r["terminal"]]["name"] for r in (ra, rb)}
        self.assertEqual(len(names), 2)
        self.assertTrue(all(len(n) <= 32 and re_fullmatch(n) for n in names))
        self.assertEqual((a.state(ra), b.state(rb)), ("running", "running"))
        # A terminal labelled for another project is not this project's service.
        self.assertEqual(a.state(dict(rb, name="web")), "stale")

    def test_a_record_from_another_hc_core_is_never_touched(self):
        svc = Services(self.ctx, self.tmp / "project-a")
        rec = _start_hc(svc, self.ctx, 5001)
        self.core = {"running": True, "core": {"id": "core-b"}}
        self.assertEqual(svc.state(rec), "unverified")
        with mock.patch.object(self.ctx.hc, "kill") as kill, mock.patch.object(self.ctx.hc, "remove") as rm:
            with self.assertRaisesRegex(Refused, "cannot be verified"):
                svc.stop("web")
            with self.assertRaisesRegex(Refused, "cannot be verified"):
                svc.start("web", ["npm", "run", "dev"])
        kill.assert_not_called()
        rm.assert_not_called()
        self.assertEqual([r["name"] for r in svc._read()], ["web"])
        self.assertEqual(svc.live_pids(), set())

    def test_hc_without_a_core_identity_starts_nothing(self):
        self.ctx.env["HC_SCOPE"] = "scope-a"
        self.core = {"running": True}
        with mock.patch.object(self.ctx.hc, "run") as run:
            with self.assertRaisesRegex(Refused, "which core"):
                Services(self.ctx, self.tmp / "project-a").start("web", ["npm", "run", "dev"])
        run.assert_not_called()

    # 3. Windows identity by creation time.
    def test_windows_reads_the_creation_time_and_refuses_to_kill_without_it(self):
        out = subprocess.CompletedProcess([], 0, stdout="2026-12-05T05:00:00.1234560Z\n", stderr="")
        with mock.patch.object(services_mod.osutil, "WINDOWS", True), \
                mock.patch.object(services_mod.subprocess, "run", return_value=out) as run:
            self.assertEqual(process_started(4321), "2026-12-05T05:00:00.1234560Z")
        self.assertIn("ProcessId=4321", run.call_args.args[0][-1])
        svc = Services(self.ctx, self.tmp / "project-a")
        base = {"name": "web", "argv": ["x"], "host": "detached", "pid": 4321}
        with mock.patch.object(services_mod.osutil, "WINDOWS", True), \
                mock.patch.object(services_mod.osutil, "pid_alive", return_value=True), \
                mock.patch.object(services_mod.osutil, "stop_pid_group") as kill:
            for since, now, state in (("", "T1", "unverified"), ("T1", "", "unverified"), ("T1", "T2", "stale"),
                                      ("T1", "T1", "running")):
                with self.subTest(since=since, now=now), \
                        mock.patch.object(services_mod, "process_started", return_value=now):
                    self.assertEqual(svc.state(dict(base, since=since)), state)
            svc._write([dict(base, since="")])
            with mock.patch.object(services_mod, "process_started", return_value="T1"):
                with self.assertRaisesRegex(Refused, "cannot be verified"):
                    svc.stop("web")
            self.assertEqual(len(svc._read()), 1)
            svc._write([dict(base, since="T1")])
            with mock.patch.object(services_mod, "process_started", return_value="T2"):
                out = svc.stop("web")  # The PID is someone else's now: forget the record, end nothing.
            self.assertFalse(out["stopped"])
            self.assertEqual(svc._read(), [])
        kill.assert_not_called()

    # 2. Stop leaves nothing behind or says so; a failed record write ends what it started.
    def test_stop_keeps_the_record_when_the_group_will_not_empty(self):
        svc = Services(self.ctx, self.tmp / "project-a")
        svc._write([{"name": "web", "argv": ["x"], "host": "detached", "pid": 999999, "since": "T"}])
        with mock.patch.object(svc, "state", return_value="leftover"), \
                mock.patch.object(services_mod, "group_members", return_value={1000001}), \
                mock.patch.object(services_mod.os, "killpg"), \
                mock.patch.object(services_mod, "TERM_GRACE", 0.05), mock.patch.object(services_mod, "KILL_GRACE", 0.05):
            with self.assertRaisesRegex(Refused, "still has processes"):
                svc.stop("web")
        self.assertEqual(len(svc._read()), 1)

    def test_a_record_that_cannot_be_written_ends_the_hc_terminal(self):
        self.ctx.env["HC_SCOPE"] = "scope-a"
        svc = Services(self.ctx, self.tmp / "project-a")
        with mock.patch.object(svc, "_write", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                _start_hc(svc, self.ctx, 5001)
        self.assertEqual(self.ctx.hc.terminals, {})

    # 5. The command after the name keeps every argument, a second `--` included.
    def test_start_argv_split(self):
        cases = [
            (["npm", "run", "dev", "--", "--port", "3999"], {}, ["npm", "run", "dev", "--", "--port", "3999"]),
            (["--", "npm", "run", "dev", "--", "--port", "3999"], {}, ["npm", "run", "dev", "--", "--port", "3999"]),
            (["--json", "--cwd", "/w", "--", "npm", "--json"], {"json": True, "cwd": "/w"}, ["npm", "--json"]),
            (["--repo=/r", "--", "x"], {"repo": "/r"}, ["x"]),
        ]
        for words, opts, argv in cases:
            with self.subTest(words=words):
                self.assertEqual(split_start_argv(words), (opts, argv))
        with self.assertRaises(Refused):
            split_start_argv(["--cwd"])

    # 6. A listening test run is work; a watcher is a service.
    def test_test_runs_that_listen_stay_work(self):
        rows = {
            10: (1, 10, "codex"),
            20: (10, 20, "pytest -q tests/test_api.py"), 21: (20, 20, "python3 fixture_server.py"),
            30: (10, 30, "npx vitest --watch"),
            40: (10, 40, "npm run dev"), 41: (40, 40, "node vite"),
            50: (10, 50, "npm test"), 51: (50, 50, "node server.js"),
        }
        children = {}
        for pid, (ppid, _, _) in rows.items():
            children.setdefault(ppid, []).append(pid)
        with mock.patch.object(procs_mod, "_process_table", return_value=(rows, children)), \
                mock.patch.object(procs_mod, "_process_ages", return_value={20: 900, 30: 900, 40: 900, 50: 900}), \
                mock.patch.object(procs_mod, "_listening_ports", return_value={21: {8000}, 41: {5173}, 51: {3000}}):
            jobs = {j["pid"]: j["kind"] for j in procs_mod.background_jobs({"pid": 10, "status": {"app": "codex"}})}
        self.assertEqual(jobs, {20: "work", 30: "service", 40: "service", 50: "work"})


def re_fullmatch(name):
    import re
    return re.fullmatch(r"[a-z0-9_-]{1,32}", name) is not None


@unittest.skipUnless(POSIX and shutil.which("lsof"), "needs POSIX process groups and lsof")
class OrphanInThePmGroup(unittest.TestCase):
    """Review item 1: a shell starts a server with `&` and exits. The server's parent is now PID 1, but it is still
    in the PM's process group, which ending the PM signals."""

    def setUp(self):
        self.port = _free_port()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        pidfile = self.tmp / "server.pid"
        script = (
            "import subprocess, sys, time\n"
            f"subprocess.run(['/bin/sh', '-c', '{sys.executable} {LISTENER} {self.port}"
            f" >/dev/null 2>&1 & echo $! > {pidfile}'])\n"
            "time.sleep(300)\n"
        )
        self.agent = subprocess.Popen([sys.executable, "-c", script], start_new_session=True)
        self.addCleanup(self._cleanup)
        self.assertTrue(_wait(lambda: pidfile.exists() and pidfile.read_text().strip()))
        self.server = int(pidfile.read_text())
        self.assertTrue(_wait(lambda: _serves(self.port)), _why_not(self.port))
        row = subprocess.run(["ps", "-o", "ppid=,pgid=", "-p", str(self.server)], capture_output=True,
                             text=True).stdout.split()
        self.assertNotEqual(int(row[0]), self.agent.pid)  # re-parented away from the PM
        self.assertEqual(int(row[1]), self.agent.pid)     # yet in its process group
        self.info = {"pid": self.agent.pid, "status": {"app": "codex", "state": "idle"}}

    def _cleanup(self):
        _kill_group(self.agent.pid)
        self.agent.wait(timeout=5)

    def test_the_orphan_is_a_job_and_an_old_listening_one_is_a_service(self):
        young = {j["pid"]: j["kind"] for j in procs_mod.background_jobs(self.info)}
        self.assertEqual(young, {self.server: "work"})
        old = {j["pid"]: j for j in procs_mod.background_jobs(self.info, min_service_age=0)}
        self.assertEqual(old[self.server]["kind"], "service")
        self.assertEqual(old[self.server]["ports"], [self.port])
        self.assertEqual(procs_mod.background_jobs(self.info, exclude_pids={self.server}, min_service_age=0), [])

    def _rotation(self):
        repo = self.tmp / "project-a"
        repo.mkdir()
        ctx = make_ctx(self.tmp)
        ctx.procs = Processes(ctx.home, env=dict(ctx.procs.env))
        slug, term, pid = repo.name, "seat-a", self.agent.pid
        ctx.hc.terminals[term] = {"state": "live", "status": {"state": "idle", "app": "codex"}, "turn": 3,
                                  "foreground": {"pid": pid, "argv": ["codex"]},
                                  "labels": {"pm": slug, "pm.seat": "1"}}
        reg = {"slug": slug, "repo": str(repo), "agent": "codex", "runtime": "hc", "seat": True, "terminal": term,
               "pane": "hc:" + term, "epoch": 3, "agent_session": {"kind": "codex", "id": "session-a"}}
        ctx.store.change_registration(slug, lambda _: reg)
        rotation = Rotation(ctx, slug, repo)
        rotation.files.ensure()
        write(rotation.files.seat_state, {"terminal": term, "agent_pid": pid, "kind": "codex", "session_seq": 1,
                                          "pid": 100})
        manager = ManagerSessions(ctx)
        manager.rotate(repo, kind="claude")
        txn = read(rotation.pending)
        write(rotation.pending, dict(txn, worker_pid=os.getpid()))
        return rotation, txn, lambda info: manager._background_jobs(info, str(repo))

    def test_rotation_leaves_a_resident_orphan_server_running(self):
        rotation, txn, jobs = self._rotation()
        with mock.patch.object(procs_mod, "SERVICE_MIN_AGE", 0):
            with self.assertRaisesRegex(Refused, "resident service"):
                rotation.retire(txn["rotation_id"], jobs, 3600, False, 1)
        self.assertTrue(_alive(self.agent.pid))
        self.assertTrue(_serves(self.port))

    def test_rotation_waits_for_a_young_orphan_instead_of_ending_it(self):
        rotation, txn, jobs = self._rotation()
        with self.assertRaisesRegex(Refused, "deadline"):
            rotation.retire(txn["rotation_id"], jobs, 3, False, 1)
        self.assertTrue(_serves(self.port))


@unittest.skipUnless(POSIX, "needs POSIX process groups")
class DetachedStopEndsTheWholeGroup(unittest.TestCase):
    """Review item 2 with real processes: a child that ignores SIGTERM, and a record that cannot be written."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.repo = Path(tmp.name) / "repo-a"
        self.repo.mkdir()
        self.ctx = make_ctx(tmp.name)
        self.ctx.procs = Processes(self.ctx.home, env={k: v for k, v in os.environ.items() if not k.startswith("HC_")})
        self.svc = Services(self.ctx, self.repo)
        self.pidfile = Path(tmp.name) / "child.pid"
        self.argv = [sys.executable, "-c",
                     "import signal, subprocess, sys, time\n"
                     "child = subprocess.Popen([sys.executable, '-c', 'import signal, time; "
                     "signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(300)'])\n"
                     f"open({str(self.pidfile)!r}, 'w').write(str(child.pid))\n"
                     "time.sleep(300)\n"]

    def test_stop_waits_for_the_stubborn_child_and_escalates(self):
        rec = self.svc.start("web", self.argv)
        self.addCleanup(lambda: _kill_group(rec["pid"]))
        self.assertTrue(_wait(lambda: self.pidfile.exists() and self.pidfile.read_text()))
        child = int(self.pidfile.read_text())
        self.assertEqual(group_members(rec["pid"]), {rec["pid"], child})
        with mock.patch.object(services_mod, "TERM_GRACE", 1.0):
            out = self.svc.stop("web")
        self.assertTrue(out["stopped"])
        self.assertFalse(_alive(child))
        self.assertEqual(group_members(rec["pid"]), set())
        self.assertEqual(self.svc._read(), [])

    def test_leftover_group_after_the_leader_is_still_the_service(self):
        rec = self.svc.start("web", self.argv)
        self.addCleanup(lambda: _kill_group(rec["pid"]))
        self.assertTrue(_wait(lambda: self.pidfile.exists() and self.pidfile.read_text()))
        child = int(self.pidfile.read_text())
        os.kill(rec["pid"], signal.SIGKILL)
        os.waitpid(rec["pid"], 0)  # This test started it, so it reaps it, as init does for `pm.py service start`.
        self.assertEqual(self.svc.state(rec), "leftover")
        self.assertIn(child, self.svc.live_pids())
        with mock.patch.object(services_mod, "TERM_GRACE", 0.5):
            self.assertTrue(self.svc.stop("web")["stopped"])
        self.assertFalse(_alive(child))

    def test_a_record_that_cannot_be_written_ends_the_started_process(self):
        with mock.patch.object(Services, "_write", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                self.svc.start("web", self.argv)
        spawned = self.pidfile.exists() and self.pidfile.read_text()
        if spawned:
            self.assertTrue(_wait(lambda: not _alive(int(spawned)), 10))
        self.assertFalse(self.svc.path.exists())


if __name__ == "__main__":
    unittest.main()
