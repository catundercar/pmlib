"""Fixed-seat rotation, detached exit evidence, and mailbox readback against an isolated terminal."""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pmlib.context import Context
from pmlib.errors import Refused
from pmlib.events.deliverer import Deliverer
from pmlib.manager.service import ManagerSessions
from pmlib.project.rotation import Rotation, read, write
from pmlib.project.turn_state import TurnTracker
from tests.fakes import FakeTui, make_ctx, with_ready_migration


class RotationRecovery(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.repo = Path(tmp.name) / "project-a"
        self.repo.mkdir()
        self.slug = self.repo.name
        self.ctx = make_ctx(tmp.name)
        self.term = "seat-a"
        self.pid = os.getpid()  # Liveness only. The stop primitive is always intercepted in these tests.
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
        self.files = self.rotation.files
        self.files.ensure()
        write(self.files.seat_state, {"terminal": self.term, "agent_pid": self.pid, "kind": "codex",
                                      "session_seq": 1, "pid": 100})
        self.manager = ManagerSessions(self.ctx)

    def queue(self):
        self.manager.rotate(self.repo, kind="agy")
        self.assertEqual(self.ctx.store.registration(self.slug), self.reg)
        self.assertFalse(self.ctx.store.all_events(self.slug))
        return read(self.rotation.pending)

    def outcome(self, txn):
        return read(self.files.root / "rotation-results" / (txn["rotation_id"] + ".json"))

    def test_two_empty_hc_reads_cancel_and_resume_after_identity_returns(self):
        txn = self.queue()
        write(self.rotation.pending, dict(txn, worker_pid=self.pid))
        live = self.ctx.hc.terminals.pop(self.term)
        with self.assertRaisesRegex(Refused, "unreadable"):
            self.rotation.retire(txn["rotation_id"], lambda _: [], 60, False, 1)
        self.stop.assert_not_called()
        self.assertEqual(self.rotation.reconcile(), "rotation_identity_unverified")
        self.assertFalse(self.rotation.marker.exists())
        self.ctx.hc.terminals[self.term] = live
        self.assertEqual(self.rotation.reconcile(), "changed")
        self.assertEqual(self.outcome(txn)["state"], "cancelled")
        self.assertFalse(self.rotation.exists())
        self.assertEqual(self.ctx.store.registration(self.slug), self.reg)

    def test_transient_empty_hc_requires_two_new_quiet_looks(self):
        txn = self.queue()
        write(self.rotation.pending, dict(txn, worker_pid=self.pid))
        live = self.ctx.hc.get_raw(self.term)
        with mock.patch.object(self.ctx.hc, "get_raw", side_effect=[None, live, live]) as probe:
            self.rotation.retire(txn["rotation_id"], lambda _: [], 60, False, 1)
        self.assertEqual(probe.call_count, 3)
        self.stop.assert_called_once_with(self.pid)
        self.assertEqual(self.ctx.store.registration(self.slug), self.reg)

    def test_worker_crash_persists_actual_wait_status_and_reason(self):
        txn = self.queue()
        write(self.rotation.pending, dict(txn, monitor_pid=self.pid))
        child = subprocess.Popen([sys.executable, "-c", "import sys; sys.exit(73)"])
        with mock.patch.object(self.ctx.procs, "spawn_pm", return_value=child):
            self.rotation.monitor(txn["rotation_id"], [])
        outcome = self.outcome(txn)
        self.assertEqual((outcome["exit_code"], outcome["worker_pid"], outcome["state"]), (73, child.pid, "cancelled"))
        self.assertIn("73", outcome["reason"])
        self.assertFalse(self.rotation.exists())
        self.assertEqual(self.ctx.store.registration(self.slug), self.reg)

    def test_spawn_failure_leaves_no_launch_or_false_success(self):
        self.ctx.procs.spawn_ok = False
        with self.assertRaisesRegex(Refused, "could not start"):
            self.manager.rotate(self.repo, kind="claude")
        self.assertFalse(self.rotation.exists())
        self.assertEqual(self.ctx.store.registration(self.slug), self.reg)
        outcome, = (self.files.root / "rotation-results").glob("*.json")
        self.assertIsNone(read(outcome)["exit_code"])
        self.assertEqual(read(outcome)["state"], "cancelled")

    def test_unverified_monitor_terminal_rolls_back_before_retirement(self):
        self.ctx.env["HC_SCOPE"] = "request-a"
        # The fake core returns a live terminal without a program PID.
        with self.assertRaisesRegex(Refused, "monitor terminal"):
            self.manager.rotate(self.repo, kind="claude")
        self.stop.assert_not_called()
        self.assertFalse(self.rotation.exists())
        self.assertEqual(self.ctx.store.registration(self.slug), self.reg)
        self.assertEqual(len(self.ctx.store.all_events(self.slug)), 1)

    def test_monitor_needs_registered_terminal_and_process_before_spawning(self):
        txn = self.queue()
        self.ctx.hc_terminal = "monitor-a"
        for terminal, pid, worker in (("other", self.pid, None), ("monitor-a", -1, None),
                                      ("monitor-a", self.pid, self.pid)):
            with self.subTest(terminal=terminal, pid=pid, worker=worker):
                write(self.rotation.pending, dict(txn, monitor_terminal=terminal,
                                                  monitor_pid=pid, worker_pid=worker))
                with mock.patch.object(self.ctx.procs, "spawn_pm") as spawn:
                    self.rotation.monitor(txn["rotation_id"], [])
                spawn.assert_not_called()

    def test_crashed_monitor_cannot_cancel_a_later_rotation(self):
        old = self.queue()
        with mock.patch("pmlib.osutil.pid_alive", side_effect=lambda pid: pid == self.pid):
            self.assertEqual(self.rotation.reconcile(), "changed")
        self.manager.rotate(self.repo, kind="claude")
        current = self.rotation.pending.read_bytes()
        self.rotation.retire(old["rotation_id"], lambda _: [], 10, True, 1)
        self.rotation.monitor(old["rotation_id"], [])
        self.stop.assert_not_called()
        self.assertEqual(self.rotation.pending.read_bytes(), current)

    def legacy(self):
        prev = {"agent": "codex", "at": self.ctx.clock.now(), "terminal": self.term,
                "pane": self.reg["pane"], "agent_session": self.reg["agent_session"]}
        spec = {"kind": "agy", "argv": ["agy"], "previous": prev, "created_ts": self.ctx.clock.time() - 14 * 3600}
        self.ctx.store.change_registration(self.slug, lambda r: dict(
            r, epoch=4, agent="agy", previous=prev, agent_session=None, retired_sessions=["session-a"],
            endpoint={"runtime": "hc", "terminal": self.term, "epoch": 4, "agent_kind": "agy"}))
        write(self.rotation.marker, spec)

    def test_legacy_expiry_restores_codex_and_consumes_three_original_envelopes_once(self):
        self.legacy()
        tracker = TurnTracker(self.ctx, self.repo)
        messages = ["message-1", "message-2", "message-3"]
        ids = [tracker.send_user_message(msg_id=m, text=m)["env_id"] for m in messages]
        driver = Deliverer(self.ctx, self.repo)
        changes = self.ctx.hc.change_waiter()
        for _ in range(12):
            driver.look(changes, {})
            for term, text in self.ctx.hc.sent:
                if text.startswith("#env_") and text.splitlines()[1] in messages:
                    msg = text.splitlines()[1]
                    item = tracker.pm_mailbox.get(ids[messages.index(msg)])
                    if item.state == "typed":
                        consumed, matched, _ = tracker.consume_ui_prompt(text, turn_id="turn-" + msg)
                        self.assertTrue(consumed)
                        self.assertEqual(matched, [msg])
            self.ctx.clock.advance(1)
        reg = self.ctx.store.registration(self.slug)
        self.assertEqual((reg["agent"], reg["endpoint"]["agent_kind"], reg["epoch"]), ("codex", "codex", 4))
        self.assertEqual(reg["agent_session"], self.reg["agent_session"])
        self.assertNotIn("session-a", reg["retired_sessions"])
        self.assertEqual([tracker.pm_mailbox.get(e).state for e in ids], ["consumed"] * 3)
        self.assertEqual([text for _, text in self.ctx.hc.sent if text.splitlines()[-1] in messages],
                         [f"#{e}\n{msg}" for e, msg in zip(ids, messages)])
        self.assertFalse(self.rotation.exists())
        warnings = [e for e in self.ctx.store.all_events(self.slug) if e.get("notice")]
        self.assertEqual(len(warnings), 1)
        self.assertIn("legacy rotation deadline", warnings[0]["text"])

    def test_legacy_cli_empty_read_withdraws_launch_until_original_identity_is_verified(self):
        self.legacy()
        live = self.ctx.hc.terminals.pop(self.term)
        with self.assertRaisesRegex(Refused, "unavailable"):
            self.manager.end_session(self.term, repo_arg=self.repo, agent_pid=self.pid)
        self.assertFalse(self.rotation.marker.exists())
        self.assertTrue(self.rotation.pending.exists())
        self.ctx.hc.terminals[self.term] = live
        self.assertEqual(self.rotation.reconcile(), "changed")
        self.assertEqual(self.ctx.store.registration(self.slug)["agent"], "codex")
        self.assertFalse(self.rotation.exists())

    def test_legacy_migration_failed_readiness_keeps_original_binding_and_label(self):
        self.ctx.store.change_registration(self.slug, lambda r: dict(r, seat=False))
        del self.ctx.hc.terminals[self.term]["labels"]["pm.seat"]
        self.files.seat_state.unlink()
        before = self.ctx.store.registration(self.slug)
        with self.assertRaisesRegex(Refused, "did not become ready"):
            self.manager.rotate(self.repo, kind="agy")
        self.assertEqual(self.ctx.store.registration(self.slug), before)
        self.assertEqual(self.ctx.hc.terminals[self.term]["labels"]["pm"], self.slug)
        self.assertFalse(self.ctx.store.all_events(self.slug))

    @with_ready_migration
    def test_scoped_migration_cannot_publish_without_cleanup(self):
        self.ctx.env["HC_SCOPE"] = "request-a"
        before = self.ctx.store.change_registration(self.slug, lambda r: dict(r, seat=False))
        del self.ctx.hc.terminals[self.term]["labels"]["pm.seat"]
        self.files.seat_state.unlink()
        with mock.patch("pmlib.manager.rotate.start_hc_retirement", return_value=None):
            with self.assertRaisesRegex(Refused, "end-session could not start"):
                self.manager.rotate(self.repo, kind="agy")
        self.assertEqual(self.ctx.store.registration(self.slug), before)
        self.assertEqual(self.ctx.hc.terminals[self.term]["labels"]["pm"], self.slug)
        self.assertFalse(self.ctx.store.all_events(self.slug))
        self.ctx.hc.terminals[self.term]["labels"].pop("pm")
        self.manager.end_session(self.term, repo_arg=self.repo, kill_terminal=True, force=True,
                                 after_migration=(self.slug, "successor-a"))
        self.assertEqual(self.ctx.hc.terminals[self.term]["state"], "live")

    def test_foreign_label_and_mismatched_previous_record_preserve_queue(self):
        self.legacy()
        info = self.ctx.hc.terminals[self.term]
        info["labels"]["pm"] = "project-b"
        before = self.ctx.store.registration(self.slug)
        self.assertEqual(self.rotation.reconcile(), "rotation_identity_unverified")
        self.assertEqual(self.ctx.store.registration(self.slug), before)
        info["labels"]["pm"] = self.slug
        self.ctx.store.change_registration(self.slug, lambda r: dict(r, previous=dict(r["previous"], at="later")))
        self.assertEqual(self.rotation.reconcile(), "rotation_identity_unverified")
        self.assertTrue(self.rotation.marker.exists())
        self.assertFalse(self.ctx.hc.sent)

    @unittest.skipIf(os.name == "nt", "POSIX process group fixture")
    def test_real_seat_and_detached_retirement_commit_only_after_new_foreground_is_ready(self):
        self.real_seat_handoff()

    @unittest.skipUnless(os.name == "posix" and shutil.which("hc"), "requires a private hc exec server")
    def test_rotation_outlives_hc_exec_submission(self):
        # Older seats write PID/launch files under the folder name even when the registration uses a custom slug.
        self.repo = self.repo.parent / "folder-a"
        self.repo.mkdir()
        self.reg = dict(self.reg, repo=str(self.repo))
        self.rotation = Rotation(self.ctx, self.slug, self.repo)
        self.files = self.rotation.files
        self.files.ensure()
        self.real_seat_handoff(scoped=True)

    def private_core(self, core, env):
        # Short, private socket path even when the test runner nests HOME and TMPDIR.
        state = tempfile.TemporaryDirectory(dir="/tmp")
        self.addCleanup(state.cleanup)
        env.update(XDG_STATE_HOME=state.name, HC_SESSION="test-rotation")
        core_env = {k: v for k, v in env.items() if k != "HC_TERMINAL_ID"}
        subprocess.run([core, "server", "start"], env=core_env, capture_output=True, check=True, timeout=10)
        self.addCleanup(subprocess.run, [core, "server", "stop"], env=core_env,
                        capture_output=True, check=True, timeout=10)
        return core_env

    @unittest.skipUnless(os.name == "posix" and shutil.which("hc"), "requires a private hc exec server")
    def test_scoped_retired_terminal_finishes_after_submitter_exits(self):
        core = shutil.which("hc")
        root = self.repo.parent
        gate = root / "idle"
        env = self.private_core(core, {"HOME": str(root), "PATH": os.defpath, "PM_HOME": str(self.ctx.home.root)})
        def hc(*args):
            return subprocess.check_output([core, *args], env=env, text=True, timeout=10)
        def terminal():
            return json.loads(hc("run", "--bg", "--no-parent", "--", sys.executable, "-c",
                                 "import time; time.sleep(60)"))["address"]
        old, successor = terminal(), terminal()
        hc("label", old, f"pm={self.slug}")
        self.files.seat_state.unlink()
        self.ctx.store.change_registration(self.slug, lambda r: dict(r, name="pm-project-a", seat=False,
                                                     terminal=old, pane="hc:" + old))
        proxy = root / "hc"
        proxy.write_text(f"""#!{sys.executable}
import json, os, subprocess, sys
from pathlib import Path
core = {core!r}
if sys.argv[1] == "get" and sys.argv[2] in ({old!r}, {successor!r}):
    row = json.loads(subprocess.check_output([core, *sys.argv[1:]]))
    idle = row["address"] == {successor!r} or Path({str(gate)!r}).exists()
    row.update(reported=True, status={{"state":"idle" if idle else "working"}}, status_ms=2,
               foreground={{"pid":row["pid"], "argv":["codex"]}})
    print(json.dumps(row))
else:
    os.execv(core, [core, *sys.argv[1:]])
""")
        proxy.chmod(0o755)
        write(self.ctx.home.config, {"hc": str(proxy)})
        # The terminal programs stand in for engines. The scoped caller runs the actual migration,
        # including readiness, registration CAS and arming the independently owned cleanup.
        app = """
import sys
from unittest.mock import patch
from pmlib.context import Context
from pmlib.manager.launch import StartTerminalResult
from pmlib.manager.service import ManagerSessions
from pmlib.project.rotation import write
ctx = Context.from_env()
repo, successor = sys.argv[1:]
def start(*args, **kwargs):
    pid = ctx.hc.get_raw(successor)["pid"]
    write(ctx.home.project_for(repo).seat_state, dict(agent_pid=pid, terminal=successor, kind="codex", started_ms=1))
    return StartTerminalResult(terminal=successor, has_tab=True)
manager = ManagerSessions(ctx)
with patch.object(manager, "_start_pm_terminal_result", start), patch.object(ctx.hc, "name_tab"), \
        patch("pmlib.events.deliver.Delivery.ensure_running"):
    assert manager.rotate(repo, kind="codex").mode == "legacy_to_seat"
"""
        src = str(Path(__file__).resolve().parents[1] / "src")
        hc("exec", "--env", f"PYTHONPATH={src}", "--", sys.executable, "-c", app, str(self.repo), successor)
        reg = self.ctx.store.registration(self.slug)
        self.assertEqual((reg["terminal"], reg["previous"]["terminal"], reg["epoch"]), (successor, old, 4))
        self.assertEqual(json.loads(hc("get", old))["state"], "live")
        gate.touch()
        deadline = time.monotonic() + 14
        while time.monotonic() < deadline and json.loads(hc("get", old))["state"] == "live":
            time.sleep(0.2)
        self.assertNotEqual(json.loads(hc("get", old))["state"], "live")
        self.assertEqual(json.loads(hc("get", successor))["state"], "live")

    @unittest.skipUnless(os.name == "posix" and shutil.which("hc"), "requires a private hc exec server")
    def test_scoped_tui_rotation_retires_only_the_registered_session(self):
        core = shutil.which("hc")
        root = self.repo.parent
        pane, session = "w1:p1", "session-a"
        fake = root / "herdr"
        fake.write_text(f"""#!{sys.executable}
import json, os, sys
args = sys.argv[1:]
selected = args[1] if args[:1] == ["--session"] else os.getenv("TEST_TUI_SESSION", "session-b")
if args[:1] == ["--session"]:
    args = args[2:]
if args[:2] == ["session", "list"]:
    print(json.dumps({{"sessions":[{{"name":s,"running":True,"socket_path":"/"+s}} for s in ("session-a","session-b")]}}))
elif args == ["status", "server"]:
    print("socket: /"+selected)
else:
    print(json.dumps({{"result":{{"pane":{{"workspace_id":"space-a" if selected == "session-a" else "space-b"}}}}}}))
""")
        fake.chmod(0o755)
        env = self.private_core(core, {"HOME": str(root), "PATH": str(root) + os.pathsep + os.defpath,
                                       "PM_HOME": str(self.ctx.home.root)})
        write(self.ctx.home.config, {"hc": core})
        self.ctx.store.change_registration(self.slug, lambda r: dict(r, runtime="tui", pane=pane, terminal="",
                                            session=session, workspace="space-a"))
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
        try:
            write(self.files.seat_state, dict(read(self.files.seat_state), terminal=pane, agent_pid=child.pid,
                                              foreground_host=True))
            write(self.files.root / "foreground-ready.json", dict(state="ready", epoch=3,
                                                                  agent_kind="codex", pid=child.pid))
            launcher = Path(__file__).resolve().parents[1] / "src" / "pm.py"
            subprocess.run([core, "exec", "--env", "TEST_TUI_SESSION=session-a", "--", sys.executable, str(launcher),
                            "rotate", "--repo", str(self.repo), "--kind", "agy"], env=env,
                           capture_output=True, text=True, check=True, timeout=10)
            txn = read(self.rotation.pending)
            self.assertLess(child.wait(timeout=13), 0)
            deadline = time.monotonic() + 5
            while self.outcome(txn).get("exit_code") is None and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertEqual(self.outcome(txn)["exit_code"], 0)
            self.assertEqual(self.ctx.store.registration(self.slug)["epoch"], 3)
            self.rotation.marker.unlink()
            write(self.files.seat_state, dict(read(self.files.seat_state), session_seq=2, agent_pid=self.pid, kind="agy"))
            write(self.files.root / "foreground-ready.json", dict(state="ready", epoch=4, agent_kind="agy", pid=self.pid))
            self.ctx.tui = FakeTui(sessions=[{"name": session, "running": True}],
                                   panes=[{"pane_id": pane, "session": session, "workspace_id": "space-a"}],
                                   current_session="session-b")
            self.assertEqual(self.rotation.reconcile(), "changed")
            self.assertEqual(self.outcome(txn)["state"], "ready")
            self.assertEqual(self.ctx.store.registration(self.slug)["epoch"], 4)
        finally:
            child.terminate()
            child.wait(timeout=5)

    def real_seat_handoff(self, scoped=False):
        from pmlib.store import file_lock

        root = self.repo.parent
        bin_dir = root / "bin"
        bin_dir.mkdir()
        env = {"PATH": str(bin_dir) + os.pathsep + os.defpath, "HOME": str(root),
               "PM_HOME": str(self.ctx.home.root), "HC_TERMINAL_ID": self.term}
        script = Path(__file__).resolve().parents[1] / "src" / "pm.py"

        core = shutil.which("hc") if scoped else None
        submit = []
        if scoped:
            core_env = self.private_core(core, env)
            submit = [core, "exec", "--"]

        def executable(name, code):
            path = bin_dir / name
            path.write_text(f"#!{sys.executable}\n" + code)
            path.chmod(0o755)

        observation = root / "foreground.json"
        executable("hc", f"""import json, os, sys, time
from pathlib import Path
core = {core!r}
if core and (sys.argv[1] == "run" or (sys.argv[1] == "get" and sys.argv[2] != "seat-a")):
    os.execv(core, [core, *sys.argv[1:]])
state = Path({str(observation)!r})
foreground = json.loads(state.read_text()) if state.exists() else {{"pid":None, "argv":["sh"]}}
kind = foreground["argv"][0]
ready = kind in ("codex", "agy") or Path({str(root / 'ready')!r}).exists()
info = {{"address":"seat-a", "state":"live", "labels":{{"pm":"project-a","pm.seat":"1"}},
        "foreground":foreground,
        "status_ms":int(time.time()*1000), "status":{{"state":"idle" if ready else "blocked"}}}}
print(json.dumps(info if sys.argv[1] == "get" else []))
""")
        outgoing = "agy" if scoped else "codex"
        for kind in (outgoing, "claude"):
            executable(kind, f"""import json, os, time
from pathlib import Path
state = Path({str(observation)!r})
tmp = state.with_suffix(".tmp")
tmp.write_text(json.dumps({{"pid":os.getpid(), "argv":[{kind!r}]}}))
tmp.replace(state)
time.sleep(90)
""")
        executable("herdr", "print('{}')\n")
        write(self.ctx.home.config, {"hc": str(bin_dir / "hc")})
        self.ctx.store.change_registration(self.slug, lambda _: dict(self.reg, name="pm-project-a", agent=outgoing))
        self.files.seat_state.unlink(missing_ok=True)

        def wait(check):
            deadline = time.monotonic() + 12
            while time.monotonic() < deadline:
                if check():
                    return
                time.sleep(0.05)
            self.fail(f"handoff timed out: seat={read(self.files.seat_state)}, pending={read(self.rotation.pending)}")

        with file_lock(self.ctx.home.project(self.slug).deliver_lock):
            seat = subprocess.Popen([sys.executable, str(script), "seat", "--repo", str(self.repo),
                                     "--slug", self.slug, "--kind", outgoing, "--", str(bin_dir / outgoing)],
                                    cwd=self.repo, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            try:
                wait(lambda: observation.exists() and read(self.files.seat_state).get("agent_pid") == read(observation)["pid"])
                old_pid = read(self.files.seat_state)["agent_pid"]
                result = subprocess.run([*submit, sys.executable, str(script), "rotate", "--repo", str(self.repo),
                                         "--kind", "claude", *([] if scoped else ["--force"])], cwd=self.repo, env=env,
                                        capture_output=True, text=True, timeout=10)
                self.assertEqual(result.returncode, 0, result.stderr)
                txn = read(self.rotation.pending)
                if scoped:
                    # The real deliverer reconciles as soon as the submitting command has returned.
                    observer = Rotation(Context.from_env(self.ctx.home.root, env=core_env), self.slug, self.repo)
                    observer.reconcile()
                    self.assertNotEqual(self.outcome(txn).get("state"), "cancelled", self.outcome(txn))
                wait(lambda: read(self.files.seat_state).get("kind") == "claude")
                new_seat = read(self.files.seat_state)
                self.assertEqual((new_seat["pid"], new_seat["session_seq"]), (seat.pid, 2))
                self.assertNotEqual(new_seat["agent_pid"], old_pid)
                txn = read(self.rotation.pending)
                self.assertEqual(self.ctx.store.registration(self.slug)["epoch"], 3)
                self.assertFalse(self.ctx.store.all_events(self.slug))
                (root / "ready").touch()
                wait(lambda: not self.rotation.exists() and self.outcome(txn).get("exit_code") is not None)
                reg = self.ctx.store.registration(self.slug)
                self.assertEqual((reg["agent"], reg["epoch"], reg["endpoint"]["agent_kind"]), ("claude", 4, "claude"))
                outcome = self.outcome(txn)
                self.assertEqual((outcome["exit_code"], outcome["state"]), (0, "ready"))
                if scoped:
                    self.assertNotEqual(outcome["monitor_terminal"], self.term)
                    self.assertGreater(outcome["worker_pid"], 0)
                self.assertEqual(len(self.ctx.store.all_events(self.slug)), 1)
            finally:
                seat.terminate()
                seat.communicate(timeout=10)

    def test_active_worker_holds_only_until_deadline(self):
        txn = self.queue()
        write(self.rotation.pending, dict(txn, monitor_pid=self.pid, worker_pid=self.pid))
        self.assertEqual(self.rotation.reconcile(), "starting")
        self.ctx.clock.advance(3600)
        self.assertEqual(self.rotation.reconcile(), "changed")
        self.assertEqual(self.outcome(txn)["reason"], "rotation deadline expired")
        self.assertEqual(self.ctx.store.registration(self.slug), self.reg)

    def test_managed_successor_requires_own_ready_report(self):
        txn = self.queue()
        self.rotation.marker.unlink()
        pid = os.getppid()
        write(self.files.seat_state, {"terminal": self.term, "agent_pid": pid, "pid": 100,
                                      "session_seq": 2, "kind": "agy", "foreground_host": True})
        status = self.files.root / "foreground-ready.json"
        report = {"pid": pid, "agent_kind": "agy", "epoch": 4, "state": "ready"}
        for mismatch in ({"pid": self.pid}, {"epoch": 3}, {"agent_kind": "codex"}, {"state": "starting"}):
            write(status, dict(report, **mismatch))
            self.assertEqual(self.rotation.reconcile(), "starting")
            self.assertEqual(self.ctx.store.registration(self.slug), self.reg)
        write(status, report)
        self.assertEqual(self.rotation.reconcile(), "changed")
        self.assertEqual(self.outcome(txn)["state"], "ready")
        self.assertEqual(self.ctx.store.registration(self.slug)["agent"], "agy")

    def test_hook_arriving_before_ready_or_from_old_epoch_cannot_rebind_session(self):
        from pmlib.workers.sessions import remember_pm_session_for

        txn = self.queue()
        remember_pm_session_for(self.ctx, self.reg, session_id="session-b")
        self.assertEqual(self.ctx.store.registration(self.slug), self.reg)
        self.rotation.marker.unlink()
        pid = os.getppid()
        write(self.files.seat_state, {"terminal": self.term, "agent_pid": pid, "pid": 100,
                                      "session_seq": 2, "kind": txn["kind"]})
        self.ctx.hc.terminals[self.term]["foreground"] = {"pid": pid, "argv": [txn["kind"]]}
        self.assertEqual(self.rotation.reconcile(), "starting")  # hc still reports the outgoing app.
        self.ctx.hc.terminals[self.term]["status"]["app"] = txn["kind"]
        self.ctx.hc.terminals[self.term]["turn"] += 1
        self.assertEqual(self.rotation.reconcile(), "changed")
        remember_pm_session_for(self.ctx, self.reg, session_id="late-outgoing")
        self.assertIsNone(self.ctx.store.registration(self.slug)["agent_session"])

    def test_restarted_seat_drains_original_envelope_and_accepts_another_rotation(self):
        txn = self.queue()
        self.rotation.marker.unlink()
        child = os.getppid()
        write(self.files.seat_state, dict(read(self.files.seat_state), pid=101, agent_pid=child, session_seq=1))
        row = self.ctx.hc.terminals[self.term]
        row["foreground"]["pid"] = child
        tracker = TurnTracker(self.ctx, self.repo)
        env_id = tracker.send_user_message(msg_id="message-1", text="hello")["env_id"]
        self.ctx.clock.advance(86401)
        row["labels"]["pm"] = "project-b"
        self.assertEqual(self.rotation.reconcile(), "rotation_identity_unverified")
        self.assertEqual(self.ctx.store.registration(self.slug), self.reg)
        row["labels"]["pm"] = self.slug
        row["foreground"]["argv"] = ["sh"]
        self.assertEqual(self.rotation.reconcile(), "rotation_identity_unverified")
        row["foreground"]["argv"] = ["codex"]
        driver = Deliverer(self.ctx, self.repo)
        changes = self.ctx.hc.change_waiter()
        for _ in range(4):
            driver.look(changes, {})
            self.ctx.clock.advance(1)
        sent = [text for term, text in self.ctx.hc.sent if term == self.term and text.startswith(f"#{env_id}")]
        self.assertEqual(sent, [f"#{env_id}\nhello"])
        self.assertTrue(tracker.consume_ui_prompt(sent[0], turn_id="turn-1")[0])
        self.assertEqual(tracker.pm_mailbox.get(env_id).state, "consumed")
        self.assertEqual(self.outcome(txn)["state"], "cancelled")
        reg = self.ctx.store.registration(self.slug)
        self.assertEqual((reg["agent"], reg["endpoint"]["agent_kind"], reg["epoch"]), ("codex", "codex", 4))
        self.assertEqual(reg["endpoint"]["fg_pid"], child)
        self.assertFalse(self.rotation.exists())
        self.manager.rotate(self.repo, kind="claude")
        self.assertEqual(read(self.rotation.pending)["outgoing_pid"], child)
        self.stop.assert_not_called()

    def test_older_seat_fallback_recovers_after_worker_exit_before_deadline(self):
        txn = self.queue()
        self.rotation.marker.unlink()
        child = os.getppid()
        write(self.files.seat_state, dict(read(self.files.seat_state), agent_pid=child, session_seq=3))
        self.ctx.hc.terminals[self.term]["foreground"]["pid"] = child
        write(self.rotation.pending, dict(txn, retiring=self.ctx.clock.time(), monitor_pid=self.pid, worker_pid=self.pid))
        self.assertEqual(self.rotation.reconcile(), "starting")
        # Keep a recorded worker PID and model its exit separately from the live monitor and foreground.
        write(self.rotation.pending, dict(read(self.rotation.pending), worker_pid=987654))
        with mock.patch("pmlib.osutil.pid_alive", side_effect=lambda pid: pid in (self.pid, child)):
            self.assertEqual(self.rotation.reconcile(), "changed")
        self.assertIn("worker exited", self.outcome(txn)["reason"])
        self.assertEqual(self.outcome(txn)["state"], "cancelled")
        self.assertFalse(self.rotation.exists())

    def test_same_engine_banner_requires_new_status_or_turn(self):
        self.manager.rotate(self.repo, kind="codex")
        self.rotation.marker.unlink()
        child = os.getppid()
        now = int(self.ctx.clock.time() * 1000)
        write(self.files.seat_state, dict(read(self.files.seat_state), agent_pid=child,
                                         session_seq=2, started_ms=now, base_turn=3))
        row = self.ctx.hc.terminals[self.term]
        row["foreground"]["pid"] = child
        row.update(status_ms=now - 120000, reported=False)
        with mock.patch.object(self.ctx.hc, "read", return_value="Ask Codex"):
            for reported in (False, True):
                row["reported"] = reported
                self.assertEqual(self.rotation.reconcile(), "starting")
                self.assertEqual(self.ctx.store.registration(self.slug), self.reg)
                self.assertFalse(self.ctx.store.all_events(self.slug))
            row["turn"] += 1
            self.assertEqual(self.rotation.reconcile(), "changed")
        self.assertEqual(self.ctx.store.registration(self.slug)["epoch"], 4)

    def test_old_seat_without_start_timestamp_waits_for_fresh_report(self):
        self.manager.rotate(self.repo, kind="codex")
        self.rotation.marker.unlink()
        child = os.getppid()
        write(self.files.seat_state, dict(read(self.files.seat_state), agent_pid=child, session_seq=2))
        row = self.ctx.hc.terminals[self.term]
        row["foreground"]["pid"] = child
        row["status_ms"] = int(self.ctx.clock.time() * 1000) - 1000
        self.assertEqual(self.rotation.reconcile(), "starting")
        self.ctx.clock.advance(1)
        self.assertEqual(self.rotation.reconcile(), "starting")
        row["status_ms"] = int(self.ctx.clock.time() * 1000)
        self.assertEqual(self.rotation.reconcile(), "changed")

    def test_unknown_status_never_retires_without_force(self):
        txn = self.queue()
        write(self.rotation.pending, dict(txn, worker_pid=self.pid))
        row = self.ctx.hc.terminals[self.term]
        for status, reported in (({}, False), ({"state": "idle"}, False), (None, True), ({"state": "blocked"}, True)):
            with self.subTest(status=status, reported=reported):
                write(self.rotation.pending, dict(txn, worker_pid=self.pid))
                row.update(status=status, reported=reported)
                with self.assertRaisesRegex(Refused, "deadline"):
                    self.rotation.retire(txn["rotation_id"], lambda _: [], 4, False, 1)
                self.stop.assert_not_called()
        write(self.rotation.pending, dict(txn, worker_pid=self.pid))
        row.update(status={}, reported=False)
        self.rotation.retire(txn["rotation_id"], lambda _: [], 4, True, 1)
        self.stop.assert_called_once_with(self.pid)

    def test_quiet_samples_must_be_consecutive_and_reported(self):
        txn = self.queue()
        write(self.rotation.pending, dict(txn, worker_pid=self.pid))
        live = self.ctx.hc.get_raw(self.term)
        observations = [live, dict(live, reported=False), live, live]
        with mock.patch.object(self.ctx.hc, "get_raw", side_effect=observations) as probe:
            self.rotation.retire(txn["rotation_id"], lambda _: [], 10, False, 1)
        self.assertEqual(probe.call_count, 4)
        self.stop.assert_called_once_with(self.pid)

    def test_legacy_managed_tui_rollback_restores_the_live_hosts_epoch_and_consumption(self):
        from pmlib.manager.foreground import ForegroundSeat

        pane = "w1:p1"
        self.ctx.tui = FakeTui(panes=[{"pane_id": pane, "workspace_id": "space-a"}],
                               sessions=[{"name": "session-a", "running": True}], current_session="session-a")
        original = self.ctx.store.change_registration(self.slug, lambda r: dict(
            r, runtime="tui", pane=pane, terminal="", workspace="space-a", session="session-a"))
        seat_ctx = make_ctx(self.repo.parent, pane=pane, workspace="space-a", tui=self.ctx.tui)
        host = ForegroundSeat(seat_ctx, self.slug, 3, lambda *_: {"action": "reply", "text": "received"})
        state = dict(read(self.files.seat_state), foreground_host=True, terminal=pane)
        write(self.files.seat_state, state)
        prev = dict(agent="codex", pane=pane, terminal=pane, at=self.ctx.clock.now(),
                    agent_session=original["agent_session"])
        changed = self.ctx.store.change_registration(self.slug, lambda r: dict(
            r, previous=prev, epoch=4, agent="agy", agent_session=None, retired_sessions=["session-a"],
            endpoint={"runtime": "tui", "terminal": pane, "epoch": 4, "agent_kind": "agy"}))
        tracker = TurnTracker(self.ctx, self.repo)
        env_id = tracker.send_user_message(msg_id="message-1", text="hello")["env_id"]
        write(self.rotation.marker, dict(argv=["agy"], kind="agy", previous=prev, created_ts=self.ctx.clock.time()))
        report = dict(pid=self.pid, agent_kind="codex", epoch=3, state="ready")
        path = self.files.root / "foreground-ready.json"
        write(path, report)
        self.assertEqual(self.rotation.reconcile(), "starting")
        self.ctx.clock.advance(86401)
        for mismatch in ({"pid": os.getppid()}, {"epoch": 4}, {"agent_kind": "agy"}, {"state": "starting"}):
            write(path, dict(report, **mismatch))
            self.assertEqual(self.rotation.reconcile(), "rotation_identity_unverified")
            self.assertEqual(self.ctx.store.registration(self.slug), changed)
            self.assertTrue(self.rotation.marker.exists())
        write(path, report)
        with mock.patch.object(self.ctx.tui, "socket_session", return_value="session-b"):
            self.assertEqual(self.rotation.reconcile(), "rotation_identity_unverified")
        self.assertEqual(self.rotation.reconcile(), "changed")
        reg = self.ctx.store.registration(self.slug)
        ep = reg["endpoint"]
        self.assertEqual((reg["agent"], ep["runtime"], ep["terminal"], ep["agent_kind"], ep["epoch"], ep["fg_pid"]),
                         ("codex", "tui", pane, "codex", 3, self.pid))
        self.assertTrue(host.current(reg))
        self.assertTrue(host.next())
        self.assertEqual(tracker.pm_mailbox.get(env_id).state, "answered")
        self.assertFalse(self.rotation.exists())

    def test_legacy_end_session_does_not_stop_unreported_foreground(self):
        self.ctx.hc.terminals[self.term].update(status={"state": "idle"}, reported=False)
        self.manager.end_session(self.term, repo_arg=self.repo, agent_pid=self.pid, timeout=12)
        self.stop.assert_not_called()

    def test_abort_startup_prevents_dying_screen_clear_commit_and_allows_fallback(self):
        txn = self.queue()
        self.rotation.marker.unlink()
        child = os.getppid()
        now_ms = int(self.ctx.clock.time() * 1000)
        write(self.files.seat_state, {"terminal": self.term, "agent_pid": child, "pid": 100,
                                      "session_seq": 2, "kind": "agy", "started_ms": now_ms, "base_turn": 3})
        row = self.ctx.hc.terminals[self.term]
        row["foreground"] = {"pid": child, "argv": ["agy"]}
        row["status"] = {"state": "blocked", "app": "agy"}
        row["status_ms"] = now_ms + 100

        # Seat times out after 60s and marks abort under rotation.lock BEFORE sending SIGTERM.
        self.assertTrue(self.rotation.abort_startup(txn["rotation_id"], child, "successor did not become ready within 60s"))
        pending_after_abort = read(self.rotation.pending)
        self.assertTrue(pending_after_abort.get("aborted"))
        self.assertEqual(pending_after_abort.get("aborted_pid"), child)
        self.assertIn("60s", pending_after_abort.get("failure", ""))

        # 56ms after SIGTERM: dying agy clears TUI screen and hc briefly reports idle/new turn while child is still alive.
        row["status"] = {"state": "idle", "app": "agy"}
        row["status_ms"] = now_ms + 200
        row["turn"] = 4
        with mock.patch.object(self.ctx.hc, "read", return_value=""):
            self.assertEqual(self.rotation.reconcile(), "rotation_identity_unverified")
            # Direct commit attempt must also refuse and never delete rotation-pending.json.
            self.assertFalse(self.rotation.commit(self.reg, read(self.rotation.pending), read(self.files.seat_state)))

        self.assertTrue(self.rotation.pending.exists())
        self.assertEqual(self.ctx.store.registration(self.slug), self.reg)

        # Seat then transitions to fallback (codex, session_seq=3), which clears abort state and commits cleanly.
        self.assertTrue(self.rotation.fallback({"rotation_id": txn["rotation_id"]}, "successor did not become ready within 60s", 3))
        fb_pending = read(self.rotation.pending)
        self.assertFalse(fb_pending.get("aborted"))
        self.assertNotIn("failure", fb_pending)
        self.assertEqual((fb_pending["kind"], fb_pending["fallback_seq"]), ("codex", 3))

        write(self.files.seat_state, {"terminal": self.term, "agent_pid": child, "pid": 100,
                                      "session_seq": 3, "kind": "codex", "started_ms": now_ms + 300, "base_turn": 4})
        row["foreground"] = {"pid": child, "argv": ["codex"]}
        row["status"] = {"state": "idle", "app": "codex"}
        row["status_ms"] = now_ms + 400
        row["turn"] = 5
        self.assertEqual(self.rotation.reconcile(), "changed")
        self.assertFalse(self.rotation.pending.exists())
        self.assertEqual(self.outcome(txn)["state"], "cancelled")
        self.assertEqual(self.ctx.store.registration(self.slug)["agent"], "codex")

    def test_same_engine_abort_never_commits_dying_successor_as_replacement(self):
        self.manager.rotate(self.repo, kind="codex")
        txn = read(self.rotation.pending)
        self.rotation.marker.unlink()
        child = os.getppid()
        now_ms = int(self.ctx.clock.time() * 1000)
        write(self.files.seat_state, {"terminal": self.term, "agent_pid": child, "pid": 100,
                                      "session_seq": 2, "kind": "codex", "started_ms": now_ms, "base_turn": 3})
        row = self.ctx.hc.terminals[self.term]
        row["foreground"] = {"pid": child, "argv": ["codex"]}
        row["status"] = {"state": "idle", "app": "codex"}
        row["status_ms"] = now_ms + 100
        row["turn"] = 4

        self.assertTrue(self.rotation.abort_startup(txn["rotation_id"], child, "successor did not become ready within 60s"))
        with mock.patch.object(self.ctx.hc, "read", return_value=""):
            self.assertEqual(self.rotation.reconcile(), "rotation_identity_unverified")
        self.assertTrue(self.rotation.pending.exists())
        self.assertEqual(self.ctx.store.registration(self.slug), self.reg)

    def test_commit_refuses_dead_or_zombie_target_process(self):
        txn = self.queue()
        self.rotation.marker.unlink()
        child = os.getppid()
        seat = {"terminal": self.term, "agent_pid": child, "pid": 100, "session_seq": 2, "kind": "agy"}
        write(self.files.seat_state, seat)

        with mock.patch("pmlib.osutil.pid_alive", return_value=False):
            self.assertFalse(self.rotation.commit(self.reg, txn, seat))
        self.assertTrue(self.rotation.pending.exists())
        self.assertEqual(self.ctx.store.registration(self.slug), self.reg)

        with mock.patch("pmlib.project.rotation.pid_is_zombie", return_value=True):
            self.assertFalse(self.rotation.commit(self.reg, txn, seat))
        self.assertTrue(self.rotation.pending.exists())
        self.assertEqual(self.ctx.store.registration(self.slug), self.reg)

    def test_abort_startup_returns_false_after_commit_so_seat_does_not_kill_live_pm(self):
        txn = self.queue()
        self.rotation.marker.unlink()
        child = os.getppid()
        now_ms = int(self.ctx.clock.time() * 1000)
        write(self.files.seat_state, {"terminal": self.term, "agent_pid": child, "pid": 100,
                                      "session_seq": 2, "kind": "agy", "started_ms": now_ms, "base_turn": 3})
        row = self.ctx.hc.terminals[self.term]
        row["foreground"] = {"pid": child, "argv": ["agy"]}
        row["status"] = {"state": "idle", "app": "agy"}
        row["status_ms"] = now_ms + 100
        row["turn"] = 4
        self.assertEqual(self.rotation.reconcile(), "changed")
        self.assertFalse(self.rotation.pending.exists())
        self.assertFalse(self.rotation.abort_startup(txn["rotation_id"], child, "timeout"))

    def test_seat_timeout_marks_abort_before_sigterm_and_falls_back_despite_dying_screen_clear(self):
        """End-to-end ManagerSessions.seat race test: SIGTERM causes dying agy to clear screen and
        exit 0 while a concurrent deliverer reconciles; seat must NOT misclassify started=True or go offline."""
        self.ctx.store.change_registration(self.slug, lambda r: dict(r, name="pm-project-a"))
        self.reg = self.ctx.store.registration(self.slug)
        txn = self.queue()
        self.ctx.hc_terminal = self.term
        self.ctx.pane = "hc:" + self.term
        self.files.seat_state.unlink(missing_ok=True)
        row = self.ctx.hc.terminals[self.term]

        spawned_kinds: list[str] = []
        stop_saw_aborted: list[bool] = []
        race_reconcile_results: list[str] = []

        class _FakeProc:
            def __init__(self, pid: int, *, exit_immediately: bool = False, exit_after_polls: int | None = None) -> None:
                self.pid = pid
                self._rc: int | None = 0 if exit_immediately else None
                self._polls = 0
                self._exit_after_polls = exit_after_polls

            def poll(self) -> int | None:
                self._polls += 1
                if self._rc is None and self._exit_after_polls is not None and self._polls > self._exit_after_polls:
                    self._rc = 0
                return self._rc

            def wait(self) -> int:
                if self._rc is None:
                    self._rc = 0
                return self._rc

        proc_by_pid: dict[int, _FakeProc] = {}
        child_pid = os.getppid()

        def _fake_spawn(argv, cwd, env, win_job=None):
            idx = len(spawned_kinds)
            kind = self.ctx.agents.kind_from_argv(argv) or (argv[0] if argv else "")
            spawned_kinds.append(kind)
            if idx == 0:
                # Outgoing codex session exits immediately after we re-write pending/marker for the seat's rotation.
                p = _FakeProc(self.pid, exit_immediately=True)
                write(self.rotation.marker, txn)
                write(self.rotation.pending, dict(txn, seat_pid=os.getpid(), outgoing_pid=self.pid, session_seq=1))
                proc_by_pid[p.pid] = p
                return p
            if idx == 1:
                # Rotated-in agy successor stays blocked on Trust dialog until timed out.
                p = _FakeProc(child_pid, exit_immediately=False)
                row["foreground"] = {"pid": child_pid, "argv": ["agy"]}
                row["status"] = {"state": "blocked", "app": "agy"}
                row["screen"] = "Accessing workspace:\n/tmp/x\nDo you trust the contents of this project?\n"
                proc_by_pid[p.pid] = p
                return p
            # Fallback codex session starts healthy, commits via reconcile, then exits cleanly.
            p = _FakeProc(child_pid, exit_after_polls=2)
            row["foreground"] = {"pid": child_pid, "argv": ["codex"]}
            row["status"] = {"state": "idle", "app": "codex"}
            row["status_ms"] = int(self.ctx.clock.time() * 1000) + 100
            row["turn"] = row.get("turn", 3) + 1
            row["screen"] = ""
            proc_by_pid[p.pid] = p
            return p

        def _racing_stop(pid: int) -> None:
            # Verify abort was ALREADY written before SIGTERM!
            cur_pending = read(self.rotation.pending)
            stop_saw_aborted.append(bool(cur_pending.get("aborted") and cur_pending.get("failure")))
            # Simulate dying agy clearing TUI screen 56ms after SIGTERM + concurrent deliverer reconcile!
            row["status"] = {"state": "idle", "app": "agy"}
            row["status_ms"] = int(self.ctx.clock.time() * 1000) + 50
            row["turn"] = row.get("turn", 3) + 1
            row["screen"] = ""
            race_reconcile_results.append(self.rotation.reconcile())
            # Dying agy exits with code 0 (exactly as in #776!).
            if pid in proc_by_pid:
                proc_by_pid[pid]._rc = 0

        self.stop.side_effect = _racing_stop
        with mock.patch("pmlib.manager.service._spawn_seat_child", side_effect=_fake_spawn), \
                mock.patch("pmlib.manager.service._seat_prompt_sender"):
            self.manager.seat(self.repo, ["codex"], slug=self.slug, kind="codex")

        # 1. abort_startup ran under lock BEFORE stop_pid_group sent SIGTERM.
        self.assertEqual(stop_saw_aborted, [True])
        # 2. Concurrent reconcile during dying screen-clear did NOT commit!
        self.assertEqual(race_reconcile_results, ["rotation_identity_unverified"])
        # 3. Seat did NOT treat started=True / exit offline; it fell back to codex!
        self.assertEqual(spawned_kinds, ["codex", "agy", "codex"])
        self.assertEqual(self.ctx.store.registration(self.slug)["agent"], "codex")
        self.assertFalse(self.rotation.pending.exists())
