"""Tests for strict by-slug seat/rotation/start/switch resolution when a registered subdirectory resides
inside an enclosing Git repository (`parent-repo` + `parent-repo/child-proj`).

All tests run in isolated temporary directories with real `git init` parent repositories.
"""
from __future__ import annotations

import contextlib
import json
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
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from pmlib.caller import Caller  # noqa: E402
from pmlib.context import StdOutput, SystemClock  # noqa: E402
from pmlib.errors import Refused  # noqa: E402
from pmlib.gitrepo import GitRepo  # noqa: E402
from pmlib.manager.operation_worker import SeatBackend  # noqa: E402
from pmlib.manager.seat import (  # noqa: E402
    in_seat,
    next_session_ready,
    read_seat_state,
    seat_alive,
    seat_project_files,
    seat_running,
    write_seat_state,
)
from pmlib.manager.service import ManagerSessions  # noqa: E402
from pmlib.project import dormancy as dormancy_mod  # noqa: E402
from pmlib.project.operations import seat_snapshot  # noqa: E402
from pmlib.project.project import ProjectRegistry  # noqa: E402
from pmlib.project.rotation import Rotation  # noqa: E402
from pmlib.project.services import Services, process_started  # noqa: E402
from pmlib.project.timers import Timers  # noqa: E402
from pmlib.store import lock_file, unlock_file  # noqa: E402
from pmlib.views.state import dash_state  # noqa: E402
from tests.fakes import FakeHc, make_ctx, run_main  # noqa: E402


SLEEP_AGENT = textwrap.dedent("""
    import json, os, sys, time
    from pathlib import Path
    log = Path(sys.argv[1])
    with open(log, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"pid": os.getpid(), "cwd": os.getcwd()}) + "\\n")
    time.sleep(300)
""")


def _wait_until(pred, timeout: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(0.05)
    return False


def _init_git_repo(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    env = {
        **os.environ,
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_AUTHOR_NAME": "test",
        "GIT_AUTHOR_EMAIL": "test@example.invalid",
        "GIT_COMMITTER_NAME": "test",
        "GIT_COMMITTER_EMAIL": "test@example.invalid",
    }
    for key in ("GIT_DIR", "GIT_WORK_TREE", "GIT_COMMON_DIR", "GIT_INDEX_FILE"):
        env.pop(key, None)
    subprocess.run(["git", "init", "-q", str(path)], check=True, env=env, stdin=subprocess.DEVNULL)


class _HeldSeatLock:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.fh = open(path, "a+")
        lock_file(self.fh)

    def release(self) -> None:
        if self.fh and not self.fh.closed:
            with contextlib.suppress(OSError):
                unlock_file(self.fh)
            self.fh.close()


class SubfolderSeatResolveBySlugTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="seat-resolve-slug-")
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name).resolve()
        self.home_dir = self.base / "home"
        self.home_dir.mkdir()
        self.parent_dir = self.base / "parent-repo"
        _init_git_repo(self.parent_dir)
        self.child_dir = self.parent_dir / "child-proj"
        self.child_dir.mkdir()
        self.parent_s = str(self.parent_dir.resolve())
        self.child_s = str(self.child_dir.resolve())
        self.git = GitRepo(worktree_base=self.base / "worktrees")
        # Sanity check: real git sees child-proj as inside parent-repo.
        self.assertEqual(self.git.project_root(self.child_s), self.parent_s)

    def _ctx(self, *, pane: str = "", hc: FakeHc | None = None, clock=None):
        c = make_ctx(
            self.home_dir,
            pane=pane,
            hc=hc or FakeHc(),
            git=self.git,
            clock=clock or SystemClock(),
            out=StdOutput(),
        )
        c.caller = Caller(c)
        return c

    def _register(
        self,
        ctx,
        slug: str,
        repo: str,
        terminal: str,
        *,
        agent: str = "claude",
        seat: bool = True,
        epoch: int = 1,
        with_folders: bool = False,
    ) -> dict:
        rec = {
            "slug": slug,
            "name": f"pm-{slug}",
            "project": slug,
            "display_name": slug,
            "repo": repo,
            "runtime": "hc",
            "pane": f"hc:{terminal}",
            "terminal": terminal,
            "agent": agent,
            "seat": seat,
            "epoch": epoch,
        }
        if with_folders:
            rec["folders"] = [{"path": repo, "alias": Path(repo).name, "git": repo == self.parent_s}]
        ctx.store.change_registration(slug, lambda _: rec)
        return rec

    def _stop_seat_thread(self, ctx, slug: str, repo: str, thread: threading.Thread) -> None:
        if not thread.is_alive():
            return
        for _ in range(3):
            st = read_seat_state(repo, slug=slug, ctx=ctx)
            pid = st.get("agent_pid")
            if isinstance(pid, int) and pid > 0:
                with contextlib.suppress(OSError):
                    os.killpg(pid, signal.SIGKILL)
            thread.join(timeout=5)
            if not thread.is_alive():
                break

    def test_parent_and_child_live_seats_coexist_with_isolated_lock_and_seat_json(self) -> None:
        agent_py = self.base / "sleep_agent.py"
        agent_py.write_text(SLEEP_AGENT, encoding="utf-8")
        parent_log = self.base / "parent.log"
        child_log = self.base / "child.log"

        hc = FakeHc(terminals={
            "t-parent": {"state": "live", "labels": {"pm": "parent-repo", "pm.seat": "1"}, "status": {"state": "idle"}},
            "t-child": {"state": "live", "labels": {"pm": "child-proj", "pm.seat": "1"}, "status": {"state": "idle"}},
        })
        ctx = self._ctx(hc=hc)
        parent_rec = self._register(ctx, "parent-repo", self.parent_s, "t-parent", agent="codex", seat=True)
        child_rec = self._register(ctx, "child-proj", self.child_s, "t-child", agent="claude", seat=True)

        parent_errors: list[BaseException] = []
        child_errors: list[BaseException] = []

        def run_parent() -> None:
            try:
                p_ctx = self._ctx(pane="hc:t-parent", hc=hc)
                ManagerSessions(p_ctx).seat(
                    self.parent_s,
                    ["--", sys.executable, str(agent_py), str(parent_log)],
                    slug="parent-repo",
                    kind="codex",
                    no_shell=True,
                )
            except BaseException as exc:  # noqa: BLE001
                parent_errors.append(exc)

        def run_child() -> None:
            try:
                c_ctx = self._ctx(pane="hc:t-child", hc=hc)
                ManagerSessions(c_ctx).seat(
                    self.child_s,
                    ["--", sys.executable, str(agent_py), str(child_log)],
                    slug="child-proj",
                    kind="claude",
                    no_shell=True,
                )
            except BaseException as exc:  # noqa: BLE001
                child_errors.append(exc)

        t_parent = threading.Thread(target=run_parent, daemon=True)
        t_parent.start()
        self.addCleanup(self._stop_seat_thread, ctx, "parent-repo", self.parent_s, t_parent)
        self.assertTrue(_wait_until(lambda: bool(read_seat_state(self.parent_s, slug="parent-repo", ctx=ctx).get("agent_pid"))))

        t_child = threading.Thread(target=run_child, daemon=True)
        t_child.start()
        self.addCleanup(self._stop_seat_thread, ctx, "child-proj", self.child_s, t_child)
        self.assertTrue(_wait_until(lambda: bool(read_seat_state(self.child_s, slug="child-proj", ctx=ctx).get("agent_pid"))))

        self.assertEqual(parent_errors, [])
        self.assertEqual(child_errors, [])

        parent_seat_file = ctx.home.project("parent-repo").seat_state
        child_seat_file = ctx.home.project("child-proj").seat_state
        self.assertTrue(parent_seat_file.is_file())
        self.assertTrue(child_seat_file.is_file())

        parent_seat = json.loads(parent_seat_file.read_text(encoding="utf-8"))
        child_seat = json.loads(child_seat_file.read_text(encoding="utf-8"))
        self.assertEqual(parent_seat["terminal"], "t-parent")
        self.assertEqual(parent_seat["kind"], "codex")
        self.assertEqual(child_seat["terminal"], "t-child")
        self.assertEqual(child_seat["kind"], "claude")
        self.assertNotEqual(parent_seat["agent_pid"], child_seat["agent_pid"])

        # Reading by child directory path (without explicit slug) and by seat_snapshot must hit child-proj, never parent-repo.
        self.assertEqual(read_seat_state(self.child_s, ctx=ctx)["terminal"], "t-child")
        self.assertEqual(seat_snapshot(ctx, "child-proj", child_rec)["terminal"], "t-child")
        self.assertEqual(seat_snapshot(ctx, "parent-repo", parent_rec)["terminal"], "t-parent")
        self.assertTrue(seat_running(self.child_s, slug="child-proj", ctx=ctx))
        self.assertTrue(seat_alive(self.child_s, child_rec, ctx=ctx))

        # Child agent launched in child-proj cwd, not parent-repo.
        self.assertTrue(_wait_until(lambda: child_log.exists() and child_log.read_bytes().endswith(b"\n")))
        child_entry = json.loads(child_log.read_text(encoding="utf-8").splitlines()[0])
        self.assertEqual(str(Path(child_entry["cwd"]).resolve()), self.child_s)

        # Stopping child seat removes only child seat.json; parent seat stays alive and untouched.
        self._stop_seat_thread(ctx, "child-proj", self.child_s, t_child)
        self.assertFalse(child_seat_file.exists())
        self.assertFalse(seat_running(self.child_s, slug="child-proj", ctx=ctx))
        self.assertTrue(parent_seat_file.is_file())
        self.assertTrue(seat_running(self.parent_s, slug="parent-repo", ctx=ctx))
        self.assertEqual(read_seat_state(self.parent_s, ctx=ctx)["terminal"], "t-parent")

    def test_start_child_under_active_parent_repo_never_collides_and_passes_slug(self) -> None:
        hc = FakeHc(terminals={
            "t-parent": {"state": "live", "labels": {"pm": "parent-repo", "pm.seat": "1"}, "status": {"state": "idle"}},
        })
        ctx = self._ctx(hc=hc)
        ctx.seat_alive = lambda repo, rec, term=None: seat_alive(repo, rec, term, ctx=ctx)
        self._register(ctx, "parent-repo", self.parent_s, "t-parent", agent="codex", seat=True)
        parent_lock = _HeldSeatLock(ctx.home.project("parent-repo").seat_lock)
        self.addCleanup(parent_lock.release)
        write_seat_state(self.parent_s, {"pid": os.getpid(), "terminal": "t-parent", "agent_pid": 9001, "kind": "codex"},
                         slug="parent-repo", ctx=ctx)

        svc = ManagerSessions(ctx)

        # 1) Create child-proj via --folder while parent-repo PM is live and holds seat.lock.
        started = svc.start(folders=[self.child_dir], kind="claude", no_app_space=True)
        self.assertEqual(started.slug, "child-proj")
        self.assertNotEqual(started.terminal, "t-parent")
        child_reg = ctx.store.registration("child-proj")
        self.assertEqual(child_reg["repo"], self.child_s)
        child_term = hc.terminals[started.terminal]
        self.assertEqual(child_term["cwd"], self.child_s)
        self.assertEqual(child_term["labels"]["pm"], "child-proj")
        argv = child_term["argv"]
        self.assertIn("--slug", argv)
        self.assertEqual(argv[argv.index("--slug") + 1], "child-proj")
        self.assertEqual(argv[argv.index("--repo") + 1], self.child_s)

        # Duplicate start on child-proj refuses against child's terminal, not parent's.
        with self.assertRaisesRegex(Refused, started.terminal):
            svc.start(folders=[self.child_dir], kind="claude", no_app_space=True)

        # 2) Start another child via --repo + explicit --slug custom slug.
        nested_dir = self.parent_dir / "nested-dir"
        nested_dir.mkdir()
        nested_s = str(nested_dir.resolve())
        started_custom = svc.start(nested_dir, slug="child-custom", kind="codex", no_app_space=True)
        self.assertEqual(started_custom.slug, "child-custom")
        self.assertEqual(ctx.store.registration("child-custom")["repo"], nested_s)
        custom_argv = hc.terminals[started_custom.terminal]["argv"]
        self.assertEqual(custom_argv[custom_argv.index("--slug") + 1], "child-custom")
        self.assertEqual(custom_argv[custom_argv.index("--repo") + 1], nested_s)

        # 3) After child-proj goes offline, restarting via `--repo <child_dir>` (without --slug) revives child-proj
        # without colliding with parent-repo's live seat.
        hc.terminals[started.terminal]["state"] = "finished"
        restarted = svc.start(self.child_dir, kind="agy", no_app_space=True)
        self.assertEqual(restarted.slug, "child-proj")
        self.assertEqual(ctx.store.registration("child-proj")["repo"], self.child_s)
        self.assertEqual(ctx.store.registration("child-proj")["agent"], "agy")
        restart_argv = hc.terminals[restarted.terminal]["argv"]
        self.assertEqual(restart_argv[restart_argv.index("--slug") + 1], "child-proj")
        self.assertEqual(restart_argv[restart_argv.index("--repo") + 1], self.child_s)

        # Parent seat state was never altered.
        self.assertEqual(read_seat_state(self.parent_s, slug="parent-repo", ctx=ctx)["terminal"], "t-parent")

    def test_rotate_child_in_seat_by_path_and_by_slug_isolates_from_parent(self) -> None:
        hc = FakeHc(terminals={
            "t-parent": {
                "state": "live",
                "labels": {"pm": "parent-repo", "pm.seat": "1"},
                "foreground": {"argv": ["codex"], "pid": os.getpid()},
                "status": {"state": "idle"},
            },
            "t-child": {
                "state": "live",
                "labels": {"pm": "child-proj", "pm.seat": "1"},
                "foreground": {"argv": ["claude"], "pid": os.getpid()},
                "status": {"state": "idle"},
            },
        })
        ctx = self._ctx(hc=hc)
        ctx.seat_alive = lambda repo, rec, term=None: seat_alive(repo, rec, term, ctx=ctx)
        self._register(ctx, "parent-repo", self.parent_s, "t-parent", agent="codex", seat=True)
        self._register(ctx, "child-proj", self.child_s, "t-child", agent="claude", seat=True)

        parent_lock = _HeldSeatLock(ctx.home.project("parent-repo").seat_lock)
        child_lock = _HeldSeatLock(ctx.home.project("child-proj").seat_lock)
        self.addCleanup(parent_lock.release)
        self.addCleanup(child_lock.release)

        write_seat_state(self.parent_s, {
            "pid": os.getpid(), "terminal": "t-parent", "agent_pid": os.getpid(), "kind": "codex", "session_seq": 1,
        }, slug="parent-repo", ctx=ctx)
        write_seat_state(self.child_s, {
            "pid": os.getpid(), "terminal": "t-child", "agent_pid": os.getpid(), "kind": "claude", "session_seq": 1,
        }, slug="child-proj", ctx=ctx)

        svc = ManagerSessions(ctx)
        res = svc.rotate(self.child_s, kind="codex", reason="switch child")
        self.assertEqual(res.mode, "seat")

        child_files = ctx.home.project("child-proj")
        parent_files = ctx.home.project("parent-repo")
        self.assertTrue(child_files.next_session.is_file())
        self.assertTrue((child_files.root / "rotation-pending.json").is_file())
        self.assertFalse(parent_files.next_session.exists())
        self.assertFalse((parent_files.root / "rotation-pending.json").exists())
        self.assertTrue(next_session_ready(self.child_s, slug="child-proj", ctx=ctx))
        self.assertFalse(next_session_ready(self.parent_s, slug="parent-repo", ctx=ctx))

        spec = json.loads(child_files.next_session.read_text(encoding="utf-8"))
        self.assertEqual(spec["project"], "child-proj")
        self.assertEqual(spec["kind"], "codex")
        self.assertEqual(spec["previous"]["terminal"], "t-child")

        # Clean child pending rotation and test rotating by bare slug even when cwd is parent-repo (which contains child-proj/).
        child_files.next_session.unlink()
        (child_files.root / "rotation-pending.json").unlink()
        old_cwd = os.getcwd()
        os.chdir(self.parent_s)
        try:
            res2 = svc.rotate("child-proj", kind="agy", reason="switch by slug from parent cwd")
        finally:
            os.chdir(old_cwd)
        self.assertEqual(res2.mode, "seat")
        self.assertTrue(child_files.next_session.is_file())
        self.assertFalse(parent_files.next_session.exists())
        self.assertEqual(json.loads(child_files.next_session.read_text(encoding="utf-8"))["kind"], "agy")
        self.assertEqual(json.loads(parent_files.seat_state.read_text(encoding="utf-8"))["terminal"], "t-parent")

    def test_legacy_to_seat_rotate_passes_slug_and_avoids_parent_seat(self) -> None:
        hc = FakeHc(terminals={
            "t-parent": {
                "state": "live",
                "labels": {"pm": "parent-repo", "pm.seat": "1"},
                "foreground": {"argv": ["codex"], "pid": os.getpid()},
                "status": {"state": "idle"},
            },
            "t-child-legacy": {
                "state": "live",
                "labels": {"pm": "child-proj"},
                "foreground": {"argv": ["codex"], "pid": os.getpid()},
                "status": {"state": "idle"},
            },
        })
        ctx = self._ctx(hc=hc)
        ctx.seat_alive = lambda repo, rec, term=None: seat_alive(repo, rec, term, ctx=ctx)
        self._register(ctx, "parent-repo", self.parent_s, "t-parent", agent="codex", seat=True)
        self._register(ctx, "child-proj", self.child_s, "t-child-legacy", agent="codex", seat=False)

        parent_lock = _HeldSeatLock(ctx.home.project("parent-repo").seat_lock)
        self.addCleanup(parent_lock.release)
        write_seat_state(self.parent_s, {
            "pid": os.getpid(), "terminal": "t-parent", "agent_pid": os.getpid(), "kind": "codex", "session_seq": 1,
        }, slug="parent-repo", ctx=ctx)

        orig_run = hc.run

        def fake_run(argv, **kwargs):
            created = orig_run(argv, **kwargs)
            addr = created["address"]
            # Simulate the spawned seat writing projects/child-proj/seat.json and reporting ready.
            self.assertIn("--slug", argv)
            self.assertEqual(argv[argv.index("--slug") + 1], "child-proj")
            self.assertEqual(argv[argv.index("--repo") + 1], self.child_s)
            hc.terminals[addr].update({
                "state": "live",
                "foreground": {"argv": ["claude"], "pid": os.getpid()},
                "status": {"state": "idle", "app": "claude"},
                "status_ms": int(time.time() * 1000) + 1000,
                "labels": {"pm": "child-proj", "pm.seat": "1"},
            })
            write_seat_state(self.child_s, {
                "pid": os.getpid(), "terminal": addr, "agent_pid": os.getpid(),
                "kind": "claude", "started_ms": 1, "session_seq": 1,
            }, slug="child-proj", ctx=ctx)
            return created

        hc.run = fake_run  # type: ignore[method-assign]
        res = ManagerSessions(ctx).rotate(self.child_s, kind="claude", reason="migrate child to seat")
        self.assertEqual(res.mode, "legacy_to_seat")
        self.assertTrue(ctx.home.project("child-proj").seat_state.is_file())
        new_child_reg = ctx.store.registration("child-proj")
        self.assertTrue(new_child_reg["seat"])
        self.assertEqual(new_child_reg["agent"], "claude")
        self.assertEqual(json.loads(ctx.home.project("parent-repo").seat_state.read_text(encoding="utf-8"))["terminal"], "t-parent")

    def test_switch_pm_set_agent_and_project_commands_target_child_slug(self) -> None:
        nested_dir = self.parent_dir / "nested-dir"
        nested_dir.mkdir()
        nested_s = str(nested_dir.resolve())

        hc = FakeHc(terminals={
            "t-parent": {
                "state": "live",
                "labels": {"pm": "parent-repo", "pm.seat": "1"},
                "foreground": {"argv": ["codex"], "pid": os.getpid()},
                "status": {"state": "idle"},
            },
            "t-child": {
                "state": "live",
                "labels": {"pm": "child-custom", "pm.seat": "1"},
                "foreground": {"argv": ["claude"], "pid": os.getpid()},
                "status": {"state": "idle"},
            },
        })
        ctx = self._ctx(hc=hc)
        ctx.seat_alive = lambda repo, rec, term=None: seat_alive(repo, rec, term, ctx=ctx)
        self._register(ctx, "parent-repo", self.parent_s, "t-parent", agent="codex", seat=True)
        child_rec = self._register(ctx, "child-custom", nested_s, "t-child", agent="claude", seat=True, with_folders=True)

        parent_lock = _HeldSeatLock(ctx.home.project("parent-repo").seat_lock)
        child_lock = _HeldSeatLock(ctx.home.project("child-custom").seat_lock)
        self.addCleanup(parent_lock.release)
        self.addCleanup(child_lock.release)

        write_seat_state(self.parent_s, {
            "pid": os.getpid(), "terminal": "t-parent", "agent_pid": os.getpid(), "kind": "codex", "session_seq": 1,
        }, slug="parent-repo", ctx=ctx)
        write_seat_state(nested_s, {
            "pid": os.getpid(), "terminal": "t-child", "agent_pid": os.getpid(), "kind": "claude", "session_seq": 1,
        }, slug="child-custom", ctx=ctx)

        # Verify strict by-slug paths across seat_project_files, Rotation, Dormancy, and ProjectRegistry.
        self.assertEqual(seat_project_files(nested_s, ctx=ctx).root, ctx.home.project("child-custom").root)
        self.assertEqual(Rotation(ctx, "child-custom", nested_s).files.root, ctx.home.project("child-custom").root)
        self.assertEqual(dormancy_mod.for_registration(ctx, "child-custom", child_rec).seat_root,
                         ctx.home.project("child-custom").root)
        self.assertTrue(in_seat(nested_s, child_rec, hc.terminals["t-child"], slug="child-custom", ctx=ctx))

        reg = ProjectRegistry(ctx)
        self.assertEqual(reg.resolve_project_slug(nested_s), "child-custom")
        self.assertEqual(reg.project_root_for(nested_s), nested_s)
        deep_sub = nested_dir / "sub" / "leaf"
        deep_sub.mkdir(parents=True)
        self.assertEqual(reg.project_root_for(str(deep_sub)), nested_s)
        unreg_sub = self.parent_dir / "unregistered-sub"
        unreg_sub.mkdir()
        self.assertEqual(reg.project_root_for(str(unreg_sub)), self.parent_s)

        # SeatBackend (`pm.set_agent` switch executor) observes and switches `child-custom` without colliding with parent.
        backend = SeatBackend(ctx)
        target = {"machine": "local", "project": "child-custom"}
        before = backend.observe(target)
        self.assertEqual(before["project"], "child-custom")
        self.assertEqual(before["terminal"], "t-child")
        self.assertTrue(before["ready"])

        plan = backend.plan({"agent_kind": "agy"}, before)
        backend.change(target, plan, before)

        child_files = ctx.home.project("child-custom")
        parent_files = ctx.home.project("parent-repo")
        self.assertTrue(child_files.next_session.is_file())
        self.assertEqual(json.loads(child_files.next_session.read_text(encoding="utf-8"))["kind"], "agy")
        self.assertFalse(parent_files.next_session.exists())
        self.assertFalse(ctx.home.project("nested-dir").seat_state.exists())

        # `pm.py project events <child_dir>` reads child-custom's conversation, never parent-repo's.
        ctx.store.append_event("parent-repo", {"type": "user", "at": "2026-12-05 10:00:00", "text": "parent-only-msg"})
        ctx.store.append_event("child-custom", {"type": "user", "at": "2026-12-05 10:00:01", "text": "child-only-msg"})
        code, out, err = run_main(ctx, "project", "events", nested_s)
        self.assertEqual(code, 0, err)
        ev_texts = [ev.get("text") for ev in json.loads(out).get("events", [])]
        self.assertIn("child-only-msg", ev_texts)
        self.assertNotIn("parent-only-msg", ev_texts)

        # `pm.py project submit <child_dir>` writes operation journal under projects/child-custom/, not parent-repo.
        submit_intent = json.dumps({
            "action": "submit",
            "operation": "pm.set_agent",
            "target": {"machine": "local", "project": "child-custom"},
            "desired": {"agent_kind": "codex"},
        })
        s_code, s_out, s_err = run_main(ctx, "project", "submit", nested_s, "--msg-id", "m-sub-1", "--intent", submit_intent)
        self.assertEqual(s_code, 0, s_err)
        self.assertEqual(json.loads(s_out)["target"]["project"], "child-custom")
        self.assertTrue((child_files.root / "operations.sqlite3").is_file())
        self.assertFalse((parent_files.root / "operations.sqlite3").exists())

        # `dash_state` reports both parent-repo and child-custom as live independently.
        state = dash_state(ctx)
        by_slug = {p.get("slug") or p.get("project"): p for p in state["pms"]}
        self.assertEqual(by_slug["parent-repo"]["status"], "idle")
        self.assertEqual(by_slug["child-custom"]["status"], "idle")

    def test_linked_worktree_registered_child_rotate_from_src_writes_child_not_parent(self) -> None:
        # Commit once in parent-repo so we can create a real linked git worktree.
        git_env = {
            **os.environ,
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_AUTHOR_NAME": "test",
            "GIT_AUTHOR_EMAIL": "test@example.invalid",
            "GIT_COMMITTER_NAME": "test",
            "GIT_COMMITTER_EMAIL": "test@example.invalid",
        }
        for key in ("GIT_DIR", "GIT_WORK_TREE", "GIT_COMMON_DIR", "GIT_INDEX_FILE"):
            git_env.pop(key, None)
        (self.parent_dir / "README.md").write_text("parent\n", encoding="utf-8")
        subprocess.run(["git", "-C", self.parent_s, "add", "README.md"], check=True, env=git_env, stdin=subprocess.DEVNULL)
        subprocess.run(["git", "-C", self.parent_s, "commit", "-q", "-m", "init"], check=True, env=git_env, stdin=subprocess.DEVNULL)

        wt_dir = self.base / "wt-feature"
        subprocess.run(["git", "-C", self.parent_s, "worktree", "add", "-q", "-b", "feat-wt", str(wt_dir)],
                       check=True, env=git_env, stdin=subprocess.DEVNULL)
        wt_child = wt_dir / "child-proj"
        wt_child_src = wt_child / "src"
        wt_child_src.mkdir(parents=True)
        wt_child_s = str(wt_child.resolve())

        unreg_wt = self.base / "wt-unregistered"
        subprocess.run(["git", "-C", self.parent_s, "worktree", "add", "-q", "-b", "feat-unreg", str(unreg_wt)],
                       check=True, env=git_env, stdin=subprocess.DEVNULL)
        (unreg_wt / "src").mkdir()

        # Real git maps both linked worktrees back to parent-repo.
        self.assertEqual(self.git.project_root(str(wt_child_src)), self.parent_s)
        self.assertEqual(self.git.project_root(str(unreg_wt / "src")), self.parent_s)

        hc = FakeHc(terminals={
            "t-parent": {
                "state": "live",
                "labels": {"pm": "parent-repo", "pm.seat": "1"},
                "foreground": {"argv": ["codex"], "pid": os.getpid()},
                "status": {"state": "idle"},
            },
            "t-wt-child": {
                "state": "live",
                "labels": {"pm": "child-wt", "pm.seat": "1"},
                "foreground": {"argv": ["claude"], "pid": os.getpid()},
                "status": {"state": "idle"},
            },
        })
        ctx = self._ctx(hc=hc)
        ctx.seat_alive = lambda repo, rec, term=None: seat_alive(repo, rec, term, ctx=ctx)
        self._register(ctx, "parent-repo", self.parent_s, "t-parent", agent="codex", seat=True)
        self._register(ctx, "child-wt", wt_child_s, "t-wt-child", agent="claude", seat=True, with_folders=True)

        parent_lock = _HeldSeatLock(ctx.home.project("parent-repo").seat_lock)
        wt_lock = _HeldSeatLock(ctx.home.project("child-wt").seat_lock)
        self.addCleanup(parent_lock.release)
        self.addCleanup(wt_lock.release)
        write_seat_state(self.parent_s, {
            "pid": os.getpid(), "terminal": "t-parent", "agent_pid": os.getpid(), "kind": "codex", "session_seq": 1,
        }, slug="parent-repo", ctx=ctx)
        write_seat_state(wt_child_s, {
            "pid": os.getpid(), "terminal": "t-wt-child", "agent_pid": os.getpid(), "kind": "claude", "session_seq": 1,
        }, slug="child-wt", ctx=ctx)

        reg = ProjectRegistry(ctx)
        self.assertEqual(reg.project_root_for(str(wt_child_src)), wt_child_s)
        self.assertEqual(reg.project_root_for(str(unreg_wt / "src")), self.parent_s)

        # Running rotate from src/ inside the registered linked-worktree child must target child-wt, not parent-repo.
        res = ManagerSessions(ctx).rotate(str(wt_child_src), kind="codex", reason="rotate from wt src")
        self.assertEqual(res.mode, "seat")
        self.assertTrue(ctx.home.project("child-wt").next_session.is_file())
        self.assertTrue((ctx.home.project("child-wt").root / "rotation-pending.json").is_file())
        self.assertFalse(ctx.home.project("parent-repo").next_session.exists())
        self.assertFalse((ctx.home.project("parent-repo").root / "rotation-pending.json").exists())

    def test_legacy_seat_upgrade_blocks_duplicate_start_without_parent_collision(self) -> None:
        nested_dir = self.parent_dir / "nested-dir"
        nested_dir.mkdir()
        nested_s = str(nested_dir.resolve())

        hc = FakeHc(terminals={
            "t-parent": {
                "state": "live",
                "labels": {"pm": "parent-repo", "pm.seat": "1"},
                "foreground": {"argv": ["codex"], "pid": os.getpid()},
                "status": {"state": "idle"},
            },
            "t-legacy-custom": {
                "state": "live",
                "labels": {"pm": "child-custom", "pm.seat": "1"},
                "foreground": {"argv": ["claude"], "pid": os.getpid()},
                "status": {"state": "idle"},
            },
            "t-child-dead": {
                "state": "live",
                "labels": {"pm": "child-proj", "pm.seat": "1"},
                "status": {"state": "idle"},
            },
        })
        ctx = self._ctx(hc=hc)
        ctx.seat_alive = lambda repo, rec, term=None: seat_alive(repo, rec, term, ctx=ctx)
        self._register(ctx, "parent-repo", self.parent_s, "t-parent", agent="codex", seat=True)
        custom_rec = self._register(ctx, "child-custom", nested_s, "t-legacy-custom", agent="claude", seat=True)
        child_rec = self._register(ctx, "child-proj", self.child_s, "t-child-dead", agent="claude", seat=True)

        # Parent holds projects/parent-repo/seat.lock; pre-upgrade child-custom holds projects/nested-dir/seat.lock.
        parent_lock = _HeldSeatLock(ctx.home.project("parent-repo").seat_lock)
        legacy_custom_lock = _HeldSeatLock(ctx.home.project("nested-dir").seat_lock)
        self.addCleanup(parent_lock.release)
        self.addCleanup(legacy_custom_lock.release)
        write_seat_state(self.parent_s, {
            "pid": os.getpid(), "terminal": "t-parent", "agent_pid": os.getpid(), "kind": "codex", "session_seq": 1,
        }, slug="parent-repo", ctx=ctx)
        # Write legacy pre-upgrade seat.json directly under projects/nested-dir/ (no projects/child-custom/seat.json).
        legacy_dir = ctx.home.project("nested-dir")
        legacy_dir.ensure()
        legacy_dir.seat_state.write_text(json.dumps({
            "pid": os.getpid(), "terminal": "t-legacy-custom", "agent_pid": os.getpid(),
            "kind": "claude", "session_seq": 1,
        }), encoding="utf-8")

        with mock.patch("pmlib.manager.seat._is_real_hc", return_value=True):
            # 1) Pre-upgrade live seat for child-custom is recognized as alive, blocking duplicate start and seat.
            self.assertTrue(seat_running(nested_s, slug="child-custom", rec=custom_rec, ctx=ctx))
            self.assertTrue(seat_alive(nested_s, custom_rec, ctx=ctx))
            self.assertEqual(read_seat_state(nested_s, slug="child-custom", rec=custom_rec, ctx=ctx)["terminal"],
                             "t-legacy-custom")
            self.assertEqual(seat_snapshot(ctx, "child-custom", custom_rec)["terminal"], "t-legacy-custom")
            self.assertEqual(Rotation(ctx, "child-custom", nested_s).files.root, legacy_dir.root)
            self.assertEqual(Rotation(ctx, "child-custom", nested_s).lock,
                             ctx.home.project("child-custom").root / "rotation.lock")
            self.assertEqual(dormancy_mod.for_registration(ctx, "child-custom", custom_rec).seat_root, legacy_dir.root)

            svc = ManagerSessions(ctx)
            with self.assertRaisesRegex(Refused, "t-legacy-custom"):
                svc.start(slug="child-custom", kind="claude", no_app_space=True)
            with self.assertRaisesRegex(Refused, "t-legacy-custom"):
                svc.seat(nested_s, ["--", sys.executable, "-c", "pass"], slug="child-custom")

            # 2) Offline child-proj must NEVER falsely match parent-repo's live seat (t-parent != t-child-dead).
            self.assertFalse(seat_running(self.child_s, slug="child-proj", rec=child_rec, ctx=ctx))
            self.assertFalse(seat_alive(self.child_s, child_rec, ctx=ctx))
            self.assertEqual(read_seat_state(self.child_s, slug="child-proj", rec=child_rec, ctx=ctx), {})
            self.assertEqual(seat_snapshot(ctx, "child-proj", child_rec), {})

            started = svc.start(slug="child-proj", kind="agy", no_app_space=True)
            self.assertEqual(started.slug, "child-proj")
            self.assertNotEqual(started.terminal, "t-parent")
            self.assertNotEqual(started.terminal, "t-legacy-custom")

    def test_dormancy_off_and_timer_by_child_repo_path_never_touch_parent(self) -> None:
        ctx = self._ctx()
        self._register(ctx, "parent-repo", self.parent_s, "t-parent", agent="codex", seat=True)
        self._register(ctx, "child-proj", self.child_s, "t-child", agent="claude", seat=True)

        code, out, err = run_main(ctx, "dormancy", "off", "--repo", self.child_s, "--json")
        self.assertEqual(code, 0, err)
        payload = json.loads(out)
        self.assertEqual(payload["project"], "child-proj")
        self.assertFalse(payload["enabled"])

        # Child dormancy is off; parent dormancy remains enabled (untouched).
        self.assertFalse(dormancy_mod.for_registration(ctx, "child-proj", ctx.store.registration("child-proj")).enabled())
        self.assertTrue(dormancy_mod.for_registration(ctx, "parent-repo", ctx.store.registration("parent-repo")).enabled())
        self.assertFalse((ctx.home.project("parent-repo").root / "dormancy.json").exists())

        # Timers scoped via `--repo <child_dir>` also target child-proj, never parent-repo.
        t_code, t_out, t_err = run_main(ctx, "timer", "set", "--in", "15m", "--note", "check child", "--repo", self.child_s, "--json")
        self.assertEqual(t_code, 0, t_err)
        self.assertEqual(len(Timers(ctx, "child-proj").list()), 1)
        self.assertEqual(Timers(ctx, "child-proj").list()[0]["note"], "check child")
        self.assertEqual(Timers(ctx, "parent-repo").list(), [])

    def test_services_legacy_record_compat_list_stop_and_isolation(self) -> None:
        nested_dir = self.parent_dir / "nested-dir"
        nested_dir.mkdir()
        nested_s = str(nested_dir.resolve())

        def _cleanup_proc(proc: subprocess.Popen) -> None:
            if proc.poll() is None:
                with contextlib.suppress(OSError):
                    os.killpg(proc.pid, signal.SIGKILL)
                with contextlib.suppress(subprocess.TimeoutExpired):
                    proc.wait(timeout=5)

        proc_detached = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(300)"],
            cwd=nested_s,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        self.addCleanup(_cleanup_proc, proc_detached)
        since_detached = process_started(proc_detached.pid)
        self.assertTrue(since_detached)

        proc_parent = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(300)"],
            cwd=self.parent_s,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        self.addCleanup(_cleanup_proc, proc_parent)
        since_parent = process_started(proc_parent.pid)
        self.assertTrue(since_parent)

        hc = FakeHc(terminals={
            "t-svc-hc": {
                "state": "live",
                "pid": os.getpid(),
                "labels": {"pm.service": "hc-web", "pm.project": "nested-dir"},
            },
        })
        hc.server_status = lambda: {"core": {"id": "core-1"}}  # type: ignore[method-assign]
        ctx = self._ctx(hc=hc)
        ctx.seat_alive = lambda repo, rec, term=None: seat_alive(repo, rec, term, ctx=ctx)
        self._register(ctx, "parent-repo", self.parent_s, "t-parent", agent="codex", seat=True)
        self._register(ctx, "child-proj", self.child_s, "t-child", agent="claude", seat=True)
        self._register(ctx, "child-custom", nested_s, "t-custom", agent="claude", seat=True, with_folders=True)

        # Seed legacy pre-upgrade services under projects/nested-dir/services.json (from main before slug keying).
        legacy_nested = ctx.home.project("nested-dir").ensure() / "services.json"
        legacy_nested.write_text(json.dumps({
            "services": [
                {"name": "web", "argv": ["python3", "-m", "http.server"], "cwd": nested_s,
                 "host": "detached", "pid": proc_detached.pid, "since": since_detached},
                {"name": "hc-web", "argv": ["python3", "-m", "http.server"], "cwd": nested_s,
                 "host": "hc", "core": "core-1", "terminal": "t-svc-hc", "pid": os.getpid()},
            ],
        }), encoding="utf-8")

        # Seed parent-repo's own service AND a legacy main-era child-proj service (cwd=child_s) in projects/parent-repo/.
        parent_svc_file = ctx.home.project("parent-repo").ensure() / "services.json"
        parent_svc_file.write_text(json.dumps({
            "services": [
                {"name": "parent-api", "argv": ["python3", "-m", "http.server"], "cwd": self.parent_s,
                 "host": "detached", "pid": proc_parent.pid, "since": since_parent},
                {"name": "child-old", "argv": ["python3", "-m", "http.server"], "cwd": self.child_s,
                 "host": "detached", "pid": 999999, "since": "gone"},
            ],
        }), encoding="utf-8")

        # 1) Custom slug child sees and stops both legacy services in projects/nested-dir/services.json.
        code, out, err = run_main(ctx, "service", "ls", "--repo", nested_s, "--json")
        self.assertEqual(code, 0, err)
        listed = {s["name"]: s for s in json.loads(out)["services"]}
        self.assertEqual(set(listed), {"web", "hc-web"})
        self.assertEqual(listed["web"]["state"], "running")
        self.assertEqual(listed["hc-web"]["state"], "running")
        self.assertIn(proc_detached.pid, Services(ctx, nested_s).live_pids())

        # Duplicate start of an already-running legacy service is refused.
        dup_code, _, dup_err = run_main(ctx, "service", "start", "web", "--repo", nested_s, "--", sys.executable, "-c", "pass")
        self.assertNotEqual(dup_code, 0)
        self.assertIn("already running", f"{dup_code} {dup_err}")

        # Stopping both legacy services succeeds and removes them from projects/nested-dir/services.json.
        s1_code, s1_out, s1_err = run_main(ctx, "service", "stop", "web", "--repo", nested_s, "--json")
        self.assertEqual(s1_code, 0, s1_err)
        self.assertTrue(json.loads(s1_out)["stopped"])
        proc_detached.wait(timeout=5)
        self.assertIsNotNone(proc_detached.poll())

        s2_code, s2_out, s2_err = run_main(ctx, "service", "stop", "hc-web", "--repo", nested_s, "--json")
        self.assertEqual(s2_code, 0, s2_err)
        self.assertTrue(json.loads(s2_out)["stopped"])
        self.assertEqual(json.loads(legacy_nested.read_text(encoding="utf-8"))["services"], [])

        # 2) Child-proj sees only its own legacy cwd-matched service, never parent-api.
        c_code, c_out, c_err = run_main(ctx, "service", "ls", "--repo", self.child_s, "--json")
        self.assertEqual(c_code, 0, c_err)
        child_names = [s["name"] for s in json.loads(c_out)["services"]]
        self.assertEqual(child_names, ["child-old"])

        # Child-proj cannot stop parent-api; stopping child-old preserves parent-api untouched.
        refuse_code, _, _ = run_main(ctx, "service", "stop", "parent-api", "--repo", self.child_s)
        self.assertNotEqual(refuse_code, 0)
        self.assertIsNone(proc_parent.poll())

        rm_code, _, rm_err = run_main(ctx, "service", "stop", "child-old", "--repo", self.child_s, "--json")
        self.assertEqual(rm_code, 0, rm_err)
        remaining_parent = [s["name"] for s in json.loads(parent_svc_file.read_text(encoding="utf-8"))["services"]]
        self.assertEqual(remaining_parent, ["parent-api"])


if __name__ == "__main__":
    unittest.main()
