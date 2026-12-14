"""Tests for P0-B PM relay speedups:
1. Default-async `dispatch` / `review` for desktop PM callers (with `--wait`/`--sync` opt-in and failure wake-ups).
2. Single-`@thread` direct steer fast-path in `project send` (with idempotency, worker unblock, and fail-open fallback).
3. Merge exec helper exit wake deduplication & Stop-hook silent close (while preserving failure wake-ups).
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

SCRIPTS = Path(__file__).resolve().parent.parent / "src"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from pmlib import cli  # noqa: E402
from pmlib.commands import dispatch as dispatch_cmds  # noqa: E402
from pmlib.commands import project as project_cmds  # noqa: E402
from pmlib.commands import review as review_cmds  # noqa: E402
from pmlib.context import StdOutput  # noqa: E402
from pmlib.errors import Refused  # noqa: E402
from pmlib.events.deliver import Delivery  # noqa: E402
from pmlib.gitrepo import GitRepo  # noqa: E402
from pmlib.helpers.records import helper_entries, helper_should_wake_pm  # noqa: E402
from pmlib.helpers.service import HelperStartRequest, Helpers  # noqa: E402
from pmlib.home import project_slug  # noqa: E402
from pmlib.ledger.ledger import Ledger  # noqa: E402
from pmlib.messaging.typist import endpoint_mailbox  # noqa: E402
from pmlib.project.conversation import Conversation  # noqa: E402
from pmlib.project.project import pm_name  # noqa: E402
from pmlib.project.turn_state import TurnTracker  # noqa: E402
from pmlib.review.review import ReviewFailed, ReviewRequest, Reviews  # noqa: E402
from pmlib.workers.send import (  # noqa: E402
    direct_thread_steer_enabled,
    parse_single_thread_steer,
    worker_endpoint,
)
from pmlib.workers.service import DispatchRequest, Workers  # noqa: E402
from tests.fakes import FakeClock, FakeHc, FakeProcs, FakeTui, make_ctx  # noqa: E402


GIT_ENV = {
    "GIT_AUTHOR_NAME": "tester",
    "GIT_AUTHOR_EMAIL": "tester@example.invalid",
    "GIT_COMMITTER_NAME": "tester",
    "GIT_COMMITTER_EMAIL": "tester@example.invalid",
}


def _init_repo(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, **GIT_ENV}

    def run(*args: str) -> None:
        subprocess.run(["git", *args], cwd=path, env=env, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    run("init", "-q", "-b", "main")
    (path / "README.md").write_text("hello\n", encoding="utf-8")
    run("add", "README.md")
    run("commit", "-q", "-m", "init")
    return path.resolve()


class _ReadyHc(FakeHc):
    """FakeHc that records `run` and `send` calls and can simulate ready or stuck worker screens."""

    def __init__(self, *, ready_screen: str = "", status_state: str = "idle", stuck: bool = False) -> None:
        super().__init__(clock=FakeClock())
        self.ready_screen = ready_screen
        self.status_state = status_state
        self.stuck = stuck
        self.run_records: list[dict] = []

    def start_terminal(self, name, cwd, argv, placement=(), *, labels=(), env=None, on=""):
        del on
        term = super().start_terminal(name, cwd, argv, placement, labels=labels, env=env)
        self.run_records.append({"address": term, "name": name, "cwd": str(cwd), "argv": list(argv)})
        self.terminals[term].update(
            state="live",
            status={"state": "blocked" if self.stuck else self.status_state},
            turn=0,
            screen=self.ready_screen,
        )
        return term

    def read(self, term: str, *, lines=None) -> str:
        info = self.terminals.get(term) or {}
        return str(info.get("screen") or "")


class DispatchReviewAsyncDefaultTests(unittest.TestCase):
    """P0-B §1: `dispatch` and `review` default to async for desktop PM callers while keeping `--wait`/`--sync`."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="pm-relay-async-")
        self.root = Path(self.tmp.name).resolve()
        self.repo = _init_repo(self.root / "demo-repo")
        self.trees = self.root / "worktrees"
        self.trees.mkdir()
        self.slug = project_slug(str(self.repo))
        self.brief = self.root / "brief.md"
        self.brief.write_text("Implement widget.\n", encoding="utf-8")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _make_pm_ctx(self, *, hc: FakeHc | None = None, as_pm: bool = True, lang: str = "en"):
        fake_hc = hc if hc is not None else _ReadyHc()
        fake_hc.terminals["t1"] = {
            "state": "live",
            "labels": {"pm": self.slug},
            "status": {"state": "idle"},
            "turn": 1,
        }
        ctx = make_ctx(
            self.root / "pm-home",
            pane="hc:t1" if as_pm else "",
            hc=fake_hc,
            tui=FakeTui(server_ok=False),
            git=GitRepo(worktree_home_fn=lambda _r: self.trees / "demo"),
            clock=FakeClock(),
            config={"lang": lang, "worker": {"kind": "codex"}, "reviewer": {"kind": "claude", "model": "opus"}},
            out=StdOutput(),
        )
        ctx.store.change_registration(
            self.slug,
            lambda _: {
                "name": pm_name(str(self.repo)),
                "project": self.repo.name,
                "repo": str(self.repo),
                "runtime": "hc",
                "terminal": "t1",
                "pane": "hc:t1",
                "agent": "claude",
            },
        )
        return ctx, fake_hc

    def test_pm_dispatch_defaults_to_async_and_background_delivers_brief(self) -> None:
        ctx, hc = self._make_pm_ctx()
        args = cli.build_parser().parse_args([
            "dispatch", "Widget", "--repo", str(self.repo), "--branch", "feat/widget", "--brief", str(self.brief),
        ])
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            dispatch_cmds.cmd_dispatch(args, ctx=ctx)

        out = buf.getvalue()
        self.assertIn("(async)", out)
        # No synchronous hc.send occurred during dispatch.
        self.assertEqual(hc.sent, [])
        # Detached `_deliver-ready` + `deliver` were spawned immediately after terminal launch.
        ready_spawns = [s["args"] for s in ctx.procs.spawned if s["args"][:1] == ["_deliver-ready"]]
        self.assertEqual(len(ready_spawns), 1)
        deliver_spawns = [s["args"] for s in ctx.procs.spawned if s["args"][:1] == ["deliver"]]
        self.assertEqual(len(deliver_spawns), 1)

        task_id = out.splitlines()[0].strip()
        task = ctx.store.task(task_id)
        term = task["pane"][3:]
        self.assertEqual(ready_spawns[0][1], term)
        self.assertEqual(task["round"]["turn"], None)

        # Running the background `_deliver-ready` task delivers the brief and stamps round turn.
        brief_file = ready_spawns[0][ready_spawns[0].index("--file") + 1]
        ok = Workers(ctx).deliver_ready_for_task(
            term, Path(brief_file).read_text(encoding="utf-8"),
            kind="codex", trust=task["worktree"], strict=True, task_id=task_id, repo=str(self.repo),
        )
        self.assertTrue(ok)
        self.assertEqual(len(hc.sent), 1)
        self.assertEqual(hc.sent[0][0], term)
        self.assertIn("Implement widget.", hc.sent[0][1])
        self.assertIsNotNone(ctx.store.task(task_id)["round"]["turn"])

    def test_pm_dispatch_wait_and_sync_flags_run_synchronously(self) -> None:
        for flag, branch in (("--wait", "feat/sync-a"), ("--sync", "feat/sync-b")):
            with self.subTest(flag=flag):
                ctx, hc = self._make_pm_ctx()
                args = cli.build_parser().parse_args([
                    "dispatch", "Sync widget", "--repo", str(self.repo), "--branch", branch,
                    "--brief", str(self.brief), flag,
                ])
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    dispatch_cmds.cmd_dispatch(args, ctx=ctx)
                self.assertNotIn("(async)", buf.getvalue())
                self.assertEqual([s for s in ctx.procs.spawned if s["args"][:1] == ["_deliver-ready"]], [])
                self.assertEqual(len(hc.sent), 1)
                self.assertIn("Implement widget.", hc.sent[0][1])

    def test_pm_dispatch_async_delivery_failure_wakes_pm_with_alert(self) -> None:
        hc = _ReadyHc(ready_screen="Error: 429 rate limit exceeded", stuck=True)
        ctx, _ = self._make_pm_ctx(hc=hc)
        res = Workers(ctx).dispatch(DispatchRequest(
            title="Stuck widget", repo=str(self.repo), branch="feat/stuck", brief=str(self.brief),
        ))
        self.assertTrue(any("(async)" in ln for ln in res.lines))
        ready_spawns = [s["args"] for s in ctx.procs.spawned if s["args"][:1] == ["_deliver-ready"]]
        self.assertEqual(len(ready_spawns), 1)
        term = res.pane[3:]
        brief_file = ready_spawns[0][ready_spawns[0].index("--file") + 1]

        handed = Workers(ctx).deliver_ready_for_task(
            term, Path(brief_file).read_text(encoding="utf-8"),
            kind="codex", trust=res.worktree, strict=True, task_id=res.task_id, repo=str(self.repo),
        )
        self.assertFalse(handed)
        events = Conversation(ctx, str(self.repo), slug=self.slug).events()
        alerts = [e for e in events if e.get("task") == res.task_id and e.get("source") == "harness"]
        self.assertTrue(alerts)
        self.assertTrue(alerts[-1].get("wake"))
        self.assertIn("brief not delivered", alerts[-1].get("text", ""))
        _, _, pending = Delivery(ctx, str(self.repo), slug=self.slug).pending_batch()
        self.assertTrue(any(p["event"].get("task") == res.task_id for p in pending))

    def test_pm_review_defaults_to_async_while_wait_and_non_pm_stay_sync(self) -> None:
        wt = self.trees / "demo" / "feat-rev"
        subprocess.run(
            ["git", "worktree", "add", "-q", str(wt), "-b", "feat/rev"],
            cwd=self.repo, check=True,
        )
        (wt / "feature.py").write_text("x = 1\n", encoding="utf-8")
        subprocess.run(["git", "add", "feature.py"], cwd=wt, check=True)
        subprocess.run(
            ["git", "commit", "-q", "-m", "add feature"],
            cwd=wt, env={**os.environ, **GIT_ENV}, check=True,
        )

        # 1. PM caller: `pm.py review` defaults to async.
        ctx, hc = self._make_pm_ctx()
        ctx.store.change_task(
            "demo-rev",
            lambda _: {
                "id": "demo-rev", "number": 1, "title": "Feature", "project": self.repo.name,
                "project_slug": self.slug, "repo": str(self.repo), "base": "main", "branch": "feat/rev",
                "worktree": str(wt), "status": "review", "pane": "hc:t20", "agent": "w-rev",
                "brief": str(self.brief), "log": [],
            },
        )
        args = cli.build_parser().parse_args(["review", "demo-rev"])
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            review_cmds.cmd_review(args, ctx=ctx)
        self.assertIn("(async)", buf.getvalue())
        self.assertEqual(hc.sent, [])
        ready_spawns = [s["args"] for s in ctx.procs.spawned if s["args"][:1] == ["_deliver-ready"]]
        self.assertEqual(len(ready_spawns), 1)
        rev_task = ctx.store.task("demo-rev-review")
        rev_term = rev_task["pane"][3:]
        self.assertEqual(ready_spawns[0][1], rev_term)
        self.assertIn("--task", ready_spawns[0])
        self.assertEqual(ready_spawns[0][ready_spawns[0].index("--task") + 1], "demo-rev-review")

        # Background delivery delivers the review brief cleanly.
        brief_file = ready_spawns[0][ready_spawns[0].index("--file") + 1]
        self.assertTrue(Workers(ctx).deliver_ready_for_task(
            rev_term, Path(brief_file).read_text(encoding="utf-8"),
            kind="claude", trust=str(wt), strict=True, task_id="demo-rev-review", repo=str(self.repo),
        ))
        self.assertEqual(len(hc.sent), 1)
        self.assertEqual(hc.sent[0][0], rev_term)

        # 2. PM caller with `--wait` / `--sync`: stays synchronous.
        ctx_sync, hc_sync = self._make_pm_ctx()
        ctx_sync.store.change_task("demo-rev", lambda _: ctx.store.task("demo-rev"))
        args_sync = cli.build_parser().parse_args(["review", "demo-rev", "--sync"])
        buf_sync = io.StringIO()
        with contextlib.redirect_stdout(buf_sync):
            review_cmds.cmd_review(args_sync, ctx=ctx_sync)
        self.assertNotIn("(async)", buf_sync.getvalue())
        self.assertEqual([s for s in ctx_sync.procs.spawned if s["args"][:1] == ["_deliver-ready"]], [])
        self.assertEqual(len(hc_sync.sent), 1)

        # 3. Non-PM caller (e.g. CLI / auto-review): stays synchronous by default.
        ctx_cli, hc_cli = self._make_pm_ctx(as_pm=False)
        ctx_cli.store.change_task("demo-rev", lambda _: ctx.store.task("demo-rev"))
        res_cli = Reviews(ctx_cli).start(ReviewRequest(id="demo-rev"))
        self.assertFalse(any("(async)" in ln for ln in res_cli.lines))
        self.assertEqual(len(hc_cli.sent), 1)

        # 4. Async review delivery failure wakes PM with classified alert on the review thread.
        hc_fail = _ReadyHc(ready_screen="Error: 429 rate limit exceeded", stuck=True)
        ctx_fail, _ = self._make_pm_ctx(hc=hc_fail)
        ctx_fail.store.change_task("demo-rev", lambda _: ctx.store.task("demo-rev"))
        res_fail = Reviews(ctx_fail).start(ReviewRequest(id="demo-rev"))
        self.assertTrue(any("(async)" in ln for ln in res_fail.lines))
        fail_spawns = [s["args"] for s in ctx_fail.procs.spawned if s["args"][:1] == ["_deliver-ready"]]
        self.assertEqual(len(fail_spawns), 1)
        rev_fail_term = ctx_fail.store.task("demo-rev-review")["pane"][3:]
        fail_brief = fail_spawns[0][fail_spawns[0].index("--file") + 1]
        self.assertFalse(Workers(ctx_fail).deliver_ready_for_task(
            rev_fail_term, Path(fail_brief).read_text(encoding="utf-8"),
            kind="claude", trust=str(wt), strict=True, task_id="demo-rev-review", repo=str(self.repo),
        ))
        rev_alerts = [
            e for e in Conversation(ctx_fail, str(self.repo), slug=self.slug).events()
            if e.get("task") == "demo-rev-review" and e.get("source") == "harness"
        ]
        self.assertTrue(rev_alerts and rev_alerts[-1].get("wake"))

    def test_conflicting_async_and_wait_flags_are_refused(self) -> None:
        ctx, _ = self._make_pm_ctx()
        with self.assertRaises(Exception) as cm_d:
            Workers(ctx).dispatch(DispatchRequest(
                title="Conflict", repo=str(self.repo), branch="feat/c", brief=str(self.brief),
                async_=True, wait=True,
            ))
        self.assertIn("--async", str(cm_d.exception))

        with self.assertRaises(ReviewFailed) as cm_r:
            Reviews(ctx).start(ReviewRequest(id="missing", async_=True, wait=True))
        self.assertIn("--async", str(cm_r.exception))


class DirectThreadSteerFastPathTests(unittest.TestCase):
    """P0-B §2: `project send` single-`@thread` direct steer fast-path and fail-open PM fallback."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="pm-direct-steer-")
        self.root = Path(self.tmp.name).resolve()
        self.repo = _init_repo(self.root / "alpha-repo")
        self.slug = project_slug(str(self.repo))
        self.hc = FakeHc(
            clock=FakeClock(),
            terminals={
                "t1": {"state": "live", "labels": {"pm": self.slug}, "status": {"state": "idle"}, "turn": 2},
                "t20": {"state": "live", "labels": {"task": "alpha-one"}, "status": {"state": "idle"}, "turn": 3},
                "t21": {"state": "live", "labels": {"task": "alpha-blk"}, "status": {"state": "idle"}, "turn": 4},
                "t22": {"state": "live", "labels": {"task": "alpha-rev"}, "status": {"state": "idle"}, "turn": 5},
            },
        )
        self.ctx = make_ctx(
            self.root / "pm-home",
            pane="",
            hc=self.hc,
            tui=FakeTui(server_ok=False),
            git=GitRepo(),
            clock=FakeClock(),
            config={"lang": "zh"},
            out=StdOutput(),
        )
        self.ctx.store.change_registration(
            self.slug,
            lambda _: {
                "name": pm_name(str(self.repo)),
                "project": self.repo.name,
                "repo": str(self.repo),
                "runtime": "hc",
                "terminal": "t1",
                "pane": "hc:t1",
                "agent": "claude",
            },
        )
        self._seed_task("alpha-one", number=1, status="in_progress", pane="hc:t20", agent="t20-cache")
        self._seed_task(
            "alpha-blk", number=2, status="blocked", pane="hc:t21", agent="t21-auth",
            log=[
                {"at": "2026-12-08 01:00", "by": "hc:t1", "text": "dispatched"},
                {"at": "2026-12-08 01:05", "by": "hc:t21", "text": "status=blocked; 请确认用方案 A 还是 B"},
            ],
        )
        self._seed_task("alpha-rev", number=3, status="review", pane="hc:t22", agent="t22-ui")
        self._seed_task("alpha-off", number=4, status="in_progress", pane="hc:t99", agent="t99-off")
        self._seed_task("alpha-done", number=5, status="merged", pane="hc:t20", agent="t20-done")
        self._seed_task(
            "alpha-pm-blk", number=6, status="blocked", pane="hc:t20", agent="t20-held",
            held="ask",
            log=[{"at": "2026-12-08 01:00", "by": "hc:t1", "text": "status=blocked; confirm deep?"}],
        )

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _seed_task(self, tid: str, *, number: int, status: str, pane: str, agent: str, **extra) -> None:
        self.ctx.store.change_task(
            tid,
            lambda _: {
                "id": tid, "number": number, "title": f"Task {number}", "project": self.repo.name,
                "project_slug": self.slug, "repo": str(self.repo), "base": "main", "branch": f"feat/{tid}",
                "status": status, "pane": pane, "agent": agent, "log": extra.pop("log", []), **extra,
            },
        )

    def _project_send(self, msg_id: str, text: str, *, question: str = "") -> dict:
        argv = ["project", "send", self.slug, "--msg-id", msg_id]
        if question:
            argv += ["--question", question]
        argv += ["--text", text]
        args = cli.build_parser().parse_args(argv)
        buf = io.StringIO()
        self.ctx.out = StdOutput(buf, io.StringIO())
        project_cmds.cmd_project(args, ctx=self.ctx)
        return json.loads(buf.getvalue())

    def test_parser_and_config_switch_semantics(self) -> None:
        self.assertEqual(parse_single_thread_steer("[@Fix](thread:#12) 把超时改成 30s"), ("#12", "把超时改成 30s"))
        self.assertEqual(parse_single_thread_steer("[@Fix](thread:demo-1): line1\nline2"), ("demo-1", "line1\nline2"))
        self.assertIsNone(parse_single_thread_steer("[@A](thread:#1) 和 [@B](thread:#2) 对比"))
        self.assertIsNone(parse_single_thread_steer("[@A](thread:#1) 看 [@Spec](library:docs/spec.md)"))
        self.assertIsNone(parse_single_thread_steer("[@A](thread:#1) 改 [@F](file:src/a.py)"))
        self.assertIsNone(parse_single_thread_steer("[@A](thread:#1) 参考 @library 说明"))
        self.assertIsNone(parse_single_thread_steer("[@A](thread:#1) 参考 @file a.py"))
        self.assertIsNone(parse_single_thread_steer("先问下 [@A](thread:#1) 进度"))
        self.assertIsNone(parse_single_thread_steer("[@A](thread:#1)"))
        self.assertIsNone(parse_single_thread_steer("[@A](thread:#1) /approve"))

        self.assertTrue(direct_thread_steer_enabled({}, slug="demo"))
        self.assertFalse(direct_thread_steer_enabled({"delivery": {"direct_thread_steer": False}}, slug="demo"))
        self.assertTrue(direct_thread_steer_enabled(
            {"delivery": {"direct_thread_steer": False, "projects": {"demo": {"direct_thread_steer": True}}}},
            slug="demo",
        ))
        self.assertFalse(direct_thread_steer_enabled(
            {"delivery": {"direct_thread_steer": True, "projects": {"demo": {"direct_thread_steer": False}}}},
            slug="demo",
        ))

    def test_single_thread_online_steer_is_fast_idempotent_and_never_wakes_pm(self) -> None:
        t0 = time.monotonic()
        res = self._project_send("u-direct-1", "[@Task 1](thread:#1) 请顺手补一个边界单测")
        elapsed_ms = (time.monotonic() - t0) * 1000.0

        # The direct path takes a few milliseconds; a loaded 3-core runner measured 101.5. The limit only tells it
        # from a send that waits for the PM, and `routed` below says which path it took.
        self.assertLess(elapsed_ms, 1000.0)
        self.assertTrue(res["ok"])
        self.assertEqual(res["status"], "accepted")
        self.assertEqual(res["routed"], "direct_thread")
        self.assertEqual(res["task_id"], "alpha-one")
        self.assertEqual(res["terminal"], "t20")
        self.assertGreater(res["offset"], 0)
        self.assertIn("seq", res)

        # PM mailbox & wake file & deliver daemon must stay untouched.
        tracker = TurnTracker(self.ctx, self.slug)
        self.assertEqual(tracker.pm_mailbox.active_items(("accepted", "typed")), [])
        self.assertFalse(self.ctx.home.deliver_wake(self.slug).exists())
        self.assertEqual([s for s in self.ctx.procs.spawned if s["args"][:1] == ["deliver"]], [])

        # Worker terminal mailbox received the steer and spawned detached `_drain-endpoint t20`.
        drains = [s["args"] for s in self.ctx.procs.spawned if s["args"][:1] == ["_drain-endpoint"]]
        self.assertEqual(len(drains), 1)
        self.assertEqual(drains[0][1], "t20")
        w_items = endpoint_mailbox(self.ctx, worker_endpoint("t20")).active_items(("accepted",))
        self.assertEqual(len(w_items), 1)
        self.assertEqual(w_items[0].envelope.body["text"], "请顺手补一个边界单测")
        self.assertEqual(w_items[0].envelope.cause.get("direct_steer"), True)

        # conversation.jsonl contains verbatim user row + lightweight notice=True receipt.
        evs = Conversation(self.ctx, str(self.repo), slug=self.slug).events()
        user_evs = [e for e in evs if e.get("type") == "user"]
        notice_evs = [e for e in evs if e.get("type") == "pm" and e.get("notice") is True]
        self.assertEqual(len(user_evs), 1)
        self.assertEqual(user_evs[0]["text"], "[@Task 1](thread:#1) 请顺手补一个边界单测")
        self.assertEqual(user_evs[0]["msg_id"], "u-direct-1")
        self.assertEqual(len(notice_evs), 1)
        self.assertIn("#1", notice_evs[0]["text"])
        self.assertIn("t20-cache", notice_evs[0]["text"])

        # Pending batch for PM is completely empty.
        _, _, pending = Delivery(self.ctx, str(self.repo), slug=self.slug).pending_batch()
        self.assertEqual(pending, [])

        # Idempotent retry with same msg_id does not re-enqueue or append duplicate notice.
        res_dup = self._project_send("u-direct-1", "[@Task 1](thread:#1) 请顺手补一个边界单测")
        self.assertTrue(res_dup.get("deduped"))
        self.assertEqual(res_dup["offset"], res["offset"])
        self.assertEqual(len([s for s in self.ctx.procs.spawned if s["args"][:1] == ["_drain-endpoint"]]), 1)
        self.assertEqual(len([e for e in Conversation(self.ctx, str(self.repo), slug=self.slug).events() if e.get("notice")]), 1)

    def test_direct_steer_unblocks_worker_blocked_task_and_supersedes_pending_blocked_event(self) -> None:
        # Seed a waking `status=blocked` event from the worker in conversation.jsonl.
        Conversation(self.ctx, str(self.repo), slug=self.slug).record(
            "thread", task="alpha-blk", title="Task 2", status="blocked",
            by="hc:t21", source="worker", wake=True, text="status=blocked; 请确认用方案 A 还是 B",
        )
        res = self._project_send("u-unblock-1", "[@Task 2](thread:#2) 用方案 A")
        self.assertEqual(res["routed"], "direct_thread")
        self.assertEqual(res["task_id"], "alpha-blk")

        updated = self.ctx.store.task("alpha-blk")
        self.assertEqual(updated["status"], "in_progress")
        evs = Conversation(self.ctx, str(self.repo), slug=self.slug).events()
        unblock_evs = [e for e in evs if e.get("type") == "thread" and e.get("handled_by") == "user_direct"]
        self.assertEqual(len(unblock_evs), 1)
        self.assertFalse(unblock_evs[0].get("wake"))

        # Pending PM batch must supersede the prior `blocked` event -> zero PM wake.
        _, _, pending = Delivery(self.ctx, str(self.repo), slug=self.slug).pending_batch()
        self.assertEqual(pending, [])

    def test_direct_steer_supports_review_status_with_live_worker(self) -> None:
        res = self._project_send("u-rev-1", "[@Task 3](thread:alpha-rev) 顺手补一下文档注释")
        self.assertEqual(res["routed"], "direct_thread")
        self.assertEqual(res["task_id"], "alpha-rev")
        self.assertEqual(res["terminal"], "t22")
        self.assertEqual(TurnTracker(self.ctx, self.slug).pm_mailbox.active_items(("accepted",)), [])

    def test_ineligible_messages_fail_open_to_pm_mailbox(self) -> None:
        cases = [
            ("offline-worker", "[@Task 4](thread:#4) 继续做"),
            ("closed-task", "[@Task 5](thread:#5) 再加一行"),
            ("pm-held-blocked", "[@Task 6](thread:#6) 同意"),
            ("multi-thread", "[@Task 1](thread:#1) 和 [@Task 3](thread:#3) 一起看看"),
            ("cross-library", "[@Task 1](thread:#1) 参考 [@Doc](library:docs/spec.md)"),
            ("cross-file", "[@Task 1](thread:#1) 改 [@Main](file:src/main.py)"),
            ("non-leading", "请帮我转告 [@Task 1](thread:#1) 跑下单测"),
            ("plain-msg", "现在总体进度如何？"),
        ]
        tracker = TurnTracker(self.ctx, self.slug)
        for idx, (label, text) in enumerate(cases, start=1):
            with self.subTest(case=label):
                msg_id = f"u-fallback-{idx}"
                res = self._project_send(msg_id, text)
                self.assertTrue(res["ok"])
                self.assertNotIn("routed", res)
                self.assertIsNotNone(tracker.pm_mailbox.get_by_key(f"ui:{self.slug}:{msg_id}"))

        # Config toggle off also falls back cleanly to PM.
        self.ctx.home.config.write_text(json.dumps({"lang": "zh", "delivery": {"direct_thread_steer": False}}), encoding="utf-8")
        res_off = self._project_send("u-cfg-off", "[@Task 1](thread:#1) 关闭开关后应走 PM")
        self.assertNotIn("routed", res_off)
        self.assertIsNotNone(tracker.pm_mailbox.get_by_key(f"ui:{self.slug}:u-cfg-off"))

    def test_direct_steer_never_bypasses_secret_scanner(self) -> None:
        fake_tok = "ghp_" + ("a1B2c3D4" * 5)
        args = cli.build_parser().parse_args([
            "project", "send", self.slug, "--msg-id", "u-secret-1",
            "--text", f"[@Task 1](thread:#1) export TOKEN={fake_tok}",
        ])
        buf = io.StringIO()
        self.ctx.out = StdOutput(buf, io.StringIO())
        with self.assertRaises(SystemExit) as cm:
            project_cmds.cmd_project(args, ctx=self.ctx)
        self.assertNotEqual(cm.exception.code, 0)
        self.assertIn("secret", buf.getvalue().lower())
        self.assertEqual(endpoint_mailbox(self.ctx, worker_endpoint("t20")).active_items(("accepted",)), [])

    def test_direct_steer_queue_send_error_falls_back_cleanly_to_pm_mailbox(self) -> None:
        tracker = TurnTracker(self.ctx, self.slug)
        for idx, exc in enumerate((Refused("mailbox unavailable"), OSError("spawn failed")), start=1):
            with self.subTest(exc=type(exc).__name__):
                msg_id = f"u-qerr-{idx}"
                with mock.patch("pmlib.workers.send.queue_send_for", side_effect=exc):
                    res = self._project_send(msg_id, "[@Task 2](thread:#2) 用方案 A")
                self.assertTrue(res["ok"])
                self.assertNotIn("routed", res)
                self.assertIsNotNone(tracker.pm_mailbox.get_by_key(f"ui:{self.slug}:{msg_id}"))
                # Must not have prematurely unblocked the task or written a direct-steer notice.
                self.assertEqual(self.ctx.store.task("alpha-blk")["status"], "blocked")
                notices = [
                    e for e in Conversation(self.ctx, str(self.repo), slug=self.slug).events()
                    if e.get("msg_id") == f"{msg_id}:notice"
                ]
                self.assertEqual(notices, [])


class MergeHelperWakeNoiseTests(unittest.TestCase):
    """P0-B §3: Merge exec helpers never emit double PM wakes while preserving abnormal failure alerts."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="pm-merge-helper-")
        self.root = Path(self.tmp.name).resolve()
        self.repo = _init_repo(self.root / "gamma-repo")
        self.slug = project_slug(str(self.repo))
        self.hc = _ReadyHc()
        self.hc.terminals["t7"] = {"state": "live", "labels": {"pm": self.slug}, "status": {"state": "idle"}, "turn": 1}
        self.ctx = make_ctx(
            self.root / "pm-home",
            pane="hc:t7",
            hc=self.hc,
            tui=FakeTui(server_ok=False),
            git=GitRepo(),
            clock=FakeClock(),
            config={"lang": "en"},
            out=StdOutput(),
        )
        self.ctx.store.change_registration(
            self.slug,
            lambda _: {
                "name": pm_name(str(self.repo)),
                "project": self.repo.name,
                "repo": str(self.repo),
                "runtime": "hc",
                "terminal": "t7",
                "pane": "hc:t7",
                "agent": "claude",
            },
        )
        vfile = self.ctx.home.project(self.slug).verify
        vfile.parent.mkdir(parents=True, exist_ok=True)
        vfile.write_text(f'"{sys.executable}" -c "pass"\n' if os.name == "nt" else "true\n", encoding="utf-8")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _make_branch_task(self, tid: str, branch: str, *, status: str = "review") -> tuple[Path, str]:
        wt = self.root / "wt" / tid
        wt.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "worktree", "add", "-q", str(wt), "-b", branch], cwd=self.repo, check=True)
        (wt / f"{tid}.txt").write_text("ok\n", encoding="utf-8")
        subprocess.run(["git", "add", f"{tid}.txt"], cwd=wt, check=True)
        subprocess.run(["git", "commit", "-q", "-m", f"add {tid}"], cwd=wt, env={**os.environ, **GIT_ENV}, check=True)
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=wt, text=True).strip()
        self.ctx.store.change_task(
            tid,
            lambda _: {
                "id": tid, "number": 1, "title": f"Task {tid}", "project": self.repo.name,
                "project_slug": self.slug, "repo": str(self.repo), "base": "main", "branch": branch,
                "worktree": str(wt), "commit": sha, "status": status, "pane": "hc:t99",
                "dispatched": True, "log": [],
            },
        )
        return wt, sha

    def test_merge_helper_stop_hook_closes_silently_without_nudge_or_second_pm_wake(self) -> None:
        self._make_branch_task("gamma-land", "feat/land")
        with contextlib.redirect_stdout(io.StringIO()):
            review_cmds.cmd_approve(
                argparse.Namespace(id="gamma-land", via="helper", keep=False, message=None, timeout=60, note=None),
                ctx=self.ctx,
            )
        la = self.ctx.store.task("gamma-land")["land_approved"]
        hterm = la["executor_pane"][3:]

        # Authorized exec helper runs `pm.py land` -> task transitions to `merged` with single wake.
        self.ctx.pane = f"hc:{hterm}"
        self.ctx.hc_terminal = hterm
        self.ctx.caller = None
        with contextlib.redirect_stdout(io.StringIO()):
            review_cmds.cmd_land(
                argparse.Namespace(id="gamma-land", keep=False, message=None, timeout=60),
                ctx=self.ctx,
            )
        self.assertEqual(self.ctx.store.task("gamma-land")["status"], "merged")

        # Claude Stop hook fires when helper stops after `land` (without writing result file / calling `helper done`).
        # Must NOT block/nudge helper into a wasted turn, and must NOT produce a second PM wake!
        self.ctx.env["CLAUDE_CODE_SESSION_ID"] = "sess-merge-helper"
        stop_res = Helpers(self.ctx).handle_stop_hook({"stop_hook_active": False})
        self.assertIsNone(stop_res.block_payload)
        self.assertTrue(stop_res.finalized)

        entry = next(h for h in helper_entries(self.ctx.store.registration(self.slug)) if h["terminal"] == hterm)
        self.assertTrue(entry.get("land_helper"))
        self.assertEqual(entry["status"], "done")
        self.assertTrue(entry.get("cleanup_term"))

        helper_evs = [e for e in Conversation(self.ctx, str(self.repo), slug=self.slug).events() if e.get("type") == "helper"]
        self.assertEqual(len(helper_evs), 1)
        self.assertFalse(helper_evs[0]["wake"])

        # Only ONE pending PM wake event: the task's `merged` transition.
        _, _, pending = Delivery(self.ctx, str(self.repo), slug=self.slug).pending_batch()
        self.assertEqual([(p["event"]["type"], p["event"].get("status")) for p in pending], [("thread", "merged")])

    def test_helper_should_wake_pm_suppresses_merged_exec_and_wakes_on_in_progress_failure(self) -> None:
        self._make_branch_task("gamma-open", "feat/open", status="in_progress")
        self._make_branch_task("gamma-merged", "feat/merged", status="merged")

        # Approve-delegated merge helper (`land_helper=True`) suppresses redundant `done`/`exited` wake once merged.
        land_done = {"mode": "exec", "land_helper": True, "for_task": "gamma-merged"}
        self.assertFalse(helper_should_wake_pm(self.ctx, land_done, "done"))
        self.assertFalse(helper_should_wake_pm(self.ctx, land_done, "exited"))

        # Ordinary `exec` helper (e.g. post-merge deploy) on an already-merged task MUST still wake PM!
        deploy_done = {"mode": "exec", "for_task": "gamma-merged"}
        self.assertTrue(helper_should_wake_pm(self.ctx, deploy_done, "done"))
        self.assertTrue(helper_should_wake_pm(self.ctx, deploy_done, "exited"))

        # Quiet merge helper still wakes PM on any abnormal failure while task remains `in_progress`.
        quiet_open = {"mode": "exec", "quiet": True, "for_task": "gamma-open"}
        for bad_status in ("timeout", "exited", "failed", "blocked", "error"):
            self.assertTrue(helper_should_wake_pm(self.ctx, quiet_open, bad_status), bad_status)
        self.assertFalse(helper_should_wake_pm(self.ctx, quiet_open, "done"))

        # Background `deliver_ready` failure on a quiet merge helper while task is `in_progress` wakes PM.
        stuck_hc = _ReadyHc(ready_screen="Hooks need review", stuck=True)
        self.ctx.hc = stuck_hc
        stuck_hc.terminals["t7"] = {"state": "live", "labels": {"pm": self.slug}, "status": {"state": "idle"}, "turn": 1}
        stuck_hc.terminals["t50"] = {
            "state": "live", "status": {"state": "blocked"}, "turn": 0, "screen": "Error: permission prompt",
        }
        self.ctx.store.change_registration(
            self.slug,
            lambda cur: {
                **cur,
                "helpers": [{
                    "name": "land-gamma-open", "terminal": "t50", "status": "running",
                    "mode": "exec", "quiet": True, "for_task": "gamma-open", "handed": False,
                }],
            },
        )
        Helpers(self.ctx).deliver_ready(
            "t50", "land gamma-open", kind="claude", strict=True, repo=str(self.repo),
            owner_kind="pm", owner_id=f"pm-{self.slug}", slug=self.slug, name="land-gamma-open",
        )
        helper_evs = [
            e for e in Conversation(self.ctx, str(self.repo), slug=self.slug).events()
            if e.get("type") == "helper" and e.get("helper") == "land-gamma-open"
        ]
        self.assertEqual(len(helper_evs), 1)
        self.assertTrue(helper_evs[0]["wake"])

    def test_ordinary_exec_deploy_helper_on_merged_task_is_not_silently_closed_by_stop_hook(self) -> None:
        self._make_branch_task("gamma-deployed", "feat/deployed", status="merged")
        started = Helpers(self.ctx).start(HelperStartRequest(
            prompt="Deploy merged release to staging",
            name="deploy-gamma",
            exec_mode=True,
            async_=True,
            pm=True,
            repo=str(self.repo),
            cwd=str(self.repo),
            for_task="gamma-deployed",
        ))
        hterm = started.terminal
        entry = next(h for h in helper_entries(self.ctx.store.registration(self.slug)) if h["terminal"] == hterm)
        self.assertFalse(entry.get("land_helper"))
        self.assertEqual(entry.get("for_task"), "gamma-deployed")

        # On first Claude Stop without calling `helper done`, the ordinary exec deploy helper MUST be nudged
        # (NOT silently finalized as done and swallowed).
        self.ctx.pane = f"hc:{hterm}"
        self.ctx.hc_terminal = hterm
        self.ctx.caller = None
        self.ctx.env["CLAUDE_CODE_SESSION_ID"] = "sess-deploy-helper"
        stop_res = Helpers(self.ctx).handle_stop_hook({"stop_hook_active": False})
        self.assertFalse(stop_res.finalized)
        self.assertIsNotNone(stop_res.block_payload)
        self.assertEqual(stop_res.block_payload.get("decision"), "block")

        still_running = next(h for h in helper_entries(self.ctx.store.registration(self.slug)) if h["terminal"] == hterm)
        self.assertEqual(still_running["status"], "running")

        # When the deploy helper actually finishes via `helper done`, it MUST wake the PM with its report.
        Helpers(self.ctx).done(text="Deployed gamma-deployed cleanly.")
        helper_evs = [
            e for e in Conversation(self.ctx, str(self.repo), slug=self.slug).events()
            if e.get("type") == "helper" and e.get("helper") == "deploy-gamma"
        ]
        self.assertEqual(len(helper_evs), 1)
        self.assertTrue(helper_evs[0]["wake"])


if __name__ == "__main__":
    unittest.main()
