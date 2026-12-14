"""Regression tests for finished idle worker auto-reap (`reap_finished_workers_for` + deliver/watch throttling)."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

TESTS_DIR = Path(__file__).resolve().parent
SCRIPTS_DIR = TESTS_DIR.parent / "src"
for _p in (str(TESTS_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fakes import FakeClock, FakeHc, FakeProcs, FakeTui, make_ctx  # noqa: E402
from pmlib.events.deliverer import Deliverer, WORKER_REAP_INTERVAL_S  # noqa: E402
from pmlib.events.inbox import InboxWatcher  # noqa: E402
from pmlib.ledger.ledger import Ledger  # noqa: E402
from pmlib.project.conversation import Conversation  # noqa: E402
from pmlib.workers.lifecycle import (  # noqa: E402
    DEFAULT_FINISHED_WORKER_IDLE_TTL_MINUTES,
    finished_worker_idle_ttl_minutes_for,
    reap_finished_workers_for,
)
from pmlib.workers.service import Workers  # noqa: E402


class _NoOpChanges:
    def __init__(self) -> None:
        self.terminals: set[str] = set()

    def wait(self, timeout: float = 0) -> bool:
        return False


class AutoReapFinishedWorkersTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="pm-auto-reap-")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.repo = self.root / "demo-repo"
        self.repo.mkdir()

    def _ctx(
        self,
        *,
        name: str = "home",
        pane: str = "",
        terminals: dict | None = None,
        config: dict | None = None,
        clock: FakeClock | None = None,
        procs: FakeProcs | None = None,
    ):
        clk = clock if clock is not None else FakeClock()
        hc = FakeHc(terminals=terminals or {}, clock=clk)
        return make_ctx(
            self.root / name,
            pane=pane,
            hc=hc,
            tui=FakeTui(server_ok=False),
            procs=procs,
            config=config if config is not None else {},
            clock=clk,
        )

    def _save_task(self, ctx, rec: dict) -> None:
        ctx.store.change_task(rec["id"], lambda _cur, r=rec: dict(r))

    def _save_reg(self, ctx, slug: str, rec: dict) -> None:
        ctx.store.change_registration(slug, lambda _cur, r=rec: dict(r))

    def _task_record(
        self,
        tid: str,
        *,
        status: str = "done",
        term: str = "t9",
        dispatched: bool = True,
        review_of: str = "",
        updated: str = "2026-10-10 08:00",
        extra: dict | None = None,
    ) -> dict:
        rec = {
            "id": tid,
            "project": "demo",
            "project_slug": "demo",
            "repo": str(self.repo),
            "status": status,
            "owner": "pm-demo",
            "base": "main",
            "created": updated,
            "updated": updated,
            "title": f"Task {tid}",
            "pane": f"hc:{term}" if term else "",
            "workspace": "ws-1" if term else "",
            "worker_pane": f"hc:{term}" if term else "",
            "endpoint": {"runtime": "hc", "terminal": term, "workspace": "ws-1"} if term else None,
            "dispatched": dispatched,
            "log": [{"at": updated, "by": f"hc:{term}", "text": f"status={status}"}],
        }
        if not term:
            rec.pop("endpoint", None)
            rec.pop("worker_pane", None)
        if review_of:
            rec["review_of"] = review_of
        if extra:
            rec.update(extra)
        return rec

    def _idle_ms(self, clock: FakeClock, minutes: float) -> int:
        return int((clock.time() - minutes * 60.0) * 1000)

    def _live_term(
        self,
        clock: FakeClock,
        tid: str,
        *,
        agent_state: str = "idle",
        idle_minutes: float = 35.0,
        labels: dict | None = None,
        extra: dict | None = None,
    ) -> dict:
        row = {
            "state": "live",
            "status": {"state": agent_state} if agent_state is not None else None,
            "status_ms": self._idle_ms(clock, idle_minutes),
            "created_ms": self._idle_ms(clock, idle_minutes + 10.0),
            "labels": {"task": tid} if labels is None else labels,
        }
        if extra:
            row.update(extra)
        return row

    def test_ttl_config_resolution(self) -> None:
        self.assertEqual(finished_worker_idle_ttl_minutes_for(self._ctx(name="c1", config={})), float(DEFAULT_FINISHED_WORKER_IDLE_TTL_MINUTES))
        self.assertEqual(finished_worker_idle_ttl_minutes_for(self._ctx(name="c2", config={"workers": {"finished_worker_idle_ttl_minutes": 15}})), 15.0)
        self.assertEqual(finished_worker_idle_ttl_minutes_for(self._ctx(name="c3", config={"finished_worker_idle_ttl_minutes": 20})), 20.0)
        self.assertEqual(
            finished_worker_idle_ttl_minutes_for(
                self._ctx(
                    name="c4",
                    config={"finished_worker_idle_ttl_minutes": 20, "workers": {"finished_worker_idle_ttl_minutes": 12}},
                )
            ),
            12.0,
        )
        for disabled_val in (0, -1, -30, False):
            ctx = self._ctx(name=f"dis-{disabled_val}", config={"workers": {"finished_worker_idle_ttl_minutes": disabled_val}})
            self.assertEqual(finished_worker_idle_ttl_minutes_for(ctx), 0.0, disabled_val)
        for fallback_val in (None, True, "bad", float("nan"), float("inf")):
            ctx = self._ctx(name=f"fb-{fallback_val}", config={"workers": {"finished_worker_idle_ttl_minutes": fallback_val}})
            self.assertEqual(finished_worker_idle_ttl_minutes_for(ctx), 30.0, fallback_val)

    def test_reaps_all_terminal_statuses_past_ttl_and_cleans_pane_and_logs(self) -> None:
        clock = FakeClock()
        statuses = ("done", "merged", "abandoned", "released")
        terms = {
            f"t{i}": self._live_term(clock, f"demo-{st}", agent_state="idle", idle_minutes=35.0)
            for i, st in enumerate(statuses, start=1)
        }
        ctx = self._ctx(terminals=terms, clock=clock)
        for i, st in enumerate(statuses, start=1):
            self._save_task(ctx, self._task_record(f"demo-{st}", status=st, term=f"t{i}", updated="2026-10-10 08:00"))

        reaped = Workers(ctx).reap_finished_workers()
        self.assertEqual({r["task"] for r in reaped}, {f"demo-{st}" for st in statuses})
        self.assertEqual({r["terminal"] for r in reaped}, {"t1", "t2", "t3", "t4"})

        for i, st in enumerate(statuses, start=1):
            tid = f"demo-{st}"
            self.assertNotIn(f"t{i}", ctx.hc.terminals)
            saved = ctx.store.task(tid)
            assert saved is not None
            self.assertEqual(saved["pane"], "")
            self.assertEqual(saved["workspace"], "")
            self.assertNotIn("worker_pane", saved)
            self.assertNotIn("endpoint", saved)
            self.assertEqual(saved["updated"], "2026-10-10 08:00")  # archive clock not bumped
            self.assertEqual(saved["closed"]["pane"], f"hc:t{i}")
            self.assertEqual(saved["closed"]["why"], "auto-reap")
            self.assertEqual(saved["log"][-1]["by"], "auto-reap")
            self.assertIn(f"hc:t{i}", saved["log"][-1]["text"])

        events = Conversation(ctx, self.repo, slug="demo").events()
        reap_events = [e for e in events if e.get("source") == "auto-reap"]
        self.assertEqual(len(reap_events), 4)
        self.assertTrue(all(e.get("wake") is False for e in reap_events))

        # Second call hits zero-hc-call fast path since stale panes were cleared.
        hc_calls_before = len(ctx.hc.calls)
        self.assertEqual(Workers(ctx).reap_finished_workers(), [])
        self.assertEqual(len(ctx.hc.calls), hc_calls_before)

    def test_reaps_completed_review_deploy_and_readonly_workers_but_keeps_review_parent(self) -> None:
        clock = FakeClock()
        terms = {
            "t1": self._live_term(clock, "demo-main", idle_minutes=60.0),
            "t2": self._live_term(clock, "demo-main-review", idle_minutes=35.0),
            "t3": self._live_term(clock, "demo-deploy", idle_minutes=40.0),
            "t4": self._live_term(clock, "demo-readonly", idle_minutes=45.0),
        }
        ctx = self._ctx(terminals=terms, clock=clock)
        # Main task is still in `review` -> MUST NOT be closed!
        self._save_task(ctx, self._task_record("demo-main", status="review", term="t1"))
        # Its review sub-task is `done` -> reviewer terminal IS reaped!
        self._save_task(ctx, 
            self._task_record("demo-main-review", status="done", term="t2", dispatched=False, review_of="demo-main")
        )
        # One-off deploy / readonly workers in `done` -> reaped!
        self._save_task(ctx, self._task_record("demo-deploy", status="done", term="t3", extra={"brief_mode": "deploy"}))
        self._save_task(ctx, self._task_record("demo-readonly", status="done", term="t4", extra={"brief_mode": "readonly"}))

        reaped = reap_finished_workers_for(ctx)
        self.assertEqual({r["task"] for r in reaped}, {"demo-main-review", "demo-deploy", "demo-readonly"})
        self.assertIn("t1", ctx.hc.terminals)  # parent in `review` untouched
        self.assertEqual(ctx.store.task("demo-main")["pane"], "hc:t1")
        for closed_term in ("t2", "t3", "t4"):
            self.assertNotIn(closed_term, ctx.hc.terminals)

    def test_under_ttl_is_not_reaped_and_expires_after_clock_advances(self) -> None:
        clock = FakeClock()
        ctx = self._ctx(
            terminals={"t9": self._live_term(clock, "demo-1", idle_minutes=29.0)},
            clock=clock,
        )
        self._save_task(ctx, self._task_record("demo-1", status="done", term="t9"))

        self.assertEqual(reap_finished_workers_for(ctx), [])
        self.assertIn("t9", ctx.hc.terminals)
        self.assertEqual(ctx.store.task("demo-1")["pane"], "hc:t9")

        clock.advance(60.0)  # now 30m idle == default 30m TTL
        reaped = reap_finished_workers_for(ctx)
        self.assertEqual(len(reaped), 1)
        self.assertEqual(reaped[0]["task"], "demo-1")
        self.assertNotIn("t9", ctx.hc.terminals)
        self.assertEqual(ctx.store.task("demo-1")["pane"], "")

    def test_working_blocked_error_unknown_and_background_work_are_never_reaped(self) -> None:
        clock = FakeClock()
        terms = {
            "t1": self._live_term(clock, "demo-working", agent_state="working", idle_minutes=120.0),
            "t2": self._live_term(clock, "demo-blocked", agent_state="blocked", idle_minutes=120.0),
            "t3": self._live_term(clock, "demo-error", agent_state="error", idle_minutes=120.0),
            "t4": self._live_term(clock, "demo-nostat", agent_state=None, idle_minutes=120.0),
            "t5": self._live_term(clock, "demo-bg", agent_state="idle", idle_minutes=120.0, extra={"pid": 5555}),
            "t6": self._live_term(
                clock,
                "demo-rec-working",
                agent_state=None,
                idle_minutes=120.0,
                extra={"records": {"codex/turn": {"state": "working"}}},
            ),
        }
        procs = FakeProcs(self.root / "bg-home", background_work={5555: ["pytest -q"]})
        ctx = self._ctx(name="bg-home", terminals=terms, clock=clock, procs=procs)
        for i, suffix in enumerate(("working", "blocked", "error", "nostat", "bg", "rec-working"), start=1):
            self._save_task(ctx, self._task_record(f"demo-{suffix}", status="done", term=f"t{i}"))

        self.assertEqual(reap_finished_workers_for(ctx), [])
        for i in range(1, 7):
            self.assertIn(f"t{i}", ctx.hc.terminals)

    def test_active_statuses_pm_seats_and_unowned_terminals_are_never_reaped(self) -> None:
        clock = FakeClock()
        active_statuses = ("in_progress", "review", "blocked", "paused", "proposed")
        terms: dict[str, dict] = {}
        for i, st in enumerate(active_statuses, start=1):
            terms[f"t_act_{i}"] = self._live_term(clock, f"demo-{st}", idle_minutes=180.0)
        # PM seat cases (even if a broken closed task somehow points at them!)
        terms["t_pm_lbl"] = self._live_term(clock, "demo-pm-lbl", idle_minutes=180.0, labels={"pm": "demo", "task": "demo-pm-lbl"})
        terms["t_pm_role"] = self._live_term(clock, "demo-pm-role", idle_minutes=180.0, labels={"dudu.role": "pm", "task": "demo-pm-role"})
        terms["t_pm_reg"] = self._live_term(clock, "demo-pm-reg", idle_minutes=180.0, labels={"task": "demo-pm-reg"})
        terms["t_self"] = self._live_term(clock, "demo-self", idle_minutes=180.0, labels={"task": "demo-self"})
        # Unowned / mismatched / protected-role / user-own / remote / shared / active-review / active-helper
        terms["t_nolbl"] = self._live_term(clock, "demo-nolbl", idle_minutes=180.0, labels={})
        terms["t_wrong"] = self._live_term(clock, "demo-wrong", idle_minutes=180.0, labels={"task": "some-other-task"})
        terms["t_quick"] = self._live_term(clock, "demo-quick", idle_minutes=180.0, labels={"task": "demo-quick", "quick": "q-1"})
        terms["t_helper_lbl"] = self._live_term(clock, "demo-hlbl", idle_minutes=180.0, labels={"task": "demo-hlbl", "helper": "h1"})
        terms["t_user"] = self._live_term(clock, "demo-user", idle_minutes=180.0, labels={"task": "demo-user"})
        terms["t_shared"] = self._live_term(clock, "demo-shared-done", idle_minutes=180.0, labels={"task": "demo-shared-done"})
        terms["t_has_rev"] = self._live_term(clock, "demo-has-rev", idle_minutes=180.0, labels={"task": "demo-has-rev"})
        terms["t_has_hlp"] = self._live_term(clock, "demo-has-hlp", idle_minutes=180.0, labels={"task": "demo-has-hlp"})
        terms["t_notime"] = {
            "state": "live",
            "status": {"state": "idle"},
            "status_ms": 0,
            "created_ms": 0,
            "labels": {"task": "demo-notime"},
        }

        ctx = self._ctx(pane="hc:t_self", terminals=terms, clock=clock)
        # Register PM seat on t_pm_reg
        self._save_reg(ctx, "demo", {
            "name": "pm-demo",
            "slug": "demo",
            "repo": str(self.repo),
            "runtime": "hc",
            "terminal": "t_pm_reg",
            "pane": "hc:t_pm_reg",
        })

        for i, st in enumerate(active_statuses, start=1):
            self._save_task(ctx, self._task_record(f"demo-{st}", status=st, term=f"t_act_{i}"))
        self._save_task(ctx, self._task_record("demo-pm-lbl", status="done", term="t_pm_lbl"))
        self._save_task(ctx, self._task_record("demo-pm-role", status="done", term="t_pm_role"))
        self._save_task(ctx, self._task_record("demo-pm-reg", status="done", term="t_pm_reg"))
        self._save_task(ctx, self._task_record("demo-self", status="done", term="t_self"))
        self._save_task(ctx, self._task_record("demo-nolbl", status="done", term="t_nolbl"))
        self._save_task(ctx, self._task_record("demo-wrong", status="done", term="t_wrong"))
        self._save_task(ctx, self._task_record("demo-quick", status="done", term="t_quick"))
        self._save_task(ctx, self._task_record("demo-hlbl", status="done", term="t_helper_lbl"))
        self._save_task(ctx, self._task_record("demo-user", status="done", term="t_user", dispatched=False))
        self._save_task(ctx, self._task_record("demo-remote", status="done", term="box/t99", extra={"machine": "box"}))
        self._save_task(ctx, self._task_record("demo-shared-done", status="done", term="t_shared"))
        self._save_task(ctx, self._task_record("demo-shared-open", status="in_progress", term="t_shared"))
        self._save_task(ctx, self._task_record("demo-has-rev", status="done", term="t_has_rev"))
        self._save_task(ctx, 
            self._task_record("demo-has-rev-review", status="in_progress", term="t_rev_run", dispatched=False, review_of="demo-has-rev")
        )
        self._save_task(ctx, 
            self._task_record(
                "demo-has-hlp",
                status="done",
                term="t_has_hlp",
                extra={"helpers": [{"name": "check", "status": "running", "terminal": "th1"}]},
            )
        )
        self._save_task(ctx, self._task_record("demo-notime", status="done", term="t_notime"))

        self.assertEqual(reap_finished_workers_for(ctx), [])
        for term in terms:
            self.assertIn(term, ctx.hc.terminals, f"must never reap protected terminal {term}")

    def test_ttl_zero_or_negative_disables_auto_reap_with_zero_hc_calls(self) -> None:
        for ttl in (0, -10, False):
            clock = FakeClock()
            ctx = self._ctx(
                name=f"ttl-{ttl}",
                terminals={"t9": self._live_term(clock, "demo-1", idle_minutes=240.0)},
                config={"workers": {"finished_worker_idle_ttl_minutes": ttl}},
                clock=clock,
            )
            self._save_task(ctx, self._task_record("demo-1", status="done", term="t9"))
            self.assertEqual(reap_finished_workers_for(ctx), [])
            self.assertIn("t9", ctx.hc.terminals)
            self.assertEqual(ctx.hc.calls, [])

    def test_failed_hc_kill_does_not_clear_task_pane(self) -> None:
        clock = FakeClock()
        ctx = self._ctx(
            terminals={"t9": self._live_term(clock, "demo-1", idle_minutes=60.0)},
            clock=clock,
        )
        self._save_task(ctx, self._task_record("demo-1", status="done", term="t9"))
        ctx.hc.kill = lambda _term: None  # simulate hc kill failure

        self.assertEqual(reap_finished_workers_for(ctx), [])
        self.assertEqual(ctx.store.task("demo-1")["pane"], "hc:t9")

    def test_deliverer_look_throttles_worker_reap_and_reaps_after_interval(self) -> None:
        clock = FakeClock()
        terms = {
            "tpm": {"address": "tpm", "state": "live", "status": {"state": "idle"}, "labels": {"pm": "demo"}},
            "t1": self._live_term(clock, "demo-1", idle_minutes=45.0),
            "t2": self._live_term(clock, "demo-2", idle_minutes=28.0),  # under 30m TTL initially
        }
        ctx = self._ctx(terminals=terms, clock=clock)
        self._save_reg(ctx, "demo", {
            "name": "pm-demo",
            "slug": "demo",
            "repo": str(self.repo),
            "runtime": "hc",
            "terminal": "tpm",
            "pane": "hc:tpm",
        })
        self._save_task(ctx, self._task_record("demo-1", status="done", term="t1"))
        self._save_task(ctx, self._task_record("demo-2", status="merged", term="t2"))

        reap_calls: list[int] = []

        def _reaper(project=None, *, candidates=None):
            reap_calls.append(1)
            return reap_finished_workers_for(ctx, project=project, candidates=candidates)

        deliverer = Deliverer(ctx, self.repo, slug="demo", finished_worker_reaper=_reaper)
        changes = _NoOpChanges()

        # First look runs reaper: reaps t1 (45m >= 30m), keeps t2 (28m < 30m) and PM tpm.
        deliverer.look(changes, {}, {})
        self.assertEqual(len(reap_calls), 1)
        self.assertNotIn("t1", ctx.hc.terminals)
        self.assertIn("t2", ctx.hc.terminals)
        self.assertIn("tpm", ctx.hc.terminals)

        # Within throttle window (200s < 300s): reaper is NOT called again even though t2 is now >30m idle.
        clock.advance(200.0)
        deliverer.look(changes, {}, {})
        self.assertEqual(len(reap_calls), 1)
        self.assertIn("t2", ctx.hc.terminals)

        # After throttle interval elapses (>= 300s total): reaper runs again and reaps t2.
        clock.advance(WORKER_REAP_INTERVAL_S - 199.0)
        deliverer.look(changes, {}, {})
        self.assertEqual(len(reap_calls), 2)
        self.assertNotIn("t2", ctx.hc.terminals)
        self.assertIn("tpm", ctx.hc.terminals)

    def test_reaps_exited_and_shell_fallback_terminals_past_ttl(self) -> None:
        clock = FakeClock()
        terms = {
            "t_exited": {
                "state": "finished",
                "finished_ms": self._idle_ms(clock, 35.0),
                "labels": {"task": "demo-exited"},
            },
            "t_shell": {
                "state": "live",
                "status": None,
                "argv": ["/bin/zsh"],
                "foreground": {"argv": ["zsh"]},
                "status_ms": self._idle_ms(clock, 35.0),
                "labels": {"task": "demo-shell"},
            },
            "t_reported_gone": {
                "state": "live",
                "status": None,
                "reported": True,
                "status_ms": self._idle_ms(clock, 35.0),
                "labels": {"task": "demo-reported-gone"},
            },
        }
        ctx = self._ctx(terminals=terms, clock=clock)
        self._save_task(ctx, self._task_record("demo-exited", status="done", term="t_exited"))
        self._save_task(ctx, self._task_record("demo-shell", status="merged", term="t_shell"))
        self._save_task(ctx, self._task_record("demo-reported-gone", status="abandoned", term="t_reported_gone"))

        reaped = reap_finished_workers_for(ctx)
        self.assertEqual({r["task"] for r in reaped}, {"demo-exited", "demo-shell", "demo-reported-gone"})
        for term in terms:
            self.assertNotIn(term, ctx.hc.terminals)

    def test_inbox_watch_invokes_reaper_with_throttle(self) -> None:
        clock = FakeClock()
        ctx = self._ctx(
            terminals={
                "t9": self._live_term(clock, "demo-1", idle_minutes=45.0),
                "t10": self._live_term(clock, "demo-2", idle_minutes=28.0),
            },
            clock=clock,
        )
        self._save_reg(ctx, "demo", {
            "name": "pm-demo",
            "slug": "demo",
            "repo": str(self.repo),
            "runtime": "tui",
            "pane": "pane-pm",
        })
        self._save_task(ctx, self._task_record("demo-1", status="done", term="t9"))
        self._save_task(ctx, self._task_record("demo-2", status="done", term="t10"))
        reap_calls: list[str] = []

        def _reaper(project=None, *, candidates=None):
            reap_calls.append(str(project or ""))
            return reap_finished_workers_for(ctx, project=project, candidates=candidates)

        ctx.finished_worker_reaper = _reaper
        inbox_path = ctx.home.inbox_log("pm-demo")
        inbox_path.parent.mkdir(parents=True, exist_ok=True)
        inbox_path.write_text("", encoding="utf-8")
        ctx.home.inbox_offset("pm-demo").write_text("0", encoding="utf-8")

        # Run watch for 320s with FakeClock advancing inside changes.wait -> reaper fires at t=0 and t>=300s (2 calls total).
        res = InboxWatcher(ctx).watch({"name": "pm-demo", "repo": str(self.repo), "slug": "demo"}, timeout=320, interval=60)
        self.assertEqual(res.kind, "timeout")
        self.assertEqual(len(reap_calls), 2)
        self.assertNotIn("t9", ctx.hc.terminals)
        self.assertNotIn("t10", ctx.hc.terminals)
        self.assertEqual(ctx.store.task("demo-1")["pane"], "")
        self.assertEqual(ctx.store.task("demo-2")["pane"], "")

    def test_context_from_env_wires_finished_worker_reaper(self) -> None:
        code = (
            "import json, sys; "
            f"sys.path.insert(0, {str(SCRIPTS_DIR)!r}); "
            "from pmlib.context import Context; "
            "ctx = Context.from_env(); "
            "print(json.dumps({'wired': callable(ctx.finished_worker_reaper)}))"
        )
        env = {**os.environ, "PM_HOME": str(self.root / "fresh-env-home")}
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True)
        payload = json.loads(proc.stdout)
        self.assertTrue(payload["wired"])


if __name__ == "__main__":
    unittest.main()
