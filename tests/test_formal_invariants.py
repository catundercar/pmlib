"""Formal implicit-invariant specifications & bounded exhaustive counterexample search.

Uses bounded BFS/DFS state-machine model checking and exhaustive Cartesian boundary search
(standard-library only) to verify five core invariant domains of dudu's backend (`pmlib`):

  1. Task state machine (`apply_transition`) & pure turn reducer (`turn_reducer.reduce`/`tick`)
  2. Worker & QuickSession reap safety (`reap_finished_workers_for`, `QuickSessions.reap_idle_terminals`)
  3. Deliver cursor monotonicity, at-least-once delivery, dedup & envelope/stretch agreement
  4. QuickSession `prompts_pending` eventual convergence under all terminal/transcript/idle paths
  5. Ledger atomicity, fail-closed corruption handling, seq monotonicity & schema closure

Any counterexample found during Stage 1 is fixed in `pmlib` and kept here as an executable
formal verification + regression proof.
"""
from __future__ import annotations

from collections import deque
import copy
import datetime
import itertools
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from typing import Any

TESTS_DIR = Path(__file__).resolve().parent
SCRIPTS_DIR = TESTS_DIR.parent / "src"
for _p in (str(TESTS_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fakes import FakeClock, FakeHc, FakeTui, make_ctx  # noqa: E402
from pmlib import osutil, store as store_mod  # noqa: E402
from pmlib.events.deliver import (  # noqa: E402
    MAX_RECEIVED_RANGES,
    Delivery,
    _add_range,
    _is_covered,
    _normalize_ranges,
    batch_stretch,
    prompt_kind,
)
from pmlib.ledger.question import QUESTION_FIELDS  # noqa: E402
from pmlib.ledger.task import ACTIVE, CLOSED, Task  # noqa: E402
from pmlib.ledger.transition import (  # noqa: E402
    APPLIED_KEYS_KEPT,
    Transition,
    TransitionHooks,
    TransitionPlan,
    UpdateRequest,
    apply_transition,
)
from pmlib.project.turn_reducer import (  # noqa: E402
    ACTIVE_TURN_PHASES,
    default_state_v2,
    reduce as reduce_turn,
    tick as tick_turn,
)
from pmlib.quick.service import PENDING_PROMPT_IDLE_GRACE_MS, QuickSessions  # noqa: E402
from pmlib.quick.store import write_session  # noqa: E402
from pmlib.workers.lifecycle import reap_finished_workers_for  # noqa: E402


# ── Domain 1: Task State Machine & Turn Reducer Bounded BFS Model Checker ─────

class TestTaskAndTurnStateMachineFormal(unittest.TestCase):
    """Bounded exhaustive BFS over task transitions and turn_reducer states."""

    def test_bfs_apply_transition_invariants(self) -> None:
        # INV-T0: ACTIVE and CLOSED partition statuses cleanly with zero overlap.
        self.assertEqual(set(ACTIVE) & set(CLOSED), set())
        all_statuses = tuple(ACTIVE) + tuple(CLOSED)

        hooks = TransitionHooks(
            blocked_by_worker=lambda t: bool(t.get("_worker_blocked")),
            is_pm_caller=lambda _t: True,
            wake_fields=lambda _t, moved, reported, **_kw: {"source": "pm", "wake": bool(moved or reported)},
            decide_review=lambda _t, _c: (False, "", ""),
            round_starts=lambda _t, _term, _turn: None,
            remember_session=lambda _t: None,
        )

        # Actions explored by BFS from initial task states
        actions: list[tuple[str, dict[str, Any]]] = [
            ("to_in_progress", {"status": "in_progress", "note": "start"}),
            ("to_blocked_q", {"status": "blocked", "note": "need decision", "options": ["A", "B"]}),
            ("auto_resume", {"auto_resume_blocked": True, "note": "answer A"}),
            ("to_review", {"status": "review", "note": "ready"}),
            ("to_merged", {"status": "merged", "note": "landed"}),
            ("to_done", {"status": "done", "note": "finished"}),
            ("to_abandoned", {"status": "abandoned", "note": "dropped"}),
            ("to_paused", {"status": "paused", "note": "paused"}),
        ]

        def _abstract_key(t: dict[str, Any]) -> tuple[Any, ...]:
            return (
                t.get("status"),
                bool(t.get("_worker_blocked")),
                bool(t.get("options")),
                bool(t.get("paused_from")),
                bool(t.get("escalating")),
                bool(t.get("adopting")),
            )

        seeds = [
            {"id": "t-1", "title": "T", "status": "proposed", "paused_from": "in_progress", "escalating": True, "log": []},
            {"id": "t-1", "title": "T", "status": "blocked", "_worker_blocked": True, "options": ["X"], "adopting": True, "log": []},
            {"id": "t-1", "title": "T", "status": "blocked", "_worker_blocked": False, "options": ["X"], "log": []},
        ]

        visited: set[tuple[Any, ...]] = set()
        queue: deque[tuple[dict[str, Any], int, list[str]]] = deque()
        for idx, s in enumerate(seeds):
            k = _abstract_key(s)
            visited.add(k)
            queue.append((s, 0, [f"seed:{idx}"]))

        explored_transitions = 0
        max_depth = 3
        while queue:
            cur_task, depth, trace = queue.popleft()
            if depth >= max_depth:
                continue
            for act_name, spec in actions:
                explored_transitions += 1
                t = copy.deepcopy(cur_task)
                prev_status = t["status"]
                was_worker_blocked = (prev_status == "blocked") and bool(t.get("_worker_blocked"))
                req = UpdateRequest(
                    id="t-1",
                    status=spec.get("status"),
                    note=spec.get("note"),
                    option=spec.get("options"),
                )
                asked = {"options": list(spec["options"])} if spec.get("options") else {}
                plan = TransitionPlan(
                    request=req,
                    fields=req.field_values(),
                    options=list(spec.get("options") or ()),
                    asked=asked,
                    auto_resume_blocked=bool(spec.get("auto_resume_blocked")),
                    idem_key=f"k-{depth}-{act_name}",
                )
                res = Transition(plan=plan)
                apply_transition(t, plan, hooks, lambda x, txt, **_kw: x.setdefault("log", []).append({"text": txt}), "2026-12-07 12:00", res)

                # INV-T1: status always valid
                self.assertIn(t["status"], all_statuses, f"invalid status after {trace + [act_name]}")
                # INV-T2: transient flags cleared on any status change
                if res.status_changed:
                    for stale_flag in ("paused_from", "escalating", "adopting"):
                        self.assertNotIn(stale_flag, t, f"{stale_flag} leaked after {trace + [act_name]}")
                    if not spec.get("options"):
                        for qf in QUESTION_FIELDS:
                            self.assertNotIn(qf, t, f"question field {qf} leaked after {trace + [act_name]}")
                # INV-T3: auto_resume_blocked only resumes worker-blocked tasks
                if act_name == "auto_resume":
                    if was_worker_blocked:
                        self.assertEqual(t["status"], "in_progress", f"failed auto_resume on {trace}")
                    else:
                        self.assertEqual(t["status"], prev_status, f"spurious auto_resume on {trace}")
                # INV-T4: applied_reports / last_applied_keys structural consistency
                keys_order = t.get("last_applied_keys") or []
                applied_map = t.get("applied_reports") or {}
                self.assertLessEqual(len(keys_order), APPLIED_KEYS_KEPT)
                self.assertEqual(set(keys_order), set(applied_map.keys()))

                ak = _abstract_key(t)
                if ak not in visited:
                    visited.add(ak)
                    queue.append((t, depth + 1, trace + [act_name]))

        self.assertGreater(explored_transitions, 80)

    def test_bfs_turn_reducer_invariants(self) -> None:
        """Bounded BFS over pure `turn_reducer.reduce` & `tick` verifying phase/seq/purity/monotonicity."""
        valid_phases = set(ACTIVE_TURN_PHASES) | {"idle", "recovering"}
        t0 = 1_700_000_000_000

        def _obs_catalog(step_t: int) -> list[tuple[str, dict[str, Any] | None]]:
            return [
                ("prompt", {"kind": "hook_prompt", "t": step_t, "prompt": "do work", "endpoint_uid": "hc:local:t1", "epoch": 1}),
                ("send_sub", {"kind": "send_submitted", "t": step_t, "started_turn": True, "endpoint_uid": "hc:local:t1", "epoch": 1}),
                ("tool", {"kind": "hook_tool", "t": step_t, "tool": "Bash", "endpoint_uid": "hc:local:t1", "epoch": 1}),
                ("step_tool", {"kind": "step_tool", "t": step_t, "tool": "Bash", "endpoint_uid": "hc:local:t1", "epoch": 1}),
                ("reply", {"kind": "step_reply", "t": step_t, "text": "done", "endpoint_uid": "hc:local:t1", "epoch": 1}),
                ("stop_norep", {"kind": "hook_stop", "t": step_t, "has_reply": False, "endpoint_uid": "hc:local:t1", "epoch": 1}),
                ("stop_rep", {"kind": "hook_stop", "t": step_t, "has_reply": True, "endpoint_uid": "hc:local:t1", "epoch": 1}),
                ("term_idle", {"kind": "terminal_status", "t": step_t, "live_state": "live", "agent_state": "idle", "endpoint_uid": "hc:local:t1", "epoch": 1}),
                ("term_work", {"kind": "terminal_status", "t": step_t, "live_state": "live", "agent_state": "working", "endpoint_uid": "hc:local:t1", "epoch": 1}),
                ("term_blk", {"kind": "terminal_status", "t": step_t, "live_state": "live", "agent_state": "blocked", "endpoint_uid": "hc:local:t1", "epoch": 1}),
                ("tick_30s", None),
            ]

        def _state_sig(st: dict[str, Any]) -> tuple[Any, ...]:
            turn = st["turn"]
            inc = st.get("incident") or {}
            return (
                turn.get("phase"),
                turn.get("health"),
                bool(turn.get("hook_confirmed")),
                bool(turn.get("provisional")),
                bool(turn.get("evidence", {}).get("step", {}).get("ended")),
                inc.get("kind") if isinstance(inc, dict) else None,
                inc.get("status") if isinstance(inc, dict) else None,
            )

        init = default_state_v2()
        visited = {_state_sig(init)}
        queue: deque[tuple[dict[str, Any], int, int, list[str]]] = deque([(init, 0, t0, [])])
        checked = 0
        max_depth = 4

        while queue:
            cur, depth, cur_t, trace = queue.popleft()
            if depth >= max_depth:
                continue
            prev_seq = int(cur["turn"].get("seq") or 0)
            prev_updated = int(cur.get("updated_ms") or 0)
            for name, obs in _obs_catalog(cur_t + 5_000):
                checked += 1
                # Purity check: input state must not be mutated
                before_snapshot = copy.deepcopy(cur)
                if obs is None:
                    nxt, _cmds = tick_turn(cur, cur_t + 30_000)
                    nxt_t = cur_t + 30_000
                else:
                    nxt = reduce_turn(cur, obs)
                    nxt_t = cur_t + 5_000
                self.assertEqual(cur, before_snapshot, f"turn_reducer mutated input state on {trace + [name]}")

                # Determinism check
                if obs is None:
                    nxt2, _ = tick_turn(cur, cur_t + 30_000)
                else:
                    nxt2 = reduce_turn(cur, obs)
                self.assertEqual(nxt, nxt2, f"non-deterministic reducer on {trace + [name]}")

                # Phase closure
                phase = nxt["turn"].get("phase")
                self.assertIn(phase, valid_phases, f"illegal turn phase {phase!r} on {trace + [name]}")

                # Monotonic seq & updated_ms
                self.assertGreaterEqual(int(nxt["turn"].get("seq") or 0), prev_seq, f"turn.seq regressed on {trace + [name]}")
                self.assertGreaterEqual(int(nxt.get("updated_ms") or 0), prev_updated, f"updated_ms regressed on {trace + [name]}")

                # Budget consistency: over_hard => over
                b = nxt["turn"].get("budget") or {}
                if b.get("over_hard"):
                    self.assertTrue(b.get("over"), f"budget.over_hard without budget.over on {trace + [name]}")

                sig = _state_sig(nxt)
                if sig not in visited:
                    visited.add(sig)
                    queue.append((nxt, depth + 1, nxt_t, trace + [name]))

        self.assertGreater(checked, 60)


# ── Domain 2: Worker & Quick Reap Exhaustive Boundary & Race Search ───────────

class TestReapSafetyFormal(unittest.TestCase):
    """Exhaustive boundary & concurrency-race model check for worker and quick reapers."""

    def test_reap_finished_workers_exhaustive_boundary_and_race(self) -> None:
        """Verify zero unsafe kills and zero crashes across NaN/Inf TTL, unknown states, and TOCTOU helper race."""
        # 1. Exhaustive config boundary check: NaN, +Inf, -Inf, 0, -5, "nan", "inf" must NEVER crash or reap
        for bad_ttl in (0, -1, float("nan"), float("inf"), float("-inf"), "nan", "inf", "bad"):
            with tempfile.TemporaryDirectory(prefix="formal-reap-ttl-") as td:
                root = Path(td)
                repo = root / "repo"
                repo.mkdir()
                clock = FakeClock(datetime.datetime(2026, 12, 7, 12, 0, 0))
                now_ms = int(clock.time() * 1000)
                hc = FakeHc(
                    terminals={
                        "tw1": {
                            "address": "tw1",
                            "state": "live",
                            "labels": {"task": "demo-t1"},
                            "status": {"state": "idle"},
                            "status_ms": now_ms - 120 * 60_000,
                            "created_ms": now_ms - 180 * 60_000,
                        }
                    },
                    clock=clock,
                )
                ctx = make_ctx(
                    root / "home",
                    hc=hc,
                    tui=FakeTui(server_ok=False),
                    clock=clock,
                    config={"workers": {"finished_worker_idle_ttl_minutes": bad_ttl}},
                )
                ctx.store.change_task(
                    "demo-t1",
                    lambda _cur: {
                        "id": "demo-t1",
                        "project": "demo",
                        "project_slug": "demo",
                        "repo": str(repo),
                        "status": "done",
                        "pane": "hc:tw1",
                        "dispatched": {"at": "2026-12-07 09:00", "pane": "hc:tw1"},
                    },
                )
                reaped = reap_finished_workers_for(ctx)
                # Disabled values (<= 0) MUST never reap; non-finite/unparseable values must never crash
                # (finished_worker_idle_ttl_minutes_for falls back to default 30m per test_auto_reap_workers).
                if isinstance(bad_ttl, (int, float)) and not isinstance(bad_ttl, bool) and math.isfinite(bad_ttl) and bad_ttl <= 0:
                    self.assertEqual(reaped, [], f"unexpected reap for disabled TTL={bad_ttl!r}")

        # 2. Unknown/transitional terminal state (e.g. "starting", "unknown", "") must NEVER be removed as exited!
        for bad_state in ("starting", "unknown", "", "stopping"):
            with tempfile.TemporaryDirectory(prefix="formal-reap-st-") as td:
                root = Path(td)
                repo = root / "repo"
                repo.mkdir()
                clock = FakeClock(datetime.datetime(2026, 12, 7, 12, 0, 0))
                now_ms = int(clock.time() * 1000)
                hc = FakeHc(
                    terminals={
                        "tw1": {
                            "address": "tw1",
                            "state": bad_state,
                            "labels": {"task": "demo-t1"},
                            "status": {},
                            "created_ms": now_ms - 120 * 60_000,
                        }
                    },
                    clock=clock,
                )
                ctx = make_ctx(
                    root / "home",
                    hc=hc,
                    tui=FakeTui(server_ok=False),
                    clock=clock,
                    config={"workers": {"finished_worker_idle_ttl_minutes": 30}},
                )
                ctx.store.change_task(
                    "demo-t1",
                    lambda _cur: {
                        "id": "demo-t1",
                        "project": "demo",
                        "project_slug": "demo",
                        "repo": str(repo),
                        "status": "done",
                        "pane": "hc:tw1",
                        "dispatched": {"at": "2026-12-07 09:00", "pane": "hc:tw1"},
                    },
                )
                reaped = reap_finished_workers_for(ctx)
                self.assertEqual(reaped, [], f"reap_finished_workers_for removed terminal in state={bad_state!r}")
                self.assertIn("tw1", hc.terminals)

        # 3. TOCTOU race: non-advisor helper starts between initial fresh read and pre-kill latest read -> MUST NOT kill!
        with tempfile.TemporaryDirectory(prefix="formal-reap-race-") as td:
            root = Path(td)
            repo = root / "repo"
            repo.mkdir()
            clock = FakeClock(datetime.datetime(2026, 12, 7, 12, 0, 0))
            now_ms = int(clock.time() * 1000)
            hc = FakeHc(
                terminals={
                    "tw1": {
                        "address": "tw1",
                        "state": "live",
                        "labels": {"task": "demo-t1"},
                        "status": {"state": "idle"},
                        "status_ms": now_ms - 120 * 60_000,
                        "created_ms": now_ms - 180 * 60_000,
                    }
                },
                clock=clock,
            )
            ctx = make_ctx(
                root / "home",
                hc=hc,
                tui=FakeTui(server_ok=False),
                clock=clock,
                config={"workers": {"finished_worker_idle_ttl_minutes": 30}},
            )
            ctx.store.change_task(
                "demo-t1",
                lambda _cur: {
                    "id": "demo-t1",
                    "project": "demo",
                    "project_slug": "demo",
                    "repo": str(repo),
                    "status": "done",
                    "pane": "hc:tw1",
                    "dispatched": {"at": "2026-12-07 09:00", "pane": "hc:tw1"},
                    "helpers": [],
                },
            )
            orig_get_raw = hc.get_raw

            def _inject_helper_midflight(term: str, **kw: Any) -> Any:
                # Simulate a running non-advisor helper attaching while hc.get_raw runs
                ctx.store.change_task(
                    "demo-t1",
                    lambda cur: {**(cur or {}), "helpers": [{"name": "h1", "status": "running", "mode": "exec", "terminal": "th1"}]},
                )
                return orig_get_raw(term, **kw)

            hc.get_raw = _inject_helper_midflight  # type: ignore[method-assign]
            reaped = reap_finished_workers_for(ctx)
            self.assertEqual(reaped, [], "TOCTOU: reaped worker after running non-advisor helper attached")
            self.assertIn("tw1", hc.terminals)

    def test_reap_idle_quick_exhaustive_safety_boundaries(self) -> None:
        """Exhaustive check of QuickSessions.reap_idle_terminals against NaN TTL, working+unknown status, PM label, and failed kill."""
        # 1. NaN / Inf / non-positive TTL must NEVER crash or kill
        for bad_ttl in (0, -2, float("nan"), float("inf"), float("-inf")):
            with tempfile.TemporaryDirectory(prefix="formal-qreap-ttl-") as td:
                clock = FakeClock(datetime.datetime(2026, 12, 7, 12, 0, 0))
                now_ms = int(clock.time() * 1000)
                hc = FakeHc(
                    terminals={
                        "tq1": {
                            "address": "tq1",
                            "state": "live",
                            "labels": {"quick": "q-20261207-0001"},
                            "status": {"state": "idle"},
                            "status_ms": now_ms - 48 * 3600_000,
                        }
                    },
                    clock=clock,
                )
                ctx = make_ctx(Path(td) / "home", hc=hc, tui=FakeTui(server_ok=False), clock=clock, config={"quick": {"idle_ttl_hours": bad_ttl}})
                qf = ctx.home.quick_session("q-20261207-0001")
                qf.work.mkdir(parents=True, exist_ok=True)
                write_session(qf, {"id": "q-20261207-0001", "kind": "claude", "cwd": str(qf.work), "terminal": "tq1", "pane": "hc:tq1", "status": "idle", "last_active_ms": now_ms - 48 * 3600_000})
                reaped = QuickSessions(ctx).reap_idle_terminals()
                self.assertEqual(reaped, [], f"quick reap acted on invalid TTL={bad_ttl!r}")

        # 2. QuickSession with rec.status == "working" and terminal status == "" (unreported/unknown) must NEVER be killed!
        with tempfile.TemporaryDirectory(prefix="formal-qreap-work-") as td:
            clock = FakeClock(datetime.datetime(2026, 12, 7, 12, 0, 0))
            now_ms = int(clock.time() * 1000)
            hc = FakeHc(
                terminals={
                    "tq1": {
                        "address": "tq1",
                        "state": "live",
                        "labels": {"quick": "q-20261207-0001"},
                        "status": {},  # unknown/unreported agent status
                        "status_ms": now_ms - 24 * 3600_000,
                    }
                },
                clock=clock,
            )
            ctx = make_ctx(Path(td) / "home", hc=hc, tui=FakeTui(server_ok=False), clock=clock, config={"quick": {"idle_ttl_hours": 12}})
            qf = ctx.home.quick_session("q-20261207-0001")
            qf.work.mkdir(parents=True, exist_ok=True)
            write_session(qf, {"id": "q-20261207-0001", "kind": "claude", "cwd": str(qf.work), "terminal": "tq1", "pane": "hc:tq1", "status": "working", "last_active_ms": now_ms - 24 * 3600_000})
            reaped = QuickSessions(ctx).reap_idle_terminals()
            self.assertEqual(reaped, [], "quick reap killed a session with rec.status=='working' when terminal status was empty/unknown")
            self.assertEqual(hc.terminals["tq1"]["state"], "live")

        # 3. Terminal carrying PM label (reused terminal address) must NEVER be killed by QuickSessions reaper!
        with tempfile.TemporaryDirectory(prefix="formal-qreap-pm-") as td:
            clock = FakeClock(datetime.datetime(2026, 12, 7, 12, 0, 0))
            now_ms = int(clock.time() * 1000)
            hc = FakeHc(
                terminals={
                    "tq1": {
                        "address": "tq1",
                        "state": "live",
                        "labels": {"pm": "demo", "dudu.role": "pm"},
                        "status": {"state": "idle"},
                        "status_ms": now_ms - 48 * 3600_000,
                    }
                },
                clock=clock,
            )
            ctx = make_ctx(Path(td) / "home", hc=hc, tui=FakeTui(server_ok=False), clock=clock, config={"quick": {"idle_ttl_hours": 12}})
            qf = ctx.home.quick_session("q-20261207-0001")
            qf.work.mkdir(parents=True, exist_ok=True)
            write_session(qf, {"id": "q-20261207-0001", "kind": "claude", "cwd": str(qf.work), "terminal": "tq1", "pane": "hc:tq1", "status": "idle", "last_active_ms": now_ms - 48 * 3600_000})
            reaped = QuickSessions(ctx).reap_idle_terminals()
            self.assertEqual(reaped, [], "quick reap killed a terminal owned by a PM!")
            self.assertEqual(hc.terminals["tq1"]["state"], "live")

        # 4. If hc.kill(term) fails (returns None), must NOT mark session hibernated!
        with tempfile.TemporaryDirectory(prefix="formal-qreap-failkill-") as td:
            clock = FakeClock(datetime.datetime(2026, 12, 7, 12, 0, 0))
            now_ms = int(clock.time() * 1000)
            hc = FakeHc(
                terminals={
                    "tq1": {
                        "address": "tq1",
                        "state": "live",
                        "labels": {"quick": "q-20261207-0001"},
                        "status": {"state": "idle"},
                        "status_ms": now_ms - 48 * 3600_000,
                    }
                },
                clock=clock,
            )
            hc.kill = lambda _term: None  # type: ignore[method-assign]
            ctx = make_ctx(Path(td) / "home", hc=hc, tui=FakeTui(server_ok=False), clock=clock, config={"quick": {"idle_ttl_hours": 12}})
            qf = ctx.home.quick_session("q-20261207-0001")
            qf.work.mkdir(parents=True, exist_ok=True)
            write_session(qf, {"id": "q-20261207-0001", "kind": "claude", "cwd": str(qf.work), "terminal": "tq1", "pane": "hc:tq1", "status": "idle", "last_active_ms": now_ms - 48 * 3600_000})
            reaped = QuickSessions(ctx).reap_idle_terminals()
            self.assertEqual(reaped, [], "quick reap hibernated session even though hc.kill() failed!")


# ── Domain 3: Deliver Cursor & Envelope Agreement Exhaustive Search ───────────

class TestDeliverInvariantsFormal(unittest.TestCase):
    """Exhaustive BFS over deliver cursor state & exhaustive wrapper-matrix agreement check."""

    def test_exhaustive_wrapper_agreement_prompt_kind_vs_batch_stretch(self) -> None:
        """Exhaustive check over all <=3-layer wrapper combinations of {pasted, hint, hc}:
        whenever `prompt_kind(s) == 'batch'`, `batch_stretch(s)` MUST return the exact `(start, end)`."""
        base = "[from pm.py deliver] 1 event (120-340)\n- item (9-10)"
        wrappers = ("pasted", "hint", "hc")
        for depth in range(0, 4):
            for seq in itertools.product(wrappers, repeat=depth):
                if seq.count("hc") > 1:
                    continue  # real hc send wraps at most once
                s = base
                for w in seq:
                    if w == "pasted":
                        s = f"<pasted_content>{s}</pasted_content>"
                    elif w == "hint":
                        s = f"[Occupation hint] busy\n{s}"
                    elif w == "hc":
                        s = f'<hc from="t7">{s}</hc>'
                kind, _, _ = prompt_kind(s)
                stretch = batch_stretch(s)
                self.assertEqual(kind, "batch", f"prompt_kind failed on wrapper seq {seq}: got {kind!r}")
                self.assertEqual(stretch, (120, 340), f"batch_stretch disagreed with prompt_kind on wrapper seq {seq}: got {stretch!r}")

    def test_bfs_cursor_and_received_ranges_exact_coverage(self) -> None:
        """Bounded BFS verifying cursor monotonicity and exact byte-coverage semantics under log growth & truncation."""
        with tempfile.TemporaryDirectory(prefix="formal-dlv-bfs-") as td:
            root = Path(td)
            repo = root / "repo"
            repo.mkdir()
            ctx = make_ctx(root / "home", hc=FakeHc(), tui=FakeTui(server_ok=False), clock=FakeClock())
            dlv = Delivery(ctx, repo, slug="demo", settle=0)
            log = ctx.home.project("demo").conversation
            log.parent.mkdir(parents=True, exist_ok=True)

            # Explore all 3-step sequences of operations over discrete offsets {0, 10, 20, 30}
            ops = [
                ("grow", 30, 0),
                ("adv", 10, 0),
                ("adv", 20, 0),
                ("ack", 0, 10),
                ("ack", 10, 20),
                ("ack", 5, 25),
                ("trunc", 5, 0),
            ]
            for seq in itertools.product(ops, repeat=3):
                # Reset state
                log.write_bytes(b"a" * 20)
                (ctx.home.project("demo").root / "delivered.json").unlink(missing_ok=True)
                log_size = 20
                prev_mark = 0
                acked_bytes: set[int] = set()

                for kind, a, b in seq:
                    if kind == "grow":
                        log.write_bytes(b"a" * a)
                        log_size = a
                    elif kind == "trunc":
                        log.write_bytes(b"a" * a)
                        log_size = a
                    elif kind == "adv":
                        was_shrunk = prev_mark > log_size
                        dlv.advance_delivered(a)
                        cur_mark = dlv.delivered_offset()
                        if not was_shrunk:
                            self.assertGreaterEqual(cur_mark, prev_mark, f"cursor regressed on {seq}")
                            self.assertGreaterEqual(cur_mark, a)
                        else:
                            self.assertEqual(cur_mark, max(0, a))
                            acked_bytes.clear()
                        prev_mark = cur_mark
                    elif kind == "ack":
                        high = max([prev_mark, *(x + 1 for x in acked_bytes)], default=0)
                        was_shrunk = high > log_size and b <= log_size
                        if was_shrunk:
                            acked_bytes.clear()
                            prev_mark = 0
                        expected_first = any(byte not in acked_bytes for byte in range(a, b))
                        got_first = dlv.ack_delivery(a, b)
                        self.assertEqual(got_first, expected_first, f"ack_delivery mismatch on {seq} at {(kind, a, b)}")
                        acked_bytes.update(range(a, b))
                        cur_mark = dlv.delivered_offset()
                        self.assertGreaterEqual(cur_mark, max(prev_mark, b))
                        self.assertTrue(dlv.is_received(a, b))
                        prev_mark = cur_mark


# ── Domain 4: prompts_pending Terminal Convergence Formal Check ───────────────

class TestPromptsPendingConvergenceFormal(unittest.TestCase):
    """Verify `prompts_pending` ALWAYS converges to `[]` under every terminal/idle/progress convergence path."""

    def test_convergence_even_when_prompt_lacks_timestamp(self) -> None:
        """INV-P1: A prompt with missing/malformed `ts` MUST STILL eventually converge to `[]`
        when the transcript progresses or the terminal sits idle (never become a permanent zombie)."""
        with tempfile.TemporaryDirectory(prefix="formal-pending-conv-") as td:
            ctx = make_ctx(Path(td) / "home", hc=FakeHc(), tui=FakeTui(server_ok=False), clock=FakeClock())
            qf = ctx.home.quick_session("q-20261207-beef")
            qf.ensure()
            # Prompt missing valid ts/ts_ms (e.g. legacy or truncated record)
            qf.prompts.write_text(json.dumps({"msg_id": "m1", "text": "legacy prompt", "terminal": "tq1"}) + "\n", encoding="utf-8")

            # Path A: Dead terminal -> immediately []
            self.assertEqual(
                QuickSessions._pending_prompts(qf, [], terminal_live=False, terminal_status="gone", current_terminal="", now_ms=1_700_000_999_000),
                [],
            )
            # Path B: Replaced terminal -> immediately []
            self.assertEqual(
                QuickSessions._pending_prompts(qf, [], terminal_live=True, terminal_status="working", current_terminal="tq2", now_ms=1_700_000_999_000),
                [],
            )
            # Path C: Live idle terminal well past idle_grace_ms -> MUST converge to []!
            res_idle = QuickSessions._pending_prompts(
                qf,
                [],
                terminal_live=True,
                terminal_status="idle",
                current_terminal="tq1",
                now_ms=1_700_000_999_000,
                idle_grace_ms=PENDING_PROMPT_IDLE_GRACE_MS,
            )
            self.assertEqual(res_idle, [], "ZOMBIE PROMPT: prompt without timestamp never expires on idle terminal!")

            # Path D: Transcript has progressed with a newer assistant reply -> MUST converge to []!
            res_prog = QuickSessions._pending_prompts(
                qf,
                [{"role": "assistant", "text": "done", "ts_ms": 1_700_000_500_000}],
                terminal_live=True,
                terminal_status="working",
                current_terminal="tq1",
                now_ms=1_700_000_501_000,
            )
            self.assertEqual(res_prog, [], "ZOMBIE PROMPT: prompt without timestamp never expires after transcript progress!")


# ── Domain 5: Ledger Atomicity, Corruption Safety & Schema Invariants ─────────

class TestLedgerAtomicityAndSchemaFormal(unittest.TestCase):
    def test_fail_closed_on_damaged_json_and_noop_preserves_bytes(self) -> None:
        with tempfile.TemporaryDirectory(prefix="formal-store-") as td:
            ctx = make_ctx(Path(td) / "home", hc=FakeHc(), tui=FakeTui(server_ok=False), clock=FakeClock())
            # 1. Corrupt task file -> change_task MUST raise DamagedFileError and NOT overwrite bytes
            bad_payloads = [b"{truncated", b"[1, 2, 3]", b"null", b'"string"']
            for i, bad in enumerate(bad_payloads):
                tid = f"corrupt-{i}"
                p = ctx.home.task(tid)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(bad)
                with self.assertRaises(store_mod.DamagedFileError, msg=f"failed to fail-closed on {bad!r}"):
                    ctx.store.change_task(tid, lambda _cur: {"id": tid, "status": "done"})
                self.assertEqual(p.read_bytes(), bad, "corrupt task file was modified on failure")

            # 2. Returning None from change_task on missing or existing task preserves exact disk state
            self.assertIsNone(ctx.store.change_task("never-created", lambda cur: None))
            self.assertFalse(ctx.home.task("never-created").exists())

            ctx.store.change_task("keep-1", lambda _cur: {"id": "keep-1", "status": "proposed", "extra_custom": {"k": [1, 2]}})
            before = ctx.home.task("keep-1").read_bytes()
            ctx.store.change_task("keep-1", lambda cur: None)
            self.assertEqual(ctx.home.task("keep-1").read_bytes(), before)

            # 3. Task view preserves arbitrary extra fields losslessly
            raw = ctx.store.task("keep-1")
            assert raw is not None
            t = Task(raw)
            self.assertEqual(t.to_dict()["extra_custom"], {"k": [1, 2]})

    def test_append_event_receipt_seq_monotonic_and_dedup_exact(self) -> None:
        with tempfile.TemporaryDirectory(prefix="formal-seq-") as td:
            ctx = make_ctx(Path(td) / "home", hc=FakeHc(), tui=FakeTui(server_ok=False), clock=FakeClock())
            slug = "demo"
            seqs: list[int] = []
            seen_keys: dict[str, int] = {}
            for i in range(15):
                # Deliberately repeat keys every 3rd step to verify idempotent dedup
                key = f"k-{i // 2}"
                _, stored = ctx.store.append_event_receipt(
                    slug,
                    {"type": "user", "text": f"hello {i}", "event_key": key},
                    dedup_since=0,
                )
                seq = stored["seq"]
                self.assertIsNotNone(store_mod.valid_task_number(seq))
                if key in seen_keys:
                    self.assertEqual(seq, seen_keys[key], "duplicate event_key got new seq instead of deduping")
                else:
                    if seqs:
                        self.assertGreater(seq, seqs[-1], "chat event seq failed to strictly increase")
                    seqs.append(seq)
                    seen_keys[key] = seq
            events = ctx.store.all_events(slug)
            self.assertEqual(len(events), len(seen_keys), "deduped events leaked duplicate lines into conversation.jsonl")

    def test_valid_task_number_exhaustive_edge_cases(self) -> None:
        for bad in (None, False, True, 0, -1, -999, 1.0, 1.5, "1", "", [], {}):
            self.assertIsNone(store_mod.valid_task_number(bad), f"accepted invalid task number {bad!r}")
        for good in (1, 2, 42, 10**9):
            self.assertEqual(store_mod.valid_task_number(good), good)


if __name__ == "__main__":
    unittest.main()
