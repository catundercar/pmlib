#!/usr/bin/env python3
"""Reproducible synthetic micro/macro benchmark suite for dudu core backend (`pmlib`).

100% synthetic data inside an isolated TemporaryDirectory:
- Zero network calls
- Zero access to `~/.dudu` or any live Herdr/hc/git process
- Deterministic seed & FakeClock so Stage 1 / Stage 2 / Stage 3 runs are strictly comparable.

Usage:
    python3 benchmarks/bench_pmlib.py
    python3 benchmarks/bench_pmlib.py --iters 30 --json
    python3 benchmarks/bench_pmlib.py --only ledger,views,deliver
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import os
from pathlib import Path
import platform
import random
import statistics
import sys
import tempfile
import time
import types
from typing import Any, Callable

BENCH_DIR = Path(__file__).resolve().parent
SCRIPTS_DIR = BENCH_DIR.parent / "src"
TESTS_DIR = BENCH_DIR.parent / "tests"
for _p in (str(SCRIPTS_DIR), str(TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fakes import FakeClock, FakeHc, FakeProcs, FakeTui, StubGit, make_ctx  # noqa: E402
from pmlib import osutil, store as store_mod  # noqa: E402
from pmlib.agents.transcripts import (  # noqa: E402
    ClaudeSessions,
    CodexSessions,
    claude_folder,
    context_tokens_file,
)
from pmlib.context import BufferOutput  # noqa: E402
from pmlib.events.deliver import Delivery  # noqa: E402
from pmlib.events.deliverer import Deliverer  # noqa: E402
from pmlib.ledger.board import Board  # noqa: E402
from pmlib.ledger.ledger import Ledger  # noqa: E402
from pmlib.project.conversation import Conversation  # noqa: E402
from pmlib.quick.service import QuickSessions  # noqa: E402
from pmlib.quick.store import write_session  # noqa: E402
from pmlib.views.state import dash_state  # noqa: E402
from pmlib.views.status import cmd_status  # noqa: E402
from pmlib.views.tokens_cache import parse_claude_line, parse_codex_line, sync_token_cache  # noqa: E402
from pmlib.workers.lifecycle import reap_finished_workers_for  # noqa: E402


class _NoOpChanges:
    def __init__(self) -> None:
        self.terminals: set[str] = set()

    def wait(self, timeout: float = 0.0) -> bool:
        return False


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = (len(sorted_vals) - 1) * (pct / 100.0)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def _measure(
    name: str,
    fn: Callable[[], Any],
    *,
    iters: int,
    warmup: int = 2,
    unit_count: int = 1,
    setup_each: Callable[[], None] | None = None,
) -> dict[str, Any]:
    for _ in range(max(0, warmup)):
        if setup_each is not None:
            setup_each()
        fn()
    samples_ms: list[float] = []
    for _ in range(max(1, iters)):
        if setup_each is not None:
            setup_each()
        t0 = time.perf_counter()
        fn()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        samples_ms.append(dt_ms)
    samples_ms.sort()
    p50 = _percentile(samples_ms, 50.0)
    p95 = _percentile(samples_ms, 95.0)
    mean = statistics.fmean(samples_ms)
    total_s = sum(samples_ms) / 1000.0
    ops_per_sec = (len(samples_ms) * unit_count / total_s) if total_s > 0 else 0.0
    return {
        "name": name,
        "iters": len(samples_ms),
        "unit_count": unit_count,
        "p50_ms": round(p50, 4),
        "p95_ms": round(p95, 4),
        "mean_ms": round(mean, 4),
        "min_ms": round(samples_ms[0], 4),
        "max_ms": round(samples_ms[-1], 4),
        "ops_per_sec": round(ops_per_sec, 2),
    }


def _clear_store_caches() -> None:
    with store_mod._CACHE_LOCK:
        store_mod._JSON_FILE_CACHE.clear()
        store_mod._JSON_DIR_CACHE.clear()
        store_mod._JSONL_EVENTS_CACHE.clear()
        store_mod._HEAD_META_CACHE.clear()


def _age_file_mtime(path: Path, seconds: float = 5.0) -> None:
    try:
        st = os.stat(path)
        old = st.st_mtime - seconds
        os.utime(path, (old, old))
    except OSError:
        pass


def _build_synthetic_workspace(root: Path, *, num_projects: int = 6, num_tasks: int = 200, num_events: int = 1500) -> dict[str, Any]:
    rng = random.Random(20261207)
    base_dt = datetime.datetime(2026, 12, 7, 12, 0, 0)
    clock = FakeClock(base_dt, mono=1000.0)
    now_ms = int(clock.time() * 1000)

    repos: list[Path] = []
    slugs: list[str] = []
    terminals: dict[str, dict[str, Any]] = {}

    for i in range(num_projects):
        repo = root / "repos" / f"proj-{i}"
        repo.mkdir(parents=True, exist_ok=True)
        repos.append(repo)
        slug = f"proj-{i}"
        slugs.append(slug)
        pm_term = f"tpm{i}"
        terminals[pm_term] = {
            "address": pm_term,
            "state": "live",
            "labels": {"pm": f"proj-{i}", "dudu.role": "pm"},
            "status": {"state": "idle"},
            "status_ms": now_ms - 60_000,
            "created_ms": now_ms - 3_600_000,
            "argv": ["claude"],
            "cwd": str(repo),
        }

    # Add synthetic worker & quick terminals
    for w in range(40):
        wt = f"tw{w}"
        is_idle_closed = w < 20
        terminals[wt] = {
            "address": wt,
            "state": "live",
            "labels": {"task": f"proj-0-task-{w:03d}"},
            "status": {"state": "idle" if is_idle_closed else "working"},
            "status_ms": now_ms - (120_000 if is_idle_closed else 10_000),
            "created_ms": now_ms - 1_800_000,
            "argv": ["codex"],
            "cwd": str(repos[0]),
        }

    for q in range(24):
        qt = f"tq{q}"
        qid = f"q-20261207-{q:04x}"
        terminals[qt] = {
            "address": qt,
            "state": "live",
            "labels": {"quick": qid},
            "status": {"state": "idle" if q % 2 == 0 else "working"},
            "status_ms": now_ms - 600_000,  # 10 min idle (< 12h TTL)
            "created_ms": now_ms - 1_200_000,
            "argv": ["claude"],
            "cwd": str(root / "home" / "quick" / qid / "work"),
        }

    hc = FakeHc(terminals=terminals, clock=clock)
    git = StubGit(
        roots={str(r.resolve()): str(r.resolve()) for r in repos},
        worktree_base=root / "worktrees",
    )
    ctx = make_ctx(
        root / "home",
        hc=hc,
        tui=FakeTui(server_ok=False),
        git=git,
        clock=clock,
        out=BufferOutput(),
        config={
            "workers": {"finished_worker_idle_ttl_minutes": 30},
            "quick": {"idle_ttl_hours": 12},
            "delivery": {"coalesce_seconds": 0, "coalesce_max": 1},
        },
    )

    # Register projects
    for i, (slug, repo) in enumerate(zip(slugs, repos)):
        ctx.store.change_registration(
            slug,
            lambda _cur, s=slug, r=repo, idx=i: {
                "name": f"pm-{s}",
                "project": s,
                "slug": s,
                "repo": str(r),
                "pane": f"hc:tpm{idx}",
                "terminal": f"tpm{idx}",
                "runtime": "hc",
                "agent": "claude",
                "claimed": "2026-12-07 08:00",
                "folders": [{"alias": s, "path": str(r)}],
            },
        )

    # Populate tasks
    statuses = ["proposed", "in_progress", "review", "blocked", "paused", "merged", "done", "abandoned"]
    task_ids: list[str] = []
    for n in range(num_tasks):
        p_idx = n % num_projects
        slug = slugs[p_idx]
        repo = repos[p_idx]
        tid = f"{slug}-task-{n:03d}"
        task_ids.append(tid)
        if p_idx == 0 and n < 20:
            st = "done"
            pane = f"hc:tw{n}"
        elif p_idx == 0 and n < 40:
            st = "in_progress"
            pane = f"hc:tw{n}"
        else:
            st = statuses[n % len(statuses)]
            pane = ""
        dep = [task_ids[n - 1]] if (n > 0 and n % 7 == 0) else []
        rec = {
            "id": tid,
            "number": n + 1,
            "title": f"Synthetic task #{n + 1} for {slug}",
            "project": slug,
            "project_slug": slug,
            "repo": str(repo),
            "status": st,
            "owner": f"pm-{slug}",
            "pane": pane,
            "agent": "codex" if pane else "",
            "branch": f"feat/task-{n:03d}",
            "base": "main",
            "created": "2026-12-07 09:00",
            "updated": "2026-12-07 11:45",
            "dispatched": {"at": "2026-12-07 09:05", "pane": pane} if pane else None,
            "plan": [
                {"text": "Investigate", "state": "done"},
                {"text": "Implement", "state": "doing" if st == "in_progress" else "todo"},
                {"text": "Verify", "state": "todo"},
            ],
            "log": [
                {"at": "2026-12-07 09:00", "by": f"pm-{slug}", "text": "created"},
                {"at": "2026-12-07 11:30", "by": pane or f"pm-{slug}", "text": f"progress note {n}"},
            ],
        }
        if dep:
            rec["depends_on"] = dep
        if st in ("merged", "done", "abandoned") and n >= 40:
            rec["retired"] = True
        ctx.store.change_task(tid, lambda _cur, r=rec: dict(r))

    # Populate synthetic conversation log for proj-0
    conv0 = ctx.home.project("proj-0").conversation
    conv0.parent.mkdir(parents=True, exist_ok=True)
    ev_lines: list[str] = []
    for k in range(num_events):
        et = "thread" if k % 3 else ("user" if k % 3 == 1 else "pm")
        ts = base_dt - datetime.timedelta(seconds=(num_events - k) * 5)
        row = {
            "type": et,
            "seq": k + 1,
            "at": ts.strftime("%Y-%m-%d %H:%M:%S"),
            "at_ms": int(ts.timestamp() * 1000),
            "by": f"hc:tw{k % 20}" if et == "thread" else ("user" if et == "user" else "hc:tpm0"),
            "task": f"proj-0-task-{(k % 40):03d}" if et == "thread" else "",
            "status": "in_progress" if et == "thread" else "",
            "text": f"synthetic event payload #{k} " + ("x" * rng.randint(12, 96)),
            "wake": (k % 10 == 0),
        }
        ev_lines.append(json.dumps(row, ensure_ascii=False))
    conv0.write_text("\n".join(ev_lines) + "\n", encoding="utf-8")
    _age_file_mtime(conv0, 5.0)

    # Populate quick sessions
    for q in range(24):
        qid = f"q-20261207-{q:04x}"
        qf = ctx.home.quick_session(qid)
        qf.work.mkdir(parents=True, exist_ok=True)
        write_session(
            qf,
            {
                "id": qid,
                "title": f"Quick chat {q}",
                "kind": "claude" if q % 2 == 0 else "codex",
                "cwd": str(qf.work),
                "terminal": f"tq{q}",
                "pane": f"hc:tq{q}",
                "status": "idle" if q % 2 == 0 else "working",
                "last_active_ms": now_ms - 600_000,
                "created_at": "2026-12-07 10:00:00",
                "updated_at": "2026-12-07 11:50:00",
            },
        )

    # Populate synthetic Claude and Codex transcripts for transcript/token benchmarks
    claude_dir = ctx.agents.claude_projects / claude_folder(str(repos[0]))
    claude_dir.mkdir(parents=True, exist_ok=True)
    claude_sid = "11111111-2222-3333-4444-555555555555"
    claude_file = claude_dir / f"{claude_sid}.jsonl"
    claude_rows: list[dict[str, Any]] = []
    for k in range(200):
        ts = (base_dt - datetime.timedelta(seconds=(200 - k) * 10)).strftime("%Y-%m-%dT%H:%M:%SZ")
        claude_rows.append({
            "type": "user",
            "uuid": f"u-{k}",
            "sessionId": claude_sid,
            "cwd": str(repos[0]),
            "timestamp": ts,
            "message": {"role": "user", "content": f"User question #{k} about module optimization"},
        })
        claude_rows.append({
            "type": "assistant",
            "uuid": f"a-{k}",
            "requestId": f"req-{k}",
            "sessionId": claude_sid,
            "cwd": str(repos[0]),
            "timestamp": ts,
            "message": {
                "id": f"msg-{k}",
                "role": "assistant",
                "model": "claude-opus-4-6",
                "content": [{"type": "text", "text": f"Assistant answer #{k} with detailed explanation."}],
                "usage": {
                    "input_tokens": 1200 + k,
                    "output_tokens": 350 + (k % 100),
                    "cache_read_input_tokens": 24000,
                    "cache_creation_input_tokens": 800,
                },
            },
        })
    claude_file.write_text("\n".join(json.dumps(r) for r in claude_rows) + "\n", encoding="utf-8")

    codex_dir = ctx.agents.codex_sessions / "2026" / "12" / "07"
    codex_dir.mkdir(parents=True, exist_ok=True)
    codex_sid = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
    codex_file = codex_dir / f"rollout-2026-12-07T10-00-00-{codex_sid}.jsonl"
    codex_rows: list[dict[str, Any]] = [
        {
            "type": "session_meta",
            "timestamp": "2026-12-07T10:00:00Z",
            "payload": {"id": codex_sid, "cwd": str(repos[0])},
        },
        {
            "type": "turn_context",
            "timestamp": "2026-12-07T10:00:01Z",
            "payload": {"model": "gpt-5.4", "cwd": str(repos[0])},
        },
    ]
    cum_in, cum_out, cum_cr = 0, 0, 0
    for k in range(200):
        ts = (base_dt - datetime.timedelta(seconds=(200 - k) * 10)).strftime("%Y-%m-%dT%H:%M:%SZ")
        cum_in += 1000
        cum_out += 250
        cum_cr += 800
        codex_rows.append({
            "type": "event_msg",
            "timestamp": ts,
            "payload": {"type": "user_message", "message": f"Codex prompt #{k}"},
        })
        codex_rows.append({
            "type": "event_msg",
            "timestamp": ts,
            "payload": {"type": "agent_message", "message": f"Codex response #{k}"},
        })
        codex_rows.append({
            "type": "event_msg",
            "timestamp": ts,
            "payload": {
                "type": "token_count",
                "info": {
                    "last_token_usage": {
                        "input_tokens": 1000,
                        "output_tokens": 250,
                        "cached_input_tokens": 800,
                    },
                    "total_token_usage": {
                        "input_tokens": cum_in,
                        "output_tokens": cum_out,
                        "cached_input_tokens": cum_cr,
                    },
                },
            },
        })
    codex_file.write_text("\n".join(json.dumps(r) for r in codex_rows) + "\n", encoding="utf-8")

    # Pre-build 1000-row payloads for pure parser microbenchmarks
    claude_1k = [r for r in claude_rows if r["type"] == "assistant"] * 5
    codex_1k = [r for r in codex_rows if r["type"] == "event_msg" and r["payload"]["type"] == "token_count"] * 5

    # Mixed inputs for normalize_session_kind
    kind_samples = [
        "claude",
        "claude-code",
        "antigravity",
        "codex",
        "pi",
        "/usr/local/bin/claude --dangerously-skip-permissions",
        '"/Applications/My Tools/claude-code" --model opus',
        r"C:\Program Files\Claude\claude-code.exe --resume",
        r"'C:\Users\dev\codex.cmd' --full-auto",
        "  /opt/homebrew/bin/antigravity.EXE  ",
        "",
        "   ",
        "\"unterminated/path/codex",
        "\\\\server\\share\\pi.bat arg1 arg2",
        "agy --chat",
        None,
    ]
    kind_10k = (kind_samples * (10_000 // len(kind_samples) + 1))[:10_000]

    return {
        "ctx": ctx,
        "repos": repos,
        "slugs": slugs,
        "task_ids": task_ids,
        "claude_file": claude_file,
        "claude_sid": claude_sid,
        "codex_file": codex_file,
        "codex_sid": codex_sid,
        "claude_1k": claude_1k,
        "codex_1k": codex_1k,
        "kind_10k": kind_10k,
        "conv0": conv0,
    }


def run_benchmarks(*, iters: int = 20, warmup: int = 2, only: set[str] | None = None) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="dudu-bench-") as td:
        root = Path(td)
        env = _build_synthetic_workspace(root)
        ctx = env["ctx"]
        repo0 = env["repos"][0]
        slug0 = env["slugs"][0]
        ledger = Ledger(ctx)
        board = Board(ctx)
        quick_svc = QuickSessions(ctx)

        def want(name: str) -> bool:
            if not only:
                return True
            return any(tok in name for tok in only)

        results: list[dict[str, Any]] = []

        # 1. Ledger read / query / write
        if want("ledger.tasks_cold"):
            results.append(_measure(
                "ledger.tasks_cold (200 tasks)",
                lambda: ctx.store.tasks(),
                iters=iters,
                warmup=warmup,
                setup_each=_clear_store_caches,
            ))
        if want("ledger.tasks_warm"):
            ctx.store.tasks()
            results.append(_measure(
                "ledger.tasks_warm (200 tasks)",
                lambda: ctx.store.tasks(),
                iters=iters,
                warmup=warmup,
            ))
        if want("ledger.tasks_readonly_warm"):
            ctx.store.tasks_readonly()
            results.append(_measure(
                "ledger.tasks_readonly_warm (200 tasks)",
                lambda: ctx.store.tasks_readonly(),
                iters=iters,
                warmup=warmup,
            ))
        if want("ledger.project_tasks"):
            results.append(_measure(
                "ledger.project_tasks (readonly)",
                lambda: ledger.project_tasks(repo0, readonly=True),
                iters=iters,
                warmup=warmup,
            ))
        if want("ledger.resolve_by_num"):
            results.append(_measure(
                "ledger.resolve_id (#7)",
                lambda: ledger.resolve_id("#7", repo=repo0),
                iters=iters,
                warmup=warmup,
            ))
        if want("ledger.all_events_cold"):
            results.append(_measure(
                "ledger.all_events_cold (1500 events)",
                lambda: ctx.store.all_events(slug0),
                iters=iters,
                warmup=warmup,
                setup_each=_clear_store_caches,
            ))
        if want("ledger.all_events_warm"):
            _age_file_mtime(env["conv0"], 5.0)
            ctx.store.all_events(slug0)
            results.append(_measure(
                "ledger.all_events_warm (1500 events)",
                lambda: ctx.store.all_events(slug0),
                iters=iters,
                warmup=warmup,
            ))
        if want("ledger.change_task_write"):
            counter = [0]

            def _mutate_one() -> None:
                counter[0] += 1
                n = counter[0]

                def _cb(cur: dict[str, Any] | None) -> dict[str, Any] | None:
                    assert cur is not None
                    cur["updated"] = f"2026-12-07 12:{n % 60:02d}"
                    return cur

                ctx.store.change_task("proj-0-task-000", _cb)

            results.append(_measure(
                "ledger.change_task_write (locked+fsync)",
                _mutate_one,
                iters=max(5, min(iters, 15)),
                warmup=1,
            ))

        # 2. views/state snapshot
        if want("views.dash_state"):
            results.append(_measure(
                "views.dash_state (6p/200t/24q)",
                lambda: dash_state(ctx),
                iters=max(5, min(iters, 15)),
                warmup=1,
            ))

        # 3. board / status rendering
        if want("views.board_write"):
            results.append(_measure(
                "views.board_write (200 tasks)",
                lambda: board.write(),
                iters=max(5, min(iters, 15)),
                warmup=1,
            ))
        if want("views.cmd_status"):
            status_args = types.SimpleNamespace(repo=str(repo0), all=True, closed=False)

            def _run_status() -> None:
                ctx.out = BufferOutput()
                cmd_status(status_args, ctx=ctx)

            results.append(_measure(
                "views.cmd_status (--all)",
                _run_status,
                iters=max(5, min(iters, 15)),
                warmup=1,
            ))

        # 4. deliver: pending_batch + single-round idle & multi-event dispatch
        if want("deliver.pending_batch"):
            dlv = Delivery(ctx, repo0, slug=slug0, settle=0)
            results.append(_measure(
                "deliver.pending_batch (1500 events)",
                lambda: dlv.pending_batch(offset=0, settle=False),
                iters=iters,
                warmup=warmup,
            ))

        if want("deliver.look_idle"):
            idle_repo = env["repos"][1]
            idle_slug = env["slugs"][1]
            dlv_idle = Deliverer(ctx, idle_repo, slug=idle_slug, settle=0, watchers=(), holds=())
            dlv_idle.advance_delivered(0)
            changes = _NoOpChanges()
            stops: dict[Any, Any] = {}
            results.append(_measure(
                "deliver.look_idle (0 pending)",
                lambda: dlv_idle.look(changes, stops),
                iters=iters,
                warmup=warmup,
            ))

        if want("deliver.look_multi_event"):
            ev_repo = env["repos"][2]
            ev_slug = env["slugs"][2]
            dlv_ev = Deliverer(
                ctx,
                ev_repo,
                slug=ev_slug,
                settle=0,
                watchers=(),
                holds=(),
                coalesce_seconds=0,
                coalesce_max=1,
            )
            conv2 = Conversation(ctx, ev_repo, slug=ev_slug)
            ev_counter = [0]

            def _seed_batch() -> None:
                # Write 12 waking events for this look round
                for j in range(12):
                    ev_counter[0] += 1
                    conv2.record(
                        "event",
                        by="ci",
                        source="external:ci",
                        wake=True,
                        text=f"batch item {ev_counter[0]}-{j}",
                    )
                ctx.hc.terminals["tpm2"]["status"] = {"state": "idle"}

            def _run_look() -> None:
                dlv_ev.look(_NoOpChanges(), {})

            results.append(_measure(
                "deliver.look_multi_event (12 events)",
                _run_look,
                iters=max(5, min(iters, 15)),
                warmup=1,
                unit_count=12,
                setup_each=_seed_batch,
            ))

        # 5. transcripts / tokens parsing
        if want("transcripts.claude_turns"):
            cs = ClaudeSessions(projects_dir=ctx.agents.claude_projects, home=root)
            sess_info = {"id": env["claude_sid"], "hints": [str(repo0)]}
            results.append(_measure(
                "transcripts.claude_turns (400 lines)",
                lambda: cs.turns(sess_info, limit=120),
                iters=iters,
                warmup=warmup,
            ))
        if want("transcripts.claude_context_tokens"):
            cfile = env["claude_file"]
            results.append(_measure(
                "transcripts.claude_context_tokens",
                lambda: context_tokens_file(cfile),
                iters=iters,
                warmup=warmup,
            ))
        if want("transcripts.codex_turns"):
            xs = CodexSessions(sessions_dir=ctx.agents.codex_sessions, home=root)
            sess_info = {"id": env["codex_sid"], "hints": [str(repo0)]}
            results.append(_measure(
                "transcripts.codex_turns (602 lines)",
                lambda: xs.turns(sess_info, limit=120),
                iters=iters,
                warmup=warmup,
            ))
        if want("tokens.parse_claude_1k"):
            rows = env["claude_1k"]

            def _parse_c() -> None:
                seen_l: list[str] = []
                seen_s: set[str] = set()
                deltas: dict[Any, list[Any]] = {}
                meta: dict[str, str] = {}
                for idx, r in enumerate(rows):
                    parse_claude_line(
                        r,
                        line_end=idx * 200,
                        seen_list=seen_l,
                        seen_set=seen_s,
                        deltas=deltas,
                        meta=meta,
                    )

            results.append(_measure(
                "tokens.parse_claude_1k (1000 rows)",
                _parse_c,
                iters=iters,
                warmup=warmup,
                unit_count=1000,
            ))
        if want("tokens.parse_codex_1k"):
            rows = env["codex_1k"]

            def _parse_x() -> None:
                seen_l: list[str] = []
                seen_s: set[str] = set()
                deltas: dict[Any, list[Any]] = {}
                meta: dict[str, str] = {"last_model": "gpt-5.4"}
                for idx, r in enumerate(rows):
                    parse_codex_line(
                        r,
                        line_end=idx * 200,
                        seen_list=seen_l,
                        seen_set=seen_s,
                        deltas=deltas,
                        meta=meta,
                    )

            results.append(_measure(
                "tokens.parse_codex_1k (1000 rows)",
                _parse_x,
                iters=iters,
                warmup=warmup,
                unit_count=1000,
            ))
        if want("tokens.sync_cache_cold"):
            scopes = [str(r) for r in env["repos"]]

            def _reset_db() -> None:
                for p in (ctx.home.token_usage_db, Path(str(ctx.home.token_usage_db) + "-wal"), Path(str(ctx.home.token_usage_db) + "-shm")):
                    p.unlink(missing_ok=True)

            results.append(_measure(
                "tokens.sync_cache_cold (SQLite)",
                lambda: sync_token_cache(ctx, scopes=scopes, wt_homes=[]),
                iters=max(5, min(iters, 10)),
                warmup=1,
                setup_each=_reset_db,
            ))
        if want("tokens.sync_cache_warm"):
            scopes = [str(r) for r in env["repos"]]
            sync_token_cache(ctx, scopes=scopes, wt_homes=[])
            results.append(_measure(
                "tokens.sync_cache_warm (SQLite)",
                lambda: sync_token_cache(ctx, scopes=scopes, wt_homes=[]),
                iters=iters,
                warmup=warmup,
            ))

        # 6. reap scan
        if want("reap.finished_workers_fast"):
            results.append(_measure(
                "reap.finished_workers_fast (0 cand)",
                lambda: reap_finished_workers_for(ctx, project=env["repos"][1]),
                iters=iters,
                warmup=warmup,
            ))
        if want("reap.finished_workers_scan"):
            results.append(_measure(
                "reap.finished_workers_scan (20 cand)",
                lambda: reap_finished_workers_for(ctx, project=repo0),
                iters=iters,
                warmup=warmup,
            ))
        if want("reap.quick_idle_scan"):
            live_rows = {k: v.raw for k, v in (ctx.hc.live_rows() or {}).items()}
            results.append(_measure(
                "reap.quick_idle_scan (24 sessions)",
                lambda: quick_svc.reap_idle_terminals(live_rows=live_rows),
                iters=iters,
                warmup=warmup,
            ))

        # 7. osutil.normalize_session_kind
        if want("osutil.normalize_session_kind"):
            samples = env["kind_10k"]

            def _norm_10k() -> None:
                norm = osutil.normalize_session_kind
                for s in samples:
                    norm(s)

            results.append(_measure(
                "osutil.normalize_session_kind (10k)",
                _norm_10k,
                iters=iters,
                warmup=warmup,
                unit_count=10_000,
            ))

        return {
            "meta": {
                "python": platform.python_version(),
                "platform": platform.platform(),
                "machine": platform.machine(),
                "iters": iters,
                "warmup": warmup,
                "synthetic_scale": {"projects": 6, "tasks": 200, "events": 1500, "quick_sessions": 24},
            },
            "benchmarks": results,
        }


def _print_table(payload: dict[str, Any]) -> None:
    meta = payload["meta"]
    print(f"dudu pmlib benchmark | Python {meta['python']} | {meta['platform']} | iters={meta['iters']}")
    print()
    hdr = f"{'Benchmark':40s} | {'p50 (ms)':>10s} | {'p95 (ms)':>10s} | {'mean (ms)':>10s} | {'ops/s':>12s}"
    print(hdr)
    print("-" * len(hdr))
    for r in payload["benchmarks"]:
        print(
            f"{r['name']:40s} | {r['p50_ms']:10.3f} | {r['p95_ms']:10.3f} | "
            f"{r['mean_ms']:10.3f} | {r['ops_per_sec']:12.1f}"
        )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Synthetic benchmark suite for dudu pmlib hot paths.")
    ap.add_argument("--iters", type=int, default=20, help="Measured iterations per benchmark (default: 20)")
    ap.add_argument("--warmup", type=int, default=2, help="Warmup iterations per benchmark (default: 2)")
    ap.add_argument("--only", type=str, default="", help="Comma-separated substring filter for benchmark names")
    ap.add_argument("--json", action="store_true", help="Emit machine-readable JSON output")
    args = ap.parse_args(argv)
    only = {s.strip() for s in args.only.split(",") if s.strip()} or None
    payload = run_benchmarks(iters=max(1, args.iters), warmup=max(0, args.warmup), only=only)
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        _print_table(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
