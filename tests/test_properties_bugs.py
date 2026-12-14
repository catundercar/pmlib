"""Seeded, shrinking property-based tests derived from dudu's historical bug fixes.

Covers recent fix/bug commits across:
  1. osutil.normalize_session_kind (5685296c)
  2. quick prompts_pending expiration (cceb1b23)
  3. shell-managed PM & terminal status / turn_reducer (10eba5de, bf1a3175, af8d3a2e)
  4. reap_idle_terminals & reap_finished_workers_for safety rails (256ac203, 2cdeefa9)
  5. deliver cursor / range algebra / dedup / ordering / policy precedence (29f7d27c, c5426563)
  6. ledger locks, atomic writes, path-traversal guards & all_events racy-git cache (dc8629cb, 3dfb0ca6, d957b1b4)
  7. task state machine, apply_transition idempotency, depends_on DAG & plan sync
  8. worktree & land authorization guards

Standard-library only (works without hypothesis/pytest); uses deterministic seeds with
automatic shrinking so any failure prints a minimal reproducible counterexample.
"""
from __future__ import annotations

import copy
import datetime
import json
import os
from pathlib import Path
import random
import string
import sys
import tempfile
import unittest
from typing import Any, Callable, TypeVar

TESTS_DIR = Path(__file__).resolve().parent
SCRIPTS_DIR = TESTS_DIR.parent / "src"
for _p in (str(TESTS_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fakes import FakeClock, FakeHc, FakeProcs, FakeTui, StubGit, make_ctx  # noqa: E402
from pmlib import osutil, store as store_mod  # noqa: E402
from pmlib.errors import NotFound, Refused  # noqa: E402
from pmlib.events.deliver import (  # noqa: E402
    MAX_RECEIVED_RANGES,
    Delivery,
    _add_range,
    _is_covered,
    _normalize_ranges,
    batch_stretch,
    classify_item,
    delivery_policy_for,
    prompt_kind,
    split_piggyback_batch,
    unwrap_pasted,
)
from pmlib.landing import Landing  # noqa: E402
from pmlib.ledger.deps import DEP_MET_STATUSES, evaluate_depends_on, parse_depends_on  # noqa: E402
from pmlib.ledger.plan import parse_plan_steps, plan_progress, sync_plan_for_status  # noqa: E402
from pmlib.ledger.task import ACTIVE, CLOSED  # noqa: E402
from pmlib.ledger.transition import (  # noqa: E402
    Transition,
    TransitionHooks,
    TransitionPlan,
    UpdateRequest,
    apply_transition,
)
from pmlib.project.conversation import Conversation  # noqa: E402
from pmlib.project.turn_reducer import (  # noqa: E402
    _redact_string,
    default_state_v2,
    reduce as reduce_turn,
)
from pmlib.quick.service import QuickSessions  # noqa: E402
from pmlib.quick.store import (  # noqa: E402
    append_prompt,
    derive_title,
    valid_quick_id,
    validate_msg_id,
    validate_rel_path,
    write_session,
)
from pmlib.terminals.hc import (  # noqa: E402
    SHELL_NAMES,
    is_shell_terminal,
    send_succeeded,
    terminal_has_active_report,
    terminal_record_status,
)
from pmlib.workers.lifecycle import reap_finished_workers_for  # noqa: E402


T = TypeVar("T")


# ── Lightweight deterministic property runner with shrinking ──────────────────

def _shrink_value(val: Any) -> list[Any]:
    """Generate smaller candidate values for counterexample minimization."""
    cands: list[Any] = []
    if isinstance(val, str):
        if len(val) > 0:
            cands.append("")
            half = len(val) // 2
            if half > 0:
                cands.append(val[:half])
                cands.append(val[half:])
            for i in range(min(len(val), 16)):
                cands.append(val[:i] + val[i + 1:])
    elif isinstance(val, int) and not isinstance(val, bool):
        if val != 0:
            cands.append(0)
            if abs(val) > 1:
                cands.append(val // 2)
                cands.append(val - 1 if val > 0 else val + 1)
    elif isinstance(val, list):
        if len(val) > 0:
            cands.append([])
            if len(val) > 1:
                half = len(val) // 2
                cands.append(val[:half])
                cands.append(val[half:])
            for i in range(min(len(val), 12)):
                cands.append(val[:i] + val[i + 1:])
            for i in range(min(len(val), 6)):
                for s in _shrink_value(val[i])[:3]:
                    nxt = list(val)
                    nxt[i] = s
                    cands.append(nxt)
    elif isinstance(val, tuple):
        for i in range(len(val)):
            for s in _shrink_value(val[i])[:4]:
                nxt = list(val)
                nxt[i] = s
                cands.append(tuple(nxt))
    elif isinstance(val, dict):
        keys = list(val.keys())
        for k in keys[:8]:
            d = dict(val)
            d.pop(k, None)
            cands.append(d)
        for k in keys[:6]:
            for s in _shrink_value(val[k])[:3]:
                d = dict(val)
                d[k] = s
                cands.append(d)
    return cands


def check_property(
    name: str,
    gen: Callable[[random.Random], T],
    prop: Callable[[T], None],
    *,
    trials: int = 120,
    seed: int = 20261207,
    max_shrinks: int = 80,
) -> None:
    """Run `prop(gen(rng))` for `trials` seeded cases; on failure, shrink to minimal counterexample."""
    rng = random.Random(seed)
    for trial in range(trials):
        sample = gen(rng)
        try:
            prop(sample)
        except AssertionError as orig_err:
            best = sample
            best_err = orig_err
            for _ in range(max_shrinks):
                improved = False
                for cand in _shrink_value(best):
                    try:
                        prop(cand)
                    except AssertionError as err:
                        best = cand
                        best_err = err
                        improved = True
                        break
                    except Exception:
                        continue
                if not improved:
                    break
            raise AssertionError(
                f"Property {name!r} failed (seed={seed}, trial={trial})\n"
                f"Minimal counterexample: {best!r}\n"
                f"Reason: {best_err}"
            ) from best_err


# ── 1. normalize_session_kind (5685296c) ──────────────────────────────────────

class TestNormalizeSessionKindProperties(unittest.TestCase):
    _ALPHABET = string.ascii_letters + string.digits + " /\\._-'\"\t\n:"
    _KINDS = ("claude", "claude-code", "antigravity", "agy", "codex", "pi")
    _CANON = {"claude-code": "claude", "antigravity": "agy"}
    _EXTS = ("", ".exe", ".EXE", ".cmd", ".CMD", ".bat", ".BAT")

    def test_idempotence_lowercase_and_fail_closed(self) -> None:
        def gen(rng: random.Random) -> Any:
            mode = rng.randrange(5)
            if mode == 0:
                return None if rng.random() < 0.3 else (" " * rng.randrange(6))
            if mode == 1:
                k = rng.choice(self._KINDS)
                ext = rng.choice(self._EXTS)
                if rng.random() < 0.5:
                    k = k.upper()
                prefix = rng.choice(["", "/usr/local/bin/", "/opt/My Tools/", r"C:\Program Files\AI\\", r"\\srv\share\\"])
                tok = f"{prefix}{k}{ext}"
                if " " in tok and rng.random() < 0.8:
                    q = rng.choice(['"', "'"])
                    tok = f"{q}{tok}{q}"
                flags = rng.choice(["", " --model opus", " -p 'hello world'", " --resume 123"])
                return f"{' ' * rng.randrange(3)}{tok}{flags}{' ' * rng.randrange(3)}"
            n = rng.randint(1, 32)
            return "".join(rng.choice(self._ALPHABET) for _ in range(n))

        def prop(raw: Any) -> None:
            out = osutil.normalize_session_kind(raw)
            self.assertIsInstance(out, str)
            # Idempotence
            self.assertEqual(osutil.normalize_session_kind(out), out, f"not idempotent on {raw!r} -> {out!r}")
            # Lowercase ASCII invariant
            self.assertEqual(out, out.lower(), f"uppercase leaked: {out!r}")
            # Empty vs fail-closed non-empty
            if raw is None or not str(raw).strip():
                self.assertEqual(out, "")
            else:
                self.assertTrue(len(out) > 0, f"non-empty input {raw!r} collapsed to empty string")

        check_property("normalize_session_kind.invariants", gen, prop, trials=400, seed=101)

    def test_canonical_command_paths(self) -> None:
        def gen(rng: random.Random) -> tuple[str, str]:
            kind = rng.choice(self._KINDS)
            expected = self._CANON.get(kind, kind)
            styled = "".join(c.upper() if rng.random() < 0.4 else c for c in kind)
            ext = rng.choice(self._EXTS)
            is_win = rng.random() < 0.5
            if is_win:
                folder = rng.choice([r"C:\bin", r"C:\Program Files\Dudu", r"\\host\tools"])
                path = f"{folder}\\{styled}{ext}"
            else:
                folder = rng.choice(["/usr/bin", "/opt/homebrew/bin", "/Applications/My App"])
                path = f"{folder}/{styled}{ext}"
            if " " in path:
                q = rng.choice(['"', "'"])
                path = f"{q}{path}{q}"
            args = rng.choice(["", " --flag", " --foo=bar baz"])
            return f"  {path}{args}  ", expected

        def prop(pair: tuple[str, str]) -> None:
            cmd, expected = pair
            self.assertEqual(osutil.normalize_session_kind(cmd), expected)

        check_property("normalize_session_kind.canonical", gen, prop, trials=250, seed=102)


# ── 2. Quick prompts_pending expiration (cceb1b23) ────────────────────────────

class TestPromptsPendingProperties(unittest.TestCase):
    def test_prompts_pending_expiry_rules(self) -> None:
        with tempfile.TemporaryDirectory(prefix="prop-pending-") as td:
            home = Path(td)
            ctx = make_ctx(home, hc=FakeHc(), tui=FakeTui(server_ok=False), clock=FakeClock())
            qf = ctx.home.quick_session("q-20261207-abcd")
            qf.ensure()

            def gen(rng: random.Random) -> dict[str, Any]:
                base_ms = 1_700_000_000_000
                n_prompts = rng.randint(1, 6)
                prompts = []
                for i in range(n_prompts):
                    p_ms = base_ms + rng.randint(-60_000, 60_000)
                    ts_iso = datetime.datetime.fromtimestamp(p_ms / 1000.0, tz=datetime.timezone.utc).strftime(
                        "%Y-%m-%dT%H:%M:%SZ"
                    )
                    prompts.append({
                        "msg_id": f"m-{i}",
                        "text": f"prompt body {i}",
                        "ts": ts_iso,
                        "ts_ms": p_ms,
                        "terminal": rng.choice(["", "tq1", "tq_old"]),
                        "attachments": ["a.png"] if rng.random() < 0.3 else [],
                    })
                items = []
                for j in range(rng.randint(0, 4)):
                    it_ms = base_ms + rng.randint(-60_000, 90_000)
                    role = rng.choice(["user", "assistant"])
                    txt = rng.choice([
                        f"prompt body {rng.randrange(n_prompts)}",
                        f"prompt body {rng.randrange(n_prompts)}\n\n[Attachments]\n- a.png",
                        f"unrelated {j}",
                    ])
                    items.append({"role": role, "text": txt, "ts_ms": it_ms})
                return {
                    "prompts": prompts,
                    "items": items,
                    "terminal_live": rng.choice([True, False]),
                    "terminal_status": rng.choice(["working", "idle", "done", "blocked", ""]),
                    "current_terminal": rng.choice(["", "tq1"]),
                    "now_ms": base_ms + rng.randint(0, 120_000),
                    "idle_grace_ms": rng.choice([5_000, 15_000, 30_000]),
                }

            def prop(case: dict[str, Any]) -> None:
                # Overwrite prompts.jsonl cleanly for this trial
                qf.prompts.write_text(
                    "\n".join(json.dumps(p) for p in case["prompts"]) + "\n",
                    encoding="utf-8",
                )
                out = QuickSessions._pending_prompts(
                    qf,
                    case["items"],
                    terminal_live=case["terminal_live"],
                    terminal_status=case["terminal_status"],
                    current_terminal=case["current_terminal"],
                    now_ms=case["now_ms"],
                    idle_grace_ms=case["idle_grace_ms"],
                )
                if not case["terminal_live"]:
                    self.assertEqual(out, [], "dead terminal must never keep pending prompts")
                    return
                latest_ms = max((it["ts_ms"] for it in case["items"]), default=None)
                seen_user_exact = {it["text"].strip() for it in case["items"] if it["role"] == "user"}
                seen_user_att = {
                    it["text"].split("\n\n[Attachments]\n")[0].strip()
                    for it in case["items"]
                    if it["role"] == "user"
                }
                is_idle = case["terminal_status"] in ("idle", "done")
                for p in out:
                    # Must not match seen transcript user prompt (attachment stripping only when prompt had attachments)
                    if p.get("attachments"):
                        self.assertNotIn(p["text"].strip(), seen_user_att)
                    else:
                        self.assertNotIn(p["text"].strip(), seen_user_exact)
                    # Must not belong to a replaced terminal
                    if p["terminal"] and case["current_terminal"]:
                        self.assertEqual(p["terminal"], case["current_terminal"])
                    # Must not predate latest transcript turn
                    if latest_ms is not None:
                        self.assertGreaterEqual(p["ts_ms"], latest_ms)
                    # Must not be past idle grace period on idle/done terminal
                    if is_idle:
                        self.assertLess(case["now_ms"] - p["ts_ms"], case["idle_grace_ms"])

            check_property("quick.prompts_pending", gen, prop, trials=200, seed=201)


# ── 3. Shell-managed PM & terminal status / turn_reducer ──────────────────────

class TestShellAndTurnReducerProperties(unittest.TestCase):
    def test_is_shell_terminal_and_record_status_rank(self) -> None:
        rank = {"error": 5, "blocked": 4, "working": 3, "idle": 2, "done": 1}

        def gen(rng: random.Random) -> dict[str, Any]:
            state = rng.choice(["live", "exited", "gone"])
            is_seat = rng.random() < 0.35
            shell = rng.choice(sorted(SHELL_NAMES))
            argv = ["python3", "/x/pm.py", "seat", "--project", "demo"] if is_seat else [f"/bin/{shell}"]
            fg_prog = rng.choice([f"/bin/{shell}", "/usr/local/bin/claude", "/usr/local/bin/codex"])
            primary = rng.choice([None, "", {"state": ""}, {"state": rng.choice(list(rank))}, rng.choice(list(rank))])
            records = {}
            for k in range(rng.randint(0, 4)):
                records[f"rec/{k}"] = {"state": rng.choice(["", "done", "idle", "working", "blocked", "error", "weird"]), "msg": f"m{k}"}
            return {
                "state": state,
                "argv": argv,
                "foreground": {"argv": [fg_prog]},
                "status": primary,
                "records": records,
                "_is_seat": is_seat,
                "_fg_is_shell": Path(fg_prog).name in SHELL_NAMES,
            }

        def prop(info: dict[str, Any]) -> None:
            # is_shell_terminal invariants
            got_shell = is_shell_terminal(info)
            if info["state"] != "live" or info["_is_seat"]:
                self.assertFalse(got_shell, f"non-live or seat terminal classified as shell: {info!r}")
            else:
                self.assertEqual(got_shell, info["_fg_is_shell"])

            # terminal_record_status rank invariants
            eff_st, _ = terminal_record_status(info)
            raw_st = info["status"]
            primary_st = (
                str(raw_st.get("state") or "").strip().lower()
                if isinstance(raw_st, dict)
                else (raw_st.strip().lower() if isinstance(raw_st, str) else "")
            )
            if primary_st:
                self.assertEqual(eff_st, primary_st)
            else:
                rec_states = [r["state"].lower() for r in info["records"].values() if r["state"]]
                if not rec_states:
                    self.assertEqual(eff_st, "")
                else:
                    best = max(rank.get(s, 0) for s in rec_states)
                    self.assertEqual(rank.get(eff_st, 0), best)

            # send_succeeded fail-closed when active report & started=False
            has_rep = terminal_has_active_report(info)
            if has_rep:
                self.assertFalse(send_succeeded({"started": False, "status": None}, info))
            self.assertFalse(send_succeeded({"error": "boom", "started": True}, info))
            self.assertTrue(send_succeeded({"started": True}, info))

        check_property("hc.shell_and_record_status", gen, prop, trials=300, seed=301)

    def test_turn_reducer_tool_only_stop_and_redaction(self) -> None:
        def gen(rng: random.Random) -> tuple[str, int]:
            secret = rng.choice([
                f"sk-ant-{''.join(rng.choices(string.ascii_letters + string.digits, k=16))}",
                f"ghp_{''.join(rng.choices(string.ascii_letters + string.digits, k=20))}",
                f"AIza{''.join(rng.choices(string.ascii_letters + string.digits, k=20))}",
                f"AKIA{''.join(rng.choices(string.ascii_uppercase + string.digits, k=16))}",
                f"Bearer {''.join(rng.choices(string.ascii_letters + string.digits, k=16))}",
            ])
            return secret, rng.randint(1, 5)

        def prop(case: tuple[str, int]) -> None:
            secret, n_tools = case
            redacted = _redact_string(f"log output {secret} done")
            token_core = secret.split()[-1]
            self.assertNotIn(token_core, redacted, f"secret leaked after _redact_string: {redacted!r}")

            # Tool-only turn closed by hook_stop with has_reply=False must stay ended=True (bf1a3175)
            st = default_state_v2()
            t0 = 1_700_000_000_000
            st = reduce_turn(st, {"kind": "hook_prompt", "t": t0, "prompt": "check status", "endpoint_uid": "hc:local:t1", "epoch": 1})
            for i in range(n_tools):
                st = reduce_turn(st, {"kind": "hook_tool", "t": t0 + 1000 * (i + 1), "tool": f"Bash_{i}", "endpoint_uid": "hc:local:t1", "epoch": 1})
            st = reduce_turn(st, {"kind": "hook_stop", "t": t0 + 10_000, "has_reply": False, "endpoint_uid": "hc:local:t1", "epoch": 1})
            self.assertEqual(st["turn"]["phase"], "idle")
            self.assertIsNotNone(st["last_turn"])
            self.assertEqual(st["last_turn"]["outcome"], "replied", "hook_stop on tool-only turn must close as replied")

        check_property("turn_reducer.stop_and_redaction", gen, prop, trials=120, seed=302)


# ── 4. reap_finished_workers_for & reap_idle_terminals safety rails ───────────

class TestReapSafetyProperties(unittest.TestCase):
    def test_reap_finished_workers_never_kills_protected_or_active(self) -> None:
        def gen(rng: random.Random) -> dict[str, Any]:
            status = rng.choice(ACTIVE + CLOSED)
            is_pm = rng.random() < 0.25
            label_role = rng.choice(["", "pm", "worker", "helper", "quick"])
            label_task_match = rng.random() < 0.7
            term_state = rng.choice(["live", "exited"])
            agent_state = rng.choice(["idle", "done", "working", "blocked", ""])
            idle_min = rng.choice([0, 5, 29, 30, 60, 120])
            bg_work = rng.random() < 0.2
            has_active_review = rng.random() < 0.2
            has_running_helper = rng.random() < 0.2
            helper_mode = rng.choice(["exec", "advisor"])
            dispatched = rng.random() < 0.8
            is_remote = rng.random() < 0.15
            is_caller_pane = rng.random() < 0.1
            return {
                "status": status,
                "is_pm": is_pm,
                "label_role": label_role,
                "label_task_match": label_task_match,
                "term_state": term_state,
                "agent_state": agent_state,
                "idle_min": idle_min,
                "bg_work": bg_work,
                "has_active_review": has_active_review,
                "has_running_helper": has_running_helper,
                "helper_mode": helper_mode,
                "dispatched": dispatched,
                "is_remote": is_remote,
                "is_caller_pane": is_caller_pane,
            }

        def prop(c: dict[str, Any]) -> None:
            with tempfile.TemporaryDirectory(prefix="prop-reap-w-") as td:
                root = Path(td)
                repo = root / "repo"
                repo.mkdir()
                clock = FakeClock(datetime.datetime(2026, 12, 7, 12, 0, 0))
                now_ms = int(clock.time() * 1000)
                term = "remote1/tw1" if c["is_remote"] else "tw1"
                tid = "demo-t1"
                labels: dict[str, Any] = {}
                if c["label_task_match"]:
                    labels["task"] = tid
                else:
                    labels["task"] = "other-task"
                if c["label_role"] == "pm":
                    labels["pm"] = "demo"
                elif c["label_role"] == "helper":
                    labels["helper"] = "h1"
                elif c["label_role"] == "quick":
                    labels["quick"] = "q-20261207-0001"
                elif c["label_role"]:
                    labels["dudu.role"] = c["label_role"]

                term_info: dict[str, Any] = {
                    "address": term,
                    "state": c["term_state"],
                    "labels": labels,
                    "status": {"state": c["agent_state"]} if c["agent_state"] else {},
                    "status_ms": now_ms - c["idle_min"] * 60_000,
                    "finished_ms": now_ms - c["idle_min"] * 60_000,
                    "created_ms": now_ms - c["idle_min"] * 60_000,
                    "argv": ["codex"],
                }
                hc = FakeHc(terminals={term: term_info}, clock=clock)
                ctx = make_ctx(
                    root / "home",
                    pane=(f"hc:{term}" if c["is_caller_pane"] else ""),
                    hc=hc,
                    tui=FakeTui(server_ok=False),
                    clock=clock,
                    config={"workers": {"finished_worker_idle_ttl_minutes": 30}},
                )
                ctx.procs.background_work = lambda _info: c["bg_work"]
                if c["is_pm"]:
                    ctx.store.change_registration(
                        "demo",
                        lambda _cur: {
                            "name": "pm-demo",
                            "project": "demo",
                            "slug": "demo",
                            "repo": str(repo),
                            "runtime": "hc",
                            "terminal": term,
                            "pane": f"hc:{term}",
                        },
                    )
                task_rec: dict[str, Any] = {
                    "id": tid,
                    "project": "demo",
                    "project_slug": "demo",
                    "repo": str(repo),
                    "status": c["status"],
                    "pane": f"hc:{term}",
                    "updated": "2026-12-07 10:00",
                    "created": "2026-12-07 09:00",
                    "dispatched": {"at": "2026-12-07 09:00", "pane": f"hc:{term}"} if c["dispatched"] else None,
                    "helpers": (
                        [{"name": "h1", "status": "running", "mode": c["helper_mode"], "terminal": "th1"}]
                        if c["has_running_helper"]
                        else []
                    ),
                }
                ctx.store.change_task(tid, lambda _cur: dict(task_rec))
                if c["has_active_review"]:
                    ctx.store.change_task(
                        "demo-t1-rev",
                        lambda _cur: {
                            "id": "demo-t1-rev",
                            "project": "demo",
                            "project_slug": "demo",
                            "repo": str(repo),
                            "review_of": tid,
                            "status": "in_progress",
                            "pane": "hc:tr1",
                            "updated": "2026-12-07 11:00",
                            "created": "2026-12-07 11:00",
                        },
                    )

                reaped = reap_finished_workers_for(ctx)
                must_protect = (
                    c["status"] not in CLOSED
                    or c["is_pm"]
                    or c["label_role"] in ("pm", "helper", "quick")
                    or not c["label_task_match"]
                    or not c["dispatched"]
                    or c["is_remote"]
                    or c["is_caller_pane"]
                    or c["has_active_review"]
                    or (c["has_running_helper"] and c["helper_mode"] != "advisor")
                    or c["idle_min"] < 30
                    or (c["term_state"] == "live" and c["agent_state"] not in ("idle", "done"))
                    or (c["term_state"] == "live" and c["bg_work"])
                )
                if must_protect:
                    self.assertEqual(reaped, [], f"unsafe reap happened under {c!r}")
                    self.assertIn(term, hc.terminals, f"protected terminal was removed under {c!r}")

        check_property("reap.finished_workers_safety", gen, prop, trials=120, seed=401)

    def test_reap_idle_quick_stale_snapshot_guard(self) -> None:
        """Stale hc ls snapshot says idle/old, while live hc get shows working or recently active -> NEVER kill."""
        def gen(rng: random.Random) -> dict[str, Any]:
            return {
                "live_agent_state": rng.choice(["working", "blocked", "idle"]),
                "live_idle_hours": rng.choice([0.1, 5.0, 11.9, 12.5, 24.0]),
                "rec_status": rng.choice(["idle", "working", "blocked", "archived"]),
                "has_question": rng.choice([True, False]),
                "is_remote": rng.choice([True, False]),
            }

        def prop(c: dict[str, Any]) -> None:
            with tempfile.TemporaryDirectory(prefix="prop-reap-q-") as td:
                root = Path(td)
                clock = FakeClock(datetime.datetime(2026, 12, 7, 12, 0, 0))
                now_ms = int(clock.time() * 1000)
                term = "tq1"
                qid = "q-20261207-0001"
                live_ms = now_ms - int(c["live_idle_hours"] * 3600_000)
                hc = FakeHc(
                    terminals={
                        term: {
                            "address": term,
                            "state": "live",
                            "labels": {"quick": qid},
                            "status": {"state": c["live_agent_state"]},
                            "status_ms": live_ms,
                            "created_ms": now_ms - 48 * 3600_000,
                        }
                    },
                    clock=clock,
                )
                ctx = make_ctx(
                    root / "home",
                    hc=hc,
                    tui=FakeTui(server_ok=False),
                    clock=clock,
                    config={"quick": {"idle_ttl_hours": 12}},
                )
                qf = ctx.home.quick_session(qid)
                qf.work.mkdir(parents=True, exist_ok=True)
                write_session(
                    qf,
                    {
                        "id": qid,
                        "title": "q",
                        "kind": "claude",
                        "cwd": str(qf.work),
                        "terminal": term,
                        "pane": f"hc:{term}",
                        "machine": "remote-box" if c["is_remote"] else "",
                        "status": c["rec_status"],
                        "question": {"tool": "AskUserQuestion"} if c["has_question"] else None,
                        "last_active_ms": now_ms - 36 * 3600_000,  # stale record looks 36h old
                    },
                )
                stale_snapshot = {
                    term: {
                        "address": term,
                        "state": "live",
                        "status": {"state": "idle"},
                        "status_ms": now_ms - 36 * 3600_000,
                    }
                }
                reaped = QuickSessions(ctx).reap_idle_terminals(live_rows=stale_snapshot)
                must_protect = (
                    c["is_remote"]
                    or c["rec_status"] in ("archived", "blocked")
                    or c["has_question"]
                    or c["live_agent_state"] in ("working", "blocked")
                    or c["live_idle_hours"] < 12.0
                )
                if must_protect:
                    self.assertEqual(reaped, [], f"quick reap violated guard under {c!r}")
                    self.assertEqual(hc.terminals[term]["state"], "live")

        check_property("reap.quick_idle_stale_snapshot", gen, prop, trials=80, seed=402)


# ── 5. deliver cursor, range algebra, dedup, ordering & policy ────────────────

class TestDeliverProperties(unittest.TestCase):
    def test_received_range_algebra_invariants(self) -> None:
        def gen(rng: random.Random) -> list[Any]:
            n = rng.randint(0, 20)
            out: list[Any] = []
            for _ in range(n):
                if rng.random() < 0.15:
                    # Malformed entries must be ignored
                    out.append(rng.choice([[5, 5], [10, 3], [-1, 5], [True, 4], "bad", [1]]))
                else:
                    a = rng.randint(0, 200)
                    b = a + rng.randint(1, 50)
                    out.append([a, b])
            return out

        def prop(raw: list[Any]) -> None:
            norm = _normalize_ranges(raw)
            # Idempotent
            self.assertEqual(_normalize_ranges(norm), norm)
            # Bounded
            self.assertLessEqual(len(norm), MAX_RECEIVED_RANGES)
            # Strictly sorted, disjoint, non-adjacent, positive length
            for i, (a, b) in enumerate(norm):
                self.assertGreaterEqual(a, 0)
                self.assertLess(a, b)
                if i > 0:
                    self.assertLess(norm[i - 1][1], a, f"overlapping/adjacent ranges: {norm}")
            # Every valid input range must be covered by normalized output
            for item in raw:
                if (
                    isinstance(item, list)
                    and len(item) == 2
                    and isinstance(item[0], int)
                    and not isinstance(item[0], bool)
                    and isinstance(item[1], int)
                    and not isinstance(item[1], bool)
                    and 0 <= item[0] < item[1]
                ):
                    self.assertTrue(_is_covered(norm, item[0], item[1]), f"{item} not covered by {norm}")
            # Adding a new valid range preserves all prior coverage + covers the new range
            added = _add_range(norm, 77, 99)
            self.assertTrue(_is_covered(added, 77, 99))
            for a, b in norm:
                self.assertTrue(_is_covered(added, a, b))

        check_property("deliver.range_algebra", gen, prop, trials=250, seed=501)

    def test_cursor_monotonicity_and_ack_dedup(self) -> None:
        def gen(rng: random.Random) -> list[tuple[str, int, int]]:
            ops: list[tuple[str, int, int]] = []
            for _ in range(rng.randint(5, 25)):
                op = rng.choice(["advance", "ack", "ack"])
                a = rng.randint(0, 400)
                b = a + rng.randint(1, 80)
                ops.append((op, a, b))
            return ops

        def prop(ops: list[tuple[str, int, int]]) -> None:
            with tempfile.TemporaryDirectory(prefix="prop-dlv-") as td:
                root = Path(td)
                repo = root / "repo"
                repo.mkdir()
                ctx = make_ctx(root / "home", hc=FakeHc(), tui=FakeTui(server_ok=False), clock=FakeClock())
                dlv = Delivery(ctx, repo, slug="demo", settle=0)
                log = ctx.home.project("demo").conversation
                log.parent.mkdir(parents=True, exist_ok=True)
                log.write_bytes(b"x" * 600)

                prev_offset = 0
                covered_model: list[list[int]] = []
                for op, a, b in ops:
                    if op == "advance":
                        dlv.advance_delivered(a)
                        cur = dlv.delivered_offset()
                        self.assertGreaterEqual(cur, prev_offset, "cursor regressed on non-shrinking log")
                        self.assertGreaterEqual(cur, a, "cursor did not reach requested offset")
                        prev_offset = cur
                    else:
                        was_cov = _is_covered(covered_model, a, b)
                        first_time = dlv.ack_delivery(a, b)
                        self.assertEqual(first_time, not was_cov, f"ack_delivery dedup mismatch for ({a}, {b})")
                        # Immediate duplicate MUST return False
                        self.assertFalse(dlv.ack_delivery(a, b), f"duplicate ack ({a}, {b}) returned True")
                        covered_model = _add_range(covered_model, a, b)
                        cur = dlv.delivered_offset()
                        self.assertGreaterEqual(cur, prev_offset)
                        self.assertGreaterEqual(cur, b)
                        prev_offset = cur

        check_property("deliver.cursor_monotonic_and_dedup", gen, prop, trials=60, seed=502)

    def test_pasted_unwrap_batch_stretch_and_policy_precedence(self) -> None:
        def gen_stretch(rng: random.Random) -> tuple[int, int, list[str]]:
            a = rng.randint(0, 50000)
            b = a + rng.randint(0, 5000)
            # Single outer <hc> at most (matching real hc send wrapping), plus arbitrary pasted/hint layers
            layers: list[str] = []
            used_hc = False
            for _ in range(rng.randint(0, 4)):
                choices = ["pasted", "hint"] + ([] if used_hc else ["hc"])
                w = rng.choice(choices)
                if w == "hc":
                    used_hc = True
                layers.append(w)
            return a, b, layers

        def prop_stretch(case: tuple[int, int, list[str]]) -> None:
            a, b, layers = case
            if a < 0 or b < a:
                return
            wrapped = f"[from pm.py deliver] 2 events ({a}-{b})\nbody line (999-1000) ignored"
            for w in layers:
                if w == "hc":
                    wrapped = f'<hc from="t3">{wrapped}</hc>'
                elif w == "pasted":
                    wrapped = f"<pasted_content>{wrapped}</pasted_content>"
                else:
                    wrapped = f"[Occupation hint] busy\n{wrapped}"
            self.assertEqual(batch_stretch(wrapped), (a, b))
            u = unwrap_pasted(wrapped)
            self.assertEqual(unwrap_pasted(u), u, "unwrap_pasted must be idempotent")
            kind, _, _ = prompt_kind(wrapped)
            self.assertEqual(kind, "batch")

        check_property("deliver.batch_stretch_and_prompt_kind", gen_stretch, prop_stretch, trials=200, seed=503)

        # Sibling <pasted_content> blocks must NOT be stripped
        sib = "<pasted_content>first</pasted_content><pasted_content>second</pasted_content>"
        self.assertEqual(unwrap_pasted(sib), sib)

        # Piggyback split round-trip
        primary, tail = split_piggyback_batch("User message\n\n[from pm.py deliver] 1 event (10-40)\n- merged")
        self.assertEqual(primary, "User message")
        self.assertEqual(batch_stretch(tail), (10, 40))

        # Policy precedence: explicit slug MUST beat folder name regardless of case/order (29f7d27c)
        def gen_pol(rng: random.Random) -> tuple[bool, bool, bool]:
            return rng.choice([True, False]), rng.choice([True, False]), rng.choice([True, False])

        def prop_pol(case: tuple[bool, bool, bool]) -> None:
            slug_val, folder_val, reverse_order = case
            entries = [("DemoFolder", {"passive_confirmations": folder_val}), ("custom-slug", {"passive_confirmations": slug_val})]
            if reverse_order:
                entries.reverse()
            cfg = {"delivery": {"passive_confirmations": not slug_val, "projects": dict(entries)}}
            pol = delivery_policy_for(cfg, slug="custom-slug", repo="/tmp/DemoFolder")
            self.assertEqual(pol.passive_confirmations, slug_val)

        check_property("deliver.policy_precedence", gen_pol, prop_pol, trials=40, seed=504)


# ── 6. Ledger locks, atomic writes, path guards & racy-git cache ──────────────

class TestStoreAndLedgerSafetyProperties(unittest.TestCase):
    def test_id_slug_and_path_traversal_guards(self) -> None:
        bad_parts = ["..", "../", "..\\", "/etc/passwd", "a/b", "a\\b", ".hidden", "x\x00y", "", "   "]

        def gen(rng: random.Random) -> str:
            if rng.random() < 0.6:
                return rng.choice(bad_parts) + rng.choice(["", "foo", "/bar", ".."])
            chars = string.ascii_letters + string.digits + "/\\.\x00-_"
            return "".join(rng.choice(chars) for _ in range(rng.randint(1, 20)))

        def prop(s: str) -> None:
            has_traversal = (not s) or s.startswith(".") or ".." in s or "/" in s or "\\" in s or "\x00" in s
            if has_traversal:
                self.assertFalse(store_mod.valid_task_id(s), f"valid_task_id accepted unsafe {s!r}")
                self.assertFalse(store_mod.valid_slug(s), f"valid_slug accepted unsafe {s!r}")
                self.assertFalse(valid_quick_id(s), f"valid_quick_id accepted unsafe {s!r}")
                with self.assertRaises(ValueError):
                    store_mod.normalize_folder_alias(s)
            if "/" in s or "\\" in s or "\x00" in s or ".." in s:
                if ".." in Path(s).parts or s.startswith(("/", "\\")) or "\x00" in s or "\\" in s:
                    with self.assertRaises((ValueError, Refused)):
                        validate_rel_path(s)

        check_property("store.path_traversal_guards", gen, prop, trials=300, seed=601)

    def test_write_atomic_crash_safety_and_cleanup(self) -> None:
        with tempfile.TemporaryDirectory(prefix="prop-atomic-") as td:
            target = Path(td) / "record.json"
            target.write_bytes(b'{"v": 0}\n')

            def gen(rng: random.Random) -> tuple[bytes, bool]:
                n = rng.randint(1, 200)
                data = json.dumps({"v": n, "blob": "a" * rng.randint(0, 100)}).encode("utf-8")
                fail_replace = rng.random() < 0.35
                return data, fail_replace

            def prop(case: tuple[bytes, bool]) -> None:
                data, fail_replace = case
                before = target.read_bytes()
                if fail_replace:
                    def _boom(_src: Path, _dst: Path) -> None:
                        raise OSError("simulated crash before rename")

                    with self.assertRaises(OSError):
                        store_mod.write_atomic(target, data, replace_fn=_boom)
                    self.assertEqual(target.read_bytes(), before, "failed atomic write corrupted target")
                else:
                    store_mod.write_atomic(target, data)
                    self.assertEqual(target.read_bytes(), data)
                # No leaked .tmp files
                leftovers = [p.name for p in target.parent.iterdir() if p.name.endswith(".tmp")]
                self.assertEqual(leftovers, [], f"leaked temp files: {leftovers}")

            check_property("store.write_atomic_crash_safety", gen, prop, trials=80, seed=602)

    def test_all_events_cache_never_stale_on_regrowth_or_replace(self) -> None:
        """Regression property for dc8629cb / 3dfb0ca6 / d957b1b4: same-size rewrite or regrowth never serves stale cache."""
        with tempfile.TemporaryDirectory(prefix="prop-events-cache-") as td:
            ctx = make_ctx(Path(td) / "home", hc=FakeHc(), tui=FakeTui(server_ok=False), clock=FakeClock())
            slug = "demo"
            log = ctx.home.project(slug).conversation
            log.parent.mkdir(parents=True, exist_ok=True)

            def gen(rng: random.Random) -> list[tuple[str, int]]:
                return [(rng.choice(["append", "replace_same_size", "truncate_and_regrow"]), rng.randint(1, 5)) for _ in range(8)]

            def prop(steps: list[tuple[str, int]]) -> None:
                model: list[dict[str, Any]] = []
                log.write_text("", encoding="utf-8")
                nonce = 0
                for action, count in steps:
                    if action == "append":
                        for _ in range(count):
                            nonce += 1
                            ev = {"type": "event", "seq": nonce, "text": f"ev-{nonce:04d}"}
                            ctx.store.append_event(slug, ev)
                            model.append(ev)
                    elif action == "replace_same_size" and model:
                        nonce += 1
                        # Rewrite middle event with EXACT same byte length!
                        idx = len(model) // 2
                        old_txt = model[idx]["text"]
                        new_txt = f"XX-{nonce:04d}"[:len(old_txt)].ljust(len(old_txt), "z")
                        model[idx] = {**model[idx], "text": new_txt}
                        raw = "\n".join(json.dumps(e, ensure_ascii=False) for e in model) + "\n"
                        store_mod.write_atomic(log, raw.encode("utf-8"))
                    else:
                        # Truncate & regrow with fresh events
                        model = []
                        for _ in range(count):
                            nonce += 1
                            model.append({"type": "event", "seq": nonce, "text": f"rg-{nonce:04d}"})
                        raw = "\n".join(json.dumps(e, ensure_ascii=False) for e in model) + "\n"
                        log.write_text(raw, encoding="utf-8")
                    got = ctx.store.all_events(slug)
                    self.assertEqual([e["text"] for e in got], [e["text"] for e in model])

            check_property("store.all_events_racy_cache", gen, prop, trials=40, seed=603)


# ── 7. Task state machine, idempotency, depends_on DAG & plan sync ────────────

class TestLedgerTransitionAndDepsProperties(unittest.TestCase):
    def _dummy_hooks(self) -> TransitionHooks:
        return TransitionHooks(
            blocked_by_worker=lambda t: bool(t.get("_worker_blocked")),
            is_pm_caller=lambda _t: True,
            wake_fields=lambda _t, moved, reported, **_kw: {"source": "pm", "wake": bool(moved or reported)},
            decide_review=lambda _t, _c: (False, "", ""),
            round_starts=lambda _t, _term, _turn: None,
            remember_session=lambda _t: None,
        )

    def test_apply_transition_idempotency_and_worktree_reassigned(self) -> None:
        def gen(rng: random.Random) -> dict[str, Any]:
            return {
                "init_status": rng.choice(ACTIVE + CLOSED),
                "next_status": rng.choice([None] + ACTIVE + CLOSED),
                "note": rng.choice([None, "progress update", "blocked on API"]),
                "new_worktree": rng.choice([None, "/tmp/wt-a", "/tmp/wt-b"]),
                "has_diff_epoch": rng.choice([True, False]),
                "idem_key": f"idem-{rng.randint(1, 9999)}",
            }

        def prop(c: dict[str, Any]) -> None:
            task: dict[str, Any] = {
                "id": "demo-t1",
                "title": "Test task",
                "status": c["init_status"],
                "worktree": "/tmp/wt-orig",
                "log": [],
            }
            if c["has_diff_epoch"]:
                task["diff_epoch"] = 2
            req = UpdateRequest(id="demo-t1", status=c["next_status"], note=c["note"], worktree=c["new_worktree"])
            plan = TransitionPlan(
                request=req,
                fields=req.field_values(),
                idem_key=c["idem_key"],
                env_id="env-1",
            )
            notes: list[str] = []

            def _note(t: dict[str, Any], text: str, **_kw: Any) -> None:
                notes.append(text)
                t.setdefault("log", []).append({"text": text})

            res1 = Transition(plan=plan)
            apply_transition(task, plan, self._dummy_hooks(), _note, "2026-12-07 12:00", res1)
            snap_after_1 = copy.deepcopy(task)
            notes_after_1 = list(notes)

            # Worktree reassignment guard when no diff_epoch
            if c["new_worktree"] is not None and c["new_worktree"] != "/tmp/wt-orig" and not c["has_diff_epoch"]:
                self.assertTrue(task.get("worktree_reassigned"), "missing worktree_reassigned guard")

            # Replay with same idem_key MUST be a pure no-op
            res2 = Transition(plan=plan)
            ret2 = apply_transition(task, plan, self._dummy_hooks(), _note, "2026-12-07 12:01", res2)
            self.assertIsNone(ret2)
            self.assertTrue(res2.already_applied)
            self.assertEqual(task, snap_after_1)
            self.assertEqual(notes, notes_after_1)
            self.assertEqual(res2.changes, res1.changes)

        check_property("ledger.apply_transition_idempotent", gen, prop, trials=200, seed=701)

    def test_depends_on_cycle_rejection_and_readiness(self) -> None:
        def gen(rng: random.Random) -> tuple[int, list[tuple[int, int]], dict[int, str]]:
            n = rng.randint(2, 7)
            edges = [(rng.randrange(n), rng.randrange(n)) for _ in range(rng.randint(2, 12))]
            statuses = {i: rng.choice(ACTIVE + CLOSED) for i in range(n)}
            return n, edges, statuses

        def prop(case: tuple[int, list[tuple[int, int]], dict[int, str]]) -> None:
            n, edges, statuses = case
            with tempfile.TemporaryDirectory(prefix="prop-deps-") as td:
                ctx = make_ctx(Path(td) / "home", hc=FakeHc(), tui=FakeTui(server_ok=False), clock=FakeClock())
                for i in range(n):
                    tid = f"t-{i}"
                    ctx.store.change_task(
                        tid,
                        lambda _cur, tid=tid, st=statuses[i]: {
                            "id": tid,
                            "title": tid,
                            "status": st,
                            "depends_on": [],
                        },
                    )
                adj: dict[int, set[int]] = {i: set() for i in range(n)}

                def reaches(src: int, dst: int) -> bool:
                    seen, stack = set(), [src]
                    while stack:
                        cur = stack.pop()
                        if cur == dst:
                            return True
                        if cur in seen:
                            continue
                        seen.add(cur)
                        stack.extend(adj[cur])
                    return False

                for u, v in edges:
                    would_cycle = (u == v) or reaches(v, u)
                    cur_deps = [f"t-{x}" for x in sorted(adj[u])]
                    if would_cycle:
                        with self.assertRaises(Refused, msg=f"cycle {u}->{v} not refused"):
                            parse_depends_on(f"+t-{v}", task_id=f"t-{u}", existing=cur_deps, store=ctx.store)
                    else:
                        new_deps = parse_depends_on(f"+t-{v}", task_id=f"t-{u}", existing=cur_deps, store=ctx.store)
                        assert new_deps is not None
                        adj[u].add(v)
                        ctx.store.change_task(f"t-{u}", lambda cur, nd=new_deps: {**(cur or {}), "depends_on": nd})

                # Evaluate readiness invariant across all nodes
                all_t = {t["id"]: t for t in ctx.store.tasks()}
                for i in range(n):
                    t = all_t[f"t-{i}"]
                    ev = evaluate_depends_on(t, all_t)
                    all_met = all(all_t[d]["status"] in DEP_MET_STATUSES for d in t["depends_on"])
                    self.assertEqual(ev["all_met"], all_met)
                    self.assertEqual(ev["ready"], (t["status"] == "proposed" and bool(t["depends_on"]) and all_met))

        check_property("ledger.depends_on_dag", gen, prop, trials=60, seed=702)

    def test_plan_parse_and_sync_bounds(self) -> None:
        def gen(rng: random.Random) -> tuple[list[str], str]:
            prefixes = ["", "[ ] ", "[>] ", "[x] ", "- ", "1. "]
            bodies = ["实现接口", "代码审查", "合并到 main", "部署验证", "write tests @work", "review @review"]
            steps = [rng.choice(prefixes) + rng.choice(bodies) for _ in range(rng.randint(1, 6))]
            target_status = rng.choice(ACTIVE + CLOSED)
            return steps, target_status

        def prop(case: tuple[list[str], str]) -> None:
            raw_steps, target_status = case
            steps, explicit = parse_plan_steps(raw_steps, None, outer=True)
            task: dict[str, Any] = {"id": "t-1", "status": target_status, "plan": steps}
            sync_plan_for_status(task, target_status, prev_status="proposed", explicit_outer=False, explicit_outer_states=explicit)
            done_n, total_n, _ = plan_progress(task["plan"])
            self.assertEqual(total_n, len(steps))
            self.assertTrue(0 <= done_n <= total_n)
            if target_status == "done":
                self.assertEqual(done_n, total_n, "done task must mark all plan steps done")

        check_property("ledger.plan_sync_bounds", gen, prop, trials=150, seed=703)


# ── 8. Worktree / Land authorization guards ───────────────────────────────────

class TestLandingGuardProperties(unittest.TestCase):
    def test_worker_and_helper_land_authorization_guards(self) -> None:
        def gen(rng: random.Random) -> dict[str, Any]:
            return {
                "is_review": rng.choice([True, False]),
                "approved": rng.choice([True, False]),
                "same_task": rng.choice([True, False]),
                "session_matches": rng.choice([True, False]),
            }

        def prop(c: dict[str, Any]) -> None:
            with tempfile.TemporaryDirectory(prefix="prop-land-") as td:
                root = Path(td)
                repo = root / "repo"
                repo.mkdir()
                ctx = make_ctx(
                    root / "home",
                    pane="hc:tw1",
                    hc_terminal="tw1",
                    workspace="ws-1",
                    hc=FakeHc(),
                    tui=FakeTui(server_ok=False),
                    git=StubGit(roots={str(repo.resolve()): str(repo.resolve())}),
                    clock=FakeClock(),
                )
                task: dict[str, Any] = {
                    "id": "demo-t1",
                    "project": "demo",
                    "project_slug": "demo",
                    "repo": str(repo),
                    "status": "review",
                    "pane": "hc:tw1" if c["same_task"] else "hc:tw2",
                    "branch": "feat/x",
                    "base": "main",
                }
                if c["is_review"]:
                    task["review_of"] = "demo-parent"
                if c["approved"]:
                    task["land_approved"] = {
                        "by": "pm-demo",
                        "branch": "feat/x",
                        "commit": "abc1234",
                        "executor_pane": "hc:tw1",
                        "executor_workspace": "ws-1" if c["session_matches"] else "ws-other",
                        "executor_session": "sess-1",
                    }
                ctx.store.change_task("demo-t1", lambda _cur: dict(task))
                if not c["same_task"]:
                    ctx.store.change_task(
                        "demo-own",
                        lambda _cur: {
                            "id": "demo-own",
                            "project": "demo",
                            "project_slug": "demo",
                            "repo": str(repo),
                            "status": "in_progress",
                            "pane": "hc:tw1",
                        },
                    )
                landing = Landing(ctx)
                # Whenever review_of, unapproved, wrong task, or mismatched workspace/session -> MUST refuse!
                if c["is_review"] or not c["approved"] or not c["same_task"] or not c["session_matches"]:
                    with self.assertRaises(Refused, msg=f"Landing.verify_caller failed to refuse under {c!r}"):
                        landing.verify_caller(task)

        check_property("landing.verify_caller_guards", gen, prop, trials=60, seed=801)


if __name__ == "__main__":
    unittest.main()
