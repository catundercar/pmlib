"""Table-driven and property-based tests for `pmlib/project/turn_reducer.py` (Invariants I1-I5, T1-T4, §3.5, §4.8)."""
from __future__ import annotations

import os
from pathlib import Path
import random
import sys
import unittest

SCRIPTS = Path(__file__).resolve().parent.parent / "src"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

if "pmlib.context" not in sys.modules:
    _saved = os.environ.get("PM_HOME")
    os.environ["PM_HOME"] = "/nonexistent/pm-home-turn-reducer"
    try:
        from pmlib.project import turn_reducer as tr  # noqa: E402
    finally:
        if _saved is None:
            os.environ.pop("PM_HOME", None)
        else:
            os.environ["PM_HOME"] = _saved
else:
    from pmlib.project import turn_reducer as tr  # noqa: E402


T0 = 1_795_600_000_000


class EndpointAndIdentityTests(unittest.TestCase):
    def test_parse_legacy_endpoint_variants_and_uids(self) -> None:
        self.assertIsNone(tr.parse_legacy_endpoint(""))
        self.assertIsNone(tr.parse_legacy_endpoint(None))

        ep_local = tr.parse_legacy_endpoint("hc:t12", agent_kind="agy", fg_pid=48291)
        assert ep_local is not None
        self.assertEqual(ep_local.runtime, "hc")
        self.assertIsNone(ep_local.machine)
        self.assertEqual(ep_local.terminal, "t12")
        self.assertEqual(ep_local.uid, "hc:local:t12")
        self.assertEqual(ep_local.hc_target, "t12")
        self.assertEqual(tr.format_turn_id(ep_local, 454), "hc:local:t12:48291:455")

        ep_remote_prefixed = tr.parse_legacy_endpoint("hc:gpu-box/t7", agent_kind="claude", fg_pid=19022)
        assert ep_remote_prefixed is not None
        self.assertEqual(ep_remote_prefixed.runtime, "hc")
        self.assertEqual(ep_remote_prefixed.machine, "gpu-box")
        self.assertEqual(ep_remote_prefixed.terminal, "t7")
        self.assertEqual(ep_remote_prefixed.uid, "hc:gpu-box:t7")
        self.assertEqual(ep_remote_prefixed.hc_target, "gpu-box/t7")
        self.assertEqual(tr.format_turn_id(ep_remote_prefixed, 11), "hc:gpu-box:t7:19022:12")

        ep_remote_bare = tr.parse_legacy_endpoint("gpu-box/t7")
        assert ep_remote_bare is not None
        self.assertEqual(ep_remote_bare.runtime, "hc")
        self.assertEqual(ep_remote_bare.machine, "gpu-box")
        self.assertEqual(ep_remote_bare.terminal, "t7")

        # TUI pane with slash ("sess/w1:p1") must NOT be misparsed as a remote machine!
        ep_tui = tr.parse_legacy_endpoint("main/w1:p2")
        assert ep_tui is not None
        self.assertEqual(ep_tui.runtime, "tui")
        self.assertIsNone(ep_tui.machine)
        self.assertEqual(ep_tui.workspace, "main")
        self.assertEqual(ep_tui.terminal, "w1:p2")
        self.assertEqual(ep_tui.hc_target, "")

        ep_sh = tr.parse_legacy_endpoint("sh:node-1/slot-0")
        assert ep_sh is not None
        self.assertEqual(ep_sh.runtime, "self_hosted")
        self.assertEqual(ep_sh.uid, "sh:node-1:slot-0")

    def test_record_endpoint_prefers_structured_endpoint_and_enriches_metadata(self) -> None:
        rec = {
            "pane": "hc:legacy",
            "runtime": "hc",
            "agent": "codex",
            "epoch": 2,
            "endpoint": {
                "runtime": "hc",
                "machine": "remote-a",
                "terminal": "t9",
                "workspace": "ws_1",
                "fg_pid": 7711,
                "epoch": 2,
            },
        }
        ep = tr.record_endpoint(rec)
        assert ep is not None
        self.assertEqual(ep.uid, "hc:remote-a:t9")
        self.assertEqual(ep.agent_kind, "codex")
        self.assertEqual(ep.fg_pid, 7711)
        self.assertEqual(ep.epoch, 2)


class ReducerTableTests(unittest.TestCase):
    def _state(self, *, terminal: str = "t12", agent_kind: str = "agy", fg_pid: int = 4200) -> dict:
        s = tr.default_state_v2()
        s["session"] = tr.Endpoint(
            runtime="hc", terminal=terminal, agent_kind=agent_kind, fg_pid=fg_pid, epoch=1,
        ).to_dict()
        return tr.sync_compat_fields(s)

    def test_t1_t2_t3_t4_anchor_rules(self) -> None:
        cfg = tr.TurnConfig()
        s = self._state()

        # T2: send_submitted opens `submitted`, then hc_state(working) + hook_prompt merge without double-counting seq.
        s = tr.reduce(s, {"seq": 1, "t": T0, "kind": "send_submitted", "cause": "user", "msg_ids": ["u-1"], "started": False}, cfg)
        self.assertEqual(s["turn"]["phase"], "submitted")
        self.assertEqual(s["turn"]["seq"], 1)

        s = tr.reduce(s, {"seq": 2, "t": T0 + 500, "kind": "hc_state", "state": "live", "status": "working", "status_ms": T0 + 500, "turn": 5, "reported": True}, cfg)
        self.assertEqual(s["turn"]["phase"], "generating")
        self.assertEqual(s["turn"]["seq"], 1)
        self.assertEqual(s["turn"]["id"], "hc:local:t12:4200:6")

        s = tr.reduce(s, {"seq": 3, "t": T0 + 2000, "kind": "hook_prompt", "cause": "user", "msg_ids": ["u-1"], "hc_turn": 5}, cfg)
        self.assertEqual(s["turn"]["seq"], 1)
        self.assertTrue(s["turn"]["hook_confirmed"])

        # T3 + FS-9: Turn 2 opens before Turn 1's late Stop -> late Stop(expected_seq=1) is dropped!
        s = tr.reduce(s, {"seq": 4, "t": T0 + 10_000, "kind": "hook_prompt", "cause": "deliver", "batch": [0, 50], "hc_turn": 6}, cfg)
        self.assertEqual(s["turn"]["seq"], 2)
        s = tr.reduce(s, {"seq": 5, "t": T0 + 10_500, "kind": "hook_stop", "expected_seq": 1, "has_reply": True}, cfg)
        self.assertEqual(s["turn"]["seq"], 2)
        self.assertEqual(s["turn"]["phase"], "generating")

        # T3: Turn 2 closes cleanly with reply.
        s = tr.reduce(s, {"seq": 6, "t": T0 + 15_000, "kind": "hook_stop", "expected_seq": 2, "has_reply": True}, cfg)
        self.assertEqual(s["turn"]["phase"], "idle")
        self.assertEqual(s["last_turn"]["outcome"], "replied")

        # T1: Direct terminal working after 600s idle re-anchors started_ms to status_ms (never uses old turn!).
        s = tr.reduce(s, {"seq": 7, "t": T0 + 615_000, "kind": "hc_state", "state": "live", "status": "working", "status_ms": T0 + 615_000, "turn": 7, "reported": True}, cfg)
        self.assertEqual(s["turn"]["phase"], "generating")
        self.assertEqual(s["turn"]["seq"], 3)
        self.assertEqual(s["turn"]["started_ms"], T0 + 615_000)
        s, _ = tr.tick(s, T0 + 618_000, cfg)
        self.assertEqual(s["turn"]["health"], "ok")

        # T4: step_reply + bg_only working -> phase returns to `idle` with `bg_shells.count == 1`.
        s = tr.reduce(s, {"seq": 8, "t": T0 + 620_000, "kind": "step_reply"}, cfg)
        s = tr.reduce(s, {"seq": 9, "t": T0 + 621_000, "kind": "hc_state", "state": "live", "status": "working", "status_msg": "1 shell still running", "reported": True}, cfg)
        self.assertEqual(s["turn"]["phase"], "idle")
        self.assertEqual(s["bg_shells"]["count"], 1)

    def test_phase_contract_table_thresholds(self) -> None:
        cfg = tr.TurnConfig()

        # 1. `submitted`: 8s suspect, 20s W6 stalled.
        s = tr.reduce(self._state(), {"seq": 1, "t": T0, "kind": "send_submitted", "started": False}, cfg)
        s, acts = tr.tick(s, T0 + 8_000, cfg)
        self.assertEqual((s["turn"]["phase"], s["turn"]["health"]), ("submitted", "suspect"))
        self.assertTrue(any(a["kind"] == "probe_screen" for a in acts))
        s, acts = tr.tick(s, T0 + 20_000, cfg)
        self.assertEqual(s["turn"]["health"], "stalled")
        self.assertEqual(acts[0]["class"], "W6")

        # 2. `generating`: 75s slow (no stall), pty frozen 20s suspect / 45s W5 stalled,
        #    and `pty_probe(changed=True)` clears freeze non-stickily (I2).
        s = tr.reduce(self._state(), {"seq": 1, "t": T0, "kind": "hc_state", "state": "live", "status": "working", "status_ms": T0, "turn": 1, "reported": True}, cfg)
        s, _ = tr.tick(s, T0 + 75_000, cfg)
        self.assertEqual((s["turn"]["phase"], s["turn"]["health"]), ("generating", "slow"))
        s = tr.reduce(s, {"seq": 2, "t": T0 + 76_000, "kind": "pty_probe", "changed": False, "digest": "aaa"}, cfg)
        s, _ = tr.tick(s, T0 + 96_000, cfg)
        self.assertEqual(s["turn"]["health"], "suspect")
        # Screen changes -> clears suspect/frozen non-stickily!
        s = tr.reduce(s, {"seq": 3, "t": T0 + 97_000, "kind": "pty_probe", "changed": True, "digest": "bbb", "hint": "tokens:5000"}, cfg)
        s, _ = tr.tick(s, T0 + 98_000, cfg)
        self.assertEqual(s["turn"]["health"], "slow")  # >75s without step, NOT suspect/stalled
        # With `tokens:` bonus, even 240s without step does NOT trigger W1!
        s, _ = tr.tick(s, T0 + 250_000, cfg)
        self.assertNotEqual(s["turn"]["health"], "stalled")

        # Without token bonus: pty frozen 45s -> W5 stalled.
        s2 = tr.reduce(self._state(), {"seq": 1, "t": T0, "kind": "hc_state", "state": "live", "status": "working", "status_ms": T0, "turn": 1, "reported": True}, cfg)
        s2 = tr.reduce(s2, {"seq": 2, "t": T0 + 10_000, "kind": "pty_probe", "changed": False, "digest": "same"}, cfg)
        s2, acts2 = tr.tick(s2, T0 + 55_000, cfg)
        self.assertEqual((s2["turn"]["health"], acts2[0]["class"]), ("stalled", "W5"))

        # Without pty freeze, missing step >= 240s -> W1 stalled.
        s3 = tr.reduce(self._state(), {"seq": 1, "t": T0, "kind": "hc_state", "state": "live", "status": "working", "status_ms": T0, "turn": 1, "reported": True}, cfg)
        s3 = tr.reduce(s3, {"seq": 2, "t": T0 + 230_000, "kind": "pty_probe", "changed": True, "digest": "spin"}, cfg)
        s3, acts3 = tr.tick(s3, T0 + 240_000, cfg)
        self.assertEqual((s3["turn"]["health"], acts3[0]["class"]), ("stalled", "W1"))

        # 3. `tool`: 30s slow, 60s CPU-flat + pty-frozen suspect, 120s suspect -> W4, 180s hard -> W4.
        st = tr.reduce(self._state(), {"seq": 1, "t": T0, "kind": "hc_state", "state": "live", "status": "working", "status_ms": T0, "turn": 1, "reported": True}, cfg)
        st = tr.reduce(st, {"seq": 2, "t": T0 + 1_000, "kind": "step_tool_start", "tool": "Bash", "summary": "ssh prod"}, cfg)
        st = tr.reduce(st, {"seq": 3, "t": T0 + 1_000, "kind": "proc_probe", "tool_pid": 999, "cmd": "ssh prod", "cpu_ms": 10}, cfg)
        st, _ = tr.tick(st, T0 + 31_000, cfg)
        self.assertEqual((st["turn"]["phase"], st["turn"]["health"]), ("tool", "slow"))
        st = tr.reduce(st, {"seq": 4, "t": T0 + 1_000, "kind": "pty_probe", "changed": False, "digest": "prompt"}, cfg)
        st, _ = tr.tick(st, T0 + 62_000, cfg)
        self.assertEqual(st["turn"]["health"], "suspect")
        st, acts_t = tr.tick(st, T0 + 182_000, cfg)
        self.assertEqual((st["turn"]["health"], acts_t[0]["class"]), ("stalled", "W4"))
        # `step_tool_end` clears tool name immediately (FS-6).
        st = tr.reduce(st, {"seq": 5, "t": T0 + 183_000, "kind": "step_tool_end"}, cfg)
        self.assertEqual((st["turn"]["phase"], st["turn"]["activity"]["tool"]), ("generating", ""))

        # 4. `waiting_upstream`: `step_error` never closes turn; 300s -> W1.
        su = tr.reduce(self._state(), {"seq": 1, "t": T0, "kind": "hc_state", "state": "live", "status": "working", "status_ms": T0, "turn": 1, "reported": True}, cfg)
        su = tr.reduce(su, {"seq": 2, "t": T0 + 5_000, "kind": "step_error", "message": "503 overloaded, retrying attempt 1"}, cfg)
        self.assertEqual((su["turn"]["phase"], su["turn"]["health"]), ("waiting_upstream", "slow"))
        su, acts_u = tr.tick(su, T0 + 305_000, cfg)
        self.assertEqual((su["turn"]["health"], acts_u[0]["class"]), ("stalled", "W1"))

    def test_no_status_terminal_and_session_reset_and_v1_upgrade(self) -> None:
        cfg = tr.TurnConfig()
        # No-status terminal never hits W1 from missing status, and auto-closes only after 30s positive pty freeze.
        s = self._state()
        s = tr.reduce(s, {"seq": 1, "t": T0, "kind": "hc_state", "state": "live", "status": "", "reported": False}, cfg)
        s = tr.reduce(s, {"seq": 2, "t": T0, "kind": "hook_prompt", "cause": "user"}, cfg)
        s, _ = tr.tick(s, T0 + 40_000, cfg)
        self.assertEqual(s["turn"]["phase"], "generating")  # No positive freeze probe yet -> stays generating
        s = tr.reduce(s, {"seq": 3, "t": T0 + 41_000, "kind": "pty_probe", "changed": False, "digest": "x"}, cfg)
        s, _ = tr.tick(s, T0 + 71_000, cfg)
        self.assertEqual(s["turn"]["phase"], "idle")
        self.assertEqual(s["last_turn"]["outcome"], "silent")

        # Session identity reset when fg_pid changes (FS-10).
        s_pid = tr.reduce(self._state(fg_pid=100), {"seq": 1, "t": T0, "kind": "hc_state", "state": "live", "status": "working", "status_ms": T0, "turn": 1, "reported": True}, cfg)
        self.assertEqual(s_pid["turn"]["phase"], "generating")
        s_pid = tr.reduce(s_pid, {"seq": 2, "t": T0 + 5_000, "kind": "hc_state", "state": "live", "status": "idle", "fg_pid": 200, "reported": True}, cfg)
        self.assertEqual(s_pid["session"]["fg_pid"], 200)
        self.assertEqual(s_pid["turn"]["phase"], "idle")

        # v1 -> v2 upgrade: clears sticky stalled and moves outbox into inbox.
        v1 = {
            "version": 1,
            "terminal": "t12",
            "agent_kind": "claude",
            "phase": "stalled",
            "turn_seq": 4,
            "terminal_turn": 9,
            "started_ms": T0,
            "last_activity_ms": T0 + 1000,
            "outbox": [{"msg_id": "m-1", "text": "hello", "queued_ms": T0, "reason": "blocked"}],
        }
        v2 = tr.upgrade_state_v1_to_v2(v1)
        self.assertEqual(v2["version"], 2)
        self.assertEqual(v2["turn"]["phase"], "generating")
        self.assertEqual(v2["turn"]["health"], "ok")
        self.assertEqual(v2["turn"]["id"], "hc:local:t12:0:10")
        self.assertEqual(len(v2["inbox"]), 1)
        self.assertEqual(v2["inbox"][0]["id"], "m-1")
        # Idempotent upgrade:
        self.assertEqual(tr.upgrade_state_v1_to_v2(v2), v2)
        # Unsupervised v1 projection NEVER reports stalled or slow:
        v1_unsup = tr.project_v1_turn(v2, T0 + 500_000, supervised=False)
        self.assertEqual(v1_unsup["health"], "unknown")
        self.assertFalse(v1_unsup["stalled"])
        self.assertFalse(v1_unsup["slow"])


class ReducerPropertyTests(unittest.TestCase):
    def test_healthy_interleaved_out_of_order_sequences_never_suspect_or_stalled(self) -> None:
        cfg = tr.TurnConfig()
        rng = random.Random(20261125)
        for trial in range(40):
            s = tr.default_state_v2(cfg)
            s["session"] = tr.Endpoint(runtime="hc", terminal="t12", agent_kind="claude", fg_pid=5000 + trial).to_dict()
            now = T0 + trial * 1_000_000
            seq = 1
            s = tr.reduce(s, {"seq": seq, "t": now, "kind": "hc_state", "state": "live", "status": "working", "status_ms": now, "turn": 1, "reported": True}, cfg)
            seq += 1
            for _step in range(15):
                dt = rng.randint(1_000, 12_000)
                now += dt
                # Interleave tool start, pty progress, tool end, and slightly stale/out-of-order timestamps.
                events = [
                    {"t": now, "kind": "step_tool_start", "tool": "Bash", "summary": "pytest"},
                    {"t": now - rng.randint(0, 500), "kind": "pty_probe", "changed": True, "digest": f"d{seq}"},
                    {"t": now + 1000, "kind": "step_tool_end"},
                ]
                rng.shuffle(events)
                for ev in events:
                    ev["seq"] = seq
                    seq += 1
                    s_before = tr.reduce(s, ev, cfg)
                    # Determinism & seq idempotency:
                    self.assertEqual(tr.reduce(s_before, ev, cfg), s_before)
                    s = s_before
                    s, _ = tr.tick(s, max(now + 1000, s["updated_ms"]), cfg)
                    self.assertNotIn(s["turn"]["health"], ("suspect", "stalled"), f"trial={trial}")

    def test_missing_evidence_only_never_stalls_before_threshold(self) -> None:
        cfg = tr.TurnConfig()
        rng = random.Random(9911)
        for trial in range(25):
            now = T0
            s = tr.default_state_v2(cfg)
            s["session"] = tr.Endpoint(runtime="hc", terminal="t7", agent_kind="agy", fg_pid=900 + trial).to_dict()
            s = tr.reduce(s, {"seq": 1, "t": now, "kind": "hc_state", "state": "live", "status": "working", "status_ms": now, "turn": 1, "reported": True}, cfg)
            # Advance up to 239s with no pty_probe freeze -> must never report `stalled`.
            cur_t = now
            while cur_t < now + cfg.generating_no_step_stall_ms - 1_000:
                cur_t = min(now + cfg.generating_no_step_stall_ms - 1_000, cur_t + rng.randint(2_000, 30_000))
                s, _ = tr.tick(s, cur_t, cfg)
                self.assertNotEqual(s["turn"]["health"], "stalled")
                v1 = tr.project_v1_turn(s, cur_t, supervised=True)
                self.assertIn(v1["phase"], tr.V1_PHASES)


class TurnDurationMetricsAndBudgetTests(unittest.TestCase):
    """Phase 2 (`O-a`, `O-c`, D7): turn duration breakdown in `last_turn`, budget flags, and `summarize_turns`."""

    def _state(self) -> dict:
        s = tr.default_state_v2()
        s["session"] = tr.Endpoint(runtime="hc", terminal="t12", agent_kind="claude", fg_pid=4200, epoch=1).to_dict()
        return tr.sync_compat_fields(s)

    def test_close_turn_records_generation_vs_tool_split_longest_step_and_budget_hint(self) -> None:
        cfg = tr.TurnConfig()  # soft=45s, hard=120s
        s = self._state()
        # User turn: 0..20s generating, 20..56s Write (36s), 56..66s generating (10s), 66..81s Read (15s), 81..91s generating (10s) => total 91s.
        s = tr.reduce(s, {"seq": 1, "t": T0, "kind": "hook_prompt", "cause": "user", "msg_ids": ["u-1"], "hc_turn": 1}, cfg)
        s = tr.reduce(s, {"seq": 2, "t": T0 + 20_000, "kind": "step_tool_start", "tool": "Write", "summary": "briefs/big.md"}, cfg)
        s = tr.reduce(s, {"seq": 3, "t": T0 + 56_000, "kind": "step_tool_end"}, cfg)
        s = tr.reduce(s, {"seq": 4, "t": T0 + 66_000, "kind": "step_tool_start", "tool": "Read", "summary": "model.js"}, cfg)
        s = tr.reduce(s, {"seq": 5, "t": T0 + 81_000, "kind": "step_tool_end"}, cfg)
        s = tr.reduce(s, {"seq": 6, "t": T0 + 91_000, "kind": "hook_stop", "expected_seq": 1, "has_reply": True}, cfg)

        lt = s["last_turn"]
        self.assertEqual(lt["cause"], "user")
        self.assertEqual(lt["total_ms"], 91_000)
        self.assertEqual(lt["split"], {"generate_ms": 40_000, "tool_ms": 51_000, "steps": 2})
        self.assertEqual(lt["longest_step"], {"ms": 36_000, "kind": "Write", "summary": "briefs/big.md"})
        self.assertEqual(lt["action_ms"], {"generate": 40_000, "Write": 36_000, "Read": 15_000})
        self.assertTrue(lt["budget"]["over_soft"])
        self.assertFalse(lt["budget"]["over_hard"])
        self.assertIsNotNone(s["pending_occupation_hint"])
        self.assertEqual(s["pending_occupation_hint"]["total_ms"], 91_000)

    def test_deliver_turn_or_under_budget_user_turn_does_not_queue_occupation_hint(self) -> None:
        cfg = tr.TurnConfig()
        # Deliver turn >45s -> no occupation hint (O-c applies to user-initiated turns).
        s = self._state()
        s = tr.reduce(s, {"seq": 1, "t": T0, "kind": "hook_prompt", "cause": "deliver", "batch": [0, 20], "hc_turn": 1}, cfg)
        s = tr.reduce(s, {"seq": 2, "t": T0 + 60_000, "kind": "hook_stop", "expected_seq": 1, "has_reply": True}, cfg)
        self.assertIsNone(s["pending_occupation_hint"])

        # User turn <=45s -> no occupation hint.
        s = tr.reduce(s, {"seq": 3, "t": T0 + 70_000, "kind": "hook_prompt", "cause": "user", "hc_turn": 2}, cfg)
        s = tr.reduce(s, {"seq": 4, "t": T0 + 100_000, "kind": "hook_stop", "expected_seq": 2, "has_reply": True}, cfg)
        self.assertFalse(s["last_turn"]["budget"]["over_soft"])
        self.assertIsNone(s["pending_occupation_hint"])

    def test_summarize_turns_computes_percentiles_over_budget_and_top_actions(self) -> None:
        entries = [
            {"seq": 1, "t": T0 + 10_000, "kind": "turn_summary", "turn_id": "t:1", "cause": "user", "total_ms": 10_000, "action_ms": {"generate": 10_000}, "over_soft": False, "over_hard": False},
            {"seq": 2, "t": T0 + 80_000, "kind": "turn_summary", "turn_id": "t:2", "cause": "user", "total_ms": 60_000, "action_ms": {"generate": 20_000, "Write": 40_000}, "over_soft": True, "over_hard": False},
            {"seq": 3, "t": T0 + 220_000, "kind": "turn_summary", "turn_id": "t:3", "cause": "user", "total_ms": 135_000, "action_ms": {"generate": 55_000, "Write": 50_000, "Read": 30_000}, "over_soft": True, "over_hard": True},
            {"seq": 4, "t": T0 + 250_000, "kind": "turn_summary", "turn_id": "t:4", "cause": "deliver", "total_ms": 18_000, "action_ms": {"generate": 18_000}, "over_soft": False, "over_hard": False},
        ]
        rep = tr.summarize_turns(entries)
        self.assertEqual(rep["total_turns"], 4)
        self.assertEqual(rep["user"]["count"], 3)
        self.assertEqual(rep["user"]["p50_ms"], 60_000)
        self.assertEqual(rep["user"]["max_ms"], 135_000)
        self.assertEqual(rep["user"]["over_soft"], 2)
        self.assertEqual(rep["user"]["over_hard"], 1)
        self.assertEqual(rep["top_actions"][0]["category"], "generate")
        self.assertEqual(rep["top_actions"][1]["category"], "Write")
        self.assertEqual(rep["top_actions"][1]["total_ms"], 90_000)

    def test_w6_retype_submitted_releases_incident_holds_batch_and_replays_real_journal_1591_1604(self) -> None:
        from pmlib.messaging.router import EndpointSnapshot, evaluate_batch_readiness

        cfg = tr.TurnConfig()
        ep_dict = {
            "runtime": "hc", "machine": None, "terminal": "t1k6", "workspace": "",
            "session_id": "", "agent_kind": "agy", "fg_pid": 88489, "epoch": 2,
        }
        s = tr.default_state_v2()
        # Real 2026-11-28 01:22:23–01:22:54 journal excerpt (seq 1591–1601)
        real_obs = [
            {"seq": 1591, "t": 1795846943128, "src": "supervisor", "kind": "hc_state", "state": "live", "status": "idle", "status_msg": "", "status_ms": 1795846942479, "turn": 189, "reported": True, "seat_starting": False, "endpoint": ep_dict},
            {"seq": 1592, "t": 1795846948179, "src": "supervisor", "kind": "send_submitted", "terminal": "t1k6", "agent_kind": "agy", "cause": "deliver", "msg_ids": [], "hc_turn": 189, "started": False, "endpoint": ep_dict, "batch": [3334330, 3335281]},
            {"seq": 1594, "t": 1795846956996, "src": "probe:pty", "kind": "pty_probe", "changed": True, "digest": "0d221b7bd325b355", "hint": "tokens:229", "dialog_kind": ""},
            {"seq": 1595, "t": 1795846957999, "src": "probe:pty", "kind": "pty_probe", "changed": False, "digest": "0d221b7bd325b355", "hint": "tokens:229", "dialog_kind": ""},
        ]
        for obs in real_obs:
            s = tr.reduce(s, obs, cfg)
        self.assertEqual(s["turn"]["phase"], "submitted")
        self.assertEqual(s["turn"]["cause"]["kind"], "deliver")
        self.assertEqual(s["turn"]["cause"]["batch"], [3334330, 3335281])

        # +20s -> W6 opens at seq 1596
        s, acts = tr.tick(s, 1795846968350, cfg)
        self.assertEqual(s["incident"]["class"], "W6")
        self.assertTrue(tr.incident_holds_batch(s))
        inc_id = s["incident"]["id"]
        self.assertEqual(acts[-1]["action"], "classify_screen")

        # Stage 0 classify_screen -> no_dialog, Stage 1 nudge_enter -> sent (batch still held)
        for obs in (
            {"seq": 1596, "t": 1795846968350, "src": "supervisor", "kind": "recovery_started", "incident_id": inc_id, "class": "W6", "stage": 0, "action": "classify_screen"},
            {"seq": 1597, "t": 1795846968350, "src": "supervisor", "kind": "recovery_result", "incident_id": inc_id, "class": "W6", "stage": 0, "action": "classify_screen", "outcome": "no_dialog", "detail": "> "},
            {"seq": 1598, "t": 1795846969350, "src": "supervisor", "kind": "recovery_started", "incident_id": inc_id, "class": "W6", "stage": 1, "action": "nudge_enter"},
            {"seq": 1599, "t": 1795846969350, "src": "supervisor", "kind": "recovery_result", "incident_id": inc_id, "class": "W6", "stage": 1, "action": "nudge_enter", "outcome": "sent", "detail": "enter"},
        ):
            s = tr.reduce(s, obs, cfg)
        self.assertTrue(tr.incident_holds_batch(s), "batch must remain held while awaiting nudge_enter")

        # +5s -> Stage 2 retype_submitted -> requeued (retry_unstarted)
        s, acts = tr.tick(s, 1795846974783, cfg)
        self.assertEqual(acts[-1]["action"], "retype_submitted")
        for obs in (
            {"seq": 1600, "t": 1795846974783, "src": "supervisor", "kind": "recovery_started", "incident_id": inc_id, "class": "W6", "stage": 2, "action": "retype_submitted"},
            {"seq": 1601, "t": 1795846974783, "src": "supervisor", "kind": "recovery_result", "incident_id": inc_id, "class": "W6", "stage": 2, "action": "retype_submitted", "outcome": "requeued", "detail": "retry_unstarted"},
        ):
            s = tr.reduce(s, obs, cfg)
        self.assertEqual(s["incident"]["awaiting_verify"], "retype_submitted")
        self.assertFalse(tr.incident_holds_batch(s), "retype_submitted for deliver must release incident_holds_batch")

        # Both Tier-1 (status-reporting idle) and Tier-2/3 (no-status recovering) must be ready to deliver the retry!
        ready_t1, _, reason_t1 = evaluate_batch_readiness(EndpointSnapshot(
            live_state="live", agent_state="idle", can_report_status=True,
            turn_phase="recovering", last_turn_stopped=False, recovery_hold=tr.incident_holds_batch(s),
        ))
        self.assertTrue(ready_t1, reason_t1)
        ready_t2, _, reason_t2 = evaluate_batch_readiness(EndpointSnapshot(
            live_state="live", agent_state="", can_report_status=False,
            turn_phase="recovering", last_turn_stopped=False, recovery_hold=tr.incident_holds_batch(s),
        ))
        self.assertTrue(ready_t2, reason_t2)

        # Once the retried send starts the turn, W6 resolves cleanly.
        s = tr.reduce(s, {
            "seq": 1602, "t": 1795846975500, "src": "supervisor", "kind": "send_submitted",
            "terminal": "t1k6", "agent_kind": "agy", "cause": "deliver", "msg_ids": [],
            "hc_turn": 190, "started": True, "endpoint": ep_dict, "batch": [3334330, 3335281],
        }, cfg)
        self.assertEqual(s["incident"]["status"], "resolved")
        self.assertEqual(s["incident"]["resolution"], "turn_started")
        self.assertEqual(s["turn"]["phase"], "generating")

        # User-caused W6 or notified incident must still hold unrelated event batches.
        s_user = tr.default_state_v2()
        s_user["incident"] = {"status": "recovering", "cause_kind": "user", "awaiting_verify": "retype_submitted"}
        self.assertTrue(tr.incident_holds_batch(s_user))
        s_notified = tr.default_state_v2()
        s_notified["incident"] = {"status": "notified", "cause_kind": "deliver", "awaiting_verify": ""}
        self.assertTrue(tr.incident_holds_batch(s_notified))

    def test_classify_screen_dialog_resolves_incident_and_self_reply_closes_notified(self) -> None:
        cfg = tr.TurnConfig()
        ep = {"runtime": "hc", "machine": None, "terminal": "t241", "workspace": "", "session_id": "", "agent_kind": "agy", "fg_pid": 52229, "epoch": 3}
        s = tr.default_state_v2(cfg)
        s = tr.reduce(s, {"seq": 1, "t": 100_000, "src": "supervisor", "kind": "send_submitted", "cause": "deliver", "batch": [10, 20], "started": False, "endpoint": ep}, cfg)
        s, acts = tr.tick(s, 121_000, cfg)
        self.assertEqual(acts[-1]["action"], "classify_screen")
        inc_id = s["incident"]["id"]
        inc_key = s["incident"]["key"]
        s = tr.reduce(s, {"seq": 2, "t": 121_000, "src": "supervisor", "kind": "recovery_started", "incident_id": inc_id, "class": "W6", "stage": 0, "action": "classify_screen"}, cfg)
        s = tr.reduce(s, {"seq": 3, "t": 121_000, "src": "supervisor", "kind": "recovery_result", "incident_id": inc_id, "class": "W6", "stage": 0, "action": "classify_screen", "outcome": "dialog", "dialog_kind": "auth", "detail": "Not logged in"}, cfg)
        self.assertEqual(s["turn"]["phase"], "blocked")
        self.assertIsInstance(s["incident"], dict)
        self.assertEqual(s["incident"]["key"], inc_key)
        self.assertEqual(s["incident"]["status"], "resolved")
        self.assertEqual(s["incident"]["resolution"], "dialog:auth")
        self.assertTrue(s["incident"]["folded"])
        self.assertFalse(tr.incident_holds_batch(s))

        # A previously `notified` incident also resolves cleanly once PM finishes a normal turn with a reply.
        s2 = tr.default_state_v2(cfg)
        tr._open_incident(s2, cls="W2", turn_id="t241:1", turn_seq=1, cause_kind="deliver", msg_ids=[], batch=[10, 20], reason="errored", now_ms=10_000, cfg=cfg)
        s2["incident"]["status"] = "notified"
        s2 = tr.reduce(s2, {"seq": 10, "t": 20_000, "src": "supervisor", "kind": "hc_state", "state": "live", "status": "working", "status_ms": 20_000, "turn": 2, "reported": True, "endpoint": ep}, cfg)
        s2 = tr.reduce(s2, {"seq": 11, "t": 25_000, "src": "watcher:agy", "kind": "step_reply", "close_turn": True}, cfg)
        self.assertEqual(s2["turn"]["phase"], "idle")
        self.assertEqual(s2["incident"]["status"], "resolved")
        self.assertEqual(s2["incident"]["resolution"], "replied")

    def _w5_recovering_turn(self, cfg: tr.TurnConfig, *, t0: int = 100_000) -> dict:
        """Build a W5 incident at stage=2 (`continue_turn`) with recovery turn active (`awaiting_verify=turn_outcome`)."""
        ep = {"runtime": "hc", "machine": None, "terminal": "t9", "workspace": "", "session_id": "s1", "agent_kind": "claude", "fg_pid": 4001, "epoch": 1}
        s = tr.default_state_v2(cfg)
        s = tr.reduce(s, {"seq": 1, "t": t0, "src": "hook", "kind": "hook_prompt", "cause": "user", "msg_ids": ["u-1"], "hc_turn": 1, "endpoint": ep}, cfg)
        s = tr.reduce(s, {"seq": 2, "t": t0 + 100, "src": "supervisor", "kind": "hc_state", "state": "live", "status": "working", "status_ms": t0 + 100, "turn": 1, "reported": True, "endpoint": ep}, cfg)
        tr._open_incident(s, cls="W5", turn_id=s["turn"]["id"], turn_seq=s["turn"]["seq"], cause_kind="user", msg_ids=["u-1"], batch=None, reason="pty_frozen", now_ms=t0 + 50_000, cfg=cfg)
        inc_id = s["incident"]["id"]
        # Stage 0 classify_screen -> no_dialog -> stage 1 interrupt_turn -> stopped -> stage 2 continue_turn -> queued
        s = tr.reduce(s, {"seq": 3, "t": t0 + 50_000, "src": "supervisor", "kind": "recovery_result", "incident_id": inc_id, "class": "W5", "stage": 0, "action": "classify_screen", "outcome": "no_dialog"}, cfg)
        s = tr.reduce(s, {"seq": 4, "t": t0 + 51_000, "src": "supervisor", "kind": "recovery_result", "incident_id": inc_id, "class": "W5", "stage": 1, "action": "interrupt_turn", "outcome": "stopped"}, cfg)
        s = tr.reduce(s, {"seq": 5, "t": t0 + 52_000, "src": "supervisor", "kind": "recovery_result", "incident_id": inc_id, "class": "W5", "stage": 2, "action": "continue_turn", "outcome": "queued"}, cfg)
        # Recovery turn starts -> awaiting_verify becomes "turn_outcome"
        s = tr.reduce(s, {"seq": 6, "t": t0 + 53_000, "src": "hook", "kind": "hook_prompt", "cause": "recovery", "msg_ids": ["u-1"], "hc_turn": 2, "endpoint": ep}, cfg)
        s = tr.reduce(s, {"seq": 7, "t": t0 + 53_200, "src": "supervisor", "kind": "hc_state", "state": "live", "status": "working", "status_ms": t0 + 53_200, "turn": 2, "reported": True, "endpoint": ep}, cfg)
        self.assertEqual(s["incident"]["stage"], 2)
        self.assertEqual(s["incident"]["step_name"], "continue_turn")
        self.assertEqual(s["incident"]["awaiting_verify"], "turn_outcome")
        return s

    def test_hc_state_done_before_hook_stop_holds_stage_and_resolves_on_late_reply(self) -> None:
        cfg = tr.TurnConfig()
        t_done = 200_000
        ep = {"runtime": "hc", "machine": None, "terminal": "t9", "workspace": "", "session_id": "s1", "agent_kind": "claude", "fg_pid": 4001, "epoch": 1}

        # Case A: `hc_state(done)` arrives 500ms before `hook_stop(has_reply=True)` -> never escalates to restart_seat.
        s = self._w5_recovering_turn(cfg)
        s = tr.reduce(s, {"seq": 10, "t": t_done, "src": "supervisor", "kind": "hc_state", "state": "live", "status": "done", "status_ms": t_done, "turn": 3, "reported": True, "endpoint": ep}, cfg)
        self.assertEqual(s["turn"]["phase"], "idle")
        self.assertEqual(s["last_turn"]["outcome"], "silent")
        self.assertEqual(s["incident"]["stage"], 2)
        self.assertEqual(s["incident"]["step_name"], "continue_turn")
        self.assertEqual(s["incident"]["status"], "recovering")
        self.assertEqual(s["incident"]["awaiting_verify"], "turn_outcome")
        self.assertEqual(s["incident"]["verify_deadline_ms"], t_done + cfg.verify_done_grace_ms)
        self.assertEqual(s["incident"]["next_due_ms"], t_done + cfg.verify_done_grace_ms)

        # Even across intermediate ticks (well past the old 2s window), no `restart_seat` is emitted.
        for dt in (500, 2_500, 5_000, cfg.verify_done_grace_ms - 1):
            s_probe, acts = tr.tick(s, t_done + dt, cfg)
            self.assertEqual([a for a in acts if a.get("kind") == "recovery_action"], [], f"unexpected action at +{dt}ms")
            self.assertEqual((s_probe["incident"]["stage"], s_probe["incident"]["step_name"]), (2, "continue_turn"))

        # Late `hook_stop(has_reply=True)` arrives at +500ms -> resolves cleanly at stage=2 (not stage=3 restart_seat).
        s = tr.reduce(s, {"seq": 11, "t": t_done + 500, "src": "hook", "kind": "hook_stop", "expected_seq": s["turn"]["seq"], "has_reply": True}, cfg)
        self.assertEqual(s["last_turn"]["outcome"], "replied")
        self.assertEqual(s["incident"]["status"], "resolved")
        self.assertEqual(s["incident"]["resolution"], "replied")
        self.assertEqual((s["incident"]["stage"], s["incident"]["step_name"]), (2, "continue_turn"))
        s_after, acts_after = tr.tick(s, t_done + cfg.verify_done_grace_ms + 5_000, cfg)
        self.assertEqual(acts_after, [])
        self.assertEqual(s_after["incident"]["status"], "resolved")

        # Case B: Late transcript `step_reply` arrives at +3s (no `hook_stop`) -> resolves cleanly at stage=2.
        sb = self._w5_recovering_turn(cfg)
        sb = tr.reduce(sb, {"seq": 10, "t": t_done, "src": "supervisor", "kind": "hc_state", "state": "live", "status": "done", "status_ms": t_done, "turn": 3, "reported": True, "endpoint": ep}, cfg)
        sb, acts_b1 = tr.tick(sb, t_done + 2_500, cfg)
        self.assertEqual(acts_b1, [])
        sb = tr.reduce(sb, {"seq": 11, "t": t_done - 100, "src": "transcript:claude", "kind": "step_reply"}, cfg)
        self.assertEqual(sb["last_turn"]["outcome"], "replied")
        self.assertEqual(sb["incident"]["status"], "resolved")
        self.assertEqual((sb["incident"]["stage"], sb["incident"]["step_name"]), (2, "continue_turn"))

        # Case C: Recovery turn had transient `step_error(retrying=True)` before direct reply, then `hc_state(done)`
        # arrives before `hook_stop(has_reply=True)` -> still holds stage=2 during grace and resolves cleanly.
        sc = self._w5_recovering_turn(cfg)
        sc = tr.reduce(sc, {"seq": 10, "t": t_done - 10_000, "src": "transcript:claude", "kind": "step_error", "retrying": True, "attempt": 3, "message": "upstream api-request retrying (attempt 3)"}, cfg)
        sc = tr.reduce(sc, {"seq": 11, "t": t_done, "src": "supervisor", "kind": "hc_state", "state": "live", "status": "done", "status_ms": t_done, "turn": 3, "reported": True, "endpoint": ep}, cfg)
        self.assertEqual((sc["incident"]["stage"], sc["incident"]["step_name"]), (2, "continue_turn"))
        sc, acts_c1 = tr.tick(sc, t_done + 1_000, cfg)
        self.assertEqual(acts_c1, [])
        sc = tr.reduce(sc, {"seq": 12, "t": t_done + 1_200, "src": "hook", "kind": "hook_stop", "expected_seq": sc["turn"]["seq"], "has_reply": True}, cfg)
        self.assertEqual(sc["last_turn"]["outcome"], "replied")
        self.assertEqual(sc["incident"]["status"], "resolved")
        self.assertEqual((sc["incident"]["stage"], sc["incident"]["step_name"]), (2, "continue_turn"))

    def test_hc_state_done_grace_expiry_escalation_and_guards(self) -> None:
        cfg = tr.TurnConfig()
        t_done = 200_000
        ep = {"runtime": "hc", "machine": None, "terminal": "t9", "workspace": "", "session_id": "s1", "agent_kind": "claude", "fg_pid": 4001, "epoch": 1}

        # Case A: Truly no reply -> after `verify_done_grace_ms` (8s), escalates to stage=3 `restart_seat`.
        s = self._w5_recovering_turn(cfg)
        s = tr.reduce(s, {"seq": 10, "t": t_done, "src": "supervisor", "kind": "hc_state", "state": "live", "status": "done", "status_ms": t_done, "turn": 3, "reported": True, "endpoint": ep}, cfg)
        # Follow-up `hc_state(idle)` while already idle must not disturb the grace deadline.
        s = tr.reduce(s, {"seq": 11, "t": t_done + 1_000, "src": "supervisor", "kind": "hc_state", "state": "live", "status": "idle", "status_ms": t_done + 1_000, "turn": 3, "reported": True, "endpoint": ep}, cfg)
        s, acts_before = tr.tick(s, t_done + cfg.verify_done_grace_ms - 1, cfg)
        self.assertEqual(acts_before, [])
        self.assertEqual((s["incident"]["stage"], s["incident"]["step_name"]), (2, "continue_turn"))
        s, acts_exp = tr.tick(s, t_done + cfg.verify_done_grace_ms, cfg)
        self.assertEqual((s["incident"]["stage"], s["incident"]["step_name"]), (3, "restart_seat"))
        rec = [a for a in acts_exp if a.get("kind") == "recovery_action"]
        self.assertEqual(len(rec), 1)
        self.assertEqual((rec[0]["class"], rec[0]["stage"], rec[0]["action"]), ("W5", 3, "restart_seat"))

        # Case B: `hc_state(idle)` (not `done`) still advances immediately with the short 2s floor.
        si = self._w5_recovering_turn(cfg)
        si = tr.reduce(si, {"seq": 10, "t": t_done, "src": "supervisor", "kind": "hc_state", "state": "live", "status": "idle", "status_ms": t_done, "turn": 3, "reported": True, "endpoint": ep}, cfg)
        self.assertEqual((si["incident"]["stage"], si["incident"]["step_name"]), (3, "restart_seat"))
        self.assertEqual(si["incident"]["next_due_ms"], t_done + 2_000)

        # Case C: Explicit `hook_stop(outcome="errored")` during grace window escalates immediately.
        se = self._w5_recovering_turn(cfg)
        se = tr.reduce(se, {"seq": 10, "t": t_done, "src": "supervisor", "kind": "hc_state", "state": "live", "status": "done", "status_ms": t_done, "turn": 3, "reported": True, "endpoint": ep}, cfg)
        se = tr.reduce(se, {"seq": 11, "t": t_done + 500, "src": "hook", "kind": "hook_stop", "expected_seq": se["turn"]["seq"], "outcome": "errored"}, cfg)
        self.assertEqual((se["incident"]["stage"], se["incident"]["step_name"]), (3, "restart_seat"))

        # Case D: New user turn starting during the grace window must NOT trigger `restart_seat` mid-turn.
        sn = self._w5_recovering_turn(cfg)
        sn = tr.reduce(sn, {"seq": 10, "t": t_done, "src": "supervisor", "kind": "hc_state", "state": "live", "status": "done", "status_ms": t_done, "turn": 3, "reported": True, "endpoint": ep}, cfg)
        sn = tr.reduce(sn, {"seq": 11, "t": t_done + 2_000, "src": "hook", "kind": "hook_prompt", "cause": "user", "msg_ids": ["u-2"], "hc_turn": 3, "endpoint": ep}, cfg)
        sn, acts_mid = tr.tick(sn, t_done + cfg.verify_done_grace_ms + 1_000, cfg)
        self.assertEqual([a for a in acts_mid if a.get("kind") == "recovery_action"], [])
        self.assertEqual(sn["incident"]["stage"], 2)
        sn = tr.reduce(sn, {"seq": 12, "t": t_done + 12_000, "src": "hook", "kind": "hook_stop", "expected_seq": sn["turn"]["seq"], "has_reply": True}, cfg)
        self.assertEqual(sn["incident"]["status"], "resolved")

    def test_repeated_step_error_retrying_preserves_waiting_upstream_phase_since_ms(self) -> None:
        cfg = tr.TurnConfig()
        su = tr.reduce(self._state(), {"seq": 1, "t": T0, "kind": "hc_state", "state": "live", "status": "working", "status_ms": T0, "turn": 1, "reported": True}, cfg)
        su = tr.reduce(su, {"seq": 2, "t": T0 + 5_000, "kind": "step_error", "retrying": True, "attempt": 3, "message": "upstream api-request retrying (attempt 3)"}, cfg)
        self.assertEqual(su["turn"]["phase"], "waiting_upstream")
        self.assertEqual(su["turn"]["phase_since_ms"], T0 + 5_000)
        self.assertEqual(su["turn"]["activity"]["summary"], "retry:3")
        su = tr.reduce(su, {"seq": 3, "t": T0 + 20_000, "kind": "step_error", "retrying": True, "attempt": 4, "message": "upstream api-request retrying (attempt 4)"}, cfg)
        self.assertEqual(su["turn"]["phase"], "waiting_upstream")
        self.assertEqual(su["turn"]["phase_since_ms"], T0 + 5_000)
        self.assertEqual(su["turn"]["activity"]["summary"], "retry:4")
        # Upstream timeout triggers 300s after entering `waiting_upstream`, not reset by attempt 4.
        su, acts = tr.tick(su, T0 + 5_000 + cfg.upstream_stall_ms, cfg)
        self.assertEqual((su["turn"]["health"], acts[0]["class"], acts[0]["reason"]), ("stalled", "W1", "upstream_timeout"))


if __name__ == "__main__":
    unittest.main()
