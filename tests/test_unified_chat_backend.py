"""Targeted unit tests for Unified Chat PR 3a (`pmlib` backend):
- Full-engine thinking parsing (Claude, Agy, Codex, Pi) and stable window-invariant `item_seq`
- Single-source-of-truth `extract_pending_question` (flat items, multiSelect, no `_tail_pending_question`)
- Unified Turns envelope (`server_now_ms`, `server_tz`, `pending_grace_ms`, `blocked_reason`)
- Fallback `{type: 'user', offset: None}` & `--after` session waterline + repeated short prompt matching
- Locked `QuickSessions.stop()` (`send.lock`, `_find_live_quick_terminal`, `InterruptOutcome` checks)
- Persistent delivery receipts for Quick (`_deliver-ready` & `_drain-endpoint`) and Worker sends
- Quick `scan_text` secret scanning and unified 25 MiB attachment cap
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent / "src"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from fakes import FakeClock, FakeHc, make_ctx  # noqa: E402
from pmlib import cli  # noqa: E402
from pmlib.agents.sessions import (  # noqa: E402
    PENDING_PROMPT_IDLE_GRACE_MS,
    claude_folder,
    extract_pending_question,
    sessions_reader,
)
from pmlib.agents.transcripts import AgySessions, ClaudeSessions  # noqa: E402
from pmlib.errors import Refused, SecretDetected  # noqa: E402
from pmlib.ledger.ledger import Ledger  # noqa: E402
from pmlib.messaging.typist import endpoint_mailbox  # noqa: E402
from pmlib.quick.service import QuickSessions  # noqa: E402
from pmlib.quick.store import (  # noqa: E402
    ATTACHMENT_MAX_BYTES,
    change_session,
    copy_attachments,
    read_prompts,
    read_session,
)
from pmlib.store import LockTimeoutError, file_lock  # noqa: E402
from pmlib.views import project as project_view  # noqa: E402
from pmlib.views import state as state_view  # noqa: E402
from pmlib.workers.send import send_when_ready_for, worker_endpoint  # noqa: E402
from pmlib.workers.service import Workers  # noqa: E402

SYNTHETIC_SECRET = "sk-ant-" + "test-fake-0123456789abcdef012345"


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def _utc_iso(epoch_sec: float) -> str:
    return datetime.datetime.fromtimestamp(epoch_sec, tz=datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


class UnifiedChatBackendTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.clk = FakeClock(datetime.datetime(2026, 12, 8, 9, 0, 0))
        self.hc = FakeHc(clock=self.clk, strict_ls=True, strict_unique_names=True)
        self.ctx = make_ctx(self.root, hc=self.hc, clock=self.clk, config={"lang": "en"})

    def _seed_agy_conversation(self, cid: str, workspaces: list[str], rows: list[dict], *, full: bool = True) -> Path:
        agy_db = self.ctx.agy_dir / "conversation_summaries.db"
        agy_db.parent.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(str(agy_db))
        con.execute(
            "CREATE TABLE IF NOT EXISTS conversation_summaries "
            "(conversation_id TEXT PRIMARY KEY, workspace_uris TEXT, parent_conversation_id TEXT)"
        )
        uris = [f"file://{w}" for w in workspaces]
        con.execute(
            "INSERT OR REPLACE INTO conversation_summaries VALUES (?, ?, ?)",
            (cid, json.dumps(uris), ""),
        )
        con.commit()
        con.close()
        fname = "transcript_full.jsonl" if full else "transcript.jsonl"
        tr = self.ctx.agy_dir / "brain" / cid / ".system_generated" / "logs" / fname
        _write_jsonl(tr, rows)
        return tr

    # --- 1. Full-engine thinking + stable item_seq ---

    def test_claude_and_agy_thinking_and_window_invariant_item_seq(self) -> None:
        # Claude: thinking + text + tool_use in a single JSONL row, plus orphan tool_result stability.
        cl_dir = self.ctx.agents.claude_projects / claude_folder(self.root / "proj")
        cl_path = cl_dir / "cl-think-1.jsonl"
        rows = [
            {
                "type": "user",
                "timestamp": "2026-12-08T09:00:00Z",
                "cwd": str(self.root / "proj"),
                "message": {"role": "user", "content": "Inspect config"},
            },
            {
                "type": "assistant",
                "timestamp": "2026-12-08T09:00:02Z",
                "message": {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "First check the config schema."},
                        {"type": "thinking", "thinking": "   "},
                        {"type": "text", "text": "Checking config now."},
                        {"type": "tool_use", "id": "tu-1", "name": "Read", "input": {"file_path": "/work/a.json"}},
                    ],
                },
            },
            {
                "type": "user",
                "timestamp": "2026-12-08T09:00:03Z",
                "message": {
                    "role": "user",
                    "content": [
                        {"type": "tool_result", "tool_use_id": "tu-1", "content": "ok"},
                        {"type": "text", "text": "Thanks, continue"},
                    ],
                },
            },
        ]
        _write_jsonl(cl_path, rows)
        cl = ClaudeSessions(projects_dir=self.ctx.agents.claude_projects, home=str(self.root))
        full = cl.turns({"kind": "claude", "id": "cl-think-1", "path": str(cl_path)}, limit=50)
        self.assertEqual([it["type"] for it in full.items], ["user", "thinking", "text", "tool", "user"])
        self.assertEqual(full.items[1]["text"], "First check the config schema.")
        # All 3 items from the same assistant line share `offset` but have unique deterministic `item_seq`.
        off_asst = full.items[1]["offset"]
        self.assertEqual(
            [full.items[1]["item_seq"], full.items[2]["item_seq"], full.items[3]["item_seq"]],
            [f"{off_asst}:0", f"{off_asst}:1", f"{off_asst}:2"],
        )
        user2_seq_full = full.items[4]["item_seq"]

        # Append a new turn and query with a smaller sliding window: older items keep IDENTICAL `item_seq`.
        rows.append({
            "type": "assistant",
            "timestamp": "2026-12-08T09:00:05Z",
            "message": {"role": "assistant", "content": [{"type": "text", "text": "All done."}]},
        })
        _write_jsonl(cl_path, rows)
        slid = cl.turns({"kind": "claude", "id": "cl-think-1", "path": str(cl_path)}, limit=4)
        by_text = {it.get("text"): it["item_seq"] for it in slid.items if it.get("text")}
        self.assertEqual(by_text["Checking config now."], f"{off_asst}:1")
        self.assertEqual(by_text["Thanks, continue"], user2_seq_full)

        # Incremental `--after` starting right before line 3 produces orphan result without shifting user item_seq.
        inc = cl.turns({"kind": "claude", "id": "cl-think-1", "path": str(cl_path)}, after=off_asst)
        self.assertEqual(inc.items[0]["type"], "result")
        self.assertTrue(inc.items[0]["item_seq"].endswith(":r0"))
        self.assertEqual(inc.items[1]["type"], "user")
        self.assertEqual(inc.items[1]["item_seq"], user2_seq_full)

        # Agy: PLANNER_RESPONSE with `thinking` (string) emits thinking before text and tool_calls.
        agy_cid = "33333333-4444-4555-8666-777777777777"
        agy_tr = self._seed_agy_conversation(
            agy_cid,
            [str(self.root / "agy-ws")],
            [
                {"type": "USER_INPUT", "created_at": "2026-12-08T09:01:00Z", "content": "Run tests"},
                {
                    "type": "PLANNER_RESPONSE",
                    "status": "DONE",
                    "step_index": 1,
                    "created_at": "2026-12-08T09:01:02Z",
                    "thinking": "Need to run unit tests first.",
                    "content": "Running test suite.",
                    "tool_calls": [{"id": "agy-tc-1", "name": "run_command", "args": {"CommandLine": "pytest"}}],
                },
                {
                    "type": "GENERIC",
                    "status": "DONE",
                    "step_index": 2,
                    "created_at": "2026-12-08T09:01:04Z",
                    "tool_call_id": "agy-tc-1",
                    "content": "5 passed",
                },
            ],
            full=True,
        )
        agy = AgySessions(agy_dir=self.ctx.agy_dir, home=str(self.root))
        agy_turns = agy.turns({"kind": "agy", "id": agy_cid, "path": str(agy_tr)}, limit=20)
        self.assertEqual([it["type"] for it in agy_turns.items], ["user", "thinking", "text", "tool"])
        self.assertEqual(agy_turns.items[1]["text"], "Need to run unit tests first.")
        agy_off = agy_turns.items[1]["offset"]
        self.assertEqual(
            [agy_turns.items[1]["item_seq"], agy_turns.items[2]["item_seq"], agy_turns.items[3]["item_seq"]],
            [f"{agy_off}:0", f"{agy_off}:1", f"{agy_off}:2"],
        )

    # --- 2. Single-source-of-truth pending_question + unified envelope + fallback + --after waterline ---

    def test_pending_question_ssot_and_removed_broken_tail_helper(self) -> None:
        self.assertFalse(hasattr(QuickSessions, "_tail_pending_question"))
        svc = QuickSessions(self.ctx)
        created = svc.create(text="Plan rollout", kind="claude")
        qid = created["id"]
        qf = self.ctx.home.quick_session(qid)
        cl_file = self.ctx.agents.claude_projects / claude_folder(qf.work) / "cl-q-ssot.jsonl"
        t0 = self.clk.time()
        rows = [
            {"type": "user", "timestamp": _utc_iso(t0), "cwd": str(qf.work), "message": {"role": "user", "content": "Plan rollout"}},
            {
                "type": "assistant",
                "timestamp": _utc_iso(t0 + 2),
                "message": {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "ask-1",
                            "name": "AskUserQuestion",
                            "input": {
                                "questions": [{
                                    "header": "Targets",
                                    "question": "Which environments?",
                                    "multiSelect": True,
                                    "options": [{"label": "staging", "description": "Safe"}, {"label": "prod"}],
                                }],
                            },
                        },
                        {"type": "thinking", "thinking": "Waiting for user choice."},
                    ],
                },
            },
        ]
        _write_jsonl(cl_file, rows)

        turns = svc.session_turns(qid)
        self.assertIsInstance(turns["server_now_ms"], int)
        self.assertTrue(turns["server_tz"])
        self.assertEqual(turns["pending_grace_ms"], PENDING_PROMPT_IDLE_GRACE_MS)
        pq = turns.get("pending_question")
        self.assertIsInstance(pq, dict)
        self.assertEqual(pq["tool"], "AskUserQuestion")
        self.assertEqual(pq["source"], "transcript")
        self.assertEqual(pq["id"], "ask-1")
        # Both top-level `questions` (Herdr mod) and `input.questions` (app) must be populated with multiSelect intact.
        self.assertTrue(pq["questions"][0]["multiSelect"])
        self.assertEqual(pq["input"]["questions"], pq["questions"])

        # Incremental `--after` with 0 new bytes keeps `pending_question` intact via session waterline!
        inc = svc.session_turns(qid, after=turns["offset"])
        self.assertEqual(inc["items"], [])
        self.assertEqual(inc["pending_question"]["id"], "ask-1")

        # Historical `--before` page never surfaces live `pending_question`.
        hist = svc.session_turns(qid, before=turns["offset"])
        self.assertNotIn("pending_question", hist)

        # Answering the tool clears `pending_question`.
        rows.append({
            "type": "user",
            "timestamp": _utc_iso(t0 + 5),
            "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "ask-1", "content": "staging"}]},
        })
        _write_jsonl(cl_file, rows)
        turns_answered = svc.session_turns(qid)
        self.assertNotIn("pending_question", turns_answered)
        self.assertIsNone(extract_pending_question(turns_answered["items"]))

    def test_quick_fallback_shape_after_waterline_and_repeat_short_prompts(self) -> None:
        svc = QuickSessions(self.ctx)
        created = svc.create(text="继续", kind="claude", msg_id="m-cont-1")
        qid = created["id"]
        qf = self.ctx.home.quick_session(qid)
        term = created["terminal"]

        # 1. Fallback before transcript exists: canonical `{type: 'user', offset: None, item_seq}` and top-level `offset: None`.
        fb = svc.session_turns(qid)
        self.assertIsNone(fb["offset"])
        self.assertEqual(fb["from"], 0)
        self.assertIsInstance(fb["server_now_ms"], int)
        self.assertTrue(fb["server_tz"])
        self.assertEqual(fb["pending_grace_ms"], PENDING_PROMPT_IDLE_GRACE_MS)
        self.assertEqual(len(fb["items"]), 1)
        self.assertEqual(fb["items"][0]["type"], "user")
        self.assertEqual(fb["items"][0]["text"], "继续")
        self.assertIsNone(fb["items"][0]["offset"])
        self.assertEqual(fb["items"][0]["item_seq"], "prompt:1")
        self.assertEqual(fb["items"][0]["msg_id"], "m-cont-1")

        # 2. Native transcript appears for turn 1; `--after EOF` must NOT revive already-ingested prompt #1.
        t0 = self.clk.time()
        cl_file = self.ctx.agents.claude_projects / claude_folder(qf.work) / "cl-waterline.jsonl"
        rows = [
            {"type": "user", "timestamp": _utc_iso(t0), "cwd": str(qf.work), "message": {"role": "user", "content": "继续"}},
            {"type": "assistant", "timestamp": _utc_iso(t0 + 2), "message": {"role": "assistant", "content": [{"type": "text", "text": "Step 1 done"}]}},
        ]
        _write_jsonl(cl_file, rows)
        t_full = svc.session_turns(qid)
        self.assertEqual(t_full["prompts_pending"], [])
        t_after_empty = svc.session_turns(qid, after=t_full["offset"])
        self.assertEqual(t_after_empty["items"], [])
        self.assertEqual(t_after_empty["prompts_pending"], [])

        # 3. Sending the EXACT same short message `"继续"` a second time MUST stay pending (both full and `--after`).
        self.clk.advance(10)
        svc.send(qid, "继续", msg_id="m-cont-2")
        self.hc.terminals[term]["status"] = {"state": "working"}
        self.clk.advance(2)
        t_repeat_full = svc.session_turns(qid)
        self.assertEqual([p["msg_id"] for p in t_repeat_full["prompts_pending"]], ["m-cont-2"])
        t_repeat_after = svc.session_turns(qid, after=t_full["offset"])
        self.assertEqual(t_repeat_after["items"], [])
        self.assertEqual([p["msg_id"] for p in t_repeat_after["prompts_pending"]], ["m-cont-2"])

        # 4. Once second `"继续"` lands in transcript, both full and `--after` clear `prompts_pending`.
        rows.append({"type": "user", "timestamp": _utc_iso(self.clk.time()), "cwd": str(qf.work), "message": {"role": "user", "content": "继续"}})
        _write_jsonl(cl_file, rows)
        t_repeat_landed = svc.session_turns(qid, after=t_full["offset"])
        self.assertEqual([it["text"] for it in t_repeat_landed["items"]], ["继续"])
        self.assertEqual(t_repeat_landed["prompts_pending"], [])

    # --- 3. Locked QuickSessions.stop() ---

    def test_quick_stop_recovers_live_terminal_uses_lock_and_validates_interrupt_outcome(self) -> None:
        svc = QuickSessions(self.ctx)
        created = svc.create(text="Long running task", kind="claude")
        qid = created["id"]
        term = created["terminal"]
        qf = self.ctx.home.quick_session(qid)
        self.hc.terminals[term]["status"] = {"state": "working"}

        # 1. Clear recorded terminal in session.json while terminal is still live -> stop() discovers & interrupts it.
        change_session(qf, lambda cur: {**(cur or {}), "terminal": "", "pane": "", "status": "working"})
        stp = svc.stop(qid, close=False)
        self.assertTrue(stp["interrupted"])
        self.assertEqual(stp["terminal"], term)
        self.assertEqual(stp["interrupt_status"], "stopped")
        self.assertTrue(self.hc.terminals[term].get("interrupted"))
        healed = read_session(qf)
        assert healed is not None
        self.assertEqual(healed["terminal"], term)
        self.assertEqual(healed["status"], "idle")

        # 2. If interrupt_endpoint returns `still_working`, stop() MUST refuse and NOT overwrite status to `idle`.
        change_session(qf, lambda cur: {**(cur or {}), "status": "working"})
        self.hc.terminals[term]["interrupt_outcome"] = "still_working"
        with self.assertRaises(Refused) as cm_still:
            svc.stop(qid, close=False)
        self.assertIn("still_working", str(cm_still.exception))
        self.assertEqual(read_session(qf)["status"], "working")

        # 3. `stop()` respects `send.lock` (raises LockTimeoutError if held past timeout).
        self.hc.terminals[term]["interrupt_outcome"] = "stopped"
        with file_lock(qf.root / "send.lock", timeout=1.0):
            with mock.patch("pmlib.quick.service._QUICK_SEND_LOCK_TIMEOUT", 0.05):
                with self.assertRaises(LockTimeoutError):
                    svc.stop(qid, close=False)

    # --- 4. Persistent delivery receipts (Quick _deliver-ready + _drain-endpoint & Worker send) ---

    def test_quick_async_deliver_ready_and_drain_persist_failure_receipts(self) -> None:
        svc = QuickSessions(self.ctx)
        # 1. Async send via `_deliver-ready` (agy freshly spawned) -> terminal exits before ready -> persisted failure!
        created = svc.create(text="Inspect logs", kind="agy", msg_id="m-async-1", async_send=True)
        qid = created["id"]
        qf = self.ctx.home.quick_session(qid)
        term = created["terminal"]
        ready_spawns = [s for s in self.ctx.procs.spawned if s["args"][:1] == ["_deliver-ready"]]
        self.assertEqual(len(ready_spawns), 1)
        self.assertIn("--quick-id", ready_spawns[0]["args"])
        self.assertIn(qid, ready_spawns[0]["args"])

        # Prompt is persisted immediately with delivery_status="queued".
        prompts_q = read_prompts(qf)
        self.assertEqual(len(prompts_q), 1)
        self.assertEqual(prompts_q[0]["delivery_status"], "queued")

        # Kill terminal before `_deliver-ready` executes -> failure persisted to `prompts.jsonl` and surfaced!
        self.hc.kill(term)
        cli.main(ready_spawns[0]["args"], ctx=self.ctx)
        prompts_fail = read_prompts(qf)
        self.assertEqual(prompts_fail[0]["delivery_status"], "failed")
        self.assertIn("exited", prompts_fail[0]["delivery_error"])
        self.assertEqual(prompts_fail[0]["error"], prompts_fail[0]["delivery_error"])

        # Fallback session_turns keeps the failed prompt visible (not silently dropped even though terminal is dead).
        fb = svc.session_turns(qid)
        self.assertEqual(fb["items"][0]["delivery_status"], "failed")
        self.assertEqual(len(fb["prompts_pending"]), 1)
        self.assertEqual(fb["prompts_pending"][0]["msg_id"], "m-async-1")

        # 2. Async follow-up on live terminal via `_drain-endpoint`: when terminal dies before drain, failure persists
        #    and stays in `prompts_pending` even after idle grace expires and terminal is gone!
        r2 = svc.create(text="Initial", kind="claude", msg_id="m-cl-1")
        q2 = r2["id"]
        qf2 = self.ctx.home.quick_session(q2)
        t2 = r2["terminal"]
        self.hc.terminals[t2]["status"] = {"state": "idle"}
        t0 = self.clk.time()
        cl_file = self.ctx.agents.claude_projects / claude_folder(qf2.work) / "cl-receipt.jsonl"
        rows = [
            {"type": "user", "timestamp": _utc_iso(t0), "cwd": str(qf2.work), "message": {"role": "user", "content": "Initial"}},
            {"type": "assistant", "timestamp": _utc_iso(t0 + 1), "message": {"role": "assistant", "content": [{"type": "text", "text": "Ready"}]}},
        ]
        _write_jsonl(cl_file, rows)

        self.clk.advance(5)
        self.ctx.procs.spawned.clear()
        svc.send(q2, "Follow up via drain", msg_id="m-drain-fail", async_send=True)
        drain_spawns = [s for s in self.ctx.procs.spawned if s["args"][:1] == ["_drain-endpoint"]]
        self.assertEqual(len(drain_spawns), 1)
        self.hc.kill(t2)
        cli.main(drain_spawns[0]["args"], ctx=self.ctx)

        p_drain = read_prompts(qf2)[-1]
        self.assertEqual(p_drain["msg_id"], "m-drain-fail")
        self.assertEqual(p_drain["delivery_status"], "failed")
        self.assertTrue(p_drain["delivery_error"])

        # Advance well past grace period: failed prompt MUST remain visible in `prompts_pending`!
        self.clk.advance(120)
        turns_failed = svc.session_turns(q2)
        self.assertEqual([p["msg_id"] for p in turns_failed["prompts_pending"]], ["m-drain-fail"])
        self.assertEqual(turns_failed["prompts_pending"][0]["delivery_status"], "failed")
        self.assertTrue(turns_failed["prompts_pending"][0]["error"])

        # Once a newer turn arrives in transcript, the old failed prompt is superseded and clears.
        rows.append({"type": "user", "timestamp": _utc_iso(self.clk.time()), "cwd": str(qf2.work), "message": {"role": "user", "content": "Retried ok"}})
        _write_jsonl(cl_file, rows)
        self.assertEqual(svc.session_turns(q2)["prompts_pending"], [])

    def test_quick_retry_with_same_msg_id_after_failed_receipt_succeeds(self) -> None:
        svc = QuickSessions(self.ctx)

        # Case A: Async `_drain-endpoint` fails on exited terminal -> retry with SAME `msg_id` delivers cleanly!
        r1 = svc.create(text="Initial turn", kind="claude", msg_id="m-init-retry")
        q1 = r1["id"]
        qf1 = self.ctx.home.quick_session(q1)
        t1 = r1["terminal"]
        self.hc.terminals[t1]["status"] = {"state": "idle"}

        t0 = self.clk.time()
        cl_file = self.ctx.agents.claude_projects / claude_folder(qf1.work) / "cl-retry-same-id.jsonl"
        rows = [
            {"type": "user", "timestamp": _utc_iso(t0), "cwd": str(qf1.work), "message": {"role": "user", "content": "Initial turn"}},
            {"type": "assistant", "timestamp": _utc_iso(t0 + 1), "message": {"role": "assistant", "content": [{"type": "text", "text": "Ack"}]}},
        ]
        _write_jsonl(cl_file, rows)
        svc.handle_turn_hook(q1, event="Stop", session_id="cl-retry-same-id")

        self.clk.advance(5)
        self.ctx.procs.spawned.clear()
        s_fail = svc.send(q1, "Retryable prompt", msg_id="m-same-1", async_send=True)
        self.assertFalse(s_fail["deduped"])
        drain1 = [s for s in self.ctx.procs.spawned if s["args"][:1] == ["_drain-endpoint"]]
        self.assertEqual(len(drain1), 1)
        # Terminal dies before drain -> failure receipt written to prompts.jsonl with msg_id="m-same-1".
        self.hc.kill(t1)
        cli.main(drain1[0]["args"], ctx=self.ctx)
        self.assertEqual(read_prompts(qf1)[-1]["delivery_status"], "failed")
        self.assertEqual(read_prompts(qf1)[-1]["msg_id"], "m-same-1")

        # Retry with the EXACT SAME `msg_id="m-same-1"` must NOT be swallowed as `deduped`!
        self.clk.advance(3)
        self.ctx.procs.spawned.clear()
        s_retry = svc.send(q1, "Retryable prompt", msg_id="m-same-1", async_send=False)
        self.assertFalse(s_retry["deduped"])
        self.assertEqual(s_retry["status"], "delivered")
        t1_new = s_retry["terminal"]
        self.assertNotEqual(t1_new, t1)
        self.assertTrue(any("Retryable prompt" in m for m in self.hc.terminals[t1_new]["received"]))

        # Old failed attempt must be superseded in prompts_pending (only the new delivered attempt remains pending until transcript flushes).
        pending_after = svc.session_turns(q1)["prompts_pending"]
        self.assertEqual(len(pending_after), 1)
        self.assertEqual(pending_after[0]["msg_id"], "m-same-1")
        self.assertEqual(pending_after[0]["delivery_status"], "delivered")

        # Once transcript flushes the retried prompt, prompts_pending clears completely (failed row did not steal the slot).
        rows.append({"type": "user", "timestamp": _utc_iso(self.clk.time()), "cwd": str(qf1.work), "message": {"role": "user", "content": "Retryable prompt"}})
        _write_jsonl(cl_file, rows)
        self.assertEqual(svc.session_turns(q1)["prompts_pending"], [])

        # Subsequent duplicate send with the SAME `msg_id="m-same-1"` after success IS deduped!
        s_dup = svc.send(q1, "Retryable prompt", msg_id="m-same-1", async_send=False)
        self.assertTrue(s_dup["deduped"])

        # Case B: Synchronous exception during `async_send=True` marks prompt `failed` -> retry with SAME `msg_id`
        # on the SAME live terminal succeeds (neither `find_prompt_by_msg_id` nor mailbox `idempotency_key` blocks it).
        self.hc.terminals[t1_new]["status"] = {"state": "idle"}
        self.clk.advance(5)
        with mock.patch("pmlib.quick.service.queue_send_for", side_effect=Refused("transient enqueue failure")):
            with self.assertRaises(Refused):
                svc.send(q1, "Recover after sync error", msg_id="m-same-sync-err", async_send=True)
        failed_sync_row = read_prompts(qf1)[-1]
        self.assertEqual(failed_sync_row["msg_id"], "m-same-sync-err")
        self.assertEqual(failed_sync_row["delivery_status"], "failed")

        self.ctx.procs.spawned.clear()
        s_sync_retry = svc.send(q1, "Recover after sync error", msg_id="m-same-sync-err", async_send=True)
        self.assertFalse(s_sync_retry["deduped"])
        self.assertEqual(s_sync_retry["status"], "queued")
        drain2 = [s for s in self.ctx.procs.spawned if s["args"][:1] == ["_drain-endpoint"]]
        self.assertEqual(len(drain2), 1)
        cli.main(drain2[0]["args"], ctx=self.ctx)
        self.assertEqual(read_prompts(qf1)[-1]["delivery_status"], "delivered")
        self.assertTrue(any("Recover after sync error" in m for m in self.hc.terminals[t1_new]["received"]))

        # Case C: Async `_deliver-ready` failure on fresh session -> retry with SAME `msg_id` supersedes fallback failed item.
        r_agy = svc.create(text="Agy boot prompt", kind="agy", msg_id="m-same-agy", async_send=True)
        q_agy = r_agy["id"]
        qf_agy = self.ctx.home.quick_session(q_agy)
        t_agy = r_agy["terminal"]
        ready_spawns = [s for s in self.ctx.procs.spawned if s["args"][:1] == ["_deliver-ready"]]
        self.hc.kill(t_agy)
        cli.main(ready_spawns[-1]["args"], ctx=self.ctx)
        self.assertEqual(read_prompts(qf_agy)[-1]["delivery_status"], "failed")

        s_agy_retry = svc.send(q_agy, "Agy boot prompt", msg_id="m-same-agy", async_send=False)
        self.assertFalse(s_agy_retry["deduped"])
        self.assertEqual(s_agy_retry["status"], "delivered")
        fb_agy = svc.session_turns(q_agy)
        self.assertEqual(fb_agy["prompts_pending"], [])
        self.assertEqual(len(fb_agy["items"]), 1)
        self.assertEqual(fb_agy["items"][0]["delivery_status"], "delivered")

    def test_blocked_reason_surfaced_in_fused_state_and_session_turns(self) -> None:
        svc = QuickSessions(self.ctx)
        created = svc.create(text="Check hooks", kind="codex", msg_id="m-blk-1", async_send=True)
        qid = created["id"]
        term = created["terminal"]
        ready_spawns = [s for s in self.ctx.procs.spawned if s["args"][:1] == ["_deliver-ready"]]
        self.hc.terminals[term]["status"] = None
        self.hc.terminals[term]["records"] = {"startup/hooks": {"app": "codex", "kind": "permission", "state": "blocked"}}
        cli.main(ready_spawns[0]["args"], ctx=self.ctx)

        # Session is marked blocked with blocked_reason="hook_review", preserved in dash_state & quick ls & session_turns!
        st = state_view.dash_state(ctx=self.ctx)
        by_id = {q["id"]: q for q in st["quick_sessions"]}
        self.assertEqual(by_id[qid]["status"], "blocked")
        self.assertEqual(by_id[qid]["blocked_reason"], "hook_review")

        fb = svc.session_turns(qid)
        self.assertEqual(fb["blocked_reason"], "hook_review")
        self.assertEqual(fb["items"][0]["delivery_status"], "failed")
        self.assertEqual(fb["items"][0]["blocked_reason"], "hook_review")

        self.ctx.out.clear()
        cli.main(["quick", "ls", "--json"], ctx=self.ctx)
        ls_payload = json.loads(self.ctx.out.stdout.strip().splitlines()[-1])
        self.assertIsInstance(ls_payload["server_now_ms"], int)
        self.assertTrue(ls_payload["server_tz"])
        self.assertEqual(ls_payload["quick_sessions"][0]["blocked_reason"], "hook_review")

    def test_worker_send_receipts_and_project_session_unified_envelope(self) -> None:
        repo = self.root / "demo-repo"
        repo.mkdir()
        term = self.hc.start_terminal("w1", str(repo), ["claude"], labels=("task=demo-1",))
        assert term is not None
        self.hc.terminals[term]["status"] = {"state": "idle"}

        # Seed a task with a recorded Claude session transcript.
        cl_file = self.ctx.agents.claude_projects / claude_folder(repo) / "w-sid-1.jsonl"
        t0 = self.clk.time()
        _write_jsonl(cl_file, [
            {"type": "user", "timestamp": _utc_iso(t0), "cwd": str(repo), "message": {"role": "user", "content": "Start task"}},
            {
                "type": "assistant",
                "timestamp": _utc_iso(t0 + 2),
                "message": {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "Evaluating options"},
                        {
                            "type": "tool_use",
                            "id": "w-ask-1",
                            "name": "AskUserQuestion",
                            "input": {"questions": [{"header": "Choice", "question": "Proceed?", "options": ["Yes", "No"]}]},
                        },
                    ],
                },
            },
        ])
        task_path = self.ctx.home.task("demo-1")
        task_path.parent.mkdir(parents=True, exist_ok=True)
        task_path.write_text(json.dumps({
            "id": "demo-1",
            "title": "Demo worker",
            "status": "blocked",
            "question": "Proceed?",
            "repo": str(repo),
            "pane": f"hc:{term}",
            "worker": {"kind": "claude"},
            "session": {"kind": "claude", "id": "w-sid-1", "path": str(cl_file)},
        }), encoding="utf-8")

        # Queue a user send to the worker via Workers.send(..., as_user=True, wait=False).
        self.clk.advance(5)
        self.ctx.procs.spawned.clear()
        res = Workers(self.ctx).send(
            "demo-1",
            "Yes, proceed with plan A",
            as_user=True,
            wait=False,
            idempotency_key="w-msg-1",
        )
        self.assertTrue(res.queued)
        self.assertTrue(res.env_id)

        # 1. Before drain runs: project session surfaces queued user message + thinking + pending_question + server_now_ms + blocked_reason.
        self.ctx.out.clear()
        project_view.cmd_project_session(
            argparse.Namespace(id="demo-1", before=None, after=None, limit=50),
            ctx=self.ctx,
        )
        p1 = json.loads(self.ctx.out.stdout.strip().splitlines()[-1])
        self.assertIsInstance(p1["server_now_ms"], int)
        self.assertTrue(p1["server_tz"])
        self.assertEqual(p1["pending_grace_ms"], PENDING_PROMPT_IDLE_GRACE_MS)
        self.assertEqual(p1["blocked_reason"], "question")
        self.assertEqual(p1["pending_question"]["id"], "w-ask-1")
        self.assertEqual([it["type"] for it in p1["items"]], ["user", "thinking", "tool"])
        self.assertTrue(all(it.get("item_seq") for it in p1["items"]))
        self.assertEqual(len(p1["prompts_pending"]), 1)
        self.assertEqual(p1["prompts_pending"][0]["msg_id"], "w-msg-1")
        self.assertEqual(p1["prompts_pending"][0]["delivery_status"], "queued")

        # 2. Kill worker terminal before `_drain-endpoint` runs -> failure persisted and surfaced in `prompts_pending`!
        drain_spawns = [s for s in self.ctx.procs.spawned if s["args"][:1] == ["_drain-endpoint"]]
        self.assertEqual(len(drain_spawns), 1)
        self.hc.kill(term)
        cli.main(drain_spawns[0]["args"], ctx=self.ctx)

        self.clk.advance(120)
        self.ctx.out.clear()
        project_view.cmd_project_session(
            argparse.Namespace(id="demo-1", before=None, after=None, limit=50),
            ctx=self.ctx,
        )
        p2 = json.loads(self.ctx.out.stdout.strip().splitlines()[-1])
        self.assertEqual(len(p2["prompts_pending"]), 1)
        self.assertEqual(p2["prompts_pending"][0]["msg_id"], "w-msg-1")
        self.assertEqual(p2["prompts_pending"][0]["delivery_status"], "failed")
        self.assertTrue(p2["prompts_pending"][0]["delivery_error"])

        # 3. `send_when_ready_for` failing early (e.g. hook_review) persists a failed `cmd.brief` item in worker mailbox.
        term2 = self.hc.start_terminal("w2", str(repo), ["codex"], labels=("task=demo-2",))
        assert term2 is not None
        self.hc.terminals[term2]["records"] = {"startup/hooks": {"app": "codex", "kind": "permission", "state": "blocked"}}
        seen: dict = {}
        ok = send_when_ready_for(
            self.ctx, term2, "Worker brief text", tries=2, pause=0.01, strict=True, kind="codex", seen=seen, task_id="demo-2",
        )
        self.assertFalse(ok)
        ep2 = worker_endpoint(term2, kind="codex")
        assert ep2 is not None
        snap = endpoint_mailbox(self.ctx, ep2)._readonly_snapshot()
        completed = list((snap.get("recent_completed") or {}).values())
        self.assertEqual(len(completed), 1)
        self.assertEqual(completed[0]["state"], "failed")
        self.assertEqual(completed[0]["last_error"], "hook_review")

    # --- 5. Quick scan_text & 25 MiB attachment cap ---

    def test_quick_scan_text_rejects_secrets_on_create_send_rename_and_cli_json(self) -> None:
        svc = QuickSessions(self.ctx)
        with self.assertRaises(SecretDetected):
            svc.create(text=f"Please use key {SYNTHETIC_SECRET}", kind="claude")
        self.assertEqual(len(self.hc.terminals), 0)

        created = svc.create(text="Safe opening prompt", kind="claude")
        qid = created["id"]
        with self.assertRaises(SecretDetected):
            svc.send(qid, f"Token is {SYNTHETIC_SECRET}")
        with self.assertRaises(SecretDetected):
            svc.rename(qid, f"Key {SYNTHETIC_SECRET}")

        # CLI `--json` returns structured secret_detected payload without leaking plaintext secret.
        self.ctx.out.clear()
        with self.assertRaises(SystemExit) as cm:
            cli.main(["quick", "send", qid, "--text", f"Bearer {SYNTHETIC_SECRET}", "--json"], ctx=self.ctx)
        self.assertEqual(cm.exception.code, 1)
        payload = json.loads(self.ctx.out.stdout.strip().splitlines()[-1])
        self.assertEqual(payload["error"], "secret_detected")
        self.assertNotIn(SYNTHETIC_SECRET, self.ctx.out.stdout)

    def test_quick_attachment_limit_unified_to_25_mib(self) -> None:
        self.assertEqual(ATTACHMENT_MAX_BYTES, 25 << 20)
        svc = QuickSessions(self.ctx)
        created = svc.create(text="", kind="claude")
        qf = self.ctx.home.quick_session(created["id"])

        ok_file = self.root / "large-21mib.bin"
        with open(ok_file, "wb") as f:
            f.truncate(21 << 20)
        copied = copy_attachments(qf, [ok_file])
        self.assertEqual(len(copied), 1)
        self.assertEqual(copied[0]["size"], 21 << 20)

        too_big = self.root / "over-25mib.bin"
        with open(too_big, "wb") as f:
            f.truncate((25 << 20) + 1)
        with self.assertRaises(Refused):
            copy_attachments(qf, [too_big])


if __name__ == "__main__":
    unittest.main()
