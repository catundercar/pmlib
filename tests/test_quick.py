"""Comprehensive isolated tests for No Workspace / QuickSession lifecycle, CLI, hooks, state, and token attribution."""
from __future__ import annotations

import contextlib
import datetime
import io
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import threading
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent / "src"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from fakes import FakeClock, FakeHc, make_ctx  # noqa: E402
from pmlib import cli, hooks, procs as procs_mod  # noqa: E402
from pmlib.agents.sessions import claude_folder, pi_folder  # noqa: E402
from pmlib.errors import NotFound, Refused  # noqa: E402
from pmlib.quick.service import (  # noqa: E402
    _QUICK_CREATE_LOCK_TIMEOUT,
    _QUICK_SEND_LOCK_TIMEOUT,
    PENDING_PROMPT_IDLE_GRACE_MS,
    QuickSessions,
)
from pmlib.quick.store import change_session, read_prompts, read_session  # noqa: E402
from pmlib.store import file_lock  # noqa: E402
from pmlib.terminals.hc import HcHost  # noqa: E402
from pmlib.terminals.screen import classify_stuck_screen, known_prompt_action, trust_keys  # noqa: E402
from pmlib.views import state as state_view  # noqa: E402
from pmlib.views.tokens import NO_WORKSPACE_SLUG, token_analytics  # noqa: E402
from pmlib.workers.send import is_trusted_dir, send_when_ready_for  # noqa: E402


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


class RemoteFakeHc(FakeHc):
    """FakeHc extension supporting `--on <machine>`, `machines()`, `exec()`, and `file_read()`."""

    def __init__(self, *, machine_states: dict[str, str] | None = None, remote_home: str = "/home/dev", **kw):
        super().__init__(**kw)
        self.machine_states = dict(machine_states or {"dev": "connected"})
        self.remote_home = remote_home
        self.exec_calls: list[tuple[str, list[str]]] = []
        self.remote_files: dict[str, str] = {}

    def machines(self):
        return [{"name": k, "state": v, "since_ms": 1000} for k, v in self.machine_states.items()]

    def start_terminal(self, name, cwd, argv, placement=(), labels=(), env=None, on=""):
        res = self.run(argv, name=name, cwd=cwd, labels=labels, bg=True, placement=placement, env=env)
        addr = res.get("address") if isinstance(res, dict) else None
        if on and addr:
            full = f"{on}/{addr}"
            row = self.terminals.pop(addr)
            row["address"] = full
            row["id"] = full
            self.terminals[full] = row
            return full
        return addr

    def exec(self, argv, *, on="", cwd="", timeout=60, stdin=None):
        del cwd, timeout, stdin
        argv_list = [str(x) for x in argv]
        self.exec_calls.append((on, argv_list))
        if on and self.machine_states.get(on) != "connected":
            return {"error": {"kind": "unavailable", "message": f"{on} offline"}}
        if argv_list == ["sh", "-c", 'printf %s "$HOME"']:
            return {"code": 0, "stdout": self.remote_home, "stderr": "", "timed_out": False}
        if len(argv_list) >= 3 and argv_list[:2] == ["mkdir", "-p"]:
            return {"code": 0, "stdout": "", "stderr": "", "timed_out": False}
        if len(argv_list) >= 4 and argv_list[:2] == ["python3", "-c"]:
            rows = [
                {"path": rel, "size": len(txt.encode("utf-8")), "mtime_ms": 1700000000000}
                for rel, txt in sorted(self.remote_files.items())
            ]
            return {"code": 0, "stdout": json.dumps(rows), "stderr": "", "timed_out": False}
        return {"code": 0, "stdout": "", "stderr": "", "timed_out": False}

    def file_read(self, path, *, on="", offset=None, limit=None, timeout=60):
        del offset, limit, timeout
        if on and self.machine_states.get(on) != "connected":
            return {"error": {"kind": "unavailable"}}
        for rel, txt in self.remote_files.items():
            if path.endswith("/" + rel):
                return {"text": txt, "first": 1, "last": 1, "lines": 1}
        return {"error": {"kind": "not_found"}}


class QuickSessionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.clk = FakeClock(datetime.datetime(2026, 11, 29, 9, 0, 0))
        self.hc = FakeHc(clock=self.clk)
        self.ctx = make_ctx(self.root, hc=self.hc, clock=self.clk, config={"lang": "en"})

    def _run_cli(self, argv: list[str], *, ctx=None) -> dict:
        use_ctx = ctx or self.ctx
        use_ctx.out.clear()
        cli.main(argv, ctx=use_ctx)
        lines = [ln for ln in use_ctx.out.stdout.splitlines() if ln.strip()]
        return json.loads(lines[-1])

    def test_create_one_hop_all_engines_no_space_or_ledger_pollution(self) -> None:
        svc = QuickSessions(self.ctx)

        # 1. Claude: 1-hop with --append-system-prompt, NO lean_pm flags, prompt after --
        r_cl = svc.create(text="Analyze this CSV", kind="claude", model="opus")
        qid_cl = r_cl["id"]
        self.assertTrue(qid_cl.startswith("q-20261129-"))
        qf_cl = self.ctx.home.quick_session(qid_cl)
        self.assertTrue(qf_cl.work.is_dir())
        self.assertNotEqual(qf_cl.work.resolve(), Path.home().resolve())
        self.assertEqual(r_cl["cwd"], str(qf_cl.work))
        row_cl = self.hc.terminals[r_cl["terminal"]]
        self.assertEqual(row_cl["labels"], {"quick": qid_cl, "dudu.role": "quick"})
        self.assertIn("--append-system-prompt", row_cl["argv"])
        self.assertNotIn("--strict-mcp-config", row_cl["argv"])
        self.assertNotIn("--no-chrome", row_cl["argv"])
        self.assertIn("--", row_cl["argv"])
        self.assertEqual(row_cl["argv"][-1], "Analyze this CSV")

        # 2. agy: prompt_arg=False -> spawns agy and delivers via TypistLease/hc.send
        r_agy = svc.create(text="Inspect overlay2 usage", kind="agy", model="carbon")
        row_agy = self.hc.terminals[r_agy["terminal"]]
        self.assertEqual(row_agy["argv"], ["agy", "--model", "carbon"])
        self.assertEqual(len(row_agy["received"]), 1)
        self.assertIn("Inspect overlay2 usage", row_agy["received"][0])

        # 3. codex & pi: prompt passed directly in start argv
        r_cx = svc.create(text="Write retention script", kind="codex", model="gpt-5")
        self.assertIn("Write retention script", self.hc.terminals[r_cx["terminal"]]["argv"][-1])
        r_pi = svc.create(text="Draft memo", kind="pi", model="deepseek")
        self.assertIn("Draft memo", self.hc.terminals[r_pi["terminal"]]["argv"][-1])

        # Zero Herdr Space creation & zero pms/ or tasks/ pollution
        self.assertEqual(self.hc.tab_calls, [])
        self.assertFalse(any(self.ctx.home.registrations.glob("*.json")) if self.ctx.home.registrations.exists() else False)
        self.assertFalse(any(self.ctx.home.tasks.glob("*.json")) if self.ctx.home.tasks.exists() else False)

    def test_quick_config_idle_ttl_does_not_shadow_worker_profile(self) -> None:
        ctx = make_ctx(
            self.root / "cfg-test",
            hc=FakeHc(clock=self.clk),
            clock=self.clk,
            config={"quick": {"idle_ttl_hours": 12}, "worker": {"profile": "light"}},
        )
        res = QuickSessions(ctx).create(text="Check profile inheritance")
        self.assertEqual(res["session"]["profile"], "light")
        self.assertEqual(res["session"]["kind"], "claude")
        self.assertEqual(res["session"]["model"], "sonnet")

    def test_msg_id_idempotency_for_create_and_send(self) -> None:
        svc = QuickSessions(self.ctx)
        r1 = svc.create(text="First question", kind="claude", msg_id="msg-init-1")
        r2 = svc.create(text="First question", kind="claude", msg_id="msg-init-1")
        self.assertFalse(r1["deduped"])
        self.assertTrue(r2["deduped"])
        self.assertEqual(r1["id"], r2["id"])
        self.assertEqual(len(self.hc.terminals), 1)

        qid = r1["id"]
        s1 = svc.send(qid, "Follow up", msg_id="msg-follow-1")
        s2 = svc.send(qid, "Follow up", msg_id="msg-follow-1")
        self.assertFalse(s1["deduped"])
        self.assertTrue(s2["deduped"])
        self.assertEqual(len(self.hc.terminals[r1["terminal"]]["received"]), 1)
        self.assertEqual(len(read_prompts(self.ctx.home.quick_session(qid))), 2)

    def test_lazy_create_then_send_and_attachments_question(self) -> None:
        svc = QuickSessions(self.ctx)
        att_src = self.root / "notes.txt"
        att_src.write_text("attachment body", encoding="utf-8")

        created = svc.create(text="", title="Blank sandbox", kind="claude")
        qid = created["id"]
        self.assertEqual(created["terminal"], "")
        self.assertEqual(created["session"]["status"], "idle")

        sent = svc.send(qid, "Here is the file", question="Which option?", attachments=[att_src])
        self.assertTrue(sent["terminal"])
        self.assertEqual(sent["session"]["status"], "working")
        self.assertEqual(sent["session"]["turn_count"], 1)
        qf = self.ctx.home.quick_session(qid)
        self.assertTrue((qf.attachments / "notes.txt").is_file())
        row = self.hc.terminals[sent["terminal"]]
        self.assertIn("Which option?", row["argv"][-1])
        self.assertIn("notes.txt", row["argv"][-1])

    def test_remote_on_machine_create_and_files(self) -> None:
        rhc = RemoteFakeHc(clock=self.clk, remote_home="/home/dev")
        rhc.remote_files["out.csv"] = "a,b\n1,2\n"
        rctx = make_ctx(self.root / "remote-home", hc=rhc, clock=self.clk, config={"lang": "en"})
        svc = QuickSessions(rctx)

        res = svc.create(text="Check disk on dev", kind="agy", model="carbon", machine="dev")
        qid = res["id"]
        self.assertEqual(res["cwd"], f"/home/dev/.dudu/quick/{qid}/work")
        self.assertEqual(res["terminal"], "dev/t1")
        self.assertEqual(res["pane"], "hc:dev/t1")
        self.assertIn(("dev", ["mkdir", "-p", f"/home/dev/.dudu/quick/{qid}/work"]), rhc.exec_calls)

        listed = svc.files(qid)
        self.assertEqual([f["path"] for f in listed["files"]], ["out.csv"])
        read_res = svc.files(qid, read_path="out.csv")
        self.assertEqual(read_res["text"], "a,b\n1,2\n")
        with self.assertRaises(Refused):
            svc.files(qid, read_path="../secret")

        # Offline machine must be refused cleanly
        rhc.machine_states["dev"] = "unreachable"
        with self.assertRaises(Refused):
            svc.create(text="Should fail", machine="dev")

    def test_idle_12h_hibernation_and_seamless_auto_resume(self) -> None:
        svc = QuickSessions(self.ctx)
        # Active idle Claude, Codex, agy, pi + one working + one blocked
        r_cl = svc.create(text="Claude Q", kind="claude", model="opus")
        r_cx = svc.create(text="Codex Q", kind="codex", model="gpt-5")
        r_agy = svc.create(text="Agy Q", kind="agy", model="carbon")
        r_pi = svc.create(text="Pi Q", kind="pi", model="deepseek")
        r_work = svc.create(text="Still busy", kind="claude")
        r_blk = svc.create(text="Needs decision", kind="claude")

        # Mark idle/working/blocked states and record agent_sessions
        for res, kind, sid in (
            (r_cl, "claude", "cl-sid-1"),
            (r_cx, "codex", "cx-sid-1"),
            (r_agy, "agy", "agy-cid-1"),
            (r_pi, "pi", "pi-sid-1"),
        ):
            qid = res["id"]
            qf = self.ctx.home.quick_session(qid)
            (qf.work / "artifact.py").write_text("print(1)\n", encoding="utf-8")
            svc.handle_turn_hook(qid, event="Stop", session_id=sid)
            self.hc.terminals[res["terminal"]]["status"] = {"state": "idle"}

        self.hc.terminals[r_work["terminal"]]["status"] = {"state": "working"}
        svc.record_question(r_blk["id"], tool_name="AskUserQuestion", tool_input={"question": "Proceed?"})
        self.hc.terminals[r_blk["terminal"]]["status"] = {"state": "idle"}

        # Before 12h: nothing reaped
        self.clk.advance(11 * 3600)
        self.assertEqual(svc.reap_idle_terminals(), [])

        # Past 12h: idle PTYs reaped; working & blocked stay alive; files & session preserved
        self.clk.advance(3605)
        st = state_view.dash_state(ctx=self.ctx)
        by_id = {q["id"]: q for q in st["quick_sessions"]}
        for res in (r_cl, r_cx, r_agy, r_pi):
            qid = res["id"]
            self.assertEqual(by_id[qid]["terminal"], "")
            self.assertEqual(by_id[qid]["status"], "idle")
            self.assertTrue((self.ctx.home.quick_session(qid).work / "artifact.py").is_file())
            self.assertEqual(self.hc.terminals[res["terminal"]]["state"], "exited")
        self.assertTrue(by_id[r_work["id"]]["terminal"])
        self.assertEqual(by_id[r_work["id"]]["status"], "working")
        self.assertTrue(by_id[r_blk["id"]]["terminal"])
        self.assertEqual(by_id[r_blk["id"]]["status"], "blocked")

        # Send again -> seamless auto-resume!
        res_cl = svc.send(r_cl["id"], "Continue claude")
        self.assertTrue(res_cl["resumed"])
        self.assertIn("--resume", self.hc.terminals[res_cl["terminal"]]["argv"])
        self.assertIn("cl-sid-1", self.hc.terminals[res_cl["terminal"]]["argv"])

        res_cx = svc.send(r_cx["id"], "Continue codex")
        self.assertTrue(res_cx["resumed"])
        self.assertEqual(self.hc.terminals[res_cx["terminal"]]["argv"][:2], ["codex", "resume"])
        self.assertIn("cx-sid-1", self.hc.terminals[res_cx["terminal"]]["argv"])

        res_agy = svc.send(r_agy["id"], "Continue agy")
        self.assertTrue(res_agy["resumed"])
        self.assertIn("--resume", self.hc.terminals[res_agy["terminal"]]["argv"])
        self.assertIn("agy-cid-1", self.hc.terminals[res_agy["terminal"]]["argv"])

        res_pi = svc.send(r_pi["id"], "Continue pi")
        self.assertTrue(res_pi["resumed"])
        pi_sess = read_session(self.ctx.home.quick_session(r_pi["id"]))
        assert pi_sess is not None
        self.assertIsNone(pi_sess["agent_session"])
        self.assertEqual([x["id"] for x in pi_sess["prior_sessions"]], ["pi-sid-1"])
        self.assertIn("Pi Q", self.hc.terminals[res_pi["terminal"]]["argv"][-1])

    def test_files_traversal_and_symlink_escape_guards(self) -> None:
        svc = QuickSessions(self.ctx)
        res = svc.create(text="Files check", kind="claude")
        qid = res["id"]
        qf = self.ctx.home.quick_session(qid)
        (qf.work / "sub").mkdir()
        (qf.work / "sub" / "hello.py").write_text("print('hi')\n", encoding="utf-8")
        (qf.work / "data.bin").write_bytes(b"\x00\x01\x02")
        (qf.work / ".hidden").write_text("ignore", encoding="utf-8")
        outside = self.root / "secret.txt"
        outside.write_text("top-secret", encoding="utf-8")
        os.symlink(outside, qf.work / "leak.txt")

        listed = svc.files(qid)
        self.assertEqual([f["path"] for f in listed["files"]], ["data.bin", "sub/hello.py"])

        txt_doc = svc.files(qid, read_path="sub/hello.py")
        self.assertFalse(txt_doc["binary"])
        self.assertEqual(txt_doc["text"], "print('hi')\n")

        bin_doc = svc.files(qid, read_path="data.bin")
        self.assertTrue(bin_doc["binary"])

        for bad in ("../session.json", "sub/../../secret.txt", "/etc/passwd", "leak.txt", "a\\b"):
            with self.assertRaises(Refused):
                svc.files(qid, read_path=bad)
        with self.assertRaises(NotFound):
            svc.files(qid, read_path="missing.txt")

    def test_rename_stop_archive_restore_delete(self) -> None:
        svc = QuickSessions(self.ctx)
        res = svc.create(text="Initial", kind="claude")
        qid = res["id"]
        term = res["terminal"]
        qf = self.ctx.home.quick_session(qid)
        (qf.work / "keep.txt").write_text("precious", encoding="utf-8")

        ren = svc.rename(qid, "Custom Quick Title")
        self.assertEqual(ren["title"], "Custom Quick Title")
        self.assertEqual(ren["session"]["title_source"], "user")

        stp = svc.stop(qid, close=False)
        self.assertTrue(stp["interrupted"])
        self.assertTrue(self.hc.terminals[term].get("interrupted"))

        arc = svc.archive(qid)
        self.assertEqual(arc["session"]["status"], "archived")
        self.assertEqual(self.hc.terminals[term]["state"], "exited")
        self.assertTrue((qf.work / "keep.txt").is_file())
        with self.assertRaises(Refused):
            svc.send(qid, "Cannot send while archived")

        rst = svc.restore(qid)
        self.assertEqual(rst["session"]["status"], "idle")
        self.assertIsNone(rst["session"]["archived_at"])

        dlt = svc.delete(qid)
        self.assertTrue(dlt["deleted"])
        self.assertFalse(qf.root.exists())

    def test_session_transcript_reading_for_claude_agy_codex_and_pi_fallback(self) -> None:
        svc = QuickSessions(self.ctx)

        # 1. Claude transcript discovered deterministically from exclusive work/
        r_cl = svc.create(text="Hello claude", kind="claude")
        qf_cl = self.ctx.home.quick_session(r_cl["id"])
        (qf_cl.work / "out.txt").write_text("ok", encoding="utf-8")
        cl_file = self.ctx.agents.claude_projects / claude_folder(qf_cl.work) / "cl-q-1.jsonl"
        _write_jsonl(cl_file, [
            {"type": "user", "timestamp": "2026-11-29T09:00:00Z", "cwd": str(qf_cl.work), "sessionId": "cl-q-1",
             "message": {"role": "user", "content": "Hello claude"}},
            {"type": "assistant", "timestamp": "2026-11-29T09:00:05Z",
             "message": {"role": "assistant", "content": [{"type": "text", "text": "Hi from Claude"}]}},
        ])
        turns_cl = svc.session_turns(r_cl["id"])
        self.assertEqual(turns_cl["kind"], "claude")
        self.assertEqual(turns_cl["scratch_files_count"], 1)
        self.assertEqual([it["text"] for it in turns_cl["items"]], ["Hello claude", "Hi from Claude"])

        # 2. agy transcript discovered via conversation_summaries.db
        r_agy = svc.create(text="Hello agy", kind="agy")
        qf_agy = self.ctx.home.quick_session(r_agy["id"])
        agy_cid = "11111111-2222-4333-8444-555555555555"
        agy_db = self.ctx.agy_dir / "conversation_summaries.db"
        agy_db.parent.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(str(agy_db))
        con.execute("CREATE TABLE conversation_summaries (conversation_id TEXT PRIMARY KEY, workspace_uris TEXT, parent_conversation_id TEXT)")
        con.execute("INSERT INTO conversation_summaries VALUES (?, ?, ?)", (agy_cid, json.dumps([f"file://{qf_agy.work}"]), ""))
        con.commit()
        con.close()
        _write_jsonl(self.ctx.agy_dir / "brain" / agy_cid / ".system_generated" / "logs" / "transcript.jsonl", [
            {"type": "USER_INPUT", "created_at": "2026-11-29T09:01:00Z", "content": "Hello agy"},
            {"type": "PLANNER_RESPONSE", "status": "DONE", "step_index": 1, "created_at": "2026-11-29T09:01:02Z",
             "content": "Hi from agy", "model": "gemini-4-neon"},
        ])
        turns_agy = svc.session_turns(r_agy["id"])
        self.assertEqual(turns_agy["kind"], "agy")
        self.assertEqual(turns_agy["items"][-1]["text"], "Hi from agy")

        # 3. Codex transcript discovered via session_meta.cwd
        r_cx = svc.create(text="Hello codex", kind="codex")
        qf_cx = self.ctx.home.quick_session(r_cx["id"])
        cx_sid = "66666666-7777-4888-9999-aaaaaaaaaaaa"
        _write_jsonl(self.ctx.agents.codex_sessions / "2026" / "11" / "29" / f"rollout-{cx_sid}.jsonl", [
            {"type": "session_meta", "timestamp": "2026-11-29T09:02:00Z", "payload": {"id": cx_sid, "cwd": str(qf_cx.work)}},
            {"type": "response_item", "timestamp": "2026-11-29T09:02:01Z",
             "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Hello codex"}]}},
            {"type": "response_item", "timestamp": "2026-11-29T09:02:03Z",
             "payload": {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Hi from Codex"}]}},
        ])
        turns_cx = svc.session_turns(r_cx["id"])
        self.assertEqual(turns_cx["kind"], "codex")
        self.assertEqual(turns_cx["items"][-1]["text"], "Hi from Codex")

        # 4. pi fallback uses prompts.jsonl
        r_pi = svc.create(text="Hello pi", kind="pi")
        turns_pi = svc.session_turns(r_pi["id"])
        self.assertEqual(turns_pi["kind"], "pi")
        self.assertEqual([it["text"] for it in turns_pi["items"]], ["Hello pi"])

    def test_hooks_session_start_question_capture_and_turn_lifecycle(self) -> None:
        svc = QuickSessions(self.ctx)
        res = svc.create(text="", kind="claude")
        qid = res["id"]
        qf = self.ctx.home.quick_session(qid)
        term = self.hc.run(["claude"], name=f"quick-{qid}", cwd=str(qf.work), labels=[f"quick={qid}", "dudu.role=quick"])["address"]
        QuickSessions(self.ctx)._load(qid)
        from pmlib.quick.store import change_session
        change_session(qf, lambda cur: {**(cur or {}), "terminal": term, "pane": f"hc:{term}"})

        qctx = make_ctx(
            self.root,
            hc=self.hc,
            clock=self.clk,
            pane=f"hc:{term}",
            hc_terminal=term,
            env={"HERDR_ENV": "1", "DUDU_QUICK_SESSION": qid},
        )
        # SessionStart records agent_session and prints NO PM/worker prompt
        with mock.patch.object(sys, "stdin", io.StringIO(json.dumps({"session_id": "qs-hook-1", "transcript_path": "/tmp/qs-hook-1.jsonl", "cwd": str(qf.work)}))):
            hooks.cmd_hook_session_start(mock.Mock(compact=False), ctx=qctx)
        self.assertEqual(qctx.out.stdout, "")
        self.assertEqual(read_session(qf)["agent_session"]["id"], "qs-hook-1")

        # UserPromptSubmit -> working
        with mock.patch.object(sys, "stdin", io.StringIO(json.dumps({"hook_event_name": "UserPromptSubmit", "prompt": "hi", "session_id": "qs-hook-1", "cwd": str(qf.work)}))):
            hooks.cmd_hook_turn(mock.Mock(), ctx=qctx)
        self.assertEqual(read_session(qf)["status"], "working")

        # PreToolUse AskUserQuestion -> captures question & sets blocked, NEVER outputs deny
        q_payload = {
            "tool_name": "AskUserQuestion",
            "cwd": str(qf.work),
            "tool_input": {"questions": [{"header": "Scope", "question": "Delete old images?", "options": [{"label": "Yes", "description": "Clean", "recommended": True}, {"label": "No", "description": "Keep"}]}]},
        }
        with mock.patch.object(sys, "stdin", io.StringIO(json.dumps(q_payload))):
            hooks.cmd_hook_pre_tool(mock.Mock(), ctx=qctx)
        self.assertEqual(qctx.out.stdout, "")
        sess_after_q = read_session(qf)
        self.assertEqual(sess_after_q["status"], "blocked")
        self.assertEqual(sess_after_q["question"]["tool"], "AskUserQuestion")
        self.assertEqual(sess_after_q["question"]["questions"][0]["question"], "Delete old images?")

        # Stop while question open -> stays blocked until answered
        with mock.patch.object(sys, "stdin", io.StringIO(json.dumps({"hook_event_name": "Stop", "session_id": "qs-hook-1", "cwd": str(qf.work)}))):
            hooks.cmd_hook_turn(mock.Mock(), ctx=qctx)
        self.assertEqual(read_session(qf)["status"], "blocked")

    def test_promote_three_modes_and_token_attribution_no_double_counting(self) -> None:
        svc = QuickSessions(self.ctx)
        ts_today = "2026-11-29T08:30:00.000Z"

        # Create 3 quick sessions to exercise Modes 1, 2, 3 and token attribution
        r1 = svc.create(text="Build prototype CLI", kind="claude", model="opus")
        q1 = r1["id"]
        qf1 = self.ctx.home.quick_session(q1)
        (qf1.work / "proto.py").write_text("print('proto')\n", encoding="utf-8")
        cl_tr = self.ctx.agents.claude_projects / claude_folder(qf1.work) / "q1-cl.jsonl"
        _write_jsonl(cl_tr, [{
            "type": "assistant",
            "timestamp": ts_today,
            "cwd": str(qf1.work),
            "sessionId": "q1-cl",
            "message": {
                "id": "msg-q1",
                "model": "claude-opus-4-6",
                "usage": {"input_tokens": 1000, "output_tokens": 500, "cache_read_input_tokens": 10_000, "cache_creation_input_tokens": 0},
            },
        }])

        r2 = svc.create(text="Debug agy query", kind="agy", model="carbon")
        q2 = r2["id"]
        qf2 = self.ctx.home.quick_session(q2)
        (qf2.work / "notes.md").write_text("# Notes\n", encoding="utf-8")
        agy_cid = "77777777-8888-4999-8aaa-bbbbbbbbbbbb"
        agy_db = self.ctx.agy_dir / "conversation_summaries.db"
        agy_db.parent.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(str(agy_db))
        con.execute("CREATE TABLE conversation_summaries (conversation_id TEXT PRIMARY KEY, workspace_uris TEXT, parent_conversation_id TEXT)")
        con.execute("INSERT INTO conversation_summaries VALUES (?, ?, ?)", (agy_cid, json.dumps([f"file://{qf2.work}"]), ""))
        con.commit()
        con.close()
        _write_jsonl(self.ctx.agy_dir / "brain" / agy_cid / ".system_generated" / "logs" / "transcript.jsonl", [{
            "type": "PLANNER_RESPONSE",
            "status": "DONE",
            "step_index": 1,
            "created_at": ts_today,
            "model": "gemini-4-neon",
            "input_tokens": 2000,
            "output_tokens": 300,
            "cache_read_tokens": 5000,
        }])

        # Before promote: both roll into __no_workspace__ and __all__ (11500 + 7300 = 18800)
        t_before = token_analytics(self.ctx)
        self.assertIn(NO_WORKSPACE_SLUG, t_before["projects"])
        self.assertEqual(t_before["projects"][NO_WORKSPACE_SLUG]["ranges"]["today"]["kpi"]["total_tokens"], 18800)
        self.assertEqual(t_before["projects"]["__all__"]["ranges"]["today"]["kpi"]["total_tokens"], 18800)
        by_task_ids = {row["id"] for row in t_before["projects"][NO_WORKSPACE_SLUG]["ranges"]["today"]["by_task"]}
        self.assertEqual(by_task_ids, {q1, q2})

        # Mode 1: promote q1 into brand-new folder with --git-init (and no_app_space=True)
        new_repo = self.root / "new-proto-tool"
        p1 = svc.promote(q1, name="New Proto Tool", folders=[new_repo], git_init=True, no_app_space=True)
        self.assertTrue((new_repo / "proto.py").is_file())
        self.assertIn(("git", str(new_repo), "init"), self.ctx.git.calls)
        self.assertEqual(read_session(qf1)["promoted_to"], p1["slug"])
        self.assertEqual(read_session(qf1)["status"], "archived")
        pm_reg1 = self.ctx.store.registration(p1["slug"])
        assert pm_reg1 is not None
        self.assertTrue(any((x.get("id") if isinstance(x, dict) else x) == "q1-cl" for x in pm_reg1["retired_sessions"]))
        conv1 = (self.ctx.home.project(p1["slug"]).conversation).read_text(encoding="utf-8")
        self.assertIn("promoted_from_quick", conv1)

        # After promoting q1: q1's 11500 tokens move to p1["slug"]; q2's 7300 stay in __no_workspace__; __all__ stays 18800!
        t_mid = token_analytics(self.ctx)
        self.assertEqual(t_mid["projects"][p1["slug"]]["ranges"]["today"]["kpi"]["total_tokens"], 11500)
        self.assertEqual(t_mid["projects"][NO_WORKSPACE_SLUG]["ranges"]["today"]["kpi"]["total_tokens"], 7300)
        self.assertEqual(t_mid["projects"]["__all__"]["ranges"]["today"]["kpi"]["total_tokens"], 18800)

        # Even if promoted quick session directory is later deleted, promoted_from_quick keeps tokens on p1["slug"]!
        svc.delete(q1)
        t_after_del = token_analytics(self.ctx)
        self.assertEqual(t_after_del["projects"][p1["slug"]]["ranges"]["today"]["kpi"]["total_tokens"], 11500)
        self.assertEqual(t_after_del["projects"]["__all__"]["ranges"]["today"]["kpi"]["total_tokens"], 18800)

        # Mode 2: promote q2 into existing non-empty folder -> copies work/ into docs/quick-<q2>
        existing_repo = self.root / "existing-repo"
        existing_repo.mkdir()
        (existing_repo / "README.md").write_text("# Existing\n", encoding="utf-8")
        p2 = svc.promote(q2, name="Existing Repo", folders=[existing_repo], keep_quick=True, no_app_space=True)
        self.assertTrue((self.ctx.home.project(p2["slug"]).docs / f"quick-{q2}" / "notes.md").is_file())
        self.assertEqual(read_session(qf2)["promoted_to"], p2["slug"])
        self.assertNotEqual(read_session(qf2)["status"], "archived")

        # Mode 3: 0-folder project promotion -> copies work/ into projects/<slug>/docs/
        r3 = svc.create(text="Plan Q4 roadmap", kind="claude")
        q3 = r3["id"]
        (self.ctx.home.quick_session(q3).work / "roadmap.md").write_text("# Q4\n", encoding="utf-8")
        p3 = svc.promote(q3, name="Q4 Roadmap", folders=[], no_app_space=True)
        self.assertTrue((self.ctx.home.project(p3["slug"]).docs / "roadmap.md").is_file())
        self.assertEqual(self.ctx.store.registration(p3["slug"])["folders"], [])

    def test_cli_roundtrip(self) -> None:
        r_start = self._run_cli(["quick", "start", "--kind", "claude", "--text", "CLI smoke test", "--json"])
        qid = r_start["id"]
        r_ls = self._run_cli(["quick", "ls", "--json"])
        self.assertEqual([x["id"] for x in r_ls["quick_sessions"]], [qid])
        r_show = self._run_cli(["quick", "show", qid, "--json"])
        self.assertEqual(r_show["id"], qid)
        r_ren = self._run_cli(["quick", "rename", qid, "Renamed CLI", "--json"])
        self.assertEqual(r_ren["title"], "Renamed CLI")
        r_arc = self._run_cli(["quick", "archive", qid, "--json"])
        self.assertTrue(r_arc["archived"])
        r_un = self._run_cli(["quick", "unarchive", qid, "--json"])
        self.assertTrue(r_un["restored"])
        r_del = self._run_cli(["quick", "delete", qid, "--json"])
        self.assertTrue(r_del["deleted"])

    def test_send_retry_after_delivery_or_spawn_failure_never_drops_msg_id(self) -> None:
        svc = QuickSessions(self.ctx)
        created = svc.create(text="Opening prompt", kind="claude", model="opus")
        qid = created["id"]
        qf = self.ctx.home.quick_session(qid)
        term1 = created["terminal"]

        # 1. Live terminal: _deliver_to_terminal fails -> must NOT commit msg_id; retry with same msg_id succeeds
        orig_deliver = svc._deliver_to_terminal
        with mock.patch.object(svc, "_deliver_to_terminal", side_effect=Refused("hc send timeout")):
            with self.assertRaises(Refused):
                svc.send(qid, "Retryable follow-up", msg_id="m-live-retry")
        self.assertEqual([p.get("msg_id") for p in read_prompts(qf)], [""])

        res_retry = svc.send(qid, "Retryable follow-up", msg_id="m-live-retry")
        self.assertFalse(res_retry["deduped"])
        self.assertEqual(len(self.hc.terminals[term1]["received"]), 1)
        self.assertIn("Retryable follow-up", self.hc.terminals[term1]["received"][0])
        self.assertEqual([p.get("msg_id") for p in read_prompts(qf)], ["", "m-live-retry"])

        res_dedup = svc.send(qid, "Retryable follow-up", msg_id="m-live-retry")
        self.assertTrue(res_dedup["deduped"])
        self.assertEqual(len(self.hc.terminals[term1]["received"]), 1)

        # 2. Hibernated terminal: _spawn_agent fails -> retry succeeds and resumes
        svc.handle_turn_hook(qid, event="Stop", session_id="cl-retry-sid")
        self.hc.kill(term1)
        with mock.patch.object(svc, "_spawn_agent", side_effect=Refused("hc unreachable")):
            with self.assertRaises(Refused):
                svc.send(qid, "Wake after outage", msg_id="m-spawn-retry")
        self.assertNotIn("m-spawn-retry", [p.get("msg_id") for p in read_prompts(qf)])

        # 3. Hibernated terminal: _spawn_agent succeeds, _deliver_to_terminal fails -> orphan PTY is killed, retry succeeds
        spawned_terms: list[str] = []
        orig_spawn = svc._spawn_agent

        def _track_spawn(*args, **kwargs):
            t, p = orig_spawn(*args, **kwargs)
            spawned_terms.append(t)
            return t, p

        with mock.patch.object(svc, "_spawn_agent", side_effect=_track_spawn), \
                mock.patch.object(svc, "_deliver_to_terminal", side_effect=Refused("not ready")):
            with self.assertRaises(Refused):
                svc.send(qid, "Wake after delivery fail", msg_id="m-spawn-retry")
        self.assertEqual(len(spawned_terms), 1)
        self.assertEqual(self.hc.terminals[spawned_terms[0]]["state"], "exited")
        self.assertNotIn("m-spawn-retry", [p.get("msg_id") for p in read_prompts(qf)])

        with mock.patch.object(svc, "_deliver_to_terminal", wraps=orig_deliver):
            res_ok = svc.send(qid, "Wake after delivery fail", msg_id="m-spawn-retry")
        self.assertFalse(res_ok["deduped"])
        self.assertTrue(res_ok["resumed"])
        self.assertEqual(self.hc.terminals[res_ok["terminal"]]["state"], "live")
        self.assertIn("m-spawn-retry", [p.get("msg_id") for p in read_prompts(qf)])

    def test_create_failure_cleans_orphan_dir_and_concurrent_msg_id_serializes(self) -> None:
        svc = QuickSessions(self.ctx)

        # 1. _spawn_agent failure leaves zero orphan directories under quick/
        with mock.patch.object(svc, "_spawn_agent", side_effect=Refused("hc down")):
            with self.assertRaises(Refused):
                svc.create(text="Fail spawn", kind="claude", msg_id="m-create-retry")
        existing_dirs = [p for p in self.ctx.home.quick.iterdir()] if self.ctx.home.quick.exists() else []
        self.assertEqual(existing_dirs, [])

        # 2. agy: _spawn_agent succeeds, _deliver_to_terminal fails -> spawned PTY killed AND orphan dir cleaned
        spawned_agy: list[str] = []
        orig_spawn = svc._spawn_agent

        def _track_spawn(*args, **kwargs):
            t, p = orig_spawn(*args, **kwargs)
            spawned_agy.append(t)
            return t, p

        with mock.patch.object(svc, "_spawn_agent", side_effect=_track_spawn), \
                mock.patch.object(svc, "_deliver_to_terminal", side_effect=Refused("agy failed")):
            with self.assertRaises(Refused):
                svc.create(text="Fail deliver", kind="agy", msg_id="m-create-retry")
        self.assertEqual(len(spawned_agy), 1)
        self.assertEqual(self.hc.terminals[spawned_agy[0]]["state"], "exited")
        existing_dirs = [p for p in self.ctx.home.quick.iterdir()] if self.ctx.home.quick.exists() else []
        self.assertEqual(existing_dirs, [])

        # Retry after failure succeeds
        ok = svc.create(text="Retry create", kind="claude", msg_id="m-create-retry")
        self.assertFalse(ok["deduped"])

        # 3. Concurrent create with same msg_id serializes via quick-create lock -> only 1 terminal spawned
        barrier = threading.Barrier(2)
        results: list[dict] = []
        errors: list[BaseException] = []
        terms_before = len(self.hc.terminals)

        def _worker() -> None:
            try:
                barrier.wait(timeout=5)
                results.append(QuickSessions(self.ctx).create(text="Concurrent", kind="claude", msg_id="m-conc-1"))
            except BaseException as exc:  # pragma: no cover - test capture
                errors.append(exc)

        t1 = threading.Thread(target=_worker)
        t2 = threading.Thread(target=_worker)
        t1.start()
        t2.start()
        t1.join(timeout=10)
        t2.join(timeout=10)
        self.assertEqual(errors, [])
        self.assertEqual(len(results), 2)
        self.assertEqual(len(self.hc.terminals) - terms_before, 1)
        self.assertEqual(sorted(bool(r["deduped"]) for r in results), [False, True])
        self.assertEqual(results[0]["id"], results[1]["id"])

    def test_dudu_quick_session_stripped_by_clean_session_env(self) -> None:
        self.assertIn("DUDU_QUICK_SESSION", procs_mod.SESSION_ENV)
        ctx_with_env = make_ctx(
            self.root / "env-test",
            hc=FakeHc(clock=self.clk),
            clock=self.clk,
            env={"DUDU_QUICK_SESSION": "q-parent-1", "CLAUDECODE": "1", "PATH": "/usr/bin"},
        )
        cleaned = ctx_with_env.procs.clean_session_env()
        self.assertNotIn("DUDU_QUICK_SESSION", cleaned)
        self.assertNotIn("CLAUDECODE", cleaned)
        self.assertEqual(cleaned.get("PATH"), "/usr/bin")

        real_procs = procs_mod.Processes(
            self.ctx.home,
            env={"DUDU_QUICK_SESSION": "q-parent-1", "HOME": str(self.root)},
        )
        real_cleaned = real_procs.clean_session_env()
        self.assertNotIn("DUDU_QUICK_SESSION", real_cleaned)
        self.assertEqual(real_cleaned.get("HOME"), str(self.root))

    def test_remote_delete_cleans_remote_sandbox_and_tolerates_offline(self) -> None:
        rhc = RemoteFakeHc(clock=self.clk, remote_home="/home/dev")
        rctx = make_ctx(self.root / "remote-del", hc=rhc, clock=self.clk, config={"lang": "en"})
        svc = QuickSessions(rctx)

        r1 = svc.create(text="Remote delete online", kind="agy", machine="dev")
        q1 = r1["id"]
        svc.delete(q1)
        self.assertIn(("dev", ["rm", "-rf", f"/home/dev/.dudu/quick/{q1}"]), rhc.exec_calls)
        self.assertFalse(rctx.home.quick_session(q1).root.exists())

        # Offline remote machine: delete still removes local directory cleanly without raising
        r2 = svc.create(text="Remote delete offline", kind="agy", machine="dev")
        q2 = r2["id"]
        rhc.machine_states["dev"] = "unreachable"
        out2 = svc.delete(q2)
        self.assertTrue(out2["deleted"])
        self.assertFalse(rctx.home.quick_session(q2).root.exists())

    def test_create_different_msg_ids_run_concurrently_without_blocking(self) -> None:
        self.assertGreaterEqual(_QUICK_CREATE_LOCK_TIMEOUT, 90.0)
        self.assertGreaterEqual(_QUICK_SEND_LOCK_TIMEOUT, 90.0)

        svc = QuickSessions(self.ctx)
        barrier = threading.Barrier(2, timeout=3.0)
        seq_lock = threading.Lock()
        seq = [0]
        results: list[dict] = []
        errors: list[BaseException] = []

        def concurrent_spawn(self_svc: QuickSessions, qid: str, work_dir: str, argv: list[str], *, kind: str, machine: str = "") -> tuple[str, str]:
            with seq_lock:
                seq[0] += 1
                idx = seq[0]
            # Fails loudly with BrokenBarrierError if a global lock serializes distinct msg_ids.
            barrier.wait()
            return f"term-conc-{idx}", f"pane-conc-{idx}"

        def worker(msg_id: str, prompt: str) -> None:
            try:
                res = svc.create(text=prompt, kind="claude", msg_id=msg_id)
                with seq_lock:
                    results.append(res)
            except BaseException as exc:  # pragma: no cover - surfaced below
                with seq_lock:
                    errors.append(exc)

        with mock.patch.object(QuickSessions, "_spawn_agent", new=concurrent_spawn):
            t1 = threading.Thread(target=worker, args=("msg-conc-a", "Concurrent A"))
            t2 = threading.Thread(target=worker, args=("msg-conc-b", "Concurrent B"))
            t1.start()
            t2.start()
            t1.join(timeout=5.0)
            t2.join(timeout=5.0)

        self.assertEqual(errors, [])
        self.assertEqual(len(results), 2)
        self.assertNotEqual(results[0]["id"], results[1]["id"])
        lock_names = {p.name for p in self.ctx.home.locks.iterdir()}
        self.assertNotIn("quick-create.lock", lock_names)
        sharded = {name for name in lock_names if name.startswith("quick-create-")}
        self.assertEqual(len(sharded), 2)

    def _seed_agy_conversation(self, cid: str, workspace_paths: list[str], rows: list[dict]) -> Path:
        agy_db = self.ctx.agy_dir / "conversation_summaries.db"
        agy_db.parent.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(str(agy_db))
        con.execute(
            "CREATE TABLE IF NOT EXISTS conversation_summaries "
            "(conversation_id TEXT PRIMARY KEY, workspace_uris TEXT, parent_conversation_id TEXT)"
        )
        con.execute(
            "INSERT OR REPLACE INTO conversation_summaries VALUES (?, ?, ?)",
            (cid, json.dumps([f"file://{p}" for p in workspace_paths]), ""),
        )
        con.commit()
        con.close()
        tr = self.ctx.agy_dir / "brain" / cid / ".system_generated" / "logs" / "transcript.jsonl"
        _write_jsonl(tr, rows)
        return tr

    def test_strict_kind_and_cwd_isolation_never_binds_unrelated_agy_or_other_sessions(self) -> None:
        svc = QuickSessions(self.ctx)
        other_repo = self.root / "other-repo"
        other_repo.mkdir()

        # Repro of #427: a pi QuickSession whose cwd appears inside an unrelated agy worker's transcript output.
        r_pi = svc.create(text="hi", kind="pi")
        qid_pi = r_pi["id"]
        qf_pi = self.ctx.home.quick_session(qid_pi)

        other_agy_cid = "320e1a60-3ae7-41de-a902-0732ac5c0810"
        other_agy_tr = self._seed_agy_conversation(
            other_agy_cid,
            [str(other_repo)],
            [
                {"type": "USER_INPUT", "created_at": "2026-11-29T09:00:00Z", "content": f"Check quick list showing {qf_pi.work}"},
                {"type": "PLANNER_RESPONSE", "status": "DONE", "step_index": 1, "created_at": "2026-11-29T09:00:02Z",
                 "content": f"SECRET WORKER OUTPUT mentioning {qf_pi.work}", "model": "gemini-4-neon"},
            ],
        )
        # Also seed an unrelated Claude, Codex, and pi session for other_repo.
        _write_jsonl(self.ctx.agents.claude_projects / claude_folder(other_repo) / "other-cl.jsonl", [
            {"type": "user", "timestamp": "2026-11-29T09:00:00Z", "cwd": str(other_repo), "message": {"role": "user", "content": "other claude"}},
        ])
        _write_jsonl(self.ctx.agents.codex_sessions / "2026" / "11" / "29" / "rollout-other-cx.jsonl", [
            {"type": "session_meta", "timestamp": "2026-11-29T09:00:00Z", "payload": {"id": "other-cx", "cwd": str(other_repo)}},
        ])
        _write_jsonl(self.ctx.agents.pi_sessions / pi_folder(other_repo) / "2026-11-29T09-00-00-000Z_other-pi.jsonl", [
            {"type": "session", "version": 3, "id": "other-pi", "timestamp": "2026-11-29T09:00:00Z", "cwd": str(other_repo)},
            {"type": "message", "id": "m1", "timestamp": "2026-11-29T09:00:01Z",
             "message": {"role": "assistant", "content": [{"type": "text", "text": "OTHER PI REPLY"}]}},
        ])

        # 1. Before pi writes its own session: MUST return agent_session=None and fallback to prompts.jsonl.
        self.assertIsNone(svc.resolve_agent_session(read_session(qf_pi), persist=True))
        shown_empty = svc.show(qid_pi)
        self.assertNotIn("agent_session", shown_empty)
        turns_empty = svc.session_turns(qid_pi)
        self.assertEqual(turns_empty["kind"], "pi")
        self.assertEqual([it["text"] for it in turns_empty["items"]], ["hi"])
        self.assertNotIn("SECRET WORKER OUTPUT", json.dumps(turns_empty))
        self.assertNotIn("OTHER PI REPLY", json.dumps(turns_empty))

        # 2. Same for an agy QuickSession whose cwd is merely mentioned in another agy worker's transcript:
        #    MUST NOT fall back to substring match or global recent agy conversation!
        r_agy = svc.create(text="hello agy", kind="agy")
        qf_agy = self.ctx.home.quick_session(r_agy["id"])
        self._seed_agy_conversation(
            "aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee",
            [str(other_repo)],
            [
                {"type": "USER_INPUT", "created_at": "2026-11-29T09:00:00Z", "content": f"Debugging {qf_agy.work}"},
                {"type": "PLANNER_RESPONSE", "status": "DONE", "step_index": 1, "created_at": "2026-11-29T09:00:01Z",
                 "content": "UNRELATED AGY REPLY"},
            ],
        )
        self.assertIsNone(svc.resolve_agent_session(read_session(qf_agy), persist=True))
        turns_agy_empty = svc.session_turns(r_agy["id"])
        self.assertEqual([it["text"] for it in turns_agy_empty["items"]], ["hello agy"])

        # 3. Unknown engine kind must NEVER cross-discover claude/codex/agy/pi sessions even in the same cwd.
        r_unknown = svc.create(text="hello gemini", kind="gemini")
        qf_unk = self.ctx.home.quick_session(r_unknown["id"])
        _write_jsonl(self.ctx.agents.claude_projects / claude_folder(qf_unk.work) / "cl-same-dir.jsonl", [
            {"type": "user", "timestamp": "2026-11-29T09:00:00Z", "cwd": str(qf_unk.work), "message": {"role": "user", "content": "wrong engine"}},
        ])
        self.assertIsNone(svc.resolve_agent_session(read_session(qf_unk), persist=True))

        # 4. Claude folder collision guard: if a file in claude_folder has a mismatched first_cwd, reject it.
        r_cl = svc.create(text="hello claude", kind="claude")
        qf_cl = self.ctx.home.quick_session(r_cl["id"])
        _write_jsonl(self.ctx.agents.claude_projects / claude_folder(qf_cl.work) / "collided-cl.jsonl", [
            {"type": "user", "timestamp": "2026-11-29T09:00:00Z", "cwd": str(other_repo), "message": {"role": "user", "content": "wrong cwd"}},
        ])
        self.assertIsNone(svc.resolve_agent_session(read_session(qf_cl), persist=True))

        # 5. Codex cross-cwd guard: other_repo codex session must not bind.
        r_cx = svc.create(text="hello codex", kind="codex")
        qf_cx = self.ctx.home.quick_session(r_cx["id"])
        self.assertIsNone(svc.resolve_agent_session(read_session(qf_cx), persist=True))

        # 6. Hook cross-kind / cross-cwd pollution guard: handle_session_start & handle_turn_hook reject wrong kind/path.
        svc.handle_session_start(qid_pi, transcript_path=str(other_agy_tr), session_id=other_agy_cid)
        self.assertIsNone(read_session(qf_pi)["agent_session"])
        svc.handle_turn_hook(qid_pi, event="Stop", transcript_path=str(other_agy_tr), session_id=other_agy_cid)
        self.assertIsNone(read_session(qf_pi)["agent_session"])

    def test_polluted_persisted_agent_session_is_discarded_and_rediscovered_for_pi_and_others(self) -> None:
        svc = QuickSessions(self.ctx)
        other_repo = self.root / "other-dudu-app"
        other_repo.mkdir()
        other_agy_cid = "320e1a60-3ae7-41de-a902-0732ac5c0810"
        other_agy_tr = self._seed_agy_conversation(
            other_agy_cid,
            [str(other_repo)],
            [
                {"type": "USER_INPUT", "created_at": "2026-11-29T08:00:00Z", "content": "Rebuild daemon"},
                {"type": "PLANNER_RESPONSE", "status": "DONE", "step_index": 1, "created_at": "2026-11-29T08:00:05Z",
                 "content": "Daemon rebuilt on 7341", "model": "gemini-4-neon", "input_tokens": 5000, "output_tokens": 200},
            ],
        )

        # Create a pi QuickSession and corrupt its session.json with the unrelated agy agent_session.
        r_pi = svc.create(text="hi", kind="pi")
        qid_pi = r_pi["id"]
        qf_pi = self.ctx.home.quick_session(qid_pi)
        polluted = {"kind": "agy", "id": other_agy_cid, "path": str(other_agy_tr)}
        change_session(qf_pi, lambda cur: {**(cur or {}), "agent_session": polluted})

        # While pi's own transcript does not exist yet:
        # - ls & state MUST NOT expose the polluted agy agent_session
        ls_before = {row["id"]: row for row in svc.ls()}
        self.assertNotIn("agent_session", ls_before[qid_pi])
        st_before = {row["id"]: row for row in state_view.dash_state(ctx=self.ctx)["quick_sessions"]}
        self.assertNotIn("agent_session", st_before[qid_pi])

        # - token_analytics MUST NOT attribute the polluted agy worker's tokens to __no_workspace__
        tok_before = token_analytics(self.ctx)
        no_ws_proj = tok_before["projects"].get(NO_WORKSPACE_SLUG)
        if no_ws_proj is not None:
            self.assertEqual(no_ws_proj["ranges"]["today"]["kpi"]["total_tokens"], 0)

        # - show MUST discard polluted agent_session and clear it on disk
        shown_cleared = svc.show(qid_pi)
        self.assertNotIn("agent_session", shown_cleared)
        self.assertIsNone(read_session(qf_pi)["agent_session"])

        # Now re-pollute session.json AND create the real pi transcript under pi_sessions/<pi_folder(cwd)>/
        change_session(qf_pi, lambda cur: {**(cur or {}), "agent_session": polluted})
        pi_sid = "01a2263a-ecec-727c-a073-efc72e0622dc"
        pi_file = self.ctx.agents.pi_sessions / pi_folder(qf_pi.work) / f"2026-11-29T07-35-25-677Z_{pi_sid}.jsonl"
        _write_jsonl(pi_file, [
            {"type": "session", "version": 3, "id": pi_sid, "timestamp": "2026-11-29T07:35:25.677Z", "cwd": str(qf_pi.work)},
            {"type": "message", "id": "u1", "timestamp": "2026-11-29T07:35:25.820Z",
             "message": {"role": "user", "content": [{"type": "text", "text": f"[No Workspace Sandbox] {qf_pi.work}\n\nhi"}]}},
            {"type": "message", "id": "a1", "timestamp": "2026-11-29T07:35:28.000Z",
             "message": {
                 "role": "assistant",
                 "content": [
                     {"type": "thinking", "thinking": "The user sent a greeting."},
                     {"type": "text", "text": "Hi — what do you want to work on?"},
                 ],
                 "usage": {"input": 16602, "cacheRead": 128, "cacheWrite": 0, "output": 41},
             }},
        ])

        # show MUST discard polluted agy session, rediscover pi session, persist it, and report context_tokens
        shown_healed = svc.show(qid_pi)
        self.assertEqual(shown_healed["agent_session"]["kind"], "pi")
        self.assertEqual(shown_healed["agent_session"]["id"], pi_sid)
        self.assertEqual(shown_healed["context_tokens"], 16730)
        persisted = read_session(qf_pi)
        assert persisted is not None
        self.assertEqual(persisted["agent_session"]["kind"], "pi")
        self.assertEqual(persisted["agent_session"]["id"], pi_sid)

        # session_turns MUST read the real pi transcript (user, thinking, text) and clear pending prompt
        turns_pi = svc.session_turns(qid_pi)
        self.assertEqual(turns_pi["kind"], "pi")
        self.assertEqual(turns_pi["id"], pi_sid)
        self.assertEqual([it["type"] for it in turns_pi["items"]], ["user", "thinking", "text"])
        self.assertEqual(turns_pi["items"][-1]["text"], "Hi — what do you want to work on?")
        self.assertEqual(turns_pi["prompts_pending"], [])

        # Same-kind but wrong-cwd persisted session MUST also be discarded (tested for agy & pi)
        r_agy = svc.create(text="my agy", kind="agy")
        qf_agy = self.ctx.home.quick_session(r_agy["id"])
        change_session(qf_agy, lambda cur: {**(cur or {}), "agent_session": polluted})
        shown_agy = svc.show(r_agy["id"])
        self.assertNotIn("agent_session", shown_agy)
        self.assertIsNone(read_session(qf_agy)["agent_session"])
        # Hibernated send MUST NOT pass wrong-cwd agy cid to `--resume`!
        self.hc.kill(r_agy["terminal"])
        change_session(qf_agy, lambda cur: {**(cur or {}), "agent_session": polluted})
        sent_agy = svc.send(r_agy["id"], "Follow up")
        self.assertNotIn("--resume", self.hc.terminals[sent_agy["terminal"]]["argv"])
        self.assertNotIn(other_agy_cid, self.hc.terminals[sent_agy["terminal"]]["argv"])

        # Symlink realpath cwd matching works for pi discovery
        r_sym = svc.create(text="symlink pi", kind="pi")
        qf_sym = self.ctx.home.quick_session(r_sym["id"])
        sym_alias = self.root / "quick-work-symlink"
        os.symlink(qf_sym.work, sym_alias)
        sym_sid = "01a2263a-1111-7222-a333-444444444444"
        sym_file = self.ctx.agents.pi_sessions / pi_folder(sym_alias) / f"2026-11-29T07-40-00-000Z_{sym_sid}.jsonl"
        _write_jsonl(sym_file, [
            {"type": "session", "version": 3, "id": sym_sid, "timestamp": "2026-11-29T07:40:00Z", "cwd": str(sym_alias)},
            {"type": "message", "id": "a1", "timestamp": "2026-11-29T07:40:01Z",
             "message": {"role": "assistant", "content": [{"type": "text", "text": "Matched via realpath"}]}},
        ])
        turns_sym = svc.session_turns(r_sym["id"])
        self.assertEqual(turns_sym["kind"], "pi")
        self.assertEqual(turns_sym["id"], sym_sid)
        self.assertEqual(turns_sym["items"][-1]["text"], "Matched via realpath")

    @staticmethod
    def _utc_iso(epoch_s: float) -> str:
        return datetime.datetime.fromtimestamp(epoch_s, tz=datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")

    def test_pending_prompts_keeps_fresh_inflight_prompt_until_transcript_lands(self) -> None:
        svc = QuickSessions(self.ctx)
        created = svc.create(text="Synthetic opening prompt", kind="claude")
        qid = created["id"]
        qf = self.ctx.home.quick_session(qid)
        term = created["terminal"]

        t0 = self.clk.time()
        cl_file = self.ctx.agents.claude_projects / claude_folder(qf.work) / "cl-inflight.jsonl"
        rows = [
            {"type": "user", "timestamp": self._utc_iso(t0), "cwd": str(qf.work), "sessionId": "cl-inflight",
             "message": {"role": "user", "content": "Synthetic opening prompt"}},
            {"type": "assistant", "timestamp": self._utc_iso(t0 + 2),
             "message": {"role": "assistant", "content": [{"type": "text", "text": "Synthetic initial reply"}]}},
        ]
        _write_jsonl(cl_file, rows)

        # Send a follow-up while terminal momentarily still reports idle (normal in-flight flush lag).
        self.clk.advance(10)
        svc.send(qid, "Synthetic follow-up", msg_id="m-inflight-1")
        self.hc.terminals[term]["status"] = {"state": "idle"}

        # Within grace window (5s < PENDING_PROMPT_IDLE_GRACE_MS), prompt MUST stay pending.
        self.clk.advance(5)
        turns_soon = svc.session_turns(qid)
        self.assertEqual([p["text"] for p in turns_soon["prompts_pending"]], ["Synthetic follow-up"])

        # While terminal is actively working (e.g. long step-1 tool call), prompt stays pending past idle grace.
        self.hc.terminals[term]["status"] = {"state": "working"}
        self.clk.advance((PENDING_PROMPT_IDLE_GRACE_MS / 1000.0) + 30)
        turns_working = svc.session_turns(qid)
        self.assertEqual([p["text"] for p in turns_working["prompts_pending"]], ["Synthetic follow-up"])

        # Once transcript flushes the user turn, prompt clears immediately.
        rows.append({
            "type": "user",
            "timestamp": self._utc_iso(self.clk.time()),
            "cwd": str(qf.work),
            "sessionId": "cl-inflight",
            "message": {"role": "user", "content": "Synthetic follow-up"},
        })
        _write_jsonl(cl_file, rows)
        turns_landed = svc.session_turns(qid)
        self.assertEqual(turns_landed["prompts_pending"], [])

    def test_pending_prompts_expires_swallowed_prompt_when_transcript_progresses(self) -> None:
        svc = QuickSessions(self.ctx)
        created = svc.create(text="Install synthetic package", kind="agy")
        qid = created["id"]
        qf = self.ctx.home.quick_session(qid)
        term = created["terminal"]

        t0 = self.clk.time()
        agy_cid = "22222222-3333-4444-8555-666666666666"
        agy_rows = [
            {"type": "USER_INPUT", "created_at": self._utc_iso(t0), "content": "Install synthetic package"},
            {
                "type": "PLANNER_RESPONSE",
                "status": "DONE",
                "step_index": 1,
                "created_at": self._utc_iso(t0 + 2),
                "content": "",
                "tool_calls": [
                    {
                        "id": "call-ask-1",
                        "name": "ask_question",
                        "arguments": json.dumps({
                            "questions": [{"header": "Variant", "question": "Pick one", "options": ["alpha", "beta"]}],
                        }),
                    }
                ],
                "model": "gemini-4-neon",
            },
        ]
        agy_tr = self._seed_agy_conversation(agy_cid, [str(qf.work)], agy_rows)

        # Terminal is blocked on TUI question menu; user sends a follow-up that TUI swallows (never hits transcript).
        self.hc.terminals[term]["status"] = {"state": "blocked"}
        self.clk.advance(10)
        svc.send(qid, "Are you stuck?", msg_id="m-swallowed-1")

        # Immediately after send (no newer transcript turn yet), prompt is still pending.
        self.clk.advance(2)
        turns_before = svc.session_turns(qid)
        self.assertEqual([p["text"] for p in turns_before["prompts_pending"]], ["Are you stuck?"])

        # User answers the TUI menu and agent produces a later assistant reply (at T+22s > T+10s).
        self.clk.advance(10)
        reply_ts = self._utc_iso(self.clk.time())
        agy_rows.append({
            "type": "PLANNER_RESPONSE",
            "status": "DONE",
            "step_index": 2,
            "created_at": reply_ts,
            "content": "Installed synthetic alpha package.",
            "model": "gemini-4-neon",
        })
        _write_jsonl(agy_tr, agy_rows)
        self.hc.terminals[term]["status"] = {"state": "idle"}

        # Even well inside the idle grace window (only 13s since swallowed send), newer reply clears it immediately.
        self.clk.advance(1)
        turns_after_reply = svc.session_turns(qid)
        self.assertEqual(turns_after_reply["prompts_pending"], [])

        # Sending a brand-new follow-up after that keeps ONLY the fresh prompt pending, never reviving the swallowed one.
        self.clk.advance(2)
        svc.send(qid, "Run synthetic smoke check", msg_id="m-fresh-2")
        self.clk.advance(3)
        turns_mixed = svc.session_turns(qid)
        self.assertEqual([p["text"] for p in turns_mixed["prompts_pending"]], ["Run synthetic smoke check"])

        # A subsequent new USER_INPUT with different text also supersedes an earlier swallowed prompt.
        self.clk.advance(5)
        agy_rows.append({
            "type": "USER_INPUT",
            "created_at": self._utc_iso(self.clk.time()),
            "content": "Different subsequent question",
        })
        _write_jsonl(agy_tr, agy_rows)
        self.assertEqual(svc.session_turns(qid)["prompts_pending"], [])

    def test_pending_prompts_expires_when_idle_past_grace_period(self) -> None:
        svc = QuickSessions(self.ctx)
        created = svc.create(text="Initial synthetic query", kind="claude")
        qid = created["id"]
        qf = self.ctx.home.quick_session(qid)
        term = created["terminal"]

        t0 = self.clk.time()
        cl_file = self.ctx.agents.claude_projects / claude_folder(qf.work) / "cl-idle-grace.jsonl"
        _write_jsonl(cl_file, [
            {"type": "user", "timestamp": self._utc_iso(t0), "cwd": str(qf.work), "sessionId": "cl-idle-grace",
             "message": {"role": "user", "content": "Initial synthetic query"}},
            {"type": "assistant", "timestamp": self._utc_iso(t0 + 2),
             "message": {"role": "assistant", "content": [{"type": "text", "text": "Initial synthetic answer"}]}},
        ])

        self.clk.advance(10)
        svc.send(qid, "Swallowed while idle", msg_id="m-idle-1")
        self.hc.terminals[term]["status"] = {"state": "idle"}

        grace_s = PENDING_PROMPT_IDLE_GRACE_MS / 1000.0
        # Just before grace period expires: still pending.
        self.clk.advance(grace_s - 1.0)
        self.assertEqual(
            [p["text"] for p in svc.session_turns(qid)["prompts_pending"]],
            ["Swallowed while idle"],
        )

        # At grace period boundary while terminal is idle: converges to empty without mutating prompts.jsonl.
        self.clk.advance(1.0)
        self.assertEqual(svc.session_turns(qid)["prompts_pending"], [])
        self.assertEqual(
            [p.get("msg_id") for p in read_prompts(qf)],
            ["", "m-idle-1"],
        )

        # Also converges when terminal reports `done`.
        self.hc.terminals[term]["status"] = {"state": "done"}
        self.assertEqual(svc.session_turns(qid)["prompts_pending"], [])

    def test_pending_prompts_clears_when_terminal_not_live(self) -> None:
        svc = QuickSessions(self.ctx)
        created = svc.create(text="Opening synthetic task", kind="claude")
        qid = created["id"]
        qf = self.ctx.home.quick_session(qid)
        term = created["terminal"]

        t0 = self.clk.time()
        cl_file = self.ctx.agents.claude_projects / claude_folder(qf.work) / "cl-exit.jsonl"
        _write_jsonl(cl_file, [
            {"type": "user", "timestamp": self._utc_iso(t0), "cwd": str(qf.work), "sessionId": "cl-exit",
             "message": {"role": "user", "content": "Opening synthetic task"}},
            {"type": "assistant", "timestamp": self._utc_iso(t0 + 1),
             "message": {"role": "assistant", "content": [{"type": "text", "text": "Done"}]}},
        ])

        self.clk.advance(5)
        svc.send(qid, "Sent right before exit", msg_id="m-before-exit")
        self.clk.advance(2)
        self.assertEqual(
            [p["text"] for p in svc.session_turns(qid)["prompts_pending"]],
            ["Sent right before exit"],
        )

        # 1. Terminal exits (non-live): clears immediately even within grace period.
        self.hc.kill(term)
        self.assertEqual(svc.session_turns(qid)["prompts_pending"], [])

        # 2. Session stopped with close=True (terminal cleared): stays empty.
        svc.stop(qid, close=True)
        self.assertEqual(svc.session_turns(qid)["prompts_pending"], [])

        # 3. Re-send (auto-resumes new live terminal), then archive: clears immediately.
        svc.send(qid, "Sent before archive", msg_id="m-before-archive")
        self.clk.advance(2)
        self.assertEqual(
            [p["text"] for p in svc.session_turns(qid)["prompts_pending"]],
            ["Sent before archive"],
        )
        svc.archive(qid)
        self.assertEqual(svc.session_turns(qid)["prompts_pending"], [])

        # 4. Transient hc outage (probe_state == unknown) does NOT falsely drop a fresh working prompt.
        svc.restore(qid)
        resumed2 = svc.send(qid, "Fresh during hc hiccup", msg_id="m-hiccup")
        self.assertTrue(resumed2["terminal"])
        self.clk.advance(2)
        self.hc.server_running = False
        try:
            self.assertEqual(
                [p["text"] for p in svc.session_turns(qid)["prompts_pending"]],
                ["Fresh during hc hiccup"],
            )
        finally:
            self.hc.server_running = True

    def test_pending_prompts_matches_attachments_and_omits_on_earlier_pages(self) -> None:
        svc = QuickSessions(self.ctx)
        att_src = self.root / "synthetic-note.txt"
        att_src.write_text("synthetic attachment body", encoding="utf-8")
        created = svc.create(text="Inspect synthetic note", kind="claude", attachments=[att_src])
        qid = created["id"]
        qf = self.ctx.home.quick_session(qid)
        att_copied = qf.attachments / "synthetic-note.txt"

        t0 = self.clk.time()
        cl_file = self.ctx.agents.claude_projects / claude_folder(qf.work) / "cl-att.jsonl"
        _write_jsonl(cl_file, [
            {"type": "user", "timestamp": self._utc_iso(t0), "cwd": str(qf.work), "sessionId": "cl-att",
             "message": {"role": "user", "content": f"Inspect synthetic note\n\n[Attachments]\n- {att_copied}"}},
            {"type": "assistant", "timestamp": self._utc_iso(t0 + 1),
             "message": {"role": "assistant", "content": [{"type": "text", "text": "Reviewed note"}]}},
        ])
        turns_att = svc.session_turns(qid)
        self.assertEqual(turns_att["prompts_pending"], [])

        # Older history pages (`before=...`) must never surface recent pending prompts.
        self.clk.advance(5)
        svc.send(qid, "Fresh tail prompt", msg_id="m-tail-page")
        self.clk.advance(1)
        tail = svc.session_turns(qid)
        self.assertEqual([p["text"] for p in tail["prompts_pending"]], ["Fresh tail prompt"])
        earlier_page = svc.session_turns(qid, before=tail["offset"])
        self.assertEqual(earlier_page["prompts_pending"], [])

    def test_agy_quick_turns_prefers_transcript_full_and_preserves_long_markdown_reply(self) -> None:
        svc = QuickSessions(self.ctx)

        # Build a 35KB+ Markdown design document reply with tables and file links (> old 20k BODY_MAX).
        sections = [
            "# PM + Review 数据飞轮设计稿\n",
            "| 模块 | 文件链接 | 说明 |",
            "| --- | --- | --- |",
        ]
        for idx in range(180):
            sections.append(
                f"| M{idx:03d} | [test_layers_{idx:03d}.py](file:///opt/repo/pmlib/test_layers_{idx:03d}.py#L1-L40) "
                f"| 第 {idx:03d} 项验证规则：保留完整 Markdown 表格与链接，不得在正文中间腰斩。 |"
            )
        sections.append("\n## 尾声\n完整收尾标记：END_OF_LONG_MARKDOWN_REPLY")
        full_reply = "\n".join(sections)
        self.assertGreater(len(full_reply.encode("utf-8")), 30_000)
        self.assertGreater(len(full_reply), 22_000)

        truncated_reply = (
            full_reply[:400]
            + "\n<truncated 3075 bytes>\n"
            + full_reply[-200:]
        )

        # 1. Fresh agy discovery must prefer transcript_full.jsonl over compact transcript.jsonl.
        r1 = svc.create(text="设计数据飞轮", kind="agy")
        qid1 = r1["id"]
        qf1 = self.ctx.home.quick_session(qid1)
        cid1 = "aaaaaaaa-1111-4222-8333-444444444441"
        compact1 = self._seed_agy_conversation(
            cid1,
            [str(qf1.work)],
            [
                {"type": "USER_INPUT", "created_at": "2026-12-07T09:00:00Z", "content": "设计数据飞轮"},
                {"type": "PLANNER_RESPONSE", "status": "DONE", "step_index": 1, "created_at": "2026-12-07T09:00:05Z",
                 "content": truncated_reply, "model": "gemini-4-carbon-high"},
            ],
        )
        full1 = compact1.with_name("transcript_full.jsonl")
        _write_jsonl(full1, [
            {"type": "USER_INPUT", "created_at": "2026-12-07T09:00:00Z", "content": "设计数据飞轮"},
            {"type": "PLANNER_RESPONSE", "status": "DONE", "step_index": 1, "created_at": "2026-12-07T09:00:05Z",
             "content": full_reply, "model": "gemini-4-carbon-high"},
        ])

        turns1 = svc.session_turns(qid1)
        self.assertEqual(turns1["kind"], "agy")
        text_items1 = [it["text"] for it in turns1["items"] if it.get("type") == "text"]
        self.assertEqual(len(text_items1), 1)
        self.assertEqual(text_items1[0], full_reply)
        self.assertNotIn("<truncated", text_items1[0])
        self.assertIn("END_OF_LONG_MARKDOWN_REPLY", text_items1[0])
        self.assertTrue(read_session(qf1)["agent_session"]["path"].endswith("transcript_full.jsonl"))

        # 2. Legacy persisted agent_session pointing to compact transcript.jsonl auto-upgrades to transcript_full.jsonl.
        r2 = svc.create(text="历史会话复查", kind="agy")
        qid2 = r2["id"]
        qf2 = self.ctx.home.quick_session(qid2)
        cid2 = "aaaaaaaa-1111-4222-8333-444444444442"
        compact2 = self._seed_agy_conversation(
            cid2,
            [str(qf2.work)],
            [
                {"type": "USER_INPUT", "created_at": "2026-12-07T09:01:00Z", "content": "历史会话复查"},
                {"type": "PLANNER_RESPONSE", "status": "DONE", "step_index": 1, "created_at": "2026-12-07T09:01:05Z",
                 "content": truncated_reply, "model": "gemini-4-carbon-high"},
            ],
        )
        full2 = compact2.with_name("transcript_full.jsonl")
        _write_jsonl(full2, [
            {"type": "USER_INPUT", "created_at": "2026-12-07T09:01:00Z", "content": "历史会话复查"},
            {"type": "PLANNER_RESPONSE", "status": "DONE", "step_index": 1, "created_at": "2026-12-07T09:01:05Z",
             "content": full_reply, "model": "gemini-4-carbon-high"},
        ])
        change_session(
            qf2,
            lambda cur: {**(cur or {}), "agent_session": {"kind": "agy", "id": cid2, "path": str(compact2)}},
        )

        # Read-only mode still reads transcript_full.jsonl without mutating session.json.
        turns2_ro = svc.session_turns(qid2, read_only=True)
        self.assertEqual([it["text"] for it in turns2_ro["items"] if it.get("type") == "text"], [full_reply])
        self.assertTrue(read_session(qf2)["agent_session"]["path"].endswith("transcript.jsonl"))

        # Writable mode returns full reply and self-heals session.json to transcript_full.jsonl.
        turns2_rw = svc.session_turns(qid2, read_only=False)
        self.assertEqual([it["text"] for it in turns2_rw["items"] if it.get("type") == "text"], [full_reply])
        self.assertTrue(read_session(qf2)["agent_session"]["path"].endswith("transcript_full.jsonl"))

        # 3. Empty 0-byte transcript_full.jsonl safely falls back to non-empty transcript.jsonl.
        r3 = svc.create(text="降级兜底测试", kind="agy")
        qid3 = r3["id"]
        qf3 = self.ctx.home.quick_session(qid3)
        cid3 = "aaaaaaaa-1111-4222-8333-444444444443"
        compact3 = self._seed_agy_conversation(
            cid3,
            [str(qf3.work)],
            [
                {"type": "USER_INPUT", "created_at": "2026-12-07T09:02:00Z", "content": "降级兜底测试"},
                {"type": "PLANNER_RESPONSE", "status": "DONE", "step_index": 1, "created_at": "2026-12-07T09:02:05Z",
                 "content": "compact fallback ok", "model": "gemini-4-carbon-high"},
            ],
        )
        compact3.with_name("transcript_full.jsonl").write_text("", encoding="utf-8")
        turns3 = svc.session_turns(qid3)
        self.assertEqual([it["text"] for it in turns3["items"] if it.get("type") == "text"], ["compact fallback ok"])

        # 4. Claude quick session also preserves 30KB+ Markdown reply intact (no premature 20k truncation).
        r_cl = svc.create(text="写长设计稿", kind="claude")
        qf_cl = self.ctx.home.quick_session(r_cl["id"])
        cl_tr = self.ctx.agents.claude_projects / claude_folder(qf_cl.work) / "cl-long-md.jsonl"
        _write_jsonl(cl_tr, [
            {"type": "user", "timestamp": "2026-12-07T09:03:00Z", "cwd": str(qf_cl.work),
             "message": {"role": "user", "content": "写长设计稿"}},
            {"type": "assistant", "timestamp": "2026-12-07T09:03:05Z", "cwd": str(qf_cl.work),
             "message": {"role": "assistant", "content": [{"type": "text", "text": full_reply}]}},
        ])
        turns_cl = svc.session_turns(r_cl["id"])
        self.assertEqual([it["text"] for it in turns_cl["items"] if it.get("type") == "text"], [full_reply])


AGY_ACTUAL_TRUST = """\
Accessing workspace: /project-a/task-1

Do you trust the contents of this project?

> Yes, I trust this folder
  No, exit
"""

AGY_BOXED_TRUST = """\
╭────────────────────────────────────────────────────────────────────╮
│ Accessing workspace: /project-a/task-1                             │
│                                                                    │
│ Do you trust the contents of this project?                         │
│                                                                    │
│ > Yes, I trust this folder                                         │
│   No, exit                                                         │
│                                                                    │
│ Enter to confirm · Esc to cancel                                   │
╰────────────────────────────────────────────────────────────────────╯
"""

CLAUDE_QUICK_TRUST = """\
 Accessing workspace:

 /Users/alice/.dudu/quick/q-20261129-da04/work

 Quick safety check: Is this a project you created or one you trust?

 ❯ No, exit
   Yes, I trust this folder

 Enter to confirm · Esc to cancel
"""

CODEX_QUICK_TRUST = """\
> You are in ~/.dudu/quick/q-20261129-da04/work

  Do you trust the contents of this directory?

› 1. Yes, continue
  2. No, quit
"""


class _TrustPromptHc(FakeHc):
    """FakeHc that renders a folder-trust dialog on newly spawned (or configured) terminals until the
    expected confirmation keys are pressed, then transitions through optional boot frames to ready.
    Asserts no message is ever typed while a trust dialog is active."""

    def __init__(
        self,
        *,
        trust_screen: str,
        expected_keys: list[str],
        post_confirm_frames: list[tuple[dict | None, str]],
        initial_status: dict | None = None,
        clock: FakeClock | None = None,
    ) -> None:
        super().__init__(clock=clock)
        self.trust_screen = trust_screen
        self.expected_keys = list(expected_keys)
        self.post_confirm_frames = list(post_confirm_frames)
        self.initial_status = initial_status
        self.confirmed_terms: set[str] = set()
        self.post_idx: dict[str, int] = {}
        self.send_during_trust: list[tuple[str, str]] = []
        self.send_attempts: list[tuple[str, int, str]] = []
        self.sleep_ticks = 0

    def arm_trust(self, term: str) -> None:
        row = self.terminals[term]
        assert isinstance(row, dict)
        row["status"] = self.initial_status
        row["screen"] = self.trust_screen.replace("/project-a/task-1", row["cwd"])
        self.confirmed_terms.discard(term)
        self.post_idx.pop(term, None)

    def run(self, argv, **kw):
        row = super().run(argv, **kw)
        addr = row["address"]
        self.arm_trust(addr)
        return dict(self.terminals[addr])

    def advance_tick(self) -> None:
        self.sleep_ticks += 1
        for term in list(self.confirmed_terms):
            idx = self.post_idx.get(term, 0)
            frames = self.post_confirm_frames
            status, screen = frames[min(idx, len(frames) - 1)]
            row = self.terminals[term]
            assert isinstance(row, dict)
            row["status"] = status
            row["screen"] = screen
            self.post_idx[term] = idx + 1

    def keys(self, term: str, *keys: str, errors: bool = False):
        res = super().keys(term, *keys, errors=errors)
        if list(keys) == self.expected_keys and term in self.terminals:
            self.confirmed_terms.add(term)
            self.post_idx[term] = 0
        return res

    def send(self, term: str, text: str, *, if_state=None, timeout: float = 180, errors: bool = False):
        row = self.terminals.get(term)
        if isinstance(row, dict) and term not in self.confirmed_terms:
            self.send_during_trust.append((term, text))
        self.send_attempts.append((term, self.sleep_ticks, text))
        return super().send(term, text, if_state=if_state, timeout=timeout, errors=errors)


class QuickTrustPromptTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def _make_trust_ctx(
        self,
        name: str,
        *,
        trust_screen: str,
        expected_keys: list[str],
        post_confirm_frames: list[tuple[dict | None, str]],
        initial_status: dict | None = None,
    ):
        hc_ref: list[_TrustPromptHc] = []

        class _TickClock(FakeClock):
            def sleep(self, seconds: float) -> None:
                super().sleep(seconds)
                if hc_ref:
                    hc_ref[0].advance_tick()

        clk = _TickClock(datetime.datetime(2026, 11, 29, 9, 0, 0))
        hc = _TrustPromptHc(
            trust_screen=trust_screen,
            expected_keys=expected_keys,
            post_confirm_frames=post_confirm_frames,
            initial_status=initial_status,
            clock=clk,
        )
        hc_ref.append(hc)
        ctx = make_ctx(self.root / name, hc=hc, clock=clk, config={"lang": "en"})
        return ctx, hc

    def test_screen_trust_keys_matches_agy_claude_codex_and_boxed_dialogs(self) -> None:
        # Exact agy dialog reported on hc:t1vq
        self.assertEqual(trust_keys(AGY_ACTUAL_TRUST), ["enter"])
        self.assertEqual(known_prompt_action(AGY_ACTUAL_TRUST, allow_trust=True, trust_dir="/project-a/task-1"), ("trust", ["enter"]))
        self.assertEqual(known_prompt_action(AGY_ACTUAL_TRUST, allow_trust=False), (None, None))
        self.assertEqual(classify_stuck_screen(AGY_ACTUAL_TRUST)["kind"], "trust")

        # Boxed agy dialog with │ borders and footer hint
        self.assertEqual(trust_keys(AGY_BOXED_TRUST), ["enter"])
        self.assertEqual(known_prompt_action(AGY_BOXED_TRUST, allow_trust=True, trust_dir="/project-a/task-1"), ("trust", ["enter"]))
        self.assertEqual(classify_stuck_screen(AGY_BOXED_TRUST)["kind"], "trust")

        # agy dialog when cursor defaults to "No, exit"
        agy_no_selected = (
            "Accessing workspace: /Users/alice/.dudu/quick/q-20261129-da04/work\n"
            "Do you trust the contents of this project?\n"
            "  Yes, I trust this folder\n"
            "> No, exit\n"
        )
        self.assertEqual(trust_keys(agy_no_selected), ["up", "enter"])

        # Claude & Codex dialogs (bare and boxed)
        self.assertEqual(trust_keys(CLAUDE_QUICK_TRUST), ["down", "enter"])
        self.assertEqual(trust_keys(CODEX_QUICK_TRUST), ["enter"])
        boxed_claude = "\n".join(
            ["╭────────────────────────────────────────────────────────╮"]
            + [f"│ {ln:<54} │" for ln in CLAUDE_QUICK_TRUST.splitlines()]
            + ["╰────────────────────────────────────────────────────────╯"]
        )
        self.assertEqual(trust_keys(boxed_claude), ["down", "enter"])

        # Safety guard: boxed destructive permission prompt must NEVER auto-confirm
        boxed_rm = (
            "╭──────────────────────────────────────────╮\n"
            "│ Do you want to run `rm -rf ./work`?      │\n"
            "│ > Yes                                    │\n"
            "│   No                                     │\n"
            "╰──────────────────────────────────────────╯\n"
        )
        self.assertIsNone(trust_keys(boxed_rm))
        self.assertEqual(known_prompt_action(boxed_rm, allow_trust=True), (None, None))

    def test_owned_quick_work_trust_boundary_local_remote_and_untrusted(self) -> None:
        ctx = make_ctx(self.root / "boundary", hc=FakeHc(), clock=FakeClock())
        qf = ctx.home.quick_session("q-20261129-da04")
        qf.ensure()
        self.assertTrue(ctx.home.is_owned_quick_work(qf.work))
        self.assertTrue(is_trusted_dir(ctx, qf.work, term="t1"))

        # Remote quick sandbox path is trusted only for remote terminal addresses
        remote_work = "/home/dev/.dudu/quick/q-20261129-da04/work"
        self.assertFalse(is_trusted_dir(ctx, remote_work, term="t1"))
        self.assertTrue(is_trusted_dir(ctx, remote_work, term="dev/t1"))
        self.assertFalse(is_trusted_dir(ctx, "/home/dev/.dudu/quick/../etc/work", term="dev/t1"))
        self.assertFalse(is_trusted_dir(ctx, "/home/dev/other/repo", term="dev/t1"))

        # Local negative checks: arbitrary dirs, parent dir, subdir, invalid id, symlink escape
        outside = self.root / "evil" / ".dudu" / "quick" / "q-20261129-da04" / "work"
        outside.mkdir(parents=True)
        self.assertFalse(is_trusted_dir(ctx, outside, term="t1"))
        self.assertFalse(is_trusted_dir(ctx, qf.root, term="t1"))
        sub = qf.work / "nested"
        sub.mkdir()
        self.assertFalse(is_trusted_dir(ctx, sub, term="t1"))
        bad_id = ctx.home.quick / "not-a-quick" / "work"
        bad_id.mkdir(parents=True)
        self.assertFalse(is_trusted_dir(ctx, bad_id, term="t1"))
        sym_escape = ctx.home.quick / "q-20261129-beef"
        sym_escape.mkdir(parents=True)
        os.symlink(outside, sym_escape / "work")
        self.assertFalse(is_trusted_dir(ctx, sym_escape / "work", term="t1"))

    def test_quick_create_agy_auto_confirms_trust_prompt_sync_async_and_stateless(self) -> None:
        # 1. Sync create with agy showing exact trust dialog -> confirms with Enter, delivers opening message intact
        ctx_sync, hc_sync = self._make_trust_ctx(
            "agy-sync",
            trust_screen=AGY_ACTUAL_TRUST,
            expected_keys=["enter"],
            post_confirm_frames=[(None, "Loading workspace..."), ({"app": "agy", "state": "idle"}, "❯ ")],
            initial_status=None,
        )
        res_sync = QuickSessions(ctx_sync).create(text="Check memory usage", kind="agy", model="neon-medium")
        row_sync = hc_sync.terminals[res_sync["terminal"]]
        self.assertEqual(row_sync["keys"], [["enter"]])
        self.assertEqual(hc_sync.send_during_trust, [])
        self.assertEqual(len(row_sync["received"]), 1)
        self.assertIn("Check memory usage", row_sync["received"][0])

        # 2. Async create (iOS/Desktop `--async` path) with boxed agy trust dialog -> `_deliver-ready` receives `--trust`
        ctx_async, hc_async = self._make_trust_ctx(
            "agy-async",
            trust_screen=AGY_BOXED_TRUST,
            expected_keys=["enter"],
            post_confirm_frames=[(None, ""), ({"app": "agy", "state": "idle"}, "❯ ")],
            initial_status=None,
        )
        res_async = QuickSessions(ctx_async).create(
            text="Check disk usage", kind="agy", model="neon-medium", async_send=True,
        )
        self.assertEqual(res_async["status"], "queued")
        spawns = [s for s in ctx_async.procs.spawned if s["args"][:1] == ["_deliver-ready"]]
        self.assertEqual(len(spawns), 1)
        self.assertIn("--trust", spawns[0]["args"])
        self.assertIn(res_async["cwd"], spawns[0]["args"])
        cli.main(spawns[0]["args"], ctx=ctx_async)
        row_async = hc_async.terminals[res_async["terminal"]]
        self.assertEqual(row_async["keys"], [["enter"]])
        self.assertEqual(hc_async.send_during_trust, [])
        self.assertEqual(len(row_async["received"]), 1)
        self.assertIn("Check disk usage", row_async["received"][0])

        # 3. Stateless agy (status stays None throughout boot): waits >= 2 ticks after confirming trust before typing
        ctx_stateless, hc_stateless = self._make_trust_ctx(
            "agy-stateless",
            trust_screen=AGY_ACTUAL_TRUST,
            expected_keys=["enter"],
            post_confirm_frames=[(None, "Booting TUI..."), (None, "Ready > ")],
            initial_status=None,
        )
        res_sl = QuickSessions(ctx_stateless).create(text="Stateless opening prompt", kind="agy", model="neon-medium")
        row_sl = hc_stateless.terminals[res_sl["terminal"]]
        self.assertEqual(row_sl["keys"], [["enter"]])
        self.assertEqual(hc_stateless.send_during_trust, [])
        self.assertEqual(len(row_sl["received"]), 1)
        self.assertIn("Stateless opening prompt", row_sl["received"][0])
        # First tick confirmed trust (tick 1); stateless post-unblock guard holds off until at least tick 3
        self.assertGreaterEqual(hc_stateless.send_attempts[0][1], 3)

    def test_quick_create_claude_and_codex_auto_confirm_trust_without_duplicating_prompt(self) -> None:
        cases = [
            ("claude", "opus", CLAUDE_QUICK_TRUST, ["down", "enter"], {"app": "claude-code", "state": "working"}),
            ("codex", "gpt-5", CODEX_QUICK_TRUST, ["enter"], {"app": "codex", "state": "working"}),
        ]
        for kind, model, screen, keys, working_status in cases:
            # Sync launch (`takes_prompt=True`)
            ctx_s, hc_s = self._make_trust_ctx(
                f"{kind}-sync",
                trust_screen=screen,
                expected_keys=keys,
                post_confirm_frames=[(None, ""), (working_status, "Working...")],
                initial_status=None,
            )
            res_s = QuickSessions(ctx_s).create(text=f"Sync {kind} prompt", kind=kind, model=model)
            row_s = hc_s.terminals[res_s["terminal"]]
            self.assertEqual(row_s["keys"], [keys], f"{kind} sync must auto-confirm trust dialog")
            self.assertEqual(row_s.get("received", []), [], f"{kind} must not duplicate argv prompt via PTY send")

            # Async launch (`--async`) spawns `_deliver-ready` with empty pending file + `--trust`
            ctx_a, hc_a = self._make_trust_ctx(
                f"{kind}-async",
                trust_screen=screen,
                expected_keys=keys,
                post_confirm_frames=[(None, ""), (working_status, "Working...")],
                initial_status=None,
            )
            res_a = QuickSessions(ctx_a).create(text=f"Async {kind} prompt", kind=kind, model=model, async_send=True)
            spawns = [s for s in ctx_a.procs.spawned if s["args"][:1] == ["_deliver-ready"]]
            self.assertEqual(len(spawns), 1, f"{kind} async must spawn _deliver-ready trust watcher")
            self.assertIn("--trust", spawns[0]["args"])
            self.assertIn(res_a["cwd"], spawns[0]["args"])
            cli.main(spawns[0]["args"], ctx=ctx_a)
            row_a = hc_a.terminals[res_a["terminal"]]
            self.assertEqual(row_a["keys"], [keys], f"{kind} async must auto-confirm trust dialog")
            self.assertEqual(row_a.get("received", []), [], f"{kind} async must not duplicate argv prompt")

    def test_quick_wake_resume_and_live_send_auto_confirm_trust_prompt(self) -> None:
        # 1. Hibernated wake (`--resume`) encountering trust prompt for agy, claude, codex
        resume_cases = [
            ("agy", "carbon", "agy-cid-wake", AGY_ACTUAL_TRUST, ["enter"], {"app": "agy", "state": "idle"}),
            ("claude", "opus", "cl-sid-wake", CLAUDE_QUICK_TRUST, ["down", "enter"], {"app": "claude-code", "state": "idle"}),
            ("codex", "gpt-5", "cx-sid-wake", CODEX_QUICK_TRUST, ["enter"], {"app": "codex", "state": "idle"}),
        ]
        for kind, model, sid, screen, keys, idle_status in resume_cases:
            ctx, hc = self._make_trust_ctx(
                f"wake-{kind}",
                trust_screen=screen,
                expected_keys=keys,
                post_confirm_frames=[(None, ""), (idle_status, "❯ ")],
                initial_status=None,
            )
            svc = QuickSessions(ctx)
            created = svc.create(text=f"Init {kind}", kind=kind, model=model)
            qid = created["id"]
            svc.handle_turn_hook(qid, event="Stop", session_id=sid)
            hc.kill(created["terminal"])

            woke = svc.send(qid, f"Wake follow-up {kind}")
            self.assertTrue(woke["resumed"])
            row = hc.terminals[woke["terminal"]]
            self.assertEqual(row["keys"], [keys], f"{kind} wake must confirm trust dialog")
            self.assertEqual(hc.send_during_trust, [])
            self.assertEqual(len(row["received"]), 1)
            self.assertIn(f"Wake follow-up {kind}", row["received"][0])

        # 2. Live terminal still stuck on agy trust dialog when `send()` runs (both sync and async)
        ctx_live, hc_live = self._make_trust_ctx(
            "live-stuck",
            trust_screen=AGY_ACTUAL_TRUST,
            expected_keys=["enter"],
            post_confirm_frames=[(None, ""), ({"app": "agy", "state": "idle"}, "❯ ")],
            initial_status={"app": "agy", "state": "idle"},
        )
        svc_live = QuickSessions(ctx_live)
        created_live = svc_live.create(text="First msg", kind="agy", model="neon-medium")
        qid_live = created_live["id"]
        term_live = created_live["terminal"]
        # Re-arm trust dialog on the live terminal to simulate a session stuck at trust before follow-up send
        hc_live.arm_trust(term_live)
        hc_live.terminals[term_live]["keys"] = []
        hc_live.terminals[term_live]["received"] = []

        sent_sync = svc_live.send(qid_live, "Follow up while stuck sync")
        self.assertEqual(sent_sync["status"], "delivered")
        self.assertEqual(hc_live.terminals[term_live]["keys"], [["enter"]])
        self.assertEqual(hc_live.send_during_trust, [])
        self.assertEqual(len(hc_live.terminals[term_live]["received"]), 1)
        self.assertIn("Follow up while stuck sync", hc_live.terminals[term_live]["received"][0])

        # Async live send while stuck on trust dialog -> routes to `_deliver-ready --trust`, never `_drain-endpoint`
        hc_live.arm_trust(term_live)
        hc_live.terminals[term_live]["keys"] = []
        hc_live.terminals[term_live]["received"] = []
        ctx_live.procs.spawned.clear()

        sent_async = svc_live.send(qid_live, "Follow up while stuck async", async_send=True)
        self.assertEqual(sent_async["status"], "queued")
        ready_spawns = [s for s in ctx_live.procs.spawned if s["args"][:1] == ["_deliver-ready"]]
        drain_spawns = [s for s in ctx_live.procs.spawned if s["args"][:1] == ["_drain-endpoint"]]
        self.assertEqual(len(ready_spawns), 1)
        self.assertEqual(drain_spawns, [])
        self.assertIn("--trust", ready_spawns[0]["args"])
        cli.main(ready_spawns[0]["args"], ctx=ctx_live)
        self.assertEqual(hc_live.terminals[term_live]["keys"], [["enter"]])
        self.assertEqual(hc_live.send_during_trust, [])
        self.assertEqual(len(hc_live.terminals[term_live]["received"]), 1)
        self.assertIn("Follow up while stuck async", hc_live.terminals[term_live]["received"][0])

    def test_idle_reply_prose_with_trust_429_rate_limit_keywords_never_blocks_delivery(self) -> None:
        prose_screens = [
            (
                "Summary of findings:\n"
                "- Fixed the 'trust this folder' dialog handling.\n"
                "- Added retry backoff for HTTP 429 rate limit responses.\n"
                "- Clarified the 'do you want to proceed' wording in docs.\n"
                "❯ "
            ),
            (
                "Error analysis: upstream returned 429 rate limit exceeded, and update available notice appeared in logs.\n"
                "Done. Ready for your next question.\n"
            ),
        ]
        for idx, screen_text in enumerate(prose_screens):
            clk = FakeClock(datetime.datetime(2026, 11, 29, 9, 0, 0))
            hc = FakeHc(clock=clk)
            ctx = make_ctx(self.root / f"prose-{idx}", hc=hc, clock=clk, config={"lang": "en"})
            svc = QuickSessions(ctx)
            created = svc.create(text="Initial", kind="agy", model="neon-medium")
            qid = created["id"]
            term = created["terminal"]
            qf = ctx.home.quick_session(qid)

            # Set terminal to normal idle with keyword-laden reply prose at the bottom of the screen
            hc.terminals[term]["status"] = {"app": "agy", "state": "idle"}
            hc.terminals[term]["screen"] = screen_text
            hc.terminals[term]["keys"] = []
            hc.terminals[term]["received"] = []

            # 1. send_when_ready_for (QuickSession sandbox + worktree worker) delivers immediately on attempt 0
            t0 = clk.time()
            ok_q = send_when_ready_for(
                ctx, term, "Quick ready msg", tries=5, pause=2.0, strict=False, trust=qf.work, kind="agy",
            )
            self.assertTrue(ok_q)
            self.assertLessEqual(clk.time() - t0, 2.5)
            self.assertEqual(hc.terminals[term]["keys"], [])
            self.assertEqual(hc.terminals[term]["received"][-1], "Quick ready msg")

            wt_path = Path.home() / ".herdr" / "worktrees" / "dudu" / "dev-prose"
            t1 = clk.time()
            ok_w = send_when_ready_for(
                ctx, term, "Worker ready msg", tries=5, pause=2.0, strict=True, trust=wt_path, kind="claude",
            )
            self.assertTrue(ok_w)
            self.assertLessEqual(clk.time() - t1, 2.5)
            self.assertEqual(hc.terminals[term]["keys"], [])
            self.assertEqual(hc.terminals[term]["received"][-1], "Worker ready msg")

            # 2. QuickSessions.send (sync) delivers directly without sleeping or routing to _deliver-ready
            hc.terminals[term]["received"] = []
            t2 = clk.time()
            sent_sync = svc.send(qid, "Direct follow-up sync")
            self.assertEqual(sent_sync["status"], "delivered")
            self.assertEqual(clk.time() - t2, 0.0)
            self.assertEqual(hc.terminals[term]["keys"], [])
            self.assertEqual(len(hc.terminals[term]["received"]), 1)
            self.assertIn("Direct follow-up sync", hc.terminals[term]["received"][0])

            # 3. QuickSessions.send (--async) queues directly via _drain-endpoint (NOT _deliver-ready)
            ctx.procs.spawned.clear()
            sent_async = svc.send(qid, "Direct follow-up async", async_send=True)
            self.assertEqual(sent_async["status"], "queued")
            self.assertEqual([s for s in ctx.procs.spawned if s["args"][:1] == ["_deliver-ready"]], [])
            self.assertEqual(len([s for s in ctx.procs.spawned if s["args"][:1] == ["_drain-endpoint"]]), 1)

    def test_sync_takes_prompt_quick_create_uses_short_window_without_blocking_60s(self) -> None:
        # 1. Status stays None (hooks haven't reported yet) but non-empty interactive output appears -> exits <= 2s
        clk1 = FakeClock(datetime.datetime(2026, 11, 29, 9, 0, 0))
        hc1 = _TrustPromptHc(
            trust_screen="Claude Code v2\nAnalyzing CSV file...\n",
            expected_keys=["down", "enter"],
            post_confirm_frames=[(None, "Claude Code v2\nAnalyzing CSV file...\n")],
            initial_status=None,
            clock=clk1,
        )
        ctx1 = make_ctx(self.root / "short-output", hc=hc1, clock=clk1, config={"lang": "en"})
        t0 = clk1.time()
        res1 = QuickSessions(ctx1).create(text="Analyze CSV", kind="claude", model="opus")
        elapsed1 = clk1.time() - t0
        self.assertLessEqual(elapsed1, 2.0)
        self.assertEqual(hc1.terminals[res1["terminal"]].get("keys", []), [])
        self.assertEqual(hc1.terminals[res1["terminal"]].get("received", []), [])

        # 2. Even when screen stays blank and status stays None, sync create bounds wait to <= 5s (never 60s)
        clk2 = FakeClock(datetime.datetime(2026, 11, 29, 9, 0, 0))
        hc2 = _TrustPromptHc(
            trust_screen="",
            expected_keys=["down", "enter"],
            post_confirm_frames=[(None, "")],
            initial_status=None,
            clock=clk2,
        )
        ctx2 = make_ctx(self.root / "short-blank", hc=hc2, clock=clk2, config={"lang": "en"})
        t1 = clk2.time()
        res2 = QuickSessions(ctx2).create(text="Analyze CSV", kind="claude", model="opus")
        elapsed2 = clk2.time() - t1
        self.assertLessEqual(elapsed2, 5.5)
        self.assertEqual(hc2.terminals[res2["terminal"]].get("keys", []), [])

    def test_codex_quick_create_and_respawn_blocked_on_hook_review_preserve_zero_turns(self) -> None:
        hook_screen = (
            "  Hooks need review\n"
            "  1 hook is new or changed.\n"
            "  Hooks can run outside the sandbox after you trust them.\n\n"
            "› 1. Review hooks\n"
            "  2. Trust all and continue\n"
            "  3. Continue without trusting (hooks won't run)\n\n"
            "  enter confirm · esc skip\n"
        )
        clk = FakeClock(datetime.datetime(2026, 11, 29, 9, 0, 0))
        hc = FakeHc(clock=clk)
        orig_start = hc.start_terminal

        def _spawn_hook_review(name, cwd, argv, placement=(), labels=(), env=None):
            made = orig_start(name, cwd, argv, placement=placement, labels=labels, env=env)
            hc.terminals[made].update(
                reported=True,
                status=None,
                records={"startup/hooks": {"app": "codex", "kind": "permission", "state": "blocked"}},
                screen=hook_screen,
                keys=[],
            )
            return made

        ctx = make_ctx(self.root / "quick-codex-hook", hc=hc, clock=clk, config={"lang": "en"})
        svc = QuickSessions(ctx)
        with mock.patch.object(hc, "start_terminal", side_effect=_spawn_hook_review):
            res = svc.create(text="Check status", kind="codex", model="gpt-5-codex", msg_id="m-hook-1")

        # 1. Create surfaces blocked status + hook_review reason, leaves terminal live, and does not count turn 1.
        self.assertEqual(res["status"], "blocked")
        self.assertEqual(res["blocked_reason"], "hook_review")
        self.assertEqual(res["session"]["status"], "blocked")
        self.assertEqual(res["session"]["blocked_reason"], "hook_review")
        self.assertEqual(res["session"]["turn_count"], 0)
        self.assertNotIn("first_msg_id", res["session"])
        qf = ctx.home.quick_session(res["id"])
        self.assertEqual(read_prompts(qf), [])
        self.assertEqual(hc.terminals[res["terminal"]]["state"], "live")
        self.assertEqual(hc.terminals[res["terminal"]].get("keys", []), [])

        # 2. Respawning a hibernated Codex quick session that hits Hooks need review also stays blocked without bumping turns.
        hc.terminals[res["terminal"]]["state"] = "exited"
        with mock.patch.object(hc, "start_terminal", side_effect=_spawn_hook_review):
            res2 = svc.send(res["id"], "Retry prompt", msg_id="m-hook-2")
        self.assertEqual(res2["status"], "blocked")
        self.assertEqual(res2["blocked_reason"], "hook_review")
        self.assertEqual(res2["session"]["status"], "blocked")
        self.assertEqual(res2["session"]["turn_count"], 0)
        self.assertEqual(read_prompts(qf), [])


class QuickReapAndSendRaceTests(unittest.TestCase):
    """Regression tests for stale hc snapshot reap races, live terminal reconnect, and spawn diagnostics."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.clk = FakeClock(datetime.datetime(2026, 12, 6, 9, 0, 0))

    def test_stale_snapshot_reap_and_state_never_clear_live_or_uncertain_terminal(self) -> None:
        hc = FakeHc(clock=self.clk, strict_ls=True, strict_unique_names=True)
        ctx = make_ctx(self.root / "stale-reap", hc=hc, clock=self.clk, config={"lang": "en"})
        svc = QuickSessions(ctx)

        created = svc.create(text="Inspect logs", kind="claude", model="opus")
        qid = created["id"]
        term = created["terminal"]
        qf = ctx.home.quick_session(qid)
        hc.terminals[term]["status"] = {"state": "working"}

        # 1. Stale empty live_rows snapshot passed to reap_idle_terminals must confirm real-time hc get and keep terminal.
        self.assertEqual(svc.reap_idle_terminals(live_rows={}), [])
        persisted = read_session(qf)
        assert persisted is not None
        self.assertEqual(persisted["terminal"], term)
        self.assertEqual(persisted["pane"], f"hc:{term}")
        self.assertEqual(persisted["status"], "working")
        self.assertEqual(hc.terminals[term]["state"], "live")

        # 2. dash_state() with stale hc.all_rows() missing term still preserves session.json and projects live working state.
        with mock.patch.object(hc, "all_rows", return_value=({}, {})):
            st = state_view.dash_state(ctx=ctx)
        by_id = {q["id"]: q for q in st["quick_sessions"]}
        self.assertEqual(by_id[qid]["terminal"], term)
        self.assertEqual(by_id[qid]["pane"], f"hc:{term}")
        self.assertEqual(by_id[qid]["status"], "working")
        self.assertEqual(read_session(qf)["terminal"], term)

        # 3. Transient hc get error (unavailable / None) fails closed and never clears terminal.
        for transient in ({"error": {"kind": "unavailable", "message": "core busy"}}, None):
            with mock.patch.object(hc, "get_raw", return_value=transient):
                self.assertEqual(svc.reap_idle_terminals(live_rows={}), [])
                entries = svc.state_entries(live_rows={})
            self.assertEqual(read_session(qf)["terminal"], term)
            self.assertEqual(entries[0]["terminal"], term)
            self.assertEqual(entries[0]["status"], "working")

        # 4. Once hc get confirms exited, reap clears session.json, and CAS prevents wiping a concurrently replaced terminal.
        hc.terminals[term]["state"] = "exited"
        new_term = hc.start_terminal(
            f"quick-{qid}",
            str(qf.work),
            ["claude"],
            labels=(f"quick={qid}", "dudu.role=quick"),
        )
        assert new_term is not None
        hc.terminals[new_term]["status"] = {"state": "working"}
        orig_get_raw = hc.get_raw

        def _swap_during_probe(addr: str, *, errors: bool = False):
            res = orig_get_raw(addr, errors=errors)
            if addr == term:
                change_session(qf, lambda cur: {**(cur or {}), "terminal": new_term, "pane": f"hc:{new_term}"})
            return res

        with mock.patch.object(hc, "get_raw", side_effect=_swap_during_probe):
            svc.reap_idle_terminals(live_rows={})
        self.assertEqual(read_session(qf)["terminal"], new_term)

        # 5. Confirmed gone with matching terminal DOES clear cleanly.
        hc.terminals[new_term]["state"] = "exited"
        svc.reap_idle_terminals(live_rows={})
        cleared = read_session(qf)
        assert cleared is not None
        self.assertEqual(cleared["terminal"], "")
        self.assertEqual(cleared["pane"], "")
        self.assertEqual(cleared["status"], "idle")

    def test_stale_idle_ttl_snapshot_rechecks_live_status_status_ms_and_send_lock(self) -> None:
        hc = FakeHc(clock=self.clk, strict_ls=True, strict_unique_names=True)
        ctx = make_ctx(self.root / "stale-ttl", hc=hc, clock=self.clk, config={"lang": "en"})
        svc = QuickSessions(ctx)

        created = svc.create(text="Initial", kind="claude", model="opus")
        qid = created["id"]
        term = created["terminal"]
        qf = ctx.home.quick_session(qid)
        svc.handle_turn_hook(qid, event="Stop", session_id="sid-ttl-1")
        hc.terminals[term]["status"] = {"state": "idle"}

        # Advance past 12h TTL.
        self.clk.advance(12 * 3600 + 60)
        stale_idle_rows = {term: {"address": term, "state": "live", "status": "idle", "name": f"quick-{qid}"}}

        # 1. Real-time hc get shows terminal transitioned to working -> must NOT kill or hibernate.
        hc.terminals[term]["status"] = {"state": "working"}
        self.assertEqual(svc.reap_idle_terminals(live_rows=stale_idle_rows), [])
        self.assertEqual(hc.terminals[term]["state"], "live")
        self.assertEqual(read_session(qf)["terminal"], term)

        # 2. Real-time hc get shows idle but fresh status_ms within TTL -> must NOT kill or hibernate.
        hc.terminals[term]["status"] = {"state": "idle"}
        hc.terminals[term]["status_ms"] = int(self.clk.time() * 1000) - 60_000
        self.assertEqual(svc.reap_idle_terminals(live_rows=stale_idle_rows), [])
        self.assertEqual(hc.terminals[term]["state"], "live")
        self.assertEqual(read_session(qf)["terminal"], term)

        # 3. send.lock held (in-flight quick send) -> reap skips non-blockingly without killing.
        hc.terminals[term]["status_ms"] = 0
        with file_lock(qf.root / "send.lock", timeout=1.0):
            self.assertEqual(svc.reap_idle_terminals(live_rows=stale_idle_rows), [])
        self.assertEqual(hc.terminals[term]["state"], "live")
        self.assertEqual(read_session(qf)["terminal"], term)

        # 4. Once lock released and genuinely idle past TTL -> reap hibernates cleanly.
        self.assertEqual(svc.reap_idle_terminals(live_rows=stale_idle_rows), [qid])
        self.assertEqual(hc.terminals[term]["state"], "exited")
        self.assertEqual(read_session(qf)["terminal"], "")

    def test_quick_send_reconnects_live_terminal_when_record_cleared_or_name_taken(self) -> None:
        hc = FakeHc(clock=self.clk, strict_ls=True, strict_unique_names=True)
        ctx = make_ctx(self.root / "reconnect-local", hc=hc, clock=self.clk, config={"lang": "en"})
        svc = QuickSessions(ctx)

        created = svc.create(text="First turn", kind="claude", model="opus")
        qid = created["id"]
        term = created["terminal"]
        qf = ctx.home.quick_session(qid)
        hc.terminals[term]["status"] = {"state": "idle"}

        # Simulate prior stale-reap corruption: session.json lost terminal/pane while quick-<qid> is still live!
        change_session(qf, lambda cur: {**(cur or {}), "terminal": "", "pane": "", "status": "idle"})

        # State projection recovers the live terminal from live_rows (verified via hc get).
        st = state_view.dash_state(ctx=ctx)
        by_id = {q["id"]: q for q in st["quick_sessions"]}
        self.assertEqual(by_id[qid]["terminal"], term)
        self.assertEqual(by_id[qid]["pane"], f"hc:{term}")

        # Follow-up send must reconnect & reuse term instead of colliding with name_taken!
        sent = svc.send(qid, "Use olmx to start", msg_id="m-reconnect-1")
        self.assertEqual(sent["terminal"], term)
        self.assertFalse(sent["resumed"])
        self.assertEqual(len(hc.terminals), 1)
        self.assertIn("Use olmx to start", hc.terminals[term]["received"][-1])
        self.assertEqual(read_session(qf)["terminal"], term)

        # Direct hc get by unique name (`quick-<qid>`) also resolves canonical address `term`.
        change_session(qf, lambda cur: {**(cur or {}), "terminal": "", "pane": "", "status": "idle"})
        orig_get_raw = hc.get_raw

        def _get_by_name(addr: str, *, errors: bool = False):
            if addr == f"quick-{qid}":
                return orig_get_raw(term, errors=errors)
            return orig_get_raw(addr, errors=errors)

        with mock.patch.object(hc, "get_raw", side_effect=_get_by_name):
            sent_by_name = svc.send(qid, "Direct name lookup", msg_id="m-reconnect-name")
        self.assertEqual(sent_by_name["terminal"], term)
        self.assertEqual(read_session(qf)["terminal"], term)
        self.assertIn("Direct name lookup", hc.terminals[term]["received"][-1])

        # Concurrent name_taken race: first pre-spawn lookup misses, hc run returns name_taken, retry reconnects & delivers.
        change_session(qf, lambda cur: {**(cur or {}), "terminal": "", "pane": "", "status": "idle"})
        orig_find = svc._find_live_quick_terminal
        find_calls = [0]

        def _miss_once(*args, **kwargs):
            find_calls[0] += 1
            if find_calls[0] == 1:
                return None
            return orig_find(*args, **kwargs)

        with mock.patch.object(svc, "_find_live_quick_terminal", side_effect=_miss_once):
            sent_race = svc.send(qid, "Concurrent race follow-up", msg_id="m-reconnect-race")
        self.assertEqual(find_calls[0], 2)
        self.assertEqual(sent_race["terminal"], term)
        self.assertFalse(sent_race["resumed"])
        self.assertEqual(hc.terminals[term]["state"], "live")
        self.assertIn("Concurrent race follow-up", hc.terminals[term]["received"][-1])
        self.assertEqual(read_session(qf)["terminal"], term)

    def test_quick_send_remote_reconnect_and_never_hijacks_foreign_or_shell_terminal(self) -> None:
        # 1. Remote host (`machine="dev"`): reconnects to live `dev/t1` and ignores local terminals.
        rhc = RemoteFakeHc(clock=self.clk, remote_home="/home/dev", strict_ls=True)
        rctx = make_ctx(self.root / "reconnect-remote", hc=rhc, clock=self.clk, config={"lang": "en"})
        rsvc = QuickSessions(rctx)

        res = rsvc.create(text="Remote turn 1", kind="agy", model="carbon", machine="dev")
        qid = res["id"]
        remote_term = res["terminal"]
        qf = rctx.home.quick_session(qid)
        rhc.terminals[remote_term]["status"] = {"state": "idle"}

        # Plant a decoy local terminal with the same name to verify strict host isolation.
        rhc.terminals["t99"] = {
            "address": "t99",
            "id": "t99",
            "state": "live",
            "name": f"quick-{qid}",
            "labels": {"quick": qid, "dudu.role": "quick"},
            "status": {"state": "idle"},
            "argv": ["agy"],
        }
        change_session(qf, lambda cur: {**(cur or {}), "terminal": "", "pane": "", "status": "idle"})

        sent = rsvc.send(qid, "Remote turn 2", msg_id="m-remote-2")
        self.assertEqual(sent["terminal"], remote_term)
        self.assertEqual(sent["pane"], f"hc:{remote_term}")
        self.assertFalse(sent["resumed"])
        self.assertIn("Remote turn 2", rhc.terminals[remote_term]["received"][-1])
        self.assertEqual(rhc.terminals["t99"].get("received", []), [])
        self.assertEqual(read_session(qf)["terminal"], remote_term)

        # 2. Isolation safety: never reconnect to a terminal labeled for another session or running a plain shell.
        hc2 = FakeHc(clock=self.clk, strict_ls=True, strict_unique_names=True)
        ctx2 = make_ctx(self.root / "isolation", hc=hc2, clock=self.clk, config={"lang": "en"})
        svc2 = QuickSessions(ctx2)
        c2 = svc2.create(text="", kind="claude")
        qid2 = c2["id"]
        hc2.terminals["t50"] = {
            "address": "t50",
            "id": "t50",
            "state": "live",
            "name": f"quick-{qid2}",
            "labels": {"quick": "q-20261206-other", "dudu.role": "quick"},
            "status": {"state": "idle"},
            "argv": ["claude"],
        }
        with self.assertRaises(Refused) as cm_foreign:
            svc2.send(qid2, "Should not hijack foreign")
        self.assertIn("name_taken", str(cm_foreign.exception))
        self.assertNotIn("is herdr-core running?", str(cm_foreign.exception))
        self.assertEqual(hc2.terminals["t50"].get("received", []), [])

        hc2.terminals["t50"]["labels"] = {"quick": qid2, "dudu.role": "quick"}
        hc2.terminals["t50"]["argv"] = ["zsh"]
        hc2.terminals["t50"]["foreground"] = {"argv": ["zsh"]}
        with self.assertRaises(Refused) as cm_shell:
            svc2.send(qid2, "Should not type into shell")
        self.assertIn("name_taken", str(cm_shell.exception))
        self.assertEqual(hc2.terminals["t50"].get("received", []), [])

    def test_spawn_and_probe_surface_real_hc_diagnostics_via_hchost(self) -> None:
        def _runner(*args, errors=False, env=None, timeout=60, input=None):
            del env, timeout, input
            if args[:2] == ("server", "status"):
                return {"running": True}
            if args[:1] == ("run",):
                if "--on" in args:
                    return (
                        {"error": {"kind": "unavailable", "message": "machine dev is not connected"}}
                        if errors
                        else None
                    )
                return (
                    {"error": {"kind": "spawn_failed", "message": "executable 'agy' not found"}}
                    if errors
                    else None
                )
            if args[:1] == ("get",):
                return (
                    {"error": {"kind": "unavailable", "message": "core rpc busy"}}
                    if errors
                    else None
                )
            if args[:1] == ("ls",):
                return {"terminals": []}
            return None

        host = HcHost(clock=self.clk, runner=_runner)
        ctx = make_ctx(self.root / "diag-host", hc=host, clock=self.clk, config={"lang": "en"})
        svc = QuickSessions(ctx)

        # 1. Local spawn_failed surfaces real kind + message (never swallowed as "is herdr-core running?").
        with self.assertRaises(Refused) as cm_spawn:
            svc.create(text="Start agy", kind="agy", model="carbon")
        self.assertIn("spawn_failed", str(cm_spawn.exception))
        self.assertIn("executable 'agy' not found", str(cm_spawn.exception))
        self.assertNotIn("is herdr-core running?", str(cm_spawn.exception))

        # 2. Remote spawn failure surfaces target machine + unavailable detail.
        c_blank = svc.create(text="", kind="agy", model="carbon")
        qid_r = c_blank["id"]
        qf_r = ctx.home.quick_session(qid_r)
        change_session(qf_r, lambda cur: {**(cur or {}), "machine": "dev", "cwd": f"/home/dev/.dudu/quick/{qid_r}/work"})
        with self.assertRaises(Refused) as cm_remote:
            svc.send(qid_r, "Run on dev")
        self.assertIn("on dev", str(cm_remote.exception))
        self.assertIn("unavailable", str(cm_remote.exception))
        self.assertIn("machine dev is not connected", str(cm_remote.exception))

        # 3. Uncertain hc get probe on existing terminal fails closed with clear diagnostic instead of spawning.
        change_session(qf_r, lambda cur: {**(cur or {}), "machine": "", "terminal": "t7", "pane": "hc:t7"})
        with self.assertRaises(Refused) as cm_probe:
            svc.send(qid_r, "Check live terminal")
        self.assertIn("hc:t7", str(cm_probe.exception))
        self.assertIn("unavailable", str(cm_probe.exception))
        self.assertIn("core rpc busy", str(cm_probe.exception))

        # 4. Genuine herdr-core down still reports "is herdr-core running?".
        down_hc = FakeHc(clock=self.clk, server_running=False)
        down_ctx = make_ctx(self.root / "diag-down", hc=down_hc, clock=self.clk, config={"lang": "en"})
        with self.assertRaises(Refused) as cm_down:
            QuickSessions(down_ctx).create(text="Core down", kind="claude")
        self.assertIn("is herdr-core running?", str(cm_down.exception))

    def test_sync_quick_send_drains_endpoint_and_reclaims_orphan_typist_lease(self) -> None:
        import subprocess
        from pmlib.messaging.typist import endpoint_mailbox
        from pmlib.workers.send import worker_endpoint

        hc = FakeHc(clock=self.clk)
        ctx = make_ctx(self.root / "sync-quick-send", hc=hc, clock=self.clk, config={"lang": "en"})
        svc = QuickSessions(ctx)
        created = svc.create(text="Initial prompt", kind="claude", model="opus")
        qid = created["id"]
        term = created["terminal"]
        qf = ctx.home.quick_session(qid)
        ep = worker_endpoint(term, kind="claude")
        assert ep is not None
        mb = endpoint_mailbox(ctx, ep)
        _, meta_path = mb._typist_lease_paths(ep.uid)

        # 1. Normal sync `quick send` (CLI without --async): drains endpoint completely, spawns no background worker,
        #    returns delivered receipt, and reflects delivered prompt in prompts.jsonl & session_turns.
        ctx.procs.spawned.clear()
        hc.terminals[term]["received"] = []
        ctx.out.clear()
        cli.main(["quick", "send", qid, "--text", "Sync message one", "--msg-id", "m-sync-1", "--json"], ctx=ctx)
        r_sync = json.loads(ctx.out.stdout)
        self.assertTrue(r_sync["ok"])
        self.assertFalse(r_sync["deduped"])
        self.assertEqual(r_sync["status"], "delivered")
        self.assertEqual(r_sync["terminal"], term)
        self.assertEqual(ctx.procs.spawned, [])
        self.assertEqual(len(hc.terminals[term]["received"]), 1)
        self.assertIn("Sync message one", hc.terminals[term]["received"][0])
        self.assertEqual(mb.pending_for_endpoint(ep.uid), [])
        self.assertFalse(meta_path.exists())
        prompts_after_1 = read_prompts(qf)
        self.assertEqual(prompts_after_1[-1]["msg_id"], "m-sync-1")
        self.assertEqual(prompts_after_1[-1]["delivery_status"], "delivered")
        turns_after_1 = svc.session_turns(qid)
        self.assertEqual(turns_after_1["items"][-1]["msg_id"], "m-sync-1")
        self.assertEqual(turns_after_1["items"][-1]["delivery_status"], "delivered")

        # 2. Simulate killed `_drain-endpoint`: async send leaves an `accepted` item + orphan typist.json with dead PID.
        proc1 = subprocess.Popen([sys.executable, "-c", "pass"])
        proc1.wait(timeout=10)
        dead_pid_1 = proc1.pid

        ctx.procs.spawned.clear()
        hc.terminals[term]["received"] = []
        r_async = svc.send(qid, "Stuck queued message", msg_id="m-stuck-1", async_send=True)
        self.assertEqual(r_async["status"], "queued")
        self.assertEqual(len(mb.pending_for_endpoint(ep.uid)), 1)
        now_ms = int(self.clk.time() * 1000)
        self.assertTrue(
            mb.acquire_typist_lease(ep.uid, dead_pid_1, ttl_ms=75_000, now_ms=now_ms, owner=f"{dead_pid_1}:typist:dead")
        )
        self.assertTrue(meta_path.is_file())

        # Next sync send immediately reclaims dead-PID typist.json (zero sleep), drains BOTH stuck & new items in order,
        # updates the stuck prompt receipt to delivered, and cleans up typist.json.
        t0 = self.clk.time()
        r_takeover = svc.send(qid, "Sync takeover message", msg_id="m-sync-2")
        self.assertEqual(self.clk.time(), t0)
        self.assertEqual(r_takeover["status"], "delivered")
        self.assertEqual(len(hc.terminals[term]["received"]), 2)
        self.assertIn("Stuck queued message", hc.terminals[term]["received"][0])
        self.assertIn("Sync takeover message", hc.terminals[term]["received"][1])
        self.assertEqual(mb.pending_for_endpoint(ep.uid), [])
        self.assertFalse(meta_path.exists())
        by_mid = {p.get("msg_id"): p for p in read_prompts(qf) if p.get("msg_id")}
        self.assertEqual(by_mid["m-stuck-1"]["delivery_status"], "delivered")
        self.assertEqual(by_mid["m-sync-2"]["delivery_status"], "delivered")

        # 3. Sync retry with the SAME msg_id as a stuck queued async send drains it once and returns delivered.
        proc2 = subprocess.Popen([sys.executable, "-c", "pass"])
        proc2.wait(timeout=10)
        dead_pid_2 = proc2.pid

        hc.terminals[term]["received"] = []
        svc.send(qid, "Retry same msg_id", msg_id="m-stuck-same", async_send=True)
        self.assertEqual(len(mb.pending_for_endpoint(ep.uid)), 1)
        self.assertTrue(
            mb.acquire_typist_lease(
                ep.uid, dead_pid_2, ttl_ms=75_000, now_ms=int(self.clk.time() * 1000), owner=f"{dead_pid_2}:typist:dead"
            )
        )
        t1 = self.clk.time()
        r_same = svc.send(qid, "Retry same msg_id", msg_id="m-stuck-same")
        self.assertEqual(self.clk.time(), t1)
        self.assertTrue(r_same["ok"])
        self.assertTrue(r_same["deduped"])
        self.assertEqual(r_same["status"], "delivered")
        self.assertEqual(len(hc.terminals[term]["received"]), 1)
        self.assertIn("Retry same msg_id", hc.terminals[term]["received"][0])
        self.assertEqual(mb.pending_for_endpoint(ep.uid), [])
        self.assertFalse(meta_path.exists())
        by_mid_2 = {p.get("msg_id"): p for p in read_prompts(qf) if p.get("msg_id")}
        self.assertEqual(by_mid_2["m-stuck-same"]["delivery_status"], "delivered")

        # 4. Sync send failure inside deliver_now_for leaves failed mailbox item; retrying sync with same msg_id succeeds.
        hc.terminals[term]["received"] = []
        orig_send = hc.send
        fail_once = {"remaining": 1}

        def _flaky_send(target: str, text: str, **kwargs: Any) -> Any:
            if fail_once["remaining"] > 0:
                fail_once["remaining"] -= 1
                return {"error": {"kind": "busy", "message": "temporary send error"}}
            return orig_send(target, text, **kwargs)

        with mock.patch.object(hc, "send", side_effect=_flaky_send):
            with self.assertRaises(Refused):
                svc.send(qid, "Sync retry after transport fail", msg_id="m-sync-flaky")
            r_flaky_ok = svc.send(qid, "Sync retry after transport fail", msg_id="m-sync-flaky")
        self.assertTrue(r_flaky_ok["ok"])
        self.assertFalse(r_flaky_ok["deduped"])
        self.assertEqual(r_flaky_ok["status"], "delivered")
        self.assertEqual(len(hc.terminals[term]["received"]), 1)
        self.assertIn("Sync retry after transport fail", hc.terminals[term]["received"][0])

        # 5. A superseded historical envelope for msg_id must NOT be skipped to :r2 or re-delivered.
        from pmlib.messaging.typist import enqueue_for_endpoint
        from pmlib.workers.send import terminal_envelope

        hc.terminals[term]["received"] = []
        sup_msg_id = "m-superseded-hist"
        sup_key = f"quick:{qid}:{sup_msg_id}"
        sup_env = terminal_envelope(
            ctx, "Old superseded message", kind="cmd.send", target=term, idempotency_key=sup_key, cause={"quick_id": qid}
        )
        _, sup_item = enqueue_for_endpoint(ctx, ep, sup_env)
        mb.transition(sup_item.envelope.env_id, "superseded", now_ms=int(self.clk.time() * 1000), hold_reason="folded")

        with self.assertRaises(Refused):
            svc.send(qid, "Old superseded message", msg_id=sup_msg_id)
        self.assertEqual(hc.terminals[term]["received"], [])
        self.assertIsNone(mb.get_by_key(f"{sup_key}:r2"))


if __name__ == "__main__":
    unittest.main()
