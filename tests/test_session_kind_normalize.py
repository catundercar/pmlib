"""Regression tests for safe session/worker kind normalization across pmlib."""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from urllib.parse import quote

SCRIPTS = Path(__file__).resolve().parent.parent / "src"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from pmlib.agents.base import normalize_session_kind
from pmlib.agents.transcripts import (
    AgySessions,
    ClaudeSessions,
    CodexSessions,
    PiSessions,
    SessionNotFoundError,
    UnsupportedSessionError,
    claude_folder,
    default_sessions,
    pi_folder,
)
from pmlib.agents.turn_adapters import adapter_for
from pmlib.context import BufferOutput, Context
from pmlib.project.dormancy import _norm_agent_kind
from pmlib.project.task_evidence import bound_events
from pmlib.views import project as project_view
from pmlib.workers import sessions as worker_sessions


def _write_claude_transcript(claude_projects: Path, workdir: Path, sid: str, user_text: str) -> Path:
    folder = claude_projects / claude_folder(workdir)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{sid}.jsonl"
    rows = [
        {
            "type": "user",
            "sessionId": sid,
            "cwd": str(workdir),
            "timestamp": "2026-12-01T10:00:00.000Z",
            "message": {"role": "user", "content": user_text},
        },
        {
            "type": "assistant",
            "sessionId": sid,
            "cwd": str(workdir),
            "timestamp": "2026-12-01T10:00:05.000Z",
            "message": {
                "role": "assistant",
                "content": [{"type": "text", "text": "synthetic claude reply"}],
                "usage": {"input_tokens": 1200},
            },
        },
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def _write_agy_transcript(
    agy_dir: Path,
    cid: str,
    user_text: str,
    *,
    workdir: Path | None = None,
    with_summary_db: bool = False,
) -> Path:
    logs = agy_dir / "brain" / cid / ".system_generated" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    path = logs / "transcript_full.jsonl"
    rows = [
        {
            "type": "USER_INPUT",
            "source": "USER_EXPLICIT",
            "status": "DONE",
            "created_at": "2026-12-01T10:00:00Z",
            "content": user_text,
        },
        {
            "type": "PLANNER_RESPONSE",
            "source": "MODEL",
            "status": "DONE",
            "created_at": "2026-12-01T10:00:05Z",
            "content": "synthetic agy reply",
            "input_tokens": 2400,
        },
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    if with_summary_db and workdir is not None:
        db_path = agy_dir / "conversation_summaries.db"
        conn = sqlite3.connect(str(db_path))
        try:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS conversation_summaries ("
                "conversation_id TEXT PRIMARY KEY, workspaces TEXT, updated_at TEXT)"
            )
            uri = "file://" + quote(str(workdir.resolve()))
            conn.execute(
                "INSERT OR REPLACE INTO conversation_summaries (conversation_id, workspaces, updated_at) VALUES (?, ?, ?)",
                (cid, json.dumps([uri]), "2026-12-01T10:00:06Z"),
            )
            conn.commit()
        finally:
            conn.close()
    return path


def _write_codex_transcript(codex_sessions: Path, workdir: Path, sid: str, user_text: str) -> Path:
    day_dir = codex_sessions / "2026" / "12" / "01"
    day_dir.mkdir(parents=True, exist_ok=True)
    path = day_dir / f"rollout-2026-12-01T10-00-00-{sid}.jsonl"
    rows = [
        {
            "type": "session_meta",
            "timestamp": "2026-12-01T10:00:00.000Z",
            "payload": {"id": sid, "cwd": str(workdir), "timestamp": "2026-12-01T10:00:00.000Z"},
        },
        {
            "type": "response_item",
            "timestamp": "2026-12-01T10:00:01.000Z",
            "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": user_text}]},
        },
        {
            "type": "response_item",
            "timestamp": "2026-12-01T10:00:05.000Z",
            "payload": {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "synthetic codex reply"}]},
        },
        {
            "type": "event_msg",
            "timestamp": "2026-12-01T10:00:06.000Z",
            "payload": {
                "type": "token_count",
                "info": {"last_token_usage": {"input_tokens": 3600}},
            },
        },
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def _write_pi_transcript(pi_sessions: Path, workdir: Path, sid: str, user_text: str) -> Path:
    folder = pi_sessions / pi_folder(workdir)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"2026-12-01T10-00-00Z_{sid}.jsonl"
    rows = [
        {"type": "session", "id": sid, "cwd": str(workdir), "timestamp": "2026-12-01T10:00:00Z"},
        {
            "type": "message",
            "timestamp": "2026-12-01T10:00:01Z",
            "message": {"role": "user", "content": [{"type": "text", "text": user_text}]},
        },
        {
            "type": "message",
            "timestamp": "2026-12-01T10:00:05Z",
            "message": {
                "role": "assistant",
                "content": [{"type": "text", "text": "synthetic pi reply"}],
                "usage": {"input": 1800},
            },
        },
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


class NormalizeSessionKindUnitTests(unittest.TestCase):
    def test_supported_kinds_with_flags_paths_case_and_aliases(self) -> None:
        cases = {
            "agy": "agy",
            "  AGY  ": "agy",
            "agy --flag --model example": "agy",
            "/opt/tools/bin/agy --opt value --model synthetic-m1": "agy",
            "/opt/tools/bin/ANTIGRAVITY --flag": "agy",
            "antigravity": "agy",
            "claude": "claude",
            "Claude --effort high --model example": "claude",
            "/usr/local/bin/claude --flag": "claude",
            '"/opt/my tools/claude" --flag --model example': "claude",
            r"/opt/my\ tools/claude --flag": "claude",
            "/usr/local/bin/claude-code --flag": "claude",
            "codex": "codex",
            "codex -c opt=val -m example": "codex",
            r"C:\tools\bin\codex.exe --flag": "codex",
            r'"C:\Program Files\tools\agy.cmd" --model example': "agy",
            r"C:\tools\claude.bat --flag": "claude",
            "pi --thinking low": "pi",
            "/usr/local/bin/pi --model example": "pi",
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(normalize_session_kind(raw), expected)

    def test_empty_and_unknown_or_malformed_kinds_fail_closed(self) -> None:
        self.assertEqual(normalize_session_kind(None), "")
        self.assertEqual(normalize_session_kind(""), "")
        self.assertEqual(normalize_session_kind("   \t  "), "")

        self.assertEqual(normalize_session_kind("gemini --model example"), "gemini")
        self.assertEqual(normalize_session_kind("/usr/local/bin/unknown-cli --flag"), "unknown-cli")
        self.assertEqual(normalize_session_kind("--flag agy"), "--flag")

        # Malformed non-empty inputs must remain non-empty and must NOT normalize to a supported kind.
        for bad in ("/", "/usr/local/bin/agy/", '"" --flag', "''", r"C:\\"):
            with self.subTest(bad=bad):
                norm = normalize_session_kind(bad)
                self.assertTrue(norm)
                self.assertNotIn(norm, ("agy", "claude", "codex", "pi"))


class TranscriptsNormalizationTests(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.root = Path(self._td.name)
        self.workdir = self.root / "repo"
        self.workdir.mkdir()
        self.claude_projects = self.root / "claude_projects"
        self.agy_dir = self.root / "agy_dir"
        self.codex_sessions = self.root / "codex_sessions"
        self.pi_sessions = self.root / "pi_sessions"

        self.claude_sid = "11111111-1111-4111-8111-111111111111"
        self.agy_cid = "22222222-2222-4222-8222-222222222222"
        self.codex_sid = "33333333-3333-4333-8333-333333333333"
        self.pi_sid = "44444444-4444-4444-8444-444444444444"

        self.claude_path = _write_claude_transcript(self.claude_projects, self.workdir, self.claude_sid, "hello claude")
        self.agy_path = _write_agy_transcript(self.agy_dir, self.agy_cid, "hello agy")
        self.codex_path = _write_codex_transcript(self.codex_sessions, self.workdir, self.codex_sid, "hello codex")
        self.pi_path = _write_pi_transcript(self.pi_sessions, self.workdir, self.pi_sid, "hello pi")

        self.registry = default_sessions(
            projects_dir=self.claude_projects,
            agy_dir=self.agy_dir,
            codex_sessions=self.codex_sessions,
            pi_sessions=self.pi_sessions,
            home=str(self.root),
        )

    def tearDown(self) -> None:
        self._td.cleanup()

    def test_registry_and_backends_normalize_kind_with_flags_and_paths(self) -> None:
        cases = [
            ("agy", "agy --flag --model example", self.agy_cid, self.agy_path, 2400),
            ("agy", "/opt/bin/antigravity --flag", self.agy_cid, self.agy_path, 2400),
            ("claude", "/usr/local/bin/claude --flag --model synthetic-m1", self.claude_sid, self.claude_path, 1200),
            ("claude", "claude-code --flag", self.claude_sid, self.claude_path, 1200),
            ("codex", r"C:\tools\codex.exe -c opt=val -m example", self.codex_sid, self.codex_path, 3600),
            ("pi", "/usr/local/bin/pi --thinking low", self.pi_sid, self.pi_path, 1800),
        ]
        for expected_kind, raw_kind, sid, expected_path, expected_tokens in cases:
            with self.subTest(raw_kind=raw_kind):
                desc = {"kind": raw_kind, "id": sid, "hints": [str(self.workdir)]}
                self.assertEqual(self.registry.transcript(desc), expected_path.resolve())
                self.assertEqual(self.registry.context_tokens(desc), expected_tokens)
                turns = self.registry.turns(desc)
                self.assertEqual(turns.kind, expected_kind)
                self.assertTrue(turns.items)

    def test_individual_backends_enforce_normalized_kind_match(self) -> None:
        agy_backend = AgySessions(agy_dir=self.agy_dir, home=str(self.root))
        self.assertEqual(
            agy_backend.turns({"kind": "agy --flag --model example", "id": self.agy_cid}).kind,
            "agy",
        )
        with self.assertRaisesRegex(UnsupportedSessionError, "is not supported"):
            agy_backend.turns({"kind": "/usr/local/bin/claude --flag", "id": self.agy_cid})
        self.assertIsNone(agy_backend.transcript({"kind": "/usr/local/bin/claude --flag", "id": self.agy_cid}))

        claude_backend = ClaudeSessions(projects_dir=self.claude_projects, home=str(self.root))
        self.assertEqual(
            claude_backend.turns({"kind": "/usr/local/bin/claude --flag", "id": self.claude_sid, "hints": [str(self.workdir)]}).kind,
            "claude",
        )
        with self.assertRaisesRegex(UnsupportedSessionError, "is not supported"):
            claude_backend.turns({"kind": "agy --flag", "id": self.claude_sid})

        codex_backend = CodexSessions(sessions_dir=self.codex_sessions, home=str(self.root))
        self.assertEqual(
            codex_backend.turns({"kind": "codex --flag -m example", "id": self.codex_sid}).kind,
            "codex",
        )
        with self.assertRaisesRegex(UnsupportedSessionError, "is not supported"):
            codex_backend.turns({"kind": "unknown-cli --flag", "id": self.codex_sid})

        pi_backend = PiSessions(sessions_dir=self.pi_sessions, home=str(self.root))
        self.assertEqual(
            pi_backend.turns({"kind": "/opt/bin/pi --flag", "id": self.pi_sid, "hints": [str(self.workdir)]}).kind,
            "pi",
        )
        with self.assertRaisesRegex(UnsupportedSessionError, "is not supported"):
            pi_backend.turns({"kind": "agy --flag", "id": self.pi_sid})

    def test_registry_fails_closed_for_unknown_and_malformed_kinds(self) -> None:
        for raw_kind in (
            "unknown-cli --flag --model example",
            "/usr/local/bin/gemini --flag",
            "/",
            "/usr/local/bin/agy/",
            '"" --flag',
        ):
            with self.subTest(raw_kind=raw_kind):
                desc = {"kind": raw_kind, "id": self.agy_cid}
                self.assertIsNone(self.registry.transcript(desc))
                self.assertEqual(self.registry.context_tokens(desc), 0)
                with self.assertRaisesRegex(UnsupportedSessionError, "is not supported"):
                    self.registry.turns(desc)

        with self.assertRaisesRegex(SessionNotFoundError, "no session recorded"):
            self.registry.turns({"kind": "   ", "id": self.agy_cid})


class ProjectSessionViewNormalizationTests(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.root = Path(self._td.name)
        self.ledger = self.root / "ledger"
        (self.ledger / "tasks").mkdir(parents=True)
        self.repo = self.root / "repo"
        self.repo.mkdir()
        self.wt = self.root / "wt"
        self.wt.mkdir()
        self.claude_dir = self.root / "claude_home"
        self.claude_projects = self.claude_dir / "projects"
        self.agy_dir = self.root / "agy_dir"
        self.codex_home = self.root / "codex_home"
        self.codex_sessions = self.codex_home / "sessions"
        self.pi_dir = self.root / "pi_home"
        self.pi_sessions = self.pi_dir / "sessions"

    def tearDown(self) -> None:
        self._td.cleanup()

    def _ctx(self) -> tuple[Context, BufferOutput]:
        out_buf = BufferOutput()
        ctx = Context.from_env(
            self.ledger,
            env={
                "HOME": str(self.root),
                "CLAUDE_CONFIG_DIR": str(self.claude_dir),
                "AGY_DATA_DIR": str(self.agy_dir),
                "CODEX_HOME": str(self.codex_home),
                "PI_CODING_AGENT_DIR": str(self.pi_dir),
            },
        )
        ctx.out = out_buf
        return ctx, out_buf

    def _save_task(self, task: dict) -> None:
        (self.ledger / "tasks" / f"{task['id']}.json").write_text(json.dumps(task), encoding="utf-8")

    def _run_session(self, task_id: str) -> dict:
        ctx, out_buf = self._ctx()
        project_view.cmd_project_session(
            argparse.Namespace(id=task_id, before=None, after=None, limit=50),
            ctx=ctx,
        )
        return json.loads(out_buf.stdout)

    def test_project_session_accepts_agy_worker_kind_with_launch_flags(self) -> None:
        cid = "55555555-5555-4555-8555-555555555555"
        _write_agy_transcript(self.agy_dir, cid, "pm.py update demo-agy --status review", workdir=self.wt)
        self._save_task({
            "id": "demo-agy",
            "title": "Agy Worker",
            "project": "demo",
            "repo": str(self.repo),
            "worktree": str(self.wt),
            "status": "in_progress",
            "worker": {"kind": "agy --flag --model example"},
            "session": {"kind": "agy", "id": cid},
            "updated": "2026-12-01 10:00",
        })
        payload = self._run_session("demo-agy")
        self.assertEqual(payload["kind"], "agy")
        self.assertEqual(payload["id"], cid)
        self.assertTrue(payload["items"])

    def test_project_session_discovers_agy_transcript_without_recorded_session(self) -> None:
        cid = "66666666-6666-4666-8666-666666666666"
        _write_agy_transcript(
            self.agy_dir,
            cid,
            "pm.py update demo-agy-scan --status review",
            workdir=self.wt,
            with_summary_db=True,
        )
        self._save_task({
            "id": "demo-agy-scan",
            "title": "Agy Scan",
            "project": "demo",
            "repo": str(self.repo),
            "worktree": str(self.wt),
            "status": "in_progress",
            "worker": {"kind": "/opt/tools/bin/agy --flag --model example"},
            "updated": "2026-12-01 10:00",
        })
        payload = self._run_session("demo-agy-scan")
        self.assertEqual(payload["kind"], "agy")
        self.assertEqual(payload["id"], cid)
        self.assertTrue(payload["items"])

    def test_project_session_accepts_claude_and_codex_kinds_with_paths_and_flags(self) -> None:
        claude_sid = "77777777-7777-4777-8777-777777777777"
        _write_claude_transcript(self.claude_projects, self.wt, claude_sid, "pm.py update demo-claude --status review")
        self._save_task({
            "id": "demo-claude",
            "title": "Claude Worker",
            "project": "demo",
            "repo": str(self.repo),
            "worktree": str(self.wt),
            "status": "in_progress",
            "worker": {"kind": "/usr/local/bin/claude --flag --model example"},
            "session": {"kind": "/usr/local/bin/claude --flag", "id": claude_sid},
            "updated": "2026-12-01 10:00",
        })
        claude_payload = self._run_session("demo-claude")
        self.assertEqual(claude_payload["kind"], "claude")
        self.assertEqual(claude_payload["id"], claude_sid)

        codex_sid = "88888888-8888-4888-8888-888888888888"
        _write_codex_transcript(self.codex_sessions, self.wt, codex_sid, "pm.py update demo-codex --status review")
        self._save_task({
            "id": "demo-codex",
            "title": "Codex Worker",
            "project": "demo",
            "repo": str(self.repo),
            "worktree": str(self.wt),
            "status": "in_progress",
            "worker": {"kind": "codex -c opt=val -m example"},
            "session": {"kind": "codex", "id": codex_sid},
            "updated": "2026-12-01 10:00",
        })
        codex_payload = self._run_session("demo-codex")
        self.assertEqual(codex_payload["kind"], "codex")
        self.assertEqual(codex_payload["id"], codex_sid)

    def test_project_session_preserves_stale_cross_kind_isolation(self) -> None:
        claude_sid = "99999999-9999-4999-8999-999999999999"
        _write_claude_transcript(self.claude_projects, self.wt, claude_sid, "pm.py update demo-cross --status review")
        task = {
            "id": "demo-cross",
            "title": "Cross Kind",
            "project": "demo",
            "repo": str(self.repo),
            "worktree": str(self.wt),
            "status": "in_progress",
            "worker": {"kind": "agy --flag --model example"},
            "session": {"kind": "claude", "id": claude_sid},
            "updated": "2026-12-01 10:00",
        }
        self._save_task(task)
        self.assertIsNone(worker_sessions.valid_recorded_session(task))
        with self.assertRaises(SystemExit) as cm:
            self._run_session("demo-cross")
        self.assertIn("no session found", str(cm.exception))

    def test_project_session_fails_closed_for_unknown_kinds(self) -> None:
        for idx, raw_kind in enumerate((
            "unknown-cli --flag --model example",
            "/usr/local/bin/gemini --flag",
            "/usr/local/bin/agy/",
        )):
            tid = f"demo-unsup-{idx}"
            self._save_task({
                "id": tid,
                "title": "Unsupported",
                "project": "demo",
                "repo": str(self.repo),
                "worktree": str(self.wt),
                "status": "in_progress",
                "worker": {"kind": raw_kind},
                "updated": "2026-12-01 10:00",
            })
            with self.subTest(raw_kind=raw_kind):
                with self.assertRaises(SystemExit) as cm:
                    self._run_session(tid)
                self.assertIn("is not supported", str(cm.exception))

        self._save_task({
            "id": "demo-unsup-sess",
            "title": "Unsupported Session",
            "project": "demo",
            "repo": str(self.repo),
            "worktree": str(self.wt),
            "status": "in_progress",
            "session": {"kind": "unknown-cli --flag", "id": "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"},
            "updated": "2026-12-01 10:00",
        })
        with self.assertRaises(SystemExit) as cm:
            self._run_session("demo-unsup-sess")
        self.assertIn("is not supported", str(cm.exception))


class OtherPmlibKindConsumersTests(unittest.TestCase):
    def test_turn_adapter_and_dormancy_kind_normalization(self) -> None:
        self.assertEqual(adapter_for("agy --flag --model example").kind, "agy")
        self.assertEqual(adapter_for("/usr/local/bin/claude --flag").kind, "claude")
        self.assertEqual(adapter_for("codex -m example").kind, "codex")
        self.assertEqual(adapter_for("/opt/bin/pi --thinking low").kind, "pi")
        self.assertEqual(adapter_for("unknown-cli --flag").kind, "other")

        self.assertEqual(_norm_agent_kind("agy --flag --model example"), "agy")
        self.assertEqual(_norm_agent_kind("/usr/local/bin/claude --flag"), "claude")
        self.assertEqual(_norm_agent_kind("unknown-cli --flag"), "unknown-cli")

    def test_task_evidence_bound_events_normalizes_worker_and_session_kind(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            agy_dir = root / "agy_dir"
            cache = root / "cache"
            cache.mkdir()
            target_file = root / "edited.txt"
            cid = "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"
            logs = agy_dir / "brain" / cid / ".system_generated" / "logs"
            logs.mkdir(parents=True, exist_ok=True)
            rows = [
                {
                    "type": "PLANNER_RESPONSE",
                    "source": "MODEL",
                    "status": "DONE",
                    "cwd": str(root),
                    "tool_calls": [
                        {"id": "call-1", "name": "write_to_file", "args": {"TargetFile": str(target_file)}},
                    ],
                },
                {
                    "type": "GENERIC",
                    "status": "DONE",
                    "tool_call_id": "call-1",
                    "is_error": False,
                    "content": "ok",
                },
            ]
            (logs / "transcript_full.jsonl").write_text(
                "\n".join(json.dumps(r) for r in rows) + "\n",
                encoding="utf-8",
            )
            reader = default_sessions(agy_dir=agy_dir, home=str(root))
            task = {
                "id": "demo-ev",
                "repo": str(root),
                "worker": {"kind": "agy --flag --model example"},
                "session": {"kind": "agy --flag", "id": cid},
            }
            events, partial = bound_events(task, reader, set(), cache, "auth", lambda _op, _p: True)
            self.assertFalse(partial)
            self.assertEqual(events, [("write", target_file, None)])

            mismatched = {
                "id": "demo-ev-bad",
                "repo": str(root),
                "worker": {"kind": "unknown-cli --flag"},
                "session": {"kind": "agy", "id": cid},
            }
            bad_events, _ = bound_events(mismatched, reader, set(), cache, "auth", lambda _op, _p: True)
            self.assertEqual(bad_events, [])


if __name__ == "__main__":
    unittest.main()
