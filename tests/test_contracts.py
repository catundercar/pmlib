"""Cross-language contracts and sanitized golden fixture tests for Layer 0 (`pmlib`).

Covers:
1. `state.schema.json` + `fixtures/state.fixture.json` (`pm.py state` / `dash_state`)
2. `tokens.schema.json` + `fixtures/tokens.fixture.json` (`pm.py tokens --json` / `token_analytics`)
3. `remote-states.schema.json` + `fixtures/remote-states.fixture.json` (`remote-states.json`)
3b. `flywheel.schema.json` + `fixtures/flywheel.fixture.json` (`pm.py flywheel view --json` /
    `cache/flywheel-analytics.json`)
4. Regressions such as `pm.worktrees` being a list instead of a string, missing `contract_version`,
   negative `cache_savings_usd`, and un-enveloped `remote-states.json`.
5. Sanitization guard (no user home paths, `/var/folders`, or machine-specific secrets in `contracts/`)
   and `remote-states.json` single-writer invariant (`mods/pm-nav` only).

Regenerate golden fixtures when an intentional contract change is made:
    PM_UPDATE_GOLDEN=1 python3 -m unittest mods/pm-dash/skill/scripts/tests/test_contracts.py
"""
from __future__ import annotations

import contextlib
import datetime
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
import tempfile
import time
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent / "src"
REPO_ROOT = SCRIPTS.parents[3] if len(SCRIPTS.parents) > 3 and (SCRIPTS.parents[3] / "mods").is_dir() else None
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from fakes import FakeClock, FakeHc, make_ctx  # noqa: E402
from pmlib.agents.sessions import claude_folder  # noqa: E402
from pmlib.project.operations import Operations
from pmlib.contracts import (  # noqa: E402
    CONTRACTS_DIR,
    FLYWHEEL_CONTRACT_VERSION,
    REMOTE_STATES_CONTRACT_VERSION,
    STATE_CONTRACT_VERSION,
    TOKENS_CONTRACT_VERSION,
    fixture_path,
    load_fixture,
    load_schema,
    validate_contract,
)
from pmlib.contracts.build import _source_sha, runtime_identity
from pmlib.views import state as state_view  # noqa: E402
from pmlib.views.tokens import token_analytics  # noqa: E402
from test_flywheel_view import build_flywheel_fixture  # noqa: E402


class _UtcFakeClock(FakeClock):
    """Timezone-independent FakeClock that always formats timestamps in UTC."""

    def time(self) -> float:
        return self._now.replace(tzinfo=datetime.timezone.utc).timestamp()


@contextlib.contextmanager
def _utc_timezone():
    prev_tz = os.environ.get("TZ")
    os.environ["TZ"] = "UTC"
    if hasattr(time, "tzset"):
        time.tzset()
    try:
        yield
    finally:
        if prev_tz is None:
            os.environ.pop("TZ", None)
        else:
            os.environ["TZ"] = prev_tz
        if hasattr(time, "tzset"):
            time.tzset()


def _sanitize_value(obj, replacements: list[tuple[str, str]]):
    if isinstance(obj, str):
        out = obj
        for old, new in replacements:
            if old:
                out = out.replace(old, new)
        return out
    if isinstance(obj, list):
        return [_sanitize_value(v, replacements) for v in obj]
    if isinstance(obj, dict):
        return {k: _sanitize_value(v, replacements) for k, v in obj.items()}
    return obj


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def build_state_fixture(*, operations=False) -> dict:
    """Build a deterministic, sanitized `pm.py state` payload covering recent edge cases."""
    now_dt = datetime.datetime(2026, 11, 28, 12, 0, 0)
    with _utc_timezone(), tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        repo_alpha = tmp / "repos" / "alpha"
        repo_docs = tmp / "repos" / "alpha-docs"
        repo_alpha.mkdir(parents=True)
        repo_docs.mkdir(parents=True)

        clk = _UtcFakeClock(now_dt)
        hc = FakeHc(
            terminals={
                "t1": {"state": "live", "labels": {"pm": "alpha"}, "status": {"state": "idle"}, "title": "PM-Alpha", "name": "pm-alpha"},
                "t2": {"state": "live", "labels": {"pm": "notes"}, "status": {"state": "done"}, "title": "PM-Notes", "name": "pm-notes"},
                "t10": {"state": "live", "labels": {"task": "alpha-1"}, "status": {"state": "working"}, "title": "Contract worker"},
                "t11": {"state": "live", "labels": {"helper": "probe", "helper.task": "alpha-1"}, "status": {"state": "working"}, "title": "Probe"},
                "t20": {"state": "live", "labels": {"quick": "q-20261128-a1b2", "dudu.role": "quick"}, "status": {"state": "idle"}, "title": "Quick probe"},
            },
            clock=clk,
        )

        ctx = make_ctx(tmp, hc=hc, clock=clk, config={"lang": "en", "advisor": {"profile": "deep", "max_calls": 2}})
        ctx.home.registrations.mkdir(parents=True, exist_ok=True)
        ctx.home.tasks.mkdir(parents=True, exist_ok=True)

        # Multi-folder equal project with space_id + display_name + helper + per-project advisor override
        ctx.home.registration("alpha").write_text(json.dumps({
            "name": "pm-alpha",
            "slug": "alpha",
            "project": "alpha",
            "display_name": "Alpha App",
            "task_archive": {"auto_days": 21},
            "space_id": "sp-alpha-01",
            "space_name": "Alpha App",
            "repo": str(repo_alpha),
            "folders": [
                {"path": str(repo_alpha), "alias": "alpha", "git": True, "default_branch": "main"},
                {"path": str(repo_docs), "alias": "docs", "git": False},
            ],
            "pane": "hc:t1",
            "runtime": "hc",
            "agent": "claude",
            "archived": None,
            "advisor": {"profile": "hard", "max_calls": 3},
            "approval_policy": {"allow": [{"action": "git_push_ff", "remote": "origin", "branch": "main"}]},
            "helpers": [{
                "name": "probe",
                "terminal": "t11",
                "parent": "t1",
                "owner": "pm-alpha",
                "status": "running",
                "profile": "neon-medium",
                "kind": "agy",
                "model": "gemini-4-neon",
                "effort": "medium",
                "prompt": "Inspect schema edges",
                "started": "2026-11-28 11:50",
                "for_task": "alpha-1",
            }],
        }), encoding="utf-8")

        # 0-folder project (`folders: []`, `repo: ""`, `worktrees: ""`)
        ctx.home.project("notes").ensure()
        ctx.home.registration("notes").write_text(json.dumps({
            "name": "pm-notes",
            "slug": "notes",
            "project": "notes",
            "display_name": "Notes",
            "space_id": "sp-notes-02",
            "space_name": "Notes",
            "repo": "",
            "folders": [],
            "pane": "hc:t2",
            "runtime": "hc",
            "agent": "agy",
            "archived": None,
        }), encoding="utf-8")

        # Task 1: active in_progress with plan + engine + helper
        ctx.home.task("alpha-1").write_text(json.dumps({
            "id": "alpha-1",
            "number": 1,
            "title": "Define cross-language contracts",
            "project": "alpha",
            "project_slug": "alpha",
            "folder_alias": "alpha",
            "repo": str(repo_alpha),
            "status": "in_progress",
            "owner": "pm-alpha",
            "pane": "hc:t10",
            "agent": "agy",
            "branch": "dev/p1-contracts",
            "updated": "2026-11-28 11:55",
            "worker": {"profile": "neon", "kind": "agy", "model": "gemini-4-neon", "effort": "high"},
            "plan": [
                {"title": "Author JSON schemas", "status": "done"},
                {"title": "Generate fixtures", "status": "in_progress"},
            ],
            "log": [{"at": "2026-11-28 11:50", "by": "hc:t1", "text": "dispatched status=in_progress"}],
        }), encoding="utf-8")

        # Task 2: proposed depending on alpha-1
        ctx.home.task("alpha-2").write_text(json.dumps({
            "id": "alpha-2",
            "number": 2,
            "title": "Wire consumers to fixtures",
            "project": "alpha",
            "project_slug": "alpha",
            "repo": str(repo_alpha),
            "status": "proposed",
            "owner": "pm-alpha",
            "depends_on": ["alpha-1"],
            "updated": "2026-11-28 11:56",
            "log": [],
        }), encoding="utf-8")

        # Task 3: blocked waiting on user
        ctx.home.task("alpha-3").write_text(json.dumps({
            "id": "alpha-3",
            "number": 3,
            "title": "Confirm rollout flag",
            "project": "alpha",
            "project_slug": "alpha",
            "repo": str(repo_alpha),
            "status": "blocked",
            "owner": "pm-alpha",
            "pane": "hc:t1",
            "updated": "2026-11-28 11:57",
            "log": [{"at": "2026-11-28 11:57", "by": "hc:t1", "text": "need confirmation status=blocked"}],
        }), encoding="utf-8")

        # Task 4: closed within 24h (done)
        ctx.home.task("alpha-0").write_text(json.dumps({
            "id": "alpha-0",
            "archived_at": "2026-11-27 09:01",
            "number": 4,
            "title": "Bootstrap schema folder",
            "project": "alpha",
            "project_slug": "alpha",
            "repo": str(repo_alpha),
            "status": "done",
            "owner": "pm-alpha",
            "commit": "abc1234",
            "updated": "2026-11-28 10:30",
            "worker": {"profile": "neon-medium", "kind": "agy", "model": "gemini-4-neon", "effort": "medium"},
            "log": [{"at": "2026-11-28 10:30", "by": "hc:t10", "text": "done status=done"}],
        }), encoding="utf-8")

        # QuickSession (No Workspace)
        qf = ctx.home.quick_session("q-20261128-a1b2")
        qf.ensure()
        (qf.work / "report.md").write_text("# Quick Report\n", encoding="utf-8")
        qf.session.write_text(json.dumps({
            "id": "q-20261128-a1b2",
            "title": "Inspect overlay2 disk usage",
            "title_source": "auto",
            "status": "idle",
            "profile": "standard",
            "kind": "claude",
            "model": "opus",
            "effort": "",
            "terminal": "t20",
            "pane": "hc:t20",
            "cwd": str(qf.work),
            "agent_session": None,
            "prior_sessions": [],
            "turn_count": 1,
            "scratch_files_count": 1,
            "question": None,
            "created_at": "2026-11-28 11:45:00",
            "updated_at": "2026-11-28 11:46:00",
            "last_active_ms": int(clk.time() * 1000) - 60_000,
            "archived_at": None,
            "promoted_to": None,
        }), encoding="utf-8")

        queue = Operations(ctx, "alpha")
        for version, state in enumerate(("accepted", "claimed", "running", "verifying", "succeeded",
                                         "failed", "cancelled", "uncertain", "needs_input"), 1):
            intent = {"operation": "pm.set_agent", "target": {"machine": "remote-a", "project": "project-a"},
                      "desired": {"agent_kind": "pi"}}
            receipt = queue.accept(f"message-{version}", 0, intent, 0)
            with queue.transaction(write=True) as db:
                db.execute("UPDATE operations SET state=?, version=?, updated=?, receipt=1 WHERE id=?",
                           (state, version, clk.time() + version, receipt["operation_id"]))

        with mock.patch.object(state_view, "local_tz_offset", return_value="+00:00"):
            raw = state_view.dash_state(ctx, operations=operations)

        reps = sorted(
            [(str(tmp.resolve()), "/workspace"), (str(tmp), "/workspace")],
            key=lambda kv: len(kv[0]),
            reverse=True,
        )
        sanitized = _sanitize_value(raw, reps)
        # Freeze the build fingerprint like the clock. Check the actual producer first.
        identity = runtime_identity()
        assert raw["source_sha"] == identity["source_sha"]
        assert raw["build_id"] == "sha256:" + raw["source_sha"]
        assert re.fullmatch(r"[0-9a-f]{64}", raw["source_sha"])
        sanitized["source_sha"] = "0" * 64
        sanitized["build_id"] = "sha256:" + sanitized["source_sha"]
        # Ensure deterministic ordering for pms/tasks across filesystems
        sanitized["pms"] = sorted(sanitized["pms"], key=lambda p: p["name"])
        sanitized["tasks"] = sorted(sanitized["tasks"], key=lambda t: t["id"])
        sanitized["server_tz"] = "+00:00"
        return sanitized


def build_tokens_fixture() -> dict:
    """Build a deterministic, sanitized `pm.py tokens --json` payload exercising net Saved clamping."""
    now_dt = datetime.datetime(2026, 11, 28, 12, 0, 0)
    ts_today = "2026-11-28T11:30:00.000Z"
    with _utc_timezone(), tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        repo_alpha = tmp / "repos" / "alpha"
        repo_beta = tmp / "repos" / "beta"
        wt_alpha = tmp / "worktrees" / "alpha" / "t1"
        for p in (repo_alpha, repo_beta, wt_alpha):
            p.mkdir(parents=True)

        clk = _UtcFakeClock(now_dt)
        ctx = make_ctx(tmp, clock=clk, config={"lang": "en"})
        ctx.home.registrations.mkdir(parents=True, exist_ok=True)
        ctx.home.tasks.mkdir(parents=True, exist_ok=True)

        ctx.home.registration("alpha").write_text(json.dumps({
            "name": "pm-alpha",
            "slug": "alpha",
            "project": "alpha",
            "display_name": "Alpha App",
            "repo": str(repo_alpha),
            "folders": [{"path": str(repo_alpha), "alias": "alpha", "git": True}],
            "agent": "claude",
            "agent_session": {"kind": "claude", "id": "pm-alpha-1"},
        }), encoding="utf-8")

        ctx.home.registration("beta").write_text(json.dumps({
            "name": "pm-beta",
            "slug": "beta",
            "project": "beta",
            "display_name": "Beta Lab",
            "repo": str(repo_beta),
            "folders": [{"path": str(repo_beta), "alias": "beta", "git": True}],
            "agent": "claude",
        }), encoding="utf-8")

        ctx.home.task("alpha-1").write_text(json.dumps({
            "id": "alpha-1",
            "number": 1,
            "title": "Contracts schema",
            "project": "alpha",
            "project_slug": "alpha",
            "repo": str(repo_alpha),
            "worktree": str(wt_alpha),
            "status": "in_progress",
            "session": {"kind": "claude", "id": "wrk-alpha-1"},
        }), encoding="utf-8")

        ctx.home.task("alpha-1-review").write_text(json.dumps({
            "id": "alpha-1-review",
            "review_of": "alpha-1",
            "title": "Review contracts schema",
            "project": "alpha",
            "project_slug": "alpha",
            "repo": str(repo_alpha),
            "worktree": str(wt_alpha),
            "status": "done",
            "session": {"kind": "agy", "id": "rev-agy-1"},
        }), encoding="utf-8")

        # Alpha PM (Claude): cache_read=100k -> savings = 0.1 * ($5.0 - $0.5) = $0.45
        _write_jsonl(ctx.claude_projects / claude_folder(repo_alpha) / "pm-alpha-1.jsonl", [{
            "type": "assistant",
            "timestamp": ts_today,
            "cwd": str(repo_alpha),
            "sessionId": "pm-alpha-1",
            "message": {
                "id": "msg-pm-1",
                "model": "claude-opus-4-6",
                "usage": {
                    "iterations": [
                        {"type": "message", "input_tokens": 1000, "output_tokens": 500,
                         "cache_read_input_tokens": 100_000},
                        {"type": "advisor_message", "model": "claude-opus-4-6",
                         "input_tokens": 200, "output_tokens": 100},
                    ],
                },
            },
        }])

        # Alpha worker (Claude): cache_read=1M ($4.50 discount) - 400k 5m write ($0.50 surcharge) - 100k 1h write ($0.50 surcharge) = $3.50 net
        _write_jsonl(ctx.claude_projects / claude_folder(wt_alpha) / "wrk-alpha-1.jsonl", [{
            "type": "assistant",
            "timestamp": ts_today,
            "cwd": str(wt_alpha),
            "sessionId": "wrk-alpha-1",
            "message": {
                "id": "msg-wrk-1",
                "model": "claude-opus-4-6",
                "usage": {
                    "input_tokens": 2000,
                    "output_tokens": 1000,
                    "cache_read_input_tokens": 1_000_000,
                    "cache_creation_input_tokens": 500_000,
                    "cache_creation": {
                        "ephemeral_5m_input_tokens": 400_000,
                        "ephemeral_1h_input_tokens": 100_000,
                    },
                },
            },
        }])

        # Alpha reviewer (agy, cache_write_available == False)
        agy_db = ctx.agy_dir / "conversation_summaries.db"
        agy_db.parent.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(str(agy_db))
        con.execute("CREATE TABLE conversation_summaries (conversation_id TEXT PRIMARY KEY, workspace_uris TEXT, parent_conversation_id TEXT)")
        con.execute("INSERT INTO conversation_summaries VALUES (?, ?, ?)", ("rev-agy-1", json.dumps([f"file://{wt_alpha}"]), ""))
        con.commit()
        con.close()
        _write_jsonl(ctx.agy_dir / "brain" / "rev-agy-1" / ".system_generated" / "logs" / "transcript.jsonl", [{
            "type": "PLANNER_RESPONSE",
            "status": "DONE",
            "step_index": 1,
            "created_at": ts_today,
            "model": "gemini-4-neon-high",
            "input_tokens": 5000,
            "output_tokens": 1000,
            "cache_read_tokens": 50_000,
        }])

        # Codex + pi in alpha
        _write_jsonl(ctx.codex_sessions / "2026" / "11" / "28" / "rollout-1.jsonl", [
            {"type": "session_meta", "timestamp": ts_today, "payload": {"id": "cx-1", "cwd": str(repo_alpha)}},
            {"type": "turn_context", "timestamp": ts_today, "payload": {"model": "gpt-6.1-sol"}},
            {"type": "token_usage_record", "timestamp": ts_today, "payload": {"response_id": "resp-1", "input_tokens": 2000, "cached_input_tokens": 1000, "output_tokens": 200}},
        ])
        _write_jsonl(ctx.pi_sessions / "--alpha--" / "s1.jsonl", [
            {"type": "session", "id": "pi-1", "timestamp": ts_today, "cwd": str(repo_alpha)},
            {"type": "message", "id": "pi-m1", "timestamp": ts_today, "message": {
                "role": "assistant",
                "model": "deepseek/deepseek-flash",
                "usage": {"input": 1000, "output": 100, "cacheRead": 2000, "cacheWrite": 0, "cost": {"total": 0.0012}},
            }},
        ])

        # Beta write-only turn -> negative raw delta clamped to 0.0 at rollup
        _write_jsonl(ctx.claude_projects / claude_folder(repo_beta) / "beta-wo.jsonl", [{
            "type": "assistant",
            "timestamp": ts_today,
            "cwd": str(repo_beta),
            "sessionId": "beta-wo",
            "message": {
                "id": "msg-beta-1",
                "model": "claude-opus-4-6",
                "usage": {
                    "input_tokens": 100,
                    "output_tokens": 50,
                    "cache_read_input_tokens": 0,
                    "cache_creation_input_tokens": 1_000_000,
                    "cache_creation": {"ephemeral_5m_input_tokens": 1_000_000, "ephemeral_1h_input_tokens": 0},
                },
            },
        }])

        # QuickSession (No Workspace -> __no_workspace__ bucket)
        qf = ctx.home.quick_session("q-20261128-a1b2")
        qf.ensure()
        qf.session.write_text(json.dumps({
            "id": "q-20261128-a1b2",
            "title": "Inspect overlay2 disk usage",
            "title_source": "auto",
            "status": "idle",
            "profile": "standard",
            "kind": "claude",
            "model": "opus",
            "effort": "",
            "terminal": "",
            "pane": "",
            "cwd": str(qf.work),
            "agent_session": {"kind": "claude", "id": "qk-cl-1"},
            "prior_sessions": [],
            "turn_count": 1,
            "scratch_files_count": 0,
            "question": None,
            "created_at": "2026-11-28 11:20:00",
            "updated_at": "2026-11-28 11:30:00",
            "last_active_ms": int(clk.time() * 1000) - 60_000,
            "archived_at": None,
            "promoted_to": None,
        }), encoding="utf-8")
        _write_jsonl(ctx.claude_projects / claude_folder(qf.work) / "qk-cl-1.jsonl", [{
            "type": "assistant",
            "timestamp": ts_today,
            "cwd": str(qf.work),
            "sessionId": "qk-cl-1",
            "message": {
                "id": "msg-qk-1",
                "model": "claude-opus-4-6",
                "usage": {
                    "input_tokens": 1500,
                    "output_tokens": 400,
                    "cache_read_input_tokens": 20_000,
                    "cache_creation_input_tokens": 0,
                },
            },
        }])

        # Force UTC naive->epoch behavior even on systems without time.tzset (e.g. Windows).
        data = token_analytics(ctx)
        data["scan_ms"] = 0
        return data


def build_remote_states_fixture(state_payload: dict | None = None) -> dict:
    """Build a deterministic, sanitized `remote-states.json` envelope payload."""
    state_doc = build_state_fixture() if state_payload is None else state_payload
    return {
        "contract_version": REMOTE_STATES_CONTRACT_VERSION,
        "at": int(state_doc["server_now_ms"]),
        "states": {
            "dev-box": state_doc,
        },
    }


def _dump_golden(data: dict) -> str:
    return json.dumps(data, indent=2, ensure_ascii=False) + "\n"


def _maybe_update_golden(name: str, data: dict) -> None:
    if os.environ.get("PM_UPDATE_GOLDEN") != "1":
        return
    path = fixture_path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_dump_golden(data), encoding="utf-8")


class ContractsTest(unittest.TestCase):
    def test_operation_extension_requires_explicit_negotiation(self):
        plain = build_state_fixture()
        extended = build_state_fixture(operations=True)
        for pm in plain["pms"]:
            self.assertNotIn("operations", pm)
            self.assertNotIn("operation_claims", pm)
        fields = set(("name project display_name slug space_id space_name repo folders pane runtime repo_ok status "
                      "title agent archived task_archive archived_count archived_tasks advisor approval_policy "
                      "compact_tokens conversation worktrees context_tokens receipts helpers turn turn2 supervised "
                      "undelivered counts lost").split())
        self.assertTrue(all(pm.keys() <= fields for pm in plain["pms"]))
        self.assertTrue(any(pm.keys() - fields for pm in extended["pms"]))
        example = next(pm["operations"] for pm in extended["pms"] if pm["operations"])
        _maybe_update_golden("operations", {"operations": example})
        self.assertEqual(load_fixture("operations")["operations"], example)
        self.assertTrue(any(pm["operations"] for pm in extended["pms"]))
        self.assertEqual(validate_contract("state", extended), [])
        for pm in extended["pms"]:
            pm.pop("operations")
            pm.pop("operation_claims")
        self.assertEqual(extended, plain)

    def test_state_fixture_matches_live_output_and_schema(self):
        live = build_state_fixture()
        _maybe_update_golden("state", live)
        path = fixture_path("state")
        self.assertTrue(path.is_file(), f"missing golden fixture {path}; run with PM_UPDATE_GOLDEN=1")
        golden = load_fixture("state")
        self.assertEqual(live, golden)
        self.assertEqual(validate_contract("state", live), [])
        self.assertEqual(live["contract_version"], STATE_CONTRACT_VERSION)

        by_name = {pm["name"]: pm for pm in live["pms"]}
        self.assertIn("pm-alpha", by_name)
        self.assertIn("pm-notes", by_name)
        for pm in live["pms"]:
            self.assertIsInstance(pm["worktrees"], str)
            self.assertIsInstance(pm["folders"], list)
            self.assertTrue(pm.get("space_id"))
        self.assertEqual(len(by_name["pm-alpha"]["folders"]), 2)
        self.assertEqual(by_name["pm-alpha"]["worktrees"], "/workspace/worktrees/alpha")
        self.assertEqual(by_name["pm-notes"]["folders"], [])
        self.assertEqual(by_name["pm-notes"]["worktrees"], "")
        self.assertTrue({"advisor", "task_archive", "approval_policy"}.issubset(live["capabilities"]))
        self.assertEqual(live["advisor"], {"profile": "deep", "max_calls": 2})
        self.assertTrue(any(p["name"] == "deep" for p in live["profiles"]))
        self.assertEqual(
            by_name["pm-alpha"]["advisor"],
            {"profile": "hard", "max_calls": 3, "source": "project", "override": {"profile": "hard", "max_calls": 3}},
        )
        self.assertEqual(
            by_name["pm-notes"]["advisor"],
            {"profile": "deep", "max_calls": 2, "source": "global", "override": None},
        )
        self.assertEqual(
            by_name["pm-alpha"]["approval_policy"],
            {"source": "project", "allow": [{"action": "git_push_ff", "remote": "origin", "branch": "main"}]},
        )
        self.assertEqual(
            by_name["pm-notes"]["approval_policy"],
            {"source": "default", "allow": []},
        )
        self.assertEqual(len(live["quick_sessions"]), 1)
        self.assertEqual(live["quick_sessions"][0]["id"], "q-20261128-a1b2")
        self.assertEqual(live["quick_sessions"][0]["scratch_files_count"], 1)

    def test_tokens_fixture_matches_live_output_and_schema(self):
        live = build_tokens_fixture()
        _maybe_update_golden("tokens", live)
        path = fixture_path("tokens")
        self.assertTrue(path.is_file(), f"missing golden fixture {path}; run with PM_UPDATE_GOLDEN=1")
        golden = load_fixture("tokens")
        self.assertEqual(live, golden)
        self.assertEqual(validate_contract("tokens", live), [])
        self.assertEqual(live["contract_version"], TOKENS_CONTRACT_VERSION)
        self.assertEqual(live["version"], 1)

        # Alpha worker: $4.50 read discount - $1.00 write surcharge = $3.50; PM adds $0.45; agy/codex/pi add positive read savings
        alpha_kpi = live["projects"]["alpha"]["ranges"]["today"]["kpi"]
        self.assertGreater(alpha_kpi["cache_savings_usd"], 3.9)
        self.assertEqual(alpha_kpi["estimated_cost_usd"], alpha_kpi["cost_usd"])
        self.assertGreater(alpha_kpi["weighted_tokens"], 0)
        self.assertLess(alpha_kpi["weighted_tokens"], alpha_kpi["total_tokens"])
        today = live["projects"]["alpha"]["ranges"]["today"]
        self.assertEqual(alpha_kpi["weighted_tokens"], sum(a["weighted_tokens"] for a in today["by_agent"]))
        self.assertEqual(alpha_kpi["pm_weighted_tokens"], today["pm"]["weighted_tokens"])
        self.assertEqual(sum(b["advisor_tokens"] for b in today["buckets"]), 300)
        self.assertGreater(sum(b["advisor_cost"] for b in today["buckets"]), 0)
        self.assertEqual(sum(r["total_tokens"] for r in today["by_model"] if r["is_advisor"]), 300)
        # Beta write-only turn must clamp to 0.0 (not negative)
        beta_kpi = live["projects"]["beta"]["ranges"]["today"]["kpi"]
        self.assertEqual(beta_kpi["cache_savings_usd"], 0.0)
        # QuickSession rolls into __no_workspace__ and __all__
        self.assertIn("__no_workspace__", live["projects"])
        qk_kpi = live["projects"]["__no_workspace__"]["ranges"]["today"]["kpi"]
        self.assertEqual(qk_kpi["total_tokens"], 21900)

    def test_flywheel_fixture_matches_live_output_and_schema(self):
        live = _sanitize_value(build_flywheel_fixture(), [])
        _maybe_update_golden("flywheel", live)
        path = fixture_path("flywheel")
        self.assertTrue(path.is_file(), f"missing golden fixture {path}; run with PM_UPDATE_GOLDEN=1")
        self.assertEqual(live, load_fixture("flywheel"))
        self.assertEqual(validate_contract("flywheel", live), [])
        self.assertEqual(live["contract_version"], FLYWHEEL_CONTRACT_VERSION)
        self.assertIn("__all__", live["projects"])
        for entry in live["projects"].values():
            self.assertEqual(sorted(entry["ranges"]), ["30d", "7d", "all"])

    def test_flywheel_schema_rejects_known_regressions(self):
        base = load_fixture("flywheel")

        def broken(mutate):
            data = json.loads(json.dumps(base))
            mutate(data)
            return validate_contract("flywheel", data)

        # Missing cross-project bucket, a missing window, a non-pending proposal, a proposal without slug,
        # a stringly percentile, a leaked `db_path`, and an unknown contract version all fail.
        self.assertTrue(broken(lambda d: d["projects"].pop("__all__")))
        self.assertTrue(broken(lambda d: d["projects"]["alpha"]["ranges"].pop("7d")))
        self.assertTrue(broken(lambda d: d["projects"]["alpha"]["proposals"][0].update(status="dismissed")))
        self.assertTrue(broken(lambda d: d["projects"]["__all__"]["proposals"][0].pop("slug")))
        self.assertTrue(broken(lambda d: d["projects"]["alpha"]["ranges"]["30d"]["pm_relay"].update(hop1_p50_ms="1")))
        self.assertTrue(broken(lambda d: d["projects"]["alpha"]["ranges"]["all"].update(db_path="/tmp/x")))
        self.assertTrue(broken(lambda d: d.update(contract_version=2)))
        self.assertEqual(broken(lambda d: None), [])

    def test_build_identity_tracks_shared_code_and_schemas_across_installations(self):
        with tempfile.TemporaryDirectory() as td:
            package = Path(td) / "pmlib"
            (package / "contracts").mkdir(parents=True)
            source = package / "cli.py"
            source.write_bytes(b"version = 1\n")
            first = _source_sha(package)
            source.write_bytes(b"version = 1\r\n")
            (package / "rpc.py").write_text("# standalone only", encoding="utf-8")
            self.assertEqual(_source_sha(package), first)
            source.write_bytes(b"version = 2\n")
            second = _source_sha(package)
            self.assertNotEqual(second, first)
            (package / "contracts/state.schema.json").write_text("{}", encoding="utf-8")
            self.assertNotEqual(_source_sha(package), second)

    def test_machine_extension_on_namespaced_tokens(self):
        tokens = load_fixture("tokens")
        project = tokens["projects"]["alpha"]
        row = project["ranges"]["today"]["by_task"][0]
        for obj in (tokens, project, row):
            obj["machine"] = "dev-box"
        self.assertEqual(validate_contract("tokens", tokens), [])
        for obj in (tokens, project, row):
            obj["machine"] = 42
            self.assertTrue(any("machine" in err for err in validate_contract("tokens", tokens)))
            obj["machine"] = "dev-box"

    def test_archived_tasks_limit(self):
        state = load_fixture("state")
        pm = next(pm for pm in state["pms"] if pm.get("archived_tasks"))
        pm["archived_tasks"] *= 50
        self.assertEqual(len(pm["archived_tasks"]), 50)
        self.assertEqual(validate_contract("state", state), [])
        pm["archived_tasks"].append(pm["archived_tasks"][0])
        errors = validate_contract("state", state)
        self.assertEqual(len(errors), 1)
        self.assertIn("archived_tasks: array length 51 > maxItems 50", errors[0])

    def test_remote_states_fixture_matches_schema(self):
        state_doc = build_state_fixture()
        live = build_remote_states_fixture(state_doc)
        _maybe_update_golden("remote-states", live)
        path = fixture_path("remote-states")
        self.assertTrue(path.is_file(), f"missing golden fixture {path}; run with PM_UPDATE_GOLDEN=1")
        golden = load_fixture("remote-states")
        self.assertEqual(live, golden)
        self.assertEqual(validate_contract("remote-states", live), [])
        self.assertEqual(live["contract_version"], REMOTE_STATES_CONTRACT_VERSION)

    def test_schema_rejects_known_regressions(self):
        state_doc = load_fixture("state")

        bad_wt = json.loads(json.dumps(state_doc))
        bad_wt["pms"][0]["worktrees"] = ["/workspace/worktrees/alpha"]
        self.assertTrue(any("worktrees" in err for err in validate_contract("state", bad_wt)))

        bad_ver = json.loads(json.dumps(state_doc))
        bad_ver["contract_version"] = 99
        self.assertTrue(validate_contract("state", bad_ver))

        missing_ver = json.loads(json.dumps(state_doc))
        del missing_ver["contract_version"]
        self.assertTrue(validate_contract("state", missing_ver))

        tokens_doc = load_fixture("tokens")
        neg_save = json.loads(json.dumps(tokens_doc))
        neg_save["projects"]["alpha"]["ranges"]["today"]["kpi"]["cache_savings_usd"] = -0.25
        self.assertTrue(any("cache_savings_usd" in err for err in validate_contract("tokens", neg_save)))

        # Verify v1 backward compatibility when optional weighted_tokens / estimated_cost_usd are omitted
        legacy_tokens = json.loads(json.dumps(tokens_doc))
        for proj in legacy_tokens["projects"].values():
            for sl in proj["ranges"].values():
                for k in ("weighted_tokens", "estimated_cost_usd", "pm_weighted_tokens", "pm_estimated_cost_usd"):
                    sl["kpi"].pop(k, None)
                    sl["pm"].pop(k, None)
                for pba in sl["pm"]["by_agent"].values():
                    for k in ("weighted_tokens", "estimated_cost_usd"):
                        pba.pop(k, None)
                for coll in (sl["buckets"], sl["by_model"], sl["by_task"], sl["by_agent"]):
                    for row in coll:
                        for k in ("weighted_tokens", "estimated_cost_usd", "pm_weighted_tokens", "pm_estimated_cost_usd"):
                            row.pop(k, None)
        self.assertEqual(validate_contract("tokens", legacy_tokens), [])

        remote_doc = load_fixture("remote-states")
        bare_map = dict(remote_doc["states"])
        self.assertTrue(validate_contract("remote-states", bare_map))

        missing_at = {"contract_version": 1, "states": {}}
        self.assertTrue(any("'at'" in err for err in validate_contract("remote-states", missing_at)))

        # Verify bool is not treated as integer for contract_version
        bool_ver = json.loads(json.dumps(state_doc))
        bool_ver["contract_version"] = True
        self.assertTrue(validate_contract("state", bool_ver))

        # Verify v1 backward compatibility when optional quick_sessions / advisor / profiles are omitted
        no_quick = json.loads(json.dumps(state_doc))
        no_quick.pop("quick_sessions", None)
        for field in ("source_sha", "build_id", "capabilities"):
            no_quick.pop(field, None)
        no_quick.pop("advisor", None)
        no_quick.pop("profiles", None)
        for pm in no_quick["pms"]:
            pm.pop("advisor", None)
            pm.pop("approval_policy", None)
        self.assertEqual(validate_contract("state", no_quick), [])

        # Verify v1 backward compatibility when legacy quick_sessions omit project_slug / project_name / last_activity_ms
        legacy_quick = json.loads(json.dumps(state_doc))
        for q in legacy_quick["quick_sessions"]:
            q.pop("project_slug", None)
            q.pop("project_name", None)
            q.pop("last_activity_ms", None)
        self.assertEqual(validate_contract("state", legacy_quick), [])

        # Verify project-linked quick session validates cleanly against state schema
        linked_quick = json.loads(json.dumps(state_doc))
        linked_quick["quick_sessions"][0]["project_slug"] = "alpha"
        linked_quick["quick_sessions"][0]["project_name"] = "Alpha App"
        linked_quick["quick_sessions"][0]["last_activity_ms"] = linked_quick["quick_sessions"][0]["last_active_ms"]
        self.assertEqual(validate_contract("state", linked_quick), [])

        # Verify invalid advisor source / max_calls are rejected by state schema
        bad_adv = json.loads(json.dumps(state_doc))
        bad_adv["pms"][0]["advisor"]["source"] = "invalid"
        self.assertTrue(any("source" in err for err in validate_contract("state", bad_adv)))
        bad_adv_cap = json.loads(json.dumps(state_doc))
        bad_adv_cap["advisor"]["max_calls"] = 0
        self.assertTrue(any("max_calls" in err for err in validate_contract("state", bad_adv_cap)))

        # Verify invalid approval_policy fields are rejected by state schema
        bad_pol_src = json.loads(json.dumps(state_doc))
        bad_pol_src["pms"][0]["approval_policy"]["source"] = "custom"
        self.assertTrue(any("source" in err for err in validate_contract("state", bad_pol_src)))
        bad_pol_act = json.loads(json.dumps(state_doc))
        bad_pol_act["pms"][0]["approval_policy"]["allow"][0]["action"] = "git_push_force"
        self.assertTrue(any("action" in err for err in validate_contract("state", bad_pol_act)))
        bad_pol_extra = json.loads(json.dumps(state_doc))
        bad_pol_extra["pms"][0]["approval_policy"]["allow"][0]["force"] = True
        self.assertTrue(any("force" in err for err in validate_contract("state", bad_pol_extra)))

        # Verify optional provider_catalog validates cleanly and rejects sensitive extra fields
        with_cat = json.loads(json.dumps(state_doc))
        with_cat["provider_catalog"] = {
            "labels": {"agy": "Antigravity", "codex": "My Codex"},
            "agents": [
                {
                    "kind": "mine",
                    "label": "Mine CLI",
                    "primary": True,
                    "models": [{"value": "mine-v1", "label": "Mine v1"}],
                },
            ],
            "profiles": [
                {"name": "fast-codex", "label": "Fast Codex", "kind": "codex", "model": "gpt-5-codex", "effort": "medium"},
            ],
        }
        self.assertEqual(validate_contract("state", with_cat), [])

        bad_cat_agent = json.loads(json.dumps(with_cat))
        bad_cat_agent["provider_catalog"]["agents"][0]["argv"] = ["mine"]
        self.assertTrue(any("argv" in err for err in validate_contract("state", bad_cat_agent)))

        bad_cat_profile = json.loads(json.dumps(with_cat))
        bad_cat_profile["provider_catalog"]["profiles"][0]["api_key"] = "redacted"
        self.assertTrue(any("api_key" in err for err in validate_contract("state", bad_cat_profile)))

        # Verify schemas themselves parse cleanly
        for name in ("state", "tokens", "remote-states"):
            self.assertEqual(load_schema(name)["type"], "object")

    def test_contracts_directory_is_sanitized(self):
        forbidden = re.compile(r"(/Users/|/home/|/var/folders/|C:\\\\Users\\\\|192\.168\.|100\.64\.)", re.I)
        checked = 0
        for p in sorted(CONTRACTS_DIR.rglob("*")):
            if not p.is_file() or p.suffix not in (".json", ".md"):
                continue
            checked += 1
            text = p.read_text(encoding="utf-8")
            match = forbidden.search(text)
            if match is not None:
                self.fail(f"unsanitized token {match.group(0)!r} found in {p}")
        self.assertGreaterEqual(checked, 6)

    def test_remote_states_single_writer_invariant(self):
        if REPO_ROOT is None:
            self.skipTest("standalone pmlib layout has no mods/ directory")
        writers = []
        write_pat = re.compile(r"remote-states\.json")
        mut_pat = re.compile(r"(WRITE_REMOTE_CACHE|writeTextFile\s*\([^)]*remote-states|os\.replace\(|mkstemp\([^)]*remote-states)")
        for path in sorted((REPO_ROOT / "mods").rglob("*")):
            if not path.is_file() or path.suffix not in (".js", ".mjs", ".py"):
                continue
            rel = path.relative_to(REPO_ROOT).as_posix()
            if rel.endswith(".test.mjs") or "/tests/" in rel:
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            if write_pat.search(text) and mut_pat.search(text):
                writers.append(rel)
        self.assertTrue(all(w.startswith("mods/pm-nav/") for w in writers), f"unexpected writers of remote-states.json: {writers}")
        self.assertGreaterEqual(len(writers), 1)


if __name__ == "__main__":
    unittest.main()
