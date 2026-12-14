"""Isolated tests for QuickSession project linkage, lightweight handoff, PM read-only queries, tokens, and 24h Outbox stale-scan."""
from __future__ import annotations

import datetime
import json
from pathlib import Path
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent / "src"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from fakes import FakeClock, FakeHc, make_ctx  # noqa: E402
from pmlib import cli  # noqa: E402
from pmlib.agents.sessions import claude_folder  # noqa: E402
from pmlib.contracts import validate_contract  # noqa: E402
from pmlib.errors import NotFound, Refused  # noqa: E402
from pmlib.project import stale  # noqa: E402
from pmlib.project.outbox import Outbox  # noqa: E402
from pmlib.project.turn_state import TurnTracker  # noqa: E402
from pmlib.quick.service import QuickSessions  # noqa: E402
from pmlib.quick.store import change_session, read_session, write_session  # noqa: E402
from pmlib.views import state as state_view  # noqa: E402
from pmlib.views.tokens import NO_WORKSPACE_SLUG, token_analytics  # noqa: E402


class _UtcFakeClock(FakeClock):
    """Timezone-independent FakeClock for deterministic Outbox and token timestamps."""

    def time(self) -> float:
        return self._now.replace(tzinfo=datetime.timezone.utc).timestamp()


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


class QuickProjectLinkTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.repo_a = self.root / "repos" / "repo-a"
        self.repo_a_docs = self.root / "repos" / "repo-a-docs"
        self.repo_b = self.root / "repos" / "repo-b"
        self.repo_a.mkdir(parents=True)
        self.repo_a_docs.mkdir(parents=True)
        self.repo_b.mkdir(parents=True)

        self.clk = _UtcFakeClock(datetime.datetime(2026, 12, 5, 11, 0, 0))
        self.hc = FakeHc(
            terminals={
                "pm-t1": {
                    "state": "live",
                    "labels": {"pm": "project-a"},
                    "status": {"state": "idle"},
                    "title": "PM Project A",
                    "name": "pm-project-a",
                },
                "pm-t2": {
                    "state": "live",
                    "labels": {"pm": "project-b"},
                    "status": {"state": "idle"},
                    "title": "PM Project B",
                    "name": "pm-project-b",
                },
            },
            clock=self.clk,
        )
        self.ctx = make_ctx(self.root, hc=self.hc, clock=self.clk, config={"lang": "en"})
        self.ctx.home.registrations.mkdir(parents=True, exist_ok=True)
        self.ctx.home.tasks.mkdir(parents=True, exist_ok=True)

        self._register_project(
            "project-a",
            display_name="Project A",
            repo=str(self.repo_a),
            folders=[
                {"path": str(self.repo_a), "alias": "repo-a", "git": True, "default_branch": "main"},
                {"path": str(self.repo_a_docs), "alias": "docs-a", "git": False},
            ],
            pane="hc:pm-t1",
            terminal="pm-t1",
        )
        self._register_project(
            "project-b",
            display_name="Project B",
            repo=str(self.repo_b),
            folders=[
                {"path": str(self.repo_b), "alias": "repo-b", "git": True, "default_branch": "main"},
            ],
            pane="hc:pm-t2",
            terminal="pm-t2",
        )
        self._register_project(
            "project-archived",
            display_name="Archived Project",
            repo="",
            folders=[],
            pane="",
            terminal="",
            archived="2026-12-01 08:00:00",
        )

    def _register_project(
        self,
        slug: str,
        *,
        display_name: str,
        repo: str,
        folders: list[dict],
        pane: str,
        terminal: str,
        archived: str | None = None,
    ) -> None:
        self.ctx.home.project(slug).ensure()
        self.ctx.home.registration(slug).write_text(
            json.dumps(
                {
                    "name": f"pm-{slug}",
                    "slug": slug,
                    "project": slug,
                    "display_name": display_name,
                    "repo": repo,
                    "folders": folders,
                    "pane": pane,
                    "terminal": terminal,
                    "runtime": "hc" if pane else "",
                    "agent": "claude",
                    "archived": archived,
                }
            ),
            encoding="utf-8",
        )

    def _run_cli(self, argv: list[str], *, ctx=None) -> dict:
        use_ctx = ctx or self.ctx
        use_ctx.out.clear()
        cli.main(argv, ctx=use_ctx)
        lines = [ln for ln in use_ctx.out.stdout.splitlines() if ln.strip()]
        return json.loads(lines[-1])

    def _write_claude_transcript(self, qid: str, sid: str, *, user_text: str, assistant_text: str) -> Path:
        qf = self.ctx.home.quick_session(qid)
        rec = read_session(qf)
        assert rec is not None
        cwd = str(rec["cwd"])
        folder = self.ctx.agents.claude_projects / claude_folder(cwd)
        tpath = folder / f"{sid}.jsonl"
        now_iso = self.clk.datetime_now().strftime("%Y-%m-%dT%H:%M:%SZ")
        _write_jsonl(
            tpath,
            [
                {
                    "type": "user",
                    "sessionId": sid,
                    "cwd": cwd,
                    "timestamp": now_iso,
                    "message": {"role": "user", "content": user_text},
                },
                {
                    "type": "assistant",
                    "sessionId": sid,
                    "cwd": cwd,
                    "timestamp": now_iso,
                    "message": {
                        "role": "assistant",
                        "model": "claude-opus-4-6",
                        "content": [{"type": "text", "text": assistant_text}],
                        "usage": {
                            "input_tokens": 1200,
                            "output_tokens": 300,
                            "cache_read_input_tokens": 10_000,
                            "cache_creation_input_tokens": 0,
                        },
                    },
                },
            ],
        )
        change_session(
            qf,
            lambda cur: {**(cur or {}), "agent_session": {"kind": "claude", "id": sid, "path": str(tpath)}},
        )
        return tpath

    # --- 1. Unlinked legacy compatibility & --project start ----------------------------------------------------

    def test_legacy_record_without_project_slug_is_backward_compatible(self) -> None:
        qid = "q-20261120-abcd"
        qf = self.ctx.home.quick_session(qid)
        qf.ensure()
        legacy_ms = int(self.clk.time() * 1000) - 3_600_000
        # Legacy record intentionally omits project_slug, project_name, and last_activity_ms.
        write_session(
            qf,
            {
                "id": qid,
                "title": "Legacy scratch chat",
                "title_source": "user",
                "status": "idle",
                "profile": "standard",
                "kind": "claude",
                "model": "opus",
                "effort": "",
                "machine": "",
                "terminal": "",
                "pane": "",
                "cwd": str(qf.work),
                "agent_session": None,
                "prior_sessions": [],
                "turn_count": 2,
                "scratch_files_count": 0,
                "question": None,
                "created_at": "2026-11-20 10:00:00",
                "updated_at": "2026-11-20 10:15:00",
                "last_active_ms": legacy_ms,
                "archived_at": None,
                "promoted_to": None,
            },
        )

        st = state_view.dash_state(ctx=self.ctx)
        self.assertEqual(validate_contract("state", st), [])
        row = next(q for q in st["quick_sessions"] if q["id"] == qid)
        self.assertIsNone(row["project_slug"])
        self.assertIsNone(row["project_name"])
        self.assertEqual(row["last_active_ms"], legacy_ms)
        self.assertEqual(row["last_activity_ms"], legacy_ms)

        unlinked_rows = QuickSessions(self.ctx).ls(unlinked=True)
        self.assertEqual([r["id"] for r in unlinked_rows], [qid])
        self.assertEqual(QuickSessions(self.ctx).ls(project="project-a"), [])

    def test_create_with_project_injects_folder_context_without_polluting_pm_or_ledger(self) -> None:
        svc = QuickSessions(self.ctx)

        # Fail fast on nonexistent or archived projects before creating any quick dir or terminal.
        with self.assertRaises(NotFound):
            svc.create(text="Inspect missing", project="no-such-project")
        with self.assertRaises(Refused):
            svc.create(text="Inspect archived", project="project-archived")
        self.assertEqual(list(self.ctx.home.quick.glob("*")) if self.ctx.home.quick.exists() else [], [])

        # Claude linked to multi-folder project-a
        res = self._run_cli([
            "quick", "start",
            "--project", "project-a",
            "--kind", "claude",
            "--model", "opus",
            "--text", "How does module X work?",
            "--json",
        ])
        qid = res["id"]
        self.assertEqual(res["project_slug"], "project-a")
        self.assertEqual(res["project_name"], "Project A")
        self.assertEqual(res["session"]["project_slug"], "project-a")
        self.assertEqual(res["session"]["project_name"], "Project A")
        self.assertTrue(res["cwd"].endswith(f"/quick/{qid}/work"))

        term_row = self.hc.terminals[res["terminal"]]
        self.assertEqual(
            term_row["labels"],
            {"quick": qid, "dudu.role": "quick", "quick.project": "project-a"},
        )
        # System prompt carries linked project folders for reading while keeping sandbox cwd isolated.
        idx = term_row["argv"].index("--append-system-prompt")
        sys_prompt = term_row["argv"][idx + 1]
        self.assertIn("Project A (project-a)", sys_prompt)
        self.assertIn(str(self.repo_a), sys_prompt)
        self.assertIn(str(self.repo_a_docs), sys_prompt)
        self.assertIn("Do not modify project repositories", sys_prompt)

        # agy linked to project-b receives inline guidance in delivered prompt.
        res_agy = svc.create(text="Check architecture", kind="agy", model="carbon", project="project-b")
        agy_row = self.hc.terminals[res_agy["terminal"]]
        self.assertEqual(len(agy_row["received"]), 1)
        self.assertIn("Project B (project-b)", agy_row["received"][0])
        self.assertIn(str(self.repo_b), agy_row["received"][0])

        # Zero tasks, zero Herdr spaces, zero PM conversation or mailbox pollution.
        self.assertEqual(list(self.ctx.home.tasks.glob("*.json")), [])
        self.assertEqual(self.hc.tab_calls, [])
        self.assertFalse(self.ctx.home.project("project-a").conversation.exists())
        self.assertEqual(TurnTracker(self.ctx, "project-a").pm_mailbox.active_items(), [])

    # --- 2. Mid-session link / switch / unlink & state read model ----------------------------------------------

    def test_link_switch_unlink_and_state_projection(self) -> None:
        svc = QuickSessions(self.ctx)
        created = svc.create(text="Freeform brainstorm", kind="claude", model="opus")
        qid = created["id"]
        term = created["terminal"]
        orig_active_ms = created["session"]["last_active_ms"]
        self.assertIsNone(created["project_slug"])

        # Advance clock slightly and link to project-a mid-conversation.
        self.clk.advance(60)
        linked = self._run_cli(["quick", "link", qid, "--project", "project-a", "--json"])
        self.assertEqual(linked["project_slug"], "project-a")
        self.assertEqual(linked["project_name"], "Project A")
        self.assertIsNone(linked["previous_project_slug"])
        # Linking does not kill the live terminal or alter last_active_ms.
        self.assertEqual(self.hc.terminals[term]["state"], "live")
        self.assertEqual(linked["session"]["last_active_ms"], orig_active_ms)

        # Next send injects a one-time compact project context note, and the following turn does not repeat it.
        svc.send(qid, "Now inspect repo-a")
        svc.send(qid, "Follow up question")
        received = self.hc.terminals[term]["received"]
        self.assertEqual(len(received), 2)
        self.assertIn("Linked to project Project A (project-a)", received[0])
        self.assertIn(str(self.repo_a), received[0])
        self.assertNotIn("Linked to project", received[1])

        # Switch to project-b via CLI.
        switched = self._run_cli(["quick", "link", qid, "--project", "Project B", "--json"])
        self.assertEqual(switched["project_slug"], "project-b")
        self.assertEqual(switched["project_name"], "Project B")
        self.assertEqual(switched["previous_project_slug"], "project-a")

        # state.quick_sessions stably exposes project_slug, project_name, last_active_ms, last_activity_ms.
        st = state_view.dash_state(ctx=self.ctx)
        self.assertEqual(validate_contract("state", st), [])
        entry = next(q for q in st["quick_sessions"] if q["id"] == qid)
        self.assertEqual(entry["project_slug"], "project-b")
        self.assertEqual(entry["project_name"], "Project B")
        self.assertGreater(entry["last_activity_ms"], 0)
        self.assertEqual(entry["last_activity_ms"], entry["last_active_ms"])

        # Unlink back to unlinked temporary session.
        unlinked = self._run_cli(["quick", "unlink", qid, "--json"])
        self.assertIsNone(unlinked["project_slug"])
        self.assertIsNone(unlinked["project_name"])
        self.assertEqual(unlinked["previous_project_slug"], "project-b")
        self.assertTrue(unlinked["unlinked"])

        svc.send(qid, "Back to general chat")
        self.assertNotIn("Linked to project", self.hc.terminals[term]["received"][-1])

        st_after = state_view.dash_state(ctx=self.ctx)
        entry_after = next(q for q in st_after["quick_sessions"] if q["id"] == qid)
        self.assertIsNone(entry_after["project_slug"])
        self.assertIsNone(entry_after["project_name"])

    # --- 3. Token attribution for linked & unlinked temporary sessions -----------------------------------------

    def test_token_attribution_for_linked_switched_and_unlinked_quick_sessions(self) -> None:
        svc = QuickSessions(self.ctx)
        q_linked = svc.create(text="Explore project-a", kind="claude", model="opus", project="project-a")["id"]
        q_free = svc.create(text="Free chat", kind="claude", model="opus")["id"]

        self._write_claude_transcript(
            q_linked, "sid-linked-1", user_text="Explore project-a", assistant_text="Looked at repo-a."
        )
        self._write_claude_transcript(
            q_free, "sid-free-1", user_text="Free chat", assistant_text="General answer."
        )

        # 1. Linked -> project-a (role=quick, pm_tokens=0); unlinked -> __no_workspace__; no double-counting in __all__.
        tok = token_analytics(self.ctx, range_name="today")
        self.assertEqual(validate_contract("tokens", tok), [])
        pa_today = tok["projects"]["project-a"]["ranges"]["today"]
        self.assertEqual(pa_today["kpi"]["total_tokens"], 11_500)
        self.assertEqual(pa_today["kpi"]["pm_tokens"], 0)
        self.assertEqual(len(pa_today["by_task"]), 1)
        self.assertEqual(pa_today["by_task"][0]["id"], q_linked)
        self.assertEqual(pa_today["by_task"][0]["role"], "quick")

        nw_today = tok["projects"][NO_WORKSPACE_SLUG]["ranges"]["today"]
        self.assertEqual(nw_today["kpi"]["total_tokens"], 11_500)
        self.assertEqual([r["id"] for r in nw_today["by_task"]], [q_free])

        all_today = tok["projects"]["__all__"]["ranges"]["today"]
        self.assertEqual(all_today["kpi"]["total_tokens"], 23_000)

        # 2. Switch q_linked from project-a to project-b -> moves cleanly with zero double-counting.
        svc.link(q_linked, "project-b")
        tok2 = token_analytics(self.ctx, range_name="today")
        self.assertEqual(tok2["projects"]["project-a"]["ranges"]["today"]["kpi"]["total_tokens"], 0)
        self.assertEqual(tok2["projects"]["project-b"]["ranges"]["today"]["kpi"]["total_tokens"], 11_500)
        self.assertEqual(tok2["projects"]["__all__"]["ranges"]["today"]["kpi"]["total_tokens"], 23_000)

        # 3. Unlink q_linked -> moves cleanly into __no_workspace__.
        svc.unlink(q_linked)
        tok3 = token_analytics(self.ctx, range_name="today")
        self.assertEqual(tok3["projects"]["project-b"]["ranges"]["today"]["kpi"]["total_tokens"], 0)
        self.assertEqual(tok3["projects"][NO_WORKSPACE_SLUG]["ranges"]["today"]["kpi"]["total_tokens"], 23_000)
        self.assertEqual(tok3["projects"]["__all__"]["ranges"]["today"]["kpi"]["total_tokens"], 23_000)

    # --- 4. PM read-only perception & zero side-effects --------------------------------------------------------

    def test_pm_readonly_ls_summary_and_no_side_effects(self) -> None:
        svc = QuickSessions(self.ctx)
        qa = svc.create(text="Analyze caching in repo-a", kind="claude", model="opus", project="project-a")["id"]
        qb = svc.create(text="Analyze routing in repo-b", kind="claude", model="opus", project="project-b")["id"]
        qfree = svc.create(text="Random scratch", kind="claude", model="opus")["id"]

        self._write_claude_transcript(
            qa,
            "sid-qa-1",
            user_text="Analyze caching in repo-a",
            assistant_text="Caching uses an LRU map with 60s TTL.",
        )
        qf_a = self.ctx.home.quick_session(qa)
        (qf_a.work / "cache-notes.md").write_text("# Notes\n", encoding="utf-8")

        # Make qa look 20h idle (> 12h default idle_ttl_hours) with a live terminal.
        qa_rec = read_session(qf_a)
        assert qa_rec is not None
        qa_term = qa_rec["terminal"]
        self.hc.terminals[qa_term]["status"] = {"state": "idle"}
        self.clk.advance(20 * 3600)

        # Build a PM caller context for project-a (`hc_terminal="pm-t1"`, labels={"pm": "project-a"}).
        pm_ctx = make_ctx(
            self.root,
            hc=self.hc,
            clock=self.clk,
            config={"lang": "en"},
            hc_terminal="pm-t1",
            pane="hc:pm-t1",
            env={"HC_TERMINAL_ID": "pm-t1"},
        )
        before_bytes = qf_a.session.read_bytes()

        # PM runs `quick ls --project project-a --json` -> sees only qa with recent summary, does NOT reap qa_term!
        ls_out = self._run_cli(["quick", "ls", "--project", "project-a", "--json"], ctx=pm_ctx)
        rows = ls_out["quick_sessions"]
        self.assertEqual([r["id"] for r in rows], [qa])
        self.assertEqual(rows[0]["project_slug"], "project-a")
        self.assertIn("LRU map with 60s TTL", rows[0]["recent_summary"])
        self.assertIn("Analyze caching in repo-a", rows[0]["last_prompt"])
        self.assertIn("LRU map with 60s TTL", rows[0]["last_reply"])

        # PM runs `quick summary <qa> --json` and `quick show <qa> --json`.
        summ_out = self._run_cli(["quick", "summary", qa, "--json"], ctx=pm_ctx)
        self.assertEqual(summ_out["id"], qa)
        self.assertEqual(summ_out["project_slug"], "project-a")
        self.assertEqual(summ_out["scratch_files"], ["cache-notes.md"])
        self.assertEqual(len(summ_out["recent_turns"]), 2)
        self.assertIn("LRU map with 60s TTL", summ_out["last_reply"])

        show_out = self._run_cli(["quick", "show", qa, "--json"], ctx=pm_ctx)
        self.assertEqual(show_out["id"], qa)
        self.assertEqual(len(show_out["project_folders"]), 2)
        self.assertIn("LRU map with 60s TTL", show_out["recent_summary"])

        # Strict PM read-only guarantee: live PTY was NOT reaped and session.json was NOT modified!
        self.assertEqual(self.hc.terminals[qa_term]["state"], "live")
        self.assertEqual(qf_a.session.read_bytes(), before_bytes)

        # Unlinked filter returns only qfree; project-b filter returns only qb.
        self.assertEqual([r["id"] for r in svc.ls(project="project-b")], [qb])
        self.assertEqual([r["id"] for r in svc.ls(unlinked=True)], [qfree])

    # --- 5. Lightweight user exit: send-to-pm / handoff to PM & Library ----------------------------------------

    def test_handoff_send_to_pm_and_save_to_library(self) -> None:
        svc = QuickSessions(self.ctx)
        qa = svc.create(text="Evaluate retry backoff", kind="claude", model="opus", project="project-a")["id"]
        qfree = svc.create(text="Unlinked chat", kind="claude", model="opus")["id"]
        self._write_claude_transcript(
            qa,
            "sid-handoff-1",
            user_text="Evaluate retry backoff",
            assistant_text="Recommend exponential backoff capped at 30s with jitter.",
        )
        (self.ctx.home.quick_session(qa).work / "backoff.md").write_text("details\n", encoding="utf-8")

        # Refuses unlinked session when no --project override is given.
        with self.assertRaises(Refused):
            svc.send_to_pm(qfree, text="Should fail")

        # 1. Explicit `quick send-to-pm` with custom text and idempotent msg_id.
        res1 = self._run_cli([
            "quick", "send-to-pm", qa,
            "--text", "Decision: use 30s capped exponential backoff with jitter.",
            "--msg-id", "ho-msg-1",
            "--json",
        ])
        self.assertTrue(res1["ok"])
        self.assertEqual(res1["target"], "pm")
        self.assertEqual(res1["project_slug"], "project-a")
        self.assertEqual(res1["msg_id"], "ho-msg-1")
        self.assertIn("Decision: use 30s capped exponential backoff", res1["text"])

        # Enqueued into PM mailbox and recorded in conversation.jsonl; zero tasks created.
        mb = TurnTracker(self.ctx, "project-a").pm_mailbox
        active = mb.active_items()
        self.assertEqual(len(active), 1)
        self.assertIn(qa, active[0].envelope.body["text"])
        conv_lines = [
            json.loads(ln)
            for ln in self.ctx.home.project("project-a").conversation.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        self.assertEqual(len(conv_lines), 1)
        self.assertEqual(conv_lines[0]["type"], "user")
        self.assertEqual(list(self.ctx.home.tasks.glob("*.json")), [])

        # Repeating same msg_id is idempotent (no duplicate mailbox item).
        res1_dup = svc.send_to_pm(
            qa,
            text="Decision: use 30s capped exponential backoff with jitter.",
            msg_id="ho-msg-1",
        )
        self.assertTrue(res1_dup["ok"])
        self.assertEqual(len(mb.active_items()), 1)

        # 2. Auto-summary `quick handoff --to pm` (zero LLM tokens, uses transcript + scratch files).
        res_auto = self._run_cli(["quick", "handoff", qa, "--to", "pm", "--msg-id", "ho-msg-2", "--json"])
        self.assertIn("exponential backoff capped at 30s", res_auto["text"])
        self.assertIn("backoff.md", res_auto["text"])

        # 3. `quick handoff --to library` saves Markdown under projects/project-a/docs/ without PM chatter.
        conv_before = self.ctx.home.project("project-a").conversation.read_text(encoding="utf-8")
        lib_res = self._run_cli([
            "quick", "handoff", qa,
            "--to", "library",
            "--path", "notes/retry-backoff.md",
            "--if-version", "new",
            "--json",
        ])
        self.assertTrue(lib_res["ok"])
        self.assertEqual(lib_res["target"], "library")
        self.assertEqual(lib_res["doc"]["root"], "docs")
        self.assertEqual(lib_res["doc"]["path"], "notes/retry-backoff.md")
        self.assertTrue(lib_res["doc"]["created"])
        saved_file = self.ctx.home.project("project-a").docs / "notes" / "retry-backoff.md"
        self.assertTrue(saved_file.is_file())
        saved_text = saved_file.read_text(encoding="utf-8")
        self.assertIn(qa, saved_text)
        self.assertIn("exponential backoff capped at 30s", saved_text)
        self.assertEqual(self.ctx.home.project("project-a").conversation.read_text(encoding="utf-8"), conv_before)

        # Conflict check when `--if-version new` is re-submitted on existing Library doc -> CLI exits 4.
        self.ctx.out.clear()
        with self.assertRaises(SystemExit) as cm:
            cli.main(
                ["quick", "handoff", qa, "--to", "library", "--path", "notes/retry-backoff.md", "--if-version", "new", "--json"],
                ctx=self.ctx,
            )
        self.assertEqual(cm.exception.code, 4)
        self.assertEqual(json.loads(self.ctx.out.stdout.strip())["error"], "conflict")

        # Handoff receipts are recorded on session.json.
        rec = read_session(self.ctx.home.quick_session(qa))
        assert rec is not None
        self.assertEqual(len(rec.get("handoffs") or []), 3)
        self.assertEqual([h["target"] for h in rec["handoffs"]], ["pm", "pm", "library"])

        # PM offline check: kill pm-t2 and verify send-to-pm refuses cleanly.
        self.hc.kill("pm-t2")
        qb = svc.create(text="Draft for project-b", kind="claude", project="project-b")["id"]
        with self.assertRaises(Refused):
            svc.send_to_pm(qb, text="Hello offline PM")

    # --- 6. P2 Outbox 24h stale-scan (zero LLM tokens, daily cap, snooze, mute, auto-resolved) -----------------

    def test_p2_outbox_stale_scan_includes_linked_quick_sessions_with_snooze_mute_and_recheck(self) -> None:
        svc = QuickSessions(self.ctx)
        now_ms = int(self.clk.time() * 1000)

        def _make_quick(title: str, *, project: str = "", status: str = "idle", idle_hours: float = 30.0,
                        archived: bool = False, promoted_to: str | None = None) -> str:
            res = svc.create(text="", title=title, kind="claude", project=project)
            qid = res["id"]
            qf = self.ctx.home.quick_session(qid)
            ts_ms = int(now_ms - idle_hours * 3_600_000)

            def _patch(cur):
                assert cur is not None
                cur["status"] = "archived" if archived else status
                cur["archived_at"] = "2026-12-04 09:00:00" if archived else None
                cur["promoted_to"] = promoted_to
                cur["last_active_ms"] = ts_ms
                return cur

            change_session(qf, _patch)
            return qid

        q_stale_1 = _make_quick("Stale API design chat", project="project-a", idle_hours=30)
        q_stale_2 = _make_quick("Stale cache review chat", project="project-a", idle_hours=26)
        _q_fresh = _make_quick("Fresh chat", project="project-a", idle_hours=5)
        _q_working = _make_quick("Currently working", project="project-a", status="working", idle_hours=40)
        _q_archived = _make_quick("Archived chat", project="project-a", idle_hours=48, archived=True)
        _q_promoted = _make_quick("Promoted chat", project="project-a", idle_hours=48, promoted_to="project-b")
        _q_other_proj = _make_quick("Other project chat", project="project-b", idle_hours=48)
        _q_unlinked = _make_quick("Unlinked scratch chat", project="", idle_hours=48)

        # Also add one stale proposal task in project-a to verify merging into 1 card!
        self.ctx.home.task("project-a-prop").write_text(
            json.dumps({
                "id": "project-a-prop",
                "number": 7,
                "title": "Proposed cleanup",
                "project": "project-a",
                "project_slug": "project-a",
                "repo": str(self.repo_a),
                "status": "proposed",
                "updated": "2026-12-03 09:00",
                "log": [],
            }),
            encoding="utf-8",
        )

        # 1. stale_items finds exactly the 2 linked stale quick sessions + 1 proposal (zero false positives).
        items = stale.stale_items(self.ctx, "project-a", now_ms)
        self.assertEqual(
            [(it["item"], it["kind"]) for it in items],
            [
                ("task:project-a-prop", "proposal"),
                (f"quick:{q_stale_1}", "quick_session"),
                (f"quick:{q_stale_2}", "quick_session"),
            ],
        )

        # 2. Outbox policy (UTC, outside quiet hours) -> scan merges all 3 into <= 1 reminder card, wake=False (0 tokens).
        box = Outbox(self.ctx, "project-a")
        box.set_policy(quiet="22:00-09:00", tz="UTC", daily_cap=1)
        created = stale.scan(self.ctx, "project-a", outbox=box, now_ms=now_ms)
        self.assertEqual(len(created), 3)

        conv_events = [
            json.loads(ln)
            for ln in self.ctx.home.project("project-a").conversation.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        self.assertEqual(len(conv_events), 1)
        card = conv_events[0]
        self.assertEqual(card["type"], "reminder")
        self.assertIs(card["wake"], False)
        self.assertEqual(card["source"], "outbox")
        self.assertEqual(card["topic"], "stale")
        self.assertIn("temp session", card["text"])
        self.assertEqual(
            sorted(it["item"] for it in card["items"]),
            sorted([f"quick:{q_stale_1}", f"quick:{q_stale_2}", "task:project-a-prop"]),
        )
        # Zero PM wakeup / zero mailbox entries (zero LLM tokens).
        self.assertEqual(TurnTracker(self.ctx, "project-a").pm_mailbox.active_items(), [])

        # Re-scanning same day creates nothing and sends no second card (daily_cap=1 + dedupe_key).
        self.assertEqual(stale.scan(self.ctx, "project-a", outbox=box, now_ms=now_ms + 3_600_000), [])
        conv_events_same_day = [
            json.loads(ln)
            for ln in self.ctx.home.project("project-a").conversation.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        self.assertEqual(len(conv_events_same_day), 1)

        # 3. Mute single quick session (`--item quick:<q_stale_1>`) & snooze `quick:<q_stale_2>` for 2d via CLI.
        self._run_cli(["outbox", "mute", "--project", "project-a", "--item", f"quick:{q_stale_1}", "--json"])
        self._run_cli(["outbox", "snooze", "--project", "project-a", "--item", f"quick:{q_stale_2}", "--for", "2d", "--json"])

        # Advance 1 day (still within 2d snooze for q_stale_2; q_stale_1 is muted):
        # _q_fresh has now crossed 24h (29h idle), while q_stale_1 (muted) & q_stale_2 (snoozed) are held!
        self.clk.advance(24 * 3600)
        stale.scan(self.ctx, "project-a", outbox=box)
        conv_day2 = [
            json.loads(ln)
            for ln in self.ctx.home.project("project-a").conversation.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        self.assertEqual(len(conv_day2), 2)
        day2_items = [it["item"] for it in conv_day2[-1]["items"]]
        self.assertEqual(sorted(day2_items), sorted(["task:project-a-prop", f"quick:{_q_fresh}"]))
        self.assertNotIn(f"quick:{q_stale_1}", day2_items)
        self.assertNotIn(f"quick:{q_stale_2}", day2_items)

        # 4. Project-wide mute suppresses all reminders on day 3.
        self._run_cli(["outbox", "mute", "--project", "project-a", "--project-wide", "--json"])
        self.clk.advance(24 * 3600)
        stale.scan(self.ctx, "project-a", outbox=box)
        conv_day3 = [
            json.loads(ln)
            for ln in self.ctx.home.project("project-a").conversation.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        self.assertEqual(len(conv_day3), 2)

        # 5. Unmute project-wide; verify quiet-hours hold + auto-`resolved` recheck when quick session is archived/unlinked!
        self._run_cli(["outbox", "unmute", "--project", "project-a", "--project-wide", "--json"])
        self._run_cli(["outbox", "unmute", "--project", "project-a", "--item", f"quick:{q_stale_1}", "--json"])
        self._run_cli(["outbox", "mute", "--project", "project-a", "--item", "task:project-a-prop", "--json"])

        # Set clock to quiet hours (23:00 UTC) so scan queues without sending yet.
        self.clk._now = datetime.datetime(2026, 12, 8, 23, 0, 0)
        stale.scan(self.ctx, "project-a", outbox=box)
        status_quiet = box.status()
        self.assertTrue(any(q["item_key"] == f"quick:{q_stale_1}" and q["reason"] == "quiet_hours" for q in status_quiet["queued"]))
        self.assertTrue(any(q["item_key"] == f"quick:{q_stale_2}" and q["reason"] == "quiet_hours" for q in status_quiet["queued"]))

        # Before morning dispatch: user unlinks q_stale_1, archives q_stale_2, and touches _q_fresh!
        svc.unlink(q_stale_1)
        svc.archive(q_stale_2)
        svc.archive(_q_fresh)

        # Morning arrives (09:30 UTC) -> dispatch rechecks under lock, drops both as `resolved`, sends 0 cards!
        self.clk._now = datetime.datetime(2026, 12, 9, 9, 30, 0)
        sent_morning = box.dispatch()
        self.assertEqual(sent_morning, [])
        done_items = box.status(include_done=True)["items"]
        resolved_keys = {it["item_key"] for it in done_items if it["state"] == "dropped" and it["reason"] == "resolved"}
        self.assertIn(f"quick:{q_stale_1}", resolved_keys)
        self.assertIn(f"quick:{q_stale_2}", resolved_keys)

    def test_zh_stale_label_and_unregistered_project_token_fallback(self) -> None:
        zh_ctx = make_ctx(self.root, hc=self.hc, clock=self.clk, config={"lang": "zh"})
        svc = QuickSessions(zh_ctx)
        qa = svc.create(text="检查项目 A 的日志", kind="claude", model="opus", project="project-a")["id"]
        row_argv = self.hc.terminals[read_session(zh_ctx.home.quick_session(qa))["terminal"]]["argv"]  # type: ignore[index]
        sys_prompt = row_argv[row_argv.index("--append-system-prompt") + 1]
        self.assertIn("【临时会话 · 关联项目 Project A（project-a）】", sys_prompt)

        # Make qa idle 26h and verify zh stale reminder card says "临时会话".
        now_ms = int(self.clk.time() * 1000)
        change_session(
            zh_ctx.home.quick_session(qa),
            lambda cur: {**(cur or {}), "status": "idle", "last_active_ms": now_ms - 26 * 3_600_000},
        )
        box = Outbox(zh_ctx, "project-a")
        box.set_policy(quiet="off", tz="UTC", daily_cap=1)
        stale.scan(zh_ctx, "project-a", outbox=box, now_ms=now_ms)
        ev = json.loads(zh_ctx.home.project("project-a").conversation.read_text(encoding="utf-8").splitlines()[-1])
        self.assertIn("临时会话", ev["text"])
        self.assertIs(ev["wake"], False)

        # Unregistered project_slug falls back cleanly to __no_workspace__ in token analytics and stored name in state.
        q_ghost = svc.create(text="Ghost project chat", kind="claude", model="opus")["id"]
        self._write_claude_transcript(q_ghost, "sid-ghost-1", user_text="Ghost", assistant_text="Reply")
        change_session(
            zh_ctx.home.quick_session(q_ghost),
            lambda cur: {**(cur or {}), "project_slug": "project-deleted", "project_name": "Deleted Project"},
        )
        tok = token_analytics(zh_ctx, range_name="today")
        self.assertIn(NO_WORKSPACE_SLUG, tok["projects"])
        nw_ids = [r["id"] for r in tok["projects"][NO_WORKSPACE_SLUG]["ranges"]["today"]["by_task"]]
        self.assertIn(q_ghost, nw_ids)
        st = state_view.dash_state(ctx=zh_ctx)
        ghost_row = next(q for q in st["quick_sessions"] if q["id"] == q_ghost)
        self.assertEqual(ghost_row["project_slug"], "project-deleted")
        self.assertEqual(ghost_row["project_name"], "Deleted Project")


if __name__ == "__main__":
    unittest.main()
