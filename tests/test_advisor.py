"""Unit tests for cross-model Advisor mode (`pm.py advise` / `pmlib/helpers/advisor.py`).

Covers:
- First call spawning read-only `advisor` helper (`--disallowedTools`, `helper.*` labels, read-only preamble)
  with controlled-length `--diff` and `--files` packaging (including truncation & binary guards)
- Profile resolution priority (`--profile` > `advisor.profile` > `advisor_profile` > clear error)
- Second call reusing the same live `advisor` helper terminal (prompt cache preserved)
- Auto-rebuild when advisor terminal exits while preserving persisted `calls_used`
- Budget guardrail (`advisor.max_calls=2` default + custom) blocking over-limit calls and `--force` override
- Stop hook capture, `helper done` round completion, and screen/turn fallback without killing the persistent session
- `HelperWatcher.look()` keeping idle advisor helpers alive between rounds
- Depth guard (helper/advisor cannot call `pm.py advise`)
- CLI `pm.py advise` plain stdout and `--json` output (`{advice, calls_used, max_calls, helper, profile}`)
- Parent task `retire` and `land` cleaning up the live `advisor` helper terminal
"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPTS = Path(__file__).resolve().parent.parent / "src"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from pmlib import cli
from pmlib.errors import NotFound, Refused
from pmlib.gitrepo import GitRepo
from pmlib.helpers.advisor import AdviseRequest, Advisor
from pmlib.helpers.config import (
    ADVISOR_DIFF_MAX,
    ADVISOR_FILE_MAX,
    advisor_max_calls_for,
    resolve_advisor_spec,
)
from pmlib.helpers.records import helper_entries
from pmlib.helpers.service import Helpers
from pmlib.helpers.watch import HelperWatcher
from pmlib.home import project_slug
from pmlib.landing import LandRequest, Landing
from pmlib.workers.service import Workers
from tests.fakes import FakeClock, FakeHc, FakeProcs, make_ctx, run_main


def _git(cwd: Path, *args: str) -> str:
    res = subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, text=True, check=True)
    return res.stdout.strip()


def _init_repo(repo: Path) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Test")
    _git(repo, "config", "user.email", "test@example.invalid")
    (repo / "app.py").write_text("def hello():\n    return 'v1'\n", encoding="utf-8")
    _git(repo, "add", "app.py")
    _git(repo, "commit", "-m", "init")


class AdvisorModeTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.home_dir = self.root / "ledger"
        self.repo = self.root / "demo"
        _init_repo(self.repo)
        self.slug = project_slug(str(self.repo))
        self.cfg: dict = {
            "advisor": {"profile": "fable-adv", "max_calls": 2},
            "profiles": {
                "fable-adv": {"kind": "claude", "model": "fable", "effort": "high"},
                "opus-high": {"kind": "claude", "model": "opus", "effort": "high"},
                "agy-adv": {"kind": "agy", "model": "gemini-4-neon-high"},
            },
            "agents": {
                "agy": {"argv": ["agy", "--dangerously-skip-permissions"], "model": ["--model", "{}"], "effort": []},
            },
        }
        self.clock = FakeClock("2026-11-30 01:30:00", mono=100.0)
        self.hc = FakeHc(clock=self.clock)
        self.procs = FakeProcs(self.home_dir)
        self.pm_term = "t1"
        self.worker_term = "t2"
        self.task_id = f"{self.slug}-work"
        self.hc.terminals[self.pm_term] = {
            "address": self.pm_term, "name": f"pm-{self.slug}", "state": "live",
            "labels": {"pm": self.repo.name}, "status": {"state": "idle"}, "turn": 1,
        }
        self.hc.terminals[self.worker_term] = {
            "address": self.worker_term, "name": "worker-1", "state": "live",
            "labels": {"task": self.task_id}, "status": {"state": "working"}, "turn": 1,
        }
        self.pm_ctx = self._ctx_for(self.pm_term)
        self.pm_ctx.store.change_registration(self.slug, lambda _: {
            "name": f"pm-{self.slug}", "project": self.repo.name, "repo": str(self.repo),
            "runtime": "hc", "terminal": self.pm_term, "pane": f"hc:{self.pm_term}", "claimed": self.clock.now(),
        })
        self.pm_ctx.store.change_task(self.task_id, lambda _: {
            "id": self.task_id, "title": "Feature work", "project": self.repo.name, "repo": str(self.repo),
            "status": "in_progress", "owner": "pm", "base": "main", "pane": f"hc:{self.worker_term}",
            "worktree": str(self.repo), "created": self.clock.now(), "updated": self.clock.now(),
            "log": [], "dispatched": True,
        })

    def _ctx_for(self, term: str, *, env: dict[str, str] | None = None, cfg: dict | None = None):
        return make_ctx(
            self.home_dir,
            pane=f"hc:{term}" if term else "",
            hc_terminal=term,
            hc=self.hc,
            git=GitRepo(worktree_base=self.root / "worktrees"),
            clock=self.clock,
            procs=self.procs,
            config=self.cfg if cfg is None else cfg,
            env=env or {},
        )

    def _install_auto_reply(self, replies: list[str], *, mode: str = "stop_hook") -> list[tuple[str, str]]:
        """Intercept `FakeHc.send` to simulate an advisor answering each sent prompt."""
        captured: list[tuple[str, str]] = []
        orig_send = self.hc.send

        def _responding_send(term: str, text: str, **kw):
            out = orig_send(term, text, **kw)
            if out and out.get("started"):
                captured.append((term, text))
                reply = replies.pop(0) if replies else "Default advice."
                row = self.hc._mutable_dict(term)
                assert row is not None
                row["turn"] = int(row.get("turn") or 0) + 1
                row["status"] = {"state": "idle"}
                if mode == "stop_hook":
                    hctx = self._ctx_for(term, env={"CLAUDE_CODE_SESSION_ID": f"adv-{term}"})
                    Helpers(hctx).handle_stop_hook({
                        "hook_event_name": "Stop",
                        "stop_hook_active": False,
                        "last_assistant_message": reply,
                    })
                elif mode == "helper_done":
                    hctx = self._ctx_for(term)
                    Helpers(hctx).done(text=reply)
                elif mode == "screen":
                    prev = str(row.get("screen") or "")
                    row["screen"] = (prev + "\n" + reply).strip()
            return out

        self.hc.send = _responding_send  # type: ignore[method-assign]
        return captured

    def test_profile_resolution_priority_and_clear_error_when_unconfigured(self) -> None:
        # 1. Explicit --profile overrides config.
        spec = resolve_advisor_spec(self.pm_ctx, "opus-high")
        self.assertEqual((spec.profile, spec.kind, spec.model, spec.effort), ("opus-high", "claude", "opus", "high"))

        # 2. Config advisor.profile used when --profile omitted.
        spec_cfg = resolve_advisor_spec(self.pm_ctx, None)
        self.assertEqual((spec_cfg.profile, spec_cfg.kind, spec_cfg.model), ("fable-adv", "claude", "fable"))

        # 3. Config top-level advisor_profile fallback.
        legacy_cfg = {**self.cfg, "advisor": {}, "advisor_profile": "opus-high"}
        spec_legacy = resolve_advisor_spec(self._ctx_for(self.worker_term, cfg=legacy_cfg), None)
        self.assertEqual(spec_legacy.profile, "opus-high")

        # 4. Unconfigured raises Refused with clear guidance.
        empty_cfg = {"profiles": self.cfg["profiles"]}
        with self.assertRaises(Refused) as cm:
            resolve_advisor_spec(self._ctx_for(self.worker_term, cfg=empty_cfg), None)
        self.assertIn("advisor", str(cm.exception))
        self.assertIn("--profile", str(cm.exception))

        # 5. Unknown profile raises Refused.
        with self.assertRaises(Refused) as cm2:
            resolve_advisor_spec(self.pm_ctx, "no-such-profile")
        self.assertIn("no profile no-such-profile", str(cm2.exception))

    def test_first_call_spawns_readonly_advisor_with_diff_and_files_truncation(self) -> None:
        # Create a large git diff and both large text + binary files for --diff / --files.
        big_lines = "\n".join(f"line_{i} = {'x' * 120}" for i in range(250)) + "\n"
        (self.repo / "app.py").write_text(big_lines, encoding="utf-8")
        big_file = self.repo / "notes.txt"
        big_file.write_text("A" * (ADVISOR_FILE_MAX + 500), encoding="utf-8")
        bin_file = self.repo / "blob.bin"
        bin_file.write_bytes(b"\x00\x01\x02binary")

        captured = self._install_auto_reply(["Use lock ordering A -> B."], mode="stop_hook")
        wctx = self._ctx_for(self.worker_term)
        res = Advisor(wctx).advise(AdviseRequest(
            ask="How should we avoid deadlock here?",
            diff=True,
            files=("notes.txt", "blob.bin"),
            repo=str(self.repo),
        ))

        self.assertEqual(res.advice, "Use lock ordering A -> B.")
        self.assertEqual(res.calls_used, 1)
        self.assertEqual(res.max_calls, 2)
        self.assertEqual(res.helper, "advisor")
        self.assertEqual(res.profile, "fable-adv")
        self.assertFalse(res.reused)
        self.assertTrue(res.terminal)

        # Verify read-only helper terminal creation, labels, parent, and --disallowedTools.
        term_row = self.hc.terminals[res.terminal]
        self.assertEqual(term_row["state"], "live")
        self.assertEqual(term_row.get("parent"), self.worker_term)
        self.assertEqual(term_row["labels"]["helper.of"], self.task_id)
        self.assertEqual(term_row["labels"]["helper"], "advisor")
        self.assertEqual(term_row["labels"]["helper.project"], self.slug)
        self.assertEqual(term_row["labels"]["helper.mode"], "advisor")
        self.assertIn("--disallowedTools", term_row["argv"])
        self.assertIn("Edit,NotebookEdit", term_row["argv"])

        # Verify opening prompt carried read-only preamble + truncated diff + truncated file + binary notice.
        self.assertEqual(len(captured), 1)
        sent_term, sent_text = captured[0]
        self.assertEqual(sent_term, res.terminal)
        self.assertIn("STRICTLY READ-ONLY ADVISOR", sent_text)
        self.assertIn("How should we avoid deadlock here?", sent_text)
        self.assertIn("Workspace Diff", sent_text)
        self.assertIn("app.py", sent_text)
        self.assertIn(f"git diff truncated: showing {ADVISOR_DIFF_MAX}", sent_text)
        self.assertIn("Attached Files", sent_text)
        self.assertIn(f"file notes.txt truncated: showing {ADVISOR_FILE_MAX}", sent_text)
        self.assertIn("[binary file omitted:", sent_text)

        # Verify persisted metadata & archived round file.
        task = wctx.store.task(self.task_id)
        assert task is not None
        self.assertEqual(task["advisor"]["calls"], 1)
        entries = helper_entries(task)
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0]["mode"], "advisor")
        self.assertEqual(entries[0]["status"], "running")
        self.assertTrue((Path(res.result).parent / "advisor-round-1.md").is_file())

    def test_second_call_reuses_same_helper_and_budget_guardrail_with_force(self) -> None:
        captured = self._install_auto_reply(
            ["Advice round 1", "Advice round 2", "Advice round 3 (forced)"],
            mode="helper_done",
        )
        wctx = self._ctx_for(self.worker_term)
        svc = Advisor(wctx)

        # Call 1: spawns advisor terminal.
        r1 = svc.advise(AdviseRequest(ask="First architecture question", repo=str(self.repo)))
        self.assertFalse(r1.reused)
        self.assertEqual(r1.calls_used, 1)
        self.assertEqual(r1.advice, "Advice round 1")
        term1 = r1.terminal

        # HelperWatcher must NOT kill idle persistent advisor helper between rounds.
        HelperWatcher(self.pm_ctx).look(str(self.repo), {})
        self.assertEqual(self.hc.terminals[term1]["state"], "live")

        # Call 2: reuses the exact same terminal without re-spawning or repeating full preamble.
        r2 = svc.advise(AdviseRequest(ask="Follow-up edge case", repo=str(self.repo)))
        self.assertTrue(r2.reused)
        self.assertEqual(r2.terminal, term1)
        self.assertEqual(r2.calls_used, 2)
        self.assertEqual(r2.advice, "Advice round 2")
        self.assertEqual(len(helper_entries(wctx.store.task(self.task_id))), 1)
        self.assertNotIn("System Preamble (STRICTLY READ-ONLY ADVISOR)", captured[1][1])
        self.assertIn("Follow-up edge case", captured[1][1])

        # Call 3 without --force: blocked by max_calls=2 budget guardrail.
        with self.assertRaises(Refused) as cm:
            svc.advise(AdviseRequest(ask="Third question over budget", repo=str(self.repo)))
        self.assertIn("2/2", str(cm.exception))
        self.assertIn("--force", str(cm.exception))
        self.assertEqual(len(captured), 2)

        # Call 3 with --force: allowed and still reuses the same live advisor terminal.
        r3 = svc.advise(AdviseRequest(ask="Urgent override question", force=True, repo=str(self.repo)))
        self.assertTrue(r3.reused)
        self.assertEqual(r3.terminal, term1)
        self.assertEqual(r3.calls_used, 3)
        self.assertEqual(r3.max_calls, 2)
        self.assertEqual(r3.advice, "Advice round 3 (forced)")
        self.assertEqual(len(captured), 3)

    def test_auto_rebuild_after_advisor_exit_preserves_call_budget(self) -> None:
        self._install_auto_reply(["Round 1 answer", "Round 2 after rebuild"], mode="stop_hook")
        wctx = self._ctx_for(self.worker_term)
        svc = Advisor(wctx)

        r1 = svc.advise(AdviseRequest(ask="Initial question", repo=str(self.repo)))
        term1 = r1.terminal
        self.assertEqual(r1.calls_used, 1)

        # Simulate the advisor terminal crashing / exiting.
        self.hc.terminals[term1]["state"] = "exited"

        # Call 2 automatically rebuilds a new advisor terminal and preserves calls_used=2.
        r2 = svc.advise(AdviseRequest(ask="Second question after exit", repo=str(self.repo)))
        self.assertFalse(r2.reused)
        self.assertNotEqual(r2.terminal, term1)
        self.assertEqual(r2.calls_used, 2)
        self.assertEqual(r2.advice, "Round 2 after rebuild")

        # Persisted budget is now 2/2 -> next call without --force must still be blocked.
        with self.assertRaises(Refused):
            svc.advise(AdviseRequest(ask="Should be blocked", repo=str(self.repo)))

    def test_cli_json_plain_from_file_screen_fallback_and_depth_guard(self) -> None:
        self._install_auto_reply(["Use atomic rename.", "Keep lease short."], mode="screen")
        qfile = self.repo / "question.md"
        qfile.write_text("Explain crash safety for state writes.", encoding="utf-8")

        # 1. CLI --json with --from-file on unhooked runtime (screen extraction path).
        wctx = self._ctx_for(self.worker_term)
        cli.main(
            ["advise", "--from-file", str(qfile), "--profile", "agy-adv", "--json", "--repo", str(self.repo)],
            ctx=wctx,
        )
        payload = json.loads(wctx.out.stdout)
        self.assertEqual(payload["advice"], "Use atomic rename.")
        self.assertEqual(payload["calls_used"], 1)
        self.assertEqual(payload["max_calls"], 2)
        self.assertEqual(payload["helper"], "advisor")
        self.assertEqual(payload["profile"], "agy-adv")
        self.assertFalse(payload["reused"])
        adv_term = payload["terminal"][3:]

        # 2. CLI plain stdout prints advice directly.
        wctx2 = self._ctx_for(self.worker_term)
        cli.main(["advise", "--ask", "And lease TTL?", "--profile", "agy-adv", "--repo", str(self.repo)], ctx=wctx2)
        self.assertEqual(wctx2.out.stdout.strip(), "Keep lease short.")

        # 3. Depth guard: advisor helper itself cannot call `pm.py advise`.
        hctx = self._ctx_for(adv_term)
        with self.assertRaises(Refused) as cm:
            Advisor(hctx).advise(AdviseRequest(ask="Nested call", profile="agy-adv", repo=str(self.repo)))
        self.assertIn("depth", str(cm.exception))

    def test_parent_task_retire_and_land_clean_up_advisor_helper(self) -> None:
        self._install_auto_reply(["Retire advice", "Land advice"], mode="stop_hook")

        # Part A: `pm.py retire` kills live advisor helper and marks it exited.
        wctx = self._ctx_for(self.worker_term)
        r_ret = Advisor(wctx).advise(AdviseRequest(ask="Check before retire", repo=str(self.repo)))
        adv_ret_term = r_ret.terminal
        self.assertEqual(self.hc.terminals[adv_ret_term]["state"], "live")

        Workers(self.pm_ctx).retire(self.task_id, force=True)
        self.assertEqual(self.hc.terminals[adv_ret_term]["state"], "exited")
        ret_helpers = helper_entries(self.pm_ctx.store.task(self.task_id))
        self.assertEqual(ret_helpers[-1]["status"], "exited")
        self.assertTrue(ret_helpers[-1]["ended"])

        # Part B: `pm.py land` merges branch, retires task, and cleans up live advisor helper.
        branch = "feat/advisor-land"
        wt = self.root / "wt-land"
        _git(self.repo, "worktree", "add", "-b", branch, str(wt), "main")
        (wt / "feature.txt").write_text("ok\n", encoding="utf-8")
        _git(wt, "add", "feature.txt")
        _git(wt, "commit", "-m", "feat: add feature")
        sha = _git(wt, "rev-parse", "--short", "HEAD")

        verify_file = self.pm_ctx.home.project(self.slug).verify
        verify_file.parent.mkdir(parents=True, exist_ok=True)
        verify_file.write_text("true\n", encoding="utf-8")

        land_task = f"{self.slug}-land-test"
        land_worker = "t20"
        self.hc.terminals[land_worker] = {
            "address": land_worker, "name": "worker-land", "state": "live",
            "cwd": str(wt), "labels": {"task": land_task}, "status": {"state": "idle"}, "turn": 1,
        }
        self.pm_ctx.store.change_task(land_task, lambda _: {
            "id": land_task, "title": "Landable feature", "project": self.repo.name, "repo": str(self.repo),
            "status": "review", "owner": "pm", "base": "main", "branch": branch, "commit": sha,
            "pane": f"hc:{land_worker}", "worktree": str(wt), "created": self.clock.now(),
            "updated": self.clock.now(), "log": [], "dispatched": True,
        })

        lw_ctx = self._ctx_for(land_worker)
        r_land = Advisor(lw_ctx).advise(AdviseRequest(ask="Final check before land", repo=str(self.repo)))
        adv_land_term = r_land.terminal
        self.assertEqual(self.hc.terminals[adv_land_term]["state"], "live")

        Landing(self.pm_ctx).land(LandRequest(id=land_task))
        self.assertEqual(self.hc.terminals[adv_land_term]["state"], "exited")
        landed_task = self.pm_ctx.store.task(land_task)
        assert landed_task is not None
        self.assertEqual(landed_task["status"], "merged")
        self.assertEqual(helper_entries(landed_task)[-1]["status"], "exited")

    def test_validation_profile_switch_custom_budget_and_session_start_hook(self) -> None:
        from pmlib.agents.sessions import HELPER_PROMPT

        wctx = self._ctx_for(self.worker_term)
        svc = Advisor(wctx)

        # Missing --ask / --from-file refuses before spawning or spending budget.
        with self.assertRaises(Refused):
            svc.advise(AdviseRequest(repo=str(self.repo)))
        # Missing --files refuses before spawning or spending budget.
        with self.assertRaises(Refused):
            svc.advise(AdviseRequest(ask="Check file", files=("does-not-exist.py",), repo=str(self.repo)))
        self.assertEqual(helper_entries(wctx.store.task(self.task_id)), [])
        self.assertNotIn("advisor", wctx.store.task(self.task_id) or {})

        # Spawn with profile A, check SessionStart reminder and HELPER_PROMPT match, then switch to profile B.
        captured = self._install_auto_reply(["From fable", "From opus-high"], mode="stop_hook")
        r1 = svc.advise(AdviseRequest(ask="Q1", profile="fable-adv", repo=str(self.repo)))
        self.assertIsNotNone(HELPER_PROMPT.search(captured[0][1]))
        hctx = self._ctx_for(r1.terminal)
        msg = Helpers(hctx).session_start_message()
        self.assertIsNotNone(msg)
        assert msg is not None
        self.assertIn("read-only advisor", msg)
        self.assertIsNotNone(HELPER_PROMPT.search(msg))

        # Switching --profile stops the old advisor terminal and spawns a fresh one, keeping shared budget.
        r2 = svc.advise(AdviseRequest(ask="Q2", profile="opus-high", repo=str(self.repo)))
        self.assertFalse(r2.reused)
        self.assertNotEqual(r2.terminal, r1.terminal)
        self.assertEqual(self.hc.terminals[r1.terminal]["state"], "exited")
        self.assertEqual(self.hc.terminals[r2.terminal]["state"], "live")
        self.assertEqual(r2.calls_used, 2)

        # Custom advisor.max_calls=1 in config.json enforces 1-call cap cleanly.
        low_cfg = {**self.cfg, "advisor": {"profile": "fable-adv", "max_calls": 1}}
        low_ctx = self._ctx_for(self.worker_term, cfg=low_cfg)
        with self.assertRaises(Refused) as cm:
            Advisor(low_ctx).advise(AdviseRequest(ask="Over custom cap", repo=str(self.repo)))
        self.assertIn("2/1", str(cm.exception))

    def test_advise_config_global_read_write_disable_clear_and_validation(self) -> None:
        # 1. Default show (with and without --show) returns global, project=None, effective, available_profiles.
        ctx = self._ctx_for(self.pm_term)
        code, stdout, stderr = run_main(ctx, "advise", "config", "--show", "--json")
        self.assertEqual(code, 0, stderr)
        data = json.loads(stdout)
        self.assertEqual(data["global"], {"profile": "fable-adv", "max_calls": 2})
        self.assertIsNone(data["project"])
        self.assertEqual(data["effective"], {"profile": "fable-adv", "max_calls": 2, "source": "global"})
        avail_by_name = {p["name"]: p for p in data["available_profiles"]}
        self.assertIn("fable-adv", avail_by_name)
        self.assertIn("opus-high", avail_by_name)
        self.assertIn("agy-adv", avail_by_name)
        self.assertEqual(avail_by_name["agy-adv"], {"name": "agy-adv", "kind": "agy", "model": "gemini-4-neon-high", "effort": ""})

        # 2. Set global --profile and --max-calls persists to config.json while keeping unrelated keys.
        code, stdout, stderr = run_main(ctx, "advise", "config", "--profile", "opus-high", "--max-calls", "4", "--json")
        self.assertEqual(code, 0, stderr)
        updated = json.loads(stdout)
        self.assertEqual(updated["global"], {"profile": "opus-high", "max_calls": 4})
        self.assertEqual(updated["effective"], {"profile": "opus-high", "max_calls": 4, "source": "global"})
        raw_cfg = json.loads(ctx.config.path().read_text(encoding="utf-8"))
        self.assertEqual(raw_cfg["advisor"], {"profile": "opus-high", "max_calls": 4})
        self.assertIn("profiles", raw_cfg)
        self.assertIn("agents", raw_cfg)

        # 3. Unknown profile is refused with clear error unless --force is passed.
        code, _stdout, stderr = run_main(ctx, "advise", "config", "--profile", "nonexistent-prof")
        self.assertNotEqual(code, 0)
        err_msg = f"{code}\n{stderr}"
        self.assertIn("nonexistent-prof", err_msg)
        self.assertIn("--force", err_msg)
        code, stdout, stderr = run_main(ctx, "advise", "config", "--profile", "nonexistent-prof", "--force", "--json")
        self.assertEqual(code, 0, stderr)
        self.assertEqual(json.loads(stdout)["effective"]["profile"], "nonexistent-prof")

        # 4. Invalid --max-calls and conflicting --clear are rejected.
        for bad_argv in (
            ("advise", "config", "--max-calls", "0"),
            ("advise", "config", "--max-calls", "-2"),
            ("advise", "config", "--clear", "--profile", "opus-high"),
            ("advise", "config", "--clear", "--max-calls", "3"),
        ):
            code, _stdout, _stderr = run_main(ctx, *bad_argv)
            self.assertNotEqual(code, 0, bad_argv)

        # 5. Disable via --profile off / none / "" clears global profile while retaining max_calls.
        for off_val in ("off", "none", ""):
            code, stdout, stderr = run_main(ctx, "advise", "config", "--profile", "opus-high", "--json")
            self.assertEqual(code, 0, stderr)
            code, stdout, stderr = run_main(ctx, "advise", "config", "--profile", off_val, "--json")
            self.assertEqual(code, 0, stderr)
            off_res = json.loads(stdout)
            self.assertEqual(off_res["global"], {"profile": "", "max_calls": 4})
            self.assertEqual(off_res["effective"], {"profile": "", "max_calls": 4, "source": "none"})

        # 6. --clear (and --profile off --clear) removes global advisor block and restores default max_calls=2.
        code, stdout, stderr = run_main(ctx, "advise", "config", "--profile", "off", "--clear", "--json")
        self.assertEqual(code, 0, stderr)
        cleared = json.loads(stdout)
        self.assertEqual(cleared["global"], {"profile": "", "max_calls": 2})
        self.assertEqual(cleared["effective"], {"profile": "", "max_calls": 2, "source": "none"})
        raw_after = json.loads(ctx.config.path().read_text(encoding="utf-8"))
        self.assertNotIn("advisor", raw_after)

        # 7. Plain-text output works cleanly without --json.
        code, stdout, stderr = run_main(ctx, "advise", "config")
        self.assertEqual(code, 0, stderr)
        self.assertIn("advisor (global):", stdout)
        self.assertIn("available profiles:", stdout)

    def test_advise_config_project_override_by_project_and_pm_and_clear(self) -> None:
        other_repo = self.root / "other"
        _init_repo(other_repo)
        other_slug = project_slug(str(other_repo))
        self.pm_ctx.store.change_registration(other_slug, lambda _: {
            "name": f"pm-{other_slug}", "project": other_repo.name, "repo": str(other_repo),
            "runtime": "hc", "terminal": "t99", "pane": "hc:t99", "claimed": self.clock.now(),
        })

        ctx = self._ctx_for(self.pm_term)

        # 1. Initially project inherits global config (project=None, source="global").
        code, stdout, stderr = run_main(ctx, "advise", "config", "--project", self.slug, "--json")
        self.assertEqual(code, 0, stderr)
        init_res = json.loads(stdout)
        self.assertEqual(init_res["global"], {"profile": "fable-adv", "max_calls": 2})
        self.assertIsNone(init_res["project"])
        self.assertEqual(init_res["effective"], {"profile": "fable-adv", "max_calls": 2, "source": "global"})

        # 2. Set per-project override via --project <slug>.
        code, stdout, stderr = run_main(
            ctx, "advise", "config", "--project", self.slug, "--profile", "opus-high", "--max-calls", "5", "--json",
        )
        self.assertEqual(code, 0, stderr)
        proj_res = json.loads(stdout)
        self.assertEqual(proj_res["global"], {"profile": "fable-adv", "max_calls": 2})
        self.assertEqual(proj_res["project"], {"profile": "opus-high", "max_calls": 5})
        self.assertEqual(proj_res["effective"], {"profile": "opus-high", "max_calls": 5, "source": "project"})
        reg = ctx.store.registration(self.slug)
        assert reg is not None
        self.assertEqual(reg["advisor"], {"profile": "opus-high", "max_calls": 5})

        # 3. Update via --pm <name> preserves untouched field.
        code, stdout, stderr = run_main(
            ctx, "advise", "config", "--pm", f"pm-{self.slug}", "--max-calls", "3", "--json",
        )
        self.assertEqual(code, 0, stderr)
        pm_res = json.loads(stdout)
        self.assertEqual(pm_res["project"], {"profile": "opus-high", "max_calls": 3})
        self.assertEqual(pm_res["effective"], {"profile": "opus-high", "max_calls": 3, "source": "project"})

        # 4. Explicit per-project disable (`--profile off`) overrides global instead of inheriting it.
        code, stdout, stderr = run_main(
            ctx, "advise", "config", "--project", self.slug, "--profile", "off", "--json",
        )
        self.assertEqual(code, 0, stderr)
        off_res = json.loads(stdout)
        self.assertEqual(off_res["project"], {"profile": "", "max_calls": 3})
        self.assertEqual(off_res["effective"], {"profile": "", "max_calls": 3, "source": "none"})
        with self.assertRaises(Refused) as cm:
            resolve_advisor_spec(ctx, None, project_rec=ctx.store.registration(self.slug))
        self.assertIn("disabled", str(cm.exception))
        # Explicit CLI --profile still wins even when project disabled advisor.
        cli_spec = resolve_advisor_spec(ctx, "agy-adv", project_rec=ctx.store.registration(self.slug))
        self.assertEqual(cli_spec.profile, "agy-adv")

        # 5. --clear removes per-project override and reverts to global inheritance.
        code, stdout, stderr = run_main(ctx, "advise", "config", "--pm", f"pm-{self.slug}", "--clear", "--json")
        self.assertEqual(code, 0, stderr)
        clr_res = json.loads(stdout)
        self.assertIsNone(clr_res["project"])
        self.assertEqual(clr_res["effective"], {"profile": "fable-adv", "max_calls": 2, "source": "global"})
        reg_after = ctx.store.registration(self.slug)
        assert reg_after is not None
        self.assertNotIn("advisor", reg_after)

        # 6. Project overriding only max_calls inherits global profile while marking source="project".
        code, stdout, stderr = run_main(
            ctx, "advise", "config", "--project", self.slug, "--max-calls", "6", "--json",
        )
        self.assertEqual(code, 0, stderr)
        mc_only = json.loads(stdout)
        self.assertEqual(mc_only["project"], {"profile": None, "max_calls": 6})
        self.assertEqual(mc_only["effective"], {"profile": "fable-adv", "max_calls": 6, "source": "project"})

        # 7. Mismatched --project / --pm and unknown project targets fail cleanly.
        code, _stdout, stderr = run_main(
            ctx, "advise", "config", "--project", self.slug, "--pm", f"pm-{other_slug}",
        )
        self.assertNotEqual(code, 0)
        self.assertIn("different projects", f"{code}\n{stderr}")
        code, _stdout, stderr = run_main(ctx, "advise", "config", "--project", "no-such-proj")
        self.assertNotEqual(code, 0)
        self.assertIn("no-such-proj", f"{code}\n{stderr}")

    def test_advise_resolution_priority_cli_project_global_default_and_pm_usage_isolation(self) -> None:
        # Global has fable-adv / max_calls=3; project overrides to opus-high / max_calls=1.
        cfg = {**self.cfg, "advisor": {"profile": "fable-adv", "max_calls": 3}}
        wctx = self._ctx_for(self.worker_term, cfg=cfg)
        self.assertEqual(advisor_max_calls_for(wctx), 3)
        empty_ctx = self._ctx_for(self.worker_term, cfg={"profiles": self.cfg["profiles"]})
        self.assertEqual(advisor_max_calls_for(empty_ctx), 2)

        # Configure per-project override: opus-high, max_calls=1.
        code, _stdout, stderr = run_main(
            wctx, "advise", "config", "--project", self.slug, "--profile", "opus-high", "--max-calls", "1", "--json",
        )
        self.assertEqual(code, 0, stderr)
        proj_rec = wctx.store.registration(self.slug)
        self.assertEqual(advisor_max_calls_for(wctx, project_rec=proj_rec), 1)
        self.assertEqual(advisor_max_calls_for(wctx, project_rec=proj_rec, max_calls=7), 7)

        # End-to-end Advisor.advise picks project override (opus-high, max_calls=1) over global (fable-adv, 3).
        self._install_auto_reply(["Project override advice", "CLI override forced", "PM advice"], mode="stop_hook")
        r1 = Advisor(wctx).advise(AdviseRequest(ask="Need project advisor", repo=str(self.repo)))
        self.assertEqual(r1.profile, "opus-high")
        self.assertEqual(r1.max_calls, 1)
        self.assertEqual(r1.calls_used, 1)

        # Budget cap from project override (1) blocks second call without --force.
        with self.assertRaises(Refused) as cm:
            Advisor(wctx).advise(AdviseRequest(ask="Second call", repo=str(self.repo)))
        self.assertIn("1/1", str(cm.exception))

        # CLI --profile wins over project override (and --force allows over cap).
        r2 = Advisor(wctx).advise(AdviseRequest(ask="CLI profile wins", profile="agy-adv", force=True, repo=str(self.repo)))
        self.assertEqual(r2.profile, "agy-adv")
        self.assertEqual(r2.calls_used, 2)

        # PM consulting advisor via `--pm` stores usage in `advisor_usage` and never clobbers `pms/<slug>.json` `advisor` config.
        pctx = self._ctx_for(self.pm_term, cfg=cfg)
        r_pm = Advisor(pctx).advise(AdviseRequest(ask="PM consultation", pm=True, profile="agy-adv", repo=str(self.repo)))
        self.assertEqual(r_pm.profile, "agy-adv")
        self.assertEqual(r_pm.calls_used, 1)
        reg_after = pctx.store.registration(self.slug)
        assert reg_after is not None
        self.assertEqual(reg_after["advisor"], {"profile": "opus-high", "max_calls": 1})
        self.assertEqual(reg_after["advisor_usage"]["calls"], 1)
        self.assertEqual(reg_after["advisor_usage"]["profile"], "agy-adv")

    def test_advisor_hook_review_closes_blocked_terminal_and_avoids_orphan_on_retry(self) -> None:
        hook_screen = (
            "  Hooks need review\n"
            "  1 hook is new or changed.\n"
            "  Hooks can run outside the sandbox after you trust them.\n\n"
            "› 1. Review hooks\n"
            "  2. Trust all and continue\n"
            "  3. Continue without trusting (hooks won't run)\n\n"
            "  enter confirm · esc skip\n"
        )
        cfg = {
            **self.cfg,
            "profiles": {
                **self.cfg["profiles"],
                "codex-adv": {"kind": "codex", "model": "gpt-5-codex", "effort": "high"},
            },
        }
        wctx = self._ctx_for(self.worker_term, cfg=cfg)
        spawned: list[str] = []
        orig_start = self.hc.start_terminal

        def _spawn_blocked(name, cwd, argv, placement=(), labels=(), env=None):
            made = orig_start(name, cwd, argv, placement=placement, labels=labels, env=env)
            spawned.append(made)
            self.hc.terminals[made].update(
                reported=True,
                status=None,
                records={"startup/hooks": {"app": "codex", "kind": "permission", "state": "blocked"}},
                screen=hook_screen,
            )
            return made

        from unittest import mock

        with mock.patch.object(self.hc, "start_terminal", side_effect=_spawn_blocked):
            with self.assertRaises(Refused) as cm:
                Advisor(wctx).advise(AdviseRequest(ask="Check boundary", profile="codex-adv", repo=str(self.repo)))
        self.assertIn("hook review", str(cm.exception).lower())
        self.assertEqual(len(spawned), 1)
        first_term = spawned[0]
        # The blocked advisor terminal must be closed before finalizing as blocked so no orphan remains.
        self.assertNotEqual(self.hc.terminals[first_term]["state"], "live")
        task_rec = wctx.store.task(self.task_id)
        assert task_rec is not None
        first_entry = next(h for h in helper_entries(task_rec) if h["terminal"] == first_term)
        self.assertEqual(first_entry["status"], "blocked")

        # Retrying after hooks are reviewed leaves only the single newly spawned advisor terminal live.
        self._install_auto_reply(["Advice after hook review"], mode="stop_hook")
        res = Advisor(wctx).advise(AdviseRequest(ask="Check boundary", profile="codex-adv", repo=str(self.repo)))
        self.assertIn("Advice after hook review", res.advice)
        live_advisors = [
            t for t, row in self.hc.terminals.items()
            if row.get("state") == "live" and (row.get("labels") or {}).get("helper.mode") == "advisor"
        ]
        self.assertEqual(len(live_advisors), 1)
        self.assertNotEqual(live_advisors[0], first_term)


if __name__ == "__main__":
    unittest.main()
