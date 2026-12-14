"""Unit and integration tests for review three-state verdict protocol and path-aware memory recall.

Covers:
1. PASSED / SOFT_PASS / review_verdict matching across prefixes, bold wrappers, soft-pass nits, and blockers.
2. Deliverer `_try_auto_triage` accepting normalized PASSED verdicts and rejecting SOFT_PASS (waking PM).
3. `sync_on_done`, `prev_review_failed`, and `rounds` accounting (no hard-blocker penalty on PASSED / SOFT_PASS).
4. Review brief EN/ZH three-state report format and anti-false-positive merge-conflict rule.
5. Path-aware memory recall in both `pm.py review --dry-run` and real `sent/<id>-review.md` (including fallback).
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

SCRIPTS = Path(__file__).resolve().parent.parent / "src"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

if "pmlib.context" not in sys.modules:
    _saved_pm_home = os.environ.get("PM_HOME")
    os.environ["PM_HOME"] = str(Path(tempfile.gettempdir()) / "pm-home-for-test-review-verdict")
    try:
        import pmlib.context  # noqa: F401, E402
    finally:
        if _saved_pm_home is None:
            os.environ.pop("PM_HOME", None)
        else:
            os.environ["PM_HOME"] = _saved_pm_home

from pmlib.caller import Caller  # noqa: E402
from pmlib.commands import ledger as ledger_cmds  # noqa: E402
from pmlib.commands import review as review_cmds  # noqa: E402
from pmlib.context import StdOutput  # noqa: E402
from pmlib.events.deliver import Delivery, PASSED, SOFT_PASS, review_verdict  # noqa: E402
from pmlib.events.deliverer import Deliverer  # noqa: E402
from pmlib.gitrepo import GitRepo  # noqa: E402
from pmlib.home import project_slug  # noqa: E402
from pmlib.landing import ApproveRequest, Landing  # noqa: E402
from pmlib.ledger.ledger import Ledger  # noqa: E402
from pmlib.ledger.transition import FIELDS  # noqa: E402
from pmlib.memory.layer import MemoryLayer  # noqa: E402
from pmlib.project.conversation import Conversation  # noqa: E402
from pmlib.review.review import ReviewRequest, Reviews  # noqa: E402
from pmlib.workers.brief import task_query  # noqa: E402
from tests.fakes import FakeClock, FakeHc, FakeTui, make_ctx  # noqa: E402


GIT_IDENTITY = {
    "GIT_AUTHOR_NAME": "Test User",
    "GIT_AUTHOR_EMAIL": "test@example.invalid",
    "GIT_COMMITTER_NAME": "Test User",
    "GIT_COMMITTER_EMAIL": "test@example.invalid",
}


def _git(repo: Path, *args: str) -> str:
    env = {**os.environ, **GIT_IDENTITY}
    for k in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_OBJECT_DIRECTORY", "GIT_COMMON_DIR"):
        env.pop(k, None)
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    ).stdout.strip()


class _FakeChangeWaiter:
    def wait(self, _timeout: float) -> bool:
        return False


class ReviewVerdictProtocolTests(unittest.TestCase):
    def test_passed_patterns_match_prefixes_and_bold_wrappers(self) -> None:
        samples = [
            "无阻塞",
            "无阻塞，测试全过",
            "无阻塞\n[test-fix] tests/test_a.py — 补齐边界断言",
            "no blockers",
            "no blocker",
            "No blockers.",
            "none: no blockers",
            "None: no blockers",
            "verdict: no blockers",
            "Verdict: 无阻塞",
            "结论：无阻塞",
            "结论: 无阻塞",
            "审查结论：无阻塞",
            "审查结论: no blockers",
            "复审无阻塞",
            "复审：无阻塞",
            "复审结论：无阻塞",
            "**无阻塞**",
            "**no blockers**",
            "结论：**无阻塞**",
            "**结论**：无阻塞",
            "**结论：无阻塞**",
            "none: **no blockers**",
            "`no blockers`",
            "no blockers (no nits)",
            "无阻塞（无小修）",
            "无阻塞 (nits: none)",
            "no blockers - nit-free",
            "no blockers, nit-free",
            "无阻塞（0 处小修）",
            "无阻塞，不建议退回",
            "无阻塞，无需建议退回",
            "no blockers; I don't suggest sending back",
            "no blockers; do not recommend fixing before merge",
            "无阻塞\n上一轮建议退回已处理，本次复审全部通过",
            "无阻塞\n上一轮审查建议退回的边界已修",
            "无阻塞，此前我建议退回，现已修",
            "无阻塞，上一轮建议退回项已验证修复",
            "无阻塞\n[test-fix] tests/test_a.py — 补齐断言\n说明：上一轮建议合入前修的问题已全部落地",
            "no blockers\nPrevious round suggested sending back; all items are now resolved.",
            "无阻塞\n\n附录：历史评审中提到建议退回的背景说明",
        ]
        for text in samples:
            with self.subTest(text=text):
                self.assertIsNotNone(PASSED.match(text))
                self.assertIsNone(SOFT_PASS.match(text))
                self.assertEqual(review_verdict(text), "passed")
                self.assertEqual(review_verdict(f"status=done; {text}"), "passed")

    def test_soft_pass_patterns_match_no_hard_blockers_and_pre_merge_suggestions(self) -> None:
        samples = [
            "无硬阻塞",
            "无硬阻塞（有小修建议）\n- 建议统一 helper 命名",
            "结论：无硬阻塞（有小修建议）",
            "**无硬阻塞**",
            "no hard blockers",
            "no hard blockers (nits)\n- minor style cleanup",
            "verdict: no hard blockers (nits)",
            "**no hard blockers**",
            "无阻塞（有小修建议）",
            "无阻塞(有小修建议)",
            "无阻塞，有小修",
            "无阻塞，但有小修建议",
            "无阻塞（小修建议）",
            "无阻塞（1 处小修）",
            "无阻塞（10 处小修）",
            "无阻塞（20 处小修）",
            "no blockers (nits)",
            "no blockers (minor nits)",
            "no blockers, with nits",
            "no blockers (one nit)",
            "无阻塞；1. 建议合入前小修参数校验",
            "无阻塞。建议合入前修一下边界",
            "无阻塞 建议合入前修一下边界",
            "no blockers\n1. ok\n2. 建议合入前修 X",
            "无阻塞；上一轮建议退回已处理；另外建议合入前小修命名",
            "no blockers\n建议合入前小修一下参数校验",
            "no blockers\n建议退回 worker 补注释",
            "无阻塞，但建议合入前修一下边界",
            "无阻塞\n建议合入前先修一下返回值",
            "none: no blockers\n建议合入前修复空列表分支",
            "no blockers\nRecommend fixing before merge: tighten guard",
            "no blockers\nSuggest sending back to worker for cleanup",
        ]
        for text in samples:
            with self.subTest(text=text):
                self.assertIsNotNone(SOFT_PASS.match(text))
                self.assertEqual(review_verdict(text), "soft_pass")
                self.assertEqual(review_verdict(f"status=done; {text}"), "soft_pass")

    def test_blockers_are_not_misclassified_as_passed_or_soft_pass(self) -> None:
        samples = [
            "",
            "1. [correctness] pkg/a.py:12 — off-by-one bug",
            "1. [scope] 修改超出任务书，建议退回修复",
            "并非无阻塞，请先修复边界错误",
            "not no blockers: missing migration",
            "有阻塞：缺少单测",
        ]
        for text in samples:
            with self.subTest(text=text):
                self.assertIsNone(PASSED.match(text))
                self.assertIsNone(SOFT_PASS.match(text))
                self.assertEqual(review_verdict(text), "blockers")
                self.assertEqual(review_verdict(f"status=done; {text}"), "blockers")


class ReviewSoftPassAutoTriageAndRoundsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="pm-verdict-triage-")
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name).resolve()
        self.repo_path = self.base / "demo"
        self.repo_path.mkdir()
        _git(self.repo_path, "init", "-q", "-b", "main")
        (self.repo_path / "app.py").write_text("def greet():\n    return 'hi'\n", encoding="utf-8")
        _git(self.repo_path, "add", "app.py")
        _git(self.repo_path, "commit", "-q", "-m", "init")
        self.repo = str(self.repo_path)
        self.slug = project_slug(self.repo)
        self.clock = FakeClock("2026-12-08 01:00:00")
        self.hc = FakeHc(
            {
                "t1": {"state": "live", "name": "pm-demo", "cwd": self.repo, "labels": {"pm": self.slug}, "status": {"state": "idle"}},
                "t20": {"state": "live", "name": "worker", "cwd": self.repo, "labels": {}, "status": {"state": "idle"}, "turn": 1},
                "t25": {"state": "live", "name": "reviewer", "cwd": self.repo, "labels": {}, "status": {"state": "idle"}},
            },
            clock=self.clock,
        )
        self.git = GitRepo(worktree_base=self.base / "worktrees")
        self.ctx = make_ctx(
            self.base / "ledger",
            pane="hc:t1",
            hc=self.hc,
            tui=FakeTui(agents=[]),
            git=self.git,
            clock=self.clock,
            out=StdOutput(),
        )
        self.ctx.caller = Caller(self.ctx)
        self.ctx.auto_triage_verify = self._run_verify
        self.ctx.auto_triage_approve = self._run_approve
        self.ctx.home.registrations.mkdir(parents=True, exist_ok=True)
        self.ctx.home.registration(self.slug).write_text(json.dumps({
            "name": f"pm-{self.slug}",
            "project": self.repo_path.name,
            "repo": self.repo,
            "runtime": "hc",
            "terminal": "t1",
            "pane": "hc:t1",
            "agent": "claude",
        }), encoding="utf-8")
        self._set_config({"lang": "zh", "delivery": {"coalesce_seconds": 0, "auto_triage_review": True}})

    def _set_config(self, data: dict) -> None:
        self.ctx.home.config.parent.mkdir(parents=True, exist_ok=True)
        self.ctx.home.config.write_text(json.dumps(data), encoding="utf-8")

    def _run_verify(self, task: dict, *, worktree: str, timeout: float = 120.0) -> tuple[bool, bool, str]:
        return True, True, ""

    def _run_approve(self, task_id: str, **kw) -> object:
        req = ApproveRequest(
            id=task_id,
            via=kw.get("via", "auto"),
            note=kw.get("note"),
            auto_triage=True,
            expected_status=kw.get("expected_status"),
            expected_commit=kw.get("expected_commit"),
        )
        return Landing(self.ctx).approve(req, principal=kw["principal"])

    def _make_branch_task(self, tid: str, branch: str) -> tuple[dict, Path, str]:
        wt = self.base / "worktrees" / tid
        wt.parent.mkdir(parents=True, exist_ok=True)
        _git(self.repo_path, "worktree", "add", "-q", "-b", branch, str(wt), "main")
        (wt / "app.py").write_text("def greet():\n    return 'hello'\n", encoding="utf-8")
        _git(wt, "add", "app.py")
        _git(wt, "commit", "-q", "-m", f"update {tid}")
        sha = _git(wt, "rev-parse", "HEAD")
        task = {
            "id": tid,
            "number": 1,
            "title": "调整问候文案",
            "project": self.repo_path.name,
            "repo": self.repo,
            "branch": branch,
            "base": "main",
            "worktree": str(wt),
            "status": "review",
            "owner": "pm",
            "pane": "hc:t20",
            "commit": sha[:7],
            "plan": [{"text": "独立审查", "state": "done", "anchor": "review"}],
            "created": self.clock.now(),
            "log": [{"at": self.clock.now(), "by": "hc:t20", "text": "status=review; done"}],
        }
        Ledger(self.ctx).save(task)
        return task, wt, sha

    def _look_and_settle_triage(self, d: Deliverer, *, wait_s: float = 1.0) -> None:
        d.look(_FakeChangeWaiter(), {}, {})
        deadline = time.monotonic() + wait_s
        while d._triage_inflight and time.monotonic() < deadline:
            time.sleep(0.01)
            d.look(_FakeChangeWaiter(), {}, {})

    def _record_review_done(self, tid: str, sha: str, text: str) -> None:
        Ledger(self.ctx).save({
            "id": f"{tid}-review",
            "title": f"Review: {tid}",
            "project": self.repo_path.name,
            "repo": self.repo,
            "status": "done",
            "review_of": tid,
            "owner": "pm",
            "base": "main",
            "pane": "hc:t25",
            "created": self.clock.now(),
            "log": [{"at": self.clock.now(), "by": "hc:t25", "text": text}],
        })
        Conversation(self.ctx, self.repo).record(
            "thread",
            task=f"{tid}-review",
            review_of=tid,
            title=f"Review: {tid}",
            status="done",
            by="hc:t25",
            source="worker",
            wake=True,
            worker_commit=sha,
            worker_note="done",
            text=text,
        )

    def test_auto_triage_approves_normalized_passed_verdicts(self) -> None:
        reports = (
            "status=done; none: no blockers",
            "status=done; 结论：无阻塞",
            "status=done; **no blockers**",
            "status=done; 无阻塞 (nits: none)",
            "status=done; no blockers - nit-free",
            "status=done; 无阻塞，不建议退回",
            "status=done; no blockers; I don't suggest sending back",
            "status=done; 无阻塞\n上一轮审查建议退回的边界已修",
            "status=done; 无阻塞，此前我建议退回，现已修",
            "status=done; 无阻塞\n\n附录：历史建议退回说明",
        )
        for idx, report in enumerate(reports):
            with self.subTest(report=report):
                self.setUp()
                tid = f"demo-ok-{idx}"
                _task, _wt, sha = self._make_branch_task(tid, f"feat/ok-{idx}")
                d = Deliverer(self.ctx, self.repo, watchers=(), holds=(), settle=0)
                self._record_review_done(tid, sha, report)
                self._look_and_settle_triage(d)
                self.assertEqual(self.hc.sent, [])
                updated = Ledger(self.ctx).load(tid).raw
                self.assertEqual(updated["status"], "in_progress")
                self.assertTrue(updated["land_approved"]["auto_approved"])

    def test_auto_triage_rejects_soft_pass_and_wakes_pm_with_decision_hint(self) -> None:
        cases = (
            "status=done; 无硬阻塞（有小修建议）\n- 建议顺手清理冗余变量",
            "status=done; no hard blockers (nits)\n- minor naming nit",
            "status=done; 无阻塞（有小修建议）",
            "status=done; 无阻塞，有小修",
            "status=done; 无阻塞（1 处小修）",
            "status=done; 无阻塞（10 处小修）",
            "status=done; no blockers (nits)",
            "status=done; no blockers (one nit)",
            "status=done; 无阻塞；1. 建议合入前小修参数校验",
            "status=done; 无阻塞。建议合入前修一下边界",
            "status=done; 无阻塞 建议合入前修一下边界",
            "status=done; no blockers\n1. ok\n2. 建议合入前修 X",
            "status=done; no blockers\n建议合入前小修一下参数名",
            "status=done; 无阻塞\n建议退回 worker 补注释",
        )
        for idx, report in enumerate(cases):
            with self.subTest(report=report):
                self.setUp()
                tid = f"demo-soft-{idx}"
                _task, _wt, sha = self._make_branch_task(tid, f"feat/soft-{idx}")
                d = Deliverer(self.ctx, self.repo, watchers=(), holds=(), settle=0)
                self._record_review_done(tid, sha, report)
                self._look_and_settle_triage(d)
                self.assertEqual(len(self.hc.sent), 1, f"soft_pass must wake PM: {report}")
                body = self.hc.sent[0][1]
                self.assertIn("无硬阻塞但有小修建议", body)
                self.assertIn(f"pm.py approve {tid}", body)
                self.assertIn(f"pm.py update {tid} --status in_progress", body)
                updated = Ledger(self.ctx).load(tid).raw
                self.assertEqual(updated["status"], "review")
                self.assertFalse(updated.get("land_approved"))

    def test_auto_triage_blocks_parent_event_when_auto_review_is_soft_pass(self) -> None:
        tid = "demo-soft-race"
        task, _wt, sha = self._make_branch_task(tid, "feat/soft-race")
        task["auto_review"] = {"status": "soft_pass", "review_id": f"{tid}-review", "commit": sha[:7]}
        Ledger(self.ctx).save(task)
        Conversation(self.ctx, self.repo).record(
            "thread", task=tid, title=task["title"], status="review",
            by="hc:t20", source="worker", wake=True, text="status=review; done",
        )
        d = Deliverer(self.ctx, self.repo, watchers=(), holds=(), settle=0)
        self._look_and_settle_triage(d)
        self.assertEqual(len(self.hc.sent), 1)
        self.assertFalse(Ledger(self.ctx).load(tid).raw.get("land_approved"))

    def test_batch_text_hints_for_passed_soft_pass_and_blockers(self) -> None:
        self._set_config({"lang": "en"})
        tid = "demo-hints"
        self._make_branch_task(tid, "feat/hints")
        deliv = Delivery(self.ctx, self.repo)

        def _batch_for(note: str) -> str:
            item = {
                "event": {
                    "type": "thread",
                    "task": f"{tid}-review",
                    "review_of": tid,
                    "status": "done",
                    "by": "hc:t25",
                    "worker_commit": "abc1234",
                    "worker_note": "done",
                    "text": f"status=done; {note}",
                },
                "earlier": 0,
            }
            return deliv.batch_text(0, 10, [item], include_git_state=False)

        self.assertIn(f"delegate with `pm.py approve {tid}`", _batch_for("none: no blockers"))
        self.assertIn("no hard blockers (nits noted)", _batch_for("无硬阻塞（有小修建议）"))
        self.assertIn("no hard blockers (nits noted)", _batch_for("no blockers\n建议合入前小修"))
        self.assertIn(f"send findings with `pm.py update {tid}", _batch_for("1. [correctness] app.py — bug"))

    def test_soft_pass_and_prefixed_pass_do_not_penalize_rounds(self) -> None:
        self._set_config({"lang": "zh", "reviewer": {"kind": "claude", "model": "opus"}})
        tid = "demo-rounds"
        task, _wt, sha = self._make_branch_task(tid, "feat/rounds")
        task["plan"] = [{"text": "独立审查", "state": "todo", "anchor": "review"}]
        task["auto_review"] = {"status": "running", "review_id": f"{tid}-review", "commit": sha[:7]}
        Ledger(self.ctx).save(task)

        def _run_review(note: str) -> dict:
            with contextlib.redirect_stdout(io.StringIO()):
                review_cmds.cmd_review(
                    argparse.Namespace(id=tid, name=None, kind="claude", model="opus", effort=None, full=False, dry_run=False),
                    ctx=self.ctx,
                )
                ledger_cmds.cmd_update(
                    argparse.Namespace(
                        id=f"{tid}-review", status="done", keep=False, note=note,
                        **{f: None for f in FIELDS if f != "status"},
                    ),
                    ctx=self.ctx,
                )
            return Ledger(self.ctx).load(tid).raw

        # Round 1: prefixed PASSED ("none: no blockers") -> passed, @review done, no penalty on next review.
        after_prefixed = _run_review("none: no blockers")
        self.assertEqual(after_prefixed["auto_review"]["status"], "passed")
        self.assertEqual(after_prefixed["plan"][0]["state"], "done")
        self.assertFalse(Reviews(self.ctx).prev_review_failed(tid))

        # Reset plan/auto_review to simulate soft_pass round: status becomes soft_pass, @review stays doing, no rounds penalty.
        after_prefixed["plan"][0]["state"] = "doing"
        after_prefixed["auto_review"] = {"status": "running", "review_id": f"{tid}-review", "commit": sha[:7]}
        Ledger(self.ctx).save(after_prefixed)
        after_soft = _run_review("无硬阻塞（有小修建议）\n- 建议微调文案")
        self.assertIsNone(after_soft.get("rounds"))
        self.assertEqual(after_soft["auto_review"]["status"], "soft_pass")
        self.assertEqual(after_soft["plan"][0]["state"], "doing")
        self.assertFalse(Reviews(self.ctx).prev_review_failed(tid))

        # Starting another review after soft_pass still does not increment rounds; reporting real blocker DOES.
        after_soft["auto_review"] = {"status": "running", "review_id": f"{tid}-review", "commit": sha[:7]}
        Ledger(self.ctx).save(after_soft)
        after_blocker = _run_review("1. [correctness] app.py:1 — broken return")
        self.assertIsNone(after_blocker.get("rounds"))
        self.assertEqual(after_blocker["auto_review"]["status"], "blockers")
        self.assertTrue(Reviews(self.ctx).prev_review_failed(tid))

        # Re-reviewing after a real blocker increments rounds to 1.
        after_re = _run_review("结论：无阻塞")
        self.assertEqual(after_re.get("rounds"), 1)
        self.assertFalse(Reviews(self.ctx).prev_review_failed(tid))


class ReviewBriefTemplateAndPathMemoryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="pm-review-path-mem-")
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name).resolve()
        self.repo_path = self.base / "sample-repo"
        self.repo_path.mkdir()
        _git(self.repo_path, "init", "-q", "-b", "main")
        (self.repo_path / "pkg").mkdir()
        (self.repo_path / "pkg" / "vault_scheduler.py").write_text("INTERVAL = 10\n", encoding="utf-8")
        (self.repo_path / "billing").mkdir()
        (self.repo_path / "billing" / "invoice_export.py").write_text("FLAG = True\n", encoding="utf-8")
        _git(self.repo_path, "add", ".")
        _git(self.repo_path, "commit", "-q", "-m", "initial")
        self.repo = str(self.repo_path)
        self.clock = FakeClock("2026-12-08 02:00:00")
        self.hc = FakeHc(clock=self.clock)
        self.git = GitRepo(worktree_base=self.base / "worktrees")
        self.ctx = make_ctx(
            self.base / "ledger",
            pane="hc:t1",
            hc=self.hc,
            tui=FakeTui(agents=[]),
            git=self.git,
            clock=self.clock,
            out=StdOutput(),
        )
        self.ctx.caller = Caller(self.ctx)
        self.wt = self.base / "worktrees" / "feat-bg"
        self.wt.parent.mkdir(parents=True, exist_ok=True)
        _git(self.repo_path, "worktree", "add", "-q", "-b", "feat/bg-poll", str(self.wt), "main")
        (self.wt / "pkg" / "vault_scheduler.py").write_text("INTERVAL = 30\n", encoding="utf-8")
        _git(self.wt, "add", "pkg/vault_scheduler.py")
        _git(self.wt, "commit", "-q", "-m", "adjust polling interval")
        self.sha = _git(self.wt, "rev-parse", "HEAD")

        # Title and brief intentionally mention NO source filename and share NO words with the pitfall below.
        brief_file = self.base / "task-brief.md"
        brief_file.write_text("整理节拍参数以改善空闲能耗。\n", encoding="utf-8")
        Ledger(self.ctx).save({
            "id": "t-path-mem",
            "number": 7,
            "title": "优化后台轮询节拍",
            "project": self.repo_path.name,
            "repo": self.repo,
            "branch": "feat/bg-poll",
            "base": "main",
            "worktree": str(self.wt),
            "brief": str(brief_file),
            "status": "review",
            "owner": "pm",
            "pane": "hc:t2",
            "commit": self.sha[:7],
            "created": self.clock.now(),
            "log": [],
        })

        # Seed a pitfall memory mentioning `vault_scheduler.py` and an unrelated memory.
        layer = MemoryLayer(self.ctx, self.repo)
        layer.remember(
            "改动 pkg/vault_scheduler.py 时必须同步核对重试退避上限，避免雪崩",
            name="vault-scheduler-drift-pitfall",
            kind="pitfall",
            verified="observed in unit tests",
            writer="pm",
        )
        layer.remember(
            "修改 billing/invoice_export.py 时需保持向后兼容开关",
            name="invoice-export-compat-pitfall",
            kind="pitfall",
            verified="observed in unit tests",
            writer="pm",
        )

    def _set_lang(self, lang: str) -> None:
        self.ctx.home.config.parent.mkdir(parents=True, exist_ok=True)
        self.ctx.home.config.write_text(
            json.dumps({"lang": lang, "reviewer": {"kind": "claude", "model": "opus"}}),
            encoding="utf-8",
        )

    def test_brief_templates_include_three_state_protocol_and_anti_false_positive_rule(self) -> None:
        task = Ledger(self.ctx).load("t-path-mem").raw
        self._set_lang("zh")
        zh_brief = Reviews(self.ctx).brief(task, "t-path-mem-review", self.wt)
        for token in (
            "无阻塞",
            "[test-fix] <path> — <点>",
            "无硬阻塞（有小修建议）",
            "1. [<category>] <path[:line]> — <问题>",
            "scope|redline|correctness|arch|ui|test",
            "不要仅因 base 分支前移可能存在合并冲突而报阻塞",
            "exit 4",
        ):
            self.assertIn(token, zh_brief)

        self._set_lang("en")
        en_brief = Reviews(self.ctx).brief(task, "t-path-mem-review", self.wt)
        for token in (
            "no blockers",
            "[test-fix] <path> — <fix>",
            "no hard blockers (nits)",
            "1. [<category>] <path[:line]> — <issue>",
            "scope|redline|correctness|arch|ui|test",
            "do not flag potential merge conflicts caused by the base branch moving ahead",
            "exit 4",
        ):
            self.assertIn(token, en_brief)
        self.assertNotIn("none: no blockers", en_brief)

    def test_dry_run_and_sent_brief_recall_pitfall_memory_by_touched_paths(self) -> None:
        self._set_lang("zh")
        # Baseline: task_query alone (title + brief without filename) cannot recall the file-specific pitfall.
        task = Ledger(self.ctx).load("t-path-mem").raw
        baseline_mem = MemoryLayer(self.ctx, self.repo).memory_part(task_query(task))
        self.assertNotIn("vault-scheduler-drift-pitfall", baseline_mem)

        # 1. `pm.py review --dry-run` returns touched_paths and brief_preview recalling the changed file's pitfall.
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            review_cmds.cmd_review(
                argparse.Namespace(
                    id="t-path-mem", name=None, kind=None, model=None, effort=None,
                    tab=None, bug=None, codex_profile=None, full=False, dry_run=True,
                ),
                ctx=self.ctx,
            )
        plan = json.loads(out.getvalue())
        self.assertEqual(plan.get("touched_paths"), ["pkg/vault_scheduler.py"])
        preview = plan.get("brief_preview") or ""
        self.assertIn("vault-scheduler-drift-pitfall", preview)
        self.assertNotIn("invoice-export-compat-pitfall", preview)

        # 2. Real `Reviews.start` writes `sent/<id>-review.md` containing the recalled pitfall memory.
        Reviews(self.ctx).start(ReviewRequest(id="t-path-mem"))
        sent_text = self.ctx.home.sent("t-path-mem-review").read_text(encoding="utf-8")
        self.assertIn("vault-scheduler-drift-pitfall", sent_text)
        self.assertNotIn("invoice-export-compat-pitfall", sent_text)

    def test_touched_paths_falls_back_to_git_diff_name_only_when_inspect_returns_none(self) -> None:
        self._set_lang("en")
        with mock.patch("pmlib.review.review.inspect_branch_diff", return_value=None):
            res = Reviews(self.ctx).start(ReviewRequest(id="t-path-mem", dry_run=True))
        assert res.plan is not None
        self.assertEqual(res.plan.get("touched_paths"), ["pkg/vault_scheduler.py"])
        self.assertIn("vault-scheduler-drift-pitfall", res.plan.get("brief_preview") or "")


if __name__ == "__main__":
    unittest.main()
