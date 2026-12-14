"""Unit and integration tests for Data Flywheel M1 + M2 (`flywheel.sqlite3` causal attribution spine,
PM four-hop relay latency aggregation, dual-end path-hints injection, and CLI commands).

Covers:
1. Micro-structured finding parser (`parse_review_findings`) and legacy free-text degradation (`untyped`).
2. Deterministic attribution: `TP_KICKBACK` (including multi-finding partial modification distinction),
   `PM approved merge` split, `TP_TEST_FIX`, `FP_OVERRULED`, `FN_VERIFY`, `FN_REWORK` (same-line overwrite vs
   same-file unrelated edit, explicit `#N` reference), and deploy/readonly tasks never borrowing main SHA.
3. Incremental `task_cursors` hot re-sync with zero JSON/git re-parsing.
4. Incremental `pm_relay_turns` 4-hop aggregation from `mailboxes/pm` + `pm-turn-journal.jsonl`.
5. Worker/Reviewer `path-hints` matching, decay ranking, hard item/char caps, zero-byte growth on non-match,
   and Worker brief secret scanning on injected hints.
6. Layer 4 CLI (`flywheel sync | stats | findings [--json]`) and `token-usage-v1.db` cost bridging.
"""
from __future__ import annotations

import datetime
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

SCRIPTS = Path(__file__).resolve().parent.parent / "src"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

if "pmlib.context" not in sys.modules:
    _saved_pm_home = os.environ.get("PM_HOME")
    os.environ["PM_HOME"] = str(Path(tempfile.gettempdir()) / "pm-home-for-test-flywheel")
    try:
        import pmlib.context  # noqa: F401, E402
    finally:
        if _saved_pm_home is None:
            os.environ.pop("PM_HOME", None)
        else:
            os.environ["PM_HOME"] = _saved_pm_home

from pmlib import cli  # noqa: E402
from pmlib.errors import SecretDetected  # noqa: E402
from pmlib.gitrepo import GitRepo  # noqa: E402
from pmlib.project.flywheel import (  # noqa: E402
    FlywheelStore,
    extract_mentioned_paths,
    format_path_hints,
    match_path_hints,
    module_prefix_of,
    parse_review_findings,
)
from pmlib.review.review import ReviewRequest, Reviews  # noqa: E402
from pmlib.workers.brief import keep_sent_for, preview_rendered_brief_for  # noqa: E402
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


def _init_repo(repo: Path) -> str:
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-b", "main")
    (repo / "src" / "pkg").mkdir(parents=True, exist_ok=True)
    (repo / "tests").mkdir(parents=True, exist_ok=True)
    (repo / "src" / "pkg" / "alpha.py").write_text(
        "def alpha():\n    value = 100\n    return value\n",
        encoding="utf-8",
    )
    (repo / "src" / "pkg" / "beta.py").write_text(
        "def beta():\n    return 200\n",
        encoding="utf-8",
    )
    (repo / "src" / "pkg" / "shared.py").write_text(
        "def top_fn():\n    return 1\n\n\n\n\n\ndef bottom_fn():\n    return 2\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_alpha.py").write_text(
        "def test_ok():\n    assert True\n",
        encoding="utf-8",
    )
    _git(repo, "add", "src", "tests")
    _git(repo, "commit", "-m", "initial")
    return _git(repo, "rev-parse", "HEAD")


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


class ParseReviewFindingsTests(unittest.TestCase):
    def test_structured_findings_and_test_fix(self) -> None:
        report = (
            "status=done; 1. [correctness] src/pkg/alpha.py:12 — off-by-one timeout check\n"
            "2. [redline] mods/pm-dash/main.js — leaked debug path\n"
            "3. [test] tests/test_alpha.py — missing empty-input test\n"
            "- [test-fix] tests/test_beta.py:8 — tightened assertion\n"
        )
        rows = parse_review_findings(report)
        self.assertEqual(len(rows), 4)
        self.assertEqual(rows[0]["category"], "correctness")
        self.assertEqual(rows[0]["file_path"], "src/pkg/alpha.py")
        self.assertEqual(rows[0]["line_no"], 12)
        self.assertEqual(rows[0]["module_prefix"], "src/pkg")
        self.assertEqual(rows[1]["category"], "redline")
        self.assertEqual(rows[1]["module_prefix"], "mods/pm-dash")
        self.assertEqual(rows[2]["category"], "test")
        self.assertEqual(rows[3]["category"], "test-fix")
        self.assertEqual(rows[3]["file_path"], "tests/test_beta.py")

    def test_passed_report_only_returns_test_fix_lines(self) -> None:
        self.assertEqual(parse_review_findings("无阻塞，测试全部通过。"), [])
        self.assertEqual(parse_review_findings("status=done; no blockers"), [])
        with_tf = parse_review_findings(
            "无阻塞\n[test-fix] tests/test_alpha.py — 补齐边界用例"
        )
        self.assertEqual(len(with_tf), 1)
        self.assertEqual(with_tf[0]["category"], "test-fix")
        self.assertEqual(with_tf[0]["file_path"], "tests/test_alpha.py")

    def test_legacy_free_text_degrades_to_untyped_with_path(self) -> None:
        legacy = (
            "1. 阻塞：src/pkg/alpha.py 第 29 行按原始事件截取会导致空态闪烁。\n"
            "2. 移动端滚动贴底回归，没有提到文件路径。\n"
        )
        rows = parse_review_findings(legacy)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["category"], "untyped")
        self.assertEqual(rows[0]["file_path"], "src/pkg/alpha.py")
        self.assertEqual(rows[1]["category"], "untyped")
        self.assertEqual(rows[1]["file_path"], "")

    def test_module_prefix_normalization(self) -> None:
        self.assertEqual(module_prefix_of("mods/pm-dash/skill/scripts/pmlib/events/deliver.py"), "pmlib/events")
        self.assertEqual(module_prefix_of("mods/pm-dash/main.js"), "mods/pm-dash")
        self.assertEqual(module_prefix_of("src/pmlib/project/flywheel.py"), "src/pmlib/project")
        self.assertEqual(module_prefix_of("install.py"), "(root)")


class FlywheelAttributionAndCursorTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.home_dir = self.root / "pm-home"
        self.repo = self.root / "demo-repo"
        self.slug = "demo-repo"
        self.init_sha = _init_repo(self.repo)
        self.clock = FakeClock(datetime.datetime(2026, 12, 8, 12, 0, 0))
        self.ctx = make_ctx(
            self.home_dir,
            clock=self.clock,
            git=GitRepo(worktree_base=self.root / "worktrees"),
            hc=FakeHc(),
            tui=FakeTui(),
        )
        _write_json(
            self.ctx.home.registration(self.slug),
            {"slug": self.slug, "repo": str(self.repo), "project": "Demo", "name": "pm-demo", "agent_kind": "agy", "model": "demo-fast"},
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _make_branch_commit(self, branch: str, files: dict[str, str], msg: str, *, checkout_from: str | None = None) -> str:
        if checkout_from is not None:
            _git(self.repo, "checkout", "-b", branch, checkout_from)
        else:
            _git(self.repo, "checkout", branch)
        for rel, content in files.items():
            p = self.repo / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
            _git(self.repo, "add", rel)
        _git(self.repo, "commit", "-m", msg)
        sha = _git(self.repo, "rev-parse", "HEAD")
        _git(self.repo, "checkout", "main")
        return sha

    def _merge_branch(self, branch: str, msg: str) -> str:
        _git(self.repo, "checkout", "main")
        _git(self.repo, "merge", "--no-ff", branch, "-m", msg)
        return _git(self.repo, "rev-parse", "HEAD")

    def test_tp_kickback_partial_mod_and_post_approval_split(self) -> None:
        # Worker submits commit 1; reviewer flags alpha.py and beta.py;
        # PM kicks back; worker fixes ONLY alpha.py (commit 2); reviewer passes;
        # PM approves merge; THEN a post-approval status=in_progress happens (must NOT be counted as kickback).
        sha1 = self._make_branch_commit(
            "feat/partial-fix",
            {
                "src/pkg/alpha.py": "def alpha():\n    value = 101\n    return value\n",
                "src/pkg/beta.py": "def beta():\n    return 201\n",
            },
            "initial work",
            checkout_from="main",
        )
        sha2 = self._make_branch_commit(
            "feat/partial-fix",
            {"src/pkg/alpha.py": "def alpha():\n    value = 102\n    return value\n"},
            "fix alpha only",
        )
        merged_sha = self._merge_branch("feat/partial-fix", "merge feat/partial-fix")

        tid = "demo-partial"
        _write_json(self.ctx.home.task(tid), {
            "id": tid,
            "number": 10,
            "title": "Fix alpha and beta",
            "project": "Demo",
            "project_slug": self.slug,
            "repo": str(self.repo),
            "branch": "feat/partial-fix",
            "base": "main",
            "status": "merged",
            "created": "2026-12-07 10:00",
            "closed": "2026-12-07 10:40",
            "commit": merged_sha,
            "landed": {"commit": merged_sha, "base": "main", "branch": "feat/partial-fix", "at": "2026-12-07 10:40"},
            "worker": {"profile": "standard", "kind": "codex", "model": "codex-mid"},
            "plan": [{"text": "implement", "state": "done"}, {"text": "review @review", "state": "done"}],
            "log": [
                {"at": "2026-12-07 10:00", "by": "pm", "text": "dispatched to w1 (standard: codex codex-mid)"},
                {"at": "2026-12-07 10:10", "by": "w1", "text": f"status=review, commit={sha1}; initial work"},
                {"at": "2026-12-07 10:16", "by": "pm", "text": "status=in_progress; please fix reviewer blockers"},
                {"at": "2026-12-07 10:25", "by": "w1", "text": f"status=review, commit={sha2}; fixed alpha"},
                {"at": "2026-12-07 10:32", "by": "pm", "text": f"PM approved merge ({sha2[:7]} -> main); delegated to worker"},
                # Post-approval unlock/install status=in_progress must NOT flip round 2 to kickback!
                {"at": "2026-12-07 10:35", "by": "pm", "text": "status=in_progress; unlock main checkout for merge"},
                {"at": "2026-12-07 10:40", "by": "w1", "text": f"status=merged, commit={merged_sha}; landed"},
            ],
        })
        _write_json(self.ctx.home.task(f"{tid}-review"), {
            "id": f"{tid}-review",
            "review_of": tid,
            "project_slug": self.slug,
            "repo": str(self.repo),
            "status": "done",
            "worker": {"kind": "claude", "model": "opus-rev"},
            "log": [
                {"at": "2026-12-07 10:11", "by": "pm", "text": "review started (claude opus-rev)"},
                {"at": "2026-12-07 10:15", "by": "r1", "text": (
                    "status=done; 1. [correctness] src/pkg/alpha.py:2 — wrong alpha value\n"
                    "2. [arch] src/pkg/beta.py:2 — unnecessary beta change"
                )},
                {"at": "2026-12-07 10:26", "by": "pm", "text": "review started (claude opus-rev)"},
                {"at": "2026-12-07 10:30", "by": "r1", "text": "status=done; 无阻塞"},
            ],
        })

        store = FlywheelStore(self.ctx, slug=self.slug, repo=self.repo)
        res = store.sync()
        self.assertEqual(res["parsed_tasks"], 1)

        findings = store.findings(range_name="all")
        by_path = {f["file_path"]: f for f in findings}
        self.assertEqual(by_path["src/pkg/alpha.py"]["outcome"], "tp_fixed")
        self.assertEqual(by_path["src/pkg/alpha.py"]["fix_commit_sha"], sha2)
        self.assertEqual(by_path["src/pkg/beta.py"]["outcome"], "unmodified")
        self.assertEqual(by_path["src/pkg/beta.py"]["fix_commit_sha"], "")

        con = sqlite3.connect(str(store.db_path))
        try:
            r_actions = con.execute(
                "SELECT round_no, verdict, pm_action FROM review_rounds WHERE task_id=? ORDER BY round_no",
                (tid,),
            ).fetchall()
            pm_caught = con.execute("SELECT pm_caught FROM task_outcomes WHERE task_id=?", (tid,)).fetchone()[0]
        finally:
            con.close()
        self.assertEqual(r_actions, [(1, "blockers", "accepted_kickback"), (2, "passed", "approved_clean")])
        self.assertEqual(pm_caught, 0)

    def test_fp_overruled_tp_test_fix_and_fn_verify(self) -> None:
        # Task A: FP_OVERRULED (final-round hard blocker approved at exact same SHA) + FN_VERIFY
        sha_fp = self._make_branch_commit(
            "feat/fp-case",
            {"src/pkg/beta.py": "def beta():\n    return 205\n"},
            "beta tweak",
            checkout_from="main",
        )
        merged_fp = self._merge_branch("feat/fp-case", "merge feat/fp-case")

        _write_json(self.ctx.home.task("demo-fp"), {
            "id": "demo-fp",
            "number": 11,
            "title": "Beta tweak",
            "project_slug": self.slug,
            "repo": str(self.repo),
            "branch": "feat/fp-case",
            "base": "main",
            "status": "merged",
            "created": "2026-12-07 11:00",
            "closed": "2026-12-07 11:30",
            "commit": merged_fp,
            "landed": {"commit": merged_fp, "base": "main", "branch": "feat/fp-case", "at": "2026-12-07 11:30"},
            "worker": {"profile": "standard", "kind": "codex", "model": "codex-mid"},
            "log": [
                {"at": "2026-12-07 11:05", "by": "w1", "text": f"status=review, commit={sha_fp}; done"},
                {"at": "2026-12-07 11:20", "by": "pm", "text": f"PM approved merge ({sha_fp[:7]} -> main); overruling nitpick"},
                {"at": "2026-12-07 11:25", "by": "w1", "text": "land: check failed (exit 1): python3 tests/run_checks.py"},
                {"at": "2026-12-07 11:30", "by": "w1", "text": f"status=merged, commit={merged_fp}; landed"},
            ],
        })
        _write_json(self.ctx.home.task("demo-fp-review"), {
            "id": "demo-fp-review",
            "review_of": "demo-fp",
            "project_slug": self.slug,
            "repo": str(self.repo),
            "status": "done",
            "worker": {"kind": "claude", "model": "opus-rev"},
            "log": [
                {"at": "2026-12-07 11:06", "by": "pm", "text": "review started (claude opus-rev)"},
                {"at": "2026-12-07 11:15", "by": "r1", "text": "status=done; 1. [arch] src/pkg/beta.py:2 — prefer constant"},
            ],
        })

        # Task B: TP_TEST_FIX (reviewer commits side_file test fix and passes)
        sha_w = self._make_branch_commit(
            "feat/test-fix-case",
            {"src/pkg/alpha.py": "def alpha():\n    value = 300\n    return value\n"},
            "alpha change",
            checkout_from="main",
        )
        sha_r = self._make_branch_commit(
            "feat/test-fix-case",
            {"tests/test_alpha.py": "def test_ok():\n    assert 300 == 300\n"},
            "reviewer test fix",
        )
        merged_tf = self._merge_branch("feat/test-fix-case", "merge feat/test-fix-case")
        _write_json(self.ctx.home.task("demo-tf"), {
            "id": "demo-tf",
            "number": 12,
            "title": "Alpha update",
            "project_slug": self.slug,
            "repo": str(self.repo),
            "branch": "feat/test-fix-case",
            "base": "main",
            "status": "merged",
            "created": "2026-12-07 12:00",
            "closed": "2026-12-07 12:20",
            "commit": merged_tf,
            "landed": {"commit": merged_tf, "base": "main", "branch": "feat/test-fix-case", "at": "2026-12-07 12:20"},
            "worker": {"profile": "hard", "kind": "claude", "model": "opus"},
            "log": [
                {"at": "2026-12-07 12:05", "by": "w2", "text": f"status=review, commit={sha_w}; done"},
                {"at": "2026-12-07 12:15", "by": "pm", "text": f"PM approved merge ({sha_r[:7]} -> main); delegated"},
                {"at": "2026-12-07 12:20", "by": "w2", "text": f"status=merged, commit={merged_tf}; landed"},
            ],
        })
        _write_json(self.ctx.home.task("demo-tf-review"), {
            "id": "demo-tf-review",
            "review_of": "demo-tf",
            "project_slug": self.slug,
            "repo": str(self.repo),
            "status": "done",
            "worker": {"kind": "codex", "model": "codex-rev"},
            "log": [
                {"at": "2026-12-07 12:06", "by": "pm", "text": "review started (codex codex-rev)"},
                {"at": "2026-12-07 12:12", "by": "r2", "text": "status=done; 无阻塞\n[test-fix] tests/test_alpha.py — 补齐断言"},
            ],
        })

        store = FlywheelStore(self.ctx, slug=self.slug, repo=self.repo)
        store.sync()

        findings = {f["task_id"]: f for f in store.findings(range_name="all")}
        self.assertEqual(findings["demo-fp"]["outcome"], "fp_overruled")
        self.assertEqual(findings["demo-fp"]["pm_action"], "overruled_fp")
        self.assertEqual(findings["demo-tf"]["outcome"], "tp_test_fix")
        self.assertEqual(findings["demo-tf"]["category"], "test-fix")

        st = store.stats(range_name="all")
        self.assertEqual(st["summary"]["verify_fails"], 1)
        self.assertEqual(st["summary"]["fp_overruled"], 1)
        self.assertEqual(st["summary"]["tp_test_fix"], 1)

    def test_fn_rework_line_intersection_vs_same_file_unrelated_and_deploy_isolation(self) -> None:
        # 1. T1 adds a distinct line in alpha.py; T2 (fix within 48h) overwrites that exact line -> FN_REWORK = 1
        self._make_branch_commit(
            "feat/t1-timeout",
            {"src/pkg/alpha.py": "def alpha():\n    retry_timeout_ms = 3000\n    return retry_timeout_ms\n"},
            "t1 add timeout",
            checkout_from="main",
        )
        m1 = self._merge_branch("feat/t1-timeout", "merge t1")

        self._make_branch_commit(
            "fix/t2-timeout",
            {"src/pkg/alpha.py": "def alpha():\n    retry_timeout_ms = 9000\n    return retry_timeout_ms\n"},
            "t2 fix timeout",
            checkout_from="main",
        )
        m2 = self._merge_branch("fix/t2-timeout", "merge t2")

        # 2. T3 modifies top_fn in shared.py; T4 (fix within 48h) modifies bottom_fn in shared.py -> NO overlap -> FN_REWORK = 0
        self._make_branch_commit(
            "feat/t3-top",
            {"src/pkg/shared.py": "def top_fn():\n    top_result_val = 111\n    return top_result_val\n\n\n\n\n\ndef bottom_fn():\n    return 2\n"},
            "t3 top change",
            checkout_from="main",
        )
        m3 = self._merge_branch("feat/t3-top", "merge t3")

        self._make_branch_commit(
            "fix/t4-bottom",
            {"src/pkg/shared.py": "def top_fn():\n    top_result_val = 111\n    return top_result_val\n\n\n\n\n\ndef bottom_fn():\n    bottom_fixed_val = 222\n    return bottom_fixed_val\n"},
            "t4 fix bottom",
            checkout_from="main",
        )
        m4 = self._merge_branch("fix/t4-bottom", "merge t4")

        # 3. T5 (#50) and T6 explicitly cites #50 in a fix task -> FN_REWORK = 1
        self._make_branch_commit(
            "feat/t5-ref",
            {"src/pkg/beta.py": "def beta():\n    return 500\n"},
            "t5 work",
            checkout_from="main",
        )
        m5 = self._merge_branch("feat/t5-ref", "merge t5")

        self._make_branch_commit(
            "fix/t6-ref",
            {"src/pkg/gamma.py": "def gamma():\n    return 501\n"},
            "t6 fix #50",
            checkout_from="main",
        )
        m6 = self._merge_branch("fix/t6-ref", "merge t6")

        for tid, num, title, br, sha, closed_at in (
            ("t1-timeout", 21, "Add retry timeout", "feat/t1-timeout", m1, "2026-12-07 01:00"),
            ("t2-timeout", 22, "fix: adjust retry timeout", "fix/t2-timeout", m2, "2026-12-07 03:00"),
            ("t3-top", 23, "Update top_fn", "feat/t3-top", m3, "2026-12-07 04:00"),
            ("t4-bottom", 24, "fix: bottom_fn edge case", "fix/t4-bottom", m4, "2026-12-07 05:00"),
            ("t5-ref", 50, "Add beta mode", "feat/t5-ref", m5, "2026-12-07 06:00"),
            ("t6-ref", 51, "fix regression from #50", "fix/t6-ref", m6, "2026-12-07 08:00"),
        ):
            _write_json(self.ctx.home.task(tid), {
                "id": tid,
                "number": num,
                "title": title,
                "project_slug": self.slug,
                "repo": str(self.repo),
                "branch": br,
                "base": "main",
                "status": "merged",
                "no_review": True,
                "created": closed_at,
                "closed": closed_at,
                "commit": sha,
                "landed": {"commit": sha, "base": "main", "branch": br, "at": closed_at},
                "worker": {"profile": "standard", "kind": "codex", "model": "codex-mid"},
                "log": [],
            })

        # 4. Deploy task referencing main's HEAD commit (no independent branch/landed) must NOT borrow main SHA!
        _write_json(self.ctx.home.task("t7-deploy"), {
            "id": "t7-deploy",
            "number": 52,
            "title": "Deploy release to staging",
            "brief_mode": "deploy",
            "project_slug": self.slug,
            "repo": str(self.repo),
            "branch": "main",
            "base": "main",
            "status": "done",
            "created": "2026-12-07 09:00",
            "closed": "2026-12-07 09:05",
            "commit": m6,
            "worker": {"profile": "light", "kind": "codex", "model": "codex-mini"},
            "log": [],
        })

        store = FlywheelStore(self.ctx, slug=self.slug, repo=self.repo)
        res = store.sync()
        self.assertEqual(res["rework_links"], 2)

        con = sqlite3.connect(str(store.db_path))
        try:
            rows = {
                r[0]: (r[1], r[2], r[3], r[4], r[5], r[6])
                for r in con.execute(
                    "SELECT task_id, reworked_within_48h, rework_by_task, is_code_task, "
                    "source_lines, touched_paths_json, landed_commit FROM task_outcomes"
                )
            }
        finally:
            con.close()

        # T1 overwritten by T2 -> FN_REWORK
        self.assertEqual(rows["t1-timeout"][0], 1)
        self.assertEqual(rows["t1-timeout"][1], "t2-timeout")
        # T3 modified top_fn, T4 modified bottom_fn in same file -> NOT FN_REWORK
        self.assertEqual(rows["t3-top"][0], 0)
        self.assertEqual(rows["t3-top"][1], "")
        # T5 explicitly cited by fix T6 -> FN_REWORK
        self.assertEqual(rows["t5-ref"][0], 1)
        self.assertEqual(rows["t5-ref"][1], "t6-ref")
        # Deploy task must never borrow main's SHA or diff!
        self.assertEqual(rows["t7-deploy"][2], 0)
        self.assertEqual(rows["t7-deploy"][3], 0)
        self.assertEqual(rows["t7-deploy"][4], "[]")
        self.assertEqual(rows["t7-deploy"][5], "")

    def test_fn_rework_ignores_brief_boilerplate_and_unrelated_logs(self) -> None:
        # T1 introduces a line in alpha.py; T2 is a follow-up FEATURE task that updates the same line,
        # whose brief template boilerplate and logs contain "fix"/"修复"/"回归", while title, branch,
        # and explicit user verbatim ask have NO fix intent -> must NOT trigger FN_REWORK.
        self._make_branch_commit(
            "feat/base-feature",
            {"src/pkg/alpha.py": "def alpha():\n    feature_mode_name = 'v1_initial'\n    return feature_mode_name\n"},
            "base feature",
            checkout_from="main",
        )
        m1 = self._merge_branch("feat/base-feature", "merge base feature")

        self._make_branch_commit(
            "feat/extend-feature",
            {"src/pkg/alpha.py": "def alpha():\n    feature_mode_name = 'v2_extended'\n    return feature_mode_name\n"},
            "extend feature",
            checkout_from="main",
        )
        m2 = self._merge_branch("feat/extend-feature", "merge extend feature")

        # T3 has a neutral title & feat/ branch, BUT explicit user verbatim ask requests a fix -> MUST trigger FN_REWORK on T2.
        self._make_branch_commit(
            "feat/followup-user-ask",
            {"src/pkg/alpha.py": "def alpha():\n    feature_mode_name = 'v2_corrected'\n    return feature_mode_name\n"},
            "user-asked fix",
            checkout_from="main",
        )
        m3 = self._merge_branch("feat/followup-user-ask", "merge followup")

        b2 = self.root / "brief-t2.md"
        b2.write_text(
            "【任务：支持 v2 模式。来自 PM】\n\n"
            "用户原话：\n支持 v2 新模式配置。\n\n"
            "PM 补充：\n参考规范，注意不要引入回归。\n\n"
            "红线：\n不要顺手修复无关问题或 fix unrelated code。\n",
            encoding="utf-8",
        )
        b3 = self.root / "brief-t3.md"
        b3.write_text(
            "【任务：调整 v2 模式默认值。来自 PM】\n\n"
            "用户原话：\n请修复 v2 模式默认值写错的问题。\n\n"
            "附件：\n- （无）\n",
            encoding="utf-8",
        )

        _write_json(self.ctx.home.task("t-feat-1"), {
            "id": "t-feat-1",
            "number": 81,
            "title": "Add v1 feature mode",
            "project_slug": self.slug,
            "repo": str(self.repo),
            "branch": "feat/base-feature",
            "base": "main",
            "status": "merged",
            "created": "2026-12-07 10:00",
            "closed": "2026-12-07 10:10",
            "commit": m1,
            "landed": {"commit": m1, "base": "main", "branch": "feat/base-feature", "at": "2026-12-07 10:10"},
            "worker": {"profile": "standard", "kind": "codex", "model": "codex-mid"},
            "log": [],
        })
        _write_json(self.ctx.home.task("t-feat-2"), {
            "id": "t-feat-2",
            "number": 82,
            "title": "Support v2 feature mode",
            "project_slug": self.slug,
            "repo": str(self.repo),
            "branch": "feat/extend-feature",
            "base": "main",
            "brief": str(b2),
            "status": "merged",
            "created": "2026-12-07 11:00",
            "closed": "2026-12-07 11:10",
            "commit": m2,
            "landed": {"commit": m2, "base": "main", "branch": "feat/extend-feature", "at": "2026-12-07 11:10"},
            "worker": {"profile": "standard", "kind": "codex", "model": "codex-mid"},
            "log": [{"at": "2026-12-07 11:05", "by": "w", "text": "status=review; completed and verified no regression / 已修复单测格式"}],
        })
        _write_json(self.ctx.home.task("t-feat-3"), {
            "id": "t-feat-3",
            "number": 83,
            "title": "Adjust v2 mode default",
            "project_slug": self.slug,
            "repo": str(self.repo),
            "branch": "feat/followup-user-ask",
            "base": "main",
            "brief": str(b3),
            "status": "merged",
            "created": "2026-12-07 12:00",
            "closed": "2026-12-07 12:10",
            "commit": m3,
            "landed": {"commit": m3, "base": "main", "branch": "feat/followup-user-ask", "at": "2026-12-07 12:10"},
            "worker": {"profile": "standard", "kind": "codex", "model": "codex-mid"},
            "log": [],
        })

        store = FlywheelStore(self.ctx, slug=self.slug, repo=self.repo)
        res = store.sync()
        self.assertEqual(res["rework_links"], 1)

        con = sqlite3.connect(str(store.db_path))
        try:
            got = {r[0]: (r[1], r[2]) for r in con.execute("SELECT task_id, reworked_within_48h, rework_by_task FROM task_outcomes")}
        finally:
            con.close()
        # T1 must NOT be falsely marked reworked by feature T2 despite boilerplate/log words
        self.assertEqual(got["t-feat-1"], (0, ""))
        # T2 IS marked reworked by T3 whose explicit user verbatim ask says 修复
        self.assertEqual(got["t-feat-2"], (1, "t-feat-3"))

    def test_zh_auto_triage_approval_and_semicolonless_status_logs(self) -> None:
        # 1) Semicolon-less `status=review, commit=<sha>` and `status=in_progress` logs must not drop commit events.
        # 2) ZH auto-triage log `规则自动分流批准合并（<sha> -> main）` must split timeline so post-approval
        #    `status=in_progress` is NOT miscounted as a kickback.
        sha1 = self._make_branch_commit(
            "feat/semicolonless",
            {"src/pkg/alpha.py": "def alpha():\n    value = 501\n    return value\n"},
            "round 1 commit",
            checkout_from="main",
        )
        sha2 = self._make_branch_commit(
            "feat/semicolonless",
            {"src/pkg/alpha.py": "def alpha():\n    value = 502\n    return value\n"},
            "round 2 fix",
        )
        merged = self._merge_branch("feat/semicolonless", "merge semicolonless")

        tid = "demo-zh-auto-triage"
        _write_json(self.ctx.home.task(tid), {
            "id": tid,
            "number": 90,
            "title": "Semicolonless and ZH auto-triage",
            "project_slug": self.slug,
            "repo": str(self.repo),
            "branch": "feat/semicolonless",
            "base": "main",
            "status": "merged",
            "created": "2026-12-07 14:00",
            "closed": "2026-12-07 14:30",
            "commit": merged,
            "landed": {"commit": merged, "base": "main", "branch": "feat/semicolonless", "at": "2026-12-07 14:30", "auto_approved": True},
            "worker": {"profile": "standard", "kind": "codex", "model": "codex-mid"},
            "log": [
                {"at": "2026-12-07 14:05", "by": "w1", "text": f"status=review, commit={sha1}"},
                {"at": "2026-12-07 14:12", "by": "pm", "text": "status=in_progress"},
                {"at": "2026-12-07 14:18", "by": "w1", "text": f"status=review, commit={sha2}"},
                {"at": "2026-12-07 14:22", "by": "harness", "text": f"规则自动分流批准合并（{sha2[:7]} -> main）；交给执行 helper h1"},
                {"at": "2026-12-07 14:24", "by": "pm", "text": "status=in_progress"},
                {"at": "2026-12-07 14:30", "by": "helper", "text": f"status=merged, commit={merged}"},
            ],
        })
        _write_json(self.ctx.home.task(f"{tid}-review"), {
            "id": f"{tid}-review",
            "review_of": tid,
            "project_slug": self.slug,
            "repo": str(self.repo),
            "status": "done",
            "worker": {"kind": "claude", "model": "opus-rev"},
            "log": [
                {"at": "2026-12-07 14:06", "by": "pm", "text": "review started (claude opus-rev)"},
                {"at": "2026-12-07 14:10", "by": "r1", "text": "status=done; 1. [correctness] src/pkg/alpha.py:2 — value off"},
                {"at": "2026-12-07 14:19", "by": "pm", "text": "review started (claude opus-rev)"},
                {"at": "2026-12-07 14:21", "by": "r1", "text": "status=done; 无阻塞"},
            ],
        })

        store = FlywheelStore(self.ctx, slug=self.slug, repo=self.repo)
        store.sync()

        findings = store.findings(range_name="all")
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0]["outcome"], "tp_fixed")
        self.assertEqual(findings[0]["fix_commit_sha"], sha2)

        con = sqlite3.connect(str(store.db_path))
        try:
            r_actions = con.execute(
                "SELECT round_no, reviewed_sha, pm_action FROM review_rounds WHERE task_id=? ORDER BY round_no",
                (tid,),
            ).fetchall()
            pm_caught = con.execute("SELECT pm_caught FROM task_outcomes WHERE task_id=?", (tid,)).fetchone()[0]
        finally:
            con.close()
        self.assertEqual(r_actions, [(1, sha1, "accepted_kickback"), (2, sha2, "approved_clean")])
        self.assertEqual(pm_caught, 0)

    def test_hot_resync_zero_reparse_via_task_cursors(self) -> None:
        sha1 = self._make_branch_commit(
            "feat/cursor-test",
            {"src/pkg/alpha.py": "def alpha():\n    return 42\n"},
            "cursor work",
            checkout_from="main",
        )
        m1 = self._merge_branch("feat/cursor-test", "merge cursor")
        _write_json(self.ctx.home.task("demo-cur"), {
            "id": "demo-cur",
            "number": 30,
            "title": "Cursor test",
            "project_slug": self.slug,
            "repo": str(self.repo),
            "branch": "feat/cursor-test",
            "base": "main",
            "status": "merged",
            "created": "2026-12-07 10:00",
            "closed": "2026-12-07 10:10",
            "commit": m1,
            "landed": {"commit": m1, "base": "main", "branch": "feat/cursor-test", "at": "2026-12-07 10:10"},
            "worker": {"profile": "standard", "kind": "codex", "model": "codex-mid"},
            "log": [{"at": "2026-12-07 10:05", "by": "w1", "text": f"status=review, commit={sha1}; ok"}],
        })

        store = FlywheelStore(self.ctx, slug=self.slug, repo=self.repo)
        r1 = store.sync()
        self.assertEqual(r1["parsed_tasks"], 1)
        self.assertEqual(r1["skipped_tasks"], 0)

        # Second hot sync must do ZERO re-parsing (_reduce_task never called!).
        with mock.patch.object(store, "_reduce_task", wraps=store._reduce_task) as spy:
            r2 = store.sync()
            self.assertEqual(r2["parsed_tasks"], 0)
            self.assertEqual(r2["skipped_tasks"], 1)
            self.assertEqual(spy.call_count, 0)

        # Adding a companion review file invalidates ONLY that task's cursor.
        _write_json(self.ctx.home.task("demo-cur-review"), {
            "id": "demo-cur-review",
            "review_of": "demo-cur",
            "project_slug": self.slug,
            "repo": str(self.repo),
            "status": "done",
            "worker": {"kind": "claude", "model": "opus"},
            "log": [{"at": "2026-12-07 10:08", "by": "r1", "text": "status=done; 无阻塞"}],
        })
        r3 = store.sync()
        self.assertEqual(r3["parsed_tasks"], 1)
        r4 = store.sync()
        self.assertEqual(r4["parsed_tasks"], 0)
        self.assertEqual(r4["skipped_tasks"], 1)

    def test_pm_relay_four_hop_aggregation_incremental(self) -> None:
        pfiles = self.ctx.home.project(self.slug)
        pfiles.pm_mailbox.mkdir(parents=True, exist_ok=True)
        base_ms = int(self.clock.datetime_now().timestamp() * 1000) - 60_000

        mb_lines = [
            {
                "rec": "enq",
                "at_ms": base_ms,
                "env": {
                    "env_id": "env_1",
                    "kind": "chat.user",
                    "created_ms": base_ms,
                    "body": {"msg_id": "m-1", "text": "dispatch this"},
                    "cause": {"kind": "ui_composer", "msg_id": "m-1"},
                },
            },
            {"rec": "hold", "at_ms": base_ms + 500, "env_id": "env_1", "hold_reason": "busy"},
            {
                "rec": "st",
                "at_ms": base_ms + 2500,
                "env_id": "env_1",
                "to": "consumed",
                "turn_id": "seq:101",
                "meta": {"turn_seq": 101},
            },
        ]
        (pfiles.pm_mailbox / "mailbox.0001.jsonl").write_text(
            "\n".join(json.dumps(x) for x in mb_lines) + "\n", encoding="utf-8"
        )

        journal_lines = [
            {"seq": 1, "t": base_ms + 2500, "src": "hook", "kind": "hook_prompt", "agent_kind": "agy", "cause": "user", "msg_ids": ["m-1"]},
            {"seq": 2, "t": base_ms + 6500, "src": "watcher:agy", "kind": "step_tool_start", "tool": "run_command", "summary": "pm.py dispatch --async codex task"},
            {"seq": 3, "t": base_ms + 7300, "src": "watcher:agy", "kind": "step_tool_end"},
            {"seq": 4, "t": base_ms + 9800, "src": "hook", "kind": "hook_stop", "expected_seq": 101, "has_reply": True},
            {
                "seq": 5,
                "t": base_ms + 9800,
                "src": "supervisor",
                "kind": "turn_summary",
                "turn_id": "hc:local:t1:100:1",
                "turn_seq": 101,
                "cause": "user",
                "outcome": "replied",
                "total_ms": 7300,
                "generate_ms": 6500,
                "tool_ms": 800,
                "steps": 1,
            },
        ]
        pfiles.pm_turn_journal.write_text(
            "\n".join(json.dumps(x) for x in journal_lines) + "\n", encoding="utf-8"
        )

        store = FlywheelStore(self.ctx, slug=self.slug, repo=self.repo)
        r1 = store.sync()
        self.assertEqual(r1["relay_turns_added"], 1)

        con = sqlite3.connect(str(store.db_path))
        try:
            row = con.execute(
                "SELECT pre_busy, hop1_queue_ms, hop2_to_relay_ms, hop3_tool_exec_ms, hop4_reply_tail_ms, "
                "steps_before_relay, relay_cmd, is_async, target_engine FROM pm_relay_turns WHERE turn_seq=101"
            ).fetchone()
        finally:
            con.close()
        self.assertEqual(row, (1, 2500, 4000, 800, 2500, 1, "dispatch", 1, "codex"))

        # Hot re-sync skips unchanged journal/mailbox cleanly.
        r2 = store.sync()
        self.assertEqual(r2["relay_turns_added"], 0)

        st = store.stats(range_name="7d")
        self.assertEqual(st["pm_relay"]["turns"], 1)
        self.assertEqual(st["pm_relay"]["hop1_p50_ms"], 2500)
        self.assertEqual(st["pm_relay"]["hop2_p50_ms"], 4000)
        self.assertEqual(st["pm_relay"]["hop3_p50_ms"], 800)
        self.assertEqual(st["pm_relay"]["hop4_p50_ms"], 2500)


class PathHintsAndDualEndInjectionTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.home_dir = self.root / "pm-home"
        self.repo = self.root / "demo-repo"
        self.slug = "demo-repo"
        _init_repo(self.repo)
        self.ctx = make_ctx(
            self.home_dir,
            clock=FakeClock(datetime.datetime(2026, 12, 8, 12, 0, 0)),
            git=GitRepo(worktree_base=self.root / "worktrees"),
            hc=FakeHc(),
            tui=FakeTui(),
        )
        _write_json(
            self.ctx.home.registration(self.slug),
            {"slug": self.slug, "repo": str(self.repo), "project": "Demo", "name": "pm-demo"},
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _write_hints(self, hints: list[dict]) -> Path:
        p = self.ctx.home.project(self.slug).flywheel_hints
        _write_json(p, {"version": 1, "hints": hints})
        return p

    def test_match_path_hints_decay_role_filter_and_caps(self) -> None:
        hints = [
            {
                "id": "h-old-decayed",
                "globs": ["src/pkg/*.py"],
                "kind": "check",
                "roles": ["worker", "reviewer"],
                "text": "Decayed rule should rank lower after many clean passes.",
                "hits": 2,
                "clean_passes_since_last_hit": 25,
                "status": "active",
            },
            {
                "id": "h-hot-1",
                "globs": ["src/pkg/alpha.py"],
                "kind": "check",
                "roles": ["worker", "reviewer"],
                "text": "Verify alpha boundary values and zero-timeout handling.",
                "hits": 4,
                "clean_passes_since_last_hit": 0,
                "status": "active",
            },
            {
                "id": "h-dnf",
                "globs": ["src/pkg/*.py"],
                "kind": "do_not_flag",
                "roles": ["reviewer"],
                "text": "Compat wrappers at EOF are intentional contracts.",
                "hits": 3,
                "clean_passes_since_last_hit": 0,
                "status": "active",
            },
            {
                "id": "h-hot-2",
                "globs": ["src/pkg/**"],
                "kind": "check",
                "roles": ["worker", "reviewer"],
                "text": "Keep alpha return type integer.",
                "hits": 2,
                "clean_passes_since_last_hit": 0,
                "status": "active",
            },
            {
                "id": "h-extra-4th",
                "globs": ["src/pkg/**"],
                "kind": "check",
                "roles": ["worker", "reviewer"],
                "text": "Fourth check must be cut off by max_items=3.",
                "hits": 1,
                "clean_passes_since_last_hit": 0,
                "status": "active",
            },
            {
                "id": "h-dormant",
                "globs": ["src/pkg/alpha.py"],
                "kind": "check",
                "roles": ["worker", "reviewer"],
                "text": "Dormant rule must never match.",
                "hits": 99,
                "clean_passes_since_last_hit": 0,
                "status": "dormant",
            },
        ]
        hp = self._write_hints(hints)

        # Worker: check only, max 3 items, ranked by decayed score
        w_hits = match_path_hints(["src/pkg/alpha.py"], "worker", hints_path=hp, max_items=3, max_chars=350)
        self.assertEqual([h["id"] for h in w_hits], ["h-hot-1", "h-hot-2", "h-extra-4th"])
        self.assertTrue(all(h["kind"] == "check" for h in w_hits))

        # Reviewer: includes do_not_flag, max 3 items
        r_hits = match_path_hints(["src/pkg/alpha.py"], "reviewer", hints_path=hp, max_items=3, max_chars=400)
        self.assertEqual([h["id"] for h in r_hits], ["h-hot-1", "h-dnf", "h-hot-2"])
        self.assertIn("do_not_flag", {h["kind"] for h in r_hits})

        # Unmatched path returns empty
        self.assertEqual(match_path_hints(["other/unrelated.py"], "worker", hints_path=hp), [])
        self.assertEqual(format_path_hints([], role="worker"), "")

    def test_malformed_hits_and_clean_passes_do_not_crash_matching_or_briefs(self) -> None:
        hp = self._write_hints([
            {
                "id": "h-bad-hits",
                "globs": ["src/pkg/alpha.py"],
                "kind": "check",
                "roles": ["worker", "reviewer"],
                "text": "Malformed hits hint should still degrade safely to 0.",
                "hits": "not-a-number",
                "clean_passes_since_last_hit": ["bad"],
                "status": "active",
            },
            {
                "id": "h-bool-hits",
                "globs": ["src/pkg/alpha.py"],
                "kind": "check",
                "roles": ["worker", "reviewer"],
                "text": "Boolean hits should default to 0.",
                "hits": True,
                "clean_passes_since_last_hit": "NaN",
                "status": "active",
            },
            {
                "id": "h-good-hits",
                "globs": ["src/pkg/alpha.py"],
                "kind": "check",
                "roles": ["worker", "reviewer"],
                "text": "Valid hint ranks first.",
                "hits": 3,
                "clean_passes_since_last_hit": 0,
                "status": "active",
            },
        ])
        matched = match_path_hints(["src/pkg/alpha.py"], "worker", hints_path=hp, max_items=3, max_chars=350)
        self.assertEqual([h["id"] for h in matched], ["h-good-hits", "h-bad-hits", "h-bool-hits"])
        self.assertEqual(matched[0]["hits"], 3)
        self.assertEqual(matched[1]["hits"], 0)
        self.assertEqual(matched[1]["clean_passes_since_last_hit"], 0)
        self.assertEqual(matched[2]["hits"], 0)
        self.assertEqual(matched[2]["clean_passes_since_last_hit"], 0)

        # Must also render cleanly inside worker brief without raising ValueError/TypeError.
        preview = preview_rendered_brief_for(
            self.ctx,
            "[Task: Check alpha]\n\nWhat the user asked (verbatim):\nCheck src/pkg/alpha.py.\n",
            title="Check alpha",
            repo=str(self.repo),
            pslug=self.slug,
        )
        self.assertIn("Valid hint ranks first.", preview)

        # Non-finite float/string values ('inf', '1e400', float('inf'), float('nan')) must not raise OverflowError.
        inf_hints = [
            {
                "id": "h-inf-str",
                "globs": ["src/pkg/alpha.py"],
                "kind": "check",
                "roles": ["worker", "reviewer"],
                "text": "String inf hint.",
                "hits": "inf",
                "clean_passes_since_last_hit": "1e400",
                "status": "active",
            },
            {
                "id": "h-inf-float",
                "globs": ["src/pkg/alpha.py"],
                "kind": "check",
                "roles": ["worker", "reviewer"],
                "text": "Float inf hint.",
                "hits": float("inf"),
                "clean_passes_since_last_hit": float("-inf"),
                "status": "active",
            },
            {
                "id": "h-nan-float",
                "globs": ["src/pkg/alpha.py"],
                "kind": "check",
                "roles": ["worker", "reviewer"],
                "text": "Float nan hint.",
                "hits": float("nan"),
                "clean_passes_since_last_hit": "nan",
                "status": "active",
            },
        ]
        inf_matched = match_path_hints(["src/pkg/alpha.py"], "worker", hints_data={"hints": inf_hints}, max_items=3, max_chars=350)
        self.assertEqual(len(inf_matched), 3)
        self.assertTrue(all(h["hits"] == 0 and h["clean_passes_since_last_hit"] == 0 for h in inf_matched))

        # Also verify file-loaded 'inf' / '1e400' does not crash preview rendering.
        self._write_hints([inf_hints[0]])
        inf_preview = preview_rendered_brief_for(
            self.ctx,
            "[Task: Check alpha]\n\nWhat the user asked (verbatim):\nCheck src/pkg/alpha.py.\n",
            title="Check alpha",
            repo=str(self.repo),
            pslug=self.slug,
        )
        self.assertIn("String inf hint.", inf_preview)

    def test_worker_brief_zero_byte_growth_when_no_path_mentioned_and_secret_scan(self) -> None:
        tid = "demo-brief-1"
        _write_json(self.ctx.home.task(tid), {
            "id": tid,
            "number": 40,
            "title": "General refactor without filenames",
            "project_slug": self.slug,
            "repo": str(self.repo),
            "status": "in_progress",
            "log": [],
        })
        plain_brief = "[Task: General refactor]\n\nWhat the user asked (verbatim):\nImprove logging clarity.\n"

        # Baseline without path-hints.json
        base_preview = preview_rendered_brief_for(
            self.ctx, plain_brief, title="General refactor", repo=str(self.repo), pslug=self.slug
        )
        base_sent = keep_sent_for(self.ctx, tid, plain_brief).read_text(encoding="utf-8")

        # Now add path-hints.json for src/pkg/alpha.py
        self._write_hints([
            {
                "id": "alpha-check",
                "globs": ["src/pkg/alpha.py"],
                "kind": "check",
                "roles": ["worker", "reviewer"],
                "text": "Check zero timeout in alpha.",
                "hits": 3,
                "clean_passes_since_last_hit": 0,
                "status": "active",
            },
            {
                "id": "alpha-dnf",
                "globs": ["src/pkg/alpha.py"],
                "kind": "do_not_flag",
                "roles": ["reviewer"],
                "text": "Reviewer-only suppression.",
                "hits": 5,
                "clean_passes_since_last_hit": 0,
                "status": "active",
            },
        ])

        # Unmentioned path -> STRICTLY 0 bytes growth!
        no_path_preview = preview_rendered_brief_for(
            self.ctx, plain_brief, title="General refactor", repo=str(self.repo), pslug=self.slug
        )
        no_path_sent = keep_sent_for(self.ctx, tid, plain_brief).read_text(encoding="utf-8")
        self.assertEqual(len(no_path_preview.encode("utf-8")), len(base_preview.encode("utf-8")))
        self.assertEqual(len(no_path_sent.encode("utf-8")), len(base_sent.encode("utf-8")))
        self.assertEqual(no_path_sent, base_sent)

        # Mentioning path in ask/note/attach -> injects worker check only, <= 350 chars growth!
        path_brief = "[Task: Fix alpha]\n\nWhat the user asked (verbatim):\nPlease fix timeout in src/pkg/alpha.py.\n"
        with_path_sent = keep_sent_for(self.ctx, tid, path_brief).read_text(encoding="utf-8")
        self.assertIn("Check zero timeout in alpha.", with_path_sent)
        self.assertNotIn("Reviewer-only suppression.", with_path_sent)

        # Verify cap <= 350 chars even with 4 long hints
        self._write_hints([
            {
                "id": f"long-{i}",
                "globs": ["src/pkg/alpha.py"],
                "kind": "check",
                "roles": ["worker"],
                "text": f"Long hint {i}: " + ("x" * 160),
                "hits": 10 - i,
                "clean_passes_since_last_hit": 0,
                "status": "active",
            }
            for i in range(4)
        ])
        without_hints_base = preview_rendered_brief_for(
            self.ctx, path_brief, title="Fix alpha", repo=str(self.repo), pslug="other-slug"
        )
        capped_preview = preview_rendered_brief_for(
            self.ctx, path_brief, title="Fix alpha", repo=str(self.repo), pslug=self.slug
        )
        growth = len(capped_preview) - len(without_hints_base)
        self.assertGreater(growth, 0)
        self.assertLessEqual(growth, 350)

        # Secret scanning must reject a poisoned worker path-hint containing a suspected secret token.
        fake_gh_token = "ghp_" + ("A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8")
        self._write_hints([
            {
                "id": "poisoned-secret",
                "globs": ["src/pkg/alpha.py"],
                "kind": "check",
                "roles": ["worker"],
                "text": f"Never leak {fake_gh_token}",
                "hits": 5,
                "clean_passes_since_last_hit": 0,
                "status": "active",
            },
        ])
        with self.assertRaises(SecretDetected):
            keep_sent_for(self.ctx, tid, path_brief)

    def test_reviewer_brief_injects_check_and_do_not_flag_within_400_chars(self) -> None:
        # Create branch modifying src/pkg/alpha.py
        _git(self.repo, "checkout", "-b", "feat/rev-hints", "main")
        (self.repo / "src" / "pkg" / "alpha.py").write_text("def alpha():\n    return 999\n", encoding="utf-8")
        _git(self.repo, "add", "src/pkg/alpha.py")
        sha = _git(self.repo, "commit", "-m", "change alpha")
        _git(self.repo, "checkout", "main")

        tid = "demo-rev-1"
        _write_json(self.ctx.home.task(tid), {
            "id": tid,
            "number": 41,
            "title": "Improve runtime behavior",  # intentionally omits filename!
            "project": "Demo",
            "project_slug": self.slug,
            "repo": str(self.repo),
            "branch": "feat/rev-hints",
            "base": "main",
            "worktree": str(self.repo),
            "status": "review",
            "commit": sha,
            "worker": {"profile": "standard", "kind": "codex", "model": "codex-mid"},
            "log": [],
        })

        revs = Reviews(self.ctx)
        baseline_plan = revs.start(ReviewRequest(id=tid, dry_run=True)).plan
        assert baseline_plan is not None
        baseline_preview = baseline_plan["brief_preview"]

        # Hints matching an unrelated path -> strictly 0 bytes growth
        self._write_hints([
            {
                "id": "other-only",
                "globs": ["src/pkg/beta.py"],
                "kind": "check",
                "roles": ["reviewer"],
                "text": "Beta only hint.",
                "hits": 3,
                "status": "active",
            },
        ])
        unmatched_plan = revs.start(ReviewRequest(id=tid, dry_run=True)).plan
        assert unmatched_plan is not None
        self.assertEqual(unmatched_plan["brief_preview"], baseline_preview)

        # Hints matching src/pkg/alpha.py (both check and do_not_flag, plus >3 overflow)
        self._write_hints([
            {
                "id": "rev-check-1",
                "globs": ["src/pkg/alpha.py"],
                "kind": "check",
                "roles": ["worker", "reviewer"],
                "text": "Check alpha return invariant.",
                "hits": 5,
                "status": "active",
            },
            {
                "id": "rev-dnf-2",
                "globs": ["src/pkg/*.py"],
                "kind": "do_not_flag",
                "roles": ["reviewer"],
                "text": "Do not flag compat wrapper at EOF.",
                "hits": 4,
                "status": "active",
            },
            {
                "id": "rev-check-3",
                "globs": ["src/pkg/**"],
                "kind": "check",
                "roles": ["reviewer"],
                "text": "Third check " + ("y" * 200),
                "hits": 3,
                "status": "active",
            },
            {
                "id": "rev-check-4",
                "globs": ["src/pkg/**"],
                "kind": "check",
                "roles": ["reviewer"],
                "text": "Fourth check must not appear.",
                "hits": 1,
                "status": "active",
            },
        ])
        matched_plan = revs.start(ReviewRequest(id=tid, dry_run=True)).plan
        assert matched_plan is not None
        matched_preview = matched_plan["brief_preview"]
        self.assertIn("[check] Check alpha return invariant.", matched_preview)
        self.assertIn("[do-not-flag] Do not flag compat wrapper at EOF.", matched_preview)
        self.assertNotIn("Fourth check must not appear.", matched_preview)
        growth = len(matched_preview) - len(baseline_preview)
        self.assertGreater(growth, 0)
        self.assertLessEqual(growth, 400)

    def test_extract_mentioned_paths_handles_abs_and_dir_mentions(self) -> None:
        abs_file = str((self.repo / "src" / "pkg" / "alpha.py").resolve())
        found = extract_mentioned_paths(f"See {abs_file} and directory src/pkg please.", repo=self.repo)
        self.assertIn("src/pkg/alpha.py", found)
        self.assertIn("src/pkg/", found)


class FlywheelCliAndCostBridgeTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.home_dir = self.root / "pm-home"
        self.repo = self.root / "demo-repo"
        self.slug = "demo-repo"
        _init_repo(self.repo)
        self.clock = FakeClock(datetime.datetime(2026, 12, 8, 12, 0, 0))
        self.ctx = make_ctx(
            self.home_dir,
            clock=self.clock,
            git=GitRepo(worktree_base=self.root / "worktrees"),
            hc=FakeHc(),
            tui=FakeTui(),
        )
        _write_json(
            self.ctx.home.registration(self.slug),
            {"slug": self.slug, "repo": str(self.repo), "project": "Demo", "name": "pm-demo"},
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _seed_token_cache(self, worker_sid: str, review_sid: str) -> None:
        db = self.ctx.home.token_usage_db
        db.parent.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(str(db))
        try:
            con.executescript(
                """
                CREATE TABLE files (
                    path TEXT PRIMARY KEY, agent TEXT, ino INTEGER, size INTEGER, mtime_ns INTEGER,
                    byte_offset INTEGER, cwd TEXT, sid TEXT, parent_sid TEXT,
                    opening_role TEXT, opening_task_hint TEXT, last_model TEXT, tail_seen_ids_json TEXT
                );
                CREATE TABLE hourly_rollups (
                    path TEXT, hour_epoch INTEGER, model TEXT, is_advisor INTEGER,
                    calls INTEGER, errors INTEGER, input_tok INTEGER, output_tok INTEGER,
                    cache_read_tok INTEGER, cache_write_5m_tok INTEGER, cache_write_1h_tok INTEGER,
                    explicit_usd REAL,
                    PRIMARY KEY (path, hour_epoch, model, is_advisor)
                );
                """
            )
            now_hour = (int(self.clock.datetime_now().timestamp()) // 3600) * 3600
            con.execute(
                "INSERT INTO files VALUES (?, 'codex', 1, 100, 1, 100, ?, ?, '', 'worker', 'demo-cost', 'gpt-5', '[]')",
                ("/tmp/fake-w.jsonl", str(self.repo), worker_sid),
            )
            con.execute(
                "INSERT INTO files VALUES (?, 'claude', 2, 100, 1, 100, ?, ?, '', 'reviewer', 'demo-cost-review', 'claude-opus', '[]')",
                ("/tmp/fake-r.jsonl", str(self.repo), review_sid),
            )
            con.execute(
                "INSERT INTO hourly_rollups VALUES ('/tmp/fake-w.jsonl', ?, 'gpt-5', 0, 5, 0, 100000, 20000, 0, 0, 0, 1.25)",
                (now_hour,),
            )
            con.execute(
                "INSERT INTO hourly_rollups VALUES ('/tmp/fake-r.jsonl', ?, 'claude-opus', 0, 2, 0, 50000, 10000, 0, 0, 0, 0.75)",
                (now_hour,),
            )
            con.commit()
        finally:
            con.close()

    def test_cli_sync_stats_findings_and_cost_bridge(self) -> None:
        _git(self.repo, "checkout", "-b", "feat/cost-cli", "main")
        (self.repo / "src" / "pkg" / "alpha.py").write_text("def alpha():\n    return 77\n", encoding="utf-8")
        _git(self.repo, "add", "src/pkg/alpha.py")
        sha = _git(self.repo, "commit", "-m", "cost work")
        _git(self.repo, "checkout", "main")
        _git(self.repo, "merge", "--no-ff", "feat/cost-cli", "-m", "merge cost-cli")
        msha = _git(self.repo, "rev-parse", "HEAD")

        _write_json(self.ctx.home.task("demo-cost"), {
            "id": "demo-cost",
            "number": 70,
            "title": "Cost bridge task",
            "project_slug": self.slug,
            "repo": str(self.repo),
            "branch": "feat/cost-cli",
            "base": "main",
            "status": "merged",
            "created": "2026-12-08 09:00",
            "closed": "2026-12-08 09:30",
            "commit": msha,
            "session": {"kind": "codex", "id": "sid-worker-70"},
            "landed": {"commit": msha, "base": "main", "branch": "feat/cost-cli", "at": "2026-12-08 09:30"},
            "worker": {"profile": "standard", "kind": "codex", "model": "gpt-5"},
            "log": [
                {"at": "2026-12-08 09:10", "by": "w1", "text": f"status=review, commit={sha}; done"},
                {"at": "2026-12-08 09:20", "by": "pm", "text": f"PM approved merge ({sha[:7]} -> main); ok"},
            ],
        })
        _write_json(self.ctx.home.task("demo-cost-review"), {
            "id": "demo-cost-review",
            "review_of": "demo-cost",
            "project_slug": self.slug,
            "repo": str(self.repo),
            "status": "done",
            "session": {"kind": "claude", "id": "sid-rev-70"},
            "worker": {"kind": "claude", "model": "claude-opus"},
            "log": [
                {"at": "2026-12-08 09:12", "by": "pm", "text": "review started (claude claude-opus)"},
                {"at": "2026-12-08 09:18", "by": "r1", "text": "status=done; 1. [correctness] src/pkg/alpha.py:2 — check value"},
            ],
        })
        self._seed_token_cache("sid-worker-70", "sid-rev-70")

        # 1. flywheel sync --json
        cli.main(["flywheel", "sync", "--project", self.slug, "--json"], ctx=self.ctx)
        sync_payload = json.loads(self.ctx.out.stdout)
        self.assertEqual(sync_payload["parsed_tasks"], 1)
        self.ctx.out.clear()

        # 2. flywheel stats --json
        cli.main(["flywheel", "stats", "--project", self.slug, "--range", "30d", "--json"], ctx=self.ctx)
        stats_payload = json.loads(self.ctx.out.stdout)
        self.assertEqual(stats_payload["summary"]["tasks"], 1)
        self.assertAlmostEqual(stats_payload["summary"]["worker_usd"], 1.25, places=4)
        self.assertAlmostEqual(stats_payload["summary"]["reviewer_usd"], 0.75, places=4)
        self.assertEqual(stats_payload["summary"]["fp_overruled"], 1)
        self.assertEqual(len(stats_payload["reviewer_models"]), 1)
        self.ctx.out.clear()

        # 3. flywheel findings --json
        cli.main(["flywheel", "findings", "--project", self.slug, "--range", "30d", "--json"], ctx=self.ctx)
        find_payload = json.loads(self.ctx.out.stdout)
        self.assertEqual(find_payload["count"], 1)
        self.assertEqual(find_payload["findings"][0]["outcome"], "fp_overruled")
        self.ctx.out.clear()

        # 4. Human-readable stats output
        cli.main(["flywheel", "stats", "--project", self.slug, "--range", "30d"], ctx=self.ctx)
        human_out = self.ctx.out.stdout
        self.assertIn("Module Profile ROI:", human_out)
        self.assertIn("Review Gate", human_out)
        self.assertIn("Reviewer Models:", human_out)
        self.assertIn("PM Relay 4-Hop SLA", human_out)


if __name__ == "__main__":
    unittest.main()
