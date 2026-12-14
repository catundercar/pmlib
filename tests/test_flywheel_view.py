"""Tests for the pre-sliced flywheel read model (`pm.py flywheel view`) and its analytics cache.

Covers:
1. Several projects plus the `__all__` bucket across `7d / 30d / all`: archived projects are skipped,
   `__all__` percentiles come from merged raw rows (not averaged), equal task ids in two projects stay apart,
   and only `pending` proposals are listed, each tagged with its `slug`.
2. `<PM_HOME>/cache/flywheel-analytics.json` is replaced atomically on a full view (not with `--project`), and
   `flywheel apply|dismiss --json` return `{ok, action, proposal_id, slug, pending_proposals_count}` and rewrite
   the cached pending proposals; an unreadable cache is invalidated instead.
3. Every payload and receipt validates against `pmlib/contracts/flywheel.schema.json`.
4. Local-only gate: unless `flywheel.enabled` is literally `true` no ledger is created and no cache is written;
   the cache file is mode 0600; pending proposals are re-read under the cache lock; a failing project is left
   out of every `__all__` window, never only some.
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
import stat
import time
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent / "src"
for _p in (SCRIPTS, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from fakes import BufferOutput, FakeClock, FakeHc, FakeTui, make_ctx  # noqa: E402
from pmlib import cli  # noqa: E402
from pmlib.commands import flywheel as flywheel_cmd  # noqa: E402
from pmlib.commands.flywheel import ALL_PROJECTS_KEY, flywheel_view  # noqa: E402
from pmlib.contracts import load_schema, validate_contract, validate_schema, CONTRACTS_DIR  # noqa: E402
from pmlib.gitrepo import GitRepo  # noqa: E402
from pmlib.project.flywheel import FlywheelStore, _percentile  # noqa: E402

NOW = datetime.datetime(2026, 12, 8, 12, 0, 0)
GIT_ENV = {
    "GIT_AUTHOR_NAME": "Test User",
    "GIT_AUTHOR_EMAIL": "test@example.invalid",
    "GIT_COMMITTER_NAME": "Test User",
    "GIT_COMMITTER_EMAIL": "test@example.invalid",
}


def _git(repo: Path, *args: str) -> None:
    env = {**os.environ, **GIT_ENV}
    for k in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_OBJECT_DIRECTORY", "GIT_COMMON_DIR"):
        env.pop(k, None)
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True, env=env)


def _init_repo(repo: Path) -> None:
    (repo / "src" / "events").mkdir(parents=True, exist_ok=True)
    (repo / "src" / "events" / "deliverer.py").write_text("def deliver():\n    return 1\n", encoding="utf-8")
    _git(repo, "init", "-b", "main")
    _git(repo, "add", "src")
    _git(repo, "commit", "-m", "initial")


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _days_ago(days: float) -> str:
    return (NOW - datetime.timedelta(days=days)).strftime("%Y-%m-%d %H:%M")


def _ms_days_ago(days: float) -> int:
    return int(time.mktime((NOW - datetime.timedelta(days=days)).timetuple()) * 1000)


def _seed_task(con: sqlite3.Connection, task_id: str, *, days: float, verify_fail: int = 0,
               modules: tuple[str, ...] = ("src/events",), usd: float = 0.5) -> None:
    con.execute(
        "INSERT OR REPLACE INTO task_outcomes(task_id, number, repo, created_at, closed_at, final_status, "
        "initial_profile, final_profile, worker_kind, worker_model, had_review_step, no_review, auto_triaged, "
        "small_diff, source_lines, total_lines, top_modules_json, touched_paths_json, review_rounds, "
        "land_verify_fails, worker_tokens, reviewer_tokens, worker_usd, reviewer_usd, is_code_task, pm_caught) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (task_id, 1, "", _days_ago(days + 0.1), _days_ago(days), "merged", "standard", "standard",
         "codex", "model-mid", 1, 0, 0, 1, 20, 30, json.dumps(list(modules)), "[]", 1,
         verify_fail, 1000, 500, usd, usd / 2, 1, 0),
    )
    con.execute(
        "INSERT OR REPLACE INTO review_rounds(review_id, round_no, task_id, worker_profile, reviewer_kind, "
        "reviewer_model, verdict, test_fix_commits, pm_action, reviewer_usd, reported_at) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        (f"r-{task_id}", 1, task_id, "standard", "claude", "model-review", "blockers", 0,
         "accepted_kickback", usd / 2, _days_ago(days)),
    )
    con.execute(
        "INSERT INTO review_findings(task_id, round_no, finding_idx, category, file_path, module_prefix, "
        "summary, outcome) VALUES (?,?,?,?,?,?,?,?)",
        (task_id, 1, 1, "correctness", "src/events/deliverer.py", modules[0], "off by one", "tp_fixed"),
    )


def _seed_turn(con: sqlite3.Connection, turn_id: str, *, days: float, hop1: int, steps: int = 1,
               is_async: int = 0, busy: int = 0, relay: str = "dispatch") -> None:
    con.execute(
        "INSERT OR REPLACE INTO pm_relay_turns(turn_id, turn_seq, at_ms, cause, pm_engine, pm_model, pre_busy, "
        "hop1_queue_ms, hop2_to_relay_ms, hop3_tool_exec_ms, hop4_reply_tail_ms, steps_before_relay, "
        "relay_cmd, is_async) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (turn_id, 1, _ms_days_ago(days), "user", "claude", "model-pm", busy, hop1, 200, 300, 400,
         steps, relay, is_async),
    )


def _proposal(pid: str, status: str, *, module: str = "src/events") -> dict:
    return {
        "id": pid,
        "kind": "path_hint",
        "fingerprint": f"fp-{pid}",
        "status": status,
        "created_at": "2026-12-07 09:00:00",
        "updated_at": "2026-12-07 09:00:00",
        "module": module,
        "title": f"Add check hint for {module}",
        "rationale": "2 confirmed review findings",
        "evidence": [{"task_id": "shared-1", "finding_id": 1, "source": "tp_fixed"}],
        "payload": {"hint_id": f"hint-{pid}", "globs": [f"{module}/*.py"], "kind": "check",
                    "category": "correctness", "roles": ["worker", "reviewer"], "text": "Check bounds"},
    }


class FlywheelViewBase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.ctx = make_ctx(self.root / "pm-home", clock=FakeClock(NOW),
                            git=GitRepo(worktree_base=self.root / "worktrees"), hc=FakeHc(), tui=FakeTui())
        self.set_enabled(True)

    def set_enabled(self, value) -> None:
        _write_json(self.ctx.config.path(), {"flywheel": {"enabled": value}})

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def register(self, slug: str, *, archived: bool = False, git: bool = False) -> Path:
        repo = self.root / "repos" / slug
        repo.mkdir(parents=True, exist_ok=True)
        if git:
            _init_repo(repo)
        rec = {"slug": slug, "repo": str(repo), "project": slug.title(), "name": f"pm-{slug}"}
        if archived:
            rec["archived"] = True
        _write_json(self.ctx.home.registration(slug), rec)
        return repo

    def seed(self, slug: str, repo: Path, fn) -> None:
        con = FlywheelStore(self.ctx, slug=slug, repo=str(repo))._connect()
        try:
            fn(con)
            con.commit()
        finally:
            con.close()

    def write_proposals(self, slug: str, proposals: list[dict]) -> None:
        _write_json(self.ctx.home.project(slug).flywheel_proposals,
                    {"version": 1, "updated_at": "", "proposals": proposals, "blacklist": {}})

    def run_cli(self, *argv: str) -> dict:
        self.ctx.out = BufferOutput()
        cli.main(list(argv), ctx=self.ctx)
        return json.loads(self.ctx.out.stdout)


def seed_two_projects(t: FlywheelViewBase) -> None:
    """alpha: 3 tasks (2d / 10d / 60d) and 4 turns; beta: the same task id `shared-1` (2d) and 2 turns;
    gamma is archived and must not appear."""
    alpha = t.register("alpha")
    beta = t.register("beta")
    gamma = t.register("gamma", archived=True)

    def _alpha(con):
        _seed_task(con, "shared-1", days=2, usd=1.0)
        _seed_task(con, "alpha-2", days=10, verify_fail=1, modules=("src/ui",))
        _seed_task(con, "alpha-3", days=60)
        _seed_turn(con, "a-t1", days=1, hop1=100)
        _seed_turn(con, "a-t2", days=3, hop1=200, steps=3, busy=1)
        _seed_turn(con, "a-t3", days=20, hop1=300, is_async=1)
        _seed_turn(con, "a-t4", days=90, hop1=400)

    def _beta(con):
        _seed_task(con, "shared-1", days=2, usd=2.0, modules=("src/api",))
        _seed_turn(con, "b-t1", days=1, hop1=1000)
        _seed_turn(con, "b-t2", days=5, hop1=2000, relay="")

    def _gamma(con):
        _seed_task(con, "gamma-1", days=1)

    t.seed("alpha", alpha, _alpha)
    t.seed("beta", beta, _beta)
    t.seed("gamma", gamma, _gamma)
    t.write_proposals("alpha", [_proposal("p-a1", "pending"), _proposal("p-a2", "dismissed")])
    t.write_proposals("beta", [_proposal("p-b1", "pending", module="src/api")])
    t.write_proposals("gamma", [_proposal("p-g1", "pending")])


class FlywheelViewAggregationTests(FlywheelViewBase):
    def test_projects_and_all_bucket_across_three_windows(self) -> None:
        seed_two_projects(self)
        view = flywheel_view(self.ctx, sync=False)
        self.assertEqual(validate_contract("flywheel", view), [])
        self.assertEqual(sorted(view["projects"]), [ALL_PROJECTS_KEY, "alpha", "beta"])
        self.assertEqual(view["ranges"], ["7d", "30d", "all"])
        self.assertFalse(view["synced"])

        alpha = view["projects"]["alpha"]["ranges"]
        beta = view["projects"]["beta"]["ranges"]
        allb = view["projects"][ALL_PROJECTS_KEY]["ranges"]
        self.assertEqual([alpha[r]["summary"]["tasks"] for r in ("7d", "30d", "all")], [1, 2, 3])
        self.assertEqual([beta[r]["summary"]["tasks"] for r in ("7d", "30d", "all")], [1, 1, 1])
        # Equal task id `shared-1` in two projects is counted twice, each with its own round and finding.
        self.assertEqual([allb[r]["summary"]["tasks"] for r in ("7d", "30d", "all")], [2, 3, 4])
        self.assertEqual(allb["7d"]["summary"]["review_rounds"], 2)
        self.assertEqual(allb["7d"]["summary"]["tp_fixed"], 2)
        self.assertEqual(allb["all"]["summary"]["verify_fails"], 1)
        self.assertAlmostEqual(allb["7d"]["summary"]["worker_usd"], 3.0)

        # Relay windows: alpha 2/3/4 turns, beta 2/2/2 turns.
        self.assertEqual([alpha[r]["pm_relay"]["turns"] for r in ("7d", "30d", "all")], [2, 3, 4])
        self.assertEqual([allb[r]["pm_relay"]["turns"] for r in ("7d", "30d", "all")], [4, 5, 6])
        # `__all__` percentiles come from merged rows, not an average of project percentiles.
        merged_7d = [100, 200, 1000, 2000]
        self.assertEqual(allb["7d"]["pm_relay"]["hop1_p50_ms"], _percentile(merged_7d, 0.5))
        self.assertEqual(allb["7d"]["pm_relay"]["hop1_p90_ms"], _percentile(merged_7d, 0.9))
        self.assertNotEqual(
            allb["7d"]["pm_relay"]["hop1_p50_ms"],
            (alpha["7d"]["pm_relay"]["hop1_p50_ms"] + beta["7d"]["pm_relay"]["hop1_p50_ms"]) // 2,
        )
        # Busy, one-step and async rates over the merged window (beta's 2nd turn is not a relay).
        r30 = allb["30d"]["pm_relay"]
        self.assertEqual(r30["relay_turns"], 4)
        self.assertEqual(r30["pre_busy_rate"], round(1 / 5, 4))
        self.assertEqual(r30["one_step_relay_rate"], 0.75)
        self.assertEqual(r30["async_rate"], 0.25)
        self.assertEqual(r30["by_model"][0]["turns"], 5)

        # Module ROI and reviewer models merge across projects.
        mods_all = {row["module"] for row in allb["7d"]["module_profile_roi"]}
        self.assertEqual(mods_all, {"src/events", "src/api"})
        self.assertEqual(allb["all"]["reviewer_models"][0]["rounds"], 4)

        # Only pending proposals, tagged with their slug, merged into `__all__`.
        self.assertEqual([p["id"] for p in view["projects"]["alpha"]["proposals"]], ["p-a1"])
        self.assertEqual(view["projects"]["alpha"]["pending_proposals_count"], 1)
        all_props = view["projects"][ALL_PROJECTS_KEY]["proposals"]
        self.assertEqual([(p["slug"], p["id"]) for p in all_props], [("alpha", "p-a1"), ("beta", "p-b1")])
        self.assertEqual(view["projects"][ALL_PROJECTS_KEY]["pending_proposals_count"], 2)

    def test_single_project_view_does_not_write_cache(self) -> None:
        seed_two_projects(self)
        view = flywheel_view(self.ctx, project="beta", sync=False)
        self.assertEqual(validate_contract("flywheel", view), [])
        self.assertEqual(view["scope"], "beta")
        self.assertEqual(sorted(view["projects"]), [ALL_PROJECTS_KEY, "beta"])
        self.assertEqual(view["projects"][ALL_PROJECTS_KEY]["ranges"], view["projects"]["beta"]["ranges"])
        self.assertFalse(self.ctx.home.flywheel_analytics_cache.exists())

    def test_sync_path_runs_and_stats_compat_unchanged(self) -> None:
        seed_two_projects(self)
        out = self.run_cli("flywheel", "view", "--no-costs", "--json")
        self.assertTrue(out["synced"])
        self.assertEqual(validate_contract("flywheel", out), [])
        # `flywheel stats --json` keeps its shape (slug/range/db_path + the five sections).
        stats = self.run_cli("flywheel", "stats", "--project", "alpha", "--range", "7d", "--no-sync", "--json")
        self.assertEqual(
            sorted(stats),
            ["db_path", "module_profile_roi", "pm_relay", "range", "review_gate", "reviewer_models", "slug", "summary"],
        )
        self.assertEqual(stats["summary"], out["projects"]["alpha"]["ranges"]["7d"]["summary"])


class FlywheelViewCacheTests(FlywheelViewBase):
    def _cache(self) -> dict:
        return json.loads(self.ctx.home.flywheel_analytics_cache.read_text(encoding="utf-8"))

    def test_full_view_writes_cache_atomically(self) -> None:
        seed_two_projects(self)
        view = self.run_cli("flywheel", "view", "--no-sync", "--json")
        self.assertEqual(self._cache(), view)
        leftovers = [p.name for p in self.ctx.home.flywheel_analytics_cache.parent.iterdir()
                     if p.name.startswith(".flywheel-analytics")]
        self.assertEqual(leftovers, [])

    def test_dismiss_json_receipt_refreshes_cache(self) -> None:
        seed_two_projects(self)
        self.run_cli("flywheel", "view", "--no-sync", "--json")
        receipt = self.run_cli("flywheel", "dismiss", "p-a1", "--project", "alpha", "--json")
        receipt_schema = load_schema("flywheel")["$defs"]["receipt"]
        self.assertEqual(validate_schema(receipt, receipt_schema, root_schema=load_schema("flywheel"),
                                         base_dir=CONTRACTS_DIR), [])
        self.assertEqual(
            {k: receipt[k] for k in ("ok", "action", "proposal_id", "slug", "pending_proposals_count", "cache")},
            {"ok": True, "action": "dismiss", "proposal_id": "p-a1", "slug": "alpha",
             "pending_proposals_count": 0, "cache": "refreshed"},
        )
        self.assertEqual(receipt["status"], "dismissed")  # legacy keys kept
        cache = self._cache()
        self.assertEqual(validate_contract("flywheel", cache), [])
        self.assertEqual(cache["projects"]["alpha"]["proposals"], [])
        self.assertEqual(cache["projects"]["alpha"]["pending_proposals_count"], 0)
        self.assertEqual([p["id"] for p in cache["projects"][ALL_PROJECTS_KEY]["proposals"]], ["p-b1"])
        self.assertEqual(cache["projects"][ALL_PROJECTS_KEY]["pending_proposals_count"], 1)

    def test_corrupt_cache_is_invalidated_and_missing_proposal_fails_as_json(self) -> None:
        seed_two_projects(self)
        cache_path = self.ctx.home.flywheel_analytics_cache
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text("{not json", encoding="utf-8")
        receipt = self.run_cli("flywheel", "dismiss", "p-b1", "--project", "beta", "--json")
        self.assertEqual(receipt["cache"], "invalidated")
        self.assertFalse(cache_path.exists())

        self.ctx.out = BufferOutput()
        with self.assertRaises(SystemExit) as cm:
            cli.main(["flywheel", "dismiss", "p-missing", "--project", "beta", "--json"], ctx=self.ctx)
        self.assertNotEqual(cm.exception.code, 0)
        fail = json.loads(self.ctx.out.stdout)
        self.assertEqual((fail["ok"], fail["action"], fail["proposal_id"], fail["slug"]),
                         (False, "dismiss", "p-missing", "beta"))

    def test_apply_json_receipt_refreshes_cache(self) -> None:
        repo = self.register("demo", git=True)

        def _rows(con):
            for i in range(1, 8):
                _seed_task(con, f"roi-{i}", days=i, verify_fail=1 if i <= 2 else 0)
                con.execute("UPDATE task_outcomes SET escalations_count=?, final_profile=?, no_review=?, "
                            "had_review_step=?, repo=?, touched_paths_json=? WHERE task_id=?",
                            (1 if i <= 4 else 0, "hard" if i <= 4 else "standard", 1 if i <= 2 else 0,
                             0 if i <= 2 else 1, str(repo), json.dumps(["src/events/deliverer.py"]), f"roi-{i}"))

        self.seed("demo", repo, _rows)
        self.run_cli("flywheel", "run", "--project", "demo", "--no-costs", "--json")
        view = self.run_cli("flywheel", "view", "--no-sync", "--json")
        pending = view["projects"]["demo"]["proposals"]
        self.assertGreaterEqual(len(pending), 1)
        prof = next(p for p in pending if p["kind"] == "profile_recommend")

        dry = self.run_cli("flywheel", "apply", prof["id"], "--project", "demo", "--dry-run", "--json")
        self.assertEqual((dry["ok"], dry["cache"], dry["pending_proposals_count"]), (True, "skipped", len(pending)))

        receipt = self.run_cli("flywheel", "apply", prof["id"], "--project", "demo", "--json")
        self.assertEqual((receipt["ok"], receipt["action"], receipt["proposal_id"], receipt["slug"]),
                         (True, "apply", prof["id"], "demo"))
        self.assertTrue(receipt["applied"])
        self.assertEqual(receipt["pending_proposals_count"], len(pending) - 1)
        self.assertEqual(receipt["cache"], "refreshed")
        cache = self._cache()
        self.assertNotIn(prof["id"], [p["id"] for p in cache["projects"]["demo"]["proposals"]])
        self.assertEqual(cache["projects"][ALL_PROJECTS_KEY]["pending_proposals_count"], len(pending) - 1)
        self.assertEqual(validate_contract("flywheel", cache), [])


class FlywheelViewGateAndRaceTests(FlywheelViewBase):
    def test_disabled_by_default_creates_nothing(self) -> None:
        seed_two_projects(self)
        self.run_cli("flywheel", "view", "--no-sync", "--json")  # enabled: writes a cache
        cache_path = self.ctx.home.flywheel_analytics_cache
        before = cache_path.read_bytes()
        for value in (None, "true", 1, False):
            with self.subTest(enabled=value):
                if value is None:
                    _write_json(self.ctx.config.path(), {})
                else:
                    self.set_enabled(value)
                self.register("delta")
                out = self.run_cli("flywheel", "view", "--json")
                self.assertEqual(validate_contract("flywheel", out), [])
                self.assertEqual(set(out), {"contract_version", "version", "enabled", "generated_at", "scope"})
                self.assertFalse(out["enabled"])
                self.assertFalse(self.ctx.home.project("delta").flywheel_db.exists())
                self.assertEqual(cache_path.read_bytes(), before)
                receipt = self.run_cli("flywheel", "dismiss", "p-a1", "--project", "alpha", "--json")
                self.assertEqual((receipt["ok"], receipt["cache"]), (True, "disabled"))
                self.assertEqual(cache_path.read_bytes(), before)
                self.ctx.out = BufferOutput()
                cli.main(["flywheel", "view"], ctx=self.ctx)
                self.assertIn("flywheel.enabled", self.ctx.out.stdout)

    @unittest.skipIf(os.name == "nt", "POSIX permissions")
    def test_cache_is_owner_only(self) -> None:
        seed_two_projects(self)
        cache_path = self.ctx.home.flywheel_analytics_cache
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text("{}", encoding="utf-8")
        os.chmod(cache_path, 0o644)
        self.run_cli("flywheel", "view", "--no-sync", "--json")
        self.assertEqual(stat.S_IMODE(cache_path.stat().st_mode), 0o600)
        self.run_cli("flywheel", "dismiss", "p-b1", "--project", "beta", "--json")
        self.assertEqual(stat.S_IMODE(cache_path.stat().st_mode), 0o600)

    def test_pending_reread_under_lock_drops_proposal_dismissed_meanwhile(self) -> None:
        seed_two_projects(self)
        real_lock = flywheel_cmd.file_lock
        fired = []

        def racing_lock(path, *args, **kwargs):
            if not fired:  # a dismiss lands after the stats were computed, before the view takes the lock
                fired.append(True)
                self.run_cli("flywheel", "dismiss", "p-a1", "--project", "alpha", "--json")
            return real_lock(path, *args, **kwargs)

        with mock.patch.object(flywheel_cmd, "file_lock", racing_lock):
            view = flywheel_view(self.ctx, sync=False)
        self.assertTrue(fired)
        cache = json.loads(self.ctx.home.flywheel_analytics_cache.read_text(encoding="utf-8"))
        for doc in (view, cache):
            self.assertEqual(doc["projects"]["alpha"]["proposals"], [])
            self.assertEqual([p["id"] for p in doc["projects"][ALL_PROJECTS_KEY]["proposals"]], ["p-b1"])

    def test_failing_project_is_left_out_of_every_all_window(self) -> None:
        seed_two_projects(self)
        real_rows = FlywheelStore.stats_rows

        def flaky(store, *, range_name="30d"):
            if store.slug == "beta" and range_name == "30d":
                raise sqlite3.OperationalError("database is locked")
            return real_rows(store, range_name=range_name)

        with mock.patch.object(FlywheelStore, "stats_rows", flaky):
            view = flywheel_view(self.ctx, sync=False)
        self.assertEqual(validate_contract("flywheel", view), [])
        self.assertIn("locked", view["projects"]["beta"]["error"])
        alpha = view["projects"]["alpha"]["ranges"]
        allb = view["projects"][ALL_PROJECTS_KEY]["ranges"]
        for rn in ("7d", "30d", "all"):
            self.assertEqual(allb[rn], alpha[rn], rn)
            self.assertEqual(view["projects"]["beta"]["ranges"][rn]["summary"]["tasks"], 0)
        # Its proposals are still listed: they come from proposals.json, not the failing ledger.
        self.assertEqual(view["projects"]["beta"]["pending_proposals_count"], 1)


def build_flywheel_fixture() -> dict:
    """Deterministic, sanitized `pm.py flywheel view --json` payload for the cross-language golden fixture."""
    case = FlywheelViewBase("run")
    case.setUp()
    try:
        seed_two_projects(case)
        return flywheel_view(case.ctx, sync=False)
    finally:
        case.tearDown()


if __name__ == "__main__":
    unittest.main()
