"""Task retention, exercised against the real locked JSON store in an isolated ledger."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS / "src"))
sys.path.insert(0, str(SCRIPTS / "tests"))

from fakes import make_ctx
from pmlib.cli import main
from pmlib.contracts import validate_contract
from pmlib.errors import NotFound, Refused
from pmlib.events.deliverer import Deliverer
from pmlib.ledger.archive import configure_archive, set_archived, sweep_archive
from pmlib.ledger.ledger import Ledger
from pmlib.project.readmodel import Projects
from pmlib.views.state import dash_state


class TaskArchiveTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.ctx = make_ctx(tmp.name, config={"lang": "zh"})
        for slug in ("one", "two"):
            self.ctx.store.change_registration(slug, lambda _, s=slug: {
                "name": f"pm-{s}", "slug": s, "project": s, "folders": [], "pane": "",
            })

    def task(self, tid, status="done", updated="2026-11-15 11:59:59", project="one", **fields):
        return self.ctx.store.change_task(tid, lambda _: {
            "id": tid, "title": tid, "status": status, "project_slug": project, "project": project,
            "updated": updated, "log": [{"text": "original entry"}], **fields,
        })

    def test_manual_idempotence_lifecycle_and_history(self):
        task = self.task("old", number=4, updated="2026-11-10 11:59")
        path = self.ctx.home.task("old")
        main(["task", "archive", "one#4", "--json"], ctx=self.ctx)
        self.assertEqual(json.loads(path.read_text()), {**task, "archived_at": self.ctx.clock.now()})
        before = path.stat().st_mtime_ns
        self.ctx.clock.advance(60)
        set_archived(self.ctx, "old")
        self.assertEqual(before, path.stat().st_mtime_ns)
        main(["task", "restore", "one#4"], ctx=self.ctx)
        self.assertEqual(json.loads(path.read_text()), {**task, "updated": self.ctx.clock.now()})
        self.assertEqual(sweep_archive(self.ctx), [])
        before = path.stat().st_mtime_ns
        set_archived(self.ctx, "old", restore=True)
        self.assertEqual(before, path.stat().st_mtime_ns)

    def test_reopening_a_task_makes_it_visible_again(self):
        self.task("reopen")
        set_archived(self.ctx, "reopen")
        Ledger(self.ctx).change("reopen", lambda t, _: t.raw | {"status": "in_progress"}, board=False)
        self.assertNotIn("archived_at", self.ctx.store.task("reopen"))
        self.assertEqual(sweep_archive(self.ctx), [])

    def test_strict_boundary_status_allowlist_and_invalid_dates(self):
        for status in ("merged", "done", "abandoned", "released", "cancelled"):
            self.task(status, status=status)
        for status in ("proposed", "in_progress", "blocked", "review", "paused", "unknown"):
            self.task(status, status=status)
            with self.assertRaises(Refused):
                set_archived(self.ctx, status)
        self.task("boundary", updated="2026-11-15 12:00:00")
        self.task("newer", updated="2026-11-15 12:00:01")
        self.task("bad", updated="bad")
        self.task("no-date", updated=None)
        self.task("canonical", updated="", updated_at="2026-11-10T11:59:59Z")
        self.task("mixed", updated=self.ctx.clock.now(), updated_at="2026-11-10 11:59")
        self.assertCountEqual(sweep_archive(self.ctx), ["merged", "done", "abandoned", "released", "cancelled", "canonical"])
        self.assertEqual(sweep_archive(self.ctx), [])
        self.assertRegex(self.ctx.store.task("canonical")["archived_at"], r"T\d{2}:\d{2}:\d{2}Z$")
        self.ctx.clock.advance(1)
        self.assertEqual(sweep_archive(self.ctx), ["boundary"])

    def test_overrides_clear_zero_and_scope(self):
        self.assertEqual(configure_archive(self.ctx), {"auto_days": 7, "source": "default"})
        self.assertEqual(configure_archive(self.ctx, days=14), {"auto_days": 14, "source": "global"})
        self.assertEqual(configure_archive(self.ctx, "one", days=0), {"auto_days": 0, "source": "project"})
        for slug in ("one", "two"):
            self.task(slug, updated="2026-10-01 00:00", project=slug)
        self.assertEqual(sweep_archive(self.ctx), ["two"])
        self.assertEqual(configure_archive(self.ctx, "one", clear=True), {"auto_days": 14, "source": "global"})
        configure_archive(self.ctx, days=0)
        self.assertEqual(sweep_archive(self.ctx), [])
        configure_archive(self.ctx, "one", days=1)
        self.assertEqual(sweep_archive(self.ctx, project="two"), [])
        self.assertEqual(sweep_archive(self.ctx, project="one"), ["one"])
        self.assertEqual(configure_archive(self.ctx, clear=True), {"auto_days": 7, "source": "default"})
        with self.assertRaises(Refused):
            configure_archive(self.ctx, days=-1)
        with self.assertRaises(NotFound):
            configure_archive(self.ctx, "missing", days=3)
        self.assertEqual(self.ctx.config.read(), {"lang": "zh"})

    def test_rechecks_eligibility_after_acquiring_task_lock(self):
        self.task("reopened")
        self.task("recent")
        store = self.ctx.store
        change_task = store.change_task

        def concurrent_update(tid, mark):
            changes = {"status": "in_progress"} if tid == "reopened" else {"updated": self.ctx.clock.now()}
            change_task(tid, lambda t: t | changes)
            return change_task(tid, mark)

        with patch.object(store, "change_task", side_effect=concurrent_update):
            self.assertEqual(sweep_archive(self.ctx), [])
        self.assertFalse(any(t.get("archived_at") for t in store.tasks()))

    def test_state_and_finished_pagination(self):
        self.task("retired", retired=True)
        self.task("visible", updated=self.ctx.clock.now())
        self.task("ordinary")
        set_archived(self.ctx, "retired")
        set_archived(self.ctx, "visible")
        configure_archive(self.ctx, days=10)
        configure_archive(self.ctx, "one", days=0)
        state = dash_state(self.ctx)
        self.assertEqual(validate_contract("state", state), [])
        self.assertEqual(state["task_archive"], {"auto_days": 10, "source": "global"})
        pm = next(p for p in state["pms"] if p["slug"] == "one")
        self.assertEqual(pm["task_archive"], {"auto_days": 0, "source": "project"})
        self.assertCountEqual([t["id"] for t in pm["archived_tasks"]], ["retired", "visible"])
        self.assertEqual(next(t for t in state["tasks"] if t["id"] == "visible")["archived_at"], self.ctx.clock.now())
        page = Projects(self.ctx.store).tasks("one", status="finished")
        self.assertEqual((page["total"], page["tasks"][0]["id"]), (1, "ordinary"))

    def test_archive_preview_keeps_the_latest_50_and_counts_all_per_project(self):
        for i in range(55):
            self.task(f"old-{i:02}", archived_at=f"2026-11-01T01:{i:02}:00Z")
        # This sorts before the others by UTC time despite its later local clock.
        self.task("earliest", archived_at="2026-11-01T10:00:00+10:00")
        self.task("unarchived")
        projects = {p["slug"]: p for p in dash_state(self.ctx)["pms"]}
        self.assertEqual(projects["one"]["archived_count"], 56)
        self.assertEqual([t["id"] for t in projects["one"]["archived_tasks"]],
                         [f"old-{i:02}" for i in range(54, 4, -1)])
        self.assertEqual(projects["two"]["archived_count"], 0)

    def test_deliverer_sweeps_only_its_project_and_throttles(self):
        self.task("first")
        self.task("other", project="two")
        d = Deliverer(self.ctx, slug="one")
        class Changes:
            terminals = set()

        with patch.object(d._projects, "app_pm", return_value={"terminal": "offline"}):
            d.look(Changes(), {})
            self.assertTrue(self.ctx.store.task("first").get("archived_at"))
            self.task("second")
            d.look(Changes(), {})
            self.assertNotIn("archived_at", self.ctx.store.task("second"))
            self.ctx.clock.advance(3600)
            d.look(Changes(), {})
        self.assertTrue(self.ctx.store.task("second").get("archived_at"))
        self.assertNotIn("archived_at", self.ctx.store.task("other"))
