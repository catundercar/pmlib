"""Regression tests for PM deliverer & pmlib RPC CPU/IO hot-path optimizations.

Covers incremental stat-keyed Store caches and strict invalidation, OwnerIndex equivalence,
tail-reading TurnTracker journals, cached CLI parser, single-ps process probing, adaptive
agy idle polling, throttled heartbeat touches, lock-free idle advance_delivered, and
zero-git legacy_seat_files fast path.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

SCRIPTS = Path(__file__).resolve().parent.parent / "src"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from pmlib import cli as cli_mod  # noqa: E402
from pmlib import procs as procs_mod  # noqa: E402
from pmlib import store as store_mod  # noqa: E402
from pmlib.events.agy_watch import (  # noqa: E402
    AGY_IDLE_POLL_SECONDS,
    AGY_POLL_SECONDS,
    AgyTranscriptWatcher,
)
from pmlib.events.deliver import Delivery  # noqa: E402
from pmlib.events.supervisor import touch_heartbeat  # noqa: E402
from pmlib.home import project_slug  # noqa: E402
from pmlib.manager.seat import seat_running  # noqa: E402
from pmlib.project.operations import legacy_seat_files, seat_snapshot  # noqa: E402
from pmlib.project.readmodel import OwnerIndex, Projects, compute_counts, owner_of, project_lost  # noqa: E402
from pmlib.project.turn_state import EndpointTurnStore, TurnTracker  # noqa: E402
from tests.fakes import FakeClock, FakeHc, StubGit, make_ctx  # noqa: E402


class TestStoreIncrementalCaches(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        store_mod.clear_read_caches()
        self.ctx = make_ctx(self.tmp.name)
        self.repo = Path(self.tmp.name) / "demo-repo"
        self.repo.mkdir()

    def _write_task(self, tid: str, *, status: str = "in_progress", updated: str = "2026-01-01 10:00", title: str = "t") -> Path:
        p = self.ctx.home.task(tid)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "id": tid,
            "title": title,
            "project": "demo-repo",
            "project_slug": "demo-repo",
            "repo": str(self.repo),
            "status": status,
            "updated": updated,
            "log": [{"at": updated, "by": "worker", "text": "step"}],
        }
        store_mod.write_atomic(p, (json.dumps(payload) + "\n").encode("utf-8"))
        return p

    def test_tasks_cache_avoids_reparsing_and_invalidates_strictly(self):
        for i in range(15):
            self._write_task(f"demo-task-{i:02d}", updated=f"2026-01-01 10:{i:02d}")

        real_read = store_mod._read_json_dict
        with mock.patch.object(store_mod, "_read_json_dict", wraps=real_read) as spy:
            first = self.ctx.store.tasks()
            self.assertEqual(len(first), 15)
            self.assertEqual(spy.call_count, 15)

            # Warm read: zero file opens / JSON parses.
            spy.reset_mock()
            second = self.ctx.store.tasks()
            self.assertEqual(len(second), 15)
            self.assertEqual(spy.call_count, 0)

            # Caller mutation of returned dicts must not poison the cache.
            second[0]["title"] = "mutated-by-caller"
            second[0]["log"].append({"text": "poison"})
            third = self.ctx.store.tasks()
            self.assertEqual(third[0]["title"], "t")
            self.assertEqual(len(third[0]["log"]), 1)

            # Updating one task reparses ONLY that 1 file.
            spy.reset_mock()
            self._write_task("demo-task-03", status="review", updated="2026-01-01 12:00", title="updated")
            fourth = self.ctx.store.tasks()
            self.assertEqual(spy.call_count, 1)
            self.assertEqual(fourth[0]["id"], "demo-task-03")
            self.assertEqual(fourth[0]["status"], "review")
            self.assertEqual(fourth[0]["title"], "updated")

            # Deleting one task drops it immediately with 0 file parses.
            spy.reset_mock()
            self.ctx.home.task("demo-task-00").unlink()
            fifth = self.ctx.store.tasks()
            self.assertEqual(len(fifth), 14)
            self.assertEqual(spy.call_count, 0)

            # Direct in-place write (non-atomic) is detected by mtime/size/ctime change.
            spy.reset_mock()
            p05 = self.ctx.home.task("demo-task-05")
            raw = json.loads(p05.read_text(encoding="utf-8"))
            raw["title"] = "inplace-edit"
            p05.write_text(json.dumps(raw) + "\n", encoding="utf-8")
            st = p05.stat()
            os.utime(p05, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000))
            sixth = self.ctx.store.tasks()
            self.assertEqual(spy.call_count, 1)
            hit = next(t for t in sixth if t["id"] == "demo-task-05")
            self.assertEqual(hit["title"], "inplace-edit")

    def test_all_events_incremental_append_and_truncate(self):
        slug = "demo-repo"
        log = self.ctx.home.project(slug).conversation
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(
            json.dumps({"type": "user", "text": "one"}) + "\n"
            + json.dumps({"type": "pm", "text": "two"}) + "\n",
            encoding="utf-8",
        )
        ev1 = self.ctx.store.all_events(slug)
        self.assertEqual([e["text"] for e in ev1], ["one", "two"])

        # Append a new line (plus a trailing line without newline).
        with open(log, "a", encoding="utf-8") as f:
            f.write(json.dumps({"type": "user", "text": "three"}) + "\n")
            f.write(json.dumps({"type": "pm", "text": "four-no-nl"}))
        ev2 = self.ctx.store.all_events(slug)
        self.assertEqual([e["text"] for e in ev2], ["one", "two", "three", "four-no-nl"])

        # Finish the trailing line and add a fifth line.
        with open(log, "a", encoding="utf-8") as f:
            f.write("\n" + json.dumps({"type": "user", "text": "five"}) + "\n")
        ev3 = self.ctx.store.all_events(slug)
        self.assertEqual([e["text"] for e in ev3], ["one", "two", "three", "four-no-nl", "five"])

        # Replace/truncate the log cleanly resets the cache.
        store_mod.write_atomic(log, (json.dumps({"type": "user", "text": "fresh"}) + "\n").encode("utf-8"))
        ev4 = self.ctx.store.all_events(slug)
        self.assertEqual([e["text"] for e in ev4], ["fresh"])

    def test_all_events_sees_external_in_place_rewrite(self):
        for slug, extra in (("same-size", b""), ("regrown", b'{"text":"extra"}\n')):
            with self.subTest(slug=slug):
                log = self.ctx.home.project(slug).conversation
                log.parent.mkdir(parents=True)
                log.write_bytes(b'{"text":"old"}\n')
                old_ns = log.stat().st_mtime_ns - 5_000_000_000
                os.utime(log, ns=(old_ns, old_ns))
                self.assertEqual(self.ctx.store.all_events(slug), [{"text": "old"}])
                log.write_bytes(b'{"text":"new"}\n' + extra)
                expected = [json.loads(line) for line in log.read_bytes().splitlines()]
                self.assertEqual(self.ctx.store.all_events(slug), expected)

        # Also test a >4 KiB log rewritten in place (both equal-size and regrown).
        big_slug = "big-rewrite"
        big_log = self.ctx.home.project(big_slug).conversation
        big_log.parent.mkdir(parents=True)
        old_big = b"".join(f'{{"seq":{i},"text":"old-{i:04d}","pad":"{"a"*60}"}}\n'.encode("utf-8") for i in range(80))
        new_big = b"".join(f'{{"seq":{i},"text":"new-{i:04d}","pad":"{"b"*60}"}}\n'.encode("utf-8") for i in range(80))
        self.assertGreater(len(old_big), 4096)
        self.assertEqual(len(old_big), len(new_big))
        big_log.write_bytes(old_big)
        ino = big_log.stat().st_ino
        old_ns = big_log.stat().st_mtime_ns - 5_000_000_000
        os.utime(big_log, ns=(old_ns, old_ns))
        self.assertEqual(self.ctx.store.all_events(big_slug)[0]["text"], "old-0000")
        with open(big_log, "wb") as f:
            f.write(new_big)
        self.assertEqual(big_log.stat().st_ino, ino)
        self.assertEqual(self.ctx.store.all_events(big_slug)[0]["text"], "new-0000")
        rewritten = new_big.replace(b'"new-0040"', b'"fix-0040"')
        with open(big_log, "wb") as f:
            f.write(rewritten + b'{"seq":80,"text":"regrown-80"}\n')
        self.assertEqual(big_log.stat().st_ino, ino)
        ev_regrown = self.ctx.store.all_events(big_slug)
        self.assertEqual(len(ev_regrown), 81)
        self.assertEqual(ev_regrown[0]["text"], "new-0000")
        self.assertEqual(ev_regrown[-1]["text"], "regrown-80")
        self.assertEqual(ev_regrown[40]["text"], "fix-0040")

    def test_all_events_coarse_4ms_mtime_racy_git_window(self):
        """Simulate a 4ms coarse-mtime filesystem: racy entries must re-read even after 30ms
        and promote to zero-open clean cache hits only after a read strictly past the 50ms window."""
        base_tick_ns = 1_700_000_000_004_000_000  # aligned to 4ms (non-whole-second tick)
        now_ns = [base_tick_ns + 1_000_000]  # t = +1ms inside the same 4ms tick

        real_stat = os.stat
        real_fstat = os.fstat

        class _CoarseStat:
            def __init__(self, st: os.stat_result, tick_ns: int) -> None:
                self.st_ino = st.st_ino
                self.st_size = st.st_size
                self.st_mtime_ns = tick_ns
                self.st_ctime_ns = tick_ns

        # (1) 37-byte file: write old @0ms, read @1ms (racy), equal-length overwrite new @2ms
        #     (same 4ms tick), then read @32ms (+30ms later) -> must see "new"; read @60ms
        #     promotes to clean cache; subsequent read @65ms hits cache with 0 opens.
        slug_small = "coarse-37b"
        log_small = self.ctx.home.project(slug_small).conversation
        log_small.parent.mkdir(parents=True)
        old_37 = b'{"type":"user","text":"old-value-1"}\n'
        new_37 = b'{"type":"user","text":"new-value-2"}\n'
        self.assertEqual(len(old_37), 37)
        self.assertEqual(len(new_37), 37)
        log_small.write_bytes(old_37)
        ino_small = log_small.stat().st_ino

        def _fake_stat(p, *a, **kw):
            st = real_stat(p, *a, **kw)
            if str(p) in (str(log_small), str(log_big)):
                return _CoarseStat(st, base_tick_ns)
            return st

        def _fake_fstat(fd):
            st = real_fstat(fd)
            if st.st_ino in (ino_small, ino_big):
                return _CoarseStat(st, base_tick_ns)
            return st

        # (2) >10KB file: write @0ms, read @1ms (racy), middle-record equal-length overwrite
        #     @2ms (same 4ms tick), immediate read @2ms -> must see updated middle record.
        slug_big = "coarse-10kb"
        log_big = self.ctx.home.project(slug_big).conversation
        log_big.parent.mkdir(parents=True)
        old_10k = b"".join(f'{{"seq":{i},"text":"old-{i:04d}","pad":"{"x"*52}"}}\n'.encode("utf-8") for i in range(150))
        new_10k = old_10k.replace(b'"old-0075"', b'"new-0075"')
        self.assertGreater(len(old_10k), 10_240)
        self.assertEqual(len(old_10k), len(new_10k))
        log_big.write_bytes(old_10k)
        ino_big = log_big.stat().st_ino

        with (
            mock.patch.object(store_mod.os, "stat", side_effect=_fake_stat),
            mock.patch.object(store_mod.os, "fstat", side_effect=_fake_fstat),
            mock.patch.object(store_mod.time, "time_ns", side_effect=lambda: now_ns[0]),
        ):
            # 37B case
            self.assertEqual(self.ctx.store.all_events(slug_small)[0]["text"], "old-value-1")
            now_ns[0] = base_tick_ns + 2_000_000  # +2ms (same 4ms tick)
            with open(log_small, "wb") as f:
                f.write(new_37)
            self.assertEqual(real_stat(log_small).st_ino, ino_small)
            now_ns[0] = base_tick_ns + 32_000_000  # +30ms after overwrite
            self.assertEqual(self.ctx.store.all_events(slug_small)[0]["text"], "new-value-2")

            # Read past 50ms window promotes to clean; subsequent read avoids opening the file.
            now_ns[0] = base_tick_ns + 60_000_000
            self.assertEqual(self.ctx.store.all_events(slug_small)[0]["text"], "new-value-2")
            now_ns[0] = base_tick_ns + 65_000_000
            with mock.patch("builtins.open", side_effect=AssertionError("clean cache hit must not open file")):
                self.assertEqual(self.ctx.store.all_events(slug_small)[0]["text"], "new-value-2")

            # 10KB middle-edit case (same 4ms tick, immediate read)
            now_ns[0] = base_tick_ns + 1_000_000
            self.assertEqual(self.ctx.store.all_events(slug_big)[75]["text"], "old-0075")
            now_ns[0] = base_tick_ns + 2_000_000
            with open(log_big, "wb") as f:
                f.write(new_10k)
            self.assertEqual(real_stat(log_big).st_ino, ino_big)
            ev_big = self.ctx.store.all_events(slug_big)
            self.assertEqual(len(ev_big), 150)
            self.assertEqual(ev_big[75]["text"], "new-0075")

    def test_all_events_whole_second_mtime_racy_git_window(self):
        """Simulate whole-second timestamps (e.g. HFS+): reads at +109ms inside the same second
        must remain racy; same-second equal-length overwrites must be visible at +1.05s for both
        direct `all_events` reads (37B log) and `Projects.tasks`."""
        base_sec_ns = 1_700_000_000_000_000_000  # whole-second precision (% 1_000_000_000 == 0)
        now_ns = [base_sec_ns + 109_000_000]  # t = +109ms inside the same second

        real_stat = os.stat
        real_fstat = os.fstat

        class _SecStat:
            def __init__(self, st: os.stat_result, sec_ns: int) -> None:
                self.st_ino = st.st_ino
                self.st_size = st.st_size
                self.st_mtime_ns = sec_ns
                self.st_ctime_ns = sec_ns

        # (1) 37-byte conversation log: first read at +109ms, same-second equal-length overwrite,
        #     first read after +1.05s must return new value and promote to 0-open clean cache.
        slug_small = "sec-37b"
        log_small = self.ctx.home.project(slug_small).conversation
        log_small.parent.mkdir(parents=True)
        old_37 = b'{"type":"user","text":"old-value-1"}\n'
        new_37 = b'{"type":"user","text":"new-value-2"}\n'
        self.assertEqual(len(old_37), 37)
        self.assertEqual(len(new_37), 37)
        log_small.write_bytes(old_37)
        ino_small = log_small.stat().st_ino

        # (2) Projects.tasks end-to-end: finished task hidden by question-only blocked thread event
        #     at +109ms, same-second equal-length overwrite clears question-only status, +1.05s read
        #     of `Projects.tasks` must reflect the updated log and return the task.
        slug_proj = "demo-repo"
        self._write_task("demo-q1", status="done", updated="2026-01-01 12:00", title="finished-task")
        log_proj = self.ctx.home.project(slug_proj).conversation
        log_proj.parent.mkdir(parents=True, exist_ok=True)
        old_thread = b'{"type":"thread","task":"demo-q1","status":"blocked"}\n'
        new_thread = b'{"type":"thread","task":"demo-q1","status":"working"}\n'
        self.assertEqual(len(old_thread), len(new_thread))
        log_proj.write_bytes(old_thread)
        ino_proj = log_proj.stat().st_ino

        def _fake_stat(p, *a, **kw):
            st = real_stat(p, *a, **kw)
            if str(p) in (str(log_small), str(log_proj)):
                return _SecStat(st, base_sec_ns)
            return st

        def _fake_fstat(fd):
            st = real_fstat(fd)
            if st.st_ino in (ino_small, ino_proj):
                return _SecStat(st, base_sec_ns)
            return st

        projects = Projects(self.ctx.store)
        with (
            mock.patch.object(store_mod.os, "stat", side_effect=_fake_stat),
            mock.patch.object(store_mod.os, "fstat", side_effect=_fake_fstat),
            mock.patch.object(store_mod.time, "time_ns", side_effect=lambda: now_ns[0]),
        ):
            # 37B log: +109ms read must NOT mark clean under whole-second precision.
            self.assertEqual(self.ctx.store.all_events(slug_small)[0]["text"], "old-value-1")
            now_ns[0] = base_sec_ns + 200_000_000  # same second (+200ms)
            with open(log_small, "wb") as f:
                f.write(new_37)
            self.assertEqual(real_stat(log_small).st_ino, ino_small)

            # Still inside the 1.05s window (+500ms) -> re-reads and sees new value.
            now_ns[0] = base_sec_ns + 500_000_000
            self.assertEqual(self.ctx.store.all_events(slug_small)[0]["text"], "new-value-2")

            # Reset to old + re-test direct jump from +109ms overwrite to +1.05s first read.
            store_mod.clear_read_caches()
            with open(log_small, "wb") as f:
                f.write(old_37)
            now_ns[0] = base_sec_ns + 109_000_000
            self.assertEqual(self.ctx.store.all_events(slug_small)[0]["text"], "old-value-1")
            with open(log_small, "wb") as f:
                f.write(new_37)
            self.assertEqual(real_stat(log_small).st_ino, ino_small)
            now_ns[0] = base_sec_ns + 1_050_000_000  # +1.05s: first read after overwrite
            self.assertEqual(self.ctx.store.all_events(slug_small)[0]["text"], "new-value-2")

            # +1.05s read promoted the entry to clean; +1.10s read must hit cache with 0 opens.
            now_ns[0] = base_sec_ns + 1_100_000_000
            with mock.patch("builtins.open", side_effect=AssertionError("clean cache hit must not open file")):
                self.assertEqual(self.ctx.store.all_events(slug_small)[0]["text"], "new-value-2")

            # Projects.tasks: +109ms read sees blocked thread (hides task); same-second equal-length
            # overwrite clears it; +1.05s read of Projects.tasks returns the task.
            now_ns[0] = base_sec_ns + 109_000_000
            before_tasks = projects.tasks(slug_proj, status="finished")
            self.assertEqual(before_tasks["total"], 0)
            self.assertEqual(before_tasks["tasks"], [])

            with open(log_proj, "wb") as f:
                f.write(new_thread)
            self.assertEqual(real_stat(log_proj).st_ino, ino_proj)

            now_ns[0] = base_sec_ns + 1_050_000_000
            after_tasks = projects.tasks(slug_proj, status="finished")
            self.assertEqual(after_tasks["total"], 1)
            self.assertEqual([t["id"] for t in after_tasks["tasks"]], ["demo-q1"])

    def test_all_events_callers_can_edit_nested_values_independently(self):
        log = self.ctx.home.project("demo").conversation
        log.parent.mkdir(parents=True)
        event = {"attachments": [{"name": "original"}], "meta": {"flags": ["a"]}}
        log.write_text(json.dumps(event) + "\n", encoding="utf-8")
        # Push mtime into the past so the cached exact-stat-match fast path is exercised too.
        old_ns = log.stat().st_mtime_ns - 5_000_000_000
        os.utime(log, ns=(old_ns, old_ns))
        first = self.ctx.store.all_events("demo")
        first[0]["attachments"][0]["name"] = "edited"
        first[0]["meta"]["flags"].append("poison")
        second = self.ctx.store.all_events("demo")
        self.assertEqual(second, [event])
        second[0]["attachments"].append({"name": "more-poison"})
        self.assertEqual(self.ctx.store.all_events("demo"), [event])

    def test_doc_and_memory_head_caches_invalidate_on_change(self):
        mem = Path(self.tmp.name) / "mem.md"
        mem.write_text("---\nname: alpha\ndescription: first\ntype: project\n---\nbody\n", encoding="utf-8")
        first = store_mod._read_memory_head(mem)
        self.assertEqual(first["description"], "first")
        # Warm hit avoids re-opening via _memory_from_bytes.
        with mock.patch.object(store_mod, "_memory_from_bytes", wraps=store_mod._memory_from_bytes) as spy:
            again = store_mod._read_memory_head(mem)
            self.assertEqual(again["description"], "first")
            self.assertEqual(spy.call_count, 0)
        # Update invalidates.
        store_mod.write_atomic(mem, b"---\nname: alpha\ndescription: second\ntype: project\n---\nbody\n")
        updated = store_mod._read_memory_head(mem)
        self.assertEqual(updated["description"], "second")


class TestOwnerIndexAndJournalTail(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root_a = Path(self.tmp.name) / "proj-a"
        self.sub_a = self.root_a / "sub"
        self.root_b = Path(self.tmp.name) / "proj-b"
        self.sub_a.mkdir(parents=True)
        self.root_b.mkdir(parents=True)

    def test_owner_index_matches_owner_of_and_reduces_resolves(self):
        pms = [
            {"name": "pm-a", "slug": "proj-a", "project": "proj-a", "repo": str(self.root_a)},
            {"name": "pm-b", "slug": "proj-b", "project": "proj-b", "repo": str(self.root_b)},
        ]
        tasks = [
            {"id": "t1", "project_slug": "proj-b", "repo": str(self.root_a), "status": "in_progress"},
            {"id": "t2", "repo": str(self.root_a), "status": "merged", "updated": "2026-01-01 10:00"},
            {"id": "t3", "repo": str(self.sub_a), "status": "review"},
            {"id": "t4", "project": "proj-b", "status": "blocked"},
            {"id": "t5", "project": "other", "status": "blocked"},
        ]
        idx = OwnerIndex(pms)
        for t in tasks:
            self.assertEqual(idx.owner_of(t), owner_of(t, pms))

        # compute_counts and project_lost match with OwnerIndex.
        c1 = compute_counts(pms, tasks, today="2026-01-01")
        c2 = compute_counts(pms, tasks, today="2026-01-01", owner_index=idx)
        self.assertEqual(c1, c2)

        # project_lost skips non-lost tasks before invoking owner lookup.
        merged_only = [
            {"id": f"m{i}", "repo": str(self.root_a), "status": "merged", "pane": f"hc:t{i}"}
            for i in range(50)
        ]
        with mock.patch.object(OwnerIndex, "owner_of", wraps=idx.owner_of) as spy:
            res = project_lost(pms[0], merged_only, pms=pms, pm_alive=True, hc_live=frozenset(), owner_index=idx)
            self.assertIsNone(res)
            self.assertEqual(spy.call_count, 0)

    def test_journal_tail_read_matches_full_scan_across_rotation(self):
        ctx = make_ctx(self.tmp.name)
        tracker = TurnTracker(ctx, str(self.root_a), slug="proj-a")
        tracker.files.ensure()
        pad = "x" * 200
        prev_lines = [
            json.dumps({"seq": i, "t": 1000 + i * 10, "kind": "hook_prompt", "pad": pad})
            for i in range(1, 401)
        ]
        cur_lines = [
            json.dumps({"seq": i, "t": 1000 + i * 10, "kind": "hook_stop", "pad": pad})
            for i in range(401, 901)
        ]
        tracker.files.pm_turn_journal_prev.write_text("\n".join(prev_lines) + "\n", encoding="utf-8")
        # Include an incomplete trailing line without newline to verify it is ignored.
        tracker.files.pm_turn_journal.write_text("\n".join(cur_lines) + "\n{\"seq\": 9999, \"partial\":", encoding="utf-8")

        tail_50 = tracker.read_journal_entries(limit=50)
        self.assertEqual([r["seq"] for r in tail_50], list(range(851, 901)))

        # Crossing back into .1.jsonl when active file has fewer than limit.
        tail_600 = tracker.read_journal_entries(limit=600)
        self.assertEqual([r["seq"] for r in tail_600], list(range(301, 901)))

        # Filtering by since_ms.
        since = tracker.read_journal_entries(since_ms=1000 + 895 * 10, limit=50)
        self.assertEqual([r["seq"] for r in since], list(range(895, 901)))

        # EndpointTurnStore shares the same tail reader.
        ep_store = EndpointTurnStore(ctx, "hc:t1", repo=self.root_a)
        ep_store.journal_path.parent.mkdir(parents=True, exist_ok=True)
        ep_store.journal_path.write_text("\n".join(cur_lines) + "\n", encoding="utf-8")
        self.assertEqual([r["seq"] for r in ep_store.read_journal_entries(limit=25)], list(range(876, 901)))


class TestDeliverAndRpcHotpaths(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.repo = Path(self.tmp.name) / "demo-repo"
        self.repo.mkdir()

    def test_cli_parser_is_cached_across_calls(self):
        cli_mod._PARSER_CACHE = None
        cli_mod._PARSER_CACHE_KEY = None
        p1 = cli_mod._get_parser()
        p2 = cli_mod._get_parser()
        self.assertIs(p1, p2)

    @unittest.skipIf(os.name == "nt", "POSIX ps single-snapshot test")
    def test_probe_process_activity_uses_single_ps_call(self):
        ps_out = (
            "  100     1   100 00:00.10 agy --dangerously-skip-permissions\n"
            "  101   100   100 00:01.50 python3 run_tests.py\n"
            "  102   100   102 00:00.20 node dev_server.js\n"
        )
        fake_cp = mock.Mock(stdout=ps_out)
        info = {"pid": 100, "foreground": {"pid": 100, "argv": ["agy"]}}
        with mock.patch.object(procs_mod.subprocess, "run", return_value=fake_cp) as run_mock:
            processes = procs_mod.Processes(make_ctx(self.tmp.name).home)
            fg_stat, bg_cmds = processes.probe_process_activity(info)
            self.assertEqual(run_mock.call_count, 1)
            self.assertEqual(fg_stat["tool_pid"], 101)
            self.assertEqual(fg_stat["cpu_ms"], 1500)
            self.assertEqual(bg_cmds, ["node dev_server.js"])

        with (
            mock.patch.object(processes, "foreground_tool_stat", return_value={"tool_pid": 999, "cmd": "patched", "cpu_ms": 42}),
            mock.patch.object(processes, "background_work", return_value=["patched-bg"]),
        ):
            fg_stat2, bg_cmds2 = processes.probe_process_activity(info)
            self.assertEqual(fg_stat2, {"tool_pid": 999, "cmd": "patched", "cpu_ms": 42})
            self.assertEqual(bg_cmds2, ["patched-bg"])

    def test_touch_heartbeat_throttles_redundant_utime(self):
        beat = Path(self.tmp.name) / "pm-turn.beat"
        with mock.patch.object(os, "utime", wraps=os.utime) as utime_spy:
            touch_heartbeat(beat, 1000.0, pid=4242, min_interval_s=2.4)
            self.assertEqual(utime_spy.call_count, 1)
            # Within min_interval_s: no utime, no file rewrite.
            touch_heartbeat(beat, 1001.0, pid=4242, min_interval_s=2.4)
            self.assertEqual(utime_spy.call_count, 1)
            # Once interval elapses: utime runs again.
            touch_heartbeat(beat, 1003.0, pid=4242, min_interval_s=2.4)
            self.assertEqual(utime_spy.call_count, 2)
            # If the file is deleted, next touch recreates it immediately.
            beat.unlink()
            touch_heartbeat(beat, 1003.5, pid=4242, min_interval_s=2.4)
            self.assertTrue(beat.is_file())
            self.assertEqual(utime_spy.call_count, 3)

    def test_advance_delivered_skips_lock_when_already_at_offset(self):
        ctx = make_ctx(self.tmp.name)
        dlv = Delivery(ctx, self.repo)
        d = ctx.home.project_for(self.repo).root
        d.mkdir(parents=True, exist_ok=True)
        (d / "conversation.jsonl").write_text('{"type":"user","text":"hi"}\n', encoding="utf-8")
        size = (d / "conversation.jsonl").stat().st_size
        dlv.advance_delivered(size)
        self.assertEqual(dlv.delivered_offset(), size)

        # Idle repeat at same offset must not acquire delivered.lock.
        with mock.patch("pmlib.events.deliver.file_lock") as lock_spy:
            dlv.advance_delivered(size)
            self.assertEqual(lock_spy.call_count, 0)

    def test_agy_watcher_relaxes_poll_when_bound_and_idle(self):
        clk = FakeClock("2023-11-14 22:14:00")
        agy_dir = Path(self.tmp.name) / "agy"
        tp = agy_dir / "brain" / "conv-idle" / ".system_generated" / "logs" / "transcript_full.jsonl"
        tp.parent.mkdir(parents=True, exist_ok=True)
        tp.write_text(
            json.dumps({
                "type": "USER_INPUT",
                "source": "USER_EXPLICIT",
                "status": "DONE",
                "step_index": 0,
                "created_at": "2023-11-14T22:13:45Z",
                "content": f"[from pm.py rotate] PM of demo-repo ({self.repo})",
            }) + "\n",
            encoding="utf-8",
        )
        ctx = make_ctx(self.tmp.name, hc=FakeHc(), clock=clk, agy_dir=agy_dir)
        slug = project_slug(str(self.repo))
        store_mod.write_atomic(
            ctx.home.registration(slug),
            json.dumps({
                "name": f"pm-{slug}",
                "slug": slug,
                "project": "demo-repo",
                "repo": str(self.repo),
                "runtime": "hc",
                "pane": "hc:t10",
                "terminal": "t10",
                "agent": "agy",
                "claimed": "2023-11-14 22:13:40",
                "agent_session": {"kind": "agy", "id": "conv-idle", "path": str(tp)},
            }).encode("utf-8"),
        )
        w = AgyTranscriptWatcher(ctx)
        # Bound transcript with no new user/pm turns and idle PM returns relaxed idle fallback.
        first_due = w.look(self.repo, {}, {})
        self.assertEqual(first_due, AGY_IDLE_POLL_SECONDS)

        # Appending a new user turn triggers active AGY_POLL_SECONDS immediately.
        with open(tp, "a", encoding="utf-8") as f:
            f.write(json.dumps({
                "type": "USER_INPUT",
                "source": "USER_EXPLICIT",
                "status": "DONE",
                "step_index": 1,
                "created_at": "2023-11-14T22:13:50Z",
                "content": "hello",
            }) + "\n")
        active_due = w.look(self.repo, {}, {})
        self.assertEqual(active_due, AGY_POLL_SECONDS)

    def test_legacy_seat_files_avoids_git_when_no_other_seat_matches(self):
        ctx = make_ctx(self.tmp.name)
        reg = {"name": "pm-demo", "slug": "demo", "repo": str(self.repo), "terminal": "t99"}
        with mock.patch.object(ctx.git, "project_root", wraps=ctx.git.project_root) as git_spy:
            self.assertEqual(seat_snapshot(ctx, "demo", reg), {})
            self.assertEqual(git_spy.call_count, 0)

        # When another project directory actually holds a matching seat.json, legacy lookup still finds it.
        other_slug = project_slug(str(self.repo))
        other_seat = ctx.home.project(other_slug).seat_state
        other_seat.parent.mkdir(parents=True, exist_ok=True)
        other_seat.write_text(json.dumps({"terminal": "t99", "agent_pid": 1234}), encoding="utf-8")
        found = legacy_seat_files(ctx, "demo", reg, require_lock=False)
        self.assertIsNotNone(found)
        self.assertEqual(found.root.name, other_slug)

    def test_stale_folder_seat_does_not_hide_locked_git_root_seat(self):
        folder = self.repo / "component"
        folder.mkdir()
        git = StubGit(roots={str(folder.resolve()): str(self.repo.resolve())})
        ctx = make_ctx(self.tmp.name, git=git)
        reg = {"slug": "renamed", "repo": str(folder), "terminal": "t99", "seat": True}
        for path in (self.repo, folder):
            files = ctx.home.project_for(path)
            files.root.mkdir(parents=True)
            files.seat_state.write_text(json.dumps({"terminal": "t99"}), encoding="utf-8")
        with store_mod.file_lock(ctx.home.project_for(self.repo).seat_lock):
            self.assertTrue(seat_running(folder, slug="renamed", rec=reg, ctx=ctx))


if __name__ == "__main__":
    unittest.main()
