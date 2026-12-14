"""Tests for PM Token Optimization (1/3):
- 150k default auto-compact threshold & AGY_CLI_AUTO_COMPACT_OVERRIDE injection on start/rotate
- Seat health self-check (`pm.py state`, `pm.py status`, `process_env_var`) for stale code & missing/mismatched env
- Smooth in-place seat self-reload (`os.execv` + `seat-reload.json`) without losing the native session
- Proactive pre-idle `/compact` for `agy` PMs (P2-8) before cache expiry / P4 dormancy
"""
from __future__ import annotations

import argparse
import contextlib
import datetime
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent / "src"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

os.environ.setdefault("PM_HOME", str(Path(tempfile.gettempdir()) / "pm-home-for-test-seat-health-compact"))

from fakes import FakeClock, FakeHc, FakeProcs, FakeTui, make_ctx  # noqa: E402
from pmlib import osutil, procs as procs_mod  # noqa: E402
from pmlib.caller import Caller  # noqa: E402
from pmlib import cli as cli_mod  # noqa: E402
from pmlib.commands import manager as manager_cmds  # noqa: E402
from pmlib.context import StdOutput, SystemClock  # noqa: E402
from pmlib.contracts import validate_contract  # noqa: E402
from pmlib.errors import Refused  # noqa: E402
from pmlib.events.supervisor import EndpointDriver  # noqa: E402
from pmlib.gitrepo import GitRepo  # noqa: E402
from pmlib.home import project_slug  # noqa: E402
from pmlib.manager import launch as launch_mod, rotate as rotate_mod, seat as seat_mod  # noqa: E402
from pmlib.manager.service import ManagerSessions  # noqa: E402
from pmlib.messaging.envelope import Envelope, P4_BATCH, format_deliver_text, new_env_id  # noqa: E402
from pmlib.messaging.address import LogicalAddress  # noqa: E402
from pmlib.messaging.principal import Principal  # noqa: E402
from pmlib.project import dormancy as dormancy_mod  # noqa: E402
from pmlib.project.conversation import Conversation  # noqa: E402
from pmlib.project.project import pm_name  # noqa: E402
from pmlib.project.rotation import Rotation  # noqa: E402
from pmlib.project.turn_reducer import record_endpoint  # noqa: E402
from pmlib.project.turn_state import TurnTracker  # noqa: E402
from pmlib.views import state as state_view, status as status_view  # noqa: E402


MIN = 60


def _wait_for(pred, timeout: float = 15.0, poll: float = 0.05):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        val = pred()
        if val:
            return val
        time.sleep(poll)
    return None


def _clean_env(pm_home: Path, **extra: str) -> dict[str, str]:
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in (*procs_mod.SESSION_ENV, "HC_TERMINAL_ID", "HERDR_PANE_ID", "HERDR_WORKSPACE_ID",
                     "PM_COMPACT_TOKENS", "PM_ROTATE_TOKENS", "AGY_CLI_AUTO_COMPACT_OVERRIDE")
    }
    env["PM_HOME"] = str(pm_home)
    env.update(extra)
    return env


def _write_agy_transcript(agy_dir: Path, conv_id: str, input_tokens: int, cache_read: int = 0) -> Path:
    logs = agy_dir / "brain" / conv_id / ".system_generated" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    path = logs / "transcript_full.jsonl"
    row = {
        "type": "PLANNER_RESPONSE",
        "status": "DONE",
        "input_tokens": input_tokens,
        "cache_read_tokens": cache_read,
        "output_tokens": 500,
    }
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    return path


class TestCompactThresholdAndInjection(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="pm-seat-compact-150k-")
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name).resolve()
        self.repo_dir = self.base / "repo"
        self.repo_dir.mkdir()
        self.git = GitRepo(worktree_base=self.base / "worktrees")
        self.repo = self.git.project_root(str(self.repo_dir))
        self.slug = project_slug(self.repo)

    def test_default_compact_tokens_150k_and_overrides(self) -> None:
        c = make_ctx(self.base / "home1", git=self.git)
        self.assertEqual(launch_mod.pm_compact_tokens("agy", ctx=c), 150_000)
        self.assertEqual(launch_mod.pm_compact_tokens("claude", ctx=c), 150_000)
        self.assertEqual(launch_mod.pm_compact_env("agy", ctx=c), {"AGY_CLI_AUTO_COMPACT_OVERRIDE": "150000"})
        self.assertEqual(rotate_mod.successor_env("agy", ctx=c).get("AGY_CLI_AUTO_COMPACT_OVERRIDE"), "150000")

        c.home.config.parent.mkdir(parents=True, exist_ok=True)
        c.home.config.write_text(json.dumps({"pm": {"compact_tokens": 180_000}}), encoding="utf-8")
        self.assertEqual(launch_mod.pm_compact_tokens("agy", ctx=c), 180_000)
        self.assertEqual(rotate_mod.successor_env("agy", ctx=c).get("AGY_CLI_AUTO_COMPACT_OVERRIDE"), "180000")

        c.home.config.write_text(json.dumps({"pm": {"compact": False}}), encoding="utf-8")
        self.assertEqual(launch_mod.pm_compact_tokens("agy", ctx=c), 0)
        self.assertEqual(launch_mod.pm_compact_env("agy", ctx=c), {})
        self.assertNotIn("AGY_CLI_AUTO_COMPACT_OVERRIDE", rotate_mod.successor_env("agy", ctx=c))

    def test_slash_command_format_deliver_text_scoped_only_to_idle_compact(self) -> None:
        compact_env = Envelope(
            env_id=new_env_id(1_700_000_000_000),
            idempotency_key="k1",
            schema_version=1,
            created_ms=1_700_000_000_000,
            kind="cmd.send",
            sender=Principal.supervisor("dudu"),
            recipient=LogicalAddress.pm("dudu"),
            project="dudu",
            cause={"kind": "idle_compact"},
            priority=P4_BATCH,
            body={"text": "/compact"},
            require_reply=False,
        )
        self.assertEqual(format_deliver_text(compact_env), "/compact")

        # Generic cmd.send slash commands (e.g. Quick session sending "/quit") MUST keep the [from pm.py cmd ...] prefix.
        quit_env = Envelope(
            env_id=new_env_id(1_700_000_000_001),
            idempotency_key="k2",
            schema_version=1,
            created_ms=1_700_000_000_001,
            kind="cmd.send",
            sender=Principal.supervisor("dudu"),
            recipient=LogicalAddress.pm("dudu"),
            project="dudu",
            cause={"kind": "quick_send"},
            priority=P4_BATCH,
            body={"text": "/quit"},
            require_reply=False,
        )
        formatted_quit = format_deliver_text(quit_env)
        self.assertNotEqual(formatted_quit, "/quit")
        self.assertIn("[from pm.py cmd #", formatted_quit)
        self.assertTrue(formatted_quit.endswith("/quit"))

        # Even under idle_compact cause, any command other than exact "/compact" stays wrapped.
        other_env = Envelope(
            env_id=new_env_id(1_700_000_000_002),
            idempotency_key="k3",
            schema_version=1,
            created_ms=1_700_000_000_002,
            kind="cmd.send",
            sender=Principal.supervisor("dudu"),
            recipient=LogicalAddress.pm("dudu"),
            project="dudu",
            cause={"kind": "idle_compact"},
            priority=P4_BATCH,
            body={"text": "/quit"},
            require_reply=False,
        )
        self.assertNotEqual(format_deliver_text(other_env), "/quit")

    def test_seat_start_and_rotate_both_inject_auto_compact_override(self) -> None:
        pm_home = self.base / "ledger-rot"
        proj_dir = pm_home / "projects" / self.slug
        proj_dir.mkdir(parents=True, exist_ok=True)
        out_log = self.base / "agy_rot.jsonl"
        probe = self.base / "fake_agy_rot.py"
        next_file = proj_dir / "next-session.json"
        cfg_file = pm_home / "config.json"

        probe.write_text(textwrap.dedent(f"""
            import json, os, sys, time
            from pathlib import Path

            log = Path({str(out_log)!r})
            rows = [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []
            run_idx = len(rows) + 1
            seat_state = json.loads((Path({str(proj_dir)!r}) / "seat.json").read_text()) if (Path({str(proj_dir)!r}) / "seat.json").exists() else {{}}
            with open(log, "a", encoding="utf-8") as f:
                f.write(json.dumps({{
                    "run": run_idx,
                    "override": os.environ.get("AGY_CLI_AUTO_COMPACT_OVERRIDE"),
                    "seat_source_sha": seat_state.get("source_sha"),
                    "seat_compact_env": seat_state.get("compact_env"),
                }}) + "\\n")
            if run_idx == 1:
                Path({str(cfg_file)!r}).write_text(json.dumps({{"pm": {{"compact_tokens": 165000}}}}), encoding="utf-8")
                Path({str(next_file)!r}).write_text(json.dumps({{
                    "argv": [sys.executable, {str(probe)!r}],
                    "kind": "agy",
                    "prompt": "",
                    "created_ts": time.time(),
                }}), encoding="utf-8")
        """), encoding="utf-8")

        res = subprocess.run(
            [sys.executable, str(SCRIPTS / "pm.py"), "seat", "--repo", self.repo, "--slug", self.slug,
             "--kind", "agy", "--no-shell", "--", sys.executable, str(probe)],
            env=_clean_env(pm_home, AGY_CLI_AUTO_COMPACT_OVERRIDE="999999"),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=20,
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        rows = [json.loads(line) for line in out_log.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["override"], "150000")
        self.assertEqual(rows[1]["override"], "165000")


class TestProcessEnvVarAndSeatHealth(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="pm-seat-health-")
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name).resolve()
        self.repo_dir = self.base / "dudu"
        self.repo_dir.mkdir()
        self.git = GitRepo(worktree_base=self.base / "worktrees")
        self.repo = self.git.project_root(str(self.repo_dir))
        self.slug = project_slug(self.repo)
        self.clock = FakeClock(datetime.datetime(2026, 12, 5, 19, 0, 0))

    def test_parse_ps_eww_env_var_three_states(self) -> None:
        self.assertEqual(
            procs_mod._parse_ps_eww_env_var("agy --model neon PATH=/usr/bin AGY_CLI_AUTO_COMPACT_OVERRIDE=150000 HOME=/u", "AGY_CLI_AUTO_COMPACT_OVERRIDE"),
            ("present", "150000"),
        )
        self.assertEqual(
            procs_mod._parse_ps_eww_env_var("agy --model neon PATH=/usr/bin HOME=/u TERM=xterm", "AGY_CLI_AUTO_COMPACT_OVERRIDE"),
            ("missing", None),
        )
        self.assertEqual(
            procs_mod._parse_ps_eww_env_var("agy --model neon", "AGY_CLI_AUTO_COMPACT_OVERRIDE"),
            ("unknown", None),
        )

    @unittest.skipIf(osutil.WINDOWS, "POSIX process environment inspection")
    def test_process_env_var_real_subprocess(self) -> None:
        p_with = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            env=_clean_env(self.base / "h1", AGY_CLI_AUTO_COMPACT_OVERRIDE="150000"),
            stdin=subprocess.DEVNULL,
        )
        p_without = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            env=_clean_env(self.base / "h2"),
            stdin=subprocess.DEVNULL,
        )
        self.addCleanup(lambda: (p_with.kill(), p_with.wait()))
        self.addCleanup(lambda: (p_without.kill(), p_without.wait()))
        time.sleep(0.15)
        self.assertEqual(procs_mod.process_env_var(p_with.pid, "AGY_CLI_AUTO_COMPACT_OVERRIDE"), ("present", "150000"))
        self.assertEqual(procs_mod.process_env_var(p_without.pid, "AGY_CLI_AUTO_COMPACT_OVERRIDE"), ("missing", None))

    def _make_state_ctx(self, *, seat_data: dict | None, pid_envs: dict[int, dict[str, str]], config: dict | None = None):
        hc = FakeHc(
            terminals={
                "t1": {
                    "state": "live",
                    "labels": {"pm": Path(self.repo).name, "pm.seat": "1"},
                    "status": {"state": "idle"},
                    "title": "PM-dudu",
                    "name": pm_name(self.repo),
                    "pid": 11635,
                    "foreground": {"pid": 88489, "argv": ["agy", "--model", "gemini-4-neon-medium"]},
                }
            },
            clock=self.clock,
        )
        procs = FakeProcs(make_ctx(self.base).home, env={"PM_HOME": str(self.base / "ledger")})
        procs.pid_envs = dict(pid_envs)
        ctx = make_ctx(
            self.base,
            hc=hc,
            tui=FakeTui(agents=[]),
            git=self.git,
            procs=procs,
            clock=self.clock,
            config=config or {"lang": "en"},
            out=StdOutput(),
        )
        ctx.home.registrations.mkdir(parents=True, exist_ok=True)
        ctx.home.registration(self.slug).write_text(json.dumps({
            "name": pm_name(self.repo),
            "slug": self.slug,
            "project": Path(self.repo).name,
            "repo": self.repo,
            "pane": "hc:t1",
            "runtime": "hc",
            "terminal": "t1",
            "agent": "agy",
            "seat": True,
            "archived": None,
        }), encoding="utf-8")
        if seat_data is not None:
            pf = ctx.home.project(self.slug)
            pf.ensure()
            pf.seat_state.write_text(json.dumps(seat_data), encoding="utf-8")
        return ctx

    def test_state_and_status_alert_old_seat_missing_env_and_stale_code(self) -> None:
        # Mirrors dudu's R1 root cause: old seat without source_sha, agy pid 88489 missing AGY_CLI_AUTO_COMPACT_OVERRIDE.
        ctx = self._make_state_ctx(
            seat_data={"pid": 11635, "terminal": "t1", "agent_pid": 88489, "kind": "agy", "argv": ["agy"]},
            pid_envs={88489: {"PATH": "/usr/bin"}},
        )
        state = state_view.dash_state(ctx=ctx)
        self.assertEqual(validate_contract("state", state), [])
        pm = state["pms"][0]
        health = pm.get("seat_health")
        self.assertIsNotNone(health)
        self.assertFalse(health["ok"])
        self.assertTrue(health["reload_recommended"])
        self.assertEqual(health["warnings"], ["stale_seat_code", "missing_compact_env"])
        self.assertEqual(health["expected_compact_env"], "150000")
        self.assertIsNone(health["actual_compact_env"])
        self.assertIn("AGY_CLI_AUTO_COMPACT_OVERRIDE", health["message"])
        self.assertIn("pmlib", health["message"])

        buf: list[str] = []
        ctx.out = StdOutput()
        with mock.patch.object(ctx.out, "line", side_effect=buf.append):
            status_view.cmd_status(argparse.Namespace(repo=self.repo, all=True, closed=False), ctx=ctx)
        joined = "\n".join(buf)
        self.assertIn("AGY_CLI_AUTO_COMPACT_OVERRIDE", joined)
        self.assertIn("pmlib", joined)

    def test_state_alerts_compact_env_mismatch_and_healthy_seat_clears_warnings(self) -> None:
        disk_sha = seat_mod.live_source_sha()
        ctx_mismatch = self._make_state_ctx(
            seat_data={
                "pid": 11635, "terminal": "t1", "agent_pid": 88489, "kind": "agy",
                "argv": ["agy"], "source_sha": disk_sha,
                "compact_env": {"AGY_CLI_AUTO_COMPACT_OVERRIDE": "200000"},
            },
            pid_envs={88489: {"AGY_CLI_AUTO_COMPACT_OVERRIDE": "200000"}},
        )
        st_m = state_view.dash_state(ctx=ctx_mismatch)
        self.assertEqual(validate_contract("state", st_m), [])
        hm = st_m["pms"][0]["seat_health"]
        self.assertFalse(hm["ok"])
        self.assertEqual(hm["warnings"], ["compact_env_mismatch"])
        self.assertEqual(hm["actual_compact_env"], "200000")
        self.assertEqual(hm["expected_compact_env"], "150000")

        ctx_ok = self._make_state_ctx(
            seat_data={
                "pid": 11635, "terminal": "t1", "agent_pid": 88489, "kind": "agy",
                "argv": ["agy"], "source_sha": disk_sha,
                "compact_env": {"AGY_CLI_AUTO_COMPACT_OVERRIDE": "150000"},
            },
            pid_envs={88489: {"AGY_CLI_AUTO_COMPACT_OVERRIDE": "150000"}},
        )
        st_ok = state_view.dash_state(ctx=ctx_ok)
        self.assertEqual(validate_contract("state", st_ok), [])
        hok = st_ok["pms"][0]["seat_health"]
        self.assertTrue(hok["ok"])
        self.assertEqual(hok["warnings"], [])
        self.assertFalse(hok["reload_recommended"])
        self.assertEqual(hok["message"], "")


class TestPreIdleProactiveCompact(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="pm-idle-compact-")
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name).resolve()
        self.repo_dir = self.base / "dudu"
        self.repo_dir.mkdir()
        self.git = GitRepo(worktree_base=self.base / "worktrees")
        self.repo = self.git.project_root(str(self.repo_dir))
        self.slug = project_slug(self.repo)
        self.clock = FakeClock(datetime.datetime(2026, 12, 5, 10, 0, 0))
        self.hc = FakeHc(
            terminals={
                "t7": {
                    "state": "live",
                    "turn": 5,
                    "status": {"state": "idle"},
                    "status_ms": int(self.clock.time() * 1000),
                    "labels": {"pm": Path(self.repo).name, "pm.seat": "1"},
                }
            },
            clock=self.clock,
        )
        self.procs = FakeProcs(make_ctx(self.base).home, env={"PM_HOME": str(self.base / "ledger")})
        self.config: dict = {"lang": "en"}
        self.ctx = self._build_ctx()
        self.ctx.home.registrations.mkdir(parents=True, exist_ok=True)
        self.reg = {
            "name": pm_name(self.repo),
            "slug": self.slug,
            "project": Path(self.repo).name,
            "repo": self.repo,
            "pane": "hc:t7",
            "runtime": "hc",
            "terminal": "t7",
            "agent": "agy",
            "seat": True,
            "agent_session": {"kind": "agy", "id": "conv-agy-1"},
        }
        self.ctx.home.registration(self.slug).write_text(json.dumps(self.reg), encoding="utf-8")
        self.dorm = dormancy_mod.Dormancy(self.ctx, self.slug)
        self.rotation = Rotation(self.ctx, self.slug, self.repo)
        _write_agy_transcript(self.ctx.agents.agy_dir, "conv-agy-1", input_tokens=90_000, cache_read=5_000)

    def _build_ctx(self):
        c = make_ctx(
            self.base,
            pane="hc:t7",
            hc=self.hc,
            tui=FakeTui(agents=[]),
            git=self.git,
            procs=self.procs,
            clock=self.clock,
            config=self.config,
            out=StdOutput(),
        )
        c.caller = Caller(c)
        return c

    def _compact_sends(self) -> list[tuple[str, str]]:
        return [(t, txt) for t, txt in self.hc.sent if txt == "/compact"]

    def test_agy_idle_50m_sends_raw_compact_deduplicates_and_rearms(self) -> None:
        patrol = seat_mod.SeatPatrol(self.ctx, self.repo, self.slug)
        # First quiet look starts the idle clock.
        self.assertFalse(patrol.check_idle_compact(4242, "agy", ["agy"], term="t7", managed=False, rotation=self.rotation, dorm=self.dorm))
        self.clock.advance(49 * MIN)
        self.assertFalse(patrol.check_idle_compact(4242, "agy", ["agy"], term="t7", managed=False, rotation=self.rotation, dorm=self.dorm))
        self.assertEqual(self._compact_sends(), [])

        # At 50m idle: sends raw "/compact" via typist lock.
        self.clock.advance(1 * MIN)
        self.assertTrue(patrol.check_idle_compact(4242, "agy", ["agy"], term="t7", managed=False, rotation=self.rotation, dorm=self.dorm))
        self.assertEqual(self._compact_sends(), [("t7", "/compact")])
        snap = self.dorm.snapshot()
        self.assertEqual(snap.get("idle_compacts"), 1)
        self.assertTrue(snap.get("last_idle_compact_ms"))
        self.assertIn("idle_compact", [h["event"] for h in self.dorm.history()])

        # Simulate `/compact` completing its turn in hc (turn 5 -> 6, no conversation growth).
        self.clock.advance(20)
        self.hc.terminals["t7"]["turn"] = 6
        self.hc.terminals["t7"]["status_ms"] = int(self.clock.time() * 1000)
        self.assertFalse(patrol.check_idle_compact(4242, "agy", ["agy"], term="t7", managed=False, rotation=self.rotation, dorm=self.dorm))

        # Another 60 min idle without new user/event activity must NOT compact again!
        self.clock.advance(60 * MIN)
        self.assertFalse(patrol.check_idle_compact(4242, "agy", ["agy"], term="t7", managed=False, rotation=self.rotation, dorm=self.dorm))
        self.clock.advance(10 * MIN)
        self.assertFalse(patrol.check_idle_compact(4242, "agy", ["agy"], term="t7", managed=False, rotation=self.rotation, dorm=self.dorm))
        self.assertEqual(len(self._compact_sends()), 1)

        # New real activity arrives -> re-arms pre-idle /compact after another 50m idle.
        Conversation(self.ctx, self.repo, slug=self.slug).record("user", text="check build status")
        self.hc.terminals["t7"]["turn"] = 7
        self.hc.terminals["t7"]["status_ms"] = int(self.clock.time() * 1000)
        self.assertFalse(patrol.check_idle_compact(4242, "agy", ["agy"], term="t7", managed=False, rotation=self.rotation, dorm=self.dorm))
        self.clock.advance(50 * MIN)
        self.assertTrue(patrol.check_idle_compact(4242, "agy", ["agy"], term="t7", managed=False, rotation=self.rotation, dorm=self.dorm))
        self.assertEqual(len(self._compact_sends()), 2)
        self.assertEqual(self.dorm.snapshot().get("idle_compacts"), 2)

    def test_idle_compact_skips_small_context_and_runs_before_shorter_dormancy(self) -> None:
        # Context 20k < 40k default min_tokens -> skip.
        _write_agy_transcript(self.ctx.agents.agy_dir, "conv-agy-1", input_tokens=20_000)
        patrol = seat_mod.SeatPatrol(self.ctx, self.repo, self.slug)
        patrol.check_idle_compact(4242, "agy", ["agy"], term="t7", managed=False, rotation=self.rotation, dorm=self.dorm)
        self.clock.advance(55 * MIN)
        self.assertFalse(patrol.check_idle_compact(4242, "agy", ["agy"], term="t7", managed=False, rotation=self.rotation, dorm=self.dorm))
        self.assertEqual(self._compact_sends(), [])

        # Short dormancy (20m) -> effective idle compact fires at 15m (5m lead before sleep) once context >= 40k.
        self.dorm.configure(enabled=True, idle_s=20 * MIN)
        self.assertEqual(dormancy_mod.effective_idle_compact_s(50 * MIN, self.dorm), 15 * MIN)
        _write_agy_transcript(self.ctx.agents.agy_dir, "conv-agy-1", input_tokens=75_000)
        Conversation(self.ctx, self.repo, slug=self.slug).record("user", text="more context")
        patrol2 = seat_mod.SeatPatrol(self.ctx, self.repo, self.slug)
        patrol2.check_idle_compact(4242, "agy", ["agy"], term="t7", managed=False, rotation=self.rotation, dorm=self.dorm)
        self.clock.advance(14 * MIN)
        self.assertFalse(patrol2.check_idle_compact(4242, "agy", ["agy"], term="t7", managed=False, rotation=self.rotation, dorm=self.dorm))
        self.clock.advance(2 * MIN)
        self.assertTrue(patrol2.check_idle_compact(4242, "agy", ["agy"], term="t7", managed=False, rotation=self.rotation, dorm=self.dorm))
        self.assertEqual(self._compact_sends(), [("t7", "/compact")])

    def test_idle_compact_guards_and_held_delivery_cleanup(self) -> None:
        patrol = seat_mod.SeatPatrol(self.ctx, self.repo, self.slug)
        # Non-agy kind never triggers.
        patrol.check_idle_compact(4242, "claude", ["claude"], term="t7", managed=False, rotation=self.rotation, dorm=self.dorm)
        self.clock.advance(60 * MIN)
        self.assertFalse(patrol.check_idle_compact(4242, "claude", ["claude"], term="t7", managed=False, rotation=self.rotation, dorm=self.dorm))

        # Disabled in config.
        self.ctx.home.config.parent.mkdir(parents=True, exist_ok=True)
        self.ctx.home.config.write_text(json.dumps({"pm": {"idle_compact": False}}), encoding="utf-8")
        patrol.check_idle_compact(4242, "agy", ["agy"], term="t7", managed=False, rotation=self.rotation, dorm=self.dorm)
        self.clock.advance(60 * MIN)
        self.assertFalse(patrol.check_idle_compact(4242, "agy", ["agy"], term="t7", managed=False, rotation=self.rotation, dorm=self.dorm))

        # Re-enable and simulate held delivery (another typist holds the lease):
        # MUST NOT enqueue `/compact` into pm_mailbox before holding the lease, so EndpointDriver can NEVER
        # drain `/compact` into a working terminal later (Astra review finding #2a / race.py).
        self.ctx.home.config.write_text(json.dumps({"pm": {"idle_compact": True}}), encoding="utf-8")
        patrol2 = seat_mod.SeatPatrol(self.ctx, self.repo, self.slug)
        patrol2.check_idle_compact(4242, "agy", ["agy"], term="t7", managed=False, rotation=self.rotation, dorm=self.dorm)
        self.clock.advance(51 * MIN)
        driver = EndpointDriver(self.ctx, self.repo)
        mailbox = driver.tracker.pm_mailbox
        ep = record_endpoint(self.reg)
        assert ep is not None
        self.assertTrue(mailbox.acquire_typist_lease(ep.uid, os.getpid(), now_ms=int(self.clock.time() * 1000), owner="other-typist"))
        try:
            self.assertFalse(patrol2.check_idle_compact(4242, "agy", ["agy"], term="t7", managed=False, rotation=self.rotation, dorm=self.dorm))
            # Zero pending envelopes in pm_mailbox while lease was held!
            self.assertEqual(mailbox.pending_for_endpoint(ep.uid), [])
        finally:
            mailbox.release_typist_lease(ep.uid, os.getpid(), owner="other-typist")
        self.hc.terminals["t7"]["status"] = {"state": "working"}
        self.hc.terminals["t7"]["reported"] = True
        driver.drive_pm_endpoint(self.reg, self.hc.get_raw("t7"))
        self.assertEqual(self._compact_sends(), [])

    def test_idle_compact_skips_done_state_and_guards_idle_with_atomic_if_idle(self) -> None:
        # Option A: `hc send --if` only accepts `idle|working`. Never send unguarded `/compact` in `"done"` state.
        self.hc.terminals["t7"].update(status={"state": "done"}, reported=True)
        patrol = seat_mod.SeatPatrol(self.ctx, self.repo, self.slug)
        self.assertFalse(patrol.check_idle_compact(4242, "agy", ["agy"], term="t7", managed=False, rotation=self.rotation, dorm=self.dorm))
        self.clock.advance(55 * MIN)
        self.assertFalse(patrol.check_idle_compact(4242, "agy", ["agy"], term="t7", managed=False, rotation=self.rotation, dorm=self.dorm))
        self.assertEqual(self._compact_sends(), [])
        self.assertEqual(self.dorm.snapshot().get("idle_compacts", 0), 0)

        # In `"idle"` state, always pass `--if idle`: if a user starts a new turn right at `hc.send`
        # (flipping status to `"working"`), the atomic `--if idle` guard prevents `/compact` from being typed.
        self.hc.terminals["t7"].update(status={"state": "idle"}, reported=True)
        self.assertFalse(patrol.check_idle_compact(4242, "agy", ["agy"], term="t7", managed=False, rotation=self.rotation, dorm=self.dorm))
        self.clock.advance(50 * MIN)
        seen_if_states: list[str | None] = []
        orig_send = self.hc.send

        def _user_begins_turn(term, text, **kwargs):
            seen_if_states.append(kwargs.get("if_state"))
            self.hc.terminals[term]["status"] = {"state": "working"}
            return {"error": {"kind": "status_mismatch", "message": "not idle"}}

        with mock.patch.object(self.hc, "send", side_effect=_user_begins_turn):
            self.assertFalse(patrol.check_idle_compact(4242, "agy", ["agy"], term="t7", managed=False, rotation=self.rotation, dorm=self.dorm))
        self.assertEqual(seen_if_states, ["idle"])
        self.assertEqual(self._compact_sends(), [])
        # Also verify FakeHc's exact send path rejects when status flips to working under if_state="idle".
        self.hc.terminals["t7"].update(status={"state": "idle"}, reported=True)
        self.assertFalse(patrol.check_idle_compact(4242, "agy", ["agy"], term="t7", managed=False, rotation=self.rotation, dorm=self.dorm))
        self.clock.advance(50 * MIN)
        with mock.patch.object(self.hc, "send", side_effect=lambda t, txt, **kw: (
            self.hc.terminals[t].update(status={"state": "working"}), orig_send(t, txt, **kw)
        )[1]):
            patrol.check_idle_compact(4242, "agy", ["agy"], term="t7", managed=False, rotation=self.rotation, dorm=self.dorm)
        self.assertEqual(self._compact_sends(), [])


class TestSmoothSeatReload(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="pm-seat-reload-")
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name).resolve()
        self.repo_dir = self.base / "dudu"
        self.repo_dir.mkdir()
        self.git = GitRepo(worktree_base=self.base / "worktrees")
        self.repo = self.git.project_root(str(self.repo_dir))
        self.slug = project_slug(self.repo)
        self.clock = FakeClock(datetime.datetime(2026, 12, 5, 11, 0, 0))

    def test_patrol_smooth_reload_requires_stable_code_change_idle_and_resumable_session(self) -> None:
        hc = FakeHc(
            terminals={"t7": {"state": "live", "turn": 2, "status": {"state": "working"},
                              "labels": {"pm": Path(self.repo).name, "pm.seat": "1"}}},
            clock=self.clock,
        )
        procs = FakeProcs(make_ctx(self.base).home, env={"PM_HOME": str(self.base / "ledger")})
        ctx = make_ctx(self.base, pane="hc:t7", hc=hc, tui=FakeTui(agents=[]), git=self.git, procs=procs, clock=self.clock)
        ctx.home.registrations.mkdir(parents=True, exist_ok=True)
        reg = {
            "name": pm_name(self.repo), "slug": self.slug, "project": Path(self.repo).name, "repo": self.repo,
            "pane": "hc:t7", "runtime": "hc", "terminal": "t7", "agent": "agy", "seat": True,
            "agent_session": None,
        }
        ctx.home.registration(self.slug).write_text(json.dumps(reg), encoding="utf-8")
        dorm = dormancy_mod.Dormancy(ctx, self.slug)
        rotation = Rotation(ctx, self.slug, self.repo)

        patrol = seat_mod.SeatPatrol(ctx, self.repo, self.slug)
        # Code changes on disk: requires 2 consecutive matching marks to stabilize.
        procs._mark = [("pm.py", 2, 200, 2)]
        self.assertIsNone(patrol.check_smooth_reload(5000, "agy", ["agy"], term="t7", managed=False, rotation=rotation, dorm=dorm))
        self.assertFalse(patrol.code_stale)

        # Second check stabilizes code_stale, but PM has no resumable session and is working -> deferred!
        self.assertIsNone(patrol.check_smooth_reload(5000, "agy", ["agy"], term="t7", managed=False, rotation=rotation, dorm=dorm))
        self.assertTrue(patrol.code_stale)

        # Add resumable session, still working -> still deferred!
        reg["agent_session"] = {"kind": "agy", "id": "conv-res-1"}
        ctx.home.registration(self.slug).write_text(json.dumps(reg), encoding="utf-8")
        self.assertIsNone(patrol.check_smooth_reload(5000, "agy", ["agy"], term="t7", managed=False, rotation=rotation, dorm=dorm))

        # Turn idle: requires 2 quiet looks.
        hc.terminals["t7"]["status"] = {"state": "idle"}
        self.assertIsNone(patrol.check_smooth_reload(5000, "agy", ["agy"], term="t7", managed=False, rotation=rotation, dorm=dorm))
        plan = patrol.check_smooth_reload(5000, "agy", ["agy"], term="t7", managed=False, rotation=rotation, dorm=dorm)
        self.assertIsNotNone(plan)
        self.assertEqual(plan["reason"], "code_upgrade")
        self.assertTrue(plan["reexec"])
        self.assertEqual(plan["session"], {"kind": "agy", "id": "conv-res-1"})

        stopped: list[int] = []
        self.assertTrue(patrol.execute_smooth_stop(5000, plan, term="t7", rotation=rotation, stop=stopped.append))
        self.assertEqual(stopped, [5000])

    @unittest.skipIf(osutil.WINDOWS, "POSIX seat re-exec test")
    def test_seat_reexec_handoff_resumes_same_session_with_new_env(self) -> None:
        agent_log = self.base / "fake_agy.jsonl"
        fake_agy = self.base / "fake_agy.py"
        fake_agy.write_text(textwrap.dedent(f"""
            import json, os, signal, sys, time
            from pathlib import Path
            Path({str(agent_log)!r}).open("a", encoding="utf-8").write(json.dumps({{
                "pid": os.getpid(),
                "argv": sys.argv[1:],
                "override": os.environ.get("AGY_CLI_AUTO_COMPACT_OVERRIDE"),
            }}) + "\\n")
            stop = [False]
            signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__(0, True))
            while not stop[0]:
                time.sleep(0.05)
        """), encoding="utf-8")

        hc = FakeHc(
            terminals={"t9": {"state": "live", "turn": 1, "labels": {"pm": Path(self.repo).name, "pm.seat": "1"},
                              "status": {"state": "idle"}, "status_ms": int(time.time() * 1000) + 600_000}},
        )
        procs = FakeProcs(make_ctx(self.base).home, env={"PM_HOME": str(self.base / "ledger")})
        cfg = {"agents": {"agy": {"argv": [sys.executable, str(fake_agy)]}}}

        def make_c():
            c = make_ctx(self.base, pane="hc:t9", hc=hc, git=self.git, procs=procs, clock=SystemClock(), config=cfg, out=StdOutput())
            c.caller = Caller(c)
            return c

        c0 = make_c()
        c0.home.registrations.mkdir(parents=True, exist_ok=True)
        c0.home.registration(self.slug).write_text(json.dumps({
            "name": pm_name(self.repo), "slug": self.slug, "project": Path(self.repo).name, "repo": self.repo,
            "pane": "hc:t9", "runtime": "hc", "terminal": "t9", "agent": "agy", "seat": True,
            "agent_session": {"kind": "agy", "id": "conv-keep-42"},
        }), encoding="utf-8")

        reexec_calls: list[list[str]] = []
        with mock.patch.object(seat_mod, "SEAT_PATROL_INTERVAL", 0.05), \
                mock.patch.object(seat_mod, "SEAT_POLL", 0.02), \
                mock.patch.object(dormancy_mod, "RESUME_CONFIRM_S", 1.0), \
                mock.patch.object(dormancy_mod, "RESUME_GRACE_S", 0.1), \
                mock.patch.object(seat_mod, "reexec_seat", side_effect=lambda argv, **_: reexec_calls.append(list(argv))):
            svc1 = ManagerSessions(make_c())
            t1 = threading.Thread(
                target=lambda: svc1.seat(self.repo, ["--", sys.executable, str(fake_agy)], slug=self.slug, kind="agy", no_shell=True),
                daemon=True,
            )
            t1.start()
            self.assertTrue(_wait_for(lambda: agent_log.exists() and len(agent_log.read_text().splitlines()) == 1))
            # Trigger stable code upgrade on disk.
            procs._mark = [("pm.py", 9, 999, 9)]
            t1.join(timeout=10)
            self.assertFalse(t1.is_alive())
            self.assertEqual(len(reexec_calls), 1)
            reload_file = seat_mod.seat_reload_path(self.repo, slug=self.slug, ctx=c0)
            self.assertTrue(reload_file.is_file())

            # Update compact_tokens before "new" seat starts after execv.
            cfg["pm"] = {"compact_tokens": 135000}
            procs._mark = [("pm.py", 9, 999, 9)]
            svc2 = ManagerSessions(make_c())
            t2 = threading.Thread(
                target=lambda: svc2.seat(self.repo, ["--", sys.executable, str(fake_agy)], slug=self.slug, kind="agy", no_shell=True),
                daemon=True,
            )
            t2.start()
            self.assertTrue(_wait_for(lambda: len(agent_log.read_text().splitlines()) == 2))
            entries = [json.loads(x) for x in agent_log.read_text().splitlines()]
            self.assertEqual(entries[0]["override"], "150000")
            self.assertEqual(entries[1]["override"], "135000")
            self.assertIn("--resume", entries[1]["argv"])
            self.assertIn("conv-keep-42", entries[1]["argv"])
            # Wait for confirm_resume to complete and record a structured system event (never a PM chat bubble).
            self.assertTrue(_wait_for(
                lambda: any(
                    e.get("type") == "event"
                    and e.get("source") == "seat-reload"
                    and e.get("event") == "seat_reloaded"
                    and e.get("reason") == "code_upgrade"
                    and e.get("wake") is False
                    and e.get("notice") is True
                    and e.get("session_id") == "conv-keep-42"
                    and ("reloaded smoothly" in e["text"] or "平滑重载" in e["text"])
                    for e in Conversation(c0, self.repo, slug=self.slug).events()
                ),
                timeout=5,
            ))
            self.assertEqual(
                [e for e in Conversation(c0, self.repo, slug=self.slug).events() if e.get("type") == "pm"],
                [],
            )
            # Cleanly terminate second child so seat exits.
            os.kill(entries[1]["pid"], signal.SIGTERM)
            t2.join(timeout=10)
            self.assertFalse(t2.is_alive())

    @unittest.skipIf(osutil.WINDOWS, "POSIX real os.execv subprocess test")
    def test_real_subprocess_seat_execv_same_pid_on_disk_upgrade(self) -> None:
        """Real end-to-end POSIX `os.execv`: copy `pm.py` + `pmlib/` into a temp dir, launch a real `pm.py seat`,
        mutate a file in the temp `pmlib/`, and confirm the SAME seat PID re-execs in place, resumes `--resume`,
        and picks up updated `source_sha` + `AGY_CLI_AUTO_COMPACT_OVERRIDE`."""
        staged = self.base / "staged-scripts"
        staged.mkdir()
        shutil.copy2(SCRIPTS / "pm.py", staged / "pm.py")
        shutil.copytree(SCRIPTS / "pmlib", staged / "pmlib", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        # Speed up patrol polling inside the isolated temp copy so the subprocess test runs in ~2 seconds.
        seat_py = staged / "pmlib" / "manager" / "seat.py"
        seat_src = seat_py.read_text(encoding="utf-8")
        seat_py.write_text(
            seat_src.replace("SEAT_PATROL_INTERVAL = 30.0", "SEAT_PATROL_INTERVAL = 0.1")
                    .replace("SEAT_POLL = 0.2", "SEAT_POLL = 0.05"),
            encoding="utf-8",
        )
        dorm_py = staged / "pmlib" / "project" / "dormancy.py"
        dorm_py.write_text(
            dorm_py.read_text(encoding="utf-8")
                   .replace("RESUME_CONFIRM_S = 20.0", "RESUME_CONFIRM_S = 0.3")
                   .replace("RESUME_GRACE_S = 2.0", "RESUME_GRACE_S = 0.05"),
            encoding="utf-8",
        )

        pm_home = self.base / "execv-home"
        (pm_home / "pms").mkdir(parents=True, exist_ok=True)
        agent_log = self.base / "execv_agy.jsonl"
        fake_agy = self.base / "execv_agy.py"
        fake_agy.write_text(textwrap.dedent(f"""
            import json, os, signal, sys, time
            from pathlib import Path
            Path({str(agent_log)!r}).open("a", encoding="utf-8").write(json.dumps({{
                "pid": os.getpid(),
                "ppid": os.getppid(),
                "argv": sys.argv[1:],
                "override": os.environ.get("AGY_CLI_AUTO_COMPACT_OVERRIDE"),
            }}) + "\\n")
            stop = [False]
            signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__(0, True))
            while not stop[0]:
                time.sleep(0.05)
        """), encoding="utf-8")

        (pm_home / "config.json").write_text(json.dumps({
            "agents": {"agy": {"argv": [sys.executable, str(fake_agy)]}},
            "pm": {"compact_tokens": 150000},
        }), encoding="utf-8")
        (pm_home / "pms" / f"{self.slug}.json").write_text(json.dumps({
            "name": pm_name(self.repo), "slug": self.slug, "project": Path(self.repo).name, "repo": self.repo,
            "pane": "hc:t9", "runtime": "hc", "terminal": "t9", "agent": "agy", "seat": True,
            "agent_session": {"kind": "agy", "id": "agy-conv-99"},
        }), encoding="utf-8")

        seat_proc = subprocess.Popen(
            [sys.executable, str(staged / "pm.py"), "--home", str(pm_home), "seat",
             "--repo", self.repo, "--slug", self.slug, "--kind", "agy", "--no-shell",
             "--", sys.executable, str(fake_agy)],
            env=_clean_env(pm_home),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self.addCleanup(lambda: (seat_proc.poll() is None and (seat_proc.terminate(), seat_proc.wait(timeout=5))))

        self.assertTrue(_wait_for(lambda: agent_log.exists() and len(agent_log.read_text().splitlines()) >= 1, timeout=10))
        seat_json = pm_home / "projects" / self.slug / "seat.json"
        self.assertTrue(_wait_for(lambda: seat_json.is_file(), timeout=5))
        sha_before = json.loads(seat_json.read_text(encoding="utf-8")).get("source_sha")
        self.assertTrue(sha_before)

        # Simulate disk upgrade: update config threshold + modify a pmlib .py file on disk.
        (pm_home / "config.json").write_text(json.dumps({
            "agents": {"agy": {"argv": [sys.executable, str(fake_agy)]}},
            "pm": {"compact_tokens": 155000},
        }), encoding="utf-8")
        time.sleep(0.05)
        (staged / "pmlib" / "config.py").write_text(
            (staged / "pmlib" / "config.py").read_text(encoding="utf-8") + "\n# upgraded\n",
            encoding="utf-8",
        )

        self.assertTrue(_wait_for(lambda: len(agent_log.read_text().splitlines()) >= 2, timeout=12))
        entries = [json.loads(x) for x in agent_log.read_text().splitlines()]
        self.assertEqual(entries[0]["override"], "150000")
        self.assertEqual(entries[1]["override"], "155000")
        # Same PID across os.execv!
        self.assertEqual(entries[0]["ppid"], seat_proc.pid)
        self.assertEqual(entries[1]["ppid"], seat_proc.pid)
        self.assertIn("--resume", entries[1]["argv"])
        self.assertIn("agy-conv-99", entries[1]["argv"])

        sha_after = _wait_for(
            lambda: (json.loads(seat_json.read_text(encoding="utf-8")).get("source_sha") != sha_before)
            and json.loads(seat_json.read_text(encoding="utf-8")).get("source_sha"),
            timeout=20,  # the re-exec'd seat writes it after start-up; slow on a loaded machine
        )
        self.assertTrue(sha_after)
        self.assertNotEqual(sha_after, sha_before)

        seat_proc.terminate()
        seat_proc.wait(timeout=5)

    @unittest.skipIf(osutil.WINDOWS, "POSIX sleeping seat reexec test")
    def test_sleeping_seat_reexecs_without_waking_or_resetting_dormancy(self) -> None:
        hc = FakeHc(
            terminals={"t9": {"state": "live", "turn": 1, "labels": {"pm": Path(self.repo).name, "pm.seat": "1"},
                              "status": {"state": "idle"}}},
        )
        procs = FakeProcs(make_ctx(self.base).home, env={"PM_HOME": str(self.base / "ledger")})
        c = make_ctx(self.base, pane="hc:t9", hc=hc, git=self.git, procs=procs, clock=SystemClock(), out=StdOutput())
        c.home.registrations.mkdir(parents=True, exist_ok=True)
        c.home.registration(self.slug).write_text(json.dumps({
            "name": pm_name(self.repo), "slug": self.slug, "project": Path(self.repo).name, "repo": self.repo,
            "pane": "hc:t9", "runtime": "hc", "terminal": "t9", "agent": "agy", "seat": True,
            "agent_session": {"kind": "agy", "id": "conv-sleep-1"},
        }), encoding="utf-8")
        dorm = dormancy_mod.Dormancy(c, self.slug)
        dorm.begin_sleep(
            agent_pid=7777, kind="agy", argv=["agy"], session={"kind": "agy", "id": "conv-sleep-1"}, terminal="t9",
        )
        # Seed a reload handoff as if the seat just re-execed while sleeping.
        seat_mod.write_seat_reload(
            self.repo,
            {"mode": "sleep", "kind": "agy", "seq": 3, "terminal": "t9", "reason": "code_upgrade", "keep_dormancy": True},
            slug=self.slug,
            ctx=c,
        )
        reexec_calls: list[list[str]] = []
        with mock.patch.object(seat_mod, "SEAT_PATROL_INTERVAL", 0.05), \
                mock.patch.object(dormancy_mod, "WAKE_POLL_S", 0.02), \
                mock.patch.object(seat_mod, "reexec_seat", side_effect=lambda argv, **_: reexec_calls.append(list(argv))):
            svc = ManagerSessions(c)
            t = threading.Thread(
                target=lambda: svc.seat(self.repo, ["--", "agy"], slug=self.slug, kind="agy", no_shell=True),
                daemon=True,
            )
            t.start()
            self.assertTrue(_wait_for(lambda: (seat_mod.read_seat_state(self.repo, slug=self.slug, ctx=c) or {}).get("dormant")))
            self.assertEqual(dorm.state(), "sleeping")
            # Now trigger a disk upgrade while sleeping.
            procs._mark = [("pm.py", 5, 555, 5)]
            t.join(timeout=10)
            self.assertFalse(t.is_alive())
        self.assertEqual(len(reexec_calls), 1)
        self.assertEqual(dorm.state(), "sleeping")
        handoff = seat_mod.pop_seat_reload(self.repo, slug=self.slug, terminal="t9", ctx=c)
        self.assertIsNotNone(handoff)
        self.assertEqual(handoff["mode"], "sleep")
        self.assertTrue(handoff["keep_dormancy"])

    @unittest.skipIf(osutil.WINDOWS, "POSIX env mismatch refresh test")
    def test_env_mismatch_refreshes_agy_child_in_place_without_reexec_or_session_loss(self) -> None:
        agent_log = self.base / "env_refresh.jsonl"
        fake_agy = self.base / "env_refresh_agy.py"
        fake_agy.write_text(textwrap.dedent(f"""
            import json, os, signal, sys, time
            from pathlib import Path
            Path({str(agent_log)!r}).open("a", encoding="utf-8").write(json.dumps({{
                "pid": os.getpid(),
                "argv": sys.argv[1:],
                "override": os.environ.get("AGY_CLI_AUTO_COMPACT_OVERRIDE"),
            }}) + "\\n")
            stop = [False]
            signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__(0, True))
            while not stop[0]:
                time.sleep(0.05)
        """), encoding="utf-8")

        hc = FakeHc(
            terminals={"t9": {"state": "live", "turn": 1, "labels": {"pm": Path(self.repo).name, "pm.seat": "1"},
                              "status": {"state": "idle"}, "status_ms": int(time.time() * 1000) + 600_000}},
        )
        procs = FakeProcs(make_ctx(self.base).home, env={"PM_HOME": str(self.base / "ledger")})
        cfg: dict = {"agents": {"agy": {"argv": [sys.executable, str(fake_agy)]}}, "pm": {"compact_tokens": 150000}}
        c = make_ctx(self.base, pane="hc:t9", hc=hc, git=self.git, procs=procs, clock=SystemClock(), config=cfg, out=StdOutput())
        c.caller = Caller(c)
        c.home.registrations.mkdir(parents=True, exist_ok=True)
        c.home.registration(self.slug).write_text(json.dumps({
            "name": pm_name(self.repo), "slug": self.slug, "project": Path(self.repo).name, "repo": self.repo,
            "pane": "hc:t9", "runtime": "hc", "terminal": "t9", "agent": "agy", "seat": True,
            "agent_session": {"kind": "agy", "id": "conv-env-7"},
        }), encoding="utf-8")

        reexec_calls: list[list[str]] = []
        with mock.patch.object(seat_mod, "SEAT_PATROL_INTERVAL", 0.05), \
                mock.patch.object(seat_mod, "SEAT_POLL", 0.02), \
                mock.patch.object(dormancy_mod, "RESUME_CONFIRM_S", 1.0), \
                mock.patch.object(dormancy_mod, "RESUME_GRACE_S", 0.1), \
                mock.patch.object(seat_mod, "reexec_seat", side_effect=lambda argv, **_: reexec_calls.append(list(argv))):
            svc = ManagerSessions(c)
            t = threading.Thread(
                target=lambda: svc.seat(self.repo, ["--", sys.executable, str(fake_agy)], slug=self.slug, kind="agy", no_shell=True),
                daemon=True,
            )
            t.start()
            self.assertTrue(_wait_for(lambda: agent_log.exists() and len(agent_log.read_text().splitlines()) == 1))
            first = json.loads(agent_log.read_text().splitlines()[0])
            self.assertEqual(first["override"], "150000")
            # Simulate process env missing AGY_CLI_AUTO_COMPACT_OVERRIDE while config expects 125000.
            cfg["pm"]["compact_tokens"] = 125000
            c.home.config.write_text(json.dumps(cfg), encoding="utf-8")
            procs.pid_envs[first["pid"]] = {"PATH": "/usr/bin"}
            self.assertTrue(_wait_for(lambda: len(agent_log.read_text().splitlines()) == 2, timeout=10))
            second = json.loads(agent_log.read_text().splitlines()[1])
            self.assertEqual(second["override"], "125000")
            self.assertIn("--resume", second["argv"])
            self.assertIn("conv-env-7", second["argv"])
            self.assertEqual(reexec_calls, [])  # In-process refresh, no reexec needed when code matches!
            self.assertTrue(_wait_for(
                lambda: any(
                    e.get("type") == "event"
                    and e.get("source") == "seat-reload"
                    and e.get("event") == "seat_reloaded"
                    and e.get("wake") is False
                    and e.get("notice") is True
                    and e.get("session_id") == "conv-env-7"
                    and ("reloaded smoothly" in e["text"] or "平滑重载" in e["text"])
                    for e in Conversation(c, self.repo, slug=self.slug).events()
                ),
                timeout=5,
            ))
            self.assertEqual(
                [e for e in Conversation(c, self.repo, slug=self.slug).events() if e.get("type") == "pm"],
                [],
            )
            os.kill(second["pid"], signal.SIGTERM)
            t.join(timeout=10)
            self.assertFalse(t.is_alive())

    @unittest.skipIf(osutil.WINDOWS, "POSIX execv failure backoff regression")
    def test_reexec_failure_backs_off_without_infinite_restart_loop(self) -> None:
        # Astra review finding #3 / conditions.py:retry(): permanent execv failure must not restart children in a loop.
        log = self.base / "retry_launches.jsonl"
        agent = self.base / "retry_agent.py"
        agent.write_text(textwrap.dedent("""
            import json, os, signal, sys, time
            from pathlib import Path
            with Path(sys.argv[1]).open("a", encoding="utf-8") as f:
                f.write(json.dumps([os.getpid(), sys.argv[2:]]) + "\\n")
            stop = [False]
            signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__(0, True))
            while not stop[0]:
                time.sleep(0.05)
        """), encoding="utf-8")
        hc = FakeHc(terminals={"t9": {
            "state": "live", "turn": 1, "status": {"state": "idle"},
            "status_ms": int(time.time() * 1000) + 600_000,
            "labels": {"pm": Path(self.repo).name, "pm.seat": "1"},
        }})
        procs = FakeProcs(make_ctx(self.base).home, env={"PM_HOME": str(self.base / "ledger")})
        cfg = {"agents": {"agy": {"argv": [sys.executable, str(agent), str(log)]}}}
        ctx = make_ctx(self.base, pane="hc:t9", hc=hc, git=self.git, procs=procs, clock=SystemClock(), config=cfg, out=StdOutput())
        ctx.caller = Caller(ctx)
        ctx.home.registrations.mkdir(parents=True, exist_ok=True)
        ctx.home.registration(self.slug).write_text(json.dumps({
            "name": pm_name(self.repo), "slug": self.slug, "project": Path(self.repo).name, "repo": self.repo,
            "pane": "hc:t9", "runtime": "hc", "terminal": "t9", "agent": "agy", "seat": True,
            "agent_session": {"kind": "agy", "id": "session-retry-1"},
        }), encoding="utf-8")

        with mock.patch.object(seat_mod, "SEAT_PATROL_INTERVAL", 0.05), \
                mock.patch.object(seat_mod, "SEAT_POLL", 0.02), \
                mock.patch.object(dormancy_mod, "RESUME_GRACE_S", 0.02), \
                mock.patch.object(dormancy_mod, "RESUME_CONFIRM_S", 0.3), \
                mock.patch.object(seat_mod, "reexec_seat", side_effect=OSError("cannot exec launcher")) as failing:
            svc = ManagerSessions(ctx)
            th = threading.Thread(
                target=lambda: svc.seat(self.repo, ["--", sys.executable, str(agent), str(log)], slug=self.slug, kind="agy", no_shell=True),
                daemon=True,
            )
            th.start()
            try:
                self.assertTrue(_wait_for(lambda: log.exists() and len(log.read_text().splitlines()) >= 1, timeout=6))
                procs._mark = [("pm.py", 8, 300, 40)]
                self.assertTrue(_wait_for(lambda: len(log.read_text().splitlines()) >= 2, timeout=8))
                # Wait across multiple patrol cycles: must NEVER restart a 3rd child or call reexec_seat again!
                time.sleep(0.6)
                self.assertEqual(failing.call_count, 1)
                self.assertEqual(len(log.read_text().splitlines()), 2)
            finally:
                rec = seat_mod.read_seat_state(self.repo, slug=self.slug, ctx=ctx)
                if rec.get("agent_pid"):
                    with contextlib.suppress(OSError):
                        os.kill(rec["agent_pid"], signal.SIGTERM)
                th.join(timeout=6)
                self.assertFalse(th.is_alive())

    def test_windows_precheck_blocks_reexec_without_stopping_child(self) -> None:
        hc = FakeHc(terminals={"t7": {"state": "live", "turn": 2, "status": {"state": "idle"},
                                      "labels": {"pm": Path(self.repo).name, "pm.seat": "1"}}}, clock=self.clock)
        procs = FakeProcs(make_ctx(self.base).home, env={"PM_HOME": str(self.base / "ledger")})
        ctx = make_ctx(self.base, pane="hc:t7", hc=hc, git=self.git, procs=procs, clock=self.clock)
        ctx.home.registrations.mkdir(parents=True, exist_ok=True)
        ctx.home.registration(self.slug).write_text(json.dumps({
            "name": pm_name(self.repo), "slug": self.slug, "project": Path(self.repo).name, "repo": self.repo,
            "pane": "hc:t7", "runtime": "hc", "terminal": "t7", "agent": "agy", "seat": True,
            "agent_session": {"kind": "agy", "id": "conv-win-1"},
        }), encoding="utf-8")
        dorm = dormancy_mod.Dormancy(ctx, self.slug)
        rotation = Rotation(ctx, self.slug, self.repo)
        patrol = seat_mod.SeatPatrol(ctx, self.repo, self.slug)
        procs._mark = [("pm.py", 9, 900, 9)]
        with mock.patch.object(osutil, "WINDOWS", True):
            self.assertFalse(seat_mod.can_reexec_seat(ctx))
            for _ in range(4):
                self.assertIsNone(patrol.check_smooth_reload(5000, "agy", ["agy"], term="t7", managed=False, rotation=rotation, dorm=dorm))

    @unittest.skipIf(osutil.WINDOWS or seat_mod.termios is None, "POSIX PTY termios restore across os.execv")
    def test_pty_termios_restored_before_real_os_execv(self) -> None:
        # Astra review finding #4 / pty_repro.py: child puts PTY into raw mode (clearing ECHO|ICANON);
        # after same-PID os.execv, resumed child MUST see cooked ECHO|ICANON restored!
        import fcntl
        import pty
        import termios

        staged = self.base / "pty-stage"
        staged.mkdir()
        shutil.copy2(SCRIPTS / "pm.py", staged / "pm.py")
        shutil.copytree(SCRIPTS / "pmlib", staged / "pmlib", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        seat_py = staged / "pmlib" / "manager" / "seat.py"
        seat_py.write_text(
            seat_py.read_text(encoding="utf-8")
                   .replace("SEAT_PATROL_INTERVAL = 30.0", "SEAT_PATROL_INTERVAL = 0.1")
                   .replace("SEAT_POLL = 0.2", "SEAT_POLL = 0.04"),
            encoding="utf-8",
        )
        dorm_py = staged / "pmlib" / "project" / "dormancy.py"
        dorm_py.write_text(
            dorm_py.read_text(encoding="utf-8").replace("RESUME_CONFIRM_S = 20.0", "RESUME_CONFIRM_S = 0.3"),
            encoding="utf-8",
        )

        pm_home = self.base / "pty-ledger"
        (pm_home / "pms").mkdir(parents=True, exist_ok=True)
        agent_log = self.base / "pty_agent.jsonl"
        gate = self.base / "pty_exit"
        fake_agy = self.base / "pty_agy.py"
        fake_agy.write_text(textwrap.dedent("""
            import json, os, sys, termios, time, tty
            from pathlib import Path
            log = Path(sys.argv[1])
            flags = termios.tcgetattr(0)[3] & (termios.ECHO | termios.ICANON)
            with log.open("a", encoding="utf-8") as f:
                f.write(json.dumps([os.getppid(), flags, sys.argv[3:]]) + "\\n")
            if "--resume" not in sys.argv:
                tty.setraw(0, termios.TCSANOW)
            while not Path(sys.argv[2]).exists():
                time.sleep(0.04)
        """), encoding="utf-8")
        argv = [sys.executable, str(fake_agy), str(agent_log), str(gate)]
        (pm_home / "config.json").write_text(json.dumps({"agents": {"agy": {"argv": argv}}}), encoding="utf-8")
        (pm_home / "pms" / f"{self.slug}.json").write_text(json.dumps({
            "name": pm_name(self.repo), "slug": self.slug, "project": Path(self.repo).name, "repo": self.repo,
            "runtime": "hc", "terminal": "t9", "pane": "hc:t9", "agent": "agy", "seat": True,
            "agent_session": {"kind": "agy", "id": "pty-sess-1"},
        }), encoding="utf-8")

        master, slave = pty.openpty()
        def _drain():
            try:
                while os.read(master, 4096):
                    pass
            except OSError:
                pass
        threading.Thread(target=_drain, daemon=True).start()
        mask = termios.ICANON | termios.ECHO
        attrs = termios.tcgetattr(slave)
        attrs[3] |= mask
        termios.tcsetattr(slave, termios.TCSANOW, attrs)

        def _ctty():
            os.setsid()
            fcntl.ioctl(0, termios.TIOCSCTTY, 0)

        proc = subprocess.Popen(
            [sys.executable, str(staged / "pm.py"), "--home", str(pm_home), "seat",
             "--repo", self.repo, "--slug", self.slug, "--kind", "agy", "--no-shell", "--", *argv],
            env=_clean_env(pm_home),
            stdin=slave, stdout=slave, stderr=subprocess.DEVNULL,
            preexec_fn=_ctty,
        )
        try:
            self.assertTrue(_wait_for(lambda: agent_log.exists() and (termios.tcgetattr(slave)[3] & mask) == 0, timeout=10))
            req_path = pm_home / "projects" / self.slug / "seat-reload.request"
            req_path.write_text(json.dumps({"created_ts": time.time(), "reexec": True, "reason": "pty test"}), encoding="utf-8")
            self.assertTrue(_wait_for(lambda: len(agent_log.read_text().splitlines()) >= 2, timeout=12))
            flags_during_resume = termios.tcgetattr(slave)[3] & mask
            gate.touch()
            proc.wait(timeout=10)
            rows = [json.loads(line) for line in agent_log.read_text().splitlines()]
            self.assertEqual(rows[0][0], proc.pid)
            self.assertEqual(rows[1][0], proc.pid)
            self.assertEqual(rows[1][2], ["--resume", "pty-sess-1"])
            self.assertEqual(rows[1][1], mask)
            self.assertEqual(flags_during_resume, mask)
        finally:
            gate.touch()
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=8)
            os.close(master)
            os.close(slave)

    @unittest.skipIf(osutil.WINDOWS, "POSIX legacy seat one-shot upgrade test")
    def test_seat_upgrade_cli_replaces_legacy_seat_and_resumes_session_with_new_env(self) -> None:
        # Astra review finding #1 / legacy.py: an old seat without `source_sha` ignores `seat-reload.request`;
        # `pm.py seat upgrade --project <slug>` cleanly terminates the legacy seat, launches a new seat in
        # the same Herdr space resuming `--resume <session_id>`, and injects AGY_CLI_AUTO_COMPACT_OVERRIDE=150000.
        base_home = self.base / "legacy-up-home"
        pm_home = base_home / "ledger"
        proj_dir = pm_home / "projects" / self.slug
        proj_dir.mkdir(parents=True, exist_ok=True)
        (pm_home / "pms").mkdir(parents=True, exist_ok=True)
        agent_log = self.base / "legacy_upgrade_agents.jsonl"
        fake_agy = self.base / "legacy_upgrade_agy.py"
        fake_agy.write_text(textwrap.dedent(f"""
            import json, os, signal, sys, time
            from pathlib import Path
            with Path({str(agent_log)!r}).open("a", encoding="utf-8") as f:
                f.write(json.dumps({{
                    "pid": os.getpid(),
                    "ppid": os.getppid(),
                    "argv": sys.argv[1:],
                    "override": os.environ.get("AGY_CLI_AUTO_COMPACT_OVERRIDE"),
                }}) + "\\n")
            stop = [False]
            signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__(0, True))
            while not stop[0]:
                time.sleep(0.05)
        """), encoding="utf-8")
        (pm_home / "config.json").write_text(json.dumps({
            "agents": {"agy": {"argv": [sys.executable, str(fake_agy)]}},
        }), encoding="utf-8")

        # Start a real legacy-style seat subprocess (holding seat.lock, writing seat.json WITHOUT source_sha
        # and spawning an agy child WITHOUT AGY_CLI_AUTO_COMPACT_OVERRIDE).
        legacy_seat_py = self.base / "legacy_seat_runner.py"
        legacy_seat_py.write_text(textwrap.dedent(f"""
            import fcntl, json, os, signal, subprocess, sys, time
            from pathlib import Path
            proj = Path({str(proj_dir)!r})
            lock_f = open(proj / "seat.lock", "a+")
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            env = {{k: v for k, v in os.environ.items() if k != "AGY_CLI_AUTO_COMPACT_OVERRIDE"}}
            child = subprocess.Popen([sys.executable, {str(fake_agy)!r}], env=env, stdin=subprocess.DEVNULL, start_new_session=True)
            (proj / "seat.json").write_text(json.dumps({{
                "pid": os.getpid(),
                "terminal": "t_old",
                "agent_pid": child.pid,
                "kind": "agy",
                "argv": [{str(sys.executable)!r}, {str(fake_agy)!r}],
                "foreground_host": False,
            }}), encoding="utf-8")
            stopping = [False]
            def _stop(signum, _frame):
                stopping[0] = True
                try:
                    os.killpg(child.pid, signum)
                except OSError:
                    pass
            signal.signal(signal.SIGTERM, _stop)
            while child.poll() is None and not stopping[0]:
                time.sleep(0.05)
            child.wait(timeout=5)
            (proj / "seat.json").unlink(missing_ok=True)
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)
            lock_f.close()
        """), encoding="utf-8")

        legacy_proc = subprocess.Popen(
            [sys.executable, str(legacy_seat_py)],
            env=_clean_env(pm_home),
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        def _cleanup_legacy():
            if legacy_proc.poll() is None:
                with contextlib.suppress(OSError):
                    legacy_proc.terminate()
                with contextlib.suppress(subprocess.TimeoutExpired, OSError):
                    legacy_proc.wait(timeout=5)
            with contextlib.suppress(OSError):
                legacy_proc.wait(timeout=1)
        self.addCleanup(_cleanup_legacy)
        self.assertTrue(_wait_for(lambda: agent_log.exists() and len(agent_log.read_text().splitlines()) == 1, timeout=8))
        self.assertTrue(_wait_for(lambda: (proj_dir / "seat.json").is_file(), timeout=5))

        new_seat_procs: list[subprocess.Popen] = []
        def _cleanup_new_seats():
            for p in new_seat_procs:
                if p.poll() is None:
                    with contextlib.suppress(OSError):
                        p.terminate()
                    with contextlib.suppress(subprocess.TimeoutExpired, OSError):
                        p.wait(timeout=5)
                if p.poll() is None:
                    with contextlib.suppress(OSError):
                        p.kill()
                    with contextlib.suppress(subprocess.TimeoutExpired, OSError):
                        p.wait(timeout=2)
        self.addCleanup(_cleanup_new_seats)

        class _LaunchingFakeHc(FakeHc):
            def run(self, argv, **kw):
                res = super().run(argv, **kw)
                addr = res["address"]
                # Actually spawn the new `pm.py seat` command so we verify end-to-end resume & env injection!
                p = subprocess.Popen(
                    list(argv),
                    cwd=kw.get("cwd") or None,
                    env=_clean_env(pm_home),
                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
                new_seat_procs.append(p)
                self.terminals[addr]["pid"] = p.pid
                return res

        hc = _LaunchingFakeHc(
            terminals={
                "t_old": {
                    "state": "live", "turn": 3, "status": {"state": "idle"},
                    "labels": {"pm": Path(self.repo).name, "pm.seat": "1", "herdr.space": "sp-dudu"},
                    "pid": legacy_proc.pid,
                }
            },
            app_available=False,
        )
        ctx = make_ctx(
            base_home,
            pane="",
            hc=hc,
            tui=FakeTui(agents=[]),
            git=self.git,
            procs=procs_mod.Processes(make_ctx(base_home).home, env=_clean_env(pm_home)),
            clock=SystemClock(),
            out=StdOutput(),
        )
        ctx.home.registrations.mkdir(parents=True, exist_ok=True)
        ctx.home.registration(self.slug).write_text(json.dumps({
            "name": pm_name(self.repo), "slug": self.slug, "project": Path(self.repo).name, "repo": self.repo,
            "pane": "hc:t_old", "runtime": "hc", "terminal": "t_old", "agent": "agy", "seat": True,
            "space_id": "sp-dudu",
            "agent_session": {"kind": "agy", "id": "old-conv-777"},
        }), encoding="utf-8")

        # Run via real CLI parser: `pm.py seat upgrade --project <slug> --json`
        parsed = cli_mod.build_parser().parse_args(["seat", "upgrade", "--project", self.slug, "--json"])
        out_lines: list[str] = []
        with mock.patch.object(ctx.procs, "spawn_pm", return_value=None), \
                mock.patch.object(ctx.out, "line", side_effect=out_lines.append):
            manager_cmds.cmd_seat(parsed, ctx=ctx)
        payload = json.loads("\n".join(out_lines))
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["mode"], "replaced_legacy_seat")
        self.assertEqual(payload["previous_terminal"], "t_old")
        self.assertNotEqual(payload["terminal"], "t_old")
        self.assertEqual(payload["session_id"], "old-conv-777")

        # Legacy seat process must be cleanly exited; new seat must spawn resumed agy with 150000 override.
        self.assertIsNotNone(_wait_for(lambda: legacy_proc.poll() is not None, timeout=5))
        self.assertTrue(_wait_for(lambda: len(agent_log.read_text().splitlines()) >= 2, timeout=10))
        entries = [json.loads(line) for line in agent_log.read_text().splitlines()]
        self.assertIsNone(entries[0]["override"])
        self.assertEqual(entries[1]["override"], "150000")
        self.assertIn("--resume", entries[1]["argv"])
        self.assertIn("old-conv-777", entries[1]["argv"])
        self.assertNotEqual(entries[1]["ppid"], legacy_proc.pid)

        # Registration points to the new terminal AND preserved agent_session.
        new_reg = ctx.store.registration(self.slug)
        self.assertEqual(new_reg["terminal"], payload["terminal"])
        self.assertEqual(new_reg["agent_session"], {"kind": "agy", "id": "old-conv-777"})

        # Wait for new seat.json with current source_sha, then verify `seat reload` queues in-place reload!
        self.assertTrue(_wait_for(lambda: (proj_dir / "seat.json").is_file() and json.loads((proj_dir / "seat.json").read_text()).get("source_sha"), timeout=5))
        parsed_noop = cli_mod.build_parser().parse_args(["seat", "upgrade", "--project", self.slug, "--json"])
        noop_lines: list[str] = []
        with mock.patch.object(ctx.out, "line", side_effect=noop_lines.append):
            manager_cmds.cmd_seat(parsed_noop, ctx=ctx)
        self.assertEqual(json.loads("\n".join(noop_lines))["mode"], "noop")

        parsed_reload = cli_mod.build_parser().parse_args(["seat", "reload", "--project", self.slug, "--json"])
        rel_lines: list[str] = []
        with mock.patch.object(ctx.out, "line", side_effect=rel_lines.append):
            manager_cmds.cmd_seat(parsed_reload, ctx=ctx)
        self.assertEqual(json.loads("\n".join(rel_lines))["mode"], "requested_reload")

    def test_upgrade_seat_never_signals_stale_unlocked_pid(self) -> None:
        """Astra review finding #1 (`probes.py:stale`): a stale `seat.json` PID that no longer holds
        `seat.lock` MUST NEVER receive SIGTERM (prevents PID-reuse false kills)."""
        hc = FakeHc(
            terminals={
                "t7": {
                    "state": "exited",
                    "turn": 2,
                    "status": {"state": "idle"},
                    "labels": {"pm": Path(self.repo).name, "pm.seat": "1"},
                }
            },
            app_available=False,
        )
        procs = FakeProcs(make_ctx(self.base).home, env={"PM_HOME": str(self.base / "ledger")})
        ctx = make_ctx(self.base, pane="", hc=hc, tui=FakeTui(agents=[]), git=self.git, procs=procs, clock=self.clock, out=StdOutput())
        ctx.home.registrations.mkdir(parents=True, exist_ok=True)
        ctx.home.registration(self.slug).write_text(json.dumps({
            "name": pm_name(self.repo), "slug": self.slug, "project": Path(self.repo).name, "repo": self.repo,
            "pane": "hc:t7", "runtime": "hc", "terminal": "t7", "agent": "agy", "seat": True,
            "agent_session": {"kind": "agy", "id": "conv-stale-1"},
        }), encoding="utf-8")
        pf = ctx.home.project(self.slug)
        pf.ensure()
        pf.seat_state.write_text(json.dumps({"pid": 999998, "agent_pid": 999999, "kind": "agy", "terminal": "t7"}), encoding="utf-8")
        self.assertFalse(seat_mod.seat_running(self.repo, slug=self.slug, ctx=ctx))

        signalled: list[tuple[int, int]] = []
        with mock.patch("os.kill", side_effect=lambda pid, sig: signalled.append((pid, sig))):
            res = ManagerSessions(ctx).upgrade_seat(self.repo, slug=self.slug)
        self.assertEqual(res.mode, "replaced_legacy_seat")
        self.assertEqual(signalled, [])
        self.assertEqual(procs.terminated_pids, [])
        self.assertEqual(procs.terminated_calls, [])

    def test_self_upgrade_during_working_turn_waits_for_idle_then_replaces(self) -> None:
        """Astra review finding #2 (`probes.py:self_upgrade`): self-upgrade spawned from a working legacy PM
        must carry `--wait-idle` and wait boundedly until the current turn transitions to idle/done."""
        hc = FakeHc(
            terminals={
                "t7": {
                    "state": "live",
                    "turn": 3,
                    "status": {"state": "working"},
                    "labels": {"pm": Path(self.repo).name, "pm.seat": "1"},
                }
            },
            app_available=False,
        )
        procs = FakeProcs(make_ctx(self.base).home, env={"PM_HOME": str(self.base / "ledger")})
        self_ctx = make_ctx(
            self.base, pane="hc:t7", hc=hc, tui=FakeTui(agents=[]), git=self.git, procs=procs, clock=self.clock, out=StdOutput(),
        )
        self_ctx.home.registrations.mkdir(parents=True, exist_ok=True)
        self_ctx.home.registration(self.slug).write_text(json.dumps({
            "name": pm_name(self.repo), "slug": self.slug, "project": Path(self.repo).name, "repo": self.repo,
            "pane": "hc:t7", "runtime": "hc", "terminal": "t7", "agent": "agy", "seat": True,
            "agent_session": {"kind": "agy", "id": "conv-self-wait"},
        }), encoding="utf-8")

        res = ManagerSessions(self_ctx).upgrade_seat(self.repo, slug=self.slug)
        self.assertEqual(res.mode, "scheduled_legacy_replace")
        spawn = procs.spawned[-1]
        self.assertIn("--wait-idle", spawn["args"])

        # Detached external process runs while PM is initially still working, then flips to idle on 2nd sleep!
        sleep_ticks = [0]
        real_sleep = self.clock.sleep

        def _flip_idle_on_second_sleep(sec: float) -> None:
            real_sleep(sec)
            sleep_ticks[0] += 1
            if sleep_ticks[0] >= 2:
                hc.terminals["t7"]["status"] = {"state": "idle"}

        ext_clock = FakeClock(datetime.datetime(2026, 12, 5, 11, 5, 0))
        ext_clock_sleep = ext_clock.sleep

        def _ext_sleep(sec: float) -> None:
            ext_clock_sleep(sec)
            sleep_ticks[0] += 1
            if sleep_ticks[0] >= 2:
                hc.terminals["t7"]["status"] = {"state": "idle"}

        ext_ctx = make_ctx(
            self.base, pane="", env=spawn["env"], hc=hc, tui=FakeTui(agents=[]), git=self.git,
            procs=FakeProcs(make_ctx(self.base).home, env=spawn["env"]), clock=ext_clock, out=StdOutput(),
        )
        parsed = cli_mod.build_parser().parse_args(spawn["args"])
        out_lines: list[str] = []
        with mock.patch.object(ext_clock, "sleep", side_effect=_ext_sleep), \
                mock.patch.object(ext_ctx.out, "line", side_effect=out_lines.append):
            manager_cmds.cmd_seat(parsed, ctx=ext_ctx)
        self.assertGreaterEqual(sleep_ticks[0], 2)
        new_reg = ext_ctx.store.registration(self.slug)
        self.assertNotEqual(new_reg["terminal"], "t7")
        self.assertEqual(new_reg["agent_session"], {"kind": "agy", "id": "conv-self-wait"})

        # Also verify bounded timeout: if terminal stays working past `--wait-idle 2`, it refuses cleanly.
        hc.terminals[new_reg["terminal"]]["status"] = {"state": "working"}
        parsed_short = cli_mod.build_parser().parse_args(["seat", "upgrade", "--project", self.slug, "--wait-idle", "1"])
        with self.assertRaises(SystemExit) as cm:
            manager_cmds.cmd_seat(parsed_short, ctx=ext_ctx)
        self.assertNotEqual(cm.exception.code, 0)

    @unittest.skipIf(osutil.WINDOWS, "POSIX real resumed seat crash detection test")
    def test_upgrade_seat_detects_immediate_resume_crash_and_refuses(self) -> None:
        """Astra review finding #3 (`resume_failure.py`): if the newly launched resumed seat exits immediately
        (e.g. non-zero exit code 17), `upgrade_seat` MUST NOT report success or point registration at the dead terminal."""
        base_home = self.base / "crash-upgrade-home"
        pm_home = base_home / "ledger"
        proj_dir = pm_home / "projects" / self.slug
        proj_dir.mkdir(parents=True, exist_ok=True)
        fake_agy = self.base / "crashing_agy.py"
        fake_agy.write_text(textwrap.dedent("""
            import signal, sys, time
            if "--resume" in sys.argv[1:]:
                sys.exit(17)
            stop = [False]
            signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__(0, True))
            while not stop[0]:
                time.sleep(0.05)
        """), encoding="utf-8")
        (pm_home / "config.json").write_text(json.dumps({
            "agents": {"agy": {"argv": [sys.executable, str(fake_agy)]}},
        }), encoding="utf-8")

        legacy_seat_py = self.base / "legacy_seat_crash.py"
        legacy_seat_py.write_text(textwrap.dedent(f"""
            import fcntl, json, os, signal, subprocess, sys, time
            from pathlib import Path
            proj = Path({str(proj_dir)!r})
            lock_f = open(proj / "seat.lock", "a+")
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            child = subprocess.Popen([sys.executable, {str(fake_agy)!r}], stdin=subprocess.DEVNULL, start_new_session=True)
            (proj / "seat.json").write_text(json.dumps({{
                "pid": os.getpid(),
                "terminal": "t_old",
                "agent_pid": child.pid,
                "kind": "agy",
                "argv": [{str(sys.executable)!r}, {str(fake_agy)!r}],
                "foreground_host": False,
            }}), encoding="utf-8")
            stopping = [False]
            def _stop(signum, _frame):
                stopping[0] = True
                try:
                    os.killpg(child.pid, signum)
                except OSError:
                    pass
            signal.signal(signal.SIGTERM, _stop)
            while child.poll() is None and not stopping[0]:
                time.sleep(0.05)
            child.wait(timeout=5)
            (proj / "seat.json").unlink(missing_ok=True)
            fcntl.flock(lock_f.fileno(), fcntl.LOCK_UN)
            lock_f.close()
        """), encoding="utf-8")

        legacy_proc = subprocess.Popen(
            [sys.executable, str(legacy_seat_py)],
            env=_clean_env(pm_home),
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        def _cleanup_legacy():
            if legacy_proc.poll() is None:
                with contextlib.suppress(OSError):
                    legacy_proc.terminate()
                with contextlib.suppress(subprocess.TimeoutExpired, OSError):
                    legacy_proc.wait(timeout=5)
            with contextlib.suppress(OSError):
                legacy_proc.wait(timeout=1)
        self.addCleanup(_cleanup_legacy)
        self.assertTrue(_wait_for(lambda: (proj_dir / "seat.json").is_file(), timeout=5))

        new_seat_procs: list[subprocess.Popen] = []
        def _cleanup_new():
            for p in new_seat_procs:
                if p.poll() is None:
                    with contextlib.suppress(OSError):
                        p.terminate()
                with contextlib.suppress(subprocess.TimeoutExpired, OSError):
                    p.wait(timeout=5)
        self.addCleanup(_cleanup_new)

        class _LaunchingFakeHc(FakeHc):
            def run(self, argv, **kw):
                res = super().run(argv, **kw)
                addr = res["address"]
                p = subprocess.Popen(
                    list(argv),
                    cwd=kw.get("cwd") or None,
                    env=_clean_env(pm_home),
                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
                new_seat_procs.append(p)
                self.terminals[addr]["pid"] = p.pid
                return res

        hc = _LaunchingFakeHc(
            terminals={
                "t_old": {
                    "state": "live", "turn": 2, "status": {"state": "idle"},
                    "labels": {"pm": Path(self.repo).name, "pm.seat": "1"},
                    "pid": legacy_proc.pid,
                }
            },
            app_available=False,
        )
        ctx = make_ctx(
            base_home,
            pane="",
            hc=hc,
            tui=FakeTui(agents=[]),
            git=self.git,
            procs=procs_mod.Processes(make_ctx(base_home).home, env=_clean_env(pm_home)),
            clock=SystemClock(),
            out=StdOutput(),
        )
        ctx.home.registrations.mkdir(parents=True, exist_ok=True)
        ctx.home.registration(self.slug).write_text(json.dumps({
            "name": pm_name(self.repo), "slug": self.slug, "project": Path(self.repo).name, "repo": self.repo,
            "pane": "hc:t_old", "runtime": "hc", "terminal": "t_old", "agent": "agy", "seat": True,
            "agent_session": {"kind": "agy", "id": "broken-conv-17"},
        }), encoding="utf-8")

        with mock.patch.object(ctx.procs, "spawn_pm", return_value=None), \
                self.assertRaises(Refused) as cm:
            ManagerSessions(ctx).upgrade_seat(self.repo, slug=self.slug)
        self.assertIn("exited", str(cm.exception).lower())
        self.assertEqual(len(new_seat_procs), 1)
        self.assertIsNotNone(_wait_for(lambda: new_seat_procs[0].poll() is not None, timeout=5))
        self.assertEqual(new_seat_procs[0].returncode, 17)
        # Registration MUST NOT have been pointed to the dead new terminal!
        reg_after = ctx.store.registration(self.slug)
        self.assertEqual(reg_after["terminal"], "t_old")

    def test_upgrade_seat_falls_back_to_agy_transcript_and_backfills_agent_session(self) -> None:
        """#701: when pms/<slug>.json has agent_session=None, seat upgrade & patrol safely fall back to agy-transcript.json."""
        cid = "b731c8fe-b8f5-47a1-8483-d7d89928f536"
        hc = FakeHc(
            terminals={
                "t_agy": {
                    "state": "live", "turn": 2, "status": {"state": "idle"},
                    "labels": {"pm": Path(self.repo).name, "pm.seat": "1"},
                    "pid": os.getpid(),
                },
            },
            clock=self.clock,
            app_available=False,
        )
        procs = FakeProcs(make_ctx(self.base).home, env={"PM_HOME": str(self.base / "ledger")})
        ctx = make_ctx(
            self.base, pane="", hc=hc, tui=FakeTui(agents=[]), git=self.git, procs=procs, clock=self.clock,
        )
        ctx.home.registrations.mkdir(parents=True, exist_ok=True)
        reg = {
            "name": pm_name(self.repo), "slug": self.slug, "project": Path(self.repo).name, "repo": self.repo,
            "pane": "hc:t_agy", "runtime": "hc", "terminal": "t_agy", "agent": "agy", "seat": True,
            "claimed": "2026-12-05 11:00", "rotations": 3,
            "agent_session": None,
        }
        ctx.home.registration(self.slug).write_text(json.dumps(reg), encoding="utf-8")

        tp = ctx.agents.agy_dir / "brain" / cid / ".system_generated" / "logs" / "transcript_full.jsonl"
        tp.parent.mkdir(parents=True, exist_ok=True)
        tp.write_text('{"type":"USER_INPUT","content":"hi"}\n', encoding="utf-8")

        proj_dir = ctx.home.project(self.slug)
        proj_dir.ensure()
        proj_dir.agy_transcript.write_text(json.dumps({
            "version": 2,
            "session": {"id": cid, "pane": "hc:t_agy", "claimed": "2026-12-05 11:00", "rotations": 3},
            "retired": [],
            "cursors": {cid: {"path": str(tp), "offset": 10}},
        }), encoding="utf-8")

        # 1) Modern seat (has source_sha + live lock): upgrade_seat backfills agent_session and queues reload with cid.
        proj_dir.seat_state.write_text(json.dumps({
            "pid": os.getpid(), "terminal": "t_agy", "agent_pid": os.getpid(),
            "kind": "agy", "argv": ["agy"], "source_sha": "old-sha",
        }), encoding="utf-8")
        with mock.patch("pmlib.manager.service.seat_running", return_value=True):
            res_mod = ManagerSessions(ctx).upgrade_seat(self.repo, slug=self.slug, force=True)
        self.assertEqual(res_mod.mode, "requested_reload")
        self.assertEqual(res_mod.session_id, cid)
        self.assertEqual(
            ctx.store.registration(self.slug).get("agent_session"),
            {"kind": "agy", "id": cid, "path": str(tp)},
        )

        # 2) Legacy seat (no source_sha) with agent_session=None: replaces seat using --resume <cid> & persists session.
        ctx.home.registration(self.slug).write_text(json.dumps(reg), encoding="utf-8")
        proj_dir.seat_state.write_text(json.dumps({
            "pid": 999999, "terminal": "t_agy", "agent_pid": 999998,
            "kind": "agy", "argv": ["agy"],
        }), encoding="utf-8")
        with mock.patch("pmlib.manager.service.seat_running", return_value=False), \
                mock.patch.object(ManagerSessions, "_confirm_upgraded_seat_live", return_value=(True, "ready")), \
                mock.patch("pmlib.events.deliver.Delivery.ensure_running"):
            res_leg = ManagerSessions(ctx).upgrade_seat(self.repo, slug=self.slug)
        self.assertEqual(res_leg.mode, "replaced_legacy_seat")
        self.assertEqual(res_leg.session_id, cid)
        launched_argv = hc.terminals[res_leg.terminal]["argv"]
        self.assertIn("--resume", launched_argv)
        self.assertIn(cid, launched_argv)
        saved_after = ctx.store.registration(self.slug)
        self.assertEqual(saved_after.get("agent_session"), {"kind": "agy", "id": cid, "path": str(tp)})

    def test_code_upgrade_smooth_reload_records_lightweight_system_event_not_pm_bubble(self) -> None:
        """Smooth `code_upgrade` resume records a non-waking `type='event'` system notice instead of a `type='pm'`
        reply bubble, so chat streams do not render a PM assistant bubble and deliverer does not wake on it."""
        from pmlib.messaging.router import is_news

        hc = FakeHc(
            terminals={
                "t9": {
                    "state": "live", "turn": 1, "status": {"state": "idle"},
                    "labels": {"pm": Path(self.repo).name, "pm.seat": "1"},
                }
            },
            clock=self.clock,
            app_available=False,
        )
        ctx = make_ctx(
            self.base, pane="hc:t9", hc=hc, tui=FakeTui(agents=[]), git=self.git,
            procs=FakeProcs(make_ctx(self.base).home), clock=self.clock,
        )
        ctx.home.registrations.mkdir(parents=True, exist_ok=True)
        ctx.home.registration(self.slug).write_text(json.dumps({
            "name": pm_name(self.repo), "slug": self.slug, "project": Path(self.repo).name, "repo": self.repo,
            "pane": "hc:t9", "runtime": "hc", "terminal": "t9", "agent": "claude", "seat": True,
        }), encoding="utf-8")

        conv = Conversation(ctx, self.repo, slug=self.slug)
        conv.record("user", text="请帮我看下状态")

        seat_mod.write_seat_reload(
            self.repo,
            {
                "mode": "resume",
                "seq": 2,
                "terminal": "t9",
                "reason": "code_upgrade",
                "spec": {
                    "argv": ["claude", "--resume", "sess-upgrade-1"],
                    "kind": "claude",
                    "prompt": "",
                    "rotated_in": False,
                    "is_fallback": False,
                    "resume_of": "sess-upgrade-1",
                    "reloaded_resume": True,
                    "reload_reason": "code_upgrade",
                },
            },
            slug=self.slug,
            ctx=ctx,
        )

        fake_proc = mock.Mock()
        fake_proc.pid = 42424
        fake_proc.poll.return_value = 0
        fake_proc.wait.return_value = 0

        with mock.patch("pmlib.manager.service._spawn_seat_child", return_value=fake_proc), \
                mock.patch("pmlib.manager.service._wait_seat_session", return_value=(True, "")), \
                mock.patch("pmlib.manager.service._drain_seat_child"), \
                mock.patch("pmlib.project.dormancy.confirm_resume", return_value=(True, "ready")):
            res = ManagerSessions(ctx).seat(self.repo, ["--", "claude"], slug=self.slug, kind="claude", no_shell=True)

        self.assertEqual(res.exit_code, 0)
        events = conv.events()
        reload_events = [e for e in events if e.get("source") == "seat-reload"]
        self.assertEqual(len(reload_events), 1)
        ev = reload_events[0]
        self.assertEqual(ev["type"], "event")
        self.assertEqual(ev["event"], "seat_reloaded")
        self.assertEqual(ev["reason"], "code_upgrade")
        self.assertEqual(ev["session_id"], "sess-upgrade-1")
        self.assertEqual(ev["by"], "hc:t9")
        self.assertIs(ev["wake"], False)
        self.assertIs(ev["notice"], True)
        self.assertIn("code_upgrade", ev["text"])
        # Must NEVER emit a `type="pm"` assistant reply bubble for smooth reload.
        self.assertEqual([e for e in events if e.get("type") == "pm"], [])
        # Must NOT wake PM via deliverer, and must NOT answer an awaiting user turn in `Conversation.tail()`.
        self.assertFalse(is_news(ev, {"hc:t9"}, lambda _tid: {}))
        self.assertEqual(conv.tail(turns=4), [{"user": "请帮我看下状态", "pm": ""}])


if __name__ == "__main__":
    unittest.main()
