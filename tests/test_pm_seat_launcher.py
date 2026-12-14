"""Unit tests for PM seat startup, rotation, resume, upgrade, and readiness with agent launchers
(`claude.launcher` and `codex.launcher`), covering direct wrappers, shell `{args}` wrappers,
multiline/quoted handover prompts, anti-double-wrapping, readiness/shell detection, and default no-launcher parity."""
from __future__ import annotations

import contextlib
import datetime
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import types
import unittest
from unittest import mock

TESTS_DIR = Path(__file__).resolve().parent
SCRIPTS_DIR = TESTS_DIR.parent / "src"
for _p in (str(SCRIPTS_DIR), str(TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fakes import FakeClock, FakeHc, FakeTui, make_ctx  # noqa: E402
from pmlib import osutil  # noqa: E402
from pmlib.agents import base as agents_base  # noqa: E402
from pmlib.context import StdOutput  # noqa: E402
from pmlib.gitrepo import GitRepo  # noqa: E402
from pmlib.home import project_slug  # noqa: E402
from pmlib.manager import launch as launch_mod, rotate as rotate_mod, seat as seat_mod  # noqa: E402
from pmlib.manager.service import ManagerSessions, _resume_command  # noqa: E402
from pmlib.project import dormancy as dormancy_mod  # noqa: E402
from pmlib.project.project import pm_name  # noqa: E402
from pmlib.project.rotation import Rotation  # noqa: E402
from pmlib.terminals.hc import is_shell_terminal  # noqa: E402
from pmlib.views.state import _backfill_pm_status_from_turn_view  # noqa: E402


class LauncherWrapAndUnwrapTests(unittest.TestCase):
    def test_no_launcher_preserves_bare_argv_verbatim(self) -> None:
        cfg: dict = {}
        claude_raw = ["claude", "--model", "opus", "--", "hello world"]
        codex_raw = ["codex", "-c", "check_for_update_on_startup=false", "-m", "gpt-5", "hello world"]
        self.assertEqual(agents_base.launch_wrap("claude", claude_raw, cfg=cfg), claude_raw)
        self.assertEqual(agents_base.launch_wrap("codex", codex_raw, cfg=cfg), codex_raw)
        self.assertFalse(agents_base.is_launcher_wrapped("claude", claude_raw, cfg=cfg))
        self.assertIsNone(agents_base.unwrap_launcher_argv("claude", claude_raw, cfg=cfg))

    def test_direct_launcher_wrap_unwrap_and_no_double_wrap(self) -> None:
        cfg = {
            "claude": {"launcher": ["my-claude-wrap", "--yes"]},
            "codex": {"launcher": ["my-codex-wrap"]},
        }
        raw_claude = ["claude", "--model", "opus", "--", "handover\nline 2"]
        wrapped = agents_base.launch_wrap("claude", raw_claude, cfg=cfg)
        self.assertEqual(wrapped, ["my-claude-wrap", "--yes", "--model", "opus", "--", "handover\nline 2"])
        self.assertTrue(agents_base.is_launcher_wrapped("claude", wrapped, cfg=cfg))
        self.assertEqual(agents_base.unwrap_launcher_argv("claude", wrapped, cfg=cfg), raw_claude[1:])
        # Calling launch_wrap again must NOT duplicate `--yes` or re-wrap.
        self.assertEqual(agents_base.launch_wrap("claude", wrapped, cfg=cfg), wrapped)

        raw_codex = ["codex", "-c", "check_for_update_on_startup=false", "-m", "gpt-5", "take over"]
        wrapped_codex = agents_base.launch_wrap("codex", raw_codex, cfg=cfg)
        self.assertEqual(wrapped_codex, ["my-codex-wrap", "-c", "check_for_update_on_startup=false", "-m", "gpt-5", "take over"])
        self.assertEqual(agents_base.launch_wrap("codex", wrapped_codex, cfg=cfg), wrapped_codex)
        self.assertEqual(agents_base.unwrap_launcher_argv("codex", wrapped_codex, cfg=cfg), raw_codex[1:])

    def test_same_program_launcher_with_extra_flag_does_not_double_wrap(self) -> None:
        cfg = {"claude": {"launcher": ["claude", "--dangerously-skip-permissions"]}}
        raw = ["claude", "--model", "opus", "--", "hi"]
        once = agents_base.launch_wrap("claude", raw, cfg=cfg)
        self.assertEqual(once, ["claude", "--dangerously-skip-permissions", "--model", "opus", "--", "hi"])
        twice = agents_base.launch_wrap("claude", once, cfg=cfg)
        self.assertEqual(twice, once)
        self.assertEqual(agents_base.unwrap_launcher_argv("claude", once, cfg=cfg), ["--model", "opus", "--", "hi"])

    def test_absolute_path_same_basename_direct_launcher_wraps_once_and_is_idempotent(self) -> None:
        cfg = {
            "claude": {"launcher": ["/opt/x/claude"]},
            "codex": {"launcher": ["/opt/x/codex"]},
        }
        raw_claude = ["claude", "--model", "opus"]
        self.assertFalse(agents_base.is_launcher_wrapped("claude", raw_claude, cfg=cfg))
        once_claude = agents_base.launch_wrap("claude", raw_claude, cfg=cfg)
        self.assertEqual(once_claude, ["/opt/x/claude", "--model", "opus"])
        self.assertTrue(agents_base.is_launcher_wrapped("claude", once_claude, cfg=cfg))
        self.assertEqual(agents_base.launch_wrap("claude", once_claude, cfg=cfg), once_claude)
        self.assertEqual(agents_base.unwrap_launcher_argv("claude", once_claude, cfg=cfg), ["--model", "opus"])

        raw_codex = ["codex", "-m", "gpt-5"]
        once_codex = agents_base.launch_wrap("codex", raw_codex, cfg=cfg)
        self.assertEqual(once_codex, ["/opt/x/codex", "-m", "gpt-5"])
        self.assertEqual(agents_base.launch_wrap("codex", once_codex, cfg=cfg), once_codex)

    def test_shell_template_launcher_wrap_unwrap_and_no_double_wrap(self) -> None:
        cfg = {"claude": {"launcher": ["zsh", "-ic", "my-wrap --yes {args}"]}}
        prompt = "Line 1: 'single' & \"double\"\nLine 2: `pm.py handover` $HOME $(id)"
        raw = ["claude", "--disallowedTools", "Edit,NotebookEdit", "--model", "opus", "--", prompt]
        once = agents_base.launch_wrap("claude", raw, cfg=cfg)
        self.assertEqual(once[:2], ["zsh", "-ic"])
        self.assertTrue(once[2].startswith("set +m; my-wrap --yes "))
        self.assertTrue(agents_base.is_launcher_wrapped("claude", once, cfg=cfg))
        # Pre-upgrade wrapped argv without `set +m; ` is still recognized as wrapped.
        self.assertTrue(agents_base.is_launcher_wrapped("claude", ["zsh", "-ic", "my-wrap --yes --model opus"], cfg=cfg))
        # Must NOT double-wrap into `my-wrap --yes -ic 'my-wrap --yes ...'` or duplicate `set +m; `.
        twice = agents_base.launch_wrap("claude", once, cfg=cfg)
        self.assertEqual(twice, once)
        self.assertEqual(twice[2].count("set +m;"), 1)
        if not osutil.WINDOWS:
            self.assertEqual(agents_base.unwrap_launcher_argv("claude", once, cfg=cfg), raw[1:])

        # Non-interactive shell (`sh -c`) and explicit `set +m; ` launchers are not mutated further.
        cfg_sh = {"claude": {"launcher": ["/bin/sh", "-c", "my-wrap {args}"]}}
        wrapped_sh = agents_base.launch_wrap("claude", ["claude", "--model", "opus"], cfg=cfg_sh)
        self.assertEqual(wrapped_sh, ["/bin/sh", "-c", "my-wrap --model opus"])
        cfg_nomon = {"claude": {"launcher": ["zsh", "-ic", "set +m; my-wrap {args}"]}}
        wrapped_nomon = agents_base.launch_wrap("claude", ["claude", "--model", "opus"], cfg=cfg_nomon)
        self.assertEqual(wrapped_nomon, ["zsh", "-ic", "set +m; my-wrap --model opus"])

    def test_launch_wrap_upgrades_legacy_wrapped_interactive_shell_idempotently(self) -> None:
        cfg_zsh = {"claude": {"launcher": ["zsh", "-ic", "cdc {args}"]}}
        legacy_zsh = ["zsh", "-ic", "cdc --model opus --resume sess-1"]
        upgraded_zsh = agents_base.launch_wrap("claude", legacy_zsh, cfg=cfg_zsh)
        self.assertEqual(upgraded_zsh, ["zsh", "-ic", "set +m; cdc --model opus --resume sess-1"])
        # Calling again is strictly idempotent (no duplicate `set +m; ` or double wrapping).
        self.assertEqual(agents_base.launch_wrap("claude", upgraded_zsh, cfg=cfg_zsh), upgraded_zsh)
        self.assertEqual(upgraded_zsh[2].count("set +m;"), 1)

        # Resolved shell path (`/bin/zsh`) matching bare `zsh` launcher also upgrades without double-wrapping.
        legacy_abs_zsh = ["/bin/zsh", "-ic", "cdc --model opus --resume sess-1"]
        upgraded_abs = agents_base.launch_wrap("claude", legacy_abs_zsh, cfg=cfg_zsh)
        self.assertEqual(upgraded_abs, ["/bin/zsh", "-ic", "set +m; cdc --model opus --resume sess-1"])
        self.assertEqual(agents_base.launch_wrap("claude", upgraded_abs, cfg=cfg_zsh), upgraded_abs)

        # Works for `bash -ic` and split `-i -c` forms too.
        cfg_bash = {"claude": {"launcher": ["bash", "-ic", "my-claude {args}"]}}
        legacy_bash = ["bash", "-ic", "my-claude --resume sess-2"]
        upgraded_bash = agents_base.launch_wrap("claude", legacy_bash, cfg=cfg_bash)
        self.assertEqual(upgraded_bash, ["bash", "-ic", "set +m; my-claude --resume sess-2"])
        self.assertEqual(agents_base.launch_wrap("claude", upgraded_bash, cfg=cfg_bash), upgraded_bash)

        cfg_bash_split = {"codex": {"launcher": ["/bin/bash", "-i", "-c", "my-codex {args}"]}}
        legacy_split = ["/bin/bash", "-i", "-c", "my-codex resume s-3"]
        upgraded_split = agents_base.launch_wrap("codex", legacy_split, cfg=cfg_bash_split)
        self.assertEqual(upgraded_split, ["/bin/bash", "-i", "-c", "set +m; my-codex resume s-3"])
        self.assertEqual(agents_base.launch_wrap("codex", upgraded_split, cfg=cfg_bash_split), upgraded_split)

        # Already disabled via `setopt no_monitor` or non-interactive `-c` is untouched.
        nomon = ["zsh", "-ic", "setopt no_monitor; cdc --resume sess-1"]
        self.assertEqual(agents_base.disable_interactive_shell_job_control(nomon), nomon)
        non_interactive = ["bash", "-c", "my-claude --resume sess-2"]
        self.assertEqual(agents_base.disable_interactive_shell_job_control(non_interactive), non_interactive)

    def test_kind_from_argv_and_terminal_kind_recognize_launchers_without_misclassifying_plain_shells(self) -> None:
        cfg = {
            "claude": {"launcher": ["zsh", "-ic", "my-claude-wrap {args}"]},
            "codex": {"launcher": ["my-codex-wrap", "--yes"]},
        }
        self.assertEqual(
            agents_base.kind_from_argv(["zsh", "-ic", "my-claude-wrap --model opus"], cfg=cfg),
            "claude",
        )
        self.assertEqual(
            agents_base.kind_from_argv(["/bin/zsh", "-ic", "my-claude-wrap --model opus"], cfg=cfg),
            "claude",
        )
        self.assertEqual(
            agents_base.kind_from_argv(["my-codex-wrap", "--yes", "-m", "gpt-5"], cfg=cfg),
            "codex",
        )
        # Plain interactive shell or unrelated zsh -ic command must NOT be classified as claude.
        self.assertEqual(agents_base.kind_from_argv(["/bin/zsh"], cfg=cfg), "zsh")
        self.assertEqual(agents_base.kind_from_argv(["zsh", "-ic", "ls -la"], cfg=cfg), "zsh")

        # terminal_kind respects status.app over stale seat --kind after an in-place cross-kind rotation.
        rotated_term = {
            "argv": ["python3", "/x/pm.py", "seat", "--repo", "/r", "--kind", "claude", "--", "claude"],
            "foreground": {"argv": ["node", "/x/runtime.js"]},
            "status": {"app": "codex"},
        }
        self.assertEqual(agents_base.terminal_kind(rotated_term, cfg=cfg), "codex")
        # Default without launcher keeps main's exact terminal_kind behavior (fg program wins over term argv when status is absent).
        self.assertEqual(
            agents_base.terminal_kind({
                "argv": ["python3", "/x/pm.py", "seat", "--repo", "/r", "--kind", "claude", "--", "claude"],
                "foreground": {"argv": ["node", "/x/runtime.js"]},
                "status": None,
            }, cfg={}),
            "node",
        )
        # When status is absent and fg is launcher-wrapped, terminal_kind identifies claude from fg.
        shell_wrapped_term = {
            "argv": ["python3", "/x/pm.py", "seat", "--repo", "/r", "--kind", "claude", "--", "zsh", "-ic", "my-claude-wrap"],
            "foreground": {"argv": ["zsh", "-ic", "my-claude-wrap --model opus"]},
            "status": None,
        }
        self.assertEqual(agents_base.terminal_kind(shell_wrapped_term, cfg=cfg), "claude")


class PmSeatLauncherPathsTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="pm-seat-launcher-")
        self.tmp = Path(self._tmp.name).resolve()
        self.repo_dir = self.tmp / "demo"
        self.repo_dir.mkdir()
        self.repo = str(self.repo_dir)
        self.slug = project_slug(self.repo)
        self.clock = FakeClock(datetime.datetime(2026, 6, 1, 12, 0, 0))

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _ctx(self, config: dict | None = None, *, hc: FakeHc | None = None, tui: FakeTui | None = None, pane: str = ""):
        return make_ctx(
            self.tmp / "home",
            hc=hc or FakeHc(),
            tui=tui or FakeTui(),
            git=GitRepo(worktree_base=self.tmp / "worktrees"),
            clock=self.clock,
            config=config or {},
            out=StdOutput(),
            pane=pane,
        )

    def test_pm_start_argv_and_build_pm_seat_parts_with_shell_and_direct_launchers(self) -> None:
        prompt = "Take over 'demo'\nRun `pm.py handover` and keep \"quotes\" ($HOME)"
        # 1. Shell {args} launcher for Claude.
        cfg_shell = {"claude": {"launcher": ["zsh", "-ic", "my-wrapper {args}"]}}
        ctx_shell = self._ctx(cfg_shell)
        s_argv, inner, eff_prompt = launch_mod.build_pm_seat_parts(
            self.repo, "claude", "opus", prompt=prompt, slug=self.slug, ctx=ctx_shell
        )
        self.assertEqual(eff_prompt, prompt)
        self.assertEqual(inner[:2], ["zsh", "-ic"])
        self.assertTrue(inner[2].startswith("set +m; my-wrapper "))
        self.assertIn("--disallowedTools", inner[2])
        self.assertIn("--strict-mcp-config", inner[2])
        self.assertIn("--model", inner[2])
        self.assertNotIn("--prompt", s_argv[:s_argv.index("--")])
        self.assertEqual(s_argv[s_argv.index("--") + 1:], inner)
        # pm_argv is idempotent on already-wrapped argv.
        self.assertEqual(launch_mod.pm_argv("claude", inner, self.repo, slug=self.slug, ctx=ctx_shell), inner)

        # 2. Direct launcher for Codex.
        cfg_direct = {"codex": {"launcher": ["my-codex-wrap", "--profile-env"]}}
        ctx_direct = self._ctx(cfg_direct)
        codex_inner = launch_mod.pm_start_argv(self.repo, "codex", "gpt-5", prompt, slug=self.slug, ctx=ctx_direct)
        self.assertEqual(codex_inner[:2], ["my-codex-wrap", "--profile-env"])
        self.assertIn("model_auto_compact_token_limit=220000", " ".join(codex_inner))
        self.assertEqual(codex_inner[-1], prompt)
        self.assertEqual(launch_mod.pm_argv("codex", codex_inner, self.repo, slug=self.slug, ctx=ctx_direct), codex_inner)

        # 3. Default without launcher is bare claude/codex.
        ctx_default = self._ctx({})
        bare_claude = launch_mod.pm_start_argv(self.repo, "claude", "opus", prompt, slug=self.slug, ctx=ctx_default)
        self.assertEqual(bare_claude[0], "claude")
        self.assertEqual(bare_claude[-2:], ["--", prompt])
        bare_codex = launch_mod.pm_start_argv(self.repo, "codex", "gpt-5", prompt, slug=self.slug, ctx=ctx_default)
        self.assertEqual(bare_codex[0], "codex")
        self.assertEqual(bare_codex[-1], prompt)

        # 4. Same-basename absolute-path direct launcher wraps once and is idempotent under pm_argv.
        ctx_abs = self._ctx({"claude": {"launcher": ["/opt/x/claude"]}})
        abs_claude = launch_mod.pm_start_argv(self.repo, "claude", "opus", prompt, slug=self.slug, ctx=ctx_abs)
        self.assertEqual(abs_claude[0], "/opt/x/claude")
        self.assertEqual(abs_claude[-2:], ["--", prompt])
        self.assertEqual(launch_mod.pm_argv("claude", abs_claude, self.repo, slug=self.slug, ctx=ctx_abs), abs_claude)

    def test_restricted_pm_host_command_is_never_wrapped_by_launcher(self) -> None:
        cfg = {
            "claude": {"launcher": ["zsh", "-ic", "my-wrapper {args}"]},
            "pm": {"restricted_pm_projects": [self.slug]},
        }
        ctx = self._ctx(cfg)
        inner = launch_mod.pm_start_argv(self.repo, "claude", "opus", "hello", slug=self.slug, ctx=ctx)
        self.assertTrue(launch_mod.is_host_command(inner))
        self.assertNotEqual(inner[0], "zsh")

    @unittest.skipIf(osutil.WINDOWS, "POSIX shell quoting execution test")
    def test_shell_launcher_preserves_multiline_and_quoted_prompts_end_to_end(self) -> None:
        """Execute a real `/bin/sh -c` launcher built by `pm_start_argv` to verify quotes, newlines,
        backticks, `$VARS`, and `--` arrive verbatim at the wrapped binary."""
        dump_script = self.tmp / "echo_argv.py"
        dump_script.write_text(
            "import json, sys\nprint(json.dumps(sys.argv[1:], ensure_ascii=False))\n",
            encoding="utf-8",
        )
        nasty_prompt = (
            "Line 1: 'single' and \"double\" quotes\n"
            "Line 2: `echo SHOULD_NOT_RUN` $HOME $(echo NOPE)\n"
            "Line 3: --looks-like-flag & 中文测试 \\ backslash"
        )
        wrapper_cmd = f"{shlex.quote(sys.executable)} {shlex.quote(str(dump_script))} {{args}}"

        # Claude via shell launcher
        ctx_claude = self._ctx({"claude": {"launcher": ["/bin/sh", "-c", wrapper_cmd]}})
        argv_claude = launch_mod.pm_start_argv(self.repo, "claude", "opus", nasty_prompt, slug=self.slug, ctx=ctx_claude)
        self.assertEqual(argv_claude[:2], ["/bin/sh", "-c"])
        out_claude = subprocess.run(argv_claude, capture_output=True, text=True, check=True)
        got_claude = json.loads(out_claude.stdout)
        self.assertEqual(got_claude[-2:], ["--", nasty_prompt])
        self.assertIn("--model", got_claude)
        self.assertEqual(got_claude[got_claude.index("--model") + 1], "opus")
        self.assertIn("--disallowedTools", got_claude)

        # Codex via shell launcher (also carries multiline JSON compact_prompt)
        ctx_codex = self._ctx({"codex": {"launcher": ["/bin/sh", "-c", wrapper_cmd]}})
        argv_codex = launch_mod.pm_start_argv(self.repo, "codex", "gpt-5", nasty_prompt, slug=self.slug, ctx=ctx_codex)
        self.assertEqual(argv_codex[:2], ["/bin/sh", "-c"])
        out_codex = subprocess.run(argv_codex, capture_output=True, text=True, check=True)
        got_codex = json.loads(out_codex.stdout)
        self.assertEqual(got_codex[-1], nasty_prompt)
        self.assertTrue(any(arg.startswith("compact_prompt=") for arg in got_codex))

    def test_launch_command_injects_resume_and_discord_options_inside_shell_launcher(self) -> None:
        cfg = {"claude": {"launcher": ["zsh", "-ic", "my-wrapper {args}"]}}
        ctx = self._ctx(cfg)
        ctx.home.registrations.mkdir(parents=True, exist_ok=True)
        ctx.home.registration(self.slug).write_text(json.dumps({
            "slug": self.slug, "project": self.repo_dir.name, "repo": self.repo,
            "name": pm_name(self.repo), "agent": "claude",
            "discord": {"channel_id": "chan-42"},
        }), encoding="utf-8")
        svc = ManagerSessions(ctx)
        fake_dm = mock.MagicMock()
        fake_dm.is_on.return_value = True
        fake_dm.mcp_config_path.return_value = self.tmp / "discord-mcp.json"
        with mock.patch.object(svc, "_discord", return_value=fake_dm):
            cmd = svc.launch_command(self.repo, resume="sess-99")
        if not osutil.WINDOWS:
            parts = shlex.split(cmd)
            inner = parts[parts.index("--") + 1:]
            self.assertEqual(inner[:2], ["zsh", "-ic"])
            unwrapped = ctx.agents.unwrap_launcher_args("claude", inner)
            self.assertIsNotNone(unwrapped)
            assert unwrapped is not None
            self.assertIn("--resume", unwrapped)
            self.assertEqual(unwrapped[unwrapped.index("--resume") + 1], "sess-99")
            self.assertIn("--mcp-config", unwrapped)
            self.assertIn("--dangerously-load-development-channels", unwrapped)

    def test_in_seat_rotate_preserves_flags_applies_effort_and_never_double_wraps(self) -> None:
        for launcher in (
            ["zsh", "-ic", "my-wrapper {args}"],
            ["my-wrapper", "--yes"],
        ):
            with self.subTest(launcher=launcher):
                tmp_sub = self.tmp / ("rot-" + ("shell" if "{args}" in launcher[-1] else "direct"))
                repo_sub = tmp_sub / "proj"
                repo_sub.mkdir(parents=True)
                slug = project_slug(str(repo_sub))
                cfg = {
                    "claude": {"launcher": launcher},
                    "profiles": {"deep": {"kind": "claude", "model": "sonnet", "effort": "max"}},
                }
                term = "t10"
                hc = FakeHc(terminals={
                    term: {
                        "address": term,
                        "state": "live",
                        "labels": {"pm": repo_sub.name, "pm.seat": "1"},
                        "status": {"state": "idle", "app": "claude-code"},
                        "foreground": {"pid": os.getpid(), "argv": launcher},
                    }
                })
                ctx = make_ctx(
                    tmp_sub / "home",
                    hc=hc,
                    tui=FakeTui(),
                    git=GitRepo(worktree_base=tmp_sub / "worktrees"),
                    clock=self.clock,
                    config=cfg,
                    out=StdOutput(),
                )
                ctx.home.registrations.mkdir(parents=True, exist_ok=True)
                ctx.home.registration(slug).write_text(json.dumps({
                    "slug": slug, "project": repo_sub.name, "repo": str(repo_sub),
                    "name": pm_name(str(repo_sub)), "pane": f"hc:{term}", "runtime": "hc",
                    "terminal": term, "agent": "claude", "seat": True, "epoch": 1,
                }), encoding="utf-8")
                outgoing_wrapped = ctx.agents.launch_wrap("claude", [
                    "claude", "--permission-mode", "plan", "--add-dir", "/tmp/extra-dir",
                    "--resume", "old-sess-1", "--model", "opus", "--", "old handover prompt",
                ])
                seat_mod.write_seat_state(str(repo_sub), {
                    "pid": os.getpid(), "terminal": term, "agent_pid": os.getpid(),
                    "kind": "claude", "argv": outgoing_wrapped, "session_seq": 1,
                }, slug=slug, ctx=ctx)

                # outgoing_agent_args must unwrap cleanly without leaking launcher flags (`--yes` / `-ic`).
                extracted = seat_mod.outgoing_agent_args(str(repo_sub), hc.terminals[term], "claude", slug=slug, ctx=ctx)
                self.assertIn("--permission-mode", extracted)
                self.assertIn("/tmp/extra-dir", extracted)
                self.assertNotIn("--yes", extracted)
                self.assertNotIn("-ic", extracted)

                svc = ManagerSessions(ctx)
                with mock.patch.object(Rotation, "start_retirement", return_value=None):
                    res = svc.rotate(str(repo_sub), profile="deep", reason="switch profile")
                self.assertEqual(res.mode, "seat")

                next_spec = json.loads(ctx.home.project(slug).next_session.read_text(encoding="utf-8"))
                next_argv = next_spec["argv"]
                if "{args}" in launcher[-1]:
                    self.assertEqual(next_argv[:2], ["zsh", "-ic"])
                    self.assertEqual(next_argv[2].count("my-wrapper"), 1)
                    if not osutil.WINDOWS:
                        unwrapped = ctx.agents.unwrap_launcher_args("claude", next_argv)
                        assert unwrapped is not None
                        self.assertIn("--permission-mode", unwrapped)
                        self.assertEqual(unwrapped[unwrapped.index("--permission-mode") + 1], "plan")
                        self.assertIn("--add-dir", unwrapped)
                        self.assertEqual(unwrapped[unwrapped.index("--add-dir") + 1], "/tmp/extra-dir")
                        self.assertIn("--effort", unwrapped)
                        self.assertEqual(unwrapped[unwrapped.index("--effort") + 1], "max")
                        self.assertIn("--model", unwrapped)
                        self.assertEqual(unwrapped[unwrapped.index("--model") + 1], "sonnet")
                        self.assertNotIn("--resume", unwrapped)
                        self.assertNotIn("old-sess-1", unwrapped)
                        self.assertIn("--", unwrapped)
                        self.assertIn("handover", unwrapped[-1])
                else:
                    self.assertEqual(next_argv[:2], ["my-wrapper", "--yes"])
                    self.assertEqual(next_argv.count("--yes"), 1)
                    self.assertIn("--permission-mode", next_argv)
                    self.assertIn("--effort", next_argv)
                    self.assertEqual(next_argv[next_argv.index("--effort") + 1], "max")
                    self.assertNotIn("--resume", next_argv)

    def test_cross_kind_rotate_and_fallback_use_target_kind_launcher(self) -> None:
        cfg = {
            "claude": {"launcher": ["zsh", "-ic", "claude-wrap {args}"]},
            "codex": {"launcher": ["zsh", "-ic", "codex-wrap {args}"]},
        }
        term = "t11"
        hc = FakeHc(terminals={
            term: {
                "address": term,
                "state": "live",
                "labels": {"pm": self.repo_dir.name, "pm.seat": "1"},
                "status": {"state": "idle", "app": "claude-code"},
                "foreground": {"pid": os.getpid(), "argv": ["zsh", "-ic", "claude-wrap --model opus"]},
            }
        })
        ctx = self._ctx(cfg, hc=hc)
        ctx.home.registrations.mkdir(parents=True, exist_ok=True)
        ctx.home.registration(self.slug).write_text(json.dumps({
            "slug": self.slug, "project": self.repo_dir.name, "repo": self.repo,
            "name": pm_name(self.repo), "pane": f"hc:{term}", "runtime": "hc",
            "terminal": term, "agent": "claude", "seat": True, "epoch": 1,
        }), encoding="utf-8")
        seat_mod.write_seat_state(self.repo, {
            "pid": os.getpid(), "terminal": term, "agent_pid": os.getpid(),
            "kind": "claude", "argv": ["zsh", "-ic", "claude-wrap --model opus"], "session_seq": 1,
        }, slug=self.slug, ctx=ctx)

        svc = ManagerSessions(ctx)
        with mock.patch.object(Rotation, "start_retirement", return_value=None):
            svc.rotate(self.repo, kind="codex", model="gpt-5")
        next_spec = json.loads(ctx.home.project(self.slug).next_session.read_text(encoding="utf-8"))
        self.assertEqual(next_spec["kind"], "codex")
        self.assertEqual(next_spec["argv"][:2], ["zsh", "-ic"])
        self.assertTrue(next_spec["argv"][2].startswith("set +m; codex-wrap "))
        self.assertNotIn("claude-wrap", next_spec["argv"][2])

        # Fallback back to previous engine (`claude`) must use `claude.launcher`.
        fb = rotate_mod.build_fallback_spec(self.repo, next_spec, "startup failed", slug=self.slug, ctx=ctx)
        self.assertEqual(fb["kind"], "claude")
        self.assertEqual(fb["argv"][:2], ["zsh", "-ic"])
        self.assertTrue(fb["argv"][2].startswith("set +m; claude-wrap "))

    def test_tui_rotate_wraps_successor_and_preserves_flags(self) -> None:
        cfg = {
            "claude": {"launcher": ["zsh", "-ic", "my-wrapper {args}"]},
            "profiles": {"deep": {"kind": "claude", "model": "sonnet", "effort": "high"}},
        }
        bootstrapped: list[str] = []

        class RecordingTui(FakeTui):
            def pane_get(self, pane: str, *, session: str = "") -> dict | None:
                return {"pane_id": pane, "workspace_id": "ws-1"}

            def pane_process_info(self, pane: str, *, session: str = "") -> dict:
                if pane == "p1":
                    return {"foreground_processes": [{"argv": ["zsh", "-ic", "my-wrapper --permission-mode plan --model opus"]}]}
                return {"foreground_processes": [{"argv": ["zsh", "-ic", "my-wrapper --permission-mode plan --model sonnet"]}]}

            def tab_create(self, *args: str) -> dict:
                return {"pane_id": "p2"}

            def agents(self) -> list[dict]:
                return [{"pane_id": "p2", "name": pm_name(self.repo)}]

            def agent_rename(self, pane: str, name: str) -> bool:
                return True

            def agent_wait(self, *args: str) -> bool:
                return True

            def bootstrap_pane_exec(self, pane: str, cmd: str, *, session: str = "") -> dict:
                bootstrapped.append(cmd)
                return {"ok": True}

        tui = RecordingTui()
        tui.repo = self.repo
        ctx = self._ctx(cfg, tui=tui)
        ctx.home.registrations.mkdir(parents=True, exist_ok=True)
        rec = {
            "slug": self.slug, "project": self.repo_dir.name, "repo": self.repo,
            "name": pm_name(self.repo), "pane": "p1", "workspace": "ws-1",
            "agent": "claude", "epoch": 1,
        }
        ctx.home.registration(self.slug).write_text(json.dumps(rec), encoding="utf-8")
        args_bag = types.SimpleNamespace(profile="deep", model=None, kind=None, reason="test")
        lines = rotate_mod._rotate_herdr_impl(args_bag, self.repo, rec, {"pane": "p1"}, "take over", False, ctx=ctx)
        self.assertTrue(lines)
        self.assertEqual(len(bootstrapped), 1)
        if not osutil.WINDOWS:
            parts = shlex.split(bootstrapped[0])
            self.assertEqual(parts[:2], ["zsh", "-ic"])
            self.assertEqual(parts[2].count("my-wrapper"), 1)
            unwrapped = ctx.agents.unwrap_launcher_args("claude", parts)
            assert unwrapped is not None
            self.assertIn("--permission-mode", unwrapped)
            self.assertIn("--effort", unwrapped)
            self.assertEqual(unwrapped[unwrapped.index("--effort") + 1], "high")
            self.assertEqual(unwrapped[unwrapped.index("--model") + 1], "sonnet")

    def test_resume_command_recovers_model_from_wrapped_argv_and_wraps_once(self) -> None:
        cfg = {
            "claude": {"launcher": ["zsh", "-ic", "my-claude-wrap {args}"]},
            "codex": {"launcher": ["my-codex-wrap", "--flag"]},
        }
        ctx = self._ctx(cfg)
        prior_claude = ["zsh", "-ic", "my-claude-wrap --model sonnet --disallowedTools Edit,NotebookEdit -- 'hi'"]
        resumed_claude = _resume_command(ctx, self.repo, self.slug, {
            "kind": "claude",
            "argv": prior_claude,
            "session": {"kind": "claude", "id": "sess-123"},
        })
        self.assertIsNotNone(resumed_claude)
        assert resumed_claude is not None
        self.assertEqual(resumed_claude[:2], ["zsh", "-ic"])
        self.assertEqual(resumed_claude[2].count("my-claude-wrap"), 1)
        if not osutil.WINDOWS:
            unwrapped = ctx.agents.unwrap_launcher_args("claude", resumed_claude)
            assert unwrapped is not None
            self.assertIn("--model", unwrapped)
            self.assertEqual(unwrapped[unwrapped.index("--model") + 1], "sonnet")
            self.assertIn("--resume", unwrapped)
            self.assertEqual(unwrapped[unwrapped.index("--resume") + 1], "sess-123")

        resumed_codex = _resume_command(ctx, self.repo, self.slug, {
            "kind": "codex",
            "argv": ["my-codex-wrap", "--flag", "-m", "gpt-5"],
            "session": {"kind": "codex", "id": "codex-456"},
        })
        self.assertIsNotNone(resumed_codex)
        assert resumed_codex is not None
        self.assertEqual(resumed_codex[:2], ["my-codex-wrap", "--flag"])
        self.assertEqual(resumed_codex.count("--flag"), 1)
        self.assertIn("resume", resumed_codex)
        self.assertIn("codex-456", resumed_codex)

    def test_seat_wraps_bare_agent_argv_but_never_double_wraps_or_wraps_other_binaries(self) -> None:
        cfg = {"claude": {"launcher": ["zsh", "-ic", "my-wrapper {args}"]}}
        ctx = self._ctx(cfg, pane="hc:t20")
        spawned: list[list[str]] = []

        class FakeProc:
            def __init__(self) -> None:
                self.pid = os.getpid()

            def poll(self) -> int:
                return 0

            def wait(self) -> int:
                return 0

        def fake_spawn(argv, cwd, env, win_job=None):
            spawned.append(list(argv))
            return FakeProc()

        svc = ManagerSessions(ctx)
        with mock.patch("pmlib.manager.service._spawn_seat_child", side_effect=fake_spawn):
            # 1. Bare claude argv gets wrapped once.
            svc.seat(self.repo, ["--", "claude", "--model", "opus", "--", "hello"], slug=self.slug, kind="claude", no_shell=True)
            # 2. Already-wrapped legacy argv is NOT double-wrapped and gets `set +m; ` injected idempotently.
            pre_wrapped = ["zsh", "-ic", "my-wrapper --model opus -- hello"]
            svc.seat(self.repo, ["--", *pre_wrapped], slug=self.slug, kind="claude", no_shell=True)
            upgraded_wrapped = ["zsh", "-ic", "set +m; my-wrapper --model opus -- hello"]
            svc.seat(self.repo, ["--", *upgraded_wrapped], slug=self.slug, kind="claude", no_shell=True)
            # 3. Non-agent command (e.g. test python script) is left untouched.
            svc.seat(self.repo, ["--", sys.executable, "-c", "pass"], slug=self.slug, kind="claude", no_shell=True)

        self.assertEqual(spawned[0][:2], ["zsh", "-ic"])
        self.assertEqual(spawned[0][2].count("my-wrapper"), 1)
        self.assertEqual(spawned[1], upgraded_wrapped)
        self.assertEqual(spawned[2], upgraded_wrapped)
        self.assertEqual(spawned[3], [sys.executable, "-c", "pass"])

    def test_upgrade_seat_legacy_replacement_wraps_resume_argv_with_launcher(self) -> None:
        cfg = {"claude": {"launcher": ["zsh", "-ic", "my-wrapper {args}"]}}
        term = "t25"
        hc = FakeHc(terminals={
            term: {
                "address": term,
                "state": "live",
                "labels": {"pm": self.repo_dir.name, "pm.seat": "1"},
                "status": {"state": "idle", "app": "claude-code"},
            },
            "t26": {
                "address": "t26",
                "state": "live",
                "labels": {"pm": self.repo_dir.name, "pm.seat": "1"},
                "status": {"state": "idle", "app": "claude-code"},
            },
        })
        ctx = self._ctx(cfg, hc=hc)
        ctx.home.registrations.mkdir(parents=True, exist_ok=True)
        ctx.home.registration(self.slug).write_text(json.dumps({
            "slug": self.slug, "project": self.repo_dir.name, "repo": self.repo,
            "name": pm_name(self.repo), "pane": f"hc:{term}", "runtime": "hc",
            "terminal": term, "agent": "claude", "seat": True, "epoch": 1,
            "agent_session": {"kind": "claude", "id": "sess-up-1"},
        }), encoding="utf-8")
        # Legacy seat (no source_sha) with shell-wrapped argv carrying `--model sonnet`.
        seat_mod.write_seat_state(self.repo, {
            "pid": os.getpid(), "terminal": term, "agent_pid": os.getpid(),
            "kind": "claude",
            "argv": ["zsh", "-ic", "my-wrapper --model sonnet -- 'initial'"],
            "session_seq": 1,
        }, slug=self.slug, ctx=ctx)

        launched: list[list[str]] = []
        svc = ManagerSessions(ctx)

        def fake_start(repo, argv, space=None, new_space="", *, display_name=None, no_app_space=False):
            launched.append(list(argv))
            return launch_mod.StartTerminalResult(terminal="t26", has_tab=True, space_id="sp-1")

        with mock.patch.object(svc, "_start_pm_terminal_result", side_effect=fake_start):
            res = svc.upgrade_seat(self.repo, slug=self.slug)

        self.assertEqual(res.mode, "replaced_legacy_seat")
        self.assertEqual(res.terminal, "t26")
        self.assertEqual(len(launched), 1)
        s_argv = launched[0]
        inner = s_argv[s_argv.index("--") + 1:]
        self.assertEqual(inner[:2], ["zsh", "-ic"])
        self.assertEqual(inner[2].count("my-wrapper"), 1)
        if not osutil.WINDOWS:
            unwrapped = ctx.agents.unwrap_launcher_args("claude", inner)
            assert unwrapped is not None
            self.assertIn("--resume", unwrapped)
            self.assertEqual(unwrapped[unwrapped.index("--resume") + 1], "sess-up-1")
            self.assertIn("--model", unwrapped)
            self.assertEqual(unwrapped[unwrapped.index("--model") + 1], "sonnet")


class ShellLauncherReadinessAndStatusTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="pm-launcher-ready-")
        self.tmp = Path(self._tmp.name).resolve()
        self.repo_dir = self.tmp / "demo"
        self.repo_dir.mkdir()
        self.repo = str(self.repo_dir)
        self.slug = project_slug(self.repo)
        self.clock = FakeClock(datetime.datetime(2026, 6, 1, 12, 0, 0))

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_is_shell_terminal_distinguishes_plain_shell_from_shell_launcher_command(self) -> None:
        # Plain interactive shells
        self.assertTrue(is_shell_terminal({"state": "live", "foreground": {"argv": ["/bin/zsh"]}}))
        self.assertTrue(is_shell_terminal({"state": "live", "foreground": {"argv": ["-zsh"]}}))
        self.assertTrue(is_shell_terminal({"state": "live", "foreground": {"argv": ["/bin/bash", "-l"]}}))
        # Shell launcher running a command (`zsh -ic`, `bash -lc`, `sh -c`) is NOT a plain shell
        self.assertFalse(is_shell_terminal({"state": "live", "foreground": {"argv": ["zsh", "-ic", "my-wrapper --model opus"]}}))
        self.assertFalse(is_shell_terminal({"state": "live", "argv": ["bash", "-lc", "my-wrapper --model opus"]}))
        self.assertFalse(is_shell_terminal({"state": "live", "foreground": {"argv": ["sh", "-c", "my-wrapper"]}}))
        # Seat terminal is never a plain shell even if foreground briefly shows zsh
        self.assertFalse(is_shell_terminal({
            "state": "live",
            "argv": ["python3", "/x/pm.py", "seat", "--repo", "/r", "--kind", "claude", "--", "zsh", "-ic", "my-wrapper"],
            "foreground": {"argv": ["/bin/zsh"]},
        }))

    def test_backfill_pm_status_works_for_shell_launcher_terminal_without_hc_status(self) -> None:
        turn_view = {"turn": {"phase": "idle"}, "supervised": True}
        wrapped_row = {
            "state": "live",
            "argv": ["zsh", "-ic", "my-wrapper --model opus"],
            "foreground": {"argv": ["zsh", "-ic", "my-wrapper --model opus"]},
            "status": None,
        }
        self.assertEqual(
            _backfill_pm_status_from_turn_view(alive=True, status="", turn_view=turn_view, term_row=wrapped_row),
            "idle",
        )
        # Plain interactive shell still refuses backfill.
        plain_shell_row = {"state": "live", "argv": ["-zsh"], "foreground": {"argv": ["-zsh"]}, "status": None}
        self.assertEqual(
            _backfill_pm_status_from_turn_view(alive=True, status="", turn_view=turn_view, term_row=plain_shell_row),
            "",
        )

    def test_rotation_identity_and_ready_marks_with_shell_launcher_and_descendant_pid(self) -> None:
        cfg = {"claude": {"launcher": ["zsh", "-ic", "my-wrapper {args}"]}}
        term = "t30"
        parent_pid = 40001
        child_pid = 40002
        now_ms = int(self.clock.time() * 1000)
        hc = FakeHc(terminals={
            term: {
                "address": term,
                "state": "live",
                "labels": {"pm": self.repo_dir.name, "pm.seat": "1"},
                "status": None,
                "turn": 1,
                "foreground": {"pid": child_pid, "argv": ["zsh", "-ic", "my-wrapper --model opus"]},
                "screen": "Claude Code\n? for shortcuts\n",
            }
        })
        ctx = make_ctx(
            self.tmp / "home",
            hc=hc,
            tui=FakeTui(),
            git=GitRepo(worktree_base=self.tmp / "worktrees"),
            clock=self.clock,
            config=cfg,
            out=StdOutput(),
        )
        reg = {"slug": self.slug, "repo": self.repo, "runtime": "hc", "terminal": term, "agent": "claude", "epoch": 1}
        seat = {"terminal": term, "agent_pid": parent_pid, "kind": "claude", "started_ms": now_ms, "base_turn": 1}
        rot = Rotation(ctx, self.slug, self.repo)

        fake_table = ({parent_pid: (1, parent_pid, "zsh -ic my-wrapper"), child_pid: (parent_pid, child_pid, "claude")}, {})
        with mock.patch("pmlib.osutil.pid_alive", side_effect=lambda p: p in (parent_pid, child_pid)), \
                mock.patch("pmlib.procs._process_table", return_value=fake_table):
            self.assertTrue(rot.identity(reg, seat, hc.terminals[term]))

        # Before 2s grace, READY_MARKS alone does not mark ready (guards against stale screen).
        self.assertFalse(rot.ready(reg, seat, hc.terminals[term]))
        # After 2s grace with no hc status and valid READY_MARKS, ready() returns True.
        self.clock.advance(2.5)
        self.assertTrue(rot.ready(reg, seat, hc.terminals[term]))

        # Stuck screen (trust prompt) still fails ready() even if READY_MARKS were somehow present.
        hc.terminals[term]["screen"] = (
            "Do you trust the files in this folder?\n"
            "❯ 1. Yes, I trust this folder\n"
            "  2. No, exit\n"
            "? for shortcuts\n"
        )
        self.assertFalse(rot.ready(reg, seat, hc.terminals[term]))

    def test_confirm_resume_accepts_ready_marks_for_descendant_pid_under_shell_launcher(self) -> None:
        term = "t31"
        shell_pid = 50001
        agent_pid = 50002
        now_ms = int(self.clock.time() * 1000)
        hc = FakeHc(terminals={
            term: {
                "address": term,
                "state": "live",
                "status": None,
                "foreground": {"pid": agent_pid, "argv": ["claude", "--resume", "s1"]},
                "screen": "bypass permissions on\n? for shortcuts\n",
            }
        })
        ctx = make_ctx(
            self.tmp / "home",
            hc=hc,
            tui=FakeTui(),
            git=GitRepo(worktree_base=self.tmp / "worktrees"),
            clock=self.clock,
            config={"claude": {"launcher": ["zsh", "-ic", "my-wrapper {args}"]}},
            out=StdOutput(),
        )
        proc = types.SimpleNamespace(pid=shell_pid, poll=lambda: None)
        fake_table = ({shell_pid: (1, shell_pid, "zsh -ic my-wrapper"), agent_pid: (shell_pid, agent_pid, "claude")}, {})
        with mock.patch("pmlib.osutil.pid_alive", side_effect=lambda p: p in (shell_pid, agent_pid)), \
                mock.patch("pmlib.procs._process_table", return_value=fake_table):
            ok, how = dormancy_mod.confirm_resume(
                ctx, proc, term, "claude", now_ms, wait=5.0, poll=0.5, grace=1.0, baseline_screen="",
            )
        self.assertTrue(ok)
        self.assertEqual(how, "ready")

    def test_wait_seat_session_accepts_ready_marks_without_hc_status(self) -> None:
        term = "t32"
        hc = FakeHc(terminals={
            term: {
                "address": term,
                "state": "live",
                "status": None,
                "turn": 1,
                "screen": "Claude ready\n? for shortcuts\n",
            }
        })
        ctx = make_ctx(
            self.tmp / "home",
            hc=hc,
            tui=FakeTui(),
            git=GitRepo(worktree_base=self.tmp / "worktrees"),
            clock=self.clock,
            config={"claude": {"launcher": ["zsh", "-ic", "my-wrapper {args}"]}},
            out=StdOutput(),
            pane=f"hc:{term}",
        )
        polls = [None] * 15 + [0]
        idx = [0]

        def poll():
            i = idx[0]
            idx[0] += 1
            return polls[i] if i < len(polls) else 0

        proc = types.SimpleNamespace(pid=60001, poll=poll)
        started, reason = seat_mod._wait_seat_session(
            self.repo, proc, "claude", base_turn=1, rotated_in=True, stopping=[False], slug=self.slug, ctx=ctx
        )
        self.assertTrue(started)
        self.assertEqual(reason, "")

    def test_default_without_launcher_keeps_strict_rotation_and_wait_readiness(self) -> None:
        """Without a configured launcher, neither Rotation nor _wait_seat_session uses the launcher-only
        READY_MARKS/descendant-PID paths."""
        term = "t33"
        parent_pid = 70001
        child_pid = 70002
        now_ms = int(self.clock.time() * 1000)
        hc = FakeHc(terminals={
            term: {
                "address": term,
                "state": "live",
                "labels": {"pm": self.repo_dir.name, "pm.seat": "1"},
                "status": None,
                "turn": 1,
                "foreground": {"pid": child_pid, "argv": ["claude", "--model", "opus"]},
                "screen": "Claude Code\n? for shortcuts\n",
            }
        })
        ctx = make_ctx(
            self.tmp / "home",
            hc=hc,
            tui=FakeTui(),
            git=GitRepo(worktree_base=self.tmp / "worktrees"),
            clock=self.clock,
            config={},
            out=StdOutput(),
            pane=f"hc:{term}",
        )
        reg = {"slug": self.slug, "repo": self.repo, "runtime": "hc", "terminal": term, "agent": "claude", "epoch": 1}
        seat = {"terminal": term, "agent_pid": parent_pid, "kind": "claude", "started_ms": now_ms, "base_turn": 1}
        rot = Rotation(ctx, self.slug, self.repo)

        fake_table = ({parent_pid: (1, parent_pid, "wrapper"), child_pid: (parent_pid, child_pid, "claude")}, {})
        with mock.patch("pmlib.osutil.pid_alive", side_effect=lambda p: p in (parent_pid, child_pid)), \
                mock.patch("pmlib.procs._process_table", return_value=fake_table):
            self.assertFalse(rot.identity(reg, seat, hc.terminals[term]))

        self.clock.advance(5.0)
        self.assertFalse(rot.ready(reg, seat, hc.terminals[term]))

        proc = types.SimpleNamespace(pid=70001, poll=lambda: None)
        with mock.patch("pmlib.osutil.stop_pid_group") as stop_mock:
            started, reason = seat_mod._wait_seat_session(
                self.repo, proc, "claude", base_turn=1, rotated_in=True, stopping=[False], slug=self.slug, ctx=ctx
            )
        self.assertFalse(started)
        self.assertIn("did not start work", reason)
        stop_mock.assert_called_once_with(70001)

    def test_confirm_resume_rejects_stale_ready_marks_before_shell_handoff_even_if_rc_prints(self) -> None:
        """Old READY_MARKS left on screen while zsh is still initializing (even if rc prints new lines)
        must never trigger premature readiness before the target agent process is live."""
        term = "t34"
        shell_pid = 80001
        now_ms = int(self.clock.time() * 1000)
        screens = [
            "Old session\nbypass permissions on\n? for shortcuts\n",
            "Old session\nbypass permissions on\n? for shortcuts\n[rc] loaded env\n",
            "Old session\nbypass permissions on\n? for shortcuts\n[rc] loaded env\n",
        ]
        read_idx = [0]

        class SteppingHc(FakeHc):
            def read(self, t: str, *, lines: int | None = None) -> str:
                i = min(read_idx[0], len(screens) - 1)
                read_idx[0] += 1
                return screens[i]

        hc = SteppingHc(terminals={
            term: {
                "address": term,
                "state": "live",
                "status": None,
                "foreground": {"pid": shell_pid, "argv": ["zsh", "-ic", "set +m; cdc --resume s1"]},
            }
        })
        ctx = make_ctx(
            self.tmp / "home",
            hc=hc,
            tui=FakeTui(),
            git=GitRepo(worktree_base=self.tmp / "worktrees"),
            clock=self.clock,
            config={"claude": {"launcher": ["zsh", "-ic", "cdc {args}"]}},
            out=StdOutput(),
        )
        proc = types.SimpleNamespace(pid=shell_pid, poll=lambda: None)
        # Only zsh + transient rc helper in process table: claude has NOT started yet.
        fake_table = (
            {
                shell_pid: (1, shell_pid, "zsh -ic set +m; cdc --resume s1"),
                shell_pid + 1: (shell_pid, shell_pid, "git rev-parse --git-dir"),
            },
            {},
        )
        with mock.patch("pmlib.osutil.pid_alive", side_effect=lambda p: p in (shell_pid, shell_pid + 1)), \
                mock.patch("pmlib.procs._process_table", return_value=fake_table):
            ok, how = dormancy_mod.confirm_resume(
                ctx, proc, term, "claude", now_ms, wait=3.0, poll=0.5, grace=1.0,
                baseline_screen=screens[0],
            )
        self.assertFalse(ok)
        self.assertIn("not ready", how)

    def test_confirm_resume_rejects_unchanged_stale_marks_after_handoff_until_fresh_output(self) -> None:
        """Even after claude starts as a descendant, stale READY_MARKS unchanged since before handoff
        must be rejected until the screen clears or renders new post-handoff output."""
        term = "t35"
        shell_pid = 81001
        agent_pid = 81002
        now_ms = int(self.clock.time() * 1000)
        stale = "Previous session\nbypass permissions on\n? for shortcuts\n"
        hc = FakeHc(terminals={
            term: {
                "address": term,
                "state": "live",
                "status": None,
                "foreground": {"pid": shell_pid, "argv": ["zsh", "-ic", "set +m; cdc --resume s1"]},
                "screen": stale,
            }
        })
        ctx = make_ctx(
            self.tmp / "home",
            hc=hc,
            tui=FakeTui(),
            git=GitRepo(worktree_base=self.tmp / "worktrees"),
            clock=self.clock,
            config={"claude": {"launcher": ["zsh", "-ic", "cdc {args}"]}},
            out=StdOutput(),
        )
        proc = types.SimpleNamespace(pid=shell_pid, poll=lambda: None)
        fake_table = (
            {
                shell_pid: (1, shell_pid, "zsh -ic set +m; cdc --resume s1"),
                agent_pid: (shell_pid, shell_pid, "claude --resume s1"),
            },
            {},
        )
        # 1. Screen never changes from stale -> must fail closed.
        with mock.patch("pmlib.osutil.pid_alive", side_effect=lambda p: p in (shell_pid, agent_pid)), \
                mock.patch("pmlib.procs._process_table", return_value=fake_table):
            ok_stale, how_stale = dormancy_mod.confirm_resume(
                ctx, proc, term, "claude", now_ms, wait=3.0, poll=0.5, grace=1.0, baseline_screen=stale,
            )
        self.assertFalse(ok_stale)
        self.assertIn("not ready", how_stale)

        # 2. Screen transitions: stale (while zsh still loading) -> cleared -> fresh claude prompt -> ready.
        phase = [0]
        seq_screens = [
            stale,
            stale + "[rc] path ready\n",
            "Loading resumed session...",
            "Resumed session s1\n> \nbypass permissions on\n? for shortcuts\n",
        ]

        class EvolvingHc(FakeHc):
            def read(self, t: str, *, lines: int | None = None) -> str:
                return seq_screens[min(phase[0], len(seq_screens) - 1)]

        hc2 = EvolvingHc(terminals={
            term: {
                "address": term,
                "state": "live",
                "status": None,
                "foreground": {"pid": shell_pid, "argv": ["zsh", "-ic", "set +m; cdc --resume s1"]},
            }
        })
        ctx2 = make_ctx(
            self.tmp / "home",
            hc=hc2,
            tui=FakeTui(),
            git=GitRepo(worktree_base=self.tmp / "worktrees"),
            clock=self.clock,
            config={"claude": {"launcher": ["zsh", "-ic", "cdc {args}"]}},
            out=StdOutput(),
        )
        orig_sleep = self.clock.sleep

        def advance_phase(dt: float) -> None:
            orig_sleep(dt)
            phase[0] += 1

        def dynamic_table():
            if phase[0] < 2:
                return ({shell_pid: (1, shell_pid, "zsh -ic set +m; cdc --resume s1")}, {})
            return fake_table

        with mock.patch.object(self.clock, "sleep", side_effect=advance_phase), \
                mock.patch("pmlib.osutil.pid_alive", side_effect=lambda p: p in (shell_pid, agent_pid)), \
                mock.patch("pmlib.procs._process_table", side_effect=dynamic_table):
            ok_fresh, how_fresh = dormancy_mod.confirm_resume(
                ctx2, proc, term, "claude", now_ms, wait=6.0, poll=0.5, grace=1.0, baseline_screen=stale,
            )
        self.assertTrue(ok_fresh)
        self.assertEqual(how_fresh, "ready")
        # Must not have declared ready before phase 3 (fresh screen appeared and stabilized).
        self.assertGreaterEqual(phase[0], 3)

    def test_confirm_resume_rejects_stuck_screen_and_keeps_no_launcher_parity(self) -> None:
        term = "t36"
        shell_pid = 82001
        agent_pid = 82002
        now_ms = int(self.clock.time() * 1000)
        trust_screen = (
            "Do you trust the files in this folder?\n"
            "❯ 1. Yes, I trust this folder\n"
            "  2. No, exit\n"
            "? for shortcuts\n"
        )
        hc_stuck = FakeHc(terminals={
            term: {
                "address": term,
                "state": "live",
                "status": None,
                "foreground": {"pid": agent_pid, "argv": ["claude", "--resume", "s1"]},
                "screen": trust_screen,
            }
        })
        ctx_launcher = make_ctx(
            self.tmp / "home",
            hc=hc_stuck,
            tui=FakeTui(),
            git=GitRepo(worktree_base=self.tmp / "worktrees"),
            clock=self.clock,
            config={"claude": {"launcher": ["zsh", "-ic", "cdc {args}"]}},
            out=StdOutput(),
        )
        proc = types.SimpleNamespace(pid=shell_pid, poll=lambda: None)
        fake_table = (
            {shell_pid: (1, shell_pid, "zsh -ic set +m; cdc"), agent_pid: (shell_pid, shell_pid, "claude")},
            {},
        )
        with mock.patch("pmlib.osutil.pid_alive", side_effect=lambda p: p in (shell_pid, agent_pid)), \
                mock.patch("pmlib.procs._process_table", return_value=fake_table):
            ok_stuck, _ = dormancy_mod.confirm_resume(
                ctx_launcher, proc, term, "claude", now_ms, wait=2.5, poll=0.5, grace=1.0, baseline_screen="",
            )
        self.assertFalse(ok_stuck)

        # Without a configured launcher, confirm_resume preserves its direct fg.pid == proc.pid + READY_MARKS path.
        hc_direct = FakeHc(terminals={
            term: {
                "address": term,
                "state": "live",
                "status": None,
                "foreground": {"pid": agent_pid, "argv": ["claude", "--resume", "s1"]},
                "screen": "bypass permissions on\n? for shortcuts\n",
            }
        })
        ctx_plain = make_ctx(
            self.tmp / "home",
            hc=hc_direct,
            tui=FakeTui(),
            git=GitRepo(worktree_base=self.tmp / "worktrees"),
            clock=self.clock,
            config={},
            out=StdOutput(),
        )
        proc_direct = types.SimpleNamespace(pid=agent_pid, poll=lambda: None)
        ok_plain, how_plain = dormancy_mod.confirm_resume(
            ctx_plain, proc_direct, term, "claude", now_ms, wait=3.0, poll=0.5, grace=1.0,
        )
        self.assertTrue(ok_plain)
        self.assertEqual(how_plain, "ready")

    def test_rotation_ready_and_wait_seat_session_reject_stale_pre_screen_marks(self) -> None:
        cfg = {"claude": {"launcher": ["zsh", "-ic", "cdc {args}"]}}
        term = "t37"
        now_ms = int(self.clock.time() * 1000)
        stale = "Old Claude output\n? for shortcuts\n"
        stale_sha = hashlib.sha256("\n".join(line.rstrip() for line in stale.splitlines()).strip().encode("utf-8")).hexdigest()
        hc = FakeHc(terminals={
            term: {
                "address": term,
                "state": "live",
                "labels": {"pm": self.repo_dir.name, "pm.seat": "1"},
                "status": None,
                "turn": 1,
                "screen": stale,
            }
        })
        ctx = make_ctx(
            self.tmp / "home",
            hc=hc,
            tui=FakeTui(),
            git=GitRepo(worktree_base=self.tmp / "worktrees"),
            clock=self.clock,
            config=cfg,
            out=StdOutput(),
            pane=f"hc:{term}",
        )
        reg = {"slug": self.slug, "repo": self.repo, "runtime": "hc", "terminal": term, "agent": "claude", "epoch": 1}
        seat = {
            "terminal": term, "agent_pid": 83001, "kind": "claude",
            "started_ms": now_ms, "base_turn": 1, "pre_screen_sha": stale_sha,
        }
        rot = Rotation(ctx, self.slug, self.repo)
        self.clock.advance(3.0)
        # Unchanged stale screen matches pre_screen_sha -> rejected.
        self.assertFalse(rot.ready(reg, seat, hc.terminals[term]))
        # Fresh screen differs from pre_screen_sha -> accepted.
        hc.terminals[term]["screen"] = "New Claude session\n? for shortcuts\n"
        self.assertTrue(rot.ready(reg, seat, hc.terminals[term]))

        # _wait_seat_session with baseline_screen containing stale marks rejects unchanged screen.
        hc.terminals[term]["screen"] = stale
        proc = types.SimpleNamespace(pid=83001, poll=lambda: None)
        with mock.patch("pmlib.osutil.stop_pid_group") as stop_mock:
            started, reason = seat_mod._wait_seat_session(
                self.repo, proc, "claude", base_turn=1, rotated_in=True, stopping=[False],
                slug=self.slug, ctx=ctx, baseline_screen=stale,
            )
        self.assertFalse(started)
        self.assertIn("did not start work", reason)
        stop_mock.assert_called_once_with(83001)

    def test_seat_code_upgrade_reload_injects_set_plus_m_for_legacy_wrapped_shells_idempotently(self) -> None:
        """When `pm.py seat` consumes a `seat-reload.json` inherited from an older seat whose wrapped
        `zsh -ic` / `bash -ic` argv lacks `set +m; `, `service.py` upgrades it before spawning and keeps
        already-upgraded argvs idempotent."""
        cases = [
            (
                "legacy-zsh-with-launcher",
                {"claude": {"launcher": ["zsh", "-ic", "cdc {args}"]}},
                ["zsh", "-ic", "cdc --model opus --resume sess-1"],
                ["zsh", "-ic", "set +m; cdc --model opus --resume sess-1"],
            ),
            (
                "legacy-bash-with-launcher",
                {"claude": {"launcher": ["bash", "-ic", "my-claude {args}"]}},
                ["bash", "-ic", "my-claude --model opus --resume sess-2"],
                ["bash", "-ic", "set +m; my-claude --model opus --resume sess-2"],
            ),
            (
                "already-upgraded-zsh-idempotent",
                {"claude": {"launcher": ["zsh", "-ic", "cdc {args}"]}},
                ["zsh", "-ic", "set +m; cdc --model opus --resume sess-3"],
                ["zsh", "-ic", "set +m; cdc --model opus --resume sess-3"],
            ),
            (
                "legacy-bash-without-launcher-config",
                {},
                ["/bin/bash", "-ic", "legacy-wrap --resume sess-4"],
                ["/bin/bash", "-ic", "set +m; legacy-wrap --resume sess-4"],
            ),
        ]
        for label, cfg, reload_argv, expected_argv in cases:
            with self.subTest(label=label):
                sub_tmp = self.tmp / f"reload-{label}"
                sub_repo = sub_tmp / "repo"
                sub_repo.mkdir(parents=True)
                slug = project_slug(str(sub_repo))
                term = "t42"
                ctx = make_ctx(
                    sub_tmp / "home",
                    hc=FakeHc(terminals={
                        term: {
                            "address": term,
                            "state": "live",
                            "labels": {"pm": sub_repo.name, "pm.seat": "1"},
                            "status": {"state": "idle", "app": "claude-code"},
                            "turn": 1,
                        }
                    }),
                    tui=FakeTui(),
                    git=GitRepo(worktree_base=sub_tmp / "worktrees"),
                    clock=self.clock,
                    config=cfg,
                    out=StdOutput(),
                    pane=f"hc:{term}",
                )
                ctx.home.registrations.mkdir(parents=True, exist_ok=True)
                ctx.home.registration(slug).write_text(json.dumps({
                    "slug": slug, "project": sub_repo.name, "repo": str(sub_repo),
                    "name": pm_name(str(sub_repo)), "pane": f"hc:{term}", "runtime": "hc",
                    "terminal": term, "agent": "claude", "seat": True, "epoch": 1,
                }), encoding="utf-8")
                seat_mod.write_seat_reload(
                    str(sub_repo),
                    {
                        "mode": "resume",
                        "seq": 1,
                        "terminal": term,
                        "reason": "code_upgrade",
                        "spec": {
                            "argv": list(reload_argv),
                            "kind": "claude",
                            "prompt": "",
                            "rotated_in": False,
                            "is_fallback": False,
                            "resume_of": "sess-old",
                            "reloaded_resume": True,
                            "reload_reason": "code_upgrade",
                        },
                    },
                    slug=slug,
                    ctx=ctx,
                )
                spawned: list[list[str]] = []

                def _fake_spawn(argv: list[str], cwd: str, env: dict[str, str], **_kw: object) -> types.SimpleNamespace:
                    spawned.append(list(argv))
                    return types.SimpleNamespace(pid=99001, poll=lambda: 0, wait=lambda: 0)

                svc = ManagerSessions(ctx)
                with (
                    mock.patch("pmlib.manager.service._spawn_seat_child", side_effect=_fake_spawn),
                    mock.patch("pmlib.manager.service._wait_seat_session", return_value=(True, "")),
                    mock.patch("pmlib.manager.service._drain_seat_child"),
                    mock.patch("pmlib.project.dormancy.confirm_resume", return_value=(True, "ready")),
                ):
                    res = svc.seat(str(sub_repo), reload_argv, slug=slug, kind="claude", no_shell=True)
                self.assertEqual(res.exit_code, 0)
                self.assertEqual(spawned, [expected_argv])
                self.assertEqual(spawned[0][2].count("set +m;"), 1)


@unittest.skipIf(osutil.WINDOWS, "POSIX process-group and PTY isolation tests")
class SplitPgidAndPtyTeardownTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="pm-split-pgid-")
        self.tmp = Path(self._tmp.name).resolve()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_stop_pid_group_kills_and_waits_for_setpgid_and_setsid_descendants(self) -> None:
        """When a launcher parent exits immediately on SIGTERM while descendants moved into
        independent pgids via os.setpgid(0, 0) and os.setsid() (and ignore SIGTERM),
        stop_pid_group must kill and wait for the entire descendant tree before returning."""
        info_file = self.tmp / "pids.json"
        parent_script = self.tmp / "parent.py"
        parent_script.write_text(
            "import json, os, signal, subprocess, sys, time\n"
            "info_path = sys.argv[1]\n"
            "child_code = (\n"
            "    'import os, signal, time; '\n"
            "    'signal.signal(signal.SIGTERM, signal.SIG_IGN); '\n"
            "    'time.sleep(60)'\n"
            ")\n"
            "c_pgid = subprocess.Popen([sys.executable, '-c', child_code], preexec_fn=lambda: os.setpgid(0, 0))\n"
            "c_sid = subprocess.Popen([sys.executable, '-c', child_code], preexec_fn=os.setsid)\n"
            "with open(info_path, 'w', encoding='utf-8') as f:\n"
            "    json.dump({\n"
            "        'parent': os.getpid(), 'parent_pgid': os.getpgrp(),\n"
            "        'setpgid_pid': c_pgid.pid, 'setpgid_pgid': os.getpgid(c_pgid.pid),\n"
            "        'setsid_pid': c_sid.pid, 'setsid_pgid': os.getpgid(c_sid.pid),\n"
            "    }, f)\n"
            "signal.signal(signal.SIGTERM, lambda *_: os._exit(0))\n"
            "time.sleep(60)\n",
            encoding="utf-8",
        )
        parent = subprocess.Popen(
            [sys.executable, str(parent_script), str(info_file)],
            preexec_fn=lambda: os.setpgid(0, 0),
        )
        pids: dict[str, int] = {}
        try:
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                if info_file.is_file():
                    with contextlib.suppress(ValueError, OSError):
                        pids = json.loads(info_file.read_text(encoding="utf-8"))
                        if pids.get("setsid_pid"):
                            break
                time.sleep(0.05)
            self.assertTrue(pids, "test helper did not write child PIDs")
            self.assertNotEqual(pids["setpgid_pgid"], pids["parent_pgid"])
            self.assertNotEqual(pids["setsid_pgid"], pids["parent_pgid"])
            self.assertTrue(osutil.pid_alive(pids["setpgid_pid"]))
            self.assertTrue(osutil.pid_alive(pids["setsid_pid"]))

            osutil.stop_pid_group(parent.pid, grace=0.3, kill_grace=2.0)
            parent.wait(timeout=3)

            # Both independent-pgid and independent-session descendants must already be dead.
            self.assertFalse(osutil.pid_alive(pids["parent"]))
            self.assertFalse(osutil.pid_alive(pids["setpgid_pid"]))
            self.assertFalse(osutil.pid_alive(pids["setsid_pid"]))
        finally:
            for key in ("parent", "setpgid_pid", "setsid_pid"):
                p = pids.get(key)
                if p:
                    with contextlib.suppress(OSError):
                        os.kill(p, signal.SIGKILL)
            with contextlib.suppress(Exception):
                parent.wait(timeout=2)

    def test_drain_seat_child_kills_split_foreground_pgid_left_on_pty(self) -> None:
        """Simulate a shell launcher that already exited while leaving an orphaned child holding the
        seat PTY's foreground pgid (`tcsetpgrp`): `_drain_seat_child` must reap it before returning."""
        import fcntl
        import pty
        import termios

        info_file = self.tmp / "pty_pids.json"
        driver = self.tmp / "pty_driver.py"
        driver.write_text(
            "import fcntl, json, os, signal, subprocess, sys, termios, time\n"
            "sys.path.insert(0, sys.argv[1])\n"
            "from pmlib import osutil\n"
            "from pmlib.manager.seat import _drain_seat_child\n"
            "os.setsid()\n"
            "fcntl.ioctl(0, termios.TIOCSCTTY, 0)\n"
            "tty_fd = os.dup(0)\n"
            "signal.signal(signal.SIGTTOU, signal.SIG_IGN)\n"
            "signal.signal(signal.SIGTTIN, signal.SIG_IGN)\n"
            "launcher_code = (\n"
            "    'import json, os, signal, subprocess, sys, time; '\n"
            "    'orphan = subprocess.Popen([sys.executable, \"-c\", '\n"
            "    '\"import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)\"], '\n"
            "    'preexec_fn=lambda: (os.setpgid(0, 0), os.tcsetpgrp(0, os.getpid()))); '\n"
            "    'open(sys.argv[1], \"w\").write(json.dumps({\"shell\": os.getpid(), \"orphan\": orphan.pid, '\n"
            "    '\"orphan_pgid\": os.getpgid(orphan.pid)})); '\n"
            "    'time.sleep(0.1)'\n"
            ")\n"
            "proc = subprocess.Popen([sys.executable, '-c', launcher_code, sys.argv[2]], preexec_fn=lambda: os.setpgid(0, 0))\n"
            "proc.wait(timeout=5)\n"
            "data = json.loads(open(sys.argv[2]).read())\n"
            "orphan_alive_before = osutil.pid_alive(data['orphan'])\n"
            "_drain_seat_child(proc.pid, tty_fd)\n"
            "orphan_alive_after = osutil.pid_alive(data['orphan'])\n"
            "os.close(tty_fd)\n"
            "print(json.dumps({'before': orphan_alive_before, 'after': orphan_alive_after, **data}))\n",
            encoding="utf-8",
        )
        master, slave = pty.openpty()
        try:
            res_proc = subprocess.Popen(
                [sys.executable, str(driver), str(SCRIPTS_DIR), str(info_file)],
                stdin=slave, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            os.close(slave)
            slave = -1
            out, err = res_proc.communicate(timeout=15)
            self.assertEqual(res_proc.returncode, 0, msg=f"driver failed: {err}")
            payload = json.loads(out.strip().splitlines()[-1])
            self.assertTrue(payload["before"], "orphan should still be alive right after launcher exited")
            self.assertFalse(payload["after"], "orphan must be dead after _drain_seat_child")
            self.assertFalse(osutil.pid_alive(payload["orphan"]))
        finally:
            if slave >= 0:
                os.close(slave)
            os.close(master)

    def test_zsh_interactive_launch_wrap_disables_job_control_without_breaking_functions(self) -> None:
        """Real `zsh -ic` wrapped by `launch_wrap` runs a `.zshrc` function whose child stays in the
        exact same process group as `zsh` (preventing pgid split)."""
        zsh_bin = shutil.which("zsh")
        if not zsh_bin:
            self.skipTest("zsh not installed")
        import fcntl
        import pty
        import select
        import termios

        zdot = self.tmp / "zdot"
        zdot.mkdir()
        probe = self.tmp / "probe.py"
        probe.write_text(
            "import json, os, sys\n"
            "print(json.dumps({'pid': os.getpid(), 'pgid': os.getpgrp(), 'argv': sys.argv[1:]}))\n",
            encoding="utf-8",
        )
        (zdot / ".zshrc").write_text(
            f'cdc() {{ {shlex.quote(sys.executable)} {shlex.quote(str(probe))} "$@"; }}\n',
            encoding="utf-8",
        )
        cfg = {"claude": {"launcher": [zsh_bin, "-ic", "cdc {args}"]}}
        wrapped = agents_base.launch_wrap("claude", ["claude", "--model", "opus", "--", "hello"], cfg=cfg)
        self.assertTrue(wrapped[2].startswith("set +m; cdc "))

        master, slave = pty.openpty()
        env = dict(os.environ, ZDOTDIR=str(zdot))

        def _pre() -> None:
            os.setsid()
            fcntl.ioctl(0, termios.TIOCSCTTY, 0)

        try:
            proc = subprocess.Popen(wrapped, stdin=slave, stdout=slave, stderr=slave, env=env, preexec_fn=_pre)
            os.close(slave)
            slave = -1
            buf = b""
            end = time.monotonic() + 5.0
            while time.monotonic() < end:
                ready, _, _ = select.select([master], [], [], 0.1)
                if ready:
                    try:
                        chunk = os.read(master, 4096)
                        if not chunk:
                            break
                        buf += chunk
                    except OSError:
                        break
                if proc.poll() is not None and not select.select([master], [], [], 0.05)[0]:
                    break
            proc.wait(timeout=3)
        finally:
            if slave >= 0:
                os.close(slave)
            os.close(master)

        text = buf.decode("utf-8", "replace")
        json_lines = [line.strip() for line in text.splitlines() if line.strip().startswith("{") and line.strip().endswith("}")]
        self.assertTrue(json_lines, f"expected JSON probe output, got: {text!r}")
        result = json.loads(json_lines[-1])
        self.assertEqual(result["pgid"], proc.pid, f"child pgid split from zsh pid: {result} vs {proc.pid}")
        self.assertEqual(result["argv"], ["--model", "opus", "--", "hello"])

    def test_stop_pid_group_with_tty_never_kills_independent_pgid_grandparent_on_same_pty(self) -> None:
        """Real private-PTY 4-generation hierarchy (session leader -> grandparent -> parent -> self)
        where every generation has its own distinct PGID on the same controlling TTY:
        `stop_pid_group(..., tty=...)` must kill a victim on that PTY while keeping grandparent
        (2+ hops above self, neither `sid` nor `ppid`) completely untouched."""
        import fcntl
        import pty
        import termios

        driver = self.tmp / "grandparent_driver.py"
        driver.write_text(
            "import fcntl, json, os, signal, subprocess, sys, termios, time\n"
            "from unittest import mock\n"
            "scripts_dir = sys.argv[1]\n"
            "role = sys.argv[2]\n"
            "sys.path.insert(0, scripts_dir)\n"
            "from pmlib import osutil\n"
            "if role == 'leader':\n"
            "    os.setsid()\n"
            "    fcntl.ioctl(0, termios.TIOCSCTTY, 0)\n"
            "    signal.signal(signal.SIGTTOU, signal.SIG_IGN)\n"
            "    signal.signal(signal.SIGTTIN, signal.SIG_IGN)\n"
            "    gp = subprocess.Popen(\n"
            "        [sys.executable, __file__, scripts_dir, 'grandparent', str(os.getpid())],\n"
            "        preexec_fn=lambda: os.setpgid(0, 0),\n"
            "    )\n"
            "    rc = gp.wait(timeout=15)\n"
            "    sys.exit(rc)\n"
            "elif role == 'grandparent':\n"
            "    leader_pid = int(sys.argv[3])\n"
            "    sig_seen = []\n"
            "    signal.signal(signal.SIGTERM, lambda s, _f: sig_seen.append(s))\n"
            "    parent = subprocess.Popen(\n"
            "        [sys.executable, __file__, scripts_dir, 'parent', str(leader_pid), str(os.getpid())],\n"
            "        preexec_fn=lambda: os.setpgid(0, 0),\n"
            "    )\n"
            "    rc = parent.wait(timeout=15)\n"
            "    print(json.dumps({'grandparent_pid': os.getpid(), 'grandparent_pgid': os.getpgrp(),\n"
            "                      'grandparent_sigs': sig_seen, 'parent_rc': rc}), flush=True)\n"
            "    sys.exit(0 if (rc == 0 and not sig_seen) else 1)\n"
            "elif role == 'parent':\n"
            "    leader_pid, gp_pid = int(sys.argv[3]), int(sys.argv[4])\n"
            "    child = subprocess.Popen(\n"
            "        [sys.executable, __file__, scripts_dir, 'child', str(leader_pid), str(gp_pid), str(os.getpid())],\n"
            "        preexec_fn=lambda: os.setpgid(0, 0),\n"
            "    )\n"
            "    sys.exit(child.wait(timeout=15))\n"
            "elif role == 'child':\n"
            "    leader_pid, gp_pid, parent_pid = int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])\n"
            "    tty_name = os.ttyname(0)\n"
            "    victim = subprocess.Popen(\n"
            "        [sys.executable, '-c', 'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)'],\n"
            "        preexec_fn=lambda: os.setpgid(0, 0),\n"
            "    )\n"
            "    try:\n"
            "        ppids, ppgids = osutil._protected_lineage()\n"
            "        assert gp_pid in ppids and gp_pid in ppgids, f'gp missing from lineage: {gp_pid} vs {ppids} {ppgids}'\n"
            "        assert leader_pid in ppids and parent_pid in ppids\n"
            "        # Also verify the targeted `ps -p` fallback when libproc is unavailable.\n"
            "        with mock.patch.object(osutil, '_darwin_libproc', return_value=None):\n"
            "            fb_pids, fb_pgids = osutil._protected_lineage()\n"
            "        assert gp_pid in fb_pids and gp_pid in fb_pgids, f'gp missing in fallback: {gp_pid} vs {fb_pids} {fb_pgids}'\n"
            "        osutil.stop_pid_group(victim.pid, grace=0.25, kill_grace=1.5, tty=tty_name)\n"
            "        victim.wait(timeout=3)\n"
            "        assert not osutil.pid_alive(victim.pid), 'victim should be dead'\n"
            "        assert osutil.pid_alive(gp_pid), 'grandparent must remain alive'\n"
            "        print(json.dumps({'victim_dead': not osutil.pid_alive(victim.pid),\n"
            "                          'gp_alive': osutil.pid_alive(gp_pid),\n"
            "                          'gp_protected': gp_pid in ppids and gp_pid in ppgids,\n"
            "                          'fb_protected': gp_pid in fb_pids and gp_pid in fb_pgids}), flush=True)\n"
            "    finally:\n"
            "        if victim.poll() is None:\n"
            "            victim.kill(); victim.wait(timeout=2)\n",
            encoding="utf-8",
        )
        master, slave = pty.openpty()
        try:
            proc = subprocess.Popen(
                [sys.executable, str(driver), str(SCRIPTS_DIR), "leader"],
                stdin=slave, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            os.close(slave)
            slave = -1
            out, err = proc.communicate(timeout=20)
            self.assertEqual(proc.returncode, 0, msg=f"driver failed (rc={proc.returncode}): stdout={out!r} stderr={err!r}")
            rows = [json.loads(line) for line in out.strip().splitlines() if line.strip().startswith("{")]
            self.assertEqual(len(rows), 2, msg=f"unexpected output: {out!r}")
            child_res, gp_res = rows[0], rows[1]
            self.assertTrue(child_res["victim_dead"])
            self.assertTrue(child_res["gp_alive"])
            self.assertTrue(child_res["gp_protected"])
            self.assertTrue(child_res["fb_protected"])
            self.assertEqual(gp_res["grandparent_sigs"], [])
            self.assertEqual(gp_res["parent_rc"], 0)
        finally:
            if slave >= 0:
                os.close(slave)
            os.close(master)

    def test_drain_seat_child_none_pid_reaps_reclaimed_tty_orphan_without_ps_a(self) -> None:
        """Even after an old seat already reclaimed foreground (`tcsetpgrp(tty, seat_pgid)`) and exited/execv'd
        without knowing the old child PID, `_drain_seat_child(None, tty_fd)` must reap any residual non-ancestor
        orphan still attached to the seat's controlling TTY without ever invoking `ps -A` / `ps -e`."""
        import pty

        driver = self.tmp / "drain_none_driver.py"
        driver.write_text(
            "import fcntl, json, os, signal, subprocess, sys, termios, time\n"
            "sys.path.insert(0, sys.argv[1])\n"
            "from pmlib import osutil\n"
            "from pmlib.manager.seat import _drain_seat_child, _reclaim_tty\n"
            "os.setsid()\n"
            "fcntl.ioctl(0, termios.TIOCSCTTY, 0)\n"
            "tty_fd = os.dup(0)\n"
            "signal.signal(signal.SIGTTOU, signal.SIG_IGN)\n"
            "signal.signal(signal.SIGTTIN, signal.SIG_IGN)\n"
            "orphan = subprocess.Popen(\n"
            "    [sys.executable, '-c', 'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)'],\n"
            "    preexec_fn=lambda: (os.setpgid(0, 0), os.tcsetpgrp(0, os.getpid())),\n"
            ")\n"
            "time.sleep(0.15)\n"
            "# Reclaim TTY foreground just like an older seat does right before os.execv.\n"
            "_reclaim_tty(tty_fd)\n"
            "fg_after_reclaim = os.tcgetpgrp(tty_fd)\n"
            "orig_run = subprocess.run\n"
            "orig_popen = subprocess.Popen\n"
            "ps_calls = []\n"
            "def _spy_run(cmd, *a, **kw):\n"
            "    if isinstance(cmd, (list, tuple)) and cmd and str(cmd[0]).endswith('ps'):\n"
            "        ps_calls.append(list(cmd))\n"
            "    return orig_run(cmd, *a, **kw)\n"
            "def _spy_popen(cmd, *a, **kw):\n"
            "    if isinstance(cmd, (list, tuple)) and cmd and str(cmd[0]).endswith('ps'):\n"
            "        ps_calls.append(list(cmd))\n"
            "    return orig_popen(cmd, *a, **kw)\n"
            "subprocess.run = _spy_run\n"
            "subprocess.Popen = _spy_popen\n"
            "before = osutil.pid_alive(orphan.pid)\n"
            "try:\n"
            "    _drain_seat_child(None, tty_fd)\n"
            "finally:\n"
            "    subprocess.run = orig_run\n"
            "    subprocess.Popen = orig_popen\n"
            "orphan.wait(timeout=3)\n"
            "after = osutil.pid_alive(orphan.pid)\n"
            "os.close(tty_fd)\n"
            "print(json.dumps({\n"
            "    'before': before,\n"
            "    'after': after,\n"
            "    'reclaimed': fg_after_reclaim == os.getpgrp(),\n"
            "    'ps_calls': ps_calls,\n"
            "    'orphan': orphan.pid,\n"
            "}), flush=True)\n",
            encoding="utf-8",
        )
        master, slave = pty.openpty()
        try:
            proc = subprocess.Popen(
                [sys.executable, str(driver), str(SCRIPTS_DIR)],
                stdin=slave, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            os.close(slave)
            slave = -1
            out, err = proc.communicate(timeout=15)
            self.assertEqual(proc.returncode, 0, msg=f"driver failed: stdout={out!r} stderr={err!r}")
            payload = json.loads(out.strip().splitlines()[-1])
            self.assertTrue(payload["reclaimed"], "foreground pgid should have been reclaimed before drain")
            self.assertTrue(payload["before"], "orphan must be alive before startup TTY drain")
            self.assertFalse(payload["after"], "orphan must be dead after _drain_seat_child(None, tty_fd)")
            self.assertFalse(osutil.pid_alive(payload["orphan"]))
            for call in payload["ps_calls"]:
                self.assertFalse(
                    any(tok in ("-A", "-e", "-ax", "ax", "-axww") for tok in call),
                    f"forbidden global ps scan observed: {call}",
                )
        finally:
            if slave >= 0:
                os.close(slave)
            os.close(master)

    def test_stop_pid_group_none_pid_with_tty_never_kills_protected_ancestors(self) -> None:
        """Calling `stop_pid_group(None, tty=...)` (the startup TTY-only drain path) in a 4-generation
        same-PTY hierarchy must kill the orphan victim while keeping leader/grandparent/parent untouched."""
        import pty

        driver = self.tmp / "none_pid_ancestors.py"
        driver.write_text(
            "import fcntl, json, os, signal, subprocess, sys, termios\n"
            "scripts_dir = sys.argv[1]\n"
            "role = sys.argv[2]\n"
            "sys.path.insert(0, scripts_dir)\n"
            "from pmlib import osutil\n"
            "if role == 'leader':\n"
            "    os.setsid()\n"
            "    fcntl.ioctl(0, termios.TIOCSCTTY, 0)\n"
            "    signal.signal(signal.SIGTTOU, signal.SIG_IGN)\n"
            "    signal.signal(signal.SIGTTIN, signal.SIG_IGN)\n"
            "    gp = subprocess.Popen([sys.executable, __file__, scripts_dir, 'grandparent'], preexec_fn=lambda: os.setpgid(0, 0))\n"
            "    sys.exit(gp.wait(timeout=15))\n"
            "elif role == 'grandparent':\n"
            "    sigs = []\n"
            "    signal.signal(signal.SIGTERM, lambda s, _f: sigs.append(s))\n"
            "    parent = subprocess.Popen([sys.executable, __file__, scripts_dir, 'parent', str(os.getpid())], preexec_fn=lambda: os.setpgid(0, 0))\n"
            "    rc = parent.wait(timeout=15)\n"
            "    print(json.dumps({'gp_sigs': sigs, 'parent_rc': rc}), flush=True)\n"
            "    sys.exit(0 if (rc == 0 and not sigs) else 1)\n"
            "elif role == 'parent':\n"
            "    gp_pid = int(sys.argv[3])\n"
            "    child = subprocess.Popen([sys.executable, __file__, scripts_dir, 'child', str(gp_pid)], preexec_fn=lambda: os.setpgid(0, 0))\n"
            "    sys.exit(child.wait(timeout=15))\n"
            "elif role == 'child':\n"
            "    gp_pid = int(sys.argv[3])\n"
            "    tty_name = os.ttyname(0)\n"
            "    victim = subprocess.Popen(\n"
            "        [sys.executable, '-c', 'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)'],\n"
            "        preexec_fn=lambda: os.setpgid(0, 0),\n"
            "    )\n"
            "    try:\n"
            "        osutil.stop_pid_group(None, grace=0.25, kill_grace=1.5, tty=tty_name)\n"
            "        victim.wait(timeout=3)\n"
            "        print(json.dumps({'victim_dead': not osutil.pid_alive(victim.pid), 'gp_alive': osutil.pid_alive(gp_pid)}), flush=True)\n"
            "    finally:\n"
            "        if victim.poll() is None:\n"
            "            victim.kill(); victim.wait(timeout=2)\n",
            encoding="utf-8",
        )
        master, slave = pty.openpty()
        try:
            proc = subprocess.Popen(
                [sys.executable, str(driver), str(SCRIPTS_DIR), "leader"],
                stdin=slave, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            os.close(slave)
            slave = -1
            out, err = proc.communicate(timeout=20)
            self.assertEqual(proc.returncode, 0, msg=f"driver failed: stdout={out!r} stderr={err!r}")
            rows = [json.loads(line) for line in out.strip().splitlines() if line.strip().startswith("{")]
            self.assertEqual(len(rows), 2, msg=f"unexpected output: {out!r}")
            self.assertTrue(rows[0]["victim_dead"])
            self.assertTrue(rows[0]["gp_alive"])
            self.assertEqual(rows[1]["gp_sigs"], [])
            self.assertEqual(rows[1]["parent_rc"], 0)
        finally:
            if slave >= 0:
                os.close(slave)
            os.close(master)

    def test_real_execv_from_legacy_seat_drains_orphan_pty_holder_and_upgrades_zsh_argv(self) -> None:
        """End-to-end old->new `code_upgrade` `os.execv` on a real private PTY:
        an older seat leaves a split-PGID orphan on the TTY, reclaims foreground, writes a legacy
        `seat-reload.json` containing `zsh -ic 'cdc --resume ...'` without `set +m; `, and `os.execv`s
        into the new `pm.py seat`. The new seat must (1) reap the orphan BEFORE spawning the resumed child,
        and (2) automatically inject `set +m; ` so the resumed child runs in zsh's own PGID."""
        zsh_bin = shutil.which("zsh")
        if not zsh_bin:
            self.skipTest("zsh not installed")
        import pty
        import select
        import threading

        repo_dir = self.tmp / "execv-repo"
        repo_dir.mkdir()
        pm_home = self.tmp / "execv-home"
        zdot = self.tmp / "execv-zdot"
        zdot.mkdir()
        slug = project_slug(str(repo_dir))
        proj_dir = pm_home / "projects" / slug
        proj_dir.mkdir(parents=True)
        (pm_home / "pms").mkdir(parents=True)

        orphan_pid_file = self.tmp / "orphan_pid.txt"
        probe_out = self.tmp / "probe_out.json"
        probe_script = self.tmp / "probe.py"
        probe_script.write_text(
            "import json, os, sys\n"
            "sys.path.insert(0, sys.argv[1])\n"
            "from pmlib import osutil\n"
            "orphan_pid = int(open(sys.argv[2], encoding='utf-8').read().strip())\n"
            "seat_state = json.loads(open(sys.argv[4], encoding='utf-8').read()) if os.path.exists(sys.argv[4]) else {}\n"
            "payload = {\n"
            "    'orphan_alive_at_spawn': osutil.pid_alive(orphan_pid),\n"
            "    'probe_pid': os.getpid(),\n"
            "    'probe_pgid': os.getpgrp(),\n"
            "    'probe_ppid': os.getppid(),\n"
            "    'argv': sys.argv[5:],\n"
            "    'seat_state_argv': seat_state.get('argv'),\n"
            "}\n"
            "open(sys.argv[3], 'w', encoding='utf-8').write(json.dumps(payload))\n",
            encoding="utf-8",
        )
        seat_state_path = proj_dir / "seat.json"
        (zdot / ".zshrc").write_text(
            f"cdc() {{ {shlex.quote(sys.executable)} {shlex.quote(str(probe_script))} "
            f"{shlex.quote(str(SCRIPTS_DIR))} {shlex.quote(str(orphan_pid_file))} "
            f"{shlex.quote(str(probe_out))} {shlex.quote(str(seat_state_path))} \"$@\"; }}\n",
            encoding="utf-8",
        )
        (pm_home / "config.json").write_text(
            json.dumps({"claude": {"launcher": [zsh_bin, "-ic", "cdc {args}"]}}),
            encoding="utf-8",
        )
        (pm_home / "pms" / f"{slug}.json").write_text(
            json.dumps({
                "name": pm_name(str(repo_dir)),
                "slug": slug,
                "project": repo_dir.name,
                "repo": str(repo_dir),
                "pane": "hc:t88",
                "runtime": "hc",
                "terminal": "t88",
                "agent": "claude",
                "seat": True,
                "epoch": 1,
            }),
            encoding="utf-8",
        )

        # Simulate the old-version seat process (session leader on this PTY) right before os.execv.
        legacy_seat = self.tmp / "legacy_seat_execv.py"
        legacy_seat.write_text(
            "import fcntl, json, os, signal, subprocess, sys, termios, time\n"
            "os.setsid()\n"
            "fcntl.ioctl(0, termios.TIOCSCTTY, 0)\n"
            "signal.signal(signal.SIGTTOU, signal.SIG_IGN)\n"
            "signal.signal(signal.SIGTTIN, signal.SIG_IGN)\n"
            "orphan = subprocess.Popen(\n"
            "    [sys.executable, '-c', 'import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)'],\n"
            "    preexec_fn=lambda: (os.setpgid(0, 0), os.tcsetpgrp(0, os.getpid())),\n"
            ")\n"
            "open(sys.argv[1], 'w', encoding='utf-8').write(str(orphan.pid))\n"
            "time.sleep(0.15)\n"
            "# Old seat reclaims TTY foreground before execv without killing the split-PGID orphan.\n"
            "os.tcsetpgrp(0, os.getpgrp())\n"
            "reload_payload = {\n"
            "    'mode': 'resume',\n"
            "    'seq': 1,\n"
            "    'terminal': '',\n"
            "    'reason': 'code_upgrade',\n"
            "    'created_ts': time.time(),\n"
            "    'spec': {\n"
            "        'argv': [sys.argv[4], '-ic', 'cdc --model opus --resume sess-804'],\n"
            "        'kind': 'claude',\n"
            "        'prompt': '',\n"
            "        'rotated_in': False,\n"
            "        'is_fallback': False,\n"
            "        'resume_of': '',\n"
            "        'reloaded_resume': False,\n"
            "    },\n"
            "}\n"
            "open(sys.argv[2], 'w', encoding='utf-8').write(json.dumps(reload_payload))\n"
            "cmd = [\n"
            "    sys.executable, sys.argv[3], '--home', sys.argv[5],\n"
            "    'seat', '--repo', sys.argv[6], '--slug', sys.argv[7], '--kind', 'claude', '--no-shell',\n"
            "    '--', sys.argv[4], '-ic', 'cdc --model opus --resume sess-804',\n"
            "]\n"
            "os.execv(cmd[0], cmd)\n",
            encoding="utf-8",
        )

        env = {
            k: os.environ[k]
            for k in ("PATH", "LANG", "LC_ALL", "TERM", "TMPDIR")
            if k in os.environ
        }
        env["HOME"] = str(self.tmp)
        env["PM_HOME"] = str(pm_home)
        env["ZDOTDIR"] = str(zdot)

        master, slave = pty.openpty()
        stop_drain = threading.Event()

        def _drain_master() -> None:
            while not stop_drain.is_set():
                try:
                    ready, _, _ = select.select([master], [], [], 0.05)
                except (OSError, ValueError):
                    break
                if ready:
                    try:
                        chunk = os.read(master, 4096)
                        if not chunk:
                            break
                    except OSError:
                        break

        drain_thread = threading.Thread(target=_drain_master, daemon=True)
        drain_thread.start()
        orphan_pid: int | None = None
        proc: subprocess.Popen | None = None
        try:
            proc = subprocess.Popen(
                [
                    sys.executable,
                    str(legacy_seat),
                    str(orphan_pid_file),
                    str(proj_dir / "seat-reload.json"),
                    str(SCRIPTS_DIR / "pm.py"),
                    zsh_bin,
                    str(pm_home),
                    str(repo_dir),
                    slug,
                ],
                stdin=slave,
                stdout=slave,
                stderr=slave,
                env=env,
            )
            os.close(slave)
            slave = -1
            rc = proc.wait(timeout=20)
            self.assertEqual(rc, 0, f"upgraded seat exited with rc={rc}")
            self.assertTrue(orphan_pid_file.is_file(), "legacy seat did not record orphan PID")
            orphan_pid = int(orphan_pid_file.read_text(encoding="utf-8").strip())
            self.assertTrue(probe_out.is_file(), "upgraded seat did not execute resumed zsh probe")
            result = json.loads(probe_out.read_text(encoding="utf-8"))
            self.assertFalse(
                result["orphan_alive_at_spawn"],
                "orphan left by old seat must already be dead before new seat spawns child",
            )
            self.assertFalse(osutil.pid_alive(orphan_pid))
            self.assertEqual(result["argv"], ["--model", "opus", "--resume", "sess-804"])
            self.assertEqual(
                result["probe_pgid"],
                result["probe_ppid"],
                f"resumed child pgid split from zsh parent (set +m; missing?): {result}",
            )
        finally:
            if proc is not None and proc.poll() is None:
                proc.terminate()
                with contextlib.suppress(Exception):
                    proc.wait(timeout=5)
            if orphan_pid:
                with contextlib.suppress(OSError):
                    os.kill(orphan_pid, signal.SIGKILL)
            stop_drain.set()
            drain_thread.join(timeout=2)
            if slave >= 0:
                os.close(slave)
            os.close(master)


if __name__ == "__main__":
    unittest.main()
