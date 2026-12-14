"""Tests for `pmlib.installer`, bundled `skill_data`, and standalone wheel / editable packaging."""
from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
SCRIPTS = REPO_ROOT / "src"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

from fakes import assert_temporary_ledger  # noqa: E402
from pmlib import __version__, installer  # noqa: E402

UV_BIN = shutil.which("uv") or "/opt/homebrew/bin/uv"
WINDOWS = os.name == "nt"


class InstallerBundleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="pmlib-installer-test-")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.claude = self.root / ".claude"
        self.codex = self.root / ".codex"
        self.pi = self.root / ".pi" / "agent"
        self.ledger = self.root / ".dudu"
        self.env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("PM_HOME", "CLAUDE_HOME", "CODEX_HOME", "PI_CODING_AGENT_DIR",
                         "HC_TERMINAL_ID", "HERDR_PANE_ID", "HERDR_WORKSPACE_ID")
        }
        self.env["HOME"] = str(self.root)
        self.env["USERPROFILE"] = str(self.root)
        self.env["PYTHONPATH"] = str(SCRIPTS)
        self.env["PYTHONDONTWRITEBYTECODE"] = "1"
        assert_temporary_ledger(self.env)

    def run_installer(self, *args: str, expect_ok: bool = True) -> subprocess.CompletedProcess[str]:
        res = subprocess.run(
            [sys.executable, "-m", "pmlib.installer", *args],
            env=self.env,
            cwd=self.root,
            text=True,
            capture_output=True,
        )
        if expect_ok:
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        else:
            self.assertNotEqual(res.returncode, 0)
        return res

    def snapshot(self) -> dict[str, bytes | None]:
        return {
            str(p.relative_to(self.root)): p.read_bytes() if p.is_file() else None
            for p in self.root.rglob("*")
        }

    def test_matcher_upgrade_separates_only_owned_handlers_and_is_idempotent(self):
        for kind in ("claude", "codex"):
            with self.subTest(kind=kind):
                agent = installer.Agent(kind, self.root / kind)
                owned = {"type": "command", "command": agent.command("hook-pre-tool"), "timeout": 10}
                custom = {"type": "command", "command": "echo sample", "timeout": 3}
                unrelated = {"matcher": "Read", "hooks": [custom]}
                mixed = {"matcher": "Write", "hooks": [owned, custom]}
                agent.hooks_path.parent.mkdir(exist_ok=True, parents=True)
                agent.hooks_path.write_text(json.dumps({"hooks": {"PreToolUse": [mixed, unrelated]}}))
                agent.plan(False)
                expected = [{"matcher": "Write", "hooks": [custom]}, unrelated, {"matcher": "*", "hooks": [owned]}]
                self.assertEqual(agent.hooks["hooks"]["PreToolUse"], expected)
                agent.hooks_path.write_text(json.dumps(agent.hooks))
                agent.plan(False)
                self.assertEqual(agent.hooks, agent.original)
                agent.plan(True)
                self.assertEqual(agent.hooks["hooks"]["PreToolUse"], [expected[0], unrelated])

    def test_installed_foreground_hook_denies_in_native_protocol(self):
        self.run_installer("--agents", "claude")
        script = self.claude / "skills/pm/scripts/pmlib/commands/foreground_host.py"
        for name in ("run_command", "write_file", "call_mcp_tool", "wait_agent"):
            call = {"toolCall": {"name": name, "id": "call-a", "args": {"run_in_background": True}}}
            result = subprocess.run([sys.executable, "-I", str(script), "hook"], cwd=self.root, env=self.env,
                                    input=json.dumps(call), capture_output=True, text=True, check=True)
            decision = json.loads(result.stdout)
            self.assertEqual(set(decision), {"decision", "reason"})
            self.assertEqual(decision["decision"], "deny")
        self.assertFalse((self.root / ".gemini/config/hooks.json").exists())

    def test_agy_setup_round_trip_preserves_other_hook_groups(self):
        config = self.root / ".gemini/config"
        config.mkdir(parents=True)
        path = config / "hooks.json"
        other = {"project-a": {"enabled": False, "PreToolUse": []}}
        path.write_text(json.dumps(other))
        self.run_installer("--agents", "agy", "--dry-run")
        self.assertEqual(json.loads(path.read_text()), other)
        self.run_installer("--agents", "agy")
        installed = path.read_bytes()
        self.run_installer("--agents", "agy")
        self.assertEqual(path.read_bytes(), installed)
        status = json.loads(self.run_installer("--status").stdout)
        self.assertIn("agy", status["summary"]["ready"])
        self.run_installer("--agents", "agy", "--uninstall")
        self.assertEqual(json.loads(path.read_text()), other)

    def test_agy_setup_leaves_disabled_user_group_unchanged(self):
        config = self.root / ".gemini/config"
        config.mkdir(parents=True)
        path = config / "hooks.json"
        group = {"enabled": False, "PostToolUse": [{"matcher": "*", "hooks": [
            {"type": "command", "command": "project-a"}]}]}
        original = {"dudu-pm": group, "dudu-pm-1": {"enabled": False}}
        path.write_text(json.dumps(original))
        self.run_installer("--agents", "agy")
        installed = json.loads(path.read_text())
        self.assertEqual(installed["dudu-pm"], group)
        self.assertIn("agy", json.loads(self.run_installer("--status").stdout)["summary"]["ready"])
        self.run_installer("--agents", "agy")
        self.assertEqual(json.loads(path.read_text()), installed)
        installed["dudu-pm-2"]["enabled"] = False
        path.write_text(json.dumps(installed))
        self.run_installer("--agents", "agy")
        self.assertEqual(json.loads(path.read_text()), installed)
        self.run_installer("--agents", "agy", "--uninstall")
        self.assertEqual(json.loads(path.read_text()), original)

    def test_status_and_dry_run_never_write_files(self) -> None:
        before = self.snapshot()
        st = json.loads(self.run_installer("--status").stdout)
        self.assertEqual(self.snapshot(), before)
        self.assertFalse(st["agents"]["claude"]["skill_present"])
        self.assertEqual(st["summary"], {"detected": [], "installed": [], "ready": [], "outdated": []})

        self.run_installer("--dry-run")
        self.assertEqual(self.snapshot(), before)

    def test_install_stages_self_contained_skill_and_hooks_and_backs_up_local_edits(self) -> None:
        self.claude.mkdir(parents=True)
        self.codex.mkdir(parents=True)
        self.pi.mkdir(parents=True)
        (self.claude / "settings.json").write_text(json.dumps({"permissions": {"allow": ["Read"]}}) + "\n")
        (self.claude / "settings.json").chmod(0o640)

        self.run_installer()

        # Verify all three agents are ready and match bundled fingerprint
        st = json.loads(self.run_installer("--status").stdout)
        self.assertEqual(st["summary"]["detected"], ["claude", "codex", "pi"])
        self.assertEqual(st["summary"]["ready"], ["claude", "codex", "pi"])
        self.assertEqual(st["summary"]["outdated"], [])

        # Verify self-contained staged tree under claude/skills/pm
        skill = self.claude / "skills" / "pm"
        self.assertTrue((skill / "SKILL.md").is_file())
        self.assertTrue((skill / "assets" / "dash.html").is_file())
        self.assertTrue((skill / "assets" / "brief-template.md").is_file())
        self.assertTrue((skill / "references" / "pm-playbook.md").is_file())
        self.assertTrue((skill / "references" / "thin-brief-template.md").is_file())
        self.assertTrue((skill / "scripts" / "pm.py").is_file())
        self.assertTrue((skill / "scripts" / "pm_pi_compact.js").is_file())
        for mod in ("pm_store.py", "pm_project.py", "pm_sessions.py", "pm_events.py"):
            self.assertTrue((skill / "scripts" / mod).is_file(), mod)
        self.assertTrue((skill / "scripts" / "pmlib" / "cli.py").is_file())
        self.assertTrue((skill / "scripts" / "pmlib" / "rpc.py").is_file())
        self.assertTrue((skill / "scripts" / "pmlib" / "installer.py").is_file())

        # Verify excluded files/dirs are NEVER staged into skills/pm
        self.assertFalse((skill / "scripts" / "pmlib" / "skill_data").exists())
        self.assertFalse((skill / "scripts" / "tests").exists())
        self.assertEqual(list(skill.rglob("test_*.py")), [])
        self.assertEqual(list(skill.rglob("__pycache__")), [])
        self.assertEqual(list(skill.rglob("*.pyc")), [])

        if not WINDOWS:
            self.assertEqual((self.claude / "settings.json").stat().st_mode & 0o777, 0o640)
            settings = json.loads((self.claude / "settings.json").read_text())
            self.assertEqual(
                settings["hooks"]["SessionStart"][0]["hooks"][0]["command"],
                "python3 ~/.claude/skills/pm/scripts/pm.py hook-session-start",
            )

        # Verify staged skill runs completely standalone WITHOUT PYTHONPATH (e.g. with /usr/bin/python3 if present)
        ext_py = "/usr/bin/python3" if Path("/usr/bin/python3").is_file() else sys.executable
        clean_env = {k: v for k, v in self.env.items() if k != "PYTHONPATH"}
        clean_env["PM_HOME"] = str(self.ledger)
        state_out = subprocess.run(
            [ext_py, str(skill / "scripts" / "pm.py"), "state"],
            env=clean_env,
            cwd=self.root,
            text=True,
            capture_output=True,
            check=True,
        )
        self.assertEqual(json.loads(state_out.stdout)["tasks"], [])

        # Also verify `pm.py setup --status` works even when invoked from inside the staged skill copy!
        staged_setup = subprocess.run(
            [ext_py, str(skill / "scripts" / "pm.py"), "setup", "--status"],
            env=clean_env,
            cwd=self.root,
            text=True,
            capture_output=True,
            check=True,
        )
        self.assertEqual(json.loads(staged_setup.stdout)["summary"]["ready"], ["claude", "codex", "pi"])

        # Local edit is detected as outdated and backed up before replacement
        (skill / "SKILL.md").write_text("# locally customized\n", encoding="utf-8")
        st_outdated = json.loads(self.run_installer("--status").stdout)
        self.assertEqual(st_outdated["summary"]["outdated"], ["claude"])
        reinstall_out = self.run_installer("--agents", "claude").stdout
        self.assertIn("Back up local changes", reinstall_out)
        backups = list((self.ledger / "install" / "backups").iterdir())
        self.assertEqual(len(backups), 1)
        self.assertEqual((backups[0] / "SKILL.md").read_text(encoding="utf-8"), "# locally customized\n")

        # Uninstall removes PM skills & hooks while keeping ledger and custom settings
        (self.ledger / "tasks").mkdir(parents=True, exist_ok=True)
        (self.ledger / "tasks" / "keep.json").write_text('{"id":"keep"}\n', encoding="utf-8")
        self.run_installer("--uninstall")
        self.assertFalse((self.claude / "skills" / "pm").exists())
        self.assertFalse((self.codex / "skills" / "pm").exists())
        self.assertFalse((self.pi / "skills" / "pm").exists())
        self.assertNotIn("hooks", json.loads((self.claude / "settings.json").read_text()))
        self.assertTrue((self.ledger / "tasks" / "keep.json").is_file())

    def snapshot_readable(self) -> dict[str, bytes | None]:
        return {
            str(p.relative_to(self.root)): p.read_bytes() if p.is_file() else None
            for p in self.root.rglob("*")
            if os.access(p, os.R_OK)
        }

    def test_atomic_replace_cleans_stale_files_and_stages_outside_parent(self) -> None:
        self.claude.mkdir(parents=True)
        self.run_installer("--agents", "claude")
        (self.claude / "skills" / "pm" / "stale.txt").write_text("old", encoding="utf-8")
        self.run_installer("--agents", "claude")
        for parent in (self.claude / "skills", self.claude):
            leftovers = [
                p.name
                for p in parent.iterdir()
                if ".staging-" in p.name or ".old-" in p.name or p.name == ".dudu-staging"
            ]
            self.assertEqual(leftovers, [], f"leftover temp entries in {parent}: {leftovers}")
        self.assertFalse((self.claude / "skills" / "pm" / "stale.txt").exists())

        # Verify staging happens outside target.parent and .dudu-staging is pruned afterward.
        src = self.root / "src_mod_outside"
        app_home = self.root / "herdr-app"
        mods_dir = app_home / "mods"
        dst = mods_dir / "pm-project"
        src.mkdir(parents=True)
        (src / "mod.json").write_text('{"name":"pm-project"}', encoding="utf-8")
        (src / "main.js").write_text("new", encoding="utf-8")
        dst.mkdir(parents=True)
        (dst / "mod.json").write_text('{"name":"pm-project"}', encoding="utf-8")
        (dst / "main.js").write_text("old", encoding="utf-8")

        observed: dict[str, object] = {}
        real_copytree = shutil.copytree

        def spy_copytree(s, d, *args, **kwargs):
            observed["staging"] = Path(d)
            observed["mods_entries_during_copy"] = sorted(p.name for p in mods_dir.iterdir())
            return real_copytree(s, d, *args, **kwargs)

        with mock.patch.object(installer.shutil, "copytree", side_effect=spy_copytree):
            installer.replace_tree(src, dst, ())

        self.assertEqual(observed["staging"].parent, app_home / ".dudu-staging")
        self.assertEqual(observed["mods_entries_during_copy"], ["pm-project"])
        self.assertEqual((dst / "main.js").read_text(encoding="utf-8"), "new")
        self.assertFalse((app_home / ".dudu-staging").exists())
        self.assertEqual(sorted(p.name for p in mods_dir.iterdir()), ["pm-project"])

    def test_replace_tree_preserves_target_on_copy_failure_and_handles_symlinks_and_files(self) -> None:
        src = self.root / "src_mod"
        dst = self.root / "mods" / "pm-project"
        src.mkdir(parents=True)
        (src / "main.js").write_text("new main", encoding="utf-8")
        (src / "model.js").write_text("new model", encoding="utf-8")
        dst.mkdir(parents=True)
        (dst / "main.js").write_text("old main", encoding="utf-8")
        (dst / "model.js").write_text("old model", encoding="utf-8")

        def failing_copytree(s, d, *args, **kwargs):
            Path(d).mkdir(parents=True, exist_ok=True)
            (Path(d) / "main.js").write_text("partial", encoding="utf-8")
            raise OSError("simulated disk full during copy")

        with mock.patch.object(installer.shutil, "copytree", side_effect=failing_copytree):
            with self.assertRaises(OSError):
                installer.replace_tree(src, dst, ())
        self.assertEqual((dst / "main.js").read_text(encoding="utf-8"), "old main")
        self.assertEqual((dst / "model.js").read_text(encoding="utf-8"), "old model")
        self.assertEqual(sorted(p.name for p in dst.parent.iterdir()), ["pm-project"])

        # Replacing a symlink leaves the linked directory untouched.
        linked = self.root / "elsewhere_skill"
        linked.mkdir(parents=True)
        (linked / "SKILL.md").write_text("keep untouched", encoding="utf-8")
        link_dst = self.root / "skills" / "pm"
        link_dst.parent.mkdir(parents=True)
        link_dst.symlink_to(linked, target_is_directory=True)
        installer.replace_tree(src, link_dst, ())
        self.assertFalse(link_dst.is_symlink())
        self.assertEqual((link_dst / "main.js").read_text(encoding="utf-8"), "new main")
        self.assertEqual((linked / "SKILL.md").read_text(encoding="utf-8"), "keep untouched")

        # File target rollback on second os.rename failure.
        file_dst = self.root / "mods" / "pm-dash"
        file_dst.write_text("a file where the mod folder goes", encoding="utf-8")
        real_rename = os.rename
        calls = {"n": 0}

        def fail_second_rename(a, b):
            calls["n"] += 1
            if calls["n"] == 2:
                raise OSError("simulated rename failure")
            return real_rename(a, b)

        with mock.patch.object(installer.os, "rename", side_effect=fail_second_rename):
            with self.assertRaises(OSError):
                installer.replace_tree(src, file_dst, ())
        self.assertEqual(file_dst.read_text(encoding="utf-8"), "a file where the mod folder goes")
        installer.replace_tree(src, file_dst, ())
        self.assertEqual((file_dst / "main.js").read_text(encoding="utf-8"), "new main")

    def test_replace_tree_without_atomic_exchange_updates_in_place_and_retries_locked_files(self) -> None:
        src = self.root / "src_mod2"
        dst = self.root / "herdr-app" / "mods" / "pm-nav"
        (src / "icons").mkdir(parents=True)
        (src / "main.js").write_text("v2 main", encoding="utf-8")
        (src / "model.js").write_text("v2 model", encoding="utf-8")
        (src / "mod.json").write_text("{}", encoding="utf-8")
        (src / "icons" / "a.svg").write_text("<svg/>", encoding="utf-8")
        (src / "was_dir").write_text("now a file", encoding="utf-8")
        (dst / "gone_dir").mkdir(parents=True)
        (dst / "gone_dir" / "x.js").write_text("x", encoding="utf-8")
        (dst / "was_dir").mkdir()
        (dst / "main.js").write_text("v1 main", encoding="utf-8")
        (dst / "old_only.js").write_text("gone in v2", encoding="utf-8")
        (dst / "__pycache__").mkdir()
        (dst / "__pycache__" / "m.pyc").write_bytes(b"0")
        before = os.stat(dst)

        real_rename, real_replace = os.rename, os.replace
        renamed: list[tuple[Path, Path]] = []
        replaced: list[Path] = []

        def spy_rename(a, b):
            renamed.append((Path(a), Path(b)))
            return real_rename(a, b)

        def spy_replace(a, b):
            replaced.append(Path(b))
            return real_replace(a, b)

        with mock.patch.object(installer, "_atomic_exchange_dirs", return_value=False), \
             mock.patch.object(installer.os, "rename", side_effect=spy_rename), \
             mock.patch.object(installer.os, "replace", side_effect=spy_replace):
            installer.replace_tree(src, dst, ("__pycache__",))

        after = os.stat(dst)
        self.assertEqual((before.st_dev, before.st_ino), (after.st_dev, after.st_ino), "folder was replaced")
        self.assertFalse(any(dst in (a, b) for a, b in renamed), renamed)
        self.assertEqual(
            sorted(str(p.relative_to(dst)) for p in dst.rglob("*")),
            ["icons", str(Path("icons/a.svg")), "main.js", "mod.json", "model.js", "was_dir"],
        )
        self.assertEqual((dst / "main.js").read_text(encoding="utf-8"), "v2 main")
        self.assertEqual((dst / "was_dir").read_text(encoding="utf-8"), "now a file")
        self.assertEqual([p.name for p in replaced[-2:]], ["mod.json", "main.js"])
        self.assertEqual(sorted(p.name for p in dst.parent.iterdir()), ["pm-nav"])
        self.assertEqual(sorted(p.name for p in dst.parent.parent.iterdir()), ["mods"])

        # _replace_file retries briefly locked targets on PermissionError.
        tmp_src, tmp_dst = self.root / "a.tmp", self.root / "locked.js"
        tmp_src.write_text("new", encoding="utf-8")
        tmp_dst.write_text("old", encoding="utf-8")
        attempts = {"n": 0}

        def locked_twice(a, b):
            attempts["n"] += 1
            if attempts["n"] <= 2:
                raise PermissionError(32, "The process cannot access the file")
            return real_replace(a, b)

        with mock.patch.object(installer.os, "replace", side_effect=locked_twice), \
             mock.patch.object(installer.time, "sleep"):
            installer._replace_file(tmp_src, tmp_dst)
        self.assertEqual(tmp_dst.read_text(encoding="utf-8"), "new")
        self.assertEqual(attempts["n"], 3)

    def test_windows_acl_restoration_and_tempfile_avoidance(self) -> None:
        file_target = self.root / "dudu.json"
        file_target.write_text("{}", encoding="utf-8")
        dir_target = self.root / "pm-dash"
        dir_target.mkdir()
        missing = self.root / "does-not-exist"

        # Non-Windows is a no-op.
        for plat in ("darwin", "linux"):
            with mock.patch.object(sys, "platform", plat), \
                 mock.patch.object(installer.subprocess, "run") as run_mock:
                self.assertFalse(installer.restore_windows_acl(file_target, recursive=True))
                run_mock.assert_not_called()

        ok = subprocess.CompletedProcess(args=[], returncode=0)
        fail = subprocess.CompletedProcess(args=[], returncode=5)
        with mock.patch.object(sys, "platform", "win32"):
            with mock.patch.object(installer.subprocess, "run", return_value=ok) as run_mock:
                self.assertTrue(installer.restore_windows_acl(file_target, recursive=False))
                self.assertTrue(installer.restore_windows_acl(dir_target, recursive=True))
                self.assertFalse(installer.restore_windows_acl(missing, recursive=True))
                self.assertEqual(
                    [call.args[0] for call in run_mock.call_args_list],
                    [
                        ["icacls", str(file_target), "/reset", "/Q"],
                        ["icacls", str(dir_target), "/reset", "/T", "/Q"],
                    ],
                )
            with mock.patch.object(installer.subprocess, "run", return_value=fail):
                self.assertFalse(installer.restore_windows_acl(file_target))
            with mock.patch.object(installer.subprocess, "run", side_effect=FileNotFoundError("icacls")):
                self.assertFalse(installer.restore_windows_acl(dir_target, recursive=True))

        # Bundled install + write_json on win32 avoid mkdtemp/NamedTemporaryFile and reset ACLs.
        self.claude.mkdir(parents=True)
        self.codex.mkdir(parents=True)
        icacls_cmds: list[list[str]] = []

        def fake_run(cmd, *args, **kwargs):
            icacls_cmds.append(cmd)
            return ok

        with mock.patch.dict(os.environ, {**self.env, "PM_HOME": str(self.ledger)}, clear=True), \
             mock.patch.object(sys, "platform", "win32"), \
             mock.patch.object(installer.subprocess, "run", side_effect=fake_run), \
             mock.patch.object(installer.tempfile, "mkdtemp", side_effect=AssertionError("mkdtemp called on win32")), \
             mock.patch.object(installer.tempfile, "NamedTemporaryFile",
                               side_effect=AssertionError("NamedTemporaryFile called on win32")), \
             contextlib.redirect_stdout(io.StringIO()):
            # Dry run invokes no icacls.
            installer.main(["--agents", "claude,codex", "--dry-run"])
            self.assertEqual(icacls_cmds, [])

            # Real install restores ACLs on skills and hooks files.
            installer.main(["--agents", "claude,codex"])
            expected = [
                ["icacls", str(self.claude / "skills" / "pm"), "/reset", "/T", "/Q"],
                ["icacls", str(self.codex / "skills" / "pm"), "/reset", "/T", "/Q"],
                ["icacls", str(self.claude / "settings.json"), "/reset", "/Q"],
                ["icacls", str(self.codex / "hooks.json"), "/reset", "/Q"],
            ]
            for cmd in expected:
                self.assertIn(cmd, icacls_cmds)

            # Idempotent re-run still heals existing skills and hooks files.
            icacls_cmds.clear()
            installer.main(["--agents", "claude,codex"])
            for cmd in expected:
                self.assertIn(cmd, icacls_cmds)

    @unittest.skipIf(
        WINDOWS or (hasattr(os, "geteuid") and os.geteuid() == 0),
        "POSIX mode bits stand in for the Windows DACL an elevated install leaves; root reads anything",
    )
    def test_unreadable_skill_folder_neither_fails_status_nor_blocks_other_agents(self) -> None:
        self.claude.mkdir(parents=True)
        self.codex.mkdir(parents=True)
        self.run_installer("--agents", "claude,codex")
        scripts = self.claude / "skills" / "pm" / "scripts"
        scripts.chmod(0)
        self.addCleanup(lambda: scripts.chmod(0o755) if scripts.exists() else None)

        status = json.loads(self.run_installer("--status").stdout)
        claude = status["agents"]["claude"]
        self.assertTrue(claude["unreadable"])
        self.assertFalse(claude["skill_present"])
        self.assertIn("Cannot read", claude["error"])
        self.assertIn("Repair it", claude["error"])
        self.assertEqual(status["summary"]["installed"], ["codex"])
        self.assertEqual(status["summary"]["ready"], ["codex"])

        # Without privileges to repair, Set up aborts before writing anything and prints the repair hint.
        before = self.snapshot_readable()
        result = self.run_installer("--agents", "claude,codex", expect_ok=False)
        self.assertIn("Cannot read", result.stderr)
        self.assertIn("Repair it", result.stderr)
        self.assertEqual(self.snapshot_readable(), before)

        # Once repaired, Set up and status recover cleanly.
        scripts.chmod(0o755)
        self.run_installer("--agents", "claude,codex")
        status = json.loads(self.run_installer("--status").stdout)
        self.assertEqual(status["summary"]["ready"], ["claude", "codex"])
        self.assertNotIn("error", status)

    def test_repair_unreadable_succeeds_when_acl_reset_restores_access(self) -> None:
        self.claude.mkdir(parents=True)
        self.run_installer("--agents", "claude")
        calls = {"n": 0}

        def fake_unreadable(_path):
            calls["n"] += 1
            return "Cannot read skills/pm: Access is denied." if calls["n"] == 1 else None

        with mock.patch.dict(os.environ, {**self.env, "PM_HOME": str(self.ledger)}, clear=True), \
             mock.patch.object(installer, "unreadable_reason", side_effect=fake_unreadable), \
             mock.patch.object(installer, "restore_windows_acl", return_value=True) as reset_mock, \
             contextlib.redirect_stdout(io.StringIO()):
            args = installer.SetupArgs(agents=["claude"])
            setup = installer.Setup(args)
            setup.prepare()
        reset_mock.assert_called_once_with(self.claude / "skills" / "pm", recursive=True)


@unittest.skipUnless(Path(UV_BIN).is_file(), "uv binary required for wheel build & install verification")
class WheelBuildAndInstallTests(unittest.TestCase):
    def test_non_editable_wheel_includes_package_data_sibling_modules_and_console_scripts(self) -> None:
        with tempfile.TemporaryDirectory(prefix="pmlib-wheel-test-") as tmp:
            base = Path(tmp)
            dist_dir = base / "dist"
            venv_dir = base / "venv"
            run_cwd = base / "empty_cwd"
            fake_home = base / "home"
            ledger = base / "ledger"
            for d in (dist_dir, run_cwd, fake_home, ledger):
                d.mkdir(parents=True, exist_ok=True)

            env = {
                k: v
                for k, v in os.environ.items()
                if k not in ("PM_HOME", "CLAUDE_HOME", "CODEX_HOME", "PI_CODING_AGENT_DIR",
                             "PYTHONPATH", "VIRTUAL_ENV", "HC_TERMINAL_ID", "HERDR_PANE_ID")
            }
            env["HOME"] = str(fake_home)
            env["USERPROFILE"] = str(fake_home)
            env["PM_HOME"] = str(ledger)
            # Keep real uv cache so offline wheel build uses cached setuptools without network
            real_uv_cache = Path(os.path.expanduser("~")) / ".cache" / "uv"
            if real_uv_cache.is_dir():
                env.setdefault("UV_CACHE_DIR", str(real_uv_cache))
            assert_temporary_ledger(env)

            # 1. Build a standalone .whl (offline if cached)
            build_cmd = [UV_BIN, "build", "--wheel", "--offline", "--out-dir", str(dist_dir), str(REPO_ROOT)]
            build_res = subprocess.run(build_cmd, capture_output=True, text=True, env=env)
            if build_res.returncode != 0:
                build_cmd = [UV_BIN, "build", "--wheel", "--out-dir", str(dist_dir), str(REPO_ROOT)]
                build_res = subprocess.run(build_cmd, capture_output=True, text=True, env=env)
            self.assertEqual(build_res.returncode, 0, build_res.stdout + build_res.stderr)

            wheels = list(dist_dir.glob(f"pmlib-{__version__}-*.whl"))
            self.assertEqual(len(wheels), 1, list(dist_dir.iterdir()))
            wheel_path = wheels[0]

            # 2. Create fresh isolated venv and install the non-editable wheel
            subprocess.run([UV_BIN, "venv", "--clear", str(venv_dir)], check=True, capture_output=True, text=True, env=env)
            bin_dir = venv_dir / ("Scripts" if WINDOWS else "bin")
            venv_py = bin_dir / ("python.exe" if WINDOWS else "python3")
            pm_bin = bin_dir / ("pm.exe" if WINDOWS else "pm")
            pm_setup_bin = bin_dir / ("pm-setup.exe" if WINDOWS else "pm-setup")

            subprocess.run(
                [UV_BIN, "pip", "install", "--python", str(venv_py), "--no-deps", str(wheel_path)],
                check=True,
                capture_output=True,
                text=True,
                env=env,
            )

            # 3. Verify console scripts, compatibility imports, and bundled skill_data from empty_cwd (NOT repo root!)
            st_res = subprocess.run([str(pm_bin), "state"], cwd=run_cwd, env=env, capture_output=True, text=True, check=True)
            st_json = json.loads(st_res.stdout)
            self.assertEqual(Path(st_json["home"]).resolve(), ledger.resolve())
            self.assertEqual(st_json["tasks"], [])

            setup_st = subprocess.run(
                [str(pm_setup_bin), "--status"],
                cwd=run_cwd,
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            setup_json = json.loads(setup_st.stdout)
            self.assertGreater(setup_json["bundled"]["size"], 100_000)

            # Stage skill from the wheel-installed pm-setup into temp fake_home/.claude
            subprocess.run(
                [str(pm_setup_bin), "--agents", "claude"],
                cwd=run_cwd,
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertTrue((fake_home / ".claude" / "skills" / "pm" / "SKILL.md").is_file())
            self.assertTrue((fake_home / ".claude" / "skills" / "pm" / "assets" / "dash.html").is_file())
            self.assertTrue((fake_home / ".claude" / "skills" / "pm" / "scripts" / "pm_pi_compact.js").is_file())

            # Verify sibling modules (`import pm, pm_store, pm_project, pm_sessions, pm_events`) and DASH_HTML from wheel
            verify_code = (
                "import pm, pm_store, pm_project, pm_sessions, pm_events, pmlib; "
                "from pmlib.views.dash import DASH_HTML; "
                "from pmlib.manager.launch import PI_COMPACT_EXT; "
                "from pmlib.workers.dispatch import THIN_BRIEF_REFERENCES; "
                f"assert pmlib.__version__ == {__version__!r}; "
                "assert 'site-packages' in pmlib.__file__; "
                "assert DASH_HTML.is_file(), DASH_HTML; "
                "assert PI_COMPACT_EXT.is_file(), PI_COMPACT_EXT; "
                "assert (THIN_BRIEF_REFERENCES / 'thin-brief-template.md').is_file(), THIN_BRIEF_REFERENCES; "
                "assert callable(pm.main)"
            )
            subprocess.run([str(venv_py), "-c", verify_code], cwd=run_cwd, env=env, check=True)


if __name__ == "__main__":
    unittest.main()
