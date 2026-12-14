"""Unit tests for local worker workspace pre-trust (`agy`, `claude`, `codex`) and screen/recovery trust boundaries.

All tests run exclusively inside isolated temporary directories with synthetic placeholder paths.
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
TESTS_DIR = Path(__file__).resolve().parent
for p in (SCRIPTS, TESTS_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from fakes import FakeClock, FakeHc, FakeProcs, FakeTui, make_ctx  # noqa: E402
from pmlib.agents import _tomllib as tomllib  # noqa: E402
from pmlib.agents import trust as trust_mod  # noqa: E402
from pmlib.agents.trust import (  # noqa: E402
    ensure_workspace_trusted,
    safe_workspace_dir,
    same_workspace_dir,
    trust_agy_workspace,
    trust_claude_workspace,
    trust_codex_workspace,
    workspace_trust_allowed,
)
from pmlib.events.stalls import StallWatcher  # noqa: E402
from pmlib.events.supervisor import ProjectSupervisor  # noqa: E402
from pmlib.gitrepo import GitRepo  # noqa: E402
from pmlib.helpers.service import HelperStartRequest, Helpers  # noqa: E402
from pmlib.landing import Landing, TriageRequest  # noqa: E402
from pmlib.manager.service import ManagerSessions  # noqa: E402
from pmlib.messaging.address import Endpoint  # noqa: E402
from pmlib.project.rotation import write as write_json  # noqa: E402
from pmlib.project.turn_reducer import worker_turn_config_from_dict  # noqa: E402
from pmlib.project.turn_state import EndpointTurnStore  # noqa: E402
from pmlib.review.review import ReviewRequest, Reviews  # noqa: E402
from pmlib.terminals.screen import classify_stuck_screen, known_prompt_action, trust_dialog_dir  # noqa: E402
from pmlib.workers.remote import RemotePrep, record_remote_worker  # noqa: E402
from pmlib.workers.send import is_trusted_dir  # noqa: E402
from pmlib.workers.service import DispatchRequest, Workers  # noqa: E402


AGY_TRUST_SCREEN = """Accessing workspace:

{directory}

Do you trust the contents of this project?

Antigravity CLI requires permission to read, edit, and execute files here.

> Yes, I trust this folder
  No, exit

  ↑/↓ Navigate · enter Confirm
                                                                               auto · Gemini 4 Neon · high"""

CLAUDE_TRUST_SCREEN = """Accessing workspace:

{directory}

Quick safety check: Is this a project you created or one you trust?

❯ No, exit
  Yes, I trust this folder

Enter to confirm · Esc to cancel"""

CODEX_TRUST_SCREEN = """Trust this folder?
{directory}

Codex can read and modify files in this folder, and run commands here. Only continue if you
trust these files.

› 1. Trust and continue
  2. Back to Agent Command Center

Press enter to continue"""

CODEX_SUBDIR_TRUST_SCREEN = """  {subdir}

  Note: You’re in a subdirectory of a Git project. Trusting will apply to the repository root:
  {repo_root}

  Trust this folder? Codex can read, edit, and run files here. Continue only if you
  trust these files. Your trust decision will be saved.

› 1. Trust and continue
  2. Back to Agent Command Center

  enter continue · esc back"""


class PreTrustConfigTests(unittest.TestCase):
    """Layer-1 pre-trust writers for agy, claude, and codex in isolated temp dirs."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="pm-pretrust-")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.repo = self.root / "example-repo"
        self.sub = self.repo / "sub-cli"
        self.sub.mkdir(parents=True)

    def test_agy_pretrust_preserves_existing_settings_and_skips_writes_when_already_trusted(self) -> None:
        agy_dir = self.root / "agy"
        agy_dir.mkdir()
        settings = agy_dir / "settings.json"
        settings.write_text(json.dumps({
            "allowNonWorkspaceAccess": True,
            "model": "Gemini 4 Neon (Medium)",
            "trustedWorkspaces": ["/tmp/existing-repo"],
        }, indent=2) + "\n", encoding="utf-8")

        locks = self.root / "locks"
        self.assertTrue(ensure_workspace_trusted("agy", self.sub, agy_dir=agy_dir, lock_dir=locks))
        data = json.loads(settings.read_text(encoding="utf-8"))
        self.assertTrue(data["allowNonWorkspaceAccess"])
        self.assertEqual(data["model"], "Gemini 4 Neon (Medium)")
        self.assertIn("/tmp/existing-repo", data["trustedWorkspaces"])
        self.assertIn(str(self.sub.resolve()), data["trustedWorkspaces"])
        st_before = os.stat(settings)

        # Second call takes the read-only fast path: zero lock creation, zero rewrite.
        locks_ro = self.root / "locks-ro"
        self.assertTrue(ensure_workspace_trusted("agy", self.sub, agy_dir=agy_dir, lock_dir=locks_ro))
        self.assertFalse(locks_ro.exists())
        st_after = os.stat(settings)
        self.assertEqual((st_before.st_ino, st_before.st_mtime_ns), (st_after.st_ino, st_after.st_mtime_ns))

    def test_claude_pretrust_merges_project_entry_and_flips_false_to_true(self) -> None:
        state_file = self.root / ".claude.json"
        resolved = str(self.sub.resolve())
        state_file.write_text(json.dumps({
            "theme": "dark",
            "projects": {
                resolved: {"hasTrustDialogAccepted": False, "allowedTools": ["Read"]},
                "/tmp/other-repo": {"hasTrustDialogAccepted": True},
            },
        }, indent=2) + "\n", encoding="utf-8")

        self.assertTrue(ensure_workspace_trusted(
            "claude", self.sub, claude_state_file=state_file, lock_dir=self.root / "locks",
        ))
        data = json.loads(state_file.read_text(encoding="utf-8"))
        self.assertEqual(data["theme"], "dark")
        self.assertTrue(data["projects"][resolved]["hasTrustDialogAccepted"])
        self.assertEqual(data["projects"][resolved]["allowedTools"], ["Read"])
        self.assertTrue(data["projects"]["/tmp/other-repo"]["hasTrustDialogAccepted"])

        # Already trusted -> read-only fast path skips locking and disk write.
        st_before = os.stat(state_file)
        locks_ro = self.root / "locks-claude-ro"
        self.assertTrue(ensure_workspace_trusted(
            "claude", self.sub, claude_state_file=state_file, lock_dir=locks_ro,
        ))
        self.assertFalse(locks_ro.exists())
        st_after = os.stat(state_file)
        self.assertEqual((st_before.st_ino, st_before.st_mtime_ns), (st_after.st_ino, st_after.st_mtime_ns))

    def test_codex_pretrust_appends_inserts_preserves_comments_and_respects_untrusted(self) -> None:
        codex_dir = self.root / "codex"
        codex_dir.mkdir()
        cfg = codex_dir / "config.toml"
        wt = self.root / "worktrees" / "example-repo" / "fix-topic"
        wt.mkdir(parents=True)
        denied = self.root / "explicit-untrusted"
        denied.mkdir()
        existing_no_trust = self.root / "existing-table"
        existing_no_trust.mkdir()

        cfg.write_text(
            "# User comment preserved\n"
            'model = "gpt-5"\n\n'
            f"[projects.{json.dumps(str(denied.resolve()))}]\n"
            'trust_level = "untrusted"\n\n'
            f"[projects.{json.dumps(str(existing_no_trust.resolve()))}]\n"
            'model = "o3"\n',
            encoding="utf-8",
        )

        self.assertTrue(ensure_workspace_trusted(
            "codex", wt, repo=self.repo, codex_dir=codex_dir, lock_dir=self.root / "locks",
        ))
        self.assertTrue(ensure_workspace_trusted(
            "codex", existing_no_trust, codex_dir=codex_dir, lock_dir=self.root / "locks",
        ))
        self.assertTrue(ensure_workspace_trusted(
            "codex", denied, codex_dir=codex_dir, lock_dir=self.root / "locks",
        ))

        raw_text = cfg.read_text(encoding="utf-8")
        self.assertIn("# User comment preserved", raw_text)
        parsed = tomllib.loads(raw_text)
        self.assertEqual(parsed["projects"][str(wt.resolve())]["trust_level"], "trusted")
        self.assertEqual(parsed["projects"][str(self.repo.resolve())]["trust_level"], "trusted")
        self.assertEqual(parsed["projects"][str(existing_no_trust.resolve())]["trust_level"], "trusted")
        self.assertEqual(parsed["projects"][str(existing_no_trust.resolve())]["model"], "o3")
        self.assertEqual(parsed["projects"][str(denied.resolve())]["trust_level"], "untrusted")

        # Already trusted -> read-only fast path does zero writes.
        st_before = os.stat(cfg)
        locks_ro = self.root / "locks-codex-ro"
        self.assertTrue(ensure_workspace_trusted(
            "codex", wt, repo=self.repo, codex_dir=codex_dir, lock_dir=locks_ro,
        ))
        self.assertFalse(locks_ro.exists())
        st_after = os.stat(cfg)
        self.assertEqual((st_before.st_ino, st_before.st_mtime_ns), (st_after.st_ino, st_after.st_mtime_ns))

    def test_pretrust_respects_all_recovery_allow_trust_config_keys(self) -> None:
        agy_dir = self.root / "agy"
        agy_dir.mkdir()
        disabled_configs = (
            {"worker": {"recovery": {"allow_trust": False}}},
            {"worker": {"recovery_allow_trust": False}},
            {"worker": {"turn": {"recovery_allow_trust": False}}},
            {"pm": {"recovery": {"allow_trust": False}}},
            {"pm": {"recovery_allow_trust": False}},
            {"pm": {"turn": {"recovery_allow_trust": False}}},
        )
        for cfg in disabled_configs:
            with self.subTest(cfg=cfg):
                self.assertFalse(workspace_trust_allowed(cfg))
                self.assertFalse(ensure_workspace_trusted("agy", self.sub, agy_dir=agy_dir, cfg=cfg))
                self.assertFalse((agy_dir / "settings.json").exists())

        # Explicit worker opt-in overrides pm fallback.
        override_cfg = {"worker": {"recovery": {"allow_trust": True}}, "pm": {"turn": {"recovery_allow_trust": False}}}
        self.assertTrue(workspace_trust_allowed(override_cfg))
        self.assertTrue(ensure_workspace_trusted("agy", self.sub, agy_dir=agy_dir, cfg=override_cfg))

    def test_pretrust_never_strips_trailing_spaces_from_directory_paths(self) -> None:
        plain = self.root / "space-dir"
        plain.mkdir()
        spaced_missing = Path(f"{plain} ")
        agy_dir = self.root / "agy-space"
        agy_dir.mkdir()

        # Non-existent trailing-space path MUST NOT be stripped into the existing plain directory.
        self.assertFalse(ensure_workspace_trusted("agy", spaced_missing, agy_dir=agy_dir))
        self.assertFalse((agy_dir / "settings.json").exists())
        self.assertFalse(same_workspace_dir(spaced_missing, plain))

        # When both exist, trusting the trailing-space dir trusts ONLY the trailing-space dir.
        spaced_missing.mkdir()
        self.assertTrue(ensure_workspace_trusted("agy", spaced_missing, agy_dir=agy_dir))
        trusted = json.loads((agy_dir / "settings.json").read_text(encoding="utf-8"))["trustedWorkspaces"]
        self.assertIn(str(spaced_missing.resolve()), trusted)
        self.assertNotIn(str(plain.resolve()), trusted)

    def test_pretrust_cas_retry_preserves_concurrent_external_preference_write(self) -> None:
        state_file = self.root / ".claude.json"
        state_file.write_text(json.dumps({"theme": "light", "projects": {}}, indent=2) + "\n", encoding="utf-8")

        orig_sig = trust_mod._file_sig
        injected = [False]

        def _racy_sig(p: Path):
            sig = orig_sig(p)
            # First call captures pre-read sig; second call (right before os.replace) simulates an external save.
            if not injected[0] and p == state_file and sig is not None:
                # Trigger external write on the pre-replace check (every 2nd call -> track via counter).
                pass
            return sig

        calls = [0]

        def _inject_external_save(p: Path):
            calls[0] += 1
            if calls[0] == 2 and not injected[0] and p == state_file:
                injected[0] = True
                # External Claude process saves a new user preference right before our os.replace.
                ext_tmp = state_file.with_suffix(".ext.tmp")
                ext_tmp.write_text(json.dumps({"theme": "solarized", "projects": {}}, indent=2) + "\n", encoding="utf-8")
                os.replace(ext_tmp, state_file)
            return orig_sig(p)

        with mock.patch.object(trust_mod, "_file_sig", side_effect=_inject_external_save):
            self.assertTrue(ensure_workspace_trusted(
                "claude", self.sub, claude_state_file=state_file, lock_dir=self.root / "locks",
            ))

        self.assertTrue(injected[0])
        merged = json.loads(state_file.read_text(encoding="utf-8"))
        # External preference is preserved AND our minimal trust entry is merged!
        self.assertEqual(merged["theme"], "solarized")
        self.assertTrue(merged["projects"][str(self.sub.resolve())]["hasTrustDialogAccepted"])

    def test_pretrust_refuses_wide_folders_symlinks_corrupt_and_invalid_utf8_without_raising(self) -> None:
        agy_dir = self.root / "agy"
        agy_dir.mkdir()
        for wide in (Path("/"), Path.home(), Path("/tmp")):
            self.assertFalse(ensure_workspace_trusted("agy", wide, agy_dir=agy_dir))
            self.assertEqual(safe_workspace_dir(wide), "")

        # Symlinked config refused without touching target.
        real_target = self.root / "real-settings.json"
        real_target.write_text('{"trustedWorkspaces": []}\n', encoding="utf-8")
        link_settings = agy_dir / "settings.json"
        link_settings.symlink_to(real_target)
        self.assertFalse(trust_agy_workspace([str(self.sub.resolve())], link_settings))
        self.assertEqual(json.loads(real_target.read_text(encoding="utf-8"))["trustedWorkspaces"], [])

        # Malformed JSON / TOML and raw invalid UTF-8 bytes log warnings and never raise.
        bad_claude = self.root / "bad-claude.json"
        bad_claude.write_bytes(b"\xff\xfe{not utf8")
        with self.assertLogs("pmlib.agents.trust", level="WARNING"):
            self.assertFalse(trust_claude_workspace([str(self.sub.resolve())], bad_claude))
        self.assertEqual(bad_claude.read_bytes(), b"\xff\xfe{not utf8")

        bad_codex = self.root / "bad-codex.toml"
        bad_codex.write_bytes(b"\xff\xfe[projects]\n")
        with self.assertLogs("pmlib.agents.trust", level="WARNING"):
            self.assertFalse(trust_codex_workspace([str(self.sub.resolve())], bad_codex))
        self.assertEqual(bad_codex.read_bytes(), b"\xff\xfe[projects]\n")

        bad_toml = self.root / "broken-codex.toml"
        bad_toml.write_text("[projects.\nunterminated", encoding="utf-8")
        with self.assertLogs("pmlib.agents.trust", level="WARNING"):
            self.assertFalse(trust_codex_workspace([str(self.sub.resolve())], bad_toml))
        self.assertEqual(bad_toml.read_text(encoding="utf-8"), "[projects.\nunterminated")


class DispatchAndRecoveryTrustTests(unittest.TestCase):
    """Verify local worker pre-trust, strict displayed-dir matching, idle Claude reads, and remote allow_trust=False."""

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="pm-dispatch-trust-")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.repo = self.root / "example-repo"
        self.sub = self.repo / "sub-cli"
        self.other = self.root / "other-repo"
        self.sub.mkdir(parents=True)
        self.other.mkdir(parents=True)

    def _ctx(self, *, hc: FakeHc | None = None, config: dict | None = None) -> tuple[object, FakeHc]:
        clock = FakeClock()
        hc_port = hc if hc is not None else FakeHc(clock=clock)
        ctx = make_ctx(
            self.root / "ctx",
            pane="hc:t10",
            hc=hc_port,
            tui=FakeTui(server_ok=False),
            git=GitRepo(worktree_base=self.root / "worktrees"),
            procs=FakeProcs(self.root / "ctx" / "ledger"),
            clock=clock,
            config=config,
        )
        ctx.agents.outside_reads = lambda *a, **kw: []
        ctx.home.registrations.mkdir(parents=True, exist_ok=True)
        ctx.home.project("example-proj").root.mkdir(parents=True, exist_ok=True)
        ctx.home.registration("example-proj").write_text(json.dumps({
            "name": "pm-example-proj",
            "slug": "example-proj",
            "project": "example-proj",
            "repo": str(self.repo),
            "pane": "hc:t10",
            "folders": [{"path": str(self.repo), "alias": "example-repo", "git": False}],
        }), encoding="utf-8")
        return ctx, hc_port

    def test_dispatch_here_pretrusts_before_spawning_for_agy_claude_and_codex(self) -> None:
        for kind in ("agy", "claude", "codex"):
            with self.subTest(kind=kind):
                pretrust_seen_at_spawn: list[bool] = []
                ctx, hc = self._ctx()
                orig_start = hc.start_terminal

                def _spy_start(*args, **kwargs):
                    target = str(self.sub.resolve())
                    if kind == "agy":
                        p = ctx.agents.agy_dir / "settings.json"
                        pretrust_seen_at_spawn.append(
                            p.is_file() and target in json.loads(p.read_text(encoding="utf-8")).get("trustedWorkspaces", [])
                        )
                    elif kind == "claude":
                        p = ctx.agents.claude_state_file
                        pretrust_seen_at_spawn.append(
                            p.is_file() and json.loads(p.read_text(encoding="utf-8")).get("projects", {}).get(target, {}).get("hasTrustDialogAccepted") is True
                        )
                    else:
                        p = ctx.agents.codex_dir / "config.toml"
                        pretrust_seen_at_spawn.append(
                            p.is_file() and tomllib.loads(p.read_text(encoding="utf-8")).get("projects", {}).get(target, {}).get("trust_level") == "trusted"
                        )
                    return orig_start(*args, **kwargs)

                hc.start_terminal = _spy_start  # type: ignore[method-assign]
                brief = self.root / f"brief-{kind}.md"
                brief.write_text("Fix upload failure detection.", encoding="utf-8")
                res = Workers(ctx).dispatch(DispatchRequest(
                    repo="example-proj",
                    title=f"fix-{kind}",
                    brief=str(brief),
                    here=True,
                    path=str(self.sub),
                    kind=kind,
                    async_=True,
                ))
                self.assertTrue(res.task_id)
                self.assertEqual(pretrust_seen_at_spawn, [True])

    def test_dispatch_codex_succeeds_best_effort_when_config_toml_has_invalid_utf8(self) -> None:
        ctx, _hc = self._ctx()
        ctx.agents.codex_dir.mkdir(parents=True, exist_ok=True)
        bad_cfg = ctx.agents.codex_dir / "config.toml"
        bad_cfg.write_bytes(b"\xff\xfe[projects]\n")
        brief = self.root / "brief-bad-codex.md"
        brief.write_text("Investigate failure.", encoding="utf-8")
        with self.assertLogs("pmlib.agents.trust", level="WARNING"):
            res = Workers(ctx).dispatch(DispatchRequest(
                repo="example-proj",
                title="fix-codex-corrupt",
                brief=str(brief),
                here=True,
                path=str(self.sub),
                kind="codex",
                async_=True,
            ))
        self.assertTrue(res.task_id)
        self.assertEqual(bad_cfg.read_bytes(), b"\xff\xfe[projects]\n")

    def test_helper_start_pretrusts_cwd_before_spawning(self) -> None:
        ctx, _hc = self._ctx()
        res = Helpers(ctx).start(HelperStartRequest(
            prompt="Check logs", name="chk", kind="agy", cwd=str(self.sub), repo=str(self.repo), async_=True,
        ))
        self.assertTrue(res.terminal)
        settings = ctx.agents.agy_dir / "settings.json"
        self.assertTrue(settings.is_file())
        self.assertIn(str(self.sub.resolve()), json.loads(settings.read_text(encoding="utf-8"))["trustedWorkspaces"])

    def test_screen_symlink_normalization_and_strict_directory_boundaries(self) -> None:
        link = self.root / "alias-cli"
        link.symlink_to(self.sub)
        target = str(self.sub.resolve())
        other = str(self.other.resolve())

        for kind, tpl, expected_keys in (
            ("agy", AGY_TRUST_SCREEN, ["enter"]),
            ("claude", CLAUDE_TRUST_SCREEN, ["down", "enter"]),
            ("codex", CODEX_TRUST_SCREEN, ["enter"]),
        ):
            with self.subTest(kind=kind):
                screen_ok = tpl.format(directory=target)
                self.assertEqual(trust_dialog_dir(screen_ok), target)
                self.assertEqual(
                    known_prompt_action(
                        screen_ok, allow_trust=True, trust_dir=str(link), agent_kind=kind, require_trust_dir=True,
                    ),
                    ("trust", expected_keys),
                )
                self.assertEqual(classify_stuck_screen(screen_ok)["kind"], "trust")

                # Mismatched displayed directory MUST NEVER be confirmed when require_trust_dir=True.
                screen_other = tpl.format(directory=other)
                self.assertEqual(
                    known_prompt_action(
                        screen_other, allow_trust=True, trust_dir=target, agent_kind=kind, require_trust_dir=True,
                    ),
                    (None, None),
                )

        # Codex subdirectory trust applying to broader repo root MUST NOT match a narrower sub-dir task.
        sub_screen = CODEX_SUBDIR_TRUST_SCREEN.format(subdir=target, repo_root=str(self.repo.resolve()))
        self.assertEqual(trust_dialog_dir(sub_screen), str(self.repo.resolve()))
        self.assertEqual(
            known_prompt_action(
                sub_screen, allow_trust=True, trust_dir=target, agent_kind="codex", require_trust_dir=True,
            ),
            (None, None),
        )
        self.assertEqual(
            known_prompt_action(
                sub_screen, allow_trust=True, trust_dir=str(self.repo.resolve()), agent_kind="codex", require_trust_dir=True,
            ),
            ("trust", ["enter"]),
        )

        # Dangerous command menu stays rejected.
        danger = AGY_TRUST_SCREEN.format(directory=target).replace("> Yes, I trust this folder", "> Allow rm -rf command")
        self.assertEqual(
            known_prompt_action(danger, allow_trust=True, trust_dir=target, agent_kind="agy", require_trust_dir=True),
            (None, None),
        )

    def test_is_trusted_dir_binds_in_place_to_active_task_and_rejects_unbound(self) -> None:
        ctx, _hc = self._ctx()
        target = str(self.sub.resolve())
        self.assertFalse(is_trusted_dir(ctx, target, term="t20"))
        ctx.store.change_task("task-ip", lambda _: {
            "id": "task-ip",
            "status": "in_progress",
            "pane": "hc:t20",
            "repo": str(self.repo),
            "in_place": target,
        })
        self.assertTrue(is_trusted_dir(ctx, target, term="t20", task_id="task-ip"))
        self.assertFalse(is_trusted_dir(ctx, target, term="t99", task_id="task-ip"))
        self.assertFalse(is_trusted_dir(ctx, str(self.repo.resolve()), term="t20", task_id="task-ip"))
        self.assertFalse(is_trusted_dir(ctx, "/", term="t20", task_id="task-ip"))

    def test_stall_watcher_refuses_mismatched_dir_for_claude_codex_and_agy_in_place(self) -> None:
        dir_a = str(self.sub.resolve())
        dir_b = str(self.other.resolve())
        for kind, tpl, expected_keys in (
            ("agy", AGY_TRUST_SCREEN, ["enter"]),
            ("claude", CLAUDE_TRUST_SCREEN, ["down", "enter"]),
            ("codex", CODEX_TRUST_SCREEN, ["enter"]),
        ):
            with self.subTest(kind=kind, case="mismatched_dir_b"):
                hc = FakeHc(terminals={
                    "t20": {
                        "state": "live",
                        "status": {"state": "blocked"},
                        "turn": 1,
                        "cwd": dir_a,
                        "screen": tpl.format(directory=dir_b),
                    },
                })
                ctx, _ = self._ctx(hc=hc)
                task = {
                    "id": f"task-{kind}-bad",
                    "title": "in-place mismatch",
                    "repo": str(self.repo),
                    "project_slug": "example-proj",
                    "status": "in_progress",
                    "pane": "hc:t20",
                    "in_place": dir_a,
                    "worktree": "",
                    "dispatched": True,
                    "worker": {"kind": kind},
                }
                ctx.store.change_task(task["id"], lambda _: task)
                watcher = StallWatcher(ctx, stall_grace=0)
                ep = Endpoint(runtime="hc", terminal="t20", agent_kind=kind)
                store = EndpointTurnStore(ctx, ep, repo=str(self.repo))
                cfg = watcher._worker_cfg(store, task)
                self.assertTrue(cfg.recovery_allow_trust)
                self.assertIsNone(watcher._try_unblock_safe_prompt(task, "t20", {}, cfg))
                self.assertFalse(hc.terminals["t20"].get("keys"))

            with self.subTest(kind=kind, case="matching_dir_a"):
                hc = FakeHc(terminals={
                    "t20": {
                        "state": "live",
                        "status": {"state": "blocked"},
                        "turn": 1,
                        "cwd": dir_a,
                        "screen": tpl.format(directory=dir_a),
                    },
                })
                ctx, _ = self._ctx(hc=hc)
                task = {
                    "id": f"task-{kind}-ok",
                    "title": "in-place match",
                    "repo": str(self.repo),
                    "project_slug": "example-proj",
                    "status": "in_progress",
                    "pane": "hc:t20",
                    "in_place": dir_a,
                    "worktree": "",
                    "dispatched": True,
                    "worker": {"kind": kind},
                }
                ctx.store.change_task(task["id"], lambda _: task)
                watcher = StallWatcher(ctx, stall_grace=0)
                ep = Endpoint(runtime="hc", terminal="t20", agent_kind=kind)
                store = EndpointTurnStore(ctx, ep, repo=str(self.repo))
                cfg = watcher._worker_cfg(store, task)
                self.assertEqual(watcher._try_unblock_safe_prompt(task, "t20", {}, cfg), "trust")
                self.assertEqual(hc.terminals["t20"].get("keys"), [expected_keys])

        # Explicit opt-out via worker.turn.recovery_allow_trust disables auto-unblocking.
        hc_off = FakeHc(terminals={
            "t20": {"state": "live", "status": {"state": "blocked"}, "turn": 1, "cwd": dir_a,
                    "screen": AGY_TRUST_SCREEN.format(directory=dir_a)},
        })
        ctx_off, _ = self._ctx(hc=hc_off, config={"worker": {"turn": {"recovery_allow_trust": False}}})
        task_off = {
            "id": "task-off", "title": "off", "repo": str(self.repo), "project_slug": "example-proj",
            "status": "in_progress", "pane": "hc:t20", "in_place": dir_a, "worktree": "",
            "dispatched": True, "worker": {"kind": "agy"},
        }
        ctx_off.store.change_task("task-off", lambda _: task_off)
        watcher_off = StallWatcher(ctx_off, stall_grace=0)
        ep_off = Endpoint(runtime="hc", terminal="t20", agent_kind="agy")
        store_off = EndpointTurnStore(ctx_off, ep_off, repo=str(self.repo))
        cfg_off = watcher_off._worker_cfg(store_off, task_off)
        self.assertFalse(cfg_off.recovery_allow_trust)
        self.assertIsNone(watcher_off._try_unblock_safe_prompt(task_off, "t20", {}, cfg_off))
        self.assertFalse(hc_off.terminals["t20"].get("keys"))

    def test_send_when_ready_reads_idle_claude_screen_and_never_sends_into_trust_dialog(self) -> None:
        dir_a = str(self.sub.resolve())
        dir_b = str(self.other.resolve())

        # Case 1: Claude reports idle while matching trust dialog is on screen -> confirms first, then sends brief.
        class _IdleTrustHc(FakeHc):
            def __init__(self, screens: list[str], **kw):
                super().__init__(**kw)
                self._screens = list(screens)
                self._idx = 0

            def read(self, term: str, *, lines=None) -> str:
                s = self._screens[min(self._idx, len(self._screens) - 1)]
                return s

            def keys(self, term: str, *keys: str, errors: bool = False):
                res = super().keys(term, *keys, errors=errors)
                self._idx += 1
                return res

        hc_ok = _IdleTrustHc(
            [CLAUDE_TRUST_SCREEN.format(directory=dir_a), "❯ "],
            terminals={"t20": {"state": "live", "status": {"state": "idle"}, "turn": 0, "cwd": dir_a}},
        )
        ctx_ok, _ = self._ctx(hc=hc_ok)
        ctx_ok.store.change_task("task-cl-ok", lambda _: {
            "id": "task-cl-ok", "status": "in_progress", "pane": "hc:t20",
            "repo": str(self.repo), "in_place": dir_a, "worktree": "",
        })
        self.assertTrue(Workers(ctx_ok).send_when_ready(
            "t20", "brief", tries=5, pause=1, strict=True, trust=dir_a, kind="claude", task_id="task-cl-ok",
        ))
        self.assertEqual(hc_ok.terminals["t20"].get("keys"), [["down", "enter"]])
        self.assertEqual(len(hc_ok.sent), 1)

        # Case 2: Claude reports idle while trust dialog shows DIFFERENT dir B -> neither confirms nor types brief!
        hc_bad = _IdleTrustHc(
            [CLAUDE_TRUST_SCREEN.format(directory=dir_b)],
            terminals={"t20": {"state": "live", "status": {"state": "idle"}, "turn": 0, "cwd": dir_a}},
        )
        ctx_bad, _ = self._ctx(hc=hc_bad)
        ctx_bad.store.change_task("task-cl-bad", lambda _: {
            "id": "task-cl-bad", "status": "in_progress", "pane": "hc:t20",
            "repo": str(self.repo), "in_place": dir_a, "worktree": "",
        })
        self.assertFalse(Workers(ctx_bad).send_when_ready(
            "t20", "brief", tries=3, pause=1, strict=True, trust=dir_a, kind="claude", task_id="task-cl-bad",
        ))
        self.assertFalse(hc_bad.terminals["t20"].get("keys"))
        self.assertEqual(hc_bad.sent, [])

        # Case 3: Claude reports idle with allow_trust=False -> still reads screen and holds brief back!
        hc_off = _IdleTrustHc(
            [CLAUDE_TRUST_SCREEN.format(directory=dir_a)],
            terminals={"t20": {"state": "live", "status": {"state": "idle"}, "turn": 0, "cwd": dir_a}},
        )
        ctx_off, _ = self._ctx(hc=hc_off, config={"worker": {"recovery": {"allow_trust": False}}})
        ctx_off.store.change_task("task-cl-off", lambda _: {
            "id": "task-cl-off", "status": "in_progress", "pane": "hc:t20",
            "repo": str(self.repo), "in_place": dir_a, "worktree": "",
        })
        self.assertFalse(Workers(ctx_off).send_when_ready(
            "t20", "brief", tries=3, pause=1, strict=True, trust=dir_a, kind="claude", task_id="task-cl-off",
        ))
        self.assertFalse(hc_off.terminals["t20"].get("keys"))
        self.assertEqual(hc_off.sent, [])

    def test_remote_ready_worker_delivers_brief_even_when_allow_trust_is_false(self) -> None:
        term = "dev/t9"
        tree = "/home/dev/.herdr/worktrees/example-repo/dev-topic"
        hc = FakeHc(terminals={
            term: {"state": "live", "status": {"state": "idle"}, "turn": 0, "screen": "> "},
        })
        ctx, _ = self._ctx(hc=hc, config={"worker": {"turn": {"recovery_allow_trust": False}}})
        task_id = "remote-no-trust"
        ctx.store.change_task(task_id, lambda _: {
            "id": task_id, "status": "in_progress", "pane": f"hc:{term}",
        })
        record_remote_worker(
            ctx, task_id, machine="dev", terminal="t9", epoch=1, pm_command="pm.py",
            prep=RemotePrep(
                worktree=tree, state_dir="/home/dev/state", base_sha="base",
                repo="/home/dev/project/repos/example-repo",
            ),
        )
        seen: dict = {}
        with mock.patch.object(ctx.hc, "machines", create=True, return_value=[{"name": "dev", "state": "connected"}]):
            ok = Workers(ctx).send_when_ready(
                term, "remote brief", tries=3, pause=1, strict=True, trust=tree, kind="claude",
                seen=seen, task_id=task_id,
            )
        self.assertTrue(ok)
        self.assertFalse(seen.get("remote_dispatch_changed"))
        self.assertEqual(len(hc.sent), 1)
        self.assertFalse(hc.terminals[term].get("keys"))

    def test_triage_allows_matching_in_place_trust_and_blocks_mismatched_dir(self) -> None:
        target = str(self.sub.resolve())
        hc = FakeHc(terminals={
            "t10": {"state": "live", "status": {"state": "idle"}, "cwd": str(self.repo)},
            "t20": {"state": "live", "status": {"state": "blocked"}, "cwd": target,
                    "screen": AGY_TRUST_SCREEN.format(directory=target)},
        })
        ctx, _ = self._ctx(hc=hc)
        ctx.store.change_task("task-ip", lambda _: {
            "id": "task-ip", "title": "fix", "repo": str(self.repo), "project_slug": "example-proj",
            "status": "in_progress", "pane": "hc:t20", "in_place": target, "worktree": "",
            "worker": {"kind": "agy"},
        })
        res = Landing(ctx).triage(TriageRequest(id="task-ip"))
        self.assertIn("triage delegated", res.said[-1][1])
        self.assertEqual(ctx.store.task("task-ip")["status"], "in_progress")

        hc.terminals["t20"]["screen"] = AGY_TRUST_SCREEN.format(directory=str(self.other.resolve()))
        res_bad = Landing(ctx).triage(TriageRequest(id="task-ip"))
        self.assertIn("blocked", res_bad.said[-1][1])
        self.assertEqual(ctx.store.task("task-ip")["status"], "blocked")

    def test_managed_worktree_send_when_ready_strictly_rejects_mismatched_claude_and_codex_dir(self) -> None:
        wt_a = self.root / "worktrees" / "example-repo" / "fix-a"
        wt_b = self.root / "worktrees" / "example-repo" / "fix-b"
        wt_a.mkdir(parents=True)
        wt_b.mkdir(parents=True)
        dir_a = str(wt_a.resolve())
        dir_b = str(wt_b.resolve())

        for kind, tpl in (("claude", CLAUDE_TRUST_SCREEN), ("codex", CODEX_TRUST_SCREEN)):
            with self.subTest(kind=kind):
                hc = FakeHc(terminals={
                    "t20": {
                        "state": "live",
                        "status": {"state": "idle"},
                        "turn": 0,
                        "cwd": dir_a,
                        "screen": tpl.format(directory=dir_b),
                    },
                })
                ctx, _ = self._ctx(hc=hc)
                ctx.store.change_task("task-wt-mismatch", lambda _: {
                    "id": "task-wt-mismatch", "status": "in_progress", "pane": "hc:t20",
                    "repo": str(self.repo), "worktree": dir_a,
                })
                # Even inside the managed worktrees root, mismatched dir B MUST NEVER be confirmed or typed into.
                ok = Workers(ctx).send_when_ready(
                    "t20", "brief", tries=2, pause=1, strict=True, trust=dir_a, kind=kind, task_id="task-wt-mismatch",
                )
                self.assertFalse(ok)
                self.assertFalse(hc.terminals["t20"].get("keys"))
                self.assertEqual(hc.sent, [])

    def test_review_worker_custom_worktree_idle_claude_confirms_trust_before_sending_brief(self) -> None:
        custom_wt = self.root / "custom-wt" / "feat-x"
        custom_wt.mkdir(parents=True)
        wt_str = str(custom_wt.resolve())

        class _ReviewTrustHc(FakeHc):
            def __init__(self, screens: list[str], **kw):
                super().__init__(**kw)
                self._screens = list(screens)
                self._idx = 0

            def start_terminal(self, name, cwd, argv, placement=(), **kw):
                term = super().start_terminal(name, cwd, argv, placement=placement, **kw)
                self.terminals[term].update(state="live", status={"state": "idle"}, turn=0, cwd=str(cwd))
                return term

            def read(self, term: str, *, lines=None) -> str:
                return self._screens[min(self._idx, len(self._screens) - 1)]

            def keys(self, term: str, *keys: str, errors: bool = False):
                res = super().keys(term, *keys, errors=errors)
                self._idx += 1
                return res

        hc = _ReviewTrustHc([CLAUDE_TRUST_SCREEN.format(directory=wt_str), "❯ "])
        ctx, _ = self._ctx(hc=hc)
        # Corrupt .claude.json so pre-trust fails best-effort and runtime trust detection MUST handle it!
        ctx.agents.claude_state_file.write_bytes(b"\xff\xfe{corrupt")
        ctx.store.change_task("task-rv", lambda _: {
            "id": "task-rv", "number": 1, "title": "Fix feature", "project": "example-proj",
            "project_slug": "example-proj", "repo": str(self.repo), "base": "main", "branch": "feat-x",
            "status": "review", "worktree": wt_str, "pane": "hc:t20",
        })
        with self.assertLogs("pmlib.agents.trust", level="WARNING"):
            res = Reviews(ctx).start(ReviewRequest(id="task-rv", kind="claude", wait=True))
        self.assertTrue(res.review_id)
        rev_task = ctx.store.task(res.review_id)
        rev_term = rev_task["pane"].removeprefix("hc:")
        self.assertEqual(hc.terminals[rev_term].get("keys"), [["down", "enter"]])
        self.assertEqual(len(hc.sent), 1)

    def test_allow_trust_semantics_unified_across_trust_stalls_and_send(self) -> None:
        dir_a = str(self.sub.resolve())
        for cfg in (
            {"pm": {"turn": {"recovery_allow_trust": False}}},
            {"pm": {"recovery_allow_trust": False}},
            {"pm": {"recovery": {"allow_trust": False}}},
            {"worker": {"turn": {"recovery_allow_trust": False}}},
            {"worker": {"recovery_allow_trust": False}},
            {"worker": {"recovery": {"allow_trust": False}}},
        ):
            with self.subTest(cfg=cfg):
                # 1. Shared policy + turn_reducer agree.
                self.assertFalse(workspace_trust_allowed(cfg))
                self.assertFalse(worker_turn_config_from_dict(cfg).recovery_allow_trust)

                # 2. Pre-trust skips writing.
                hc = FakeHc(terminals={
                    "t20": {
                        "state": "live", "status": {"state": "blocked"}, "turn": 1, "cwd": dir_a,
                        "screen": AGY_TRUST_SCREEN.format(directory=dir_a),
                    },
                })
                ctx, _ = self._ctx(hc=hc, config=cfg)
                self.assertFalse(ctx.agents.ensure_workspace_trusted("agy", self.sub))
                self.assertFalse((ctx.agents.agy_dir / "settings.json").exists())

                # 3. StallWatcher refuses auto-unblock.
                task = {
                    "id": "task-unified", "title": "unified", "repo": str(self.repo),
                    "project_slug": "example-proj", "status": "in_progress", "pane": "hc:t20",
                    "in_place": dir_a, "worktree": "", "dispatched": True, "worker": {"kind": "agy"},
                }
                ctx.store.change_task("task-unified", lambda _: task)
                watcher = StallWatcher(ctx, stall_grace=0)
                ep = Endpoint(runtime="hc", terminal="t20", agent_kind="agy")
                store = EndpointTurnStore(ctx, ep, repo=str(self.repo))
                w_cfg = watcher._worker_cfg(store, task)
                self.assertFalse(w_cfg.recovery_allow_trust)
                self.assertIsNone(watcher._try_unblock_safe_prompt(task, "t20", {}, w_cfg))
                self.assertFalse(hc.terminals["t20"].get("keys"))

                # 4. send_when_ready also refuses auto-confirm.
                self.assertFalse(Workers(ctx).send_when_ready(
                    "t20", "brief", tries=2, pause=1, trust=dir_a, kind="agy", task_id="task-unified",
                ))
                self.assertFalse(hc.terminals["t20"].get("keys"))

    def test_pm_start_rotate_and_seat_pretrust_workspace_and_tolerate_errors(self) -> None:
        resolved_repo = str(self.repo.resolve())
        # 1. ManagerSessions.start pre-trusts the project repo for agy / claude / codex.
        for kind in ("agy", "claude", "codex"):
            with self.subTest(phase="start", kind=kind), tempfile.TemporaryDirectory() as td:
                ctx = make_ctx(Path(td))
                with mock.patch("pmlib.events.deliver.Delivery.ensure_running"):
                    res = ManagerSessions(ctx).start(self.repo, kind=kind, no_app_space=True)
                self.assertTrue(res.terminal)
                if kind == "agy":
                    data = json.loads((ctx.agents.agy_dir / "settings.json").read_text(encoding="utf-8"))
                    self.assertIn(resolved_repo, data["trustedWorkspaces"])
                elif kind == "claude":
                    data = json.loads(ctx.agents.claude_state_file.read_text(encoding="utf-8"))
                    self.assertTrue(data["projects"][resolved_repo]["hasTrustDialogAccepted"])
                else:
                    data = tomllib.loads((ctx.agents.codex_dir / "config.toml").read_text(encoding="utf-8"))
                    self.assertEqual(data["projects"][resolved_repo]["trust_level"], "trusted")

        # 2. ManagerSessions.rotate pre-trusts the target engine before queuing seat rotation.
        with self.subTest(phase="rotate"), tempfile.TemporaryDirectory() as td:
            term = "seat-pm"
            pid = os.getpid()
            hc = FakeHc(terminals={
                term: {
                    "state": "live", "status": {"state": "idle", "app": "claude-code"}, "turn": 1,
                    "foreground": {"pid": pid, "argv": ["claude"]},
                    "labels": {"pm": self.repo.name, "pm.seat": "1"},
                },
            })
            ctx = make_ctx(Path(td), hc=hc)
            ctx.store.change_registration(self.repo.name, lambda _: {
                "slug": self.repo.name, "repo": str(self.repo), "agent": "claude",
                "runtime": "hc", "seat": True, "terminal": term, "pane": f"hc:{term}", "epoch": 1,
            })
            files = ctx.home.project(self.repo.name)
            files.ensure()
            write_json(files.seat_state, {"terminal": term, "agent_pid": pid, "kind": "claude", "session_seq": 1, "pid": pid})
            with mock.patch("pmlib.events.deliver.Delivery.ensure_running"):
                rot = ManagerSessions(ctx).rotate(self.repo, kind="agy")
            self.assertEqual(rot.mode, "seat")
            data = json.loads((ctx.agents.agy_dir / "settings.json").read_text(encoding="utf-8"))
            self.assertIn(resolved_repo, data["trustedWorkspaces"])

        # 3. ManagerSessions.seat pre-trusts workspace right before spawning child.
        with self.subTest(phase="seat"), tempfile.TemporaryDirectory() as td:
            ctx = make_ctx(Path(td), hc_terminal="seat-s", pane="hc:seat-s")
            seen_trusted_before_spawn: list[bool] = []

            class _ExitProc:
                pid = os.getpid()

                def poll(self) -> int:
                    return 0

                def wait(self) -> int:
                    return 0

            def _fake_spawn(*_a, **_kw):
                settings = ctx.agents.agy_dir / "settings.json"
                seen_trusted_before_spawn.append(
                    settings.is_file() and resolved_repo in json.loads(settings.read_text(encoding="utf-8")).get("trustedWorkspaces", [])
                )
                return _ExitProc()

            with mock.patch("pmlib.manager.service._spawn_seat_child", side_effect=_fake_spawn):
                ManagerSessions(ctx).seat(self.repo, ["agy"], slug=self.repo.name, kind="agy")
            self.assertEqual(seen_trusted_before_spawn, [True])

        # 4. Failure tolerance: an unexpected error in ensure_workspace_trusted must not block PM start/rotate.
        with self.subTest(phase="fault_tolerant"), tempfile.TemporaryDirectory() as td:
            ctx = make_ctx(Path(td))
            with mock.patch.object(ctx.agents, "ensure_workspace_trusted", side_effect=RuntimeError("trust boom")), \
                    mock.patch("pmlib.events.deliver.Delivery.ensure_running"):
                res = ManagerSessions(ctx).start(self.repo, kind="agy", no_app_space=True)
            self.assertTrue(res.terminal)

    def test_supervisor_w3_unblocks_project_trust_and_rejects_foreign_or_unknown_dialogs(self) -> None:
        proj_dir = str(self.repo.resolve())
        other_dir = str(self.other.resolve())

        class _CaptureTransport:
            def __init__(self) -> None:
                self.unblocks: list[tuple[str, tuple[str, ...]]] = []

            def unblock_prompt(self, ep: Endpoint, keys: list[str]) -> bool:
                self.unblocks.append((ep.uid, tuple(keys)))
                return True

        def _run_w3(
            *,
            kind: str,
            screen: str,
            rec_agent: str | None = None,
            info_app: str | None = None,
            seat_kind: str | None = None,
            sup_target: str | None = None,
        ) -> tuple[list[tuple[str, tuple[str, ...]]], list[dict]]:
            with tempfile.TemporaryDirectory() as td:
                hc = FakeHc(terminals={
                    "pm1": {
                        "state": "live",
                        "status": {"state": "blocked", **({"app": info_app} if info_app else {})},
                        "turn": 1,
                        "screen": screen,
                        "foreground": {"pid": os.getpid(), "argv": [kind]},
                    },
                })
                ctx = make_ctx(Path(td), hc=hc)
                slug = self.repo.name
                rec = {
                    "slug": slug,
                    "repo": proj_dir,
                    "agent": rec_agent or kind,
                    "runtime": "hc",
                    "terminal": "pm1",
                    "pane": "hc:pm1",
                    "epoch": 2,
                    "endpoint": {"runtime": "hc", "terminal": "pm1", "agent_kind": rec_agent or kind, "epoch": 2},
                }
                ctx.store.change_registration(slug, lambda _: rec)
                if seat_kind:
                    files = ctx.home.project(slug)
                    files.ensure()
                    write_json(files.seat_state, {"terminal": "pm1", "agent_pid": os.getpid(), "kind": seat_kind, "session_seq": 2})
                transport = _CaptureTransport()
                # Pass slug (matching Deliverer's `ProjectSupervisor(ctx, self.slug)`) by default.
                sup = ProjectSupervisor(ctx, sup_target if sup_target is not None else slug, transport=transport)
                info = hc.get_raw("pm1")
                sup.observe_and_reduce(rec, info)
                obs = [
                    json.loads(ln)
                    for ln in sup.tracker.files.pm_turn_journal.read_text(encoding="utf-8").splitlines()
                    if ln.strip()
                ] if sup.tracker.files.pm_turn_journal.exists() else []
                return transport.unblocks, [o for o in obs if o.get("kind") == "recovery_result"]

        # Own project directory: agy, claude, codex all auto-confirmed by supervisor W3.
        for kind, tpl, expected_keys in (
            ("agy", AGY_TRUST_SCREEN, ("enter",)),
            ("claude", CLAUDE_TRUST_SCREEN, ("down", "enter")),
            ("codex", CODEX_TRUST_SCREEN, ("enter",)),
        ):
            with self.subTest(case="own_dir", kind=kind):
                unblocks, results = _run_w3(kind=kind, screen=tpl.format(directory=proj_dir))
                self.assertEqual([k for _, k in unblocks], [expected_keys])
                self.assertTrue(any(r.get("outcome") == "unblocked" and r.get("detail") == "trust" for r in results))

        # Mid-rotation: registration still says `claude`, live foreground/seat is `agy` on project dir -> still unblocks!
        with self.subTest(case="mid_rotation_claude_to_agy"):
            unblocks, results = _run_w3(
                kind="agy",
                screen=AGY_TRUST_SCREEN.format(directory=proj_dir),
                rec_agent="claude",
                info_app="antigravity",
                seat_kind="agy",
            )
            self.assertEqual([k for _, k in unblocks], [("enter",)])
            self.assertTrue(any(r.get("outcome") == "unblocked" for r in results))

        # Foreign directory: MUST fail-closed as unsafe_dialog for agy, claude, and codex!
        for kind, tpl in (
            ("agy", AGY_TRUST_SCREEN),
            ("claude", CLAUDE_TRUST_SCREEN),
            ("codex", CODEX_TRUST_SCREEN),
        ):
            with self.subTest(case="foreign_dir", kind=kind):
                unblocks, results = _run_w3(kind=kind, screen=tpl.format(directory=other_dir))
                self.assertEqual(unblocks, [])
                self.assertTrue(any(r.get("outcome") == "unsafe_dialog" for r in results))

        # Dangerous / non-trust agy menu stays fail-closed even when mentioning project directory.
        with self.subTest(case="unsafe_agy_command_menu"):
            danger = AGY_TRUST_SCREEN.format(directory=proj_dir).replace(
                "> Yes, I trust this folder", "> Allow rm -rf command"
            )
            unblocks, results = _run_w3(kind="agy", screen=danger)
            self.assertEqual(unblocks, [])
            self.assertTrue(any(r.get("outcome") == "unsafe_dialog" for r in results))


if __name__ == "__main__":
    unittest.main()
