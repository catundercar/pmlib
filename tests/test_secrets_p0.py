"""Unit tests for P0 secrets management: scanner, 5 entry interceptions, worker deny rules, permissions, and CLI."""
from __future__ import annotations

import argparse
import fnmatch
import io
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pmlib import cli, discord as discord_mod, hooks as hooks_mod, library as library_mod
from pmlib.agents import reads as reads_mod
from pmlib.commands import project as project_cmd, secrets as secrets_cmd
from pmlib.errors import SecretDetected
from pmlib.helpers.records import capture_helper_screen_for
from pmlib.helpers.service import Helpers
from pmlib.ledger.ledger import Ledger
from pmlib.memory import dream as dream_mod
from pmlib.memory.layer import SECRET as LAYER_SECRET, MemoryLayer, MemoryRefused
from pmlib.project.services import Services
from pmlib.project.turn_state import TurnTracker
from pmlib.secrets.perms import audit_permissions, ensure_private_dir
from pmlib.secrets.scan import (
    DISCORD_BLOCKED_PLACEHOLDER,
    SECRET,
    has_secret,
    sanitize_path,
    scan_argv,
    scan_file,
    scan_text,
    scrub_dry_run,
)
from pmlib.workers import brief as brief_mod, dispatch as dispatch_mod
from pmlib.workers.service import DispatchRequest, EscalateRequest, Workers
from tests.fakes import make_ctx

POSIX = os.name == "posix"

# Synthetic test-only tokens (never real credentials).
FAKE_ANTHROPIC = "sk-ant-" + "test-fake-0123456789abcdef012345"
FAKE_OPENAI = "sk-" + "test-fake-0123456789abcdef012345"
FAKE_GH_PAT = "github_pat_" + "TestFake0123456789abcdefghijklmno"
FAKE_GHP = "ghp_" + "TestFake0123456789abcdefghijklmnop"
FAKE_AWS = "AKIA" + "TESTFAKE01234567"
FAKE_SLACK = "xoxb-" + "1234567890-fake-token"
FAKE_GOOGLE = "AIza" + "SyTestFake0123456789abcdefghijk01234"
FAKE_GITLAB = "glpat-" + "TestFake0123456789abcdef"
FAKE_NPM = "npm_" + "TestFake0123456789abcdefghijklmn"
FAKE_JWT_3 = "eyJhbGciOiJIUzI1NiJ9" + ".eyJzdWIiOiJ0ZXN0In0" + ".fake_sig_0123456789"
FAKE_JWT_2 = "eyJhbGciOiJub25lIn0" + ".eyJzdWIiOiJ0ZXN0In0"
FAKE_BEARER = "Bearer " + "fake_opaque_token_0123456789abcdef"
FAKE_PEM = "-----BEGIN RSA " + "PRIVATE KEY-----"


class SecretScanTests(unittest.TestCase):
    def test_left_boundary_eliminates_slug_false_positives(self):
        safe_samples = [
            "task-multi-repo-diff-check-0123456789abcdef",
            "ask-view-not-found-0123456789abcdefghij",
            "disk-space-monitor-0123456789abcdefghij",
            "desk-cleanup-script-0123456789abcdefghij",
            "prefix_sk-test-fake-0123456789abcdef012345",
            "npm_package_dependencies_long_identifier_name",
            "secret://global/OPENAI_API_KEY",
            "Authorization: Bearer secret://project:demo/API_TOKEN",
            "Authorization: Bearer <your-token>",
            "«secret://project:demo/ANTHROPIC_API_KEY»",
        ]
        for sample in safe_samples:
            with self.subTest(sample=sample):
                self.assertFalse(has_secret(sample))
                self.assertEqual(scan_text(sample), [])
                self.assertIsNone(SECRET.search(sample))

    def test_detects_all_required_secret_kinds_without_leaking_plaintext(self):
        cases = [
            (FAKE_ANTHROPIC, "anthropic_api_key", "ANTHROPIC_API_KEY"),
            (FAKE_OPENAI, "openai_api_key", "OPENAI_API_KEY"),
            (FAKE_GH_PAT, "github_pat", "GITHUB_TOKEN"),
            (FAKE_GHP, "github_token", "GITHUB_TOKEN"),
            (FAKE_AWS, "aws_access_key", "AWS_ACCESS_KEY_ID"),
            (FAKE_SLACK, "slack_token", "SLACK_TOKEN"),
            (FAKE_GOOGLE, "google_api_key", "GOOGLE_API_KEY"),
            (FAKE_GITLAB, "gitlab_pat", "GITLAB_TOKEN"),
            (FAKE_NPM, "npm_token", "NPM_TOKEN"),
            (FAKE_JWT_3, "jwt", "JWT_TOKEN"),
            (FAKE_JWT_2, "jwt", "JWT_TOKEN"),
            (FAKE_BEARER, "bearer_token", "BEARER_TOKEN"),
            (FAKE_PEM, "private_key", "PRIVATE_KEY"),
        ]
        for token, expected_kind, expected_name in cases:
            with self.subTest(kind=expected_kind):
                text = f"line one\nvalue={token}\n"
                findings = scan_text(text, scope="project:demo")
                self.assertEqual(len(findings), 1)
                finding = findings[0]
                self.assertEqual(set(finding.keys()), {"line", "col", "kind", "suggested_ref"})
                self.assertEqual(finding["line"], 2)
                self.assertEqual(finding["col"], 7)
                self.assertEqual(finding["kind"], expected_kind)
                self.assertEqual(finding["suggested_ref"], f"secret://project:demo/{expected_name}")
                self.assertNotIn(token, json.dumps(findings))

    def test_overlapping_bearer_and_specific_key_deduplicates_to_specific_kind(self):
        findings = scan_text(f"Authorization: Bearer {FAKE_ANTHROPIC}")
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0]["kind"], "anthropic_api_key")
        self.assertNotIn(FAKE_ANTHROPIC, json.dumps(findings))

    def test_memory_library_and_dream_share_updated_secret_regex(self):
        self.assertIs(LAYER_SECRET, SECRET)
        self.assertIs(library_mod.SECRET, SECRET)
        self.assertIs(dream_mod.SECRET, SECRET)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            repo = root / "demo"
            repo.mkdir()
            ctx = make_ctx(root / "ledger")
            layer = MemoryLayer(ctx, repo)
            mem, _ = layer.remember(
                "Track task-multi-repo-diff-check-0123456789abcdef without false positives",
                writer=("pm", "pm"),
                kind="project",
                name="task-multi-repo-slug",
                verified="verified in unit test",
            )
            self.assertEqual(mem["name"], "task-multi-repo-slug")

            for token in (FAKE_ANTHROPIC, FAKE_GOOGLE, FAKE_JWT_3, FAKE_GITLAB, FAKE_NPM):
                with self.subTest(token_prefix=token[:8]):
                    with self.assertRaises(MemoryRefused):
                        layer.remember(
                            f"Never store {token}",
                            writer=("pm", "pm"),
                            kind="project",
                            name="reject-secret",
                        )

            lib = library_mod.LibraryService(ctx)
            ctx.store.change_registration("demo", lambda _: {"slug": "demo", "repo": str(repo), "name": "pm-demo"})
            with self.assertRaises(MemoryRefused):
                lib.save_memory_file(
                    repo,
                    False,
                    "lib-secret-reject",
                    f"---\nname: lib-secret-reject\ndescription: has key\nmetadata:\n  type: project\n  topic: ops\n---\n{FAKE_ANTHROPIC}\n",
                    writer=("user", "user"),
                )

    def test_scan_file_decodes_jsonl_escaped_newlines_and_sanitize_path_redacts_secret_filenames(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            jl = root / "events.jsonl"
            # JSON-encoded `\n` places literal `n` right before `sk-ant-...` in raw bytes.
            jl.write_text(json.dumps({"type": "user", "text": f"line1\n{FAKE_ANTHROPIC}"}) + "\n", encoding="utf-8")
            findings = scan_file(jl, scope="project:demo")
            self.assertEqual(len(findings), 1)
            self.assertEqual(findings[0]["kind"], "anthropic_api_key")
            self.assertEqual(findings[0]["line"], 1)
            self.assertNotIn(FAKE_ANTHROPIC, json.dumps(findings))

            # Path sanitization redacts secret tokens in filenames without harming normal task slugs.
            secret_name = root / f"leak-{FAKE_ANTHROPIC}.txt"
            sanitized = sanitize_path(secret_name)
            self.assertNotIn(FAKE_ANTHROPIC, sanitized)
            self.assertIn("<redacted>", sanitized)
            safe_slug_path = root / "task-multi-repo-diff-check-0123456789abcdef.md"
            self.assertEqual(sanitize_path(safe_slug_path), str(safe_slug_path))


class EntryInterceptionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.repo = self.root / "demo"
        self.repo.mkdir()
        self.ctx = make_ctx(self.root / "ledger", pane="hc:t-pm", hc_terminal="t-pm")
        self.ctx.store.change_registration(
            "demo",
            lambda _: {
                "slug": "demo",
                "name": "pm-demo",
                "repo": str(self.repo),
                "pane": "hc:t-pm",
                "terminal": "t-pm",
                "runtime": "hc",
                "agent": "claude",
                "discord": {"channel_id": "123456"},
            },
        )
        self.ctx.hc.terminals["t-pm"] = {
            "state": "live",
            "status": {"state": "idle", "app": "claude-code"},
            "labels": {"pm": "demo"},
        }

    def test_1_hook_turn_blocks_dudu_pm_and_worker_but_not_standalone_sessions(self):
        # 1a. Dudu PM session -> blocked
        payload = json.dumps({
            "hook_event_name": "UserPromptSubmit",
            "cwd": str(self.repo),
            "prompt": f"Please configure {FAKE_ANTHROPIC} now",
        })
        with mock.patch.object(sys, "stdin", io.StringIO(payload)):
            hooks_mod.cmd_hook_turn(argparse.Namespace(), ctx=self.ctx)
        out = self.ctx.out.stdout.strip()
        parsed = json.loads(out)
        self.assertEqual(parsed["decision"], "block")
        self.assertIn("pm.py secret set", parsed["reason"])
        self.assertNotIn(FAKE_ANTHROPIC, out)
        self.assertEqual(self.ctx.store.all_events("demo"), [])

        # 1b. Verified dudu worker session -> blocked
        worktree = self.root / "wt-1"
        worktree.mkdir()
        Ledger(self.ctx).save({
            "id": "demo-w1",
            "title": "worker task",
            "project": "demo",
            "project_slug": "demo",
            "repo": str(self.repo),
            "worktree": str(worktree),
            "pane": "hc:t-w1",
            "status": "in_progress",
            "owner": "pm",
            "created": self.ctx.clock.now(),
        })
        worker_ctx = make_ctx(self.root / "ledger", pane="hc:t-w1", hc_terminal="t-w1")
        worker_ctx.hc.terminals["t-w1"] = {
            "state": "live",
            "cwd": str(worktree),
            "labels": {"task": "demo-w1"},
        }
        worker_payload = json.dumps({
            "hook_event_name": "UserPromptSubmit",
            "cwd": str(worktree),
            "prompt": f"Use {FAKE_GOOGLE}",
        })
        with mock.patch.object(sys, "stdin", io.StringIO(worker_payload)):
            hooks_mod.cmd_hook_turn(argparse.Namespace(), ctx=worker_ctx)
        w_out = worker_ctx.out.stdout.strip()
        w_parsed = json.loads(w_out)
        self.assertEqual(w_parsed["decision"], "block")
        self.assertIn("pm.py secret set", w_parsed["reason"])
        self.assertNotIn(FAKE_GOOGLE, w_out)

        # 1c. Standalone non-dudu Claude session -> NOT blocked
        standalone_dir = self.root / "standalone"
        standalone_dir.mkdir()
        standalone_ctx = make_ctx(self.root / "ledger", pane="", hc_terminal="")
        standalone_payload = json.dumps({
            "hook_event_name": "UserPromptSubmit",
            "cwd": str(standalone_dir),
            "prompt": f"Standalone prompt with {FAKE_ANTHROPIC}",
        })
        with mock.patch.object(sys, "stdin", io.StringIO(standalone_payload)):
            hooks_mod.cmd_hook_turn(argparse.Namespace(), ctx=standalone_ctx)
        self.assertEqual(standalone_ctx.out.stdout.strip(), "")

    def test_2_store_and_project_send_reject_with_structured_secret_detected(self):
        # Direct store.append_event_receipt guard
        with self.assertRaises(SecretDetected) as caught:
            self.ctx.store.append_event("demo", {"type": "user", "text": f"token={FAKE_OPENAI}"})
        self.assertEqual(caught.exception.payload["error"], "secret_detected")
        self.assertEqual(caught.exception.findings[0]["kind"], "openai_api_key")
        self.assertNotIn(FAKE_OPENAI, json.dumps(caught.exception.payload))
        self.assertFalse(self.ctx.home.project("demo").conversation.exists())

        # TurnTracker.send_user_message rejects before touching mailbox or conversation.jsonl
        tracker = TurnTracker(self.ctx, "demo")
        with self.assertRaises(SecretDetected) as caught2:
            tracker.send_user_message(msg_id="msg-secret-1", text=f"key is {FAKE_ANTHROPIC}")
        self.assertEqual(caught2.exception.payload["error"], "secret_detected")
        self.assertEqual(tracker.pm_mailbox.active_items(), [])
        self.assertFalse(self.ctx.home.project("demo").conversation.exists())

        # CLI `pm.py project send` emits structured JSON error `secret_detected` and exits 1
        a = argparse.Namespace(
            project_cmd="send",
            slug="demo",
            msg_id="msg-secret-2",
            question="",
            text=f"paste {FAKE_JWT_3}",
            from_file=None,
            words=[],
        )
        with self.assertRaises(SystemExit) as exited:
            project_cmd.cmd_project(a, ctx=self.ctx)
        self.assertEqual(exited.exception.code, 1)
        out = self.ctx.out.stdout.strip()
        err_obj = json.loads(out)
        self.assertEqual(err_obj["error"], "secret_detected")
        self.assertEqual(err_obj["findings"][0]["kind"], "jwt")
        self.assertNotIn(FAKE_JWT_3, out)
        self.assertFalse(self.ctx.home.project("demo").conversation.exists())

    def test_3_dispatch_dry_run_memory_and_escalate_reject_before_spawning_or_writing(self):
        # 3a. Direct keep_sent_for & write_thin_brief_for
        with self.assertRaises(SecretDetected) as caught:
            brief_mod.keep_sent_for(self.ctx, "demo-task-1", f"Deploy using {FAKE_ANTHROPIC}")
        self.assertIn("secret://", str(caught.exception))
        self.assertNotIn(FAKE_ANTHROPIC, str(caught.exception))
        self.assertFalse((self.ctx.home.sent_dir / "demo-task-1.md").exists())

        with self.assertRaises(SecretDetected) as caught2:
            dispatch_mod.write_thin_brief_for(self.ctx, "thin-demo", f"Token {FAKE_GH_PAT}")
        self.assertIn("secret://", str(caught2.exception))
        self.assertNotIn(FAKE_GH_PAT, str(caught2.exception))
        self.assertFalse(self.ctx.home.sent_dir.exists())

        # 3b. dispatch --brief rejects BEFORE starting any terminal or registering any orphan task
        bad_brief = self.root / "bad-brief.md"
        bad_brief.write_text(f"Run with {FAKE_ANTHROPIC}\n", encoding="utf-8")
        svc = Workers(self.ctx)
        with self.assertRaises(SecretDetected) as caught3:
            svc.dispatch(DispatchRequest(
                repo=str(self.repo),
                brief=str(bad_brief),
                here=True,
                title="bad dispatch",
            ))
        self.assertNotIn(FAKE_ANTHROPIC, str(caught3.exception))
        self.assertEqual([c for c in self.ctx.hc.calls if c and c[0] in ("run", "start_terminal")], [])
        self.assertEqual(Ledger(self.ctx).all_tasks(), [])

        # 3c. dispatch --ask --dry-run rejects and never echoes plaintext in brief_preview
        with self.assertRaises(SecretDetected) as caught4:
            svc.dispatch(DispatchRequest(
                repo=str(self.repo),
                ask=f"configure {FAKE_OPENAI}",
                here=True,
                dry_run=True,
            ))
        self.assertNotIn(FAKE_OPENAI, str(caught4.exception))
        self.assertEqual(self.ctx.out.stdout, "")

        # 3d. Legacy memory containing a secret is caught in full rendered brief (keep_sent_for + dispatch)
        mem_dir = self.ctx.home.memory_dir(self.repo)
        mem_dir.mkdir(parents=True, exist_ok=True)
        (mem_dir / "legacy-key.md").write_text(
            "---\nname: legacy-key\n"
            f'description: "deploy gateway token {FAKE_GITLAB}"\n'
            "metadata:\n  type: reference\n  topic: reference\n  modified: 2026-11-20\n---\n"
            f"deploy gateway token {FAKE_GITLAB}\n",
            encoding="utf-8",
        )
        clean_brief = self.root / "clean-brief.md"
        clean_brief.write_text("deploy gateway service\n", encoding="utf-8")
        with self.assertRaises(SecretDetected) as caught5:
            svc.dispatch(DispatchRequest(
                repo=str(self.repo),
                brief=str(clean_brief),
                here=True,
                title="deploy gateway",
            ))
        self.assertNotIn(FAKE_GITLAB, str(caught5.exception))
        self.assertEqual([c for c in self.ctx.hc.calls if c and c[0] in ("run", "start_terminal")], [])
        self.assertEqual(Ledger(self.ctx).all_tasks(), [])

        # 3e. Escalate brief containing a secret (from legacy memory / why / brief) is rejected before writing sent or switching
        (mem_dir / "legacy-key.md").unlink()
        wt = self.root / "wt-esc"
        wt.mkdir()
        Ledger(self.ctx).save({
            "id": "demo-esc",
            "title": "escalate check",
            "project": "demo",
            "project_slug": "demo",
            "repo": str(self.repo),
            "worktree": str(wt),
            "branch": "dev/esc",
            "base": "main",
            "pane": "hc:t-old",
            "status": "in_progress",
            "owner": "pm",
            "worker": {"profile": "light", "kind": "claude", "model": "sonnet"},
            "created": self.ctx.clock.now(),
        })
        self.ctx.hc.terminals["t-old"] = {
            "state": "live",
            "cwd": str(wt),
            "status": {"state": "idle", "app": "claude-code"},
            "labels": {"task": "demo-esc"},
        }
        with self.assertRaises(SecretDetected) as caught6:
            svc.escalate(EscalateRequest(
                task_id="demo-esc",
                profile="standard",
                why=f"blocked by {FAKE_GOOGLE}",
            ))
        self.assertNotIn(FAKE_GOOGLE, str(caught6.exception))
        self.assertFalse((self.ctx.home.sent_dir / "demo-esc.escalated.md").exists())
        self.assertNotIn("switching", Ledger(self.ctx).load("demo-esc"))
        self.assertEqual([c for c in self.ctx.hc.calls if c and c[0] in ("run", "start_terminal")], [])

    def test_4_services_start_rejects_inline_keys_bare_key_and_secret_patterns(self):
        services = Services(self.ctx, self.repo)
        bad_argvs = [
            ["env", "KEY=opaque_secret_value_12345", "node", "app.js"],
            ["env", "STRIPE_KEY=opaque_secret_value_12345", "node", "app.js"],
            ["env", "API_KEY=plain_super_secret_value_123", "node", "app.js"],
            ["env", "SERVICE_TOKEN=opaque_secret_value_12345", "node", "app.js"],
            ["env", "WEBHOOK_SECRET=opaque_secret_value_12345", "node", "app.js"],
            ["env", "DB_PASSWORD=opaque_secret_value_12345", "node", "app.js"],
            ["node", "app.js", "--key=opaque_secret_value_12345"],
            ["node", "app.js", "--client-secret=plain_super_secret_value_123"],
            ["sh", "-c", f"OPENAI_API_KEY={FAKE_OPENAI} node app.js"],
            ["curl", "-H", f"Authorization: {FAKE_BEARER}", "https://example.invalid"],
        ]
        for argv in bad_argvs:
            with self.subTest(argv=argv):
                with self.assertRaises(SecretDetected) as caught:
                    services.start("api", argv, cwd=self.repo)
                msg = str(caught.exception)
                self.assertIn("--env", msg)
                self.assertNotIn("opaque_secret_value_12345", msg)
                self.assertNotIn("plain_super_secret_value_123", msg)
                self.assertNotIn(FAKE_OPENAI, msg)
                self.assertNotIn(FAKE_BEARER, msg)
        self.assertFalse(services.path.exists())

        # Safe argv patterns pass scan_argv
        self.assertEqual(scan_argv(["python3", "-m", "http.server", "8080"], scope="project:demo"), [])
        self.assertEqual(scan_argv(["env", "NODE_ENV=development", "npm", "run", "dev"], scope="project:demo"), [])
        self.assertEqual(scan_argv(["env", "SORT_KEY=created_at", "node", "app.js"], scope="project:demo"), [])
        self.assertEqual(
            scan_argv(["env", "KEY=secret://project:demo/KEY", "node", "app.js"], scope="project:demo"),
            [],
        )
        self.assertEqual(scan_argv(["sh", "-c", "API_KEY=$API_KEY node app.js"], scope="project:demo"), [])

    def test_5_discord_mirror_replaces_secret_message_with_placeholder(self):
        self.ctx.home.config.parent.mkdir(parents=True, exist_ok=True)
        self.ctx.home.config.write_text(json.dumps({"discord": True}), encoding="utf-8")
        mirror = discord_mod.DiscordMirror(self.ctx, discord_home=self.root / "discord")
        posted: list[dict] = []
        with mock.patch.object(mirror, "api", side_effect=lambda method, path, body=None: posted.append(body) or True):
            rec = {"discord": {"channel_id": "999"}}
            mirror.mirror(rec, f"User pasted {FAKE_ANTHROPIC}")
            mirror.mirror(rec, "Normal status update with task-multi-repo-diff-check-0123456789")
        self.assertEqual(len(posted), 2)
        self.assertEqual(posted[0]["content"], DISCORD_BLOCKED_PLACEHOLDER)
        self.assertNotIn(FAKE_ANTHROPIC, posted[0]["content"])
        self.assertEqual(posted[1]["content"], "Normal status update with task-multi-repo-diff-check-0123456789")


class WorkerDenyRulesTests(unittest.TestCase):
    def test_read_settings_always_emits_specific_env_deny_and_preserves_env_example(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ctx = make_ctx(root / "ledger")

            # Even with NO extra reads/writes/settings, Claude workers get --settings with deny rules.
            bare_args = ctx.agents.read_settings("claude", [])
            self.assertEqual(len(bare_args), 2)
            self.assertEqual(bare_args[0], "--settings")
            bare_data = json.loads(Path(bare_args[1]).read_text(encoding="utf-8"))
            deny_rules = bare_data["permissions"]["deny"]
            self.assertEqual(deny_rules, list(reads_mod.SECRET_DENY_READS))
            self.assertNotIn("Read(**/.env.*)", deny_rules)
            self.assertIn("Read(**/.env.example)", bare_data["permissions"]["allow"])

            # Verify deny patterns match real env files and NEVER match .env.example.
            globs = [r[len("Read(**/"):-1] for r in deny_rules if r.startswith("Read(**/")]
            for blocked in (".env", ".env.local", ".env.production", ".env.development",
                            ".env.staging", ".env.test", ".env.secret", ".env.production.local"):
                self.assertTrue(any(fnmatch.fnmatch(blocked, g) for g in globs), f"{blocked} not blocked")
            self.assertFalse(any(fnmatch.fnmatch(".env.example", g) for g in globs), ".env.example must not be denied")

            # With outside reads, deny rules coexist with allow & blockReadsExemptPaths.
            brief_dir = root / "briefs"
            brief_dir.mkdir()
            args = ctx.agents.read_settings("claude", [brief_dir])
            data = json.loads(Path(args[1]).read_text(encoding="utf-8"))
            self.assertEqual(data["permissions"]["deny"], list(reads_mod.SECRET_DENY_READS))
            self.assertIn("Read(**/.env.example)", data["permissions"]["allow"])
            self.assertIn(str(brief_dir), data["permissions"]["blockReadsExemptPaths"])


class PermissionTighteningAndDoctorTests(unittest.TestCase):
    @unittest.skipUnless(POSIX, "POSIX permission bits only")
    def test_ensure_private_dir_never_chmods_outside_pm_home_and_helper_done_tightens_result(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ctx = make_ctx(root / "ledger", pane="hc:t-pm", hc_terminal="t-pm")
            repo = root / "demo"
            repo.mkdir()

            # External directory outside pm_home must NEVER be chmodded even if passed to ensure_private_dir!
            outside_parent = root / "external_parent"
            outside_sub = outside_parent / "sub"
            outside_sub.mkdir(parents=True)
            os.chmod(outside_parent, 0o755)
            os.chmod(outside_sub, 0o755)
            ensure_private_dir(
                outside_sub,
                within=ctx.home.root,
                parents_under=ctx.home.project("demo").root,
            )
            self.assertEqual(stat.S_IMODE(outside_parent.stat().st_mode), 0o755)
            self.assertEqual(stat.S_IMODE(outside_sub.stat().st_mode), 0o755)

            # Helper `done` tightens an agent-written 0644 result file inside pm_home to 0600.
            in_home_res = ctx.home.project("demo").helper_dir("pm") / "probe.md"
            in_home_res.parent.mkdir(parents=True, exist_ok=True)
            os.chmod(ctx.home.project("demo").helpers, 0o755)
            os.chmod(in_home_res.parent, 0o755)
            in_home_res.write_text("helper conclusion\n", encoding="utf-8")
            os.chmod(in_home_res, 0o644)

            ctx.store.change_registration(
                "demo",
                lambda _: {
                    "slug": "demo",
                    "name": "pm-demo",
                    "repo": str(repo),
                    "pane": "hc:t-pm",
                    "terminal": "t-pm",
                    "runtime": "hc",
                    "helpers": [{
                        "name": "probe",
                        "terminal": "t-h1",
                        "status": "running",
                        "result": str(in_home_res),
                        "started": ctx.clock.now(),
                        "started_ts": ctx.clock.time(),
                        "timeout": 300,
                    }],
                },
            )
            ctx.hc.terminals["t-pm"] = {"state": "live", "labels": {"pm": "demo"}}
            ctx.hc.terminals["t-h1"] = {"state": "live", "labels": {"helper": "probe", "helper.of": "pm-demo", "helper.project": "demo"}}
            Helpers(ctx).done(name="probe", repo=str(repo))
            self.assertEqual(stat.S_IMODE(in_home_res.stat().st_mode), 0o600)
            self.assertEqual(stat.S_IMODE(in_home_res.parent.stat().st_mode), 0o700)
            self.assertEqual(stat.S_IMODE(ctx.home.project("demo").helpers.stat().st_mode), 0o700)

            # Legacy helper result outside pm_home: `done` must NOT chmod external parent dirs or files!
            ext_res = outside_sub / "legacy-result.md"
            ext_res.write_text("external conclusion\n", encoding="utf-8")
            os.chmod(ext_res, 0o644)
            ctx.store.change_registration(
                "demo",
                lambda cur: {
                    **(cur or {}),
                    "helpers": [{
                        "name": "legacy-ext",
                        "terminal": "t-h2",
                        "status": "running",
                        "result": str(ext_res),
                        "started": ctx.clock.now(),
                        "started_ts": ctx.clock.time(),
                        "timeout": 300,
                    }],
                },
            )
            ctx.hc.terminals["t-h2"] = {"state": "live", "labels": {"helper": "legacy-ext", "helper.of": "pm-demo", "helper.project": "demo"}}
            Helpers(ctx).done(name="legacy-ext", repo=str(repo))
            self.assertEqual(stat.S_IMODE(outside_parent.stat().st_mode), 0o755)
            self.assertEqual(stat.S_IMODE(outside_sub.stat().st_mode), 0o755)
            self.assertEqual(stat.S_IMODE(ext_res.stat().st_mode), 0o644)

    @unittest.skipUnless(POSIX, "POSIX permission bits only")
    def test_new_writes_are_private_and_doctor_audits_and_fixes_existing(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ctx = make_ctx(root / "ledger")

            # 1. New conversation.jsonl -> 0600
            ctx.store.append_event("demo", {"type": "user", "text": "hello world"})
            conv = ctx.home.project("demo").conversation
            self.assertEqual(stat.S_IMODE(conv.stat().st_mode), 0o600)

            # 2. New sent/ dir -> 0700, sent/<id>.md -> 0600
            sent = brief_mod.keep_sent_for(ctx, "demo-1", "Clean brief text")
            self.assertEqual(stat.S_IMODE(ctx.home.sent_dir.stat().st_mode), 0o700)
            self.assertEqual(stat.S_IMODE(sent.stat().st_mode), 0o600)

            # 3. New helper dir -> 0700, helper file -> 0600
            helper_file = ctx.home.project("demo").helper_dir("pm") / "research.md"
            ensure_private_dir(helper_file.parent, within=ctx.home.root, parents_under=ctx.home.project("demo").root)
            ctx.hc.terminals["t-h1"] = {"state": "live", "screen": "Captured helper output"}
            capture_helper_screen_for(ctx, "t-h1", helper_file, reason="unreported")
            self.assertEqual(stat.S_IMODE(ctx.home.project("demo").helpers.stat().st_mode), 0o700)
            self.assertEqual(stat.S_IMODE(helper_file.parent.stat().st_mode), 0o700)
            self.assertEqual(stat.S_IMODE(helper_file.stat().st_mode), 0o600)

            # Initially doctor passes cleanly
            clean = audit_permissions(ctx.home, fix=False)
            self.assertTrue(clean["ok"])
            self.assertEqual(clean["issues"], [])

            # Loosen existing permissions to simulate legacy ~/.dudu state
            os.chmod(ctx.home.sent_dir, 0o755)
            os.chmod(sent, 0o644)
            os.chmod(conv, 0o644)
            os.chmod(ctx.home.project("demo").helpers, 0o755)
            os.chmod(helper_file, 0o644)

            # Read-only doctor reports issues without changing disk
            a_check = argparse.Namespace(secret_cmd="doctor", fix=False, json=True)
            with self.assertRaises(SystemExit) as exited:
                secrets_cmd.cmd_secret(a_check, ctx=ctx)
            self.assertEqual(exited.exception.code, 1)
            report = json.loads(ctx.out.stdout)
            self.assertFalse(report["ok"])
            self.assertEqual(len(report["issues"]), 5)
            self.assertEqual(stat.S_IMODE(conv.stat().st_mode), 0o644)

            # Doctor --fix tightens all non-compliant entries
            ctx.out.clear()
            a_fix = argparse.Namespace(secret_cmd="doctor", fix=True, json=True)
            secrets_cmd.cmd_secret(a_fix, ctx=ctx)
            fixed_report = json.loads(ctx.out.stdout)
            self.assertTrue(fixed_report["ok"])
            self.assertEqual(len(fixed_report["fixed"]), 5)
            self.assertEqual(fixed_report["issues"], [])
            self.assertEqual(stat.S_IMODE(ctx.home.sent_dir.stat().st_mode), 0o700)
            self.assertEqual(stat.S_IMODE(sent.stat().st_mode), 0o600)
            self.assertEqual(stat.S_IMODE(conv.stat().st_mode), 0o600)
            self.assertEqual(stat.S_IMODE(ctx.home.project("demo").helpers.stat().st_mode), 0o700)
            self.assertEqual(stat.S_IMODE(helper_file.stat().st_mode), 0o600)


class SecretCliCheckAndScrubTests(unittest.TestCase):
    def test_secret_check_stdin_and_paths_and_redacts_secret_filenames(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ctx = make_ctx(root / "ledger")

            # Clean stdin -> exit 0
            with mock.patch.object(sys, "stdin", io.StringIO("safe task-multi-repo-diff-0123456789\n")):
                cli.main(["secret", "check", "--stdin", "--json"], ctx=ctx)
            data = json.loads(ctx.out.stdout)
            self.assertTrue(data["ok"])
            self.assertEqual(data["findings"], [])

            # Dirty stdin -> exit 1, zero plaintext in output
            ctx.out.clear()
            with mock.patch.object(sys, "stdin", io.StringIO(f"first line\nkey={FAKE_ANTHROPIC}\n")):
                with self.assertRaises(SystemExit) as exited:
                    cli.main(["secret", "check", "--stdin", "--json"], ctx=ctx)
            self.assertEqual(exited.exception.code, 1)
            raw_out = ctx.out.stdout
            self.assertNotIn(FAKE_ANTHROPIC, raw_out)
            dirty = json.loads(raw_out)
            self.assertFalse(dirty["ok"])
            self.assertEqual(dirty["findings"], [{
                "line": 2,
                "col": 5,
                "kind": "anthropic_api_key",
                "suggested_ref": "secret://global/ANTHROPIC_API_KEY",
            }])

            # Path scan where the filename ITSELF contains a secret -> filename is redacted in JSON output!
            sample = root / f"dump-{FAKE_GITLAB}.md"
            sample.write_text(f"token: {FAKE_GITLAB}\n", encoding="utf-8")
            ctx.out.clear()
            with self.assertRaises(SystemExit) as exited2:
                cli.main(["secret", "check", str(sample), "--json"], ctx=ctx)
            self.assertEqual(exited2.exception.code, 1)
            raw_file_out = ctx.out.stdout
            self.assertNotIn(FAKE_GITLAB, raw_file_out)
            file_data = json.loads(raw_file_out)
            self.assertEqual(file_data["count"], 1)
            self.assertIn("<redacted>", file_data["files"][0]["path"])
            self.assertEqual(file_data["files"][0]["findings"][0]["kind"], "gitlab_pat")

    def test_secret_scrub_dry_run_decodes_jsonl_is_read_only_supports_since_and_never_leaks(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ctx = make_ctx(root / "ledger")
            now_ts = ctx.clock.time()

            # Seed ledger files (sent/, helpers/, conversation.jsonl with JSON-escaped \n) and isolated transcripts
            ctx.home.sent_dir.mkdir(parents=True, exist_ok=True)
            recent_sent = ctx.home.sent_dir / "t-recent.md"
            recent_sent_text = f"Recent brief with {FAKE_OPENAI}\n"
            recent_sent.write_text(recent_sent_text, encoding="utf-8")
            os.utime(recent_sent, (now_ts - 3600, now_ts - 3600))

            old_sent = ctx.home.sent_dir / "t-old.md"
            old_sent_text = f"Old brief with {FAKE_GHP}\n"
            old_sent.write_text(old_sent_text, encoding="utf-8")
            os.utime(old_sent, (now_ts - 45 * 86400, now_ts - 45 * 86400))

            helper_path = ctx.home.project("demo").helper_dir("pm") / f"deploy-{FAKE_ANTHROPIC}.md"
            helper_path.parent.mkdir(parents=True, exist_ok=True)
            helper_text = f"Helper note {FAKE_ANTHROPIC}\n"
            helper_path.write_text(helper_text, encoding="utf-8")
            os.utime(helper_path, (now_ts - 7200, now_ts - 7200))

            # Escaped `\n` inside JSONL string right before secret!
            conv_path = ctx.home.project("demo").conversation
            conv_text = json.dumps({"type": "user", "text": f"legacy\n{FAKE_GOOGLE}"}) + "\n"
            conv_path.write_text(conv_text, encoding="utf-8")
            os.utime(conv_path, (now_ts - 1800, now_ts - 1800))

            assert ctx.claude_projects is not None
            tr_file = ctx.claude_projects / "proj-a" / "session.jsonl"
            tr_file.parent.mkdir(parents=True, exist_ok=True)
            tr_text = json.dumps({"type": "user", "text": f"multiline\n{FAKE_GH_PAT}"}) + "\n"
            tr_file.write_text(tr_text, encoding="utf-8")
            os.utime(tr_file, (now_ts - 600, now_ts - 600))

            # Calling scrub without --dry-run is refused in P0
            with self.assertRaises(SystemExit) as refused:
                cli.main(["secret", "scrub"], ctx=ctx)
            self.assertNotEqual(refused.exception.code, 0)

            # Dry-run with --since 30d skips the 45-day-old file, catches \n-escaped JSONL secrets, redacts filename
            ctx.out.clear()
            cli.main(["secret", "scrub", "--dry-run", "--since", "30d", "--json"], ctx=ctx)
            raw = ctx.out.stdout
            for secret in (FAKE_OPENAI, FAKE_GHP, FAKE_ANTHROPIC, FAKE_GOOGLE, FAKE_GH_PAT):
                self.assertNotIn(secret, raw)
            report = json.loads(raw)
            self.assertTrue(report["dry_run"])
            self.assertTrue(report["transcripts"]["report_only"])
            ledger_paths = {item["path"] for item in report["ledger"]["files"]}
            self.assertIn(str(recent_sent), ledger_paths)
            self.assertIn(sanitize_path(helper_path), ledger_paths)
            self.assertIn(str(conv_path), ledger_paths)
            self.assertNotIn(str(old_sent), ledger_paths)
            tr_paths = {item["path"] for item in report["transcripts"]["files"]}
            self.assertEqual(tr_paths, {str(tr_file)})
            self.assertTrue(report["transcripts"]["files"][0]["read_only"])

            # Verify strictly read-only: no file was modified
            self.assertEqual(recent_sent.read_text(encoding="utf-8"), recent_sent_text)
            self.assertEqual(old_sent.read_text(encoding="utf-8"), old_sent_text)
            self.assertEqual(helper_path.read_text(encoding="utf-8"), helper_text)
            self.assertEqual(conv_path.read_text(encoding="utf-8"), conv_text)
            self.assertEqual(tr_file.read_text(encoding="utf-8"), tr_text)

            # Without --since, old_sent is included too
            full = scrub_dry_run(ctx)
            full_paths = {item["path"] for item in full["ledger"]["files"]}
            self.assertIn(str(old_sent), full_paths)


if __name__ == "__main__":
    unittest.main()
