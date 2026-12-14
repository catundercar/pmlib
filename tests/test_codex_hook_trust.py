"""Compare worker approvals with the installer's actual files in a private home."""
from pathlib import Path
import json
import os
import re
import runpy
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fakes import make_ctx
from pmlib.agents.codex_hooks import inject_codex_hook_args, worker_hook_args
from pmlib.agents.profiles import WorkerSpec
from pmlib.helpers.advisor import Advisor
from pmlib.helpers.service import HelperStartRequest, Helpers
from pmlib.manager.launch import pm_argv
from pmlib.quick.service import QuickSessions
from pmlib.workers.dispatch import worker_argv_for
from pmlib.installer import stage_skill
from pmlib.workers.remote import MachineProfile, RemotePrep, RemoteWorkspace


class CodexHookTrust(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.home = self.root / ".codex"
        self.repo = self.root / "main"
        self.work = self.root / "work"
        self.repo.mkdir()
        self.work.mkdir()
        self.ctx = make_ctx(self.root / "ledger", env={"CODEX_HOME": str(self.home)})
        env = dict(os.environ, PYTHONPATH=str(SRC), HOME=str(self.root), USERPROFILE=str(self.root),
                   PM_HOME=str(self.ctx.home.root), CODEX_HOME=str(self.home))
        subprocess.run([sys.executable, "-m", "pmlib", "setup", "--agents", "codex"],
                       cwd=self.root, env=env, check=True, capture_output=True)
        self.receipt = self.ctx.home.root / "install/skill-codex.json"
        self.env = env
        patch = mock.patch.object(Path, "home", return_value=self.root)
        patch.start()
        self.addCleanup(patch.stop)
        self.source = self.home / "hooks.json"
        self.hooks = json.loads(self.source.read_text(encoding="utf-8"))["hooks"]

    def approvals(self):
        args = worker_hook_args(self.ctx, "codex", self.work, self.repo)
        if not args:
            return {}
        self.assertEqual(args[0], "-c")
        return {json.loads(key): digest for key, digest in re.findall(
            r'("(?:[^"\\]|\\.)*")=\{trusted_hash="([^"]+)"\}', args[1])}

    def test_installed_hooks_are_authorized_for_their_exact_source_and_hash(self):
        grants = self.approvals()
        self.assertEqual(len(grants), 5)
        self.assertTrue(all(k.startswith(str(self.source) + ":") for k in grants))
        # The installer and the independent trust policy must keep the wildcard for
        # both canonical Bash events and flattened namespaced events such as clocksleep.
        self.assertEqual(self.hooks["PreToolUse"][0]["matcher"], "*")
        if os.name != "nt":
            self.assertEqual(grants[f"{self.source}:pre_tool_use:0:0"],
                             "sha256:a692a42d72ec677b1ceb95aca017477804128535f18938b3f89471d517646096")
            # Cross-checked with native Codex 0.171 hooks/list, for the default installer's command.
            self.assertEqual(grants[f"{self.source}:stop:0:0"],
                             "sha256:8898eac42b9c44851e02a77663669c6f46398b5f8744f99c69fdfd7ee262e5df")
        spec = WorkerSpec(kind="codex", model="", effort="")
        argv = worker_argv_for(self.ctx, spec, repo=self.repo, local_cwd=self.work)
        self.assertIn(worker_hook_args(self.ctx, "codex", self.work, self.repo)[1], argv)
        self.assertFalse(any(a.startswith("hooks.state=") for a in worker_argv_for(self.ctx, spec, repo=self.repo)))

    def test_remote_verification_uses_the_target_installation(self):
        ws = RemoteWorkspace(self.ctx, MachineProfile(name="test", repo=str(self.repo)))
        prep = RemotePrep(worktree=str(self.work), state_dir="", base_sha="", repo=str(self.repo))
        env = {**os.environ, **self.ctx.env, "HOME": str(self.root), "USERPROFILE": str(self.root)}
        def target_exec(argv, *, stdin, **kwargs):
            result = subprocess.run([sys.executable, *argv[1:]], input=stdin, env=env,
                                    cwd=self.work, text=True, capture_output=True, check=True)
            return {"code": result.returncode, "stdout": result.stdout}
        self.receipt.unlink()
        self.add_user_hook()
        with mock.patch.object(ws, "exec", side_effect=target_exec):
            flags = ws.codex_hook_args(prep)
            self.assertEqual(flags, worker_hook_args(self.ctx, "codex", self.work, self.repo))
            self.assertEqual(flags[1].count("sha256:"), 6)
            env["PM_HOME"] = str(self.root / "other-ledger")
            self.assertEqual(ws.codex_hook_args(prep)[1].count("sha256:"), 5)
            env["CODEX_HOME"] = str(self.root / "unverified-install")
            self.assertEqual(ws.codex_hook_args(prep), [])

    def test_installed_dispatcher_forwards_independent_receipt_to_remote(self):
        remote = self.root / "remote-a"
        remote_home = remote / ".codex"
        shutil.copytree(self.home, remote_home)
        env = dict(self.env, HOME=str(remote), USERPROFILE=str(remote), CODEX_HOME=str(remote_home),
                   PM_HOME=str(remote / "ledger"))
        module = self.home / "skills/pm/scripts/pmlib/agents/codex_hooks.py"
        changed = Path("skills/pm/scripts/pmlib/hooks.py")
        (self.home / changed).write_text("# fixture change", encoding="utf-8")
        reference = runpy.run_path(str(module))["dispatch_reference"](self.ctx.home.root, self.ctx.env)

        def from_target():
            result = subprocess.run([sys.executable, "-IB", "-", str(self.work), str(self.repo), json.dumps(reference)],
                                    input=module.read_text(encoding="utf-8"), cwd=self.work, env=env,
                                    text=True, capture_output=True, check=True)
            return json.loads(result.stdout)[1]

        self.assertEqual(from_target().count("sha256:"), 5)
        shutil.copyfile(self.home / changed, remote_home / changed)
        self.assertEqual(from_target().count("requires-manual-review"), 5)

    def test_unknown_and_tampered_declarations_are_left_to_codex(self):
        self.hooks["Stop"].insert(0, {"hooks": [{"type": "command", "command": "echo third-party"}]})
        self.hooks["PreCompact"][0]["hooks"][0]["command"] += " && echo changed"
        self.hooks["PreToolUse"][0]["matcher"] = ".*"
        self.source.write_text(json.dumps({"hooks": self.hooks}), encoding="utf-8")
        grants = self.approvals()
        self.assertEqual(len(grants), 3)
        self.assertIn(f"{self.source}:stop:1:0", grants)
        self.assertNotIn(f"{self.source}:stop:0:0", grants)

    def test_changed_installation_cannot_reuse_saved_trust(self):
        target = self.home / "skills/pm/scripts/pmlib/hooks.py"
        target.write_text("# locally replaced", encoding="utf-8")
        self.assertEqual(set(self.approvals().values()), {"requires-manual-review"})

    def add_user_hook(self, matcher="startup"):
        group = {"matcher": matcher, "hooks": [{"type": "command", "command": "echo hook-a"}]}
        self.hooks["SessionStart"].append(group)
        self.source.write_text(json.dumps({"hooks": self.hooks}), encoding="utf-8")
        self.ctx.home.config.write_text(json.dumps({"codex": {"trusted_user_hooks": {"SessionStart": [group]}}}),
                                        encoding="utf-8")
        return group

    def test_project_sources_cannot_grant_or_revoke_user_hooks(self):
        self.add_user_hook()
        expected = self.approvals()
        self.assertEqual(len(expected), 6)
        for root in (self.repo, self.work):
            folder = root / ".codex"
            folder.mkdir()
            for project_hooks in ({}, self.hooks):
                (folder / "hooks.json").write_text(json.dumps({"hooks": project_hooks}))
                self.assertEqual(self.approvals(), expected)

    def test_dispatch_from_the_installed_copy_requires_an_independent_baseline(self):
        scripts = self.home / "skills/pm/scripts"
        verifier = scripts / "pmlib/agents/codex_hooks.py"

        def from_install():
            result = subprocess.run([sys.executable, "-IB", str(verifier), str(self.work), str(self.repo)],
                                    env=self.env, cwd=self.work, text=True, capture_output=True, check=True)
            return json.loads(result.stdout)[1]

        self.assertEqual(from_install().count("sha256:"), 5)
        original_receipt = self.receipt.read_bytes()
        target = scripts / "pmlib/hooks.py"
        original = target.read_bytes()
        target.write_bytes(original + b"\n# fixture change\n")
        self.assertEqual(from_install().count("requires-manual-review"), 5)
        self.receipt.unlink()
        self.assertEqual(from_install().count("requires-manual-review"), 5)

        # Pin the source distribution independently before replacing the installed copy.
        from pmlib.agents.codex_hooks import runtime_scripts_hash
        self.ctx.home.config.write_text(json.dumps({"codex": {"trusted_scripts_sha256": runtime_scripts_hash()}}))
        self.assertEqual(from_install().count("requires-manual-review"), 5)
        target.write_bytes(original)
        self.receipt.write_text('{"path":"previous-install","fingerprint":{}}')
        self.assertEqual(from_install().count("sha256:"), 5)
        target.write_bytes(original + b"\n# different release\n")
        self.assertEqual(from_install().count("requires-manual-review"), 5)
        self.receipt.write_bytes(original_receipt)
        self.assertEqual(from_install().count("requires-manual-review"), 5)

    def test_missing_and_stale_receipts_use_running_scripts(self):
        expected = self.approvals()
        self.receipt.unlink()
        self.assertEqual(self.approvals(), expected)
        self.receipt.write_text('{"fingerprint": {}, "path": "previous-install"}', encoding="utf-8")
        self.assertEqual(self.approvals(), expected)

    @unittest.skipIf(os.name == "nt", "POSIX installer command spellings")
    def test_equivalent_home_paths_use_the_native_source_key(self):
        alias = self.root / "alias"
        alias.symlink_to(self.root, target_is_directory=True)
        self.ctx.env["CODEX_HOME"] = str(alias / ".codex")
        self.receipt.unlink()
        stop = self.hooks["Stop"][0]["hooks"][0]
        script = self.home / "skills/pm/scripts/pm.py"
        stop["command"] = f"python3 {shlex.quote(str(script))} hook-turn"
        self.source.write_text(json.dumps({"hooks": self.hooks}), encoding="utf-8")
        grants = self.approvals()
        self.assertEqual(len(grants), 5)
        self.assertTrue(all(k.startswith(str(self.source) + ":") for k in grants))
        stop["command"] = f"python3 {shlex.quote(str(self.work / 'pm.py'))} hook-turn"
        self.source.write_text(json.dumps({"hooks": self.hooks}), encoding="utf-8")
        self.assertNotIn(f"{self.source}:stop:0:0", self.approvals())

    def test_synced_skill_uses_current_runtime_without_refreshing_receipt(self):
        skill = self.home / "skills/pm"
        target = skill / "scripts/pm.py"
        target.write_text("# previous release", encoding="utf-8")
        from pmlib.agents.codex_hooks import _files, _fingerprint
        self.receipt.write_text(json.dumps({"path": str(skill), "fingerprint": _fingerprint(_files(skill))}))
        receipt = self.receipt.read_bytes()
        skill.rename(self.root / "previous-skill")
        stage_skill(skill)
        self.assertEqual(sum(v.startswith("sha256:") for v in self.approvals().values()), 5)
        self.assertEqual(self.receipt.read_bytes(), receipt)

    def test_allowlist_matches_each_handler_with_its_event_and_options(self):
        group = self.add_user_hook()
        key = f"{self.source}:session_start:1"
        group["hooks"].insert(0, {"type": "command", "command": "echo unknown"})
        self.hooks["Stop"].append(group)
        self.source.write_text(json.dumps({"hooks": self.hooks}), encoding="utf-8")
        grants = self.approvals()
        self.assertEqual(len(grants), 6)
        self.assertIn(key + ":1", grants)
        self.assertNotIn(key + ":0", grants)
        group["matcher"] = "resume"
        self.source.write_text(json.dumps({"hooks": self.hooks}), encoding="utf-8")
        self.assertEqual(len(self.approvals()), 5)

    def test_policy_and_source_links_do_not_grant_trust(self):
        self.add_user_hook()
        config = self.ctx.home.config
        moved = self.work / "config.json"
        config.rename(moved)
        config.symlink_to(moved)
        self.assertEqual(len(self.approvals()), 5)
        moved = self.work / "hooks.json"
        self.source.rename(moved)
        self.source.symlink_to(moved)
        self.assertEqual(self.approvals(), {})

    def test_redirected_launcher_cannot_reuse_saved_trust(self):
        self.receipt.unlink()
        script = self.home / "skills/pm/scripts/pm.py"
        moved = self.work / "other.py"
        script.rename(moved)
        script.symlink_to(moved)
        self.assertEqual(set(self.approvals().values()), {"requires-manual-review"})

    def test_native_codex_checks_session_hashes_and_rechecks_changed_content(self):
        cli = shutil.which("codex")
        env = {k: self.env[k] for k in ("PATH", "HOME", "USERPROFILE", "PM_HOME", "CODEX_HOME")}
        if not cli or subprocess.check_output([cli, "--version"], env=env, text=True).strip() != "codex-cli 0.171.0":
            self.skipTest("requires Codex CLI 0.171.0")
        self.receipt.unlink()
        group = self.add_user_hook(matcher=None)
        project_source = self.work / ".codex/hooks.json"
        project_source.parent.mkdir()
        project_source.write_text('{"hooks":{}}', encoding="utf-8")
        subprocess.run(["git", "init", "-q"], env=env, cwd=self.work, check=True)
        (self.home / "config.toml").write_text(f'[projects.{json.dumps(str(self.work))}]\ntrust_level = "trusted"\n')
        flags = worker_hook_args(self.ctx, "codex", self.work, self.repo)

        def statuses():
            with subprocess.Popen([cli, *flags, "app-server"], env=env, cwd=self.work, stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True) as proc:
                timer = threading.Timer(15, proc.kill)
                timer.start()
                try:
                    def request(number, method, params):
                        print(json.dumps({"id": number, "method": method, "params": params}), file=proc.stdin, flush=True)
                        for line in proc.stdout:
                            msg = json.loads(line)
                            if msg.get("id") == number:
                                return msg["result"]
                        self.fail("app-server closed before replying to " + method)
                    request(1, "initialize", {"clientInfo": {"name": "test", "version": "1"},
                                              "capabilities": {"experimentalApi": True}})
                    data, = request(2, "hooks/list", {"cwds": [str(self.work)]})["data"]
                    self.assertEqual(data["errors"], [])
                    return {row["key"]: row["trustStatus"] for row in data["hooks"]}
                finally:
                    proc.kill()
                    proc.wait()
                    timer.cancel()

        initial = statuses()
        self.assertEqual(initial, {key: "trusted" for key in self.approvals()})
        self.assertEqual(len(initial), 6)
        policy_group = {"hooks": group["hooks"]}
        self.ctx.home.config.write_text(json.dumps({"codex": {"trusted_user_hooks": {"SessionStart": [policy_group]}}}))
        project_source.write_text(json.dumps({"hooks": {"SessionStart": [group]}}))
        flags = worker_hook_args(self.ctx, "codex", self.work, self.repo)
        mixed = {**initial, f"{project_source}:session_start:0:0": "untrusted"}
        self.assertEqual(statuses(), mixed)
        del group["matcher"]
        self.source.write_text(json.dumps({"hooks": self.hooks}), encoding="utf-8")
        policy_group["matcher"] = None
        self.ctx.home.config.write_text(json.dumps({"codex": {"trusted_user_hooks": {"SessionStart": [policy_group]}}}))
        flags = worker_hook_args(self.ctx, "codex", self.work, self.repo)
        self.assertEqual(statuses(), mixed)
        group["hooks"][0]["command"] += " changed"
        group["hooks"].append({"type": "command", "command": "echo unknown"})
        self.source.write_text(json.dumps({"hooks": self.hooks}), encoding="utf-8")
        changed = statuses()
        self.assertEqual(changed[f"{self.source}:session_start:1:0"], "modified")
        self.assertEqual(changed[f"{self.source}:session_start:1:1"], "untrusted")

    def test_helper_advisor_quick_and_pm_launch_paths_inject_codex_hook_args(self):
        expected_flag = worker_hook_args(self.ctx, "codex", self.work, self.repo)[1]
        self.assertIn(":pre_tool_use:0:0", expected_flag)

        # Register a local project and live PM terminal so helper/advisor paths can build real launch argv.
        self.ctx.home.registrations.mkdir(parents=True, exist_ok=True)
        pm_term = self.ctx.hc.start_terminal("pm-demo", self.repo, ["claude"], (), labels=("pm=demo",))
        self.ctx.pane = f"hc:{pm_term}"
        self.ctx.hc_terminal = pm_term
        self.ctx.store.change_registration("demo", lambda _cur: {
            "repo": str(self.repo),
            "project": "demo",
            "slug": "demo",
            "runtime": "hc",
            "terminal": pm_term,
            "pane": f"hc:{pm_term}",
            "pane_id": f"hc:{pm_term}",
        })
        self.ctx.git.roots[str(self.repo)] = str(self.repo)
        self.ctx.git.roots[str(self.work)] = str(self.repo)

        # 1. Helper dry-run and real start both pass local_cwd and receive -c hooks.state={...}.
        helpers = Helpers(self.ctx)
        dry = helpers.start(HelperStartRequest(
            prompt="Inspect demo", name="dry-codex", kind="codex", cwd=str(self.work), repo=str(self.repo), pm=True, dry_run=True,
        ))
        self.assertIsNotNone(dry.dry_run_plan)
        self.assertIn(expected_flag, dry.dry_run_plan["argv"])

        started_argvs = []
        orig_start = self.ctx.hc.start_terminal

        def _spy_start(name, cwd, argv, placement=(), labels=(), env=None, **kw):
            started_argvs.append(list(argv))
            kw.pop("on", None)
            return orig_start(name, cwd, argv, placement=placement, labels=labels, env=env, **kw)

        with mock.patch.object(self.ctx.hc, "start_terminal", side_effect=_spy_start):
            helpers.start(HelperStartRequest(
                prompt="Inspect demo", name="live-codex", kind="codex", cwd=str(self.work), repo=str(self.repo), pm=True, async_=True,
            ))
            self.assertIn(expected_flag, started_argvs[-1])

            # 2. Advisor helper launch also passes local_cwd and receives -c hooks.state={...}.
            adv = Advisor(self.ctx)
            spec = WorkerSpec(kind="codex", model="gpt-5-codex", effort="high")
            result_path = self.root / "advisor.md"
            with mock.patch.object(adv._workers, "send_when_ready", return_value=True):
                adv._spawn_advisor_helper(
                    owner_kind="pm", owner_id="pm-demo", owner_dir="pm", repo=str(self.repo), slug="demo",
                    parent_term=pm_term, cwd=self.work, spec=spec, result_path=result_path,
                    round_num=1, ask_text="Check boundary", opening_prompt="Check boundary",
                )
            self.assertIn(expected_flag, started_argvs[-1])

            # 3. QuickSession injects hook trust for local codex, never for remote machine launches.
            qs = QuickSessions(self.ctx)
            qs._spawn_agent("q-local", str(self.work), ["codex", "-m", "gpt-5-codex"], kind="codex")
            self.assertIn(expected_flag, started_argvs[-1])
            qs._spawn_agent("q-remote", str(self.work), ["codex", "-m", "gpt-5-codex"], kind="codex", machine="box")
            self.assertFalse(any(str(a).startswith("hooks.state=") for a in started_argvs[-1]))

        # 4. Codex PM argv injects hook trust idempotently and replaces stale overrides.
        pm_once = pm_argv("codex", ["codex", "-m", "gpt-5-codex"], self.repo, slug="demo", ctx=self.ctx)
        self.assertIn(expected_flag, pm_once)
        pm_twice = pm_argv("codex", pm_once, self.repo, slug="demo", ctx=self.ctx)
        self.assertEqual(sum(1 for a in pm_twice if str(a).startswith("hooks.state=")), 1)
        replaced = inject_codex_hook_args(
            self.ctx, "codex", ["codex", "-c", "hooks.state={stale=1}", "-m", "gpt-5-codex"], self.work, self.repo,
        )
        self.assertNotIn("hooks.state={stale=1}", replaced)
        self.assertIn(expected_flag, replaced)

    def test_worker_hook_args_respects_isolated_codex_sessions_without_env(self):
        isolated = make_ctx(self.root / "isolated-ledger")
        # isolated.codex_sessions points to <tmp>/codex/sessions (no hooks.json there); must not read ~/.codex.
        self.assertEqual(worker_hook_args(isolated, "codex", self.work, self.repo), [])


if __name__ == "__main__":
    unittest.main()
