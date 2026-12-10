"""Compare worker approvals with the installer's actual files in a private home."""
from pathlib import Path
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fakes import make_ctx
from pmlib.agents.codex_hooks import worker_hook_args
from pmlib.agents.profiles import WorkerSpec
from pmlib.workers.dispatch import worker_argv_for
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
        if os.name != "nt":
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
        with mock.patch.object(ws, "exec", side_effect=target_exec):
            flags = ws.codex_hook_args(prep)
            self.assertEqual(flags, worker_hook_args(self.ctx, "codex", self.work, self.repo))
            env["CODEX_HOME"] = str(self.root / "unverified-install")
            self.assertEqual(ws.codex_hook_args(prep), [])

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

    def test_project_hooks_and_missing_receipt_preserve_native_review(self):
        for root in (self.repo, self.work):
            folder = root / ".codex"
            folder.mkdir()
            (folder / "hooks.json").write_text(json.dumps({"hooks": self.hooks}))
            self.assertEqual(self.approvals(), {})
            (folder / "hooks.json").unlink()
        (self.ctx.home.root / "install/skill-codex.json").unlink()
        self.assertEqual(self.approvals(), {})


if __name__ == "__main__":
    unittest.main()
