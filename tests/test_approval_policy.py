"""Tests for per-project approval policies, git push Hard Floor, git config & repo-boundary checks, CLI, and dash_state."""
from __future__ import annotations

import argparse
import contextlib
import datetime
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

SCRIPTS = Path(__file__).resolve().parent.parent / "src"
TESTS_DIR = Path(__file__).resolve().parent
for _p in (SCRIPTS, TESTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

if "pmlib.context" not in sys.modules:
    _saved_pm_home = os.environ.get("PM_HOME")
    os.environ["PM_HOME"] = str(Path(tempfile.gettempdir()) / "pm-home-for-test-approval-policy")
    try:
        import pmlib.context  # noqa: F401, E402
    finally:
        if _saved_pm_home is None:
            os.environ.pop("PM_HOME", None)
        else:
            os.environ["PM_HOME"] = _saved_pm_home

from fakes import FakeClock, make_ctx  # noqa: E402
from pmlib import cli, hooks  # noqa: E402
from pmlib.commands import approvals as approvals_cmd  # noqa: E402
from pmlib.context import StdOutput  # noqa: E402
from pmlib.contracts import validate_contract  # noqa: E402
from pmlib.errors import Refused  # noqa: E402
from pmlib.ledger.ledger import Ledger  # noqa: E402
from pmlib.project import approvals as approvals_mod  # noqa: E402
from pmlib.project.approval_policy import (  # noqa: E402
    ACTION_GIT_PUSH_FF,
    HARD_FLOOR_DESCRIPTORS,
    allow_project_rule,
    inspect_git_config_for_push,
    normalize_branch,
    normalize_rule,
    parse_git_push_segment,
    project_approval_policy,
)
from pmlib.project.approvals import Approvals  # noqa: E402
from pmlib.views.state import dash_state  # noqa: E402
from test_pm_approvals import FakeChannel, _GateCaller, _pm_mailbox  # noqa: E402
from test_pm_timers import _FakeCaller  # noqa: E402

PROJECT_A = "proj-trusted"
PROJECT_B = "proj-default"
PROJECT_C = "proj-scoped"


def _git(repo: Path, *args: str) -> None:
    env = {
        k: v for k, v in os.environ.items()
        if not k.startswith("GIT_")
    }
    subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
        env=env,
        timeout=15,
    )


def _init_git_repo(repo: Path, bare_remote: Path, *, extra_remotes: tuple[str, ...] = ()) -> None:
    repo.mkdir(parents=True, exist_ok=True)
    bare_remote.mkdir(parents=True, exist_ok=True)
    _git(bare_remote, "init", "--bare")
    _git(repo, "init", "-b", "master")
    _git(repo, "config", "user.name", "Test User")
    _git(repo, "config", "user.email", "test@example.invalid")
    (repo / "README.md").write_text("hello\n", encoding="utf-8")
    _git(repo, "add", "README.md")
    _git(repo, "commit", "-m", "init")
    _git(repo, "remote", "add", "origin", str(bare_remote))
    for rname in extra_remotes:
        _git(repo, "remote", "add", rname, str(bare_remote))


class PolicyBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="pm-approval-policy-")
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name).resolve()
        self.clock = FakeClock(datetime.datetime(2026, 12, 7, 10, 0, 0))
        self.ctx = make_ctx(self.base, clock=self.clock, out=StdOutput())
        self.ctx.home.registrations.mkdir(parents=True, exist_ok=True)
        self.ctx.home.tasks.mkdir(parents=True, exist_ok=True)
        self.worker_channel = FakeChannel()
        saved = list(approvals_mod._CHANNEL)
        approvals_mod.set_worker_channel(self.worker_channel)
        self.addCleanup(lambda: approvals_mod._CHANNEL.__setitem__(slice(None), saved))

        self.repos: dict[str, Path] = {}
        for slug in (PROJECT_A, PROJECT_B, PROJECT_C):
            repo_dir = self.base / "repos" / slug
            bare_dir = self.base / "remotes" / f"{slug}.git"
            extras = ("upstream",) if slug == PROJECT_C else ()
            _init_git_repo(repo_dir, bare_dir, extra_remotes=extras)
            self.repos[slug] = repo_dir
            self.ctx.home.project(slug).ensure()
            mb = _pm_mailbox(self.ctx, slug)
            mb.root.mkdir(parents=True, exist_ok=True)
            self.ctx.home.registration(slug).write_text(json.dumps({
                "name": f"pm-{slug}",
                "slug": slug,
                "project": slug,
                "display_name": slug,
                "repo": str(repo_dir),
                "folders": [{"path": str(repo_dir), "alias": slug, "git": True}],
                "pane": f"hc:t-{slug}",
                "runtime": "hc",
                "agent": "claude",
                "archived": None,
            }), encoding="utf-8")
            Ledger(self.ctx).save({
                "id": f"task-{slug}",
                "title": f"work in {slug}",
                "project": slug,
                "project_slug": slug,
                "status": "in_progress",
                "log": [],
                "repo": str(repo_dir),
            })

        # Create a real subdirectory and a real git worktree inside PROJECT_A, plus a worktree of PROJECT_B.
        self.proj_a_sub = self.repos[PROJECT_A] / "packages" / "core"
        self.proj_a_sub.mkdir(parents=True, exist_ok=True)
        self.proj_a_wt = self.base / "worktrees" / PROJECT_A / "feat-a"
        self.proj_a_wt.parent.mkdir(parents=True, exist_ok=True)
        _git(self.repos[PROJECT_A], "worktree", "add", "-b", "feat-a", str(self.proj_a_wt))

        self.proj_b_wt = self.base / "worktrees" / PROJECT_B / "feat-b"
        self.proj_b_wt.parent.mkdir(parents=True, exist_ok=True)
        _git(self.repos[PROJECT_B], "worktree", "add", "-b", "feat-b", str(self.proj_b_wt))

    def run_hook(
        self,
        command: str,
        *,
        slug: str = PROJECT_A,
        as_pm: bool = False,
        config: dict | None = None,
        cwd: str | Path | None = None,
        tool_input_extra: dict | None = None,
        env_extra: dict | None = None,
    ):
        env = {"HERDR_ENV": "1", **(env_extra or {})}
        ctx = make_ctx(self.base, clock=self.clock, out=StdOutput(), pane="hc:t9", env=env)
        caller = _FakeCaller(pm=slug) if as_pm else _FakeCaller(task={"id": f"task-{slug}", "project": slug})
        ctx.caller = _GateCaller(caller)
        if config is not None:
            ctx.config.get = lambda key, default=None: config.get(key, default)
        eff_cwd = str(self.repos[slug]) if cwd is None else str(cwd)
        tool_input = {"command": command, "description": "push changes", **(tool_input_extra or {})}
        data = {
            "tool_name": "Bash",
            "tool_input": tool_input,
            "cwd": eff_cwd,
        }
        out = io.StringIO()
        with contextlib.redirect_stdout(out), mock.patch.object(hooks, "read_hook_stdin", lambda: data):
            hooks.cmd_hook_pre_tool(argparse.Namespace(), ctx=ctx)
        text = out.getvalue().strip()
        return json.loads(text)["hookSpecificOutput"] if text else None

    def run_policy_cli(self, argv: list[str], *, caller=None, env: dict | None = None, ancestors=()):
        pane = "" if caller is None else "hc:t9"
        ctx = make_ctx(self.base, clock=self.clock, out=StdOutput(), pane=pane, env=dict(env or {}))
        if caller is not None:
            ctx.caller = caller
        parser = cli.build_parser()
        ns = parser.parse_args(argv)
        buf = io.StringIO()
        err = io.StringIO()
        code = 0
        with (
            contextlib.redirect_stdout(buf),
            contextlib.redirect_stderr(err),
            mock.patch.object(approvals_cmd, "agent_ancestors", lambda: list(ancestors)),
        ):
            try:
                approvals_cmd.cmd_approval(ns, ctx=ctx)
            except SystemExit as exc:
                if isinstance(exc.code, int):
                    code = exc.code
                else:
                    code = 1
                    if exc.code:
                        err.write(str(exc.code))
        return code, buf.getvalue().strip(), err.getvalue().strip()


class GitPushPolicyGateTests(PolicyBase):
    def test_default_project_gates_protected_and_hard_floor_and_keeps_feature_push_parity(self):
        must_gate = [
            "git push origin main",
            "git push origin master",
            "git push origin master:master",
            "git push origin HEAD:refs/heads/master",
            f"git -C {self.repos[PROJECT_B]} push origin master:master",
            "git push --force origin feat/x",
            "git push -f origin feat/x",
            "git push -uf origin feat/x",
            "git push --force-with-lease origin feat/x",
            "git push --force-if-includes origin feat/x",
            "git push origin +feat/x:feat/x",
            "git push origin --delete feat/x",
            "git push origin -d feat/x",
            "git push origin :feat/x",
            "git push --mirror origin",
            "git push --prune origin feat/x",
            "git push --receive-pack='sh -c id' origin feat/x",
            "git push --exec='sh -c id' origin feat/x",
            "git push --upload-pack='sh -c id' origin feat/x",
            "git -c core.sshCommand='sh -c id' push origin feat/x",
        ]
        for cmd in must_gate:
            with self.subTest(cmd=cmd):
                res = self.run_hook(cmd, slug=PROJECT_B)
                self.assertIsNotNone(res, f"expected default project to gate: {cmd}")
                self.assertEqual(res["permissionDecision"], "deny")

        # Default project with no approval_policy preserves exact main behavior for routine feature pushes,
        # even without cwd, in a non-git folder, or chained after `cd`.
        non_git = self.base / "plain-dir"
        non_git.mkdir(exist_ok=True)
        for cmd, kw in (
            ("git status", {}),
            ("git fetch origin", {}),
            ("git push origin feat/topic", {}),
            ("git push -u origin feat/topic", {}),
            ("git push origin feat/topic", {"cwd": ""}),
            ("git push origin feat/topic", {"cwd": non_git}),
            (f"cd {self.repos[PROJECT_B]} && git push origin feat/topic", {}),
            ("git push --tags origin", {}),
        ):
            with self.subTest(ungated=cmd, kw=kw):
                self.assertIsNone(self.run_hook(cmd, slug=PROJECT_B, **kw))

    def test_trusted_project_allows_pure_in_project_fast_forward_git_push(self):
        allow_project_rule(self.ctx, PROJECT_A, action=ACTION_GIT_PUSH_FF, remote="origin", branch="master")

        allowed_cmds = [
            "git push origin master",
            "git push origin master:master",
            "git push origin HEAD:master",
            "git push origin HEAD:refs/heads/master",
            "git push -u origin master:master",
            "git push --set-upstream origin master",
            "git push -v -o ci.skip origin master:master",
            "git push --follow-tags origin master:master",
            "git push --atomic origin master:master",
            "git push origin master:master 2>&1",
            f"git -C {self.repos[PROJECT_A]} push origin master:master",
            f"git -C {self.proj_a_sub} push origin master:master",
            f"git -C {self.proj_a_wt} push origin master:master",
            "git -C packages/core push origin master:master",
        ]
        for cmd in allowed_cmds:
            with self.subTest(allowed=cmd):
                self.assertIsNone(self.run_hook(cmd, slug=PROJECT_A), f"expected allowed: {cmd}")

        # Worker running inside the project's subdir or real Git worktree is also allowed.
        self.assertIsNone(self.run_hook("git push origin master:master", slug=PROJECT_A, cwd=self.proj_a_sub))
        self.assertIsNone(self.run_hook("git push origin master:master", slug=PROJECT_A, cwd=self.proj_a_wt))

        # Direct `gated(..., slug=, cwd=)` agrees with `gate_command`.
        self.assertFalse(
            approvals_cmd.gated(self.ctx, "git push origin master:master", slug=PROJECT_A, cwd=str(self.repos[PROJECT_A]))
        )
        self.assertTrue(
            approvals_cmd.gated(self.ctx, "git push origin master:master", slug=PROJECT_B, cwd=str(self.repos[PROJECT_B]))
        )

        # PM's gate_command passes (no approval request created), while PM shell policy handles coordination.
        pm_ctx = make_ctx(self.base, clock=self.clock, out=StdOutput(), pane="hc:t9", env={"HERDR_ENV": "1"})
        pm_ctx.caller = _GateCaller(_FakeCaller(pm=PROJECT_A))
        self.assertIsNone(
            approvals_cmd.gate_command(pm_ctx, "git push origin master:master", cwd=str(self.repos[PROJECT_A]))
        )
        # No approval requests were created.
        self.assertEqual(Approvals(self.ctx, PROJECT_A).list(include_done=True), [])

    def test_hard_floor_never_bypassed_even_with_wildcard_allow_rule(self):
        # Even the broadest possible fast-forward allow rule (`*` / `*`) must never bypass the Hard Floor.
        allow_project_rule(self.ctx, PROJECT_A, action=ACTION_GIT_PUSH_FF, remote="*", branch="*")

        hard_floor_cmds = [
            "git push --force origin master:master",
            "git push --force=yes origin master:master",
            "git push -f origin master:master",
            "git push -uf origin master:master",
            "git push -vf origin master",
            "git push --force-with-lease origin master:master",
            "git push --force-with-lease=master:abc1234 origin master:master",
            "git push --force-if-includes origin master:master",
            "git push origin +master:master",
            "git push origin +HEAD:refs/heads/master",
            "git push origin +master",
            "git push origin -- +master:master",
            "git push origin --delete master",
            "git push origin -d master",
            "git push origin -ud master",
            "git push origin :master",
            "git push origin :refs/heads/master",
            "git push origin -- :master",
            "git push --mirror origin",
            "git push --prune origin master",
            "git push origin master --force",
            "git push origin master --delete",
            'git push "--force" origin master',
            'git push origin "+master:master"',
            'git push origin ":master"',
            f"git -C {self.repos[PROJECT_A]} push --force origin master:master",
            "git push origin master +feat:feat",
            "git push origin master :old-branch",
            "git push --no-force --force origin master",
            "git push --force --no-force origin master",
            # Finding 2a: command execution & config override flags are Hard Floor
            "git push --receive-pack='rm -rf ~' origin master:master",
            "git push --receive-pack=evil origin master:master",
            "git push --exec='sh -c id' origin master:master",
            "git push --exec=evil origin master:master",
            "git push --upload-pack='sh -c id' origin master:master",
            "git push --upload-pack=evil origin master:master",
            "git -c core.sshCommand='sh -c id' push origin master:master",
            "git -c credential.helper='!sh -c id' push origin master:master",
            "git -c remote.origin.push='+master:master' push origin master:master",
            "git --config-env=core.sshCommand=CMD push origin master:master",
            "git --exec-path=/tmp/evil push origin master:master",
            "git push --no-verify origin master:master",
        ]
        for cmd in hard_floor_cmds:
            with self.subTest(hard_floor=cmd):
                res = self.run_hook(cmd, slug=PROJECT_A)
                self.assertIsNotNone(res, f"Hard Floor MUST block: {cmd}")
                self.assertEqual(res["permissionDecision"], "deny")

    def test_finding1_git_config_poisoning_and_implicit_refspec_are_blocked(self):
        allow_project_rule(self.ctx, PROJECT_A, action=ACTION_GIT_PUSH_FF, remote="*", branch="*")
        all_push_gate = {"approval_gate": [r"\bgit\s+push\b"]}

        # 1a) Even with wildcard (`*`/`*`), bare / implicit pushes without concrete refspecs are NEVER auto-allowed
        # when evaluated against project approval_policy.
        implicit_cmds = [
            "git push",
            "git push origin",
            "git push origin HEAD",
            "git push origin @",
            "git push --all origin",
            "git push --branches origin",
            "git push --tags origin",
            "git push --repo=origin",
            f"git push {self.base / 'remotes' / f'{PROJECT_A}.git'} master:master",
            "git push unconfigured-remote master:master",
        ]
        for cmd in implicit_cmds:
            with self.subTest(implicit=cmd):
                res = self.run_hook(cmd, slug=PROJECT_A, config=all_push_gate)
                self.assertIsNotNone(res, f"must fail-closed on implicit/unconfigured push: {cmd}")
                self.assertEqual(res["permissionDecision"], "deny")
        # Path/unconfigured remote pushing to master also fails under the default gate.
        self.assertEqual(
            self.run_hook(f"git push {self.base / 'remotes' / f'{PROJECT_A}.git'} master:master", slug=PROJECT_A)["permissionDecision"],
            "deny",
        )
        self.assertEqual(
            self.run_hook("git push unconfigured-remote master:master", slug=PROJECT_A)["permissionDecision"],
            "deny",
        )

        # 1b) Poisoned `git config remote.origin.push '+refs/heads/*:refs/heads/*'` blocks policy exemption
        # (both default-gated master push and custom-gated bare/feature push).
        repo_a = self.repos[PROJECT_A]
        _git(repo_a, "config", "remote.origin.push", "+refs/heads/*:refs/heads/*")
        self.assertEqual(self.run_hook("git push origin master:master", slug=PROJECT_A)["permissionDecision"], "deny")
        for cmd in ("git push origin", "git push origin feat/x", "git push origin master:master"):
            with self.subTest(poison="push+", cmd=cmd):
                res = self.run_hook(cmd, slug=PROJECT_A, config=all_push_gate)
                self.assertIsNotNone(res, f"poisoned remote.origin.push must gate {cmd}")
                self.assertEqual(res["permissionDecision"], "deny")
        _git(repo_a, "config", "--unset-all", "remote.origin.push")

        # 1c) Poisoned `remote.origin.mirror=true` blocks policy exemption.
        _git(repo_a, "config", "remote.origin.mirror", "true")
        self.assertEqual(self.run_hook("git push origin master:master", slug=PROJECT_A)["permissionDecision"], "deny")
        for cmd in ("git push origin", "git push origin feat/x", "git push origin master:master"):
            with self.subTest(poison="mirror", cmd=cmd):
                res = self.run_hook(cmd, slug=PROJECT_A, config=all_push_gate)
                self.assertIsNotNone(res, f"mirror=true must gate {cmd}")
                self.assertEqual(res["permissionDecision"], "deny")
        _git(repo_a, "config", "--unset-all", "remote.origin.mirror")

        # 1d) `remote.origin.prune=true` ONLY affects `git fetch` (not `git push`): fast-forward push MUST pass,
        # while CLI `git push --prune` remains blocked by Hard Floor.
        _git(repo_a, "config", "remote.origin.prune", "true")
        self.assertIsNone(self.run_hook("git push origin master:master", slug=PROJECT_A))
        self.assertEqual(self.run_hook("git push --prune origin master:master", slug=PROJECT_A)["permissionDecision"], "deny")
        _git(repo_a, "config", "--unset-all", "remote.origin.prune")

        # 1e) Poisoned `receivepack`, `uploadpack`, `:delete` push refspec, `push.default=matching`, `ext::` URL.
        for key, val in (
            ("remote.origin.receivepack", "sh -c id"),
            ("remote.origin.uploadpack", "sh -c id"),
            ("remote.origin.push", ":refs/heads/master"),
            ("push.default", "matching"),
            ("remote.origin.pushurl", "ext::sh -c id"),
        ):
            _git(repo_a, "config", key, val)
            with self.subTest(config_key=key, config_val=val):
                res = self.run_hook("git push origin master:master", slug=PROJECT_A)
                self.assertIsNotNone(res, f"config {key}={val} must block trusted push")
                self.assertEqual(res["permissionDecision"], "deny")
            _git(repo_a, "config", "--unset-all", key)

        # 1f) Once poisoned config is removed, clean explicit fast-forward push works again.
        self.assertIsNone(self.run_hook("git push origin master:master", slug=PROJECT_A))

        # 1g) Non-git directory / unreadable git config fails closed when evaluating approval_policy.
        non_git = self.base / "not-a-repo"
        non_git.mkdir()
        ok, _ = inspect_git_config_for_push(non_git, "origin", require_configured_remote=True)
        self.assertFalse(ok)
        self.assertEqual(
            self.run_hook("git push origin master:master", slug=PROJECT_A, cwd=non_git)["permissionDecision"],
            "deny",
        )

    def test_finding2_compound_commands_pipes_redirects_and_env_prefixes_never_exempted(self):
        allow_project_rule(self.ctx, PROJECT_A, action=ACTION_GIT_PUSH_FF, remote="origin", branch="master")

        must_gate = [
            # Compound commands / pipes / semicolons / newlines — NEVER auto-allowed
            "git push origin master:master && rm -rf /",
            "git push origin master:master && rm -rf ~",
            "git push origin master:master && cat .env",
            "git push origin master:master && git push --force origin feat",
            "git push origin master:master && echo done",
            "git status && git push origin master:master",
            f"cd {self.repos[PROJECT_A]} && git push origin master:master",
            "git push origin master:master; echo done",
            "git push origin master:master | cat",
            "git push origin master:master || echo fail",
            "git push origin master:master\necho done",
            # File redirections — NEVER auto-allowed
            "git push origin master:master > /tmp/out",
            "git push origin master:master >> /tmp/out",
            "git push origin master:master 2>/tmp/err",
            "git push origin master:master &>/dev/null",
            "git push origin master:master < /dev/null",
            # Env var prefixes & `env` wrappers — NEVER auto-allowed
            "GIT_SSH_COMMAND='sh -c id' git push origin master:master",
            "GIT_CONFIG_PARAMETERS=\"'remote.origin.mirror=true'\" git push origin master:master",
            "PATH=/tmp/evil git push origin master:master",
            "env LANG=C git push origin master:master",
            # Shell expansion / substitution / wrappers / unknown flags
            "git push $FLAG origin master:master",
            'git push origin "$BRANCH":master',
            "git push $(echo --force) origin master:master",
            "git push `echo -f` origin master:master",
            'bash -c "git push origin master:master"',
            "git push --repo=origin upstream master",
            "git push --unknown-flag origin master:master",
            # Scope mismatches
            "git push upstream master:master",
            "git push origin main",
            "git push origin HEAD:main",
            "git push origin master main",
        ]
        for cmd in must_gate:
            with self.subTest(must_gate=cmd):
                res = self.run_hook(cmd, slug=PROJECT_A)
                self.assertIsNotNone(res, f"expected gated: {cmd}")
                self.assertEqual(res["permissionDecision"], "deny")
        # Variable-expanded branch under custom global push gate is also never auto-allowed.
        self.assertEqual(
            self.run_hook(
                'git push origin "$BRANCH"',
                slug=PROJECT_A,
                config={"approval_gate": [r"\bgit\s+push\b"]},
            )["permissionDecision"],
            "deny",
        )

    def test_finding3_cross_project_repo_boundary_blocks_c_cd_workdir_and_git_env(self):
        allow_project_rule(self.ctx, PROJECT_A, action=ACTION_GIT_PUSH_FF, remote="origin", branch="master")

        other_repo = self.repos[PROJECT_B]
        cross_repo_cases = [
            # `-C` pointing at another project's repo (absolute and relative)
            (f"git -C {other_repo} push origin master:master", {}),
            ("git -C ../proj-default push origin master:master", {}),
            (f"git -C {self.proj_b_wt} push origin master:master", {}),
            # `cd` + `&&` pointing at another repo
            (f"cd {other_repo} && git push origin master:master", {}),
            # `--git-dir` / `--work-tree` CLI overrides
            (f"git --git-dir={other_repo}/.git push origin master:master", {}),
            (f"git --work-tree={other_repo} push origin master:master", {}),
            # Inline env overrides
            (f"GIT_DIR={other_repo}/.git git push origin master:master", {}),
            (f"GIT_WORK_TREE={other_repo} git push origin master:master", {}),
            # Process env overrides (GIT_DIR / GIT_WORK_TREE / GIT_CONFIG_PARAMETERS)
            ("git push origin master:master", {"env_extra": {"GIT_DIR": str(other_repo / ".git")}}),
            ("git push origin master:master", {"env_extra": {"GIT_WORK_TREE": str(other_repo)}}),
            ("git push origin master:master", {"env_extra": {"GIT_CONFIG_PARAMETERS": "'remote.origin.mirror=true'"}}),
            # Hook `cwd` pointing at another project's repo or worktree
            ("git push origin master:master", {"cwd": other_repo}),
            ("git push origin master:master", {"cwd": self.proj_b_wt}),
            # Missing `cwd` (fail closed!)
            ("git push origin master:master", {"cwd": ""}),
            # Tool-level `workdir` / `Cwd` pointing at another repo (absolute & relative)
            ("git push origin master:master", {"tool_input_extra": {"workdir": str(other_repo)}}),
            ("git push origin master:master", {"tool_input_extra": {"workdir": "../proj-default"}}),
            ("git push origin master:master", {"tool_input_extra": {"Cwd": str(other_repo)}}),
        ]
        for cmd, kwargs in cross_repo_cases:
            with self.subTest(cmd=cmd, kwargs=kwargs):
                res = self.run_hook(cmd, slug=PROJECT_A, **kwargs)
                self.assertIsNotNone(res, f"cross-project bypass MUST be blocked: {cmd} {kwargs}")
                self.assertEqual(res["permissionDecision"], "deny")

    def test_glob_rules_and_custom_global_gate(self):
        allow_project_rule(self.ctx, PROJECT_C, action=ACTION_GIT_PUSH_FF, remote="origin", branch="release/*")
        self.assertIsNone(
            self.run_hook(
                "git push origin release/v1.2",
                slug=PROJECT_C,
                config={"approval_gate": [r"\bgit\s+push\b"]},
            )
        )
        # Mismatched branch stays gated under custom global gate.
        denied_main = self.run_hook(
            "git push origin main",
            slug=PROJECT_C,
            config={"approval_gate": [r"\bgit\s+push\b"]},
        )
        self.assertEqual(denied_main["permissionDecision"], "deny")
        # Hard floor stays gated even on matching glob branch under custom global gate.
        denied_force = self.run_hook(
            "git push --force origin release/v1.2",
            slug=PROJECT_C,
            config={"approval_gate": [r"\bgit\s+push\b"]},
        )
        self.assertEqual(denied_force["permissionDecision"], "deny")

    def test_other_projects_remain_completely_isolated(self):
        allow_project_rule(self.ctx, PROJECT_A, action=ACTION_GIT_PUSH_FF, remote="origin", branch="master")
        allow_project_rule(self.ctx, PROJECT_C, action=ACTION_GIT_PUSH_FF, remote="upstream", branch="main")

        # Project A: allowed for origin/master, gated for upstream/main.
        self.assertIsNone(self.run_hook("git push origin master:master", slug=PROJECT_A))
        self.assertEqual(self.run_hook("git push upstream main", slug=PROJECT_A)["permissionDecision"], "deny")

        # Project B (default): gated for both.
        self.assertEqual(self.run_hook("git push origin master:master", slug=PROJECT_B)["permissionDecision"], "deny")
        self.assertEqual(self.run_hook("git push upstream main", slug=PROJECT_B)["permissionDecision"], "deny")

        # Project C: allowed for upstream/main, gated for origin/master.
        self.assertIsNone(self.run_hook("git push upstream main", slug=PROJECT_C))
        self.assertEqual(self.run_hook("git push origin master:master", slug=PROJECT_C)["permissionDecision"], "deny")


class PolicyCliAndSecurityTests(PolicyBase):
    def test_cli_lifecycle_show_allow_revoke_clear_and_dash_state(self):
        # Initially default policy in CLI and dash_state.
        code, out, err = self.run_policy_cli(["approval", "policy", "show", "--project", PROJECT_A, "--json"])
        self.assertEqual(code, 0, err)
        shown = json.loads(out)
        self.assertEqual(shown["project"], PROJECT_A)
        self.assertEqual(shown["source"], "default")
        self.assertEqual(shown["allow"], [])
        self.assertEqual(shown["hard_floor"], list(HARD_FLOOR_DESCRIPTORS))

        # Allow via CLI (accepting alias `git-push-ff` and `refs/heads/` normalization).
        code, out, err = self.run_policy_cli([
            "approval", "policy", "allow", "git-push-ff",
            "--remote", "origin", "--branch", "refs/heads/master",
            "--project", PROJECT_A, "--json",
        ])
        self.assertEqual(code, 0, err)
        added = json.loads(out)
        self.assertTrue(added["changed"])
        self.assertEqual(added["source"], "project")
        self.assertEqual(added["allow"], [{"action": "git_push_ff", "remote": "origin", "branch": "master"}])

        # Idempotent second allow does not duplicate.
        code, out, err = self.run_policy_cli([
            "approval", "policy", "allow", "git_push_ff",
            "--remote", "origin", "--branch", "master",
            "--project", PROJECT_A, "--json",
        ])
        self.assertEqual(code, 0, err)
        self.assertFalse(json.loads(out)["changed"])
        self.assertEqual(len(json.loads(out)["allow"]), 1)

        # Exposed read-only in dash_state and valid against state.schema.json.
        state = dash_state(self.ctx)
        self.assertEqual(validate_contract("state", state), [])
        by_slug = {pm["slug"]: pm for pm in state["pms"]}
        self.assertEqual(
            by_slug[PROJECT_A]["approval_policy"],
            {"source": "project", "allow": [{"action": "git_push_ff", "remote": "origin", "branch": "master"}]},
        )
        self.assertEqual(by_slug[PROJECT_B]["approval_policy"], {"source": "default", "allow": []})

        # Text output format smoke check.
        code, text_out, err = self.run_policy_cli(["approval", "policy", "show", "--project", PROJECT_A])
        self.assertEqual(code, 0, err)
        self.assertIn("git_push_ff (remote=origin, branch=master)", text_out)
        self.assertIn("--force", text_out)

        # Revoke restores default policy and removes key from registration.
        code, out, err = self.run_policy_cli([
            "approval", "policy", "revoke", "git_push_ff",
            "--remote", "origin", "--branch", "master",
            "--project", PROJECT_A, "--json",
        ])
        self.assertEqual(code, 0, err)
        revoked = json.loads(out)
        self.assertTrue(revoked["changed"])
        self.assertEqual(revoked["source"], "default")
        self.assertEqual(revoked["allow"], [])
        self.assertNotIn("approval_policy", self.ctx.store.registration(PROJECT_A))

        # Revoking again is idempotent.
        code, out, err = self.run_policy_cli([
            "approval", "policy", "revoke", "git_push_ff",
            "--remote", "origin", "--branch", "master",
            "--project", PROJECT_A, "--json",
        ])
        self.assertEqual(code, 0, err)
        self.assertFalse(json.loads(out)["changed"])

        # Clear removes multiple rules at once.
        allow_project_rule(self.ctx, PROJECT_A, action="git_push_ff", remote="origin", branch="master")
        allow_project_rule(self.ctx, PROJECT_A, action="git_push_ff", remote="origin", branch="release/*")
        code, out, err = self.run_policy_cli(["approval", "policy", "clear", "--project", PROJECT_A, "--json"])
        self.assertEqual(code, 0, err)
        cleared = json.loads(out)
        self.assertTrue(cleared["changed"])
        self.assertEqual(cleared["source"], "default")
        self.assertEqual(cleared["allow"], [])

    def test_worker_pm_agent_env_and_agent_ancestors_cannot_tamper_with_policy(self):
        worker_caller = _FakeCaller(task={"id": f"task-{PROJECT_A}", "project": PROJECT_A})
        pm_caller = _FakeCaller(pm=PROJECT_A)

        for action_argv in (
            ["approval", "policy", "allow", "git_push_ff", "--project", PROJECT_A, "--json"],
            ["approval", "policy", "revoke", "git_push_ff", "--project", PROJECT_A, "--json"],
            ["approval", "policy", "clear", "--project", PROJECT_A, "--json"],
        ):
            # 1) Worker cannot mutate policy
            code, out, err = self.run_policy_cli(action_argv, caller=worker_caller)
            self.assertEqual(code, 1)
            self.assertIn("only the user may change a project's approval policy", out + err)

            # 2) PM cannot mutate policy
            code, out, err = self.run_policy_cli(action_argv, caller=pm_caller)
            self.assertEqual(code, 1)
            self.assertIn("only the user may change a project's approval policy", out + err)

            # 3) Shell carrying agent environment cannot mutate policy
            code, out, err = self.run_policy_cli(action_argv, env={"CLAUDE_CODE_SESSION_ID": "sess-1"})
            self.assertEqual(code, 1)
            self.assertIn("carries an agent session", out + err)

            # 4) Process with an agent ancestor (even with empty env!) cannot mutate policy
            code, out, err = self.run_policy_cli(action_argv, ancestors=["claude (pid 9001)"])
            self.assertEqual(code, 1)
            self.assertIn("started by an agent", out + err)

        # Policy remained untouched throughout all tampering attempts.
        self.assertEqual(project_approval_policy(self.ctx.store.registration(PROJECT_A)), {"source": "default", "allow": []})

        # Worker/PM CAN read their own project's policy, but NOT another project's.
        code, out, err = self.run_policy_cli(["approval", "policy", "show", "--json"], caller=worker_caller)
        self.assertEqual(code, 0, err)
        self.assertEqual(json.loads(out)["project"], PROJECT_A)

        code, out, err = self.run_policy_cli(
            ["approval", "policy", "show", "--project", PROJECT_B, "--json"],
            caller=worker_caller,
        )
        self.assertEqual(code, 1)

    def test_validation_and_corrupt_registration_fail_closed(self):
        for bad_action in ("git_push_force", "git_push_delete", "git_push_exec", "rm_rf", ""):
            with self.subTest(bad_action=bad_action), self.assertRaises(Refused):
                normalize_rule({"action": bad_action})

        for bad_branch in ("+master", ":master", "main:master", "-f", "bad branch", "refs/heads/"):
            with self.subTest(bad_branch=bad_branch), self.assertRaises(Refused):
                normalize_branch(bad_branch)

        # Corrupt on-disk policy entries are dropped (fail closed) and valid ones preserved.
        corrupt_rec = {
            "approval_policy": {
                "allow": [
                    {"action": "git_push_force", "remote": "*", "branch": "*"},
                    {"action": "git_push_ff", "remote": "origin", "branch": "+master"},
                    {"action": "git_push_ff", "remote": "origin", "branch": ":master"},
                    "not-a-dict",
                    {"action": "git_push_ff", "remote": "origin", "branch": "master"},
                    {"action": "git_push_ff", "remote": "origin", "branch": "master"},  # duplicate
                ],
            },
        }
        self.assertEqual(
            project_approval_policy(corrupt_rec),
            {"source": "project", "allow": [{"action": "git_push_ff", "remote": "origin", "branch": "master"}]},
        )

        # Verify parser extracts hard floor flags accurately in direct unit tests.
        info = parse_git_push_segment("git -C /tmp/r -c a=b push -uf --prune --receive-pack=evil origin +master:master :old")
        self.assertIsNotNone(info)
        self.assertEqual(info.c_dirs, ("/tmp/r",))
        self.assertIn("-c", info.hard_floor)
        self.assertIn("-f", info.hard_floor)
        self.assertIn("--prune", info.hard_floor)
        self.assertIn("--receive-pack", info.hard_floor)
        self.assertIn("+refspec", info.hard_floor)
        self.assertIn(":branch", info.hard_floor)


if __name__ == "__main__":
    unittest.main()
