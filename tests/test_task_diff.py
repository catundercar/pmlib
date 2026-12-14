"""Isolated task repository ownership and wire contract tests."""
from __future__ import annotations

import concurrent.futures
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPTS = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SCRIPTS))

from pmlib.project.readmodel import Projects
from pmlib.project.task_repos import bind_dispatch, dispatch_grant, dispatch_snapshot
from pmlib.store import FileStore


class TaskDiffTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name).resolve()
        self.home = self.base / "home-a"
        self.home.mkdir()
        self.state = self.base / "ledger"
        self.store = FileStore(self.state)
        self.reg = {"name": "pm-project-a", "slug": "project-a", "project": "project-a", "folders": []}
        self.task = {"id": "task-a", "title": "task-a", "project_slug": "project-a", "repo": "", "project": "project-a",
                     "status": "in_progress", "owner": "pm"}
        self.save()
        self.env = dict(PATH=os.environ["PATH"], HOME=str(self.home), PM_HOME=str(self.state),
                        LANG="en_US.UTF-8", GIT_CONFIG_NOSYSTEM="1")
        self.projects = Projects(self.store)

    def save(self):
        for folder, name, value in (("pms", "project-a", self.reg), ("tasks", "task-a", self.task)):
            target = self.state / folder / (name + ".json")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(value))

    def git(self, root, *args):
        return subprocess.check_output(["git", "-C", str(root), "-c", "user.name=Test",
                                        "-c", "user.email=test@example.invalid", *args], env=self.env,
                                       stderr=subprocess.PIPE).decode().strip()

    def repo(self, path, first=True):
        path.mkdir(parents=True)
        self.git(path, "init", "-b", "branch-a")
        if first:
            (path / "file-a").write_text("first\n")
            self.git(path, "add", "file-a")
            self.git(path, "commit", "-qm", "initial")
        return path

    def cli(self, *args, ok=True):
        p = subprocess.run([sys.executable, str(SCRIPTS / "pm.py"), *args],
                           cwd=self.base, env=self.env, capture_output=True)
        self.assertEqual(p.returncode == 0, ok, (p.stderr, p.stdout))
        return p.stdout

    def query(self, **kw):
        return self.projects.change("project-a", "task-a", format="task-diff-v1", **kw)

    def scratch(self):
        root = self.base / "work-a"
        root.mkdir()
        self.task["in_place"] = str(root)
        self.task["diff_workspace"] = dispatch_grant(root, "scratchpad")
        self.save()
        return root

    def transcript(self, cwd, actions):
        sid = "session-a"
        self.task["session"] = {"kind": "claude", "id": sid}
        self.task["in_place"] = str(cwd)
        rows = []
        for i, (tool, args, success) in enumerate(actions):
            cid = str(i)
            for role, content in (
                ("assistant", {"type": "tool_use", "id": cid, "name": tool, "input": args}),
                ("user", {"type": "tool_result", "tool_use_id": cid, "is_error": not success}),
            ):
                rows.append(dict(sessionId=sid, cwd=str(cwd), type=role, message=dict(role=role, content=[content])))
        from pmlib.agents.transcripts import claude_folder
        folder = self.home / ".claude" / "projects" / claude_folder(str(cwd))
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / (sid + ".jsonl")
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        self.task["session"]["path"] = str(path)
        self.save()

    def test_zero_folders_unborn_staged_cancellation_and_untracked_pages(self):
        scratch = self.scratch()
        a = self.repo(scratch / "repo-a")
        b = self.repo(scratch / "repo-b", first=False)
        (a / "file-a").write_text("staged\n")
        self.git(a, "add", "file-a")
        (a / "file-a").write_text("first\n")
        (b / "staged-a").write_text("indexed\n")
        self.git(b, "add", "staged-a")
        original = ("文" * 9000 + "\r\n\nend").encode()
        (b / "new-a").write_bytes(original)
        (b / ".gitignore").write_text("hidden-a\n")
        (b / "hidden-a").write_text("ignored")
        index = (b / ".git/index").read_bytes()
        summary = json.loads(self.cli("diff", "task-a", "--json"))
        cards = {c["alias"]: c for c in summary["repos"]}
        self.assertEqual(set(cards), {"repo-a", "repo-b"})
        self.assertEqual(cards["repo-a"]["counts"]["working"], 1)
        def args(repo, view):
            return ["project", "change", "project-a", "task-a", "--format", "task-diff-v1",
                    "--snapshot", summary["snapshot"], "--repo-id", cards[repo]["repo_id"], "--view", view]
        files = json.loads(self.cli(*args("repo-a", "files")))["files"]
        self.assertEqual([p["stage"] for p in files[0]["parts"]], ["staged", "unstaged"])
        for p, expected in zip(files[0]["parts"], ("staged", "first")):
            lines = json.loads(self.cli(*args("repo-a", "patch"), "--file-id", p["file_id"],
                                        "--stage", p["stage"]))["lines"]
            self.assertEqual([line["text"] for line in lines if line["kind"] == "add"], [expected])
        mismatch = self.cli(*args("repo-a", "patch"), "--file-id", files[0]["parts"][0]["file_id"],
                            "--stage", "untracked", ok=False)
        self.assertEqual(json.loads(mismatch)["error"]["code"], "not_found")
        rows = json.loads(self.cli(*args("repo-b", "files")))["files"]
        self.assertEqual({r["path"] for r in rows}, {"new-a", "staged-a", ".gitignore"})
        part = next(r["parts"][0] for r in rows if r["path"] == "new-a")
        content, cursor = "", []
        while True:
            page = self.cli(*args("repo-b", "patch"), "--file-id", part["file_id"], "--limit", "2", *cursor)
            self.assertLessEqual(len(page), 65536)
            data = json.loads(page)
            for line in data["lines"]:
                content += line["text"] + {"lf": "\n", "crlf": "\r\n", "none": ""}.get(line.get("eol"), "")
            if not data["next_cursor"]:
                break
            cursor = ["--cursor", data["next_cursor"]]
        self.assertEqual(content.encode(), original)
        self.assertEqual(index, (b / ".git/index").read_bytes())
        (b / "new-a").write_text("different")
        error = json.loads(self.cli(*args("repo-b", "patch"), "--file-id", part["file_id"], ok=False))
        self.assertEqual(error["error"]["code"], "stale_snapshot")

    def test_shared_tool_success_probe_only_and_plain_touches(self):
        plain = self.base / "work-a"
        a = self.repo(plain / "repo-a")
        b = self.repo(plain / "repo-b")
        self.reg["folders"] = [dict(path=str(plain))]
        (a / "old-a").write_text("pre-existing")
        (a / "new-a").write_text("written")
        (b / "old-b").write_text("pre-existing")
        self.transcript(plain, [
            ("Write", {"file_path": "repo-a/new-a"}, True), ("Write", {"file_path": "repo-a/old-a"}, False),
            ("Edit", {"file_path": "notes-a"}, True), ("Bash", {"command": "git -C repo-b status"}, True),
            ("Write", {"file_path": "../hidden-a"}, True), ("Bash", {"command": "git -C repo-c status | cat"}, True),
        ])
        s = json.loads(self.cli("diff", "task-a", "--json"))
        cards = {c["alias"]: c for c in s["repos"]}
        self.assertEqual(cards["repo-b"]["state"], "detected_only")
        self.assertEqual(cards["repo-b"]["files"], 0)
        self.assertEqual(cards["repo-a"]["unconfirmed"], 1)
        self.assertEqual([r["path"] for r in s["touched"]], ["notes-a"])
        rows = json.loads(self.cli("diff", "task-a", "--json", "--view", "files", "--snapshot", s["snapshot"],
                                  "--repo-id", cards["repo-a"]["repo_id"]))
        self.assertEqual([r["path"] for r in rows["files"]], ["new-a"])

    def test_only_plain_touches(self):
        plain = self.base / "work-a"
        plain.mkdir()
        self.reg["folders"] = [dict(path=str(plain))]
        self.transcript(plain, [("Edit", {"file_path": "notes-a"}, True)])
        out = json.loads(self.cli("diff", "task-a", "--json"))
        self.assertEqual(out["state"], "touched_only")
        self.assertEqual(out["touched"][0]["operation"], "edit")

    def test_linked_worktrees_and_commit_membership(self):
        a = self.repo(self.base / "repo-a")
        b = self.base / "repo-b"
        self.git(a, "worktree", "add", "-b", "branch-b", str(b))
        self.reg["folders"] = [dict(path=str(a)), dict(path=str(b))]
        snapshot = dispatch_snapshot({"diff_epoch": 1}, self.reg, b, "new_worktree", [])
        bind_dispatch(self.task, snapshot)
        self.save()
        (b / "file-a").write_text("committed\n")
        self.git(b, "commit", "-am", "change")
        s = self.query()
        self.assertEqual(len(s["repos"]), 2)
        card = next(c for c in s["repos"] if c["alias"] == "repo-b")
        self.assertEqual(card["ownership"], "exclusive")
        self.assertEqual(card["counts"]["committed"], 1)
        kw = dict(snapshot=s["snapshot"], repo_id=card["repo_id"])
        rows = self.query(view="files", **kw)["files"]
        lines = self.query(view="patch", file_id=rows[0]["parts"][0]["file_id"], **kw)["lines"]
        self.assertIn("committed", [l["text"] for l in lines])

    def test_parallel_registration_and_authorization(self):
        a = self.repo(self.base / "repo-a")
        b = self.repo(self.base / "repo-b")
        outside = self.repo(self.base / "repo-c")
        self.reg["folders"] = [dict(path=str(a)), dict(path=str(b))]
        self.save()
        def run(path):
            args = ["update", "task-a", "--repo-entry", json.dumps(dict(root=str(path), base_ref="HEAD"))]
            self.cli(*args)
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            list(pool.map(run, [a, b]))
        run(b)
        entries = self.store.task("task-a")["repos"]
        self.assertEqual(len(entries), 2)
        self.assertEqual({r["ownership"] for r in entries}, {"shared"})
        for spec in (dict(root=str(outside)), dict(root=str(a), ownership="exclusive"),
                     dict(root=str(a), repo_id="r_a"), dict(root=str(a), base_oid="1234567")):
            self.cli("update", "task-a", "--repo-entry", json.dumps(spec), ok=False)
        self.assertEqual(entries, self.store.task("task-a")["repos"])

    def test_dispatch_registers_multiple_entries_and_pins_actual_tip(self):
        from fakes import make_ctx
        from pmlib import cli
        from pmlib.commands.dispatch import _request_from_args
        from pmlib.workers.service import Workers
        a = self.repo(self.base / "repo-a")
        b = self.repo(self.base / "repo-b")
        self.reg["folders"] = [dict(path=str(a), alias="repo-a"), dict(path=str(b), alias="repo-b")]
        self.save()
        ctx = make_ctx(self.base)
        ctx.pane = "hc:terminal-a"
        ctx.git.roots[str(a)] = str(a)
        ctx.git.roots[str(b)] = str(b)
        args = cli.build_parser().parse_args([
            "dispatch", "task-b", "--repo", "project-a", "--folder", "repo-a", "--here", "--async", "--ask", "edit",
            "--repo-entry", json.dumps(dict(root=str(a))), "--repo-entry", json.dumps(dict(root=str(b))),
        ])
        task_id = Workers(ctx).dispatch(_request_from_args(args)).task_id
        entries = self.store.task(task_id)["repos"]
        self.assertEqual({e["root"] for e in entries}, {str(a), str(b)})
        self.assertTrue(all(e["base_oid"] == self.git(Path(e["root"]), "rev-parse", "HEAD") for e in entries))
        cards = self.projects.change("project-a", task_id, format="task-diff-v1")["repos"]
        self.assertEqual({e["repo_id"] for e in entries}, {c["repo_id"] for c in cards})

    def test_remote_root_never_read_as_local_and_replaced_worktree_warns(self):
        a = self.repo(self.base / "repo-a")
        self.reg["folders"] = [dict(path=str(a))]
        self.task["remote"] = dict(machine="remote-a", worktree=str(a))
        self.task["repos"] = [dict(repo_id="r_remote", node="remote-a", epoch=1, alias="repo-a", root=str(a))]
        self.save()
        s = self.query()
        self.assertEqual(s["state"], "partial")
        self.assertEqual(s["repos"][0]["state"], "unavailable")
        self.assertNotIn(str(a), json.dumps(s))
        self.task.pop("remote")
        self.task.pop("repos")
        self.save()
        self.cli("update", "task-a", "--repo-entry", json.dumps(dict(root=str(a))))
        a.rename(self.base / "work-a")
        self.repo(a)
        s = self.query()
        self.assertIn("worktree_replaced", {w["code"] for w in s["warnings"]})

    def test_untracked_filters_revoke_and_opaque_membership(self):
        root = self.repo(self.scratch() / "repo-a")
        (root / "file-b").write_bytes(b"\x00\xff")
        (root / "file-c").write_bytes(b"x" * (256 * 1024 + 1))
        (root / "file-d").symlink_to(self.base / "external-a")
        (root / ".env").write_text("private")
        (root / "file-e").write_text("text")
        os.link(root / "file-e", self.base / "external-a")
        s = self.query()
        opt = dict(snapshot=s["snapshot"], repo_id=s["repos"][0]["repo_id"])
        files = self.query(view="files", **opt)["files"]
        self.assertNotIn(".env", [r["path"] for r in files])
        expected = {"file-b": "binary", "file-c": "too_large", "file-d": "special_file", "file-e": "special_file"}
        for row in files:
            part = row["parts"][0]
            p = self.query(view="patch", file_id=part["file_id"], **opt)
            self.assertEqual(p["reason"], expected[row["path"]])
            self.assertFalse(p["lines"])
        self.task.pop("diff_workspace")
        self.save()
        with self.assertRaisesRegex(ValueError, "not_found"):
            self.query(view="files", **opt)

    def test_shared_commit_and_observed_files_have_independent_membership(self):
        root = self.repo(self.base / "repo-a")
        self.reg["folders"] = [dict(path=str(root))]
        self.save()
        for name in ("file-b", "file-c"):
            (root / name).write_text(name)
            self.git(root, "add", name)
            self.git(root, "commit", "-qm", "change")
        commit = self.git(root, "rev-parse", "HEAD")
        self.cli("update", "task-a", "--repo-entry", json.dumps(dict(root=str(root), commit=commit)))
        (root / "file-d").write_text("shared")
        s = self.query()
        self.assertEqual(s["repos"][0]["files"], 1)
        opt = dict(snapshot=s["snapshot"], repo_id=s["repos"][0]["repo_id"])
        rows = self.query(view="files", commit=commit, **opt)["files"]
        self.assertEqual([r["path"] for r in rows], ["file-c"])
        with self.assertRaisesRegex(ValueError, "not_found"):
            self.query(view="files", commit=self.git(root, "rev-parse", "HEAD~1"), **opt)
        observed = self.query(view="files", scope="untracked", attribution="observed", **opt)["files"]
        self.assertEqual(observed[0]["attribution"], "observed")
        patch = self.query(view="patch", file_id=observed[0]["parts"][0]["file_id"], **opt)
        self.assertEqual(patch["lines"][0]["text"], "shared")

    def test_zero_folders_three_sources_and_incremental_result(self):
        scratch = self.scratch()
        a = self.repo(scratch / "repo-a")
        b = self.repo(scratch / "level-a/level-b/level-c/level-d/repo-b")
        c = self.repo(scratch / "repo-c")
        for root in (a, b, c):
            (root / "new-a").write_text(root.name)
        self.transcript(scratch, [("Write", {"file_path": str(b / "new-a")}, True)])
        self.cli("update", "task-a", "--repo-entry", json.dumps(dict(root=str(a), alias="alias-a")))
        path = Path(self.task["session"]["path"])
        call, result = path.read_text().splitlines()
        path.write_text(call + "\n")
        first = json.loads(self.cli("diff", "task-a", "--json"))
        self.assertEqual({r["alias"] for r in first["repos"]}, {"alias-a", "repo-c"})
        with path.open("a") as f:
            f.write(result + "\n")
        second = json.loads(self.cli("diff", "task-a", "--json"))
        self.assertEqual({r["alias"] for r in second["repos"]}, {"alias-a", "repo-b", "repo-c"})
        self.assertEqual(len({r["repo_id"] for r in second["repos"]}), 3)

    def test_legacy_plain_folder_does_not_hide_registered_checkout(self):
        plain = self.base / "work-a"
        plain.mkdir()
        root = self.repo(self.base / "repo-a")
        self.reg["folders"] = [dict(path=str(plain)), dict(path=str(root))]
        self.task.update(repo=str(plain), worktree=str(root), branch="branch-a", base="branch-a")
        self.save()
        old = self.projects.change("project-a", "task-a")
        self.assertEqual(old["state"], "empty")
        self.assertNotIn("schema", old)

    def test_replacing_registered_directory_with_external_link_revokes_scope(self):
        root = self.repo(self.base / "repo-a")
        outside = self.repo(self.base / "repo-b")
        self.reg["folders"] = [dict(path=str(root))]
        self.save()
        self.cli("update", "task-a", "--repo-entry", json.dumps(dict(root=str(root))))
        s = self.query()
        root.rename(self.base / "work-a")
        root.symlink_to(outside, target_is_directory=True)
        current = self.query()
        self.assertEqual(current["repos"][0]["state"], "unavailable")
        with self.assertRaisesRegex(ValueError, "not_found"):
            self.query(view="files", snapshot=s["snapshot"], repo_id=s["repos"][0]["repo_id"])

    def test_unavailable_node_preserves_verified_local_commit_at_same_path(self):
        root = self.repo(self.base / "repo-a")
        self.reg["folders"] = [dict(path=str(root))]
        self.save()
        self.cli("update", "task-a", "--repo-entry", json.dumps(
            dict(root=str(root), commit=self.git(root, "rev-parse", "HEAD"))))
        self.task = self.store.task("task-a")
        self.task["remote"] = dict(machine="remote-a", worktree=str(root))
        self.task["repos"].append(dict(repo_id="r_remote", node="remote-a", epoch=1, root=str(root), alias="repo-a"))
        self.save()
        summary = self.query()
        self.assertEqual(summary["state"], "partial")
        self.assertEqual({c["state"] for c in summary["repos"]}, {"ok", "unavailable"})
        local = next(c for c in summary["repos"] if c["state"] == "ok")
        self.assertEqual(local["counts"]["committed"], 1)

    def test_global_excludes_and_nested_ignore_precedence(self):
        root = self.repo(self.scratch() / "repo-a", first=False)
        exclude = self.home / "ignore-a"
        exclude.write_text("*.skip\n")
        self.git(root, "config", "--global", "core.excludesFile", str(exclude))
        folder = root / "folder-a"
        folder.mkdir()
        (folder / ".gitignore").write_text("!keep.skip\n")
        (folder / "keep.skip").touch()
        (folder / "hidden.skip").touch()
        (root / ".git/info/exclude").write_text("hidden-b\n")
        (root / "hidden-b").touch()
        cmd = ["diff", "task-a", "--json"]
        summary = json.loads(self.cli(*cmd))
        rows = json.loads(self.cli(*cmd, "--view", "files", "--repo-id", summary["repos"][0]["repo_id"],
                                   "--snapshot", summary["snapshot"]))["files"]
        self.assertEqual({r["path"] for r in rows}, {"folder-a/.gitignore", "folder-a/keep.skip"})

    def test_new_ignore_revokes_cached_patch_and_file_page(self):
        root = self.repo(self.scratch() / "repo-a", first=False)
        (root / "file-a").write_text("first\nsecond\n")
        s = self.query()
        opts = dict(snapshot=s["snapshot"], repo_id=s["repos"][0]["repo_id"])
        files = self.query(view="files", **opts)["files"]
        patch = dict(view="patch", file_id=files[0]["parts"][0]["file_id"], limit=1, **opts)
        cursor = self.query(**patch)["next_cursor"]
        self.assertTrue(cursor)
        (root / ".gitignore").write_text("file-a\n")
        with self.assertRaisesRegex(ValueError, "stale_snapshot"):
            self.query(cursor=cursor, **patch)
        with self.assertRaisesRegex(ValueError, "stale_snapshot"):
            self.query(view="files", **opts)

    def test_zero_folder_here_dispatch_writes_relative_to_granted_directory(self):
        from fakes import make_ctx
        from pmlib.workers.service import DispatchRequest, Workers
        ctx = make_ctx(self.base)
        ctx.pane = "hc:terminal-a"
        result = Workers(ctx).dispatch(DispatchRequest(title="task-b", repo="project-a", here=True,
                                                       async_=True, ask="edit"))
        task = self.store.task(result.task_id)
        cwd = Path(ctx.hc.get_raw(result.pane)["cwd"])
        self.assertEqual(cwd, Path(task["in_place"]))
        self.assertEqual(cwd, Path(task["diff_workspace"]["root"]))
        self.repo(cwd / "repo-a", first=False)
        (cwd / "repo-a/new-a").touch()
        summary = self.projects.change("project-a", result.task_id, format="task-diff-v1")
        self.assertEqual(summary["repos"][0]["counts"]["untracked"], 1)

    def test_legacy_linked_checkout_recovers_only_bound_writes(self):
        main = self.repo(self.base / "repo-a")
        linked = self.base / "work-b"
        self.git(main, "worktree", "add", "-b", "branch-b", str(linked))
        (linked / "new-a").touch()
        (linked / "other-a").touch()
        self.reg["folders"] = [dict(path=str(main))]
        self.task.update(worktree=str(linked), repo=str(main), branch="branch-b")
        self.transcript(linked, [("Write", {"file_path": "new-a"}, True)])
        cmd = ["diff", "task-a", "--json"]
        summary = json.loads(self.cli(*cmd))
        card = next(c for c in summary["repos"] if c["branch"] == "branch-b")
        self.assertEqual(card["ownership"], "shared")
        rows = json.loads(self.cli(*cmd, "--view", "files", "--repo-id", card["repo_id"],
                                   "--snapshot", summary["snapshot"]))["files"]
        self.assertEqual([r["path"] for r in rows], ["new-a"])
        other = self.base / "work-c"
        self.git(main, "worktree", "add", "-b", "branch-c", str(other))
        self.cli("update", "task-a", "--worktree", str(other), "--branch", "branch-c")
        reassigned = json.loads(self.cli(*cmd))
        self.assertNotIn("branch-c", {r["branch"] for r in reassigned["repos"]})
        unrelated = self.repo(self.base / "repo-c")
        self.task["worktree"] = str(unrelated)
        self.save()
        summary = json.loads(self.cli(*cmd))
        self.assertEqual({r["alias"] for r in summary["repos"]}, {"repo-a"})
        self.assertTrue(summary["warnings"])

    def test_deleted_untracked_file_page_returns_structured_error(self):
        root = self.repo(self.scratch() / "repo-a", first=False)
        target = root / "file-a"
        target.write_text("text")
        s = self.query()
        target.unlink()
        error = json.loads(self.cli("diff", "task-a", "--json", "--view", "files", "--snapshot", s["snapshot"],
                                    "--repo-id", s["repos"][0]["repo_id"], ok=False))
        self.assertEqual(error, {"schema": "task-diff/v1", "error": {"code": "stale_snapshot", "retryable": True}})

    def test_large_index_keeps_paginated_prefix_and_patch(self):
        root = self.repo(self.scratch() / "repo-a", first=False)
        for n in range(2001):
            (root / f"file-{n:04}").write_text("text")
        s = self.query()
        card, = s["repos"]
        self.assertEqual(card["files"], 2000)
        self.assertEqual(card["counts"]["untracked"], 2000)
        self.assertTrue(card["truncated"])
        self.assertFalse(card["stats_complete"])
        self.assertIn("index_limit", [w["code"] for w in s["warnings"]])
        opts = dict(snapshot=s["snapshot"], repo_id=card["repo_id"])
        cursor, paths = None, []
        while True:
            page = self.query(view="files", cursor=cursor, **opts)
            self.assertTrue(page["truncated"])
            paths.extend(r["path"] for r in page["files"])
            cursor = page["next_cursor"]
            if not cursor:
                break
        self.assertEqual(paths, [f"file-{n:04}" for n in range(2000)])
        part = page["files"][-1]["parts"][0]
        self.assertEqual(self.query(view="patch", file_id=part["file_id"], **opts)["lines"][0]["text"], "text")

    def test_split_index_keeps_both_working_stages(self):
        root = self.repo(self.scratch() / "repo-a")
        (root / "file-a").write_text("staged\n")
        self.git(root, "add", "file-a")
        self.git(root, "update-index", "--split-index")
        (root / "file-a").write_text("unstaged\n")
        index = (root / ".git/index").read_bytes()
        shared = next((root / ".git").glob("sharedindex.*"))
        shared_before = shared.read_bytes(), shared.stat().st_mtime_ns
        s = self.query()
        card, = s["repos"]
        self.assertEqual(card["counts"]["working"], 1)
        opts = dict(snapshot=s["snapshot"], repo_id=card["repo_id"])
        row, = self.query(view="files", **opts)["files"]
        self.assertEqual([p["stage"] for p in row["parts"]], ["staged", "unstaged"])
        for part in row["parts"]:
            patch = self.query(view="patch", file_id=part["file_id"], **opts)
            self.assertIn(part["stage"], [line["text"] for line in patch["lines"] if line["kind"] == "add"])
        self.assertEqual((root / ".git/index").read_bytes(), index)
        self.assertEqual((shared.read_bytes(), shared.stat().st_mtime_ns), shared_before)

    def test_empty_checkout_and_plain_touch_summary(self):
        plain = self.base / "work-a"
        root = self.repo(plain / "repo-a", first=False)
        self.reg["folders"] = [dict(path=str(plain)), dict(path=str(root))]
        self.transcript(plain, [("Write", {"file_path": "notes-a"}, True)])
        summary = json.loads(self.cli("diff", "task-a", "--json"))
        self.assertEqual(summary["repos"][0]["files"], 0)
        self.assertEqual(summary["touched"][0]["path"], "notes-a")
        self.assertEqual(summary["state"], "ok")

    def test_legacy_string_session_and_prior_sessions_on_sibling_tasks(self):
        root = self.repo(self.base / "repo-a")
        wt = self.base / "wt-a"
        self.git(root, "worktree", "add", "-b", "branch-b", str(wt))
        self.reg["folders"] = [dict(path=str(root), alias="repo-a")]
        self.task.update(repo=str(root), worktree=str(wt), base="branch-a", branch="branch-b")
        snap = dispatch_snapshot({"diff_epoch": 1}, self.reg, wt, "new_worktree", [])
        bind_dispatch(self.task, snap)
        (wt / "file-a").write_text("updated\n")
        self.git(wt, "add", "file-a")
        self.git(wt, "commit", "-qm", "update file-a")
        self.save()
        # Sibling tasks with legacy str session (TUI name) and varied prior_sessions shapes.
        siblings = [
            {"id": "task-legacy-1", "title": "legacy", "project": "project-a", "project_slug": "project-a",
             "status": "done", "session": "main", "prior_sessions": "prior-bare-str"},
            {"id": "task-legacy-2", "title": "legacy-2", "project": "project-a", "project_slug": "project-a",
             "status": "done", "session": "default", "prior_sessions": [{"id": "prior-dict-id"}, "prior-list-id", None, 42]},
            {"id": "task-legacy-3", "title": "legacy-3", "project": "project-a", "project_slug": "project-a",
             "status": "done", "session": 123, "prior_sessions": {"unexpected": True}},
        ]
        for sibling in siblings:
            (self.state / "tasks" / (sibling["id"] + ".json")).write_text(json.dumps(sibling))

        summary = json.loads(self.cli("project", "change", "project-a", "task-a", "--format", "task-diff-v1"))
        self.assertEqual(summary["state"], "ok")
        card = next(c for c in summary["repos"] if c["branch"] == "branch-b")
        self.assertEqual(card["counts"]["committed"], 1)
        files = json.loads(self.cli("project", "change", "project-a", "task-a", "--format", "task-diff-v1",
                                    "--view", "files", "--snapshot", summary["snapshot"],
                                    "--repo-id", card["repo_id"]))["files"]
        self.assertEqual([f["path"] for f in files], ["file-a"])

        # A dict prior_sessions entry on a sibling still excludes that session ID from transcript binding.
        plain = self.base / "work-shared"
        shared = self.repo(plain / "repo-s")
        self.reg["folders"] = [dict(path=str(plain))]
        (shared / "shared-a").write_text("edited\n")
        self.task = {"id": "task-a", "title": "task-a", "project_slug": "project-a", "repo": "",
                     "project": "project-a", "status": "in_progress", "owner": "pm"}
        self.transcript(plain, [("Write", {"file_path": "repo-s/shared-a"}, True)])
        (self.state / "tasks" / "task-claimer.json").write_text(json.dumps({
            "id": "task-claimer", "title": "claimer", "project": "project-a", "project_slug": "project-a",
            "status": "done", "prior_sessions": [{"id": "session-a"}],
        }))
        claimed = json.loads(self.cli("diff", "task-a", "--json"))
        self.assertIn("evidence_partial", [w["code"] for w in claimed["warnings"]])

    def test_target_task_string_fields_do_not_crash_diff(self):
        plain = self.base / "work-b"
        root = self.repo(plain / "repo-a")
        (root / "file-a").write_text("changed\n")
        self.reg["folders"] = [dict(path=str(plain), alias="work-b")]
        self.task.update(
            session="main",
            prior_sessions="old-session",
            worker="claude",
            diff_workspace=str(plain),
            endpoint="hc:t1",
            repos=[str(root), {"node": "local", "epoch": 1}, "not-a-path", 99],
        )
        self.save()
        summary = json.loads(self.cli("project", "change", "project-a", "task-a", "--format", "task-diff-v1"))
        self.assertIn(summary["state"], ("ok", "partial"))
        self.assertTrue(any(c["alias"] == "repo-a" for c in summary["repos"]))

        # Bare string repos is also accepted defensively without AttributeError.
        self.task["repos"] = str(root)
        self.save()
        summary_str = json.loads(self.cli("project", "change", "project-a", "task-a", "--format", "task-diff-v1"))
        self.assertTrue(any(c["alias"] == "repo-a" for c in summary_str["repos"]))

    def test_evidence_tolerates_string_message_metadata_and_worker(self):
        plain = self.base / "work-c"
        root = self.repo(plain / "repo-a")
        (root / "new-a").write_text("written\n")
        self.reg["folders"] = [dict(path=str(plain))]
        self.task["worker"] = "claude"
        self.transcript(plain, [("Write", {"file_path": "repo-a/new-a"}, True)])
        tpath = Path(self.task["session"]["path"])
        extra = json.dumps({"sessionId": "session-a", "cwd": str(plain), "type": "assistant", "message": "plain-str"}) + "\n"
        tpath.write_text(extra + tpath.read_text())
        summary = json.loads(self.cli("diff", "task-a", "--json"))
        card = next(c for c in summary["repos"] if c["alias"] == "repo-a")
        self.assertEqual(card["unconfirmed"], 1)

    def test_caller_task_resolution_ignores_legacy_string_session(self):
        from pmlib.caller import Caller
        from pmlib.context import Context

        self.task["session"] = {"kind": "claude", "id": "sid-active-1"}
        self.save()
        (self.state / "tasks" / "task-legacy.json").write_text(json.dumps({
            "id": "task-legacy", "title": "legacy", "project": "project-a", "project_slug": "project-a",
            "status": "in_progress", "session": "main",
        }))
        ctx = Context.from_env(env={**self.env, "CLAUDE_CODE_SESSION_ID": "sid-active-1"})
        resolved = Caller(ctx).own_task
        self.assertIsNotNone(resolved)
        self.assertEqual(resolved["id"], "task-a")
