"""A worker's brief stays small: the memories related to its task (at most 10, at most 2000 characters, pitfalls
competing on equal terms), red lines that follow the kind of work, and no rewrite of MEMORY.md on the way."""
from __future__ import annotations

import argparse
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

SCRIPTS = Path(__file__).resolve().parent.parent / "src"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
TESTS = Path(__file__).resolve().parent
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))

from fakes import FakeClock, FakeHc, make_ctx  # noqa: E402
from pmlib import cli  # noqa: E402
from pmlib.commands import dispatch as dispatch_cmd, memory as memory_cmds  # noqa: E402
from pmlib.context import StdOutput  # noqa: E402
from pmlib.gitrepo import GitRepo  # noqa: E402
from pmlib.ledger.ledger import Ledger  # noqa: E402
from pmlib.memory.layer import BRIEF_MEMORY_CHARS, BRIEF_MEMORY_LIMIT, MemoryLayer, memory_text  # noqa: E402
from pmlib.workers import brief as workers_brief  # noqa: E402
from pmlib.workers.dispatch import BRIEF_MODES, assemble_thin_brief_for, brief_rules_for  # noqa: E402

AUTH = "overrides the matching line"
AUTH_ZH = "以授权为准"


def tokens(text: str) -> int:
    """A rough token estimate: 4 bytes of UTF-8 a token (Chinese runs about 3 bytes a character)."""
    return len(text.encode()) // 4


class BigStore(unittest.TestCase):
    """A project with ~500 memories, as a long-lived one has: 100 decisions, 400 pitfalls, 30 personal rules."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.clock = FakeClock("2026-12-05 09:00:00")
        self.ctx = make_ctx(self.base, pane="", hc=FakeHc(clock=self.clock), clock=self.clock, out=StdOutput())
        repo = self.base / "repos" / "proj"
        repo.mkdir(parents=True)
        self.repo = self.ctx.git.project_root(repo)
        self.layer = MemoryLayer(self.ctx, self.repo)
        self.write_store()

    def put(self, folder: Path, name: str, kind: str, desc: str, body: str = "", modified: str = "2026-11-01",
            **extra):
        folder.mkdir(parents=True, exist_ok=True)
        m = {"name": name, "description": desc, "type": kind, "modified": modified, "body": body, **extra}
        if kind == "pitfall":
            m["topic"] = "pitfalls"
        (folder / f"{name}.md").write_text(memory_text(m))

    def write_store(self):
        proj = self.ctx.home.memory_dir(self.repo)
        mine = self.ctx.home.memory_dir(None)
        filler = "界面与架构的长期约定，" * 9
        for i in range(100):  # decisions come first in topic order and, long, fill Claude Code's 25 KB index cap
            self.put(proj, f"decision-{i:03d}", "project", f"{filler} 第 {i} 条：看板与线程面板的规则 layout rule {i}",
                     modified=f"2026-11-{(i % 28) + 1:02d}")
        for i in range(399):
            self.put(proj, f"pitfall-{i:03d}", "pitfall",
                     f"generic pitfall {i}: module alpha{i} needs flag beta{i} before gamma{i}",
                     modified="2026-10-01")
        # The one this task needs: old, by a worker, last in topic order, and found by the words of the task.
        self.put(proj, "hc-terminal-name-32", "pitfall",
                 "hc terminal names are at most 32 characters: a longer --name makes dispatch fail at spawn",
                 body="Seen when a dispatch label was 40 characters long.", modified="2026-09-01")
        for i in range(30):
            self.put(mine, f"feedback-{i:02d}", "feedback", f"personal working rule {i} about replies and reviews")
        # Files the person's own agent wrote without `by`: rebuilding an index would rewrite them.
        self.put(proj, "native-no-by", "reference", "where the staging dashboards live")
        self.index = self.ctx.home.memory_dir(self.repo) / "MEMORY.md"
        self.index.write_text("hand-kept index, not rebuilt by a dispatch\n")
        self.files_before = {p: p.read_bytes() for p in self.ctx.home.memory_dir(self.repo).glob("*.md")}

    QUERY = ("Fix dispatch failing at spawn when the terminal --name is too long; hc terminal names; "
             "files: pmlib/workers/dispatch.py, pmlib/terminals/tabs.py")

    def test_injection_is_at_most_ten_entries_and_2000_characters_on_a_big_store(self):
        for lang in ("en", "zh"):
            ctx = make_ctx(self.base, pane="", clock=self.clock, out=StdOutput(), config={"lang": lang})
            layer = MemoryLayer(ctx, self.repo)
            for query in (self.QUERY, "", "看板 线程 规则 layout rule", "x" * 5000, "generic pitfall module flag"):
                part = layer.memory_part(query)
                self.assertLessEqual(len(part.strip("\n")), BRIEF_MEMORY_CHARS, (lang, query[:40]))
                entries = [line for line in part.splitlines() if line.startswith("- ")]
                self.assertLessEqual(len(entries), BRIEF_MEMORY_LIMIT)
                self.assertIn("recall <", part)
        self.assertEqual(BRIEF_MEMORY_LIMIT, 10)
        self.assertEqual(BRIEF_MEMORY_CHARS, 2000)

    def test_a_relevant_pitfall_is_no_longer_pushed_out_by_topic_order(self):
        old = self.layer.memory_block(worker=True)  # the full index: decisions first, pitfalls cut by the cap
        self.assertNotIn("hc-terminal-name-32", old)
        self.assertIn("older ones are not listed", old)
        self.index.write_text("hand-kept index, not rebuilt by a dispatch\n")  # memory_block rebuilt it
        new = self.layer.memory_part(self.QUERY)
        first = [line for line in new.splitlines() if line.startswith("- ")][0]
        self.assertTrue(first.startswith("- hc-terminal-name-32 — "), new)
        self.assertIn("(pitfall)", first)

    def test_brief_size_and_estimated_tokens_drop_sharply(self):
        task_id = "proj-long-name"
        Ledger(self.ctx).save({"id": task_id, "title": "Fix hc terminal --name too long", "project": "proj",
                               "repo": self.repo, "status": "in_progress", "owner": "pm", "base": "main",
                               "created": self.clock.now(), "log": []})
        brief = f"[Task: long names]\n\nWhat the user asked (verbatim):\n{self.QUERY}\n"
        sent = workers_brief.keep_sent_for(self.ctx, task_id, brief).read_text()
        old_memory = self.layer.memory_block(worker=True)
        new_memory = sent[sent.index("## Memory"):]
        self.assertGreater(len(old_memory), 15_000)  # what every brief carried
        self.assertLess(len(new_memory), len(old_memory) * 0.15)
        self.assertLess(tokens(sent), tokens(old_memory) * 0.3)
        self.assertIn("hc-terminal-name-32", sent)

    def test_dispatch_does_not_rewrite_memory_md_or_the_memory_files(self):
        task_id = "proj-x"
        Ledger(self.ctx).save({"id": task_id, "title": "x", "project": "proj", "repo": self.repo,
                               "status": "in_progress", "owner": "pm", "base": "main", "created": self.clock.now(),
                               "log": []})
        workers_brief.keep_sent_for(self.ctx, task_id, self.QUERY)
        self.layer.memory_part("anything at all")
        self.assertEqual(self.index.read_text(), "hand-kept index, not rebuilt by a dispatch\n")
        after = {p: p.read_bytes() for p in self.ctx.home.memory_dir(self.repo).glob("*.md")}
        self.assertEqual(after, self.files_before)  # `by` was not filled in on native-no-by either
        personal_index = self.ctx.home.memory_dir(None) / "MEMORY.md"
        self.assertFalse(personal_index.exists())
        # The PM's own view still rebuilds and lists everything it always did.
        self.assertIn("- [decision-", self.layer.memory_block())

    def test_recall_keyword_falls_back_to_a_search(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            memory_cmds.cmd_recall(argparse.Namespace(repo=self.repo, name="terminal", search=None, personal=False,
                                                      type=None, topic=None), ctx=self.ctx)
        self.assertIn("hc-terminal-name-32", out.getvalue())
        out = io.StringIO()
        with contextlib.redirect_stdout(out):  # a name still reads that memory in full
            memory_cmds.cmd_recall(argparse.Namespace(repo=self.repo, name="hc-terminal-name-32", search=None,
                                                      personal=False, type=None, topic=None), ctx=self.ctx)
        self.assertIn("Seen when a dispatch label", out.getvalue())
        with self.assertRaises(SystemExit):
            memory_cmds.cmd_recall(argparse.Namespace(repo=self.repo, name="zzz-nowhere", search=None,
                                                      personal=False, type=None, topic=None), ctx=self.ctx)


class Query(unittest.TestCase):
    def test_the_query_leaves_out_rules_red_lines_and_conversation_pointers(self):
        ctx = make_ctx(Path(tempfile.mkdtemp()), config={"lang": "en"})
        brief = "\n".join([
            "[Task: x]", "What the user asked (verbatim):", "fix the kanban drawer",
            "Recent conversation pointers (c.jsonl):",
            "- [seq #3 / 2026-12-01 10:00:00] User: deploy the iphone build",
            "PM note:", "only pmlib/views/board.py", "",
            brief_rules_for(ctx, mode="deploy"),
        ])
        q = workers_brief.brief_query("Kanban drawer", brief)
        self.assertIn("kanban drawer", q)
        self.assertIn("pmlib/views/board.py", q)
        self.assertNotIn("iphone", q)
        self.assertNotIn("Advisor", q)
        self.assertNotIn("Red lines", q)


class RedLines(unittest.TestCase):
    def setUp(self):
        self.en = make_ctx(Path(tempfile.mkdtemp()), config={"lang": "en"})
        self.zh = make_ctx(Path(tempfile.mkdtemp()), config={"lang": "zh"})

    def test_every_mode_lets_an_explicit_permission_win(self):
        for mode in BRIEF_MODES:
            self.assertIn(AUTH, brief_rules_for(self.en, mode=mode))
            self.assertIn(AUTH_ZH, brief_rules_for(self.zh, mode=mode))

    def test_read_only_work_is_not_told_to_commit_or_to_edit(self):
        text = brief_rules_for(self.en, mode="readonly")
        self.assertNotIn("Commits: 1–3", text)
        self.assertNotIn("Advisor", text)
        self.assertIn("No commits except the evidence/report file", text)
        self.assertIn("Read-only", text)
        self.assertNotIn("提交：1–3", brief_rules_for(self.zh, mode="readonly"))

    def test_a_deployment_may_touch_what_it_deploys(self):
        text = brief_rules_for(self.en, mode="deploy")
        self.assertNotIn("Do not touch the user's running apps", text)
        self.assertNotIn("no push, no merge", text)
        self.assertIn("Touch only the apps, services, machines and paths this deployment names", text)
        self.assertNotIn("不碰用户正在运行的应用", brief_rules_for(self.zh, mode="deploy"))

    def test_a_merge_is_not_told_not_to_merge(self):
        text = brief_rules_for(self.en, mode="merge")
        self.assertNotIn("no merge", text.lower())
        self.assertIn("Merge only the branches the request names", text)
        self.assertNotIn("不合并", brief_rules_for(self.zh, mode="merge"))

    def test_code_keeps_the_usual_red_lines(self):
        text = brief_rules_for(self.en)
        self.assertIn("No `git add -A`, no push, no merge.", text)
        self.assertIn("Do not touch the user's running apps or system settings", text)
        self.assertIn("Commits: 1–3", text)

    def test_here_and_no_review_adjust_the_rules(self):
        here = brief_rules_for(self.en, here=True)
        self.assertIn("project's own checkout", here)
        self.assertNotIn("project's own checkout", brief_rules_for(self.en))
        quick = brief_rules_for(self.en, no_review=True)
        self.assertIn("No separate review follows", quick)
        self.assertNotIn("Advisor", quick)
        self.assertIn("Advisor", brief_rules_for(self.en))
        self.assertIn("就地工作", brief_rules_for(self.zh, here=True))

    def test_the_assembled_brief_carries_the_modes_rules_once(self):
        tmp = Path(tempfile.mkdtemp())
        repo = tmp / "repo"
        repo.mkdir()
        for mode in BRIEF_MODES:
            text = assemble_thin_brief_for(self.en, repo=str(repo), title="t", ask="install the build",
                                           note="you may restart the daemon", branch="dev/x", mode=mode, here=True)
            self.assertEqual(text.count("Red lines"), 1, mode)
            self.assertNotIn("{rules}", text)
            self.assertIn("in-place project directory", text)
            self.assertIn("project's own checkout", text)

    def test_dispatch_takes_mode_and_rejects_an_unknown_one(self):
        parser = cli.build_parser()
        self.assertEqual(parser.parse_args(["dispatch", "t", "--ask", "x", "--here", "--mode", "deploy"]).mode,
                         "deploy")
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parser.parse_args(["dispatch", "t", "--ask", "x", "--mode", "yolo"])


class ThinDispatch(unittest.TestCase):
    """`dispatch --ask --mode … --dry-run` end to end: the preview has the mode's red lines."""

    def test_dry_run_preview_follows_mode_and_no_review(self):
        from test_workers_dispatch import make_repo  # the same throwaway git repo the dispatch tests use
        tmp = tempfile.TemporaryDirectory(prefix="pm-brief-slim-")
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        raw = make_repo(root)
        repo = str(raw[0] if isinstance(raw, tuple) else raw)
        clock = FakeClock("2026-12-05 09:00:00")
        ctx = make_ctx(root / "ledger", pane="hc:t1", hc=FakeHc(clock=clock), clock=clock, out=StdOutput())
        ctx.git = GitRepo(worktree_base=root / "worktrees")
        a = cli.build_parser().parse_args([
            "dispatch", "Audit the brief", "--repo", repo, "--branch", "dev/audit", "--ask", "audit the brief",
            "--mode", "readonly", "--no-review", "--dry-run",
        ])
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            dispatch_cmd.cmd_dispatch(a, ctx=ctx)
        preview = json.loads(out.getvalue())["brief_preview"]
        self.assertIn("Read-only", preview)
        self.assertIn("No separate review follows", preview)
        self.assertNotIn("Commits: 1–3", preview)


def _dispatch_ctx(test, lang="en"):
    """A PM context in hc:t1 over a throwaway git repo, as the dispatch tests use."""
    from test_workers_dispatch import make_repo
    tmp = tempfile.TemporaryDirectory(prefix="pm-brief-slim-")
    test.addCleanup(tmp.cleanup)
    root = Path(tmp.name).resolve()
    raw = make_repo(root)
    repo = str(raw[0] if isinstance(raw, tuple) else raw)
    clock = FakeClock("2026-12-05 09:00:00")
    ctx = make_ctx(root / "ledger", pane="hc:t1", hc=FakeHc(clock=clock), clock=clock, out=StdOutput(),
                   config={"lang": lang})
    ctx.git = GitRepo(worktree_base=root / "worktrees")
    return ctx, repo, root


def _run_dispatch(ctx, argv):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        dispatch_cmd.cmd_dispatch(cli.build_parser().parse_args(["dispatch", *argv]), ctx=ctx)
    return out.getvalue().strip().splitlines()[0]


class ReadOnlyReporting(unittest.TestCase):
    """Review #1: a read-only task is not told to report with --commit, and --brief honours --mode too."""

    def test_readonly_thin_dispatch_reports_without_a_commit(self):
        ctx, repo, _ = _dispatch_ctx(self)
        tid = _run_dispatch(ctx, ["Audit", "--repo", repo, "--branch", "dev/audit", "--ask", "audit the cache",
                                  "--mode", "readonly", "--no-review", "--async"])
        self.assertEqual(Ledger(ctx).load(tid).raw.get("brief_mode"), "readonly")
        sent = ctx.home.sent(tid).read_text(encoding="utf-8")
        self.assertIn("Read-only", sent)
        self.assertNotIn("--commit <sha>", sent)
        self.assertIn(f"update {tid} --status review --note", sent)
        self.assertNotIn("Commits: 1–3", sent)

    def test_code_dispatch_still_reports_with_a_commit(self):
        ctx, repo, _ = _dispatch_ctx(self)
        tid = _run_dispatch(ctx, ["Fix", "--repo", repo, "--branch", "dev/fix", "--ask", "fix the cache", "--async"])
        self.assertNotIn("brief_mode", Ledger(ctx).load(tid).raw)
        self.assertIn("--commit <sha>", ctx.home.sent(tid).read_text(encoding="utf-8"))

    def test_a_written_brief_follows_mode(self):
        ctx, repo, root = _dispatch_ctx(self, lang="zh")
        brief = root / "brief.md"
        brief.write_text("[任务：审计缓存]\n\n红线：\n- 不 push。\n\n提交：1–3 个。\n", encoding="utf-8")
        tid = _run_dispatch(ctx, ["审计缓存", "--repo", repo, "--branch", "dev/audit-zh", "--brief", str(brief),
                                  "--mode", "readonly", "--async"])
        self.assertEqual(Ledger(ctx).load(tid).raw.get("brief_mode"), "readonly")
        sent = ctx.home.sent(tid).read_text(encoding="utf-8")
        self.assertIn("dispatch --mode readonly", sent)
        self.assertIn("只读：不改源码", sent)
        self.assertNotIn("--commit <sha>", sent)
        self.assertIn("不带 --commit", sent)


class NodeBriefs(unittest.TestCase):
    """Review #2/#3: self-hosted briefs are capped like local ones; a remote hc worker can recall what its brief
    lists from context.json alone."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.ctx = make_ctx(self.base, pane="", clock=FakeClock("2026-12-05 09:00:00"), out=StdOutput(),
                            config={"lang": "en"})
        repo = self.base / "repos" / "proj"
        repo.mkdir(parents=True)
        self.repo = self.ctx.git.project_root(repo)
        put = BigStore.put
        proj, mine = self.ctx.home.memory_dir(self.repo), self.ctx.home.memory_dir(None)
        for i in range(300):
            put(self, proj, f"note-{i:03d}", "pitfall", f"cache shard {i} needs the warmup flag before eviction")
        put(self, mine, "cache-review-rule", "feedback", "cache changes always get a second reviewer",
            body="PERSONAL_RULE_BODY")
        brief = self.base / "brief.md"
        brief.write_text("[Task: cache]\n\nWhat the user asked (verbatim):\nfix cache eviction warmup; the change gets a second reviewer\n",
                         encoding="utf-8")
        self.task = {"id": "proj-cache", "title": "Fix cache eviction", "project": "proj", "repo": self.repo,
                     "brief": str(brief), "status": "in_progress", "owner": "pm", "base": "main",
                     "remote": {"machine": "box", "terminal": "box/t1", "epoch": 1}}
        Ledger(self.ctx).save(dict(self.task, log=[], created="2026-12-05 09:00"))

    def test_self_hosted_brief_is_capped_and_points_to_the_nodes_recall(self):
        from pmlib.workers.self_hosted import self_hosted_brief
        text = self_hosted_brief(self.ctx, self.task, "fix cache eviction warmup", "node-pm.py")
        mem = text[text.index("## Memory"):]
        self.assertLessEqual(len(mem.strip()), BRIEF_MEMORY_CHARS)
        self.assertLessEqual(sum(1 for x in mem.splitlines() if x.startswith("- ")), BRIEF_MEMORY_LIMIT)
        self.assertIn("node-pm.py recall <keyword>", mem)
        self.assertNotIn("cache-review-rule", mem)  # personal memories reach a node only when shared

    def test_remote_context_carries_what_the_brief_lists_and_recall_reads_it_offline(self):
        from pmlib.workers.remote import worker_context
        workers_brief.keep_sent_for(self.ctx, "proj-cache", Path(self.task["brief"]).read_text(encoding="utf-8"))
        sent = self.ctx.home.sent("proj-cache").read_text(encoding="utf-8")
        listed = [x.split(" — ")[0][2:] for x in sent[sent.index("## Memory"):].splitlines() if x.startswith("- ")]
        self.assertIn("cache-review-rule", listed)
        context = worker_context(self.ctx, self.task)
        names = {m["name"] for m in context["memories"]}
        self.assertTrue(set(listed) <= names, set(listed) - names)
        self.assertEqual(next(m for m in context["memories"] if m["name"] == "cache-review-rule").get("shared"),
                         "personal")
        state = self.base / "node-state"
        state.mkdir()
        (state / "context.json").write_text(json.dumps(context), encoding="utf-8")
        node = make_ctx(self.base / "empty-node-ledger", env={"PM_WORKER_STATE": str(state)})
        for name in listed:
            memory_cmds.cmd_recall(argparse.Namespace(repo=".", name=name, search=None, personal=False,
                                                      type=None, topic=None), ctx=node)
            self.assertIn(f"# {name} (", node.out.stdout)
        self.assertIn("PERSONAL_RULE_BODY", node.out.stdout)

    def test_escalation_quoting_a_brief_with_memory_adds_no_second_block(self):
        from pmlib.agents.profiles import WorkerSpec
        from pmlib.workers.escalate import escalation_brief_for
        from pmlib.memory.layer import has_memory_block
        workers_brief.keep_sent_for(self.ctx, "proj-cache", "fix cache eviction warmup")
        task = dict(Ledger(self.ctx).load("proj-cache").raw, branch="dev/cache")
        text = escalation_brief_for(self.ctx, task, WorkerSpec(profile="hard", kind="claude"), "/wt", "two reviews")
        self.assertTrue(has_memory_block(text))
        self.assertEqual(text.count("## Memory"), 1)


class RecallScope(unittest.TestCase):
    """Review #4: recall finds a project's memories by its unique slug, never by a folder that shares its name;
    --personal searches only the person's."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name).resolve()
        self.ctx = make_ctx(self.base / "ledger", pane="", out=StdOutput(), config={"lang": "en"})
        self.linked = self.base / "a" / "shared"   # project "shared" links this folder
        self.other = self.base / "b" / "shared"    # project "bee" links this one: same folder name
        self.loose = self.base / "c" / "shared"    # linked to no project
        for d in (self.linked, self.other, self.loose):
            d.mkdir(parents=True)
        regs = self.ctx.home.registrations
        regs.mkdir(parents=True, exist_ok=True)
        for slug, folder in (("shared", self.linked), ("bee", self.other)):
            (regs / f"{slug}.json").write_text(json.dumps({
                "project": slug, "slug": slug, "repo": str(folder),
                "folders": [{"alias": slug, "path": str(folder)}]}))
        put = BigStore.put
        put(self, self.ctx.home.project("shared").memory, "shared-secret", "project", "alpha rule",
            body="SHARED_BODY")
        put(self, self.ctx.home.project("bee").memory, "bee-note", "project", "bee rule", body="BEE_BODY")
        put(self, self.ctx.home.memory_dir(None), "my-rule", "feedback", "personal rule", body="MY_BODY")

    def recall(self, repo, name, personal=False):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            memory_cmds.cmd_recall(argparse.Namespace(repo=str(repo), name=name, search=None, personal=personal,
                                                      type=None, topic=None), ctx=self.ctx)
        return out.getvalue()

    def test_a_folder_named_like_another_project_never_reads_it(self):
        self.assertIn("SHARED_BODY", self.recall(self.linked, "shared-secret"))
        self.assertIn("BEE_BODY", self.recall(self.other, "bee-note"))
        for repo in (self.other, self.loose):
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit):
                self.recall(repo, "shared-secret")
            self.assertNotIn("shared-secret", self.recall(repo, "rule"))
        self.assertIn("MY_BODY", self.recall(self.loose, "my-rule"))

    def test_personal_keyword_fallback_searches_only_the_persons(self):
        hits = self.recall(self.linked, "rule", personal=True)
        self.assertIn("my-rule", hits)
        self.assertNotIn("shared-secret", hits)
        self.assertIn("shared-secret", self.recall(self.linked, "rule"))


class Terms(unittest.TestCase):
    """Review #5: two-letter technical words count; a template's own words never do."""

    def test_two_letter_technical_words_are_kept_and_glue_is_not(self):
        from pmlib.memory.layer import _terms
        got = _terms("Go ws to db IP in the UI of pm.py")
        self.assertTrue({"go", "ws", "db", "ip", "ui"} <= got, got)
        self.assertFalse({"to", "in", "of", "the", "py"} & got)

    def test_the_query_has_only_the_title_and_the_briefs_own_words(self):
        ctx = make_ctx(Path(tempfile.mkdtemp()), config={"lang": "en"})
        repo = Path(tempfile.mkdtemp())
        brief = assemble_thin_brief_for(ctx, repo=str(repo), title="Fix ws reconnect", ask="the ws drops on db restart",
                                        note="look at net/ws_client.go", branch="dev/zeta-quux", base="main")
        from pmlib.memory.layer import _terms
        words = _terms(workers_brief.brief_query("Fix ws reconnect", brief))
        self.assertTrue({"ws", "db", "restart", "drops", "net", "client", "go", "reconnect"} <= words, words)
        for boiler in ("branch", "worktree", "verbatim", "attachments", "dispatch", "zeta", "quux", "none", "note",
                       "conversation", "pointers", "investigate", "commits", "evidence"):
            self.assertNotIn(boiler, words)
        zh = make_ctx(Path(tempfile.mkdtemp()), config={"lang": "zh"})
        brief = assemble_thin_brief_for(zh, repo=str(repo), title="修 ws", ask="看板卡顿", branch="dev/zeta", base="main")
        words = _terms(workers_brief.brief_query("修 ws", brief))
        self.assertIn("看板", words)
        for boiler in ("工作", "分支", "原话", "附件", "补充", "zeta"):
            self.assertNotIn(boiler, words)


if __name__ == "__main__":
    unittest.main()
