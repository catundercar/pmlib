"""`Reviews(ctx)` service: start a read-only reviewer thread, plan sync on review start/done, auto-review gating and
the auto-review launch. Zero globals, zero `sys.exit`, zero `print`. Layer 3."""
from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Callable, Sequence

from ..agents.profiles import WorkerSpec, fable_fallback, fallback_said, review_models, worker_record
from ..caller import Caller
from ..context import Context
from ..errors import PmError, Refused
from ..events.deliver import review_verdict
from ..events.stalls import StallWatcher
from ..ledger.ledger import Change, Ledger
from ..ledger.plan import auto_review_max_rounds, has_pending_review_step, step_anchor
from ..ledger.question import QUESTION_FIELDS
from ..ledger.task import Task
from ..messaging.principal import Principal
from ..memory.layer import MemoryLayer
from ..osutil import Options, clip, file_text, slugify
from ..project.diff_policy import inspect_branch_diff
from ..project.flywheel import format_path_hints, match_path_hints
from ..project.project import ProjectRegistry
from ..secrets.scan import scan_text
from ..store import StoreError, project_folders, valid_task_id
from ..terminals.tabs import bug_of, hc_name, new_tabs, not_renamed, tab_short, tab_title, tabs_cfg, task_bug
from ..workers.send import send_tui_operation
from ..workers.brief import task_query
from ..workers.dispatch import review_placement_for
from ..workers.escalate import review_reports, task_workspace_for, tui_prompt_for, tui_tab_agent_for
from ..workers.lifecycle import end_worker_for, live_worker_for
from ..workers.self_hosted import is_offsite_task, offsite_workspace_for
from ..workers.send import send_when_ready_for
from ..workers.service import Workers
from ..workers.sessions import clear_task_session_for
from .land import verify_commands_for


class ReviewRequest(Options):
    """Typed input for `Reviews.start` (the `pm.py review` flags)."""

    required = ('id',)

    id: str = ""
    name: str | None = None
    kind: str | None = None
    model: str | None = None
    effort: str | None = None
    tab: str | None = None
    bug: str | None = None
    codex_profile: str | None = None
    full: bool = False
    dry_run: bool = False
    async_: bool = False
    wait: bool = False

    @classmethod
    def from_args(cls, a: Any) -> ReviewRequest:
        return cls(
            id=a.id,
            name=getattr(a, "name", None),
            kind=getattr(a, "kind", None),
            model=getattr(a, "model", None),
            effort=getattr(a, "effort", None),
            tab=getattr(a, "tab", None),
            bug=getattr(a, "bug", None),
            codex_profile=getattr(a, "codex_profile", None),
            full=bool(getattr(a, "full", False)),
            dry_run=bool(getattr(a, "dry_run", False)),
            async_=bool(getattr(a, "async_", False)),
            wait=bool(getattr(a, "wait", False)),
        )


@dataclass(repr=False, eq=False)
class ReviewStarted:
    """What `Reviews.start` did: stdout lines, stderr lines (in the order they arose) and, for --dry-run, the plan."""

    review_id: str = ""
    lines: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    plan: dict[str, Any] | None = None
    said: list[tuple[str, str]] = field(default_factory=list)  # ("out"|"err", text) in order


class ReviewFailed(PmError):
    """`Reviews.start` stopped: the message, plus what it had said before it stopped (for the auto-review reason)."""

    def __init__(self, message: str, said: Sequence[tuple[str, str]] = (), *, code: int | None = None,
                 stream: str | None = None) -> None:
        super().__init__(message, code=code, stream=stream)
        self.said = list(said)


class Reviews:
    """Layer 3 service owning review threads (`pm.py review`), plan-driven auto-review and the reviewer's plan sync."""

    def __init__(self, ctx: Context) -> None:
        self.ctx = ctx
        self._ledger = Ledger(ctx)
        self._projects = ProjectRegistry(ctx)

    @property
    def _caller(self) -> Caller:
        return self.ctx.caller if self.ctx.caller is not None else Caller(self.ctx)

    def _tr(self, en: str, zh: str) -> str:
        return self.ctx.config.tr(en, zh)

    # --- plan sync ---

    def sync_on_start(self, task_id: str) -> None:
        """When a review starts for task_id, mark any doing work step done and the review step doing."""
        def _mark(cur: Task | None, _ch: Change) -> dict[str, Any] | None:
            raw = cur.raw if cur is not None else None
            plan = raw.get("plan") if isinstance(raw, dict) else None
            if not isinstance(plan, list) or not plan:
                return None
            changed = False
            for s in plan:
                if isinstance(s, dict) and s.get("state") == "doing" and step_anchor(s) not in ("review", "merge"):
                    s["state"] = "done"
                    changed = True
            for s in plan:
                if isinstance(s, dict) and step_anchor(s) == "review" and s.get("state") != "done":
                    if s.get("state") != "doing":
                        s["state"] = "doing"
                        changed = True
                    break
            return raw if changed else None

        with contextlib.suppress(Exception):
            self._ledger.change(task_id, _mark, board=False)

    def sync_on_done(
        self,
        parent_id: str,
        review_id: str,
        review_note: str,
        *,
        passed: bool,
        soft_pass: bool = False,
    ) -> None:
        """Update the parent task's outer @review step and auto_review metadata silently when its reviewer finishes."""
        if not parent_id or not valid_task_id(parent_id) or not self.ctx.home.task(parent_id).is_file():
            return

        def _finish(cur: Task | None, ch: Change) -> dict[str, Any] | None:
            raw = cur.raw if cur is not None else None
            if not isinstance(raw, dict):
                return None
            changed = False
            plan = raw.get("plan")
            if passed and isinstance(plan, list):
                for state_target in ("doing", "todo"):
                    idx = next(
                        (i for i, s in enumerate(plan)
                         if isinstance(s, dict) and step_anchor(s) == "review" and s.get("state") == state_target),
                        None,
                    )
                    if idx is not None:
                        plan[idx]["state"] = "done"
                        changed = True
                        break
            ar = raw.get("auto_review")
            had_auto = isinstance(ar, dict) and ar.get("status") in ("starting", "running")
            if had_auto:
                ar["status"] = "passed" if passed else ("soft_pass" if soft_pass else "blockers")
                ar["finished_at"] = self.ctx.clock.now()
                ar["verdict"] = clip(review_note, 400)
                changed = True
            if changed:
                summary = clip(" ".join(review_note.split()), 300)
                if passed:
                    msg = self._tr(f"review passed ({review_id}): {summary}", f"审查通过（{review_id}）：{summary}")
                elif soft_pass:
                    msg = self._tr(
                        f"review passed with nits ({review_id}): {summary}",
                        f"审查无硬阻塞（有小修建议）（{review_id}）：{summary}",
                    )
                else:
                    msg = self._tr(
                        f"review found blockers ({review_id}): {summary}",
                        f"审查发现问题（{review_id}）：{summary}",
                    )
                ch.note_on(raw, msg, source="reviewer", wake=False)
            wt = raw.get("worktree") or (
                self.ctx.git.checkout_of(raw["repo"], raw["branch"]) if raw.get("repo") and raw.get("branch") else ""
            )
            if wt and Path(wt).is_dir():
                head_sha = self.ctx.git.rev_parse(wt, "HEAD^{commit}", quiet=True)
                if head_sha and head_sha != raw.get("last_reviewed_commit"):
                    raw["last_reviewed_commit"] = head_sha
                    changed = True
            return raw if changed else None

        with contextlib.suppress(Exception):
            self._ledger.change(parent_id, _finish, board=False)

    # --- auto-review gating ---

    def prev_review_failed(self, task_id: str) -> bool:
        """Whether the previous review thread for task_id finished with blockers (not passed, not retired)."""
        path = self.ctx.home.task(f"{task_id}-review")
        if not path.is_file():
            return False
        try:
            old = json.loads(path.read_text())
        except (OSError, ValueError):
            return False
        if not isinstance(old, dict) or old.get("review_of") != task_id or old.get("retired") or old.get("status") == "in_progress":
            return False
        reports = review_reports(old)
        return bool(reports and review_verdict(reports[-1][1]) == "blockers")

    def should_auto_review(self, task: dict[str, Any], commit: str | None, changes: Sequence[str]) -> tuple[bool, str, str]:
        """Decide whether a worker's report should trigger plan-driven auto-review: `(should_run, resolved_sha,
        skip_reason)`."""
        if not commit or task.get("review_of") or self._caller.is_pm_caller(task):
            return False, "", ""
        if task.get("status") != "review":
            return False, "", ""
        if task.get("no_review") or not has_pending_review_step(task):
            return False, "", ""
        branch, repo = task.get("branch"), task.get("repo")
        worktree = task.get("worktree") or (self.ctx.git.checkout_of(repo, branch) if repo and branch else "")
        if not branch or not worktree or not Path(worktree).is_dir():
            return False, "", "no worktree"
        resolved = self.ctx.git.run(worktree, "rev-parse", "--verify", f"{commit}^{{commit}}") or commit
        rev_path = self.ctx.home.task(f"{task['id']}-review")
        if rev_path.is_file():
            try:
                old = json.loads(rev_path.read_text())
            except (OSError, ValueError):
                old = {}
            if (isinstance(old, dict) and old.get("review_of") == task["id"] and old.get("status") == "in_progress"
                    and live_worker_for(self.ctx, old)):
                ar = task.get("auto_review") if isinstance(task.get("auto_review"), dict) else {}
                same_commit = resolved == task.get("auto_reviewed_commit") or (
                    ar.get("status") in ("starting", "running") and resolved == ar.get("resolved")
                )
                return False, resolved, ("duplicate running commit" if same_commit else "review already running")
        if not ("status=review" in changes or any(c.startswith("commit=") for c in changes)):
            return False, "", ""
        ahead, _ = self.ctx.git.git_state(worktree, branch, task.get("base") or "main")
        if ahead is not None and ahead <= 0:
            return False, "", "no commits ahead"
        if resolved == task.get("auto_reviewed_commit"):
            return False, resolved, "already reviewed"
        next_rounds = (task.get("rounds") or 0) + (1 if self.prev_review_failed(task["id"]) else 0)
        if next_rounds >= auto_review_max_rounds(self.ctx.config.read()):
            return False, resolved, "round limit reached"
        return True, resolved, ""

    # --- the reviewer ---

    def review_scope(self, task: dict[str, Any], worktree: str | Path, *, full: bool = False) -> tuple[str | None, str | None]:
        """Resolve `(incremental_since_sha, head_sha)` for a review of `task` in `worktree`.

        Returns `(prev_sha, head_sha)` for an incremental re-review when `not full`, a completed review commit
        (`last_reviewed_commit`) exists, differs from `HEAD`, and is still an ancestor of `HEAD`; otherwise returns
        `(None, head_sha)` (full `base...branch` review)."""
        head_sha = self.ctx.git.rev_parse(worktree, "HEAD^{commit}", quiet=True)
        if full or not head_sha:
            return None, head_sha
        prev = task.get("last_reviewed_commit") or ""
        if not prev:
            return None, head_sha
        prev_resolved = self.ctx.git.rev_parse(worktree, f"{prev}^{{commit}}", quiet=True)
        if not prev_resolved or prev_resolved == head_sha:
            return None, head_sha
        if not self.ctx.git.is_ancestor(worktree, prev_resolved, head_sha):
            return None, head_sha
        return prev_resolved, head_sha

    def brief(self, task: dict[str, Any], rid: str, worktree: str | Path, *, since: str | None = None) -> str:
        """The reviewer's brief (`sent/<id>-review.md`, before the memory block)."""
        if getattr(self.ctx, "_legacy", False) and review_brief is not _DEFAULT_REVIEW_BRIEF:
            return review_brief(task, rid, worktree)
        return self._brief_impl(task, rid, worktree, since=since)

    def _touched_paths(self, task: dict[str, Any], worktree: str | Path) -> list[str]:
        """Extract deduplicated repository-relative paths changed on `task`'s branch (read-only)."""
        repo = str(task.get("repo") or "").strip()
        branch = str(task.get("branch") or "").strip()
        base = str(task.get("base") or "").strip()
        if not (repo and branch and base):
            return []
        raw_paths: list[str] = []
        diff = inspect_branch_diff(self.ctx.git, repo, branch, base, worktree=worktree)
        if isinstance(diff, dict):
            raw_paths = [str(p) for p in (diff.get("touched_paths") or ()) if str(p).strip()]
        if not raw_paths:
            target_dir = str(worktree) if worktree and Path(worktree).is_dir() else repo
            resolved_base = self.ctx.git.merge_target(repo, base)
            for span in (f"{resolved_base}...{branch}", f"{resolved_base}...HEAD"):
                out = self.ctx.git.run(target_dir, "-c", "core.quotepath=off", "diff", "--name-only", "-z", span)
                if out:
                    raw_paths = [p for p in out.split("\0") if p.strip()]
                    if raw_paths:
                        break
        return list(dict.fromkeys(raw_paths))

    def _reviewer_path_hints_block(self, task: dict[str, Any], touched_paths: Sequence[str], *, pslug: str) -> str:
        """Render matched reviewer path-hints (<=3 items, <=400 chars total including separators), filtering secrets."""
        if not touched_paths:
            return ""
        repo = str(task.get("repo") or "").strip()
        if pslug:
            hints_path = self.ctx.home.project(pslug).flywheel_hints
        elif repo:
            hints_path = self.ctx.home.project_for(repo).flywheel_hints
        else:
            return ""
        matched = match_path_hints(touched_paths, role="reviewer", hints_path=hints_path, max_items=3, max_chars=398)
        if not matched:
            return ""
        safe_matched = [h for h in matched if not scan_text(str(h.get("text") or ""))]
        if not safe_matched:
            return ""
        formatted = format_path_hints(safe_matched, role="reviewer", max_chars=398, tr=self._tr)
        return f"\n{formatted}\n" if formatted else ""

    def _render_brief(
        self,
        task: dict[str, Any],
        rid: str,
        worktree: str | Path,
        *,
        since: str | None = None,
    ) -> tuple[str, list[str]]:
        """Render the full review brief including path-aware memory lookup and matched path-hints."""
        touched_paths = self._touched_paths(task, worktree)
        base_query = task_query(task)
        if touched_paths:
            path_block = "\n".join(touched_paths)
            query = f"{base_query}\n{path_block}" if base_query else path_block
        else:
            query = base_query
        pslug = self.ctx.store.task_project_slug(task)
        hints_block = self._reviewer_path_hints_block(task, touched_paths, pslug=pslug)
        use_legacy = getattr(self.ctx, "_legacy", False) and review_brief is not _DEFAULT_REVIEW_BRIEF
        if use_legacy:
            body = review_brief(task, rid, worktree) + hints_block
        else:
            body = self._brief_impl(task, rid, worktree, since=since, path_hints_block=hints_block)
        brief_text = body + MemoryLayer(self.ctx, task.get("repo"), slug=pslug or None).memory_part(query)
        return brief_text, touched_paths

    def _brief_impl(
        self,
        task: dict[str, Any],
        rid: str,
        worktree: str | Path,
        *,
        since: str | None = None,
        path_hints_block: str = "",
    ) -> str:
        branch, base = task["branch"], task["base"]
        checks = verify_commands_for(
            self.ctx,
            task["repo"],
            project_slug_val=task.get("project_slug") or None,
            folder_alias=task.get("folder_alias") or None,
        )
        cmd = f"{self.ctx.procs.pm_command()} update {rid} --status done --note"  # done: a review is not work waiting to be merged
        run = "\n".join(f"  - `{c}`" for c in checks or [])
        docs = self.ctx.agents.docs_line()
        ref = self._ledger.task_ref(task)
        if since:
            short_since = self.ctx.git.rev_parse(worktree, since, short=True) or since[:7]
            range_en = (
                f"- Worktree: {worktree}; incremental re-review since last reviewed commit `{short_since}`: "
                f"focus on `git diff {short_since}..HEAD` (`--stat` first, then the new changes; "
                f"check `git diff {base}...{branch}` only if you need broader context)\n"
            )
            range_zh = (
                f"- 工作树：{worktree}；增量复审（上次审过 `{short_since}`）：以 `git diff {short_since}..HEAD` 为主"
                f"（先 `--stat`，再读本轮新增改动；仅在需要上下文时再看 `git diff {base}...{branch}`）\n"
            )
        else:
            range_en = f"- Worktree: {worktree}; range `git diff {base}...{branch}` (`--stat` first, then the source changes)\n"
            range_zh = f"- 工作树：{worktree}；范围 `git diff {base}...{branch}`（先 `--stat`，再读源码改动）\n"
        return self._tr(
            f"Review of task {ref}: {task['title']}\n"
            "Do not create branches or edit production code: read, run the checks, report.\n"
            f"- Brief: {task.get('brief') or '(none recorded)'}\n"
            + range_en
            + "- Handling findings:\n"
            "  - Production code issues: report only, do not edit production code (attach a repro unit test if helpful); "
            "hand back to PM to decide and route to the worker.\n"
            "  - Test issues (unrealistic fakes/doubles, weakened assertions, isolation leaks, missing coverage, etc.): "
            "you may fix the test code directly on this branch, run the checks, commit, and list the test changes in your report "
            "(if only tests were fixed and no production blockers remain, still start your report with `no blockers` and list `[test-fix] <path> — <fix>`).\n"
            "- Checklist:\n"
            "  1. The diff against the brief: flag anything outside it.\n"
            "  2. Red lines: no `git add -A` debris, no secrets, no third-party assets, nothing that touches the user's "
            "running apps or system settings.\n"
            "  3. Correctness: edge cases the worker could not have seen (destructive file operations, compatibility "
            "with old peers, signing, OS-version behaviour). Test a claim in a scratch directory when it is cheap.\n"
            "  4. Visual or UX results: look at the evidence image.\n"
            "  5. Anti-false-positive rule: do not flag potential merge conflicts caused by the base branch moving ahead "
            "as blockers (`pm.py land` detects them under its merge lock and hands exit 4 to the worker to resolve).\n"
            + (path_hints_block.lstrip("\n") if path_hints_block else "")
            + (f"- The project's checks (run them in the worktree; `git status` must stay clean after any test-fix commit):\n{run}\n" if checks
               else "- The project has no verify file: skip the checks.\n")
            + "- Report format (first line selects one of three verdicts):\n"
            "  - Clean pass: `no blockers` (if you committed test fixes, add `[test-fix] <path> — <fix>` on following lines).\n"
            "  - Non-blocking nits (wakes PM, never auto-approved): `no hard blockers (nits)` followed by one item per line.\n"
            "  - Production blockers: `1. [<category>] <path[:line]> — <issue>` per line (`scope|redline|correctness|arch|ui|test`).\n"
            + f"\nReport: `{cmd} \"<verdict per format above>\"`\n"
            "The PM reads only this report. Keep it under 600 characters, in the user's language. Then stop.\n"
            + docs,
            f"审查任务 {ref}：{task['title']}\n"
            "不开新分支、不改生产代码：读代码、跑检查、汇报。\n"
            f"- 任务书：{task.get('brief') or '（未登记）'}\n"
            + range_zh
            + "- 问题处理规则：\n"
            "  - 生产代码问题：只报告、不改生产代码（必要时可附复现单测），交 PM 裁决后退回 worker 修。\n"
            "  - 测试类问题（测试替身失真、断言变弱、隔离泄漏、漏覆盖等）：可直接在本分支修改测试代码、跑通检查并提交，在汇报里列明改了哪些测试"
            "（若仅修了测试且无生产阻塞问题，汇报仍须以「无阻塞」开头，并换行列 `[test-fix] <path> — <点>`）。\n"
            "- 检查清单：\n"
            "  1. 对照任务书看 diff：超出范围的都指出来。\n"
            "  2. 红线：没有 `git add -A` 带进来的杂物、密钥、第三方资源，没有碰用户正在运行的应用或系统设置。\n"
            "  3. 正确性：worker 看不到的边界情况（破坏性的文件操作、与旧版本的兼容、签名、系统版本差异）。"
            "便宜的就在临时目录里试一下。\n"
            "  4. 有界面结果的：看证据图。\n"
            "  5. 反误报规则：不要仅因 base 分支前移可能存在合并冲突而报阻塞（`pm.py land` 合并锁会自动检测并在 exit 4 交 worker 解冲突）。\n"
            + (path_hints_block.lstrip("\n") if path_hints_block else "")
            + (f"- 项目的验证命令（在工作树里跑；如有测试修复提交，跑完 `git status` 仍应干净）：\n{run}\n" if checks
               else "- 项目没有 verify 文件：跳过验证命令。\n")
            + "- 汇报格式（首行按三态规范择一）：\n"
            "  - 纯绿通过：首行写 `无阻塞`（测试直修附 `[test-fix] <path> — <点>`）。\n"
            "  - 非硬阻塞带小修建议（唤醒 PM 裁决，不自动合入）：首行写 `无硬阻塞（有小修建议）`，随后逐行列建议。\n"
            "  - 存在生产阻塞：按 `1. [<category>] <path[:line]> — <问题>` 逐行输出（`scope|redline|correctness|arch|ui|test`）。\n"
            + f"\n汇报：`{cmd} \"<按上述三态格式填写结论>\"`\n"
            "PM 只看这条汇报。写在 600 字以内，用中文。然后停下。\n" + docs)

    def reviewer_spec(self, given: WorkerSpec, task: dict[str, Any]) -> tuple[WorkerSpec, bool]:
        """The reviewer's kind, model and effort, and whether they came from the review table (`by_table`).

        A model given, or a configured `reviewer`: the reviewer role as before. Otherwise the review table
        (`review_models`) by the profile the task's worker ran with, so a different model reviews the work; Claude
        unless the entry says otherwise. A reviewer runs without a profile's advisor; a Fable reviewer falls back to
        Sonnet when Fable cannot be used. Raises `Refused` for an unknown profile."""
        cfg = self.ctx.config.read()
        entry = (review_models(cfg).get((task.get("worker") or {}).get("profile") or "")
                 if not given.model and not cfg.get("reviewer") else None)
        entry = {"model": entry} if isinstance(entry, str) else entry if isinstance(entry, dict) else {}
        kind = entry.get("kind") or "claude"
        by_table = bool(entry.get("model")) and given.kind in ("", kind)
        if by_table:
            spec = WorkerSpec.from_args(given)
            spec.kind, spec.model, spec.effort = kind, entry["model"], given.effort or entry.get("effort") or ""
        else:
            spec = self.ctx.agents.resolve_worker(given, role="reviewer")
        spec.profile, spec.advisor = "", ""
        spec.fallback = fable_fallback(spec.kind, spec.model, "reviewer", cfg=cfg)
        return spec, by_table

    def start(self, req: ReviewRequest, *, operation_id: str = "", resume_terminal: str = "",
              checkpoint: Callable[[], None] | None = None) -> ReviewStarted:
        """Start a read-only reviewer on a task's branch, as a thread of its own: task <id>-review.

        Raises `ReviewFailed` (a `PmError`, exit 1 on stderr) when nothing could be started or the brief was not
        delivered; `ReviewFailed.said` carries what was said before."""
        out = ReviewStarted()

        def say(text: str) -> None:
            out.lines.append(text)
            out.said.append(("out", text))

        def warn(text: str) -> None:
            out.warnings.append(text)
            out.said.append(("err", text))

        def fail(text: str) -> ReviewFailed:
            return ReviewFailed(text, out.said)

        tr = self._tr
        if req.async_ and req.wait:
            raise fail(tr(
                "do not mix --async with --wait/--sync",
                "不要把 --async 和 --wait/--sync 混用",
            ))
        try:
            task = self._ledger.load(req.id).raw
        except StoreError:
            raise
        except PmError as err:
            raise fail(str(err)) from err
        tid = task["id"]
        if task.get("review_of") or not task.get("branch"):
            raise fail(tr(f"{tid} has no branch to review", f"{tid} 没有可审查的分支"))
        if is_offsite_task(task) and not req.dry_run:
            # The commits are on the worker's machine: fetch them here, review a detached local checkout of them.
            try:
                rws = offsite_workspace_for(self.ctx, task)
                worktree = rws.review_checkout(task, rws.fetch_branch(task))
            except Refused as err:
                raise fail(tr(f"{tid}: could not fetch the remote worker's branch for review: {err}",
                              f"{tid}：取不回远端 worker 的分支，无法审查：{err}")) from err
        else:
            worktree = task.get("worktree") or self.ctx.git.checkout_of(task["repo"], task["branch"])
        if not worktree or not Path(worktree).is_dir():
            raise fail(tr(f"no checkout has {task['branch']}", f"没有检出 {task['branch']} 的工作树"))
        given = WorkerSpec(kind=req.kind or "", model=req.model or "", effort=req.effort or "",
                           codex_profile=req.codex_profile or "", name=req.name or "", dry_run=req.dry_run)
        try:
            spec, by_table = self.reviewer_spec(given, task)
        except Refused as err:
            raise fail(str(err)) from err
        dry = req.dry_run
        workers = Workers(self.ctx)
        try:
            spec, pool_warn = workers.apply_codex_pool(spec, task["repo"], "reviewer", hold=not dry)
        except StoreError:
            raise
        except PmError as err:
            raise ReviewFailed(str(err), out.said, code=err.code, stream=err.stream) from err
        try:
            if pool_warn:
                warn(pool_warn)
            rid = f"{tid}-review"
            path = self.ctx.home.task(rid)
            old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
            if old and old.get("review_of") != tid:
                raise fail(f"task {rid} exists and is not a review of {tid}")
            worker = task.get("agent") or slugify(tid)
            tui = self._caller.in_tui()
            if operation_id:
                project = self.ctx.store.task_project_slug(task)
                tui = (self.ctx.store.registration(project) or {}).get("runtime") == "tui"
            # A herdr TUI agent name, and an hc terminal name, has at most 32 characters (hc's: a-z 0-9 - _).
            name = req.name or (f"{worker[:25].rstrip('-')}-review" if tui else f"{hc_name(worker, 25)}-review")
            # With tabs.new_tab, its tab: "<terminal>-<BUG>-<tabs.review>-<the task's short>".
            cfg = self.ctx.config
            review_word = tabs_cfg(cfg).get("review") or tr("review", "审查")
            bug = bug_of(req.bug or "", req.tab or "", cfg=cfg) or ("" if req.tab else task_bug(task, cfg=cfg))
            short = tab_short(req.tab or f"{review_word}-" + tab_short(task.get("tab") or task["title"],
                                                                       task_bug(task, cfg=cfg))[:16], bug)
            tab = tab_title(short, bug, dry=True, cfg=cfg) if new_tabs(cfg=cfg, pane=self.ctx.pane) else ""
            extra = self.ctx.agents.reviewer_extra_argv(spec.kind)
            rev_reg = (
                self.ctx.store.registration(task["project_slug"])
                if task.get("project_slug")
                else ProjectRegistry(self.ctx).pm_record(task.get("repo"))
            )
            sibling_paths = [
                f["path"]
                for f in project_folders(rev_reg)
                if f.get("path") and str(f["path"]) != str(task.get("repo") or "")
            ]
            reads = self.ctx.agents.outside_reads(
                task["repo"],
                task.get("brief") or "",
                extra_folders=sibling_paths,
            )
            since, _ = self.review_scope(task, worktree, full=req.full)
            if dry:
                brief_preview, touched_paths = self._render_brief(task, rid, worktree, since=since)
                out.plan = workers.build_dry_run_plan(
                    spec, task["repo"], "review", rid, worktree, tab,
                    parent=task.get("parent") or "", reads=reads, extra=extra,
                )
                out.plan["brief_preview"] = brief_preview
                if touched_paths:
                    out.plan["touched_paths"] = touched_paths
                out.review_id = rid
                return out
            if old:
                end_worker_for(self.ctx, old, why="review")  # a review that is run again starts from a fresh reviewer
            sent = self.ctx.home.sent(rid)
            sent.parent.mkdir(parents=True, exist_ok=True)
            pslug = self.ctx.store.task_project_slug(task)
            brief_text, _ = self._render_brief(task, rid, worktree, since=since)
            sent.write_text(brief_text, encoding="utf-8")
            workspace, agent, fast = "", name, ""
            argv = workers.worker_argv(spec, reads, task["repo"], extra, wrap=not tui, local_cwd=worktree)
            if tui:
                # In the herdr TUI: a tab beside the task's worker, as escalate makes one. Never herdr-core, even where
                # `hc` is installed: the desktop app would run it where this PM cannot see it.
                if checkpoint:
                    checkpoint()
                workspace = task_workspace_for(self.ctx, task)
                self.ctx.agents.ensure_workspace_trusted(spec.kind, worktree, repo=task.get("repo") or None)
                pane, failed = tui_tab_agent_for(self.ctx, workspace, worktree, name, spec.kind, argv)
                workers.pool_started(spec, task["repo"])
                if failed:
                    raise fail(tr(f"no reviewer was started: no tab could be made in workspace {workspace or '(none)'}"
                                  if failed == "no tab" else f"no reviewer was started: agent start failed in {pane}",
                                  f"没有起审查 worker：没能在工作区 {workspace or '（无）'} 开出标签页" if failed == "no tab"
                                  else f"没有起审查 worker：在 {pane} 启动 agent 失败"))
            else:
                if resume_terminal:
                    info = self.ctx.hc.get_raw(resume_terminal) or {}
                    if (not operation_id or info.get("state") != "live" or info.get("cwd") != str(worktree)
                            or (info.get("labels") or {}).get("operation") != operation_id):
                        raise fail("previous_effect_unverified")
                if checkpoint:
                    checkpoint()
                if not resume_terminal:
                    self.ctx.agents.ensure_workspace_trusted(spec.kind, worktree, repo=task.get("repo") or None)
                made = resume_terminal or self.ctx.hc.start_terminal(name, worktree, argv, review_placement_for(self.ctx, task),
                                                  **({"labels": ["operation=" + operation_id]} if operation_id else {}))
                workers.pool_started(spec, task["repo"])
                if not made:
                    raise fail("hc run failed; no reviewer was started")
                tab = tab_title(short, bug, made, cfg=cfg) if tab else ""
                agent = tab or name
                if not self.ctx.hc.worker_tab(made, rid, tab, parent=task.get("parent") or "",
                                              caller_pane=self.ctx.pane) and tab:
                    tab += not_renamed(cfg=cfg)
                fast = workers.codex_fast(made, spec)
                pane = f"hc:{made}"
        finally:
            workers.pool_started(spec, task["repo"])
        # A review run again after the one before reported blockers: that round of work did not pass. Not after a pass
        # (a report that starts as the brief says, "no blockers"), after a review that never reported, or once the
        # review thread is closed (an escalation closes it, so the new worker's rounds start from nothing).
        reports = review_reports(old) if old and not old.get("retired") and old.get("status") != "in_progress" else []
        if reports and review_verdict(reports[-1][1]) == "blockers":
            def _inc_rounds(cur: Task | None, _ch: Change) -> dict[str, Any]:
                assert cur is not None
                cur.raw["rounds"] = (cur.raw.get("rounds") or 0) + 1
                return cur.raw
            self._ledger.change(tid, _inc_rounds)
        said = " ".join(x for x in (f"{spec.kind} -p {spec.provider}" if spec.provider else spec.kind,
                                    spec.model, spec.effort) if x)
        of = (task.get("worker") or {}).get("profile") if by_table else ""
        review_note = (tr(f"review started ({said}" + (f", the review model for {of})" if of else ")"),
                          f"开始审查（{said}" + (f"，{of} 档的评审模型）" if of else "）"))
                       + fallback_said(spec, tr_fn=self.ctx.config.tr)
                       + "".join(f"; {x}" for x in (spec.pool_said, f"tab={tab}" if tab else "", fast) if x))
        w_rec = worker_record(spec)
        stalls = StallWatcher(self.ctx)

        def _start_review(cur: Task | None, ch: Change) -> dict[str, Any]:
            base_rev = dict(cur.raw) if cur is not None else {}
            review = {**base_rev, "id": rid, "title": tr("Review: ", "审查：") + task["title"],
                      "project": task["project"], "repo": task["repo"], "status": "in_progress", "base": task["base"],
                      "owner": "pm", "workspace": workspace, "pane": pane, "worker_pane": pane, "agent": agent,
                      "brief": str(sent), "tab": short, "review_of": tid, "worker": w_rec,
                      "created": base_rev.get("created") or self.ctx.clock.now()}
            if bug:
                review["bug"] = bug
            if base_rev:
                clear_task_session_for(self.ctx, review)
            for f in ("retired", "commit", "session", "closed", *QUESTION_FIELDS):
                review.pop(f, None)
            ch.note_on(review, review_note)
            if not tui:
                stalls.round_starts(review, pane[3:], handed=False)  # starting up until the brief is sent
            return review

        self._ledger.change(rid, _start_review, create=True)
        self.sync_on_start(tid)
        use_async = False
        if tui:
            if checkpoint:
                checkpoint()
            if operation_id:
                reviewer = self._ledger.load(rid).raw
                send_tui_operation(self.ctx, reviewer, rev_reg, sent.read_text(), operation_id, "cmd.brief")
                got = "" if self.ctx.tui.agent_wait(name, "--until", "working", "--timeout", "20000") else "idle"
            else:
                got = tui_prompt_for(self.ctx, name, pane, sent.read_text())
            if got in ("refused", "gone"):
                seen_text = (tr("(no agent in the pane)", "（窗格里已经没有 agent）") if got == "gone" else
                             tr("(the prompt was refused)", "（提示没送进去）"))
                self._note(rid, tr(f"brief not sent: {seen_text}", f"任务书没送达：{seen_text}"))
                raise fail(f"the review brief was not sent to {pane}: {seen_text}\nOnce it is ready, send it by hand: "
                           f"herdr agent prompt {name} {file_text(sent)}")
            if got == "idle":
                if operation_id:
                    raise fail("worker_consumption_unverified")
                warn(f"warning: {name} did not start working; read its screen")
        else:
            use_async = (
                not operation_id
                and not req.wait
                and (
                    req.async_
                    or (self.ctx.pane.startswith("hc:") and self._caller.is_pm_caller(task=task, repo=task.get("repo")))
                )
            )
            if use_async:
                workers.send_ready_later(
                    pane[3:], sent, kind=spec.kind, trust=str(worktree),
                    strict=spec.kind in ("claude", "codex"), task_id=rid, repo=task.get("repo") or "",
                )
            else:
                seen: dict[str, Any] = {}
                delivery = {}
                if operation_id:
                    sender = Principal.pm(pslug, epoch=(rev_reg or {}).get("epoch") or 1)
                    delivery = {"checkpoint": checkpoint, "sender": sender}
                sent_ok = send_when_ready_for(self.ctx, pane[3:], sent.read_text(), tries=30, pause=2,
                                              strict=spec.kind in ("claude", "codex"), trust=worktree,
                                              kind=spec.kind, seen=seen, task_id=rid, **delivery)
                if seen.get("hook_review"):
                    workers._hold_hook_review(rid, pane[3:])
                    workers._deliver_later(task.get("repo"), slug=pslug)
                    raise fail(tr(f"Codex hooks in {pane} require manual review", f"{pane} 的 Codex hooks 需要人工审核"))
                if not stalls.round_sent(rid, pane[3:], sent_ok, seen):
                    seen_text = self.ctx.hc.screen_line(pane[3:])
                    self._note(rid, tr(f"brief not sent; the reviewer's screen: {seen_text}",
                                       f"任务书没送达；审查 worker 屏幕上是：{seen_text}"))
                    raise fail(f"the review brief was not sent to {pane}. Its screen: {seen_text}\nOnce it is ready, "
                               f"send it by hand: hc send {pane[3:]} {file_text(sent)}")
        pslug = self.ctx.store.task_project_slug(task)
        workers._deliver_later(task.get("repo"), slug=pslug)  # it watches the reviewer from now on
        async_suffix = " (async)" if use_async else ""
        if self._projects.app_pm(pslug or task.get("repo")):
            say(tr(f"{rid}: reviewer in {pane}{async_suffix}. Its findings are delivered to you when it reports.",
                   f"{rid}：审查 worker 在 {pane}{async_suffix}。它汇报后结论会送到你这里。"))
        else:
            say(tr(f"{rid}: reviewer in {pane}{async_suffix}. Get its findings with `pm.py wait {rid}`.",
                   f"{rid}：审查 worker 在 {pane}{async_suffix}。用 `pm.py wait {rid}` 拿结论。"))
        if operation_id:
            self.ctx.store.change_task(rid, lambda cur: {**cur, "brief_operation_id": operation_id}
                                       if cur and cur.get("pane") == pane else None)
        out.review_id = rid
        return out

    def _note(self, task_id: str, text: str, **extra: Any) -> None:
        self._ledger.change(task_id, lambda cur, ch: (ch.note_on(cur.raw, text, **extra), cur.raw)[1])

    # --- plan-driven auto-review ---

    def run_auto_review(self, task_id: str, commit: str, resolved_sha: str, worker_note: str) -> str:
        """Launch an independent read-only reviewer for task_id; on failure hand the report to the PM (wake it when
        it runs in the app). Returns the one stdout line to show."""
        tr = self._tr
        try:
            self.start(ReviewRequest(id=task_id))
        except (SystemExit, Exception) as err:  # noqa: BLE001 - whatever stopped it, the PM gets the report
            if isinstance(err, SystemExit):
                raw = str(err.code) if err.code not in (None, 0) else ""
            else:
                raw = str(err)
            said = list(getattr(err, "said", ()) or ())
            lines = [ln.strip() for _, block in said for ln in block.splitlines() if ln.strip()]
            reason = clip(raw or (lines[-1] if lines else "failed"), 200)

            def _fail(cur: Task | None, ch: Change) -> dict[str, Any]:
                assert cur is not None
                raw_task = cur.raw
                ar = dict(raw_task.get("auto_review") or {})
                ar.update({"status": "failed", "error": reason, "failed_at": self.ctx.clock.now()})
                raw_task["auto_review"] = ar
                if isinstance(raw_task.get("plan"), list):
                    for s in raw_task["plan"]:
                        if isinstance(s, dict) and step_anchor(s) == "review" and s.get("state") == "doing":
                            s["state"] = "todo"
                p_slug = self.ctx.store.task_project_slug(raw_task)
                told = {
                    "source": "worker",
                    **({"wake": True} if self._projects.app_pm(p_slug or raw_task.get("repo")) else {}),
                }
                msg = tr(
                    f"auto-review failed ({reason}); handed to PM (commit {commit})"
                    + (f": {worker_note}" if worker_note else ""),
                    f"自动审查启动失败（{reason}），转交 PM（commit {commit}）"
                    + (f"：{worker_note}" if worker_note else ""),
                )
                ch.note_on(raw_task, msg, **told)
                return raw_task

            parent = self._ledger.change(task_id, _fail)
            if parent is not None and (parent.raw.get("repo") or parent.raw.get("project_slug")):
                Workers(self.ctx)._deliver_later(
                    parent.raw.get("repo"), slug=self.ctx.store.task_project_slug(parent.raw)
                )
            return tr(f"{task_id}: auto-review failed ({reason}); handed to PM",
                      f"{task_id}：自动审查启动失败（{reason}），已转交 PM")

        rid = f"{task_id}-review"

        def _started(cur: Task | None, ch: Change) -> dict[str, Any]:
            assert cur is not None
            raw_task = cur.raw
            raw_task["auto_reviewed_commit"] = resolved_sha
            ar = dict(raw_task.get("auto_review") or {})
            ar.update({
                "status": "running",
                "review_id": rid,
                "commit": commit,
                "resolved": resolved_sha,
                "note": worker_note or "",
                "started_at": self.ctx.clock.now(),
            })
            raw_task["auto_review"] = ar
            ch.note_on(raw_task, tr(f"auto-review started ({rid})", f"已自动拉起独立审查（{rid}）"),
                       source="harness", wake=False)
            return raw_task

        self._ledger.change(task_id, _started, board=False)
        return tr(f"{task_id}: auto-review started ({rid})", f"{task_id}：已自动拉起独立审查（{rid}）")


# --- Legacy module-level functions (Stages 1-5 compatibility) ---


def prev_review_failed(task_id: str) -> bool:
    return Reviews(Context.from_env()).prev_review_failed(task_id)


def should_auto_review(task: dict[str, Any], a: Any, changes: Sequence[str]) -> tuple[bool, str, str]:
    """Decide whether worker's report should trigger plan-driven auto-review: `(should_run, resolved_sha,
    skip_reason)`."""
    return Reviews(Context.from_env()).should_auto_review(task, getattr(a, "commit", None), changes)


def review_brief(task: dict[str, Any], rid: str, worktree: str | Path, *, since: str | None = None) -> str:
    return Reviews(Context.from_env())._brief_impl(task, rid, worktree, since=since)


_DEFAULT_REVIEW_BRIEF = review_brief
