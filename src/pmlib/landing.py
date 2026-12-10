"""`Landing(ctx)` service: approve a merge and hand it to the worker or an exec helper (`approve`), hand a stuck worker
to a triage helper (`triage`), and merge a task's branch in the main checkout once the project's checks pass
(`land`). Zero globals, zero `sys.exit`, zero `print`: what it has to say is returned as `(stream, text)` pairs, and
it raises `PmError` with `land`'s exit codes (2 refused on stderr; 1, 4, 5 and 128+n on stdout). Layer 3, above
`reactions`: the PM's own merge is an ordinary `update --status merged` with its reactions. Exec helpers start
through `Helpers(ctx).start`.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
import signal
from typing import Any, Callable

from .caller import Caller
from .context import Context
from .errors import CapacityFull, PmError, Refused
from .events.deps_watch import DependencyWatcher
from .events.stalls import StallWatcher
from .helpers.config import helpers_timeout_for
from .helpers.records import helper_entries
from .helpers.service import HelperStartRequest, Helpers
from .home import project_slug
from .ledger.ledger import Change, Ledger
from .ledger.plan import plan_progress, post_merge_steps, sync_plan_on_approve, sync_plan_on_merge
from .ledger.question import QUESTION_FIELDS
from .ledger.task import CLOSED, Task, hc_terminal_of
from .ledger.transition import UpdateRequest
from .messaging.principal import Principal
from .osutil import Options, shell_quote, slugify, stop_group
from .project.project import ProjectRegistry
from .reactions import Updates, _rollup_ancestors
from .review.land import (
    LAND_CONFLICTS,
    LAND_REFUSED,
    LAND_STUCK,
    LandStopped,
    branch_matches_approved_commit_for,
    run_checks,
    verify_commands_for,
)
from .store import LockTimeoutError, file_lock, lock_file, unlock_file
from .agents.trust import safe_workspace_dir, same_workspace_dir, task_workspace_dir
from .terminals.screen import agy_confirmation_menu, agy_workspace_dialog, known_prompt_action
from .workers.lifecycle import close_later_for
from .workers.self_hosted import (
    is_offsite_task,
    is_self_hosted_task,
    offsite_machine,
    offsite_where,
    offsite_workspace_for,
    refresh_offsite_context,
    send_to_self_hosted,
)
from .workers.send import send_tui_operation, tui_worker_endpoint
from .workers.service import Workers

Said = list  # [(stream, text)], stream "out" or "err"


class ApproveRequest(Options):
    """`pm.py approve` (and `land --delegate`)."""

    required = ('id',)

    id: str = ""
    commit: str | None = None
    message: str | None = None
    keep: bool = False
    timeout: int | None = None
    via: str = "auto"
    note: str | None = None
    profile: str | None = None
    kind: str | None = None
    model: str | None = None
    effort: str | None = None
    advisor: str | None = None
    codex_profile: str | None = None
    confirmed: bool = False
    revoke: bool = False
    auto_triage: bool = False
    expected_status: str | None = None
    expected_commit: str | None = None

    @classmethod
    def from_args(cls, a: Any) -> ApproveRequest:
        return cls(
            id=a.id, commit=getattr(a, "commit", None), message=getattr(a, "message", None),
            keep=bool(getattr(a, "keep", False)), timeout=getattr(a, "timeout", None),
            via=getattr(a, "via", "auto") or "auto", note=getattr(a, "note", None),
            profile=getattr(a, "profile", None), kind=getattr(a, "kind", None), model=getattr(a, "model", None),
            effort=getattr(a, "effort", None), advisor=getattr(a, "advisor", None),
            codex_profile=getattr(a, "codex_profile", None), confirmed=bool(getattr(a, "confirmed", False)),
            revoke=bool(getattr(a, "revoke", False)),
        )


class TriageRequest(Options):
    """`pm.py triage`."""

    required = ('id',)

    id: str = ""
    note: str | None = None
    profile: str | None = None
    kind: str | None = None
    model: str | None = None
    effort: str | None = None
    advisor: str | None = None
    codex_profile: str | None = None
    confirmed: bool = False

    @classmethod
    def from_args(cls, a: Any) -> TriageRequest:
        return cls(
            id=a.id, note=getattr(a, "note", None), profile=getattr(a, "profile", None),
            kind=getattr(a, "kind", None), model=getattr(a, "model", None), effort=getattr(a, "effort", None),
            advisor=getattr(a, "advisor", None), codex_profile=getattr(a, "codex_profile", None),
            confirmed=bool(getattr(a, "confirmed", False)),
        )


class LandRequest(Options):
    """`pm.py land` (without --delegate)."""

    required = ('id',)

    id: str = ""
    keep: bool = False
    message: str | None = None
    timeout: int | None = None

    @classmethod
    def from_args(cls, a: Any) -> LandRequest:
        return cls(id=a.id, keep=bool(getattr(a, "keep", False)), message=getattr(a, "message", None),
                   timeout=getattr(a, "timeout", None))


@dataclass(repr=False, eq=False)
class Landed:
    """What a Landing call said, `(stream, text)` in order, and the task id it resolved to."""

    task_id: str = ""
    said: list[tuple[str, str]] = field(default_factory=list)


class Landing:
    """Layer 3 service owning merge approval, triage delegation and `land`."""

    def __init__(self, ctx: Context) -> None:
        self.ctx = ctx
        self._ledger = Ledger(ctx)
        self._projects = ProjectRegistry(ctx)

    @property
    def _caller(self) -> Caller:
        return self.ctx.caller if self.ctx.caller is not None else Caller(self.ctx)

    def _tr(self, en: str, zh: str) -> str:
        return self.ctx.config.tr(en, zh)

    def _refuse(self, text: str) -> Refused:
        return Refused(text, code=LAND_REFUSED)

    def _change(self, task_id: str, fn: Callable[[dict[str, Any], Change], Any], *, board: bool = True) -> dict[str, Any]:
        def _apply(cur: Task | None, ch: Change) -> dict[str, Any]:
            assert cur is not None
            fn(cur.raw, ch)
            return cur.raw

        res = self._ledger.change(task_id, _apply, board=board)
        assert res is not None
        return res.raw

    def _helper_name(self, base: str, repo: str) -> str:
        """A helper name not used by a running helper of the project (suffixed -2, -3, ... when it is)."""
        hname = slugify(base)[:28]
        reg = self.ctx.store.registration(self.ctx.store.folder_project_slug(repo))
        running_names = {h.get("name") for h in helper_entries(reg) if h.get("status") == "running"}
        if hname in running_names:
            for i in range(2, 50):
                cand = f"{hname[:24].rstrip('-')}-{i}"
                if cand not in running_names:
                    hname = cand
                    break
        return hname

    def _start(self, fields: dict[str, Any], done: Landed) -> str:
        """Start the exec helper; its stderr notices join what is said. A refusal leaves as `helper start` did:
        on stderr always with exit 1 and the message, on stdout with its own code."""
        try:
            res = Helpers(self.ctx).start(HelperStartRequest(**fields))
        except CapacityFull:
            raise
        except PmError as err:
            if err.stream == "stdout":
                raise
            raise Refused(str(err)) from err
        done.said.extend(("err", line) for line in res.stderr_lines)
        return res.terminal or ""

    # --- who may land ---

    def verify_caller(self, task: dict[str, Any]) -> str:
        """Enforce merge authorization and return the caller's role ("helper", "worker", "pm" or "cli"):
        - PM or plain CLI (no pane): allowed directly.
        - Worker terminal: ONLY its own task (not a review thread), with an active PM `land_approved` record whose
          branch matches and whose HEAD equals the approved commit (or has ONLY pure `merge <base>` conflict-
          resolution commits after it).
        - Helper terminal: ONLY the PM-authorized exec helper recorded in `land_approved`, with the same commit check.
        Raises `Refused` (exit 2) otherwise."""
        tr, caller = self._tr, self._caller
        helper_info = caller.helper_self_info()
        if helper_info:
            approved = task.get("land_approved")
            if not isinstance(approved, dict) or not approved.get("by") or approved.get("executor") != "helper":
                raise self._refuse(tr(
                    f"refused: helper cannot land {task['id']} without PM merge approval (`pm.py approve {task['id']} --via helper`)",
                    f"已拒绝：helper 未获 PM 合并授权，不能 land {task['id']}（需 `pm.py approve {task['id']} --via helper`）"))
            term_match = bool(self.ctx.hc_terminal and approved.get("executor_pane") == f"hc:{self.ctx.hc_terminal}")
            name_match = bool(approved.get("helper_name") and helper_info.get("name") == approved.get("helper_name")
                              and (not helper_info.get("project") or helper_info.get("project") == project_slug(task["repo"])))
            if not (term_match or name_match):
                raise self._refuse(tr(f"refused: this helper is not authorized to land {task['id']}",
                                      f"已拒绝：当前 helper 未被授权合并 {task['id']}"))
            self._check_approved_commit(task, approved)
            return "helper"
        if self.ctx.pane and not caller.is_pm_caller(task):
            if task.get("review_of"):
                raise self._refuse(tr(f"refused: review thread {task['id']} cannot be landed",
                                      f"已拒绝：审查线程 {task['id']} 不能执行 land"))
            own = caller.own_task
            if own and own["id"] != task["id"]:
                raise self._refuse(tr(f"refused: worker of {own['id']} can only land its own task, not {task['id']}",
                                      f"已拒绝：{own['id']} 的 worker 只能合并自己的任务，不能 land {task['id']}"))
            if not ((own and own["id"] == task["id"]) or task.get("pane") == self.ctx.pane):
                raise self._refuse(tr(f"refused: only the worker of {task['id']} or the PM may land it",
                                      f"已拒绝：只有 {task['id']} 自己的 worker 或 PM 可以执行 land"))
            approved = task.get("land_approved")
            if not isinstance(approved, dict) or not approved.get("by"):
                raise self._refuse(tr(
                    f"refused: {task['id']} has not been approved for merge by the PM; "
                    f"report with `pm.py update {task['id']} --status review --commit <sha>` and wait for PM approval",
                    f"已拒绝：{task['id']} 尚未获 PM 批准合并；请先用 `pm.py update {task['id']} --status review --commit <sha>` 汇报并等 PM 裁决"))
            if approved.get("executor_session") and (
                    self.ctx.pane != approved.get("executor_pane") or self.ctx.workspace != approved.get("executor_workspace")
                    or caller.herdr_session() != approved["executor_session"]):
                raise self._refuse("worker_identity_unverified")
            self._check_approved_commit(task, approved)
            return "worker"
        return "pm" if self.ctx.pane else "cli"

    def _check_approved_commit(self, task: dict[str, Any], approved: dict[str, Any]) -> None:
        tr = self._tr
        if approved.get("branch") and approved["branch"] != task.get("branch"):
            raise self._refuse(tr(f"refused: approved branch {approved['branch']} does not match {task.get('branch')}",
                                  f"已拒绝：授权分支 {approved['branch']} 与当前分支 {task.get('branch')} 不一致"))
        approved_commit = approved.get("commit") or ""
        if not approved_commit or not branch_matches_approved_commit_for(
                self.ctx, task["repo"], task.get("branch"), approved.get("base") or task.get("base"), approved_commit):
            raise self._refuse(tr(
                f"refused: branch {task.get('branch')} differs from the PM-approved commit {approved_commit[:12] or '(none)'} "
                "(only merge-base conflict commits are allowed); report for re-review and re-approval",
                f"已拒绝：分支 {task.get('branch')} 相对 PM 授权的提交 {approved_commit[:12] or '（无）'} 存在非 merge-base 的新改动；"
                "请重新报 review 并由 PM 重新 approve"))

    def handoff_prompt(self, task: dict[str, Any], approved: dict[str, Any], *, for_helper: bool = False) -> str:
        """The execution prompt sent to the worker or exec helper once the PM approves a merge."""
        tid = task["id"]
        repo, branch, base = task["repo"], task.get("branch") or "", approved.get("base") or task.get("base") or "main"
        worktree = task.get("worktree") or ""
        cmd = self.ctx.procs.pm_command()
        land_parts = [cmd, "land", tid]
        if approved.get("message"):
            land_parts += ["--message", shell_quote(approved["message"])]
        if approved.get("keep"):
            land_parts.append("--keep")
        if approved.get("timeout") and approved["timeout"] != 600:
            land_parts += ["--timeout", str(approved["timeout"])]
        land_cmd = " ".join(land_parts)
        remaining = post_merge_steps(task)
        extra_note = (approved.get("note") or "").strip()
        remote = for_helper and is_offsite_task(task)
        lines = []
        if remote:
            # MR-D1: the merge runs here, in the main checkout; the offsite worker (with its context) resolves conflicts.
            where = offsite_where(task)
            conflict_zh = (f"2. 若遇到合并冲突（退出码 4）：不要在主检出解冲突；把冲突文件清单发回远端 worker（{where}，仍在待命）："
                           f"`{cmd} send {tid} \"<冲突文件与 land 输出>：请在你的工作树 git merge {base} 解冲突、提交并重新报 review\"`，"
                           f"然后用 helper done 汇报「冲突已退回远端 worker」。")
            conflict_en = (f"2. On conflicts (exit 4): do not resolve them in the main checkout; hand the conflict list back "
                           f"to the remote worker ({where}, kept available): `{cmd} send {tid} \"<conflicting files and "
                           f"land output>: run git merge {base} in your worktree, resolve, commit and report review "
                           f"again\"`, then report via helper done that the conflicts went back to the remote worker.")
        if self._tr("en", "zh") == "zh":
            lines.append(f"PM 已裁决合并任务 {tid}（{branch} -> {base}）。请按以下步骤执行：")
            if extra_note:
                lines.append(f"- PM 补充说明：{extra_note}")
            lines.append(f"1. 运行合并与检查：`{land_cmd}`")
            if remote:
                lines.append(conflict_zh)
            else:
                lines.append(f"2. 若遇到合并冲突（退出码 4）：在工作树（{worktree or repo}）里运行 `git merge {base}`，"
                             f"解决冲突、跑相关检查并提交，再重新运行 `{land_cmd}`。")
            lines.append(f"3. 若检查失败（退出码 1）：查看报错；如属小问题直接修复提交并报 review，或需拍板时用 "
                         f"`{cmd} update {tid} --status blocked --note \"<原因>\"` 汇报。")
            if remaining:
                step_list = "；".join(s.get("text") or "" for s in remaining)
                lines.append(f"4. 合并成功后，在主检出 `{repo}` 中继续执行剩余外层计划步骤：{step_list}")
                lines.append(f"   - 具体做法按外层步骤原文、项目 profile（`{repo}/.claude/coordination.md`，如有）及项目/个人记忆（可用 `{cmd} recall <名称>` 查阅）执行；只做步骤或用户要求的范围，不要自行扩展。")
                lines.append(f"   - 每完成一个中间步骤可运行 `{cmd} update {tid} --step-done` 打勾；全部完成后运行 "
                             f"`{cmd} update {tid} --status done --note \"<合并提交、已完成步骤与验证结果>\"` 汇报。")
            else:
                lines.append("4. 该任务没有合后步骤：`land` 退出 0 即自动标为 merged、通知 PM 并安排清理，无需再汇报，直接停下。")
            if for_helper:
                lines.append(f"5. 全部结束后务必运行 `{cmd} helper done --text \"<简明结果>\"` 向 PM 汇报结论。")
        else:
            lines.append(f"PM approved merging task {tid} ({branch} -> {base}). Execute the following:")
            if extra_note:
                lines.append(f"- PM note: {extra_note}")
            lines.append(f"1. Run merge & checks: `{land_cmd}`")
            if remote:
                lines.append(conflict_en)
            else:
                lines.append(f"2. On conflicts (exit 4): in worktree ({worktree or repo}) run `git merge {base}`, "
                             f"resolve conflicts, run targeted checks, commit, then re-run `{land_cmd}`.")
            lines.append(f"3. On check failure (exit 1): diagnose; if a fix requires code changes report "
                         f"`{cmd} update {tid} --status review --commit <sha> --note \"...\"`, or if blocked report "
                         f"`{cmd} update {tid} --status blocked --note \"<reason>\"`.")
            if remaining:
                step_list = "; ".join(s.get("text") or "" for s in remaining)
                lines.append(f"4. After merge succeeds, execute the remaining outer plan steps from main checkout `{repo}`: {step_list}")
                lines.append(f"   - Follow the exact outer plan steps, the project profile (`{repo}/.claude/coordination.md` if present), and relevant project/personal memories (`{cmd} recall <name>`); stay strictly within the requested targets.")
                lines.append(f"   - Check off intermediate steps with `{cmd} update {tid} --step-done`, and finish with "
                             f"`{cmd} update {tid} --status done --note \"<merge sha, completed steps, checks>\"`.")
            else:
                lines.append("4. No post-merge steps remain: once `land` exits 0, the task is marked merged, PM is notified, and cleanup is scheduled — stop immediately.")
            if for_helper:
                lines.append(f"5. When finished, run `{cmd} helper done --text \"<concise summary>\"` to deliver the conclusion to the PM.")
        return "\n".join(lines)

    # --- approve ---

    def handoff_to_helper(self, task_id: str, approval: Any, *, principal: Principal) -> Landed:
        """The project supervisor hands a merge the PM approved to its worker, which did not carry it out, to an
        exec helper: the same approval (commit, message, keep, timeout, note), `--via helper`, as `principal`
        (the supervisor's own identity; it never poses as the PM's terminal)."""
        la = approval if isinstance(approval, dict) else {}
        req = ApproveRequest(
            id=task_id, via="helper", commit=la.get("commit") or None, message=la.get("message") or None,
            keep=bool(la.get("keep")), timeout=int(la["timeout"]) if la.get("timeout") else None,
            note=la.get("note") or None,
        )
        return self.approve(req, principal=principal)

    def approve(self, req: ApproveRequest, *, principal: Principal | None = None, operation_id: str = "",
                checkpoint: Callable[[bool], None] | None = None) -> Landed:
        """PM approves a task for merge and delegates execution (`land` + post-merge steps) asynchronously to its
        worker (default when live) or a dedicated execution helper. Returns at once; never blocks the PM.
        `principal`: an explicit caller instead of this terminal's (only the project's supervisor, handing a
        stalled worker's approved merge to a helper). The operation checkpoint receives whether the
        grant has already been published when checking cancellation and lease ownership."""
        tr, ctx = self._tr, self.ctx
        task = self._ledger.load(req.id).raw
        tid = task["id"]
        done = Landed(task_id=tid)
        task_slug = ctx.store.task_project_slug(task)
        if principal is not None:
            if principal.role != "supervisor" or (principal.project and principal.project != task_slug):
                raise self._refuse(tr(f"refused: {principal.actor_id} may not approve merging {tid}",
                                      f"已拒绝：{principal.actor_id} 不能批准合并 {tid}"))
        elif self._caller.helper_self_info() or (ctx.pane and not self._caller.is_pm_caller(task)):
            raise self._refuse(tr(f"refused: only the PM may approve merging {tid}",
                                  f"已拒绝：只有 PM 可以批准合并 {tid}"))
        if req.revoke:
            def _revoke(cur: dict[str, Any], ch: Change) -> None:
                cur.pop("land_approved", None)
                ch.note_on(cur, tr("PM revoked merge approval", "PM 撤销了合并授权"), source="pm")
            self._change(tid, _revoke)
            done.said.append(("out", tr(f"{tid}: merge approval revoked", f"{tid}：已撤销合并授权")))
            return done
        if task.get("review_of"):
            raise self._refuse(tr(f"{tid} is a review thread; approve the parent task {task['review_of']} instead",
                                  f"{tid} 是审查线程；请对父任务 {task['review_of']} 执行 approve"))
        if task.get("landed") or task.get("status") in ("merged", "abandoned"):
            raise self._refuse(tr(
                f"{tid} is already {task.get('status')}" + (f" (landed {task['landed'].get('commit', '')})" if task.get("landed") else ""),
                f"{tid} 已经是 {task.get('status')}" + (f"（已合并 {task['landed'].get('commit', '')}）" if task.get("landed") else "")))
        repo, branch = task["repo"], task.get("branch")
        if not branch:
            raise self._refuse(tr(f"{tid} has no branch to land", f"{tid} 没有可合并的分支"))
        git = ctx.git
        remote_task = is_offsite_task(task)
        if remote_task:
            # §11.4: the commits live on the worker's machine; bring them to this checkout first (or say why not).
            try:
                offsite_workspace_for(ctx, task).fetch_branch(task)
            except Refused as err:
                raise self._refuse(tr(f"{tid}: could not fetch the remote worker's branch {branch}: {err}",
                                      f"{tid}：取不回远端 worker 的分支 {branch}：{err}"))
        base = git.merge_target(repo, task["base"])
        if git.run(repo, "rev-parse", "--verify", "--quiet", f"refs/heads/{branch}") is None:
            raise self._refuse(tr(f"branch {branch} does not exist in {repo}", f"{repo} 里找不到分支 {branch}"))
        branch_head = git.run(repo, "rev-parse", "--verify", "--quiet", f"{branch}^{{commit}}") or ""
        explicit_commit = req.commit or ""
        recorded_commit = explicit_commit or task.get("last_reviewed_commit") or task.get("auto_reviewed_commit") or task.get("commit") or ""
        if recorded_commit:
            resolved_rec = git.run(repo, "rev-parse", "--verify", "--quiet", f"{recorded_commit}^{{commit}}") or ""
            if req.auto_triage and not resolved_rec:
                raise self._refuse("auto_triage_unresolvable_commit")
            if resolved_rec and branch_head and not branch_matches_approved_commit_for(ctx, repo, branch, base, resolved_rec):
                raise self._refuse(tr(
                    f"{tid}: branch {branch} HEAD ({branch_head[:7]}) has commits beyond the reported/reviewed "
                    f"commit ({resolved_rec[:7]}); review the new commits or pass `--commit {branch_head[:7]}` explicitly",
                    f"{tid}：分支 {branch} 当前 HEAD（{branch_head[:7]}）超出了汇报/审查的提交（{resolved_rec[:7]}）；"
                    f"请先复审新提交，或显式传 `--commit {branch_head[:7]}` 授权"))
            commit_sha = resolved_rec or branch_head or recorded_commit
        else:
            commit_sha = branch_head
        short_sha = (git.run(repo, "rev-parse", "--short", commit_sha) if commit_sha else "") or task.get("commit") or ""

        via = req.via or "auto"
        term = hc_terminal_of(task)
        worker_info = (ctx.hc.get_raw(term, errors=True) or {}) if term and "/" not in term else {}
        worker_live = worker_info.get("state") == "live"
        tui_reg = ctx.store.registration(task_slug) if operation_id and principal and not term else None
        tui_worker = tui_reg and tui_reg.get("runtime") == "tui" and via == "worker"
        if tui_worker:
            tui_worker_endpoint(ctx, task, tui_reg)
            worker_live = True
        if remote_task and via == "worker":
            # MR-D1: the main checkout is here; an offsite worker never pushes to it.
            where = offsite_machine(task)
            raise self._refuse(tr(
                f"{tid}: the worker runs on {where}; its merge runs here: "
                f"`pm.py approve {tid}` (or `--via helper`)",
                f"{tid}：worker 在 {where} 上；合并在本机做：`pm.py approve {tid}`（或 `--via helper`）"))
        pm_target = self.ctx.store.task_project_slug(task) or repo
        has_app_pm = ctx.pane.startswith("hc:") if principal is None else bool(
            (self._projects.app_pm(pm_target) or {}).get("terminal"))
        if via == "worker":
            if not worker_live:
                raise self._refuse(tr(
                    f"{tid}: worker terminal {task.get('pane') or '(none)'} is not live; "
                    f"run `pm.py reattach {tid}` or `pm.py approve {tid} --via helper`",
                    f"{tid}：worker 终端 {task.get('pane') or '（无）'} 未运行；"
                    f"请先 `pm.py reattach {tid}` 或改用 `pm.py approve {tid} --via helper`"))
            executor = "worker"
        elif via == "helper":
            # The helper starts beside the project's desktop-app PM: the caller's terminal, or (the supervisor)
            # the PM's registered one.
            if not has_app_pm:
                raise self._refuse(tr("--via helper requires a desktop-app PM ($HC_TERMINAL_ID)",
                                      "--via helper 需要桌面版 PM（$HC_TERMINAL_ID）"))
            executor = "helper"
        else:
            if worker_live:
                executor = "worker"
            elif has_app_pm:
                executor = "helper"
            else:
                executor = "manual"
        if req.auto_triage and (tui_worker or executor == "manual"):
            raise self._refuse("auto_triage_manual_or_tui_unsupported")

        approved = {
            "by": principal.actor_id if principal is not None else (ctx.pane or "cli"),
            "at": ctx.clock.now_sec(),
            "branch": branch,
            "base": base,
            "commit": commit_sha,
            "short": short_sha,
            "message": req.message or "",
            "keep": bool(req.keep),
            "timeout": req.timeout or 600,
            "executor": executor,
            "executor_pane": task["pane"] if tui_worker else f"hc:{term}" if executor == "worker" else "",
            "helper_name": "",
            "note": (req.note or "").strip(),
            **({"auto_approved": True} if req.auto_triage else {}),
        }
        if tui_worker:
            approved.update(executor_session=tui_reg["session"], executor_workspace=task["workspace"])
        workers = Workers(ctx)

        approval_fields = ("land_approved", "status", "plan", "round", *QUESTION_FIELDS, "paused_from", "auto_review")
        prior = {}

        def before_grant(cur):
            if req.auto_triage:
                if req.expected_status and cur.get("status") != req.expected_status:
                    raise self._refuse("auto_triage_stale_state")
                if cur.get("land_approved") or cur.get("landed") or cur.get("review_of"):
                    raise self._refuse("auto_triage_stale_state")
                if req.expected_commit:
                    cur_commit = str(cur.get("commit") or "")
                    if cur_commit:
                        resolved_cur = git.run(repo, "rev-parse", "--verify", "--quiet", f"{cur_commit}^{{commit}}") or ""
                        if not resolved_cur or resolved_cur != req.expected_commit:
                            raise self._refuse("auto_triage_stale_commit")
                    live_head = git.run(repo, "rev-parse", "--verify", "--quiet", f"{branch}^{{commit}}") or ""
                    if not live_head or live_head != req.expected_commit:
                        raise self._refuse("auto_triage_stale_commit")
            if checkpoint:
                checkpoint(False)
            if executor == "helper" or checkpoint:
                prior.update({k: copy.deepcopy(cur[k]) for k in approval_fields if k in cur})

        def rollback_grant(cur: dict[str, Any], _ch: Change) -> None:
            if cur.get("land_approved") != approved or cur.get("landed"):
                return
            for field in approval_fields:
                if cur.get(field) != task.get(field):
                    continue
                if field in prior:
                    cur[field] = prior[field]
                else:
                    cur.pop(field, None)

        if executor == "helper":
            prompt_text = self.handoff_prompt(task, approved, for_helper=True)
            # Avoid colliding with a running helper of the same name by suffixing if needed.
            hname = self._helper_name(f"land-{tid}", repo)
            fields = self._helper_fields(prompt_text, hname, req, repo, tid,
                                         timeout=max(int(approved["timeout"]) + 300, helpers_timeout_for(ctx)),
                                         parent_pm=principal is not None, quiet=True, land_helper=True)
            # Write approval first (with helper_name) so the helper is authorized immediately on start,
            # then update executor_pane once the terminal address is known.
            approved["helper_name"] = hname

            def _record_approve_helper(cur: dict[str, Any], ch: Change) -> None:
                before_grant(cur)
                was_blocked = cur.get("status") == "blocked" and self._caller.blocked_by_worker(cur)
                cur["land_approved"] = dict(approved)
                cur["status"] = "in_progress"
                for f in (*QUESTION_FIELDS, "paused_from", "auto_review"):
                    cur.pop(f, None)
                sync_plan_on_approve(cur)
                if not req.auto_triage:
                    ch.note_on(cur, tr(f"PM approved merge ({short_sha} -> {base}); delegating to exec helper {hname}",
                                       f"PM 批准合并（{short_sha} -> {base}）；交给执行 helper {hname}"),
                               source="pm", **({"handled_by": "pm"} if was_blocked else {}))

            task = self._change(tid, _record_approve_helper)
            try:
                if checkpoint:
                    checkpoint(True)
                hterm = self._start(fields, done)
            except (SystemExit, Exception) as exc:
                self._change(tid, rollback_grant)
                if isinstance(exc, CapacityFull) and operation_id:
                    exc.payload = {"branch": branch, "base": base, "commit": commit_sha}
                raise
            if hterm or req.auto_triage:
                def _bind_helper_pane(cur: dict[str, Any], ch: Change) -> None:
                    if hterm and cur.get("land_approved") == approved:
                        cur["land_approved"]["executor_pane"] = f"hc:{hterm}"
                    if req.auto_triage:
                        ch.note_on(cur, tr(f"auto-triage approved merge ({short_sha} -> {base}); delegating to exec helper {hname}",
                                           f"规则自动分流批准合并（{short_sha} -> {base}）；交给执行 helper {hname}"),
                                   source="harness", wake=False, auto_triage=True)
                self._change(tid, _bind_helper_pane, board=False)
            if remote_task:
                self._notify_remote_worker(workers, task, approved, hname)
            workers._deliver_later(repo, slug=ctx.store.task_project_slug(task))
            done.said.append(("out", tr(
                f"{tid}: merge approved ({short_sha} -> {base}); delegated to exec helper {hname}"
                + (f" (hc:{hterm})" if hterm else "") + " (async)",
                f"{tid}：已批准合并（{short_sha} -> {base}）；已异步交给执行 helper {hname}"
                + (f"（hc:{hterm}）" if hterm else ""))))
            return done

        stalls = StallWatcher(ctx)

        def _record_approve(cur: dict[str, Any], ch: Change) -> None:
            before_grant(cur)
            was_blocked = cur.get("status") == "blocked" and self._caller.blocked_by_worker(cur)
            cur["land_approved"] = dict(approved)
            cur["status"] = "in_progress"
            for f in (*QUESTION_FIELDS, "paused_from", "auto_review"):
                cur.pop(f, None)
            sync_plan_on_approve(cur)
            if executor == "worker" and not tui_worker:
                stalls.round_starts(cur, term, turn=worker_info.get("turn") or 0)
            who = approved["executor_pane"] if executor == "worker" else "manual"
            if req.auto_triage:
                ch.note_on(cur, tr(f"auto-triage approved merge ({short_sha} -> {base}); delegated to {who}",
                                   f"规则自动分流批准合并（{short_sha} -> {base}）；已交给 {who}"),
                           source="harness", wake=False, auto_triage=True)
            else:
                ch.note_on(cur, tr(f"PM approved merge ({short_sha} -> {base}); delegated to {who}",
                                   f"PM 批准合并（{short_sha} -> {base}）；已交给 {who}"),
                           source="pm", **({"handled_by": "pm"} if was_blocked else {}))

        if tui_worker:
            published = False

            def grant_before_type():
                nonlocal task, published
                task = self._change(tid, _record_approve)
                published = True
                if checkpoint:
                    checkpoint(True)

            message = f"[from {ctx.pane or 'pm.py'}] {self.handoff_prompt(task, approved)}"
            try:
                send_tui_operation(ctx, task, tui_reg, message, operation_id, "cmd.approve_land",
                                   before_type=grant_before_type)
            except Exception:
                if published:
                    self._change(tid, rollback_grant)
                raise
            return done

        task = self._change(tid, _record_approve)
        if remote_task:
            refresh_offsite_context(ctx, task)
        prompt_text = self.handoff_prompt(task, approved, for_helper=False)
        if executor == "worker":
            message = f"[from {ctx.pane or 'pm.py'}] {prompt_text}"
            delivery = {}
            if operation_id:
                reg = ctx.store.registration(task_slug) or {}
                delivery = {"idempotency_key": operation_id, "sender": Principal.pm(task_slug, epoch=reg.get("epoch") or 1)}
            if checkpoint:
                try:
                    checkpoint(True)
                except PmError:
                    self._change(tid, rollback_grant)
                    raise
            workers.send_async_later(term, message, task_id=tid, repo=repo,
                                     pre_turn=worker_info.get("turn") or 0, timeout=180, kind="cmd.approve_land", **delivery)
            workers._deliver_later(repo, slug=ctx.store.task_project_slug(task))
            done.said.append(("out", tr(
                f"{tid}: merge approved ({short_sha} -> {base}); delegated to worker hc:{term} (async)",
                f"{tid}：已批准合并（{short_sha} -> {base}）；已异步交给 worker hc:{term}")))
            return done
        cmd = ctx.procs.pm_command()
        done.said.append(("out", tr(
            f"{tid}: merge approved ({short_sha} -> {base}); worker can now run `{cmd} land {tid}`",
            f"{tid}：已批准合并（{short_sha} -> {base}）；执行者现在可运行 `{cmd} land {tid}`")))
        return done

    def _notify_remote_worker(self, workers: Workers, task: dict[str, Any], approved: dict[str, Any], hname: str) -> None:
        """MR-D1: tell the remote worker its commit is being merged here and to stay available for conflicts, and
        rewrite its `context.json` (`land_approved` now set). Both best effort: a down machine gets the message from
        its mailbox once it reconnects, the context on the next refresh."""
        tid = task["id"]
        short = approved.get("short") or str(approved.get("commit") or "")[:7]
        msg = self._tr(
            f"[from pm.py] PM approved {short} -> {approved.get('base')}; the coordinator's merge helper {hname} is "
            f"landing it in the main checkout. Stay available and do not start new work: if the merge conflicts, the "
            f"conflict list comes back to you to resolve in your worktree (commit, then report review again).",
            f"[from pm.py] PM 已批准 {short} -> {approved.get('base')}；协调者本机的合并 helper {hname} 正在主检出合入。"
            f"请保持待命、不要开始新工作：若合并冲突，冲突清单会发回给你在工作树里解决（提交后重新报 review）。")
        if is_self_hosted_task(task):
            send_to_self_hosted(self.ctx, task, msg, kind="cmd.send",
                                idempotency_key=f"land-delegated:{tid}:{short}:{hname}")
        else:
            term = hc_terminal_of(task)
            if term:
                workers.send_async_later(term, msg, task_id=tid, repo=task["repo"], timeout=180, kind="cmd.send")
        refresh_offsite_context(self.ctx, task)

    def _helper_fields(self, prompt_text: str, hname: str, req: Any, repo: str, tid: str, *,
                       timeout: int, parent_pm: bool = False, quiet: bool = False,
                       land_helper: bool = False) -> dict[str, Any]:
        """The `pm.py helper start` options of a PM-delegated exec helper working for task `tid` (`parent_pm`:
        started from no terminal, beside the project's PM)."""
        return {
            **({"parent_pm": True} if parent_pm else {}),
            **({"quiet": True} if quiet else {}),
            **({"land_helper": True} if land_helper else {}),
            "prompt": prompt_text, "brief": None, "name": hname,
            "profile": req.profile, "kind": req.kind, "model": req.model, "effort": req.effort,
            "advisor": req.advisor, "codex_profile": req.codex_profile,
            "timeout": timeout, "cwd": repo, "task": None, "pm": True, "repo": repo,
            "confirmed": bool(req.confirmed), "dry_run": False, "exec_mode": True, "async_": True,
            "for_task": tid,
        }

    # --- triage ---

    def triage(self, req: TriageRequest) -> Landed:
        """PM delegates inspection and safe unblocking of a stuck worker terminal to an async exec helper."""
        tr, ctx = self._tr, self.ctx
        task = self._ledger.load(req.id).raw
        tid = task["id"]
        if self._caller.helper_self_info() or (ctx.pane and not self._caller.is_pm_caller(task)):
            raise self._refuse(tr(f"refused: only the PM may triage {tid}", f"已拒绝：只有 PM 可以发起 {tid} 的排查"))
        if not ctx.pane.startswith("hc:"):
            raise Refused(tr("pm.py triage requires a desktop-app PM ($HC_TERMINAL_ID)",
                             "pm.py triage 需要桌面版 PM（$HC_TERMINAL_ID）"))
        term = hc_terminal_of(task)
        if not term or "/" in term:
            raise Refused(tr(f"{tid} has no local herdr-core terminal to triage",
                             f"{tid} 没有可排查的本机 herdr-core 终端"))
        info = ctx.hc.get_raw(term, errors=True) or {}
        if info.get("state") != "live":
            raise Refused(tr(f"{tid}: worker terminal hc:{term} is not live ({info.get('state') or 'gone'}); "
                             f"run `pm.py reattach {tid}` instead",
                             f"{tid}：worker 终端 hc:{term} 未在运行（{info.get('state') or 'gone'}）；请改用 `pm.py reattach {tid}`"))
        repo = task["repo"]
        worktree = task.get("worktree") or ""
        task_dir = safe_workspace_dir(task_workspace_dir(task, store=ctx.store))
        done = Landed(task_id=tid)
        screen = ctx.hc.read(term)
        dialog = agy_workspace_dialog(screen)
        kind = (task.get("worker") or {}).get("kind") or task.get("kind") or ""
        if agy_confirmation_menu(screen, agent_kind=kind) and not known_prompt_action(screen, agent_kind=kind)[1] and not (
            dialog and task_dir and same_workspace_dir(dialog[0], task_dir)
        ):
            workers = Workers(ctx)
            message = workers.agy_startup_message(term, "trust" if dialog else "approval")
            workers._hold_startup_dialog(tid, term, message)
            workers._deliver_later(repo, slug=ctx.store.task_project_slug(task))
            done.said.append(("out", f"{tid}: blocked — {message}"))
            return done
        extra = (req.note or "").strip()
        cmd = ctx.procs.pm_command()
        prompt_text = tr(
            f"Triage stuck worker terminal hc:{term} for task {tid} ({task.get('title') or ''}).\n"
            f"- Task worktree: {worktree or '(none)'}\n"
            + (f"- PM note: {extra}\n" if extra else "")
            + f"1. Inspect `hc get {term} --json` and `hc read {term} | tail -60`.\n"
            "2. If it is stuck on a safe known prompt (folder trust for the task's own worktree under ~/.herdr/worktrees/, "
            "CLI update prompt, or a transient retryable error), check the active dialog and exact worktree path before any input. Verify the worker took its brief.\n"
            "3. If it is stuck on quota/rate-limit, auth/login, billing, MCP/hook approval, destructive permission, or a "
            "question needing human input, do NOT click risky options — diagnose clearly.\n"
            f"4. Report a crisp 1-2 sentence conclusion (what happened, whether it resumed, or what decision is needed) via "
            f"`{cmd} helper done --text \"<conclusion>\"`.",
            f"排查卡住的 worker 终端 hc:{term}（任务 {tid}：{task.get('title') or ''}）。\n"
            f"- 任务工作树：{worktree or '（无）'}\n"
            + (f"- PM 补充：{extra}\n" if extra else "")
            + f"1. 查看 `hc get {term} --json` 和 `hc read {term} | tail -60`。\n"
            "2. 如果卡在安全已知提示（~/.herdr/worktrees/ 下本任务工作树的目录信任、CLI 升级提示、或可重试的瞬时错误），"
            "先核对当前弹窗和完整工作树路径，再解卡并确认 worker 已收到任务书。\n"
            "3. 如果卡在配额/限流、登录鉴权、计费、MCP/hook 审批、破坏性权限或需要用户决定的问题，不要乱点确认，直接诊断清楚。\n"
            f"4. 用 1-2 句简明结论（原因、是否已恢复、或需要什么决定）运行 `{cmd} helper done --text \"<结论>\"` 汇报。")
        hname = self._helper_name(f"triage-{tid}", repo)
        fields = self._helper_fields(prompt_text, hname, req, repo, tid, timeout=60)
        fields.update(triage=True, cwd=worktree if ctx.git.is_owned_worktree(worktree) else repo)
        hterm = self._start(fields, done)
        done.said.append(("out", tr(
            f"{tid}: triage delegated to exec helper {hname}" + (f" (hc:{hterm})" if hterm else "") + " (async)",
            f"{tid}：已异步交给执行 helper {hname}" + (f"（hc:{hterm}）" if hterm else "") + " 排查处理")))
        return done

    # --- land ---

    def _stuck(self, repo: str) -> PmError:
        """The merge could not be undone: what the main checkout holds now (exit 5)."""
        git, tr = self.ctx.git, self._tr
        merging = git.run(repo, "rev-parse", "-q", "--verify", "MERGE_HEAD") is not None
        changed = (git.run(repo, "status", "--short", "--untracked-files=no") or "").splitlines()
        head = tr(f"the merge could not be undone; {repo} is left "
                  + ("in the middle of the merge (MERGE_HEAD is set)" if merging else "with uncommitted changes")
                  + ". Look at it and clean it up by hand (`git merge --abort`, or `git status`):",
                  f"合并没能撤销；{repo} " + ("停在合并中途（MERGE_HEAD 还在）" if merging else "留有未提交的改动")
                  + "。请手动查看并清理（`git merge --abort`，或 `git status`）：")
        return PmError(head + "\n" + "\n".join(f"  {line}" for line in changed[:20]), code=LAND_STUCK, stream="stdout")

    def land(self, req: LandRequest) -> Landed:
        """Merge a task's branch in the main checkout, run the project's checks, and commit only when all pass."""
        tr, ctx, git = self._tr, self.ctx, self.ctx.git
        task = self._ledger.load(req.id).raw
        tid = task["id"]
        done = Landed(task_id=tid)
        caller_role = self.verify_caller(task)
        delegated_caller = caller_role in ("worker", "helper")
        self_landing = caller_role == "worker" and bool(ctx.pane and task.get("pane") == ctx.pane)
        approved = task.get("land_approved") if isinstance(task.get("land_approved"), dict) else {}
        message = req.message if req.message is not None else (approved.get("message") or None)
        keep = bool(req.keep or (delegated_caller and approved.get("keep")))
        timeout = req.timeout if req.timeout is not None else (approved.get("timeout") or 600)
        if task.get("landed"):
            raise self._refuse(tr(f"{tid} was already landed as {task['landed'].get('commit', '')}",
                                  f"{tid} 已经合并过了（{task['landed'].get('commit', '')}）"))
        repo, branch = task["repo"], task.get("branch")
        base = git.merge_target(repo, task["base"])
        if not branch:
            raise self._refuse(tr(f"{tid} has no branch to land", f"{tid} 没有可合并的分支"))
        checks = verify_commands_for(
            ctx,
            repo,
            project_slug_val=task.get("project_slug") or None,
            folder_alias=task.get("folder_alias") or None,
        )
        if not checks:  # no file, or only comments
            pslug_val = task.get("project_slug")
            proj_dir = ctx.home.project(pslug_val) if pslug_val else ctx.home.project_for(repo)
            falias = task.get("folder_alias")
            vfile = (proj_dir.root / f"verify.{falias}") if falias and (proj_dir.root / f"verify.{falias}").exists() else proj_dir.verify
            raise self._refuse(tr(
                f"no checks for {Path(repo).name}: write them to {vfile}, one shell command per line "
                "(`#` starts a comment), then land again.",
                f"{Path(repo).name} 没有验证命令：写进 {vfile}，一行一条命令（`#` 开头是注释），再合并。"))

        # Serialize merges per project so parallel workers/helpers never collide in the main checkout.
        land_lock = ctx.home.lock(f"land-{project_slug(repo)}")
        try:
            lock_ctx = file_lock(land_lock, timeout=min(max(float(timeout), 60.0), 600.0),
                                 lock_fn=lock_file, unlock_fn=unlock_file)
            lock_ctx.__enter__()
        except LockTimeoutError:
            raise self._refuse(tr(f"another merge is already running in {Path(repo).name}; retry once it finishes",
                                  f"{Path(repo).name} 里已有另一条合并正在运行，等它结束后重试"))
        try:
            current = git.run(repo, "branch", "--show-current")
            if base != "HEAD" and current != base:
                raise self._refuse(tr(f"{repo} is on {current or 'a detached HEAD'}, not {base}",
                                      f"{repo} 当前在 {current or '游离 HEAD'}，不是 {base}"))
            if git.run(repo, "status", "--porcelain", "--untracked-files=no"):
                raise self._refuse(tr(f"{repo} has uncommitted changes; land merges only into a clean checkout",
                                      f"{repo} 有未提交的改动，主检出干净时才合并"))
            if git.run(repo, "merge-base", "--is-ancestor", branch, "HEAD") is not None:
                raise self._refuse(tr(f"{branch} is already in {base}: `pm.py update {tid} --status merged`",
                                      f"{branch} 已经在 {base} 里了：`pm.py update {tid} --status merged`"))
            merged = git.merge_no_commit(repo, branch)
            if not merged.ok:
                conflicts = git.conflicts(repo)
                if not git.undo_merge(repo):
                    raise self._stuck(repo)
                if not conflicts:  # git refused to start, for example over untracked files in the way
                    raise self._refuse(f"git merge {branch}: {(merged.stderr or merged.stdout).strip()[-600:]}")
                cmd = ctx.procs.pm_command()
                if delegated_caller:
                    head = tr(f"conflicts in {len(conflicts)} files; the merge is aborted. "
                              f"In your worktree run `git merge {base}`, resolve conflicts, commit, then re-run `{cmd} land {tid}`:",
                              f"{len(conflicts)} 个文件有冲突，已中止合并。请在工作树里运行 `git merge {base}`，"
                              f"解完冲突并提交后重新运行 `{cmd} land {tid}`：")
                else:
                    head = tr(f"conflicts in {len(conflicts)} files; the merge is aborted. Merge by hand (playbook §5):",
                              f"{len(conflicts)} 个文件有冲突，已中止合并。按手册 §5 手动合并：")
                raise PmError(head + "\n" + "\n".join(f"  {f}" for f in conflicts), code=LAND_CONFLICTS,
                              stream="stdout")
            # From here on the main checkout is mid-merge: whatever happens, it is committed or undone.
            def stopped(signum: int, frame: Any) -> None:
                raise LandStopped(signum)
            signals = tuple(getattr(signal, s) for s in ("SIGTERM", "SIGINT", "SIGHUP") if hasattr(signal, s))  # no SIGHUP on Windows
            before = {s: signal.signal(s, stopped) for s in signals}
            running: list[Any] = []
            failed, landed, why_commit, signum, undone = None, False, "", 0, False
            try:
                failed = run_checks(repo, checks, timeout, running, env=ctx.env, tr=tr)
                if not failed:
                    committed = git.commit(repo, message or f"merge {branch}: {task['title']}")
                    landed = committed.ok
                    why_commit = (committed.stderr or committed.stdout).strip()[-600:]
            except LandStopped as stop:
                signum = stop.args[0]
            finally:
                for s in signals:
                    signal.signal(s, signal.SIG_IGN)  # a second ^C must not stop the undo half way
                if not landed:
                    stop_group(running[0] if running else None)
                    undone = git.undo_merge(repo)
                for s, handler in before.items():
                    signal.signal(s, handler)
            if not landed:
                if not undone:
                    raise self._stuck(repo)
                if signum:
                    raise PmError(tr(f"stopped by signal {signum}; the merge is aborted",
                                     f"被信号 {signum} 中止，已撤销合并"), code=128 + signum, stream="stdout")
                if not failed:
                    raise PmError(f"git commit: {why_commit}", code=1, stream="stdout")
                check, why, out = failed
                said = (tr(f"check failed ({why}), the merge is aborted: {check}", f"检查失败（{why}），已中止合并：{check}")
                        + "\n" + "\n".join((out or "").rstrip().splitlines()[-20:]))
                msg = tr(f"land: check failed ({why}): {check}", f"land：检查失败（{why}）：{check}")
                self._change(tid, lambda cur, ch: ch.note_on(cur, msg))
                raise PmError(said, code=1, stream="stdout")
            sha = git.run(repo, "rev-parse", "--short", "HEAD")
        finally:
            lock_ctx.__exit__(None, None, None)

        probe_plan = copy.deepcopy(task.get("plan")) if isinstance(task.get("plan"), list) else None
        has_remaining = bool(probe_plan and sync_plan_on_merge({"plan": probe_plan}, advance_next=True))
        if not has_remaining:
            if delegated_caller:
                return self._landed_delegated(done, task, sha, base, branch, checks, caller_role, self_landing, keep)
            return self._landed_by_pm(done, task, sha, base, checks, keep)
        return self._landed_with_steps(done, task, sha, base, branch, checks, caller_role, delegated_caller,
                                       self_landing, keep)

    def _retire_lines(self, task: dict[str, Any], *, keep_active: bool = False) -> list[str]:
        tid = task["id"]
        try:
            return list(Workers(self.ctx).retire(tid, force=False, keep_active=keep_active).lines)
        except PmError as stop:
            return [f"not retired: {stop}. Fix that, then run `pm.py retire {tid}`."]

    def _landed_delegated(self, done: Landed, task: dict[str, Any], sha: str, base: str, branch: str,
                          checks: list[str], caller_role: str, self_landing: bool, keep: bool) -> Landed:
        """No post-merge steps, merged by the worker or exec helper: the hand-written merged record (no reaction
        rows 8-9b; the deliverer reconciles dependents), research, and the worker's cleanup."""
        tr, ctx = self._tr, self.ctx
        tid, repo = task["id"], task["repo"]
        wake_pm = bool(self._projects.app_pm(self.ctx.store.task_project_slug(task) or repo))

        def _land_done_delegated(cur: dict[str, Any], ch: Change) -> None:
            was_auto = isinstance(cur.get("land_approved"), dict) and bool(cur["land_approved"].get("auto_approved"))
            cur["status"] = "merged"
            cur["commit"] = sha
            cur["landed"] = {
                "commit": sha, "base": base, "branch": branch, "at": ctx.clock.now(), "by": caller_role,
                **({"auto_approved": True} if was_auto else {}),
            }
            cur.pop("land_approved", None)
            for f in (*QUESTION_FIELDS, "paused_from", "escalating", "adopting", "auto_review"):
                cur.pop(f, None)
            sync_plan_on_merge(cur, advance_next=False)
            msg = tr(f"status=merged, commit={sha}; landed ({caller_role}): {len(checks)} checks passed",
                     f"status=merged, commit={sha}；已由 {caller_role} 合并：{len(checks)} 条检查通过")
            ch.note_on(cur, msg, source=caller_role,
                       **({"wake": True} if wake_pm else {}),
                       **({"auto_approved": True} if was_auto else {}))

        task = self._change(tid, _land_done_delegated)
        workers = Workers(ctx)
        if wake_pm:
            workers._deliver_later(repo, slug=ctx.store.task_project_slug(task))
        extra = self._research_lines(task)
        if self_landing:
            closed = workers.retire_review(task)
            if closed:
                extra.append(f"{tid}: closed {', '.join(closed)}")
            if task.get("dispatched") and not keep:
                term = hc_terminal_of(task)
                if term:
                    close_later_for(ctx, term, tid, 10, 7200, CLOSED, retire=True)
                    extra.append(tr(f"{tid}: hc:{term} and workspace will retire once this turn ends",
                                    f"{tid}：hc:{term} 和工作树将在本轮结束后自动回收"))
        elif task.get("dispatched") and not keep:
            extra.extend(self._retire_lines(task))
        else:
            closed = workers.retire_review(task)
            if closed:
                extra.append(f"{tid}: closed {', '.join(closed)}")
        parent_id = task.get("parent")
        if parent_id:
            _rollup_ancestors(ctx, parent_id, child_id=tid)
        done.said.append(("out", tr(f"{tid}: merged as {sha} on {base}; {len(checks)} checks passed",
                                    f"{tid}：已合并为 {sha}（{base}），{len(checks)} 条检查通过")))
        self._say_block(done, extra)
        return done

    def _landed_by_pm(self, done: Landed, task: dict[str, Any], sha: str, base: str, checks: list[str],
                      keep: bool) -> Landed:
        """No post-merge steps, merged by the PM or from a plain shell: `update --status merged` with its reactions;
        the reactions' lines follow the merged line (the `<id>: merged` status line is not repeated)."""
        tr, tid = self._tr, task["id"]
        if task.get("land_approved"):
            self._change(tid, lambda cur, _ch: cur.pop("land_approved", None), board=False)
        heard: list[tuple[str, str]] = []
        Updates(self.ctx).update(
            UpdateRequest(id=tid, status="merged", commit=sha, keep=keep,
                          note=tr(f"landed: {len(checks)} checks passed", f"已合并：{len(checks)} 条检查通过")),
            say=lambda text, err=False: heard.append(("err" if err else "out", text)),
        )
        done.said.extend(s for s in heard if s[0] == "err")
        out = "".join(f"{text}\n" for stream, text in heard if stream == "out")
        done.said.append(("out", tr(f"{tid}: merged as {sha} on {base}; {len(checks)} checks passed",
                                    f"{tid}：已合并为 {sha}（{base}），{len(checks)} 条检查通过")))
        done.said.append(("out", "\n".join(out.splitlines()[1:])))  # what retire removed, or why it did not
        return done

    def _landed_with_steps(self, done: Landed, task: dict[str, Any], sha: str, base: str, branch: str,
                           checks: list[str], caller_role: str, delegated_caller: bool, self_landing: bool,
                           keep: bool) -> Landed:
        """Post-merge steps remain: the task stays in progress on its next step; dependents are reconciled now."""
        tr, ctx = self._tr, self.ctx
        tid, repo = task["id"], task["repo"]
        next_info: dict[str, Any] = {}

        def _land_keep_active(cur: dict[str, Any], ch: Change) -> None:
            cur["status"] = "in_progress"
            cur["commit"] = sha
            landed_rec = {"commit": sha, "base": base, "branch": branch, "at": ctx.clock.now()}
            if self_landing:
                landed_rec["by_worker"] = True
            elif delegated_caller:
                landed_rec["by"] = caller_role
            cur["landed"] = landed_rec
            cur.pop("land_approved", None)
            for f in (*QUESTION_FIELDS, "paused_from", "escalating", "adopting", "auto_review"):
                cur.pop(f, None)
            sync_plan_on_merge(cur, advance_next=True)
            done_n, total_n, next_step = plan_progress(cur.get("plan"))
            next_info.update({"done": done_n, "total": total_n, "next": next_step})
            msg = tr(
                f"landed {sha} on {base}: {len(checks)} checks passed ({done_n}/{total_n}, next: {next_step})",
                f"已合并 {sha}（{base}），{len(checks)} 条检查通过（{done_n}/{total_n}，下一步：{next_step}）",
            )
            ch.note_on(cur, msg, source=caller_role if delegated_caller else "pm", wake=False)

        task = self._change(tid, _land_keep_active)
        DependencyWatcher(ctx).reconcile_dependents_of(tid, primary_repo=repo)
        workers = Workers(ctx)
        extra = self._research_lines(task)
        if self_landing:
            # Keep the worker terminal and worktree intact while the worker completes remaining post-merge steps.
            closed = workers.retire_review(task)
            if closed:
                extra.append(f"{tid}: closed {', '.join(closed)}")
        elif task.get("dispatched") and not keep:
            extra.extend(self._retire_lines(task, keep_active=True))
        else:
            closed = workers.retire_review(task)
            if closed:
                extra.append(f"{tid}: closed {', '.join(closed)}")
        done_n, total_n, next_step = next_info.get("done", 0), next_info.get("total", 0), next_info.get("next", "")
        done.said.append(("out", tr(
            f"{tid}: merged as {sha} on {base}; {len(checks)} checks passed (active {done_n}/{total_n}, next: {next_step})",
            f"{tid}：已合并为 {sha}（{base}），{len(checks)} 条检查通过（任务保持进行中 {done_n}/{total_n}，下一步：{next_step}）",
        )))
        if delegated_caller:
            cmd = ctx.procs.pm_command()
            done.said.append(("out", tr(
                f"Continue post-merge steps in {repo}, check off intermediate steps with `{cmd} update {tid} --step-done`, "
                f"and finish with `{cmd} update {tid} --status done --note \"<summary>\"`.",
                f"请在主检出 {repo} 继续执行合后步骤，中间步骤可用 `{cmd} update {tid} --step-done` 打勾，"
                f"全部完成后运行 `{cmd} update {tid} --status done --note \"<总结>\"`。")))
        self._say_block(done, extra)
        return done

    def _research_lines(self, task: dict[str, Any]) -> list[str]:
        collected = Workers(self.ctx).collect_research(task)
        return [f"{task['id']}: collected research: {', '.join(collected)}"] if collected else []

    @staticmethod
    def _say_block(done: Landed, extra: list[str]) -> None:
        """The cleanup lines after the merged line, as one block without surrounding blank lines."""
        text = "".join(f"{line}\n" for line in extra).strip()
        if text:
            done.said.append(("out", text))
