"""Cross-model Advisor mode (`pm.py advise`): persistent, read-only, multi-turn advisor helper per task/owner.

Reuses `pmlib/helpers` terminal spawning, labels (`helper.of`, `helper`, `helper.project`, `helper.mode=advisor`),
ownership/depth guards, wait-guard locking, and parent task `land`/`retire` cleanup. Zero globals, zero `sys.exit`,
zero `print`. Layer 3.
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from ..agents.base import HOOKED_KINDS, terminal_kind
from ..agents.profiles import WorkerSpec
from ..agents.reads import docs_line
from ..caller import Caller
from ..context import Context
from ..errors import NotFound, Refused
from ..events import stalls as stalls_mod
from ..events.deliver import Delivery
from ..ledger.ledger import Change, Ledger, slugify
from ..ledger.task import Task, hc_terminal_of
from ..messaging.address import parse_legacy_endpoint
from ..messaging.typist import unblock_endpoint
from ..osutil import clip
from ..project.project import ProjectRegistry
from ..secrets.perms import ensure_private_dir, is_within_root, tighten_private_file
from ..store import file_lock, lock_file, replace_task_file, unlock_file, write_atomic
from ..agents.trust import safe_workspace_dir, workspace_trust_allowed
from ..terminals.hc import terminal_has_active_report, terminal_record_status
from ..terminals.screen import classify_stuck_screen, known_prompt_action
from ..workers.send import (
    deliver_failure_reason,
    deliver_now_for,
    terminal_envelope,
    took_in,
    worker_endpoint,
)
from ..workers.service import Workers
from .config import (
    ADVISOR_DIFF_MAX,
    ADVISOR_DIFF_STAT_MAX,
    ADVISOR_FILE_MAX,
    ADVISOR_FILES_TOTAL_MAX,
    ADVISOR_HELPER_NAME,
    ADVISOR_TIMEOUT,
    HELPER_SCREEN_LINES,
    advisor_max_calls_for,
    advisor_timeout_for,
    helper_env_for,
    helper_hc_name_for,
    helper_placement_for,
    helpers_max_for,
    helpers_project_max_for,
    helpers_timeout_for,
    resolve_advisor_spec,
)
from .records import (
    _helper_owner_ledger_paths_for,
    _match_helper,
    finalize_helper_for,
    helper_entries,
    helper_excerpt,
    helper_result_text,
    helper_wait_guard_for,
    project_active_counts_for,
    reconcile_owner_helpers_for,
    reconcile_project_helpers_for,
    update_helper_owner_for,
)
from .service import Helpers


@dataclass
class AdviseRequest:
    """Typed input for `Advisor.advise` (`pm.py advise`)."""

    ask: str | None = None
    from_file: str | None = None
    profile: str | None = None
    max_calls: int | None = None
    diff: bool = False
    files: tuple[str, ...] = ()
    timeout: int | None = None
    as_json: bool = False
    force: bool = False
    task: str | None = None
    pm: bool = False
    repo: str = "."
    cwd: str | None = None

    @classmethod
    def from_args(cls, a: Any) -> AdviseRequest:
        raw_files = getattr(a, "files", None) or ()
        return cls(
            ask=getattr(a, "ask", None),
            from_file=getattr(a, "from_file", None),
            profile=getattr(a, "profile", None),
            max_calls=getattr(a, "max_calls", None),
            diff=bool(getattr(a, "diff", False)),
            files=tuple(str(p) for p in raw_files if str(p)),
            timeout=getattr(a, "timeout", None),
            as_json=bool(getattr(a, "json", False)),
            force=bool(getattr(a, "force", False)),
            task=getattr(a, "task", None),
            pm=bool(getattr(a, "pm", False)),
            repo=getattr(a, "repo", None) or ".",
            cwd=getattr(a, "cwd", None),
        )


@dataclass(frozen=True)
class AdviseResult:
    """Structured outcome of `Advisor.advise`."""

    advice: str
    calls_used: int
    max_calls: int
    helper: str
    profile: str
    terminal: str
    reused: bool
    result: str

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "advice": self.advice,
            "calls_used": self.calls_used,
            "max_calls": self.max_calls,
            "helper": self.helper,
            "profile": self.profile,
            "terminal": f"hc:{self.terminal}" if self.terminal else "",
            "reused": self.reused,
        }


def _truncate_block(text: str, limit: int, label: str) -> str:
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + f"\n... [{label} truncated: showing {limit} of {len(text)} chars]"


def _collect_diff_context(ctx: Context, cwd: Path, base: str = "") -> str:
    """Collect controlled-length `git diff --stat` + `git diff` from `cwd`."""
    stat = ctx.git.run(cwd, "diff", "--stat", "HEAD")
    diff = ctx.git.run(cwd, "diff", "HEAD")
    scope_label = "git diff HEAD"
    if stat is None and diff is None:
        # Unborn branch (no HEAD commit yet) or fallback.
        stat = ctx.git.run(cwd, "diff", "--stat")
        diff = ctx.git.run(cwd, "diff")
        scope_label = "git diff"
    if not (stat or "").strip() and not (diff or "").strip() and base:
        cur_branch = ctx.git.run(cwd, "branch", "--show-current") or ""
        if cur_branch and cur_branch != base:
            b_stat = ctx.git.run(cwd, "diff", "--stat", f"{base}...HEAD")
            b_diff = ctx.git.run(cwd, "diff", f"{base}...HEAD")
            if (b_stat or "").strip() or (b_diff or "").strip():
                stat, diff = b_stat, b_diff
                scope_label = f"git diff {base}...HEAD (working tree clean)"
    stat_text = (stat or "").strip()
    diff_text = (diff or "").strip()
    if not stat_text and not diff_text:
        return f"### Workspace Diff ({scope_label})\n(no changes)"
    parts = [f"### Workspace Diff ({scope_label})"]
    if stat_text:
        parts.append("```text\n" + _truncate_block(stat_text, ADVISOR_DIFF_STAT_MAX, "git diff --stat") + "\n```")
    if diff_text:
        parts.append("```diff\n" + _truncate_block(diff_text, ADVISOR_DIFF_MAX, "git diff") + "\n```")
    return "\n\n".join(parts)


def _collect_files_context(ctx: Context, cwd: Path, paths: Sequence[str]) -> str:
    """Read and pack controlled-length snippets for `--files`."""
    if not paths:
        return ""
    sections: list[str] = ["### Attached Files"]
    remaining = ADVISOR_FILES_TOTAL_MAX
    for raw in paths:
        p = Path(raw).expanduser()
        target = p if p.is_absolute() else (cwd / p)
        if not target.exists() or not target.is_file():
            raise Refused(ctx.config.tr(
                f"advisor --files path not found or not a file: {raw}",
                f"advisor --files 指定的文件不存在或不是普通文件：{raw}",
            ))
        try:
            display = str(target.resolve().relative_to(cwd.resolve()))
        except ValueError:
            display = str(target)
        try:
            data = target.read_bytes()
        except OSError as exc:
            raise Refused(ctx.config.tr(
                f"cannot read file {raw}: {exc}",
                f"无法读取文件 {raw}：{exc}",
            ))
        if b"\x00" in data[:8192]:
            sections.append(f"#### `{display}`\n[binary file omitted: {len(data)} bytes]")
            continue
        if remaining <= 0:
            sections.append(f"#### `{display}`\n[omitted: total --files budget ({ADVISOR_FILES_TOTAL_MAX} chars) reached]")
            continue
        text = data.decode("utf-8", errors="replace")
        cap = min(ADVISOR_FILE_MAX, remaining)
        clipped = _truncate_block(text, cap, f"file {display}")
        remaining -= min(len(text), cap)
        sections.append(f"#### `{display}`\n```\n{clipped}\n```")
    return "\n\n".join(sections)


def _advisor_calls_of(rec: Mapping[str, Any] | None, *, owner_kind: str = "task") -> int:
    if not isinstance(rec, Mapping):
        return 0
    if owner_kind == "pm":
        usage = rec.get("advisor_usage")
        meta = usage if isinstance(usage, Mapping) else rec.get("advisor")
    else:
        meta = rec.get("advisor")
    if not isinstance(meta, Mapping):
        return 0
    try:
        n = int(meta.get("calls") or 0)
        return n if n > 0 else 0
    except (TypeError, ValueError):
        return 0


def _update_owner_advisor_meta(
    ctx: Context,
    owner_kind: str,
    owner_id: str,
    slug: str,
    mutate_fn: Callable[[dict[str, Any]], Any],
    *,
    task_note: str | None = None,
) -> dict[str, Any] | None:
    """Atomically mutate runtime advisor usage metadata (`advisor` on tasks; `advisor_usage` on PM registrations)."""
    if owner_kind == "pm":
        def _reg(cur: dict[str, Any] | None) -> dict[str, Any] | None:
            if cur is None:
                return None
            rec = dict(cur)
            raw_usage = rec.get("advisor_usage")
            if isinstance(raw_usage, dict):
                meta = dict(raw_usage)
            else:
                legacy = rec.get("advisor")
                meta = dict(legacy) if (isinstance(legacy, dict) and "calls" in legacy and "helper" in legacy) else {}
            if not mutate_fn(meta):
                return None
            rec["advisor_usage"] = meta
            return rec

        return ctx.store.change_registration(slug, _reg)

    def _task(cur: Task | None, ch: Change) -> dict[str, Any] | None:
        if cur is None:
            return None
        task = cur.raw
        meta = dict(task.get("advisor") or {}) if isinstance(task.get("advisor"), dict) else {}
        if not mutate_fn(meta):
            return None
        task["advisor"] = meta
        if task_note:
            ch.note(task_note)
        return task

    updated = Ledger(ctx).change(owner_id, _task)
    return updated.raw if isinstance(updated, Task) else updated


def _extract_screen_reply(before: str, after: str) -> str:
    """Extract newly rendered terminal screen lines after a turn, falling back to cleaned tail."""
    after_lines = [ln.rstrip() for ln in str(after or "").splitlines()]
    while after_lines and not after_lines[0].strip():
        after_lines.pop(0)
    while after_lines and not after_lines[-1].strip():
        after_lines.pop()
    if not after_lines:
        return ""
    before_lines = [ln.rstrip() for ln in str(before or "").splitlines()]
    while before_lines and not before_lines[0].strip():
        before_lines.pop(0)
    while before_lines and not before_lines[-1].strip():
        before_lines.pop()
    if before_lines and len(after_lines) > len(before_lines) and after_lines[:len(before_lines)] == before_lines:
        delta = [ln for ln in after_lines[len(before_lines):] if ln.strip()]
        if delta:
            return "\n".join(delta).strip()
    return "\n".join(after_lines[-HELPER_SCREEN_LINES:]).strip()


def _is_term_live(info: Mapping[str, Any] | None) -> bool:
    if not isinstance(info, Mapping) or not info or info.get("error"):
        return False
    if info.get("state") != "live":
        return False
    if info.get("reported") and not terminal_has_active_report(info):
        return False
    return True


class Advisor:
    """Layer 3 service implementing cross-model `pm.py advise` on top of `Helpers`."""

    def __init__(self, ctx: Context) -> None:
        self.ctx = ctx
        self._helpers = Helpers(ctx)
        self._workers = Workers(ctx)

    @property
    def _caller(self) -> Caller:
        return self.ctx.caller if self.ctx.caller is not None else Caller(self.ctx)

    def _opening_brief(
        self,
        name: str,
        owner_id: str,
        cwd: Path,
        result_path: Path,
        round_num: int,
        question_block: str,
    ) -> str:
        cmd = self.ctx.procs.pm_command()
        rpath = str(result_path)
        docs = docs_line(herdr_docs=self.ctx.herdr_docs, tr_fn=self.ctx.config.tr)
        return self.ctx.config.tr(
            f"[Advisor Helper {name} for {owner_id}]\n\n"
            f"Working directory: {cwd}\n"
            "System Preamble (STRICTLY READ-ONLY ADVISOR):\n"
            "- Role: high-reasoning technical advisor for architecture trade-offs, security boundaries, "
            "concurrency/race diagnosis, and root-cause debugging guidance.\n"
            "- STRICTLY READ-ONLY: NEVER edit or write repository files, run mutating shell commands, "
            "create branches, make commits, register ledger tasks, or start nested helpers.\n"
            "- Keep this session alive across multiple consultation rounds for this task (prompt cache preserved); "
            "do NOT exit after answering.\n"
            "- Be concise, concrete, and directly actionable (point to exact files, invariants, and trade-offs).\n"
            f"- Delivery: write your advice to `{rpath}` and run `{cmd} helper done` (or reply directly in your final message).\n\n"
            f"=== Advisor Round #{round_num} ===\n"
            f"{question_block}\n" + docs,
            f"【只读顾问 helper {name}，归属 {owner_id}】\n\n"
            f"工作目录：{cwd}\n"
            "系统前言（严格只读顾问）：\n"
            "- 角色：高推理技术顾问，只负责分析、架构权衡、安全边界判断、复杂并发/竞态排查与根因排错指导。\n"
            "- 严格只读：严禁修改/写入仓库文件、执行写操作命令、建分支、提交代码、登记台账任务或再开子 helper。\n"
            "- 本会话将在当前任务内跨轮次复用以命中 prompt cache；回答完后不要退出，保持空闲等待后续追问。\n"
            "- 回答请精炼、直接、可落地（指出关键文件、不变量与取舍）。\n"
            f"- 回传方式：把本轮建议写进 `{rpath}` 并运行 `{cmd} helper done`（或直接回复最终消息）。\n\n"
            f"=== 顾问咨询第 {round_num} 轮 ===\n"
            f"{question_block}\n" + docs,
        )

    def _followup_prompt(self, result_path: Path, round_num: int, question_block: str) -> str:
        cmd = self.ctx.procs.pm_command()
        rpath = str(result_path)
        return self.ctx.config.tr(
            f"=== Advisor Round #{round_num} (read-only; same task context) ===\n"
            f"{question_block}\n\n"
            f"Write your advice for this round to `{rpath}` and run `{cmd} helper done` "
            "(or reply directly). Do NOT edit repository files or exit.",
            f"=== 顾问咨询第 {round_num} 轮（只读；沿用同任务上下文） ===\n"
            f"{question_block}\n\n"
            f"请把本轮建议写进 `{rpath}` 并运行 `{cmd} helper done`（或直接回复）。"
            "严禁修改仓库文件，回答完不要退出。",
        )

    def _build_question_block(
        self,
        req: AdviseRequest,
        cwd: Path,
        *,
        base: str = "",
    ) -> tuple[str, str]:
        """Return `(ask_summary_text, full_question_block)` validating `--ask`/`--from-file`/`--diff`/`--files`."""
        parts: list[str] = []
        if req.from_file:
            fp = Path(req.from_file).expanduser()
            target = fp if fp.is_absolute() else (cwd / fp)
            if not target.exists() or not target.is_file():
                raise Refused(self.ctx.config.tr(
                    f"--from-file not found: {req.from_file}",
                    f"--from-file 指定的文件不存在：{req.from_file}",
                ))
            parts.append(target.read_text(encoding="utf-8", errors="replace").strip())
        if req.ask:
            parts.append(req.ask.strip())
        ask_text = "\n\n".join(p for p in parts if p)
        if not ask_text:
            raise Refused(self.ctx.config.tr(
                "pm.py advise requires --ask \"<question>\" or --from-file <path>",
                "pm.py advise 必须提供 --ask \"<问题>\" 或 --from-file <路径>（二选一）",
            ))

        blocks: list[str] = [f"### Question\n{ask_text}"]
        if req.diff:
            blocks.append(_collect_diff_context(self.ctx, cwd, base=base))
        if req.files:
            blocks.append(_collect_files_context(self.ctx, cwd, req.files))
        return ask_text, "\n\n".join(blocks)

    def _read_owner_record(self, owner_kind: str, owner_id: str, slug: str) -> dict[str, Any] | None:
        return self.ctx.store.registration(slug) if owner_kind == "pm" else self.ctx.store.task(owner_id)

    def _find_active_advisor(self, rec: Mapping[str, Any] | None) -> dict[str, Any] | None:
        items = helper_entries(rec)
        for h in reversed(items):
            if h.get("mode") == "advisor" and h.get("status") == "running":
                return dict(h)
        return None

    def _resolve_parent_term(self, owner_kind: str, owner_id: str) -> str:
        if self.ctx.pane.startswith("hc:"):
            return self.ctx.pane[3:]
        if owner_kind == "task":
            task_now = self.ctx.store.task(owner_id) or {}
            tterm = hc_terminal_of(task_now)
            if tterm and "/" not in tterm:
                info = self.ctx.hc.get_raw(tterm, errors=True) or {}
                if _is_term_live(info):
                    return tterm
        raise Refused(self.ctx.config.tr(
            "pm.py advise requires a herdr-core terminal ($HC_TERMINAL_ID) or a task with a live local terminal",
            "pm.py advise 需要在 herdr-core 终端（$HC_TERMINAL_ID）里运行，或目标任务有本机在线终端",
        ))

    def _spawn_advisor_helper(
        self,
        *,
        owner_kind: str,
        owner_id: str,
        owner_dir: str,
        repo: str,
        slug: str,
        parent_term: str,
        cwd: Path,
        spec: WorkerSpec,
        result_path: Path,
        round_num: int,
        ask_text: str,
        opening_prompt: str,
    ) -> tuple[str, int]:
        """Spawn a new read-only `advisor` helper terminal under the shared helper lock and deliver its opening brief."""
        name = ADVISOR_HELPER_NAME
        max_owner = helpers_max_for(self.ctx)
        max_proj = helpers_project_max_for(self.ctx)
        idle_ttl = max(helpers_timeout_for(self.ctx), 1800)

        start_lock = self.ctx.home.locks / f"helper-start-{slug}.lock"
        with file_lock(start_lock, timeout=self.ctx.store.lock_timeout, lock_fn=lock_file, unlock_fn=unlock_file):
            reconcile_project_helpers_for(self.ctx, repo, notify=False)
            rec = self._read_owner_record(owner_kind, owner_id, slug)
            if rec is None:
                raise NotFound(self.ctx.config.tr(
                    f"owner record for {owner_id} not found",
                    f"找不到 {owner_id} 的台账记录",
                ))
            existing = helper_entries(rec)
            running_owner = [h for h in existing if h.get("status") == "running"]
            if len(running_owner) >= max_owner:
                who = ", ".join(f"{h['name']} (hc:{h.get('terminal') or '?'})" for h in running_owner)
                raise Refused(self.ctx.config.tr(
                    f"refused: {owner_id} already has {len(running_owner)}/{max_owner} running helpers: {who}. "
                    "Stop one first (`pm.py helper stop <name>`).",
                    f"已拒绝：{owner_id} 已有 {len(running_owner)}/{max_owner} 个运行中的 helper：{who}。"
                    "请先停掉一个（`pm.py helper stop <名字>`）。",
                ))
            active_threads, running_proj = project_active_counts_for(self.ctx, repo)
            total_proj = active_threads + len(running_proj)
            if total_proj >= max_proj:
                raise Refused(self.ctx.config.tr(
                    f"refused: project {slug} is at capacity ({active_threads} active thread(s) + "
                    f"{len(running_proj)} running helper(s) = {total_proj}/{max_proj})",
                    f"已拒绝：项目 {slug} 已达并发上限（{active_threads} 个在跑线程 + {len(running_proj)} 个在跑 helper "
                    f"= {total_proj}/{max_proj}）",
                ))

            try:
                spec, _warn = self._workers.apply_codex_pool(spec, repo, "worker", hold=True)
                ensure_private_dir(result_path.parent, within=self.ctx.home.root, parents_under=self.ctx.home.project(slug).root)
                brief_saved = result_path.parent / f".{name}-brief.md"
                brief_mode = 0o600 if is_within_root(brief_saved, self.ctx.home.root) else None
                write_atomic(brief_saved, opening_prompt.encode("utf-8"), replace_fn=replace_task_file, mode=brief_mode)

                extra = self.ctx.agents.helper_extra_argv(spec.kind, exec_mode=False)
                reads = self.ctx.agents.outside_reads(repo)
                writes = self.ctx.agents.helper_writes(spec.kind, result_path)
                argv = self._workers.worker_argv(spec, reads, repo, extra, wrap=True, memory=False, writes=writes, local_cwd=cwd)

                term_name = helper_hc_name_for(self.ctx, owner_dir, name)
                labels: tuple[str, ...] = (
                    f"helper.of={owner_id}",
                    f"helper={name}",
                    f"helper.project={slug}",
                    "helper.mode=advisor",
                )
                placement = helper_placement_for(self.ctx, parent=parent_term)
                self.ctx.agents.ensure_workspace_trusted(spec.kind, cwd, repo=repo or None)
                made = self.ctx.hc.start_terminal(
                    term_name, cwd, argv, placement,
                    labels=labels,
                    env=helper_env_for(self.ctx, owner_id, name, slug),
                )
            finally:
                self._workers.pool_started(spec, repo)

            if not made:
                raise Refused(self.ctx.config.tr(
                    "hc run failed; advisor helper was not started",
                    "hc run 失败；未能启动 advisor helper",
                ))

            now_ts = self.ctx.clock.time()
            entry: dict[str, Any] = {
                "name": name,
                "terminal": made,
                "parent": parent_term,
                "owner": owner_id,
                "owner_kind": owner_kind,
                "project": slug,
                "mode": "advisor",
                "cwd": str(cwd),
                "status": "running",
                "profile": spec.profile or "",
                "kind": spec.kind,
                "model": spec.model,
                "effort": spec.effort,
                "result": str(result_path),
                "prompt": clip(" ".join(ask_text.split()), 200),
                "started": self.ctx.clock.now_sec(),
                "started_ts": now_ts,
                "last_used_ts": now_ts,
                "timeout": idle_ttl,
                "ended": "",
                "handed": False,
                "turn_base": None,
                "advisor_round": round_num,
                "advisor_done_round": round_num - 1,
                "advisor_busy": True,
                "summary": "",
            }
            if spec.provider:
                entry["provider"] = spec.provider
            start_note = self.ctx.config.tr(
                f"started advisor helper {name} (hc:{made}, {spec.summary()})",
                f"启动只读顾问 helper {name}（hc:{made}，{spec.summary()}）",
            )
            update_helper_owner_for(
                self.ctx, owner_kind, owner_id, slug, lambda items: (items.append(entry), True)[1],
                task_note=start_note if owner_kind == "task" else None,
            )

        seen: dict[str, Any] = {}
        handed = self._workers.send_when_ready(
            made, opening_prompt, tries=30, pause=2, strict=spec.kind in ("claude", "codex"),
            trust=cwd, stop_on_exit=True, kind=spec.kind, seen=seen,
        )
        turn_base = int(seen.get("turn") or 0) if handed else 0

        def _mark_handed(items: list[dict[str, Any]]) -> bool:
            idx = _match_helper(items, term=made, running_only=True)
            if idx < 0:
                return False
            items[idx]["handed"] = bool(handed)
            items[idx]["turn_base"] = turn_base
            return True

        update_helper_owner_for(self.ctx, owner_kind, owner_id, slug, _mark_handed)
        if not handed:
            if seen.get("hook_review"):
                diag = classify_stuck_screen(self.ctx.hc.read(made))
                scr = diag["summary"] or self.ctx.hc.screen_line(made, width=300)
                finalize_helper_for(
                    self.ctx, owner_kind, owner_id, slug, repo, term=made, name=name, status="blocked",
                    summary=scr, kill_term=True, notify=False,
                    note_text=self.ctx.config.tr(
                        f"advisor helper {name} was blocked on Codex Hooks need review (terminal cleaned up): {scr}",
                        f"只读顾问 helper {name} 卡在 Codex Hooks need review（已清理终端）：{scr}",
                    ),
                )
                raise Refused(self.ctx.config.tr(
                    f"advisor helper {name} could not start: Codex requires manual hook review ({scr}). "
                    f"The blocked terminal hc:{made} was closed to avoid orphans; review hooks in Codex and retry `pm.py advise`.",
                    f"只读顾问 helper {name} 未能启动：Codex 需要人工审核 hooks（{scr}）。"
                    f"已自动清理阻塞终端 hc:{made} 以免残留双终端；请先在 Codex 核验 hooks 后再重试 `pm.py advise`。",
                ))
            scr = self.ctx.hc.screen_line(made, width=300)
            finalize_helper_for(
                self.ctx, owner_kind, owner_id, slug, repo, term=made, name=name, status="failed",
                summary=scr, kill_term=True, notify=False,
                note_text=self.ctx.config.tr(
                    f"advisor helper {name} failed to receive opening brief: {scr}",
                    f"只读顾问 helper {name} 未收到开场说明：{scr}",
                ),
            )
            raise Refused(self.ctx.config.tr(
                f"advisor helper {name} (hc:{made}) was not ready to receive its brief. Screen: {scr}",
                f"只读顾问 helper {name}（hc:{made}）未就绪，未能送达开场说明。屏幕：{scr}",
            ))

        Delivery(self.ctx, repo, slug=slug or None).ensure_running()
        return made, turn_base

    def _wait_advisor_round(
        self,
        *,
        owner_kind: str,
        owner_id: str,
        slug: str,
        repo: str,
        term: str,
        spec: WorkerSpec,
        cwd: Path,
        result_path: Path,
        round_num: int,
        pre_turn: int,
        pre_screen: str,
        timeout: int,
    ) -> str:
        """Synchronously wait for round `round_num` on advisor terminal `term` and return its advice text."""
        deadline = self.ctx.clock.monotonic() + max(1.0, float(timeout))
        watch_dirs, watch_files = _helper_owner_ledger_paths_for(self.ctx, owner_kind, owner_id, slug)
        blocked_since: tuple[str, int, float] | None = None
        idle_since: tuple[int, float] | None = None
        auto_unblock_counts: dict[str, int] = {}

        def _mark_round_complete(advice_text: str) -> None:
            summary = helper_excerpt(advice_text)
            now_ts = self.ctx.clock.time()

            def _apply(items: list[dict[str, Any]]) -> bool:
                idx = _match_helper(items, term=term, running_only=False)
                if idx < 0:
                    return False
                items[idx]["advisor_done_round"] = max(round_num, int(items[idx].get("advisor_done_round") or 0))
                items[idx]["advisor_busy"] = False
                items[idx]["last_used_ts"] = now_ts
                if summary:
                    items[idx]["summary"] = summary
                return True

            update_helper_owner_for(self.ctx, owner_kind, owner_id, slug, _apply)

        def _clear_busy() -> None:
            def _apply(items: list[dict[str, Any]]) -> bool:
                idx = _match_helper(items, term=term, running_only=True)
                if idx < 0:
                    return False
                items[idx]["advisor_busy"] = False
                return True

            update_helper_owner_for(self.ctx, owner_kind, owner_id, slug, _apply)

        with helper_wait_guard_for(self.ctx, owner_id):
            with self.ctx.hc.change_waiter(
                watch_dirs, [], files=watch_files, terminals={term},
            ) as changes:
                while True:
                    stall_grace = float(stalls_mod.STALL_GRACE)
                    now_m = self.ctx.clock.monotonic()
                    due = max(0.0, deadline - now_m)

                    rec = self._read_owner_record(owner_kind, owner_id, slug)
                    items = helper_entries(rec)
                    idx = _match_helper(items, term=term, running_only=False)
                    entry = items[idx] if idx >= 0 else {}

                    # Tier 1 / Tier 2: explicit completion (`helper done` or Stop hook).
                    if int(entry.get("advisor_done_round") or 0) >= round_num:
                        advice = helper_result_text(result_path)
                        if advice:
                            return advice

                    info = self.ctx.hc.get_raw(term, errors=True) or {}
                    if info.get("error") and (info.get("error") or {}).get("kind") != "not_found":
                        if now_m >= deadline:
                            _clear_busy()
                            raise Refused(self.ctx.config.tr(
                                f"advisor wait timeout after {timeout}s (hc:{term})",
                                f"等待顾问回复超时（{timeout}s，hc:{term}）",
                            ), code=2)
                        changes.wait(max(0.05, min(due, 1.0)))
                        continue

                    if not _is_term_live(info):
                        advice = helper_result_text(result_path)
                        if not advice:
                            advice = _extract_screen_reply(
                                pre_screen, self.ctx.hc.read(term, lines=HELPER_SCREEN_LINES),
                            )
                            if advice:
                                ensure_private_dir(result_path.parent, within=self.ctx.home.root, parents_under=self.ctx.home.project(slug).root)
                                res_mode = 0o600 if is_within_root(result_path, self.ctx.home.root) else None
                                write_atomic(result_path, (advice.rstrip("\n") + "\n").encode("utf-8"),
                                             replace_fn=replace_task_file, mode=res_mode)
                        finalize_helper_for(
                            self.ctx, owner_kind, owner_id, slug, repo, term=term, name=ADVISOR_HELPER_NAME,
                            status="exited", summary=helper_excerpt(advice) if advice else "",
                            kill_term=False, notify=False,
                        )
                        if advice:
                            return advice
                        raise Refused(self.ctx.config.tr(
                            f"advisor helper (hc:{term}) exited before producing advice",
                            f"只读顾问 helper（hc:{term}）在给出建议前已退出",
                        ))

                    state = terminal_record_status(info)[0]
                    turn = int(info.get("turn") or 0)

                    # File already written while advisor is idle/done -> harvest immediately.
                    if state in ("idle", "done"):
                        file_advice = helper_result_text(result_path)
                        if file_advice:
                            _mark_round_complete(file_advice)
                            return file_advice

                    if state in ("blocked", "error"):
                        idle_since = None
                        if blocked_since is None or blocked_since[0] != state or blocked_since[1] != turn:
                            blocked_since = (state, turn, now_m)
                            due = min(due, stall_grace)
                        elif now_m - blocked_since[2] < stall_grace:
                            due = min(due, stall_grace - (now_m - blocked_since[2]))
                        else:
                            raw_screen = self.ctx.hc.read(term)
                            advisor_dir = safe_workspace_dir(cwd)
                            allow_advisor_trust = bool(advisor_dir) and workspace_trust_allowed(self.ctx.config.read())
                            pkind, keys = known_prompt_action(
                                raw_screen,
                                allow_trust=allow_advisor_trust,
                                trust_dir=advisor_dir or None,
                                agent_kind=spec.kind,
                                require_trust_dir=True,
                            )
                            ep = parse_legacy_endpoint(f"hc:{term}", runtime_hint="hc")
                            if keys and auto_unblock_counts.get(pkind, 0) < 2 and ep is not None:
                                pressed = unblock_endpoint(self.ctx, ep, keys, expected_screen=raw_screen)
                                if pressed:
                                    auto_unblock_counts[pkind] = auto_unblock_counts.get(pkind, 0) + 1
                                    blocked_since = None
                                    due = min(due, stall_grace)
                                    changes.wait(max(0.05, due))
                                    continue
                            diag = classify_stuck_screen(raw_screen)
                            scr = diag["summary"] or self.ctx.hc.screen_line(term, width=240)
                            _clear_busy()
                            raise Refused(self.ctx.config.tr(
                                f"advisor helper (hc:{term}) is {state} ({diag['kind']}): {scr}",
                                f"只读顾问 helper（hc:{term}）处于 {state}（{diag['kind']}）：{scr}",
                            ), code=3)
                    else:
                        blocked_since = None

                    # Tier 3: turn advanced and terminal returned to idle/done.
                    if state in ("idle", "done") and turn > pre_turn and not self.ctx.procs.background_work(info):
                        hooked = (spec.kind or terminal_kind(info)) in HOOKED_KINDS
                        settle_s = min(stall_grace, 2.0) if hooked else min(stall_grace, 1.0)
                        if idle_since is None or idle_since[0] != turn:
                            idle_since = (turn, now_m)
                            due = min(due, settle_s)
                        elif now_m - idle_since[1] < settle_s:
                            due = min(due, settle_s - (now_m - idle_since[1]))
                        else:
                            # Re-check result file once settled (in case Stop hook / helper done just landed).
                            advice = helper_result_text(result_path)
                            if not advice:
                                advice = _extract_screen_reply(
                                    pre_screen, self.ctx.hc.read(term, lines=HELPER_SCREEN_LINES),
                                )
                                if advice:
                                    ensure_private_dir(result_path.parent, within=self.ctx.home.root, parents_under=self.ctx.home.project(slug).root)
                                    res_mode = 0o600 if is_within_root(result_path, self.ctx.home.root) else None
                                    write_atomic(result_path, (advice.rstrip("\n") + "\n").encode("utf-8"),
                                                 replace_fn=replace_task_file, mode=res_mode)
                            if advice:
                                _mark_round_complete(advice)
                                return advice
                    else:
                        idle_since = None

                    if now_m >= deadline:
                        _clear_busy()
                        raise Refused(self.ctx.config.tr(
                            f"advisor wait timeout after {timeout}s (hc:{term}); inspect `hc read {term} | tail -40`",
                            f"等待顾问回复超时（{timeout}s，hc:{term}）；可查看 `hc read {term} | tail -40`",
                        ), code=2)

                    changes.wait(max(0.05, due))

    def advise(self, req: AdviseRequest) -> AdviseResult:
        """Consult a high-reasoning read-only advisor helper synchronously and return its advice."""
        # Depth guard: helpers/advisors can never invoke advise (max depth 1).
        if self._caller.helper_self_info():
            raise Refused(self.ctx.config.tr(
                "refused: a helper/advisor cannot invoke `pm.py advise` (max depth is 1)",
                "已拒绝：helper / advisor 不能再调用 `pm.py advise`（最大深度为 1）",
            ))

        owner_kind, owner_id, owner_dir, repo, slug = self._helpers.resolve_owner(
            task=req.task, pm=req.pm, repo=req.repo, require_owner=True,
        )
        if not repo or not slug or not owner_kind or not owner_id or not owner_dir:
            raise Refused(self.ctx.config.tr("cannot resolve project directory", "无法确定项目目录"))

        caller_role, caller_obj = self._caller.helper_caller_identity()
        if caller_role != "cli":
            self._helpers.authorize_target("start", caller_role, caller_obj, owner_kind, owner_id)

        pm_rec = self.ctx.store.registration(slug) or ProjectRegistry(self.ctx).pm_record(repo)
        spec = resolve_advisor_spec(self.ctx, req.profile, project_rec=pm_rec)
        timeout = req.timeout if req.timeout is not None else advisor_timeout_for(self.ctx)
        if timeout <= 0:
            raise Refused(self.ctx.config.tr(
                "--timeout must be a positive number of seconds",
                "--timeout 必须是正整数秒",
            ))

        task_base = ""
        if req.cwd:
            cwd = Path(req.cwd).expanduser().resolve()
        elif owner_kind == "task":
            task_now = self.ctx.store.task(owner_id) or {}
            task_base = str(task_now.get("base") or "")
            cwd = Path(task_now.get("worktree") or os.getcwd()).resolve()
        else:
            cwd = Path(os.getcwd()).resolve()
        if not cwd.is_dir():
            raise Refused(f"{cwd} is not a directory")

        ask_text, question_block = self._build_question_block(req, cwd, base=task_base)
        parent_term = self._resolve_parent_term(owner_kind, owner_id)
        max_calls = advisor_max_calls_for(self.ctx, project_rec=pm_rec, max_calls=req.max_calls)

        # Serialize consultations per owner so two prompts never interleave on the same advisor terminal.
        advisor_lock = self.ctx.home.locks / f"advisor-{slugify(owner_id) or 'owner'}.lock"
        with file_lock(advisor_lock, timeout=self.ctx.store.lock_timeout, lock_fn=lock_file, unlock_fn=unlock_file):
            reconcile_owner_helpers_for(self.ctx, owner_kind, owner_id, slug, repo, notify=False)
            rec = self._read_owner_record(owner_kind, owner_id, slug)
            if rec is None:
                raise NotFound(self.ctx.config.tr(
                    f"owner record for {owner_id} not found",
                    f"找不到 {owner_id} 的台账记录",
                ))

            calls_before = _advisor_calls_of(rec, owner_kind=owner_kind)
            if calls_before >= max_calls and not req.force:
                raise Refused(self.ctx.config.tr(
                    f"advisor budget exceeded for {owner_id} ({calls_before}/{max_calls} calls used). "
                    "Continue with the advice already received, raise `advisor.max_calls` in config.json, "
                    "or have the PM/user explicitly pass `--force`.",
                    f"任务 {owner_id} 的顾问咨询预算已用尽（已用 {calls_before}/{max_calls} 次）。"
                    "请基于已有建议继续推进，或在 config.json 调整 `advisor.max_calls`，"
                    "或由 PM/用户显式传 `--force` 放行。",
                ))

            round_num = calls_before + 1
            result_path = self.ctx.home.project(slug).helper_dir(owner_dir) / f"{ADVISOR_HELPER_NAME}.md"
            ensure_private_dir(result_path.parent, within=self.ctx.home.root, parents_under=self.ctx.home.project(slug).root)
            # Clear previous round's result file so stale advice can never be read as the current round.
            with contextlib.suppress(OSError):
                if result_path.exists():
                    result_path.unlink()

            active = self._find_active_advisor(rec)
            reused = False
            term = ""
            pre_turn = 0
            pre_screen = ""

            if active is not None:
                cand_term = str(active.get("terminal") or "")
                cand_info = self.ctx.hc.get_raw(cand_term, errors=True) or {}
                if not _is_term_live(cand_info):
                    finalize_helper_for(
                        self.ctx, owner_kind, owner_id, slug, repo, term=cand_term, name=ADVISOR_HELPER_NAME,
                        status="exited", kill_term=False, notify=False,
                    )
                    active = None
                elif active.get("profile") and active.get("profile") != spec.profile:
                    # Caller switched advisor profile: replace the active advisor terminal cleanly.
                    finalize_helper_for(
                        self.ctx, owner_kind, owner_id, slug, repo, term=cand_term, name=ADVISOR_HELPER_NAME,
                        status="stopped", kill_term=True, notify=False,
                    )
                    active = None

            if active is not None:
                term = str(active["terminal"])
                cand_info = self.ctx.hc.get_raw(term, errors=True) or {}
                pre_turn = int(cand_info.get("turn") or 0)
                pre_screen = self.ctx.hc.read(term, lines=HELPER_SCREEN_LINES)
                followup = self._followup_prompt(result_path, round_num, question_block)
                ep = worker_endpoint(term, kind=spec.kind)
                assert ep is not None
                env = terminal_envelope(
                    self.ctx, followup, kind="cmd.advise",
                    task_id=owner_id if owner_kind == "task" else "",
                    repo=repo, target=term,
                )
                now_ts = self.ctx.clock.time()

                def _prep_reuse(items: list[dict[str, Any]]) -> bool:
                    idx = _match_helper(items, term=term, running_only=True)
                    if idx < 0:
                        return False
                    items[idx]["advisor_round"] = round_num
                    items[idx]["advisor_busy"] = True
                    items[idx]["last_used_ts"] = now_ts
                    items[idx]["prompt"] = clip(" ".join(ask_text.split()), 200)
                    return True

                update_helper_owner_for(self.ctx, owner_kind, owner_id, slug, _prep_reuse)
                out = deliver_now_for(
                    self.ctx, ep, env, timeout_s=min(60.0, float(timeout)),
                    accept=lambda it, o: took_in(self.ctx, ep, it, o),
                )
                if out.status == "typed":
                    reused = True
                elif out.status == "endpoint_gone" or not _is_term_live(self.ctx.hc.get_raw(term, errors=True)):
                    # Terminal exited right before reuse: auto-rebuild cleanly.
                    finalize_helper_for(
                        self.ctx, owner_kind, owner_id, slug, repo, term=term, name=ADVISOR_HELPER_NAME,
                        status="exited", kill_term=False, notify=False,
                    )
                    active = None
                    term = ""
                else:
                    def _unbusy(items: list[dict[str, Any]]) -> bool:
                        idx = _match_helper(items, term=term, running_only=True)
                        if idx < 0:
                            return False
                        items[idx]["advisor_busy"] = False
                        items[idx]["advisor_round"] = max(0, round_num - 1)
                        return True

                    update_helper_owner_for(self.ctx, owner_kind, owner_id, slug, _unbusy)
                    why = deliver_failure_reason(self.ctx, out, term)
                    raise Refused(self.ctx.config.tr(
                        f"failed to send follow-up question to advisor hc:{term}: {why}",
                        f"向只读顾问 hc:{term} 发送追问失败：{why}",
                    ))

            if active is None:
                opening = self._opening_brief(
                    ADVISOR_HELPER_NAME, owner_id, cwd, result_path, round_num, question_block,
                )
                term, pre_turn = self._spawn_advisor_helper(
                    owner_kind=owner_kind,
                    owner_id=owner_id,
                    owner_dir=owner_dir,
                    repo=repo,
                    slug=slug,
                    parent_term=parent_term,
                    cwd=cwd,
                    spec=spec,
                    result_path=result_path,
                    round_num=round_num,
                    ask_text=ask_text,
                    opening_prompt=opening,
                )
                pre_screen = ""

            # Prompt delivered: persist incremented budget count now.
            def _bump_calls(meta: dict[str, Any]) -> bool:
                meta["calls"] = round_num
                meta["max_calls"] = max_calls
                meta["profile"] = spec.profile
                meta["helper"] = ADVISOR_HELPER_NAME
                meta["last_at"] = self.ctx.clock.now_sec()
                return True

            _update_owner_advisor_meta(self.ctx, owner_kind, owner_id, slug, _bump_calls)

            advice = self._wait_advisor_round(
                owner_kind=owner_kind,
                owner_id=owner_id,
                slug=slug,
                repo=repo,
                term=term,
                spec=spec,
                cwd=cwd,
                result_path=result_path,
                round_num=round_num,
                pre_turn=pre_turn,
                pre_screen=pre_screen,
                timeout=timeout,
            )

            # Archive this round's advice alongside advisor.md for auditability.
            with contextlib.suppress(OSError):
                tighten_private_file(result_path, within=self.ctx.home.root)
                round_file = result_path.parent / f"{ADVISOR_HELPER_NAME}-round-{round_num}.md"
                ensure_private_dir(round_file.parent, within=self.ctx.home.root, parents_under=self.ctx.home.project(slug).root)
                round_mode = 0o600 if is_within_root(round_file, self.ctx.home.root) else None
                write_atomic(round_file, (advice.rstrip("\n") + "\n").encode("utf-8"), replace_fn=replace_task_file, mode=round_mode)

            if owner_kind == "task":
                excerpt = helper_excerpt(advice, width=180)
                note = self.ctx.config.tr(
                    f"advisor round #{round_num}/{max_calls} ({spec.profile}, hc:{term})"
                    + (f": {excerpt}" if excerpt else ""),
                    f"顾问第 {round_num}/{max_calls} 轮（{spec.profile}，hc:{term}）"
                    + (f"：{excerpt}" if excerpt else ""),
                )
                _update_owner_advisor_meta(self.ctx, owner_kind, owner_id, slug, lambda m: True, task_note=note)

            return AdviseResult(
                advice=advice,
                calls_used=round_num,
                max_calls=max_calls,
                helper=ADVISOR_HELPER_NAME,
                profile=spec.profile,
                terminal=term,
                reused=reused,
                result=str(result_path),
            )
