"""Dispatch helpers: worker command assembly, herdr-core placement, advisor/Fable question text, held tasks,
and dispatch log notes. Layer 3."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Sequence

from ..agents.codex_hooks import worker_hook_args
from ..agents.profiles import fallback_said, worker_summary
from ..context import Context
from ..errors import Refused, SecretDetected
from ..home import project_slug
from ..ledger.ledger import Change, Ledger
from ..ledger.task import Task, hc_terminal_of
from ..memory.layer import native_memory
from ..osutil import clip
from ..procs import skill_dir
from ..project.conversation import Conversation, conversation_events
from ..project.project import ProjectRegistry
from ..secrets.perms import ensure_private_dir
from ..secrets.scan import scan_text
from ..store import registration_slug, write_atomic
from .codex_pool import codex_pool_for


THIN_BRIEF_REFERENCES = skill_dir() / "references"
THIN_BRIEF_CONV_LIMIT = 5
THIN_BRIEF_SNIPPET_CHARS = 160

_THIN_FALLBACK_EN = """[Task: {title}. From the PM ({pane})]

Where: {where}

What the user asked (verbatim):
{ask}

Attachments:
{attachments}

Recent conversation pointers ({conversation_path}):
{conversation_pointers}

PM note:
{note}

{rules}
"""

_THIN_FALLBACK_ZH = """【任务：{title}。来自 PM（{pane}）】

工作位置：{where}

用户原话：
{ask}

附件：
{attachments}

最近对话出处（{conversation_path}）：
{conversation_pointers}

PM 补充：
{note}

{rules}
"""


# What kind of work a thin brief is for (`dispatch --mode`): its working rules and red lines follow from it, so a
# brief never asks for what its own red lines forbid (an audit told to commit, a deployment told not to touch the
# apps it deploys, a merge told not to merge).
BRIEF_MODES = ("code", "readonly", "deploy", "merge")


def brief_rules_for(ctx: Context, *, mode: str = "code", here: bool = False, no_review: bool = False) -> str:
    """The working rules, red lines and deliverable of a thin brief, for its mode, `--here` and `--no-review`."""
    tr = ctx.config.tr
    mode = mode if mode in BRIEF_MODES else "code"
    rules = [
        tr("- Investigate the codebase and facts from first principles before making changes; do not guess.",
           "- 先从第一性原理查清代码与现场再动手，不要猜测。"),
        tr("- If a product decision or the user's confirmation is needed, report `blocked` with clear options.",
           "- 需要产品拍板或用户确认时，报 `blocked` 并给出清晰选项，不要自行臆断。"),
        tr("- Stay within the request; add no scripts, frameworks or abstractions it does not need.",
           "- 严格控制在需求范围内，不加不需要的脚本、框架或抽象层。"),
    ]
    if mode in ("code", "merge") and not no_review:
        rules.append(tr(
            "- Advisor (`pm.py advise`): not for routine edits; only for architecture trade-offs, security "
            "boundaries, concurrency races, or after 2 failed fixes of one problem (2 calls; no `--force` unasked).",
            "- 跨模型顾问（`pm.py advise`）：常规编码不用；仅限架构权衡、安全边界、并发竞态，或同一问题连续 2 次修复失败时"
            "（上限 2 次；未经同意不传 `--force`）。"))
    if no_review:
        rules.append(tr("- No separate review follows: run every check your change touches before you report.",
                        "- 之后没有独立审查：报告前把改动涉及的检查全部跑完。"))
    else:
        rules.append(tr("- Run targeted checks for what you changed and summarize them concisely.",
                        "- 跑完与改动相关的针对性检查并简明汇报。"))
    if here:
        rules.append(tr(
            "- You work in the project's own checkout, shared with others: do not switch branches, stash, reset or "
            "clean anything you did not create.",
            "- 你在项目主目录里就地工作（与他人共用）：不切分支、不 stash、不 reset、不清理不是你创建的文件。"))
    lines = {
        "code": [
            tr("- Do not touch the user's running apps or system settings; test only in isolated directories.",
               "- 不碰用户正在运行的应用或系统设置，测试一律用隔离目录。"),
            tr("- No `git add -A`, no push, no merge.", "- 不用 `git add -A`，不 push，不合并。"),
        ],
        "readonly": [
            tr("- Read-only: change no source, configuration, running app or system setting; probes run in "
               "isolated directories.",
               "- 只读：不改源码、配置、正在运行的应用或系统设置；探针一律放隔离目录。"),
            tr("- No commits except the evidence/report file the request asks for; no push, no merge.",
               "- 除需求要的证据/报告文件外不提交；不 push，不合并。"),
        ],
        "deploy": [
            tr("- Touch only the apps, services, machines and paths this deployment names (install, sync, restart); "
               "nothing else of the user's.",
               "- 只动本次部署点名的应用、服务、机器和路径（安装、同步、重启），用户的其他东西一概不碰。"),
            tr("- Check the deployed version actually runs; if it fails, restore the previous one and say so.",
               "- 部署后确认新版本真的在跑；失败就恢复旧版本并在汇报里写明。"),
            tr("- No `git add -A`; no push or merge unless the request says so.",
               "- 不用 `git add -A`；需求没说就不 push、不合并。"),
        ],
        "merge": [
            tr("- Merge only the branches the request names into the target it names; resolve conflicts only when "
               "certain, else report `blocked`.",
               "- 只把需求点名的分支合进点名的目标分支；冲突有把握才解，否则报 `blocked`。"),
            tr("- No `git add -A`, no force (`reset --hard`, `push -f`) on shared branches; no push unless asked.",
               "- 不用 `git add -A`，共享分支上不做强制操作（`reset --hard`、`push -f`）；没要求就不 push。"),
            tr("- Do not touch the user's running apps or system settings.",
               "- 不碰用户正在运行的应用或系统设置。"),
        ],
    }[mode]
    deliver = {
        "code": tr("Commits: 1–3, conventional style. Write a brief evidence note in `evidence/<topic>/README.md` "
                   "if applicable.",
                   "提交：1–3 个，conventional 风格。必要时在 `evidence/<topic>/README.md` 写简短证据说明。"),
        "readonly": tr("Deliverable: your findings, with evidence, in the report (and in `evidence/<topic>/README.md` "
                       "when the request asks for a file).",
                       "交付：带证据的结论写进汇报（需求要文件时写到 `evidence/<topic>/README.md`）。"),
        "deploy": tr("Deliverable: what was deployed where, how you checked it runs; commits only if the deployment "
                     "needed a change.",
                     "交付：部署了什么、到哪里、怎么确认在跑；只有部署需要改动时才提交。"),
        "merge": tr("Deliverable: the merge commit(s) and the checks run on the result.",
                    "交付：合并提交，以及在合并结果上跑过的检查。"),
    }[mode]
    out = [tr("Investigation & working rules:", "调查与开工要求：")] + rules + [""]
    out += [tr("Red lines (an explicit permission in the user's words or the PM note above, such as to push, merge, "
               "deploy or restart, overrides the matching line; nothing else does):",
               "红线（上面用户原话或 PM 补充里明确授权的事，如 push、合并、部署、重启，以授权为准；其余照旧）：")] + lines
    out += ["", deliver + " " + tr("When done, report as the appended section says, then stop.",
                                   "完成后按末尾追加的「汇报」一段写进台账，然后停下。")]
    return "\n".join(out)


def thin_brief_title(ask: str) -> str:
    """Derive a concise default task title from a `--ask` prompt when no positional title is given."""
    flat = " ".join(str(ask or "").split()).strip()
    if not flat:
        return "Task"
    return clip(flat, 56)


def _load_thin_brief_template(ctx: Context) -> str:
    zh = ctx.config.lang() == "zh"
    fname = "thin-brief-template.zh.md" if zh else "thin-brief-template.md"
    path = THIN_BRIEF_REFERENCES / fname
    try:
        if path.is_file():
            return path.read_text(encoding="utf-8")
    except OSError:
        pass
    return _THIN_FALLBACK_ZH if zh else _THIN_FALLBACK_EN


def recent_conversation_pointers_for(
    ctx: Context,
    repo: str | Path,
    *,
    slug: str = "",
    limit: int = THIN_BRIEF_CONV_LIMIT,
) -> tuple[str, list[str]]:
    """Return `(conversation_path, pointer_lines)` for the most recent user/PM exchanges in this project."""
    conv = Conversation(ctx, repo, slug=slug or None)
    conv_path = conv.path
    events = conversation_events(conv_path) if conv_path.is_file() else []
    turns = [
        e for e in events
        if isinstance(e, dict) and e.get("type") in ("user", "pm") and str(e.get("text") or "").strip()
    ]
    recent = turns[-max(1, int(limit)):]
    lines: list[str] = []
    for e in recent:
        role = ctx.config.tr("User", "用户") if e.get("type") == "user" else "PM"
        seq_part = f"seq #{e['seq']}" if isinstance(e.get("seq"), int) else ""
        at_part = str(e.get("at") or "").strip()
        meta = " / ".join(x for x in (seq_part, at_part) if x)
        snippet = clip(" ".join(str(e.get("text") or "").split()), THIN_BRIEF_SNIPPET_CHARS)
        lines.append(f"- [{meta}] {role}: {snippet}" if meta else f"- {role}: {snippet}")
    return str(conv_path), lines


def assemble_thin_brief_for(
    ctx: Context,
    *,
    repo: str | Path,
    title: str,
    ask: str,
    attachments: Sequence[str] = (),
    note: str = "",
    branch: str | None = None,
    base: str | None = None,
    here: bool = False,
    project_slug_val: str = "",
    mode: str = "code",
    no_review: bool = False,
) -> str:
    """Assemble a thin-dispatch worker brief from the bundled template, verbatim `--ask`, attachments,
    recent conversation pointers, and optional PM `--note` (`pm-stuck-root-fix.md` §3.8 O-b, D4)."""
    tr = ctx.config.tr
    template = _load_thin_brief_template(ctx)
    if here:
        where = tr(f"in-place project directory `{repo}`", f"项目主目录 `{repo}`（就地工作）")
    else:
        base_str = f", based on `{base}`" if base else ""
        base_zh = f"，基于 `{base}`" if base else ""
        where = tr(
            f"the worktree and branch `{branch or ''}`{base_str} created by `pm.py dispatch`",
            f"`pm.py dispatch` 创建的工作树与分支 `{branch or ''}`{base_zh}",
        )
    pane = ctx.pane or "pm.py"
    clean_attachments = [str(p).strip() for p in attachments if str(p or "").strip()]
    if clean_attachments:
        att_lines = []
        for raw in clean_attachments:
            p = Path(raw).expanduser()
            resolved = str(p.resolve()) if p.exists() else raw
            att_lines.append(f"- `{resolved}`")
        att_block = "\n".join(att_lines)
    else:
        att_block = tr("- (none)", "- （无）")

    conv_path, pointer_lines = recent_conversation_pointers_for(ctx, repo, slug=project_slug_val)
    pointers_block = "\n".join(pointer_lines) if pointer_lines else tr("- (no prior conversation)", "- （暂无历史对话）")
    note_clean = str(note or "").strip()
    note_block = note_clean if note_clean else tr("(none)", "（无）")

    out = template
    for key, val in (
        ("{rules}", brief_rules_for(ctx, mode=mode, here=here, no_review=no_review)),  # before the user's words
        ("{title}", str(title or "").strip() or thin_brief_title(ask)),
        ("{pane}", pane),
        ("{where}", where),
        ("{ask}", str(ask or "").strip()),
        ("{attachments}", att_block),
        ("{conversation_path}", conv_path),
        ("{conversation_pointers}", pointers_block),
        ("{note}", note_block),
    ):
        out = out.replace(key, val)
    return out


def write_thin_brief_for(ctx: Context, label: str, content: str) -> Path:
    """Persist an assembled thin brief under `<ledger>/sent/` so review/escalate can read `task['brief']`."""
    findings = scan_text(label, scope="global") + scan_text(content, scope="global")
    if findings:
        refs = ", ".join(dict.fromkeys(str(f["suggested_ref"]) for f in findings))
        raise SecretDetected(
            findings,
            ctx.config.tr(
                f"refused dispatch: suspected secret detected in brief ({len(findings)} match(es); "
                f"suggested handle: {refs}). Store it with `pm.py secret set` and use a `secret://` handle instead.",
                f"已拒绝派活：任务书检测到疑似密钥（{len(findings)} 处；建议句柄：{refs}）。"
                "请先用 `pm.py secret set` 保存并在任务书中改用 `secret://` 句柄。",
            ),
        )
    ensure_private_dir(ctx.home.sent_dir, within=ctx.home.root)
    stamp = int(ctx.clock.time() * 1000)
    safe_label = "".join(c if c.isalnum() or c in "-_" else "-" for c in (label or "task")).strip("-")[:40] or "task"
    path = ctx.home.sent_dir / f"thin-{safe_label}-{stamp}.md"
    write_atomic(path, content.encode("utf-8"), mode=0o600)
    return path


PREAPPROVED = (
    "Fable pre-approved by the user (config.json deep.confirmed)",
    "用户已长期同意用 Fable（config.json deep.confirmed）",
)


def tui_agent_gone_for(ctx: Context, pane: str) -> bool:
    """In the herdr terminal UI: no agent runs in this pane any more (False when the list is not known)."""
    listing = ctx.tui.agents()
    return bool(listing) and pane not in {x.get("pane_id") for x in listing}


def ask_rule_for(ctx: Context) -> str:
    """Said with every Fable question: the way past it is the user's answer, never another model."""
    return ctx.config.tr(
        "Do not switch to another profile or model to get past this question: whether hard is used instead "
        "is the user's answer. Only if the user says Fable is fine from now on, not just this once, set "
        "\"deep\": {\"confirmed\": true} in config.json (references/config.md) and record it with `pm.py decide`.",
        "不要为了绕开这个问题改用别的档位或模型：要不要改用 hard 由用户回答。只有用户明确说以后都可以用 Fable（不是只这一次），"
        "才在 config.json 里设置 \"deep\": {\"confirmed\": true}（见 references/config.md），并用 `pm.py decide` 记下。",
    )


def no_fable_answer_for(ctx: Context, profile: str) -> str:
    """The question card's answer for a user who has no Fable at all."""
    return ctx.config.tr(
        f'No Fable: use {profile} without the advisor, and set "fable": false in config.json',
        f'没有 Fable：改用不带 advisor 的 {profile}，并在 config.json 里设置 "fable": false',
    )


def advisor_refused_for(ctx: Context, a: Any) -> str:
    return ctx.config.tr(
        f"this account has not agreed to Fable's billing yet, or cannot use Fable at all. Billing: run /model "
        f"fable once in any Claude session. No Fable: use hard without the advisor (`--profile "
        f"{a.profile or 'hard'} --advisor none`), and set \"fable\": false in config.json so that hard runs "
        f"without it and no Fable is used again.",
        f"这个账号还没同意 Fable 计费，或者根本用不了 Fable。计费的问题：在任意 Claude 会话里运行一次 /model fable。"
        f"没有 Fable：改用不带 advisor 的 hard（`--profile {a.profile or 'hard'} --advisor none`），"
        f"并在 config.json 里设置 \"fable\": false，以后 hard 不带 advisor，也不会再用 Fable。",
    )


def hold_exited_for(
    ctx: Context,
    task_id: str,
    spec: Any,
    seen: str,
    place: dict[str, Any] | None = None,
    *,
    emitted_lines: Iterable[str] = (),
) -> None:
    """A worker started with an advisor exited at once: block the task with a question and raise `Refused`."""
    answers = [
        ctx.config.tr("I ran /model fable: dispatch again", "已运行 /model fable，重新派发"),
        no_fable_answer_for(ctx, "hard"),
    ]
    msg = (
        ctx.config.tr(
            f"status=blocked; the worker exited at once with advisor {spec.advisor} (its screen: {seen}). ",
            f"status=blocked；带 advisor {spec.advisor} 起的 worker 一启动就退出了（屏幕：{seen}）。",
        )
        + advisor_refused_for(ctx, spec)
    )

    def _hold(cur: Task | None, ch: Change) -> dict[str, Any]:
        assert cur is not None
        raw = cur.raw
        raw.update(status="blocked", held="advisor", options=answers, pane=ctx.pane)
        if place:
            raw["held_in"] = place
        ch.note_on(raw, msg, options=answers)
        return raw

    Ledger(ctx).change(task_id, _hold)
    raise Refused(
        ctx.config.tr(
            f"{task_id}: blocked. The worker exited at once with --advisor {spec.advisor}: ",
            f"{task_id}：已标成 blocked。带 --advisor {spec.advisor} 的 worker 一启动就退出了：",
        )
        + advisor_refused_for(ctx, spec)
        + ctx.config.tr(
            " Then run the same dispatch again; it reuses this task and its worktree.",
            "之后再运行同一条 dispatch，会接着用这个任务和它的工作树。",
        ),
        payload={"emitted_lines": list(emitted_lines)} if emitted_lines else None,
    )


def held_task_for(
    ctx: Context,
    repo: str,
    branch: str | None,
    title: str | None = None,
    *,
    project_slug_val: str | None = None,
) -> dict[str, Any] | None:
    """The task dispatch registered for this branch without a worker at work in it."""
    def same(t: dict[str, Any]) -> bool:
        if branch:
            return t.get("branch") == branch
        return (
            bool(title)
            and not t.get("branch")
            and bool(t.get("held_here") or t.get("in_place"))
            and t.get("title") == title
        )

    def same_project(t: dict[str, Any]) -> bool:
        if repo and t.get("repo") == repo:
            return True
        return bool(project_slug_val and t.get("project_slug") == project_slug_val and not t.get("repo"))

    return next(
        (
            t for t in Ledger(ctx).raw_tasks()
            if t.get("held") and t.get("status") == "blocked" and same_project(t) and same(t)
        ),
        None,
    )


def dispatch_note_for(ctx: Context, spec: Any) -> str:
    text = f"dispatched to {spec.name} ({worker_summary(spec)})"
    if spec.advisor_dropped:
        text += ctx.config.tr(
            f"; {spec.kind} takes no advisor, advisor {spec.advisor_dropped} left out",
            f"；{spec.kind} 没有 advisor 参数，已忽略 advisor {spec.advisor_dropped}",
        )
    pool = getattr(spec, "pool_said", "")
    return (
        text
        + fallback_said(spec, tr_fn=ctx.config.tr)
        + (f"; {pool}" if pool else "")
        + ("; " + ctx.config.tr(*PREAPPROVED) if getattr(spec, "preapproved", False) else "")
    )


def worker_argv_for(
    ctx: Context,
    spec: Any,
    reads: Iterable[str | Path] = (),
    repo: str | Path | None = None,
    extra: Sequence[str] = (),
    wrap: bool = False,
    memory: bool = True,
    writes: Iterable[str | Path] = (),
    *,
    slug: str | None = None,
    local_cwd: str | Path | None = None,
) -> list[str]:
    """Assemble a worker's command line from `spec`, `reads`, `repo`, `extra`, `wrap`, `memory`, and `writes`."""
    reg_target = slug or repo
    codex_rec = ProjectRegistry(ctx).pm_record(reg_target) if (spec.kind == "codex" and reg_target) else None
    pool_target = repo or (ctx.home.project(slug).root if slug else None)
    pool_active = bool(codex_pool_for(ctx, pool_target)) if (spec.kind == "codex" and pool_target) else False
    mine: dict[str, Any] = {}
    if memory:
        worker_name = getattr(spec, "name", None) or getattr(spec, "branch", None) or ""
        create_mem = not getattr(spec, "dry_run", False)
        if getattr(ctx, "_legacy", False):
            mine = native_memory(spec.kind, repo, "worker", worker_name, create=create_mem)
        else:
            rec_slug = slug or (registration_slug(ProjectRegistry(ctx).pm_record(repo)) if repo else "")
            if rec_slug and (not repo or project_slug(repo) != rec_slug):
                mem_root: Path | None = ctx.home.project(rec_slug).memory
            else:
                mem_root = ctx.home.memory_dir(repo) if repo else None
            mine = ctx.agents.native_memory_settings(spec.kind, mem_root, "worker", worker_name, create=create_mem)
    return ctx.agents.worker_argv(
        spec,
        reads,
        extra=[*worker_hook_args(ctx, spec.kind, local_cwd, repo), *extra],
        wrap=wrap,
        codex_rec=codex_rec,
        codex_pool_active=pool_active,
        memory_settings=mine,
        writes=writes,
    )


def worker_argv(
    a: Any,
    reads: Iterable[str | Path] = (),
    repo: str | Path | None = None,
    extra: Sequence[str] = (),
    wrap: bool = False,
    memory: bool = True,
    writes: Iterable[str | Path] = (),
    *,
    slug: str | None = None,
) -> list[str]:
    return worker_argv_for(Context.from_env(), a, reads=reads, repo=repo, extra=extra, wrap=wrap, memory=memory, writes=writes, slug=slug)


def worker_placement_for(ctx: Context) -> list[str]:
    """How `hc run` places a worker: as a sub-agent of the PM's terminal, outliving it."""
    return ["--parent", ctx.pane[3:], "--outlive-parent", "--no-notify"] if ctx.pane.startswith("hc:") else ["--no-parent"]


def worker_placement() -> list[str]:
    return worker_placement_for(Context.from_env())


def review_placement_for(ctx: Context, task: Any, fallback_pane: str = "") -> list[str]:
    """How `hc run` places a reviewer: under the reviewed task's live hc worker terminal, else PM terminal."""
    raw = task.raw if isinstance(task, Task) else task
    worker = hc_terminal_of(raw) if isinstance(raw, dict) else ""
    if worker and "/" not in worker:
        info = ctx.hc.get(worker)
        if info is not None and info.is_live:
            return ["--parent", worker, "--no-notify"]
    if ctx.pane.startswith("hc:") and ctx.pane[3:] != worker:
        return ["--parent", ctx.pane[3:], "--no-notify"]
    pm_pane = fallback_pane if (fallback_pane or "").startswith("hc:") else ""
    if not pm_pane and isinstance(raw, dict) and raw.get("repo"):
        pm_pane = (ProjectRegistry(ctx).hc_pm(raw["repo"]) or {}).get("pane_id") or ""
    if pm_pane.startswith("hc:") and pm_pane[3:] != worker:
        return ["--parent", pm_pane[3:], "--no-notify"]
    return ["--no-parent"]


def review_placement(task: Any, fallback_pane: str = "") -> list[str]:
    return review_placement_for(Context.from_env(), task, fallback_pane=fallback_pane)
