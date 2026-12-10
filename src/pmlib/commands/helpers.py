"""Temporary read-only and delegated-execution sub-agent commands (`helper start|done|wait|ls|stop`). Layer 4.

Thin CLI adapter over `Helpers(ctx)` in `pmlib/helpers/service.py`.
"""
from __future__ import annotations

import json
import sys
from typing import Any

from ..context import Context
from ..errors import PmError
from ..helpers.advisor import AdviseRequest, Advisor
from ..helpers.config import ADVISOR_MAX_CALLS, ADVISOR_TIMEOUT, update_advisor_config
from ..helpers.service import HelperStartRequest, Helpers
from ._spec import add_args, add_subcommands  # noqa: F401
from ..reports import LocalFacts, ReportClient, helper_done_report
from .emit import exit_with


def _emit_helper_error(ctx: Any, err: PmError) -> None:
    exit_with(ctx, err)


def cmd_helper_start(a: Any, ctx: Any = None) -> dict[str, str] | None:
    ctx = Context.from_env() if ctx is None else ctx
    try:
        res = Helpers(ctx).start(HelperStartRequest.from_args(a))
    except PmError as err:
        _emit_helper_error(ctx, err)
    for line in res.stderr_lines:
        ctx.out.err_line(line)
    if res.dry_run_plan is not None:
        ctx.out.line(json.dumps(res.dry_run_plan, ensure_ascii=False, indent=1))
        return None
    ctx.out.line(res.line)
    return {"name": res.name, "terminal": res.terminal, "result": res.result}


def cmd_helper_done(a: Any, ctx: Any = None) -> None:
    """Mark a helper finished and deliver/notify its owner."""
    ctx = Context.from_env() if ctx is None else ctx
    from_stdin = bool(getattr(a, "stdin", False))
    text = getattr(a, "text", None)
    stdin_text = sys.stdin.read() if (from_stdin and text is None) else None
    try:
        # A `report.helper_done` envelope, applied here (`Helpers.done`: once done, a repeat only says so).
        env = helper_done_report(
            ctx, repo=getattr(a, "repo", None) or ".", task=getattr(a, "task", None),
            name=getattr(a, "name", None), text=text, summary=getattr(a, "summary", None),
            pm=bool(getattr(a, "pm", False)),
        )
        got = ReportClient(ctx).submit(env, local=LocalFacts(stdin_text=stdin_text, from_stdin=from_stdin))
    except PmError as err:
        _emit_helper_error(ctx, err)
    ctx.out.line(str(got.result.get("line") or ""))


def cmd_helper_wait(a: Any, ctx: Any = None) -> None:
    """Wait for one or more helpers (event-driven via ChangeWaiter on owner ledger + hc events)."""
    ctx = Context.from_env() if ctx is None else ctx
    try:
        res = Helpers(ctx).wait(
            list(getattr(a, "names", None) or []),
            wait_any=bool(getattr(a, "any", False)),
            timeout=getattr(a, "timeout", None),
            keep=bool(getattr(a, "keep", False)),
            as_json=bool(getattr(a, "json", False)),
            task=getattr(a, "task", None),
            pm=bool(getattr(a, "pm", False)),
            repo=getattr(a, "repo", None) or ".",
        )
    except PmError as err:
        _emit_helper_error(ctx, err)
    for line in res.lines:
        ctx.out.line(line)
    if res.stderr_line:
        ctx.out.err_line(res.stderr_line)
    if res.exit_code:
        sys.exit(res.exit_code)


def cmd_helper_ls(a: Any, ctx: Any = None) -> None:
    """List helpers for the caller or the whole project, reconciling timeouts/exited terminals first."""
    ctx = Context.from_env() if ctx is None else ctx
    try:
        res = Helpers(ctx).ls(
            show_all=bool(getattr(a, "all", False)),
            active_only=bool(getattr(a, "active", False)),
            task=getattr(a, "task", None),
            pm=bool(getattr(a, "pm", False)),
            repo=getattr(a, "repo", None) or ".",
        )
    except PmError as err:
        _emit_helper_error(ctx, err)
    if getattr(a, "json", False):
        ctx.out.line(json.dumps(res.entries, ensure_ascii=False, indent=2))
        return
    for line in res.lines:
        ctx.out.line(line)


def cmd_helper_stop(a: Any, ctx: Any = None) -> None:
    """Stop one, several, or all running helpers."""
    ctx = Context.from_env() if ctx is None else ctx
    try:
        res = Helpers(ctx).stop(
            list(getattr(a, "names", None) or []),
            stop_all=bool(getattr(a, "all", False)),
            remove=bool(getattr(a, "rm", False)),
            task=getattr(a, "task", None),
            pm=bool(getattr(a, "pm", False)),
            repo=getattr(a, "repo", None) or ".",
        )
    except PmError as err:
        _emit_helper_error(ctx, err)
    for line in res.lines:
        ctx.out.line(line)


def _format_advisor_config_lines(ctx: Context, payload: dict[str, Any], *, target: str | None = None) -> list[str]:
    eff = payload["effective"]
    glob = payload["global"]
    proj = payload["project"]
    avail = ", ".join(p["name"] for p in payload.get("available_profiles") or []) or "-"
    eff_prof = eff["profile"] or ctx.config.tr("off", "关闭")
    glob_prof = glob["profile"] or ctx.config.tr("off", "关闭")
    if target:
        lines = [
            ctx.config.tr(
                f"advisor ({target}): profile={eff_prof}, max_calls={eff['max_calls']} (source={eff['source']})",
                f"advisor（{target}）：档位={eff_prof}，单任务上限={eff['max_calls']}（来源={eff['source']}）",
            ),
        ]
        if proj is None:
            lines.append(ctx.config.tr("  project override: (none)", "  项目覆盖：（无）"))
        else:
            p_prof = (
                ctx.config.tr("(inherit)", "（继承全局）")
                if proj["profile"] is None
                else (proj["profile"] or ctx.config.tr("off", "关闭"))
            )
            p_mc = ctx.config.tr("(inherit)", "（继承全局）") if proj["max_calls"] is None else str(proj["max_calls"])
            lines.append(ctx.config.tr(
                f"  project override: profile={p_prof}, max_calls={p_mc}",
                f"  项目覆盖：档位={p_prof}，单任务上限={p_mc}",
            ))
        lines.append(ctx.config.tr(
            f"  global: profile={glob_prof}, max_calls={glob['max_calls']}",
            f"  全局配置：档位={glob_prof}，单任务上限={glob['max_calls']}",
        ))
    else:
        lines = [
            ctx.config.tr(
                f"advisor (global): profile={eff_prof}, max_calls={eff['max_calls']} (source={eff['source']})",
                f"advisor（全局）：档位={eff_prof}，单任务上限={eff['max_calls']}（来源={eff['source']}）",
            ),
        ]
    lines.append(ctx.config.tr(f"  available profiles: {avail}", f"  可用档位：{avail}"))
    return lines


def cmd_advise_config(a: Any, ctx: Any = None) -> dict[str, Any]:
    """Show, set, or clear global or per-project advisor configuration."""
    ctx = Context.from_env() if ctx is None else ctx
    project = getattr(a, "project", None)
    pm_arg = getattr(a, "pm", None)
    pm_name = pm_arg if isinstance(pm_arg, str) else None
    try:
        payload = update_advisor_config(
            ctx,
            profile=getattr(a, "profile", None),
            max_calls=getattr(a, "max_calls", None),
            clear=bool(getattr(a, "clear", False)),
            project=project,
            pm=pm_name,
            force=bool(getattr(a, "force", False)),
        )
    except PmError as err:
        _emit_helper_error(ctx, err)
    if getattr(a, "json", False):
        ctx.out.line(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        target = project or pm_name
        for line in _format_advisor_config_lines(ctx, payload, target=target):
            ctx.out.line(line)
    return payload


def cmd_advise(a: Any, ctx: Any = None) -> dict[str, Any]:
    """Consult a reusable read-only high-reasoning advisor helper synchronously, or manage advisor config."""
    if getattr(a, "advise_cmd", None) == "config":
        return cmd_advise_config(a, ctx=ctx)
    ctx = Context.from_env() if ctx is None else ctx
    try:
        res = Advisor(ctx).advise(AdviseRequest.from_args(a))
    except PmError as err:
        _emit_helper_error(ctx, err)
    payload = res.to_json_dict()
    if getattr(a, "json", False):
        ctx.out.line(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        ctx.out.line(res.advice)
    return payload


def cmd_helper(a: Any, ctx: Any = None) -> Any:
    dispatch = {
        "start": cmd_helper_start,
        "done": cmd_helper_done,
        "wait": cmd_helper_wait,
        "ls": cmd_helper_ls,
        "stop": cmd_helper_stop,
    }
    fn = dispatch.get(a.helper_cmd)
    if not fn:
        sys.exit(f"unknown helper command: {a.helper_cmd}")
    return fn(a, ctx=ctx)


def register_helper_commands(sub: Any) -> None:
    hl = sub.add_parser("helper", help="start, monitor and collect temporary read-only helper sub-agents")
    _owner = [("--task", "task owner"), ("--pm", True, "PM owner"), ("--repo", "project folder", {"default": "."})]
    add_subcommands(hl, "helper_cmd", [
        ("start", "start a temporary read-only helper under this terminal", [
            ("prompt", "question or read-only task", {"nargs": "?"}), ("--name", "short helper name"),
            ("--brief", "instructions file"), ("--profile", "profile name"), ("--kind", "agent program"),
            ("--model", "model"), ("--effort", "effort"), ("--advisor", "advisor model"),
            ("--codex-profile", "codex profile"), ("--timeout", "timeout in seconds", {"type": int}),
            ("--cwd", "working directory"), ("--task", "active task id"), ("--repo", "project folder", {"default": "."}),
            ("--confirmed", True, "user confirmed deep helper"),
            ("--exec", "PM-only execution helper", {"dest": "exec_mode", "action": "store_true"}),
            ("--async", "deliver brief in background", {"dest": "async_", "action": "store_true"}),
            ("--for-task", "associated task id", {"dest": "for_task"}), ("--dry-run", True, "print plan as JSON"),
        ]),
        ("done", "mark a helper complete and deliver/notify its owner", [
            ("name", "helper name", {"nargs": "?"}), ("--text", "conclusion text"),
            ("--stdin", True, "read from stdin"), ("--summary", "one-line summary"), *_owner,
        ]),
        ("wait", "wait for helper(s) to finish and print their conclusions", [
            ("names", "helper name(s)", {"nargs": "*"}),
            ("mutex", [("--all", True, "wait for all"), ("--any", True, "wait for any")]),
            ("--timeout", "wait timeout in seconds", {"type": int}), ("--keep", True, "keep finished terminals"),
            ("--json", True, "print JSON"), *_owner,
        ]),
        ("ls", "list helpers and concurrency quota", [
            ("--all", True, "entire project"), ("--active", True, "only running"), *_owner, ("--json", True, "output JSON"),
        ]),
        ("stop", "stop running helper(s)", [
            ("names", "helper name(s) or hc address(es)", {"nargs": "*"}),
            ("--all", True, "stop all"), ("--rm", True, "remove hc terminal"), *_owner,
        ]),
    ])


def register_advise_command(sub: Any) -> None:
    adv = add_args(sub.add_parser("advise", help="consult a reusable read-only high-reasoning advisor helper synchronously"), [
        ("--ask", "question to ask"), ("--from-file", "read question from file", {"dest": "from_file"}),
        ("--profile", "advisor profile name"), ("--diff", True, "attach git diff"),
        ("--files", "attach file snippets", {"nargs": "+"}),
        ("--timeout", f"wait timeout (default: {ADVISOR_TIMEOUT})", {"type": int, "default": ADVISOR_TIMEOUT}),
        ("--json", True, "output structured JSON"), ("--force", True, "override max_calls"),
        ("--task", "task id"), ("--pm", True, "consult as PM"), ("--repo", "project folder", {"default": "."}), ("--cwd", "working directory"),
    ])
    add_subcommands(adv, "advise_cmd", [
        ("config", "show, set, or clear global or per-project advisor configuration", [
            ("--show", True, "show config"), ("--profile", "advisor profile name"),
            ("--max-calls", f"consultation cap (default: {ADVISOR_MAX_CALLS})", {"dest": "max_calls", "type": int}),
            ("--clear", True, "clear settings"), ("--project", "project slug/name"),
            ("--pm", "PM name"), ("--force", True, "allow unlisted profile"), ("--json", True, "output JSON"),
        ]),
    ], required=False)
