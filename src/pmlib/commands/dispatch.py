"""Worker dispatch commands (`dispatch`, `register_worker`, `ask_first`, `dispatch_hc`). Layer 4."""
from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any

from ..agents.profiles import WorkerSpec
from ..context import Context
from ..errors import IdentityError, PmError, StoreError
from ..workers.dispatch import BRIEF_MODES
from ..workers.service import DispatchRequest, Workers, _parse_new_plan
from ._spec import add_args
from .emit import exit_with


def _accepts_kwarg(fn: Any, name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return (
        name in sig.parameters
        or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    )


def _request_from_args(a: Any) -> DispatchRequest:
    return DispatchRequest(
        repo_entry=getattr(a, "repo_entry", None),
        project=getattr(a, "project", None),
        title=getattr(a, "title", None),
        repo=getattr(a, "repo", ".") or ".",
        folder=getattr(a, "folder", None),
        branch=getattr(a, "branch", None),
        label=getattr(a, "label", None),
        path=getattr(a, "path", None),
        brief=getattr(a, "brief", None),
        ask=getattr(a, "ask", None),
        attach=list(getattr(a, "attach", None) or ()) or None,
        note=getattr(a, "note", None),
        name=getattr(a, "name", None),
        task=getattr(a, "task", None),
        here=bool(getattr(a, "here", False)),
        tab=getattr(a, "tab", None),
        bug=getattr(a, "bug", "") or "",
        codex_profile=getattr(a, "codex_profile", None),
        dry_run=bool(getattr(a, "dry_run", False)),
        base=getattr(a, "base", None),
        prep=getattr(a, "prep", None),
        parent=getattr(a, "parent", None),
        profile=getattr(a, "profile", None),
        kind=getattr(a, "kind", None),
        model=getattr(a, "model", None),
        effort=getattr(a, "effort", None),
        advisor=getattr(a, "advisor", None),
        confirmed=bool(getattr(a, "confirmed", False)),
        plan=getattr(a, "plan", None),
        step=getattr(a, "step", None),
        outer_plan=getattr(a, "outer_plan", None),
        subplan=getattr(a, "subplan", None),
        no_review=bool(getattr(a, "no_review", False)),
        mode=getattr(a, "mode", None),
        async_=bool(getattr(a, "async_", False)),
        wait=bool(getattr(a, "wait", False)),
        on=getattr(a, "on", None),
        remote_repo=getattr(a, "remote_repo", None),
    )


def dispatch_hc(a: Any, repo: str, brief: str, held: dict[str, Any] | None = None, *, ctx: Any = None) -> None:
    """Layer 4 wrapper over `Workers._dispatch_hc`."""
    ctx = Context.from_env() if ctx is None else ctx
    req = _request_from_args(a)
    spec = WorkerSpec.from_args(a)
    try:
        outer_steps, outer_explicit, sub_steps = _parse_new_plan(ctx, req.plan, req.step, req.outer_plan, req.subplan)
        res = Workers(ctx)._dispatch_hc(
            req, spec, repo, brief, held,
            outer_steps=outer_steps, outer_explicit=outer_explicit, sub_steps=sub_steps,
            stderr_lines=[],
        )
    except (StoreError, IdentityError):
        raise
    except PmError as err:
        if isinstance(err.payload, dict):
            for line in err.payload.get("emitted_lines") or ():
                ctx.out.line(line)
        exit_with(ctx, err)
    for line in res.stderr_lines:
        ctx.out.err_line(line)
    for line in res.lines:
        ctx.out.line(line)


_DEFAULT_DISPATCH_HC = dispatch_hc


def cmd_dispatch(a: Any, ctx: Any = None) -> Any:
    ctx = Context.from_env() if ctx is None else ctx
    req = _request_from_args(a)
    svc = Workers(ctx)
    if dispatch_hc is not _DEFAULT_DISPATCH_HC and ctx.pane.startswith("hc:") and not req.dry_run:
        # Honor test patches on `pm.dispatch_hc` (e.g. test_pm.py:10049) while running the exact validation path.
        orig_dispatch_hc = svc._dispatch_hc

        def _patched_hc(r, spec, repo, brief, held, *, stderr_lines, **_kw):
            for line in stderr_lines:
                ctx.out.err_line(line)
            a.title, a.parent, a.branch, a.brief = r.title, r.parent, r.branch, r.brief
            a.bug, a.label, a.name = r.bug, r.label, r.name
            spec.apply_to(a)
            a.provider, a.pool_said, a.pool_before, a.preapproved = (
                spec.provider, spec.pool_said, spec.pool_before, spec.preapproved
            )
            if _accepts_kwarg(dispatch_hc, "ctx"):
                dispatch_hc(a, repo, brief, held, ctx=ctx)
            else:
                dispatch_hc(a, repo, brief, held)
            return None

        svc._dispatch_hc = _patched_hc  # type: ignore[method-assign]
        try:
            res = svc.dispatch(req)
        except (StoreError, IdentityError):
            raise
        except PmError as err:
            exit_with(ctx, err)
        finally:
            svc._dispatch_hc = orig_dispatch_hc  # type: ignore[method-assign]
        if res is None:
            return None
        for line in res.stderr_lines:
            ctx.out.err_line(line)
        for line in res.lines:
            ctx.out.line(line)
        return res.task_id if res.asked else None

    try:
        res = svc.dispatch(req)
    except (StoreError, IdentityError):
        raise
    except PmError as err:
        if isinstance(err.payload, dict):
            for line in err.payload.get("emitted_lines") or ():
                ctx.out.line(line)
        exit_with(ctx, err)
    for line in res.stderr_lines:
        ctx.out.err_line(line)
    if res.dry_run_plan is not None:
        ctx.out.json(res.dry_run_plan, indent=1)
        return None
    for line in res.lines:
        ctx.out.line(line)
    if res.asked:
        return res.task_id
    return None


def register_dispatch_command(sub):
    add_args(sub.add_parser("dispatch"), [
        ("title", "task title", {"nargs": "?"}), ("--repo", {"default": "."}),
        ("--project", "project to file the task under (default: the calling PM's, else the one owning --repo)"),
        ("--repo-entry", {"action": "append", "metavar": "JSON"}),
        ("--folder", "target folder alias or path"), ("--branch", "new branch"), ("--label", "worktree label"),
        ("--path", "worktree or --here path"), ("--brief", "brief file"), ("--ask", "thin dispatch intent"),
        ("--attach", "attachment file", {"action": "append", "metavar": "FILE"}), ("--note", "short PM note"),
        ("--name", "terminal name"), ("--task", "open ledger task id"), ("--here", True, "work in-place"),
        ("--tab", "tab short name"), ("--bug", "BUG number"), ("--codex-profile", "codex profile"),
        ("--dry-run", True, "print plan as JSON"), "--base", "--prep", ("--parent", "parent task id"),
        ("--profile", "worker profile"), ("--kind", "worker program"), ("--model", "model override"),
        ("--effort", "effort override"), ("--advisor", "advisor model"), ("--confirmed", True, "confirmed deep profile"),
        ("--plan", "outer plan steps", {"action": "append", "metavar": "STEPS"}),
        ("--step", "one outer plan step", {"action": "append", "metavar": "TEXT"}),
        ("--outer-plan", "explicit outer plan steps", {"action": "append", "metavar": "STEPS"}),
        ("--no-review", True, "skip auto review"), ("--mode", "brief mode", {"choices": BRIEF_MODES}),
        ("--on", "remote hc machine", {"metavar": "MACHINE"}), ("--remote-repo", "remote clone path", {"metavar": "PATH"}),
        ("--async", "deliver brief in background (default for desktop PM)", {"dest": "async_", "action": "store_true"}),
        (("--wait", "--sync"), "wait synchronously until the worker receives its brief", {"dest": "wait", "action": "store_true"}),
    ])
