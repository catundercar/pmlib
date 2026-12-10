"""`pm.py timer set|ls|cancel`: durable timers that wake the project's PM through its mailbox. Layer 4."""
from __future__ import annotations

import json
from typing import Any

from ..context import Context
from ..errors import NotFound, PmError, Refused
from ..events.deliver import Delivery
from ..home import project_slug
from ..project.project import ProjectRegistry
from ..store import registration_slug
from ..project.timers import Timers, fmt_duration, fmt_ms, parse_at, parse_duration
from .emit import exit_with
from ._spec import COMMON_PROJECT_REPO_JSON, add_subcommands


class Actor:
    """Who runs a timer command: `user` (a shell outside every agent terminal: the person at the machine), `pm` (the
    registered PM of `slug`) or `worker` (the agent of task `task` in project `slug`)."""

    def __init__(self, role: str, slug: str = "", task: str = "") -> None:
        self.role, self.slug, self.task = role, slug, task

    @property
    def owner(self) -> str:
        """The owner a timer this actor sets gets: always the actor itself, never a name it passes."""
        return {"pm": "pm", "worker": f"task:{self.task}"}.get(self.role, "user")


def caller_actor(ctx: Context) -> Actor:
    """Fail closed: an agent terminal is let in only as the project's PM or as a task's worker. An identity that
    cannot be read, or a terminal that is neither, is refused rather than treated as the person at the machine."""
    if not ctx.pane:
        return Actor("user")
    try:
        rec = ctx.caller.own_pm_record()
        if rec and not rec.get("archived") and registration_slug(rec):
            return Actor("pm", registration_slug(rec))
        task = ctx.caller.own_task
        if task and task.get("id"):
            slug = ctx.store._task_slug(task, ctx.store._reg_index())
            if slug:
                return Actor("worker", slug, str(task["id"]))
    except Exception as err:  # noqa: BLE001 - an identity that cannot be read is no identity
        raise Refused(f"cannot tell whose terminal {ctx.pane} is ({type(err).__name__}); timer commands refused") \
            from None
    raise Refused(f"{ctx.pane} is neither a project's PM nor a task's worker; timers are set by the PM, a worker "
                  "for its own task, or the user from a shell outside the agent terminals")


def resolve_project(ctx: Context, project: str | None, repo: str) -> tuple[str, Actor]:
    """The project a timer command acts on, and who acts. A PM or worker acts on its own project only: naming
    another one is refused, never silently redirected."""
    actor = caller_actor(ctx)
    if project:
        slug = ProjectRegistry(ctx).resolve_project_slug(project)
        if not slug:
            raise NotFound(f"no project {project!r}")
    elif actor.slug:
        slug = actor.slug
    else:
        reg = ProjectRegistry(ctx)
        root = reg.project_root_for(repo) or repo
        slug = reg.resolve_project_slug(root) or project_slug(root)
    if actor.slug and slug != actor.slug:
        raise Refused(f"this terminal belongs to project {actor.slug}; it cannot touch the timers of project {slug}")
    if not ctx.store.has_project(slug):
        raise NotFound(f"no project {slug!r}: run it from the project's folder or pass --project")
    return slug, actor


def _check_task(ctx: Context, slug: str, actor: Actor, task_id: str) -> None:
    """`--task` only points the timer at a task of this project; a worker may name its own task only."""
    if actor.role == "worker" and task_id != actor.task:
        raise Refused(f"a worker sets timers for its own task ({actor.task}), not for {task_id}")
    task = ctx.store.task(task_id)
    if not task:
        raise NotFound(f"no task {task_id!r}")
    if ctx.store._task_slug(task, ctx.store._reg_index()) != slug:
        raise Refused(f"task {task_id} is not in project {slug}")


def _wake_deliverer(ctx: Context, slug: str) -> None:
    """Make the project's deliverer read the timer table again now (it may be sleeping until a later timer), and
    start it if none runs while a PM is there to deliver to."""
    try:
        wake = ctx.home.deliver_wake(slug)
        wake.parent.mkdir(parents=True, exist_ok=True)
        wake.touch()
        reg = ctx.store.registration(slug) or {}
        Delivery(ctx, str(reg.get("repo") or ""), slug=slug).ensure_running()
    except Exception:  # noqa: BLE001 - the timer is stored; the next deliverer that starts fires it
        pass


def _line(ctx: Context, rec: dict[str, Any], now_ms: int) -> str:
    due = int(rec["due_ms"])
    when = fmt_ms(due)
    if rec["state"] == "armed":
        left = (due - now_ms) / 1000
        when += f" (in {fmt_duration(left)})" if left > 0 else " (due)"
    elif rec.get("last_fired_ms"):
        when = f"fired {fmt_ms(int(rec['last_fired_ms']))}"
    every = f"every {fmt_duration(int(rec['interval_ms']) / 1000)}" if rec.get("interval_ms") else "once"
    task = (rec.get("context") or {}).get("task") or ""
    return "\t".join(x for x in (rec["id"], rec["state"], every, when, rec["owner"], task, rec["note"]) if x != "")


def cmd_timer(a: Any, ctx: Context | None = None) -> None:
    """Set, list and cancel the project's durable timers."""
    ctx = Context.from_env() if ctx is None else ctx
    try:
        slug, actor = resolve_project(ctx, getattr(a, "project", None), getattr(a, "repo", ".") or ".")
        timers = Timers(ctx, slug)
        now_ms = timers.now_ms()
        if a.timer_cmd == "set":
            if a.in_ is not None and a.at is not None:
                raise Refused("give --in or --at, not both")
            if a.in_ is None and a.at is None and a.every is None:
                raise Refused("say when: --in 15m, --at 2026-12-06T09:00, or --every 1d")
            interval_s = parse_duration(a.every) if a.every is not None else None
            if a.in_ is not None:
                due_ms = now_ms + parse_duration(a.in_) * 1000
            elif a.at is not None:
                due_ms = parse_at(a.at)
            else:
                due_ms = now_ms + int(interval_s or 0) * 1000
            if a.task:
                _check_task(ctx, slug, actor, a.task)
            who = f"hc:{ctx.hc_terminal}" if getattr(ctx, "hc_terminal", "") else (ctx.pane or "cli")
            conv = ctx.home.project(slug).conversation
            context = {"conversation_offset": conv.stat().st_size if conv.is_file() else 0}
            task_ref = a.task or (actor.task if actor.role == "worker" else "")
            if task_ref:
                context["task"] = task_ref
            rec = timers.set(due_ms=due_ms, note=a.note, interval_s=interval_s, owner=actor.owner, context=context,
                             created_by=who)
            _wake_deliverer(ctx, slug)
            out: Any = rec
            text = f"set: {_line(ctx, rec, now_ms)}"
        elif a.timer_cmd == "cancel":
            # The PM and the user may cancel any timer of the project; a worker only the ones it set.
            rec = timers.cancel(a.id, owner=actor.owner if actor.role == "worker" else None)
            _wake_deliverer(ctx, slug)
            out = rec
            text = f"cancelled: {_line(ctx, rec, now_ms)}"
            if rec.get("withdrawn"):
                text += f"\n  withdrew {rec['withdrawn']} unsent event(s)"
            if rec.get("in_flight"):
                text += f"\n  {rec['in_flight']} earlier event(s) were already being delivered"
        else:
            items = timers.list(include_done=a.all)
            if a.json:
                ctx.out.line(json.dumps({"project": slug, "timers": items}, ensure_ascii=False))
            else:
                for rec in items:
                    ctx.out.line(_line(ctx, rec, now_ms))
                if not items:
                    ctx.out.line(f"no {'timers' if a.all else 'armed timers'} in project {slug}")
            return
    except PmError as err:
        exit_with(ctx, err)
        return
    ctx.out.line(json.dumps(out, ensure_ascii=False) if a.json else text)


def register_timer_command(sub):
    tm = sub.add_parser("timer", help="durable timers: wake the project's PM later through its inbox")
    add_subcommands(tm, "timer_cmd", [
        ("set", "arm a one-shot (--in/--at) or fixed-interval (--every) timer", [
            ("--in", "fire after this long", {"dest": "in_", "metavar": "DURATION"}),
            ("--at", "fire at ISO 8601 time", {"metavar": "TIME"}),
            ("--every", "repeat interval (>= 60s)", {"metavar": "DURATION"}),
            ("--note", "what to look at when it fires", {"required": True}), ("--task", "task id"),
        ]),
        ("ls", "list the project's armed timers", [("--all", True, "include fired, cancelled and failed")]),
        ("cancel", "cancel an armed timer", ["id"]),
    ], common=COMMON_PROJECT_REPO_JSON)
