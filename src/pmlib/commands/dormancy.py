"""`pm.py dormancy status|on|off|wake|keep-warm`: the project PM's idle sleep and event wake (Always-on PM P4), on
by default; the user turns it off for a project with `off`. Layer 4."""
from __future__ import annotations

import argparse
import json
from typing import Any

from ..context import Context
from ..errors import PmError, Refused
from ..project.dormancy import DEFAULT_IDLE_S, MAX_IDLE_S, MIN_IDLE_S, for_registration
from ..project.timers import fmt_duration, fmt_ms, parse_duration
from .emit import exit_with
from .timers import resolve_project


def _text(ctx: Context, slug: str, snap: dict[str, Any], now_ms: int) -> str:
    tr = ctx.config.tr
    on = snap["enabled"]
    parts = [f"project {slug}: dormancy {'on' if on else 'off'}"]
    if on:
        parts.append(f"sleeps after {fmt_duration(snap['idle_s'])} idle")
    state = snap["state"]
    parts.append({"awake": tr("PM awake", "PM 在线"), "sleeping": tr("PM resting · a new message wakes it",
                                                                    "PM 休眠中 · 来消息自动唤醒"),
                  "waking": tr("PM waking up", "PM 唤醒中")}[state])
    if state != "awake" and snap.get("since_ms"):
        parts.append(f"since {fmt_ms(int(snap['since_ms']))}")
    if int(snap.get("keep_warm_until_ms") or 0) > now_ms:
        parts.append(f"kept warm until {fmt_ms(int(snap['keep_warm_until_ms']))}")
    last = snap.get("last_wake") or {}
    if last.get("mode"):
        parts.append(f"last wake: {last['mode']}" + (f" ({last['reason']})" if last.get("reason") else ""))
    counts = ", ".join(f"{k}={snap[k]}" for k in ("sleeps", "wakes", "fallbacks") if snap.get(k))
    if counts:
        parts.append(counts)
    return "; ".join(parts)


def cmd_dormancy(a: Any, ctx: Context | None = None) -> None:
    """Show or change whether the project's PM sleeps when idle and wakes on the next inbox event."""
    ctx = Context.from_env() if ctx is None else ctx
    try:
        slug, actor = resolve_project(ctx, getattr(a, "project", None), getattr(a, "repo", ".") or ".")
        sub = getattr(a, "dormancy_cmd", None) or "status"
        if sub != "status" and actor.role != "user":
            raise Refused("only the user changes a project's PM dormancy (from a shell outside the agent terminals)")
        dorm = for_registration(ctx, slug, ctx.store.registration(slug) or {})
        now_ms = int(float(ctx.clock.time()) * 1000)
        if sub == "on":
            idle = parse_duration(a.idle) if a.idle else None
            if idle is not None and not MIN_IDLE_S <= idle <= MAX_IDLE_S:
                raise Refused(f"--idle must be between {fmt_duration(MIN_IDLE_S)} and {fmt_duration(MAX_IDLE_S)}")
            dorm.configure(enabled=True, idle_s=idle if idle is not None else (dorm.read().get("idle_s")
                                                                               or DEFAULT_IDLE_S))
        elif sub == "off":
            dorm.configure(enabled=False)
        elif sub == "wake":
            moved, _ = dorm.request_wake("woken by the user", by="user")
            if not moved and dorm.state() == "awake":
                ctx.out.line(f"project {slug}: the PM is awake")
        elif sub == "keep-warm":
            secs = parse_duration(a.for_)
            if not 0 <= secs <= 24 * 3600:
                raise Refused("--for must be between 0s and 1d")
            dorm.configure(keep_warm_until_ms=now_ms + secs * 1000)
        snap = dorm.snapshot()
    except PmError as err:
        exit_with(ctx, err)
        return
    ctx.out.line(json.dumps({"project": slug, **snap}, ensure_ascii=False) if getattr(a, "json", False)
                 else _text(ctx, slug, snap, now_ms))


def register_dormancy_command(sub):
    dm = sub.add_parser(
        "dormancy",
        help="the project PM sleeps when idle and resumes its session on the next inbox event (on by default)",
    )
    ds = dm.add_subparsers(dest="dormancy_cmd")

    def common(p, top=False):
        # Given before or after the subcommand; a subcommand's own default never overwrites the outer value.
        keep = {} if top else {"default": argparse.SUPPRESS}
        p.add_argument("--project", help="project slug (default: this terminal's project, else the one of --repo)",
                       **keep)
        p.add_argument("--repo", **({"default": "."} if top else keep))
        p.add_argument("--json", action="store_true", **keep)

    common(dm, top=True)
    common(ds.add_parser("status", help="whether dormancy is on, and whether the PM sleeps now"))
    on = ds.add_parser("on", help="let this project's PM sleep after it has been idle (user only)")
    on.add_argument("--idle", metavar="DURATION", help=f"idle time before a sleep (default {DEFAULT_IDLE_S // 60}m)")
    common(on)
    common(ds.add_parser("off", help="keep this project's PM resident again; wakes it if it sleeps (user only)"))
    common(ds.add_parser("wake", help="wake the sleeping PM now (user only)"))
    kw = ds.add_parser("keep-warm", help="hold off the next sleep for a while, e.g. while the project is open")
    kw.add_argument("--for", dest="for_", required=True, metavar="DURATION", help="how long: 10m, 1h")
    common(kw)
