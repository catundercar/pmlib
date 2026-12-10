"""`pm.py outbox ls|send|scan|flush|policy|snooze|mute|unmute`: the project's paced user outbox (`project.outbox`)
and its first producer, the 24h stale-item reminder (`project.stale`). Layer 4."""
from __future__ import annotations

import hashlib
import json
from typing import Any

from ..context import Context
from ..errors import PmError, Refused
from ..project import stale
from ..project.outbox import PRIORITIES, Outbox
from ..project.timers import fmt_ms, parse_duration
from .emit import exit_with
from ._spec import COMMON_PROJECT_REPO_JSON, add_subcommands
from .timers import _wake_deliverer, resolve_project

WRITES = ("send", "scan", "flush", "policy", "snooze", "mute", "unmute")


def _scope(a: Any) -> tuple[str, str]:
    picked = [(s, v) for s, v in (("item", a.item), ("topic", a.topic), ("project", "" if a.project_wide else None))
              if v is not None]
    if len(picked) != 1:
        raise Refused("say what: exactly one of --item <task:id>, --topic <topic> or --project-wide")
    return picked[0]


def _item_line(rec: dict[str, Any]) -> str:
    body = rec.get("body") or {}
    why = rec.get("reason") or "due"
    until = f" until {fmt_ms(int(rec['not_before_ms']))}" if rec.get("not_before_ms") else ""
    what = body.get("title") or body.get("text") or ""
    return "\t".join(x for x in (rec["id"], rec["state"], rec["priority"], rec["topic"], rec.get("item_key") or "",
                                 f"{why}{until}" if rec["state"] == "queued" else why, str(what)[:80]) if x)


def _card_line(rec: dict[str, Any]) -> str:
    when = fmt_ms(int(rec["sent_ms"])) if rec.get("sent_ms") else fmt_ms(int(rec["created_ms"]))
    extra = f" ({rec['last_error']})" if rec["state"] != "sent" and rec.get("last_error") else ""
    return "\t".join((rec["id"], rec["state"] + extra, rec["priority"], rec["topic"], when,
                      f"{len(rec.get('items') or [])} item(s)", str((rec.get("body") or {}).get("title") or "")))


def cmd_outbox(a: Any, ctx: Context | None = None) -> None:
    """List, send, dispatch and tune the project's user outbox."""
    ctx = Context.from_env() if ctx is None else ctx
    try:
        slug, actor = resolve_project(ctx, getattr(a, "project", None), getattr(a, "repo", ".") or ".")
        if a.outbox_cmd in WRITES and actor.role == "worker":
            raise Refused("the outbox is the user's and the PM's: a worker reports with `pm.py update` instead")
        box = Outbox(ctx, slug)
        who = f"hc:{ctx.hc_terminal}" if getattr(ctx, "hc_terminal", "") else (ctx.pane or "cli")
        cmd = a.outbox_cmd
        if cmd == "ls":
            out: Any = box.status(include_done=a.all)
            if a.json:
                ctx.out.line(json.dumps(out, ensure_ascii=False))
                return
            pol = out["policy"]
            ctx.out.line(f"project {slug}: quiet {pol['quiet_hours']} ({pol['tz']}), "
                         f"at most {pol['daily_cap']} card(s) per topic a day")
            for m in out["mutes"]:
                kind = "muted" if m["until_ms"] is None else f"snoozed until {fmt_ms(int(m['until_ms']))}"
                ctx.out.line(f"{kind}: {m['scope']}{(' ' + m['key']) if m['key'] else ''}")
            for rec in out["queued"] + out.get("items", []):
                ctx.out.line(_item_line(rec))
            for rec in out["cards"]:
                ctx.out.line(_card_line(rec))
            if not (out["queued"] or out["cards"] or out.get("items")):
                ctx.out.line("nothing queued or sent")
            return
        if cmd == "send":
            text = str(a.text or "").strip()
            if not text:
                raise Refused("--text is empty")
            digest = hashlib.sha1(f"{a.priority}\n{text}".encode("utf-8")).hexdigest()[:12]
            key = a.key or f"cli:{a.topic}:{a.item or ''}:{digest}:{box.now_ms()}"
            out = box.submit(topic=a.topic, priority=a.priority, item_key=a.item or "", dedupe_key=key,
                             body={"title": a.title or text.splitlines()[0][:120], "text": text}, created_by=who)
            text_out = f"{'queued' if out['created'] else 'already queued'}: {_item_line(out)}"
        elif cmd == "scan":
            created = stale.scan(ctx, slug, outbox=box)
            out = {"created": created, **box.status()}
            text_out = f"stale scan: {len(created)} new notice(s); {len(out['queued'])} queued"
        elif cmd == "flush":
            sent = box.dispatch()
            out = {"sent": sent, **box.status()}
            text_out = f"sent {len(sent)} card(s); {len(out['queued'])} notice(s) still queued"
        elif cmd == "policy":
            pol = box.set_policy(quiet=a.quiet, tz=a.tz, daily_cap=a.daily_cap) \
                if (a.quiet, a.tz, a.daily_cap) != (None, None, None) else box.policy()
            out = pol.as_dict()
            text_out = (f"quiet {out['quiet_hours']} ({out['tz']}), at most {out['daily_cap']} card(s) per topic "
                        "a day; urgent answers are never held")
        elif cmd == "snooze":
            scope, key = _scope(a)
            until = box.now_ms() + parse_duration(a.for_) * 1000
            out = box.mute(scope, key, until_ms=until, by=who)
            text_out = f"snoozed {scope}{(' ' + out['key']) if out['key'] else ''} until {fmt_ms(until)}"
        elif cmd == "mute":
            scope, key = _scope(a)
            out = box.mute(scope, key, by=who)
            text_out = (f"muted {scope}{(' ' + out['key']) if out['key'] else ''}: no more proactive notices "
                        f"until `pm.py outbox unmute`")
        else:
            scope, key = _scope(a)
            out = {"removed": box.unmute(scope, key)}
            text_out = "unmuted" if out["removed"] else "nothing to unmute"
        if cmd in ("policy", "snooze", "mute", "unmute"):
            box.dispatch()  # what the change freed is planned again now
        _wake_deliverer(ctx, slug)
    except PmError as err:
        exit_with(ctx, err)
        return
    ctx.out.line(json.dumps(out, ensure_ascii=False) if a.json else text_out)


def register_outbox_command(sub):
    ob = sub.add_parser("outbox", help="the project's paced user outbox: merged reminders, quiet hours, daily cap, snooze and mute")
    _sel = [("--item", "one item"), ("--topic", "a whole topic"), ("--project-wide", True, "every proactive notice")]
    add_subcommands(ob, "outbox_cmd", [
        ("ls", "queued notices, recent cards, snoozes, mutes and policy", [("--all", True, "include merged/dropped")]),
        ("send", "queue a notice for the user", [
            ("--text", {"required": True}), "--title", ("--topic", {"default": "notice"}),
            ("--priority", {"choices": PRIORITIES, "default": "normal"}), ("--item", "item key"), ("--key", "dedupe key"),
        ]),
        ("scan", "run the 24h stale-item scan now", []),
        ("flush", "dispatch now what the policy lets go", []),
        ("policy", "show or set quiet hours, time zone and the daily cap", [
            ("--quiet", "quiet hours or off", {"metavar": "HH:MM-HH:MM"}), ("--tz", "IANA time zone"),
            ("--daily-cap", "cards per topic a day", {"type": int}),
        ]),
        ("snooze", "hold proactive notices for a while", [*_sel, ("--for", "duration", {"dest": "for_", "required": True, "metavar": "DURATION"})]),
        ("mute", "stop proactive notices", _sel),
        ("unmute", "lift a mute or a snooze", _sel),
    ], common=COMMON_PROJECT_REPO_JSON)
