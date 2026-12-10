"""Stale-item reminders (Always-On PM P2, the first user of the outbox): what has waited on the user for 24 hours or
more, told in one merged card a day, with no model involved.

A `system` timer (`system:stale-scan`, hourly) runs `scan` in the project's deliverer. It reads the ledger and the
project folder, never a model, and queues one `digest` notice per stale item in topic `stale` under the dedupe key
`stale:<item>:<local day>`: a second scan the same day finds the notice already there, an item still stale tomorrow
is told again tomorrow. The outbox merges the day's notices into one card (daily cap, quiet hours, snooze, mute) and,
right before sending, re-checks each item under its lock (`recheck`): one answered, moved on or touched meanwhile is
dropped as `resolved`. The card lands in the project conversation as a `reminder` event with `wake: false`: the user
sees it, the PM is not woken. What is stale:

- `proposal`: a task registered `proposed` and not touched (`updated`) for 24 h;
- `pending_confirmation`: a task `blocked` on a question to the user, asked 24 h ago and not answered on its card;
- `discussion`: an active project discussion (`projects/<slug>/discussions/<id>/discussion.json`, the contract of
  repo-discussion-sessions.md §5) idle 24 h by its `last_active_at`, neither running a turn nor waiting on a question
  (`waiting_user`) nor holding an unsettled handover (`pending_dispatch` and the like);
- `quick_session`: an unarchived temporary session (`quick/<id>/session.json`) linked to this project
  (`project_slug == slug`), not promoted and not currently `working`, idle 24 h by its `last_active_ms` (or
  `updated_at`). Layer 2."""
from __future__ import annotations

import datetime
import json
import re
from typing import Any, Mapping, Sequence

from ..store import _stamp_to_ms, valid_slug
from .outbox import Outbox, failed_text, register_topic
from .readmodel import answered_tasks, asked_at
from .timers import SystemTimers

TOPIC = "stale"
OWNER = "system:stale-scan"
STALE_AFTER_MS = 24 * 3_600_000
SCAN_EVERY_S = 3600
DISCUSSION_META = "discussion.json"
QUICK_META = "session.json"
QUICK_ID_RE = re.compile(r"^q-[a-z0-9][a-z0-9-]{2,60}$")
# Not idle in the sense of §4/§5.3: running a turn, or waiting on a question to the user (it says so itself).
BUSY_DISCUSSION = ("starting", "working", "waiting_user")
KINDS = ("proposal", "pending_confirmation", "discussion", "quick_session")


def _iso_ms(text: Any) -> int | None:
    raw = str(text or "").strip()
    if not raw:
        return None
    if raw.endswith(("Z", "z")):
        raw = raw[:-1] + "+00:00"
    try:
        when = datetime.datetime.fromisoformat(raw)
    except ValueError:
        return None
    return int(when.timestamp() * 1000)


def _stamp(text: Any) -> int | None:
    ms = _stamp_to_ms(text, -1)
    return None if ms < 0 else ms


def _discussions(ctx: Any, slug: str) -> list[dict[str, Any]]:
    root = ctx.home.project(slug).root / "discussions"
    if not root.is_dir():
        return []
    out = []
    for meta in sorted(root.glob(f"*/{DISCUSSION_META}")):
        try:
            rec = json.loads(meta.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(rec, dict):
            out.append(rec)
    return out


def _quick_sessions(ctx: Any, slug: str) -> list[dict[str, Any]]:
    """Read QuickSession records (`quick/<id>/session.json`) linked to `slug` (Layer 1 Home read only)."""
    quick_root = ctx.home.quick
    if not quick_root.is_dir():
        return []
    out: list[dict[str, Any]] = []
    try:
        entries = sorted(quick_root.iterdir())
    except OSError:
        return []
    for entry in entries:
        if not entry.is_dir() or not QUICK_ID_RE.match(entry.name):
            continue
        meta = entry / QUICK_META
        if not meta.is_file():
            continue
        try:
            rec = json.loads(meta.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(rec, dict):
            continue
        if str(rec.get("project_slug") or "").strip() != slug:
            continue
        rec.setdefault("id", entry.name)
        out.append(rec)
    return out


def _quick_since_ms(rec: Mapping[str, Any]) -> int | None:
    for key in ("last_active_ms", "last_activity_ms"):
        raw = rec.get(key)
        if isinstance(raw, (int, float)) and not isinstance(raw, bool) and int(raw) > 0:
            return int(raw)
    fallback = rec.get("updated_at") or rec.get("created_at")
    return _stamp(fallback) or _iso_ms(fallback)


def handover_open(d: Mapping[str, Any]) -> bool:
    """A handover of the discussion not settled yet (a receipt `pending_dispatch` or any other `pending*`, or one
    still to be verified, §6): the discussion waits on that, not on the user."""
    for out in list(d.get("outputs") or []) + list(d.get("handoffs") or []):
        status = str((out or {}).get("status") or "") if isinstance(out, Mapping) else ""
        if status.startswith("pending") or status in ("unverified", "in_progress"):
            return True
    return bool(d.get("pending_handoff"))


def stale_items(ctx: Any, slug: str, now_ms: int, *, after_ms: int = STALE_AFTER_MS) -> list[dict[str, Any]]:
    """Every item of the project that has waited on the user for `after_ms` or more, oldest first: `item` (the
    mute key), `kind`, `title`, `since_ms`, `idle_h` and the `task` or `discussion` id."""
    if not valid_slug(slug):
        return []
    out: list[dict[str, Any]] = []
    tasks = [t for t in ctx.store.tasks(slug) if isinstance(t, Mapping) and t.get("id")
             and not t.get("archived") and not t.get("retired")]
    blocked = {t["id"]: t for t in tasks if t.get("status") == "blocked"}
    answered: set[str] = set()
    if blocked:
        answered = answered_tasks(ctx.store.all_events(slug), {k: v.get("title") or "" for k, v in blocked.items()},
                                  {k: asked_at(v) for k, v in blocked.items()}) & set(blocked)
    for t in tasks:
        status = t.get("status")
        if status == "proposed":
            kind, since = "proposal", _stamp(t.get("updated") or t.get("created"))
        elif status == "blocked" and t["id"] not in answered:
            kind, since = "pending_confirmation", _stamp(asked_at(t) or t.get("updated"))
        else:
            continue
        if since is None or now_ms - since < after_ms:
            continue
        out.append({"item": f"task:{t['id']}", "kind": kind, "task": t["id"], "number": t.get("number"),
                    "title": str(t.get("title") or t["id"])[:200], "since_ms": since,
                    "idle_h": int((now_ms - since) // 3_600_000)})
    for d in _discussions(ctx, slug):
        did = str(d.get("discussion_id") or "")
        if not did or d.get("project_slug") not in (None, slug):
            continue
        if d.get("lifecycle") != "active" or d.get("archived_at") or d.get("runtime") in BUSY_DISCUSSION:
            continue
        if handover_open(d):
            continue
        since = _iso_ms(d.get("last_active_at"))
        if since is None or now_ms - since < after_ms:
            continue
        out.append({"item": f"discussion:{did}", "kind": "discussion", "discussion": did,
                    "title": str(d.get("title") or did)[:200], "since_ms": since,
                    "idle_h": int((now_ms - since) // 3_600_000)})
    for qs in _quick_sessions(ctx, slug):
        qid = str(qs.get("id") or "")
        if not qid:
            continue
        if qs.get("status") == "archived" or qs.get("archived_at") or qs.get("promoted_to"):
            continue
        if qs.get("status") == "working":
            continue
        since = _quick_since_ms(qs)
        if since is None or since <= 0 or now_ms - since < after_ms:
            continue
        out.append({"item": f"quick:{qid}", "kind": "quick_session", "quick_id": qid,
                    "title": str(qs.get("title") or qid)[:200], "since_ms": since,
                    "idle_h": int((now_ms - since) // 3_600_000)})
    out.sort(key=lambda x: (x["since_ms"], x["item"]))
    return out


def scan(ctx: Any, slug: str, *, outbox: Outbox | None = None, now_ms: int | None = None,
         dispatch: bool = True) -> list[dict[str, Any]]:
    """Queue one `stale` digest notice per stale item (idempotent within a local day) and dispatch. Returns the
    notices this call created."""
    box = outbox or Outbox(ctx, slug)
    now = box.now_ms() if now_ms is None else int(now_ms)
    day = box.policy().day(now)
    created = []
    for item in stale_items(ctx, slug, now):
        rec = box.submit(topic=TOPIC, priority="digest", item_key=item["item"], body=item,
                         dedupe_key=f"stale:{item['item']}:{day}", created_by=OWNER, dispatch=False)
        if rec.get("created"):
            created.append(rec)
    if dispatch:
        box.dispatch(now_ms=now)
    return created


def recheck(ctx: Any, slug: str, rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Each queued notice's fresh body, or None for an item no longer stale (answered, moved on, touched)."""
    now = int(float(ctx.clock.time()) * 1000)
    current = {it["item"]: it for it in stale_items(ctx, slug, now)}
    return {row["id"]: current.get(row.get("item_key") or "") for row in rows}


def render(ctx: Any, slug: str, items: Sequence[Mapping[str, Any]],
           failed: Sequence[Mapping[str, Any]]) -> tuple[str, str]:
    tr = ctx.config.tr
    label = {"proposal": tr("proposal", "提案"), "pending_confirmation": tr("awaiting your answer", "待你确认"),
             "discussion": tr("discussion", "讨论"), "quick_session": tr("temp session", "临时会话")}
    n = len(items)
    title = tr(f"{n} item{'s' if n != 1 else ''} waiting on you for 24h+",
               f"{n} 项搁置超过 24 小时")
    lines = []
    for it in items:
        b = it.get("body") or {}
        ref = f"#{b['number']} " if b.get("number") else ""
        lines.append(f"- {ref}{b.get('title') or it.get('item_key')} · {label.get(b.get('kind'), b.get('kind'))}"
                     f" · {tr('idle', '搁置')} {fmt_idle(int(b.get('idle_h') or 0), tr)}")
    lines.append(tr("Later: `pm.py outbox snooze --topic stale --for 1d` · not this one again: "
                    "`pm.py outbox mute --item <item>` · not in this project: `pm.py outbox mute --project-wide`",
                    "延后：`pm.py outbox snooze --topic stale --for 1d` · 单条别再提醒："
                    "`pm.py outbox mute --item <条目>` · 本项目关闭：`pm.py outbox mute --project-wide`"))
    return title, "\n".join(lines) + failed_text(ctx, failed)


def fmt_idle(hours: int, tr: Any) -> str:
    days, h = divmod(max(0, hours), 24)
    if days:
        return tr(f"{days}d{h}h" if h else f"{days}d", f"{days} 天{h} 小时" if h else f"{days} 天")
    return tr(f"{h}h", f"{h} 小时")


def ensure_scan_timer(ctx: Any, slug: str) -> dict[str, Any]:
    """Arm the project's hourly stale scan (once; the first run one minute from now)."""
    timers = SystemTimers(ctx, slug)
    return timers.ensure_system(OWNER, interval_s=SCAN_EVERY_S, first_due_ms=timers.now_ms() + 60_000,
                                note="stale-item scan (24h) into the outbox; no model involved")


def run_system_job(ctx: Any, slug: str, row: Mapping[str, Any], now_ms: int) -> bool:
    """A due `system` timer's job; False for an owner this module does not run."""
    if row.get("owner") != OWNER:
        return False
    scan(ctx, slug, now_ms=now_ms)
    return True


# The ways out a client offers on the card (the design's continue / summarize / propose / archive need the discussion
# service and the PM; these are the outbox's own).
CARD_ACTIONS = (
    {"id": "snooze", "args": ["outbox", "snooze", "--topic", TOPIC, "--for", "1d"]},
    {"id": "mute_item", "args": ["outbox", "mute", "--item", "<item>"]},
    {"id": "mute_project", "args": ["outbox", "mute", "--project-wide"]},
)

register_topic(TOPIC, recheck=recheck, render=render, actions=CARD_ACTIONS)
