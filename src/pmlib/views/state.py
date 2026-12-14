"""JSON read model for `pm.py state` (`dash_state`), read directly by the mods (pm-dash, pm-project, pm-nav, pm-list).
Layer 4."""
from __future__ import annotations

import datetime
import heapq
import json
from pathlib import Path
import re
import sqlite3
from typing import Any, Mapping

from ..agents.base import is_seat_argv
from ..agents.profiles import profile_summaries, provider_catalog
from ..agents.sessions import sessions_reader
from ..context import Context
from ..contracts import STATE_CONTRACT_VERSION
from ..contracts.build import runtime_identity
from ..events.deliver import Delivery
from ..events.supervisor import read_pm_turn_view
from ..helpers.config import global_advisor_config, pm_advisor_state
from ..helpers.records import helper_entries
from ..home import project_slug
from ..ledger.archive import archive_policy
from ..ledger.deps import evaluate_depends_on
from ..ledger.ledger import Ledger
from ..ledger.task import ACTIVE, CLOSED, needs_cleanup, task_number
from ..manager.launch import pm_compact_tokens
from ..manager.seat import inspect_seat_health, live_source_sha
from ..osutil import stale_lock, unfailing
from ..project.approval_policy import project_approval_policy
from ..project.conversation import conversation_events
from ..project import dormancy as dormancy_mod
from ..project.operations import claims_paused, foreground_report, operation_snapshot, seat_snapshot
from ..project.project import ProjectRegistry, backfill_space_id, project_display_name
from ..project.turn_state import TurnTracker
from ..quick.service import QuickSessions
from ..quick.store import load_all_sessions
from ..project.readmodel import (
    LiveSnapshot,
    OwnerIndex,
    Projects,
    answered_tasks,
    asked_at,
    owner_of,
    project_lost,
    task_closed,
    task_offline,
)
from ..store import local_tz_offset, project_folders, registration_slug
from ..terminals.hc import is_shell_terminal
from ..workers.lifecycle import term_status
from ..workers.sessions import ATTACHED, pm_session_info_for, task_session_info_for


TURN_LINE = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d) \[([^\]]+)\] (UserPromptSubmit|Stop): turn")
_LOG_STATUS_RE = re.compile(r"\bstatus=(\w+)")


# How many ended threads off the board per PM get their worker's label in the state: a few more than the project
# view lists (pm-project's FINISHED_LIMIT), as it orders them by the conversation log, not by the ledger.
ENDED_ENGINES = 10
ARCHIVED_TASK_LIMIT = 50


def _status_from_turn_view(turn_view: Mapping[str, Any] | None) -> str:
    """Map a valid `turn_view` phase to a canonical PM status (`working`/`idle`/`blocked`), or `""`."""
    if not isinstance(turn_view, Mapping):
        return ""
    turn = turn_view.get("turn")
    phase = str(turn.get("phase") or "").strip().lower() if isinstance(turn, Mapping) else ""
    if not phase:
        turn2 = turn_view.get("turn2")
        t2_turn = turn2.get("turn") if isinstance(turn2, Mapping) else None
        phase = str(t2_turn.get("phase") or "").strip().lower() if isinstance(t2_turn, Mapping) else ""
    if phase == "idle":
        return "idle"
    if phase in ("working", "stalled", "submitted", "generating", "tool", "waiting_upstream", "recovering"):
        return "working"
    if phase == "blocked":
        return "blocked"
    return ""


def _backfill_pm_status_from_turn_view(
    *,
    alive: bool,
    status: Any,
    turn_view: Mapping[str, Any] | None,
    term_row: Mapping[str, Any] | None,
) -> str:
    """Backfill an empty live PM status from `turn_view` (e.g. shell-hosted hc PM with `status=null`).

    Only runs when the PM terminal is alive/live and the raw status is empty. Never backfills when the
    terminal's foreground is a plain shell (`is_shell_terminal`), even if `supervised=True` (e.g. agent exited
    back to `-zsh` while the deliverer heartbeat is still fresh). When foreground/argv info is absent from
    `term_row`, `supervised=True` acts as the fallback; explicit statuses are never overwritten.
    """
    if not alive or str(status or "").strip():
        return ""
    if not isinstance(turn_view, Mapping):
        return ""
    has_non_shell_prog = False
    if isinstance(term_row, Mapping):
        term_state = str(term_row.get("state") or "").strip().lower()
        if term_state and term_state != "live":
            return ""
        shell_probe = term_row if term_state else {**term_row, "state": "live"}
        if is_shell_terminal(shell_probe):
            return ""
        fg = term_row.get("foreground")
        fg_argv = fg.get("argv") if isinstance(fg, Mapping) else None
        argv = term_row.get("argv")
        has_non_shell_prog = bool(
            (isinstance(fg_argv, (list, tuple)) and fg_argv)
            or (isinstance(argv, (list, tuple)) and argv and not is_seat_argv(argv))
        )
    if not (has_non_shell_prog or bool(turn_view.get("supervised"))):
        return ""
    return _status_from_turn_view(turn_view)


def _archive_order(row):
    # Native local ledger times and imported ISO timestamps can carry different offsets.
    try:
        return datetime.datetime.fromisoformat(row["archived_at"].replace("Z", "+00:00")).timestamp(), row["id"]
    except (ValueError, OverflowError, OSError):
        return float("-inf"), row["id"]


def engine_mark(task):
    """What a task's worker ran as, as the thread list labels it: the worker record's set fields
    ({profile, kind, model, effort, advisor}) and how many times it was escalated (`escalated`, left out at 0);
    {} when the ledger does not say."""
    worker = task.get("worker") if isinstance(task.get("worker"), dict) else {}
    mark = {k: worker[k] for k in ("profile", "kind", "model", "effort", "advisor") if worker.get(k)}
    ups = len(task["escalations"]) if isinstance(task.get("escalations"), list) else 0
    return mark | ({"escalated": ups} if mark and ups else {})


def _helper_term_for_task(term, name, live_rows, ended_rows):
    if not term:
        return ""
    row = None
    if isinstance(live_rows, dict) and term in live_rows:
        row = live_rows.get(term)
    elif isinstance(ended_rows, dict) and term in ended_rows:
        row = ended_rows.get(term)
    if not isinstance(row, dict):
        return ""
    labels = row.get("labels")
    if not isinstance(labels, dict):
        return ""
    lbl_helper = str(labels.get("helper") or "")
    if lbl_helper and name and lbl_helper != name:
        return ""
    return str(labels.get("helper.task") or "")


def state_helpers(record, hc_live=None, live_rows=None, ended_rows=None):
    """Helper entries of a task or PM as `pm.py state` exposes them: compact, read-only, enriched with live hc
    status when `hc_live`/`live_rows` were fetched. Keeps ledger order (oldest first, matching `helper ls`)."""
    out = []
    for h in helper_entries(record):
        name = str(h.get("name") or "")
        term = str(h.get("terminal") or "")
        status = str(h.get("status") or "")
        is_running = status == "running"
        offline = bool(is_running and term and hc_live is not None and term not in hc_live)
        live_state = ""
        if is_running and term:
            if live_rows is not None:
                row = live_rows.get(term)
                live_state = (term_status(row) or "live") if isinstance(row, dict) else "offline"
            elif offline:
                live_state = "offline"
        for_task = str(h.get("for_task") or "") or _helper_term_for_task(term, name, live_rows, ended_rows)
        item = {
            "name": name,
            "terminal": term,
            "pane": f"hc:{term}" if term else "",
            "parent": str(h.get("parent") or ""),
            "owner": str(h.get("owner") or ""),
            "status": status,
            "profile": str(h.get("profile") or ""),
            "kind": str(h.get("kind") or ""),
            "model": str(h.get("model") or ""),
            "effort": str(h.get("effort") or ""),
            "result": str(h.get("result") or ""),
            "summary": str(h.get("summary") or ""),
            "prompt": str(h.get("prompt") or ""),
            "started": str(h.get("started") or ""),
            "ended": str(h.get("ended") or ""),
            "offline": offline,
        }
        if live_state:
            item["live_state"] = live_state
        if h.get("provider"):
            item["provider"] = str(h["provider"])
        if h.get("fallback"):
            item["fallback"] = str(h["fallback"])
        if for_task:
            item["for_task"] = for_task
        out.append(item)
    return out


def _turn_wire_events(ctx, pms, home):
    """Build prompt/reply flow events from `pm-turn-journal.jsonl`, with 1-version `turns.log` fallback."""
    wire = []
    journal_covered_panes = set()
    for p in pms:
        repo = p.get("repo") or ""
        pane = p.get("pane") or ""
        pm_name = p.get("name") or ""
        if not repo or not pane:
            continue
        slug = registration_slug(p) or project_slug(repo)
        pf = home.project(slug)
        if not pf.pm_turn_journal.is_file() and not pf.pm_turn_journal_prev.is_file():
            continue
        journal_covered_panes.add(pane)
        saw_reply = True
        for row in TurnTracker(ctx, repo, slug=slug).read_journal_entries(limit=200):
            kind = row.get("kind")
            if kind not in ("hook_prompt", "hook_stop", "turn_summary"):
                continue
            seq = int(row.get("seq") or 0)
            t_ms = int(row.get("t") or 0)
            at_str = (
                datetime.datetime.fromtimestamp(t_ms / 1000.0).strftime("%Y-%m-%d %H:%M:%S")
                if t_ms > 0
                else ""
            )
            if kind == "hook_prompt":
                wire.append({
                    "key": f"j:{slug}:{seq}:prompt",
                    "at": at_str,
                    "by": pane,
                    "task": "",
                    "pm": pm_name,
                    "status": "",
                    "text": "",
                    "kind": "prompt",
                })
                saw_reply = False
            elif kind == "hook_stop" or (kind == "turn_summary" and not saw_reply):
                wire.append({
                    "key": f"j:{slug}:{seq}:reply",
                    "at": at_str,
                    "by": pane,
                    "task": "",
                    "pm": pm_name,
                    "status": "",
                    "text": "",
                    "kind": "reply",
                })
                saw_reply = True
    legacy_pane_pm = {
        p["pane"]: p["name"]
        for p in pms
        if p.get("pane") and p["pane"] not in journal_covered_panes
    }
    if legacy_pane_pm and home.turn_log.exists():
        for line in home.turn_log.read_text(errors="replace").splitlines()[-400:]:
            m = TURN_LINE.match(line)
            if m and m.group(2) in legacy_pane_pm:
                wire.append({
                    "key": "m:" + line,
                    "at": m.group(1),
                    "by": m.group(2),
                    "task": "",
                    "pm": legacy_pane_pm[m.group(2)],
                    "status": "",
                    "text": "",
                    "kind": "prompt" if m.group(3) == "UserPromptSubmit" else "reply",
                })
    return wire


def dash_state(ctx=None, *, operations=False):
    """Everything the dashboard draws: PMs, tasks, live agents and recent events."""
    ctx = Context.from_env() if ctx is None else ctx
    cfg = ctx.config.read()
    is_zh = cfg.get("lang") == "zh"
    tr = (lambda en, zh: zh) if is_zh else (lambda en, zh: en)
    home = ctx.home
    projects_reg = ProjectRegistry(ctx)
    ledger = Ledger(ctx)
    listing = ctx.tui.agents()
    by_pane = {x["pane_id"]: x for x in listing}
    agent_map = {x["pane_id"]: {"name": x.get("name") or "", "kind": x.get("agent") or "",
                                "status": x.get("agent_status") or "",
                                "title": x.get("terminal_title_stripped") or ""} for x in listing}
    sessions = sessions_reader(
        cache=True,
        home=home,
        claude_projects=ctx.agents.claude_projects,
        agy_dir=ctx.agents.agy_dir,
        codex_sessions=ctx.agents.codex_sessions,
        pi_sessions=ctx.agents.pi_sessions,
    )
    pms = []
    pm_sources = []
    paused = operations and claims_paused(home)
    for _stem, rec in ctx.store._registrations_with_stem(copy=False):
        pane_val = rec.get("pane", "")
        is_hc_pm = rec.get("runtime") == "hc" or str(pane_val).startswith("hc:")
        slug = registration_slug(rec)
        folders = project_folders(rec)
        has_explicit_project = ("folders" in rec) or bool(rec.get("slug"))
        repo = rec.get("repo", "") or (folders[0]["path"] if folders else "")
        live = by_pane.get(pane_val or "", {})
        if is_hc_pm:
            live = projects_reg.hc_pm(slug or repo) or {}
        alive = live.get("name") == rec.get("name")
        status = live.get("agent_status") if alive else "offline"
        if alive and not rec.get("machine") and status in (None, "", "unknown"):
            report = foreground_report(ctx, slug, rec, seat_snapshot(ctx, slug, rec))
            if report.get("state") == "working":
                status = "working"
            elif report.get("state") == "ready":
                status = "error" if report.get("inference_failed") else "idle"
        dorm = dormancy_mod.for_registration(ctx, slug, rec) if slug else None
        dorm_view = dorm.snapshot() if dorm is not None and dorm.path.exists() else None
        if alive and dorm_view and dorm_view["state"] != "awake":
            status = "idle"  # P4: asleep in its seat, woken by the next message: still always-on to the user
        ctx_tokens = sessions.context_tokens(pm_session_info_for(ctx, rec)) if sessions else 0
        runtime = rec.get("runtime") or ("tui" if pane_val and not pane_val.startswith("hc:") else "")
        if has_explicit_project and not folders:
            repo_ok = True
        elif folders:
            repo_ok = any(Path(f["path"]).is_dir() for f in folders)
        else:
            repo_ok = bool(repo and Path(repo).is_dir())
        pm_agent = rec.get("agent", "")
        receipts_target = repo or (str(home.project(slug).root) if (has_explicit_project and slug and home.project(slug).root.is_dir()) else "")
        receipts = TurnTracker(ctx, receipts_target, slug=slug or None).receipts_projection(limit=20) if receipts_target else []
        display_name = project_display_name(rec, repo)
        space_name = str(rec.get("space_name") or "").strip()
        space_id = str(rec.get("space_id") or "").strip()
        conv_path = (
            str(home.project(slug).conversation)
            if (slug and (repo or has_explicit_project))
            else (str(home.project_for(repo).conversation) if repo else "")
        )
        pm_entry = {"name": rec["name"], "project": rec.get("project", ""), "display_name": display_name,
                    **({"slug": slug} if slug else {}),
                    **({"space_id": space_id} if space_id else {}),
                    **({"space_name": space_name} if space_name else {}),
                    "repo": repo,
                    "folders": folders,
                    "pane": pane_val, "runtime": runtime, "repo_ok": repo_ok,
                    "status": status,
                    "title": live.get("terminal_title_stripped", "") if alive else "",
                    "agent": pm_agent, "archived": rec.get("archived"),
                    "task_archive": archive_policy(cfg, rec),
                    "advisor": pm_advisor_state(ctx, rec, cfg=cfg),
                    "approval_policy": project_approval_policy(rec),
                    "compact_tokens": pm_compact_tokens(pm_agent, ctx=ctx),
                    # The project's conversation log; read-only here, so its folder is not created.
                    "conversation": conv_path,
                    # Sessions under either folder work in this project (the project view lists them).
                    "worktrees": str(ctx.git.worktree_home(repo)) if repo else ""} | (
                        {"context_tokens": ctx_tokens} if ctx_tokens > 0 else {}) | (
                        {"receipts": receipts} if receipts else {}) | (
                        {"dormancy": dorm_view} if dorm_view else {})
        if operations:
            pm_entry["operation_claims"] = "paused" if paused else "enabled"
            try:
                pm_entry["operations"] = operation_snapshot(ctx, slug, rec)
            except (sqlite3.Error, OSError, ValueError, KeyError):
                pass  # A temporarily unreadable journal must not hide the project.
        pms.append(pm_entry)
        pm_sources.append((rec, pm_entry, alive, repo_ok))

    owner_idx = OwnerIndex(pms)

    def owner_pm(t):
        hit = owner_idx.owner_of(t)
        return hit["name"] if hit else ""

    # The blocked tasks the user has answered, from each project's conversation log (read only when one of
    # its tasks is blocked): the project view says Answered, and they are not counted as waiting.
    every = ledger.raw_tasks(readonly=True)
    blocked, asked = {}, {}
    for t in every:
        if t["status"] == "blocked":
            blocked.setdefault(owner_pm(t), {})[t["id"]] = t.get("title") or ""
            asked[t["id"]] = asked_at(t)
    answered = set()
    for p in pms:
        if blocked.get(p["name"]) and p["conversation"]:
            answered |= answered_tasks(conversation_events(p["conversation"]), blocked[p["name"]], asked) & set(blocked[p["name"]])

    day_ago = (ctx.clock.datetime_now() - datetime.timedelta(hours=24)).strftime("%Y-%m-%d %H:%M")
    tasks, events = [], []
    raw_quick = load_all_sessions(home, readonly=True)
    # Whose terminal is gone or did not come back: one `hc ls --all` look when an open hc task, non-archived hc PM,
    # running helper, or active local QuickSession terminal exists.
    needs_hc = (
        any(not rec.get("archived") and (rec.get("runtime") == "hc" or str(rec.get("pane") or "").startswith("hc:")) for rec, _, _, _ in pm_sources)
        or any(t["status"] in ATTACHED and (t.get("pane") or "").startswith("hc:") for t in every)
        or any(h.get("status") == "running" and h.get("terminal") for t in every for h in helper_entries(t))
        or any(h.get("status") == "running" and h.get("terminal") for rec, _, _, _ in pm_sources for h in helper_entries(rec))
        or any(not q.get("archived_at") and q.get("status") != "archived" and not q.get("machine") for q in raw_quick)
    )
    live_rows = None
    if needs_hc:
        raw_live, raw_ended = ctx.hc.all_rows()
        live_rows = None if raw_live is None else {k: v.raw for k, v in raw_live.items()}
        hc_ended = None if raw_ended is None else {k: v.raw for k, v in raw_ended.items()}
        hc_live = None if live_rows is None else set(live_rows)
    else:
        hc_live, hc_ended = None, None
    quick_svc = QuickSessions(ctx)
    reaped_quick: list[str] = []
    if live_rows is not None and raw_quick:
        def _do_reap() -> None:
            reaped_quick.extend(quick_svc.reap_idle_terminals(live_rows=live_rows, sessions_list=raw_quick))
        unfailing(_do_reap)
    disk_source_sha_box: list[str | None] = [None]

    def _lazy_disk_sha() -> str:
        if disk_source_sha_box[0] is None:
            disk_source_sha_box[0] = live_source_sha(ctx)
        return disk_source_sha_box[0]

    for rec, p, alive, _ in pm_sources:
        pm_helpers = state_helpers(rec, hc_live, live_rows, hc_ended)
        if pm_helpers:
            p["helpers"] = pm_helpers
        repo = rec.get("repo") or ""
        slug = p.get("slug") or ""
        if repo or slug:
            is_hc = rec.get("runtime") == "hc" or str(p.get("pane") or "").startswith("hc:")
            term_addr = str(rec.get("terminal") or (p["pane"][3:] if str(p.get("pane") or "").startswith("hc:") else ""))
            term_row = (live_rows or {}).get(term_addr) if term_addr and isinstance(live_rows, dict) else None
            if term_addr and is_hc:
                raw_info = projects_reg.last_hc_raw.get(term_addr)
                if raw_info is None and (live_rows is None or term_addr in live_rows):
                    raw_info = ctx.hc.get_raw(term_addr, errors=True)
                if isinstance(raw_info, dict) and not raw_info.get("error") and raw_info.get("state") == "live":
                    term_row = raw_info
                    if slug and not p.get("space_id") and not rec.get("archived"):
                        sp_id = backfill_space_id(ctx, slug, rec, raw_info)
                        if sp_id:
                            p["space_id"] = sp_id
            if alive and is_hc and not rec.get("archived") and not rec.get("machine"):
                seat_health = inspect_seat_health(
                    ctx, repo, rec, slug=slug, term_info=term_row, disk_sha=_lazy_disk_sha,
                )
                if seat_health is not None:
                    p["seat_health"] = seat_health
            turn_target = repo or str(home.project(slug).root)
            turn_view = read_pm_turn_view(
                ctx,
                turn_target,
                rec,
                term_info=term_row,
                live_pm={"agent_status": p.get("status") if alive else "offline", "name": p.get("name")},
                revive=bool(is_hc and not rec.get("archived")),
            )
            p["turn"] = turn_view["turn"]
            p["turn2"] = turn_view["turn2"]
            p["supervised"] = turn_view["supervised"]
            inferred_status = _backfill_pm_status_from_turn_view(
                alive=alive,
                status=p.get("status"),
                turn_view=turn_view,
                term_row=term_row,
            )
            if inferred_status:
                p["status"] = inferred_status
            if is_hc and not rec.get("archived"):
                undel = Delivery(ctx, repo, slug=slug or None).undelivered_status(
                    live_state=str((p.get("status") if alive else "offline") or ""),
                    rec=rec,
                )
                if undel:
                    p["undelivered"] = undel
    tui_panes = set(by_pane) if listing else None
    by_id_all = {t["id"]: t for t in every if isinstance(t, dict) and t.get("id")}
    left = []
    pm_pane_by_name = {p["name"]: p["pane"] for p in pms}
    for t in every:
        # Keep the archive index compact, including retired tasks outside the board's time window.
        if t.get("archived_at"):
            owner = owner_idx.owner_of(t)
            if owner is not None:
                row = {k: t.get(k) or "" for k in ("id", "title", "status", "archived_at")}
                if task_number(t):
                    row["number"] = task_number(t)
                owner.setdefault("archived_tasks", []).append(row)
        # Closed work stays on the board for a day, until `retire` cleans it up.
        if not (t["status"] in ACTIVE or (t.get("updated", "") >= day_ago and not t.get("retired"))):
            left.append(t)
            continue
        pm = owner_pm(t)
        pm_pane = pm_pane_by_name.get(pm, "")
        log = t.get("log") or []
        ctx_tokens = sessions.context_tokens(task_session_info_for(ctx, t, sessions, every)) if sessions else 0
        is_offline = task_offline(t, hc_live, tui_panes)
        closed_rec = task_closed(t, hc_ended) if is_offline else None
        task_helpers = state_helpers(t, hc_live, live_rows, hc_ended)
        dep_info = evaluate_depends_on(t, by_id_all) if (t["status"] == "proposed" or t.get("depends_on")) else None
        dep_fields = {}
        if dep_info is not None:
            if t["status"] == "proposed":
                dep_fields["ready"] = dep_info["ready"]
            if dep_info["depends_on"]:
                dep_fields["depends_on"] = dep_info["depends_on"]
                dep_fields["deps"] = dep_info["items"]
                dep_fields["waiting_on"] = [d["id"] for d in dep_info["waiting"] + dep_info["broken"]]
            if dep_info["broken"]:
                dep_fields["deps_broken"] = True
        question_fields = {}
        if isinstance(t.get("options"), list) and t["options"]:
            question_fields["options"] = t["options"]
            if isinstance(t.get("option_notes"), list) and t["option_notes"]:
                question_fields["option_notes"] = t["option_notes"]
            if t.get("recommended") is True:
                question_fields["recommended"] = True
            rec_idx = t.get("recommended_index")
            if isinstance(rec_idx, int) and not isinstance(rec_idx, bool) and rec_idx >= 0:
                question_fields["recommended_index"] = rec_idx
        tasks.append({k: t.get(k) or "" for k in ("id", "title", "project", "status", "owner", "pane", "agent",
                                                   "branch", "updated", "parent")}
                     | ({"number": task_number(t)} if task_number(t) else {})
                     | ({"project_slug": t["project_slug"]} if t.get("project_slug") else {})
                     | ({"folder_alias": t["folder_alias"]} if t.get("folder_alias") else {})
                     | ({"archived_at": t["archived_at"]} if t.get("archived_at") else {})
                     | ({"brief": t["brief"]} if t.get("brief") else {})
                     | ({"paused_from": t["paused_from"]} if t.get("paused_from") else {})
                     | ({"answered": True} if t["id"] in answered else {})
                     # when the ledger last asked the user (asked_at): pm-project's answers to it come after
                     | ({"asked_at": asked[t["id"]]} if asked.get(t["id"]) else {})
                     | question_fields
                     # a review thread (`pm.py review`): the task it reviews; the views fold it into that task
                     | ({"review_of": t["review_of"]} if t.get("review_of") else {})
                     # how its worker got there and how many reviews it has been through: the thread list's tip
                     | ({"escalations": t["escalations"]} if isinstance(t.get("escalations"), list) and t["escalations"] else {})
                     | ({"rounds": t["rounds"]} if isinstance(t.get("rounds"), int) else {})
                     | ({"helpers": task_helpers} if task_helpers else {})
                     | ({"context_tokens": ctx_tokens} if ctx_tokens > 0 else {})
                     | ({"closed": closed_rec} if closed_rec else {})
                     | ({"plan": t["plan"]} if isinstance(t.get("plan"), list) and t["plan"] else {})
                     | ({"subplan": t["subplan"]} if isinstance(t.get("subplan"), list) and t["subplan"] else {})
                     | ({"no_review": True} if t.get("no_review") else {})
                     | ({"landed": t["landed"]} if isinstance(t.get("landed"), dict) and t["landed"] else {})
                     | ({"commit": t["commit"]} if t.get("commit") else {})
                     | dep_fields
                     | {"pm": pm, "latest": (log[-1].get("text", "") if log else ""), "cleanup": needs_cleanup(t),
                        "offline": is_offline,
                        # what the worker was dispatched with ({profile, kind, model, effort, advisor}; {}: unknown)
                        "engine": t["worker"] if isinstance(t.get("worker"), dict) else {},
                        # a task parked on the PM's own pane has no worker of its own
                        "worker": by_pane.get(t["pane"], {}).get("agent_status", "")
                        if t.get("pane") and t["pane"] != pm_pane else ""})
        for i, e in enumerate(log):
            by = e.get("by", "")
            status = _LOG_STATUS_RE.search(e.get("text", ""))
            events.append({"key": f"{t['id']}#{i}", "at": e.get("at", ""), "by": by, "task": t["id"], "pm": pm,
                           "kind": "dispatch" if by in ("user", pm_pane) else "report",
                           "status": status.group(1) if status else "", "text": e.get("text", "")})
    # Sub-threads that are off the board (retired, or closed a day ago) while the task they were split from is
    # on it: the project view lists them under that task. Apart from `tasks`, which the board and counts read.
    shown = {t["id"] for t in tasks}
    parts = [{k: t.get(k) or "" for k in ("id", "title", "project", "status", "parent", "updated")}
             | ({"number": task_number(t)} if task_number(t) else {})
             | ({"archived_at": t["archived_at"]} if t.get("archived_at") else {})
             | {"pm": owner_pm(t), "retired": bool(t.get("retired"))} for t in left if t.get("parent") in shown]
    # What the workers of the threads that ended last and are off the board ran as: the project view's ended rows
    # label them as they do a task on the board (its `engine`). Only the newest ENDED_ENGINES of each PM, and only
    # the label's fields: the state is read every few seconds.
    ended = {}
    for t in sorted(left, key=lambda t: t.get("updated") or "", reverse=True):
        if t["status"] not in CLOSED or t["status"] == "abandoned" or t.get("review_of"):
            continue
        mark = engine_mark(t)
        pm = owner_pm(t)
        if mark and pm and len(ended.setdefault(pm, {})) < ENDED_ENGINES:
            ended[pm][t["id"]] = mark
    # Chat turns with a PM, from `pm-turn-journal.jsonl` (1-version fallback to `turns.log`).
    events.extend(_turn_wire_events(ctx, pms, home))
    # The numbers on a project's card and the ledger overview, computed via Projects (pm_project.py):
    # waiting is claimed blocked (not answered), working is in progress with terminal not offline,
    # and unclaimed_blocked tracks blocked tasks with no registered PM separately.
    today = ctx.clock.now()[:10]
    live_snap = LiveSnapshot(
        hc_live=frozenset(hc_live) if hc_live is not None else None,
        tui_panes=frozenset(tui_panes) if tui_panes is not None else None,
    )
    counted = Projects(ctx.store, sessions=sessions, live=live_snap).counts(
        today=today, pms=pms, tasks=every, answered=answered, shown=shown, owner_index=owner_idx
    )
    for p in pms:
        archived = p.get("archived_tasks", [])
        p["archived_count"] = len(archived)
        if archived:
            p["archived_tasks"] = heapq.nlargest(ARCHIVED_TASK_LIMIT, archived, key=_archive_order)
        p["counts"] = counted["by_pm"][p["name"]]
    if hc_live is not None and pm_sources:
        reattach_dir = home.reattach
        reattaching = {
            lp.stem for lp in (reattach_dir.glob("*.lock") if reattach_dir.is_dir() else ())
            if not stale_lock(lp)
        }
        for rec, p, alive, repo_ok in pm_sources:
            lost = project_lost(
                rec,
                every,
                pms=pms,
                pm_alive=alive,
                hc_live=hc_live,
                tui_panes=tui_panes,
                ended=hc_ended,
                repo_exists=repo_ok,
                reattaching=reattaching,
                owner_index=owner_idx,
            )
            if lost:
                p["lost"] = lost
    pm_project_names = {
        str(p["slug"]): str(p.get("display_name") or p.get("project") or p["slug"])
        for p in pms
        if p.get("slug")
    }
    quick_sessions = quick_svc.state_entries(
        live_rows=live_rows,
        sessions=sessions,
        project_names=pm_project_names,
        sessions_list=(None if reaped_quick else raw_quick),
    )
    if sessions:
        sessions.flush()
    events = sorted(events, key=lambda e: e["at"])[-120:]
    task_numbers = {t["id"]: task_number(t) for t in every if task_number(t)}
    default_compact = pm_compact_tokens("claude", ctx=ctx)
    catalog = provider_catalog(cfg)
    return {"contract_version": STATE_CONTRACT_VERSION, **runtime_identity(),
            "now": ctx.clock.now_sec(),
            "server_now_ms": int(ctx.clock.time() * 1000),
            "server_tz": local_tz_offset(ctx.clock.datetime_now()),
            "task_archive": archive_policy(cfg),
            "advisor": global_advisor_config(ctx, cfg=cfg),
            "profiles": profile_summaries(cfg),
            **({"provider_catalog": catalog} if catalog is not None else {}),
            "pms": pms, "tasks": tasks,
            "quick_sessions": quick_sessions,
            "ready_tasks": [t["id"] for t in tasks if t["status"] == "proposed" and t.get("ready")],
            "counts": counted["totals"],
            "agents": agent_map, "events": events, "lang": tr("en", "zh"), "home": str(home.root), "retired_parts": parts,
            "task_numbers": task_numbers,
            "ended_engines": {k: v for of_pm in ended.values() for k, v in of_pm.items()},
            "compact_tokens": default_compact,
            "rotate_tokens": default_compact}


def cmd_state(a, ctx=None):
    ctx = Context.from_env() if ctx is None else ctx
    ctx.out.line(json.dumps(dash_state(ctx=ctx, operations=getattr(a, "operations", False)), ensure_ascii=False))


def register_state_view(sub):
    state = sub.add_parser("state", help="print dashboard state as JSON")
    state.add_argument("--json", action="store_true", help="explicitly select the default JSON output")
    state.add_argument("--operations", action="store_true", help="include the optional operation-state extension")
