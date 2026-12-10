"""Archive markers and retention for ledger tasks. Project archive/restore is independent."""
from __future__ import annotations

from datetime import datetime

from ..errors import NotFound, Refused
from ..store import change_global_config, registration_slug
from .ledger import Ledger
from .task import CLOSED


ARCHIVABLE = frozenset([*CLOSED, "cancelled"])


def archive_policy(config, registration=None):
    for source, record in (("project", registration), ("global", config)):
        section = (record or {}).get("task_archive")
        days = section.get("auto_days") if isinstance(section, dict) else None
        if type(days) is int and days >= 0:
            return {"auto_days": days, "source": source}
    return {"auto_days": 7, "source": "default"}


def configure_archive(ctx, project=None, *, days=None, clear=False):
    rec = ctx.store.registration(project) if project is not None else None
    if project is not None and rec is None:
        raise NotFound(f"no project {project}")
    if days is not None and (type(days) is not int or days < 0):
        raise Refused("days must be a non-negative integer")

    def change(record):
        if record is None:
            raise NotFound(f"no project {project}")
        section = dict(record["task_archive"]) if isinstance(record.get("task_archive"), dict) else {}
        if clear:
            section.pop("auto_days", None)
        else:
            section["auto_days"] = days
        if section:
            record["task_archive"] = section
        else:
            record.pop("task_archive", None)
        return record

    if days is not None or clear:
        if project is None:
            change_global_config(ctx, change)
        else:
            rec = ctx.store.change_registration(project, change)
    return archive_policy(ctx.config.read(), rec)


def _timestamp(task, now):
    """Keep the precision and zone of the task's update time (native ledgers use local minutes)."""
    sample = task.get("updated_at") or task.get("updated") or ""
    try:
        previous = datetime.fromisoformat(sample.replace("Z", "+00:00"))
    except (AttributeError, ValueError):
        return datetime.fromtimestamp(now).strftime("%Y-%m-%d %H:%M")
    precision = "seconds" if sample[16:17] == ":" else "minutes"
    if previous.microsecond:
        precision = "microseconds"
    stamp = datetime.fromtimestamp(now, previous.tzinfo).isoformat(
        sep="T" if sample[10:11] == "T" else " ", timespec=precision,
    )
    return stamp.replace("+00:00", "Z") if sample.endswith("Z") else stamp


def set_archived(ctx, ref, *, restore=False):
    ledger = Ledger(ctx)
    tid = ledger.load(ref).id

    def change(task):
        if task is None:
            raise NotFound(f"no task {tid}")
        if restore:
            if not task.pop("archived_at", None):
                return None
            # Start a fresh retention period so an old task stays visible after a restore.
            if "updated_at" in task:
                task["updated_at"] = _timestamp(task, ctx.clock.time())
            task["updated"] = ctx.clock.now()
        else:
            if task.get("status") not in ARCHIVABLE:
                raise Refused(f"cannot archive {tid} with status {task.get('status')}")
            if task.get("archived_at"):
                return None
            task["archived_at"] = _timestamp(task, ctx.clock.time())
        return task

    return ctx.store.change_task(tid, change)


def _expired(task, days, now):
    if not days or task.get("archived_at") or task.get("status") not in ARCHIVABLE:
        return False
    # Older writers only advance "updated". If both fields exist, respect the most recent activity.
    stamps = [task[k] for k in ("updated_at", "updated") if task.get(k)]
    try:
        cutoff = now - days * 86400
        return bool(stamps) and all(
            isinstance(s, str) and len(s) >= 16 and datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp() < cutoff
            for s in stamps
        )
    except (ValueError, OverflowError, OSError):
        return False


def sweep_archive(ctx, *, project=None, candidates=None):
    """Scan once, rechecking project, status and age under the same task lock as normal writers."""
    if project is not None:
        rec = ctx.store.registration(project)
        if rec is None:
            raise NotFound(f"no project {project}")
        project = registration_slug(rec, project)
    config = ctx.config.read()
    default_days = archive_policy(config)["auto_days"]
    policies = {registration_slug(rec): archive_policy(config, rec)["auto_days"]
                for rec in ctx.store.registrations()}
    regs = ctx.store._reg_folder_index()
    now = ctx.clock.time()
    archived = []

    def eligible(task):
        slug = ctx.store._task_slug(task, regs)
        return (project is None or slug == project) and _expired(task, policies.get(slug, default_days), now)

    def mark(current):
        if current is None or not eligible(current):
            return None
        current["archived_at"] = _timestamp(current, now)
        archived.append(current["id"])
        return current

    if candidates is None:
        candidates = ctx.store.tasks(project)
    for task in candidates:
        if eligible(task):
            ctx.store.change_task(task["id"], mark)
    return archived
