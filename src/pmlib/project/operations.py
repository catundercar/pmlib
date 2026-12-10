"""Project-owned operation journal. SQLite serializes acceptance and compare-and-swap updates."""
from __future__ import annotations

from contextlib import closing, contextmanager, suppress
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import time

from ..agents.foreground import READ_ONLY, selected_policy
from . import foreground_metrics
from ..errors import Refused, VersionConflict
from ..home import project_slug
from ..ledger.question import QuestionCard
from ..messaging.address import LogicalAddress
from ..messaging.mailbox import MailboxStore
from ..osutil import pid_alive
from ..store import file_lock, lock_file, project_folders, registration_slug, unlock_file, valid_slug

METRIC_LOCK_TIMEOUT = 0.05
TERMINAL = {"succeeded", "failed", "uncertain", "needs_input", "cancelled"}
PROJECT_CONCURRENCY = 1
QUEUE_LIMIT = 128
RECENT_RESULTS = 10

KINDS = {"agy", "claude", "codex", "pi"}
TOKEN = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._:/-]{0,127}")
ID = re.compile(r"op-[a-f0-9]{32}")
DUE = ("receipt=0 OR pending=1 OR (state IN ('accepted','claimed','running','verifying') "
       "AND (lease IS NULL OR lease<=?))")


def claims_paused(home):
    return (home.root / "operation-claims.paused").exists()


def set_claims_paused(home, paused):
    with file_lock(home.root / "locks" / "operation-claims.lock"):
        marker = home.root / "operation-claims.paused"
        if paused:
            marker.touch()
        else:
            marker.unlink(missing_ok=True)


def operation_key(slug, message, slot=0):
    if not isinstance(message, str) or not 0 < len(message) <= 256 or type(slot) is not int or slot < 0:
        raise Refused("invalid_source")
    key = json.dumps([slug, message, slot], ensure_ascii=False).encode()
    return "op-" + hashlib.sha256(key).hexdigest()[:32]


def local_user_message(env, slug, message):
    return (env.kind == "chat.user" and env.sender.role == "user" and env.sender.project == slug
            and env.project == slug and env.recipient == LogicalAddress.pm(slug)
            and env.cause.get("local_user") is True and env.sender.actor_id == "user:desktop"
            and env.sender.credential_id == "local-uid"
            and env.cause.get("msg_id") == message and env.idempotency_key == f"ui:{slug}:{message}")


def incoming_operations(ctx, slug, reg):
    mailbox = ctx.home.project(slug).pm_mailbox
    if not mailbox.is_dir() or not seat_snapshot(ctx, slug, reg).get("foreground_host"):
        return []
    rows = []
    for item in MailboxStore(mailbox, lock_timeout=0.05).active_items(("accepted", "typed", "consumed")):
        env = item.envelope
        msg = env.body.get("msg_id")
        if not local_user_message(env, slug, msg):
            continue
        text = env.body.get("text")
        if not isinstance(text, str):
            continue
        try:
            action = json.loads(text)
        except ValueError:
            action = explicit_switch(text, slug)
        if not isinstance(action, dict) or action.get("action") != "submit":
            continue
        try:
            intent = submitted_intent(action, msg)
            oid = operation_key(slug, msg)
        except Refused:
            continue
        rows.append({"operation_id": oid, "operation": intent["operation"], "target": intent["target"],
                     "state": "received", "result_version": 0, "updated_at": item.accepted_ms / 1000,
                     "summary": intent["desired"].get("agent_kind", "")})
    return rows


def result_version(row):
    # Cancellation changes the client revision without invalidating the executing owner's lease.
    return row["version"] + (row["cancel_revision"] if "cancel_revision" in row.keys() else 0)


def operation_snapshot(ctx, slug, reg):
    """Project received intents, durable work and the latest results on the owner."""
    if not valid_slug(slug):
        return []
    path = ctx.home.project(slug).root / "operations.sqlite3"
    try:
        incoming = incoming_operations(ctx, slug, reg)
    except (OSError, ValueError):
        incoming = []  # Durable results remain available while the inbox is busy.
    if not path.is_file():
        return incoming
    active = ("accepted", "claimed", "running", "verifying")
    rows = []
    with closing(sqlite3.connect(path.absolute().as_uri() + "?mode=ro", uri=True, timeout=0.05)) as db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN")
        # The active predicate uses the work index. Its complement lets SQLite walk the
        # update-time index and stop after the newest results, independent of journal size.
        for predicate, limit in (("IN", -1), ("NOT IN", RECENT_RESULTS)):
            for row in db.execute(f"SELECT * FROM operations WHERE state {predicate} (?,?,?,?) "
                                  "ORDER BY updated DESC, id LIMIT ?", (*active, limit)):
                intent = json.loads(row["intent"])
                summary = intent["desired"].get("agent_kind") or intent["desired"].get("operation_id", "")
                reason = json.loads(row["evidence"]).get("reason")
                if reason in ("target_offline", "target_busy", "target_offline_timeout", "scope_denied",
                              "effective_seat_unverified", "cancel_effect_unverified", "previous_effect_unverified"):
                    summary = reason
                rows.append({"operation_id": row["id"], "operation": intent["operation"], "target": intent["target"],
                             "state": row["state"], "result_version": result_version(row), "updated_at": row["updated"],
                             "receipt_published": bool(row["receipt"]),
                             "cancel_requested": "cancel_requested" in row.keys() and bool(row["cancel_requested"]),
                             "summary": summary})
        # The seat may have committed while its source message is still in the inbox.
        incoming = [row for row in incoming if not db.execute(
            "SELECT 1 FROM operations WHERE id=?", (row["operation_id"],)).fetchone()]
    return incoming + rows


def explicit_switch(text, slug):
    """Bind common unambiguous requests to the user's words before the model sees any history."""
    match = re.fullmatch(
        r"(?:请|帮我)?(?:把|将)\s*(?:(?P<machine>[a-z0-9_-]+)\s*上(?:的)?\s*)?"
        r"(?:(?P<project>[a-z0-9_-]+)\s*的\s*)?PM\s*(?:切换到|切到|换成)\s*"
        r"(?P<kind>agy|claude|codex|pi)[。.!！]?", text.strip(), re.I)
    if not match:
        match = re.fullmatch(
            r"(?:please )?(?:switch|change|set) (?:the )?(?:(?P<project>[a-z0-9_-]+) )?PM"
            r"(?: on (?P<machine>[a-z0-9_-]+))? to (?P<kind>agy|claude|codex|pi)[.!]?", text.strip(), re.I)
    if not match:
        return None
    return {"action": "submit", "operation": "pm.set_agent",
            "target": {"machine": match["machine"] or "local", "project": match["project"] or slug},
            "desired": {"agent_kind": match["kind"].lower()}}


def input_category(text, slug):
    try:
        action = json.loads(text)
    except ValueError:
        action = explicit_switch(text, slug)
    verb = action.get("action") if isinstance(action, dict) else None
    return verb if verb in ("submit", "lookup", "ask") else "message"


def normalize(intent):
    if not isinstance(intent, dict) or set(intent) != {"operation", "target", "desired"}:
        raise Refused("invalid_target")
    target, desired = intent["target"], intent["desired"]
    op = intent["operation"]
    if (not isinstance(op, str) or not isinstance(target, dict) or set(target) != {"machine", "project"}
            or not all(valid_slug(v) and len(v) <= 128 and v == v.strip() for v in target.values())
            or not isinstance(desired, dict)):
        raise Refused("invalid_target")
    required, optional = {
        "pm.set_agent": ({"agent_kind"}, {"model", "profile"}),
        "worker.dispatch": (set(), {"title", "brief", "profile", "task_id"}),
        "worker.send": ({"task_id", "text"}, set()),
        "worker.review": ({"task_id"}, set()),
        "worker.approve": ({"task_id"}, set()),
        "operation.cancel": ({"operation_id"}, set()),
        "question": ({"question"}, {"options", "recommend"}),
    }.get(op, (None, None))
    if required is None or not required <= desired.keys() <= required | optional:
        raise Refused("invalid_target")
    if op == "worker.dispatch" and "task_id" not in desired and not {"title", "brief"} <= desired.keys():
        raise Refused("invalid_target")
    for key, value in desired.items():
        if key == "options":
            valid = (isinstance(value, list) and len(value) <= 8
                     and all(isinstance(v, str) and v.strip() and len(v) <= 256 for v in value))
        elif key == "recommend":
            valid = type(value) is bool
        elif key == "operation_id":
            valid = isinstance(value, str) and ID.fullmatch(value)
        elif key == "agent_kind":
            valid = isinstance(value, str) and value in KINDS
        elif key in ("profile", "model"):
            valid = isinstance(value, str) and TOKEN.fullmatch(value)
        elif key == "task_id":
            valid = isinstance(value, str) and re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_-]{0,127}", value)
        else:
            valid = isinstance(value, str) and value.strip() and len(value) <= (256 if key == "title" else 8192)
        if not valid:
            raise Refused("invalid_target")
    if op == "question":
        QuestionCard.from_inputs(desired.get("options"), recommend=desired.get("recommend", False))
    if op.startswith("worker.") and target["machine"] != "local":
        raise Refused("target_transport_unsupported")
    return {"operation": op, "target": dict(target), "desired": dict(desired)}


def submitted_intent(action, message):
    if not isinstance(action, dict):
        raise Refused("invalid_action")
    fields = dict(action)
    if fields.pop("action", None) != "submit" or fields.pop("source_message_id", message) != message:
        raise Refused("invalid_source")
    if fields.get("operation") == "question":
        raise Refused("invalid_action")
    return normalize(fields)


def allowed_target(reg, slug, target):
    if not reg or reg.get("archived"):
        return False
    return (target == {"machine": "local", "project": slug}
            or target in (reg.get("operation_targets") or []))


def scoped_task(ctx, intent):
    tid = intent["desired"].get("task_id")
    if not tid:
        return None
    task = ctx.store.task(tid)
    if (not task or task.get("id") != tid
            or ctx.store.task_project_slug(task) != intent["target"]["project"]):
        raise Refused("scope_denied")
    return task


def _seat_lock_held(path) -> bool:
    if not path.exists():
        return False
    try:
        with open(path, "a+") as f:
            lock_file(f)
            unlock_file(f)
    except OSError:
        return True
    return False


def _read_seat_json(path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _expected_seat_terminal(reg) -> str:
    if not isinstance(reg, dict):
        return ""
    term = str(reg.get("terminal") or "").strip()
    if term:
        return term
    pane = str(reg.get("pane") or "").strip()
    return pane[3:] if pane.startswith("hc:") else pane


def legacy_seat_files(ctx, slug, reg, *, require_lock: bool = False):
    """Locate a pre-upgrade seat's `ProjectFiles` when a registration's `slug` differs from its
    folder or Git root name. Matches ONLY when `seat.json["terminal"]` equals `reg`'s registered
    terminal (and, when `require_lock=True`, its `seat.lock` is actively held), so it never
    collides with an enclosing parent project's seat."""
    if not isinstance(reg, dict):
        return None
    expected_term = _expected_seat_terminal(reg)
    if not expected_term:
        return None
    eff_slug = (slug if valid_slug(slug) else "") or registration_slug(reg)
    repo = str(reg.get("repo") or "").strip()
    if not repo:
        folders = project_folders(reg)
        repo = str(folders[0]["path"]) if folders else ""
    if not repo:
        return None
    seen = {eff_slug} if eff_slug else set()
    # Fast-path: legacy_seat_files can only match an existing seat.json with terminal == expected_term.
    # Avoid spawning `git` on every poll when no other project directory holds a matching seat.json.
    matching_slugs: set[str] = set()
    projects_root = ctx.home.projects
    if projects_root.is_dir():
        try:
            with os.scandir(projects_root) as it:
                for entry in it:
                    if not entry.is_dir() or entry.name in seen:
                        continue
                    data = _read_seat_json(Path(entry.path) / "seat.json")
                    if data.get("terminal") == expected_term:
                        matching_slugs.add(entry.name)
        except OSError:
            matching_slugs = set()
    if not matching_slugs:
        return None
    candidates = []
    repo_slug = project_slug(repo)
    if repo_slug and repo_slug not in seen:
        seen.add(repo_slug)
        if repo_slug in matching_slugs:
            candidates.append(ctx.home.project(repo_slug))
    git = getattr(ctx, "git", None)
    if git is not None and (matching_slugs - seen):
        with suppress(Exception):
            git_root = git.project_root(repo)
            if git_root:
                git_slug = project_slug(git_root)
                if git_slug and git_slug not in seen:
                    seen.add(git_slug)
                    if git_slug in matching_slugs:
                        candidates.append(ctx.home.project(git_slug))
    for cand in candidates:
        if require_lock and not _seat_lock_held(cand.seat_lock):
            continue
        data = _read_seat_json(cand.seat_state)
        if data.get("terminal") == expected_term:
            return cand
    return None


def seat_snapshot(ctx, slug, reg):
    eff_slug = (slug if valid_slug(slug) else "") or (registration_slug(reg) if isinstance(reg, dict) else "")
    if eff_slug:
        files = ctx.home.project(eff_slug)
        data = _read_seat_json(files.seat_state)
        if data:
            return data
        legacy = legacy_seat_files(ctx, eff_slug, reg, require_lock=False)
        if legacy is not None:
            return _read_seat_json(legacy.seat_state)
        return {}
    if isinstance(reg, dict) and reg.get("repo"):
        return _read_seat_json(ctx.home.project_for(reg["repo"]).seat_state)
    return {}


def foreground_report(ctx, slug, reg, seat):
    """Read the report only if it belongs to the current restricted child."""
    pid = seat.get("agent_pid")
    terminal = reg.get("terminal") if reg.get("runtime") == "hc" else reg.get("pane")
    if (not seat.get("foreground_host") or not terminal or seat.get("terminal") != terminal
            or not isinstance(pid, int) or pid <= 0 or not pid_alive(pid)):
        return {}
    try:
        report = json.loads((ctx.home.project(slug).root / "foreground-ready.json").read_text())
    except (OSError, ValueError):
        return {}
    if (isinstance(report, dict) and report.get("pid") == pid and report.get("epoch") == (reg.get("epoch") or 1)
            and report.get("agent_kind", "agy") == reg.get("agent") == seat.get("kind")):
        return report
    return {}


class Operations:
    lease_seconds = 30.0

    def __init__(self, ctx, slug):
        if not valid_slug(slug):
            raise Refused("invalid_target")
        self.ctx = ctx
        self.slug = slug
        self.root = ctx.home.project(slug).ensure()
        self.path = self.root / "operations.sqlite3"

    @contextmanager
    def transaction(self, *, write=False, timeout=0.45):
        with closing(sqlite3.connect(self.path, timeout=timeout, isolation_level=None)) as db:
            db.row_factory = sqlite3.Row
            if write:
                db.execute("BEGIN IMMEDIATE")
                db.execute("""CREATE TABLE IF NOT EXISTS operations (
                    id TEXT PRIMARY KEY, intent TEXT NOT NULL, message TEXT NOT NULL, state TEXT NOT NULL,
                    version INTEGER NOT NULL, owner TEXT, lease REAL, receipt INTEGER NOT NULL DEFAULT 0,
                    pending INTEGER NOT NULL DEFAULT 0, evidence TEXT NOT NULL DEFAULT '{}',
                    created REAL NOT NULL, updated REAL NOT NULL, floor INTEGER NOT NULL)""")
                columns = {r[1] for r in db.execute("PRAGMA table_info(operations)")}
                if "seat_epoch" not in columns:
                    db.execute("ALTER TABLE operations ADD COLUMN seat_epoch INTEGER")
                if "cancel_requested" not in columns:
                    db.execute("ALTER TABLE operations ADD COLUMN cancel_requested INTEGER NOT NULL DEFAULT 0")
                if "cancel_revision" not in columns:
                    db.execute("ALTER TABLE operations ADD COLUMN cancel_revision INTEGER NOT NULL DEFAULT 0")
                db.execute("CREATE INDEX IF NOT EXISTS work ON operations(state, created)")
                db.execute("CREATE INDEX IF NOT EXISTS recent_operations ON operations(updated DESC, id)")
            yield db
            if write:
                db.commit()

    def now_ms(self):
        return int(self.ctx.clock.time() * 1000)

    def record_ingress(self, message, engine, category, accepted_ms):
        with suppress(sqlite3.Error, OSError), self.transaction(write=True, timeout=METRIC_LOCK_TIMEOUT) as db:
            foreground_metrics.prepare(db)
            foreground_metrics.ingress(db, message, engine, selected_policy(self.ctx.home), category, accepted_ms)

    def mark_message(self, message, field, *, outcome=None):
        with suppress(sqlite3.Error, OSError), self.transaction(write=True, timeout=METRIC_LOCK_TIMEOUT) as db:
            foreground_metrics.mark(db, message, field, self.now_ms())
            if outcome:
                db.execute("UPDATE foreground_latency SET outcome=COALESCE(outcome,?) WHERE message=?", (outcome, message))

    def latency_report(self, since_ms=None):
        if self.path.is_file():
            with self.transaction() as db:
                if db.execute("SELECT 1 FROM sqlite_master WHERE name='foreground_latency'").fetchone():
                    return foreground_metrics.report(db.execute("SELECT * FROM foreground_latency WHERE t0>=?",
                                                                (since_ms or 0,)))
        return []

    def operation_id(self, message, slot=0):
        return operation_key(self.slug, message, slot)

    def accept(self, message, slot, intent, floor, *, timeout=0.45, seat_epoch=None):
        intent = normalize(intent)
        encoded = json.dumps(intent, sort_keys=True, separators=(",", ":"))
        op = self.operation_id(message, slot)
        with self.transaction(write=True, timeout=timeout) as db:
            row = db.execute("SELECT intent FROM operations WHERE id=?", (op,)).fetchone()
            if row:
                if row[0] != encoded:
                    raise VersionConflict("idempotency_conflict")
            else:
                if selected_policy(self.ctx.home) == READ_ONLY:
                    raise Refused("foreground_lookup_only")
                active = db.execute("SELECT count(*) FROM operations WHERE state IN "
                                    "('accepted','claimed','running','verifying')").fetchone()[0]
                if active >= QUEUE_LIMIT and intent["operation"] != "operation.cancel":
                    raise Refused("queue_full")
                now = time.time()
                db.execute("INSERT INTO operations(id,intent,message,state,version,created,updated,floor,seat_epoch) "
                           "VALUES(?,?,?,'accepted',1,?,?,?,?)", (op, encoded, message, now, now, floor, seat_epoch))
                if intent["operation"] == "operation.cancel":
                    effect = self._cancel(db, intent, now)
                    db.execute("UPDATE operations SET state='succeeded', pending=1, evidence=? WHERE id=?",
                               (json.dumps(effect), op))
                elif intent["operation"] == "question":
                    db.execute("UPDATE operations SET state='needs_input', pending=1, receipt=1 WHERE id=?", (op,))
        if not row and seat_epoch is not None:
            self.mark_message(message, "t1")
        return {"operation_id": op, "state": "accepted", "target": intent["target"]}

    def _cancel(self, db, intent, now):
        oid = intent["desired"]["operation_id"]
        row = db.execute("SELECT * FROM operations WHERE id=?", (oid,)).fetchone()
        if not row or json.loads(row["intent"])["target"] != intent["target"]:
            raise Refused("operation_not_found")
        state = row["state"]
        if state in ("accepted", "claimed"):
            db.execute("UPDATE operations SET state='cancelled', pending=1, cancel_requested=1, version=version+1,"
                       " owner=NULL, lease=NULL, updated=?, evidence=? WHERE id=?",
                       (now, '{"reason":"cancelled_before_execution"}', oid))
            state = "cancelled"
        elif state not in TERMINAL:
            db.execute("UPDATE operations SET cancel_requested=1, cancel_revision=1, updated=? "
                       "WHERE id=? AND cancel_requested=0", (now, oid))
        return {"operation_id": oid, "target_state": state,
                "reason": "cancel_requested" if state not in TERMINAL else state}

    def row(self, op, *, timeout=0.45):
        if not isinstance(op, str) or not ID.fullmatch(op):
            raise Refused("invalid_operation_id")
        if not self.path.exists():
            return None
        with self.transaction(timeout=timeout) as db:
            row = db.execute("SELECT * FROM operations WHERE id=?", (op,)).fetchone()
            return dict(row) if row else None

    def lookup(self, op, timeout):
        row = self.row(op, timeout=timeout)
        if not row:
            raise Refused("operation_not_found")
        return {"operation_id": op, "state": row["state"], "version": result_version(row),
                "cancel_requested": bool(row.get("cancel_requested")), "observed_at": row["updated"], "evidence": json.loads(row["evidence"])}

    def publish(self, row, receipt=False):
        field = "receipt" if receipt else "pending"
        old, new = (0, 1) if receipt else (1, 0)
        if row[field] != old:
            return
        state = "accepted" if receipt else row["state"]
        event_key = row["id"] + ("/accepted" if receipt else f'/result/{result_version(row)}')
        evidence = {} if receipt else json.loads(row["evidence"])
        event = {"type": "pm", "at": self.ctx.clock.now_sec(), "operation_id": row["id"],
                 "state": state, "target": json.loads(row["intent"])["target"], "event_key": event_key, "msg_id": row["message"], "notice": not receipt,
                 "text": f'{row["id"]} · {state}', "evidence": evidence}
        if evidence.get("reason"):
            event["text"] += " · " + evidence["reason"]
        intent = json.loads(row["intent"])
        if intent["operation"] == "question":
            desired = intent["desired"]
            task_id = "question-" + row["id"]
            reg = self.ctx.store.registration(self.slug) or {}
            fields = QuestionCard.from_inputs(desired.get("options"), recommend=desired.get("recommend", False)).to_fields()
            event.update(type="thread", task=task_id, title=desired["question"], status="blocked",
                         text=desired["question"], by="pm", notice=False, **fields)
            task = {"id": task_id, "project_slug": self.slug, "project": reg.get("project") or self.slug,
                    "repo": reg.get("repo") or "", "title": event["title"], "owner": "pm", "status": "blocked",
                    "created": event["at"], "updated": event["at"], "log": [
                        {"at": event["at"], "by": "pm", "text": event["text"]}], **fields}
            self.ctx.store.change_task(task_id, lambda cur: None if cur else task, timeout=0.45)
        self.ctx.store.append_event(self.slug, event, dedup_since=row["floor"], timeout=0.45)
        with self.transaction(write=True) as db:
            db.execute(f"UPDATE operations SET {field}=? WHERE id=? AND {field}=?", (new, row["id"], old))
        if receipt or intent["operation"] == "question":
            self.mark_message(row["message"], "t2")

    def _due_rows(self, db, columns, suffix):
        if claims_paused(self.ctx.home):
            return db.execute(f"SELECT {columns} FROM operations WHERE receipt=0 OR pending=1 {suffix}")
        return db.execute(f"SELECT {columns} FROM operations WHERE {DUE} {suffix}", (time.time(),))

    def has_work(self):
        if not self.path.exists():
            return False
        with self.transaction() as db:
            return self._due_rows(db, "1", "LIMIT 1").fetchone() is not None

    def pending(self):
        if not self.path.is_file():
            return []
        with self.transaction() as db:
            return [dict(r) for r in self._due_rows(db, "*", "ORDER BY created LIMIT 128")]

    def claim(self, row, owner):
        with file_lock(self.ctx.home.root / "locks" / "operation-claims.lock", timeout=0.45), self.transaction(write=True) as db:
            now = time.time()
            if claims_paused(self.ctx.home):
                return None
            active = db.execute("SELECT count(*) FROM operations WHERE owner IS NOT NULL AND lease>? "
                                "AND state IN ('claimed','running','verifying')", (now,)).fetchone()[0]
            if active >= PROJECT_CONCURRENCY:
                return None
            changed = db.execute("UPDATE operations SET owner=?, lease=?, version=version+1, "
                                 "state=CASE WHEN state='accepted' THEN 'claimed' ELSE state END, updated=? "
                                 "WHERE id=? AND version=? AND (lease IS NULL OR lease<=?) AND receipt=1 "
                                 "AND state IN ('accepted','claimed','running','verifying')",
                                 (owner, now + self.lease_seconds, now, row["id"], row["version"], now)).rowcount
            if not changed:
                return None
            return dict(db.execute("SELECT * FROM operations WHERE id=?", (row["id"],)).fetchone())

    def renew(self, op, owner):
        now = time.time()
        with self.transaction(write=True) as db:
            # Claim tokens are unique per attempt. A heartbeat never extends an expired or transferred lease.
            return bool(db.execute("UPDATE operations SET lease=? WHERE id=? AND owner=? AND lease>? "
                                   "AND state IN ('claimed','running','verifying')",
                                   (now + self.lease_seconds, op, owner, now)).rowcount)

    def transition(self, row, state, evidence=None, *, retry_after=None):
        now = time.time()
        with self.transaction(write=True) as db:
            if state == "accepted" and db.execute("SELECT cancel_requested FROM operations WHERE id=?",
                                                  (row["id"],)).fetchone()[0]:
                state, evidence, retry_after = "cancelled", {"reason": "cancelled_before_execution"}, None
            changed = db.execute("UPDATE operations SET state=?, evidence=?, version=version+1, "
                                 "owner=?, lease=?, pending=?, updated=? WHERE id=? AND owner=? AND version=? AND lease>?",
                                 (state, json.dumps(evidence or {}), row["owner"] if retry_after is None else None,
                                  now + (self.lease_seconds if retry_after is None else retry_after), int(state in TERMINAL), now,
                                  row["id"], row["owner"], row["version"], now)).rowcount
            if not changed:
                raise VersionConflict("stale_operation_lease")
            updated = dict(db.execute("SELECT * FROM operations WHERE id=?", (row["id"],)).fetchone())
        if state in ("running", "succeeded"):
            self.mark_message(row["message"], "started" if state == "running" else "verified")
        return updated
