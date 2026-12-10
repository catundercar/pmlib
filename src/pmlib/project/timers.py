"""Durable timers of one project (`projects/<slug>/timers.sqlite3`): a follow-up the PM sets for itself, or a fixed
interval schedule. A due timer never starts a turn: the project's deliverer turns it into one `event.timer` envelope
in the PM's mailbox and the PM reads it when idle, as every other event.

Firing is two locked steps on the row (`BEGIN IMMEDIATE`), state first: (1) the row moves on (a follow-up to
`fired`, a schedule to its next due time) and records the occurrence as `pending`; (2) the envelope is enqueued under
the idempotency key `timer:<slug>:<id>:<occurrence_ms>` and `pending` is cleared. A crash after (1) leaves the
occurrence pending, and the next deliverer only finishes (2), whose enqueue the mailbox answers with the envelope it
already holds when the crash came after it: each occurrence is counted once and sent once. A cancel takes the same
row lock and either finds the occurrence still pending (it is dropped) or its envelope unsent (it is superseded); one
a sender has already claimed makes the cancel of a follow-up fail, so `cancelled` always means nothing more arrives.

A schedule keeps its grid: the next occurrence is the first `due + k * interval` after now, never `now + interval`,
so it does not drift; occurrences missed while no deliverer ran (a sleeping machine, an absent PM) are sent once, as
the latest one with `missed: n`, and an earlier fire of the same timer still unsent in the mailbox is folded into the
new one (`coalesced`) in the mailbox's own locked write instead of piling up.

A `system` timer (owner `system:<job>`, armed by the harness with `SystemTimers.ensure_system`) is a schedule whose
fire runs that job in the deliverer instead of waking the PM: a deterministic check (the 24h stale scan) that costs
no model token. System timers live in their own file, `system-timers.sqlite3`: a deliverer of an older install reads
only `timers.sqlite3` and fires every armed row there into the PM's inbox, so it must never find one. Their fire
goes through the same two steps, so a job must be idempotent; the CLI cannot cancel one. Layer 3."""
from __future__ import annotations

from contextlib import closing, contextmanager
import dataclasses
import datetime
import json
import re
import secrets
import sqlite3
from typing import Any, Callable, Iterator, Mapping

from ..errors import NotFound, Refused
from ..messaging.address import LogicalAddress
from ..messaging.envelope import P4_BATCH, Envelope, new_env_id
from ..messaging.mailbox import MailboxStore
from ..messaging.principal import Principal
from ..store import valid_slug

TIMER_ID = re.compile(r"tm-[a-f0-9]{10}")
KINDS = ("follow_up", "schedule", "system")
STATES = ("armed", "fired", "cancelled", "failed")
MIN_INTERVAL_S = 60            # a schedule more often than this is a poll, not a timer
MAX_HORIZON_S = 400 * 86400    # how far ahead a timer may be set
MAX_ARMED = 100                # armed timers per project
MAX_NOTE = 1000
MAX_ATTEMPTS = 3               # failed enqueues of one occurrence before the timer is `failed`
RETRY_BASE_S = 30              # backoff after a failed enqueue: 30 s, 60 s, ...
FIRE_BATCH = 32                # due timers fired per look
RECHECK_S = 60.0               # longest a deliverer waits on a timer without reading the wall clock again
LOCK_TIMEOUT = 5.0

_DURATION = re.compile(r"(\d+)\s*(w|d|h|m|s)")
_UNIT_S = {"w": 604800, "d": 86400, "h": 3600, "m": 60, "s": 1}


def parse_duration(text: str) -> int:
    """Seconds in `90s`, `15m`, `1h30m`, `2d`, `1w` (a bare number is seconds)."""
    raw = str(text or "").strip().lower()
    if raw.isdigit():
        return int(raw)
    pos, total = 0, 0
    for m in _DURATION.finditer(raw):
        if raw[pos:m.start()].strip():
            break
        total += int(m.group(1)) * _UNIT_S[m.group(2)]
        pos = m.end()
    if not raw or pos == 0 or raw[pos:].strip():
        raise Refused(f"bad duration {text!r}: use e.g. 90s, 15m, 1h30m, 2d")
    return total


def parse_at(text: str) -> int:
    """Epoch ms of an ISO 8601 time (`2026-12-06T09:00`, `2026-12-06 09:00:00+08:00`, `...Z`); local time if naive."""
    raw = str(text or "").strip()
    if raw.endswith(("Z", "z")):
        raw = raw[:-1] + "+00:00"
    try:
        when = datetime.datetime.fromisoformat(raw)
    except ValueError:
        raise Refused(f"bad time {text!r}: use ISO 8601, e.g. 2026-12-06T09:00 or 2026-12-06T09:00+08:00") from None
    return int(when.timestamp() * 1000)  # a naive time is read as local time


def fmt_duration(seconds: float) -> str:
    left = int(max(0, round(seconds)))
    if left < 60:
        return f"{left}s"
    parts = []
    for unit in ("d", "h", "m"):
        n, left = divmod(left, _UNIT_S[unit])
        if n:
            parts.append(f"{n}{unit}")
    return "".join(parts[:2]) or "0m"


def fmt_ms(ms: int) -> str:
    return datetime.datetime.fromtimestamp(ms / 1000).strftime("%Y-%m-%d %H:%M:%S")


def plan_fire(row: Mapping[str, Any], now_ms: int) -> tuple[int, int, int | None]:
    """(occurrence_ms, missed, next_due_ms) for a due row: a follow-up fires its one occurrence; a schedule fires the
    latest occurrence not after now, counts the ones before it it skipped, and keeps its grid for the next."""
    due = int(row["due_ms"])
    interval = int(row["interval_ms"] or 0)
    if row["kind"] not in ("schedule", "system") or interval <= 0:
        return due, 0, None
    missed = max(0, (now_ms - due) // interval)
    occurrence = due + missed * interval
    return occurrence, int(missed), occurrence + interval


def idempotency_key(slug: str, timer_id: str, occurrence_ms: int) -> str:
    return f"timer:{slug}:{timer_id}:{int(occurrence_ms)}"


def row_dict(row: Mapping[str, Any]) -> dict[str, Any]:
    out = {k: row[k] for k in row.keys()}
    try:
        out["context"] = json.loads(out.get("context") or "{}")
    except ValueError:
        out["context"] = {}
    return out


class Timers:
    """The timer table of one project. Every write is one `BEGIN IMMEDIATE` transaction; reads of a project that
    never set a timer create nothing."""

    def __init__(self, ctx: Any, slug: str) -> None:
        if not valid_slug(slug):
            raise Refused(f"invalid project {slug!r}")
        self.ctx = ctx
        self.slug = slug
        self.files = ctx.home.project(slug)
        self.path = self.files.root / "timers.sqlite3"

    def now_ms(self) -> int:
        return int(float(self.ctx.clock.time()) * 1000)

    def exists(self) -> bool:
        return self.path.is_file()

    @contextmanager
    def transaction(self, *, write: bool = False, timeout: float = LOCK_TIMEOUT) -> Iterator[sqlite3.Connection]:
        if write:
            self.files.root.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=timeout, isolation_level=None)) as db:
            db.row_factory = sqlite3.Row
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            if write:
                db.execute("""CREATE TABLE IF NOT EXISTS timers (
                    id TEXT PRIMARY KEY, project TEXT NOT NULL, kind TEXT NOT NULL, owner TEXT NOT NULL,
                    due_ms INTEGER NOT NULL, interval_ms INTEGER, note TEXT NOT NULL,
                    context TEXT NOT NULL DEFAULT '{}', state TEXT NOT NULL,
                    fired_count INTEGER NOT NULL DEFAULT 0, fired_through_ms INTEGER NOT NULL DEFAULT 0,
                    last_fired_ms INTEGER, missed_total INTEGER NOT NULL DEFAULT 0,
                    attempts INTEGER NOT NULL DEFAULT 0, retry_ms INTEGER NOT NULL DEFAULT 0,
                    last_error TEXT NOT NULL DEFAULT '', created_by TEXT NOT NULL DEFAULT '',
                    created_ms INTEGER NOT NULL, updated_ms INTEGER NOT NULL)""")
                columns = {r[1] for r in db.execute("PRAGMA table_info(timers)")}
                if "pending_ms" not in columns:
                    db.execute("ALTER TABLE timers ADD COLUMN pending_ms INTEGER")
                if "pending_missed" not in columns:
                    db.execute("ALTER TABLE timers ADD COLUMN pending_missed INTEGER NOT NULL DEFAULT 0")
                db.execute("CREATE INDEX IF NOT EXISTS armed ON timers(state, due_ms)")
            yield db
            db.commit()  # a read transaction ends here too; an exception leaves it to close(), which rolls back

    # ── the CLI side ────────────────────────────────────────────────────────────────────────────────────────────

    def set(self, *, due_ms: int, note: str, interval_s: int | None = None, owner: str = "pm",
            context: Mapping[str, Any] | None = None, created_by: str = "") -> dict[str, Any]:
        """Arm a timer: a follow-up at `due_ms`, or with `interval_s` a schedule whose first occurrence is `due_ms`."""
        now = self.now_ms()
        note = str(note or "").strip()
        if not note:
            raise Refused("a timer needs --note: what to look at when it fires")
        if len(note) > MAX_NOTE:
            raise Refused(f"--note is longer than {MAX_NOTE} characters")
        due_ms = int(due_ms)
        if due_ms < now - 1000:
            raise Refused(f"{fmt_ms(due_ms)} is in the past")
        if due_ms > now + MAX_HORIZON_S * 1000:
            raise Refused(f"a timer may be set at most {MAX_HORIZON_S // 86400} days ahead")
        interval_ms = None
        if interval_s is not None:
            if int(interval_s) < MIN_INTERVAL_S:
                raise Refused(f"--every must be at least {MIN_INTERVAL_S}s")
            if int(interval_s) > MAX_HORIZON_S:
                raise Refused(f"--every may be at most {MAX_HORIZON_S // 86400} days")
            interval_ms = int(interval_s) * 1000
        kind = "schedule" if interval_ms else "follow_up"
        timer_id = "tm-" + secrets.token_hex(5)
        with self.transaction(write=True) as db:
            armed = db.execute("SELECT COUNT(*) FROM timers WHERE state='armed'").fetchone()[0]
            if armed >= MAX_ARMED:
                raise Refused(f"project {self.slug} already has {armed} armed timers; cancel some first")
            db.execute(
                "INSERT INTO timers (id, project, kind, owner, due_ms, interval_ms, note, context, state, created_by,"
                " created_ms, updated_ms) VALUES (?,?,?,?,?,?,?,?, 'armed', ?,?,?)",
                (timer_id, self.slug, kind, owner, max(due_ms, now), interval_ms, note,
                 json.dumps(dict(context or {}), ensure_ascii=False), created_by, now, now))
            row = db.execute("SELECT * FROM timers WHERE id=?", (timer_id,)).fetchone()
        return row_dict(row)

    def ensure_system(self, owner: str, *, interval_s: int, note: str, first_due_ms: int | None = None,
                      context: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """The armed `system` timer of `owner` (`system:<job>`), armed now when there is none (never a second one,
        also when two deliverers start at once: the check and the insert are one write transaction). Only in the
        system file; a busy table raises `sqlite3.OperationalError` after a short wait (the caller tries again)."""
        if not isinstance(self, SystemTimers):
            raise Refused("system timers are kept apart from the PM's timers; use SystemTimers")
        if not str(owner).startswith("system:"):
            raise Refused(f"a system timer's owner is system:<job>, not {owner!r}")
        if int(interval_s) < MIN_INTERVAL_S:
            raise Refused(f"a system timer runs at most every {MIN_INTERVAL_S}s")
        now = self.now_ms()
        with self.transaction(write=True, timeout=0.5) as db:
            row = db.execute("SELECT * FROM timers WHERE project=? AND owner=? AND kind='system' AND state='armed' "
                             "ORDER BY created_ms LIMIT 1", (self.slug, owner)).fetchone()
            if row is None:
                timer_id = "tm-" + secrets.token_hex(5)
                db.execute(
                    "INSERT INTO timers (id, project, kind, owner, due_ms, interval_ms, note, context, state,"
                    " created_by, created_ms, updated_ms) VALUES (?,?, 'system', ?,?,?,?,?, 'armed', 'harness', ?,?)",
                    (timer_id, self.slug, owner, max(int(first_due_ms or now), now), int(interval_s) * 1000,
                     str(note)[:MAX_NOTE], json.dumps(dict(context or {}), ensure_ascii=False), now, now))
                row = db.execute("SELECT * FROM timers WHERE id=?", (timer_id,)).fetchone()
        return row_dict(row)

    def list(self, *, include_done: bool = False) -> list[dict[str, Any]]:
        if not self.exists():
            return []
        where = "" if include_done else " WHERE state='armed'"
        with self.transaction() as db:
            if not db.execute("SELECT 1 FROM sqlite_master WHERE name='timers'").fetchone():
                return []
            rows = db.execute(f"SELECT * FROM timers{where} ORDER BY state='armed' DESC, due_ms, id").fetchall()
        return [row_dict(r) for r in rows if r["project"] == self.slug]

    def get(self, timer_id: str) -> dict[str, Any] | None:
        if not TIMER_ID.fullmatch(str(timer_id or "")) or not self.exists():
            return None
        with self.transaction() as db:
            if not db.execute("SELECT 1 FROM sqlite_master WHERE name='timers'").fetchone():
                return None
            row = db.execute("SELECT * FROM timers WHERE id=?", (timer_id,)).fetchone()
        return row_dict(row) if row is not None and row["project"] == self.slug else None

    def mailbox(self) -> Any:
        """The PM mailbox of this project (its folder holds the timer table too), or None before it exists."""
        root = self.files.pm_mailbox
        return MailboxStore(root, clock=self.ctx.clock) if root.is_dir() else None

    def cancel(self, timer_id: str, *, owner: str | None = None) -> dict[str, Any]:
        """Cancel a timer so that nothing more of it reaches the PM. `owner` set: only a timer of that owner (a
        worker's own). Under the row lock (the one a fire takes) an occurrence still pending is dropped and every
        envelope of the timer no sender has claimed is superseded. Refused when that cannot be promised: a
        follow-up already fired and sent, or being sent now; a schedule is still stopped, and the answer counts
        the fires already on their way (`in_flight`)."""
        if not TIMER_ID.fullmatch(str(timer_id or "")):
            raise Refused(f"bad timer id {timer_id!r}")
        if not self.exists():
            raise NotFound(f"no timer {timer_id} in project {self.slug}")
        now = self.now_ms()
        with self.transaction(write=True) as db:
            row = db.execute("SELECT * FROM timers WHERE id=?", (timer_id,)).fetchone()
            if row is None or row["project"] != self.slug:
                raise NotFound(f"no timer {timer_id} in project {self.slug}")
            if row["kind"] == "system":
                raise Refused(f"timer {timer_id} is the harness's {row['owner']}; silence what it sends with "
                              "`pm.py outbox mute` or `pm.py outbox snooze` instead")
            if owner is not None and row["owner"] != owner:
                raise Refused(f"timer {timer_id} belongs to {row['owner']}; only its owner or the PM may cancel it")
            if row["state"] in ("cancelled", "failed"):
                raise Refused(f"timer {timer_id} is already {row['state']}")
            dropped, in_flight = self._withdraw(row, now)
            if in_flight and row["kind"] != "schedule":
                raise Refused(f"timer {timer_id} already fired"
                              + (f" ({fmt_ms(row['last_fired_ms'])})" if row["last_fired_ms"] else "")
                              + " and its event has been or is being delivered")
            if row["state"] == "fired" and not dropped and row["pending_ms"] is None:
                # A follow-up whose one envelope is no longer in the mailbox's active set: the PM already had it.
                raise Refused(f"timer {timer_id} already fired"
                              + (f" ({fmt_ms(row['last_fired_ms'])})" if row["last_fired_ms"] else ""))
            db.execute("UPDATE timers SET state='cancelled', pending_ms=NULL, pending_missed=0, updated_ms=? "
                       "WHERE id=?", (now, timer_id))
            out = row_dict(db.execute("SELECT * FROM timers WHERE id=?", (timer_id,)).fetchone())
        out["withdrawn"] = max(dropped, 1 if row["pending_ms"] is not None else 0)
        out["in_flight"] = in_flight
        return out

    def _withdraw(self, row: Mapping[str, Any], now: int) -> tuple[int, int]:
        """Supersede the timer's unsent envelopes (claimed ones are left to their sender). (superseded, in_flight):
        in_flight counts the ones a sender claimed or typed and the PM has not finished with."""
        mailbox = self.mailbox()
        if mailbox is None:
            return 0, 0
        dropped = in_flight = 0
        for it in mailbox.active_items():
            body = it.envelope.body if isinstance(it.envelope.body, Mapping) else {}
            if it.envelope.kind != "event.timer" or body.get("timer_id") != row["id"]:
                continue
            if it.state == "accepted":
                after = mailbox.transition(it.envelope.env_id, "superseded", now_ms=now, from_states=("accepted",),
                                           unclaimed=True, hold_reason="timer_cancelled")
                if after.state == "superseded":
                    dropped += 1
                    continue
            if it.state not in ("superseded", "expired", "failed"):
                in_flight += 1
        return dropped, in_flight

    # ── the deliverer side ──────────────────────────────────────────────────────────────────────────────────────

    def next_due_ms(self) -> int | None:
        """When the earliest timer may need a look: an armed one's due time, or a pending occurrence (fired, not yet
        enqueued), each no earlier than its retry time after a failed enqueue."""
        if not self.exists():
            return None
        with self.transaction() as db:
            if not db.execute("SELECT 1 FROM sqlite_master WHERE name='timers'").fetchone():
                return None
            cols = {r[1] for r in db.execute("PRAGMA table_info(timers)")}
            pending = "pending_ms IS NOT NULL" if "pending_ms" in cols else "0"
            row = db.execute(
                f"SELECT MIN(CASE WHEN {pending} THEN retry_ms ELSE MAX(due_ms, retry_ms) END) FROM timers "
                f"WHERE project=? AND (state='armed' OR ({pending} AND state='fired'))", (self.slug,)).fetchone()
        return int(row[0]) if row and row[0] is not None else None

    def fire_due(self, emit: Callable[[dict[str, Any], int, int], Any], *, now_ms: int | None = None,
                 limit: int = FIRE_BATCH) -> list[dict[str, Any]]:
        """Fire every timer due by now and finish every pending occurrence: `emit(row, occurrence_ms, missed)` must
        enqueue idempotently. Returns one dict per occurrence handed to `emit` and finished."""
        if not self.exists():
            return []
        now = self.now_ms() if now_ms is None else int(now_ms)
        with self.transaction() as db:
            if not db.execute("SELECT 1 FROM sqlite_master WHERE name='timers'").fetchone():
                return []
            current = "pending_ms" in {r[1] for r in db.execute("PRAGMA table_info(timers)")}
        if not current:
            with self.transaction(write=True, timeout=0.5):
                pass  # a table from before the pending columns gains them
        with self.transaction() as db:
            ids = [r[0] for r in db.execute(
                "SELECT id FROM timers WHERE project=? AND retry_ms<=? AND ((state='armed' AND due_ms<=?) "
                "OR (pending_ms IS NOT NULL AND state IN ('armed','fired'))) ORDER BY due_ms, id LIMIT ?",
                (self.slug, now, now, int(limit)))]
        fired: list[dict[str, Any]] = []
        for timer_id in ids:
            for _ in range(2):  # finish a pending occurrence, then fire one that fell due meanwhile
                try:
                    done = self._fire_one(timer_id, emit, now)
                except sqlite3.OperationalError:
                    break  # another deliverer holds the table: it does this one, or the next look does
                except Exception as err:  # noqa: BLE001 - the mailbox refused or failed: retry with backoff
                    self._failed(timer_id, err, now)
                    break
                if done is None:
                    break
                fired.append(done)
        return fired

    def _fire_one(self, timer_id: str, emit: Callable[[dict[str, Any], int, int], Any],
                  now: int) -> dict[str, Any] | None:
        # Step 1: the row moves on and the occurrence is recorded as pending, committed before anything is sent.
        with self.transaction(write=True, timeout=0.5) as db:
            row = db.execute("SELECT * FROM timers WHERE id=?", (timer_id,)).fetchone()
            if row is None or row["project"] != self.slug or row["retry_ms"] > now:
                return None
            if row["pending_ms"] is None:
                if row["state"] != "armed" or row["due_ms"] > now:
                    return None  # cancelled, or fired by another deliverer while this one waited for the lock
                occurrence, missed, next_due = plan_fire(row, now)
                db.execute(
                    "UPDATE timers SET state=?, due_ms=?, pending_ms=?, pending_missed=?, fired_count=fired_count+1,"
                    " fired_through_ms=?, last_fired_ms=?, missed_total=missed_total+?, updated_ms=? WHERE id=?",
                    ("fired" if next_due is None else "armed", row["due_ms"] if next_due is None else next_due,
                     occurrence, missed, occurrence, now, missed, now, timer_id))
        # Step 2: send it and clear pending, under the lock a cancel takes too.
        with self.transaction(write=True, timeout=0.5) as db:
            row = db.execute("SELECT * FROM timers WHERE id=?", (timer_id,)).fetchone()
            if row is None or row["pending_ms"] is None or row["state"] not in ("armed", "fired"):
                return None  # cancelled in between, or finished by another deliverer
            occurrence, missed = int(row["pending_ms"]), int(row["pending_missed"])
            emit(row_dict(row), occurrence, missed)
            db.execute("UPDATE timers SET pending_ms=NULL, pending_missed=0, attempts=0, retry_ms=0, last_error='',"
                       " updated_ms=? WHERE id=?", (now, timer_id))
        return {**row_dict(row), "occurrence_ms": occurrence, "missed": missed,
                "next_due_ms": int(row["due_ms"]) if row["state"] == "armed" else None}

    def _failed(self, timer_id: str, err: BaseException, now: int) -> None:
        try:
            with self.transaction(write=True, timeout=0.5) as db:
                row = db.execute("SELECT attempts, state FROM timers WHERE id=?", (timer_id,)).fetchone()
                if row is None or row["state"] not in ("armed", "fired"):
                    return
                attempts = int(row["attempts"]) + 1
                state = "failed" if attempts >= MAX_ATTEMPTS else row["state"]
                retry = now + RETRY_BASE_S * 1000 * (2 ** (attempts - 1))
                db.execute("UPDATE timers SET attempts=?, state=?, retry_ms=?, last_error=?, updated_ms=? WHERE id=?",
                           (attempts, state, retry, f"{type(err).__name__}: {err}"[:300], now, timer_id))
        except sqlite3.Error:
            pass

    def wait_seconds(self, *, now_ms: int | None = None, cap: float = RECHECK_S) -> float | None:
        """How long a deliverer may wait before the next timer is due, at most `cap` (the wall clock moves on while
        the machine sleeps; the monotonic clock a wait runs on does not), or None with nothing armed."""
        due = self.next_due_ms()
        if due is None:
            return None
        now = self.now_ms() if now_ms is None else int(now_ms)
        return min(float(cap), max(0.0, (due - now) / 1000.0))


class SystemTimers(Timers):
    """The harness's own timers of one project (`system-timers.sqlite3`): same table and firing, apart from the PM's."""

    def __init__(self, ctx: Any, slug: str) -> None:
        super().__init__(ctx, slug)
        self.path = self.files.root / "system-timers.sqlite3"


def timer_text(ctx: Any, row: Mapping[str, Any], occurrence_ms: int, missed: int, coalesced: int = 0) -> str:
    """What the PM reads when a timer fires."""
    tr = ctx.config.tr
    cmd = ctx.procs.pm_command()
    every = f" every {fmt_duration(int(row['interval_ms']) / 1000)}" if row.get("interval_ms") else ""
    lines = [tr(f"[from pm.py timer] Timer {row['id']} is due ({fmt_ms(occurrence_ms)}): {row['note']}",
                f"[from pm.py timer] 定时器 {row['id']} 到期（{fmt_ms(occurrence_ms)}）：{row['note']}")]
    ctx_ptr = row.get("context") if isinstance(row.get("context"), Mapping) else {}
    facts = [f"kind={row['kind']}{every}", f"owner={row['owner']}", f"set={fmt_ms(int(row['created_ms']))}"]
    if ctx_ptr.get("task"):
        facts.append(f"task={ctx_ptr['task']}")
    if ctx_ptr.get("conversation_offset") is not None:
        facts.append(f"conversation@{ctx_ptr['conversation_offset']}")
    if missed:
        facts.append(f"missed={missed}")
    if coalesced:
        facts.append(f"coalesced={coalesced}")
    lines.append("  " + " ".join(facts))
    tail = tr(f"  The timer only woke you: decide what to do now. `{cmd} timer ls` lists the rest.",
              f"  定时器只负责叫醒你：现在决定怎么处理。`{cmd} timer ls` 查看其余定时器。")
    if row["kind"] == "schedule":
        tail += tr(f" Stop it with `{cmd} timer cancel {row['id']}`.", f"停止它：`{cmd} timer cancel {row['id']}`。")
    lines.append(tail)
    return "\n".join(lines)


def enqueue_timer_event(ctx: Any, mailbox: Any, slug: str, row: Mapping[str, Any], occurrence_ms: int,
                        missed: int, *, now_ms: int) -> tuple[Any, bool]:
    """Put one `event.timer` for this occurrence in the PM's mailbox (idempotent on its key). Earlier fires of the
    same timer still unsent there (no send has claimed them) are replaced by it in the mailbox's one locked write,
    the new envelope first; each counts itself and what it had already folded, never the missed occurrences twice
    (a pending occurrence is finished before the next one is planned)."""
    key = idempotency_key(slug, str(row["id"]), occurrence_ms)
    ctx_ptr = dict(row.get("context") or {}) if isinstance(row.get("context"), Mapping) else {}
    body: dict[str, Any] = {
        "text": "",
        "timer_id": row["id"],
        "timer_kind": row["kind"],
        "reason": row["note"],
        "owner": row["owner"],
        "occurrence_ms": int(occurrence_ms),
        "missed": int(missed),
        "coalesced": 0,
        "context": ctx_ptr,
    }
    env = Envelope(
        env_id=new_env_id(now_ms),
        idempotency_key=key,
        schema_version=1,
        created_ms=now_ms,
        kind="event.timer",
        sender=Principal.supervisor(slug),
        recipient=LogicalAddress.pm(slug),
        project=slug,
        cause={"kind": "timer", "timer_id": row["id"], "occurrence_ms": int(occurrence_ms)},
        priority=P4_BATCH,
        body=body,
        require_reply=False,
    )

    def same_timer(it: Any) -> bool:
        b = it.envelope.body if isinstance(it.envelope.body, Mapping) else {}
        return it.envelope.kind == "event.timer" and b.get("timer_id") == row["id"]

    def with_count(new: Envelope, older: list) -> Envelope:
        coalesced = 0
        for it in older:
            b = it.envelope.body if isinstance(it.envelope.body, Mapping) else {}
            coalesced += 1 + int(b.get("coalesced") or 0) + int(b.get("missed") or 0)
        text = timer_text(ctx, row, occurrence_ms, missed, coalesced)
        return dataclasses.replace(new, body={**new.body, "coalesced": coalesced, "text": text})

    return mailbox.enqueue(env, initial_state="accepted", now_ms=now_ms, fold=same_timer, folded=with_count,
                           fold_reason="timer_coalesced")
