"""The project's user outbox (`projects/<slug>/outbox.sqlite3`, Always-On PM P2): messages the harness sends the user
on its own, paced by a dispatcher instead of written straight into the conversation. Not the remote worker's report
outbox (`messaging/outbox.py`).

An item is one thing to tell the user: a `topic` (what it merges with, e.g. `stale`), an optional `item_key` (what it
is about, e.g. `task:t-1`, the grain of snooze and mute), a `dedupe_key` (UNIQUE: the same item is queued once, which
is also the record of what was already told) and a priority:

- `urgent`: an immediate answer to what the user asked. Sent the moment it is submitted: never held by quiet hours,
  the daily cap, a snooze or a mute; only deduplicated.
- `normal` and `digest`: proactive notices. Queued items of one topic merge into one card, at most `daily_cap` cards
  of a topic a local day (default 1); none in quiet hours (default 22:00-09:00, in the policy's time zone); an item,
  topic or the whole project can be snoozed (until a time) or muted (until unmuted). A held item stays `queued` with
  the reason and the earliest time it may go (`reason`, `not_before_ms`): that answers "why was I not told".

Every send is a card (`cards`): planned and committed first (state `sending`, its items `merged` into it, the start
of the conversation's last line noted as `floor`), then claimed by one sender (a lease of `LEASE_S`; a second sender
leaves it alone), appended to the conversation under the event key `outbox:<slug>:<card>`, which the conversation's
own locked append deduplicates from `floor` on, and marked `sent` by its claimant only. Each attempt first re-checks
the card under the claim: quiet hours and the day's cap (counted by the day cards are delivered) move it later, a
muted, snoozed or resolved notice leaves it, and a card left with nothing is `withdrawn`. A crash anywhere leaves a
`sending` card that the next dispatch finishes once its lease ran out, appended once. A failed append backs off
(30 s, 60 s) and after 3 attempts the card is `failed` for good: its notices are `abandoned`, never queued again, and
the failure is listed on the next proactive card. Within a topic the notices told least recently go first, so a
backlog longer than a card rotates instead of starving its tail.

A card is a conversation event `{"type": "reminder", "wake": false, ...}`: the clients show it, the deliverer never
treats it as news, so it costs no model tokens. Layer 2."""
from __future__ import annotations

from contextlib import closing, contextmanager
import datetime
import json
import re
import secrets
import sqlite3
from typing import Any, Callable, Iterator, Mapping, Sequence

from ..errors import Refused
from ..store import valid_slug

try:
    import zoneinfo
except ImportError:  # pragma: no cover - Python 3.8: only the local time zone
    zoneinfo = None  # type: ignore[assignment]

PRIORITIES = ("urgent", "normal", "digest")
PROACTIVE = ("normal", "digest")
CHANNELS = ("conversation",)
SCOPES = ("item", "topic", "project")
DEFAULT_QUIET = "22:00-09:00"
DEFAULT_DAILY_CAP = 1
MAX_DAILY_CAP = 24
MAX_ATTEMPTS = 3           # failed appends of one card before it is `failed`
RETRY_BASE_S = 30          # backoff after a failed append: 30 s, 60 s, ...
MAX_ITEMS_PER_CARD = 50    # the rest of a topic waits for the next card
MAX_BODY = 16 * 1024
LOCK_TIMEOUT = 5.0
RECHECK_S = 60.0
LEASE_S = 60               # how long a sender's claim on a card holds before another may take it over
HOLDS = ("quiet_hours", "daily_cap", "snoozed", "card_full")  # reasons a policy, snooze or mute change re-plans
_TOPIC = re.compile(r"[a-z][a-z0-9_.:-]{0,63}")
_QUIET = re.compile(r"(\d{1,2}):(\d{2})\s*-\s*(\d{1,2}):(\d{2})")

# A topic's recheck: (ctx, slug, queued rows) -> {item id: fresh body, or None when it no longer holds}. It runs under
# the outbox's write lock right before the rows go on a card (the "re-check while holding the lock" of the design).
Recheck = Callable[[Any, str, Sequence[Mapping[str, Any]]], Mapping[str, Any]]
# A topic's renderer: (ctx, slug, items, failed cards) -> (title, text) for the card.
Render = Callable[[Any, str, Sequence[Mapping[str, Any]], Sequence[Mapping[str, Any]]], tuple[str, str]]
RECHECKS: dict[str, Recheck] = {}
RENDERERS: dict[str, Render] = {}
ACTIONS: dict[str, list[dict[str, Any]]] = {}
RESERVED: set[str] = set()  # topics (and their `<topic>.*`) only their producer submits, with `internal=True`


def register_topic(topic: str, *, recheck: Recheck | None = None, render: Render | None = None,
                   actions: Sequence[Mapping[str, Any]] | None = None, reserved: bool = False) -> None:
    """Let a producer re-check its queued items before they are sent, render its cards and name the ways out a
    client offers on them (`actions`: `{"id", "args"}`, the `pm.py` arguments; `<item>` stands for a card item).
    `reserved`: nobody else may submit to the topic (e.g. approval cards: a PM must not forge approve buttons)."""
    if reserved:
        RESERVED.add(topic)
    if recheck is not None:
        RECHECKS[topic] = recheck
    if render is not None:
        RENDERERS[topic] = render
    if actions is not None:
        ACTIONS[topic] = [dict(a) for a in actions]


def parse_quiet(text: str | None) -> tuple[int, int] | None:
    """(start, end) minutes of the day of `HH:MM-HH:MM` (may cross midnight), None for `off` / empty."""
    raw = str(text or "").strip().lower()
    if raw in ("", "off", "none", "no"):
        return None
    m = _QUIET.fullmatch(raw)
    if not m:
        raise Refused(f"bad quiet hours {text!r}: use HH:MM-HH:MM, e.g. 22:00-09:00, or off")
    h1, m1, h2, m2 = (int(x) for x in m.groups())
    if h1 > 23 or h2 > 23 or m1 > 59 or m2 > 59:
        raise Refused(f"bad quiet hours {text!r}: hours 0-23, minutes 0-59")
    start, end = h1 * 60 + m1, h2 * 60 + m2
    if start == end:
        raise Refused(f"quiet hours {text!r} are empty: give a start and an end that differ, or off")
    return start, end


def check_tz(name: str | None) -> str:
    """`""` (this machine's local time) or an IANA zone name this Python knows."""
    raw = str(name or "").strip()
    if raw.lower() in ("", "local"):
        return ""
    if zoneinfo is None:
        raise Refused("time zones other than local need Python 3.9 or later")
    try:
        zoneinfo.ZoneInfo(raw)
    except (zoneinfo.ZoneInfoNotFoundError, ValueError):
        raise Refused(f"unknown time zone {name!r}: use an IANA name such as Asia/Shanghai, or local") from None
    return raw


class Policy:
    """When proactive cards may go: quiet hours in a time zone and a daily cap per topic."""

    def __init__(self, quiet: str = DEFAULT_QUIET, tz: str = "", daily_cap: int = DEFAULT_DAILY_CAP) -> None:
        self.quiet_text = quiet
        self.quiet = parse_quiet(quiet)
        self.tz = check_tz(tz)
        self.daily_cap = int(daily_cap)

    def as_dict(self) -> dict[str, Any]:
        return {"quiet_hours": self.quiet_text if self.quiet else "off", "tz": self.tz or "local",
                "daily_cap": self.daily_cap}

    def local(self, ms: int) -> datetime.datetime:
        if self.tz:
            return datetime.datetime.fromtimestamp(ms / 1000, zoneinfo.ZoneInfo(self.tz))
        return datetime.datetime.fromtimestamp(ms / 1000).astimezone()

    def _ms(self, when: datetime.datetime) -> int:
        """Epoch ms of a wall time in the policy's zone (`when` naive, or aware in that zone)."""
        naive = when.replace(tzinfo=None)
        if self.tz:
            return int(naive.replace(tzinfo=zoneinfo.ZoneInfo(self.tz)).timestamp() * 1000)
        return int(naive.timestamp() * 1000)

    def day(self, ms: int) -> str:
        return self.local(ms).strftime("%Y-%m-%d")

    def in_quiet(self, ms: int) -> bool:
        if not self.quiet:
            return False
        start, end = self.quiet
        t = self.local(ms)
        minute = t.hour * 60 + t.minute
        return start <= minute < end if start < end else (minute >= start or minute < end)

    def quiet_end(self, ms: int) -> int:
        """The first time at or after `ms` outside quiet hours."""
        if not self.in_quiet(ms):
            return ms
        start, end = self.quiet  # type: ignore[misc]
        t = self.local(ms).replace(tzinfo=None)
        target = t.replace(hour=end // 60, minute=end % 60, second=0, microsecond=0)
        if target <= t:
            target += datetime.timedelta(days=1)
        out = self._ms(target)
        return out if out > ms else ms + 60_000

    def next_day(self, ms: int) -> int:
        """The start of the local day after the one of `ms`."""
        t = self.local(ms).replace(tzinfo=None)
        midnight = (t + datetime.timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
        return self._ms(midnight)


def _loads(text: Any) -> Any:
    try:
        return json.loads(text or "{}")
    except ValueError:
        return {}


def item_dict(row: Mapping[str, Any]) -> dict[str, Any]:
    out = {k: row[k] for k in row.keys()}
    out["body"] = _loads(out.get("body"))
    return out


def card_dict(row: Mapping[str, Any]) -> dict[str, Any]:
    out = {k: row[k] for k in row.keys()}
    out["body"] = _loads(out.get("body"))
    out["items"] = _loads(out.get("items") or "[]")
    return out


def normalize_item_key(key: str) -> str:
    """`task:t-1` as given; a bare task id gets its `task:` prefix."""
    raw = str(key or "").strip()
    if not raw:
        raise Refused("an item key is empty")
    if len(raw) > 200:
        raise Refused("an item key is longer than 200 characters")
    return raw if ":" in raw else f"task:{raw}"


def check_topic(topic: str) -> str:
    raw = str(topic or "").strip()
    if not _TOPIC.fullmatch(raw):
        raise Refused(f"bad topic {topic!r}: lowercase letters, digits and . _ : - (at most 64)")
    return raw


class Outbox:
    """The user outbox of one project. Every write is one `BEGIN IMMEDIATE` transaction; reading a project that
    never queued anything creates nothing. `deliver(card) -> int` appends a card to the user's channel and returns
    where it went (tests pass one that fails); the default appends to the project conversation."""

    def __init__(self, ctx: Any, slug: str, *, deliver: Callable[[dict[str, Any]], int] | None = None) -> None:
        if not valid_slug(slug):
            raise Refused(f"invalid project {slug!r}")
        self.ctx = ctx
        self.slug = slug
        self.files = ctx.home.project(slug)
        self.path = self.files.root / "outbox.sqlite3"
        self._deliver = deliver or self._to_conversation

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
                db.execute("""CREATE TABLE IF NOT EXISTS items (
                    id TEXT PRIMARY KEY, project TEXT NOT NULL, channel TEXT NOT NULL, topic TEXT NOT NULL,
                    item_key TEXT NOT NULL DEFAULT '', dedupe_key TEXT NOT NULL UNIQUE, priority TEXT NOT NULL,
                    body TEXT NOT NULL, state TEXT NOT NULL, reason TEXT NOT NULL DEFAULT '',
                    not_before_ms INTEGER NOT NULL DEFAULT 0, card_id TEXT, created_by TEXT NOT NULL DEFAULT '',
                    created_ms INTEGER NOT NULL, updated_ms INTEGER NOT NULL)""")
                db.execute("CREATE INDEX IF NOT EXISTS queued ON items(state, not_before_ms)")
                db.execute("""CREATE TABLE IF NOT EXISTS cards (
                    id TEXT PRIMARY KEY, project TEXT NOT NULL, channel TEXT NOT NULL, topic TEXT NOT NULL,
                    priority TEXT NOT NULL, day TEXT NOT NULL, items TEXT NOT NULL, body TEXT NOT NULL,
                    state TEXT NOT NULL, floor INTEGER NOT NULL DEFAULT 0, offset INTEGER,
                    attempts INTEGER NOT NULL DEFAULT 0, retry_ms INTEGER NOT NULL DEFAULT 0,
                    last_error TEXT NOT NULL DEFAULT '', reported_in TEXT,
                    created_ms INTEGER NOT NULL, sent_ms INTEGER, updated_ms INTEGER NOT NULL)""")
                cols = {r[1] for r in db.execute("PRAGMA table_info(cards)")}
                for col, decl in (("claim", "TEXT"), ("claim_until_ms", "INTEGER NOT NULL DEFAULT 0"),
                                  ("sent_day", "TEXT")):
                    if col not in cols:
                        db.execute(f"ALTER TABLE cards ADD COLUMN {col} {decl}")
                db.execute("CREATE INDEX IF NOT EXISTS daily ON cards(topic, sent_day, state)")
                db.execute("""CREATE TABLE IF NOT EXISTS told (
                    topic TEXT NOT NULL, item_key TEXT NOT NULL, last_ms INTEGER NOT NULL,
                    PRIMARY KEY (topic, item_key))""")
                db.execute("""CREATE TABLE IF NOT EXISTS mutes (
                    scope TEXT NOT NULL, key TEXT NOT NULL, until_ms INTEGER, created_by TEXT NOT NULL DEFAULT '',
                    created_ms INTEGER NOT NULL, PRIMARY KEY (scope, key))""")
                db.execute("CREATE TABLE IF NOT EXISTS policy (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            yield db
            db.commit()

    def _tables(self, db: sqlite3.Connection) -> bool:
        return bool(db.execute("SELECT 1 FROM sqlite_master WHERE name='items'").fetchone())

    # ── policy, snooze and mute ─────────────────────────────────────────────────────────────────────────────────

    def _policy(self, db: sqlite3.Connection | None) -> Policy:
        values: dict[str, str] = {}
        if db is not None and db.execute("SELECT 1 FROM sqlite_master WHERE name='policy'").fetchone():
            values = {r["key"]: r["value"] for r in db.execute("SELECT key, value FROM policy")}
        try:
            return Policy(values.get("quiet_hours", DEFAULT_QUIET), values.get("tz", ""),
                          int(values.get("daily_cap", DEFAULT_DAILY_CAP)))
        except (Refused, ValueError):
            return Policy()  # a stored value this Python cannot read (a zone it lacks): the safe defaults

    def policy(self) -> Policy:
        if not self.exists():
            return Policy()
        with self.transaction() as db:
            return self._policy(db)

    def set_policy(self, *, quiet: str | None = None, tz: str | None = None,
                   daily_cap: int | None = None) -> Policy:
        changes: dict[str, str] = {}
        if quiet is not None:
            changes["quiet_hours"] = "off" if parse_quiet(quiet) is None else str(quiet).replace(" ", "")
        if tz is not None:
            changes["tz"] = check_tz(tz)
        if daily_cap is not None:
            if not 1 <= int(daily_cap) <= MAX_DAILY_CAP:
                raise Refused(f"--daily-cap must be 1-{MAX_DAILY_CAP}")
            changes["daily_cap"] = str(int(daily_cap))
        with self.transaction(write=True) as db:
            for key, value in changes.items():
                db.execute("INSERT INTO policy(key, value) VALUES (?, ?) "
                           "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key, value))
            if changes:
                self._release(db)
            return self._policy(db)

    def _release(self, db: sqlite3.Connection) -> None:
        """Free what the old policy, snoozes and mutes held, for the next dispatch to plan again under the new."""
        marks = ",".join("?" * len(HOLDS))
        db.execute(f"UPDATE items SET not_before_ms=0, reason='', updated_ms=? WHERE state='queued' "
                   f"AND reason IN ({marks})", (self.now_ms(), *HOLDS))

    def mute(self, scope: str, key: str = "", *, until_ms: int | None = None, by: str = "") -> dict[str, Any]:
        """Hold the project's proactive notices (`scope` project), a topic's or one item's: until `until_ms` (a
        snooze) or until unmuted (`until_ms` None). Urgent answers are never held."""
        if scope not in SCOPES:
            raise Refused(f"bad scope {scope!r}")
        key = "" if scope == "project" else (normalize_item_key(key) if scope == "item" else check_topic(key))
        now = self.now_ms()
        if until_ms is not None and int(until_ms) <= now:
            raise Refused("a snooze must end in the future")
        with self.transaction(write=True) as db:
            db.execute("INSERT INTO mutes(scope, key, until_ms, created_by, created_ms) VALUES (?,?,?,?,?) "
                       "ON CONFLICT(scope, key) DO UPDATE SET until_ms=excluded.until_ms, "
                       "created_by=excluded.created_by, created_ms=excluded.created_ms",
                       (scope, key, None if until_ms is None else int(until_ms), by, now))
            self._release(db)
        return {"scope": scope, "key": key, "until_ms": until_ms}

    def unmute(self, scope: str, key: str = "") -> bool:
        if scope not in SCOPES:
            raise Refused(f"bad scope {scope!r}")
        key = "" if scope == "project" else (normalize_item_key(key) if scope == "item" else check_topic(key))
        if not self.exists():
            return False
        with self.transaction(write=True) as db:
            gone = db.execute("DELETE FROM mutes WHERE scope=? AND key=?", (scope, key)).rowcount > 0
            if gone:
                self._release(db)
        return gone

    def _mutes(self, db: sqlite3.Connection, now: int) -> dict[tuple[str, str], int | None]:
        """Active mutes and snoozes: (scope, key) -> until_ms (None: muted)."""
        return {(r["scope"], r["key"]): r["until_ms"] for r in db.execute("SELECT * FROM mutes")
                if r["until_ms"] is None or int(r["until_ms"]) > now}

    @staticmethod
    def _held_by(row: Mapping[str, Any], mutes: Mapping[tuple[str, str], int | None]) -> tuple[str, int | None] | None:
        """('muted', None) or ('snoozed', until) for a proactive row, the widest scope first; None when free."""
        snooze = 0
        for scope, key in (("project", ""), ("topic", row["topic"]), ("item", row["item_key"])):
            if scope == "item" and not key:
                continue
            if (scope, key) in mutes:
                until = mutes[(scope, key)]
                if until is None:
                    return (f"muted:{scope}", None)
                snooze = max(snooze, int(until))
        return ("snoozed", snooze) if snooze else None

    # ── submit ──────────────────────────────────────────────────────────────────────────────────────────────────

    def submit(self, *, topic: str, body: Mapping[str, Any], dedupe_key: str, priority: str = "digest",
               item_key: str = "", channel: str = "conversation", not_before_ms: int | None = None,
               created_by: str = "", dispatch: bool = True, internal: bool = False) -> dict[str, Any]:
        """Queue one notice; `created` says whether it is new (the same `dedupe_key` again is the one already
        queued or told, untouched). A queued proactive notice about the same item of the same topic is replaced by
        it (`dropped`, reason `replaced`), so a card never lists one item twice. With `dispatch`, the outbox is
        dispatched at once: an urgent notice is on its way before this returns."""
        topic = check_topic(topic)
        if not internal and (topic in RESERVED or topic.split(".", 1)[0] in RESERVED):
            raise Refused(f"topic {topic!r} is reserved to its producer (approval cards come only from "
                          "`pm.py approval`)")
        if priority not in PRIORITIES:
            raise Refused(f"bad priority {priority!r}: one of {', '.join(PRIORITIES)}")
        if channel not in CHANNELS:
            raise Refused(f"bad channel {channel!r}: one of {', '.join(CHANNELS)}")
        dedupe_key = str(dedupe_key or "").strip()
        if not dedupe_key or len(dedupe_key) > 300:
            raise Refused("a notice needs a dedupe key of at most 300 characters")
        item_key = normalize_item_key(item_key) if item_key else ""
        text = json.dumps(dict(body), ensure_ascii=False, sort_keys=True)
        if len(text) > MAX_BODY:
            raise Refused(f"a notice body is larger than {MAX_BODY} bytes")
        now = self.now_ms()
        with self.transaction(write=True) as db:
            old = db.execute("SELECT * FROM items WHERE dedupe_key=?", (dedupe_key,)).fetchone()
            if old is not None:
                out = {**item_dict(old), "created": False}
            else:
                if item_key and priority in PROACTIVE:
                    db.execute("UPDATE items SET state='dropped', reason='replaced', updated_ms=? WHERE state='queued'"
                               " AND topic=? AND item_key=? AND priority IN ('normal','digest')",
                               (now, topic, item_key))
                item_id = "ob-" + secrets.token_hex(5)
                db.execute(
                    "INSERT INTO items (id, project, channel, topic, item_key, dedupe_key, priority, body, state,"
                    " not_before_ms, created_by, created_ms, updated_ms) VALUES (?,?,?,?,?,?,?,?, 'queued', ?,?,?,?)",
                    (item_id, self.slug, channel, topic, item_key, dedupe_key, priority, text,
                     int(not_before_ms or 0), created_by, now, now))
                out = {**item_dict(db.execute("SELECT * FROM items WHERE id=?", (item_id,)).fetchone()),
                       "created": True}
        if dispatch and out["created"]:
            self.dispatch(now_ms=now)
            fresh = self.get_item(out["id"])
            if fresh:
                out = {**fresh, "created": True}
        return out

    def get_item(self, item_id: str) -> dict[str, Any] | None:
        if not self.exists():
            return None
        with self.transaction() as db:
            if not self._tables(db):
                return None
            row = db.execute("SELECT * FROM items WHERE id=?", (item_id,)).fetchone()
        return item_dict(row) if row is not None else None

    # ── dispatch ────────────────────────────────────────────────────────────────────────────────────────────────

    def dispatch(self, *, now_ms: int | None = None) -> list[dict[str, Any]]:
        """Plan what may go now (cards committed as `sending`), then send every `sending` card whose retry time has
        come, the ones a crash left behind first. Returns the cards sent by this call."""
        if not self.exists():
            return []
        now = self.now_ms() if now_ms is None else int(now_ms)
        try:
            self._plan(now)
        except sqlite3.OperationalError:
            pass  # another dispatcher holds the outbox: it plans, and this one still finishes what it can send
        with self.transaction() as db:
            if not self._tables(db):
                return []
            ids = [r[0] for r in db.execute(
                "SELECT id FROM cards WHERE state='sending' AND retry_ms<=? AND claim_until_ms<=? "
                "ORDER BY created_ms, id", (now, now))]
        sent = []
        for card_id in ids:
            done = self._send(card_id, now)
            if done is not None:
                sent.append(done)
        return sent

    def _plan(self, now: int) -> None:
        with self.transaction(write=True, timeout=0.5) as db:
            policy = self._policy(db)
            mutes = self._mutes(db, now)
            rows = db.execute("SELECT * FROM items WHERE state='queued' AND project=? AND not_before_ms<=? "
                              "ORDER BY created_ms, rowid", (self.slug, now)).fetchall()
            # Urgent: one card each, now. Nothing but the dedupe key ever holds them.
            for row in rows:
                if row["priority"] == "urgent":
                    self._new_card(db, policy, now, row["topic"], "urgent", row["channel"], [item_dict(row)], [])
            proactive = [r for r in rows if r["priority"] in PROACTIVE]
            free: list[sqlite3.Row] = []
            for row in proactive:
                held = self._held_by(row, mutes)
                if held is None:
                    free.append(row)
                elif held[1] is None:
                    self._set(db, row["id"], now, state="dropped", reason=held[0])
                else:
                    self._set(db, row["id"], now, reason="snoozed", not_before_ms=int(held[1]))
            if not free:
                return
            if policy.in_quiet(now):
                until = policy.quiet_end(now)
                for row in free:
                    self._set(db, row["id"], now, reason="quiet_hours", not_before_ms=until)
                return
            day = policy.day(now)
            topics: dict[tuple[str, str], list[sqlite3.Row]] = {}
            for row in free:
                topics.setdefault((row["topic"], row["channel"]), []).append(row)
            told = {(r["topic"], r["item_key"]): int(r["last_ms"]) for r in db.execute("SELECT * FROM told")}
            for (topic, channel), members in topics.items():
                if self._used(db, topic, day) >= policy.daily_cap:
                    until = policy.quiet_end(policy.next_day(now))
                    for row in members:
                        self._set(db, row["id"], now, reason="daily_cap", not_before_ms=until)
                    continue
                # The least recently told first: a backlog longer than a card rotates instead of starving its tail.
                members.sort(key=lambda r: told.get((topic, r["item_key"]), 0) if r["item_key"] else 0)
                items = self._recheck(db, topic, members, now)
                if items is None:
                    for row in members:
                        self._set(db, row["id"], now, reason="recheck_failed",
                                  not_before_ms=now + RETRY_BASE_S * 1000)
                    continue
                if not items:
                    continue
                for row in items[MAX_ITEMS_PER_CARD:]:
                    self._set(db, row["id"], now, reason="card_full", not_before_ms=policy.next_day(now))
                items = items[:MAX_ITEMS_PER_CARD]
                failed = [card_dict(r) for r in db.execute(
                    "SELECT * FROM cards WHERE project=? AND state='failed' AND reported_in IS NULL "
                    "ORDER BY created_ms LIMIT 20", (self.slug,))]
                priority = "normal" if any(r["priority"] == "normal" for r in items) else "digest"
                card_id = self._new_card(db, policy, now, topic, priority, channel, items, failed)
                for card in failed:
                    db.execute("UPDATE cards SET reported_in=?, updated_ms=? WHERE id=?", (card_id, now, card["id"]))

    def _used(self, db: sqlite3.Connection, topic: str, day: str) -> int:
        """Proactive cards of `topic` that count against `day`'s cap: delivered that day, or on their way (a card
        planned yesterday and sent today counts today, the day the user sees it)."""
        return int(db.execute(
            "SELECT COUNT(*) FROM cards WHERE project=? AND topic=? AND priority IN ('normal','digest') "
            "AND ((state='sent' AND sent_day=?) OR state='sending')", (self.slug, topic, day)).fetchone()[0])

    def _recheck(self, db: sqlite3.Connection, topic: str, members: Sequence[Mapping[str, Any]],
                 now: int) -> list[dict[str, Any]] | None:
        """The topic's items that still hold, with fresh bodies; the others are dropped (`resolved`). None when
        the check itself failed (nothing changed: the caller holds and tries again later)."""
        items = [item_dict(r) if not isinstance(r, dict) else dict(r) for r in members]
        check = RECHECKS.get(topic)
        if check is None:
            return items
        try:
            fresh = check(self.ctx, self.slug, items)
        except Exception:  # noqa: BLE001 - a recheck that cannot read the ledger now: try again after a pause
            return None
        kept = []
        for item in items:
            body = fresh.get(item["id"]) if isinstance(fresh, Mapping) else None
            if body is None:
                self._set(db, item["id"], now, state="dropped", reason="resolved")
                continue
            if body != item["body"]:
                db.execute("UPDATE items SET body=? WHERE id=?", (json.dumps(dict(body), ensure_ascii=False,
                                                                             sort_keys=True), item["id"]))
                item = {**item, "body": dict(body)}
            kept.append(item)
        return kept

    @staticmethod
    def _set(db: sqlite3.Connection, item_id: str, now: int, *, state: str = "queued", reason: str = "",
             not_before_ms: int | None = None, card_id: str | None = None) -> None:
        db.execute("UPDATE items SET state=?, reason=?, not_before_ms=COALESCE(?, not_before_ms), "
                   "card_id=COALESCE(?, card_id), updated_ms=? WHERE id=?",
                   (state, reason, not_before_ms, card_id, now, item_id))

    def _new_card(self, db: sqlite3.Connection, policy: Policy, now: int, topic: str, priority: str, channel: str,
                  items: list[dict[str, Any]], failed: list[dict[str, Any]]) -> str:
        card_id = "oc-" + secrets.token_hex(5)
        title, text = self._render(topic, items, failed)
        body = {"title": title, "text": text, "failed": [
            {"card": c["id"], "topic": c["topic"], "title": (c.get("body") or {}).get("title") or "",
             "error": c.get("last_error") or ""} for c in failed]}
        if ACTIONS.get(topic):  # the ways out a client offers (an urgent approval card: approve / deny)
            body["actions"] = ACTIONS[topic]
        floor = line_floor(self.files.conversation)
        members = [{"id": it["id"], "item": it["item_key"], "body": it["body"]} for it in items]
        db.execute(
            "INSERT INTO cards (id, project, channel, topic, priority, day, items, body, state, floor, created_ms,"
            " updated_ms) VALUES (?,?,?,?,?,?,?,?, 'sending', ?,?,?)",
            (card_id, self.slug, channel, topic, priority, policy.day(now),
             json.dumps(members, ensure_ascii=False), json.dumps(body, ensure_ascii=False), floor, now, now))
        for it in items:
            self._set(db, it["id"], now, state="merged", card_id=card_id)
        return card_id

    def _send(self, card_id: str, now: int) -> dict[str, Any] | None:
        token = secrets.token_hex(6)
        card = self._claim(card_id, token, now)
        if card is None:
            return None
        try:
            offset = int(self._deliver(card))
        except Exception as err:  # noqa: BLE001 - the channel refused: back off, and give up after MAX_ATTEMPTS
            self._failed(card_id, token, err, now)
            return None
        with self.transaction(write=True) as db:
            done = db.execute(
                "UPDATE cards SET state='sent', offset=?, sent_ms=?, sent_day=?, attempts=attempts+1, last_error='',"
                " claim=NULL, claim_until_ms=0, updated_ms=? WHERE id=? AND state='sending' AND claim=?",
                (offset, now, self._policy(db).day(now), now, card_id, token)).rowcount
            row = db.execute("SELECT * FROM cards WHERE id=?", (card_id,)).fetchone()
            if done:
                for it in card.get("items") or []:
                    if it.get("item"):
                        db.execute("INSERT INTO told(topic, item_key, last_ms) VALUES (?,?,?) ON CONFLICT(topic, "
                                   "item_key) DO UPDATE SET last_ms=excluded.last_ms", (row["topic"], it["item"], now))
        return card_dict(row) if done else None

    def _claim(self, card_id: str, token: str, now: int) -> dict[str, Any] | None:
        """Take the card for one attempt (no other sender may until the lease runs out) after checking it again:
        quiet hours or a used-up day move a proactive card later, and its muted, snoozed or resolved notices leave
        it; a card left with nothing is `withdrawn`. None: nothing to send now."""
        try:
            with self.transaction(write=True, timeout=0.5) as db:
                row = db.execute("SELECT * FROM cards WHERE id=?", (card_id,)).fetchone()
                if row is None or row["state"] != "sending" or int(row["retry_ms"]) > now \
                        or int(row["claim_until_ms"] or 0) > now:
                    return None
                if row["priority"] in PROACTIVE and not self._still_due(db, row, now):
                    return None
                db.execute("UPDATE cards SET claim=?, claim_until_ms=?, updated_ms=? WHERE id=?",
                           (token, now + LEASE_S * 1000, now, card_id))
                return card_dict(db.execute("SELECT * FROM cards WHERE id=?", (card_id,)).fetchone())
        except sqlite3.OperationalError:
            return None  # another sender holds the outbox now; the next dispatch looks again

    def _still_due(self, db: sqlite3.Connection, row: sqlite3.Row, now: int) -> bool:
        policy = self._policy(db)
        later = None
        if policy.in_quiet(now):
            later = policy.quiet_end(now)
        else:
            day = policy.day(now)
            sent_today = int(db.execute(
                "SELECT COUNT(*) FROM cards WHERE project=? AND topic=? AND priority IN ('normal','digest') "
                "AND state='sent' AND sent_day=? AND id!=?", (self.slug, row["topic"], day, row["id"])).fetchone()[0])
            if sent_today >= policy.daily_cap:
                later = policy.quiet_end(policy.next_day(now))
        if later is not None:  # not an attempt: the card just waits for its window
            db.execute("UPDATE cards SET retry_ms=?, updated_ms=? WHERE id=?", (later, now, row["id"]))
            return False
        mutes = self._mutes(db, now)
        order = {m.get("id"): n for n, m in enumerate(_loads(row["items"] or "[]"))}
        members = sorted((item_dict(r) for r in db.execute(
            "SELECT * FROM items WHERE card_id=? AND state='merged'", (row["id"],))),
            key=lambda it: order.get(it["id"], len(order)))  # the card's own order (least recently told first)
        free = []
        for it in members:
            held = self._held_by(it, mutes)
            if held is None:
                free.append(it)
            elif held[1] is None:
                self._set(db, it["id"], now, state="dropped", reason=held[0])
            else:
                db.execute("UPDATE items SET state='queued', reason='snoozed', not_before_ms=?, card_id=NULL, "
                           "updated_ms=? WHERE id=?", (int(held[1]), now, it["id"]))
        kept = self._recheck(db, row["topic"], free, now) if free else []
        if kept is None:
            db.execute("UPDATE cards SET retry_ms=?, updated_ms=? WHERE id=?",
                       (now + RETRY_BASE_S * 1000, now, row["id"]))
            return False
        if not kept:
            db.execute("UPDATE cards SET state='withdrawn', last_error='nothing left to tell', updated_ms=? "
                       "WHERE id=?", (now, row["id"]))
            return False
        old = card_dict(row)
        if [k["id"] for k in kept] != [m.get("id") for m in old["items"]] or \
                [k["body"] for k in kept] != [m.get("body") for m in old["items"]]:
            failed = list((old.get("body") or {}).get("failed") or [])
            title, text = self._render(row["topic"], kept, failed)
            body = {**(old.get("body") or {}), "title": title, "text": text}
            items = [{"id": it["id"], "item": it["item_key"], "body": it["body"]} for it in kept]
            db.execute("UPDATE cards SET items=?, body=?, updated_ms=? WHERE id=?",
                       (json.dumps(items, ensure_ascii=False), json.dumps(body, ensure_ascii=False), now, row["id"]))
        return True

    def _render(self, topic: str, items: list[dict[str, Any]], failed: list[dict[str, Any]]) -> tuple[str, str]:
        try:
            return RENDERERS.get(topic, render_plain)(self.ctx, self.slug, items, failed)
        except Exception:  # noqa: BLE001 - a renderer bug still tells the user something
            return render_plain(self.ctx, self.slug, items, failed)

    def _failed(self, card_id: str, token: str, err: BaseException, now: int) -> None:
        """Count a failed attempt of the claimant (a sender that lost its claim changes nothing). The last one ends
        the card for good: its notices are `abandoned`, never queued again; the next proactive card reports it."""
        try:
            with self.transaction(write=True) as db:
                row = db.execute("SELECT * FROM cards WHERE id=?", (card_id,)).fetchone()
                if row is None or row["state"] != "sending" or row["claim"] != token:
                    return
                attempts = int(row["attempts"]) + 1
                error = f"{type(err).__name__}: {err}"[:300]
                if attempts < MAX_ATTEMPTS:
                    db.execute("UPDATE cards SET attempts=?, retry_ms=?, last_error=?, claim=NULL, claim_until_ms=0,"
                               " updated_ms=? WHERE id=?",
                               (attempts, now + RETRY_BASE_S * 1000 * (2 ** (attempts - 1)), error, now, card_id))
                    return
                db.execute("UPDATE cards SET state='failed', attempts=?, last_error=?, claim=NULL, claim_until_ms=0,"
                           " updated_ms=? WHERE id=?", (attempts, error, now, card_id))
                db.execute("UPDATE items SET state='dropped', reason='abandoned', updated_ms=? "
                           "WHERE card_id=? AND state='merged'", (now, card_id))
        except sqlite3.Error:
            pass

    def _to_conversation(self, card: Mapping[str, Any]) -> int:
        """Append the card to the project conversation once: the event key makes a second append after a crash
        find the first (the conversation's locked append scans from the floor noted when the card was planned)."""
        body = card.get("body") or {}
        event = {
            "at": self.ctx.clock.now_sec(),
            "type": "reminder",
            "by": "harness",
            "source": "outbox",
            "wake": False,
            "event_key": f"outbox:{self.slug}:{card['id']}",
            "card": card["id"],
            "topic": card["topic"],
            "priority": card["priority"],
            "title": body.get("title") or "",
            "text": body.get("text") or "",
            "items": [{"item": it.get("item") or "", **dict(it.get("body") or {})} for it in card.get("items") or []],
            "failed": body.get("failed") or [],
            "actions": body.get("actions") or [],
            "at_ms": self.now_ms(),
        }
        return int(self.ctx.store.append_event(self.slug, event, dedup_since=int(card.get("floor") or 0),
                                               timeout=2.0))

    # ── reads ───────────────────────────────────────────────────────────────────────────────────────────────────

    def next_due_ms(self) -> int | None:
        """When a dispatch may next have something to do: the earliest held notice or card retry."""
        if not self.exists():
            return None
        with self.transaction() as db:
            if not self._tables(db):
                return None
            a = db.execute("SELECT MIN(not_before_ms) FROM items WHERE state='queued' AND project=?",
                           (self.slug,)).fetchone()[0]
            b = db.execute("SELECT MIN(MAX(retry_ms, claim_until_ms)) FROM cards WHERE state='sending' "
                           "AND project=?", (self.slug,)).fetchone()[0]
        due = [int(x) for x in (a, b) if x is not None]
        return min(due) if due else None

    def wait_seconds(self, *, now_ms: int | None = None, cap: float = RECHECK_S) -> float | None:
        due = self.next_due_ms()
        if due is None:
            return None
        now = self.now_ms() if now_ms is None else int(now_ms)
        return min(float(cap), max(0.0, (due - now) / 1000.0))

    def status(self, *, include_done: bool = False, limit: int = 50) -> dict[str, Any]:
        """The queue with why each notice waits (`reason`, `not_before_ms`), recent cards, active snoozes and mutes,
        and the policy; `include_done` adds the notices already merged or dropped (`items`)."""
        out: dict[str, Any] = {"project": self.slug, "policy": Policy().as_dict(), "queued": [], "cards": [],
                               "mutes": []}
        if not self.exists():
            return out
        now = self.now_ms()
        with self.transaction() as db:
            out["policy"] = self._policy(db).as_dict()
            if not self._tables(db):
                return out
            out["queued"] = [item_dict(r) for r in db.execute(
                "SELECT * FROM items WHERE project=? AND state='queued' ORDER BY not_before_ms, created_ms, id "
                "LIMIT ?", (self.slug, int(limit)))]
            if include_done:
                out["items"] = [item_dict(r) for r in db.execute(
                    "SELECT * FROM items WHERE project=? AND state!='queued' ORDER BY updated_ms DESC, id LIMIT ?",
                    (self.slug, int(limit)))]
            out["cards"] = [card_dict(r) for r in db.execute(
                "SELECT * FROM cards WHERE project=? ORDER BY created_ms DESC, id LIMIT ?",
                (self.slug, int(limit) if include_done else 10))]
            out["mutes"] = [{"scope": s, "key": k, "until_ms": u} for (s, k), u in self._mutes(db, now).items()]
        return out


def line_floor(path: Any) -> int:
    """Where the conversation's last line starts (0 for none): the byte a card's dedup scan begins at. A last line
    still half written is either completed or cut back to exactly here by the next locked append, so this is the
    start of a whole line whatever that append does; the file's size is not (it may fall inside the card itself)."""
    try:
        with open(path, "rb") as f:
            pos = f.seek(0, 2)
            while pos > 0:
                step = min(pos, 64 * 1024)
                f.seek(pos - step)
                chunk = f.read(step)
                cut = chunk.rfind(b"\n")
                if cut >= 0:
                    return pos - step + cut + 1
                pos -= step
    except OSError:
        pass
    return 0


def render_plain(ctx: Any, slug: str, items: Sequence[Mapping[str, Any]],
                 failed: Sequence[Mapping[str, Any]]) -> tuple[str, str]:
    """A card of a topic without its own renderer: each notice's `title` or `text`, one per line."""
    tr = ctx.config.tr
    lines = [str((it.get("body") or {}).get("text") or (it.get("body") or {}).get("title") or it.get("item_key")
                 or "") for it in items]
    title = lines[0] if len(lines) == 1 else tr(f"{len(lines)} notices", f"{len(lines)} 条提醒")
    text = "\n".join(f"- {x}" for x in lines if x) if len(lines) > 1 else (lines[0] if lines else "")
    return title, text + failed_text(ctx, failed)


def failed_text(ctx: Any, failed: Sequence[Mapping[str, Any]]) -> str:
    if not failed:
        return ""
    tr = ctx.config.tr
    names = "、".join(str(c.get("title") or (c.get("body") or {}).get("title") or c.get("topic")) for c in failed)
    return "\n" + tr(f"Not delivered earlier (gave up after {MAX_ATTEMPTS} attempts): {names}",
                     f"此前未送达（重试 {MAX_ATTEMPTS} 次后放弃）：{names}")
