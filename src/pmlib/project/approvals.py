"""Deferred approvals of one project (`projects/<slug>/approvals.sqlite3`, Always-On PM P3): a high-risk operation an
agent wants to run becomes a stored request instead of a live terminal waiting on a dialog.

The requester (the project's PM, or the worker of one of its tasks) files the request (`request`), by hand with
`pm.py approval request` or, for a gated shell command, through the PreToolUse hook that refuses the command
(`commands.approvals.gate_command`): tool, arguments (kept verbatim, canonical JSON with numbers kept as written),
risk, reason, an expiry, and a fingerprint `sha256(project, requester, tool, args)`. Its turn then ends. The user gets
one `urgent` card through the project outbox (never held by quiet hours, the cap, a snooze or a mute); the card's
topic is reserved to this module, and its text is rendered from the stored record, never from a notice body anyone
else could write. Only the user answers (`decide`; who counts as the user is decided by `commands.approvals`): a PM
or a worker cannot approve or deny anything, its own request included. The answer reaches the requester as one
`event.approval` envelope (idempotency key `approval:<slug>:<id>:<decision>`): in the PM's inbox, or typed into the
worker's terminal, which wakes it.

An approval carries a one-use grant: a random token, kept here (to send again) until the event that carries it has
been typed, then only as its hash. Before the operation runs the grant is consumed (`consume`): by the requester with
the token and the tool and arguments again, or by the hook when the requester runs the identical gated command again.
Under the row lock the requester's identity, the fingerprint, the grant's expiry (and the token, by hand) are checked
and the row becomes `consumed`, so a second use, another agent's use, or any change of tool or arguments is refused
and the approval stays as it was (no partial effect).

States: `pending` -> `approved` -> `consumed`; `pending` -> `denied` | `expired` | `cancelled`; `approved` ->
`cancelled` | `expired` (its grant lapsed unused). Nothing waits forever: an unanswered request expires at its
`expires_ms` (default 24 h, at most 7 days), which counts as a denial, tells the requester and leaves the user a
paced notice; an unused grant expires `GRANT_TTL_S` after the approval. Every check of a deadline reads the clock
after the write lock is held, so a wait for the lock never moves a decision across one.

Crash safety. A request is committed with `card_pending` and its card is then submitted under a dedupe key. A
decision (or an expiry, or a cancel by someone else) is committed with `notify_pending`:

- to the PM: the event is enqueued in its one inbox under its idempotency key in the transaction that clears the
  flag (a crash before the commit repeats an enqueue the inbox answers with the envelope it already holds);
- to a worker: the endpoint chosen is committed first (`delivery_target`, `delivery_key`), the envelope is queued
  for that endpoint only after, and the flag is cleared only once that endpoint's mailbox says it was typed. A sweep
  that finds the worker on another terminal withdraws the old envelope if no send has claimed it (else waits for it
  to settle) before it queues to the new one, so one decision is typed at most once whatever crashes or moves. A
  failed or lost send is sent again; a worker with no reachable terminal (exited, a TUI pane, gone) keeps the
  answer, and its grant, owed: the PM is told once, and it is delivered as soon as the worker is reachable or used
  through the hook. Only when the answer's deadline passes (the grant's expiry, or `NOTIFY_TTL_S` for others) is
  it given up: the PM gets it without the grant and the user an urgent card. Never retried forever, never dropped.

The next sweep (every round of the project's deliverer, and every `pm.py approval` command) finishes what a crash
left. Layer 2."""
from __future__ import annotations

from contextlib import closing, contextmanager
import hashlib
import hmac
import json
import re
import secrets
import sqlite3
from typing import Any, Iterator, Mapping

from ..errors import NotFound, Refused
from ..messaging.address import LogicalAddress
from ..messaging.envelope import P3_DIRECT, Envelope, new_env_id
from ..messaging.mailbox import MailboxStore
from ..messaging.principal import Principal
from ..osutil import shell_quote
from ..secrets.handles import SCHEME as SECRET_SCHEME, parse_handle
from ..secrets.scan import scan_text
from ..secrets.store import SecretStore
from ..store import valid_slug
from .outbox import Outbox, failed_text, register_topic, render_plain
from .timers import fmt_duration, fmt_ms

APPROVAL_ID = re.compile(r"ap-[a-f0-9]{10}")
STATES = ("pending", "approved", "denied", "expired", "cancelled", "consumed")
OPEN = ("pending", "approved")
RISKS = ("high", "critical")
DECISIONS = ("approved", "denied")
SECRET_USE_TOOL = "secret.use"
SECRET_EXPORT_TOOL = "secret.export"
SECRET_TOOLS = frozenset({SECRET_USE_TOOL, SECRET_EXPORT_TOOL})
_FORBIDDEN_SECRET_ARG_KEYS = frozenset({"value", "plaintext", "secret", "secret_value", "password", "token"})
KIND = "event.approval"
TOPIC = "approval"                # the urgent request cards (reserved: only this module submits them)
NOTICE_TOPIC = "approval.notice"  # what became of a request the user did not answer, or could not be delivered
DEFAULT_TTL_S = 24 * 3600
MIN_TTL_S = 60
MAX_TTL_S = 7 * 86400
GRANT_TTL_S = 24 * 3600           # how long an approval may wait for its one use
NOTIFY_TTL_S = 24 * 3600          # how long a denial, expiry or cancel is kept owed to an unreachable worker
MAX_OPEN = 50                     # pending or approved requests per project
MAX_ARGS = 8 * 1024
MAX_TOOL = 200
MAX_TEXT = 1000
MAX_KEY = 200
MAX_ATTEMPTS = 3                  # failed card submissions before a request is answerable from `ls` only
RETRY_BASE_S = 30                 # after a failed send: 30 s, 60 s, ... at most RETRY_MAX_S
RETRY_MAX_S = 300
HOLD_S = 60                       # how often an unreachable worker is looked for again
RESEND_S = 180                    # how long a queued, untyped event waits before its drain is started again
RECHECK_S = 60.0
LOCK_TIMEOUT = 5.0
SWEEP_BATCH = 32
TYPED = ("typed", "consumed", "answered")   # an endpoint mailbox state that means the worker got it
GONE = ("failed", "expired", "superseded")  # ... that means it never will


class WorkerChannel:
    """How an event reaches a worker; registered by the layer that knows terminals (`commands.approvals`). A
    target names one endpoint (`hc:t5`, `sh:<task>`); "" means the worker cannot be reached now."""

    def target(self, ctx: Any, slug: str, task_id: str) -> str:
        return ""

    def send(self, ctx: Any, slug: str, task_id: str, target: str, env: Envelope) -> None:
        raise RuntimeError("no worker channel")

    def state(self, ctx: Any, slug: str, task_id: str, target: str, key: str) -> str | None:
        """The state of the envelope with idempotency key `key` in that endpoint's mailbox (None: not there)."""
        return None

    def withdraw(self, ctx: Any, slug: str, task_id: str, target: str, key: str) -> str:
        """Make sure that envelope is never typed: `gone` (absent, failed, or now superseded), `typed` (already
        was), or `in_flight` (a send claimed it; it settles soon)."""
        return "gone"


_CHANNEL: list[WorkerChannel] = []


def set_worker_channel(channel: WorkerChannel | None) -> None:
    _CHANNEL[:] = [channel] if channel is not None else []


def worker_channel() -> WorkerChannel:
    return _CHANNEL[0] if _CHANNEL else WorkerChannel()


class _NotNow(Exception):
    """The event cannot go yet for a reason that is not the requester's fault (no PM inbox yet)."""


# ── canonical arguments ─────────────────────────────────────────────────────────────────────────────────────────


class _Num(str):
    """A JSON number kept exactly as written: never rounded through a float."""


def _reject_constant(name: str) -> Any:
    raise ValueError(f"not JSON: {name}")


def _encode(value: Any, indent: int | None = None, level: int = 0) -> str:
    """Canonical JSON: sorted keys, no spaces (or `indent`), numbers exactly as written."""
    pad = "" if indent is None else "\n" + " " * (indent * (level + 1))
    end = "" if indent is None else "\n" + " " * (indent * level)
    sep = "," if indent is None else ","
    colon = ":" if indent is None else ": "
    if isinstance(value, _Num):
        return str.__str__(value)
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, int):
        return str(int(value))
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            raise Refused("--args holds a number that is not JSON")
        return repr(value)
    if isinstance(value, Mapping):
        if not value:
            return "{}"
        parts = [json.dumps(str(k), ensure_ascii=False) + colon + _encode(value[k], indent, level + 1)
                 for k in sorted(value, key=str)]
        return "{" + pad + (sep + pad).join(parts) + end + "}"
    if isinstance(value, (list, tuple)):
        if not value:
            return "[]"
        return "[" + pad + (sep + pad).join(_encode(v, indent, level + 1) for v in value) + end + "]"
    raise Refused(f"--args holds a value that is not JSON ({type(value).__name__})")


def _parse(text: str) -> Any:
    return json.loads(text, parse_float=_Num, parse_int=_Num, parse_constant=_reject_constant)


def canonical_args(raw: Any) -> str:
    """The arguments as canonical JSON: a JSON text is parsed and re-serialised (sorted keys, no spaces, every number
    exactly as written), anything else is kept as one JSON string. The same operation gives the same text, and two
    different ones never do (`1.00000000000000001` and `1.0` stay apart: no float rounding)."""
    if isinstance(raw, str):
        try:
            value = _parse(raw)
        except ValueError:
            value = raw
    else:
        value = raw
    return _encode(value)


def _extract_secret_tool_spec(tool: str, args_canonical: str) -> tuple[list[str], bool | None, str, str]:
    """Validate `secret.use` / `secret.export` args (handles only, never plaintext) and return
    `(canonical_handles, allow_tasks, allow_service, allow_machine)`."""
    if scan_text(args_canonical):
        raise Refused(f"{tool} approval --args must contain only secret:// handles, never plaintext values")
    try:
        parsed = json.loads(args_canonical)
    except ValueError as err:
        raise Refused(f"{tool} approval --args must be a secret:// handle or JSON object with handle(s)") from err

    raw_handles: list[str] = []
    allow_tasks: bool | None = None
    allow_service = ""
    allow_machine = ""

    if isinstance(parsed, str):
        raw_handles.append(parsed.strip())
    elif isinstance(parsed, Mapping):
        bad_keys = sorted(k for k in parsed.keys() if str(k).lower() in _FORBIDDEN_SECRET_ARG_KEYS)
        if bad_keys:
            raise Refused(f"{tool} approval --args must not include plaintext field(s): {', '.join(bad_keys)}")
        if "handle" in parsed:
            if not isinstance(parsed["handle"], str):
                raise Refused(f"{tool} approval --args.handle must be a secret:// string")
            raw_handles.append(parsed["handle"].strip())
        if "handles" in parsed:
            items = parsed["handles"]
            if not isinstance(items, list) or not items or not all(isinstance(x, str) for x in items):
                raise Refused(f"{tool} approval --args.handles must be a non-empty list of secret:// strings")
            raw_handles.extend(x.strip() for x in items)
        if "service" in parsed and parsed["service"] is not None:
            allow_service = str(parsed["service"]).strip()
        if "machine" in parsed and parsed["machine"] is not None:
            allow_machine = str(parsed["machine"]).strip()
        if "tasks" in parsed and parsed["tasks"] is not None:
            allow_tasks = bool(parsed["tasks"])
    else:
        raise Refused(f"{tool} approval --args must be a secret:// handle or JSON object with handle(s)")

    if not raw_handles:
        raise Refused(f"{tool} approval --args must name at least one `secret://<scope>/<NAME>` handle")
    handles: list[str] = []
    seen: set[str] = set()
    for raw in raw_handles:
        if not raw.startswith(SECRET_SCHEME):
            raise Refused(f"{tool} approval --args must use full `secret://<scope>/<NAME>` handles")
        h = parse_handle(raw, allow_shorthand=False).canonical
        if h not in seen:
            seen.add(h)
            handles.append(h)
    if tool == SECRET_USE_TOOL and allow_tasks is None and not allow_service and not allow_machine:
        allow_tasks = True
    return handles, allow_tasks, allow_service, allow_machine


def fingerprint(slug: str, requester: str, tool: str, args_canonical: str) -> str:
    blob = json.dumps([slug, requester, tool, args_canonical], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _token_hash(token: str) -> str:
    return hashlib.sha256(str(token).encode("utf-8")).hexdigest()


def parse_id(text: str) -> str:
    """`ap-…` or the card item `approval:ap-…`."""
    raw = str(text or "").strip()
    if raw.startswith("approval:"):
        raw = raw[len("approval:"):]
    if not APPROVAL_ID.fullmatch(raw):
        raise Refused(f"bad approval id {text!r}")
    return raw


def event_key(slug: str, approval_id: str, decision: str) -> str:
    return f"approval:{slug}:{approval_id}:{decision}"


_HIDDEN = ("grant_token", "grant_hash")


def row_dict(row: Mapping[str, Any]) -> dict[str, Any]:
    """A row as callers see it: never the grant token or its hash. `args` is the parsed value when that reads back
    exactly (no number a float would round), else the canonical text; `args_canonical` is always the text."""
    out = {k: row[k] for k in row.keys() if k not in _HIDDEN}
    text = row["args"]
    try:
        plain = json.loads(text)
        out["args"] = plain if _encode(plain) == text else text
    except (ValueError, Refused):
        out["args"] = text
    out["args_canonical"] = text
    return out


def requester_task(requester: str) -> str:
    return requester[len("task:"):] if str(requester).startswith("task:") else ""


_COLUMNS = {
    "delivery_target": "TEXT NOT NULL DEFAULT ''", "delivery_key": "TEXT NOT NULL DEFAULT ''",
    "notify_deadline_ms": "INTEGER NOT NULL DEFAULT 0", "pm_told": "TEXT NOT NULL DEFAULT ''",
}


class Approvals:
    """The approval table of one project. Every write is one `BEGIN IMMEDIATE` transaction; reads of a project that
    never asked for one create nothing."""

    def __init__(self, ctx: Any, slug: str, *, outbox: Outbox | None = None) -> None:
        if not valid_slug(slug):
            raise Refused(f"invalid project {slug!r}")
        self.ctx = ctx
        self.slug = slug
        self.files = ctx.home.project(slug)
        self.path = self.files.root / "approvals.sqlite3"
        self._outbox = outbox

    def now_ms(self) -> int:
        return int(float(self.ctx.clock.time()) * 1000)

    def exists(self) -> bool:
        return self.path.is_file()

    @property
    def outbox(self) -> Outbox:
        if self._outbox is None:
            self._outbox = Outbox(self.ctx, self.slug)
        return self._outbox

    @contextmanager
    def transaction(self, *, write: bool = False, timeout: float = LOCK_TIMEOUT) -> Iterator[sqlite3.Connection]:
        if write:
            self.files.root.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=timeout, isolation_level=None)) as db:
            db.row_factory = sqlite3.Row
            db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            if write:
                db.execute("""CREATE TABLE IF NOT EXISTS approvals (
                    id TEXT PRIMARY KEY, project TEXT NOT NULL, requester TEXT NOT NULL,
                    tool TEXT NOT NULL, args TEXT NOT NULL, risk TEXT NOT NULL, reason TEXT NOT NULL,
                    fingerprint TEXT NOT NULL, request_key TEXT NOT NULL, explicit_key INTEGER NOT NULL DEFAULT 0,
                    state TEXT NOT NULL, expires_ms INTEGER NOT NULL,
                    grant_token TEXT NOT NULL DEFAULT '', grant_hash TEXT NOT NULL DEFAULT '',
                    grant_expires_ms INTEGER NOT NULL DEFAULT 0,
                    decided_by TEXT NOT NULL DEFAULT '', decided_ms INTEGER NOT NULL DEFAULT 0,
                    note TEXT NOT NULL DEFAULT '', consumed_ms INTEGER NOT NULL DEFAULT 0,
                    card_pending INTEGER NOT NULL DEFAULT 1, card_item TEXT NOT NULL DEFAULT '',
                    notify_pending TEXT NOT NULL DEFAULT '', notified TEXT NOT NULL DEFAULT '',
                    attempts INTEGER NOT NULL DEFAULT 0, retry_ms INTEGER NOT NULL DEFAULT 0,
                    last_error TEXT NOT NULL DEFAULT '', created_by TEXT NOT NULL DEFAULT '',
                    created_ms INTEGER NOT NULL, updated_ms INTEGER NOT NULL)""")
                have = {r[1] for r in db.execute("PRAGMA table_info(approvals)")}
                for name, decl in _COLUMNS.items():
                    if name not in have:
                        db.execute(f"ALTER TABLE approvals ADD COLUMN {name} {decl}")
                # One open request per requester and key; a key given explicitly is never reused (see `request`).
                db.execute("CREATE UNIQUE INDEX IF NOT EXISTS open_key ON approvals(project, requester, request_key)"
                           " WHERE state IN ('pending','approved')")
                db.execute("CREATE INDEX IF NOT EXISTS by_state ON approvals(state, expires_ms)")
            yield db
            db.commit()

    @staticmethod
    def _table(db: sqlite3.Connection) -> bool:
        return db.execute("SELECT 1 FROM sqlite_master WHERE name='approvals'").fetchone() is not None

    def _row(self, db: sqlite3.Connection, approval_id: str) -> sqlite3.Row:
        row = db.execute("SELECT * FROM approvals WHERE id=?", (approval_id,)).fetchone()
        if row is None or row["project"] != self.slug:
            raise NotFound(f"no approval {approval_id} in project {self.slug}")
        return row

    def _expire(self, db: sqlite3.Connection, now: int) -> int:
        """Expire what ran out by now (in the caller's write transaction, `now` read after its lock): an unanswered
        request, or a grant nobody used. Each tells its requester (`notify_pending`)."""
        deadline = now + NOTIFY_TTL_S * 1000
        n = db.execute("UPDATE approvals SET state='expired', note='unanswered', notify_pending='expired', "
                       "notify_deadline_ms=?, attempts=0, retry_ms=0, updated_ms=? WHERE project=? AND "
                       "state='pending' AND expires_ms<=?", (deadline, now, self.slug, now)).rowcount
        n += db.execute("UPDATE approvals SET state='expired', note='grant unused', notify_pending='expired', "
                        "notify_deadline_ms=?, grant_token='', grant_hash='', attempts=0, retry_ms=0, updated_ms=? "
                        "WHERE project=? AND state='approved' AND grant_expires_ms<=?",
                        (deadline, now, self.slug, now)).rowcount
        return n

    # ── the requester ───────────────────────────────────────────────────────────────────────────────────────────

    def request(self, *, requester: str, tool: str, args: Any, risk: str = "high", reason: str = "",
                ttl_s: int | None = None, key: str = "", created_by: str = "") -> dict[str, Any]:
        """File a request; `created` says whether it is new. The same requester asking again under the same key
        (by default: the same tool and arguments) while it is open gets the open one back; a key given explicitly
        names one request for good, so a retry after the answer gets that answer, never a second request. The same
        key for a different operation is refused."""
        if requester != "pm" and not (requester.startswith("task:") and len(requester) > 5):
            raise Refused("an approval is requested by the project's PM or a task's worker")
        tool = str(tool or "").strip()
        if not tool or len(tool) > MAX_TOOL or "\n" in tool:
            raise Refused(f"--tool names the operation on one line, at most {MAX_TOOL} characters")
        if risk not in RISKS:
            raise Refused(f"bad risk {risk!r}: one of {', '.join(RISKS)}")
        reason = str(reason or "").strip()
        if not reason:
            raise Refused("an approval needs --reason: why the operation is needed now")
        if len(reason) > MAX_TEXT:
            raise Refused(f"--reason is longer than {MAX_TEXT} characters")
        args_c = canonical_args(args if args is not None else "")
        if len(args_c.encode("utf-8")) > MAX_ARGS:
            raise Refused(f"--args is larger than {MAX_ARGS} bytes")
        if tool in SECRET_TOOLS:
            _extract_secret_tool_spec(tool, args_c)
        ttl = DEFAULT_TTL_S if ttl_s is None else int(ttl_s)
        if not MIN_TTL_S <= ttl <= MAX_TTL_S:
            raise Refused(f"--ttl must be between {fmt_duration(MIN_TTL_S)} and {fmt_duration(MAX_TTL_S)}")
        fp = fingerprint(self.slug, requester, tool, args_c)
        key = str(key or "").strip()
        if len(key) > MAX_KEY:
            raise Refused(f"--key is longer than {MAX_KEY} characters")
        request_key = f"key:{key}" if key else f"fp:{fp}"
        with self.transaction(write=True) as db:
            now = self.now_ms()
            self._expire(db, now)
            old = db.execute(
                "SELECT * FROM approvals WHERE project=? AND requester=? AND request_key=? AND "
                "(state IN ('pending','approved') OR explicit_key=1) ORDER BY created_ms DESC LIMIT 1",
                (self.slug, requester, request_key)).fetchone()
            if old is not None:
                if old["fingerprint"] != fp:
                    raise Refused(f"key {key!r} already names approval {old['id']} for another operation "
                                  f"({old['tool']}); use a new key")
                out = {**row_dict(old), "created": False}
            else:
                opened = db.execute("SELECT COUNT(*) FROM approvals WHERE project=? AND state IN "
                                    "('pending','approved')", (self.slug,)).fetchone()[0]
                if opened >= MAX_OPEN:
                    raise Refused(f"project {self.slug} already has {opened} open approvals; let some be answered")
                approval_id = "ap-" + secrets.token_hex(5)
                db.execute(
                    "INSERT INTO approvals (id, project, requester, tool, args, risk, reason, fingerprint,"
                    " request_key, explicit_key, state, expires_ms, card_pending, card_item, created_by, created_ms,"
                    " updated_ms) VALUES (?,?,?,?,?,?,?,?,?,?, 'pending', ?, 1, ?,?,?,?)",
                    (approval_id, self.slug, requester, tool, args_c, risk, reason, fp, request_key,
                     1 if key else 0, now + ttl * 1000, f"approval:{approval_id}", created_by, now, now))
                out = {**row_dict(self._row(db, approval_id)), "created": True}
        self.sweep()  # the card goes now (and anything a crash left half done)
        fresh = self.get(out["id"])
        return {**(fresh or out), "created": out["created"]}

    def find(self, *, requester: str, tool: str, args: Any) -> dict[str, Any] | None:
        """The newest open or used request of `requester` for exactly this operation (the hook's lookup)."""
        if not self.exists():
            return None
        fp = fingerprint(self.slug, requester, str(tool or "").strip(), canonical_args(args))
        with self.transaction() as db:
            if not self._table(db):
                return None
            row = db.execute("SELECT * FROM approvals WHERE project=? AND requester=? AND fingerprint=? "
                             "ORDER BY state IN ('pending','approved') DESC, created_ms DESC LIMIT 1",
                             (self.slug, requester, fp)).fetchone()
        return row_dict(row) if row is not None else None

    def consume(self, approval_id: str, *, requester: str, token: str | None, tool: str, args: Any,
                gate: bool = False) -> dict[str, Any]:
        """Use an approval's grant once, right before the operation runs. Refused, changing nothing, unless the
        approval is `approved`, belongs to `requester`, the tool and arguments are the approved ones, the grant has
        not expired and (by hand) the token is its grant. `gate`: the hook consumes it for the requester's own
        identical command, which needs no token (the command is the proof of intent; the identity is the caller's)."""
        approval_id = parse_id(approval_id)
        args_c = canonical_args(args if args is not None else "")
        if not self.exists():
            raise NotFound(f"no approval {approval_id} in project {self.slug}")
        refusal = ""
        with self.transaction(write=True) as db:
            now = self.now_ms()
            expired = self._expire(db, now)  # kept even when the use is refused below
            row = self._row(db, approval_id)
            if row["requester"] != requester:
                refusal = f"approval {approval_id} belongs to {row['requester']}; only it may use the grant"
            elif row["state"] != "approved":
                refusal = (f"approval {approval_id} is {row['state']}"
                           + (": its one use is spent" if row["state"] == "consumed" else ""))
            elif fingerprint(self.slug, requester, str(tool or "").strip(), args_c) != row["fingerprint"]:
                refusal = (f"approval {approval_id} approved {row['tool']} with other arguments; the grant covers "
                           "exactly the approved operation")
            elif not gate and not row["grant_hash"] and row["grant_token"]:
                refusal = f"approval {approval_id}: its grant has not reached you yet"
            elif not gate and (not token or not row["grant_hash"]
                               or not hmac.compare_digest(_token_hash(token), row["grant_hash"])):
                refusal = f"approval {approval_id}: that is not its grant token"
            else:
                # Used: nothing more is owed about it (an event still on its way only says what was used).
                db.execute("UPDATE approvals SET state='consumed', consumed_ms=?, grant_hash='', grant_token='',"
                           " notify_pending=CASE WHEN notify_pending='approved' THEN '' ELSE notify_pending END,"
                           " notified=CASE WHEN notify_pending='approved' THEN 'approved:used' ELSE notified END,"
                           " delivery_target=CASE WHEN notify_pending='approved' THEN '' ELSE delivery_target END,"
                           " delivery_key=CASE WHEN notify_pending='approved' THEN '' ELSE delivery_key END,"
                           " updated_ms=? WHERE id=?", (now, now, approval_id))
            out = row_dict(self._row(db, approval_id))
        if expired:
            self.sweep()  # the requester is told its grant lapsed
        if refusal:
            raise Refused(refusal)
        return out

    # ── the user ────────────────────────────────────────────────────────────────────────────────────────────────

    def decide(self, approval_id: str, decision: str, *, by: str, note: str = "",
               expect_fingerprint: str = "") -> dict[str, Any]:
        """The user's answer to a pending request. Refused for anything but a pending, unexpired request (the clock
        is read once the write lock is held), and, with `expect_fingerprint`, for any other operation than the one
        the user was shown."""
        approval_id = parse_id(approval_id)
        if decision not in DECISIONS:
            raise Refused(f"bad decision {decision!r}")
        note = str(note or "").strip()
        if len(note) > MAX_TEXT:
            raise Refused(f"--note is longer than {MAX_TEXT} characters")
        if not self.exists():
            raise NotFound(f"no approval {approval_id} in project {self.slug}")
        refusal = ""
        approved_secret_use: tuple[str, str] | None = None
        with self.transaction(write=True) as db:
            now = self.now_ms()
            self._expire(db, now)
            row = self._row(db, approval_id)
            if row["state"] != "pending":
                refusal = f"approval {approval_id} is already {row['state']}; nothing was changed"
            elif expect_fingerprint and not hmac.compare_digest(expect_fingerprint, row["fingerprint"]):
                refusal = f"approval {approval_id} is not the operation that was confirmed; nothing was changed"
            elif decision == "approved":
                token = secrets.token_urlsafe(24)
                grant_until = now + GRANT_TTL_S * 1000
                db.execute("UPDATE approvals SET state='approved', decided_by=?, decided_ms=?, note=?,"
                           " grant_token=?, grant_hash='', grant_expires_ms=?, notify_pending='approved',"
                           " notify_deadline_ms=?, attempts=0, retry_ms=0, updated_ms=? WHERE id=?",
                           (by, now, note, token, grant_until, grant_until, now, approval_id))
                if row["tool"] == SECRET_USE_TOOL:
                    approved_secret_use = (row["tool"], row["args"])
            else:
                db.execute("UPDATE approvals SET state='denied', decided_by=?, decided_ms=?, note=?,"
                           " notify_pending='denied', notify_deadline_ms=?, attempts=0, retry_ms=0, updated_ms=?"
                           " WHERE id=?", (by, now, note, now + NOTIFY_TTL_S * 1000, now, approval_id))
        if approved_secret_use is not None:
            self._apply_secret_use_allow(approved_secret_use[0], approved_secret_use[1], by=by)
        self.sweep()  # the requester hears it now (an expiry found above included)
        if refusal:
            raise Refused(refusal)
        return self.get(approval_id) or {}

    def _apply_secret_use_allow(self, tool: str, args_canonical: str, *, by: str) -> None:
        """Write approved `secret.use` handles into `~/.dudu/secrets/index.json` `allow` rules."""
        try:
            handles, allow_tasks, allow_service, allow_machine = _extract_secret_tool_spec(tool, args_canonical)
        except Refused:
            return
        store = SecretStore(self.ctx)
        requester = {"role": "user", "actor_id": by or "user", "project": self.slug}
        for handle in handles:
            if not store.exists(handle, default_project=self.slug):
                continue
            store.grant_allow(
                handle,
                default_project=self.slug,
                tasks=allow_tasks,
                service=allow_service,
                machine=allow_machine,
                requester=requester,
            )

    def cancel(self, approval_id: str, *, by: str, only_requester: str | None = None) -> dict[str, Any]:
        """Withdraw an open request or an unused approval. `only_requester` set: only that requester's own (a
        worker's). Its requester is told unless it cancelled itself."""
        approval_id = parse_id(approval_id)
        if not self.exists():
            raise NotFound(f"no approval {approval_id} in project {self.slug}")
        refusal = ""
        with self.transaction(write=True) as db:
            now = self.now_ms()
            self._expire(db, now)
            row = self._row(db, approval_id)
            if only_requester is not None and row["requester"] != only_requester:
                raise Refused(f"approval {approval_id} belongs to {row['requester']}; only its requester, the PM or "
                              "the user may cancel it")
            if row["state"] not in OPEN:
                refusal = f"approval {approval_id} is already {row['state']}"
            else:
                tell = "" if only_requester is not None and only_requester == row["requester"] else "cancelled"
                db.execute("UPDATE approvals SET state='cancelled', decided_by=?, decided_ms=?, grant_token='',"
                           " grant_hash='', notify_pending=?, notify_deadline_ms=?, attempts=0, retry_ms=0,"
                           " updated_ms=? WHERE id=?",
                           (by, now, tell, now + NOTIFY_TTL_S * 1000, now, approval_id))
        self.sweep()
        if refusal:
            raise Refused(refusal)
        return self.get(approval_id) or {}

    # ── reads ───────────────────────────────────────────────────────────────────────────────────────────────────

    def get(self, approval_id: str) -> dict[str, Any] | None:
        if not APPROVAL_ID.fullmatch(str(approval_id or "")) or not self.exists():
            return None
        with self.transaction() as db:
            if not self._table(db):
                return None
            row = db.execute("SELECT * FROM approvals WHERE id=?", (approval_id,)).fetchone()
        return row_dict(row) if row is not None and row["project"] == self.slug else None

    def list(self, *, include_done: bool = False, requester: str | None = None) -> list[dict[str, Any]]:
        if not self.exists():
            return []
        where = ["project=?"]
        params: list[Any] = [self.slug]
        if not include_done:
            where.append("state IN ('pending','approved')")
        if requester is not None:
            where.append("requester=?")
            params.append(requester)
        with self.transaction() as db:
            if not self._table(db):
                return []
            rows = db.execute(f"SELECT * FROM approvals WHERE {' AND '.join(where)} "
                              "ORDER BY state='pending' DESC, created_ms DESC, id LIMIT 200", params).fetchall()
        return [row_dict(r) for r in rows]

    # ── the sweep: expiry, cards and events still owed ──────────────────────────────────────────────────────────

    def sweep(self, *, pm_mailbox: Any = None) -> dict[str, list[str]]:
        """Expire what ran out, then submit every card and push on every event still owed. Idempotent; run by every
        command and every round of the project's deliverer (`pm_mailbox`: its migrated PM inbox)."""
        done: dict[str, list[str]] = {"expired": [], "cards": [], "events": []}
        if not self.exists():
            return done
        try:
            with self.transaction(write=True, timeout=0.5) as db:
                now = self.now_ms()
                before = {r[0] for r in db.execute("SELECT id FROM approvals WHERE project=? AND state IN "
                                                   "('pending','approved')", (self.slug,))}
                if self._expire(db, now):
                    after = {r[0] for r in db.execute("SELECT id FROM approvals WHERE project=? AND state IN "
                                                      "('pending','approved')", (self.slug,))}
                    done["expired"] = sorted(before - after)
                cards = [r[0] for r in db.execute(
                    "SELECT id FROM approvals WHERE project=? AND card_pending>0 ORDER BY created_ms LIMIT ?",
                    (self.slug, SWEEP_BATCH))]
                events = [r[0] for r in db.execute(
                    # A delivery on its way is looked at every sweep: a worker that moved is followed at once.
                    "SELECT id FROM approvals WHERE project=? AND notify_pending!='' AND (retry_ms<=? "
                    "OR delivery_target!='') "
                    "ORDER BY updated_ms LIMIT ?", (self.slug, now, SWEEP_BATCH))]
        except sqlite3.OperationalError:
            return done  # another process holds the table: it sweeps, or the next round does
        for approval_id in cards:
            try:
                if self._card(approval_id):
                    done["cards"].append(approval_id)
            except sqlite3.OperationalError:
                break
            except Exception as err:  # noqa: BLE001 - the outbox refused: a few more sweeps, then `ls` only
                self._card_failed(approval_id, err)
        for approval_id in events:
            try:
                if self._notify(approval_id, pm_mailbox):
                    done["events"].append(approval_id)
            except sqlite3.OperationalError:
                break
            except _NotNow:
                continue
            except Exception as err:  # noqa: BLE001 - the mailbox or the terminal refused: back off and retry
                self._failed(approval_id, err, pm_mailbox)
        return done

    def _card(self, approval_id: str) -> bool:
        """Put the request's card in the outbox (urgent: it goes at once), once; then clear `card_pending`. A
        request already answered gets no card. The card's text is rendered from this record (`_render`)."""
        with self.transaction(write=True, timeout=0.5) as db:
            now = self.now_ms()
            row = db.execute("SELECT * FROM approvals WHERE id=?", (approval_id,)).fetchone()
            if row is None or int(row["card_pending"]) <= 0:
                return False
            if row["state"] == "pending":
                title, text = request_card(self.ctx, row)
                self.outbox.submit(
                    topic=TOPIC, priority="urgent", item_key=row["card_item"],
                    dedupe_key=f"approval:{self.slug}:{row['id']}:request", created_by="harness", internal=True,
                    body={"title": title, "text": text, "approval": row["id"], "requester": row["requester"],
                          "tool": row["tool"], "risk": row["risk"], "reason": row["reason"],
                          "fingerprint": row["fingerprint"], "expires_ms": int(row["expires_ms"])})
            db.execute("UPDATE approvals SET card_pending=0, updated_ms=? WHERE id=?", (now, approval_id))
        return True

    def _card_failed(self, approval_id: str, err: BaseException) -> None:
        """`card_pending` counts the attempts: after MAX_ATTEMPTS the request stays answerable from `ls` only."""
        try:
            with self.transaction(write=True, timeout=0.5) as db:
                db.execute("UPDATE approvals SET card_pending=CASE WHEN card_pending>=? THEN 0 ELSE card_pending+1"
                           " END, last_error=?, updated_ms=? WHERE id=? AND card_pending>0",
                           (MAX_ATTEMPTS, f"card: {type(err).__name__}: {err}"[:300], self.now_ms(), approval_id))
        except sqlite3.Error:
            pass

    def _pm_mailbox(self, given: Any) -> Any:
        if given is not None:
            return given
        root = self.files.pm_mailbox
        return MailboxStore(root, clock=self.ctx.clock) if root.is_dir() else None

    def _done(self, db: sqlite3.Connection, row: Mapping[str, Any], via: str, now: int) -> None:
        """The requester has the answer: the grant now lives in its event only; this table keeps its hash."""
        token = row["grant_token"]
        db.execute("UPDATE approvals SET notify_pending='', notified=?, grant_token='',"
                   " grant_hash=CASE WHEN ?!='' THEN ? ELSE grant_hash END, delivery_target='', delivery_key='',"
                   " attempts=0, retry_ms=0, last_error='', updated_ms=? WHERE id=?",
                   (f"{row['notify_pending']}:{via}", token, _token_hash(token) if token else "", now, row["id"]))
        if row["notify_pending"] == "expired" and row["note"] == "unanswered":
            self._expired_notice(row)  # the user hears it too, paced (idempotent on its key)

    def _notify(self, approval_id: str, pm_mailbox: Any) -> bool:
        """Push on the event the requester is owed. True once it is settled (delivered, or given up)."""
        with self.transaction(write=True, timeout=0.5) as db:
            now = self.now_ms()
            row = db.execute("SELECT * FROM approvals WHERE id=?", (approval_id,)).fetchone()
            if row is None or not row["notify_pending"]:
                return False
            if row["retry_ms"] > now and not row["delivery_target"]:
                return False
            if requester_task(row["requester"]):
                plan = self._plan_worker(db, row, now, pm_mailbox)
            else:
                mailbox = self._pm_mailbox(pm_mailbox)
                if mailbox is None:
                    if now >= int(row["notify_deadline_ms"] or 0):
                        self._give_up(db, row, now, pm_mailbox, "no PM inbox")
                        return True
                    raise _NotNow()
                mailbox.enqueue(approval_envelope(self.ctx, self.slug, row, row["notify_pending"], now_ms=now),
                                initial_state="accepted", now_ms=now)
                self._done(db, row, "pm", now)
                return True
        if plan is None:
            return True
        if not plan:
            return False
        task_id, target, env = plan
        # Committed above: the endpoint this decision goes to. Only now is it queued there.
        worker_channel().send(self.ctx, self.slug, task_id, target, env)
        return False

    def _plan_worker(self, db: sqlite3.Connection, row: Mapping[str, Any], now: int,
                     pm_mailbox: Any) -> tuple[str, str, Envelope] | None | bool:
        """Under the row lock: settle what an earlier send did, then pick (and record) where this decision goes.
        Returns the send to make after the commit, None when settled, False when there is nothing to do now."""
        ch = worker_channel()
        task_id = requester_task(row["requester"])
        decision = row["notify_pending"]
        key = event_key(self.slug, row["id"], decision)
        current = ch.target(self.ctx, self.slug, task_id)
        target, old_key = row["delivery_target"], row["delivery_key"]
        resend = False
        if target:
            if old_key == key:
                state = ch.state(self.ctx, self.slug, task_id, target, key)
                if state in TYPED:
                    self._done(db, row, f"task:{task_id}@{target}", now)
                    return None
                if state == "accepted" and target == current:
                    if int(row["retry_ms"]) > now:
                        return False  # queued on the right terminal; its drain has time yet
                    resend = True  # still queued: start its drain again (the send dedupes)
            if not resend:
                # Moved, failed, never queued, or an answer this one replaced: that envelope must never be typed.
                fate = ch.withdraw(self.ctx, self.slug, task_id, target, old_key)
                if fate == "in_flight":
                    # A send claimed it: it settles (typed or failed) and a sweep follows; the deliverer need not
                    # look again before RETRY_BASE_S (any command's sweep still does).
                    db.execute("UPDATE approvals SET retry_ms=?, updated_ms=? WHERE id=?",
                               (now + RETRY_BASE_S * 1000, now, row["id"]))
                    return False
                if fate == "typed" and old_key == key:
                    self._done(db, row, f"task:{task_id}@{target}", now)
                    return None
                db.execute("UPDATE approvals SET delivery_target='', delivery_key='' WHERE id=?", (row["id"],))
                target = ""
        if not target:
            if not current:
                if now >= int(row["notify_deadline_ms"] or 0):
                    self._give_up(db, row, now, pm_mailbox, "the worker had no reachable terminal")
                    return None
                if row["pm_told"] != decision:
                    self._tell_pm_held(db, row, now, pm_mailbox)
                db.execute("UPDATE approvals SET retry_ms=?, last_error='worker unreachable', updated_ms=? "
                           "WHERE id=?", (now + HOLD_S * 1000, now, row["id"]))
                return False
            target = current
        db.execute("UPDATE approvals SET delivery_target=?, delivery_key=?, retry_ms=?, updated_ms=? WHERE id=?",
                   (target, key, now + (RESEND_S if resend else RETRY_BASE_S) * 1000, now, row["id"]))
        return task_id, target, approval_envelope(self.ctx, self.slug, row, decision, now_ms=now)

    def _tell_pm_held(self, db: sqlite3.Connection, row: Mapping[str, Any], now: int, pm_mailbox: Any) -> None:
        mailbox = self._pm_mailbox(pm_mailbox)
        if mailbox is None:
            return
        mailbox.enqueue(approval_envelope(self.ctx, self.slug, row, row["notify_pending"], now_ms=now, held=True),
                        initial_state="accepted", now_ms=now)
        db.execute("UPDATE approvals SET pm_told=? WHERE id=?", (row["notify_pending"], row["id"]))

    def _failed(self, approval_id: str, err: BaseException, pm_mailbox: Any) -> None:
        """A send failed: try again after a backoff (at most RETRY_MAX_S), until the answer's deadline."""
        error = f"{type(err).__name__}: {err}"[:300]
        try:
            with self.transaction(write=True, timeout=0.5) as db:
                now = self.now_ms()
                row = db.execute("SELECT * FROM approvals WHERE id=?", (approval_id,)).fetchone()
                if row is None or not row["notify_pending"]:
                    return
                if now >= int(row["notify_deadline_ms"] or 0):
                    self._give_up(db, row, now, pm_mailbox, error)
                    return
                attempts = int(row["attempts"]) + 1
                wait = min(RETRY_MAX_S, RETRY_BASE_S * (2 ** (attempts - 1)))
                db.execute("UPDATE approvals SET attempts=?, retry_ms=?, last_error=?, updated_ms=? WHERE id=?",
                           (attempts, now + wait * 1000, error, now, approval_id))
        except sqlite3.Error:
            pass

    def _give_up(self, db: sqlite3.Connection, row: Mapping[str, Any], now: int, pm_mailbox: Any,
                 why: str) -> None:
        """The answer's deadline passed undelivered: the PM gets it without the grant (an approval whose grant never
        reached its requester is withdrawn) and the user an urgent card."""
        decision = row["notify_pending"]
        via = "undelivered"
        mailbox = self._pm_mailbox(pm_mailbox)
        if mailbox is not None and requester_task(row["requester"]):
            try:
                mailbox.enqueue(approval_envelope(self.ctx, self.slug, row, decision, now_ms=now, undeliverable=True),
                                initial_state="accepted", now_ms=now)
                via = "pm"
            except Exception:  # noqa: BLE001 - the user's card below still says it
                pass
        withdrawn = row["state"] == "approved"
        db.execute("UPDATE approvals SET state=CASE WHEN state='approved' THEN 'cancelled' ELSE state END,"
                   " note=CASE WHEN state='approved' THEN 'grant undeliverable' ELSE note END, notify_pending='',"
                   " notified=?, grant_token='', grant_hash='', delivery_target='', delivery_key='', last_error=?,"
                   " updated_ms=? WHERE id=?", (f"{decision}:{via}", why[:300], now, row["id"]))
        tr = self.ctx.config.tr
        self.outbox.submit(
            topic=NOTICE_TOPIC, priority="urgent", item_key=f"approval:{row['id']}", internal=True,
            dedupe_key=f"approval:{self.slug}:{row['id']}:undelivered:{decision}", created_by="harness",
            body={"title": tr(f"Could not tell {row['requester']} the answer to approval {row['id']}",
                              f"审批 {row['id']} 的结果没能送达 {row['requester']}"),
                  "text": tr(f"{decision} for {row['tool']} ({why})"
                             + ("; the approval was withdrawn" if withdrawn else "")
                             + ("; the PM was told" if via == "pm" else ""),
                             f"{decision}（{row['tool']}）未送达（{why}）"
                             + ("；该批准已撤回" if withdrawn else "") + ("；已转告 PM" if via == "pm" else "")),
                  "approval": row["id"]})

    def _expired_notice(self, row: Mapping[str, Any]) -> None:
        tr = self.ctx.config.tr
        self.outbox.submit(
            topic=NOTICE_TOPIC, priority="normal", item_key=f"approval:{row['id']}", internal=True,
            dedupe_key=f"approval:{self.slug}:{row['id']}:expired", created_by="harness",
            body={"title": tr(f"Approval {row['id']} expired unanswered: {row['tool']}",
                              f"审批 {row['id']} 超时未答复，已过期：{row['tool']}"),
                  "text": tr(f"{row['requester']} asked to run {row['tool']} ({row['reason']}); nobody answered "
                             "before it expired, so it was treated as denied and the requester was told.",
                             f"{row['requester']} 申请执行 {row['tool']}（{row['reason']}），到期无人答复，已按拒绝处理并通知申请方。"),
                  "approval": row["id"]})

    def next_due_ms(self) -> int | None:
        """When a sweep may next have something to do: the earliest expiry, grant expiry or owed event."""
        if not self.exists():
            return None
        with self.transaction() as db:
            if not self._table(db):
                return None
            row = db.execute(
                "SELECT MIN(CASE WHEN notify_pending!='' THEN retry_ms WHEN card_pending>0 THEN 0"
                " WHEN state='pending' THEN expires_ms ELSE grant_expires_ms END) FROM approvals WHERE project=? AND"
                " (state IN ('pending','approved') OR notify_pending!='' OR card_pending>0)", (self.slug,)).fetchone()
        return int(row[0]) if row and row[0] is not None else None

    def wait_seconds(self, *, now_ms: int | None = None, cap: float = RECHECK_S) -> float | None:
        due = self.next_due_ms()
        if due is None:
            return None
        now = self.now_ms() if now_ms is None else int(now_ms)
        return min(float(cap), max(0.0, (due - now) / 1000.0))


# ── what people and agents read ─────────────────────────────────────────────────────────────────────────────────


def args_text(args_c: str) -> str:
    """The arguments for a person: a JSON string as itself, anything else indented, numbers exactly as stored."""
    try:
        value = _parse(args_c)
    except ValueError:
        return args_c
    if isinstance(value, str) and not isinstance(value, _Num):
        return value
    pretty = _encode(value, indent=2)
    return pretty if len(pretty.encode("utf-8")) <= 6 * 1024 else args_c  # a card stays under the outbox's cap


def request_card(ctx: Any, row: Mapping[str, Any]) -> tuple[str, str]:
    """The user's card: who asks, the exact tool and arguments, why, when it expires, and how to answer."""
    tr = ctx.config.tr
    cmd = ctx.procs.pm_command()
    title = tr(f"Approval needed ({row['risk']}): {row['tool']}", f"需要审批（{row['risk']}）：{row['tool']}")
    lines = [
        tr(f"Requested by {row['requester']} in project {row['project']}: {row['reason']}",
           f"{row['requester']} 在项目 {row['project']} 申请：{row['reason']}"),
        tr("Tool:", "工具：") + f" {row['tool']}",
        tr("Arguments (exactly what runs if you approve):", "参数（批准后按此原样执行）："),
        args_text(row["args"]),
        tr(f"Fingerprint {row['fingerprint'][:16]}; expires {fmt_ms(int(row['expires_ms']))} unanswered (= denied).",
           f"指纹 {row['fingerprint'][:16]}；{fmt_ms(int(row['expires_ms']))} 前未答复即过期（视为拒绝）。"),
        tr(f"Answer in your own terminal: `{cmd} approval approve {row['id']}` or "
           f"`{cmd} approval deny {row['id']} --note \"…\"` (it asks you to type a code shown there).",
           f"请在你自己的终端里答复：`{cmd} approval approve {row['id']}` 或 "
           f"`{cmd} approval deny {row['id']} --note \"…\"`（会要求输入当场显示的确认码）。"),
    ]
    return title, "\n".join(lines)


def event_text(ctx: Any, row: Mapping[str, Any], decision: str, token: str = "", *,
               undeliverable: bool = False, held: bool = False) -> str:
    tr = ctx.config.tr
    cmd = ctx.procs.pm_command()
    head = "[from pm.py approval] "
    what = f"{row['tool']}"
    note = f" ({row['note']})" if row["note"] and row["note"] not in ("unanswered", "grant unused") else ""
    if held:
        until = fmt_ms(int(row["notify_deadline_ms"] or 0))
        return head + tr(
            f"Approval {row['id']} of {row['requester']} for {what} is {decision}{note}, but its worker has no "
            f"reachable terminal now. The answer is kept and goes to the worker as soon as it is back (until {until})"
            + ("; a gated command it runs again uses the grant directly" if decision == "approved" else "")
            + ". Nothing to do unless the worker should be brought back.",
            f"{row['requester']} 的审批 {row['id']}（{what}）结果为 {decision}{note}，但该 worker 现在没有可达终端。"
            f"结果已保留，终端恢复后立即送达（{until} 前有效）"
            + ("；它重新执行被门控的同一条命令时可直接使用授权" if decision == "approved" else "") + "。除非需要唤回该 worker，否则无需处理。")
    if undeliverable:
        return head + tr(
            f"Approval {row['id']} of {row['requester']} for {what} was {decision}{note}, but it could not be "
            f"delivered to {row['requester']}; any grant is withdrawn. Ask it to request again if it still needs "
            "this.",
            f"{row['requester']} 的审批 {row['id']}（{what}）结果为 {decision}{note}，但没能送达；授权已撤回。"
            "如仍需要，请让它重新申请。")
    if decision == "approved":
        consume = (f"{cmd} approval consume {row['id']} --token {token} --tool {shell_quote(row['tool'])} "
                   f"--args {shell_quote(row['args'])}")
        return head + tr(
            f"Approval {row['id']} APPROVED by the user{note}: {what}. The grant is good for one use until "
            f"{fmt_ms(int(row['grant_expires_ms']))}. A gated shell command: run exactly the same command again "
            f"(the hook uses the grant). Anything else: right before running exactly this operation, consume it:\n"
            f"  {consume}\nIt refuses another tool, other arguments and a second use; on a refusal, do not run it.",
            f"审批 {row['id']} 已获用户批准{note}：{what}。授权仅可使用一次，{fmt_ms(int(row['grant_expires_ms']))} 前有效。"
            f"被门控的 shell 命令：原样重新执行同一条命令（由 hook 消费授权）。其他操作：执行前（原样，不得改参数）先消费授权：\n"
            f"  {consume}\n换工具、改参数或第二次使用都会被拒绝；被拒绝时不要执行。")
    if decision == "denied":
        return head + tr(
            f"Approval {row['id']} DENIED by the user{note}: do not run {what}. Carry on with other work, or report "
            "blocked if nothing else can be done.",
            f"审批 {row['id']} 被用户拒绝{note}：不要执行 {what}。继续其他工作；无事可做时报 blocked。")
    if decision == "expired":
        why = tr("its grant was not used in time", "授权未在期限内使用") if row["note"] == "grant unused" \
            else tr("nobody answered in time", "无人在期限内答复")
        return head + tr(
            f"Approval {row['id']} EXPIRED ({why}): treat it as denied and do not run {what}. Request it again "
            f"with `{cmd} approval request` only if it is still needed.",
            f"审批 {row['id']} 已过期（{why}）：视为拒绝，不要执行 {what}。确有需要再用 `{cmd} approval request` 重新申请。")
    return head + tr(
        f"Approval {row['id']} was CANCELLED by {row['decided_by'] or 'the user'}: do not run {what}.",
        f"审批 {row['id']} 已被 {row['decided_by'] or '用户'} 取消：不要执行 {what}。")


def approval_envelope(ctx: Any, slug: str, row: Mapping[str, Any], decision: str, *, now_ms: int,
                      undeliverable: bool = False, held: bool = False) -> Envelope:
    """The `event.approval` the requester gets; the grant token only on an approval delivered to its requester.
    `held` / `undeliverable`: the PM's copy of a worker's answer, never with the grant."""
    task_id = requester_task(row["requester"])
    to_pm = undeliverable or held or not task_id
    token = row["grant_token"] if decision == "approved" and not (undeliverable or held) else ""
    body: dict[str, Any] = {
        "text": event_text(ctx, row, decision, token, undeliverable=undeliverable, held=held),
        "approval_id": row["id"],
        "decision": decision,
        "requester": row["requester"],
        "tool": row["tool"],
        "args": row["args"],
        "fingerprint": row["fingerprint"],
        "note": row["note"],
        "task_id": task_id,
    }
    if held:
        body["held"] = True
    if undeliverable:
        body["undeliverable"] = True
    if token:
        body["grant"] = token
        body["grant_expires_ms"] = int(row["grant_expires_ms"])
    suffix = ":pm" if undeliverable else ":held" if held else ""
    return Envelope(
        env_id=new_env_id(now_ms),
        idempotency_key=event_key(slug, row["id"], decision) + suffix,
        schema_version=1,
        created_ms=now_ms,
        kind=KIND,
        sender=Principal.supervisor(slug),
        recipient=LogicalAddress.pm(slug) if to_pm else LogicalAddress.worker(task_id, project=slug),
        project=slug,
        cause={"kind": "approval", "approval_id": row["id"], "decision": decision, "task_id": task_id},
        priority=P3_DIRECT,
        body=body,
        require_reply=False,
    )


def _render(ctx: Any, slug: str, items: Any, failed: Any) -> tuple[str, str]:
    """A request card is rendered from its approval record, not from the notice body: what the user reads and the
    `<item>` the approve/deny actions name are the same stored request."""
    if len(items) != 1:
        return render_plain(ctx, slug, items, failed)
    item = items[0]
    body = item.get("body") or {}
    approval_id = str(body.get("approval") or "")
    if item.get("topic", TOPIC) == TOPIC and item.get("item_key") == f"approval:{approval_id}":
        box = Approvals(ctx, slug)
        if box.exists():
            with box.transaction() as db:
                row = db.execute("SELECT * FROM approvals WHERE id=? AND project=?", (approval_id, slug)).fetchone()
            if row is not None:
                title, text = request_card(ctx, row)
                return title, text + failed_text(ctx, failed)
    return str(body.get("title") or ""), str(body.get("text") or "") + failed_text(ctx, failed)


register_topic(TOPIC, render=_render, reserved=True, actions=(
    {"id": "approve", "args": ["approval", "approve", "<item>"]},
    {"id": "deny", "args": ["approval", "deny", "<item>"]},
))
register_topic(NOTICE_TOPIC, render=_render, reserved=True)
