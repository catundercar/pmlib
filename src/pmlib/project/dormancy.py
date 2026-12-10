"""Always-on PM P4: an idle project PM sleeps, and the next inbox event wakes it in the same native session.

On by default: a project sleeps unless the user turned it off for it (`pm.py dormancy off`, kept as `"enabled": false`);
with it off nothing here changes what the PM does. A seat too old to wait for a wake is never put to sleep.

The seat terminal stays (its address, its `hc parent` tree, its place in Herdr); only the agent process in it ends.
`projects/<slug>/dormancy.json` holds the project's setting and the PM's state, guarded by `dormancy.lock`:

    awake ──(deliverer: idle >= idle_s, nothing owed)──> sleeping ──(an inbox event)──> waking ──(seat)──> awake

* Sleep. The project's deliverer, which already watches the PM, checks every condition on each quiet look and only
  after two quiet looks in a row and `idle_s` of quiet: the setting is on, the PM is a local hc seat (not the
  restricted foreground host, not a remote machine), no rotation is under way, the PM reports idle with its turn ended,
  no envelope waits in or is being typed into its mailbox and no batch is due, no task of the project is in progress
  or in review, its session can be resumed natively (`agent_session` of the kind that runs), and nothing runs in the
  background under the agent: neither work nor a service, and no service the project registered (`pm.py service`)
  shares its process group. Then, holding the PM endpoint's typist lease (so nobody types into it meanwhile), it
  checks the mailbox once more, stores the checkpoint (session, argv, conversation offset) and stops only the agent's
  own process group. The seat sees its child end on purpose and waits; services and workers live in terminals of
  their own and are never signalled.
* Wake. Whoever finds something owed to a sleeping PM asks for a wake: the deliverer (a user message, a worker report,
  an `event.timer`, an `event.approval`, anything that reaches its batch or the PM's mailbox) and every sender that
  would type into it (`deliver_under_typist_lock` keeps the envelope queued instead). Only the first request moves
  sleeping to waking; every later one, from any process, finds it waking and adds nothing: one wake per sleep. The
  seat alone starts processes, under its `seat.lock`, so there is never a second PM.
* Resume. The seat starts the engine's native resume of the stored session (`claude --resume <id>`, `codex resume
  <id>`, ...). When the engine cannot resume or the resumed process ends before it is up, the seat starts a new
  session from the handover with the checkpoint in its opening message and says so in the project conversation.
  Either way the events that woke it are then delivered as one batch, once the PM is idle.

The PM stays always-on to the user: `pm.py state` shows it `idle` with `dormancy.state`, never offline. Layer 3."""
from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path
import re
import sqlite3
from typing import Any, Iterable, Mapping
import urllib.parse
import urllib.request

from .. import osutil
from ..agents.base import READY_MARKS, normalize_session_kind
from ..errors import Refused
from ..home import project_slug
from ..procs import launcher_agent_alive, pid_matches_or_descendant
from ..store import file_lock, lock_file, registration_slug, unlock_file, valid_slug, write_atomic
from ..terminals.screen import classify_stuck_screen
from .operations import _seat_lock_held, legacy_seat_files
from .rotation import Rotation
from .services import Services

DEFAULT_IDLE_S = 55 * 60   # with Claude's idle pre-compaction (~55 min): a resumed session reloads the compacted one
PRE_SLEEP_COMPACT_LEAD_S = 5 * 60  # lead time before dormancy sleep when custom `idle_s` is shorter than 50m
MIN_IDLE_S = 60            # the shortest idle time the CLI accepts
MAX_IDLE_S = 7 * 24 * 3600
QUIET_LOOKS = 2            # quiet looks in a row before a sleep, as a rotation's retirement asks
RESUME_CONFIRM_S = 20.0    # how long the seat watches a resumed process before it counts as up
RESUME_GRACE_S = 2.0       # a resume that fails (an unknown session) ends within this; a ready mark before is not enough
WAKE_POLL_S = 0.5          # how often a sleeping seat looks for a wake request (a small file read)
ACTIVE_TASK_STATUSES = ("in_progress", "review")
STATES = ("awake", "sleeping", "waking")
LOG_KEEP = 400             # lines kept in dormancy.log
SEAT_CAPABILITY = 1        # seat.json `dormancy`: the seat that runs this code can wait for a wake and resume
STOP_GRACE_S = 15.0        # a sleep whose agent still runs after this was never completed (a crash before the stop)
WAKE_LOCK_TIMEOUT_S = 2.0  # how long a sender waits for dormancy.lock to ask for a wake (it holds its envelope anyway)
DEFAULT_ENABLED = True     # a project without a setting sleeps; only an explicit `"enabled": false` keeps it resident


def effective_idle_compact_s(base_s: int, dorm: Dormancy | None = None, *, explicit: bool = False) -> int:
    """Idle duration (seconds) before sending proactive `/compact` to an `agy` PM.

    Defaults to `base_s` (50 min), or 5 min before `dorm.idle_s()` when dormancy is enabled with a shorter threshold
    (unless `explicit=True` from `config.json` `pm.idle_compact_seconds`)."""
    base = max(1, int(base_s))
    if explicit or dorm is None or not dorm.enabled():
        return base
    sleep_s = dorm.idle_s()
    if sleep_s <= base:
        if sleep_s > PRE_SLEEP_COMPACT_LEAD_S:
            return sleep_s - PRE_SLEEP_COMPACT_LEAD_S
        return max(1, int(sleep_s * 0.8))
    return base


def setting_on(cfg: Mapping[str, Any]) -> bool:
    """Whether a dormancy.json (or none: `{}`) lets the PM sleep: on unless the user turned it off."""
    raw = cfg.get("enabled")
    return DEFAULT_ENABLED if raw is None else raw is True


def _now_ms(ctx: Any) -> int:
    return int(float(ctx.clock.time()) * 1000)


class Dormancy:
    """The dormancy setting and state of one project's PM (`projects/<slug>/dormancy.json`)."""

    def __init__(self, ctx: Any, slug: str, *, seat_root: Path | None = None) -> None:
        """`slug`: the project's own slug, which keys the setting and state (two projects whose folders share a name
        never share them). `seat_root`: the folder holding the seat's seat.lock and seat.json (the repository's,
        `home.project_for(repo)`), when it is not the slug's own."""
        self.ctx = ctx
        self.slug = slug
        self.root = ctx.home.project(slug).root
        self.seat_root = Path(seat_root) if seat_root is not None else self.root
        self.path = self.root / "dormancy.json"
        self.lock = self.root / "dormancy.lock"
        self.log_path = self.root / "dormancy.log"

    # ── reading and writing ────────────────────────────────────────────────────────────────────────────────────────

    def read(self) -> dict[str, Any]:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def _write(self, data: Mapping[str, Any]) -> None:
        write_atomic(self.path, (json.dumps(data, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8"))

    def _log(self, event: str, **fields: Any) -> None:
        row = {"t": _now_ms(self.ctx), "event": event, **{k: v for k, v in fields.items() if v not in (None, "")}}
        with contextlib.suppress(OSError):
            self.root.mkdir(parents=True, exist_ok=True)
            lines = self.log_path.read_text(encoding="utf-8").splitlines() if self.log_path.is_file() else []
            lines = [*lines[-(LOG_KEEP - 1):], json.dumps(row, ensure_ascii=False, sort_keys=True)]
            write_atomic(self.log_path, ("\n".join(lines) + "\n").encode("utf-8"))

    def history(self, limit: int = 20) -> list[dict[str, Any]]:
        try:
            lines = self.log_path.read_text(encoding="utf-8").splitlines()
        except OSError:
            return []
        out = []
        for line in lines[-limit:]:
            with contextlib.suppress(ValueError):
                out.append(json.loads(line))
        return out

    def _change(self, fn: Any, *, timeout: float | None = None) -> Any:
        """Run `fn(state) -> (new_state | None, result)` under the lock; a None state leaves the file as it is."""
        self.root.mkdir(parents=True, exist_ok=True)
        with file_lock(self.lock, **({"timeout": timeout} if timeout is not None else {})):
            cur = self.read()
            new, result = fn(dict(cur))
            if new is not None and new != cur:
                self._write(new)
            return result

    # ── the setting ────────────────────────────────────────────────────────────────────────────────────────────────

    def enabled(self) -> bool:
        return setting_on(self.read())

    def idle_s(self) -> int:
        raw = self.read().get("idle_s")
        return int(raw) if isinstance(raw, int) and not isinstance(raw, bool) and raw > 0 else DEFAULT_IDLE_S

    def configure(self, *, enabled: bool | None = None, idle_s: int | None = None,
                  keep_warm_until_ms: int | None = None) -> dict[str, Any]:
        """Change the setting. Turning it off while the PM sleeps asks for a wake: off means a resident PM again."""
        if idle_s is not None and not 0 < int(idle_s) <= MAX_IDLE_S:
            raise Refused(f"idle time must be between 1s and {MAX_IDLE_S // 86400}d")

        def change(cur: dict[str, Any]):
            if enabled is not None:
                cur["enabled"] = bool(enabled)
            if idle_s is not None:
                cur["idle_s"] = int(idle_s)
            if keep_warm_until_ms is not None:
                cur["keep_warm_until_ms"] = int(keep_warm_until_ms)
            cur.setdefault("state", "awake")
            return cur, dict(cur)

        out = self._change(change)
        self._log("configure", enabled=out.get("enabled"), idle_s=out.get("idle_s"),
                  keep_warm_until_ms=keep_warm_until_ms)
        if enabled is False and out.get("state") == "sleeping":
            self.request_wake("dormancy turned off", by="user")
            out = self.read()
        return out

    # ── the state ──────────────────────────────────────────────────────────────────────────────────────────────────

    def state(self) -> str:
        st = self.read().get("state")
        return st if st in STATES else "awake"

    def seat_running(self) -> bool:
        """Whether a `pm.py seat` holds this project's seat.lock (a dormant state without one is stale)."""
        path = self.seat_root / "seat.lock"
        if not path.exists():
            return False
        try:
            with open(path, "a+") as f:
                lock_file(f)
                unlock_file(f)
        except OSError:
            return True
        return False

    def dormant(self) -> bool:
        """Whether the PM sleeps or is being woken now: nothing may be typed into its terminal. A state left behind
        by a seat that is gone does not count (its terminal is offline and says so itself)."""
        return self.state() in ("sleeping", "waking") and self.seat_running()

    def begin_sleep(self, *, agent_pid: int, kind: str, argv: Iterable[str], session: Mapping[str, Any],
                    terminal: str, checkpoint: Mapping[str, Any] | None = None) -> bool:
        """awake -> sleeping, with what the seat needs to resume. False when off or not awake (nothing changes)."""
        now = _now_ms(self.ctx)

        def change(cur: dict[str, Any]):
            if not setting_on(cur) or cur.get("state", "awake") != "awake":
                return None, False
            cur.update(state="sleeping", since_ms=now, agent_pid=int(agent_pid), kind=kind, argv=list(argv),
                       session={"kind": session.get("kind"), "id": session.get("id")}, terminal=terminal,
                       checkpoint=dict(checkpoint or {}), sleeps=int(cur.get("sleeps") or 0) + 1)
            cur.pop("wake", None)
            return cur, True

        ok = self._change(change)
        if ok:
            self._log("sleep", agent_pid=agent_pid, kind=kind, session=session.get("id"), terminal=terminal)
        return bool(ok)

    def cancel_sleep(self, agent_pid: int, reason: str) -> None:
        """sleeping -> awake when the agent could not be stopped after all (it still runs)."""
        def change(cur: dict[str, Any]):
            if cur.get("state") != "sleeping" or cur.get("agent_pid") != agent_pid:
                return None, False
            cur["state"] = "awake"
            return cur, True

        if self._change(change):
            self._log("sleep_cancelled", agent_pid=agent_pid, reason=reason)

    def slept(self, agent_pid: int) -> bool:
        """Whether the seat's child `agent_pid` ended because it was put to sleep (not a crash or a quit)."""
        cur = self.read()
        return cur.get("state") in ("sleeping", "waking") and cur.get("agent_pid") == agent_pid

    def request_wake(self, reason: str, *, by: str = "", timeout: float | None = None) -> tuple[bool, str]:
        """sleeping -> waking, once: `(True, wake_id)` for the request that moved it; `(False, wake_id)` when a wake is
        already asked for (the same id), `(False, "")` when the PM does not sleep. Safe from any process."""
        now = _now_ms(self.ctx)
        wake_id = f"wake-{now}-{os.getpid()}-{os.urandom(3).hex()}"

        def change(cur: dict[str, Any]):
            st = cur.get("state")
            if st == "waking":
                return None, (False, str((cur.get("wake") or {}).get("id") or ""))
            if st != "sleeping":
                return None, (False, "")
            cur["state"] = "waking"
            cur["wake"] = {"id": wake_id, "reason": str(reason)[:200], "by": by, "requested_ms": now}
            return cur, (True, wake_id)

        moved, wid = self._change(change, timeout=timeout)
        if moved:
            self._log("wake_requested", wake=wid, reason=reason, by=by)
        return moved, wid

    def finish_wake(self, wake_id: str, *, mode: str, reason: str = "", agent_pid: int | None = None) -> None:
        """waking -> awake once the seat has started the PM again (`mode`: resumed or fallback)."""
        now = _now_ms(self.ctx)

        def change(cur: dict[str, Any]):
            if (cur.get("wake") or {}).get("id") != wake_id:
                return None, False
            wake = dict(cur.get("wake") or {})
            cur["state"] = "awake"
            cur["last_wake"] = {**wake, "mode": mode, "reason": reason, "done_ms": now,
                                "slept_ms": int(cur.get("since_ms") or 0),
                                **({"agent_pid": agent_pid} if agent_pid else {})}
            cur["wakes"] = int(cur.get("wakes") or 0) + 1
            if mode == "fallback":
                cur["fallbacks"] = int(cur.get("fallbacks") or 0) + 1
            for key in ("wake", "agent_pid"):
                cur.pop(key, None)
            return cur, True

        if self._change(change):
            self._log("wake_" + mode, wake=wake_id, reason=reason, agent_pid=agent_pid)

    def reset(self, reason: str) -> None:
        """Back to awake when the seat starts another session (a rotation) or starts or ends itself."""
        def change(cur: dict[str, Any]):
            if cur.get("state") not in ("sleeping", "waking"):
                return None, False
            cur["state"] = "awake"
            for key in ("wake", "agent_pid"):
                cur.pop(key, None)
            return cur, True

        if self._change(change):
            self._log("reset", reason=reason)

    def reconcile(self) -> bool:
        """Undo a sleep that never happened: the state says sleeping or waking, but the agent it put to sleep still runs
        in the seat (seat.json still names it) well after the stop should have ended it, as when the deliverer died
        between storing the sleep and signalling. Back to awake, so nothing waits for a wake the seat will never see.
        True when it reset the state."""
        cur = self.read()
        pid = cur.get("agent_pid")
        if cur.get("state") not in ("sleeping", "waking") or type(pid) is not int or pid <= 1:
            return False
        if (_now_ms(self.ctx) - int(cur.get("since_ms") or 0)) < STOP_GRACE_S * 1000 or not osutil.pid_alive(pid):
            return False
        try:
            seat = json.loads((self.seat_root / "seat.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        if not isinstance(seat, dict) or seat.get("agent_pid") != pid:
            return False

        def change(st: dict[str, Any]):
            if st.get("state") not in ("sleeping", "waking") or st.get("agent_pid") != pid:
                return None, False
            st["state"] = "awake"
            for key in ("wake", "agent_pid"):
                st.pop(key, None)
            return st, True

        if self._change(change):
            self._log("sleep_undone", agent_pid=pid, reason="agent still running")
            return True
        return False

    def record_idle_compact(
        self,
        *,
        agent_pid: int | None = None,
        idle_s: int | None = None,
        context_tokens: int | None = None,
    ) -> int:
        """Record a proactive pre-idle `/compact` sent to an idle `agy` PM (P2-8)."""
        now = _now_ms(self.ctx)

        def change(cur: dict[str, Any]):
            cur.setdefault("state", "awake")
            cur["last_idle_compact_ms"] = now
            cur["idle_compacts"] = int(cur.get("idle_compacts") or 0) + 1
            return cur, now

        ts = self._change(change)
        self._log("idle_compact", agent_pid=agent_pid, idle_s=idle_s, context_tokens=context_tokens)
        return int(ts)

    def snapshot(self) -> dict[str, Any]:
        """What `pm.py state` and `dormancy status` show (no argv, no checkpoint)."""
        cur = self.read()
        out = {"enabled": setting_on(cur), "idle_s": self.idle_s(),
               "state": self.state() if self.seat_running() else "awake"}
        for key in ("since_ms", "keep_warm_until_ms", "sleeps", "wakes", "fallbacks",
                    "last_idle_compact_ms", "idle_compacts"):
            if cur.get(key):
                out[key] = cur[key]
        if isinstance(cur.get("last_wake"), dict):
            out["last_wake"] = {k: v for k, v in cur["last_wake"].items()
                                if k in ("mode", "reason", "done_ms", "requested_ms", "by")}
        return out


# ── deciding to sleep ──────────────────────────────────────────────────────────────────────────────────────────────


AGY_KINDS = frozenset({"agy", "antigravity"})
_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


def _valid_session_id(sid: Any) -> bool:
    """True when sid is a safe single-segment filename stem (no separators, globs or '..')."""
    return isinstance(sid, str) and bool(_SESSION_ID_RE.fullmatch(sid)) and ".." not in sid


def _norm_agent_kind(kind: Any) -> str:
    return normalize_session_kind(kind)


def _rotations_of(rec: Mapping[str, Any]) -> int:
    raw = rec.get("rotations")
    if isinstance(raw, bool):
        return 0
    try:
        return int(raw or 0)
    except (TypeError, ValueError):
        return 0


def _agy_sid_from_transcript_path(path: Path) -> str:
    if len(path.parts) >= 4 and path.parent.name == "logs" and path.parent.parent.name == ".system_generated":
        return path.parent.parent.parent.name
    return ""


def _retired_session_ids(items: Any) -> set[str]:
    out: set[str] = set()
    if not isinstance(items, (list, tuple, set, frozenset)):
        return out
    for item in items:
        if isinstance(item, str) and item.strip():
            out.add(item.strip())
        elif isinstance(item, Mapping):
            sid = str(item.get("id") or "").strip()
            if sid:
                out.add(sid)
    return out


def _uri_to_path(uri: str) -> Path | None:
    """Convert a `file://` URI (POSIX or Windows `file:///C:/...`) or raw path into a `Path`."""
    text = str(uri or "").strip()
    if not text:
        return None
    if text.lower().startswith("file://"):
        parsed = urllib.parse.urlparse(text)
        raw_path = urllib.request.url2pathname(parsed.path or "")
        if not raw_path:
            return None
        if parsed.netloc and parsed.netloc.lower() != "localhost":
            raw_path = f"//{parsed.netloc}{raw_path}"
        return Path(raw_path)
    return Path(text)


def _workspace_uris_match(raw_uris: str, repo_resolved: Path, *, empty_matches: bool = False) -> bool:
    if not raw_uris:
        return empty_matches
    try:
        items = json.loads(raw_uris)
    except ValueError:
        return empty_matches
    if not isinstance(items, list) or not items:
        return empty_matches
    for uri in items:
        p = _uri_to_path(str(uri or ""))
        if p is None:
            continue
        try:
            if p.resolve() == repo_resolved:
                return True
        except OSError:
            if str(p) == str(repo_resolved):
                return True
    return False


def _agy_db_matches_repo(agy_root: Path, sid: str, repo: str) -> bool:
    """When `conversation_summaries.db` exists and indexes `sid` with workspace URIs, verify `repo` matches."""
    if not repo:
        return True
    db_path = agy_root / "conversation_summaries.db"
    if not db_path.is_file():
        return True
    try:
        repo_resolved = Path(repo).resolve()
    except OSError:
        repo_resolved = Path(repo)
    con: sqlite3.Connection | None = None
    try:
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=0.5)
        row = con.execute(
            "SELECT workspace_uris FROM conversation_summaries WHERE conversation_id = ? LIMIT 1",
            (sid,),
        ).fetchone()
    except sqlite3.Error:
        return True
    finally:
        if con is not None:
            with contextlib.suppress(sqlite3.Error):
                con.close()
    if not row or not row[0]:
        return True
    return _workspace_uris_match(str(row[0]), repo_resolved, empty_matches=True)


def remember_pm_session_for(
    ctx: Any,
    rec: Mapping[str, Any],
    transcript: str = "",
    session_id: str = "",
    *,
    kind: str = "",
) -> None:
    """Record the current Claude Code, Codex, or agy PM session on pms/<slug>.json when it is missing or changed."""
    repo = str(rec.get("repo") or "").strip()
    slug = registration_slug(rec) or (project_slug(repo) if repo else "")
    agent = rec.get("agent")
    agent_norm = _norm_agent_kind(agent)
    kind_norm = _norm_agent_kind(kind)
    if not slug:
        return
    if kind_norm and agent_norm and kind_norm != agent_norm:
        return
    eff_kind = agent_norm or kind_norm
    if eff_kind not in ("", "claude", "codex", "agy"):
        return
    if eff_kind == "codex":
        sid = str(session_id or "").strip()
        path = str(Path(transcript)) if transcript else ""
        if not sid and path and Path(path).is_file():
            try:
                meta = (json.loads(Path(path).read_text(errors="replace").split("\n", 1)[0]) or {}).get("payload") or {}
                sid = str(meta.get("id") or "").strip()
            except (OSError, ValueError, AttributeError):
                sid = ""
        if not sid:
            return
        wanted: dict[str, Any] = {"kind": "codex", "id": sid, **({"path": path} if path else {})}
    elif eff_kind == "agy":
        sid = str(session_id or "").strip()
        path = str(Path(transcript)) if transcript else ""
        if not sid and path:
            sid = _agy_sid_from_transcript_path(Path(path))
        if not _valid_session_id(sid):
            return
        if path:
            p_sid = _agy_sid_from_transcript_path(Path(path))
            if p_sid and p_sid != sid:
                return
        wanted = {"kind": "agy", "id": sid, **({"path": path} if path else {})}
    else:
        if not repo:
            return
        env_sid = ctx.env.get("CLAUDE_CODE_SESSION_ID", "")
        sid = str(session_id or env_sid).strip()
        path = ""
        if transcript:
            p = Path(transcript)
            if not sid and p.suffix == ".jsonl":
                sid = p.stem
            path = str(p)
        if not sid and not path:
            return
        if not env_sid and agent_norm != "claude":
            # Without explicit Claude markers, only accept transcripts inside Claude's projects folder.
            try:
                if not path or not Path(path).resolve().is_relative_to(ctx.agents.claude_projects.resolve()):
                    return
            except (OSError, ValueError):
                return
        wanted = {"kind": "claude"}
        if sid:
            wanted["id"] = sid
        if path:
            wanted["path"] = path
    cur_rec_sess = rec.get("agent_session")
    if cur_rec_sess == wanted:
        return
    if (
        not wanted.get("path")
        and isinstance(cur_rec_sess, Mapping)
        and cur_rec_sess.get("kind") == wanted.get("kind")
        and cur_rec_sess.get("id") == wanted.get("id")
        and cur_rec_sess.get("path")
    ):
        return

    rotation = Rotation(ctx, slug, repo)

    def _set_pm_session(cur: dict[str, Any] | None) -> dict[str, Any] | None:
        if cur is None or cur.get("pane") != rec.get("pane") or cur.get("agent_session") == wanted:
            return None
        if rotation.exists() or cur.get("epoch") != rec.get("epoch") or cur.get("agent") != agent:
            return None  # A hook may have read the outgoing engine before the successor was published.
        if sid and sid in _retired_session_ids(cur.get("retired_sessions")):
            return None  # async Stop hook from a rotated-out session in the same seat terminal
        cur_s = cur.get("agent_session")
        if (
            not wanted.get("path")
            and isinstance(cur_s, Mapping)
            and cur_s.get("kind") == wanted.get("kind")
            and cur_s.get("id") == wanted.get("id")
            and cur_s.get("path")
        ):
            return None
        cur["agent_session"] = wanted
        return cur

    ctx.store.change_registration(slug, _set_pm_session)


def agy_transcript_fallback_session(ctx: Any, rec: Mapping[str, Any]) -> dict[str, Any] | None:
    """Safely read and validate an `agy` session from `projects/<slug>/agy-transcript.json` when `agent_session` is empty."""
    if not isinstance(rec, Mapping) or rec.get("archived"):
        return None
    rec_agent = _norm_agent_kind(rec.get("agent"))
    if rec_agent and rec_agent != "agy":
        return None

    slug = registration_slug(rec)
    repo = str(rec.get("repo") or "").strip()
    candidates: list[Path] = []
    if slug and valid_slug(slug):
        candidates.append(ctx.home.project(slug).agy_transcript)
    if repo:
        repo_path = ctx.home.project_for(repo).agy_transcript
        if repo_path not in candidates:
            candidates.append(repo_path)
    state_path = next((p for p in candidates if p.is_file()), None)
    if state_path is None:
        return None
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, Mapping):
        return None

    session_obj = data.get("session")
    is_v2 = isinstance(session_obj, Mapping)
    meta: Mapping[str, Any] = session_obj if is_v2 else data
    sid = str(
        meta.get("id") or meta.get("conversation_id") or meta.get("session_id")
        or ("" if is_v2 else (data.get("cid") or ""))
    ).strip()
    if not _valid_session_id(sid):
        return None

    retired = _retired_session_ids(data.get("retired")) | _retired_session_ids(rec.get("retired_sessions"))
    prev = rec.get("previous")
    if isinstance(prev, Mapping):
        prev_sess = prev.get("agent_session")
        if isinstance(prev_sess, Mapping):
            prev_sid = str(prev_sess.get("id") or "").strip()
            if prev_sid:
                retired.add(prev_sid)
    if sid in retired:
        return None

    rec_pane = str(rec.get("pane") or "").strip()
    meta_pane = str(meta.get("pane") or "").strip()
    if is_v2 and rec_pane and meta_pane != rec_pane:
        return None
    if not is_v2 and meta_pane and rec_pane and meta_pane != rec_pane:
        return None

    rec_claimed = str(rec.get("claimed") or "").strip()
    meta_claimed = str(meta.get("claimed") or "").strip()
    if is_v2 and rec_claimed and meta_claimed != rec_claimed:
        return None
    if not is_v2 and meta_claimed and rec_claimed and meta_claimed != rec_claimed:
        return None

    rec_rotations = _rotations_of(rec)
    if "rotations" in meta and meta.get("rotations") is not None:
        if _rotations_of(meta) != rec_rotations:
            return None
    elif not is_v2 and not meta_pane and not meta_claimed and rec_rotations > 0:
        return None

    meta_repo = str(meta.get("repo") or data.get("repo") or "").strip()
    if meta_repo and repo:
        try:
            if Path(meta_repo).resolve() != Path(repo).resolve():
                return None
        except OSError:
            if meta_repo != repo:
                return None
    meta_slug = str(meta.get("slug") or data.get("slug") or "").strip()
    eff_slug = slug or (project_slug(repo) if repo else "")
    if meta_slug and eff_slug and meta_slug != eff_slug:
        return None

    cursors = data.get("cursors") if isinstance(data.get("cursors"), Mapping) else {}
    cursor_entry = cursors.get(sid) if isinstance(cursors.get(sid), Mapping) else {}
    cursor_path = str(cursor_entry.get("path") or meta.get("path") or data.get("path") or "").strip()
    resolved_path = ""
    if cursor_path:
        p = Path(cursor_path)
        p_sid = _agy_sid_from_transcript_path(p)
        if p_sid and p_sid != sid:
            return None
        if p.is_file():
            resolved_path = str(p)

    agy_root = getattr(getattr(ctx, "agents", None), "agy_dir", None)
    if agy_root is not None:
        agy_root_p = Path(agy_root)
        brain_dir = agy_root_p / "brain"
        if brain_dir.is_dir():
            conv_dir = brain_dir / sid
            if not resolved_path:
                for fname in ("transcript_full.jsonl", "transcript.jsonl"):
                    cand = conv_dir / ".system_generated" / "logs" / fname
                    if cand.is_file():
                        resolved_path = str(cand)
                        break
            if not conv_dir.is_dir() and not resolved_path:
                return None
        if not _agy_db_matches_repo(agy_root_p, sid, repo):
            return None

    return {"kind": "agy", "id": sid, **({"path": resolved_path} if resolved_path else {})}


def resumable_session(ctx: Any, rec: Mapping[str, Any], kind: str) -> dict[str, Any] | None:
    """The PM's native session when the running engine can resume it, else None (then it is never put to sleep)."""
    norm_kind = _norm_agent_kind(kind)
    sess = rec.get("agent_session")
    sid = ""
    if isinstance(sess, Mapping) and str(sess.get("id") or "").strip():
        sess_kind = _norm_agent_kind(sess.get("kind") or "claude")
        if sess_kind != norm_kind:
            return None
        sid = str(sess["id"]).strip()
    elif norm_kind == "agy":
        fb = agy_transcript_fallback_session(ctx, rec)
        if fb is None:
            return None
        sid = str(fb["id"])
    else:
        return None
    if not _valid_session_id(sid):
        return None
    try:
        if not ctx.agents.resume_argv(norm_kind, sid):
            return None
    except Exception:  # noqa: BLE001 - an unknown kind cannot resume
        return None
    return {"kind": norm_kind, "id": sid}


def services_sharing_group(ctx: Any, repo: str, agent_pid: int) -> list[str]:
    """Names of the project's registered services whose process is in the agent's process group (stopping that group
    would take them down). Hosted (hc) services run in terminals of their own and are never in it."""
    out = []
    try:
        records = Services(ctx, repo)._read() if repo else []
    except Exception:  # noqa: BLE001 - an unreadable record: treat as nothing known, the jobs check still runs
        records = []
    for rec in records:
        pid = rec.get("pid")
        if type(pid) is not int or pid <= 1:
            continue
        if pid == agent_pid:
            out.append(str(rec.get("name")))
            continue
        with contextlib.suppress(OSError, AttributeError):
            if os.getpgid(pid) == agent_pid:
                out.append(str(rec.get("name")))
    return out


def sleep_blocker(ctx: Any, *, dorm: Dormancy, rec: Mapping[str, Any], ep: Any, info: Mapping[str, Any],
                  seat: Mapping[str, Any], term: str, rotation_hold: Any, rotation_files: Iterable[Path],
                  tasks: Iterable[Mapping[str, Any]], mailbox_busy: bool, turn_state: str,
                  now_ms: int) -> str:
    """Why the PM may not sleep now ("" when nothing stands in the way except the idle time). Cheap checks first; the
    process-table look comes last."""
    cfg = dorm.read()
    if not setting_on(cfg):
        return "disabled"
    if int(cfg.get("keep_warm_until_ms") or 0) > now_ms:
        return "keep_warm"
    if dorm.state() != "awake":
        return "not_awake"
    if rec.get("machine") or rec.get("runtime") != "hc" or getattr(ep, "runtime", "") != "hc":
        return "unsupported_runtime"
    if seat.get("foreground_host") or seat.get("terminal") != term or not isinstance(seat.get("agent_pid"), int):
        return "no_seat"
    if int(seat.get("dormancy") or 0) < SEAT_CAPABILITY:
        return "seat_unsupported"  # an older seat would end, not wait, when its agent is stopped
    if not dorm.seat_running():
        return "no_seat"
    if rotation_hold or any(Path(p).exists() for p in rotation_files):
        return "rotation"
    status = (info.get("status") or {}) if isinstance(info.get("status"), Mapping) else {}
    if status.get("state") not in ("idle", "done"):
        return "busy"
    if turn_state == "working":
        return "turn"
    if mailbox_busy:
        return "inbox"
    for t in tasks:
        if t.get("status") in ACTIVE_TASK_STATUSES:
            return "active_task"
    kind = str(seat.get("kind") or rec.get("agent") or "claude")
    if resumable_session(ctx, rec, kind) is None:
        return "no_resumable_session"
    agent_pid = int(seat["agent_pid"])
    try:
        jobs = ctx.procs.background_jobs({"pid": agent_pid})
    except Exception:  # noqa: BLE001 - a process table that cannot be read: do not stop anything
        return "background_unknown"
    if jobs:
        return "background_work"
    if services_sharing_group(ctx, str(rec.get("repo") or ""), agent_pid):
        return "service_in_group"
    return ""


def put_to_sleep(ctx: Any, dorm: Dormancy, *, mailbox: Any, ep: Any, rec: Mapping[str, Any],
                 seat: Mapping[str, Any], read_seat: Any, checkpoint: Mapping[str, Any],
                 still_idle: Any = None, stop: Any = None) -> tuple[bool, str]:
    """Stop the PM's agent process for a sleep: under the endpoint's typist lease, check the mailbox and the seat once
    more, store the state, then end the agent's own process group. Returns (slept, why_not)."""
    stop_fn = osutil.stop_pid_group if stop is None else stop
    idle_now = (lambda: True) if still_idle is None else still_idle
    agent_pid = int(seat["agent_pid"])
    kind = str(seat.get("kind") or rec.get("agent") or "claude")
    session = resumable_session(ctx, rec, kind)
    if session is None:
        return False, "no_resumable_session"
    now = _now_ms(ctx)
    owner_pid = os.getpid()
    owner = f"{owner_pid}:dormancy:{os.urandom(4).hex()}"
    if not mailbox.acquire_typist_lease(ep.uid, owner_pid, ttl_ms=60_000, now_ms=now, owner=owner):
        return False, "typist_busy"
    try:
        if mailbox.active_items(("accepted", "queued", "typed")):
            return False, "inbox"
        now_seat = read_seat() or {}
        if (now_seat.get("agent_pid") != agent_pid or now_seat.get("terminal") != seat.get("terminal")
                or int(now_seat.get("dormancy") or 0) < SEAT_CAPABILITY):
            return False, "seat_changed"
        if not idle_now():  # a turn began since the look (a hook, the user typing in the terminal): never stop it
            return False, "busy"
        if not dorm.begin_sleep(agent_pid=agent_pid, kind=kind, argv=seat.get("argv") or [], session=session,
                                terminal=str(seat.get("terminal") or ""), checkpoint=checkpoint):
            return False, "state"
        try:
            if not idle_now():
                dorm.cancel_sleep(agent_pid, "a turn began")
                return False, "busy"
            stop_fn(agent_pid)
        except BaseException as exc:  # still running (or this process is going down): stay awake
            dorm.cancel_sleep(agent_pid, f"stop failed: {type(exc).__name__}: {exc}")
            if not isinstance(exc, Exception):
                raise
            return False, "stop_failed"
        return True, ""
    finally:
        mailbox.release_typist_lease(ep.uid, owner_pid, owner=owner)


# ── waking: what the seat starts ──────────────────────────────────────────────────────────────────────────────────


def model_of(argv: Iterable[str]) -> str:
    args = list(argv)
    for i, a in enumerate(args):
        if a == "--":
            break
        if a == "--model" and i + 1 < len(args):
            return str(args[i + 1])
        if a.startswith("--model="):
            return a.split("=", 1)[1]
    return ""


def checkpoint_summary(ctx: Any, slug: str, cur: Mapping[str, Any], limit: int = 6, width: int = 400) -> str:
    """A few lines of where the conversation stood when the PM went to sleep, for a session that starts afresh."""
    conv = ctx.home.project(slug).conversation
    rows: list[str] = []
    with contextlib.suppress(OSError):
        size = conv.stat().st_size
        with open(conv, "rb") as f:
            f.seek(max(0, size - 64 * 1024))
            tail = f.read().decode("utf-8", errors="replace").splitlines()
        for line in reversed(tail):
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            kind = ev.get("type") or ev.get("role") if isinstance(ev, dict) else None
            if kind not in ("user", "pm") or ev.get("notice"):
                continue
            text = " ".join(str(ev.get("text") or "").split())
            if text:
                rows.append(f"- {kind}: {text[:width]}")
            if len(rows) >= limit:
                break
    rows.reverse()
    sess = cur.get("session") if isinstance(cur.get("session"), Mapping) else {}
    head = f"session {sess.get('id') or '?'} ({sess.get('kind') or cur.get('kind') or '?'})"
    return head + ("\n" + "\n".join(rows) if rows else "")


def fallback_prompt(ctx: Any, name: str, reason: str, summary: str) -> str:
    handover = f"{ctx.procs.pm_script()} handover"
    return ctx.config.tr(
        f"[from pm.py seat] You were woken from dormancy, but your previous session could not be resumed natively "
        f"({reason}). This is a new session. Run `{handover}` for {name} and continue the project conversation; the "
        f"events that woke you follow once you are idle. Where it stood:\n{summary}",
        f"[from pm.py seat] 你从休眠中被唤醒，但上一会话无法原生续接（{reason}），这是一个新会话。运行 `{handover}` "
        f"读取 {name} 的交接并继续项目对话；唤醒你的事件会在你空闲后送达。休眠前的进展：\n{summary}",
    )


def _norm_screen(text: str | None) -> str:
    return "\n".join(line.rstrip() for line in (text or "").splitlines()).strip()


def confirm_resume(
    ctx: Any,
    proc: Any,
    term: str,
    kind: str,
    start_ms: int,
    *,
    wait: float | None = None,
    poll: float = 0.2,
    grace: float | None = None,
    baseline_screen: str | None = None,
) -> tuple[bool, str]:
    """Watch a resumed PM process until it shows it is really up: (True, "ready") once its terminal reports it idle
    after it started (a status newer than the start, or the engine's ready mark while the terminal's foreground is
    this process); (False, why) when it ends first, reports an error, or shows no ready sign within the wait (then
    the seat starts a new session from the handover). Without a terminal to read there is no sign to wait for: a
    process still running after the wait is taken as up."""
    limit = RESUME_CONFIRM_S if wait is None else wait
    grace_s = RESUME_GRACE_S if grace is None else grace
    marks = READY_MARKS.get(kind, ())
    agents = getattr(ctx, "agents", None)
    has_launcher = bool(agents is not None and agents.has_launcher(kind))
    is_shell_launcher = bool(has_launcher and agents.has_launcher(kind, shell_only=True))
    agent_program = ""
    if has_launcher and agents is not None:
        with contextlib.suppress(Exception):
            agent_program = agents.get(kind).program

    initial_screen = ""
    if term and has_launcher and marks:
        if baseline_screen is not None:
            initial_screen = _norm_screen(baseline_screen)
        else:
            with contextlib.suppress(Exception):
                initial_screen = _norm_screen(ctx.hc.read(term) or "")
    initial_had_marks = bool(marks and initial_screen and any(m in initial_screen for m in marks))
    saw_screen_cleared = not initial_had_marks
    stale_screen = initial_screen if initial_had_marks else ""
    ready_hits = 0

    start = ctx.clock.monotonic()
    while True:
        rc = proc.poll()
        if rc is not None:
            screen = ""
            if term:
                with contextlib.suppress(Exception):
                    screen = ctx.hc.screen_line(term) or ""
            return False, f"exited with code {rc}" + (f" ({screen})" if screen else "")
        elapsed = ctx.clock.monotonic() - start
        cur_screen: str | None = None

        def _read_screen() -> str:
            nonlocal cur_screen
            if cur_screen is None:
                raw = ""
                with contextlib.suppress(Exception):
                    raw = ctx.hc.read(term) or ""
                cur_screen = _norm_screen(raw)
            return cur_screen

        if term and has_launcher and marks and not saw_screen_cleared:
            scr = _read_screen()
            if not any(m in scr for m in marks):
                saw_screen_cleared = True
                stale_screen = ""
            elif is_shell_launcher and scr != stale_screen and not launcher_agent_alive(proc.pid, kind, program=agent_program):
                stale_screen = scr

        if term and elapsed >= grace_s:
            info = ctx.hc.get_raw(term) or {}
            status = info.get("status") if isinstance(info.get("status"), Mapping) else {}
            sms = int(info.get("status_ms") or 0)
            if status.get("state") == "error":
                return False, "the resumed session reported an error"
            if status.get("state") in ("idle", "done") and sms > 0 and sms >= start_ms - 500:
                return True, "ready"
            fg = info.get("foreground") if isinstance(info.get("foreground"), Mapping) else {}
            if marks:
                if not has_launcher:
                    if fg.get("pid") == proc.pid:
                        with contextlib.suppress(Exception):
                            if any(m in (ctx.hc.read(term) or "") for m in marks):
                                return True, "ready"
                else:
                    pid_ok = pid_matches_or_descendant(fg.get("pid"), proc.pid)
                    handed_off = (
                        launcher_agent_alive(
                            proc.pid,
                            kind,
                            program=agent_program,
                            fg_pid=fg.get("pid"),
                            fg_argv=fg.get("argv") or (),
                        )
                        if is_shell_launcher
                        else True
                    )
                    scr = _read_screen()
                    has_marks = any(m in scr for m in marks)
                    if not has_marks:
                        saw_screen_cleared = True
                        stale_screen = ""
                        ready_hits = 0
                    elif not handed_off:
                        # Shell launcher has not handed off to the target agent yet; any READY_MARKS
                        # still on screen belong to the previous session (even if rc printed output).
                        if not saw_screen_cleared:
                            stale_screen = scr
                        ready_hits = 0
                    elif pid_ok:
                        if classify_stuck_screen(scr)["kind"] != "unknown":
                            ready_hits = 0
                        else:
                            fresh_screen = saw_screen_cleared or (bool(stale_screen) and scr != stale_screen)
                            if fresh_screen:
                                ready_hits += 1
                                if ready_hits >= 2:
                                    return True, "ready"
                            else:
                                ready_hits = 0
                    else:
                        ready_hits = 0
        if elapsed >= limit:
            if not term:
                return True, "running"
            return False, f"not ready within {int(limit)}s"
        ctx.clock.sleep(poll)


def wake_kinds(items: Iterable[Mapping[str, Any]], envelopes: Iterable[Any]) -> str:
    """What is waiting for the PM, in a few words, for the log."""
    kinds: dict[str, int] = {}
    for it in items:
        ev = it.get("event") if isinstance(it.get("event"), Mapping) else it
        key = str(ev.get("source") or ev.get("type") or ev.get("role") or "event")
        kinds[key] = kinds.get(key, 0) + 1
    for env in envelopes:
        key = str(getattr(getattr(env, "envelope", env), "kind", "") or "message")
        kinds[key] = kinds.get(key, 0) + 1
    return ", ".join(f"{k}×{n}" if n > 1 else k for k, n in sorted(kinds.items())) or "event"


def for_registration(ctx: Any, slug: str, rec: Mapping[str, Any] | None) -> Dormancy:
    """The dormancy of the project a PM registration belongs to: keyed by the project's own slug (the registration's,
    else `slug`), with its seat files under `projects/<slug>/` (falling back to a verified live pre-upgrade legacy seat)."""
    own = registration_slug(rec) or slug
    if own and valid_slug(own):
        primary = ctx.home.project(own)
        seat_files = primary
        if not primary.seat_state.exists() and not _seat_lock_held(primary.seat_lock):
            legacy = legacy_seat_files(ctx, own, dict(rec) if isinstance(rec, Mapping) else None, require_lock=True)
            if legacy is not None:
                seat_files = legacy
        seat_root = seat_files.root
    else:
        seat_root = ctx.home.project_for(str((rec or {}).get("repo") or "")).root
    return Dormancy(ctx, own, seat_root=seat_root)
