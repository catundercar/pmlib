"""Sync user prompts and final PM replies from an `agy` (Antigravity CLI) PM session transcript into the project's
conversation log (`projects/<slug>/conversation.jsonl`). Layer 3.

`agy` writes each conversation turn in real time to
`<agy_dir>/brain/<conversation-id>/.system_generated/logs/transcript_full.jsonl` (and compact `transcript.jsonl`),
and indexes workspace URIs in `<agy_dir>/conversation_summaries.db`. Unlike Claude Code / Codex, `agy` does not
ship `UserPromptSubmit` / `Stop` hooks wired to `pm.py hook-turn`, so `AgyTranscriptWatcher` runs as a lightweight
`Deliverer` watcher for `kind == "agy"` PMs with zero effect on Claude/Codex/pi PMs.
"""
from __future__ import annotations

import contextlib
import datetime
import json
from pathlib import Path
import re
import sqlite3
from typing import Any, Mapping, Sequence

from ..agents.agy_prompt import extract_agy_user_text
from ..agents.base import normalize_session_kind
from ..agents.sessions import HELPER_PROMPT, PM_PROMPT, PM_SESSION_MARK, REVIEW_PROMPT
from ..context import Context
from ..home import project_slug
from ..ledger.ledger import Ledger
from ..ledger.task import ACTIVE
from ..memory.decisions import QUOTED, Decisions
from ..osutil import clip, unfailing
from ..project.dormancy import _retired_session_ids, _uri_to_path, _workspace_uris_match, remember_pm_session_for
from ..project.operations import seat_snapshot
from ..project.conversation import Conversation
from ..project.project import ProjectRegistry
from ..project.turn_state import TurnTracker
from ..store import local_tz_offset, registration_slug, replace_task_file, valid_slug, write_atomic
from .deliver import Delivery, prompt_kind, row_time, split_piggyback_batch, unwrap_prompt_wrappers
from ..messaging.envelope import extract_env_id, split_trailing_internal_block, strip_internal_protocol
from ..messaging.mailbox import PENDING_TURN

AGY_KINDS = frozenset({"agy", "antigravity"})
AGY_POLL_SECONDS = 1.5          # fallback poll interval while an agy PM is active or unbound
AGY_IDLE_POLL_SECONDS = 15.0    # fallback poll interval when bound transcript is watched by ChangeWaiter and PM is idle
AGY_MAX_CURSORS = 8             # tracked conversation cursors retained in agy-transcript.json
AGY_MAX_RETIRED = 16            # retired agy conversation ids remembered across rotations
AGY_READ_CHUNK = 16 << 20       # max bytes read per tick
AGY_SCAN_DIRS = 30              # max newest brain dirs inspected when DB is absent
AGY_OPENING_LINES = 10          # max initial JSONL lines inspected to classify PM vs worker/helper
AGY_OPENING_LINE_MAX = 2 << 20  # max bytes read for a single opening line (real briefs + memory can exceed 30KB)
AGY_CLAIMED_GRACE = 15.0        # seconds of clock/startup buffer before `claimed`
AGY_FRESH_WINDOW = 120.0        # seconds within which a brand-new session replays from offset 0 on first attach

_EXEC_HELPER_RE = re.compile(
    r"\[Execution Helper\b[^\]]*\]"
    r"|【执行 helper\b[^】]*】"
    r"|You are execution helper \S+ for \S+"
    r"|你是 \S+ 的执行 helper \S+",
    re.I,
)
_WORKER_BRIEF_RE = re.compile(
    r'^<hc from="[^"]+">\s*#\s*(?:任务书|Task\s+brief|Review\s+\(read-only\))'
    r"|\bReporting \(task #\d+\b"
    r"|汇报（任务 ",
    re.I,
)


def parse_agy_row(row: Mapping[str, Any]) -> tuple[str, str, str] | None:
    """Classify one JSONL row of an `agy` transcript as `("user_input" | "pm", text, created_at)` or `None`.

    Ignores system injections (`SYSTEM_MESSAGE`), tool results (`GENERIC`), errors (`ERROR_MESSAGE`),
    unfinished rows (`status != "DONE"`), and intermediate `PLANNER_RESPONSE` steps that carry `tool_calls`.
    """
    if not isinstance(row, Mapping):
        return None
    rtype = row.get("type")
    source = row.get("source")
    status = row.get("status")
    created_at = row.get("created_at") if isinstance(row.get("created_at"), str) else ""

    if rtype == "USER_INPUT":
        if source not in ("USER_EXPLICIT", None, ""):
            return None
        if status not in ("DONE", None, ""):
            return None
        content = row.get("content")
        if not isinstance(content, str) or not content.strip():
            return None
        text = extract_agy_user_text(content)
        return ("user_input", text, created_at) if text else None

    if rtype == "PLANNER_RESPONSE":
        if source not in ("MODEL", None, ""):
            return None
        if status not in ("DONE", None, ""):
            return None
        if row.get("tool_calls"):
            return None
        content = row.get("content")
        if not isinstance(content, str) or not content.strip():
            return None
        return ("pm", content.strip(), created_at)

    return None


def _transcript_file_for_dir(conv_dir: Path) -> Path | None:
    logs = conv_dir / ".system_generated" / "logs"
    full = logs / "transcript_full.jsonl"
    if full.is_file():
        return full
    compact = logs / "transcript.jsonl"
    if compact.is_file():
        return compact
    return None


def _parse_claimed_time(claimed: Any) -> datetime.datetime | None:
    """Parse `rec['claimed']` (`YYYY-MM-DD HH:MM[:SS]` in local time) into a timezone-aware datetime."""
    text = str(claimed or "").strip()
    if not text:
        return None
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            return datetime.datetime.strptime(text, fmt).astimezone()
        except ValueError:
            continue
    return row_time(text)


def _is_non_pm_text(text: str) -> bool:
    return bool(
        HELPER_PROMPT.search(text)
        or _EXEC_HELPER_RE.search(text)
        or REVIEW_PROMPT.search(text)
        or _WORKER_BRIEF_RE.search(text)
    )


def _is_pm_text(text: str) -> bool:
    return bool(
        PM_SESSION_MARK in text
        or PM_PROMPT.search(text)
        or "[from pm.py deliver]" in text
        or "pm.py handover" in text
    )


def _inspect_opening(path: Path) -> tuple[int, datetime.datetime | None, str]:
    """Read the initial complete JSONL lines of `path` (without mid-line truncation) and return
    `(score, first_created_at, opening_user_text)`:
    - score 0: clearly a worker brief, read-only/execution helper, reviewer, or unreadable/empty;
    - score 2: explicitly carries PM startup/takeover/delivery markers;
    - score 1: neutral user conversation (acceptable only when workspace is verified)."""
    first_at: datetime.datetime | None = None
    saw_row = False
    try:
        with open(path, "rb") as f:
            for _ in range(AGY_OPENING_LINES):
                raw = f.readline(AGY_OPENING_LINE_MAX)
                if not raw:
                    break
                if not raw.endswith(b"\n") and len(raw) >= AGY_OPENING_LINE_MAX:
                    # Single opening line exceeded AGY_OPENING_LINE_MAX: inspect prefix safely, never guess PM.
                    prefix = raw.decode("utf-8", errors="replace")
                    if _is_non_pm_text(prefix):
                        return 0, first_at, ""
                    return 0, first_at, ""
                text_line = raw.decode("utf-8", errors="replace").strip()
                if not text_line:
                    continue
                try:
                    row = json.loads(text_line)
                except ValueError:
                    continue
                if not isinstance(row, dict):
                    continue
                saw_row = True
                if first_at is None:
                    first_at = row_time(row.get("created_at"))
                if row.get("type") != "USER_INPUT":
                    continue
                user_text = extract_agy_user_text(str(row.get("content") or ""))
                if not user_text:
                    continue
                if _is_non_pm_text(user_text):
                    return 0, first_at, user_text
                if _is_pm_text(user_text):
                    return 2, first_at, user_text
                return 1, first_at, user_text
    except OSError:
        return 0, None, ""
    return (1 if saw_row else 0), first_at, ""


def _opening_matches_repo(
    path: Path,
    opening_text: str,
    repo_resolved: Path,
    slug: str,
    score: int,
    *,
    repo_raw: str = "",
) -> bool:
    """When `conversation_summaries.db` is unavailable, verify that a candidate transcript explicitly references
    this project (`repo_resolved` or symlinked `repo_raw` path, or for high-confidence PM openings, its project name / `pm-<slug>`)."""
    path_variants = {str(repo_resolved), str(repo_resolved).replace("\\", "/")}
    raw_clean = str(repo_raw or "").strip().rstrip("/\\")
    if raw_clean and (raw_clean.startswith("/") or re.match(r"^[A-Za-z]:[\\/]", raw_clean)):
        path_variants.add(raw_clean)
        path_variants.add(raw_clean.replace("\\", "/"))
    repo_name = repo_resolved.name

    def _text_matches(blob: str) -> bool:
        if not blob:
            return False
        if any(v and v in blob for v in path_variants):
            return True
        if score >= 2:
            if f"pm-{slug}" in blob:
                return True
            if repo_name and (
                f"the {repo_name} project" in blob
                or f"of {repo_name}" in blob
                or f"{repo_name} 项目" in blob
            ):
                return True
        return False

    if _text_matches(opening_text):
        return True
    try:
        with open(path, "rb") as f:
            head = f.read(65536).decode("utf-8", errors="replace")
    except OSError:
        return False
    return _text_matches(head)


def _tail_last_created_at(path: Path) -> datetime.datetime | None:
    """Read the trailing 64 KiB of `path` and return the newest complete row's `created_at`."""
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            size = f.tell()
            if size <= 0:
                return None
            start = max(0, size - 65536)
            f.seek(start)
            data = f.read(65536)
    except OSError:
        return None
    nl = data.rfind(b"\n")
    if nl < 0:
        return None
    lines = data[:nl].split(b"\n")
    if start > 0 and lines:
        lines = lines[1:]
    for raw in reversed(lines):
        if not raw.strip():
            continue
        try:
            row = json.loads(raw.decode("utf-8", errors="replace"))
        except ValueError:
            continue
        if isinstance(row, dict):
            dt = row_time(row.get("created_at"))
            if dt is not None:
                return dt
    return None


def _seed_before_claimed(path: Path, claimed_dt: datetime.datetime) -> tuple[int, int | None]:
    """Scan `path` and return `(byte_offset, last_step)` right after the last row older than `claimed_dt`."""
    offset = 0
    max_step: int | None = None
    try:
        with open(path, "rb") as f:
            while True:
                line = f.readline()
                if not line or not line.endswith(b"\n"):
                    break
                try:
                    row = json.loads(line.decode("utf-8", errors="replace"))
                except ValueError:
                    offset += len(line)
                    continue
                if not isinstance(row, dict):
                    offset += len(line)
                    continue
                row_dt = row_time(row.get("created_at"))
                if row_dt is not None and row_dt >= claimed_dt:
                    break
                offset += len(line)
                step_idx = row.get("step_index")
                if isinstance(step_idx, int) and not isinstance(step_idx, bool):
                    if max_step is None or step_idx > max_step:
                        max_step = step_idx
    except OSError:
        return 0, None
    return offset, max_step


def _seed_eof(path: Path) -> tuple[int, int | None]:
    """Scan `path` in streaming fashion and return `(complete_eof_offset, max_step_index)`."""
    offset = 0
    max_step: int | None = None
    try:
        with open(path, "rb") as f:
            while True:
                line = f.readline()
                if not line or not line.endswith(b"\n"):
                    break
                offset += len(line)
                if b'"step_index"' not in line:
                    continue
                try:
                    row = json.loads(line.decode("utf-8", errors="replace"))
                except ValueError:
                    continue
                if isinstance(row, dict):
                    step_idx = row.get("step_index")
                    if isinstance(step_idx, int) and not isinstance(step_idx, bool):
                        if max_step is None or step_idx > max_step:
                            max_step = step_idx
    except OSError:
        return 0, None
    return offset, max_step


def _rotations_of(rec: Mapping[str, Any]) -> int:
    raw = rec.get("rotations")
    if isinstance(raw, bool):
        return 0
    try:
        return int(raw or 0)
    except (TypeError, ValueError):
        return 0


class AgyTranscriptWatcher:
    """Deliverer watcher that incrementally mirrors an `agy` PM session's user prompts and final replies into
    `projects/<slug>/conversation.jsonl`, persisting its read cursor in `projects/<slug>/agy-transcript.json`."""

    def __init__(self, ctx: Context, *, agy_dir: Path | str | None = None) -> None:
        self.ctx = ctx
        self._agy_dir = Path(agy_dir) if agy_dir is not None else None
        self._projects = ProjectRegistry(ctx)
        self._state_cache: dict[str, tuple[tuple[int, int, int], dict[str, Any]]] = {}

    def _agy_root(self) -> Path:
        if self._agy_dir is not None:
            return self._agy_dir
        if self.ctx.agy_dir is not None:
            return Path(self.ctx.agy_dir)
        return Path.home() / ".gemini" / "antigravity-cli"

    def _is_agy_pm(self, rec: Mapping[str, Any]) -> bool:
        agent = normalize_session_kind(rec.get("agent"))
        if agent == "agy":
            seat = seat_snapshot(self.ctx, registration_slug(rec), rec)
            return not (seat.get("foreground_host") and seat.get("terminal") == rec.get("terminal"))
        if agent:
            return False  # fast-path: explicit claude / codex / pi PM never touches hc or agy files
        term = str(rec.get("terminal") or "")
        if not term:
            return False
        info = self.ctx.hc.get_raw(term) or {}
        if not isinstance(info, Mapping):
            return False
        app = normalize_session_kind((info.get("status") or {}).get("app"))
        if app == "agy":
            return True
        kind = normalize_session_kind(self.ctx.agents.terminal_kind(info))
        return kind == "agy"

    def _load_state(self, state_path: Path) -> tuple[dict[str, Any], bool]:
        key = str(state_path)
        try:
            st = state_path.stat()
        except OSError:
            self._state_cache.pop(key, None)
            return {}, False
        sig = (st.st_ino, st.st_mtime_ns, st.st_size)
        cached = self._state_cache.get(key)
        if cached is not None and cached[0] == sig:
            return dict(cached[1]), True
        try:
            data = json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self._state_cache.pop(key, None)
            return {}, True
        parsed = data if isinstance(data, dict) else {}
        self._state_cache[key] = (sig, parsed)
        return dict(parsed), True

    def _save_state(self, state_path: Path, state: Mapping[str, Any]) -> None:
        state_path.parent.mkdir(parents=True, exist_ok=True)
        write_atomic(
            state_path,
            (json.dumps(state, ensure_ascii=False) + "\n").encode("utf-8"),
            replace_fn=replace_task_file,
        )
        key = str(state_path)
        try:
            st = state_path.stat()
            self._state_cache[key] = ((st.st_ino, st.st_mtime_ns, st.st_size), dict(state))
        except OSError:
            self._state_cache.pop(key, None)

    def _meets_claimed_floor(
        self,
        first_at: datetime.datetime | None,
        last_at: datetime.datetime | None,
        mtime: float,
        claimed_dt: datetime.datetime | None,
    ) -> bool:
        if claimed_dt is None:
            return True
        floor = claimed_dt - datetime.timedelta(seconds=AGY_CLAIMED_GRACE)
        effective_at = last_at or first_at
        if effective_at is not None:
            return effective_at >= floor
        return mtime >= floor.timestamp()

    def _db_candidates(
        self,
        root: Path,
        repo_resolved: Path,
        exclude: set[str],
        claimed_dt: datetime.datetime | None,
    ) -> list[tuple[int, float, str, Path, datetime.datetime | None]]:
        db_path = root / "conversation_summaries.db"
        if not db_path.is_file():
            return []
        brain = root / "brain"
        if not brain.is_dir():
            return []
        con: sqlite3.Connection | None = None
        rows: list[tuple[Any, Any]] = []
        try:
            con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=0.5)
            cur = con.cursor()
            cols = {str(r[1]) for r in cur.execute("PRAGMA table_info(conversation_summaries)")}
            clauses = ["app_data_dir IN ('antigravity-cli', '')"]
            if "nesting_depth" in cols:
                clauses.append("COALESCE(nesting_depth, 0) = 0")
            if "parent_conversation_id" in cols:
                clauses.append("COALESCE(parent_conversation_id, '') = ''")
            sql = (
                "SELECT conversation_id, workspace_uris FROM conversation_summaries "
                f"WHERE {' AND '.join(clauses)} "
                "ORDER BY last_modified_time DESC LIMIT 50"
            )
            rows = list(cur.execute(sql))
        except sqlite3.Error:
            return []
        finally:
            if con is not None:
                with contextlib.suppress(sqlite3.Error):
                    con.close()
        found: list[tuple[int, float, str, Path, datetime.datetime | None]] = []
        for conv_id, raw_uris in rows:
            cid = str(conv_id or "").strip()
            if not cid or cid in exclude:
                continue
            if not _workspace_uris_match(str(raw_uris or ""), repo_resolved):
                continue
            tp = _transcript_file_for_dir(brain / cid)
            if tp is None:
                continue
            try:
                mtime = tp.stat().st_mtime
            except OSError:
                continue
            score, first_at, _ = _inspect_opening(tp)
            if score <= 0:
                continue
            last_at = _tail_last_created_at(tp) if claimed_dt is not None else None
            if not self._meets_claimed_floor(first_at, last_at, mtime, claimed_dt):
                continue
            found.append((score, mtime, cid, tp, first_at))
        return found

    def _fs_candidates(
        self,
        root: Path,
        repo_resolved: Path,
        slug: str,
        exclude: set[str],
        claimed_dt: datetime.datetime | None,
        *,
        repo_raw: str = "",
    ) -> list[tuple[int, float, str, Path, datetime.datetime | None]]:
        brain = root / "brain"
        if not brain.is_dir():
            return []
        entries: list[tuple[float, str, Path]] = []
        try:
            dirs = list(brain.iterdir())
        except OSError:
            return []
        for d in dirs:
            if not d.is_dir() or d.name in exclude:
                continue
            tp = _transcript_file_for_dir(d)
            if tp is None:
                continue
            try:
                mtime = tp.stat().st_mtime
            except OSError:
                continue
            entries.append((mtime, d.name, tp))
        entries.sort(key=lambda item: item[0], reverse=True)
        found: list[tuple[int, float, str, Path, datetime.datetime | None]] = []
        for mtime, cid, tp in entries[:AGY_SCAN_DIRS]:
            score, first_at, opening_text = _inspect_opening(tp)
            if score <= 0:
                continue
            last_at = _tail_last_created_at(tp) if claimed_dt is not None else None
            if not self._meets_claimed_floor(first_at, last_at, mtime, claimed_dt):
                continue
            if not _opening_matches_repo(tp, opening_text, repo_resolved, slug, score, repo_raw=repo_raw):
                continue
            found.append((score, mtime, cid, tp, first_at))
        return found

    def _discover_transcript(
        self,
        repo: str,
        rec: Mapping[str, Any],
        state: Mapping[str, Any],
    ) -> tuple[str, Path, datetime.datetime | None, list[str]] | None:
        root = self._agy_root()
        pane = str(rec.get("pane") or "")
        claimed = str(rec.get("claimed") or "")
        claimed_dt = _parse_claimed_time(claimed)
        cur_sess = rec.get("agent_session") if isinstance(rec.get("agent_session"), Mapping) else {}
        cur_sess_kind = normalize_session_kind(cur_sess.get("kind"))
        cur_sess_id = (
            str(cur_sess.get("id") or "").strip()
            if (not cur_sess_kind or cur_sess_kind == "agy")
            else ""
        )
        retired = [str(x).strip() for x in (state.get("retired") or []) if isinstance(x, str) and x.strip()]
        exclude: set[str] = set(retired) | _retired_session_ids(rec.get("retired_sessions"))
        prev = rec.get("previous")
        if isinstance(prev, Mapping):
            prev_sess = prev.get("agent_session")
            if isinstance(prev_sess, Mapping):
                prev_sid = str(prev_sess.get("id") or "").strip()
                if prev_sid and prev_sid != cur_sess_id:
                    exclude.add(prev_sid)

        cached = state.get("session") if isinstance(state.get("session"), Mapping) else {}
        cached_id = str(cached.get("id") or "").strip()
        rotations = _rotations_of(rec)
        same_binding = bool(
            cached_id
            and cached_id not in exclude
            and cached.get("pane") == pane
            and cached.get("claimed") == claimed
            and ("rotations" not in cached or _rotations_of(cached) == rotations)
        )

        # Rotation, fallback, or re-claim: retire the previously bound session id so discovery picks the successor.
        # Keep `cached_id` unretired when `rec["agent_session"]` explicitly resumes the exact same session
        # (e.g. `pm.py seat upgrade` moved the same agy conversation into a new terminal), unless it is already
        # excluded (e.g. listed in `rec["retired_sessions"]`).
        if cached_id and not same_binding and (cached_id in exclude or cached_id != cur_sess_id):
            exclude.add(cached_id)
            if cached_id not in retired:
                retired.append(cached_id)

        if cur_sess_id and cur_sess_id not in exclude:
            bound_path = _transcript_file_for_dir(root / "brain" / cur_sess_id)
            if bound_path is None and cur_sess.get("path"):
                fallback = Path(str(cur_sess["path"]))
                if fallback.is_file():
                    bound_path = fallback
            if bound_path is not None:
                return cur_sess_id, bound_path, None, retired[-AGY_MAX_RETIRED:]

        # Sticky binding: once bound to a valid PM session for this (pane, claimed), never let global DB
        # changes (e.g. dispatching a helper or worker) hijack the binding. Resolve transcript_full.jsonl vs
        # transcript.jsonl fresh for the same conversation_id so upgrading compact -> full is seamless.
        if same_binding and cached_id not in exclude:
            bound_path = _transcript_file_for_dir(root / "brain" / cached_id)
            if bound_path is None and cached.get("path"):
                fallback = Path(str(cached["path"]))
                if fallback.is_file():
                    bound_path = fallback
            if bound_path is not None:
                return cached_id, bound_path, None, retired[-AGY_MAX_RETIRED:]

        try:
            repo_resolved = Path(repo).resolve()
        except OSError:
            repo_resolved = Path(repo)
        slug = project_slug(repo)

        db_exists = (root / "conversation_summaries.db").is_file()
        candidates = self._db_candidates(root, repo_resolved, exclude, claimed_dt) if db_exists else []
        if not candidates and not db_exists:
            candidates = self._fs_candidates(root, repo_resolved, slug, exclude, claimed_dt, repo_raw=repo)
        if not candidates:
            return None
        candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
        _, _, cid, path, first_at = candidates[0]
        return cid, path, first_at, retired[-AGY_MAX_RETIRED:]

    def _conversation_has_recent_turns(self, repo: str, since: datetime.datetime | None) -> bool:
        conv = Conversation(self.ctx, repo)
        events = conv.events()
        if not events:
            return False
        floor = since.astimezone().strftime("%Y-%m-%d %H:%M:%S") if since is not None else ""
        for e in reversed(events[-100:]):
            if e.get("type") not in ("user", "pm"):
                continue
            if not floor or str(e.get("at") or "") >= floor:
                return True
        return False

    def _should_seed_eof(
        self,
        repo: str,
        path: Path,
        first_at: datetime.datetime | None,
        claimed_dt: datetime.datetime | None,
        state_existed: bool,
    ) -> bool:
        """Whether a newly seen conversation_id should start from EOF (avoiding replaying historical turns)
        rather than offset 0. Only brand-new sessions created for this claim/rotation replay from offset 0."""
        grace = datetime.timedelta(seconds=AGY_CLAIMED_GRACE)
        if first_at is not None and claimed_dt is not None and first_at < claimed_dt - grace:
            return True
        if not state_existed:
            now_ts = self.ctx.clock.time()
            try:
                ref_ts = first_at.timestamp() if first_at is not None else path.stat().st_mtime
            except OSError:
                ref_ts = 0.0
            if ref_ts > 0 and (now_ts - ref_ts) > AGY_FRESH_WINDOW:
                return True
            if self._conversation_has_recent_turns(repo, first_at):
                return True
        return False

    def sync(self, repo: str | Path, rec: Mapping[str, Any] | None = None) -> int:
        """Read any new complete lines from the active `agy` PM transcript and record user prompts and final PM
        replies into `conversation.jsonl`. Returns the number of events recorded."""
        repo_str = str(repo)
        if not repo_str:
            return 0
        pm_rec = rec if rec is not None else self._projects.app_pm(repo_str)
        if not pm_rec or not self._is_agy_pm(pm_rec):
            return 0

        proj = self.ctx.home.project_for(repo_str)
        state_path = proj.agy_transcript
        state, state_existed = self._load_state(state_path)
        found = self._discover_transcript(repo_str, pm_rec, state)
        if found is None:
            cached_sess = state.get("session") if isinstance(state.get("session"), Mapping) else {}
            cached_id = str(cached_sess.get("id") or "").strip()
            rec_retired = _retired_session_ids(pm_rec.get("retired_sessions"))
            if state_existed and cached_id and cached_id in (rec_retired | _retired_session_ids(state.get("retired"))):
                unfailing(
                    invalidate_agy_transcript,
                    self.ctx,
                    repo_str,
                    slug=registration_slug(pm_rec) or project_slug(repo_str),
                    retire_ids=[cached_id, *sorted(rec_retired)],
                )
                self._state_cache.pop(str(state_path), None)
            return 0
        conv_id, path, first_at, retired = found
        path_str = str(path)

        try:
            size = path.stat().st_size
        except OSError:
            return 0

        # Persist the active agy session onto pms/<slug>.json so dormancy & seat upgrade see it directly.
        unfailing(remember_pm_session_for, self.ctx, pm_rec, path_str, conv_id, kind="agy")

        raw_cursors = state.get("cursors") if isinstance(state.get("cursors"), dict) else {}
        cursors: dict[str, dict[str, Any]] = {
            str(k): dict(v) for k, v in raw_cursors.items() if isinstance(k, str) and isinstance(v, dict)
        }
        # Migrate v1 path-keyed entries if present so upgrades do not lose last_step.
        if conv_id not in cursors and isinstance(state.get("files"), dict):
            legacy = state["files"].get(path_str)
            if isinstance(legacy, dict):
                cursors[conv_id] = {**legacy, "path": path_str}

        claimed_dt = _parse_claimed_time(pm_rec.get("claimed"))
        entry = cursors.get(conv_id)
        recorded = 0

        if entry is None:
            grace = datetime.timedelta(seconds=AGY_CLAIMED_GRACE)
            pre_opened_claim = (
                first_at is not None and claimed_dt is not None and first_at < claimed_dt - grace
            )
            # First time seeing this conversation_id:
            # - If it is an old historical session (> AGY_FRESH_WINDOW since last activity), seed at EOF;
            # - If it was opened minutes before `pm.py claim` and is actively chatting now, skip rows older
            #   than `claimed_dt` and immediately sync any turns sent after `claim`!
            last_row_at = _tail_last_created_at(path)
            now_ts = self.ctx.clock.time()
            last_age = (now_ts - last_row_at.timestamp()) if last_row_at is not None else (AGY_FRESH_WINDOW + 1)
            if pre_opened_claim and claimed_dt is not None and last_age <= AGY_FRESH_WINDOW:
                offset, last_step = _seed_before_claimed(path, claimed_dt)
                turn_cause = None
                pending_system_turn = False
                pending_compact_sync = False
            elif self._should_seed_eof(repo_str, path, first_at, claimed_dt, state_existed):
                eof_offset, max_step = _seed_eof(path)
                cursors.pop(conv_id, None)
                cursors[conv_id] = {
                    "path": path_str,
                    "offset": eof_offset,
                    "last_step": max_step,
                    "turn_cause": None,
                }
                fresh_seed: dict[str, Any] = {
                    "version": 2,
                    "session": {
                        "id": conv_id,
                        "pane": str(pm_rec.get("pane") or ""),
                        "claimed": str(pm_rec.get("claimed") or ""),
                        "rotations": _rotations_of(pm_rec),
                    },
                    "retired": retired[-AGY_MAX_RETIRED:],
                    "cursors": dict(list(cursors.items())[-AGY_MAX_CURSORS:]),
                }
                with contextlib.suppress(OSError):
                    self._save_state(state_path, fresh_seed)
                return 0
            else:
                offset = 0
                last_step = None
                turn_cause = None
                pending_system_turn = False
                pending_compact_sync = False
        else:
            prev_path = str(entry.get("path") or "")
            raw_off = entry.get("offset")
            if prev_path != path_str:
                # Same conversation_id switched between transcript.jsonl and transcript_full.jsonl:
                # reset byte offset to 0 for the new file while preserving last_step and turn_cause.
                offset = 0
            elif not isinstance(raw_off, int) or isinstance(raw_off, bool) or raw_off < 0 or raw_off > size:
                offset = 0
            else:
                offset = raw_off
            raw_step = entry.get("last_step")
            last_step = raw_step if isinstance(raw_step, int) and not isinstance(raw_step, bool) else None
            turn_cause = entry.get("turn_cause") if isinstance(entry.get("turn_cause"), dict) else None
            pending_system_turn = bool(entry.get("pending_system_turn"))
            pending_compact_sync = bool(entry.get("pending_compact_sync"))

        reply_floor = (entry or {}).get("reply_floor")
        if not isinstance(reply_floor, int) or reply_floor < 0:
            reply_floor = proj.conversation.stat().st_size if proj.conversation.exists() else 0

        pending_reply = (entry or {}).get("pending_reply")

        def checkpoint(end: int) -> None:
            nonlocal state
            cursors.pop(conv_id, None)
            cursor_entry: dict[str, Any] = {
                "path": path_str,
                "offset": end,
                "reply_floor": reply_floor,
                "last_step": last_step,
                "turn_cause": turn_cause,
            }
            if pending_reply is not None:
                cursor_entry["pending_reply"] = pending_reply
            if pending_system_turn:
                cursor_entry["pending_system_turn"] = True
            if pending_compact_sync:
                cursor_entry["pending_compact_sync"] = True
            cursors[conv_id] = cursor_entry
            fresh: dict[str, Any] = {
                "version": 2,
                "session": {
                    "id": conv_id,
                    "pane": str(pm_rec.get("pane") or ""),
                    "claimed": str(pm_rec.get("claimed") or ""),
                    "rotations": _rotations_of(pm_rec),
                },
                "retired": retired[-AGY_MAX_RETIRED:],
                "cursors": dict(list(cursors.items())[-AGY_MAX_CURSORS:]),
            }
            if fresh != state:
                self._save_state(state_path, fresh)
                state = fresh

        if size == offset and pending_reply is None:
            checkpoint(offset)
            return 0
        conv = Conversation(self.ctx, repo_str)
        tracker = TurnTracker(self.ctx, repo_str)

        def publish_reply(event: dict[str, Any]) -> None:
            nonlocal reply_floor, pending_reply, recorded
            reply_floor, published = self.ctx.store.append_event_receipt(conv.slug, event, dedup_since=reply_floor)
            seq = event["turn_seq"]
            st = tracker.read()
            closed = st.get("last_turn") or {}
            already_replied = closed.get("seq") == seq and closed.get("outcome") == "replied"
            if seq and seq == published.get("turn_seq") == st.get("turn_seq") and not already_replied:
                tracker.end_turn(expected_seq=seq, has_reply=True)
            pending_reply = None
            recorded += 1

        if pending_reply is not None:
            publish_reply(pending_reply)

        new_offset = offset
        if size > offset:
            to_read = min(size - offset, AGY_READ_CHUNK)
            try:
                with open(path, "rb") as f:
                    f.seek(offset)
                    data = f.read(to_read)
            except OSError:
                return 0
            nl = data.rfind(b"\n")
            if nl >= 0:
                complete = data[:nl + 1]
                new_offset = offset + len(complete)
                delivery = Delivery(self.ctx, repo_str)
                pane = str(pm_rec.get("pane") or "")
                term = str(pm_rec.get("terminal") or (pane[3:] if pane.startswith("hc:") else ""))
                term_working_cache: tuple[bool, int] | None = None

                def _term_working_state() -> tuple[bool, int]:
                    nonlocal term_working_cache
                    if term_working_cache is not None:
                        return term_working_cache
                    if not term:
                        term_working_cache = (False, 0)
                        return term_working_cache
                    tinfo = self.ctx.hc.get_raw(term)
                    if isinstance(tinfo, Mapping) and tinfo.get("state") == "live":
                        raw_s = tinfo.get("status")
                        s_val = str(raw_s.get("state") or "") if isinstance(raw_s, Mapping) else str(raw_s or "")
                        s_ms = int(tinfo.get("status_ms") or 0)
                        term_working_cache = (s_val == "working", s_ms)
                    else:
                        term_working_cache = (False, 0)
                    return term_working_cache

                line_end = offset
                for raw_line in complete.split(b"\n")[:-1]:
                    line_end += len(raw_line) + 1
                    if not raw_line.strip():
                        continue
                    try:
                        row = json.loads(raw_line.decode("utf-8", errors="replace"))
                    except ValueError:
                        continue
                    if not isinstance(row, dict):
                        continue
                    step_idx = row.get("step_index")
                    has_step = isinstance(step_idx, int) and not isinstance(step_idx, bool)
                    if has_step and last_step is not None and step_idx <= last_step:
                        continue
                    rtype = row.get("type")
                    if rtype == "PLANNER_RESPONSE" and row.get("status") not in ("DONE", None, "") and not row.get("tool_calls"):
                        continue  # A completed revision of the same step can follow the draft.
                    row_dt_meta = row_time(row.get("created_at"))
                    row_ms_meta = int(row_dt_meta.timestamp() * 1000) if row_dt_meta is not None else int(self.ctx.clock.time() * 1000)
                    if rtype == "CHECKPOINT" and row.get("status") in ("DONE", None, ""):
                        pending_compact_sync = True
                        if has_step:
                            last_step = step_idx
                        continue
                    if rtype == "SYSTEM_MESSAGE":
                        pending_system_turn = True
                        unfailing(
                            lambda rms=row_ms_meta: tracker.append_observation(
                                {"src": "watcher:agy", "kind": "step_system", "t": rms},
                                reduce_now=True,
                            )
                        )
                        if has_step:
                            last_step = step_idx
                        continue
                    if rtype == "PLANNER_RESPONSE" and row.get("source") in ("MODEL", None, "") and pending_system_turn:
                        pending_system_turn = False
                        if tracker.read().get("phase") not in ("working", "stalled"):
                            turn_cause = None
                            unfailing(
                                lambda: tracker.begin_turn(
                                    terminal=pane, agent_kind="agy", cause="self", from_hook=True,
                                )
                            )
                    parsed = parse_agy_row(row)
                    if parsed is not None:
                        role, raw_text, created_at = parsed
                        row_dt = row_time(created_at)
                        at = row_dt.astimezone().strftime("%Y-%m-%d %H:%M:%S") if row_dt is not None else None
                        if role == "user_input":
                            pending_system_turn = False
                            kind, sender, text = prompt_kind(raw_text)
                            if kind == "batch":
                                if "[pm post-compact live disk sync]" in raw_text:
                                    pending_compact_sync = False
                                receipt = delivery.took_delivery(text, late=True)
                                turn_cause = {"after": "deliver", "batch": [receipt.start, receipt.end]}
                                unfailing(
                                    lambda r=receipt: tracker.begin_turn(
                                        terminal=pane, agent_kind="agy", cause="deliver",
                                        batch=[r.start, r.end], from_hook=True,
                                    )
                                )
                            elif kind == "rotate" or kind == "other":
                                turn_cause = None
                            elif kind == "supervisor":
                                turn_cause = None
                                orig_cause = ""
                                orig_mids: list[str] = []
                                orig_batch: list[int] | None = None
                                env_hit = extract_env_id(raw_text)
                                if env_hit and tracker.files.pm_mailbox.is_dir():
                                    it = tracker.pm_mailbox.get(env_hit)
                                    if it is not None:
                                        eb = it.envelope.body if isinstance(it.envelope.body, Mapping) else {}
                                        ec = it.envelope.cause if isinstance(it.envelope.cause, Mapping) else {}
                                        orig_cause = str(eb.get("original_cause") or ec.get("original_cause") or "")
                                        orig_mids = [str(m) for m in (eb.get("msg_ids") or ec.get("msg_ids") or []) if m]
                                        if it.state in ("typed", "accepted"):
                                            tracker.pm_mailbox.transition(
                                                env_hit, "consumed", turn_id=PENDING_TURN, clear_intent=True,
                                            )
                                st_inc = tracker.read().get("incident") if tracker.files.pm_turn.is_file() else None
                                if isinstance(st_inc, Mapping):
                                    if not orig_cause:
                                        orig_cause = str(st_inc.get("cause_kind") or "")
                                    if not orig_mids:
                                        orig_mids = [str(m) for m in (st_inc.get("msg_ids") or []) if m]
                                    if isinstance(st_inc.get("batch"), list) and len(st_inc["batch"]) == 2:
                                        orig_batch = [int(st_inc["batch"][0]), int(st_inc["batch"][1])]
                                eff_cause = orig_cause if orig_cause in ("user", "deliver") else "recovery"
                                if eff_cause == "deliver" and orig_batch:
                                    turn_cause = {"after": "deliver", "batch": orig_batch}
                                elif eff_cause == "user":
                                    turn_cause = {"after": "user"}
                                unfailing(
                                    lambda c=eff_cause, mids=orig_mids or None, b=orig_batch: tracker.begin_turn(
                                        terminal=pane, agent_kind="agy", cause=c, msg_ids=mids, batch=b, from_hook=True,
                                    )
                                )
                            elif kind == "agent":
                                turn_cause = None
                                unfailing(lambda: tracker.begin_turn(terminal=pane, agent_kind="agy", cause="agent", from_hook=True))
                                if text:
                                    agent_part, piggyback_part = split_piggyback_batch(text)
                                    if piggyback_part:
                                        unfailing(lambda pb=piggyback_part: delivery.took_delivery(pb, late=True))
                                    text = agent_part
                                if text:
                                    conv.record("agent", at=at, by=sender, text=text)
                                    recorded += 1
                            elif kind == "user":
                                turn_cause = None
                                raw_unwrapped, _ = unwrap_prompt_wrappers(raw_text)
                                user_part, piggyback_part = split_piggyback_batch(raw_unwrapped)
                                if piggyback_part:
                                    unfailing(lambda pb=piggyback_part: delivery.took_delivery(pb, late=True))
                                    raw_for_user = user_part
                                else:
                                    raw_for_user = raw_unwrapped
                                before_tail, internal_tail, tail_kind = split_trailing_internal_block(raw_for_user)
                                if tail_kind == "supervisor" and tracker.files.pm_mailbox.is_dir():
                                    sup_env_id = extract_env_id(internal_tail)
                                    if sup_env_id:
                                        it = tracker.pm_mailbox.get(sup_env_id)
                                        if it is not None and it.state in ("typed", "accepted"):
                                            unfailing(
                                                lambda eid=sup_env_id: tracker.pm_mailbox.transition(
                                                    eid, "consumed", turn_id=PENDING_TURN, clear_intent=True,
                                                )
                                            )
                                if text:
                                    fraction = re.search(r"\d\d:\d\d:\d\d(?:\.(\d{1,3}))?", created_at)
                                    precision = 10 ** (3 - len(fraction[1] or "")) if row_dt and fraction else 1
                                    consume_input = before_tail.strip() if internal_tail else raw_for_user
                                    consumed, matched_ids, remainder = tracker.consume_ui_prompt(
                                        consume_input, observed_ms=row_ms_meta, observed_precision_ms=precision,
                                    )
                                    unfailing(
                                        lambda m_ids=matched_ids: tracker.begin_turn(
                                            terminal=pane, agent_kind="agy", cause="user",
                                            msg_ids=m_ids, from_hook=True,
                                        )
                                    )
                                    clean_rem = strip_internal_protocol(remainder) if remainder else ""
                                    if not consumed and clean_rem:
                                        conv.record("user", at=at, text=clean_rem)
                                        recorded += 1
                        elif role == "pm":
                            st = tracker.read()
                            seq = int(st.get("turn_seq") or 0)
                            cause = turn_cause or tracker.reply_cause(st, seq, current=True)
                            step_key = str(step_idx) if has_step else f"{path.name}@{line_end}"
                            event = {
                                "type": "pm", "text": raw_text, "turn_seq": seq, **cause,
                                "event_key": f"agy/{conv_id}/{step_key}",
                                "at": at or self.ctx.clock.now_sec(), "at_ms": row_ms_meta,
                                "tz": local_tz_offset(row_dt.astimezone() if row_dt else self.ctx.clock.datetime_now()),
                            }
                            if pane:
                                event["by"] = pane
                            # Save this turn's event and the cursor past its row together.
                            # A restart must publish this exact reply before consuming further input.
                            pending_reply = event
                            if has_step:
                                last_step = step_idx
                            checkpoint(line_end)
                            publish_reply(event)
                    elif rtype == "PLANNER_RESPONSE" and row.get("tool_calls"):
                        tcalls = row.get("tool_calls")
                        if isinstance(tcalls, list) and tcalls and isinstance(tcalls[-1], Mapping):
                            tname = str(tcalls[-1].get("name") or "tool")
                            targs = tcalls[-1].get("args") if isinstance(tcalls[-1].get("args"), Mapping) else {}
                            tsum = str(targs.get("toolSummary") or targs.get("CommandLine") or targs.get("Path") or "")
                            preamble = " ".join(str(row.get("thinking") or row.get("content") or "").split())[:120]
                            tw, tms = _term_working_state()
                            unfailing(
                                lambda tn=tname, ts=tsum, w=tw, s=tms, pre=preamble: tracker.note_activity(
                                    kind="tool", tool=tn, summary=ts, terminal_working=w, status_ms=s,
                                    preamble=pre, src="watcher:agy",
                                )
                            )
                    elif rtype == "GENERIC":
                        if tracker.read().get("phase") in ("working", "stalled"):
                            unfailing(lambda: tracker.note_activity(kind="thinking", src="watcher:agy"))
                    elif rtype == "ERROR_MESSAGE":
                        # FS-7: ERROR_MESSAGE does not end the turn (agy retries and continues).
                        err_msg = str(row.get("content") or row.get("error") or row.get("message") or "error")[:200]
                        unfailing(
                            lambda msg=err_msg, rms=row_ms_meta: tracker.append_observation(
                                {"src": "watcher:agy", "kind": "step_error", "t": rms, "message": msg},
                                reduce_now=True,
                            )
                        )
                    if has_step:
                        last_step = step_idx

        checkpoint(new_offset)
        return recorded

    def watched_files(self, repo: str | Path) -> list[Path]:
        """Return the currently bound `agy` transcript path (if any) so `ChangeWaiter` wakes immediately on writes."""
        repo_str = str(repo or "")
        if not repo_str:
            return []
        state_path = self.ctx.home.project_for(repo_str).agy_transcript
        state, existed = self._load_state(state_path)
        if not existed:
            return []
        session = state.get("session")
        if not isinstance(session, Mapping):
            return []
        cursors = state.get("cursors")
        entry = cursors.get(session.get("id")) if isinstance(cursors, Mapping) and isinstance(session.get("id"), str) else None
        cpath = entry.get("path") if isinstance(entry, Mapping) else None
        if isinstance(cpath, str) and cpath:
            p = Path(cpath)
            if p.is_file():
                return [p]
        return []

    def look(self, repo: str | Path, stops: Any, bases: Any = None) -> float | None:
        """Called from `Deliverer.look`: sync `agy` PM transcript turns into `conversation.jsonl`.
        Fast-path returns `None` immediately for non-`agy` PMs.

        When a transcript is already bound (and therefore watched in real time via `watched_files()`
        by `ChangeWaiter`) and the PM is idle with no new transcript rows, returns the relaxed
        `AGY_IDLE_POLL_SECONDS` fallback interval instead of polling every 1.5s."""
        if not repo:
            return None
        repo_str = str(repo)
        rec = self._projects.app_pm(repo_str)
        if not rec or not self._is_agy_pm(rec):
            return None
        try:
            recorded = int(self.sync(repo_str, rec) or 0)
        except Exception:  # noqa: BLE001 - watcher must never fail Deliverer.look
            recorded = 0
        if recorded > 0:
            return AGY_POLL_SECONDS
        if self.watched_files(repo_str):
            try:
                phase = str((TurnTracker(self.ctx, repo_str).read() or {}).get("phase") or "idle")
            except Exception:  # noqa: BLE001
                phase = "idle"
            if phase not in ("working", "stalled"):
                return AGY_IDLE_POLL_SECONDS
        return AGY_POLL_SECONDS


def _agy_transcript_paths(ctx: Context, repo: str | Path, *, slug: str = "") -> list[Path]:
    paths: list[Path] = []
    eff_slug = str(slug or "").strip()
    if eff_slug and valid_slug(eff_slug):
        paths.append(ctx.home.project(eff_slug).agy_transcript)
    repo_str = str(repo or "").strip()
    if repo_str:
        repo_path = ctx.home.project_for(repo_str).agy_transcript
        if repo_path not in paths:
            paths.append(repo_path)
    return paths


def active_agy_transcript_session_id(ctx: Context, repo: str | Path, *, slug: str = "") -> str:
    """Return the currently bound `agy` session id recorded in `agy-transcript.json`, if any."""
    for state_path in _agy_transcript_paths(ctx, repo, slug=slug):
        if not state_path.is_file():
            continue
        try:
            data = json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, Mapping):
            continue
        session_obj = data.get("session")
        if isinstance(session_obj, Mapping):
            sid = str(
                session_obj.get("id") or session_obj.get("conversation_id") or session_obj.get("session_id") or ""
            ).strip()
            if sid:
                return sid
        for key in ("conversation_id", "session_id", "cid"):
            sid = str(data.get(key) or "").strip()
            if sid:
                return sid
    return ""


def invalidate_agy_transcript(
    ctx: Context,
    repo: str | Path,
    *,
    slug: str = "",
    retire_ids: Sequence[str] = (),
    create_if_missing: bool = False,
) -> list[str]:
    """Invalidate active session binding in `projects/<slug>/agy-transcript.json` while retaining `retired`
    history and `cursors` (preserving token accounting and avoiding first-attach EOF seeding on the new session)."""
    paths = _agy_transcript_paths(ctx, repo, slug=slug)
    if not paths:
        return []
    targets = [p for p in paths if p.is_file()]
    if not targets and create_if_missing:
        targets = [paths[0]]
    extra: list[str] = []
    for raw in retire_ids:
        sid = str(raw or "").strip()
        if sid and sid not in extra:
            extra.append(sid)
    all_retired: list[str] = list(extra)
    for state_path in targets:
        data: dict[str, Any] = {}
        if state_path.is_file():
            try:
                loaded = json.loads(state_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    data = loaded
            except (OSError, ValueError):
                data = {}
        retired: list[str] = []
        for raw in data.get("retired") or []:
            if isinstance(raw, str) and raw.strip() and raw.strip() not in retired:
                retired.append(raw.strip())
        session_obj = data.get("session")
        candidates: list[Any] = []
        if isinstance(session_obj, Mapping):
            candidates.extend([
                session_obj.get("id"),
                session_obj.get("conversation_id"),
                session_obj.get("session_id"),
            ])
        candidates.extend([data.get("cid"), data.get("conversation_id"), data.get("session_id"), *extra])
        for raw in candidates:
            sid = str(raw or "").strip()
            if sid and sid not in retired:
                retired.append(sid)
            if sid and sid not in all_retired:
                all_retired.append(sid)
        raw_cursors = data.get("cursors") if isinstance(data.get("cursors"), dict) else {}
        cursors: dict[str, dict[str, Any]] = {
            str(k): dict(v) for k, v in raw_cursors.items() if isinstance(k, str) and isinstance(v, dict)
        }
        updated: dict[str, Any] = {
            "version": 2,
            "session": {},
            "retired": retired[-AGY_MAX_RETIRED:],
            "cursors": dict(list(cursors.items())[-AGY_MAX_CURSORS:]),
        }
        if state_path.is_file() and updated == data:
            continue
        state_path.parent.mkdir(parents=True, exist_ok=True)
        write_atomic(
            state_path,
            (json.dumps(updated, ensure_ascii=False) + "\n").encode("utf-8"),
            replace_fn=replace_task_file,
        )
    return all_retired


def agy_compact_sync_pending(ctx: Context, repo: str | Path) -> bool:
    """True when the active `agy` PM session recorded a `CHECKPOINT` compaction that has not yet been aligned."""
    repo_str = str(repo or "")
    if not repo_str:
        return False
    state_path = ctx.home.project_for(repo_str).agy_transcript
    if not state_path.is_file():
        return False
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(state, dict):
        return False
    cid = str((state.get("session") or {}).get("id") or "")
    cursors = state.get("cursors") if isinstance(state.get("cursors"), Mapping) else {}
    cur = cursors.get(cid) if cid else None
    return bool(isinstance(cur, Mapping) and cur.get("pending_compact_sync"))


def clear_agy_compact_sync(ctx: Context, repo: str | Path) -> bool:
    """Clear `pending_compact_sync` on the active `agy` PM session once the live ledger sync has been delivered."""
    repo_str = str(repo or "")
    if not repo_str:
        return False
    state_path = ctx.home.project_for(repo_str).agy_transcript
    if not state_path.is_file():
        return False
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(state, dict):
        return False
    cid = str((state.get("session") or {}).get("id") or "")
    cursors = state.get("cursors") if isinstance(state.get("cursors"), dict) else None
    if not cid or cursors is None:
        return False
    cur = cursors.get(cid)
    if not isinstance(cur, dict) or not cur.get("pending_compact_sync"):
        return False
    cur.pop("pending_compact_sync", None)
    write_atomic(
        state_path,
        (json.dumps(state, ensure_ascii=False) + "\n").encode("utf-8"),
        replace_fn=replace_task_file,
    )
    return True


def format_agy_compact_sync(ctx: Context, repo: str | Path) -> str:
    """Build the concise post-compaction live disk ledger snapshot attached to the next `agy` deliver batch."""
    repo_str = str(repo or "")
    if not repo_str:
        return ""
    if callable(getattr(ctx, "compact_sync", None)):
        text = ctx.compact_sync(repo_str)
        if isinstance(text, str) and text.strip():
            return text.strip()
    name = Path(repo_str).name
    ledger = Ledger(ctx)
    tasks = [t.raw for t in ledger.project_tasks(repo_str)]
    active = [t for t in tasks if t.get("status") in ACTIVE]
    out = [
        f"[pm post-compact live disk sync] PM of {name} ({repo_str}). Trust these current ledger records on disk "
        "over any older status in the compaction summary:",
        "",
        "## Open work (`pm.py show <id>` for more)",
    ]
    if not active:
        out.append("(none)")
    else:
        for t in active:
            out.append(f"- [{t['status']}] {ledger.task_ref(t)}: {t['title']}")
            log = t.get("log") or []
            if log:
                e = log[-1]
                out.append("    " + clip(" ".join(f"{e.get('at', '')} {e.get('by', '')}: {e.get('text', '')}".split()), 600))
    decisions = Decisions(ctx, repo_str).unremembered()
    if decisions:
        shown = decisions[-5:]
        out += ["", f"## Recent one-off / unremembered decisions ({len(shown)} of {len(decisions)})"]
        out += [clip(QUOTED.sub("", line), 200) for line in shown]
    return "\n".join(out)
