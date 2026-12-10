"""Sessions and tasks: recording a worker's or a PM's session on its record, the folders a task's agent runs in,
which session is a task's (recorded, or found among the transcripts and claimed by no other task), and the session
descriptors `state` shows. Layer 3; reading the transcripts themselves is agents/sessions.py."""
from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
import re
import sqlite3
from typing import Any, Iterator
import urllib.parse
import urllib.request

from ..agents.base import normalize_session_kind
from ..agents.sessions import (claude_folder, codex_opening, codex_prompt_fingerprint, first_cwd, helper_session,
                               pm_session, pm_sessions, reviewer_session, session_score)
from ..caller import Caller
from ..context import Context
from ..home import project_slug
from ..ledger.ledger import Ledger
from ..ledger.task import ACTIVE, ATTACHED, Task, created_at
from ..project.dormancy import agy_transcript_fallback_session, remember_pm_session_for
from ..project.project import in_scope
from ..project.rotation import Rotation
from ..store import registration_slug


def _worker_raw_task(task: Any) -> dict[str, Any]:
    return task.raw if isinstance(task, Task) else task


def _worker_caller(ctx: Context) -> Caller:
    return ctx.caller if ctx.caller is not None else Caller(ctx)


def clear_task_session_for(ctx: Context, task: Any, *, started_at: float | None = None) -> None:
    """Detach any previous worker's session when a task starts a fresh worker."""
    raw = _worker_raw_task(task)
    old = raw.pop("session", None)
    if isinstance(old, dict) and old.get("id"):
        prior = [s for s in (raw.get("prior_sessions") or []) if isinstance(s, str)]
        if old["id"] not in prior:
            prior.append(old["id"])
        raw["prior_sessions"] = prior[-8:]
    if isinstance(raw.get("worker"), dict):
        raw["worker"].pop("started_at", None)
        raw["worker"].pop("prompt_sha256", None)
    raw["session_since"] = ctx.clock.time() if started_at is None else started_at


def task_workdirs_for(ctx: Context, task: Any) -> list[str]:
    """Folders this task's agent actually runs in, most specific first: worktree, in_place,
    the reviewed task's worktree/in_place for `*-review`, and repo."""
    raw = _worker_raw_task(task)
    places = [raw.get("worktree"), raw.get("in_place")]
    rev_of = raw.get("review_of")
    if (isinstance(rev_of, str) and rev_of and rev_of != raw.get("id")
            and re.fullmatch(r"[^/\\\s.][^/\\\s]*", rev_of) and ".." not in rev_of):
        parent_path = ctx.home.task(rev_of)
        if parent_path.is_file():
            try:
                parent = json.loads(parent_path.read_text())
                if isinstance(parent, dict):
                    places.extend((parent.get("worktree"), parent.get("in_place")))
            except (OSError, ValueError):
                pass
    places.append(raw.get("repo"))
    return list(dict.fromkeys(str(Path(p)) for p in places if p))


def valid_recorded_session(task: Any) -> dict[str, Any] | None:
    """The task's recorded session if well-formed and consistent with the current worker's kind, else None."""
    raw = _worker_raw_task(task)
    kept = raw.get("session")
    if not isinstance(kept, dict) or not kept.get("kind") or not kept.get("id"):
        return None
    kept_kind = normalize_session_kind(kept["kind"])
    if not kept_kind:
        return None
    dispatched_kind = normalize_session_kind(dispatched_with(raw)[0])
    if dispatched_kind and kept_kind != dispatched_kind:
        return None
    return kept


def _cwd_matches_task_for(ctx: Context, task: Any, cwd: str) -> bool:
    """True when `cwd` (or current directory) is inside one of the task's working directories."""
    try:
        here = str(Path(cwd or os.getcwd()).resolve())
    except OSError:
        return False
    dirs = task_workdirs_for(ctx, task)
    if not dirs:
        return False
    for w in dirs:
        try:
            target = str(Path(w).resolve())
        except OSError:
            continue
        if in_scope(here, target) or in_scope(target, here):
            return True
    return False


def pm_session_info_for(ctx: Context, rec: dict[str, Any]) -> dict[str, Any] | None:
    """Session descriptor for a PM registration, read-only and O(1) (no transcript crawling)."""
    if rec.get("archived"):
        return None
    agent = normalize_session_kind(rec.get("agent"))
    if agent and agent not in ("claude", "codex", "agy"):
        return None
    repo = rec.get("repo") or ""
    pslug = registration_slug(rec) or (ctx.store.folder_project_slug(repo) if repo else "")
    hints = [repo] if repo else []
    if "agent_session" in rec:
        recorded = rec.get("agent_session")
        if isinstance(recorded, dict) and recorded.get("kind"):
            return {**recorded, "hints": hints}
        if agent == "agy":
            fb = agy_transcript_fallback_session(ctx, rec)
            if fb is not None:
                return {**fb, "hints": hints}
        # Explicitly cleared (start / rotate / external claim / archive): do not fall back to stale taken-in.json.
        return None
    if agent == "agy":
        fb = agy_transcript_fallback_session(ctx, rec)
        return ({**fb, "hints": hints} if fb is not None else None)
    if agent == "codex":
        return None
    # Legacy fallback for already-running PMs before agent_session existed: taken-in.json tracks the latest transcript.
    if not repo and not pslug:
        return None
    mark_path = ctx.home.project_for(pslug or repo).taken_in
    if not mark_path.is_file():
        return None
    try:
        mark = json.loads(mark_path.read_text())
    except (OSError, ValueError):
        return None
    files = mark.get("files") if isinstance(mark, dict) else None
    if not isinstance(files, dict) or not files:
        return None
    last_path = next(reversed(files))
    prev_path = (rec.get("previous") or {}).get("transcript") or ""
    if not isinstance(last_path, str) or not last_path or last_path == prev_path:
        return None
    return {"kind": "claude", "id": Path(last_path).stem, "path": last_path, "hints": hints}


def task_session_info_for(
    ctx: Context,
    task: Any,
    sessions: Any = None,
    tasks: list[dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """Session descriptor for a task in `state`: kind-verified recorded session first, else bounded
    head-only discovery across task_workdirs for active Claude tasks."""
    raw = _worker_raw_task(task)
    hints = task_workdirs_for(ctx, raw)
    kept = valid_recorded_session(raw)
    if kept is not None:
        return {**kept, "hints": hints}
    if sessions is None or raw.get("status") not in ATTACHED:
        return None
    if normalize_session_kind(dispatched_with(raw)[0]) != "claude":
        return None
    tid = raw["id"]
    since = raw.get("session_since") if isinstance(raw.get("session_since"), (int, float)) else (created_at(raw) - 600)
    exclude = frozenset(s for s in (raw.get("prior_sessions") or []) if isinstance(s, str)) | claimed_sessions_for(ctx, raw, tasks)
    for place in hints:
        found = sessions.discover_claude_task(
            tid, place, since, lambda head: session_score(head, tid) == 2, exclude_ids=exclude
        )
        if found is not None:
            return found
    return None


def session_places_for(ctx: Context, task: Any, old_cwd: str = "") -> list[str]:
    """Folders the task's agent may have been started in."""
    raw = _worker_raw_task(task)
    places = [*task_workdirs_for(ctx, raw), *([old_cwd] if old_cwd else [])]
    home = Path.home()
    parent = Path(raw["repo"]).parent if raw.get("repo") else None
    while parent and parent != home and len(parent.parts) > 2:
        places.append(str(parent))
        parent = parent.parent
    return list(dict.fromkeys(str(Path(p)) for p in places))


def claimed_sessions_for(
    ctx: Context,
    task: Any,
    tasks: list[dict[str, Any]] | None = None,
) -> frozenset[str]:
    """Session ids recorded on tasks other than this one."""
    raw = _worker_raw_task(task)
    out: set[str] = set()
    try:
        pool = Ledger(ctx).raw_tasks() if tasks is None else tasks
    except (OSError, ValueError, AttributeError):
        return frozenset()
    for other in pool:
        other_raw = _worker_raw_task(other)
        if not isinstance(other_raw, dict) or other_raw.get("id") == raw.get("id"):
            continue
        kept = other_raw.get("session")
        if isinstance(kept, dict) and isinstance(kept.get("id"), str):
            out.add(kept["id"])
        out.update(s for s in (other_raw.get("prior_sessions") or []) if isinstance(s, str))
    return frozenset(out)


def claude_sessions_for(
    ctx: Context,
    task: Any,
    places: list[str],
    others: frozenset[str] = frozenset(),
) -> Iterator[dict[str, Any]]:
    raw = _worker_raw_task(task)
    since = raw.get("session_since") if isinstance(raw.get("session_since"), (int, float)) else (created_at(raw) - 600)
    exclude = set(s for s in (raw.get("prior_sessions") or []) if isinstance(s, str)) | set(others)
    c_projects = ctx.agents.claude_projects
    for place in places:
        folder = c_projects / claude_folder(place)
        for path in folder.glob("*.jsonl") if folder.is_dir() else []:
            if path.stem in exclude:
                continue
            try:
                if path.stat().st_mtime < since:
                    continue
                score = session_score(path.read_text(errors="replace"), raw["id"])
            except OSError:
                continue
            if score:
                yield {"kind": "claude", "id": path.stem, "path": str(path), "cwd": first_cwd(path) or place,
                       "score": score, "mtime": path.stat().st_mtime}


_CODEX_META_ID_RE = re.compile(r'"(?:id|session_id)"\s*:\s*"((?:[^"\\]|\\.)*)"')
_CODEX_META_CWD_RE = re.compile(r'"cwd"\s*:\s*"((?:[^"\\]|\\.)*)"')


def _codex_read_meta_head(path: Path, max_bytes: int = 256 << 10) -> tuple[str, str]:
    """Read `(session_id, cwd)` from the opening lines of a Codex rollout JSONL.

    Real Codex `session_meta` lines embed `base_instructions` (~30+ KiB), so `max_bytes` defaults
    to 256 KiB and falls back to prefix regex extraction when a single `session_meta` line exceeds it.
    """
    sid = ""
    cwd = ""
    try:
        with open(path, "rb") as f:
            head = f.read(max_bytes).decode("utf-8", "replace")
    except OSError:
        return "", ""
    for line in head.split("\n")[:16]:
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            if '"session_meta"' in line[:512]:
                prefix = line[:4096]
                if not sid:
                    m_id = _CODEX_META_ID_RE.search(prefix)
                    if m_id:
                        try:
                            val = json.loads(f'"{m_id.group(1)}"')
                            if isinstance(val, str) and val:
                                sid = val
                        except ValueError:
                            pass
                if not cwd:
                    m_cwd = _CODEX_META_CWD_RE.search(prefix)
                    if m_cwd:
                        try:
                            val = json.loads(f'"{m_cwd.group(1)}"')
                            if isinstance(val, str) and val:
                                cwd = val
                        except ValueError:
                            pass
                if sid and cwd:
                    break
            continue
        if not isinstance(row, dict):
            continue
        rtype = row.get("type")
        payload = row.get("payload") if isinstance(row.get("payload"), dict) else {}
        if rtype == "session_meta":
            if not sid:
                raw_id = payload.get("id") or payload.get("session_id")
                if isinstance(raw_id, str) and raw_id:
                    sid = raw_id
            if not cwd and isinstance(payload.get("cwd"), str) and payload["cwd"]:
                cwd = payload["cwd"]
            if sid and cwd:
                break
        elif rtype == "turn_context" and not cwd:
            if isinstance(payload.get("cwd"), str) and payload["cwd"]:
                cwd = payload["cwd"]
    return sid, cwd


def _codex_stamp(value: Any) -> float:
    if isinstance(value, (int, float)):
        return value
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp() if isinstance(value, str) else 0
    except (ValueError, OverflowError, OSError):
        return 0


_CODEX_LAUNCH_WINDOW = 600  # Seconds allowed for launch and brief delivery.


def _codex_launch_window(task: dict[str, Any]) -> tuple[float, float]:
    worker = task.get("worker") or {}
    start = _codex_stamp(worker.get("started_at")) if isinstance(worker, dict) else 0
    start = start or _codex_stamp(task.get("session_since")) or _codex_stamp(task.get("started_at"))
    if start:
        return start, start
    # Older records date dispatch to the minute, and may have waited in the ledger before dispatch.
    for entry in reversed(task.get("log") or []):
        if str(entry.get("text") or "").startswith("dispatched to "):
            stamp = entry.get("at")
            if start := _codex_stamp(stamp):
                return start, start + (60 if len(str(stamp)) == 16 else 0)
    start = created_at(task)
    return start, start + 60


def _launch_distance(started: float, window: tuple[float, float]) -> float:
    return max(window[0] - started, started - window[1], 0)


def _codex_file_fingerprint(path: Path) -> str:
    try:
        if path.is_file():
            with path.open(encoding="utf-8") as stream:
                prompt = stream.read((8 << 20) + 1)
            if len(prompt) <= 8 << 20:
                return codex_prompt_fingerprint(prompt)
    except (OSError, ValueError):
        pass
    return ""


def _legacy_escalation_fingerprint(ctx: Context, task: dict[str, Any]) -> str:
    # Old escalations stamped session_since after delivery. Only the saved brief of that generation
    # can identify a rollout started before the stamp.
    escalations = task.get("escalations") or []
    since = _codex_stamp(task.get("session_since"))
    worker = task.get("worker") or {}
    if not since or not escalations or (isinstance(worker, dict) and worker.get("started_at")):
        return ""
    latest = escalations[-1]
    reported = _codex_stamp(latest.get("at")) if isinstance(latest, dict) else 0
    if not reported or not 0 <= since - reported < 60:
        return ""
    return _codex_file_fingerprint(ctx.home.sent_dir / f"{task['id']}.escalated.md")


def _codex_briefs(ctx: Context, task: dict[str, Any]) -> set[str]:
    worker = task.get("worker")
    saved = worker.get("prompt_sha256") if isinstance(worker, dict) else None
    fingerprints = {codex_prompt_fingerprint(str(task.get("prompt") or ""))}
    if isinstance(saved, str):
        fingerprints.add(saved)
    paths = [ctx.home.sent_dir / f"{task['id']}.md"]
    if not saved and task.get("brief"):
        paths.append(Path(task["brief"]))
    fingerprints.update(_codex_file_fingerprint(path) for path in paths)
    return fingerprints - {""}


def _codex_prompt_score(prompt: str, task: dict[str, Any]) -> int:
    if not prompt:
        return 0
    tid = task["id"]
    first = prompt.splitlines()[0]
    if pm_session(first) or helper_session(first):
        return 0
    if reviewer_session(first) and not (task.get("review_of") or tid.endswith("-review")):
        return 0
    owners = re.findall(r"^(?:Reporting \(task |汇报（任务 )(?:#\S+ )?([^\s)）]+)[)）][:：]\s*$", prompt, re.M)
    if owners:
        return 4 if set(owners) == {tid} else 0
    declared = re.fullmatch(r"(?:Task(?: ID)?|任务(?: ID)?)[:：]\s*([\w.-]+)", first, re.I)
    if declared:
        return 3 if declared.group(1) == tid else 0
    if first == tid:
        return 3
    # Compact legacy briefs instruct the worker to report. A command quoted in prose is not an assignment.
    directive = re.fullmatch(r"(?:(?:[^\n]*[，。；：])?完成后运行\s+)?pm\.py update ([\w.-]+) --status (?:review|done)",
                             prompt)
    return 2 if directive and directive.group(1) == tid else 0


def _normalized_place_variants(paths: list[str]) -> list[str]:
    out: list[str] = []
    for p in paths:
        if not p:
            continue
        raw_p = str(Path(p))
        if raw_p not in out:
            out.append(raw_p)
        try:
            res_p = str(Path(p).resolve())
            if res_p not in out:
                out.append(res_p)
        except OSError:
            pass
    return out


def _excluded_codex_ids(ctx: Context, task: dict[str, Any], others: frozenset[str]) -> set[str]:
    exclude = set(s for s in (task.get("prior_sessions") or []) if isinstance(s, str)) | set(others)
    for rec in ctx.store.registrations():
        kept = rec.get("agent_session")
        if isinstance(kept, dict) and normalize_session_kind(kept.get("kind")) == "codex" and isinstance(kept.get("id"), str):
            exclude.add(kept["id"])
        exclude.update(s for s in (rec.get("retired_sessions") or []) if isinstance(s, str))
    return exclude


def codex_sessions_for(
    ctx: Context,
    task: Any,
    places: list[str],
    others: frozenset[str] = frozenset(),
) -> Iterator[dict[str, Any]]:
    raw = _worker_raw_task(task)
    window = _codex_launch_window(raw)
    cutoff = window[0] - (5 if raw.get("session_since") else _CODEX_LAUNCH_WINDOW)
    escalation = _legacy_escalation_fingerprint(ctx, raw)
    scan_since = window[0] - _CODEX_LAUNCH_WINDOW if escalation else cutoff
    exclude = _excluded_codex_ids(ctx, raw, others)
    root = ctx.agents.codex_sessions
    if not root.is_dir() or not places:
        return
    root = root.resolve()
    places_set = set(_normalized_place_variants(places))
    task_dirs = _normalized_place_variants(task_workdirs_for(ctx, raw))
    peers = None
    briefs = _codex_briefs(ctx, raw)
    for path in root.rglob("rollout-*.jsonl"):
        try:
            mtime = path.stat().st_mtime
            if mtime < scan_since or not path.resolve().is_relative_to(root):
                continue
        except OSError:
            continue
        sid, cwd = _codex_read_meta_head(path)
        if not sid or sid in exclude or not cwd:
            continue
        cwd_dirs = _normalized_place_variants([cwd])
        in_task_dir = any(in_scope(c, p) for p in task_dirs for c in cwd_dirs)
        if not in_task_dir and not places_set.intersection(cwd_dirs):
            continue
        meta, prompt = codex_opening(path)
        if meta.get("id") != sid:
            continue
        started = _codex_stamp(meta.get("timestamp"))
        prompt = re.sub(r'^<hc\b[^>]*>|</hc>$', '', prompt.strip()).strip()
        distance = _launch_distance(started, window) if started and window[0] else None
        if distance is not None and distance > _CODEX_LAUNCH_WINDOW:
            continue
        fingerprint = codex_prompt_fingerprint(prompt)
        exact_escalation = bool(escalation and escalation == fingerprint)
        if (started or mtime) < cutoff and not exact_escalation:
            continue
        if exact_escalation or fingerprint in briefs:
            if not in_task_dir or distance is None:
                continue
            # Identical briefs can be dispatched to two tasks before either records a session.
            if peers is None:
                peers = [t for t in Ledger(ctx).raw_tasks() if t["id"] != raw["id"]
                         and normalize_session_kind(dispatched_with(t)[0]) in ("", "codex")]
            if any(_same_codex_brief(ctx, peer, cwd_dirs, started, distance, prompt) for peer in peers):
                continue
            score = 5
        else:
            score = _codex_prompt_score(prompt, raw)
            if score == 2 and (not in_task_dir or distance is None):
                continue
        if score:
            yield {"kind": "codex", "id": sid, "path": str(path), "cwd": cwd, "score": score,
                   "mtime": mtime, "distance": distance}


def _same_codex_brief(ctx, peer, cwd_dirs, started, distance, prompt):
    window = _codex_launch_window(peer)
    if window[0] and _launch_distance(started, window) > distance:
        return False
    dirs = _normalized_place_variants(task_workdirs_for(ctx, peer))
    if not any(in_scope(c, p) for p in dirs for c in cwd_dirs):
        return False
    return codex_prompt_fingerprint(prompt) in _codex_briefs(ctx, peer)


def _unique_codex_session(candidates: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not candidates:
        return None
    best = max(s["score"] for s in candidates)
    matches = [s for s in candidates if s["score"] == best]
    if len({s["id"] for s in matches}) > 1:
        if any(s["distance"] is None for s in matches):
            return None
        nearest = min(s["distance"] for s in matches)
        if nearest > _CODEX_LAUNCH_WINDOW:
            return None
        matches = [s for s in matches if s["distance"] == nearest]
        if len({s["id"] for s in matches}) != 1:
            return None
    return max(matches, key=lambda s: s["mtime"])


def _agy_uri_to_path(uri: str) -> str:
    text = str(uri or "").strip()
    if not text:
        return ""
    if text.lower().startswith("file://"):
        parsed = urllib.parse.urlparse(text)
        raw_path = urllib.request.url2pathname(parsed.path or "")
        if not raw_path:
            return ""
        if parsed.netloc and parsed.netloc.lower() != "localhost":
            raw_path = f"//{parsed.netloc}{raw_path}"
        return raw_path
    return text


def _agy_read_summary_workspaces(agy_dir: Path) -> dict[str, list[str]]:
    db_path = agy_dir / "conversation_summaries.db"
    if not db_path.is_file():
        return {}
    out: dict[str, list[str]] = {}
    try:
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=0.5)
        try:
            for cid, raw_uris in con.execute("SELECT conversation_id, workspace_uris FROM conversation_summaries"):
                if not cid:
                    continue
                paths: list[str] = []
                try:
                    items = json.loads(raw_uris or "[]")
                except ValueError:
                    items = []
                if isinstance(items, list):
                    for uri in items:
                        p = _agy_uri_to_path(str(uri or ""))
                        if p:
                            paths.append(p)
                out[str(cid)] = paths
        finally:
            con.close()
    except sqlite3.Error:
        return {}
    return out


def _agy_opening_blob(path: Path, max_bytes: int = 256 << 10) -> str:
    """Read the opening of an agy transcript and append decoded USER_INPUT contents so session_score
    can match task ids and `update <id>` cleanly even across JSON escapes."""
    try:
        with open(path, "rb") as f:
            head = f.read(max_bytes).decode("utf-8", "replace")
    except OSError:
        return ""
    decoded_users: list[str] = []
    for line in head.split("\n")[:20]:
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if not isinstance(row, dict):
            continue
        if row.get("type") == "PLANNER_RESPONSE":
            break
        if row.get("type") == "USER_INPUT" and isinstance(row.get("content"), str):
            decoded_users.append(row["content"])
    if decoded_users:
        return "\n".join(decoded_users) + "\n" + head
    return head


def agy_sessions_for(
    ctx: Context,
    task: Any,
    places: list[str],
    others: frozenset[str] = frozenset(),
) -> Iterator[dict[str, Any]]:
    raw = _worker_raw_task(task)
    since = raw.get("session_since") if isinstance(raw.get("session_since"), (int, float)) else (created_at(raw) - 600)
    exclude = set(s for s in (raw.get("prior_sessions") or []) if isinstance(s, str)) | set(others)
    agy_dir = getattr(ctx, "agy_dir", None)
    if agy_dir is None:
        env_dir = (ctx.env or {}).get("AGY_DATA_DIR") if hasattr(ctx, "env") else ""
        agy_dir = Path(env_dir) if env_dir else (Path.home() / ".gemini" / "antigravity-cli")
    else:
        agy_dir = Path(agy_dir)
    brain = agy_dir / "brain"
    if not brain.is_dir():
        return
    norm_places: list[str] = []
    for p in places:
        if not p:
            continue
        norm_places.append(str(Path(p)))
        try:
            rp = str(Path(p).resolve())
            if rp not in norm_places:
                norm_places.append(rp)
        except OSError:
            pass

    summaries = _agy_read_summary_workspaces(agy_dir)
    matched_cwd: dict[str, str] = {}
    excluded_by_ws: set[str] = set()
    for cid, ws_paths in summaries.items():
        if not ws_paths:
            continue
        hit = ""
        for wp in ws_paths:
            candidates = [wp]
            try:
                rwp = str(Path(wp).resolve())
                if rwp not in candidates:
                    candidates.append(rwp)
            except OSError:
                pass
            if any(c == p or c.startswith(p + "/") for c in candidates for p in norm_places):
                hit = wp
                break
        if hit:
            matched_cwd[cid] = hit
        elif norm_places:
            excluded_by_ws.add(cid)

    candidates: list[tuple[int, float, str, Path]] = []
    try:
        entries = list(brain.iterdir())
    except OSError:
        return
    for conv_dir in entries:
        cid = conv_dir.name
        if cid in exclude or cid in excluded_by_ws or not conv_dir.is_dir():
            continue
        logs = conv_dir / ".system_generated" / "logs"
        tr_path = logs / "transcript_full.jsonl"
        if not tr_path.is_file():
            tr_path = logs / "transcript.jsonl"
            if not tr_path.is_file():
                continue
        try:
            mtime = tr_path.stat().st_mtime
        except OSError:
            continue
        if mtime < since:
            continue
        priority = 1 if cid in matched_cwd else 0
        candidates.append((priority, mtime, cid, tr_path))

    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    for _, mtime, cid, tr_path in candidates[:60]:
        blob = _agy_opening_blob(tr_path)
        if not blob:
            continue
        score = session_score(blob, raw["id"])
        if score:
            yield {
                "kind": "agy",
                "id": cid,
                "path": str(tr_path),
                "cwd": matched_cwd.get(cid, ""),
                "score": score,
                "mtime": mtime,
            }


def find_session_for(ctx: Context, task: Any, old_cwd: str = "") -> dict[str, Any] | None:
    """The session of the task's agent: the one the ledger recorded, else transcript discovery."""
    if getattr(ctx, "_legacy", False) and find_session is not _DEFAULT_FIND_SESSION:
        return find_session(task, old_cwd)
    return _find_session_impl(ctx, task, old_cwd)


def _find_session_impl(ctx: Context, task: Any, old_cwd: str = "") -> dict[str, Any] | None:
    raw = _worker_raw_task(task)
    kind = normalize_session_kind(dispatched_with(raw)[0])
    if kind and kind not in ("claude", "codex", "agy"):
        return None
    kept = raw.get("session") or {}
    kept_kind = normalize_session_kind(kept.get("kind")) if isinstance(kept, dict) else ""
    if kept_kind == "claude" and kept.get("id") and kind in ("", "claude"):
        hints = [*task_workdirs_for(ctx, raw), *([old_cwd] if old_cwd else [])]
        reader = ctx.agents.sessions_reader()
        path = reader.transcript({**kept, "kind": "claude", "hints": hints}) if reader is not None else None
        if path is None and reader is None:
            sid = kept["id"]
            c_projects = ctx.agents.claude_projects
            if (isinstance(sid, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", sid)
                    and ".." not in sid and c_projects.is_dir()):
                hits = [f / f"{sid}.jsonl" for f in c_projects.iterdir() if (f / f"{sid}.jsonl").is_file()]
                path = max(hits, key=lambda p: p.stat().st_mtime) if hits else None
        if path:
            return {"kind": "claude", "id": kept["id"], "path": str(path), "cwd": first_cwd(path)}
    if kept_kind == "agy" and kept.get("id") and kind in ("", "agy"):
        reader = ctx.agents.sessions_reader()
        path = reader.transcript({**kept, "kind": "agy"}) if reader is not None else None
        if path:
            return {"kind": "agy", "id": kept["id"], "path": str(path), "cwd": ""}
    if kept_kind == "codex" and kept.get("id") and kind in ("", "codex"):
        reader = ctx.agents.sessions_reader()
        path = reader.transcript({**kept, "kind": "codex"}) if reader is not None else None
        if path:
            _, cwd = _codex_read_meta_head(path)
            return {"kind": "codex", "id": kept["id"], "path": str(path), "cwd": cwd or first_cwd(path)}
        return None
    places = session_places_for(ctx, raw, old_cwd)
    others = claimed_sessions_for(ctx, raw)
    codex = (_unique_codex_session(list(codex_sessions_for(ctx, raw, places, others)))
             if kind in ("", "codex") else None)
    found = (list(claude_sessions_for(ctx, raw, places, others)) if kind in ("", "claude") else []) \
        + ([codex] if codex else []) \
        + (list(agy_sessions_for(ctx, raw, places, others)) if kind in ("", "agy") else [])
    found.sort(key=lambda s: (s["score"], s["mtime"]), reverse=True)
    return found[0] if found else None


def dispatched_with(task: Any) -> tuple[str, str, str]:
    """kind, model and effort the task's worker was dispatched with."""
    raw = _worker_raw_task(task)
    record = raw.get("worker")
    if isinstance(record, dict) and record.get("kind"):
        return record["kind"], record.get("model") or "", record.get("effort") or ""
    for entry in raw.get("log") or []:
        found = re.match(r"dispatched to \S+ \(([^()]*)\)$", entry.get("text") or "")
        if found:
            parts = found.group(1).split() + ["", "", ""]
            return parts[0], parts[1], parts[2]
    return raw.get("kind") or "", "", ""


def _codex_worker_binding(ctx, task, transcript, sid):
    """Verify the native thread ID against a root rollout in the session store."""
    if pm_sessions is None:
        return None
    if transcript:
        path = Path(transcript).resolve()
        if path.suffix != ".jsonl" or not path.is_relative_to(ctx.agents.codex_sessions.resolve()):
            return None
    elif pm_sessions.valid_session_id(sid):
        reader = ctx.agents.sessions_reader()
        path = reader.transcript({"kind": "codex", "id": sid}) if reader else None
        if not path:
            return None
    else:
        return None
    meta, _ = codex_opening(path, meta_only=True)
    actual = meta.get("id")
    if not pm_sessions.valid_session_id(actual) or (sid and actual != sid):
        return None
    if not isinstance(meta.get("cwd"), str) or not meta["cwd"] or not _cwd_matches_task_for(ctx, task, meta["cwd"]):
        return None
    if actual in _excluded_codex_ids(ctx, task, claimed_sessions_for(ctx, task)):
        return None
    return {"kind": "codex", "id": actual, "path": str(path)}


def remember_session_for(ctx: Context, task: Any) -> None:
    """Record a native session when it writes to its own task from its worker terminal."""
    raw = _worker_raw_task(task)
    if not ctx.pane or raw.get("pane") != ctx.pane:
        return
    kind = normalize_session_kind(dispatched_with(raw)[0])
    if kind == "codex":
        sid = ctx.env.get("CODEX_THREAD_ID")
        if not sid or valid_recorded_session(raw):
            return
        own, _ = worker_task_for_hook_for(ctx)
        if own and own["id"] == raw["id"]:
            wanted = _codex_worker_binding(ctx, raw, "", sid)
            if wanted:
                raw["session"] = wanted
    elif kind in ("", "claude"):
        sid = ctx.env.get("CLAUDE_CODE_SESSION_ID")
        if sid and not _worker_caller(ctx).pm_record_for_pane(ctx.pane):
            raw["session"] = {"kind": "claude", "id": sid}


def worker_task_for_hook_for(ctx: Context, cwd: str = "") -> tuple[dict[str, Any] | None, bool]:
    """The open task this hook process belongs to, verified strictly (never by bare pane == PANE)."""
    caller = _worker_caller(ctx)
    if not ctx.pane or caller.pm_record_for_pane(ctx.pane):
        return None, False
    if ctx.hc_terminal:
        info = ctx.hc.get_raw(ctx.hc_terminal) or {}
        labels = info.get("labels") or {}
        if labels.get("pm"):
            return None, False
        tid = str(labels.get("task") or "")
        if not tid or not re.fullmatch(r"[^/\\\s.][^/\\\s]*", tid) or ".." in tid:
            return None, False
        path = ctx.home.task(tid)
        if not path.is_file():
            return None, False
        try:
            task = json.loads(path.read_text())
        except (OSError, ValueError):
            return None, False
        if task.get("status") not in ACTIVE or task.get("pane") != ctx.pane:
            return None, False
        if not _cwd_matches_task_for(ctx, task, cwd or info.get("cwd") or ""):
            return None, False
        return task, True
    if caller.in_tui():
        live = {x.get("pane_id"): x.get("name") for x in ctx.tui.agents()}
        live_name = live.get(ctx.pane)
        if not live_name:
            return None, False
        matches = [
            t for t in Ledger(ctx).raw_tasks()
            if t.get("status") in ACTIVE and t.get("pane") == ctx.pane
            and t.get("worker_pane") == ctx.pane and t.get("agent") == live_name
            and _cwd_matches_task_for(ctx, t, cwd)
        ]
        if len(matches) != 1:
            return None, False
        return matches[0], False
    return None, False


def remember_worker_session_for(ctx: Context, transcript: str = "", session_id: str = "", cwd: str = "") -> None:
    """Record a verified worker's session on tasks/<id>.json at turn start / startup."""
    task, hc_verified = worker_task_for_hook_for(ctx, cwd)
    if not task:
        return
    dispatched_kind = normalize_session_kind(dispatched_with(task)[0])
    kind = dispatched_kind or "claude"
    if kind == "codex":
        if valid_recorded_session(task):
            return
        wanted = _codex_worker_binding(ctx, task, transcript, session_id or ctx.env.get("CODEX_THREAD_ID"))
        if not wanted:
            return
        sid = wanted["id"]
    elif kind == "claude":
        env_sid = ctx.env.get("CLAUDE_CODE_SESSION_ID", "")
        sid = session_id or env_sid
        path_in_claude = False
        if transcript:
            p = Path(transcript)
            try:
                path_in_claude = p.suffix == ".jsonl" and p.resolve().is_relative_to(ctx.agents.claude_projects.resolve())
            except (OSError, ValueError):
                path_in_claude = False
            if not sid and path_in_claude:
                sid = p.stem
        if not sid:
            return
        valid = (pm_sessions.valid_session_id(sid) if pm_sessions is not None
                 else bool(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", sid) and ".." not in sid))
        if not valid:
            return
        if not env_sid and dispatched_kind != "claude" and not path_in_claude:
            return
        wanted = {"kind": kind, "id": sid}
    else:
        return
    if sid in (task.get("prior_sessions") or []):
        return
    existing = valid_recorded_session(task)
    if existing == wanted:
        return
    if existing and (kind == "codex" or not hc_verified):
        return

    def _set_worker_session(cur: dict[str, Any] | None) -> dict[str, Any] | None:
        if cur is None:
            return None
        if (cur.get("pane") != ctx.pane or cur.get("status") not in ACTIVE
                or cur.get("session_since") != task.get("session_since")
                or (normalize_session_kind(dispatched_with(cur)[0]) not in ("", kind))
                or sid in (cur.get("prior_sessions") or [])):
            return None
        cur_existing = valid_recorded_session(cur)
        if cur_existing == wanted or (cur_existing and (kind == "codex" or not hc_verified)):
            return None
        cur["session"] = wanted
        return cur

    ctx.store.change_task(task["id"], _set_worker_session)


# --- Legacy module-level shims (Stages 1-5 compatibility) ---


def remember_pm_session(rec: dict[str, Any], transcript: str = "", session_id: str = "") -> None:
    remember_pm_session_for(Context.from_env(), rec, transcript=transcript, session_id=session_id)


def task_workdirs(task: Any) -> list[str]:
    return task_workdirs_for(Context.from_env(), task)


def pm_session_info(rec: dict[str, Any]) -> dict[str, Any] | None:
    return pm_session_info_for(Context.from_env(), rec)


def task_session_info(task: Any, sessions: Any = None, tasks: list[dict[str, Any]] | None = None) -> dict[str, Any] | None:
    return task_session_info_for(Context.from_env(), task, sessions=sessions, tasks=tasks)


def session_places(task: Any, old_cwd: str = "") -> list[str]:
    return session_places_for(Context.from_env(), task, old_cwd=old_cwd)


def codex_sessions(task: Any, places: list[str], others: frozenset[str] = frozenset()) -> Iterator[dict[str, Any]]:
    return codex_sessions_for(Context.from_env(), task, places, others)


def find_session(task: Any, old_cwd: str = "") -> dict[str, Any] | None:
    return _find_session_impl(Context.from_env(), task, old_cwd=old_cwd)


_DEFAULT_FIND_SESSION = find_session


def remember_session(task: Any) -> None:
    remember_session_for(Context.from_env(), task)


def worker_task_for_hook(cwd: str = "") -> tuple[dict[str, Any] | None, bool]:
    return worker_task_for_hook_for(Context.from_env(), cwd=cwd)


def remember_worker_session(transcript: str = "", session_id: str = "", cwd: str = "") -> None:
    remember_worker_session_for(Context.from_env(), transcript=transcript, session_id=session_id, cwd=cwd)
