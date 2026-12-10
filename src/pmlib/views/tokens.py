"""JSON read model and CLI view for `pm.py tokens`. Layer 4."""
from __future__ import annotations

import contextlib
from collections import defaultdict
import datetime
import json
import os
from pathlib import Path
import re
from typing import Any, Callable, Iterator

from ..agents.base import normalize_session_kind
from ..context import Context
from ..contracts import TOKENS_CONTRACT_VERSION
from ..errors import PmError
from ..home import project_slug
from ..ledger.ledger import Ledger
from ..ledger.task import task_number
from ..project.project import ProjectRegistry
from ..quick.store import load_all_sessions
from ..store import project_folders, registration_slug
from .tokens_cache import DEFAULT_PRICING, FALLBACK_PRICING, nonneg_float, sync_token_cache

RANGES = ("today", "7d", "30d", "all")
NO_WORKSPACE_SLUG = "__no_workspace__"
AGENT_ORDER = ("claude", "agy", "codex", "pi")
AGENT_LABELS = {
    "claude": "Claude Code",
    "agy": "Antigravity (agy)",
    "codex": "Codex CLI",
    "pi": "pi Agent",
}
TOP_MODELS_CAP = 20
TOP_TASKS_CAP = 24
_UUID_TAIL_RE = re.compile(r"([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})$", re.I)


def _norm(path: str | Path | None) -> str:
    if not path:
        return ""
    try:
        return str(Path(path).resolve())
    except OSError:
        return str(path).strip().rstrip("/") or "/"


def _fast_in_scope(norm_child: str, norm_parent: str) -> bool:
    """Prefix check on already-resolved paths (avoids repeated `Path.resolve()` syscalls)."""
    if not norm_child or not norm_parent:
        return False
    if norm_parent == "/":
        return norm_child.startswith("/")
    return norm_child == norm_parent or norm_child.startswith(norm_parent + "/")


def _pricing_for(model: str, custom_pricing: dict[str, Any] | None = None) -> dict[str, float]:
    low = (model or "").lower()
    if isinstance(custom_pricing, dict):
        for pat, rates in custom_pricing.items():
            if isinstance(pat, str) and pat and isinstance(rates, dict) and pat.lower() in low:
                return {
                    "input": nonneg_float(rates.get("input", FALLBACK_PRICING["input"])),
                    "output": nonneg_float(rates.get("output", FALLBACK_PRICING["output"])),
                    "cache_read": nonneg_float(rates.get("cache_read", FALLBACK_PRICING["cache_read"])),
                    "cache_write_5m": nonneg_float(rates.get("cache_write_5m", FALLBACK_PRICING["cache_write_5m"])),
                    "cache_write_1h": nonneg_float(rates.get("cache_write_1h", FALLBACK_PRICING["cache_write_1h"])),
                }
    for pat, rates in DEFAULT_PRICING:
        if pat in low:
            return rates
    return FALLBACK_PRICING


def estimate_weighted_tokens(
    model: str,
    *,
    input_tok: int,
    output_tok: int,
    cache_read_tok: int,
    cache_write_5m_tok: int,
    cache_write_1h_tok: int,
    custom_pricing: dict[str, Any] | None = None,
) -> int:
    """Return price-weighted effective tokens normalized to uncached input token units (1.0x input).

    Each token category is weighted by `rate / input_rate` from the model's pricing table
    (e.g. cache_read ~0.1x, output ~4x-6x, cache_write_5m ~1.25x, cache_write_1h ~2.0x).
    """
    rates = _pricing_for(model, custom_pricing)
    base = rates["input"] if rates["input"] > 0.0 else FALLBACK_PRICING["input"]
    weighted = (
        input_tok * (rates["input"] / base)
        + output_tok * (rates["output"] / base)
        + cache_read_tok * (rates["cache_read"] / base)
        + cache_write_5m_tok * (rates["cache_write_5m"] / base)
        + cache_write_1h_tok * (rates["cache_write_1h"] / base)
    )
    return int(round(max(0.0, weighted)))


def estimate_cost_and_savings(
    model: str,
    *,
    input_tok: int,
    output_tok: int,
    cache_read_tok: int,
    cache_write_5m_tok: int,
    cache_write_1h_tok: int,
    explicit_usd: float = 0.0,
    custom_pricing: dict[str, Any] | None = None,
) -> tuple[float, float]:
    """Return `(cost_usd, cache_savings_usd)` using explicit cost when present else list-rate table.

    `cache_savings_usd` is net prompt-cache savings vs uncached input pricing (cache-read discount
    minus any cache-write surcharge above standard input rate).
    """
    rates = _pricing_for(model, custom_pricing)
    read_discount = cache_read_tok * max(0.0, rates["input"] - rates["cache_read"])
    write_surcharge = (
        cache_write_5m_tok * max(0.0, rates["cache_write_5m"] - rates["input"])
        + cache_write_1h_tok * max(0.0, rates["cache_write_1h"] - rates["input"])
    )
    savings = (read_discount - write_surcharge) / 1_000_000.0
    if explicit_usd > 0.0:
        return explicit_usd, savings
    cost = (
        input_tok * rates["input"]
        + output_tok * rates["output"]
        + cache_read_tok * rates["cache_read"]
        + cache_write_5m_tok * rates["cache_write_5m"]
        + cache_write_1h_tok * rates["cache_write_1h"]
    ) / 1_000_000.0
    return cost, savings


def _extract_sid_from_path(raw_path: str) -> str:
    """Extract a canonical session/conversation ID from a transcript file path across all 4 runtimes."""
    if not raw_path:
        return ""
    p = Path(raw_path)
    stem = p.stem
    if stem in ("transcript", "transcript_full"):
        # <agy_dir>/brain/<cid>/.system_generated/logs/transcript[_full].jsonl
        parts = p.parts
        for idx, part in enumerate(parts):
            if part == "brain" and idx + 1 < len(parts):
                return parts[idx + 1]
        return ""
    m = _UUID_TAIL_RE.search(stem)
    if m:
        return m.group(1)
    if "_" in stem:
        tail = stem.rsplit("_", 1)[-1]
        if tail:
            return tail
    return stem


def _add_pm_path_and_sid(
    pinfo: dict[str, Any],
    raw_path: Any,
    *,
    agy_cids: set[str],
    all_pm_sids: set[str],
    all_pm_paths: set[str],
    is_agy: bool = False,
    auxiliary: bool = False,
) -> None:
    if not isinstance(raw_path, str) or not raw_path.strip():
        return
    rp = raw_path.strip()
    np = _norm(rp)
    paths_key = "aux_pm_paths" if auxiliary else "pm_paths"
    sids_key = "aux_pm_sids" if auxiliary else "pm_sids"
    if np:
        pinfo[paths_key].add(np)
        all_pm_paths.add(np)
        if np != rp:
            pinfo[paths_key].add(rp)
    sid = _extract_sid_from_path(rp)
    if sid:
        pinfo[sids_key].add(sid)
        all_pm_sids.add(sid)
        if is_agy or "/antigravity-cli/" in rp or Path(rp).stem in ("transcript", "transcript_full"):
            agy_cids.add(sid)


def _add_pm_sid(
    pinfo: dict[str, Any],
    raw_sid: Any,
    *,
    agy_cids: set[str],
    all_pm_sids: set[str],
    is_agy: bool = False,
    auxiliary: bool = False,
    expected_kind: str = "",
) -> None:
    if not isinstance(raw_sid, str) or not raw_sid.strip():
        return
    sid = raw_sid.strip()
    sids_key = "aux_pm_sids" if auxiliary else "pm_sids"
    pinfo[sids_key].add(sid)
    all_pm_sids.add(sid)
    if auxiliary and expected_kind:
        pinfo["aux_pm_sid_kinds"][sid] = expected_kind
    if is_agy:
        agy_cids.add(sid)


def _parse_ts(raw: Any) -> float:
    if isinstance(raw, (int, float)):
        return float(raw)
    if not isinstance(raw, str):
        return 0.0
    text = raw.strip()
    if not text:
        return 0.0
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.datetime.fromisoformat(text)
    except ValueError:
        return 0.0
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=datetime.timezone.utc)
    return dt.timestamp()


def _no_workspace_label(ctx: Context | None) -> str:
    if ctx is not None and ctx.config is not None:
        return ctx.config.tr("No Workspace", "无工作区")
    return "No Workspace"


def _quick_session_id_from_cwd(cwd: str, quick_root: str) -> str:
    if not cwd or not quick_root or not _fast_in_scope(cwd, quick_root):
        return ""
    rel = cwd[len(quick_root):].lstrip("/")
    if not rel:
        return ""
    head = rel.split("/", 1)[0]
    return head if head.startswith("q-") else ""


def _load_json_dict(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _make_norm_memo() -> Callable[[Any], str]:
    cache: dict[str, str] = {}

    def _norm_c(raw: Any) -> str:
        if not raw:
            return ""
        s = str(raw)
        hit = cache.get(s)
        if hit is None:
            hit = cache[s] = _norm(s)
        return hit

    return _norm_c


def _walk_parent_paths(cwd: str) -> Iterator[str]:
    cur = cwd
    while cur:
        yield cur
        head, sep, _ = cur.rpartition("/")
        if not sep:
            break
        cur = head if head else ("/" if cur != "/" else "")


def _build_project_index(
    ctx: Context,
    regs: list[dict[str, Any]],
    tasks: list[dict[str, Any]],
    quick_sessions: list[dict[str, Any]] | None = None,
) -> tuple[
    dict[str, dict[str, Any]],
    list[str],
    list[str],
    set[str],
    set[str],
    set[str],
    dict[str, Any],
]:
    """Build per-slug project metadata, equal-folder scopes, worktree homes, PM/agy ids, and QuickSession index."""
    projects: dict[str, dict[str, Any]] = {}
    scopes, scopes_seen = [], set()
    wt_homes, wt_seen = [], set()
    agy_cids: set[str] = set()
    all_pm_sids: set[str] = set()
    all_pm_paths: set[str] = set()
    repo_to_slugs: dict[str, list[str]] = defaultdict(list)
    promoted_quick_cwds: dict[str, str] = {}
    _norm_c = _make_norm_memo()
    wt_home_cache: dict[str, tuple[str, str]] = {}

    def _add_unique(lst: list[str], seen: set[str], val: str) -> None:
        if val and val not in seen:
            seen.add(val)
            lst.append(val)

    def _add_scope_and_wt(*vals: str) -> None:
        for v in vals:
            if v:
                _add_unique(scopes, scopes_seen, v)
                _add_unique(wt_homes, wt_seen, v)

    def _reg_pm(pinfo: dict[str, Any], *, sid: Any = None, path: Any = None, is_agy: bool = False,
                auxiliary: bool = False, expected_kind: str = "") -> None:
        if sid:
            _add_pm_sid(pinfo, sid, agy_cids=agy_cids, all_pm_sids=all_pm_sids,
                        is_agy=is_agy, auxiliary=auxiliary, expected_kind=expected_kind)
        if path:
            _add_pm_path_and_sid(pinfo, path, agy_cids=agy_cids, all_pm_sids=all_pm_sids,
                                 all_pm_paths=all_pm_paths, is_agy=is_agy, auxiliary=auxiliary)

    def _reg_sess_dict(pinfo: dict[str, Any], obj: Any, *, fallback_agy: bool) -> None:
        if not isinstance(obj, dict):
            return
        is_agy = normalize_session_kind(obj.get("kind")) == "agy" or fallback_agy
        _reg_pm(pinfo, sid=obj.get("id"), path=obj.get("path"), is_agy=is_agy)
        if obj.get("transcript") and obj.get("transcript") != obj.get("path"):
            _reg_pm(pinfo, path=obj.get("transcript"), is_agy=is_agy)

    def _add_root(pinfo: dict[str, Any], raw_path: str, *, include_wt: bool = True) -> None:
        raw_s = str(raw_path or "").strip()
        if not raw_s:
            return
        norm_p = _norm_c(raw_s)
        _add_unique(scopes, scopes_seen, norm_p)
        _add_unique(scopes, scopes_seen, raw_s)
        if norm_p and norm_p not in pinfo["roots"]:
            pinfo["roots"].append(norm_p)
        if include_wt:
            if norm_p and norm_p not in pinfo["repo_roots"]:
                pinfo["repo_roots"].append(norm_p)
            slug_key = pinfo["slug"]
            if norm_p and slug_key not in repo_to_slugs[norm_p]:
                repo_to_slugs[norm_p].append(slug_key)
            key = norm_p or raw_s
            wt_pair = wt_home_cache.get(key)
            if wt_pair is None:
                wt_pair = wt_home_cache[key] = (_norm_c(ctx.git.worktree_home(key)), str(ctx.git.worktree_home(raw_s)))
            wt, raw_wt = wt_pair
            _add_scope_and_wt(wt, raw_wt)
            if wt and wt not in pinfo["wt_homes"]:
                pinfo["wt_homes"].append(wt)
            if wt and not pinfo["wt_home"]:
                pinfo["wt_home"] = wt

    def _ensure_project(
        slug: str, repo: str, *, pm_name: str, project_name: str, archived: bool,
        raw_repo: str, folders: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        norm_repo = _norm_c(repo) if repo else ""
        pinfo = projects.get(slug)
        if pinfo is None:
            pinfo = projects[slug] = {
                "slug": slug, "pm_name": pm_name, "project": project_name, "repo": norm_repo,
                "wt_home": "", "roots": [], "repo_roots": [], "wt_homes": [], "archived": archived,
                "last_active_ts": 0.0, "pm_sids": set(), "pm_paths": set(),
                "aux_pm_sids": set(), "aux_pm_paths": set(), "aux_pm_sid_kinds": {},
            }
        if norm_repo and not pinfo["repo"]:
            pinfo["repo"] = norm_repo
        if raw_repo or norm_repo:
            _add_root(pinfo, raw_repo or norm_repo, include_wt=True)
        for f in folders or ():
            _add_root(pinfo, str(f.get("path") or ""), include_wt=True)
        if not (folders or raw_repo or norm_repo):
            _add_root(pinfo, str(ctx.home.project(slug).root), include_wt=False)
        return pinfo

    for rec in regs:
        slug = registration_slug(rec)
        folders = project_folders(rec)
        raw_repo = str(rec.get("repo") or (folders[0]["path"] if folders else "") or "")
        repo = _norm_c(raw_repo) if raw_repo else ""
        if not slug and not repo:
            continue
        slug = slug or project_slug(repo)
        pinfo = _ensure_project(
            slug, repo, pm_name=str(rec.get("name") or f"pm-{slug}"),
            project_name=str(rec.get("display_name") or rec.get("space_name") or rec.get("project") or slug),
            archived=bool(rec.get("archived")), raw_repo=raw_repo, folders=folders,
        )
        pinfo["last_active_ts"] = max(
            pinfo["last_active_ts"], *(_parse_ts(rec.get(k)) for k in ("updated", "rotated_at", "started_at", "created"))
        )
        rec_is_agy = normalize_session_kind(rec.get("agent")) == "agy"
        _reg_sess_dict(pinfo, rec.get("agent_session"), fallback_agy=rec_is_agy)

        for old_sid in rec.get("retired_sessions") or []:
            if isinstance(old_sid, str):
                _reg_pm(pinfo, sid=old_sid, is_agy=rec_is_agy)
            elif isinstance(old_sid, dict):
                _reg_sess_dict(pinfo, old_sid, fallback_agy=False)

        prev = rec.get("previous")
        if isinstance(prev, dict):
            prev_agy = normalize_session_kind(prev.get("agent")) == "agy"
            _reg_pm(pinfo, path=prev.get("transcript"), is_agy=prev_agy)
            _reg_sess_dict(pinfo, prev.get("agent_session"), fallback_agy=prev_agy)

        ep = rec.get("endpoint")
        if isinstance(ep, dict):
            _reg_pm(pinfo, sid=ep.get("session_id"), is_agy=normalize_session_kind(ep.get("agent_kind")) == "agy")

        proj_files = ctx.home.project(slug)
        with contextlib.suppress(OSError):
            pinfo["last_active_ts"] = max(pinfo["last_active_ts"], float(proj_files.conversation.stat().st_mtime))

        # 1. agy-transcript.json
        data = _load_json_dict(proj_files.agy_transcript)
        if data is not None:
            for key in ("cid", "conversation_id"):
                _reg_pm(pinfo, sid=data.get(key), is_agy=True)
            if isinstance(data.get("session"), dict):
                _reg_pm(pinfo, sid=data["session"].get("id"), is_agy=True)
            for r_cid in data.get("retired") or []:
                _reg_pm(pinfo, sid=r_cid, is_agy=True)
            if isinstance(data.get("cursors"), dict):
                for c_cid, c_meta in data["cursors"].items():
                    _reg_pm(pinfo, sid=c_cid, path=(c_meta.get("path") if isinstance(c_meta, dict) else None), is_agy=True)

        # 2. taken-in.json (auxiliary)
        ti_data = _load_json_dict(proj_files.taken_in)
        if ti_data is not None and isinstance(ti_data.get("files"), dict):
            for tpath in ti_data["files"]:
                _reg_pm(pinfo, path=tpath, auxiliary=True)

        # 3. pm-turn.json (auxiliary; constrained by agent_kind when present)
        pt_data = _load_json_dict(proj_files.root / "pm-turn.json")
        pt_sess = pt_data.get("session") if pt_data is not None else None
        if isinstance(pt_sess, dict):
            norm_kind = normalize_session_kind(pt_sess.get("agent_kind"))
            pt_kind = norm_kind if norm_kind in AGENT_ORDER else ""
            _reg_pm(pinfo, sid=pt_sess.get("session_id"), is_agy=(pt_kind == "agy"), auxiliary=True, expected_kind=pt_kind)

        # 4. seat.json (defensive: pick up session_id / --resume sid)
        s_data = _load_json_dict(proj_files.root / "seat.json")
        if s_data is not None:
            s_agy = normalize_session_kind(s_data.get("kind")) == "agy"
            _reg_pm(pinfo, sid=s_data.get("session_id") or s_data.get("sid"), is_agy=s_agy)
            s_argv = s_data.get("argv")
            if isinstance(s_argv, list):
                for i, tok in enumerate(s_argv):
                    if tok in ("--resume", "-r") and i + 1 < len(s_argv) and isinstance(s_argv[i + 1], str):
                        cand = s_argv[i + 1].strip()
                        if cand and not cand.startswith("-"):
                            _reg_pm(pinfo, sid=cand, is_agy=s_agy)

        for pq in rec.get("promoted_from_quick") or []:
            if not isinstance(pq, dict):
                continue
            pq_cwd_raw = str(pq.get("cwd") or "").strip()
            if pq_cwd_raw:
                pq_cwd_norm = _norm_c(pq_cwd_raw)
                _add_scope_and_wt(pq_cwd_norm, pq_cwd_raw)
                if pq_cwd_norm:
                    promoted_quick_cwds[pq_cwd_norm] = slug

    for t in tasks:
        if not isinstance(t, dict):
            continue
        t_slug = str(t.get("project_slug") or "").strip()
        repo = _norm_c(t.get("repo"))
        owners = repo_to_slugs.get(repo, []) if repo else []
        slug = t_slug or (owners[0] if len(owners) == 1 else (project_slug(repo) if repo else ""))
        if slug:
            pinfo = _ensure_project(
                slug, repo, pm_name=f"pm-{slug}", project_name=str(t.get("project") or slug),
                archived=False, raw_repo=str(t.get("repo") or ""),
            )
            pinfo["last_active_ts"] = max(pinfo["last_active_ts"], _parse_ts(t.get("updated")), _parse_ts(t.get("created")))
        for pkey in ("worktree", "in_place"):
            raw_wp = str(t.get(pkey) or "")
            if raw_wp:
                _add_unique(scopes, scopes_seen, _norm_c(raw_wp))
                _add_unique(scopes, scopes_seen, raw_wp)
        sess = t.get("session")
        if isinstance(sess, dict) and normalize_session_kind(sess.get("kind")) == "agy" and sess.get("id"):
            agy_cids.add(str(sess["id"]))

    qs_list = load_all_sessions(ctx.home) if quick_sessions is None else quick_sessions
    quick_root_raw = str(ctx.home.quick)
    quick_root_norm = _norm_c(quick_root_raw)
    if qs_list or ctx.home.quick.is_dir():
        _add_scope_and_wt(quick_root_norm, quick_root_raw)

    sid_to_quick: dict[str, dict[str, Any]] = {}
    path_to_quick: dict[str, dict[str, Any]] = {}
    cwd_to_quick: dict[str, dict[str, Any]] = {}
    unpromoted_count = 0

    def _register_qs_session(qs: dict[str, Any], item: Any, is_qs_agy: bool) -> tuple[str, str]:
        if isinstance(item, str):
            sid = item.strip()
            if sid and is_qs_agy:
                agy_cids.add(sid)
            return sid, ""
        if not isinstance(item, dict):
            return "", ""
        qs_kind = normalize_session_kind(qs.get("kind"))
        item_kind = normalize_session_kind(item.get("kind"))
        if qs_kind and item_kind and item_kind != qs_kind:
            return "", ""
        sid = str(item.get("id") or "").strip()
        raw_p = str(item.get("path") or "").strip()
        if not sid and raw_p:
            sid = _extract_sid_from_path(raw_p)
        if sid and (item_kind == "agy" or is_qs_agy or "/antigravity-cli/" in raw_p or Path(raw_p).stem in ("transcript", "transcript_full")):
            agy_cids.add(sid)
        return sid, raw_p

    for qs in qs_list:
        if not isinstance(qs, dict):
            continue
        q_cwd_raw = str(qs.get("cwd") or "").strip()
        q_cwd_norm = _norm_c(q_cwd_raw) if q_cwd_raw else ""
        _add_scope_and_wt(q_cwd_norm, q_cwd_raw)
        is_qs_agy = normalize_session_kind(qs.get("kind")) == "agy"
        promo_slug = str(qs.get("promoted_to") or "").strip()
        qs_items = [qs.get("agent_session"), *(qs.get("prior_sessions") or [])]
        if promo_slug and promo_slug in projects:
            pinfo = projects[promo_slug]
            if q_cwd_norm:
                promoted_quick_cwds[q_cwd_norm] = promo_slug
            for sess_item in qs_items:
                sid, raw_p = _register_qs_session(qs, sess_item, is_qs_agy)
                is_item_agy = (isinstance(sess_item, dict) and normalize_session_kind(sess_item.get("kind")) == "agy") or is_qs_agy
                _reg_pm(pinfo, sid=sid, path=raw_p, is_agy=is_item_agy)
            continue

        if str(qs.get("project_slug") or "").strip() not in projects:
            unpromoted_count += 1
        if q_cwd_norm:
            cwd_to_quick[q_cwd_norm] = qs
        for sess_item in qs_items:
            sid, raw_p = _register_qs_session(qs, sess_item, is_qs_agy)
            if sid and sid not in all_pm_sids:
                sid_to_quick[sid] = qs
            if raw_p:
                for pkey in (_norm_c(raw_p), raw_p):
                    if pkey and pkey not in all_pm_paths:
                        path_to_quick[pkey] = qs

    quick_meta = {
        "root": quick_root_norm, "label": _no_workspace_label(ctx), "has_unpromoted": unpromoted_count > 0,
        "sid_to_quick": sid_to_quick, "path_to_quick": path_to_quick,
        "cwd_to_quick": cwd_to_quick, "promoted_quick_cwds": promoted_quick_cwds,
    }
    return projects, list(dict.fromkeys(scopes)), list(dict.fromkeys(wt_homes)), agy_cids, all_pm_sids, all_pm_paths, quick_meta


def _make_attr(
    agent: str, slug: str, pm_name: str, project: str, task_id: str,
    task_num: int, task_title: str, task_status: str, role: str, is_review: bool = False,
) -> dict[str, Any]:
    return {
        "agent": agent, "slug": slug, "pm_name": pm_name, "project": project,
        "task_id": task_id, "task_num": task_num, "task_title": task_title,
        "task_status": task_status, "role": role, "is_review": is_review,
    }


def _attribute_files(
    files_rows: list[dict[str, Any]],
    projects: dict[str, dict[str, Any]],
    tasks: list[dict[str, Any]],
    quick_meta: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Attribute each transcript file to `{slug, pm_name, project, task_id, task_num, task_title, task_status, role, is_review}`."""
    by_id: dict[str, dict[str, Any]] = {
        t["id"]: t for t in tasks if isinstance(t, dict) and isinstance(t.get("id"), str) and t["id"]
    }
    sid_to_pm: dict[str, dict[str, Any]] = {}
    path_to_pm: dict[str, dict[str, Any]] = {}
    aux_sid_to_pm: dict[str, dict[str, Any]] = {}
    aux_path_to_pm: dict[str, dict[str, Any]] = {}
    aux_sid_kind: dict[str, str] = {}
    repo_set: set[str] = set()
    wt_home_set: set[str] = set()
    repo_owners: dict[str, list[str]] = defaultdict(list)

    for pinfo in projects.values():
        for rr in (*(pinfo.get("repo_roots") or ()), pinfo["repo"]):
            if rr:
                repo_set.add(rr)
                if pinfo["slug"] not in repo_owners[rr]:
                    repo_owners[rr].append(pinfo["slug"])
        for wh in (*(pinfo.get("wt_homes") or ()), pinfo["wt_home"]):
            if wh:
                wt_home_set.add(wh)
        for sid in pinfo["pm_sids"]:
            sid_to_pm[sid] = pinfo
        for pm_p in pinfo.get("pm_paths") or ():
            path_to_pm[pm_p] = pinfo
        for sid in pinfo.get("aux_pm_sids") or ():
            aux_sid_to_pm[sid] = pinfo
        for pm_p in pinfo.get("aux_pm_paths") or ():
            aux_path_to_pm[pm_p] = pinfo
        for sid, kind in (pinfo.get("aux_pm_sid_kinds") or {}).items():
            if kind:
                aux_sid_kind[sid] = kind

    unambiguous_repo_owner = {rr: owners[0] for rr, owners in repo_owners.items() if len(owners) == 1}
    _norm_cached = _make_norm_memo()

    sid_to_task: dict[str, dict[str, Any]] = {}
    workdir_by_path: dict[str, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    wd_seq = 0
    for t in tasks:
        if not isinstance(t, dict) or not t.get("id"):
            continue
        sess = t.get("session")
        if isinstance(sess, dict) and isinstance(sess.get("id"), str) and sess["id"] and sess["id"] not in sid_to_pm:
            sid_to_task[sess["id"]] = t
        for old_sid in t.get("prior_sessions") or []:
            if isinstance(old_sid, str) and old_sid and old_sid not in sid_to_task and old_sid not in sid_to_pm:
                sid_to_task[old_sid] = t
        for pkey in ("worktree", "in_place"):
            wp = _norm_cached(t.get(pkey))
            if wp and wp not in repo_set:
                workdir_by_path[wp].append((wd_seq, t))
                wd_seq += 1

    def _pm_attr(pinfo: dict[str, Any], agent: str) -> dict[str, Any]:
        return _make_attr(agent, pinfo["slug"], pinfo["pm_name"], pinfo["project"],
                          f"pm:{pinfo['slug']}", 0, f"{pinfo['project']} · PM", "pm", "pm")

    def _project_for_cwd(cwd: str) -> dict[str, Any] | None:
        if not cwd:
            return None
        best_rank: tuple[int, int, float, str] | None = None
        best_pinfo: dict[str, Any] | None = None
        for pinfo in projects.values():
            candidates = list(dict.fromkeys([*(pinfo.get("roots") or ()), *(pinfo.get("wt_homes") or ())])) or [
                r for r in (pinfo["repo"], pinfo["wt_home"]) if r
            ]
            for root in candidates:
                if root and _fast_in_scope(cwd, root):
                    rank = (-len(root), 1 if pinfo["archived"] else 0, -float(pinfo.get("last_active_ts") or 0.0), str(pinfo["slug"]))
                    if best_rank is None or rank < best_rank:
                        best_rank, best_pinfo = rank, pinfo
        return best_pinfo

    def _task_attr(t: dict[str, Any], role: str, agent: str) -> dict[str, Any]:
        rev_of = t.get("review_of")
        is_review = bool(rev_of and rev_of in by_id)
        parent_t = by_id[rev_of] if is_review else t
        explicit_slug = str(parent_t.get("project_slug") or t.get("project_slug") or "").strip()
        repo = _norm_cached(parent_t.get("repo") or t.get("repo"))
        if explicit_slug:
            slug = explicit_slug
        elif repo and repo in unambiguous_repo_owner:
            slug = unambiguous_repo_owner[repo]
        elif repo:
            matched_p = _project_for_cwd(repo)
            slug = matched_p["slug"] if matched_p is not None else project_slug(repo)
        else:
            slug = ""
        pinfo = projects.get(slug)
        return _make_attr(
            agent, slug, pinfo["pm_name"] if pinfo else (f"pm-{slug}" if slug else ""),
            pinfo["project"] if pinfo else str(parent_t.get("project") or slug),
            parent_t["id"], task_number(parent_t) or 0, str(parent_t.get("title") or parent_t["id"]),
            str(parent_t.get("status") or ""), "review" if is_review else (role or "worker"), is_review,
        )

    def _workdir_hits(cwd: str) -> list[dict[str, Any]]:
        if not cwd or not workdir_by_path:
            return []
        hits = [item for cur in _walk_parent_paths(cwd) for item in workdir_by_path.get(cur, ())]
        if len(hits) > 1:
            hits.sort(key=lambda item: item[0])
        return [t for _, t in hits]

    in_wt_cache: dict[str, bool] = {}

    def _in_any_worktree(cwd: str) -> bool:
        if not cwd:
            return False
        hit = in_wt_cache.get(cwd)
        if hit is not None:
            return hit
        res = any(_fast_in_scope(cwd, wh) for wh in wt_home_set) or (
            bool(workdir_by_path) and any(cur in workdir_by_path for cur in _walk_parent_paths(cwd))
        )
        in_wt_cache[cwd] = res
        return res

    def _fallback_attr(pinfo: dict[str, Any], agent: str, role: str) -> dict[str, Any]:
        if role == "pm":
            return _pm_attr(pinfo, agent)
        clean_role = "session" if role == "codex_exec" else (role or "session")
        return _make_attr(agent, pinfo["slug"], pinfo["pm_name"], pinfo["project"],
                          f"other:{pinfo['slug']}", 0, f"{pinfo['project']} · Ad-hoc", "adhoc", clean_role)

    qm = quick_meta or {}
    q_root = str(qm.get("root") or "")
    q_label = str(qm.get("label") or "No Workspace")
    sid_to_quick: dict[str, dict[str, Any]] = qm.get("sid_to_quick") or {}
    path_to_quick: dict[str, dict[str, Any]] = qm.get("path_to_quick") or {}
    cwd_to_quick: dict[str, dict[str, Any]] = qm.get("cwd_to_quick") or {}
    promoted_quick_cwds: dict[str, str] = qm.get("promoted_quick_cwds") or {}

    def _quick_attr(qs: dict[str, Any] | None, agent: str, cwd: str) -> dict[str, Any]:
        linked_pinfo: dict[str, Any] | None = None
        if qs is not None:
            qid, qtitle, qstatus = str(qs.get("id") or ""), str(qs.get("title") or qs.get("id") or ""), str(qs.get("status") or "idle")
            linked_slug = str(qs.get("project_slug") or "").strip()
            linked_pinfo = projects.get(linked_slug) if linked_slug else None
        else:
            qid = _quick_session_id_from_cwd(cwd, q_root) or "quick:orphaned"
            qtitle, qstatus = qid, "idle"
        if linked_pinfo is not None:
            return _make_attr(agent, linked_pinfo["slug"], linked_pinfo["pm_name"], linked_pinfo["project"], qid, 0, qtitle, qstatus, "quick")
        return _make_attr(agent, NO_WORKSPACE_SLUG, NO_WORKSPACE_SLUG, q_label, qid, 0, qtitle, qstatus, "quick")

    out: dict[str, dict[str, Any]] = {}
    sid_to_attr: dict[str, dict[str, Any]] = {}
    deferred: list[tuple[dict[str, Any], str]] = []
    non_pm_roles = frozenset({"worker", "helper", "reviewer", "codex_exec"})

    def _record(p_str: str, sid: str, attr: dict[str, Any]) -> None:
        out[p_str] = attr
        if sid:
            sid_to_attr[sid] = attr

    def _resolve_direct(f: dict[str, Any], cwd: str) -> dict[str, Any] | None:
        p_str, agent, sid, parent_sid, role, hint = f["path"], f["agent"], f["sid"], f["parent_sid"], f["opening_role"], f["opening_task_hint"]
        norm_p = _norm_cached(p_str)
        in_wt = _in_any_worktree(cwd)
        pm_eligible = (role not in non_pm_roles) and not in_wt

        if pm_eligible:
            matched_pm = path_to_pm.get(norm_p) or path_to_pm.get(p_str) or sid_to_pm.get(sid) or (sid_to_pm.get(parent_sid) if parent_sid else None)
            if matched_pm is not None:
                return _pm_attr(matched_pm, agent)

        matched_task = sid_to_task.get(sid) or (sid_to_task.get(parent_sid) if parent_sid else None)
        if matched_task is not None:
            return _task_attr(matched_task, role, agent)

        if pm_eligible:
            expected_kind = aux_sid_kind.get(sid, "")
            aux_pm = (aux_path_to_pm.get(norm_p) or aux_path_to_pm.get(p_str)) if not (expected_kind and expected_kind != agent) else None
            if aux_pm is None:
                for cand_sid in (sid, parent_sid):
                    cand_p = aux_sid_to_pm.get(cand_sid) if cand_sid else None
                    if cand_p is not None and not (aux_sid_kind.get(cand_sid, "") not in ("", agent)):
                        aux_pm = cand_p
                        break
            if aux_pm is not None:
                return _pm_attr(aux_pm, agent)

        if cwd and promoted_quick_cwds:
            for pq_cwd, p_slug in promoted_quick_cwds.items():
                if _fast_in_scope(cwd, pq_cwd) and p_slug in projects:
                    return _fallback_attr(projects[p_slug], agent, role or "session")

        matched_qs = path_to_quick.get(norm_p) or path_to_quick.get(p_str) or sid_to_quick.get(sid) or (sid_to_quick.get(parent_sid) if parent_sid else None)
        if matched_qs is None and cwd and role != "pm":
            matched_qs = next((qs_obj for q_cwd, qs_obj in cwd_to_quick.items() if _fast_in_scope(cwd, q_cwd)), None)
        if matched_qs is not None or (cwd and q_root and role != "pm" and _fast_in_scope(cwd, q_root)):
            return _quick_attr(matched_qs, agent, cwd)

        if role == "pm" and not in_wt:
            pinfo = _project_for_cwd(cwd)
            if pinfo is not None:
                return _pm_attr(pinfo, agent)

        if role != "pm" and hint and hint in by_id:
            return _task_attr(by_id[hint], role, agent)

        if cwd and role != "pm":
            wt_hits = _workdir_hits(cwd)
            if wt_hits:
                if role == "reviewer":
                    rev_hits = [t for t in wt_hits if t.get("review_of")]
                    if rev_hits:
                        return _task_attr(rev_hits[0], "reviewer", agent)
                non_rev = [t for t in wt_hits if not t.get("review_of")]
                return _task_attr(non_rev[-1] if non_rev else wt_hits[-1], role, agent)
        return None

    for f in files_rows:
        cwd = _norm_cached(f["cwd"])
        attr = _resolve_direct(f, cwd)
        if attr is not None:
            _record(f["path"], f["sid"], attr)
        elif f["parent_sid"]:
            deferred.append((f, cwd))
        else:
            pinfo = _project_for_cwd(cwd)
            if pinfo is not None:
                role = f["opening_role"]
                _record(f["path"], f["sid"], _fallback_attr(pinfo, f["agent"], role if not _in_any_worktree(cwd) else ("worker" if role == "pm" else role)))

    for f, cwd in deferred:
        parent_attr = sid_to_attr.get(f["parent_sid"])
        if parent_attr is not None:
            _record(f["path"], f["sid"], {**parent_attr, "agent": f["agent"]})
        else:
            pinfo = _project_for_cwd(cwd)
            if pinfo is not None:
                role = f["opening_role"]
                _record(f["path"], f["sid"], _fallback_attr(pinfo, f["agent"], role if not _in_any_worktree(cwd) else ("worker" if role == "pm" else role)))
    return out


def _empty_agent_map() -> dict[str, int]:
    return {a: 0 for a in AGENT_ORDER}


def _empty_agent_float_map() -> dict[str, float]:
    return {a: 0.0 for a in AGENT_ORDER}


def _bucket_defs(range_name: str, now_dt: datetime.datetime, min_hour_epoch: int) -> tuple[
    int, str, list[tuple[str, str, int, int]]
]:
    """Return `(start_epoch, mode, [(key, label, start_ep, end_ep), ...])` in local time."""
    local_tz = now_dt.astimezone().tzinfo
    today_start = now_dt.replace(hour=0, minute=0, second=0, microsecond=0, tzinfo=local_tz)
    today_ep = int(today_start.timestamp())

    if range_name == "today":
        defs = []
        for h in range(24):
            s = today_ep + h * 3600
            defs.append((f"{h:02d}:00", f"{h:02d}:00", s, s + 3600))
        return today_ep, "hour", defs

    if range_name in ("7d", "30d"):
        days = 7 if range_name == "7d" else 30
        start_dt = today_start - datetime.timedelta(days=days - 1)
        defs = []
        for i in range(days):
            d = start_dt + datetime.timedelta(days=i)
            s = int(d.timestamp())
            e = int((d + datetime.timedelta(days=1)).timestamp())
            lbl = d.strftime("%m-%d")
            defs.append((d.strftime("%Y-%m-%d"), lbl, s, e))
        return int(start_dt.timestamp()), "day", defs

    # 'all'
    if min_hour_epoch > 0:
        min_dt = datetime.datetime.fromtimestamp(min_hour_epoch, tz=local_tz).replace(
            hour=0, minute=0, second=0, microsecond=0
        )
    else:
        min_dt = today_start - datetime.timedelta(days=6)
    span_days = max(1, (today_start.date() - min_dt.date()).days + 1)
    if span_days <= 45:
        defs = []
        for i in range(span_days):
            d = min_dt + datetime.timedelta(days=i)
            s = int(d.timestamp())
            e = int((d + datetime.timedelta(days=1)).timestamp())
            defs.append((d.strftime("%Y-%m-%d"), d.strftime("%m-%d"), s, e))
        return int(min_dt.timestamp()), "day", defs

    # Weekly buckets for long histories (> 45 days)
    defs = []
    cur = min_dt
    while cur <= today_start:
        nxt = min(cur + datetime.timedelta(days=7), today_start + datetime.timedelta(days=1))
        defs.append((cur.strftime("%Y-%m-%d"), cur.strftime("%m-%d"), int(cur.timestamp()), int(nxt.timestamp())))
        cur = nxt
    return int(min_dt.timestamp()), "week", defs


_ROLE_PRIORITY = {"pm": 5, "worker": 4, "helper": 3, "quick": 3, "review": 2, "reviewer": 2, "subagent": 1, "session": 0, "": 0}


def _new_tok_acc(**extra: Any) -> dict[str, Any]:
    return {
        "requests": 0, "errors": 0, "total_tokens": 0, "weighted_tokens": 0,
        "input_tokens": 0, "output_tokens": 0, "cache_read_tokens": 0, "cache_write_tokens": 0,
        "cost_usd": 0.0, "cache_savings_usd": 0.0, **extra,
    }


def _add_tok_acc(
    acc: dict[str, Any], calls: int, errs: int, tok_sum: int, w_tok: int,
    in_tok: int, out_tok: int, cr_tok: int, cw_tok: int, cost: float, save: float,
) -> None:
    acc["requests"] += calls
    acc["errors"] += errs
    acc["total_tokens"] += tok_sum
    acc["weighted_tokens"] += w_tok
    acc["input_tokens"] += in_tok
    acc["output_tokens"] += out_tok
    acc["cache_read_tokens"] += cr_tok
    acc["cache_write_tokens"] += cw_tok
    acc["cost_usd"] += cost
    acc["cache_savings_usd"] += save


def _add_pm_sub(acc: dict[str, Any], tok_sum: int, w_tok: int, cost: float, calls: int, path: str | None = None) -> None:
    acc["pm_tokens"] += tok_sum
    acc["pm_weighted_tokens"] += w_tok
    acc["pm_cost_usd"] += cost
    acc["pm_requests"] += calls
    if path is not None:
        acc["pm_sessions"].add(path)


def _acc_prompt(acc: dict[str, Any]) -> int:
    return acc["input_tokens"] + acc["cache_read_tokens"] + acc["cache_write_tokens"]


def _acc_hit_rate(acc: dict[str, Any]) -> float:
    p = _acc_prompt(acc)
    return round(acc["cache_read_tokens"] / p, 4) if p > 0 else 0.0


def _build_slice(
    rows: list[dict[str, Any]],
    *,
    range_name: str,
    now_dt: datetime.datetime,
    custom_pricing: dict[str, Any] | None,
) -> dict[str, Any]:
    min_ep = min((r["hour_epoch"] for r in rows if r["hour_epoch"] > 0), default=0)
    start_ep, bucket_mode, bdefs = _bucket_defs(range_name, now_dt, min_ep)
    filtered = [r for r in rows if r["hour_epoch"] >= start_ep]

    tot = _new_tok_acc(sessions=set(), tasks=set())
    pm = _new_tok_acc(sessions=set(), agents=set(), models=set())
    agent_prompt = _empty_agent_map()
    agent_cr = _empty_agent_map()
    pm_by_agent: dict[str, dict[str, Any]] = {}

    buckets_data: list[dict[str, Any]] = [
        {
            "key": k, "label": lbl, "start_epoch": s, "end_epoch": e,
            "total_tokens": 0, "weighted_tokens": 0, "cost_usd": 0.0, "estimated_cost_usd": 0.0,
            "requests": 0, "errors": 0,
            "by_agent_tokens": _empty_agent_map(), "by_agent_cost": _empty_agent_float_map(),
            "by_agent_requests": _empty_agent_map(), "advisor_tokens": 0, "advisor_cost": 0.0,
        }
        for k, lbl, s, e in bdefs
    ]
    model_agg: dict[tuple[str, str, bool], dict[str, Any]] = {}
    task_agg: dict[str, dict[str, Any]] = {}
    agent_agg: dict[str, dict[str, Any]] = {
        a: _new_tok_acc(
            agent=a, label=AGENT_LABELS[a], sessions=set(), tasks=set(),
            cache_write_available=(a != "agy"), pm_tokens=0, pm_weighted_tokens=0,
            pm_cost_usd=0.0, pm_requests=0, pm_sessions=set(),
        )
        for a in AGENT_ORDER
    }

    for r in filtered:
        agent, model, is_adv = r["agent"], r["model"], r["is_advisor"]
        calls, errs = r["calls"], r["errors"]
        in_tok, out_tok, cr_tok = r["input_tok"], r["output_tok"], r["cache_read_tok"]
        cw5, cw1 = r["cache_write_5m_tok"], r["cache_write_1h_tok"]
        cw_tok = cw5 + cw1
        tok_sum = in_tok + out_tok + cr_tok + cw_tok
        tid = r["task_id"] or f"other:{r['slug']}"
        is_pm_row = r["role"] == "pm" or tid.startswith("pm:")
        is_real_task = bool(tid and not tid.startswith(("pm:", "other:")))

        cost, save = estimate_cost_and_savings(
            model, input_tok=in_tok, output_tok=out_tok, cache_read_tok=cr_tok,
            cache_write_5m_tok=cw5, cache_write_1h_tok=cw1,
            explicit_usd=r["explicit_usd"], custom_pricing=custom_pricing,
        )
        w_tok = estimate_weighted_tokens(
            model, input_tok=in_tok, output_tok=out_tok, cache_read_tok=cr_tok,
            cache_write_5m_tok=cw5, cache_write_1h_tok=cw1, custom_pricing=custom_pricing,
        )
        args = (calls, errs, tok_sum, w_tok, in_tok, out_tok, cr_tok, cw_tok, cost, save)

        _add_tok_acc(tot, *args)
        tot["sessions"].add(r["path"])
        if is_real_task:
            tot["tasks"].add(tid)

        if is_pm_row:
            _add_tok_acc(pm, *args)
            pm["sessions"].add(r["path"])
            pm["agents"].add(agent)
            pm["models"].add(model)
            pba = pm_by_agent.get(agent)
            if pba is None:
                pba = pm_by_agent[agent] = _new_tok_acc(sessions=set(), models=set())
            _add_tok_acc(pba, *args)
            pba["sessions"].add(r["path"])
            pba["models"].add(model)

        if agent in agent_prompt:
            agent_prompt[agent] += in_tok + cr_tok + cw_tok
            agent_cr[agent] += cr_tok

        ep = r["hour_epoch"]
        b = next((x for x in buckets_data if x["start_epoch"] <= ep < x["end_epoch"]), None)
        if b is not None:
            b["total_tokens"] += tok_sum
            b["weighted_tokens"] += w_tok
            b["cost_usd"] += cost
            b["requests"] += calls
            b["errors"] += errs
            if agent in b["by_agent_tokens"]:
                b["by_agent_tokens"][agent] += tok_sum
                b["by_agent_cost"][agent] += cost
                b["by_agent_requests"][agent] += calls
            if is_adv:
                b["advisor_tokens"] += tok_sum
                b["advisor_cost"] += cost

        mkey = (model, agent, is_adv)
        ma = model_agg.get(mkey)
        if ma is None:
            ma = model_agg[mkey] = _new_tok_acc(
                model=model, agent=agent, is_advisor=is_adv, cache_write_available=(agent != "agy"),
                pm_tokens=0, pm_weighted_tokens=0, pm_cost_usd=0.0, pm_requests=0,
            )
        _add_tok_acc(ma, *args)
        if is_pm_row:
            _add_pm_sub(ma, tok_sum, w_tok, cost, calls)

        ta = task_agg.get(tid)
        cand_role = "pm" if is_pm_row else r["role"]
        if ta is None:
            ta = task_agg[tid] = _new_tok_acc(
                id=tid, number=r["task_num"], title=r["task_title"], project=r["project"],
                pm=r["pm_name"], role=cand_role, status=r["task_status"],
                agents=set(), models=set(), sessions=set(),
                work_tokens=0, review_tokens=0, work_cost_usd=0.0, review_cost_usd=0.0,
                by_agent=defaultdict(int), by_agent_cost=defaultdict(float),
                by_agent_requests=defaultdict(int), by_agent_io={},
            )
        elif _ROLE_PRIORITY.get(cand_role, 0) > _ROLE_PRIORITY.get(ta["role"], 0):
            ta["role"] = cand_role
        ta["agents"].add(agent)
        ta["models"].add(model)
        ta["sessions"].add(r["path"])
        _add_tok_acc(ta, *args)
        rk = "review" if r["is_review"] else "work"
        ta[f"{rk}_tokens"] += tok_sum
        ta[f"{rk}_cost_usd"] += cost
        ta["by_agent"][agent] += tok_sum
        ta["by_agent_cost"][agent] += cost
        ta["by_agent_requests"][agent] += calls
        aio = ta["by_agent_io"].setdefault(
            agent, {"input_tokens": 0, "output_tokens": 0, "cache_read_tokens": 0, "cache_write_tokens": 0, "models": set()}
        )
        aio["input_tokens"] += in_tok
        aio["output_tokens"] += out_tok
        aio["cache_read_tokens"] += cr_tok
        aio["cache_write_tokens"] += cw_tok
        aio["models"].add(model)

        if agent in agent_agg:
            aa = agent_agg[agent]
            _add_tok_acc(aa, *args)
            aa["sessions"].add(r["path"])
            if is_real_task:
                aa["tasks"].add(tid)
            if is_pm_row:
                _add_pm_sub(aa, tok_sum, w_tok, cost, calls, path=r["path"])

    tot_tok = tot["total_tokens"]
    by_agent_hit = {
        a: round(agent_cr[a] / agent_prompt[a], 4) for a in AGENT_ORDER if agent_prompt[a] > 0
    }

    by_model = []
    for ma in sorted(model_agg.values(), key=lambda x: (x["total_tokens"], x["cost_usd"]), reverse=True)[:TOP_MODELS_CAP]:
        m_cost, m_pm_cost = round(ma["cost_usd"], 4), round(ma["pm_cost_usd"], 4)
        by_model.append({
            **ma, "cache_hit_rate": _acc_hit_rate(ma), "cost_usd": m_cost, "estimated_cost_usd": m_cost,
            "cache_savings_usd": round(max(0.0, ma["cache_savings_usd"]), 4),
            "pm_cost_usd": m_pm_cost, "pm_estimated_cost_usd": m_pm_cost,
        })

    sorted_tasks = sorted(task_agg.values(), key=lambda x: (x["total_tokens"], x["cost_usd"]), reverse=True)
    picked_tasks = sorted_tasks[:TOP_TASKS_CAP]
    picked_ids = {ta["id"] for ta in picked_tasks}
    for ta in sorted_tasks[TOP_TASKS_CAP:]:
        if ta["role"] == "pm" and ta["id"] not in picked_ids:
            picked_tasks.append(ta)
            picked_ids.add(ta["id"])

    by_task = []
    for ta in picked_tasks:
        t_cost = round(ta["cost_usd"], 4)
        by_task.append({
            **ta,
            "agents": sorted(ta["agents"]), "models": sorted(ta["models"]), "sessions": len(ta["sessions"]),
            "cost_usd": t_cost, "estimated_cost_usd": t_cost,
            "work_cost_usd": round(ta["work_cost_usd"], 4), "review_cost_usd": round(ta["review_cost_usd"], 4),
            "cache_savings_usd": round(max(0.0, ta["cache_savings_usd"]), 4),
            "share": round(ta["total_tokens"] / tot_tok, 4) if tot_tok > 0 else 0.0,
            "by_agent": {k: v for k, v in ta["by_agent"].items() if v > 0},
            "by_agent_cost": {k: round(v, 4) for k, v in ta["by_agent_cost"].items() if v > 0},
            "by_agent_requests": {k: v for k, v in ta["by_agent_requests"].items() if v > 0},
            "by_agent_io": {
                k: {**v, "models": sorted(v["models"])}
                for k, v in ta["by_agent_io"].items()
                if (v["input_tokens"] + v["output_tokens"] + v["cache_read_tokens"] + v["cache_write_tokens"]) > 0
            },
        })

    by_agent = []
    for a in AGENT_ORDER:
        aa = agent_agg[a]
        a_cost, a_pm_cost = round(aa["cost_usd"], 4), round(aa["pm_cost_usd"], 4)
        by_agent.append({
            **aa, "sessions": len(aa["sessions"]), "tasks": len(aa["tasks"]), "pm_sessions": len(aa["pm_sessions"]),
            "cache_hit_rate": _acc_hit_rate(aa), "cost_usd": a_cost, "estimated_cost_usd": a_cost,
            "cache_savings_usd": round(max(0.0, aa["cache_savings_usd"]), 4),
            "pm_cost_usd": a_pm_cost, "pm_estimated_cost_usd": a_pm_cost,
        })

    pm_by_agent_out: dict[str, Any] = {}
    for a in AGENT_ORDER:
        pba = pm_by_agent.get(a)
        if pba is None:
            continue
        pba_cost = round(pba["cost_usd"], 4)
        pm_by_agent_out[a] = {
            **pba, "prompt_tokens": _acc_prompt(pba), "sessions": len(pba["sessions"]),
            "cost_usd": pba_cost, "estimated_cost_usd": pba_cost,
            "cache_savings_usd": round(max(0.0, pba["cache_savings_usd"]), 4),
            "cache_hit_rate": _acc_hit_rate(pba), "models": sorted(pba["models"]),
        }

    pm_cost_rounded = round(pm["cost_usd"], 4)
    pm_summary = {
        **pm, "prompt_tokens": _acc_prompt(pm), "sessions": len(pm["sessions"]),
        "cost_usd": pm_cost_rounded, "estimated_cost_usd": pm_cost_rounded,
        "cache_savings_usd": round(max(0.0, pm["cache_savings_usd"]), 4),
        "cache_hit_rate": _acc_hit_rate(pm),
        "share": round(pm["total_tokens"] / tot_tok, 4) if tot_tok > 0 else 0.0,
        "agents": sorted(pm["agents"]), "models": sorted(pm["models"]), "by_agent": pm_by_agent_out,
    }

    for b in buckets_data:
        b["cost_usd"] = b["estimated_cost_usd"] = round(b["cost_usd"], 4)
        b["advisor_cost"] = round(b["advisor_cost"], 4)
        b["by_agent_tokens"] = {k: v for k, v in b["by_agent_tokens"].items() if v > 0}
        b["by_agent_cost"] = {k: round(v, 4) for k, v in b["by_agent_cost"].items() if v > 0}
        b["by_agent_requests"] = {k: v for k, v in b["by_agent_requests"].items() if v > 0}

    tot_cost_rounded = round(tot["cost_usd"], 4)
    return {
        "range": range_name,
        "bucket_mode": bucket_mode,
        "kpi": {
            **tot, "prompt_tokens": _acc_prompt(tot), "tasks": len(tot["tasks"]), "sessions": len(tot["sessions"]),
            "cost_usd": tot_cost_rounded, "estimated_cost_usd": tot_cost_rounded,
            "cache_savings_usd": round(max(0.0, tot["cache_savings_usd"]), 4),
            "cache_hit_rate": _acc_hit_rate(tot),
            "pm_tokens": pm["total_tokens"], "pm_weighted_tokens": pm["weighted_tokens"],
            "pm_cost_usd": pm_cost_rounded, "pm_estimated_cost_usd": pm_cost_rounded,
            "pm_requests": pm["requests"], "pm_sessions": len(pm["sessions"]),
            "by_agent_hit_rate": by_agent_hit,
            "by_agent_requests": {a: agent_agg[a]["requests"] for a in AGENT_ORDER if agent_agg[a]["requests"] > 0},
        },
        "pm": pm_summary, "buckets": buckets_data, "by_model": by_model, "by_task": by_task, "by_agent": by_agent,
    }


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.parent / f".{path.name}.{os.getpid()}.tmp"
        tmp.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        pass


def token_analytics(
    ctx: Context | None = None,
    *,
    project: str | None = None,
    range_name: str | None = None,
) -> dict[str, Any]:
    """Compute pre-sliced token analytics across all 4 runtimes using the incremental SQLite cache."""
    ctx = Context.from_env() if ctx is None else ctx
    t0 = ctx.clock.monotonic()
    cfg = ctx.config.read() if ctx.config is not None else {}
    custom_pricing = cfg.get("token_pricing") if isinstance(cfg, dict) else None

    reg_mod = ProjectRegistry(ctx)
    regs = reg_mod.pm_records()
    tasks = Ledger(ctx).raw_tasks(readonly=True)
    projects_meta, scopes, wt_homes, agy_cids, pm_sids, pm_paths, quick_meta = _build_project_index(ctx, regs, tasks)

    target_slug = ""
    if project:
        if project == NO_WORKSPACE_SLUG:
            target_slug = NO_WORKSPACE_SLUG
        else:
            target_slug = reg_mod.resolve_project_slug(project)
            if target_slug not in projects_meta:
                raise PmError(f"unknown project: {project}")

    files_rows, rollup_rows = sync_token_cache(
        ctx,
        scopes=scopes,
        wt_homes=wt_homes,
        known_agy_cids=agy_cids,
        known_pm_sids=pm_sids,
        known_pm_paths=pm_paths,
    )
    file_attrs = _attribute_files(files_rows, projects_meta, tasks, quick_meta=quick_meta)

    enriched: list[dict[str, Any]] = []
    for r in rollup_rows:
        attr = file_attrs.get(r["path"])
        if attr is None:
            continue
        if target_slug and attr["slug"] != target_slug:
            continue
        enriched.append({**r, **attr})

    now_dt = ctx.clock.datetime_now()
    want_ranges = (range_name,) if range_name in RANGES else RANGES

    out_projects: dict[str, Any] = {}
    out_projects["__all__"] = {
        "ranges": {
            rn: _build_slice(enriched, range_name=rn, now_dt=now_dt, custom_pricing=custom_pricing)
            for rn in want_ranges
        }
    }
    slug_list = (
        [] if target_slug == NO_WORKSPACE_SLUG else ([target_slug] if target_slug else sorted(projects_meta))
    )
    for slug in slug_list:
        pinfo = projects_meta[slug]
        mine = [r for r in enriched if r["slug"] == slug]
        out_projects[slug] = {
            "slug": slug,
            "pm_name": pinfo["pm_name"],
            "project": pinfo["project"],
            "archived": pinfo["archived"],
            "ranges": {
                rn: _build_slice(mine, range_name=rn, now_dt=now_dt, custom_pricing=custom_pricing)
                for rn in want_ranges
            },
        }
    has_no_ws_rows = any(r["slug"] == NO_WORKSPACE_SLUG for r in enriched)
    if (not target_slug and (quick_meta["has_unpromoted"] or has_no_ws_rows)) or target_slug == NO_WORKSPACE_SLUG:
        mine_no_ws = [r for r in enriched if r["slug"] == NO_WORKSPACE_SLUG]
        out_projects[NO_WORKSPACE_SLUG] = {
            "slug": NO_WORKSPACE_SLUG,
            "pm_name": NO_WORKSPACE_SLUG,
            "project": quick_meta["label"],
            "archived": False,
            "ranges": {
                rn: _build_slice(mine_no_ws, range_name=rn, now_dt=now_dt, custom_pricing=custom_pricing)
                for rn in want_ranges
            },
        }

    scan_ms = max(0, int(round((ctx.clock.monotonic() - t0) * 1000.0)))
    payload: dict[str, Any] = {
        "contract_version": TOKENS_CONTRACT_VERSION,
        "version": 1,
        "generated_at": ctx.clock.now_sec(),
        "scan_ms": scan_ms,
        "scope": target_slug or "all",
        "lang": ctx.config.tr("en", "zh") if ctx.config is not None else "en",
        "projects": out_projects,
    }
    if not target_slug and range_name is None:
        _atomic_write_json(ctx.home.token_analytics_cache, payload)
    return payload


def _fmt_tokens(n: int) -> str:
    if n >= 1_000_000_000:
        return f"{n / 1_000_000_000:.2f}B"
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}K"
    return str(n)


def cmd_tokens(a: Any, ctx: Context | None = None) -> None:
    ctx = Context.from_env() if ctx is None else ctx
    project_arg = None if getattr(a, "all", False) else getattr(a, "project", None)
    want_range = getattr(a, "range", None)
    if getattr(a, "json", False):
        data = token_analytics(ctx, project=project_arg, range_name=want_range)
        ctx.out.json(data)
        return

    rng = want_range or "today"
    data = token_analytics(ctx, project=project_arg, range_name=rng)
    scope_key = data["scope"] if data["scope"] != "all" else "__all__"
    sl = data["projects"][scope_key]["ranges"][rng]
    kpi = sl["kpi"]
    ctx.out.line(
        f"tokens ({data['scope']}, {rng}): ${kpi['estimated_cost_usd']:.2f} "
        f"(weighted {_fmt_tokens(kpi['weighted_tokens'])}, raw {_fmt_tokens(kpi['total_tokens'])}: "
        f"in {_fmt_tokens(kpi['input_tokens'])}, out {_fmt_tokens(kpi['output_tokens'])}, "
        f"cache {_fmt_tokens(kpi['cache_read_tokens'] + kpi['cache_write_tokens'])}) | "
        f"{kpi['requests']} reqs | saved ${kpi['cache_savings_usd']:.2f} | "
        f"{kpi['cache_hit_rate'] * 100:.1f}% hit ({data['scan_ms']}ms)"
    )
    pm_info = sl.get("pm") or {}
    if pm_info.get("total_tokens", 0) > 0:
        pm_models_txt = f" | {', '.join(pm_info.get('models', [])[:2])}" if pm_info.get("models") else ""
        ctx.out.line(
            f"  - PM: ${pm_info['estimated_cost_usd']:.2f} "
            f"(weighted {_fmt_tokens(pm_info['weighted_tokens'])}, raw {_fmt_tokens(pm_info['total_tokens'])}: "
            f"in {_fmt_tokens(pm_info['input_tokens'])}, out {_fmt_tokens(pm_info['output_tokens'])}, "
            f"cache {_fmt_tokens(pm_info['cache_read_tokens'] + pm_info['cache_write_tokens'])}) | "
            f"{pm_info['requests']} reqs ({pm_info['sessions']} sess) | "
            f"{pm_info['share'] * 100:.1f}% share{pm_models_txt}"
        )
    for row in sl["by_agent"]:
        if row["total_tokens"] > 0 or row["errors"] > 0:
            pm_part = (
                f" (PM ${row['pm_estimated_cost_usd']:.2f} / {_fmt_tokens(row['pm_weighted_tokens'])}w)"
                if row.get("pm_tokens", 0) > 0
                else ""
            )
            ctx.out.line(
                f"  - {row['label']}: ${row['estimated_cost_usd']:.2f} "
                f"(weighted {_fmt_tokens(row['weighted_tokens'])}, raw {_fmt_tokens(row['total_tokens'])}){pm_part} | "
                f"{row['requests']} reqs | {row['cache_hit_rate'] * 100:.1f}% hit"
            )


def register_tokens_view(sub: Any) -> None:
    p = sub.add_parser("tokens", help="show token analytics across agent runtimes")
    p.add_argument("project", nargs="?", default=None, help="project slug, name, or folder")
    p.add_argument("--all", action="store_true", help="aggregate across all registered projects")
    p.add_argument("--range", choices=list(RANGES), default=None, help="time range (today, 7d, 30d, all)")
    p.add_argument("--json", action="store_true", help="print full pre-sliced analytics as JSON")
