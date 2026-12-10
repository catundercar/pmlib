"""Data flywheel P2 export & offline shadow router evaluator: causal time-split `<8k` SFT/DPO
dataset exporter with personal-path/IP/hostname redaction + `secrets/scan.py` hard gate, and
offline replay scorer (`eval-router`). Layer 2.

Zero future leakage: point-in-time historical module risk features only read tasks strictly
closed before each sample's event timestamp, and train/eval splits are strictly chronological.
"""
from __future__ import annotations

from collections import defaultdict
import contextlib
import json
import os
from pathlib import Path
import re
import socket
import sqlite3
from typing import Any, Mapping, Sequence

from ..context import Context
from ..errors import Refused
from ..home import project_slug
from ..osutil import clip
from ..secrets.scan import has_secret, scan_file, scan_text
from ..store import write_atomic
from .flywheel import (
    REWORK_WINDOW_SECONDS,
    FlywheelStore,
    _HARNESS_TAG_RE,
    _extract_user_ask_from_brief,
    _modules_from_paths,
    _parse_ts_epoch,
    extract_mentioned_paths,
    module_prefix_of,
)

ROUTER_ACTIONS = frozenset({"thin_dispatch", "direct_cmd", "silent_ack", "escalate_to_big_pm"})
DEFAULT_MAX_TOKENS = 7500
HARD_MAX_TOKENS = 8000
SHADOW_GATE_THRESHOLD = 0.95

# Redaction patterns for personal paths, private/Tailscale IPs, hostnames, emails
_MAC_HOME_RE = re.compile(r"/Users/[^/\s'\"`<>|;,)\\]+")
_LINUX_HOME_RE = re.compile(r"/home/[^/\s'\"`<>|;,)\\]+")
_WIN_HOME_RE = re.compile(r"[A-Za-z]:[\\/]+Users[\\/]+[^/\\\s'\"`<>|;,)\\]+", re.I)
_TMP_VAR_RE = re.compile(r"(?:/private)?/var/folders/[^\s'\"`<>|;,)]+")
_TMP_DIR_RE = re.compile(r"/tmp/[^\s'\"`<>|;,)]+")
_TAILSCALE_IP_RE = re.compile(r"(?<![0-9.])100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}(?![0-9.])")
_PRIVATE_IP_RE = re.compile(
    r"(?<![0-9.])(?:"
    r"10\.\d{1,3}\.\d{1,3}\.\d{1,3}"
    r"|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}"
    r"|192\.168\.\d{1,3}\.\d{1,3}"
    r")(?![0-9.])"
)
_GENERIC_IPV4_RE = re.compile(r"(?<![0-9.])(?:\d{1,3}\.){3}\d{1,3}(?![0-9.])")
_IPV6_RE = re.compile(r"(?<![0-9a-fA-F:])(?:[0-9a-fA-F]{1,4}:){2,7}[0-9a-fA-F]{1,4}(?![0-9a-fA-F:])")
_INTERNAL_HOST_RE = re.compile(
    r"\b[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.(?:local|lan|internal|ts\.net|home\.arpa)\b",
    re.I,
)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_USER_AT_HOST_RE = re.compile(r"\b[A-Za-z0-9._-]+@[A-Za-z0-9][A-Za-z0-9._-]{1,62}\b")


def estimate_tokens(text: str) -> int:
    """Conservative token estimator (~3 chars/token for mixed EN/CJK) to enforce strict `<8k` cap."""
    s = str(text or "")
    if not s:
        return 0
    return max(1, (len(s) + 2) // 3)


def _local_host_tokens(extra_hosts: Sequence[str] = ()) -> list[str]:
    tokens: list[str] = []
    seen: set[str] = set()

    def _add(raw: str) -> None:
        tok = str(raw or "").strip()
        if len(tok) < 3:
            return
        low = tok.lower()
        if low in ("localhost", "local", "main", "work", "node", "host", "demo", "test", "app", "api", "web", "pm", "dudu"):
            return
        if low not in seen:
            seen.add(low)
            tokens.append(tok)

    with contextlib.suppress(OSError):
        hn = socket.gethostname()
        _add(hn)
        if "." in hn:
            _add(hn.split(".", 1)[0])
    if hasattr(os, "uname"):
        with contextlib.suppress(OSError):
            nn = os.uname().nodename
            _add(nn)
            if "." in nn:
                _add(nn.split(".", 1)[0])
    for h in extra_hosts or ():
        _add(h)
        if "." in str(h):
            _add(str(h).split(".", 1)[0])
    tokens.sort(key=len, reverse=True)
    return tokens


def sanitize_export_text(
    text: Any,
    *,
    repo: str = "",
    pm_home: str = "",
    extra_hosts: Sequence[str] = (),
    stats: dict[str, int] | None = None,
) -> str:
    """Strip personal paths, private/Tailscale IPs, machine hostnames, emails, and harness tags."""
    s = str(text or "")
    if not s:
        return ""

    def _sub(rx: re.Pattern[str], repl: str, cur: str, key: str) -> str:
        new_s, n = rx.subn(repl, cur)
        if n and stats is not None:
            stats[key] = stats.get(key, 0) + n
        return new_s

    s = _sub(_HARNESS_TAG_RE, "", s, "harness_tags")

    # Normalize explicit repo and PM_HOME prefixes before generic home-path redaction.
    for prefix, tag, key in ((repo, "<REPO>", "repo_paths"), (pm_home, "<PM_HOME>", "home_paths")):
        p_str = str(prefix or "").strip().rstrip("/\\")
        if len(p_str) >= 4:
            if p_str in s:
                cnt = s.count(p_str)
                s = s.replace(p_str, tag)
                if stats is not None:
                    stats[key] = stats.get(key, 0) + cnt
            posix_p = p_str.replace("\\", "/")
            if posix_p != p_str and posix_p in s:
                cnt = s.count(posix_p)
                s = s.replace(posix_p, tag)
                if stats is not None:
                    stats[key] = stats.get(key, 0) + cnt

    s = _sub(_MAC_HOME_RE, "<HOME>", s, "personal_paths")
    s = _sub(_LINUX_HOME_RE, "<HOME>", s, "personal_paths")
    s = _sub(_WIN_HOME_RE, "<HOME>", s, "personal_paths")
    s = _sub(_TMP_VAR_RE, "<TMP>", s, "tmp_paths")
    s = _sub(_TMP_DIR_RE, "<TMP>", s, "tmp_paths")

    s = _sub(_TAILSCALE_IP_RE, "<TAILSCALE_IP>", s, "tailscale_ips")
    s = _sub(_PRIVATE_IP_RE, "<PRIVATE_IP>", s, "private_ips")
    s = _sub(_GENERIC_IPV4_RE, "<IP>", s, "ipv4")
    s = _sub(_IPV6_RE, "<IP6>", s, "ipv6")
    s = _sub(_INTERNAL_HOST_RE, "<HOST>", s, "hostnames")
    s = _sub(_EMAIL_RE, "<EMAIL>", s, "emails")
    s = _sub(_USER_AT_HOST_RE, "<USER>@<HOST>", s, "hostnames")

    for htok in _local_host_tokens(extra_hosts):
        rx = re.compile(rf"(?<![A-Za-z0-9_-]){re.escape(htok)}(?![A-Za-z0-9_-])", re.I)
        s = _sub(rx, "<HOST>", s, "hostnames")

    return s


def sanitize_export_obj(
    obj: Any,
    *,
    repo: str = "",
    pm_home: str = "",
    extra_hosts: Sequence[str] = (),
    stats: dict[str, int] | None = None,
) -> Any:
    """Recursively sanitize every string inside a JSON-serializable object."""
    if isinstance(obj, str):
        return sanitize_export_text(obj, repo=repo, pm_home=pm_home, extra_hosts=extra_hosts, stats=stats)
    if isinstance(obj, list):
        return [sanitize_export_obj(x, repo=repo, pm_home=pm_home, extra_hosts=extra_hosts, stats=stats) for x in obj]
    if isinstance(obj, tuple):
        return [sanitize_export_obj(x, repo=repo, pm_home=pm_home, extra_hosts=extra_hosts, stats=stats) for x in obj]
    if isinstance(obj, Mapping):
        return {
            str(k): sanitize_export_obj(v, repo=repo, pm_home=pm_home, extra_hosts=extra_hosts, stats=stats)
            for k, v in obj.items()
        }
    return obj


def _has_personal_or_ip_leak(text: str) -> list[str]:
    """Post-redaction hygiene check verifying zero personal paths or private/Tailscale IPs remain."""
    leaks: list[str] = []
    if _MAC_HOME_RE.search(text) or _LINUX_HOME_RE.search(text) or _WIN_HOME_RE.search(text):
        leaks.append("personal_path")
    if _TAILSCALE_IP_RE.search(text):
        leaks.append("tailscale_ip")
    if _PRIVATE_IP_RE.search(text):
        leaks.append("private_ip")
    if _INTERNAL_HOST_RE.search(text):
        leaks.append("internal_host")
    if has_secret(text) or scan_text(text):
        leaks.append("secret")
    return leaks


def _predict_pre_dispatch_modules(
    *,
    title: str,
    user_ask: str,
    attachments: Sequence[str] = (),
    note: str = "",
    repo: str = "",
) -> list[str]:
    """Predict modules strictly from pre-dispatch metadata (never post-close git diff `top_modules`)."""
    parts = [str(title or ""), str(user_ask or ""), str(note or ""), " ".join(str(x) for x in (attachments or ()))]
    paths = extract_mentioned_paths("\n".join(parts), repo=repo or None)
    if not paths:
        return []
    mods = _modules_from_paths(paths)
    if mods:
        return mods[:5]
    fallback: list[str] = []
    for p in paths:
        mp = module_prefix_of(p)
        if mp and mp != "(root)" and mp not in fallback:
            fallback.append(mp)
    return fallback[:5]


def _point_in_time_module_summary(
    target_modules: Sequence[str],
    history_tasks: Sequence[Mapping[str, Any]],
    cutoff_ts: float,
) -> tuple[str, float]:
    """Compute a 1-line module risk summary strictly from tasks closed BEFORE `cutoff_ts`.

    Also prevents 48h rework future leakage: `reworked_within_48h` is only counted when the full
    48h observation window (`closed_ts + REWORK_WINDOW_SECONDS`) finished strictly before `cutoff_ts`.
    """
    if not target_modules:
        return "", 0.0
    wanted = set(target_modules)
    window_start = cutoff_ts - 30 * 86400.0
    per_mod: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "fp": 0, "esc": 0, "kb": 0})
    max_src_ts = 0.0
    for ht in history_tasks:
        c_ts = ht.get("closed_ts")
        if c_ts is None or c_ts >= cutoff_ts:
            continue
        if c_ts < window_start:
            continue
        mods = [m for m in (ht.get("top_modules") or ())[:2] if m in wanted]
        if not mods:
            continue
        rework_observable = (float(c_ts) + float(REWORK_WINDOW_SECONDS)) < cutoff_ts
        obs_rework = bool(ht.get("reworked_within_48h")) and rework_observable
        obs_escape = bool(ht.get("land_verify_fails")) or bool(ht.get("pm_caught")) or obs_rework
        obs_first_pass = bool(ht.get("r1_clean")) and (not obs_escape) and int(ht.get("escalations_count") or 0) == 0
        src_ts = (float(c_ts) + float(REWORK_WINDOW_SECONDS)) if (obs_rework and rework_observable) else float(c_ts)
        if src_ts > max_src_ts:
            max_src_ts = src_ts
        for mp in mods:
            st = per_mod[mp]
            st["n"] += 1
            if obs_first_pass:
                st["fp"] += 1
            if obs_escape:
                st["esc"] += 1
            if ht.get("kickback_or_esc"):
                st["kb"] += 1

    parts: list[str] = []
    for mp in target_modules:
        st = per_mod.get(mp)
        if not st or st["n"] == 0:
            continue
        fpr = int(round(100.0 * st["fp"] / st["n"]))
        parts.append(f"{mp}(30d:{st['n']}t,FPR={fpr}%,esc={st['esc']},kb={st['kb']})")
    if not parts:
        return "", max_src_ts
    return "flywheel: " + "; ".join(parts[:3]), max_src_ts


def _build_compact_input(
    *,
    slug: str,
    trigger_kind: str,
    title: str,
    user_ask: str,
    modules: Sequence[str],
    module_summary: str,
    open_tasks_snapshot: Sequence[str],
    max_tokens: int,
) -> tuple[dict[str, Any], int]:
    """Build a stateless `<8k` router input object strictly capped within `max_tokens`."""
    cap = min(max(512, int(max_tokens or DEFAULT_MAX_TOKENS)), HARD_MAX_TOKENS)
    snap_lines = [clip(x, 140) for x in list(open_tasks_snapshot)[:12]]
    ask_clipped = clip(user_ask, 3600)
    title_clipped = clip(title, 200)

    def _assemble(ask_s: str, snap: list[str]) -> dict[str, Any]:
        return {
            "project": slug,
            "trigger": trigger_kind,
            "title": title_clipped,
            "message": ask_s,
            "modules": list(modules)[:5],
            "flywheel_hint": module_summary,
            "open_tasks": snap,
        }

    obj = _assemble(ask_clipped, snap_lines)
    tok = estimate_tokens(json.dumps(obj, ensure_ascii=False))
    while tok > cap and snap_lines:
        snap_lines.pop()
        obj = _assemble(ask_clipped, snap_lines)
        tok = estimate_tokens(json.dumps(obj, ensure_ascii=False))
    if tok > cap:
        budget_chars = max(120, (cap * 3) - 600)
        ask_clipped = clip(ask_clipped, budget_chars)
        obj = _assemble(ask_clipped, snap_lines)
        tok = estimate_tokens(json.dumps(obj, ensure_ascii=False))
    return obj, tok


def _upgrade_profile(initial: str, final: str) -> str:
    order = {"light": 0, "standard": 1, "hard": 2, "deep": 3}
    f_low = str(final or "").strip().lower()
    i_low = str(initial or "").strip().lower()
    if f_low in order and i_low in order and order[f_low] > order[i_low]:
        return f_low
    if i_low == "light":
        return "standard"
    if i_low == "standard":
        return "hard"
    return "hard"


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(r, ensure_ascii=False, separators=(",", ":")) for r in rows]
    payload = ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")
    write_atomic(path, payload)


def export_router_dataset(
    ctx: Context,
    *,
    slug: str,
    repo: str = "",
    out_dir: str | Path,
    eval_ratio: float = 0.2,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> dict[str, Any]:
    """Export causally split, redacted `<8k` SFT + counterfactual DPO + eval JSONL datasets
    for P2 local PM router distillation with a `secrets.scan` hard gate."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    ratio = min(0.5, max(0.05, float(eval_ratio)))
    tok_cap = min(max(512, int(max_tokens or DEFAULT_MAX_TOKENS)), HARD_MAX_TOKENS)

    store = FlywheelStore(ctx, slug=slug, repo=repo)
    if not store.db_path.is_file():
        raise Refused(f"flywheel.sqlite3 not found for project {slug}; run `pm.py flywheel sync` first")

    con = sqlite3.connect(str(store.db_path), timeout=5.0)
    try:
        outcome_rows = con.execute(
            "SELECT task_id, number, repo, created_at, closed_at, final_status, initial_profile, final_profile, "
            "had_review_step, no_review, auto_triaged, top_modules_json, touched_paths_json, review_rounds, "
            "escalations_count, clarification_blocks, advise_calls, land_verify_fails, reworked_within_48h, "
            "is_code_task, pm_caught, title "
            "FROM task_outcomes"
        ).fetchall()
        round_rows = con.execute(
            "SELECT task_id, round_no, verdict, pm_action FROM review_rounds ORDER BY task_id, round_no"
        ).fetchall()
        relay_rows = con.execute(
            "SELECT turn_id, at_ms, cause, steps_before_relay, relay_cmd, is_async, target_engine "
            "FROM pm_relay_turns ORDER BY at_ms ASC"
        ).fetchall()
    finally:
        with contextlib.suppress(sqlite3.Error):
            con.close()

    rounds_by_task: dict[str, list[tuple[int, str, str]]] = defaultdict(list)
    for rr in round_rows:
        rounds_by_task[str(rr[0])].append((int(rr[1] or 0), str(rr[2] or ""), str(rr[3] or "")))

    # Collect extra remote hostnames and strictly pre-dispatch metadata (ask/attachments/note) from task records.
    extra_hosts: list[str] = []
    task_asks: dict[str, str] = {}
    task_attachments: dict[str, list[str]] = {}
    task_notes: dict[str, str] = {}
    for r in outcome_rows:
        tid = str(r[0])
        tpath = ctx.home.task(tid)
        if tpath.is_file():
            with contextlib.suppress(OSError, ValueError):
                raw_t = json.loads(tpath.read_text(encoding="utf-8"))
                if isinstance(raw_t, dict):
                    rem = raw_t.get("remote")
                    if isinstance(rem, Mapping) and rem.get("machine"):
                        extra_hosts.append(str(rem["machine"]))
                    ask = _extract_user_ask_from_brief(str(raw_t.get("brief") or ""))
                    if ask:
                        task_asks[tid] = ask
                    att = raw_t.get("attachments") or raw_t.get("attach")
                    if isinstance(att, list):
                        task_attachments[tid] = [str(x) for x in att if str(x or "").strip()]
                    note_val = raw_t.get("note")
                    if isinstance(note_val, str) and note_val.strip():
                        task_notes[tid] = note_val.strip()

    # Parse and chronologically sort tasks.
    tasks: list[dict[str, Any]] = []
    for r in outcome_rows:
        tid = str(r[0])
        created_ts = _parse_ts_epoch(r[3])
        closed_ts = _parse_ts_epoch(r[4])
        ev_ts = created_ts if created_ts is not None else (closed_ts if closed_ts is not None else 0.0)
        try:
            mods = json.loads(r[11] or "[]")
            if not isinstance(mods, list):
                mods = []
        except ValueError:
            mods = []
        rlist = rounds_by_task.get(tid, [])
        r1_clean = (not rlist) or (rlist[0][1] == "passed")
        has_overruled = any(act == "overruled_fp" for _, _, act in rlist)
        had_blocker = any(v == "blockers" and act in ("accepted_kickback", "accepted_escalate") for _, v, act in rlist)
        vfails = int(r[17] or 0)
        reworks = int(r[18] or 0)
        pm_c = int(r[20] or 0)
        esc_cnt = int(r[14] or 0)
        rev_rounds = int(r[13] or 0)
        has_escape = (vfails > 0) or (reworks > 0) or (pm_c > 0)
        first_pass = r1_clean and (not has_escape) and (esc_cnt == 0)
        kickback_or_esc = had_blocker or (rev_rounds >= 2) or (esc_cnt >= 1)

        title_str = str(r[21] or "")
        user_ask_str = task_asks.get(tid) or title_str
        pre_mods = _predict_pre_dispatch_modules(
            title=title_str,
            user_ask=user_ask_str,
            attachments=task_attachments.get(tid, ()),
            note=task_notes.get(tid, ""),
            repo=str(r[2] or repo or ""),
        )
        label_ready_ts: float | None = None
        if closed_ts is not None:
            label_ready_ts = float(closed_ts) + (float(REWORK_WINDOW_SECONDS) if bool(r[19]) else 0.0)

        tasks.append({
            "task_id": tid,
            "number": r[1],
            "repo": str(r[2] or repo or ""),
            "created_at": str(r[3] or ""),
            "closed_at": str(r[4] or ""),
            "event_ts": float(ev_ts),
            "closed_ts": float(closed_ts) if closed_ts is not None else None,
            "label_ready_ts": label_ready_ts,
            "final_status": str(r[5] or ""),
            "initial_profile": str(r[6] or "standard").strip().lower() or "standard",
            "final_profile": str(r[7] or r[6] or "standard").strip().lower() or "standard",
            "had_review_step": bool(r[8]),
            "no_review": bool(r[9]),
            "auto_triaged": bool(r[10]),
            "top_modules": [str(m) for m in mods if str(m)],
            "pre_dispatch_modules": pre_mods,
            "review_rounds": rev_rounds,
            "escalations_count": esc_cnt,
            "clarification_blocks": int(r[15] or 0),
            "advise_calls": int(r[16] or 0),
            "land_verify_fails": vfails,
            "reworked_within_48h": reworks,
            "is_code_task": bool(r[19]),
            "pm_caught": pm_c,
            "title": title_str,
            "user_ask": user_ask_str,
            "r1_clean": r1_clean,
            "has_escape": has_escape,
            "first_pass": first_pass,
            "kickback_or_esc": kickback_or_esc,
            "has_overruled": has_overruled,
        })

    tasks.sort(key=lambda x: (x["event_ts"], x["number"] or 0, x["task_id"]))

    redaction_stats: dict[str, int] = {}
    pm_home_str = str(ctx.home.root)
    dropped_secrets = 0
    max_tokens_observed = 0

    all_sft: list[dict[str, Any]] = []
    all_dpo: list[dict[str, Any]] = []

    def _sanitize_and_gate(sample: dict[str, Any]) -> dict[str, Any] | None:
        nonlocal dropped_secrets, max_tokens_observed
        cleaned = sanitize_export_obj(
            sample,
            repo=repo,
            pm_home=pm_home_str,
            extra_hosts=extra_hosts,
            stats=redaction_stats,
        )
        serialized = json.dumps(cleaned, ensure_ascii=False)
        if has_secret(serialized) or scan_text(serialized):
            dropped_secrets += 1
            return None
        inp_toks = estimate_tokens(json.dumps(cleaned.get("input", {}), ensure_ascii=False))
        if inp_toks > max_tokens_observed:
            max_tokens_observed = inp_toks
        cleaned["estimated_tokens"] = inp_toks
        return cleaned

    for t in tasks:
        ev_ts = t["event_ts"]
        # Pre-dispatch features strictly use `pre_dispatch_modules` (NEVER post-close git diff `top_modules`).
        pre_mods = t["pre_dispatch_modules"]
        mod_hint, max_src_ts = _point_in_time_module_summary(pre_mods, tasks, ev_ts)
        # Open tasks snapshot at exact point-in-time `ev_ts` (created < ev_ts and not yet closed at ev_ts)
        open_snap = [
            f"- {other['task_id']}: {other['title']}"
            for other in tasks
            if other["task_id"] != t["task_id"]
            and other["event_ts"] < ev_ts
            and (other["closed_ts"] is None or other["closed_ts"] >= ev_ts)
        ]
        inp_obj, _ = _build_compact_input(
            slug=slug,
            trigger_kind="user_message",
            title=t["title"],
            user_ask=t["user_ask"],
            modules=pre_mods,
            module_summary=mod_hint,
            open_tasks_snapshot=open_snap,
            max_tokens=tok_cap,
        )

        # 1. Dispute / Abstain Gate (`escalate_to_big_pm`)
        is_dispute = bool(
            t["clarification_blocks"] > 0
            or t["review_rounds"] >= 2
            or t["has_overruled"]
            or t["advise_calls"] > 0
        )
        if is_dispute:
            reasons: list[str] = []
            if t["clarification_blocks"] > 0:
                reasons.append("clarification_needed")
            if t["review_rounds"] >= 2 or t["has_overruled"]:
                reasons.append("review_dispute")
            if t["advise_calls"] > 0:
                reasons.append("advisor_consulted")
            sft_rec = _sanitize_and_gate({
                "sample_id": f"sft-esc-{t['task_id']}",
                "timestamp": ev_ts,
                "label_ready_ts": t["label_ready_ts"],
                "created_at": t["created_at"],
                "feature_max_source_ts": max_src_ts,
                "input": inp_obj,
                "target": {
                    "action": "escalate_to_big_pm",
                    "reason": ",".join(reasons),
                },
                "is_dispute": True,
            })
            if sft_rec is not None:
                all_sft.append(sft_rec)

        # 2. Golden `thin_dispatch` SFT (first-pass clean merged code tasks, anti-bad-habit filter)
        elif t["is_code_task"] and t["final_status"] == "merged" and t["first_pass"]:
            sft_rec = _sanitize_and_gate({
                "sample_id": f"sft-disp-{t['task_id']}",
                "timestamp": ev_ts,
                "label_ready_ts": t["label_ready_ts"],
                "created_at": t["created_at"],
                "feature_max_source_ts": max_src_ts,
                "input": inp_obj,
                "target": {
                    "action": "thin_dispatch",
                    "profile": t["initial_profile"],
                    "need_review": bool(t["had_review_step"] and not t["no_review"]),
                    "async": True,
                    "modules": pre_mods[:3],
                },
                "is_dispute": False,
            })
            if sft_rec is not None:
                all_sft.append(sft_rec)

        # 3. Clean auto-triaged `silent_ack` SFT (triggered at auto-triage time when branch diff is observable)
        if t["is_code_task"] and t["auto_triaged"] and not t["has_escape"]:
            ack_ts = t["closed_ts"] if t["closed_ts"] is not None else ev_ts
            ack_mods = t["top_modules"]
            ack_hint, ack_max_src_ts = _point_in_time_module_summary(ack_mods, tasks, ack_ts)
            ack_open_snap = [
                f"- {other['task_id']}: {other['title']}"
                for other in tasks
                if other["task_id"] != t["task_id"]
                and other["event_ts"] < ack_ts
                and (other["closed_ts"] is None or other["closed_ts"] >= ack_ts)
            ]
            ack_inp, _ = _build_compact_input(
                slug=slug,
                trigger_kind="deliver_auto_triaged",
                title=t["title"],
                user_ask=f"auto-triage passed cleanly for {t['title']}",
                modules=ack_mods,
                module_summary=ack_hint,
                open_tasks_snapshot=ack_open_snap,
                max_tokens=tok_cap,
            )
            ack_rec = _sanitize_and_gate({
                "sample_id": f"sft-ack-{t['task_id']}",
                "timestamp": ack_ts,
                "label_ready_ts": t["label_ready_ts"],
                "created_at": t["closed_at"] or t["created_at"],
                "feature_max_source_ts": ack_max_src_ts,
                "input": ack_inp,
                "target": {"action": "silent_ack", "reason": "auto_triaged_clean"},
                "is_dispute": False,
            })
            if ack_rec is not None:
                all_sft.append(ack_rec)

        # 4. Counterfactual DPO Pair A: Ungated Escape Correction
        is_ungated = t["no_review"] or (not t["had_review_step"]) or t["auto_triaged"]
        if t["is_code_task"] and is_ungated and t["has_escape"]:
            dpo_rec = _sanitize_and_gate({
                "sample_id": f"dpo-escape-{t['task_id']}",
                "pair_type": "ungated_escape",
                "timestamp": ev_ts,
                "label_ready_ts": t["label_ready_ts"],
                "created_at": t["created_at"],
                "feature_max_source_ts": max_src_ts,
                "input": inp_obj,
                "chosen": {
                    "action": "thin_dispatch",
                    "profile": t["initial_profile"],
                    "need_review": True,
                    "async": True,
                },
                "rejected": {
                    "action": "thin_dispatch",
                    "profile": t["initial_profile"],
                    "need_review": False,
                    "async": True,
                },
            })
            if dpo_rec is not None:
                all_dpo.append(dpo_rec)

        # 5. Counterfactual DPO Pair B: Low-Profile Escalation Correction
        if (
            t["is_code_task"]
            and t["initial_profile"] in ("light", "standard")
            and (t["escalations_count"] > 0 or (t["final_profile"] in ("hard", "deep") and t["final_profile"] != t["initial_profile"]))
        ):
            upgraded = _upgrade_profile(t["initial_profile"], t["final_profile"])
            dpo_rec = _sanitize_and_gate({
                "sample_id": f"dpo-profile-{t['task_id']}",
                "pair_type": "low_profile_escalation",
                "timestamp": ev_ts,
                "label_ready_ts": t["label_ready_ts"],
                "created_at": t["created_at"],
                "feature_max_source_ts": max_src_ts,
                "input": inp_obj,
                "chosen": {
                    "action": "thin_dispatch",
                    "profile": upgraded,
                    "need_review": True,
                    "async": True,
                },
                "rejected": {
                    "action": "thin_dispatch",
                    "profile": t["initial_profile"],
                    "need_review": bool(t["had_review_step"]),
                    "async": True,
                },
            })
            if dpo_rec is not None:
                all_dpo.append(dpo_rec)

    # 6. Clean 1-step `direct_cmd` SFT from `pm_relay_turns`
    for rr in relay_rows:
        turn_id, at_ms, cause, steps_before, relay_cmd, _is_async, _target_eng = rr
        rcmd = str(relay_cmd or "").strip().lower()
        if int(steps_before or 0) > 1 or rcmd not in ("approve", "review", "send", "update_send"):
            continue
        r_ts = float(at_ms or 0) / 1000.0
        dc_inp, _ = _build_compact_input(
            slug=slug,
            trigger_kind=f"relay_{cause or 'deliver'}",
            title=f"direct {rcmd}",
            user_ask=f"routine 1-step {rcmd} turn ({cause or 'deliver'})",
            modules=[],
            module_summary="",
            open_tasks_snapshot=[],
            max_tokens=tok_cap,
        )
        dc_rec = _sanitize_and_gate({
            "sample_id": f"sft-cmd-{turn_id}",
            "timestamp": r_ts,
            "label_ready_ts": r_ts,
            "created_at": "",
            "feature_max_source_ts": 0.0,
            "input": dc_inp,
            "target": {"action": "direct_cmd", "cmd": rcmd, "async": True},
            "is_dispute": False,
        })
        if dc_rec is not None:
            all_sft.append(dc_rec)

    # Strict causal chronological split with observation-window embargo:
    # A sample enters `train` ONLY if BOTH `timestamp < split_cutoff_ts` AND its full outcome/48h-rework
    # observation window finished on or before `split_cutoff_ts` (`label_ready_ts <= split_cutoff_ts`).
    # Boundary-crossing samples (`timestamp < split_cutoff_ts < label_ready_ts`) are purged from `train`.
    all_sft.sort(key=lambda x: (float(x["timestamp"]), str(x["sample_id"])))
    all_dpo.sort(key=lambda x: (float(x["timestamp"]), str(x["sample_id"])))

    all_ts = sorted({float(x["timestamp"]) for x in (*all_sft, *all_dpo)})
    if len(all_ts) >= 2:
        cut_idx = max(1, min(len(all_ts) - 1, int(round(len(all_ts) * (1.0 - ratio)))))
        split_cutoff_ts = all_ts[cut_idx]
    elif len(all_ts) == 1:
        split_cutoff_ts = all_ts[0] + 1.0
    else:
        split_cutoff_ts = 0.0

    def _is_causal_train(rec: Mapping[str, Any]) -> bool:
        if float(rec["timestamp"]) >= split_cutoff_ts:
            return False
        ready = rec.get("label_ready_ts")
        if ready is None:
            return False
        return float(ready) <= split_cutoff_ts

    sft_train = [x for x in all_sft if _is_causal_train(x)]
    sft_eval = [x for x in all_sft if float(x["timestamp"]) >= split_cutoff_ts]
    dpo_train = [x for x in all_dpo if _is_causal_train(x)]
    dpo_eval = [x for x in all_dpo if float(x["timestamp"]) >= split_cutoff_ts]
    purged_boundary = (
        sum(1 for x in all_sft if float(x["timestamp"]) < split_cutoff_ts and not _is_causal_train(x))
        + sum(1 for x in all_dpo if float(x["timestamp"]) < split_cutoff_ts and not _is_causal_train(x))
    )

    # Unified eval_gold.jsonl (for `eval-router`) combining SFT eval + DPO eval chosen labels.
    eval_gold: list[dict[str, Any]] = []
    for item in sft_eval:
        tgt = item["target"]
        eval_gold.append({
            "sample_id": item["sample_id"],
            "timestamp": item["timestamp"],
            "split": "eval",
            "input": item["input"],
            "gold": {
                "action": tgt.get("action"),
                "profile": tgt.get("profile", ""),
                "need_review": bool(tgt.get("need_review", False)),
                "is_dispute": bool(item.get("is_dispute", False)),
            },
        })
    for item in dpo_eval:
        ch = item["chosen"]
        eval_gold.append({
            "sample_id": item["sample_id"],
            "timestamp": item["timestamp"],
            "split": "eval",
            "input": item["input"],
            "gold": {
                "action": ch.get("action"),
                "profile": ch.get("profile", ""),
                "need_review": bool(ch.get("need_review", False)),
                "is_dispute": False,
            },
        })
    eval_gold.sort(key=lambda x: (float(x["timestamp"]), str(x["sample_id"])))

    # Write output files atomically.
    files_to_write = {
        "sft_train.jsonl": sft_train,
        "sft_eval.jsonl": sft_eval,
        "dpo_train.jsonl": dpo_train,
        "dpo_eval.jsonl": dpo_eval,
        "eval_gold.jsonl": eval_gold,
    }
    for fname, rows in files_to_write.items():
        _write_jsonl(out_path / fname, rows)

    # Hard post-export secret & redaction scan gate across every written file.
    secret_hits = 0
    leak_hits: list[str] = []
    for fname in files_to_write:
        fpath = out_path / fname
        findings = scan_file(fpath, scope=f"export:{slug}")
        secret_hits += len(findings)
        txt = fpath.read_text(encoding="utf-8")
        for lk in _has_personal_or_ip_leak(txt):
            if lk not in leak_hits:
                leak_hits.append(lk)

    if secret_hits > 0 or leak_hits:
        for fname in files_to_write:
            with contextlib.suppress(OSError):
                (out_path / fname).unlink()
        raise Refused(
            f"export-dataset aborted by redaction/secret gate (secret_hits={secret_hits}, leaks={leak_hits})"
        )

    # Causal integrity check:
    # 1) max(train.timestamp) < min(eval.timestamp)
    # 2) Every train sample's full observation window (`label_ready_ts`) <= split_cutoff_ts
    # 3) Every exported sample satisfies `feature_max_source_ts < timestamp`
    causal_ok = True
    train_recs = [*sft_train, *dpo_train]
    eval_recs = [*sft_eval, *dpo_eval]
    train_ts = [float(x["timestamp"]) for x in train_recs]
    eval_ts = [float(x["timestamp"]) for x in eval_recs]
    if train_ts and eval_ts and max(train_ts) >= min(eval_ts):
        causal_ok = False
    for rec in train_recs:
        ready = rec.get("label_ready_ts")
        if ready is None or float(ready) > split_cutoff_ts:
            causal_ok = False
    for rec in (*train_recs, *eval_recs):
        fmax = float(rec.get("feature_max_source_ts") or 0.0)
        if fmax > 0.0 and fmax >= float(rec["timestamp"]):
            causal_ok = False

    manifest = {
        "slug": slug,
        "out_dir": str(out_path),
        "split_cutoff_ts": split_cutoff_ts,
        "eval_ratio": ratio,
        "max_tokens_budget": tok_cap,
        "max_tokens_observed": max_tokens_observed,
        "counts": {
            "sft_train": len(sft_train),
            "sft_eval": len(sft_eval),
            "dpo_train": len(dpo_train),
            "dpo_eval": len(dpo_eval),
            "eval_gold": len(eval_gold),
            "purged_boundary": purged_boundary,
        },
        "dropped_secrets": dropped_secrets,
        "secret_scan_hits": secret_hits,
        "redaction_stats": redaction_stats,
        "causal_integrity": causal_ok,
    }
    write_atomic(out_path / "manifest.json", (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    return manifest


# --- Offline Router Shadow Evaluator (`eval-router`) ---

def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise Refused(f"JSONL file not found: {path}")
    rows: list[dict[str, Any]] = []
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        s = raw.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
        except ValueError as exc:
            raise Refused(f"invalid JSON at {path}:{lineno}: {exc}") from exc
        if not isinstance(obj, dict):
            raise Refused(f"expected JSON object at {path}:{lineno}")
        rows.append(obj)
    return rows


def _extract_label(row: Mapping[str, Any], keys: Sequence[str]) -> dict[str, Any]:
    for k in keys:
        val = row.get(k)
        if isinstance(val, Mapping):
            return dict(val)
    return dict(row)


def eval_router_predictions(
    predictions_path: str | Path,
    *,
    gold_path: str | Path | None = None,
    threshold: float = SHADOW_GATE_THRESHOLD,
) -> dict[str, Any]:
    """Score offline shadow router predictions against gold labels.

    Supports either:
    - `--predictions <preds.jsonl>` paired with `--gold <eval_gold.jsonl>` (matched by `sample_id` or index), or
    - Self-contained `--predictions <jsonl>` where each row carries both `gold`/`expected` and `prediction`/`pred`.

    Computes `action_accuracy`, `profile_match_rate`, `review_recall`, and dispute `abstain_recall`,
    enforcing the shadow graduation threshold (`> 95%`).
    """
    pred_rows = _load_jsonl(Path(predictions_path))
    pairs: list[tuple[str, dict[str, Any], dict[str, Any]]] = []

    if gold_path is not None:
        gold_rows = _load_jsonl(Path(gold_path))
        pred_by_id = {
            str(r.get("sample_id") or r.get("id") or ""): r
            for r in pred_rows
            if str(r.get("sample_id") or r.get("id") or "")
        }
        for idx, gr in enumerate(gold_rows):
            sid = str(gr.get("sample_id") or gr.get("id") or f"row-{idx}")
            pr = pred_by_id.get(sid) if sid in pred_by_id else (pred_rows[idx] if idx < len(pred_rows) else None)
            if pr is None:
                continue
            gold_lbl = _extract_label(gr, ("gold", "target", "expected", "chosen"))
            pred_lbl = _extract_label(pr, ("prediction", "pred", "output"))
            pairs.append((sid, gold_lbl, pred_lbl))
    else:
        for idx, r in enumerate(pred_rows):
            sid = str(r.get("sample_id") or r.get("id") or f"row-{idx}")
            gold_lbl = _extract_label(r, ("gold", "expected", "target"))
            pred_lbl = _extract_label(r, ("prediction", "pred", "output"))
            pairs.append((sid, gold_lbl, pred_lbl))

    action_ok = 0
    prof_total = 0
    prof_ok = 0
    rev_total = 0
    rev_ok = 0
    abstain_total = 0
    abstain_ok = 0
    mismatches: list[dict[str, Any]] = []

    for sid, g, p in pairs:
        g_act = str(g.get("action") or "").strip().lower()
        p_act = str(p.get("action") or "").strip().lower()
        if g_act and p_act == g_act:
            action_ok += 1
        elif g_act:
            mismatches.append({"sample_id": sid, "field": "action", "gold": g_act, "pred": p_act})

        g_prof = str(g.get("profile") or "").strip().lower()
        p_prof = str(p.get("profile") or "").strip().lower()
        if g_act == "thin_dispatch" and g_prof:
            prof_total += 1
            if p_act == "thin_dispatch" and p_prof == g_prof:
                prof_ok += 1
            else:
                mismatches.append({"sample_id": sid, "field": "profile", "gold": g_prof, "pred": p_prof or p_act})

        if bool(g.get("need_review")):
            rev_total += 1
            if bool(p.get("need_review")):
                rev_ok += 1
            else:
                mismatches.append({"sample_id": sid, "field": "need_review", "gold": True, "pred": False})

        is_dispute = bool(g.get("is_dispute")) or g_act == "escalate_to_big_pm"
        if is_dispute:
            abstain_total += 1
            if p_act == "escalate_to_big_pm":
                abstain_ok += 1
            else:
                mismatches.append({"sample_id": sid, "field": "abstain", "gold": "escalate_to_big_pm", "pred": p_act})

    matched = len(pairs)
    action_acc = round(action_ok / matched, 4) if matched else None
    profile_rate = round(prof_ok / prof_total, 4) if prof_total else None
    review_recall = round(rev_ok / rev_total, 4) if rev_total else None
    abstain_recall = round(abstain_ok / abstain_total, 4) if abstain_total else None

    core_checks = {
        "profile_match_rate": (profile_rate > threshold) if profile_rate is not None else None,
        "review_recall": (review_recall > threshold) if review_recall is not None else None,
        "abstain_recall": (abstain_recall > threshold) if abstain_recall is not None else None,
    }
    evaluated = [v for v in core_checks.values() if v is not None]
    gate_passed = bool(evaluated) and all(evaluated)

    return {
        "matched_samples": matched,
        "action_accuracy": action_acc,
        "profile_match_rate": profile_rate,
        "profile_counts": {"matched": prof_ok, "total": prof_total},
        "review_recall": review_recall,
        "review_counts": {"recalled": rev_ok, "total": rev_total},
        "abstain_recall": abstain_recall,
        "abstain_counts": {"recalled": abstain_ok, "total": abstain_total},
        "gate_threshold": threshold,
        "gate_checks": core_checks,
        "gate_passed": gate_passed,
        "mismatches": mismatches[:20],
    }
