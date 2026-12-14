"""Data flywheel core engine (M1 + M2): micro-structured review finding parser, incremental SQLite
causal attribution spine (`flywheel.sqlite3`), four-hop PM relay latency aggregation, and read-only
path-hints matching. Layer 2.

Zero extra PM wakes, zero Layer 3/4 imports (thread-level token/USD costs are passed in by Layer 4
via `FlywheelStore.sync(costs=...)`).
"""
from __future__ import annotations

from collections import defaultdict
import contextlib
import datetime
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import sqlite3
import time
from typing import Any, Callable, Iterable, Mapping, Sequence

from ..context import Context
from ..home import ProjectFiles, project_slug
from ..ledger.plan import step_anchor
from ..ledger.task import task_number
from ..osutil import clip
from ..store import file_lock, lock_file, unlock_file, valid_slug
from .diff_policy import (
    SMALL_SOURCE,
    SMALL_TOTAL,
    inspect_branch_diff,
    parse_numstat_z_entries,
    risk_paths,
    side_file,
    ui_file,
)

SCHEMA_VERSION = "1"

VALID_FINDING_CATEGORIES = frozenset({"scope", "redline", "correctness", "arch", "ui", "test"})
CLOSED_TASK_STATUSES = frozenset({"merged", "done", "released", "abandoned"})
REWORK_WINDOW_SECONDS = 48 * 3600
REWORK_MAX_SUBSEQUENT_TASKS = 15

# Mirror of `events/deliver.py` three-state verdict patterns (kept in Layer 2 to respect layering).
_VERDICT_PREFIX = (
    r"(?:\*\*|__|`)*\s*"
    r"(?:(?:none|verdict|(?:(?:审查|复审)\s*)?结论)\s*(?:\*\*|__)?\s*[:：]\s*"
    r"|复审(?:\s*[:：])?\s*)?"
    r"(?:\*\*|__|`)?\s*"
)
_PASSED_RE = re.compile(rf"\s*{_VERDICT_PREFIX}(?:无阻塞|no\s+blockers?\b)", re.I)
_SOFT_PASS_NITS_INLINE = (
    r"(?:(?:有|带|含|附|存在|[1-9]\d*\s*[处个条点项]?|[一二两三四五六七八九十]+\s*[处个条点项]?)\s*(?:非阻塞|轻微)?小修(?:建议)?"
    r"|[（(]\s*(?:非阻塞|轻微)?小修(?:建议)?"
    r"|非阻塞建议"
    r"|(?<!\bno\s)(?<!\bno-)(?<!\bzero\s)(?<!\b0\s)(?<!\bwithout\s)\bnits?\b"
    r"(?!\s*[-–]\s*free\b|\s*[:=：]\s*(?:none|0|no\b|无)))"
)
_SOFT_PASS_HIST_OR_NEG_LB = (
    r"(?<!上一轮)(?<!上轮)(?<!前一轮)(?<!前轮)(?<!此前)(?<!之前)(?<!先前)(?<!历史)"
    r"(?<!不)(?<!未)(?<!非)(?<!勿)(?<!无需)(?<!不必)(?<!没有)"
    r"(?<!\bnot\s)(?<!\bdon't\s)(?<!\bdo\snot\s)(?<!\bwon't\s)(?<!\bnever\s)"
)
_SOFT_PASS_NOT_RESOLVED = (
    r"(?![^\r\n。；;]*?(?:(?:现已|均已|都已|已(?:经|全部|验证|经全部|全部验证)?)(?:修|处理|解决|落地|闭环|完成|验证|改)"
    r"|全部(?:修|处理|解决|落地)|\b(?:fixed|resolved|addressed|handled)\b))"
)
_SOFT_PASS_FOLLOWUP = (
    rf"{_SOFT_PASS_HIST_OR_NEG_LB}"
    r"(?:建议(?:先?退回|打回|合[入并]前(?:先|小){0,2}修)"
    r"|\b(?:suggest|recommend)\s+(?:fixing\s+before\s+merg|sending\s+back|returning\s+to\s+worker))"
    rf"{_SOFT_PASS_NOT_RESOLVED}"
)
_SAME_PARAGRAPH = r"(?:\r?\n(?![ \t]*\r?\n)|[^\r\n])*?"
_SOFT_PASS_RE = re.compile(
    rf"\s*(?:{_VERDICT_PREFIX}(?:无硬阻塞|no\s+hard\s+blockers?\b)"
    rf"|{_VERDICT_PREFIX}(?:无阻塞|no\s+blockers?\b)"
    rf"(?:[^\r\n]*{_SOFT_PASS_NITS_INLINE}|{_SAME_PARAGRAPH}{_SOFT_PASS_FOLLOWUP}))",
    re.I,
)

# Known source/config/doc extensions matching `memory/dream.py` for path extraction.
_KNOWN_EXTS = (
    "py", "pyi", "js", "mjs", "cjs", "ts", "tsx", "jsx",
    "rs", "go", "java", "kt", "c", "h", "cpp", "hpp", "cc",
    "rb", "php", "sh", "bash", "zsh", "ps1", "cmd", "bat",
    "css", "scss", "html", "vue", "svelte",
    "json", "yaml", "yml", "toml", "ini", "cfg",
    "md", "txt", "sql", "proto", "swift", "m", "mm", "cs", "lua", "ex", "exs", "zig", "nix",
)
_EXT_ALT = "|".join(_KNOWN_EXTS)
_URL_RE = re.compile(r"https?://\S+", re.I)
_PATH_SEG = r"[A-Za-z0-9_@.-]+"
_PATH_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_./~$-])"
    r"(?P<path>(?:~/|\.{1,2}/|/)?(?:" + _PATH_SEG + r"/)*[A-Za-z0-9_@.-]+\.(?:" + _EXT_ALT + r"))"
    r"(?::(?P<line>\d+)(?:-\d+)?)?"
    r"(?![A-Za-z0-9_])",
    re.I,
)
_DIR_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_./~$-])"
    r"(?P<dir>[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*)/?"
    r"(?![A-Za-z0-9_./-])"
)

# Structured finding lines:
#   1. [<category>] <path[:line]> — <summary>
#   - [test-fix] <path[:line]> — <summary>
_TEST_FIX_LINE_RE = re.compile(
    r"^\s*(?:[-*•]|\d+[.)、])?\s*\[test-fix\]\s*"
    r"(?:`?(?P<path>(?:\./)?(?:[A-Za-z0-9_@.-]+/)*[A-Za-z0-9_@.-]+\.(?:" + _EXT_ALT + r"))(?::(?P<line>\d+)(?:-\d+)?)?`?\s*)?"
    r"(?:[—–\-:：]{1,2}\s*)?(?P<summary>.*)$",
    re.I,
)
_STRUCTURED_FINDING_RE = re.compile(
    r"^\s*(?:[-*•]|\d+[.)、])?\s*\[(?P<cat>[A-Za-z_-]+)\]\s*"
    r"(?:`?(?P<path>(?:\./)?(?:[A-Za-z0-9_@.-]+/)*[A-Za-z0-9_@.-]+\.(?:" + _EXT_ALT + r"))(?::(?P<line>\d+)(?:-\d+)?)?`?\s*)?"
    r"(?:(?:[—–]|--|(?<=\s)-(?=\s)|[:：])\s*)(?P<summary>.+)$",
    re.I,
)
_LIST_ITEM_RE = re.compile(r"^\s*(?:(?P<num>\d+)[.)、]|[-*•])\s+(?P<body>.+)$")
_HEADER_ONLY_RE = re.compile(
    r"^(?:\*\*|__|`)?(?:"
    r"(?:(?:none|verdict|(?:(?:审查|复审)\s*)?结论)\s*[:：]\s*)?"
    r"(?:无阻塞|no\s+blockers?|无硬阻塞(?:[（(][^）)]*[）)])?|no\s+hard\s+blockers?(?:\s*\([^)]*\))?)"
    r"|(?:阻塞(?:问题)?|blockers?|小修建议|nits)\s*[:：]?"
    r")(?:\*\*|__|`)?[.。!！:：]*$",
    re.I,
)

# Timeline & attribution log markers
_STATUS_PREFIX_RE = re.compile(
    r"^(?:[a-z_]+=[^,;]*,\s*)*status=([^,;\s]+)(?:,\s*[^;]*)?(?:(?:;\s*|\s+)(.*))?$",
    re.S,
)
_COMMIT_IN_LOG_RE = re.compile(r"\bcommit=([0-9a-f]{6,40})\b", re.I)
_PM_APPROVE_RE = re.compile(
    r"(?:PM\s+approved\s+merge|PM\s*批准合并|auto-triage\s+approved\s+merge|"
    r"(?:规则)?自动分流批准合并|自动批准合并|自动放行|auto-triage\s*自动批准)"
    r"(?:[^(\n（]*[（(]\s*([0-9a-f]{6,40})\s*->)?",
    re.I,
)
_LAND_VERIFY_FAIL_RE = re.compile(r"(?:^|\b)land\s*[:：]\s*(?:check\s+failed|检查失败)", re.I)
_REVIEW_START_RE = re.compile(r"(?:review\s+started|开始审查)\s*[（(]([^）)]+)[）)]", re.I)
_DISPATCH_PROFILE_RE = re.compile(
    r"(?:dispatched\s+to|派发到)\s+\S+\s*[（(]([a-z0-9_-]+)\s*[:：]",
    re.I,
)
_NON_CLARIFICATION_BLOCK_RE = re.compile(
    r"\b(?:quota|rate[\s_-]?limit|auth|login|oauth|token\s+expired|stall|land\b|escalat|429|503|timeout)\b"
    r"|配额|限流|鉴权|登录|卡屏|卡死|升档|pm\.py\s+land",
    re.I,
)
_ADVISE_LOG_RE = re.compile(r"\bpm\.py\s+advise\b|\badvisor\b|顾问建议", re.I)
_FIX_TASK_RE = re.compile(
    r"\b(?:fix|fixes|fixed|revert|reverted|regression(?!\s+tests?\b)|hotfix|bugfix|patch)\b"
    r"|修复|修补|回滚(?!\s*(?:UI|状态|机制|能力|逻辑|按钮))|回归(?!测试|用例|单测)|漏掉|遗漏|漏修|补修|热修|返工",
    re.I,
)
_FIX_BRANCH_RE = re.compile(r"^(?:fix|hotfix|bugfix|revert|patch)[/_-]", re.I)
_NON_REWORK_BRANCH_RE = re.compile(r"^(?:sync|mirror|release|deploy)[/_-]", re.I)
_USER_ASK_HEADER_RE = re.compile(r"^(?:what\s+the\s+user\s+asked(?:\s*\(verbatim\))?|用户原话)\s*[:：]\s*$", re.I)
_BRIEF_NEXT_SECTION_RE = re.compile(
    r"^(?:attachments?|附件|recent\s+conversation\s+pointers|最近对话出处|pm\s+note|pm\s*补充|"
    r"investigation\s*&\s*working\s+rules|调查与开工要求|red\s+lines|红线|reporting\b|汇报|##\s*memory\b)",
    re.I,
)
_EMPTY_ASK_VALUES = frozenset({"(none)", "（无）", "none", "无"})
_DEPLOY_TITLE_RE = re.compile(r"\b(?:deploy|release|rollout|publish)\b|部署|发版|上线", re.I)
_HARNESS_TAG_RE = re.compile(
    r"<\s*/?\s*(?:hc|system-reminder|task-notification|pasted_content|user-prompt-submit-hook|antml[:_]\w*)\b[^>]*>"
    r"|\[from\s+pm\.py[^\]]*\]"
    r"|(?:〔占用提示〕|\[Occupation hint\])[^\n]*",
    re.I,
)

# Non-trivial code line filter for FN_REWORK line intersection
_TRIVIAL_LINES = frozenset({
    "{", "}", "(", ")", "[", "]", ";", ",", "},", "),", "],", "});", "]);",
    "pass", "return", "break", "continue", "else:", "try:", "finally:",
    "else", "try", "finally", "end", "fi", "done", "esac", "do", "then",
})
_COMMENT_PREFIXES = ("#", "//", "/*", "*/", "*", "--", "<!--")

# Relay tool command classification
_RELAY_CMD_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("dispatch", re.compile(r"\bpm\.py\s+dispatch\b|\bdispatch\b|派活|派发", re.I)),
    ("approve", re.compile(r"\bpm\.py\s+approve\b|\bapprove\b|批准合", re.I)),
    ("review", re.compile(r"\bpm\.py\s+review\b|\bcode\s+review\b|发起审查|开审", re.I)),
    ("update_send", re.compile(r"\bpm\.py\s+update\b[^\n]*--send\b", re.I)),
    ("escalate", re.compile(r"\bpm\.py\s+escalate\b|\bescalate\b|升档", re.I)),
    ("send", re.compile(r"\bpm\.py\s+send\b", re.I)),
)
_TARGET_ENGINE_RE = re.compile(r"\b(claude|codex|agy|pi)\b", re.I)
_ASYNC_FLAG_RE = re.compile(r"(?:--async\b|\basync\b)", re.I)
_BUSY_HOLD_RE = re.compile(r"busy|working|active|turn", re.I)
_SEG_NAME_RE = re.compile(r"^mailbox\.(\d{4,})\.jsonl$")


def _strip_verdict_prefix(raw: Any) -> str:
    m = re.match(r"^(?:[a-z_]+=[^,;]*,\s*)*status=[^;]*;\s*(.*)$", str(raw or "").strip(), re.S)
    return (m.group(1) if m else str(raw or "")).strip()


def classify_review_verdict(raw: Any) -> str:
    """Classify a review report as `'passed'`, `'soft_pass'`, or `'blockers'`."""
    body = _strip_verdict_prefix(raw)
    if not body:
        return "blockers"
    if _SOFT_PASS_RE.match(body):
        return "soft_pass"
    if _PASSED_RE.match(body):
        return "passed"
    return "blockers"


def normalize_rel_path(raw: str) -> str:
    """Normalize a repository-relative path to POSIX form without leading `./`; return `''` if unsafe."""
    s = str(raw or "").strip().strip("`'\"()[]（）【】")
    if not s:
        return ""
    s = s.replace("\\", "/")
    while s.startswith("./"):
        s = s[2:]
    s = s.rstrip("/")
    if not s or s.startswith("/") or s.startswith("~") or ".." in s.split("/"):
        return ""
    if re.match(r"^[A-Za-z]:/", s):
        return ""
    return s


def module_prefix_of(path: str) -> str:
    """Return the first two meaningful directory components of a repo-relative path."""
    norm = normalize_rel_path(path)
    if not norm:
        return ""
    parts = [p for p in norm.split("/") if p]
    if not parts:
        return ""
    if len(parts) >= 7 and parts[:5] == ["mods", "pm-dash", "skill", "scripts", "pmlib"]:
        return f"pmlib/{parts[5]}"
    if len(parts) == 6 and parts[:5] == ["mods", "pm-dash", "skill", "scripts", "pmlib"]:
        return "pmlib"
    if parts[0] == "src" and len(parts) >= 4:
        return "/".join(parts[:3])
    if len(parts) >= 3:
        return "/".join(parts[:2])
    if len(parts) == 2:
        return parts[0]
    return "(root)"


def _extract_first_rel_path(text: str) -> tuple[str, int | None]:
    cleaned = _URL_RE.sub(" ", text or "")
    for m in _PATH_TOKEN_RE.finditer(cleaned):
        raw_p = m.group("path")
        norm = normalize_rel_path(raw_p)
        if not norm:
            continue
        line_s = m.group("line")
        line_no = int(line_s) if line_s and line_s.isdigit() else None
        return norm, line_no
    return "", None


def parse_review_findings(report_text: Any) -> list[dict[str, Any]]:
    """Parse micro-structured review findings (`1. [<category>] <path[:line]> — <summary>` and `[test-fix]`),
    gracefully degrading legacy free-text findings to `category='untyped'`."""
    body = _strip_verdict_prefix(report_text)
    if not body:
        return []
    verdict = classify_review_verdict(body)
    lines = body.splitlines()
    findings: list[dict[str, Any]] = []

    def _append(category: str, file_path: str, line_no: int | None, summary: str) -> None:
        clean_sum = clip(" ".join(str(summary or "").split()), 300)
        if not clean_sum and not file_path:
            return
        norm_p = normalize_rel_path(file_path) if file_path else ""
        findings.append({
            "finding_idx": len(findings) + 1,
            "category": category,
            "file_path": norm_p,
            "line_no": line_no,
            "module_prefix": module_prefix_of(norm_p) if norm_p else "",
            "summary": clean_sum or norm_p,
        })

    if verdict == "passed":
        for raw_ln in lines:
            m_tf = _TEST_FIX_LINE_RE.match(raw_ln)
            if m_tf:
                p = m_tf.group("path") or ""
                ln_s = m_tf.group("line")
                ln_no = int(ln_s) if ln_s and ln_s.isdigit() else None
                summ = (m_tf.group("summary") or "").strip()
                if not p:
                    p, ln_no = _extract_first_rel_path(summ)
                _append("test-fix", p, ln_no, summ)
        return findings

    # Group list/structured items (joining wrapped continuation lines for legacy multi-line bullets).
    grouped: list[str] = []
    for idx, raw_ln in enumerate(lines):
        stripped = raw_ln.strip()
        if not stripped:
            continue
        if idx == 0 and _HEADER_ONLY_RE.match(stripped):
            continue
        if _HEADER_ONLY_RE.match(stripped) and not grouped:
            continue
        is_new_item = bool(
            _TEST_FIX_LINE_RE.match(raw_ln)
            or _STRUCTURED_FINDING_RE.match(raw_ln)
            or _LIST_ITEM_RE.match(raw_ln)
        )
        if is_new_item or not grouped:
            grouped.append(stripped)
        else:
            grouped[-1] = f"{grouped[-1]} {stripped}"

    for entry in grouped:
        m_tf = _TEST_FIX_LINE_RE.match(entry)
        if m_tf:
            p = m_tf.group("path") or ""
            ln_s = m_tf.group("line")
            ln_no = int(ln_s) if ln_s and ln_s.isdigit() else None
            summ = (m_tf.group("summary") or "").strip()
            if not p:
                p, ln_no = _extract_first_rel_path(summ)
            _append("test-fix", p, ln_no, summ)
            continue

        m_st = _STRUCTURED_FINDING_RE.match(entry)
        if m_st:
            raw_cat = (m_st.group("cat") or "").strip().lower()
            cat = raw_cat if raw_cat in VALID_FINDING_CATEGORIES else ("test-fix" if raw_cat == "test-fix" else "untyped")
            p = m_st.group("path") or ""
            ln_s = m_st.group("line")
            ln_no = int(ln_s) if ln_s and ln_s.isdigit() else None
            summ = (m_st.group("summary") or "").strip()
            if not p:
                p, ln_no = _extract_first_rel_path(summ)
            _append(cat, p, ln_no, summ)
            continue

        m_li = _LIST_ITEM_RE.match(entry)
        item_text = (m_li.group("body") if m_li else entry).strip()
        if _HEADER_ONLY_RE.match(item_text):
            continue
        p, ln_no = _extract_first_rel_path(item_text)
        _append("untyped", p, ln_no, item_text)

    return findings


def _sanitize_hint_text(text: str) -> str:
    cleaned = _HARNESS_TAG_RE.sub("", str(text or ""))
    return " ".join(cleaned.split()).strip()


def extract_mentioned_paths(text: str, *, repo: str | Path | None = None) -> list[str]:
    """Extract normalized repo-relative paths (and existing 2+ segment repo dirs) mentioned in brief text."""
    cleaned = _URL_RE.sub(" ", str(text or ""))
    if not cleaned.strip():
        return []
    repo_root: Path | None = None
    if repo:
        with contextlib.suppress(OSError):
            rp = Path(repo).resolve()
            if rp.is_dir():
                repo_root = rp

    out: list[str] = []
    seen: set[str] = set()

    def _add(p: str) -> None:
        if p and p not in seen:
            seen.add(p)
            out.append(p)

    for m in _PATH_TOKEN_RE.finditer(cleaned):
        raw = m.group("path")
        if raw.startswith("~") or "$" in raw:
            continue
        if raw.startswith("/") or re.match(r"^[A-Za-z]:[\\/]", raw):
            if repo_root is not None:
                with contextlib.suppress(OSError, ValueError):
                    rel = Path(raw).resolve().relative_to(repo_root).as_posix()
                    norm = normalize_rel_path(rel)
                    if norm:
                        _add(norm)
            continue
        norm = normalize_rel_path(raw)
        if norm:
            _add(norm)

    if repo_root is not None:
        for m in _DIR_TOKEN_RE.finditer(cleaned):
            cand = normalize_rel_path(m.group("dir"))
            if not cand or cand in seen:
                continue
            with contextlib.suppress(OSError):
                target = (repo_root / cand).resolve()
                target.relative_to(repo_root)
                if target.is_dir():
                    _add(cand + "/")
    return out


def _glob_to_regex(pattern: str) -> re.Pattern[str] | None:
    norm = str(pattern or "").strip().replace("\\", "/")
    while norm.startswith("./"):
        norm = norm[2:]
    if not norm or norm.startswith("/") or ".." in norm.split("/"):
        return None
    if norm.endswith("/"):
        norm = norm + "**"
    regex_parts: list[str] = ["^"]
    i, n = 0, len(norm)
    while i < n:
        ch = norm[i]
        if ch == "*":
            if i + 1 < n and norm[i + 1] == "*":
                if i + 2 < n and norm[i + 2] == "/":
                    regex_parts.append("(?:.+/)?")
                    i += 3
                else:
                    regex_parts.append(".*")
                    i += 2
            else:
                regex_parts.append("[^/]*")
                i += 1
        elif ch == "?":
            regex_parts.append("[^/]")
            i += 1
        else:
            regex_parts.append(re.escape(ch))
            i += 1
    regex_parts.append("$")
    try:
        return re.compile("".join(regex_parts))
    except re.error:
        return None


def _glob_matches_path(path: str, pattern: str) -> bool:
    pat = str(pattern or "").strip().replace("\\", "/")
    while pat.startswith("./"):
        pat = pat[2:]
    if not pat or pat.startswith("/") or ".." in pat.split("/"):
        return False

    raw_p = str(path or "").strip().replace("\\", "/")
    is_dir = raw_p.endswith("/")
    norm_p = normalize_rel_path(raw_p)
    if not norm_p:
        return False

    if is_dir:
        prefix = norm_p + "/"
        if pat.startswith(prefix) or pat.rstrip("/") == norm_p:
            return True
        rx = _glob_to_regex(pat)
        return bool(rx and rx.match(norm_p + "/_"))

    rx = _glob_to_regex(pat)
    if rx is not None and rx.match(norm_p):
        return True

    # Support matching bare filename mention (e.g. `deliverer.py`) against a specific file glob.
    if "/" not in norm_p and "*" not in pat and "?" not in pat:
        return PurePosixPath(pat).name == norm_p
    # Support matching repository-prefixed path (e.g. `mods/pm-dash/skill/scripts/pmlib/events/deliverer.py`)
    # when glob is written from a sub-root (`pmlib/events/deliverer.py`) or vice versa.
    if "/" in pat and not pat.startswith("*"):
        rx_suffix = _glob_to_regex("**/" + pat)
        if rx_suffix is not None and rx_suffix.match(norm_p):
            return True
    return False


def load_path_hints(hints_path: Path | str) -> list[dict[str, Any]]:
    """Read `projects/<slug>/flywheel/path-hints.json` safely, returning `[]` when absent or malformed."""
    p = Path(hints_path)
    if not p.is_file():
        return []
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if isinstance(raw, dict):
        items = raw.get("hints")
        return [x for x in items if isinstance(x, dict)] if isinstance(items, list) else []
    if isinstance(raw, list):
        return [x for x in raw if isinstance(x, dict)]
    return []


def _safe_nonneg_int(val: Any, default: int = 0) -> int:
    """Safely parse a non-negative integer from untrusted JSON fields, returning `default` on invalid/non-finite values."""
    if isinstance(val, bool) or val is None:
        return default
    if isinstance(val, int):
        return max(0, val)
    if isinstance(val, float):
        if not math.isfinite(val):
            return default
        try:
            return max(0, int(val))
        except (ValueError, TypeError, OverflowError):
            return default
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return default
        try:
            num = float(s)
            if not math.isfinite(num):
                return default
            return max(0, int(num))
        except (ValueError, TypeError, OverflowError):
            return default
    return default


def _extract_user_ask_from_brief(brief_path: str, *, max_bytes: int = 8192) -> str:
    """Extract only the explicit user-verbatim ask block from a thin-brief file (never template boilerplate)."""
    raw_path = str(brief_path or "").strip()
    if not raw_path or "\n" in raw_path or len(raw_path) >= 1024:
        return ""
    p = Path(raw_path)
    if not p.is_file():
        return ""
    try:
        with open(p, "rb") as fh:
            text = fh.read(max_bytes).decode("utf-8", errors="replace")
    except OSError:
        return ""
    in_ask = False
    kept: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not in_ask:
            if _USER_ASK_HEADER_RE.match(stripped):
                in_ask = True
            continue
        if _BRIEF_NEXT_SECTION_RE.match(stripped):
            break
        if stripped and stripped.lower() not in _EMPTY_ASK_VALUES:
            kept.append(stripped)
    return "\n".join(kept).strip()


def match_path_hints(
    paths: Sequence[str],
    role: str,
    *,
    hints_path: Path | str | None = None,
    hints_data: Mapping[str, Any] | Sequence[Mapping[str, Any]] | None = None,
    max_items: int = 3,
    max_chars: int = 400,
) -> list[dict[str, Any]]:
    """Read-only path matcher for `path-hints.json` supporting `check` (worker + reviewer) and
    `do_not_flag` (reviewer only), ranked by `hits * 0.85^(clean_passes / 5)` with item/char caps."""
    clean_paths = [str(p).strip() for p in (paths or ()) if str(p or "").strip()]
    role_norm = str(role or "").strip().lower()
    if not clean_paths or role_norm not in ("worker", "reviewer") or max_items <= 0 or max_chars <= 0:
        return []

    if hints_data is not None:
        if isinstance(hints_data, Mapping):
            raw_hints = hints_data.get("hints")
            entries = [dict(x) for x in raw_hints if isinstance(x, Mapping)] if isinstance(raw_hints, list) else []
        else:
            entries = [dict(x) for x in hints_data if isinstance(x, Mapping)]
    elif hints_path is not None:
        entries = load_path_hints(hints_path)
    else:
        return []

    scored: list[tuple[float, int, str, dict[str, Any]]] = []
    for h in entries:
        status = str(h.get("status") or "active").strip().lower()
        if status != "active":
            continue
        kind = str(h.get("kind") or "check").strip().lower()
        if kind not in ("check", "do_not_flag"):
            continue
        if role_norm == "worker" and kind != "check":
            continue
        roles = h.get("roles")
        if isinstance(roles, (list, tuple)):
            role_set = {str(r).strip().lower() for r in roles}
            if role_norm not in role_set:
                continue
        else:
            if role_norm == "worker" and kind == "do_not_flag":
                continue
        globs = h.get("globs")
        if not isinstance(globs, (list, tuple)) or not globs:
            continue
        matched = [p for p in clean_paths if any(_glob_matches_path(p, str(g)) for g in globs)]
        if not matched:
            continue
        text = _sanitize_hint_text(str(h.get("text") or ""))
        if not text:
            continue
        hits = _safe_nonneg_int(h.get("hits"), 0)
        clean_passes = _safe_nonneg_int(h.get("clean_passes_since_last_hit"), 0)
        score = float(hits) * (0.85 ** (float(clean_passes) / 5.0))
        hid = str(h.get("id") or "")
        scored.append((
            score,
            hits,
            hid,
            {
                "id": hid,
                "kind": kind,
                "category": str(h.get("category") or "untyped"),
                "text": text,
                "hits": hits,
                "clean_passes_since_last_hit": clean_passes,
                "score": round(score, 4),
                "matched_paths": matched,
            },
        ))

    scored.sort(key=lambda item: (-item[0], -item[1], item[2]))
    selected: list[dict[str, Any]] = []
    used_chars = 0
    # Reserve small header budget (~40 chars) when selecting items so formatted block stays within max_chars.
    header_reserve = 38
    for _score, _hits, _hid, item in scored:
        if len(selected) >= max_items:
            break
        tag = "[do-not-flag]" if item["kind"] == "do_not_flag" else "[check]"
        prefix_len = len(f"\n- {tag} ")
        rem = max_chars - header_reserve - used_chars - prefix_len
        if rem < 16:
            break
        txt = item["text"]
        if len(txt) > rem:
            if selected:
                break
            txt = clip(txt, rem)
        selected.append({**item, "text": txt})
        used_chars += prefix_len + len(txt)
    return selected


def format_path_hints(
    hints: Sequence[Mapping[str, Any]],
    *,
    role: str,
    max_chars: int = 400,
    tr: Callable[[str, str], str] | None = None,
) -> str:
    """Format matched path-hints into a compact prompt block guaranteed `<= max_chars` (empty if none)."""
    if not hints or max_chars <= 0:
        return ""
    if role == "worker":
        header = tr("Path-specific checks:", "路径防呆提示：") if tr else "Path-specific checks:"
    else:
        header = tr("Path-specific review hints:", "路径审查防呆：") if tr else "Path-specific review hints:"
    lines = [header]
    total = len(header)
    for h in hints:
        tag = "[do-not-flag]" if str(h.get("kind") or "") == "do_not_flag" else "[check]"
        txt = _sanitize_hint_text(str(h.get("text") or ""))
        if not txt:
            continue
        prefix = f"- {tag} "
        avail = max_chars - total - 1 - len(prefix)  # 1 for newline
        if avail < 12:
            break
        if len(txt) > avail:
            txt = clip(txt, avail)
        line = prefix + txt
        lines.append(line)
        total += 1 + len(line)
    if len(lines) <= 1:
        return ""
    return "\n".join(lines)[:max_chars]


# --- Timestamp helpers ---

def _parse_ts_epoch(raw: Any) -> float | None:
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return float(raw) / 1000.0 if raw > 1e11 else float(raw)
    s = str(raw or "").strip()
    if not s:
        return None
    norm = s[:-1] + "+00:00" if s.endswith("Z") else s
    norm = re.sub(r"\.(\d{6})\d+", r".\1", norm)
    for cand in (norm,):
        try:
            dt = datetime.datetime.fromisoformat(cand)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=datetime.datetime.now().astimezone().tzinfo)
            return dt.timestamp()
        except ValueError:
            pass
    for fmt, n in (("%Y-%m-%d %H:%M:%S", 19), ("%Y-%m-%d %H:%M", 16), ("%Y-%m-%d", 10)):
        if len(s) >= n:
            try:
                dt = datetime.datetime.strptime(s[:n], fmt)
                return dt.replace(tzinfo=datetime.datetime.now().astimezone().tzinfo).timestamp()
            except ValueError:
                continue
    return None


def _range_cutoff_iso(now_dt: datetime.datetime, range_name: str) -> tuple[str, int]:
    """Return `(iso_cutoff_str, epoch_ms_cutoff)` for `7d | 30d | all`."""
    if range_name == "7d":
        dt = now_dt - datetime.timedelta(days=7)
    elif range_name == "30d":
        dt = now_dt - datetime.timedelta(days=30)
    else:
        return "", 0
    local_dt = dt if dt.tzinfo is not None else dt.replace(tzinfo=datetime.datetime.now().astimezone().tzinfo)
    return dt.strftime("%Y-%m-%d %H:%M"), int(local_dt.timestamp() * 1000)


# --- Git helpers (strictly read-only) ---

def _is_nontrivial_code_line(line: str) -> bool:
    s = line.strip()
    if len(s) < 6:
        return False
    if s in _TRIVIAL_LINES:
        return False
    if s.startswith(_COMMENT_PREFIXES):
        return False
    return True


def _parse_unified0_lines(diff_text: str) -> tuple[set[str], set[str]]:
    """Extract `(added_nontrivial, removed_nontrivial)` sets from `git diff -U0` output."""
    added: set[str] = set()
    removed: set[str] = set()
    for ln in (diff_text or "").splitlines():
        if not ln:
            continue
        if ln.startswith("+++") or ln.startswith("---") or ln.startswith("@@"):
            continue
        if ln.startswith("+"):
            body = ln[1:].strip()
            if _is_nontrivial_code_line(body):
                added.add(body)
        elif ln.startswith("-"):
            body = ln[1:].strip()
            if _is_nontrivial_code_line(body):
                removed.add(body)
    return added, removed


def _sha_matches(a: str, b: str) -> bool:
    sa, sb = str(a or "").strip().lower(), str(b or "").strip().lower()
    if not sa or not sb:
        return False
    return sa == sb or sa.startswith(sb) or sb.startswith(sa)


def _file_matches_changed(finding_path: str, changed_files: Sequence[str]) -> bool:
    fp = normalize_rel_path(finding_path)
    if not fp:
        return False
    norm_changed = [normalize_rel_path(c) for c in changed_files if normalize_rel_path(c)]
    if fp in norm_changed:
        return True
    if "/" not in fp:
        return any(PurePosixPath(c).name == fp for c in norm_changed)
    suffix = "/" + fp
    return any(c.endswith(suffix) or fp.endswith("/" + c) for c in norm_changed)


def _is_deploy_or_readonly_task(task: Mapping[str, Any]) -> bool:
    mode = str(task.get("brief_mode") or "").strip().lower()
    if mode in ("readonly", "deploy"):
        return True
    kind = str(task.get("kind") or "").strip().lower()
    if kind in ("readonly", "deploy"):
        return True
    tags = task.get("tags")
    if isinstance(tags, (list, tuple)):
        tset = {str(t).strip().lower() for t in tags}
        if tset & {"deploy", "readonly"}:
            return True
    branch = str(task.get("branch") or "").strip()
    base = str(task.get("base") or "main").strip()
    if not branch or branch == base:
        return True
    title = str(task.get("title") or "")
    landed = task.get("landed")
    if not (isinstance(landed, Mapping) and landed.get("commit")) and _DEPLOY_TITLE_RE.search(title) and not branch:
        return True
    return False


def _has_review_step(task: Mapping[str, Any]) -> bool:
    for field in ("plan", "outer_plan"):
        raw = task.get(field)
        if isinstance(raw, list):
            for step in raw:
                if isinstance(step, Mapping) and step_anchor(step) == "review":
                    return True
    return False


def _initial_profile(task: Mapping[str, Any]) -> str:
    escs = task.get("escalations")
    if isinstance(escs, list) and escs:
        first = escs[0]
        if isinstance(first, Mapping):
            frm = str(first.get("from") or first.get("from_profile") or "").strip()
            if frm:
                return frm
    for entry in task.get("log") or ():
        if not isinstance(entry, Mapping):
            continue
        m = _DISPATCH_PROFILE_RE.search(str(entry.get("text") or ""))
        if m:
            return m.group(1).strip()
    worker = task.get("worker")
    if isinstance(worker, Mapping):
        return str(worker.get("profile") or "").strip()
    return ""


def _parse_review_start_meta(text: str) -> tuple[str, str]:
    """Extract `(reviewer_kind, reviewer_model)` from a `review started (...)` log line."""
    m = _REVIEW_START_RE.search(text or "")
    if not m:
        return "", ""
    inner = m.group(1).split(",", 1)[0].split("，", 1)[0].strip()
    parts = [p for p in inner.split() if p]
    if not parts:
        return "", ""
    kind = parts[0]
    if len(parts) >= 3 and parts[1] == "-p":
        # e.g. `pi -p openrouter model effort`
        model = parts[3] if len(parts) >= 4 else ""
    else:
        model = parts[1] if len(parts) >= 2 else ""
    return kind, model


def _percentile(values: Sequence[int | float], q: float) -> int:
    if not values:
        return 0
    s = sorted(values)
    idx = int(round((len(s) - 1) * q))
    idx = max(0, min(len(s) - 1, idx))
    return int(round(s[idx]))


# --- SQLite Schema & FlywheelStore ---

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS flywheel_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS task_cursors (
    task_id TEXT PRIMARY KEY,
    mtime_ns INTEGER NOT NULL,
    size INTEGER NOT NULL,
    review_mtime_ns INTEGER NOT NULL DEFAULT 0,
    review_size INTEGER NOT NULL DEFAULT 0,
    is_closed INTEGER NOT NULL,
    rework_checked_until_seq INTEGER DEFAULT 0
);

CREATE TABLE IF NOT EXISTS task_outcomes (
    task_id TEXT PRIMARY KEY,
    number INTEGER,
    repo TEXT,
    created_at TEXT,
    closed_at TEXT,
    final_status TEXT,
    initial_profile TEXT,
    final_profile TEXT,
    worker_kind TEXT,
    worker_model TEXT,
    had_review_step INTEGER,
    no_review INTEGER,
    auto_triaged INTEGER,
    small_diff INTEGER,
    source_lines INTEGER,
    total_lines INTEGER,
    ui_file_count INTEGER,
    risk_path_count INTEGER,
    top_modules_json TEXT,
    touched_paths_json TEXT,
    review_rounds INTEGER DEFAULT 0,
    escalations_count INTEGER DEFAULT 0,
    clarification_blocks INTEGER DEFAULT 0,
    advise_calls INTEGER DEFAULT 0,
    land_verify_fails INTEGER DEFAULT 0,
    reworked_within_48h INTEGER DEFAULT 0,
    rework_by_task TEXT,
    worker_tokens INTEGER DEFAULT 0,
    reviewer_tokens INTEGER DEFAULT 0,
    worker_usd REAL DEFAULT 0.0,
    reviewer_usd REAL DEFAULT 0.0,
    landed_commit TEXT DEFAULT '',
    is_code_task INTEGER DEFAULT 0,
    pm_caught INTEGER DEFAULT 0,
    title TEXT DEFAULT ''
);

CREATE TABLE IF NOT EXISTS review_rounds (
    review_id TEXT,
    round_no INTEGER,
    task_id TEXT NOT NULL,
    worker_profile TEXT,
    reviewer_kind TEXT,
    reviewer_model TEXT,
    since_sha TEXT,
    reviewed_sha TEXT,
    verdict TEXT,
    test_fix_commits INTEGER DEFAULT 0,
    pm_action TEXT,
    reviewer_usd REAL DEFAULT 0.0,
    reported_at TEXT,
    PRIMARY KEY (task_id, round_no)
);

CREATE TABLE IF NOT EXISTS review_findings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id TEXT NOT NULL,
    round_no INTEGER NOT NULL,
    finding_idx INTEGER NOT NULL,
    category TEXT NOT NULL,
    file_path TEXT,
    module_prefix TEXT,
    summary TEXT NOT NULL,
    outcome TEXT NOT NULL,
    fix_commit_sha TEXT
);

CREATE TABLE IF NOT EXISTS pm_relay_turns (
    turn_id TEXT PRIMARY KEY,
    turn_seq INTEGER,
    at_ms INTEGER NOT NULL,
    cause TEXT NOT NULL,
    pm_engine TEXT NOT NULL,
    pm_model TEXT NOT NULL,
    prompt_tokens INTEGER DEFAULT 0,
    cache_hit INTEGER DEFAULT 1,
    pre_busy INTEGER DEFAULT 0,
    hop1_queue_ms INTEGER DEFAULT 0,
    hop2_to_relay_ms INTEGER DEFAULT 0,
    hop3_tool_exec_ms INTEGER DEFAULT 0,
    hop4_reply_tail_ms INTEGER DEFAULT 0,
    steps_before_relay INTEGER DEFAULT 1,
    relay_cmd TEXT,
    is_async INTEGER DEFAULT 0,
    target_engine TEXT
);

CREATE INDEX IF NOT EXISTS idx_findings_task ON review_findings(task_id, round_no);
CREATE INDEX IF NOT EXISTS idx_findings_outcome ON review_findings(outcome);
CREATE INDEX IF NOT EXISTS idx_findings_module ON review_findings(module_prefix);
CREATE INDEX IF NOT EXISTS idx_outcomes_closed ON task_outcomes(closed_at);
CREATE INDEX IF NOT EXISTS idx_relay_at ON pm_relay_turns(at_ms);
"""


class FlywheelStore:
    """Incremental SQLite attribution ledger for one project (`projects/<slug>/flywheel.sqlite3`)."""

    def __init__(self, ctx: Context, *, slug: str, repo: str | Path = "") -> None:
        self.ctx = ctx
        self.slug = str(slug or "").strip()
        self.repo = str(repo or "").strip()
        if not self.slug and self.repo:
            self.slug = ctx.store.folder_project_slug(self.repo) or project_slug(self.repo)
        self.project_files: ProjectFiles = ctx.home.project(self.slug)
        self.db_path: Path = self.project_files.flywheel_db
        self.lock_path: Path = self.project_files.flywheel_dir / "flywheel.lock"

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(str(self.db_path), timeout=15.0)
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("PRAGMA synchronous=NORMAL")
        con.execute("PRAGMA busy_timeout=5000")
        con.executescript(_SCHEMA_SQL)
        row = con.execute("SELECT value FROM flywheel_meta WHERE key = 'schema_version'").fetchone()
        if row is None:
            con.execute("INSERT OR REPLACE INTO flywheel_meta(key, value) VALUES('schema_version', ?)", (SCHEMA_VERSION,))
        return con

    # --- Git inspection helpers ---

    def _git_commit_diff_stats(self, repo: str, commit_sha: str) -> dict[str, Any] | None:
        """Inspect a landed commit's diff against its first parent (exact merge/squash delta)."""
        if not repo or not commit_sha or not Path(repo).is_dir():
            return None
        resolved = self.ctx.git.run(repo, "rev-parse", "--verify", f"{commit_sha}^{{commit}}")
        if not resolved:
            return None
        parents_raw = self.ctx.git.run(repo, "rev-list", "--parents", "-n", "1", resolved) or ""
        parts = parents_raw.split()
        if len(parts) >= 2:
            base_parent = parts[1]
            numstat = self.ctx.git.run(repo, "-c", "core.quotepath=off", "diff", "--numstat", "-z", base_parent, resolved)
            deleted_raw = self.ctx.git.run(
                repo, "-c", "core.quotepath=off", "diff", "--name-only", "-z", "--diff-filter=D", base_parent, resolved
            ) or ""
        else:
            numstat = self.ctx.git.run(
                repo, "-c", "core.quotepath=off", "diff-tree", "--root", "--no-commit-id", "--numstat", "-z", "-r", resolved
            )
            deleted_raw = ""
        if numstat is None:
            return None
        entries = parse_numstat_z_entries(numstat)
        files = [(a, r, p, b) for a, r, p, b, _ in entries]
        deleted = [p for p in deleted_raw.split("\0") if p.strip()]
        source = [
            (a, r, p, b)
            for a, r, p, b, old_p in entries
            if (not side_file(p)) or (bool(old_p) and not side_file(old_p))
        ]
        binaries = [p for _, _, p, b, _ in entries if b]
        all_touched: list[str] = []
        ui_list: list[str] = []
        seen_ui: set[str] = set()
        for _, _, new_p, _, old_p in entries:
            norm_new = normalize_rel_path(new_p)
            if norm_new:
                all_touched.append(norm_new)
                if ui_file(norm_new) and norm_new not in seen_ui:
                    seen_ui.add(norm_new)
                    ui_list.append(norm_new)
            if old_p:
                norm_old = normalize_rel_path(old_p)
                if norm_old:
                    all_touched.append(norm_old)
                    if ui_file(norm_old) and norm_old not in seen_ui:
                        seen_ui.add(norm_old)
                        ui_list.append(norm_old)
        all_touched = list(dict.fromkeys(all_touched))
        risky = risk_paths(all_touched)
        total_lines = sum(f[0] + f[1] for f in files)
        source_lines = sum(f[0] + f[1] for f in source)
        small = (
            bool(files)
            and source_lines <= SMALL_SOURCE
            and total_lines <= SMALL_TOTAL
            and not deleted
            and not binaries
            and not ui_list
            and not risky
        )
        return {
            "resolved": resolved,
            "touched_paths": all_touched,
            "source_lines": source_lines,
            "total_lines": total_lines,
            "ui_file_count": len(ui_list),
            "risk_path_count": len(risky),
            "small_diff": 1 if small else 0,
        }

    def _git_changed_files_between(self, repo: str, sha_a: str, sha_b: str) -> list[str] | None:
        """Return files changed between `sha_a` and `sha_b` (excluding unrelated base-merge noise when possible)."""
        if not repo or not sha_a or not sha_b or not Path(repo).is_dir():
            return None
        ra = self.ctx.git.run(repo, "rev-parse", "--verify", f"{sha_a}^{{commit}}")
        rb = self.ctx.git.run(repo, "rev-parse", "--verify", f"{sha_b}^{{commit}}")
        if not ra or not rb:
            return None
        if ra == rb:
            return []
        # Check if there are merge commits in ra..rb; if purely linear, direct diff is exact and fast.
        merges = self.ctx.git.run(repo, "rev-list", "--merges", f"{ra}..{rb}")
        if merges:
            # Collect files touched by non-merge commits in ra..rb so merging base doesn't mask findings.
            commits_raw = self.ctx.git.run(repo, "rev-list", "--no-merges", f"{ra}..{rb}") or ""
            changed: list[str] = []
            seen: set[str] = set()
            for c in commits_raw.splitlines():
                c = c.strip()
                if not c:
                    continue
                out = self.ctx.git.run(
                    repo, "-c", "core.quotepath=off", "diff-tree", "--no-commit-id", "--name-only", "-r", "-z", c
                ) or ""
                for p in out.split("\0"):
                    norm = normalize_rel_path(p)
                    if norm and norm not in seen:
                        seen.add(norm)
                        changed.append(norm)
            return changed
        out = self.ctx.git.run(repo, "-c", "core.quotepath=off", "diff", "--name-only", "-z", f"{ra}..{rb}")
        if out is None:
            return None
        return [normalize_rel_path(p) for p in out.split("\0") if normalize_rel_path(p)]

    def _is_pure_merge_progression(self, repo: str, reviewed_sha: str, approved_sha: str) -> bool:
        """True if `reviewed_sha == approved_sha` or every commit in `reviewed_sha..approved_sha` is a pure merge commit."""
        if _sha_matches(reviewed_sha, approved_sha):
            return True
        if not repo or not reviewed_sha or not approved_sha or not Path(repo).is_dir():
            return False
        ra = self.ctx.git.run(repo, "rev-parse", "--verify", f"{reviewed_sha}^{{commit}}")
        rb = self.ctx.git.run(repo, "rev-parse", "--verify", f"{approved_sha}^{{commit}}")
        if not ra or not rb:
            return False
        if ra == rb:
            return True
        non_merges = self.ctx.git.run(repo, "rev-list", "--no-merges", f"{ra}..{rb}")
        return non_merges is not None and non_merges.strip() == ""

    def _commit_side_only(self, repo: str, sha_a: str, sha_b: str) -> int:
        """Count non-merge commits in `sha_a..sha_b` that touched ONLY `side_file()` paths (reviewer test fixes)."""
        if not repo or not sha_a or not sha_b or not Path(repo).is_dir():
            return 0
        ra = self.ctx.git.run(repo, "rev-parse", "--verify", f"{sha_a}^{{commit}}")
        rb = self.ctx.git.run(repo, "rev-parse", "--verify", f"{sha_b}^{{commit}}")
        if not ra or not rb or ra == rb:
            return 0
        commits_raw = self.ctx.git.run(repo, "rev-list", "--no-merges", f"{ra}..{rb}") or ""
        count = 0
        for c in commits_raw.splitlines():
            c = c.strip()
            if not c:
                continue
            out = self.ctx.git.run(
                repo, "-c", "core.quotepath=off", "diff-tree", "--no-commit-id", "--name-only", "-r", "-z", c
            ) or ""
            files = [normalize_rel_path(p) for p in out.split("\0") if normalize_rel_path(p)]
            if files and all(side_file(f) for f in files):
                count += 1
        return count

    def _commit_file_lines(self, repo: str, commit_sha: str, rel_path: str) -> tuple[set[str], set[str]]:
        """Return `(added_nontrivial, removed_nontrivial)` for one file in `commit_sha` vs its first parent."""
        if not repo or not commit_sha or not rel_path or not Path(repo).is_dir():
            return set(), set()
        resolved = self.ctx.git.run(repo, "rev-parse", "--verify", f"{commit_sha}^{{commit}}")
        if not resolved:
            return set(), set()
        parents_raw = self.ctx.git.run(repo, "rev-list", "--parents", "-n", "1", resolved) or ""
        parts = parents_raw.split()
        if len(parts) < 2:
            return set(), set()
        base_parent = parts[1]
        res = self.ctx.git.run_raw(
            repo, "-c", "core.quotepath=off", "diff", "-U0", base_parent, resolved, "--", rel_path
        )
        if res is None or not res.ok:
            return set(), set()
        return _parse_unified0_lines(res.stdout)

    # --- Task & review causal attribution ---

    def _belongs_to_slug(self, task: Mapping[str, Any]) -> bool:
        tslug = str(task.get("project_slug") or "").strip()
        if tslug:
            return tslug == self.slug
        repo = str(task.get("repo") or "").strip()
        if repo:
            mapped = self.ctx.store.folder_project_slug(repo) or project_slug(repo)
            return mapped == self.slug
        return False

    def _reduce_task(
        self,
        task: Mapping[str, Any],
        review_task: Mapping[str, Any] | None,
        cost_entry: Mapping[str, Any] | None = None,
    ) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
        """Deterministically derive `(task_outcome, review_rounds, review_findings)` from task + review JSON + git."""
        tid = str(task.get("id") or "")
        repo = str(task.get("repo") or "").strip()
        branch = str(task.get("branch") or "").strip()
        base = str(task.get("base") or "main").strip()
        status = str(task.get("status") or "").strip()
        landed = task.get("landed") if isinstance(task.get("landed"), Mapping) else {}
        landed_sha = str(landed.get("commit") or "").strip()
        worker = task.get("worker") if isinstance(task.get("worker"), Mapping) else {}
        logs = [e for e in (task.get("log") or ()) if isinstance(e, Mapping)]

        # 1. Code-task eligibility: require independent branch != base and not readonly/deploy.
        is_code = (not _is_deploy_or_readonly_task(task)) and (bool(landed_sha) or bool(branch and branch != base))

        # 2. Diff inspection (never borrow main HEAD for non-code/deploy/readonly tasks!).
        touched_paths: list[str] = []
        source_lines = 0
        total_lines = 0
        ui_file_count = 0
        risk_path_count = 0
        small_diff = 0
        resolved_landed = ""

        if is_code and repo and Path(repo).is_dir():
            if landed_sha:
                diff_info = self._git_commit_diff_stats(repo, landed_sha)
                if diff_info is not None:
                    resolved_landed = diff_info["resolved"]
                    touched_paths = diff_info["touched_paths"]
                    source_lines = diff_info["source_lines"]
                    total_lines = diff_info["total_lines"]
                    ui_file_count = diff_info["ui_file_count"]
                    risk_path_count = diff_info["risk_path_count"]
                    small_diff = diff_info["small_diff"]
            elif branch and branch != base:
                wt = str(task.get("worktree") or "").strip()
                bdiff = inspect_branch_diff(self.ctx.git, repo, branch, base, worktree=wt or None)
                if isinstance(bdiff, dict):
                    touched_paths = [
                        normalize_rel_path(p)
                        for p in (bdiff.get("touched_paths") or ())
                        if normalize_rel_path(p)
                    ]
                    source_lines = int(bdiff.get("source_lines") or 0)
                    total_lines = int(bdiff.get("total_lines") or 0)
                    ui_file_count = len(bdiff.get("ui") or ())
                    risk_path_count = len(bdiff.get("risk_paths") or ())
                    small_diff = 1 if bdiff.get("small") else 0

        # Top modules (distinct ordered by frequency across touched_paths).
        mod_counts: dict[str, int] = defaultdict(int)
        for p in touched_paths:
            if side_file(p):
                continue
            mp = module_prefix_of(p)
            if mp:
                mod_counts[mp] += 1
        if not mod_counts:
            for p in touched_paths:
                mp = module_prefix_of(p)
                if mp:
                    mod_counts[mp] += 1
        top_modules = [m for m, _c in sorted(mod_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:5]]

        # 3. Parse parent task log timeline, splitting at `PM approved merge`.
        approval_idx: int | None = None
        approval_at = ""
        approved_sha = ""
        land_verify_fails = 0
        clarification_blocks = 0
        advise_calls = 0

        # Chronological events on parent task: (log_idx, at_str, kind, sha, text)
        commit_events: list[tuple[int, str, str]] = []      # (idx, at, sha)
        kickback_events: list[tuple[int, str, str]] = []    # (idx, at, kind='kickback'|'escalate')

        for idx, e in enumerate(logs):
            at = str(e.get("at") or "")
            txt = str(e.get("text") or "")
            src = str(e.get("source") or "").lower()

            if _LAND_VERIFY_FAIL_RE.search(txt):
                land_verify_fails += 1

            m_app = _PM_APPROVE_RE.search(txt)
            if m_app and approval_idx is None:
                approval_idx = idx
                approval_at = at
                if m_app.group(1):
                    approved_sha = m_app.group(1)

            if _ADVISE_LOG_RE.search(txt) or src == "advisor":
                advise_calls += 1

            m_st = _STATUS_PREFIX_RE.match(txt)
            if m_st:
                st_val = m_st.group(1).strip().lower()
                st_body = m_st.group(2) or ""
                if st_val == "review":
                    m_c = _COMMIT_IN_LOG_RE.search(txt)
                    if m_c and (approval_idx is None or idx < approval_idx):
                        commit_events.append((idx, at, m_c.group(1)))
                elif st_val == "in_progress":
                    # Strictly BEFORE `PM approved merge` to exclude post-approval unlock/install noise!
                    if approval_idx is None:
                        kickback_events.append((idx, at, "kickback"))
                elif st_val == "blocked":
                    if not _NON_CLARIFICATION_BLOCK_RE.search(st_body):
                        clarification_blocks += 1

            if approval_idx is None and (
                re.search(r"\bescalat(?:ed|ing)\b|升档", txt, re.I)
                and not re.search(r"status=blocked", txt, re.I)
            ):
                kickback_events.append((idx, at, "escalate"))

        # Also pull escalation timestamps from `task["escalations"]` if present and pre-approval.
        escs = task.get("escalations")
        escalations_count = len(escs) if isinstance(escs, list) else 0
        if isinstance(escs, list):
            for esc in escs:
                if isinstance(esc, Mapping):
                    eat = str(esc.get("at") or "")
                    if eat and (not approval_at or eat <= approval_at):
                        kickback_events.append((-1, eat, "escalate"))

        # Fallback approved_sha: if task landed as a merge commit, its 2nd parent is the branch tip approved.
        if not approved_sha and resolved_landed and repo and Path(repo).is_dir():
            parents_raw = self.ctx.git.run(repo, "rev-list", "--parents", "-n", "1", resolved_landed) or ""
            pparts = parents_raw.split()
            if len(pparts) >= 3:
                approved_sha = pparts[2]
            elif commit_events:
                approved_sha = commit_events[-1][2]
        if not approved_sha:
            approved_sha = str(
                (task.get("land_approved") or {}).get("commit")
                if isinstance(task.get("land_approved"), Mapping)
                else ""
            ) or (commit_events[-1][2] if commit_events else str(task.get("commit") or ""))

        # 4. Build review rounds & finding attributions.
        rounds_out: list[dict[str, Any]] = []
        findings_out: list[dict[str, Any]] = []
        pm_caught = 0

        if isinstance(review_task, Mapping) and review_task.get("review_of") == tid:
            rid = str(review_task.get("id") or f"{tid}-review")
            r_worker = review_task.get("worker") if isinstance(review_task.get("worker"), Mapping) else {}
            default_r_kind = str(r_worker.get("kind") or "")
            default_r_model = str(r_worker.get("model") or "")
            rlogs = [e for e in (review_task.get("log") or ()) if isinstance(e, Mapping)]

            raw_rounds: list[dict[str, Any]] = []
            cur_kind, cur_model = default_r_kind, default_r_model
            for re_entry in rlogs:
                r_at = str(re_entry.get("at") or "")
                r_txt = str(re_entry.get("text") or "")
                if _REVIEW_START_RE.search(r_txt):
                    rk, rm = _parse_review_start_meta(r_txt)
                    cur_kind = rk or default_r_kind
                    cur_model = rm or default_r_model
                    continue
                m_rep = re.match(r"^(?:[a-z_]+=[^,;]*,\s*)*status=([^,;]*)(?:,\s*[^;]*)?;\s*(.+)$", r_txt, re.S)
                if m_rep:
                    rep_body = m_rep.group(2).strip()
                    raw_rounds.append({
                        "reported_at": r_at,
                        "report_text": rep_body,
                        "reviewer_kind": cur_kind or default_r_kind,
                        "reviewer_model": cur_model or default_r_model,
                    })

            # Associate each review round with its `reviewed_sha` and `since_sha`, then attribute outcome.
            prev_reviewed_sha = ""
            for r_idx, rr in enumerate(raw_rounds, 1):
                rep_at = rr["reported_at"]
                next_rep_at = raw_rounds[r_idx]["reported_at"] if r_idx < len(raw_rounds) else ""

                # Latest worker review commit at or before `rep_at` (or nth commit as fallback).
                reviewed_sha = ""
                for _cidx, cat, csha in commit_events:
                    if not rep_at or not cat or cat <= rep_at:
                        reviewed_sha = csha
                if not reviewed_sha and r_idx <= len(commit_events):
                    reviewed_sha = commit_events[r_idx - 1][2]
                if not reviewed_sha:
                    reviewed_sha = str(task.get("last_reviewed_commit") or task.get("commit") or "")

                since_sha = prev_reviewed_sha if (prev_reviewed_sha and not _sha_matches(prev_reviewed_sha, reviewed_sha)) else ""
                prev_reviewed_sha = reviewed_sha

                verdict = classify_review_verdict(rr["report_text"])
                parsed_findings = parse_review_findings(rr["report_text"])

                # Look for post-round worker commit (before approval & before or at next round's report).
                next_commit_sha = ""
                for _cidx, cat, csha in commit_events:
                    if rep_at and cat and cat < rep_at:
                        continue
                    if _sha_matches(csha, reviewed_sha):
                        continue
                    if next_rep_at and cat and cat > next_rep_at:
                        break
                    if approval_at and cat and cat > approval_at:
                        break
                    next_commit_sha = csha
                    break

                # Look for pre-approval kickback / escalate between `rep_at` and `next_rep_at` (or approval).
                had_kickback = False
                had_escalate = False
                for _kidx, kat, kkind in kickback_events:
                    if rep_at and kat and kat < rep_at:
                        continue
                    if next_rep_at and kat and kat > next_rep_at:
                        continue
                    if approval_at and kat and kat > approval_at:
                        continue
                    if kkind == "escalate":
                        had_escalate = True
                    else:
                        had_kickback = True

                # Check if reviewer committed pure test-fix commits directly.
                has_test_fix_finding = any(f["category"] == "test-fix" for f in parsed_findings)
                test_fix_commits = 0
                if has_test_fix_finding and verdict == "passed":
                    if repo and reviewed_sha and approved_sha and not _sha_matches(reviewed_sha, approved_sha):
                        test_fix_commits = self._commit_side_only(repo, reviewed_sha, approved_sha)
                    if test_fix_commits == 0:
                        test_fix_commits = 1

                # Determine `pm_action` and per-finding outcomes.
                is_closed_or_approved = status in CLOSED_TASK_STATUSES or approval_idx is not None or bool(landed_sha)
                is_last_round = (r_idx == len(raw_rounds))
                pm_action = "pending"
                changed_files: list[str] | None = None

                if verdict == "passed":
                    if (had_kickback or had_escalate) and next_commit_sha and not self._is_pure_merge_progression(
                        repo, reviewed_sha, next_commit_sha
                    ):
                        pm_action = "pm_caught_extra"
                        pm_caught = 1
                    elif is_closed_or_approved or not is_last_round:
                        pm_action = "approved_clean"
                    else:
                        pm_action = "pending"
                else:
                    # verdict is "blockers" or "soft_pass"
                    if (had_kickback or had_escalate or (next_commit_sha and not is_last_round)) and next_commit_sha and (
                        not self._is_pure_merge_progression(repo, reviewed_sha, next_commit_sha)
                    ):
                        pm_action = "accepted_escalate" if had_escalate else "accepted_kickback"
                        changed_files = self._git_changed_files_between(repo, reviewed_sha, next_commit_sha)
                    elif is_closed_or_approved and is_last_round and self._is_pure_merge_progression(
                        repo, reviewed_sha, approved_sha
                    ):
                        # Final-round hard blocker approved at same SHA (or pure base merge) -> FP_OVERRULED.
                        pm_action = "overruled_fp" if verdict == "blockers" else "approved_clean"
                    elif is_closed_or_approved and not is_last_round and next_commit_sha:
                        pm_action = "accepted_escalate" if had_escalate else "accepted_kickback"
                        changed_files = self._git_changed_files_between(repo, reviewed_sha, next_commit_sha)
                    else:
                        pm_action = "pending"

                # Attribute each finding in this round.
                for f in parsed_findings:
                    if f["category"] == "test-fix":
                        f_outcome = "tp_test_fix"
                        fix_sha = approved_sha if (verdict == "passed" and is_closed_or_approved) else ""
                    elif pm_action in ("accepted_kickback", "accepted_escalate"):
                        fp = f["file_path"]
                        if changed_files is not None:
                            if not fp:
                                f_outcome = "tp_fixed" if changed_files else "unmodified"
                            elif _file_matches_changed(fp, changed_files):
                                f_outcome = "tp_fixed"
                            else:
                                f_outcome = "unmodified"
                        else:
                            # Fallback if git SHAs were GC'd: check touched_paths conservatively.
                            if not fp:
                                f_outcome = "tp_fixed"
                            elif touched_paths and _file_matches_changed(fp, touched_paths):
                                f_outcome = "tp_fixed"
                            else:
                                f_outcome = "unmodified"
                        fix_sha = next_commit_sha if f_outcome == "tp_fixed" else ""
                    elif pm_action == "overruled_fp":
                        f_outcome = "fp_overruled"
                        fix_sha = ""
                    elif pm_action == "approved_clean":
                        f_outcome = "unmodified"
                        fix_sha = ""
                    else:
                        f_outcome = "pending"
                        fix_sha = ""

                    findings_out.append({
                        "task_id": tid,
                        "round_no": r_idx,
                        "finding_idx": f["finding_idx"],
                        "category": f["category"],
                        "file_path": f["file_path"],
                        "module_prefix": f["module_prefix"],
                        "summary": f["summary"],
                        "outcome": f_outcome,
                        "fix_commit_sha": fix_sha,
                    })

                rounds_out.append({
                    "review_id": rid,
                    "round_no": r_idx,
                    "task_id": tid,
                    "worker_profile": str(worker.get("profile") or ""),
                    "reviewer_kind": rr["reviewer_kind"],
                    "reviewer_model": rr["reviewer_model"],
                    "since_sha": since_sha,
                    "reviewed_sha": reviewed_sha,
                    "verdict": verdict,
                    "test_fix_commits": test_fix_commits,
                    "pm_action": pm_action,
                    "reviewer_usd": 0.0,
                    "reported_at": rep_at,
                })
        else:
            # No independent review thread: check if PM caught an issue (multiple pre-approval commits + kickback).
            if kickback_events and len(commit_events) >= 2:
                if not _sha_matches(commit_events[0][2], commit_events[-1][2]):
                    pm_caught = 1

        # Distribute reviewer_usd across rounds if cost_entry provided.
        w_tok = int((cost_entry or {}).get("worker_tokens") or 0)
        r_tok = int((cost_entry or {}).get("reviewer_tokens") or 0)
        w_usd = float((cost_entry or {}).get("worker_usd") or 0.0)
        r_usd = float((cost_entry or {}).get("reviewer_usd") or 0.0)
        if rounds_out and r_usd > 0.0:
            per_round = round(r_usd / len(rounds_out), 6)
            for rr_row in rounds_out:
                rr_row["reviewer_usd"] = per_round

        auto_triaged = 1 if bool(landed.get("auto_approved")) else 0
        closed_at = str(task.get("closed") or landed.get("at") or (task.get("updated") if status in CLOSED_TASK_STATUSES else "") or "")

        outcome_row = {
            "task_id": tid,
            "number": task_number(task),
            "repo": repo,
            "created_at": str(task.get("created") or ""),
            "closed_at": closed_at,
            "final_status": status,
            "initial_profile": _initial_profile(task),
            "final_profile": str(worker.get("profile") or ""),
            "worker_kind": str(worker.get("kind") or ""),
            "worker_model": str(worker.get("model") or ""),
            "had_review_step": 1 if (_has_review_step(task) or bool(rounds_out)) else 0,
            "no_review": 1 if task.get("no_review") else 0,
            "auto_triaged": auto_triaged,
            "small_diff": small_diff,
            "source_lines": source_lines,
            "total_lines": total_lines,
            "ui_file_count": ui_file_count,
            "risk_path_count": risk_path_count,
            "top_modules_json": json.dumps(top_modules, ensure_ascii=False),
            "touched_paths_json": json.dumps(touched_paths, ensure_ascii=False),
            "review_rounds": len(rounds_out),
            "escalations_count": escalations_count,
            "clarification_blocks": clarification_blocks,
            "advise_calls": advise_calls,
            "land_verify_fails": land_verify_fails,
            "reworked_within_48h": 0,
            "rework_by_task": "",
            "worker_tokens": w_tok,
            "reviewer_tokens": r_tok,
            "worker_usd": round(w_usd, 6),
            "reviewer_usd": round(r_usd, 6),
            "landed_commit": resolved_landed or (landed_sha if is_code else ""),
            "is_code_task": 1 if is_code else 0,
            "pm_caught": pm_caught,
            "title": str(task.get("title") or ""),
        }
        return outcome_row, rounds_out, findings_out

    # --- FN_REWORK 48h detection ---

    def _detect_reworks(self, con: sqlite3.Connection, *, full: bool = False) -> int:
        rows = con.execute(
            "SELECT o.task_id, o.number, o.repo, o.closed_at, o.touched_paths_json, o.landed_commit, "
            "o.title, o.reworked_within_48h, o.rework_by_task, COALESCE(c.rework_checked_until_seq, 0) "
            "FROM task_outcomes o LEFT JOIN task_cursors c ON o.task_id = c.task_id "
            "WHERE o.is_code_task = 1 AND o.final_status = 'merged' AND o.landed_commit != '' "
            "ORDER BY o.closed_at ASC, COALESCE(o.number, 0) ASC, o.task_id ASC"
        ).fetchall()
        if len(rows) < 2:
            return 0

        items: list[dict[str, Any]] = []
        for seq_idx, r in enumerate(rows, 1):
            try:
                paths = json.loads(r[4] or "[]")
                if not isinstance(paths, list):
                    paths = []
            except ValueError:
                paths = []
            src_paths = {normalize_rel_path(p) for p in paths if normalize_rel_path(p) and not side_file(p)}
            items.append({
                "seq": seq_idx,
                "task_id": r[0],
                "number": r[1],
                "repo": r[2] or "",
                "closed_ts": _parse_ts_epoch(r[3]),
                "source_paths": src_paths,
                "landed_commit": r[5] or "",
                "title": r[6] or "",
                "reworked": int(r[7] or 0),
                "rework_by": r[8] or "",
                "checked_until": 0 if full else int(r[9] or 0),
            })

        # Cache per-(repo, commit, path) line diffs inside this sync run.
        diff_cache: dict[tuple[str, str, str], tuple[set[str], set[str]]] = {}

        def _get_lines(repo: str, sha: str, rel_p: str) -> tuple[set[str], set[str]]:
            key = (repo, sha, rel_p)
            hit = diff_cache.get(key)
            if hit is None:
                hit = diff_cache[key] = self._commit_file_lines(repo, sha, rel_p)
            return hit

        def _task_fix_signals(task_id: str, title: str) -> tuple[bool, str]:
            """Return `(is_fix_intent, narrow_text)` from title, branch prefix, and explicit user verbatim ask only.

            Never scans brief template boilerplate or unrelated ledger logs, preventing false-positive FN_REWORK.
            """
            branch_name = ""
            user_ask = ""
            p = self.ctx.home.task(task_id)
            if p.is_file():
                with contextlib.suppress(OSError, ValueError):
                    raw = json.loads(p.read_text(encoding="utf-8"))
                    if isinstance(raw, dict):
                        landed_obj = raw.get("landed")
                        branch_name = str(
                            raw.get("branch")
                            or (landed_obj.get("branch") if isinstance(landed_obj, Mapping) else "")
                            or ""
                        ).strip()
                        user_ask = _extract_user_ask_from_brief(str(raw.get("brief") or ""))
            if branch_name and _NON_REWORK_BRANCH_RE.match(branch_name):
                return False, title
            narrow_parts = [title]
            if user_ask:
                narrow_parts.append(user_ask)
            narrow_text = "\n".join(narrow_parts)
            is_fix = bool(
                _FIX_TASK_RE.search(title)
                or _FIX_BRANCH_RE.match(branch_name)
                or (user_ask and _FIX_TASK_RE.search(user_ask))
            )
            return is_fix, narrow_text

        fix_signal_cache: dict[str, tuple[bool, str]] = {}

        def _fix_signals(t_item: dict[str, Any]) -> tuple[bool, str]:
            tid = t_item["task_id"]
            if tid not in fix_signal_cache:
                fix_signal_cache[tid] = _task_fix_signals(tid, t_item["title"])
            return fix_signal_cache[tid]

        links_found = 0
        max_seq = len(items)
        for i, t1 in enumerate(items):
            if t1["checked_until"] >= max_seq and not full:
                continue
            if t1["reworked"] and not full:
                con.execute("UPDATE task_cursors SET rework_checked_until_seq = ? WHERE task_id = ?", (max_seq, t1["task_id"]))
                continue
            t1_ts = t1["closed_ts"]
            matched_t2 = ""
            upper = min(len(items), i + 1 + REWORK_MAX_SUBSEQUENT_TASKS)
            for j in range(i + 1, upper):
                t2 = items[j]
                if t2["seq"] <= t1["checked_until"] and not full:
                    continue
                if t1["repo"] != t2["repo"]:
                    continue
                t2_ts = t2["closed_ts"]
                if t1_ts is not None and t2_ts is not None:
                    delta = t2_ts - t1_ts
                    if delta < 0 or delta > REWORK_WINDOW_SECONDS:
                        continue
                # Quick check: either explicit #T1.number reference or shared source files.
                shared_files = t1["source_paths"] & t2["source_paths"]
                is_fix_intent, t2_text = _fix_signals(t2)
                cites_t1 = False
                if t1["number"] is not None:
                    cites_t1 = bool(re.search(rf"(?:^|[^0-9])#{int(t1['number'])}(?!\d)", t2_text))
                if not cites_t1 and t1["task_id"] in t2_text:
                    cites_t1 = True

                if cites_t1 and is_fix_intent:
                    matched_t2 = t2["task_id"]
                    break
                if not is_fix_intent or not shared_files:
                    continue
                # Non-trivial code line intersection: T1.added_lines ∩ T2.removed_lines
                has_line_overlap = False
                for rel_p in sorted(shared_files):
                    t1_added, _ = _get_lines(t1["repo"], t1["landed_commit"], rel_p)
                    if not t1_added:
                        continue
                    _, t2_removed = _get_lines(t2["repo"], t2["landed_commit"], rel_p)
                    if t1_added & t2_removed:
                        has_line_overlap = True
                        break
                if has_line_overlap:
                    matched_t2 = t2["task_id"]
                    break

            if matched_t2:
                con.execute(
                    "UPDATE task_outcomes SET reworked_within_48h = 1, rework_by_task = ? WHERE task_id = ?",
                    (matched_t2, t1["task_id"]),
                )
                links_found += 1
            elif full:
                con.execute(
                    "UPDATE task_outcomes SET reworked_within_48h = 0, rework_by_task = '' WHERE task_id = ?",
                    (t1["task_id"],),
                )
            con.execute(
                "UPDATE task_cursors SET rework_checked_until_seq = ? WHERE task_id = ?",
                (max_seq, t1["task_id"]),
            )
        return links_found

    # --- PM Four-Hop Relay Latency incremental sync ---

    def _pm_seat_defaults(self) -> tuple[str, str]:
        engine, model = "", ""
        for cand in (self.project_files.seat_state, self.ctx.home.registration(self.slug)):
            if not cand.is_file():
                continue
            with contextlib.suppress(OSError, ValueError):
                raw = json.loads(cand.read_text(encoding="utf-8"))
                if not isinstance(raw, dict):
                    continue
                if not engine:
                    engine = str(raw.get("agent_kind") or raw.get("kind") or raw.get("engine") or "").strip()
                if not model:
                    model = str(raw.get("model") or "").strip()
                seat = raw.get("seat")
                if isinstance(seat, dict):
                    engine = engine or str(seat.get("kind") or seat.get("agent_kind") or "").strip()
                    model = model or str(seat.get("model") or "").strip()
        return engine or "unknown", model or "unknown"

    def _sync_pm_relay_turns(self, con: sqlite3.Connection, *, full: bool = False) -> int:
        journal_paths = [p for p in (self.project_files.pm_turn_journal_prev, self.project_files.pm_turn_journal) if p.is_file()]
        mailbox_dir = self.project_files.pm_mailbox
        mailbox_segs: list[Path] = []
        if mailbox_dir.is_dir():
            found_segs: list[tuple[int, Path]] = []
            with contextlib.suppress(OSError):
                with os.scandir(mailbox_dir) as it:
                    for entry in it:
                        m = _SEG_NAME_RE.match(entry.name)
                        if m and entry.is_file():
                            found_segs.append((int(m.group(1)), Path(entry.path)))
            found_segs.sort(key=lambda pair: pair[0])
            mailbox_segs = [p for _, p in found_segs]

        if not journal_paths:
            return 0

        # Build current stat fingerprint for zero-read hot skip.
        sig_map: dict[str, list[int]] = {}
        for p in (*journal_paths, *mailbox_segs):
            with contextlib.suppress(OSError):
                st = os.stat(p)
                sig_map[str(p)] = [int(st.st_ino), int(st.st_size), int(st.st_mtime_ns)]

        prev_sig_row = con.execute("SELECT value FROM flywheel_meta WHERE key = 'relay_files_sig'").fetchone()
        prev_sig: dict[str, list[int]] = {}
        if prev_sig_row and not full:
            with contextlib.suppress(ValueError):
                loaded = json.loads(prev_sig_row[0])
                if isinstance(loaded, dict):
                    prev_sig = loaded
        if not full and prev_sig == sig_map:
            return 0

        # Parse mailbox envelopes: env_id -> {enq_ms, kind, msg_id, batch, pre_busy, turn_seq}
        env_by_id: dict[str, dict[str, Any]] = {}
        env_by_turn_seq: dict[int, list[dict[str, Any]]] = defaultdict(list)
        env_by_msg_id: dict[str, dict[str, Any]] = {}
        env_by_batch: dict[tuple[int, int], dict[str, Any]] = {}

        for seg in mailbox_segs:
            try:
                with open(seg, "rb") as fh:
                    for raw_line in fh:
                        if not raw_line.strip():
                            continue
                        try:
                            rec = json.loads(raw_line.decode("utf-8", errors="replace"))
                        except ValueError:
                            continue
                        if not isinstance(rec, dict):
                            continue
                        rtype = rec.get("rec")
                        if rtype == "enq":
                            env = rec.get("env")
                            if not isinstance(env, dict):
                                continue
                            eid = str(env.get("env_id") or "")
                            if not eid:
                                continue
                            at_ms = int(rec.get("at_ms") or env.get("created_ms") or 0)
                            body = env.get("body") if isinstance(env.get("body"), dict) else {}
                            cause_d = env.get("cause") if isinstance(env.get("cause"), dict) else {}
                            msg_id = str(body.get("msg_id") or cause_d.get("msg_id") or "")
                            b_start = body.get("start") if body.get("start") is not None else cause_d.get("start")
                            b_end = body.get("end") if body.get("end") is not None else cause_d.get("end")
                            batch_pair = (int(b_start), int(b_end)) if isinstance(b_start, int) and isinstance(b_end, int) else None
                            info = {
                                "env_id": eid,
                                "enq_ms": at_ms,
                                "kind": str(env.get("kind") or ""),
                                "msg_id": msg_id,
                                "batch": batch_pair,
                                "pre_busy": 0,
                                "turn_seq": 0,
                            }
                            env_by_id[eid] = info
                            if msg_id:
                                env_by_msg_id[msg_id] = info
                            if batch_pair is not None:
                                env_by_batch[batch_pair] = info
                        elif rtype == "hold":
                            eid = str(rec.get("env_id") or "")
                            reason = str(rec.get("hold_reason") or "")
                            if eid in env_by_id and _BUSY_HOLD_RE.search(reason):
                                env_by_id[eid]["pre_busy"] = 1
                        elif rtype == "st":
                            eid = str(rec.get("env_id") or "")
                            if eid not in env_by_id:
                                continue
                            tseq = 0
                            meta = rec.get("meta")
                            if isinstance(meta, dict) and isinstance(meta.get("turn_seq"), int):
                                tseq = int(meta["turn_seq"])
                            else:
                                tid_s = str(rec.get("turn_id") or "")
                                if tid_s.startswith("seq:") and tid_s[4:].isdigit():
                                    tseq = int(tid_s[4:])
                            if tseq > 0:
                                env_by_id[eid]["turn_seq"] = tseq
                                env_by_turn_seq[tseq].append(env_by_id[eid])
            except OSError:
                continue

        default_engine, default_model = self._pm_seat_defaults()
        existing_turn_ids = {
            r[0] for r in con.execute("SELECT turn_id FROM pm_relay_turns")
        } if not full else set()

        # Walk journal events sequentially to reconstruct per-turn four-hop breakdown.
        cur_prompt_ms = 0
        cur_engine = default_engine
        cur_model = default_model
        cur_cause = ""
        cur_msg_ids: list[str] = []
        cur_batch: tuple[int, int] | None = None
        cur_tools: list[dict[str, Any]] = []
        open_tool: dict[str, Any] | None = None
        prev_turn_window: tuple[int, int] = (0, 0)
        inserted = 0

        for jp in journal_paths:
            try:
                with open(jp, "rb") as fh:
                    for raw_line in fh:
                        if not raw_line.strip():
                            continue
                        try:
                            ev = json.loads(raw_line.decode("utf-8", errors="replace"))
                        except ValueError:
                            continue
                        if not isinstance(ev, dict):
                            continue
                        kind = str(ev.get("kind") or "")
                        t_ms = int(ev.get("t") or 0)

                        if kind == "hc_state":
                            ep = ev.get("endpoint")
                            if isinstance(ep, dict) and ep.get("agent_kind"):
                                cur_engine = str(ep["agent_kind"])
                            if ev.get("model"):
                                cur_model = str(ev["model"])
                        elif kind == "hook_prompt":
                            cur_prompt_ms = t_ms
                            if ev.get("agent_kind"):
                                cur_engine = str(ev["agent_kind"])
                            if ev.get("model"):
                                cur_model = str(ev["model"])
                            cur_cause = str(ev.get("cause") or "")
                            cur_msg_ids = [str(m) for m in (ev.get("msg_ids") or ()) if str(m)]
                            b_raw = ev.get("batch")
                            cur_batch = (
                                (int(b_raw[0]), int(b_raw[1]))
                                if isinstance(b_raw, list) and len(b_raw) == 2
                                and isinstance(b_raw[0], int) and isinstance(b_raw[1], int)
                                else None
                            )
                            cur_tools = []
                            open_tool = None
                        elif kind == "step_tool_start":
                            open_tool = {
                                "start_ms": t_ms,
                                "end_ms": t_ms,
                                "tool": str(ev.get("tool") or ""),
                                "summary": str(ev.get("summary") or ""),
                                "cmd": str(ev.get("cmd") or ""),
                                "step_idx": len(cur_tools) + 1,
                            }
                            cur_tools.append(open_tool)
                        elif kind == "proc_probe":
                            if open_tool is not None and not open_tool.get("cmd"):
                                pcmd = str(ev.get("cmd") or "")
                                if pcmd:
                                    open_tool["cmd"] = pcmd
                        elif kind == "step_tool_end":
                            if open_tool is not None:
                                open_tool["end_ms"] = max(open_tool["start_ms"], t_ms)
                                open_tool = None
                        elif kind == "turn_summary":
                            turn_id = str(ev.get("turn_id") or "")
                            turn_seq = int(ev.get("turn_seq") or 0)
                            if not turn_id:
                                turn_id = f"seq:{turn_seq}:{t_ms}"
                            total_ms = max(0, int(ev.get("total_ms") or 0))
                            gen_ms = max(0, int(ev.get("generate_ms") or 0))
                            tool_ms = max(0, int(ev.get("tool_ms") or 0))
                            steps_cnt = max(1, int(ev.get("steps") or 1))
                            cause = str(ev.get("cause") or cur_cause or "user")
                            cause_norm = "deliver" if cause.startswith("deliver") else "user"
                            start_ms = cur_prompt_ms if (cur_prompt_ms and cur_prompt_ms <= t_ms) else max(0, t_ms - total_ms)

                            if turn_id not in existing_turn_ids:
                                # Match mailbox envelopes for Hop 1 + pre_busy.
                                matched_envs: list[dict[str, Any]] = []
                                if turn_seq > 0 and turn_seq in env_by_turn_seq:
                                    matched_envs.extend(env_by_turn_seq[turn_seq])
                                for mid in cur_msg_ids:
                                    if mid in env_by_msg_id and env_by_msg_id[mid] not in matched_envs:
                                        matched_envs.append(env_by_msg_id[mid])
                                if cur_batch is not None and cur_batch in env_by_batch:
                                    if env_by_batch[cur_batch] not in matched_envs:
                                        matched_envs.append(env_by_batch[cur_batch])

                                hop1_ms = 0
                                pre_busy = 0
                                if matched_envs:
                                    enq_times = [e["enq_ms"] for e in matched_envs if 0 < e["enq_ms"] <= start_ms]
                                    if enq_times:
                                        earliest_enq = min(enq_times)
                                        hop1_ms = max(0, start_ms - earliest_enq)
                                        if prev_turn_window[0] <= earliest_enq < prev_turn_window[1]:
                                            pre_busy = 1
                                    if any(e.get("pre_busy") for e in matched_envs):
                                        pre_busy = 1

                                # Match relay tool step for Hop 2, Hop 3, Hop 4.
                                relay_cmd = ""
                                is_async = 0
                                target_engine = ""
                                chosen_tool: dict[str, Any] | None = None
                                for tc in cur_tools:
                                    blob = f"{tc.get('summary', '')} {tc.get('cmd', '')}"
                                    for rname, rx in _RELAY_CMD_PATTERNS:
                                        if rx.search(blob):
                                            relay_cmd = rname
                                            chosen_tool = tc
                                            if _ASYNC_FLAG_RE.search(blob):
                                                is_async = 1
                                            m_eng = _TARGET_ENGINE_RE.search(blob)
                                            if m_eng:
                                                target_engine = m_eng.group(1).lower()
                                            break
                                    if chosen_tool is not None:
                                        break
                                if chosen_tool is None and cur_tools:
                                    chosen_tool = cur_tools[0]

                                if chosen_tool is not None:
                                    hop2_ms = max(0, int(chosen_tool["start_ms"]) - start_ms)
                                    hop3_ms = max(0, int(chosen_tool["end_ms"]) - int(chosen_tool["start_ms"]))
                                    last_end = max(int(tc["end_ms"]) for tc in cur_tools)
                                    hop4_ms = max(0, t_ms - last_end)
                                    steps_before = int(chosen_tool["step_idx"])
                                else:
                                    hop2_ms = gen_ms
                                    hop3_ms = tool_ms
                                    hop4_ms = max(0, total_ms - hop2_ms - hop3_ms)
                                    steps_before = steps_cnt

                                prompt_tokens = int(ev.get("prompt_tokens") or 0)
                                cache_hit = int(ev.get("cache_hit", 1))
                                pm_eng = str(ev.get("pm_engine") or cur_engine or default_engine)
                                pm_mod = str(ev.get("pm_model") or cur_model or default_model)

                                con.execute(
                                    "INSERT OR REPLACE INTO pm_relay_turns("
                                    "turn_id, turn_seq, at_ms, cause, pm_engine, pm_model, prompt_tokens, cache_hit, "
                                    "pre_busy, hop1_queue_ms, hop2_to_relay_ms, hop3_tool_exec_ms, hop4_reply_tail_ms, "
                                    "steps_before_relay, relay_cmd, is_async, target_engine"
                                    ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                                    (
                                        turn_id, turn_seq, t_ms, cause_norm, pm_eng, pm_mod, prompt_tokens, cache_hit,
                                        pre_busy, hop1_ms, hop2_ms, hop3_ms, hop4_ms,
                                        steps_before, relay_cmd, is_async, target_engine,
                                    ),
                                )
                                existing_turn_ids.add(turn_id)
                                inserted += 1

                            prev_turn_window = (start_ms, t_ms)
                            cur_prompt_ms = 0
                            cur_msg_ids = []
                            cur_batch = None
                            cur_tools = []
                            open_tool = None
            except OSError:
                continue

        con.execute(
            "INSERT OR REPLACE INTO flywheel_meta(key, value) VALUES('relay_files_sig', ?)",
            (json.dumps(sig_map, sort_keys=True),),
        )
        return inserted

    # --- Main incremental sync ---

    def sync(
        self,
        *,
        costs: Mapping[str, Mapping[str, Any]] | None = None,
        full: bool = False,
    ) -> dict[str, Any]:
        """Incrementally sync `tasks/*.json`, companion `*-review.json`, 48h `FN_REWORK`, and `pm_relay_turns`."""
        t0 = time.monotonic()
        self.project_files.flywheel_dir.mkdir(parents=True, exist_ok=True)
        with file_lock(self.lock_path, timeout=15.0, lock_fn=lock_file, unlock_fn=unlock_file):
            con = self._connect()
            try:
                if full:
                    con.executescript(
                        "DELETE FROM task_cursors; DELETE FROM task_outcomes; "
                        "DELETE FROM review_rounds; DELETE FROM review_findings; "
                        "DELETE FROM pm_relay_turns; DELETE FROM flywheel_meta WHERE key = 'relay_files_sig';"
                    )

                existing_cursors: dict[str, tuple[int, int, int, int, int, int]] = {}
                for row in con.execute(
                    "SELECT task_id, mtime_ns, size, review_mtime_ns, review_size, is_closed, rework_checked_until_seq "
                    "FROM task_cursors"
                ):
                    existing_cursors[row[0]] = (
                        int(row[1]), int(row[2]), int(row[3]), int(row[4]), int(row[5]), int(row[6] or 0)
                    )

                tasks_dir = self.ctx.home.tasks
                main_files: dict[str, tuple[Path, int, int]] = {}
                review_stats: dict[str, tuple[Path, int, int]] = {}

                if tasks_dir.is_dir():
                    with os.scandir(tasks_dir) as it:
                        for entry in it:
                            name = entry.name
                            if not name.endswith(".json") or not entry.is_file():
                                continue
                            try:
                                st = entry.stat()
                            except OSError:
                                continue
                            mtime_ns = int(getattr(st, "st_mtime_ns", int(st.st_mtime * 1_000_000_000)))
                            size = int(st.st_size)
                            stem = name[:-5]
                            if stem.endswith("-review"):
                                parent_id = stem[:-7]
                                review_stats[parent_id] = (Path(entry.path), mtime_ns, size)
                            else:
                                main_files[stem] = (Path(entry.path), mtime_ns, size)

                parsed_tasks = 0
                skipped_tasks = 0
                merged_code_changed = False
                seen_ids: set[str] = set()

                for tid, (tpath, mtime_ns, size) in main_files.items():
                    seen_ids.add(tid)
                    rinfo = review_stats.get(tid)
                    r_mtime = rinfo[1] if rinfo is not None else 0
                    r_size = rinfo[2] if rinfo is not None else 0
                    prev = existing_cursors.get(tid)
                    if prev is not None and (prev[0], prev[1], prev[2], prev[3]) == (mtime_ns, size, r_mtime, r_size):
                        skipped_tasks += 1
                        continue

                    try:
                        task_data = json.loads(tpath.read_text(encoding="utf-8"))
                    except (OSError, ValueError):
                        continue
                    if not isinstance(task_data, dict):
                        continue
                    if not task_data.get("id"):
                        task_data["id"] = tid
                    if task_data.get("review_of"):
                        con.execute(
                            "INSERT OR REPLACE INTO task_cursors"
                            "(task_id, mtime_ns, size, review_mtime_ns, review_size, is_closed, rework_checked_until_seq) "
                            "VALUES (?, ?, ?, ?, ?, -1, 0)",
                            (tid, mtime_ns, size, r_mtime, r_size),
                        )
                        continue
                    if not self._belongs_to_slug(task_data):
                        con.execute(
                            "INSERT OR REPLACE INTO task_cursors"
                            "(task_id, mtime_ns, size, review_mtime_ns, review_size, is_closed, rework_checked_until_seq) "
                            "VALUES (?, ?, ?, ?, ?, -1, 0)",
                            (tid, mtime_ns, size, r_mtime, r_size),
                        )
                        continue

                    review_data: dict[str, Any] | None = None
                    if rinfo is not None:
                        with contextlib.suppress(OSError, ValueError):
                            loaded_rev = json.loads(rinfo[0].read_text(encoding="utf-8"))
                            if isinstance(loaded_rev, dict):
                                review_data = loaded_rev

                    cost_entry = costs.get(tid) if isinstance(costs, Mapping) else None
                    outcome_row, rounds_rows, findings_rows = self._reduce_task(task_data, review_data, cost_entry)
                    parsed_tasks += 1
                    if outcome_row["is_code_task"] and outcome_row["final_status"] == "merged":
                        merged_code_changed = True

                    con.execute(
                        "INSERT OR REPLACE INTO task_outcomes("
                        "task_id, number, repo, created_at, closed_at, final_status, initial_profile, final_profile, "
                        "worker_kind, worker_model, had_review_step, no_review, auto_triaged, small_diff, "
                        "source_lines, total_lines, ui_file_count, risk_path_count, top_modules_json, "
                        "touched_paths_json, review_rounds, escalations_count, clarification_blocks, advise_calls, "
                        "land_verify_fails, reworked_within_48h, rework_by_task, worker_tokens, reviewer_tokens, "
                        "worker_usd, reviewer_usd, landed_commit, is_code_task, pm_caught, title"
                        ") VALUES ("
                        ":task_id, :number, :repo, :created_at, :closed_at, :final_status, :initial_profile, "
                        ":final_profile, :worker_kind, :worker_model, :had_review_step, :no_review, :auto_triaged, "
                        ":small_diff, :source_lines, :total_lines, :ui_file_count, :risk_path_count, "
                        ":top_modules_json, :touched_paths_json, :review_rounds, :escalations_count, "
                        ":clarification_blocks, :advise_calls, :land_verify_fails, :reworked_within_48h, "
                        ":rework_by_task, :worker_tokens, :reviewer_tokens, :worker_usd, :reviewer_usd, "
                        ":landed_commit, :is_code_task, :pm_caught, :title)",
                        outcome_row,
                    )
                    con.execute("DELETE FROM review_rounds WHERE task_id = ?", (tid,))
                    for rr in rounds_rows:
                        con.execute(
                            "INSERT OR REPLACE INTO review_rounds("
                            "review_id, round_no, task_id, worker_profile, reviewer_kind, reviewer_model, "
                            "since_sha, reviewed_sha, verdict, test_fix_commits, pm_action, reviewer_usd, reported_at"
                            ") VALUES ("
                            ":review_id, :round_no, :task_id, :worker_profile, :reviewer_kind, :reviewer_model, "
                            ":since_sha, :reviewed_sha, :verdict, :test_fix_commits, :pm_action, :reviewer_usd, :reported_at)",
                            rr,
                        )
                    con.execute("DELETE FROM review_findings WHERE task_id = ?", (tid,))
                    for ff in findings_rows:
                        con.execute(
                            "INSERT INTO review_findings("
                            "task_id, round_no, finding_idx, category, file_path, module_prefix, "
                            "summary, outcome, fix_commit_sha"
                            ") VALUES ("
                            ":task_id, :round_no, :finding_idx, :category, :file_path, :module_prefix, "
                            ":summary, :outcome, :fix_commit_sha)",
                            ff,
                        )

                    is_closed = 1 if outcome_row["final_status"] in CLOSED_TASK_STATUSES else 0
                    con.execute(
                        "INSERT OR REPLACE INTO task_cursors"
                        "(task_id, mtime_ns, size, review_mtime_ns, review_size, is_closed, rework_checked_until_seq) "
                        "VALUES (?, ?, ?, ?, ?, ?, 0)",
                        (tid, mtime_ns, size, r_mtime, r_size, is_closed),
                    )

                # Prune deleted task files.
                stale_ids = set(existing_cursors) - seen_ids
                for dead_id in stale_ids:
                    con.execute("DELETE FROM task_cursors WHERE task_id = ?", (dead_id,))
                    con.execute("DELETE FROM task_outcomes WHERE task_id = ?", (dead_id,))
                    con.execute("DELETE FROM review_rounds WHERE task_id = ?", (dead_id,))
                    con.execute("DELETE FROM review_findings WHERE task_id = ?", (dead_id,))

                # Cheaply refresh thread-level Token/USD costs without re-parsing task JSON/git.
                if isinstance(costs, Mapping) and costs:
                    for row in con.execute(
                        "SELECT task_id, review_rounds, worker_tokens, reviewer_tokens, worker_usd, reviewer_usd "
                        "FROM task_outcomes"
                    ):
                        tid = row[0]
                        ce = costs.get(tid)
                        if not isinstance(ce, Mapping):
                            continue
                        w_tok = int(ce.get("worker_tokens") or 0)
                        r_tok = int(ce.get("reviewer_tokens") or 0)
                        w_usd = round(float(ce.get("worker_usd") or 0.0), 6)
                        r_usd = round(float(ce.get("reviewer_usd") or 0.0), 6)
                        if (w_tok, r_tok, w_usd, r_usd) != (int(row[2] or 0), int(row[3] or 0), round(float(row[4] or 0.0), 6), round(float(row[5] or 0.0), 6)):
                            con.execute(
                                "UPDATE task_outcomes SET worker_tokens=?, reviewer_tokens=?, worker_usd=?, reviewer_usd=? "
                                "WHERE task_id=?",
                                (w_tok, r_tok, w_usd, r_usd, tid),
                            )
                            rcount = int(row[1] or 0)
                            if rcount > 0:
                                con.execute(
                                    "UPDATE review_rounds SET reviewer_usd=? WHERE task_id=?",
                                    (round(r_usd / rcount, 6), tid),
                                )

                rework_links = self._detect_reworks(con, full=full) if (merged_code_changed or full) else 0
                relay_added = self._sync_pm_relay_turns(con, full=full)
                con.commit()
            finally:
                con.close()

        elapsed_ms = round((time.monotonic() - t0) * 1000.0, 2)
        return {
            "slug": self.slug,
            "db_path": str(self.db_path),
            "scanned_files": len(main_files),
            "parsed_tasks": parsed_tasks,
            "skipped_tasks": skipped_tasks,
            "rework_links": rework_links,
            "relay_turns_added": relay_added,
            "elapsed_ms": elapsed_ms,
        }

    # --- Query / Scorecard methods ---

    def stats(self, *, range_name: str = "30d") -> dict[str, Any]:
        """Compute module profile ROI, review-gate escape rate, reviewer precision/recall, and PM 4-hop SLA."""
        rng = range_name if range_name in ("7d", "30d", "all") else "30d"
        return {
            "slug": self.slug,
            "range": rng,
            "db_path": str(self.db_path),
            **compute_flywheel_stats(self.stats_rows(range_name=rng)),
        }

    def stats_rows(self, *, range_name: str = "30d") -> dict[str, list[tuple[Any, ...]]]:
        """Load the raw `outcomes / rounds / findings / relay` rows one `stats` window aggregates.

        Rows from several projects can be merged with `merge_stats_rows` and fed to `compute_flywheel_stats`,
        so a cross-project bucket keeps exact percentiles instead of averaging per-project ones.
        """
        rng = range_name if range_name in ("7d", "30d", "all") else "30d"
        cutoff_iso, cutoff_ms = _range_cutoff_iso(self.ctx.clock.datetime_now(), rng)
        con = self._connect()
        try:
            if cutoff_iso:
                outcomes = con.execute(
                    "SELECT task_id, number, created_at, closed_at, final_status, initial_profile, final_profile, "
                    "had_review_step, no_review, auto_triaged, small_diff, source_lines, total_lines, "
                    "top_modules_json, review_rounds, escalations_count, clarification_blocks, advise_calls, "
                    "land_verify_fails, reworked_within_48h, worker_tokens, reviewer_tokens, worker_usd, reviewer_usd, "
                    "is_code_task, pm_caught "
                    "FROM task_outcomes WHERE COALESCE(NULLIF(closed_at, ''), created_at) >= ?",
                    (cutoff_iso,),
                ).fetchall()
            else:
                outcomes = con.execute(
                    "SELECT task_id, number, created_at, closed_at, final_status, initial_profile, final_profile, "
                    "had_review_step, no_review, auto_triaged, small_diff, source_lines, total_lines, "
                    "top_modules_json, review_rounds, escalations_count, clarification_blocks, advise_calls, "
                    "land_verify_fails, reworked_within_48h, worker_tokens, reviewer_tokens, worker_usd, reviewer_usd, "
                    "is_code_task, pm_caught "
                    "FROM task_outcomes"
                ).fetchall()

            task_ids = {r[0] for r in outcomes}
            all_rounds = con.execute(
                "SELECT task_id, round_no, worker_profile, reviewer_kind, reviewer_model, verdict, "
                "test_fix_commits, pm_action, reviewer_usd, reported_at FROM review_rounds"
            ).fetchall()
            rounds = [r for r in all_rounds if r[0] in task_ids]

            all_findings = con.execute(
                "SELECT task_id, round_no, category, module_prefix, outcome FROM review_findings"
            ).fetchall()
            findings = [f for f in all_findings if f[0] in task_ids]

            if cutoff_ms:
                relay_rows = con.execute(
                    "SELECT cause, pm_engine, pm_model, pre_busy, hop1_queue_ms, hop2_to_relay_ms, "
                    "hop3_tool_exec_ms, hop4_reply_tail_ms, steps_before_relay, relay_cmd, is_async "
                    "FROM pm_relay_turns WHERE at_ms >= ?",
                    (cutoff_ms,),
                ).fetchall()
            else:
                relay_rows = con.execute(
                    "SELECT cause, pm_engine, pm_model, pre_busy, hop1_queue_ms, hop2_to_relay_ms, "
                    "hop3_tool_exec_ms, hop4_reply_tail_ms, steps_before_relay, relay_cmd, is_async "
                    "FROM pm_relay_turns"
                ).fetchall()
        finally:
            con.close()
        return {"outcomes": list(outcomes), "rounds": rounds, "findings": findings, "relay": list(relay_rows)}

    @staticmethod
    def compute_stats(rows: Mapping[str, Sequence[Sequence[Any]]]) -> dict[str, Any]:
        """Pure aggregation over `stats_rows` output (no I/O)."""
        outcomes = list(rows.get("outcomes") or ())
        rounds = list(rows.get("rounds") or ())
        findings = list(rows.get("findings") or ())
        relay_rows = list(rows.get("relay") or ())
        task_map: dict[str, dict[str, Any]] = {}
        for r in outcomes:
            try:
                mods = json.loads(r[13] or "[]")
                if not isinstance(mods, list):
                    mods = []
            except ValueError:
                mods = []
            task_map[r[0]] = {
                "task_id": r[0],
                "number": r[1],
                "created_at": r[2],
                "closed_at": r[3],
                "final_status": r[4],
                "initial_profile": r[5] or "(unset)",
                "final_profile": r[6] or "(unset)",
                "had_review_step": int(r[7] or 0),
                "no_review": int(r[8] or 0),
                "auto_triaged": int(r[9] or 0),
                "small_diff": int(r[10] or 0),
                "source_lines": int(r[11] or 0),
                "total_lines": int(r[12] or 0),
                "top_modules": mods,
                "review_rounds": int(r[14] or 0),
                "escalations_count": int(r[15] or 0),
                "clarification_blocks": int(r[16] or 0),
                "advise_calls": int(r[17] or 0),
                "land_verify_fails": int(r[18] or 0),
                "reworked_within_48h": int(r[19] or 0),
                "worker_tokens": int(r[20] or 0),
                "reviewer_tokens": int(r[21] or 0),
                "worker_usd": float(r[22] or 0.0),
                "reviewer_usd": float(r[23] or 0.0),
                "is_code_task": int(r[24] or 0),
                "pm_caught": int(r[25] or 0),
            }

        rounds_by_task: dict[str, list[Any]] = defaultdict(list)
        for r in rounds:
            rounds_by_task[r[0]].append(r)

        # 1. Summary KPIs
        finding_counts: dict[str, int] = defaultdict(int)
        for f in findings:
            finding_counts[f[4]] += 1

        code_tasks = [t for t in task_map.values() if t["is_code_task"]]
        summary = {
            "tasks": len(task_map),
            "code_tasks": len(code_tasks),
            "merged_tasks": sum(1 for t in task_map.values() if t["final_status"] == "merged"),
            "reviewed_tasks": sum(1 for t in task_map.values() if t["review_rounds"] > 0),
            "no_review_tasks": sum(1 for t in code_tasks if t["no_review"] or not t["had_review_step"]),
            "auto_triaged_tasks": sum(1 for t in code_tasks if t["auto_triaged"]),
            "verify_fails": sum(1 for t in task_map.values() if t["land_verify_fails"] > 0),
            "reworks_48h": sum(1 for t in code_tasks if t["reworked_within_48h"] > 0),
            "review_rounds": len(rounds),
            "findings_total": len(findings),
            "tp_fixed": finding_counts["tp_fixed"],
            "tp_test_fix": finding_counts["tp_test_fix"],
            "fp_overruled": finding_counts["fp_overruled"],
            "unmodified": finding_counts["unmodified"],
            "worker_usd": round(sum(t["worker_usd"] for t in task_map.values()), 4),
            "reviewer_usd": round(sum(t["reviewer_usd"] for t in task_map.values()), 4),
            "relay_turns": len(relay_rows),
        }

        # 2. Module Profile ROI (Card 1)
        mod_prof: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for t in code_tasks:
            mods = t["top_modules"] or ["(unknown)"]
            for mp in mods[:2]:
                mod_prof[(mp, t["initial_profile"])].append(t)

        # Compute hard baseline cost per module for recommendation rule.
        hard_cost_by_mod: dict[str, float] = {}
        for (mp, prof), items_list in mod_prof.items():
            if prof == "hard" and items_list:
                hard_cost_by_mod[mp] = sum(x["worker_usd"] + x["reviewer_usd"] for x in items_list) / len(items_list)

        module_profile_roi: list[dict[str, Any]] = []
        for (mp, prof), items_list in sorted(mod_prof.items(), key=lambda kv: (-len(kv[1]), kv[0])):
            n = len(items_list)
            first_pass = 0
            retry_or_esc = 0
            for x in items_list:
                rlist = sorted(rounds_by_task.get(x["task_id"], ()), key=lambda r: r[1])
                r1_clean = (not rlist) or (rlist[0][5] == "passed")
                no_escape = (x["land_verify_fails"] == 0 and x["reworked_within_48h"] == 0 and x["pm_caught"] == 0)
                if r1_clean and no_escape and x["escalations_count"] == 0:
                    first_pass += 1
                had_blocker_round = any(r[5] == "blockers" and r[7] in ("accepted_kickback", "accepted_escalate") for r in rlist)
                if had_blocker_round or x["review_rounds"] >= 2 or x["escalations_count"] >= 1:
                    retry_or_esc += 1
            fpr = round(first_pass / n, 4) if n else 0.0
            roe = round(retry_or_esc / n, 4) if n else 0.0
            mean_usd = round(sum(x["worker_usd"] + x["reviewer_usd"] for x in items_list) / n, 4) if n else 0.0
            mean_src = round(sum(x["source_lines"] for x in items_list) / n, 1) if n else 0.0
            rec = ""
            if prof == "standard" and n >= 6 and roe >= 0.45:
                h_cost = hard_cost_by_mod.get(mp)
                if h_cost is None or mean_usd >= h_cost * 0.9:
                    rec = "hard"
            elif prof == "hard" and n >= 10 and fpr >= 0.95 and mean_src <= 50.0:
                rec = "standard"
            module_profile_roi.append({
                "module": mp,
                "initial_profile": prof,
                "tasks": n,
                "fpr": fpr,
                "retry_or_escalate_rate": roe,
                "mean_total_usd": mean_usd,
                "mean_source_lines": mean_src,
                "verify_escapes": sum(1 for x in items_list if x["land_verify_fails"] > 0),
                "reworks_48h": sum(1 for x in items_list if x["reworked_within_48h"] > 0),
                "recommend_profile": rec,
            })

        # 3. Review Gate / No-Review Escape Rate (Card 2)
        ungated = [t for t in code_tasks if t["no_review"] or (not t["had_review_step"]) or t["auto_triaged"]]
        ungated_escapes = [
            t for t in ungated if t["land_verify_fails"] > 0 or t["reworked_within_48h"] > 0 or t["pm_caught"] > 0
        ]
        ungated_by_mod: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for t in ungated:
            for mp in (t["top_modules"] or ["(unknown)"])[:2]:
                ungated_by_mod[mp].append(t)
        gate_modules: list[dict[str, Any]] = []
        for mp, items_list in sorted(ungated_by_mod.items(), key=lambda kv: (-len(kv[1]), kv[0])):
            n = len(items_list)
            esc_cnt = sum(
                1 for x in items_list if x["land_verify_fails"] > 0 or x["reworked_within_48h"] > 0 or x["pm_caught"] > 0
            )
            esc_rate = round(esc_cnt / n, 4) if n else 0.0
            gate_modules.append({
                "module": mp,
                "tasks": n,
                "verify_fails": sum(1 for x in items_list if x["land_verify_fails"] > 0),
                "reworks_48h": sum(1 for x in items_list if x["reworked_within_48h"] > 0),
                "pm_caught": sum(1 for x in items_list if x["pm_caught"] > 0),
                "escapes": esc_cnt,
                "escape_rate": esc_rate,
                "tighten_candidate": bool(esc_cnt >= 2 or (n >= 5 and esc_rate > 0.10)),
            })
        review_gate = {
            "ungated_tasks": len(ungated),
            "ungated_escapes": len(ungated_escapes),
            "escape_rate": round(len(ungated_escapes) / len(ungated), 4) if ungated else 0.0,
            "by_module": gate_modules,
        }

        # 4. Reviewer Models Precision / Recall / $/TP (Card 3)
        tp_findings_by_round: dict[tuple[str, int], int] = defaultdict(int)
        for f in findings:
            if f[4] in ("tp_fixed", "tp_test_fix"):
                tp_findings_by_round[(f[0], int(f[1]))] += 1

        rev_groups: dict[tuple[str, str, str], dict[str, Any]] = {}
        for r in rounds:
            tid, rno, wprof, rkind, rmodel, verdict, tfix, pm_act, rusd, _ = r
            key = (wprof or "(unset)", rkind or "unknown", rmodel or "default")
            g = rev_groups.get(key)
            if g is None:
                g = rev_groups[key] = {
                    "worker_profile": key[0],
                    "reviewer_kind": key[1],
                    "reviewer_model": key[2],
                    "rounds": 0,
                    "tp_rounds": 0,
                    "fp_overruled_rounds": 0,
                    "tp_findings": 0,
                    "reviewer_usd": 0.0,
                    "reviewed_tasks": set(),
                    "escaped_tasks": set(),
                }
            g["rounds"] += 1
            g["reviewed_tasks"].add(tid)
            g["reviewer_usd"] += float(rusd or 0.0)
            tp_f = tp_findings_by_round.get((tid, int(rno)), 0)
            g["tp_findings"] += tp_f
            if pm_act in ("accepted_kickback", "accepted_escalate") or int(tfix or 0) > 0:
                g["tp_rounds"] += 1
            elif pm_act == "overruled_fp":
                g["fp_overruled_rounds"] += 1
            tinfo = task_map.get(tid)
            if tinfo and (tinfo["land_verify_fails"] > 0 or tinfo["reworked_within_48h"] > 0 or pm_act == "pm_caught_extra"):
                g["escaped_tasks"].add(tid)

        reviewer_models: list[dict[str, Any]] = []
        for g in sorted(rev_groups.values(), key=lambda x: (-x["rounds"], x["worker_profile"], x["reviewer_kind"])):
            denom_p = g["tp_rounds"] + g["fp_overruled_rounds"]
            precision = round(g["tp_rounds"] / denom_p, 4) if denom_p > 0 else None
            rev_tasks_n = len(g["reviewed_tasks"])
            esc_rate = round(len(g["escaped_tasks"]) / rev_tasks_n, 4) if rev_tasks_n > 0 else 0.0
            usd_val = round(g["reviewer_usd"], 4)
            usd_per_tp = round(usd_val / max(1, g["tp_findings"]), 4) if usd_val > 0 else 0.0
            reviewer_models.append({
                "worker_profile": g["worker_profile"],
                "reviewer_kind": g["reviewer_kind"],
                "reviewer_model": g["reviewer_model"],
                "rounds": g["rounds"],
                "reviewed_tasks": rev_tasks_n,
                "tp_rounds": g["tp_rounds"],
                "fp_overruled_rounds": g["fp_overruled_rounds"],
                "precision": precision,
                "escape_rate": esc_rate,
                "tp_findings": g["tp_findings"],
                "reviewer_usd": usd_val,
                "usd_per_tp": usd_per_tp,
            })

        # 5. PM Four-Hop Relay Latency Scorecard (Card 4)
        relay_groups: dict[tuple[str, str], list[tuple[Any, ...]]] = defaultdict(list)
        for rr in relay_rows:
            relay_groups[(str(rr[1] or "unknown"), str(rr[2] or "unknown"))].append(rr)

        pm_relay_by_model: list[dict[str, Any]] = []
        for (eng, mod), rows_list in sorted(relay_groups.items(), key=lambda kv: (-len(kv[1]), kv[0])):
            n = len(rows_list)
            h1 = [int(x[4] or 0) for x in rows_list]
            h2 = [int(x[5] or 0) for x in rows_list]
            h3 = [int(x[6] or 0) for x in rows_list]
            h4 = [int(x[7] or 0) for x in rows_list]
            busy_cnt = sum(1 for x in rows_list if int(x[3] or 0) > 0)
            relay_only = [x for x in rows_list if str(x[9] or "")]
            one_step = sum(1 for x in relay_only if int(x[8] or 0) <= 1)
            async_cnt = sum(1 for x in relay_only if int(x[10] or 0) > 0)
            pm_relay_by_model.append({
                "pm_engine": eng,
                "pm_model": mod,
                "turns": n,
                "relay_turns": len(relay_only),
                "pre_busy_rate": round(busy_cnt / n, 4) if n else 0.0,
                "hop1_p50_ms": _percentile(h1, 0.50),
                "hop1_p90_ms": _percentile(h1, 0.90),
                "hop2_p50_ms": _percentile(h2, 0.50),
                "hop2_p90_ms": _percentile(h2, 0.90),
                "hop3_p50_ms": _percentile(h3, 0.50),
                "hop3_p90_ms": _percentile(h3, 0.90),
                "hop4_p50_ms": _percentile(h4, 0.50),
                "hop4_p90_ms": _percentile(h4, 0.90),
                "one_step_relay_rate": round(one_step / len(relay_only), 4) if relay_only else None,
                "async_rate": round(async_cnt / len(relay_only), 4) if relay_only else None,
            })

        all_h1 = [int(x[4] or 0) for x in relay_rows]
        all_h2 = [int(x[5] or 0) for x in relay_rows]
        all_h3 = [int(x[6] or 0) for x in relay_rows]
        all_h4 = [int(x[7] or 0) for x in relay_rows]
        all_relay_only = [x for x in relay_rows if str(x[9] or "")]
        pm_relay = {
            "turns": len(relay_rows),
            "relay_turns": len(all_relay_only),
            "one_step_relay_rate": (
                round(sum(1 for x in all_relay_only if int(x[8] or 0) <= 1) / len(all_relay_only), 4)
                if all_relay_only else None
            ),
            "async_rate": (
                round(sum(1 for x in all_relay_only if int(x[10] or 0) > 0) / len(all_relay_only), 4)
                if all_relay_only else None
            ),
            "pre_busy_rate": round(sum(1 for x in relay_rows if int(x[3] or 0) > 0) / len(relay_rows), 4) if relay_rows else 0.0,
            "hop1_p50_ms": _percentile(all_h1, 0.50),
            "hop1_p90_ms": _percentile(all_h1, 0.90),
            "hop2_p50_ms": _percentile(all_h2, 0.50),
            "hop2_p90_ms": _percentile(all_h2, 0.90),
            "hop3_p50_ms": _percentile(all_h3, 0.50),
            "hop3_p90_ms": _percentile(all_h3, 0.90),
            "hop4_p50_ms": _percentile(all_h4, 0.50),
            "hop4_p90_ms": _percentile(all_h4, 0.90),
            "by_model": pm_relay_by_model,
        }

        return {
            "summary": summary,
            "module_profile_roi": module_profile_roi,
            "review_gate": review_gate,
            "reviewer_models": reviewer_models,
            "pm_relay": pm_relay,
        }

    def findings(
        self,
        *,
        range_name: str = "30d",
        outcome: str = "",
        category: str = "",
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        """Query attributed review findings joined with task/round metadata."""
        rng = range_name if range_name in ("7d", "30d", "all") else "30d"
        cutoff_iso, _ = _range_cutoff_iso(self.ctx.clock.datetime_now(), rng)
        clauses: list[str] = []
        params: list[Any] = []
        if cutoff_iso:
            clauses.append("COALESCE(NULLIF(r.reported_at, ''), NULLIF(o.closed_at, ''), o.created_at) >= ?")
            params.append(cutoff_iso)
        if outcome:
            clauses.append("f.outcome = ?")
            params.append(outcome.strip().lower())
        if category:
            clauses.append("f.category = ?")
            params.append(category.strip().lower())
        where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        lim = max(1, min(500, int(limit or 50)))
        params.append(lim)

        con = self._connect()
        try:
            rows = con.execute(
                "SELECT f.id, f.task_id, o.number, f.round_no, f.finding_idx, f.category, "
                "f.file_path, f.module_prefix, f.summary, f.outcome, f.fix_commit_sha, "
                "r.verdict, r.pm_action, r.reviewer_kind, r.reviewer_model, r.reported_at "
                "FROM review_findings f "
                "LEFT JOIN task_outcomes o ON f.task_id = o.task_id "
                "LEFT JOIN review_rounds r ON f.task_id = r.task_id AND f.round_no = r.round_no "
                f"{where_sql} "
                "ORDER BY COALESCE(r.reported_at, o.closed_at, o.created_at) DESC, f.id DESC LIMIT ?",
                params,
            ).fetchall()
        finally:
            con.close()

        return [
            {
                "id": int(r[0]),
                "task_id": r[1],
                "number": r[2],
                "round_no": int(r[3]),
                "finding_idx": int(r[4]),
                "category": r[5],
                "file_path": r[6] or "",
                "module_prefix": r[7] or "",
                "summary": r[8],
                "outcome": r[9],
                "fix_commit_sha": r[10] or "",
                "verdict": r[11] or "",
                "pm_action": r[12] or "",
                "reviewer_kind": r[13] or "",
                "reviewer_model": r[14] or "",
                "reported_at": r[15] or "",
            }
            for r in rows
        ]


# --- M3: Zero-extra-tool-call read-only online routing hints (<5ms, silent when no match) ---

def compute_flywheel_stats(rows: Mapping[str, Sequence[Sequence[Any]]]) -> dict[str, Any]:
    """`summary / module_profile_roi / review_gate / reviewer_models / pm_relay` for raw `stats_rows`."""
    return FlywheelStore.compute_stats(rows)


def merge_stats_rows(
    by_slug: Mapping[str, Mapping[str, Sequence[Sequence[Any]]]],
) -> dict[str, list[tuple[Any, ...]]]:
    """Merge per-project `stats_rows` into one bundle; task ids are namespaced `<slug>/<task_id>` so equal
    ids in two projects never share rounds or findings."""
    merged: dict[str, list[tuple[Any, ...]]] = {"outcomes": [], "rounds": [], "findings": [], "relay": []}
    for slug in sorted(by_slug):
        rows = by_slug[slug]
        for key in ("outcomes", "rounds", "findings"):
            merged[key].extend((f"{slug}/{r[0]}", *tuple(r)[1:]) for r in rows.get(key) or ())
        merged["relay"].extend(tuple(r) for r in rows.get("relay") or ())
    return merged


def _connect_readonly_db(db_path: Path) -> sqlite3.Connection | None:
    """Open an existing `flywheel.sqlite3` strictly read-only without creating files or syncing."""
    if not db_path.is_file():
        return None
    try:
        uri = f"file:{db_path.as_posix()}?mode=ro"
        con = sqlite3.connect(uri, uri=True, timeout=0.5)
        con.execute("PRAGMA busy_timeout=500")
        return con
    except sqlite3.Error:
        try:
            con = sqlite3.connect(str(db_path), timeout=0.5)
            con.execute("PRAGMA query_only=ON")
            con.execute("PRAGMA busy_timeout=500")
            return con
        except sqlite3.Error:
            return None


def _modules_from_paths(paths: Sequence[str]) -> list[str]:
    """Derive distinct module prefixes from repo-relative paths, preferring non-test source files."""
    src_mods: list[str] = []
    all_mods: list[str] = []
    seen_src: set[str] = set()
    seen_all: set[str] = set()
    for raw in paths or ():
        norm = normalize_rel_path(str(raw or ""))
        if not norm:
            continue
        mp = module_prefix_of(norm)
        if not mp or mp == "(root)":
            continue
        if mp not in seen_all:
            seen_all.add(mp)
            all_mods.append(mp)
        if not side_file(norm) and mp not in seen_src:
            seen_src.add(mp)
            src_mods.append(mp)
    return src_mods or all_mods


def _query_module_risk_30d(
    ctx: Context,
    slug: str,
    target_modules: Sequence[str],
) -> dict[str, dict[str, Any]]:
    """Fast read-only 30d risk aggregation for `target_modules` directly from local `flywheel.sqlite3`."""
    if not slug or not target_modules:
        return {}
    wanted = set(target_modules)
    db_path = ctx.home.project(slug).flywheel_db
    con = _connect_readonly_db(db_path)
    if con is None:
        return {}
    try:
        cutoff_iso, _ = _range_cutoff_iso(ctx.clock.datetime_now(), "30d")
        rows = con.execute(
            "SELECT task_id, initial_profile, had_review_step, no_review, auto_triaged, "
            "top_modules_json, review_rounds, escalations_count, land_verify_fails, "
            "reworked_within_48h, pm_caught "
            "FROM task_outcomes "
            "WHERE is_code_task = 1 AND COALESCE(NULLIF(closed_at, ''), created_at) >= ?",
            (cutoff_iso,),
        ).fetchall()
        if not rows:
            return {}
        matched_rows: list[tuple[tuple[Any, ...], list[str]]] = []
        matched_tids: list[str] = []
        for r in rows:
            try:
                mods = json.loads(r[5] or "[]")
                if not isinstance(mods, list):
                    continue
            except ValueError:
                continue
            hit_mods = [str(m) for m in mods[:2] if str(m) in wanted]
            if hit_mods:
                matched_rows.append((r, hit_mods))
                matched_tids.append(str(r[0]))
        if not matched_rows:
            return {}

        rounds_by_task: dict[str, list[tuple[int, str, str]]] = defaultdict(list)
        placeholders = ",".join("?" for _ in matched_tids)
        for rr in con.execute(
            f"SELECT task_id, round_no, verdict, pm_action FROM review_rounds WHERE task_id IN ({placeholders})",
            matched_tids,
        ):
            rounds_by_task[str(rr[0])].append((int(rr[1] or 0), str(rr[2] or ""), str(rr[3] or "")))
    except sqlite3.Error:
        return {}
    finally:
        with contextlib.suppress(sqlite3.Error):
            con.close()

    agg: dict[str, dict[str, Any]] = {}
    for r, hit_mods in matched_rows:
        tid = str(r[0])
        init_prof = str(r[1] or "(unset)").strip().lower() or "(unset)"
        had_rev = int(r[2] or 0)
        no_rev = int(r[3] or 0)
        auto_tr = int(r[4] or 0)
        rev_rounds = int(r[6] or 0)
        esc_cnt = int(r[7] or 0)
        verify_fails = int(r[8] or 0)
        reworks = int(r[9] or 0)
        pm_caught = int(r[10] or 0)

        rlist = sorted(rounds_by_task.get(tid, ()), key=lambda x: x[0])
        r1_clean = (not rlist) or (rlist[0][1] == "passed")
        has_escape = (verify_fails > 0) or (reworks > 0) or (pm_caught > 0)
        is_first_pass = r1_clean and (not has_escape) and (esc_cnt == 0)
        had_blocker = any(v == "blockers" and act in ("accepted_kickback", "accepted_escalate") for _, v, act in rlist)
        is_kickback_or_esc = had_blocker or (rev_rounds >= 2) or (esc_cnt >= 1)
        is_ungated = bool(no_rev or (not had_rev) or auto_tr)

        for mp in hit_mods:
            st = agg.get(mp)
            if st is None:
                st = agg[mp] = {
                    "module": mp,
                    "tasks": 0,
                    "first_pass": 0,
                    "kickback_or_esc": 0,
                    "verify_escapes": 0,
                    "reworks_48h": 0,
                    "ungated_tasks": 0,
                    "ungated_escapes": 0,
                    "by_profile": defaultdict(lambda: {"tasks": 0, "kickback_or_esc": 0}),
                }
            st["tasks"] += 1
            if is_first_pass:
                st["first_pass"] += 1
            if is_kickback_or_esc:
                st["kickback_or_esc"] += 1
            if verify_fails > 0:
                st["verify_escapes"] += 1
            if reworks > 0:
                st["reworks_48h"] += 1
            if is_ungated:
                st["ungated_tasks"] += 1
                if has_escape:
                    st["ungated_escapes"] += 1
            pb = st["by_profile"][init_prof]
            pb["tasks"] += 1
            if is_kickback_or_esc:
                pb["kickback_or_esc"] += 1

    out: dict[str, dict[str, Any]] = {}
    for mp, st in agg.items():
        n = st["tasks"]
        out[mp] = {
            "module": mp,
            "tasks": n,
            "fpr": (st["first_pass"] / n) if n else 1.0,
            "kickback_or_esc": st["kickback_or_esc"],
            "kickback_rate": (st["kickback_or_esc"] / n) if n else 0.0,
            "verify_escapes": st["verify_escapes"],
            "reworks_48h": st["reworks_48h"],
            "ungated_tasks": st["ungated_tasks"],
            "ungated_escapes": st["ungated_escapes"],
            "by_profile": dict(st["by_profile"]),
        }
    return out


def diff_risk_hint(ctx: Context, slug: str, touched_paths: Sequence[str]) -> str:
    """Return a single-line 30d flywheel risk summary for `pm.py diff <id>`, or `''` when no risk hits."""
    mods = _modules_from_paths(touched_paths)
    if not mods:
        return ""
    stats_map = _query_module_risk_30d(ctx, slug, mods)
    if not stats_map:
        return ""

    risky: list[tuple[tuple[int, int, float, int], dict[str, Any]]] = []
    for mp in mods:
        st = stats_map.get(mp)
        if not st:
            continue
        escapes = st["verify_escapes"] + st["reworks_48h"]
        high_kickback = st["tasks"] >= 3 and st["kickback_rate"] >= 0.40
        has_ungated_escape = st["ungated_escapes"] >= 1
        low_fpr_escape = st["tasks"] >= 3 and st["fpr"] <= 0.65 and escapes >= 1
        if not (has_ungated_escape or high_kickback or low_fpr_escape):
            continue
        rank = (
            1 if has_ungated_escape else 0,
            st["ungated_escapes"] + escapes,
            st["kickback_rate"],
            st["tasks"],
        )
        risky.append((rank, st))

    if not risky:
        return ""
    risky.sort(key=lambda item: item[0], reverse=True)
    top = risky[0][1]
    fpr_pct = int(round(top["fpr"] * 100))
    details: list[str] = [f"{top['tasks']} tasks", f"FPR {fpr_pct}%"]
    if top["verify_escapes"]:
        details.append(f"{top['verify_escapes']} verify-escapes")
    if top["reworks_48h"]:
        details.append(f"{top['reworks_48h']} 48h-reworks")
    if top["ungated_escapes"] and not (top["verify_escapes"] or top["reworks_48h"]):
        details.append(f"{top['ungated_escapes']} ungated-escapes")
    if not (top["verify_escapes"] or top["reworks_48h"] or top["ungated_escapes"]) and top["kickback_or_esc"]:
        kb_pct = int(round(top["kickback_rate"] * 100))
        details.append(f"{kb_pct}% kickback")
    return f"flywheel: {top['module']} (30d: {', '.join(details)}) -> review recommended"


def dispatch_risk_hint(
    ctx: Context,
    slug: str,
    *,
    predicted_paths: Sequence[str],
    profile: str,
    has_review: bool,
    task_ref: str = "",
) -> str:
    """Return a single-line non-blocking reminder for `pm.py dispatch` receipt, or `''` when silent."""
    prof = str(profile or "").strip().lower()
    low_profile = prof in ("light", "standard")
    if has_review and not low_profile:
        return ""
    mods = _modules_from_paths(predicted_paths)
    if not mods:
        return ""
    stats_map = _query_module_risk_30d(ctx, slug, mods)
    if not stats_map:
        return ""

    best: tuple[tuple[int, float, int], str] | None = None
    for mp in mods:
        st = stats_map.get(mp)
        if not st:
            continue
        pb = st["by_profile"].get(prof) if low_profile else None
        prof_n = int(pb["tasks"]) if pb else 0
        prof_kb = int(pb["kickback_or_esc"]) if pb else 0
        prof_rate = (prof_kb / prof_n) if prof_n else 0.0
        low_prof_hit = low_profile and prof_n >= 3 and prof_rate >= 0.45

        ungated_esc = int(st["ungated_escapes"])
        missing_rev_hit = (not has_review) and (
            ungated_esc >= 1 or (st["tasks"] >= 3 and st["kickback_rate"] >= 0.40)
        )
        if not (low_prof_hit or missing_rev_hit):
            continue

        clauses: list[str] = []
        if low_prof_hit:
            clauses.append(f"{int(round(prof_rate * 100))}% kickback/escalate on {prof} ({prof_kb}/{prof_n})")
        elif missing_rev_hit and st["tasks"] >= 3 and st["kickback_rate"] >= 0.40 and ungated_esc == 0:
            clauses.append(
                f"{int(round(st['kickback_rate'] * 100))}% kickback/escalate ({st['kickback_or_esc']}/{st['tasks']})"
            )
        if not has_review and ungated_esc >= 1:
            clauses.append(f"{ungated_esc} escape(s) without @review")

        suggestions: list[str] = []
        if not has_review and missing_rev_hit:
            ref = task_ref or "<id>"
            suggestions.append(f"`pm.py update {ref} --plan \"...; @review\"`")
        if low_prof_hit:
            next_prof = "hard" if prof == "standard" else "standard"
            suggestions.append(f"`--profile {next_prof}`")
        msg = (
            f"note: {mp} had {' and '.join(clauses)}; "
            f"consider {' or '.join(suggestions)} if touching core state."
        )
        score = (1 if (low_prof_hit and missing_rev_hit) else 0, max(prof_rate, st["kickback_rate"]), ungated_esc)
        if best is None or score > best[0]:
            best = (score, msg)
    return best[1] if best is not None else ""


def handover_proposals_hint(ctx: Context, slug: str) -> str:
    """Return a single silent summary line for `pm.py handover` when `proposals.json` has pending items."""
    if not slug:
        return ""
    prop_path = ctx.home.project(slug).flywheel_proposals
    if not prop_path.is_file():
        return ""
    try:
        raw = json.loads(prop_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ""
    items = raw.get("proposals") if isinstance(raw, dict) else (raw if isinstance(raw, list) else [])
    if not isinstance(items, list):
        return ""
    pending = [p for p in items if isinstance(p, dict) and str(p.get("status") or "").strip().lower() == "pending"]
    if not pending:
        return ""
    kind_counts: dict[str, int] = defaultdict(int)
    for p in pending:
        k = str(p.get("kind") or "proposal").strip()
        kind_counts[k] += 1
    summary = ", ".join(f"{cnt} {k}" for k, cnt in sorted(kind_counts.items()))
    return ctx.config.tr(
        f"flywheel: {len(pending)} pending proposal(s) ({summary}) — review with `pm.py flywheel proposals`.",
        f"flywheel：{len(pending)} 条待签收候选（{summary}）— 运行 `pm.py flywheel proposals` 查看。",
    )
