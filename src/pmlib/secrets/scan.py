"""Pattern-based secret scanner and read-only scrub dry-run reporter. Layer 1.

Never returns, logs, or formats matched secret plaintext. Every finding is strictly
`{"line": int, "col": int, "kind": str, "suggested_ref": str}` (1-based line and column).
"""
from __future__ import annotations

import datetime
import json
from pathlib import Path
import re
from typing import Any, Iterator, Sequence

from ..errors import Refused

DISCORD_BLOCKED_PLACEHOLDER = "[含疑似密钥，已在本地拦截]"

# Left boundary prevents slug/word false positives such as `task-multi-repo-...` matching `sk-...`.
_LB = r"(?<![A-Za-z0-9_-])"
# For path/filename sanitization, treat `-` and `_` as separators (still blocking letter/digit prefixes like `task-`).
_PATH_LB = r"(?<![A-Za-z0-9])"

# Ordered from most specific to most general; overlapping matches keep the earlier (more specific) rule.
_PATTERN_SPECS: tuple[tuple[str, str, str], ...] = (
    ("private_key", "PRIVATE_KEY", r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----"),
    ("anthropic_api_key", "ANTHROPIC_API_KEY", _LB + r"sk-ant-[A-Za-z0-9_-]{20,}"),
    ("openai_api_key", "OPENAI_API_KEY", _LB + r"sk-[A-Za-z0-9_-]{20,}"),
    ("github_pat", "GITHUB_TOKEN", _LB + r"github_pat_[A-Za-z0-9_]{30,}"),
    ("github_token", "GITHUB_TOKEN", _LB + r"gh[pousr]_[A-Za-z0-9]{30,}"),
    ("aws_access_key", "AWS_ACCESS_KEY_ID", _LB + r"AKIA[0-9A-Z]{16}(?![A-Za-z0-9])"),
    ("slack_token", "SLACK_TOKEN", _LB + r"xox[baprs]-[A-Za-z0-9-]{10,}"),
    ("google_api_key", "GOOGLE_API_KEY", _LB + r"AIza[0-9A-Za-z_-]{30,}"),
    ("gitlab_pat", "GITLAB_TOKEN", _LB + r"glpat-[A-Za-z0-9_-]{20,}"),
    ("npm_token", "NPM_TOKEN", _LB + r"npm_[A-Za-z0-9]{20,}"),
    ("jwt", "JWT_TOKEN", _LB + r"eyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}(?:\.[A-Za-z0-9_-]{10,})?"),
    ("bearer_token", "BEARER_TOKEN", _LB + r"Bearer[ \t]+[A-Za-z0-9._~+/=-]{20,}"),
)

_COMPILED_PATTERNS: tuple[tuple[str, str, re.Pattern[str]], ...] = tuple(
    (kind, env_name, re.compile(pattern)) for kind, env_name, pattern in _PATTERN_SPECS
)

# Combined regex exported for drop-in use in memory/library/dream checks.
SECRET: re.Pattern[str] = re.compile("|".join(f"(?:{pattern})" for _, _, pattern in _PATTERN_SPECS))

_PATH_SECRET_RE: re.Pattern[str] = re.compile(
    "|".join(
        f"(?:{pattern.replace(_LB, _PATH_LB) if pattern.startswith(_LB) else pattern})"
        for _, _, pattern in _PATTERN_SPECS
    )
)

# Inline `KEY=value` or `--api-key=value` assignments inside service argv.
_ASSIGNMENT_RE = re.compile(
    r"(?<![A-Za-z0-9_.-])(?:--)?([A-Za-z_][A-Za-z0-9_-]{1,63})=([^\s'\"]+|'[^']*'|\"[^\"]*\")"
)
_HARMLESS_KEY_NAMES = frozenset({
    "PRIMARY_KEY", "FOREIGN_KEY", "SORT_KEY", "PARTITION_KEY", "SHARD_KEY",
    "CACHE_KEY", "GROUP_KEY", "ORDER_KEY", "INDEX_KEY", "SEARCH_KEY",
    "UNIQUE_KEY", "HASH_KEY", "RANGE_KEY", "HOT_KEY", "ROUTING_KEY",
})
_SENSITIVE_KEY_RE = re.compile(
    r"^(?:KEY|PASS|PWD)$|"
    r"_KEY$|"
    r"(?:^|_)(?:SECRET|TOKEN|PASSWORD|PASSWD|PASS|CREDENTIAL|CREDENTIALS|"
    r"APIKEY|ACCESSKEY|PRIVATEKEY|AUTHKEY|CLIENTKEY|SIGNINGKEY|ENCRYPTIONKEY)(?:_|$)",
    re.I,
)
_HARMLESS_VALUES = frozenset({"", "true", "false", "0", "1", "yes", "no", "null", "none", "off", "on"})

_JSON_STRING_LITERAL_RE = re.compile(r'"(?:\\.|[^"\\])*"')

_BINARY_SUFFIXES = frozenset({
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".bmp", ".svgz",
    ".pdf", ".zip", ".gz", ".tar", ".tgz", ".bz2", ".xz", ".7z",
    ".sqlite", ".sqlite3", ".db", ".db-shm", ".db-wal",
    ".pyc", ".pyo", ".so", ".dylib", ".dll", ".exe", ".bin", ".wasm",
    ".mp3", ".mp4", ".wav", ".mov", ".avi", ".woff", ".woff2", ".ttf", ".otf",
})
_SKIP_DIR_NAMES = frozenset({".git", "__pycache__", "node_modules"})


def _normalize_scope(scope: str) -> str:
    clean = str(scope or "").strip()
    return clean if clean else "global"


def _normalize_env_name(raw_key: str) -> str:
    norm = re.sub(r"[^A-Za-z0-9]+", "_", str(raw_key or "").strip()).strip("_").upper()
    if not norm or not norm[0].isalpha():
        norm = f"SECRET_{norm}" if norm else "SECRET_VALUE"
    return norm[:64]


def _overlaps(start: int, end: int, spans: list[tuple[int, int]]) -> bool:
    for s, e in spans:
        if start < e and end > s:
            return True
    return False


def has_secret(text: str | None) -> bool:
    """Fast boolean check for whether `text` matches any suspected secret pattern."""
    return bool(SECRET.search(str(text or "")))


def sanitize_path(path: Path | str) -> str:
    """Redact any suspected secret substrings embedded inside a file or directory path."""
    return _PATH_SECRET_RE.sub("<redacted>", str(path))


def scan_text(text: str | None, *, scope: str = "global", line_offset: int = 0) -> list[dict[str, Any]]:
    """Scan `text` for suspected secrets.

    Returns a list of `{"line": int, "col": int, "kind": str, "suggested_ref": str}` (1-based)
    sorted by position. Never includes matched plaintext or surrounding context.
    """
    raw = str(text or "")
    if not raw:
        return []
    norm_scope = _normalize_scope(scope)
    spans: list[tuple[int, int]] = []
    hits: list[tuple[int, int, str, str]] = []
    for kind, env_name, pattern in _COMPILED_PATTERNS:
        for match in pattern.finditer(raw):
            start, end = match.span()
            if _overlaps(start, end, spans):
                continue
            spans.append((start, end))
            hits.append((start, end, kind, env_name))
    if not hits:
        return []
    hits.sort(key=lambda item: (item[0], item[1]))
    findings: list[dict[str, Any]] = []
    for start, _end, kind, env_name in hits:
        line = line_offset + raw.count("\n", 0, start) + 1
        last_nl = raw.rfind("\n", 0, start)
        col = start - last_nl
        findings.append({
            "line": line,
            "col": col,
            "kind": kind,
            "suggested_ref": f"secret://{norm_scope}/{env_name}",
        })
    return findings


def _is_safe_assignment_value(raw_val: str) -> bool:
    val = raw_val.strip()
    if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
        val = val[1:-1].strip()
    if not val or val.lower() in _HARMLESS_VALUES:
        return True
    if val.startswith(("secret://", "«secret://", "$", "${")):
        return True
    if val.startswith("<") and val.endswith(">"):
        return True
    return False


def scan_argv(argv: Sequence[str], *, scope: str = "global") -> list[dict[str, Any]]:
    """Scan a command's argv for suspected secrets or inline `KEY=<value>` / `*_KEY=<value>` assignments.

    Returns findings with `{"line": int, "col": int, "kind": str, "suggested_ref": str}`
    (where `line` is the 1-based argv index). Never includes any plaintext value.
    """
    norm_scope = _normalize_scope(scope)
    findings: list[dict[str, Any]] = []
    for idx, raw_arg in enumerate(argv or (), 1):
        arg = str(raw_arg or "")
        if not arg:
            continue
        arg_hits = scan_text(arg, scope=norm_scope)
        if arg_hits:
            for item in arg_hits:
                findings.append({
                    "line": idx,
                    "col": item["col"],
                    "kind": item["kind"],
                    "suggested_ref": item["suggested_ref"],
                })
            continue
        for match in _ASSIGNMENT_RE.finditer(arg):
            key = match.group(1)
            val = match.group(2)
            norm_key = _normalize_env_name(key)
            if norm_key in _HARMLESS_KEY_NAMES or not _SENSITIVE_KEY_RE.search(norm_key):
                continue
            if _is_safe_assignment_value(val):
                continue
            findings.append({
                "line": idx,
                "col": match.start() + 1,
                "kind": "secret_env_assignment",
                "suggested_ref": f"secret://{norm_scope}/{norm_key}",
            })
    return findings


def _is_probably_binary(path: Path) -> bool:
    if path.suffix.lower() in _BINARY_SUFFIXES:
        return True
    try:
        with path.open("rb") as fh:
            head = fh.read(4096)
    except OSError:
        return True
    return b"\x00" in head


def _iter_json_strings(obj: Any) -> Iterator[str]:
    """Iteratively yield every string value (and dict key) inside a decoded JSON structure."""
    stack: list[Any] = [obj]
    while stack:
        cur = stack.pop()
        if isinstance(cur, str):
            yield cur
        elif isinstance(cur, dict):
            for k, v in reversed(list(cur.items())):
                stack.append(v)
                if isinstance(k, str):
                    stack.append(k)
        elif isinstance(cur, list):
            for item in reversed(cur):
                stack.append(item)


def _scan_decoded_json_line(line: str, lineno: int, *, scope: str) -> list[dict[str, Any]] | None:
    """Parse one JSONL/JSON line and scan decoded string fields so `\\n`-escaped secrets are never missed."""
    stripped = line.strip()
    if not stripped:
        return []
    try:
        row = json.loads(stripped)
    except ValueError:
        return None
    found: list[dict[str, Any]] = []
    for text in _iter_json_strings(row):
        if not SECRET.search(text):
            continue
        for item in scan_text(text, scope=scope):
            found.append({
                "line": lineno,
                "col": item["col"],
                "kind": item["kind"],
                "suggested_ref": item["suggested_ref"],
            })
    return found


def _scan_json_line_literals(line: str, lineno: int, *, scope: str) -> list[dict[str, Any]]:
    """Decode JSON string literals on a pretty-printed `.json` line and scan their decoded text."""
    found: list[dict[str, Any]] = []
    for match in _JSON_STRING_LITERAL_RE.finditer(line):
        try:
            decoded = json.loads(match.group(0))
        except ValueError:
            continue
        if not isinstance(decoded, str) or not SECRET.search(decoded):
            continue
        for item in scan_text(decoded, scope=scope):
            found.append({
                "line": lineno,
                "col": match.start() + 1,
                "kind": item["kind"],
                "suggested_ref": item["suggested_ref"],
            })
    return found


def scan_file(path: Path | str, *, scope: str = "global") -> list[dict[str, Any]]:
    """Stream-scan one text file line by line (decoding JSON/JSONL string fields); skips symlinks and binary files."""
    target = Path(path)
    if target.is_symlink() or not target.is_file() or _is_probably_binary(target):
        return []
    suffix = target.suffix.lower()
    is_jsonl = suffix == ".jsonl"
    is_json = suffix == ".json"
    findings: list[dict[str, Any]] = []
    try:
        with target.open("r", encoding="utf-8", errors="replace") as fh:
            for lineno, line in enumerate(fh, 1):
                if is_jsonl:
                    decoded_hits = _scan_decoded_json_line(line, lineno, scope=scope)
                    if decoded_hits is not None:
                        findings.extend(decoded_hits)
                        continue
                elif is_json:
                    decoded_hits = _scan_decoded_json_line(line, lineno, scope=scope)
                    if decoded_hits is not None:
                        findings.extend(decoded_hits)
                        continue
                    lit_hits = _scan_json_line_literals(line, lineno, scope=scope)
                    if lit_hits:
                        findings.extend(lit_hits)
                        continue
                if not SECRET.search(line):
                    continue
                findings.extend(scan_text(line, scope=scope, line_offset=lineno - 1))
    except OSError:
        return []
    return findings


def parse_since_seconds(raw: str | None) -> float | None:
    """Parse a relative duration (`30d`, `12h`, `45m`, `60s`) into seconds, or None when omitted."""
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    unit_mult = {"s": 1.0, "m": 60.0, "h": 3600.0, "d": 86400.0, "w": 604800.0}
    unit = text[-1].lower()
    body = text[:-1]
    if unit in unit_mult and body:
        try:
            val = float(body)
        except ValueError as err:
            raise Refused(f"invalid --since duration: {raw!r} (use e.g. 30d, 24h, 60m)") from err
        if val < 0:
            raise Refused(f"invalid --since duration: {raw!r} (must be non-negative)")
        return val * unit_mult[unit]
    raise Refused(f"invalid --since duration: {raw!r} (use e.g. 30d, 24h, 60m)")


def _iter_regular_files(root: Path) -> Iterator[Path]:
    if not root or root.is_symlink() or not root.exists():
        return
    if root.is_file():
        yield root
        return
    stack = [root]
    while stack:
        cur = stack.pop()
        try:
            entries = sorted(cur.iterdir(), key=lambda p: p.name)
        except OSError:
            continue
        subdirs: list[Path] = []
        for entry in entries:
            if entry.is_symlink():
                continue
            if entry.is_dir():
                if entry.name not in _SKIP_DIR_NAMES:
                    subdirs.append(entry)
            elif entry.is_file():
                yield entry
        stack.extend(reversed(subdirs))


def _within_since(path: Path, cutoff_ts: float | None) -> bool:
    if cutoff_ts is None:
        return True
    try:
        return path.stat().st_mtime >= cutoff_ts
    except OSError:
        return False


def _ledger_targets(home: Any) -> list[tuple[Path, str, str]]:
    """Yield `(path, category, scope)` for ledger files covered by `secret scrub`."""
    targets: list[tuple[Path, str, str]] = []
    sent_dir = Path(home.sent_dir)
    if sent_dir.is_dir() and not sent_dir.is_symlink():
        for path in _iter_regular_files(sent_dir):
            targets.append((path, "sent", "global"))
    projects_dir = Path(home.projects)
    if projects_dir.is_dir() and not projects_dir.is_symlink():
        try:
            proj_dirs = sorted(projects_dir.iterdir(), key=lambda p: p.name)
        except OSError:
            proj_dirs = []
        for pdir in proj_dirs:
            if pdir.is_symlink() or not pdir.is_dir():
                continue
            scope = f"project:{pdir.name}"
            conv = pdir / "conversation.jsonl"
            if conv.is_file() and not conv.is_symlink():
                targets.append((conv, "conversation", scope))
            helpers_dir = pdir / "helpers"
            if helpers_dir.is_dir() and not helpers_dir.is_symlink():
                for path in _iter_regular_files(helpers_dir):
                    targets.append((path, "helpers", scope))
    return targets


def _transcript_roots(ctx: Any) -> list[Path]:
    """Isolated transcript directories from `ctx` (never falls back to global `Path.home()`)."""
    roots: list[Path] = []
    seen: set[str] = set()
    for attr in ("claude_projects", "codex_sessions", "agy_dir", "pi_sessions"):
        cand = getattr(ctx, attr, None)
        if not cand:
            continue
        path = Path(cand)
        key = str(path)
        if key in seen or path.is_symlink() or not path.is_dir():
            continue
        seen.add(key)
        roots.append(path)
    return roots


def scrub_dry_run(ctx: Any, *, since: str | None = None) -> dict[str, Any]:
    """Read-only report of suspected secrets in ledger files and agent transcript directories.

    Never modifies any file and never includes plaintext secrets in its report (including filenames).
    Transcript directories are strictly report-only.
    """
    since_secs = parse_since_seconds(since)
    cutoff_ts = (ctx.clock.time() - since_secs) if since_secs is not None else None
    since_label = str(since).strip() if since else None

    by_kind: dict[str, int] = {}
    recommended: list[str] = []
    recommended_seen: set[str] = set()

    def _record_summary(findings: list[dict[str, Any]]) -> None:
        for item in findings:
            kind = str(item["kind"])
            by_kind[kind] = by_kind.get(kind, 0) + 1
            ref = str(item["suggested_ref"])
            if ref not in recommended_seen:
                recommended_seen.add(ref)
                recommended.append(ref)

    ledger_scanned = 0
    ledger_files: list[dict[str, Any]] = []
    ledger_total = 0
    for path, category, scope in _ledger_targets(ctx.home):
        if not _within_since(path, cutoff_ts):
            continue
        ledger_scanned += 1
        findings = scan_file(path, scope=scope)
        if findings:
            ledger_total += len(findings)
            _record_summary(findings)
            ledger_files.append({
                "path": sanitize_path(path),
                "category": category,
                "read_only": False,
                "findings": findings,
            })

    transcript_scanned = 0
    transcript_files: list[dict[str, Any]] = []
    transcript_total = 0
    for root in _transcript_roots(ctx):
        for path in _iter_regular_files(root):
            if not _within_since(path, cutoff_ts):
                continue
            transcript_scanned += 1
            findings = scan_file(path, scope="global")
            if findings:
                transcript_total += len(findings)
                _record_summary(findings)
                transcript_files.append({
                    "path": sanitize_path(path),
                    "category": "transcript",
                    "read_only": True,
                    "findings": findings,
                })

    cutoff_iso = (
        datetime.datetime.fromtimestamp(cutoff_ts, tz=datetime.timezone.utc).isoformat()
        if cutoff_ts is not None
        else None
    )
    return {
        "dry_run": True,
        "since": since_label,
        "since_cutoff": cutoff_iso,
        "ledger": {
            "scanned_files": ledger_scanned,
            "matched_files": len(ledger_files),
            "total_findings": ledger_total,
            "files": ledger_files,
        },
        "transcripts": {
            "report_only": True,
            "scanned_files": transcript_scanned,
            "matched_files": len(transcript_files),
            "total_findings": transcript_total,
            "files": transcript_files,
        },
        "summary": {
            "total_findings": ledger_total + transcript_total,
            "by_kind": dict(sorted(by_kind.items())),
            "recommended_rotations": sorted(recommended),
        },
    }
