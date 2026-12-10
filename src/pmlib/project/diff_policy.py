"""Shared branch diff sizing, UI/binary/deletion detection, and risk-marker checks (`pm.py diff` and
Deliverer `auto_triage_review`). Layer 2.
"""
from __future__ import annotations

from pathlib import Path
import re
from typing import Any, Iterable, Sequence

SMALL_SOURCE = 40   # a change small enough to review/approve safely: source lines ...
SMALL_TOTAL = 150   # ... and all lines, tests and evidence included

UI_SUFFIXES = (
    ".css", ".scss", ".html", ".svg", ".png", ".jpg", ".jpeg", ".gif", ".webp",
    ".jsx", ".tsx", ".vue", ".svelte", ".xib", ".storyboard",
)

# Paths whose edits carry elevated operational, security, release, or contract risk.
RISK_PATH_RE = re.compile(
    r"(?:^|/)(?:"
    r"\.github/"
    r"|workflows/"
    r"|migrations?/"
    r"|contracts/"
    r"|install\.(?:py|sh|ps1)$"
    r"|setup\.py$"
    r"|dockerfile(?:\..*)?$"
    r"|makefile$"
    r"|pyproject\.toml$"
    r"|package(?:-lock)?\.json$"
    r"|cargo\.(?:toml|lock)$"
    r"|go\.(?:mod|sum)$"
    r"|[^/]*(?:auth|authz|security|secret|credential|password|passwd|token|permission|policy|hook|seat|schema|lock|crypto|cert|key)[^/]*"
    r")",
    re.I,
)

# Risk/uncertainty and branch-only / do-not-merge phrases in task title/brief/note that should force human/PM judgement.
RISK_TEXT_RE = re.compile(
    r"(?:"
    r"\b(?:breaking|security|secret|credential|auth|authz|permission|migration|release|deploy|rollback|"
    r"caveat|warning|unverified|not verified|skipped|failed|failing|blocker|blockers|manual review|"
    r"needs review|needs decision|risky|high risk|destructive|wip|do not merge|don't merge|dnm|"
    r"not merge|skip(?:ping)? merge|without merge|"
    r"branch[- ]only|no[- ]merge|keep on (?:the )?branch|stay on (?:the )?branch|do not land|don't land|"
    r"no[- ]land|hold merge|draft pr|pr only|leave unmerged)\b"
    r"|(?:破坏性|安全|密钥|凭据|鉴权|权限|迁移|发布|部署|回滚|未验证|跳过|失败|阻塞|需确认|请确认|需人工|人工判断|"
    r"高风险|风险|暂不合入|暂不合|不要合并|不要合|不合入|不合\s*main|不合进|不合到|勿合|无需合|不用合|免合|先不合|"
    r"仅分支|只在分支|留在分支|挂分支|待验收|等你(?:审查|审阅|确认|验收)|"
    r"不要\s*land|不执行\s*land|不自动合|只提\s*pr|仅提\s*pr)"
    r")",
    re.I,
)

_BRIEF_BOILERPLATE_RE = re.compile(
    r"^(?:Investigation\s*&\s*working rules:|调查与开工要求：|Red lines\b|红线[:：（(]|"
    r"Reporting\s*\(task\b|汇报（任务\b|##\s*Memory\b)",
    re.I,
)
_BRIEF_POINTER_RE = re.compile(r"^- \[(?:seq #|\d{4}-)|^- (?:User|PM|用户)[:：] ")

RISK_TAGS = frozenset({
    "risk", "high-risk", "security", "breaking", "manual", "needs-review", "release", "deploy", "ui",
})


def side_file(path: str) -> bool:
    """A test or evidence: not counted as source by `diff`. Docs count: for an agent, a playbook is code."""
    low = str(path or "").lower()  # Tests/ in a Swift package
    name = Path(low).name
    return (
        low.startswith(("evidence/", "tests/", "test/"))
        or "/tests/" in low
        or "/test/" in low
        or name.startswith("test_")
        or ".test." in name
        or name.endswith(("_test.py", "_test.go", ".spec.js", ".spec.ts"))
    )


def ui_file(path: str, text: str | None = None) -> bool:
    """A file whose change shows on screen: styles, pages, images, components, Xcode interface files and asset
    catalogs, a Swift file that imports SwiftUI or UIKit (text: its content on the branch), and a mod's own code and
    manifest (mods/<mod>/*.js, mod.json, its assets), whose result is visual. Tests are not."""
    p = str(path or "")
    name = Path(p).name.lower()
    if side_file(p):
        return False
    if name.endswith(UI_SUFFIXES) or ".xcassets/" in p:
        return True
    if text and name.endswith(".swift") and re.search(r"^\s*import\s+(SwiftUI|UIKit)\b", text, re.M):
        return True
    parts = Path(p).parts
    return len(parts) >= 3 and parts[0] == "mods" and "scripts" not in parts and (
        name.endswith((".js", ".mjs", ".ts")) or name == "mod.json"
    )


def risk_paths(paths: Iterable[str], extra_patterns: Sequence[str] = ()) -> list[str]:
    """Return paths matching built-in or extra risk path patterns (excluding pure test/evidence side files)."""
    compiled = [RISK_PATH_RE]
    for pat in extra_patterns:
        if isinstance(pat, str) and pat.strip():
            try:
                compiled.append(re.compile(pat, re.I))
            except re.error:
                continue
    hits: list[str] = []
    for raw in paths:
        p = str(raw or "").replace("\\", "/")
        if not p or side_file(p):
            continue
        if any(rx.search(p) for rx in compiled):
            hits.append(p)
    return hits


_BENIGN_NEGATION_RE = re.compile(r"无阻塞|\bno\s+blockers?\b", re.I)


def risk_text_reasons(texts: Iterable[str], extra_patterns: Sequence[str] = ()) -> list[str]:
    """Return distinct risk phrases matched in task metadata or report text."""
    compiled = [RISK_TEXT_RE]
    for pat in extra_patterns:
        if isinstance(pat, str) and pat.strip():
            try:
                compiled.append(re.compile(pat, re.I))
            except re.error:
                continue
    found: list[str] = []
    seen: set[str] = set()
    for raw in texts:
        s = _BENIGN_NEGATION_RE.sub("", str(raw or ""))
        if not s:
            continue
        for rx in compiled:
            m = rx.search(s)
            if m:
                tok = m.group(0).strip().lower()
                if tok and tok not in seen:
                    seen.add(tok)
                    found.append(m.group(0).strip())
    return found


def task_plan_texts(task: Any) -> list[str]:
    """Extract all step text strings from a task's `plan`, `outer_plan`, and `subplan` fields."""
    if not isinstance(task, dict):
        return []
    out: list[str] = []
    for field in ("plan", "outer_plan", "subplan"):
        raw = task.get(field)
        if isinstance(raw, str):
            s = raw.strip()
            if s:
                out.append(s)
        elif isinstance(raw, (list, tuple)):
            for step in raw:
                if isinstance(step, str):
                    s = step.strip()
                    if s:
                        out.append(s)
                elif isinstance(step, dict):
                    s = str(step.get("text") or "").strip()
                    if s:
                        out.append(s)
        elif isinstance(raw, dict):
            s = str(raw.get("text") or "").strip()
            if s:
                out.append(s)
    return out


def task_brief_body(brief: Any, *, max_bytes: int = 65536) -> str:
    """Extract the task-specific content of `task['brief']` (file path or inline string), dropping generic
    dispatch boilerplate (red lines, reporting rules, memory, conversation pointers)."""
    raw = str(brief or "").strip()
    if not raw:
        return ""
    text = raw
    if "\n" not in raw and len(raw) < 1024:
        p = Path(raw)
        try:
            if p.is_file():
                with open(p, "rb") as fh:
                    text = fh.read(max_bytes).decode("utf-8", errors="replace")
        except OSError:
            pass
    kept: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if _BRIEF_BOILERPLATE_RE.match(stripped):
            break
        if _BRIEF_POINTER_RE.match(stripped):
            continue
        kept.append(line)
    return "\n".join(kept).strip()


def parse_numstat_z_entries(numstat: str) -> list[tuple[int, int, str, bool, str]]:
    """Parse `git diff --numstat -z` output into `(added, removed, new_path, is_binary, old_path)` tuples.
    For renames, `old_path` holds the pre-rename path; for non-renames, `old_path` is `""`."""
    entries: list[tuple[int, int, str, bool, str]] = []
    tokens = iter(numstat.split("\0"))
    for token in tokens:
        if not token.strip():
            continue
        parts = token.lstrip("\n").split("\t", 2)
        if len(parts) != 3:
            continue
        added, removed, path = parts
        old_path = ""
        if not path:  # rename: old and new names follow as two NUL-delimited tokens
            old_path = next(tokens, "")
            path = next(tokens, "")
        if not path:
            continue
        binary = added == "-" or removed == "-"
        entries.append((0 if binary else int(added), 0 if binary else int(removed), path, binary, old_path))
    return entries


def parse_numstat_z(numstat: str) -> list[tuple[int, int, str, bool]]:
    """Parse `git diff --numstat -z` output into `(added, removed, path, is_binary)` tuples."""
    return [(a, r, p, b) for a, r, p, b, _old in parse_numstat_z_entries(numstat)]


def inspect_branch_diff(
    git: Any,
    repo: str | Path,
    branch: str,
    base: str,
    *,
    worktree: str | Path | None = None,
    require_worktree: bool = False,
    max_source: int = SMALL_SOURCE,
    max_total: int = SMALL_TOTAL,
    extra_risk_paths: Sequence[str] = (),
) -> dict[str, Any] | None:
    """Inspect `base...branch` using read-only git queries. Returns None when git diff fails or when
    `require_worktree=True` and the task has no distinct existing worktree directory."""
    wt = str(worktree or "").strip()
    if require_worktree:
        if not wt or not Path(wt).is_dir():
            return None
        try:
            if Path(wt).resolve() == Path(repo).resolve():
                return None
        except OSError:
            return None
        target_dir = wt
    else:
        target_dir = wt if wt and Path(wt).is_dir() else str(repo)
    resolved_base = git.merge_target(str(repo), base)
    span = f"{resolved_base}...{branch}"
    named = ("-c", "core.quotepath=off")
    numstat = git.run(target_dir, *named, "diff", "--numstat", "-z", span)
    if numstat is None:
        return None
    entries = parse_numstat_z_entries(numstat)
    files = [(a, r, p, b) for a, r, p, b, _ in entries]
    deleted_raw = git.run(target_dir, *named, "diff", "--name-only", "-z", "--diff-filter=D", span) or ""
    deleted = [p for p in deleted_raw.split("\0") if p.strip()]
    source = [
        (a, r, p, b)
        for a, r, p, b, old_p in entries
        if (not side_file(p)) or (bool(old_p) and not side_file(old_p))
    ]
    binaries = [p for _, _, p, b, _ in entries if b]

    def _on_ref(ref: str, p: str) -> str | None:
        return git.run(target_dir, "show", f"{ref}:{p}") if p.endswith(".swift") else None

    ui: list[str] = []
    seen_ui: set[str] = set()
    all_touched_paths: list[str] = []
    for _, _, new_p, _, old_p in entries:
        all_touched_paths.append(new_p)
        if ui_file(new_p, _on_ref(branch, new_p)) and new_p not in seen_ui:
            seen_ui.add(new_p)
            ui.append(new_p)
        if old_p:
            all_touched_paths.append(old_p)
            if ui_file(old_p, _on_ref(resolved_base, old_p)) and old_p not in seen_ui:
                seen_ui.add(old_p)
                ui.append(old_p)

    risky = risk_paths(all_touched_paths, extra_patterns=extra_risk_paths)
    all_lines = sum(f[0] + f[1] for f in files)
    source_lines = sum(f[0] + f[1] for f in source)
    ahead, dirty = git.git_state(target_dir, branch, resolved_base)

    reasons: list[str] = []
    if not files:
        reasons.append("empty diff")
    if ahead is not None and ahead <= 0:
        reasons.append("no commits ahead")
    if dirty:
        reasons.append(f"dirty worktree ({dirty} files)")
    if source_lines > max_source:
        reasons.append(f"source_lines={source_lines}>{max_source}")
    if all_lines > max_total:
        reasons.append(f"total_lines={all_lines}>{max_total}")
    if deleted:
        reasons.append(f"deleted={len(deleted)}")
    if binaries:
        reasons.append(f"binary={len(binaries)}")
    if ui:
        reasons.append(f"ui={len(ui)}")
    if risky:
        reasons.append(f"risk_paths={','.join(risky[:3])}")

    return {
        "repo": target_dir,
        "base": resolved_base,
        "span": span,
        "files": files,
        "file_paths": [f[2] for f in files],
        "touched_paths": all_touched_paths,
        "source_files": source,
        "deleted": deleted,
        "binaries": binaries,
        "ui": ui,
        "risk_paths": risky,
        "total_lines": all_lines,
        "source_lines": source_lines,
        "ahead": ahead,
        "dirty": dirty,
        "small": not reasons,
        "reasons": reasons,
    }
