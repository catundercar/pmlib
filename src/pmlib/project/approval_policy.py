"""Per-project approval policy rules, target-repo boundary & `git config` verification, and Hard-Floor enforcement. Layer 2.

A project may configure narrow allow-rules in its registration (`pms/<slug>.json` under `approval_policy`) so
trusted projects can skip approval for pure, explicit fast-forward `git push` commands inside the project's
own registered repository/worktrees while every other project keeps the default high-risk approval gate.

Hard Floor (never bypassable by any project policy):
  `--force`, `-f`, `--force-with-lease`, `--force-if-includes`, `+refspec`,
  `--delete`, `-d`, `:branch`, `--mirror`, `--prune`,
  `--receive-pack`, `--exec`, `--upload-pack`, `-c`/`--config-env`,
  `--git-dir`/`--work-tree`/`--namespace`/`--exec-path`,
  and repo `git config` overrides (`remote.<r>.push` with `+`/`:`, `remote.<r>.mirror=true`,
  `remote.<r>.receivepack`/`uploadpack`, `ext::` URLs, `push.default=matching`).

Fail-closed by design:
- Only a single, pure `git push` command (no `&&`, `||`, `;`, `|`, `&`, newlines, subshells, command/process
  substitution, file redirections, env overrides, or shell wrappers) may match a project allow rule.
- Explicit `<remote>` (configured in `git config`, not a raw path/URL) and explicit concrete `<refspec>`(s)
  are mandatory; bare `git push`, `git push <remote>`, `HEAD`/`@`, `--all`, `--branches`, `--tags` are never
  auto-allowed.
- The effective target repository (resolved from `cwd` and any `-C <dir>` flags) must be a real Git repository
  belonging to this project's registered folders (or their Git worktrees), and its `git config` must be readable
  and free of force/mirror/prune/exec overrides.
"""
from __future__ import annotations

from dataclasses import dataclass
import fnmatch
import os
from pathlib import Path
import re
import shlex
import subprocess
from typing import Any, Mapping

from ..errors import NotFound, Refused
from ..store import project_folders

ACTION_GIT_PUSH_FF = "git_push_ff"
ALLOWED_ACTIONS = (ACTION_GIT_PUSH_FF,)
_ACTION_ALIASES = {
    "git_push_ff": ACTION_GIT_PUSH_FF,
    "git-push-ff": ACTION_GIT_PUSH_FF,
}

HARD_FLOOR_DESCRIPTORS = (
    "--force",
    "-f",
    "--force-with-lease",
    "--force-if-includes",
    "+refspec",
    "--delete",
    "-d",
    ":branch",
    "--mirror",
    "--prune",
    "--receive-pack",
    "--exec",
    "--upload-pack",
)

PROTECTED_DEFAULT_BRANCHES = frozenset({"main", "master"})
MAX_RULES_PER_PROJECT = 50
MAX_PATTERN_LEN = 128
GIT_INSPECT_TIMEOUT_S = 5.0

_ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_BENIGN_FD_DUP_RE = re.compile(r"^[12]?>&[12]$")

_UNSAFE_GIT_ENV_KEYS = frozenset({
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_COMMON_DIR",
    "GIT_INDEX_FILE",
    "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_CONFIG",
    "GIT_CONFIG_GLOBAL",
    "GIT_CONFIG_SYSTEM",
    "GIT_CONFIG_PARAMETERS",
    "GIT_CONFIG_COUNT",
    "GIT_CONFIG_NOSYSTEM",
    "GIT_SSH",
    "GIT_SSH_COMMAND",
    "GIT_EXEC_PATH",
    "GIT_ASKPASS",
    "SSH_ASKPASS",
    "GIT_PROXY_COMMAND",
})

_GIT_GLOBAL_SAFE_NO_ARG_FLAGS = frozenset({
    "-P", "--no-pager", "--no-optional-locks", "--no-lazy-fetch",
})
_GIT_GLOBAL_HARD_FLOOR_ARG_FLAGS = {
    "-c": "-c",
    "--config-env": "--config-env",
    "--git-dir": "--git-dir",
    "--work-tree": "--work-tree",
    "--namespace": "--namespace",
    "--exec-path": "--exec-path",
}

_PUSH_SAFE_BOOL_FLAGS = frozenset({
    "--verbose", "--no-verbose",
    "--quiet", "--no-quiet",
    "--dry-run", "--no-dry-run",
    "--porcelain", "--no-porcelain",
    "--set-upstream", "--no-set-upstream",
    "--progress", "--no-progress",
    "--thin", "--no-thin",
    "--atomic", "--no-atomic",
    "--follow-tags", "--no-follow-tags",
    "--verify",
    "--ipv4", "--ipv6",
    "--no-force", "--no-force-with-lease", "--no-force-if-includes",
    "--no-delete", "--no-mirror", "--no-prune",
    "--no-all", "--no-branches", "--no-tags",
    "--signed", "--no-signed",
})
_PUSH_HARD_FLOOR_ARG_FLAGS = frozenset({
    "--receive-pack", "--exec", "--upload-pack",
})
_PUSH_RECURSE_VALUES = frozenset({"check", "on-demand", "only", "no"})
_PUSH_SAFE_SHORT_FLAGS = frozenset({"v", "q", "n", "u", "4", "6"})
_SAFE_PUSH_DEFAULTS = frozenset({"", "simple", "current", "upstream", "tracking", "nothing"})


def _has_control_or_space(text: str) -> bool:
    return any(ord(ch) < 32 or ord(ch) == 127 or ch.isspace() for ch in text)


def normalize_action(raw: Any) -> str:
    """Validate and normalize an allow-rule action name."""
    text = str(raw or "").strip().lower()
    if text in _ACTION_ALIASES:
        return _ACTION_ALIASES[text]
    if any(tok in text for tok in ("force", "delete", "mirror", "prune", "exec", "receive")):
        raise Refused(
            f"action {raw!r} cannot be allowed: force push, remote branch deletion, --mirror, --prune "
            "and exec overrides are hard-floor operations that always require approval"
        )
    supported = ", ".join(ALLOWED_ACTIONS)
    raise Refused(f"unknown approval policy action {raw!r}; supported: {supported}")


def normalize_remote(raw: Any) -> str:
    """Validate and normalize an optional remote name or glob (default `*`)."""
    text = str(raw if raw is not None else "*").strip()
    if not text:
        return "*"
    if len(text) > MAX_PATTERN_LEN:
        raise Refused(f"--remote is too long (max {MAX_PATTERN_LEN} characters)")
    if _has_control_or_space(text):
        raise Refused("--remote cannot contain whitespace or control characters")
    if text.startswith("-"):
        raise Refused("--remote cannot start with '-'")
    return text


def normalize_branch(raw: Any) -> str:
    """Validate and normalize an optional branch name or glob (default `*`)."""
    text = str(raw if raw is not None else "*").strip()
    if not text:
        return "*"
    if text.startswith("+") or text.startswith(":"):
        raise Refused(
            f"invalid --branch {raw!r}: force (+refspec) and delete (:branch) specs are hard-floor "
            "operations that can never be allowed"
        )
    if text.startswith("refs/heads/"):
        text = text[len("refs/heads/"):]
    if not text:
        raise Refused(f"invalid --branch {raw!r}")
    if len(text) > MAX_PATTERN_LEN:
        raise Refused(f"--branch is too long (max {MAX_PATTERN_LEN} characters)")
    if _has_control_or_space(text):
        raise Refused("--branch cannot contain whitespace or control characters")
    if ":" in text:
        raise Refused("--branch must name a destination branch or glob, not a src:dst refspec")
    if text.startswith("-"):
        raise Refused("--branch cannot start with '-'")
    return text


def normalize_rule(raw: Mapping[str, Any]) -> dict[str, str]:
    """Validate and canonicalize one allow rule dict."""
    if not isinstance(raw, Mapping):
        raise Refused("approval policy rule must be an object")
    action = normalize_action(raw.get("action"))
    remote = normalize_remote(raw.get("remote", "*"))
    branch = normalize_branch(raw.get("branch", "*"))
    return {"action": action, "remote": remote, "branch": branch}


def project_approval_policy(registration: Mapping[str, Any] | None) -> dict[str, Any]:
    """Read-only normalized approval policy for a project registration (`dash_state` & gate).

    Malformed or unrecognized entries on disk are silently ignored (fail closed) so corrupt
    metadata can never crash `dash_state` or widen permissions.
    """
    rules: list[dict[str, str]] = []
    seen: set[tuple[str, str, str]] = set()
    raw_policy = registration.get("approval_policy") if isinstance(registration, Mapping) else None
    raw_allow = raw_policy.get("allow") if isinstance(raw_policy, Mapping) else None
    if isinstance(raw_allow, list):
        for entry in raw_allow:
            if not isinstance(entry, Mapping):
                continue
            try:
                norm = normalize_rule(entry)
            except Refused:
                continue
            key = (norm["action"], norm["remote"], norm["branch"])
            if key not in seen:
                seen.add(key)
                rules.append(norm)
    return {
        "source": "project" if rules else "default",
        "allow": rules,
    }


def show_project_policy(ctx: Any, slug: str) -> dict[str, Any]:
    """Return the project's effective approval policy plus hard-floor descriptors."""
    rec = ctx.store.registration(slug)
    pol = project_approval_policy(rec)
    return {"project": slug, **pol, "hard_floor": list(HARD_FLOOR_DESCRIPTORS)}


def allow_project_rule(
    ctx: Any,
    slug: str,
    *,
    action: str,
    remote: str = "*",
    branch: str = "*",
) -> dict[str, Any]:
    """Add one validated allow rule to `pms/<slug>.json` under the registration lock."""
    rule = normalize_rule({"action": action, "remote": remote, "branch": branch})
    changed = False

    def _apply(cur: dict[str, Any] | None) -> dict[str, Any] | None:
        nonlocal changed
        if cur is None:
            raise NotFound(f"no project {slug}")
        existing = project_approval_policy(cur)["allow"]
        if rule in existing:
            return None
        if len(existing) >= MAX_RULES_PER_PROJECT:
            raise Refused(
                f"project {slug} already has {len(existing)} approval policy rules (max {MAX_RULES_PER_PROJECT})"
            )
        existing.append(rule)
        cur["approval_policy"] = {"allow": existing}
        changed = True
        return cur

    updated = ctx.store.change_registration(slug, _apply)
    return {
        "project": slug,
        "changed": changed,
        "rule": rule,
        **project_approval_policy(updated),
        "hard_floor": list(HARD_FLOOR_DESCRIPTORS),
    }


def revoke_project_rule(
    ctx: Any,
    slug: str,
    *,
    action: str,
    remote: str = "*",
    branch: str = "*",
) -> dict[str, Any]:
    """Remove a matching allow rule from `pms/<slug>.json` under the registration lock."""
    rule = normalize_rule({"action": action, "remote": remote, "branch": branch})
    changed = False

    def _apply(cur: dict[str, Any] | None) -> dict[str, Any] | None:
        nonlocal changed
        if cur is None:
            raise NotFound(f"no project {slug}")
        existing = project_approval_policy(cur)["allow"]
        kept = [r for r in existing if r != rule]
        if len(kept) == len(existing):
            return None
        changed = True
        if kept:
            cur["approval_policy"] = {"allow": kept}
        else:
            cur.pop("approval_policy", None)
        return cur

    updated = ctx.store.change_registration(slug, _apply)
    return {
        "project": slug,
        "changed": changed,
        "rule": rule,
        **project_approval_policy(updated),
        "hard_floor": list(HARD_FLOOR_DESCRIPTORS),
    }


def clear_project_policy(ctx: Any, slug: str) -> dict[str, Any]:
    """Remove all custom approval rules from `pms/<slug>.json`, restoring default protection."""
    changed = False

    def _apply(cur: dict[str, Any] | None) -> dict[str, Any] | None:
        nonlocal changed
        if cur is None:
            raise NotFound(f"no project {slug}")
        if "approval_policy" not in cur:
            return None
        cur.pop("approval_policy", None)
        changed = True
        return cur

    updated = ctx.store.change_registration(slug, _apply)
    return {
        "project": slug,
        "changed": changed,
        **project_approval_policy(updated),
        "hard_floor": list(HARD_FLOOR_DESCRIPTORS),
    }


# ── Shell splitting & structured `git push` inspection ──────────────────────────────────────────────────────────


def split_shell_segments(command: str) -> tuple[list[str], bool]:
    """Split a POSIX shell command into top-level segments respecting quotes and escapes.

    Returns `(segments, safe_structure)`. `safe_structure` is False when the command contains
    unclosed quotes, trailing escapes, subshells `(...)`, command substitution `$(...)` / `` `...` ``,
    or process substitution `<(...)` / `>(...)`.
    """
    text = str(command or "")
    segments: list[str] = []
    buf: list[str] = []
    quote: str | None = None
    escaped = False
    safe = True
    i = 0
    n = len(text)

    def _flush() -> None:
        seg = "".join(buf).strip()
        buf.clear()
        if seg:
            segments.append(seg)

    while i < n:
        ch = text[i]
        if escaped:
            buf.append(ch)
            escaped = False
            i += 1
            continue
        if quote == "'":
            buf.append(ch)
            if ch == "'":
                quote = None
            i += 1
            continue
        if quote == '"':
            if ch == "\\":
                buf.append(ch)
                escaped = True
                i += 1
                continue
            if ch == "`" or (ch == "$" and i + 1 < n and text[i + 1] == "("):
                safe = False
            buf.append(ch)
            if ch == '"':
                quote = None
            i += 1
            continue
        # Unquoted context
        if ch == "\\":
            buf.append(ch)
            escaped = True
            i += 1
            continue
        if ch in ("'", '"'):
            quote = ch
            buf.append(ch)
            i += 1
            continue
        if ch == "`":
            safe = False
            buf.append(ch)
            i += 1
            continue
        if ch in ("(", ")"):
            safe = False
            buf.append(ch)
            i += 1
            continue
        if ch == "$" and i + 1 < n and text[i + 1] == "(":
            safe = False
            buf.append(ch)
            i += 1
            continue
        if ch in ("<", ">") and i + 1 < n and text[i + 1] == "(":
            safe = False
            buf.append(ch)
            i += 1
            continue
        if ch in (";", "\n"):
            _flush()
            i += 1
            continue
        if ch == "|":
            _flush()
            i += 2 if (i + 1 < n and text[i + 1] == "|") else 1
            continue
        if ch == "&":
            if i + 1 < n and text[i + 1] == "&":
                _flush()
                i += 2
                continue
            prev_ch = text[i - 1] if i > 0 else ""
            next_ch = text[i + 1] if i + 1 < n else ""
            if prev_ch in (">", "<") or next_ch == ">":
                buf.append(ch)
                i += 1
                continue
            _flush()
            i += 1
            continue
        buf.append(ch)
        i += 1

    if quote is not None or escaped:
        safe = False
    _flush()
    return segments, safe


def segment_has_shell_expansion(segment: str) -> bool:
    """Return True if `segment` contains unquoted or double-quoted `$` or backtick expansion."""
    quote: str | None = None
    escaped = False
    for ch in segment:
        if escaped:
            escaped = False
            continue
        if quote == "'":
            if ch == "'":
                quote = None
            continue
        if ch == "\\":
            escaped = True
            continue
        if quote == '"':
            if ch in ("$", "`"):
                return True
            if ch == '"':
                quote = None
            continue
        if ch in ("'", '"'):
            quote = ch
            continue
        if ch in ("$", "`"):
            return True
    return False


def segment_has_unsafe_redirection(segment: str) -> bool:
    """Return True if `segment` has any unquoted `<` or `>` other than benign fd dups (`2>&1`, `1>&2`)."""
    quote: str | None = None
    escaped = False
    i = 0
    n = len(segment)
    while i < n:
        ch = segment[i]
        if escaped:
            escaped = False
            i += 1
            continue
        if quote == "'":
            if ch == "'":
                quote = None
            i += 1
            continue
        if quote == '"':
            if ch == "\\":
                escaped = True
            elif ch == '"':
                quote = None
            i += 1
            continue
        if ch == "\\":
            escaped = True
            i += 1
            continue
        if ch in ("'", '"'):
            quote = ch
            i += 1
            continue
        if ch == "<":
            return True
        if ch == ">":
            # Only allow standalone `[12]?>&[12]` fd duplication (never file redirects like `> file`).
            start = i - 1 if (i > 0 and segment[i - 1] in ("1", "2") and (i == 1 or segment[i - 2].isspace())) else i
            end = i + 3 if (i + 2 < n and segment[i + 1] == "&" and segment[i + 2] in ("1", "2")) else -1
            if end == -1:
                return True
            before_ok = start == 0 or segment[start - 1].isspace()
            after_ok = end == n or segment[end].isspace()
            if not (before_ok and after_ok):
                return True
            i = end
            continue
        i += 1
    return False


def _strip_benign_fd_dups(tokens: list[str]) -> list[str]:
    return [tok for tok in tokens if not _BENIGN_FD_DUP_RE.match(tok)]


def _is_git_program(token: str) -> bool:
    base = token.replace("\\", "/").rsplit("/", 1)[-1].lower()
    return base in ("git", "git.exe")


def env_has_unsafe_git_overrides(env: Mapping[str, Any] | None) -> bool:
    """Return True if `env` carries any Git repository/config/SSH/exec override variable."""
    if not isinstance(env, Mapping):
        return False
    return any(str(env.get(k) or "").strip() for k in _UNSAFE_GIT_ENV_KEYS)


@dataclass(frozen=True)
class GitPushInfo:
    """Structured parse result for a single `git push` shell segment."""

    remote: str | None
    refspecs: tuple[str, ...]
    dest_branches: tuple[str | None, ...]
    hard_floor: tuple[str, ...]
    c_dirs: tuple[str, ...] = ()
    push_all: bool = False
    push_tags: bool = False
    has_unknown_flag: bool = False
    invalid_refspec: bool = False
    ambiguous: bool = False
    unsafe: bool = False


def parse_git_push_segment(segment: str) -> GitPushInfo | None:
    """Parse one shell command segment if it invokes `git push`, else return None.

    Tracks `-C <dir>` target directory hops and extracts every Hard-Floor flag/refspec.
    Env var prefixes (`VAR=val`, `env`), `-c`/`--config-env`, `--git-dir`/`--work-tree`/`--exec-path`,
    `--receive-pack`/`--exec`/`--upload-pack`, `--repo`, and shell expansions mark the command unsafe
    or Hard-Floor so it is always gated and never auto-allowed.
    """
    raw = str(segment or "").strip()
    if not raw:
        return None
    has_expansion = segment_has_shell_expansion(raw)
    has_bad_redir = segment_has_unsafe_redirection(raw)
    try:
        tokens = shlex.split(raw, posix=True)
    except ValueError:
        return None
    tokens = _strip_benign_fd_dups(tokens)
    if not tokens:
        return None

    idx = 0
    n = len(tokens)
    unsafe = has_expansion or has_bad_redir
    hard_floor: list[str] = []

    def _add_hf(label: str) -> None:
        if label not in hard_floor:
            hard_floor.append(label)

    # Walk env assignments / `env` / `command` so default gate still catches wrapped `git push`,
    # while marking any env/variable override `unsafe=True` so policy NEVER auto-allows it.
    while idx < n:
        tok = tokens[idx]
        if _ENV_ASSIGN_RE.match(tok):
            unsafe = True
            idx += 1
            continue
        if tok == "command":
            idx += 1
            if idx < n and tokens[idx] == "--":
                idx += 1
            continue
        if tok == "env":
            unsafe = True
            idx += 1
            while idx < n:
                etok = tokens[idx]
                if etok == "--":
                    idx += 1
                    break
                if _ENV_ASSIGN_RE.match(etok):
                    idx += 1
                    continue
                if etok == "-u" and idx + 1 < n:
                    idx += 2
                    continue
                if etok.startswith("-"):
                    idx += 1
                    continue
                break
            continue
        break

    if idx >= n or not _is_git_program(tokens[idx]):
        return None
    idx += 1

    # Walk git global options before the subcommand.
    c_dirs: list[str] = []
    while idx < n:
        tok = tokens[idx]
        if not tok.startswith("-"):
            break
        if tok in _GIT_GLOBAL_SAFE_NO_ARG_FLAGS:
            idx += 1
            continue
        if tok == "-C":
            if idx + 1 >= n:
                return None
            c_dirs.append(tokens[idx + 1])
            idx += 2
            continue
        if tok.startswith("-C") and len(tok) > 2:
            c_dirs.append(tok[2:])
            idx += 1
            continue
        if tok in _GIT_GLOBAL_HARD_FLOOR_ARG_FLAGS:
            _add_hf(_GIT_GLOBAL_HARD_FLOOR_ARG_FLAGS[tok])
            unsafe = True
            idx += 2 if idx + 1 < n else 1
            continue
        if tok.startswith("-c") and len(tok) > 2:
            _add_hf("-c")
            unsafe = True
            idx += 1
            continue
        matched_hf_eq = next(
            (label for flag, label in _GIT_GLOBAL_HARD_FLOOR_ARG_FLAGS.items() if flag.startswith("--") and tok.startswith(flag + "=")),
            None,
        )
        if matched_hf_eq is not None:
            _add_hf(matched_hf_eq)
            unsafe = True
            idx += 1
            continue
        # Any other global flag (including --bare, --super-prefix, unknown): fail closed.
        unsafe = True
        idx += 1

    if idx >= n or tokens[idx] != "push":
        return None
    push_args = tokens[idx + 1:]

    positionals: list[str] = []
    push_all = False
    push_tags = False
    has_unknown_flag = False
    ambiguous = False
    end_of_opts = False

    j = 0
    m = len(push_args)
    while j < m:
        tok = push_args[j]
        if end_of_opts:
            positionals.append(tok)
            j += 1
            continue
        if tok == "--":
            end_of_opts = True
            j += 1
            continue
        if tok.startswith("--"):
            if tok == "--force" or tok.startswith("--force="):
                _add_hf("--force")
                j += 1
                continue
            if tok == "--force-with-lease" or tok.startswith("--force-with-lease="):
                _add_hf("--force-with-lease")
                j += 1
                continue
            if tok == "--force-if-includes" or tok.startswith("--force-if-includes="):
                _add_hf("--force-if-includes")
                j += 1
                continue
            if tok == "--delete":
                _add_hf("--delete")
                j += 1
                continue
            if tok == "--mirror":
                _add_hf("--mirror")
                j += 1
                continue
            if tok == "--prune":
                _add_hf("--prune")
                j += 1
                continue
            if tok in _PUSH_HARD_FLOOR_ARG_FLAGS:
                _add_hf(tok)
                j += 2 if j + 1 < m else 1
                continue
            matched_exec_eq = next((f for f in _PUSH_HARD_FLOOR_ARG_FLAGS if tok.startswith(f + "=")), None)
            if matched_exec_eq is not None:
                _add_hf(matched_exec_eq)
                j += 1
                continue
            if tok in ("--all", "--branches"):
                push_all = True
                j += 1
                continue
            if tok == "--tags":
                push_tags = True
                j += 1
                continue
            if tok == "--repo":
                ambiguous = True
                j += 2 if j + 1 < m else 1
                continue
            if tok.startswith("--repo="):
                ambiguous = True
                j += 1
                continue
            if tok in _PUSH_SAFE_BOOL_FLAGS or tok.startswith("--signed="):
                j += 1
                continue
            if tok == "--push-option":
                j += 2 if j + 1 < m else 1
                continue
            if tok.startswith("--push-option="):
                j += 1
                continue
            if tok == "--recurse-submodules":
                if j + 1 < m and push_args[j + 1] in _PUSH_RECURSE_VALUES:
                    j += 2
                else:
                    has_unknown_flag = True
                    j += 1
                continue
            if tok.startswith("--recurse-submodules="):
                if tok.split("=", 1)[1] not in _PUSH_RECURSE_VALUES:
                    has_unknown_flag = True
                j += 1
                continue
            has_unknown_flag = True
            j += 1
            continue
        if tok.startswith("-") and len(tok) >= 2:
            chars = tok[1:]
            k = 0
            while k < len(chars):
                ch = chars[k]
                if ch == "f":
                    _add_hf("-f")
                elif ch == "d":
                    _add_hf("-d")
                elif ch == "o":
                    if k == len(chars) - 1:
                        j += 1
                    break
                elif ch not in _PUSH_SAFE_SHORT_FLAGS:
                    has_unknown_flag = True
                k += 1
            j += 1
            continue
        positionals.append(tok)
        j += 1

    if positionals:
        remote: str | None = positionals[0]
        refspecs_list = positionals[1:]
    else:
        remote = None
        refspecs_list = []

    invalid_refspec = False
    dest_branches: list[str | None] = []
    for ref in refspecs_list:
        if not ref:
            invalid_refspec = True
            continue
        if ref.startswith("+"):
            _add_hf("+refspec")
            continue
        if ref.startswith(":"):
            _add_hf(":branch")
            continue
        if ref.startswith("^") or ref.count(":") > 1:
            invalid_refspec = True
            continue
        if ":" in ref:
            _src, dst = ref.split(":", 1)
            if not dst or dst.startswith("+"):
                invalid_refspec = True
                continue
            dest = dst[len("refs/heads/"):] if dst.startswith("refs/heads/") else dst
        else:
            dest = ref[len("refs/heads/"):] if ref.startswith("refs/heads/") else ref
        dest_branches.append(None if dest in ("HEAD", "@") else dest)

    return GitPushInfo(
        remote=remote,
        refspecs=tuple(refspecs_list),
        dest_branches=tuple(dest_branches),
        hard_floor=tuple(hard_floor),
        c_dirs=tuple(c_dirs),
        push_all=push_all,
        push_tags=push_tags,
        has_unknown_flag=has_unknown_flag,
        invalid_refspec=invalid_refspec,
        ambiguous=ambiguous,
        unsafe=unsafe,
    )


# ── Target-repository boundary & `git config` inspection ────────────────────────────────────────────────────────


def _sanitized_git_env() -> dict[str, str]:
    """Build a clean environment for inspecting a target repository without GIT_* env redirections."""
    return {k: v for k, v in os.environ.items() if k not in _UNSAFE_GIT_ENV_KEYS}


def resolve_git_push_target_dir(info: GitPushInfo, *, cwd: str = "") -> Path | None:
    """Resolve the effective directory a `git [-C dir]... push` command operates on, or None."""
    cur: Path | None = None
    if cwd and str(cwd).strip():
        try:
            p = Path(str(cwd)).expanduser()
            if not p.is_absolute():
                return None
            cur = p.resolve()
        except OSError:
            return None
    for cdir in info.c_dirs:
        try:
            cp = Path(cdir).expanduser()
            if cp.is_absolute():
                cur = cp.resolve()
            else:
                if cur is None:
                    return None
                cur = (cur / cp).resolve()
        except OSError:
            return None
    if cur is None or not cur.is_dir():
        return None
    return cur


def _git_repo_identity(directory: Path) -> tuple[Path, Path] | None:
    """Return `(resolved_toplevel, resolved_git_common_dir)` for `directory`, or None if not a valid repo."""
    try:
        proc = subprocess.run(
            ["git", "-C", str(directory), "rev-parse", "--show-toplevel", "--git-common-dir"],
            capture_output=True,
            text=True,
            timeout=GIT_INSPECT_TIMEOUT_S,
            env=_sanitized_git_env(),
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    if len(lines) < 2:
        return None
    try:
        toplevel = Path(lines[0]).resolve()
        raw_common = Path(lines[1])
        common_dir = (raw_common if raw_common.is_absolute() else (directory / raw_common)).resolve()
    except OSError:
        return None
    return toplevel, common_dir


def _target_in_project_scope(
    target_dir: Path,
    target_id: tuple[Path, Path],
    registration: Mapping[str, Any] | None,
) -> bool:
    """Return True iff `target_dir` belongs to one of `registration`'s folders (or one of its Git worktrees)."""
    if not isinstance(registration, Mapping):
        return False
    folders = project_folders(registration)
    if not folders:
        return False
    _target_top, target_common = target_id
    for entry in folders:
        fp_raw = str(entry.get("path") or "").strip()
        if not fp_raw:
            continue
        try:
            fp = Path(fp_raw).resolve()
        except OSError:
            continue
        if not fp.is_dir():
            continue
        proj_id = _git_repo_identity(fp)
        if proj_id is None:
            continue
        proj_top, proj_common = proj_id
        if target_common != proj_common:
            continue
        # If the project owns the repository root, any worktree sharing `git-common-dir` is in scope.
        if fp == proj_top:
            return True
        # Subdirectory project: target must stay inside that registered subdirectory.
        if target_dir == fp or target_dir.is_relative_to(fp):
            return True
    return False


def _git_bool_truthy(val: str) -> bool:
    low = val.strip().lower()
    return low not in ("false", "no", "off", "0", "")


def inspect_git_config_for_push(
    target_dir: Path,
    remote: str | None,
    *,
    require_configured_remote: bool = False,
) -> tuple[bool, str]:
    """Read `git config --list --null` in `target_dir` and fail closed on any unsafe push configuration.

    Blocks:
    - unreadable / failing `git config`
    - `remote.<r>.mirror` truthy
    - `remote.<r>.push` containing `+` (force), `:` (delete/empty), `^` (negative), or `:+`
    - `remote.<r>.receivepack` or `remote.<r>.uploadpack` override
    - `remote.<r>.url` / `remote.<r>.pushurl` using `ext::`
    - `push.default` set to `matching` or an unrecognized mode
    - `protocol.ext.allow=always`
    - unconfigured remote when `require_configured_remote=True`
    """
    try:
        proc = subprocess.run(
            ["git", "-C", str(target_dir), "config", "--list", "--null"],
            capture_output=True,
            timeout=GIT_INSPECT_TIMEOUT_S,
            env=_sanitized_git_env(),
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False, "git config read failed"
    if proc.returncode != 0:
        return False, "git config exited non-zero"

    remote_configured = False
    remote_low = remote.lower() if remote else ""
    for raw_entry in proc.stdout.split(b"\x00"):
        if not raw_entry:
            continue
        if b"\n" in raw_entry:
            k_bytes, v_bytes = raw_entry.split(b"\n", 1)
            key = k_bytes.decode("utf-8", "replace")
            val = v_bytes.decode("utf-8", "replace")
        else:
            # In git config, a bare key without `=` is implicitly boolean `true`.
            key = raw_entry.decode("utf-8", "replace")
            val = "true"
        key_low = key.lower()
        if key_low == "push.default":
            if val.strip().lower() not in _SAFE_PUSH_DEFAULTS:
                return False, f"unsafe push.default={val.strip()!r}"
            continue
        if key_low == "protocol.ext.allow":
            if val.strip().lower() == "always":
                return False, "unsafe protocol.ext.allow=always"
            continue
        if key.startswith("remote.") and key.count(".") >= 2:
            rest = key[len("remote."):]
            rname, var = rest.rsplit(".", 1)
            if remote and rname != remote and rname.lower() != remote_low:
                continue
            var_low = var.lower()
            if var_low == "mirror" and _git_bool_truthy(val):
                return False, f"remote.{rname}.mirror is enabled"
            if var_low == "push":
                spec = val.strip()
                if not spec or spec.startswith("+") or spec.startswith(":") or spec.startswith("^") or ":+" in spec:
                    return False, f"remote.{rname}.push has force/delete refspec"
            elif var_low in ("receivepack", "uploadpack") and val.strip():
                return False, f"remote.{rname}.{var_low} is configured"
            elif var_low in ("url", "pushurl"):
                u = val.strip()
                if u.lower().startswith("ext::"):
                    return False, f"remote.{rname}.{var_low} uses ext::"
                if u:
                    remote_configured = True

    if require_configured_remote and remote and not remote_configured:
        return False, f"remote {remote!r} is not configured in git config"
    return True, ""


def is_default_gated_git_push(info: GitPushInfo) -> bool:
    """Whether a parsed `git push` segment hits the default gate (hard-floor ops or protected branches).

    Preserves default-project behavior for routine feature-branch pushes; strict `git config`,
    explicit-refspec, and target-repo checks run when evaluating a project's `approval_policy`.
    """
    if info.hard_floor:
        return True
    for branch in info.dest_branches:
        if branch in PROTECTED_DEFAULT_BRANCHES:
            return True
    return False


def command_has_default_gated_git_push(command: str) -> bool:
    """Return True if any `git push` segment in `command` hits the syntactic default gate."""
    segments, _safe_structure = split_shell_segments(command)
    for seg in segments:
        info = parse_git_push_segment(seg)
        if info is not None and is_default_gated_git_push(info):
            return True
    return False


def policy_allows_git_push(policy: Mapping[str, Any] | None, info: GitPushInfo) -> bool:
    """Return True iff `policy` explicitly allows `info` AND no hard-floor, ambiguity, or safety guard triggers.

    Requires an explicit non-URL `<remote>` and explicit concrete destination branch(es) for every refspec.
    """
    if (
        info.hard_floor
        or info.unsafe
        or info.has_unknown_flag
        or info.invalid_refspec
        or info.ambiguous
        or info.push_all
        or info.push_tags
    ):
        return False
    if not info.remote or any(ch in info.remote for ch in ("/", "\\", ":")):
        return False
    if not info.refspecs or not info.dest_branches or any(dest is None for dest in info.dest_branches):
        return False
    if not isinstance(policy, Mapping):
        return False
    raw_allow = policy.get("allow")
    if not isinstance(raw_allow, list) or not raw_allow:
        return False

    matching_remote_rules: list[dict[str, str]] = []
    for raw_rule in raw_allow:
        if not isinstance(raw_rule, Mapping):
            continue
        try:
            rule = normalize_rule(raw_rule)
        except Refused:
            continue
        if rule["action"] != ACTION_GIT_PUSH_FF:
            continue
        r_pat = rule["remote"]
        if r_pat == "*" or fnmatch.fnmatchcase(info.remote, r_pat):
            matching_remote_rules.append(rule)

    if not matching_remote_rules:
        return False

    for dest in info.dest_branches:
        if dest is None:
            return False
        if not any(r["branch"] == "*" or fnmatch.fnmatchcase(dest, r["branch"]) for r in matching_remote_rules):
            return False
    return True


def command_allowed_by_policy(
    command: str,
    policy: Mapping[str, Any] | None,
    *,
    registration: Mapping[str, Any] | None = None,
    cwd: str = "",
    env: Mapping[str, Any] | None = None,
) -> bool:
    """Evaluate whether a gated shell `command` may be exempted by `policy`.

    Fail-closed requirements (ALL must hold):
    1. `policy` has non-empty `allow` rules and `env` carries no unsafe `GIT_*` overrides.
    2. `command` is a single, pure shell command (no `&&`, `||`, `;`, `|`, `&`, newlines, subshells,
       `$()` / backticks, or file redirections).
    3. The command parses cleanly as a direct `git push` with explicit remote and concrete refspec(s),
       zero Hard-Floor flags/refspecs, and matches `policy`.
    4. The resolved target directory (`cwd` + any `-C`) is a real Git repo belonging to this project's
       registered workspace (or one of its Git worktrees).
    5. Target repo `git config` is readable, configures the target remote, and has no force/delete/mirror/
       prune/receivepack/ext::/`push.default=matching` overrides.
    """
    if not isinstance(policy, Mapping) or not policy.get("allow"):
        return False
    if env_has_unsafe_git_overrides(env):
        return False
    segments, safe_structure = split_shell_segments(command)
    if not safe_structure or len(segments) != 1:
        return False
    seg = segments[0]
    if segment_has_unsafe_redirection(seg):
        return False
    info = parse_git_push_segment(seg)
    if info is None or not policy_allows_git_push(policy, info):
        return False
    target_dir = resolve_git_push_target_dir(info, cwd=cwd)
    if target_dir is None:
        return False
    target_id = _git_repo_identity(target_dir)
    if target_id is None:
        return False
    if not _target_in_project_scope(target_dir, target_id, registration):
        return False
    ok_cfg, _reason = inspect_git_config_for_push(target_dir, info.remote, require_configured_remote=True)
    return ok_cfg
