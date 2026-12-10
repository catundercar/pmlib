"""Reading what a terminal shows: startup prompts (trust a folder, update the program) and how to answer them, and
what a stuck screen means (quota, login, a permission or hook prompt)."""
from __future__ import annotations

import contextlib
import os
from pathlib import Path
import re
from typing import Sequence

from ..osutil import ENV_ANCHOR_TOKEN_RE as _ENV_ANCHOR_SCREEN_RE, clip, strip_screen_env_anchors
from . import hc as hc_mod


def screen_of(term, *, host=None):
    if host is not None:
        return host.read(term)
    return (hc_mod.hc("read", term) or {}).get("text") or ""


# How Claude Code, codex, agy and other coding agents ask whether to trust a folder/workspace.
TRUST_ASKS = (
    "trust this folder",
    "trust the files in this folder",
    "trust the contents of this directory",
    "trust the contents of this project",
    "allow codex to work in this folder",
    "trust this directory",
    "trust this workspace",
    "trust the workspace",
    "do you trust",
    "trust folder",
    "workspace trust",
)
_CLAUDE_SAFETY_ASK = ("quick safety check", "project you created or one you trust")
OPTION = (
    r"(?P<indent>\s*)"
    r"(?:(?P<cursor>[❯›>▸▶●•*])\s*)?"
    r"(?:(?P<num>\d+)\.\s*)?"
    r"(?P<label>Yes|No|Trust|Don't trust|Do not trust|Allow|Deny|Decline|Cancel|Exit|Back)\b"
)
_TRUST_OPTION_RE = re.compile(OPTION, re.I)
_TRUST_POSITIVE = ("yes", "trust", "allow")
_TRUST_NEGATIVE = ("no", "don't trust", "do not trust", "deny", "decline", "cancel", "exit", "back")
_INLINE_YN = re.compile(r"\[(?:y/n|Y/n|y/N)\]|\((?:y/n|Y/n|y/N)\)")

UPDATE_ASKS = (
    "update available",
    "new version available",
    "upgrade available",
    "a new version",
    "new release available",
    "update cli",
    "upgrade codex",
    "upgrade claude",
    "upgrade agy",
)
_UPDATE_OPTION = re.compile(
    r"(?P<indent>\s*)"
    r"(?:(?P<cursor>[❯›>▸▶●•*])\s*)?"
    r"(?:(?P<num>\d+)\.\s*)?"
    r"(?!(?:Update|Upgrade)\s+available\b)"
    r"(?P<label>Update|Upgrade|Install|Yes|Skip|Not now|Later|Remind me later|Dismiss|Continue without|No)\b",
    re.I,
)
_UPDATE_ACCEPT = ("update", "upgrade", "install", "yes")
_UPDATE_SKIP = ("skip", "not now", "later", "remind me later", "dismiss", "continue without", "no")

# Any dialog mentioning commands, tools, destructive operations, permissions, MCP or hooks must NEVER be auto-answered.
_FORBIDDEN_AUTO_DIALOG_RE = re.compile(
    r"(\brm\s+-[a-z]*[rf]|\bsudo\b|\bchmod\b|\bchown\b|\bgit\s+(?:push|reset|clean)\b|\bdd\s+if=|\bmkfs\b|"
    r"\bdelete\b|\bremove\s+all\b|\berase\b|\bdrop\s+table\b|\boverwrite\b|"
    r"\bdo you want to (?:run|execute|proceed|allow|delete|remove|edit|write|create|apply|make this edit)\b|"
    r"\b(?:run|execute)\s+(?:this\s+)?(?:command|bash|shell|script|tool)\b|"
    r"\b(?:allow|approve)\s+(?:this\s+)?(?:command|tool|bash|edit|write|mcp|hook|once)\b|"
    r"\b(?:bash|shell)\s+command\b|\btool\s+(?:call|use|permission|approval)\b|\bcommand\s+confirmation\b|"
    r"\bnew mcp server\b|\bmcp server\b|\bhook[s]?\s+needs?\s+review\b|\bpermission\s+required\b)",
    re.I,
)
_BOX_BORDER_RE = re.compile(r"^[\s─━═│┃║╭╮╰╯┌┐└┘├┤┬┴┼·•\-_=]+$")
_BOX_SIDE_LEFT_RE = re.compile(r"^\s*[│┃║]\s?")
_BOX_SIDE_RIGHT_RE = re.compile(r"\s?[│┃║]\s*$")


def _strip_box_sides(line):
    """Strip outer vertical box-drawing borders (│ ┃ ║) from a TUI dialog line."""
    if _BOX_BORDER_RE.match(line):
        return ""
    s = _BOX_SIDE_LEFT_RE.sub("", line)
    return _BOX_SIDE_RIGHT_RE.sub("", s)


def _active_viewport_lines(screen, max_lines=24):
    """Return only the bottom active viewport lines (never ancient scrollback history)."""
    lines = (screen or "").splitlines()
    while lines and not lines[-1].strip():
        lines.pop()
    return lines[-max_lines:]


def codex_empty_input(screen):
    """Is the last input row an empty Codex composer, optionally above its shortcut/status line?"""
    lines = [_strip_box_sides(line).strip() for line in _active_viewport_lines(screen)]
    lines = [line for line in lines if line]
    if not lines:
        return False
    footer = lines[-1].startswith("? for shortcuts") or re.fullmatch(
        r".+ · Context \d+%(?: (?:used|left))?", lines[-1], re.I)
    if footer:
        lines.pop()
    return bool(lines and (lines[-1] in ("› Ask Codex", "› Ask Codex to do anything")
                           or (footer and lines[-1] == "›")))


_COMPOSER_PROMPT_RE = re.compile(r"^\s*([❯›>])(?:\s+(.*))?$")
_COMPOSER_BORDER_RE = re.compile(r"^\s*[─━═╭╮╰╯┌┐└┘├┤┬┴┼\-_=]{3,}[\s─━═│┃║╭╮╰╯┌┐└┘├┤┬┴┼·•\-_=]*$")
_MENU_CHOICE_RE = re.compile(r"^\d+\.\s")
_IDLE_PLACEHOLDER_RE = re.compile(
    r"^(?:"
    r"Ask Codex(?: to do anything)?|"
    r"Ask a follow-up(?: question)?\.{0,3}|"
    r"Ask anything.*|"
    r"Use /skills.*|"
    r"Try\s+[\"“].*|"
    r"Type a message.*|"
    r"Send a message.*|"
    r"Message Claude.*|"
    r"What can I help.*|"
    r"Press / for commands.*|"
    r"Explain this codebase.*|"
    r"Find and fix a bug in @.*|"
    r"Improve documentation in @.*|"
    r"Write tests for @.*|"
    r"Summarize recent commits.*"
    r")$",
    re.I,
)
_COMPOSER_FOOTER_RE = re.compile(
    r"^(?:"
    r"\?\s+for\s+shortcuts.*|"
    r".+·\s*Context\s+\d+%.*|"
    r".+·\s*\d+%\s*(?:left|used|context).*|"
    r".+\s+·\s+.+\s+·\s+.+|"
    r".*\besc\s+to\s+interrupt\b.*|"
    r".*\bshift\+tab\b.*|"
    r".*\bctrl\+[a-z]\b.*|"
    r"(?:bypass permissions|accept edits|plan mode|auto-accept|⏵⏵|▸▸).*"
    r")$",
    re.I,
)


def _extract_composer_box(screen: str) -> tuple[bool, str]:
    """Locate the bottom composer prompt line and return `(found_prompt, input_text)`.

    Strictly stops collecting continuation lines at the first horizontal composer border/divider
    (`───`, `━━━`, `╰───╯`, etc.), footer/status line, another prompt marker, or blank line after an
    empty prompt — so custom status lines rendered below the composer never leak into `input_text`.
    """
    if not screen or not str(screen).strip():
        return False, ""
    raw_lines = _active_viewport_lines(screen)
    if not raw_lines:
        return False, ""

    # Recognize an empty double-horizontal-line composer (`────\n────`, optionally with blank lines between
    # the two borders and footer/status lines below) before scanning upward, so historical `> ...` lines
    # above an empty composer are never misread as unsubmitted input.
    bottom = len(raw_lines) - 1
    while bottom >= 0:
        rb = raw_lines[bottom]
        if not rb.strip():
            bottom -= 1
            continue
        if _COMPOSER_BORDER_RE.match(rb):
            break
        cb = _strip_box_sides(rb).strip()
        if _COMPOSER_FOOTER_RE.fullmatch(cb) or _AGY_STATUS_LINE.fullmatch(cb):
            bottom -= 1
            continue
        break
    if bottom >= 1 and _COMPOSER_BORDER_RE.match(raw_lines[bottom]):
        above = bottom - 1
        while above >= 0 and not raw_lines[above].strip():
            above -= 1
        if above >= 0 and _COMPOSER_BORDER_RE.match(raw_lines[above]):
            return True, ""

    # Scan bottom-up (within the active viewport) for the last non-menu composer prompt line.
    # Keep raw line indices intact so horizontal borders below the prompt act as hard stop boundaries.
    scan_start = max(0, len(raw_lines) - 16)
    prompt_idx = -1
    first_body = ""
    for idx in range(len(raw_lines) - 1, scan_start - 1, -1):
        raw = raw_lines[idx]
        if not raw.strip() or _COMPOSER_BORDER_RE.match(raw):
            continue
        cleaned = _strip_box_sides(raw).strip()
        if not cleaned:
            continue
        m = _COMPOSER_PROMPT_RE.match(cleaned)
        if not m:
            continue
        body = (m.group(2) or "").strip()
        if body and _MENU_CHOICE_RE.match(body):
            continue
        prompt_idx = idx
        first_body = body
        break

    if prompt_idx < 0:
        return False, ""

    input_lines: list[str] = [first_body] if first_body else []
    for j in range(prompt_idx + 1, len(raw_lines)):
        raw = raw_lines[j]
        if _COMPOSER_BORDER_RE.match(raw):
            break
        cleaned = _strip_box_sides(raw).strip()
        if not cleaned:
            # A blank line below an empty prompt separates the unbordered composer from bottom status bars.
            if not input_lines:
                break
            # Preserve an interior blank line only if another non-footer continuation line stays inside the box;
            # peek ahead to see whether the next non-blank line is a border/footer/prompt.
            nxt_is_boundary = True
            for k in range(j + 1, len(raw_lines)):
                rk = raw_lines[k]
                if not rk.strip():
                    continue
                if _COMPOSER_BORDER_RE.match(rk):
                    nxt_is_boundary = True
                else:
                    ck = _strip_box_sides(rk).strip()
                    nxt_is_boundary = (
                        not ck
                        or bool(_COMPOSER_FOOTER_RE.fullmatch(ck))
                        or bool(_COMPOSER_PROMPT_RE.match(ck))
                    )
                break
            if nxt_is_boundary:
                break
            continue
        if _COMPOSER_FOOTER_RE.fullmatch(cleaned) or _COMPOSER_PROMPT_RE.match(cleaned):
            break
        input_lines.append(cleaned)

    input_text = "\n".join(input_lines).strip()
    if not input_text:
        return True, ""
    if len(input_lines) == 1 and _IDLE_PLACEHOLDER_RE.fullmatch(input_text):
        return True, ""
    return True, input_text


def composer_box_state(screen: str) -> tuple[bool, str]:
    """Return `(found_prompt, input_text)` for the bottom composer box (`(True, "")` proves an empty composer)."""
    return _extract_composer_box(screen)


def composer_input_text(screen: str) -> str:
    """Extract the unsubmitted text currently inside the bottom composer input box, or `""` when empty/placeholder."""
    _, input_text = _extract_composer_box(screen)
    return input_text


def screen_has_unsubmitted_input(
    screen: str,
    *,
    env_ids: Sequence[str] = (),
    prompt_snippets: Sequence[str] = (),
) -> str:
    """Inspect the active bottom viewport for unsubmitted text sitting in the agent composer.

    Returns:
      - `"env_anchor"`: an unsubmitted `#env_<hex>_<hex>` anchor (or one of `env_ids`) sits in the input area.
      - `"pending_prompt"`: one of `prompt_snippets` sits unsubmitted in the bottom prompt line/box.
      - `"input_text"`: other non-placeholder text sits unsubmitted in the bottom composer prompt.
      - `""`: the bottom composer prompt is empty/placeholder or no unsubmitted input is evident.
    """
    if not screen or not str(screen).strip():
        return ""
    explicit_anchors = [
        f"#{str(eid).strip().lstrip('#')}"
        for eid in env_ids
        if str(eid or "").strip()
    ]
    snippets = [str(s).strip() for s in prompt_snippets if str(s or "").strip()]
    found_prompt, input_text = _extract_composer_box(screen)
    if found_prompt:
        if not input_text:
            return ""
        if any(a in input_text for a in explicit_anchors) or _ENV_ANCHOR_SCREEN_RE.search(input_text):
            return "env_anchor"
        if any(sn in input_text for sn in snippets):
            return "pending_prompt"
        return "input_text"

    # Tall multi-line paste where the prompt glyph scrolled above the bottom viewport (no prompt marker found).
    if not explicit_anchors:
        return ""
    lines = [_strip_box_sides(ln).strip() for ln in _active_viewport_lines(screen)]
    lines = [ln for ln in lines if ln]
    footer_stripped = 0
    while lines and footer_stripped < 4 and _COMPOSER_FOOTER_RE.fullmatch(lines[-1]):
        lines.pop()
        footer_stripped += 1
    if not lines:
        return ""
    tail_block = "\n".join(lines[-6:])
    if any(a in tail_block for a in explicit_anchors):
        return "env_anchor"
    return ""


def _match_option_line(line, opt_re):
    """Match a selectable option line; blank lines and questions ending with '?' are never menu choices."""
    if not line.strip() or line.rstrip().endswith("?"):
        return None
    return opt_re.match(line)


def _collect_option_block(cleaned_lines, end_idx, opt_re):
    """Collect a single contiguous, structurally consistent option block ending at end_idx.
    Never crosses blank lines, never mixes numbered and unnumbered lines, and keeps flush/unaligned
    prose outside unnumbered cursor menus. Returns (opt_indices, matches) or None."""
    end_m = _match_option_line(cleaned_lines[end_idx], opt_re)
    if end_m is None:
        return None
    base_upper = end_m.group("label")[0].isupper()
    if end_m.group("num") is not None:
        end_num = int(end_m.group("num"))
        if not (2 <= end_num <= 4):
            return None
        # Do not slice a longer numbered list mid-block if end_num + 1 immediately follows.
        if end_idx + 1 < len(cleaned_lines):
            next_m = _match_option_line(cleaned_lines[end_idx + 1], opt_re)
            if next_m is not None and next_m.group("num") is not None and int(next_m.group("num")) == end_num + 1:
                return None
        items = [(end_idx, end_m)]
        expected = end_num - 1
        i = end_idx - 1
        while i >= 0 and expected >= 1:
            ln = cleaned_lines[i]
            if not ln.strip():
                break
            m = _match_option_line(ln, opt_re)
            if m is None or m.group("num") is None or int(m.group("num")) != expected:
                break
            if m.group("label")[0].isupper() != base_upper:
                break
            items.append((i, m))
            expected -= 1
            i -= 1
        if expected != 0:
            return None
        items.reverse()
        opt_indices = [idx for idx, _ in items]
        matches = [m for _, m in items]
        if sum(1 for m in matches if m.group("cursor")) != 1:
            return None
        return opt_indices, matches

    # Unnumbered cursor menu: strictly contiguous, no numbered lines, single cursor, consistent
    # label capitalization, and every unselected option indented further right than the cursor column.
    items = [(end_idx, end_m)]
    cursor_indent = len(end_m.group("indent")) if end_m.group("cursor") else None
    i = end_idx - 1
    while i >= 0 and len(items) < 5:
        ln = cleaned_lines[i]
        if not ln.strip():
            break
        m = _match_option_line(ln, opt_re)
        if m is None or m.group("num") is not None:
            break
        if m.group("label")[0].isupper() != base_upper:
            break
        if m.group("cursor"):
            c_ind = len(m.group("indent"))
            if cursor_indent is None:
                cursor_indent = c_ind
        elif cursor_indent is not None and len(m.group("indent")) <= cursor_indent:
            break
        items.append((i, m))
        i -= 1
    items.reverse()
    opt_indices = [idx for idx, _ in items]
    matches = [m for _, m in items]
    if not (2 <= len(matches) <= 4):
        return None
    cursors = [k for k, m in enumerate(matches) if m.group("cursor")]
    if len(cursors) != 1:
        return None
    c_indent = len(matches[cursors[0]].group("indent"))
    if any(len(m.group("indent")) <= c_indent for k, m in enumerate(matches) if k != cursors[0]):
        return None
    # Do not slice mid-block if another cursor or aligned option line immediately follows end_idx.
    if end_idx + 1 < len(cleaned_lines):
        next_m = _match_option_line(cleaned_lines[end_idx + 1], opt_re)
        if (next_m is not None and next_m.group("num") is None
                and next_m.group("label")[0].isupper() == base_upper
                and (next_m.group("cursor") or len(next_m.group("indent")) > c_indent)):
            return None
    return opt_indices, matches


def _extract_tail_options(lines, opt_re):
    """Find a single contiguous cursor-selectable option block at the bottom of the active viewport.
    Returns (header_lines, option_lines, matches) or None when no active bottom option dialog exists."""
    cleaned_lines = [_strip_box_sides(ln) for ln in lines]
    non_empty_idx = [i for i, ln in enumerate(cleaned_lines) if ln.strip()]
    if not non_empty_idx:
        return None
    # The option block must end near the bottom (allowing at most 3 footer/hint lines such as "Enter to confirm").
    tail_candidates = non_empty_idx[-5:]
    found = None
    for idx in reversed(tail_candidates):
        block = _collect_option_block(cleaned_lines, idx, opt_re)
        if block is not None:
            found = block
            break
    if found is None:
        return None
    opt_indices, matches = found
    # Collect up to 8 immediately preceding non-empty header lines directly above the option block.
    start_idx = opt_indices[0]
    header = []
    j = start_idx - 1
    while j >= 0 and len(header) < 8:
        ln = cleaned_lines[j]
        if ln.strip():
            header.append(ln)
        j -= 1
    header.reverse()
    option_lines = [cleaned_lines[idx] for idx in opt_indices]
    return header, option_lines, matches


_AGY_PERMISSION = "Antigravity CLI requires permission to read, edit, and execute files here."
_AGY_QUESTION = "Do you trust the contents of this project?"


def _wrapped(sentence):
    """Agy word-wraps its prose at the pane width, so a narrow pane shows one sentence on several rows."""
    return r"\s+".join(map(re.escape, sentence.split()))


# Agy hard-wraps a long workspace path at the pane width; the rows carry no spaces, so they are joined back
# without one (a path with a space breaks the match and the menu stays with a person).
_AGY_HEADER = (r"(?:^|\n)Accessing workspace:\s*(?P<path>/\S*(?:\n\S+)*?)\n" + _wrapped(_AGY_QUESTION) + "\n")
_AGY_CHOICES = r"(?P<yes>> )?Yes, I trust this folder\n(?P<no>> )?No, exit"
_AGY_WORKSPACE = re.compile(_AGY_HEADER + _wrapped(_AGY_PERMISSION) + "\n" + _AGY_CHOICES
                            + r"\n↑/↓ Navigate · enter Confirm\Z")
# The model line Agy draws under its menus, once ("Gemini 4 Neon · medium") or with its mode ("auto · ...").
_AGY_STATUS_LINE = re.compile(r"(?:[\w-]+ · )?[^\n·]+ · [\w-]+")
_AGY_SHORT_WORKSPACE = re.compile(_AGY_HEADER + _AGY_CHOICES + r"(?:\nEnter to confirm · Esc to cancel)?\Z")
_AGY_NUMBERED_WORKSPACE = re.compile(
    r"(?:^|\n)Workspace Trust Required\nDo you trust this workspace\?\n(?P<path>/[^\n]+)\n"
    r"(?P<yes>▸ )?1\. Trust this workspace\n(?P<no>▸ )?2\. Cancel\Z"
)


def _agy_menu_lines(screen):
    lines = [_strip_box_sides(line).strip() for line in _active_viewport_lines(screen)]
    lines = [line for line in lines if line]
    if lines and _AGY_STATUS_LINE.fullmatch(lines[-1]):
        lines.pop()
    return lines


def agy_confirmation_menu(screen, *, agent_kind=""):
    """Recognize active confirm/select menus, including incomplete workspace trust menus."""
    lines = _agy_menu_lines(screen)
    if not lines:
        return False
    if lines[-1] in ("↑/↓ Navigate · enter Confirm", "↑/↓ Navigate · enter Select"):
        return True
    if agent_kind == "agy" and (any(line.startswith("Accessing workspace:") for line in lines)
                                or trust_keys(screen)):
        return True
    return (_AGY_QUESTION in lines or _AGY_PERMISSION in lines or "Workspace Trust Required" in lines
            or any(line.lstrip("> ") == "Yes, I trust this folder" for line in lines)
            and not any("Quick safety check" in line for line in lines))


def agy_workspace_drawing(screen):
    """Does the active menu carry Agy's workspace-trust header? Agy may not have finished drawing it yet."""
    return any(line.startswith("Accessing workspace:") or line == _AGY_QUESTION for line in _agy_menu_lines(screen))


def agy_workspace_dialog(screen):
    """Only a complete, known menu supplies a directory and a selected option."""
    text = "\n".join(_agy_menu_lines(screen))
    match = _AGY_WORKSPACE.search(text) or _AGY_SHORT_WORKSPACE.search(text) or _AGY_NUMBERED_WORKSPACE.search(text)
    if match and bool(match["yes"]) != bool(match["no"]):
        return match["path"].replace("\n", ""), (["enter"] if match["yes"] else ["up", "enter"])
    return None


def trust_keys(screen):
    """The keys that move a folder-trust dialog's cursor to its Yes/Trust option and confirm it, or None when the
    active bottom dialog is not a verified folder-trust prompt. Inspects only the active bottom dialog (never
    scrollback history) and strictly refuses any command/tool/permission confirmation dialog."""
    lines = _active_viewport_lines(screen)
    if not lines:
        return None
    if _AGY_PERMISSION in "\n".join(lines):
        return None  # Agy shows its exact directory; known_prompt_action verifies it.
    extracted = _extract_tail_options(lines, _TRUST_OPTION_RE)
    if extracted:
        header_lines, option_lines, matches = extracted
        header_low = "\n".join(header_lines).lower()
        opt_low = "\n".join(option_lines).lower()
        dialog_text = "\n".join(header_lines + option_lines)
        if _FORBIDDEN_AUTO_DIALOG_RE.search(dialog_text):
            return None
        header_has_trust = any(ask in header_low for ask in TRUST_ASKS)
        claude_safety = any(ask in header_low for ask in _CLAUDE_SAFETY_ASK) and any(ask in opt_low for ask in TRUST_ASKS)
        if not (header_has_trust or claude_safety):
            return None
        cursor = [i for i, m in enumerate(matches) if m.group("cursor")]
        yes = [i for i, m in enumerate(matches) if m.group("label").lower() in _TRUST_POSITIVE]
        no = [i for i, m in enumerate(matches) if m.group("label").lower() in _TRUST_NEGATIVE]
        if len(cursor) == 1 and len(yes) == 1 and len(no) >= 1:
            step = yes[0] - cursor[0]
            return ["down"] * step + ["up"] * -step + ["enter"]
        return None
    # Inline [y/N] trust prompt: trust phrase must appear on the very last non-empty line (or the line right above it).
    non_empty = [c for c in (_strip_box_sides(ln) for ln in lines) if c.strip()]
    if not non_empty:
        return None
    last_line = non_empty[-1]
    if _INLINE_YN.search(last_line):
        inline_text = "\n".join(non_empty[-2:])
        if _FORBIDDEN_AUTO_DIALOG_RE.search(inline_text):
            return None
        if any(ask in inline_text.lower() for ask in TRUST_ASKS):
            return ["y", "enter"]
    return None


def update_keys(screen):
    """The keys that dismiss/skip an active CLI update/upgrade prompt safely without upgrading mid-task, else None.
    Inspects only the active bottom dialog (never scrollback history) and never triggers on command/permission prompts."""
    lines = _active_viewport_lines(screen)
    if not lines:
        return None
    extracted = _extract_tail_options(lines, _UPDATE_OPTION)
    if extracted:
        header_lines, option_lines, matches = extracted
        header_low = "\n".join(header_lines).lower()
        dialog_text = "\n".join(header_lines + option_lines)
        if _FORBIDDEN_AUTO_DIALOG_RE.search(dialog_text):
            return None
        if not any(ask in header_low for ask in UPDATE_ASKS):
            return None
        cursor = [i for i, m in enumerate(matches) if m.group("cursor")]
        accept = [i for i, m in enumerate(matches) if m.group("label").lower() in _UPDATE_ACCEPT]
        skip = [i for i, m in enumerate(matches) if m.group("label").lower() in _UPDATE_SKIP]
        if len(cursor) == 1 and accept and skip:
            step = skip[0] - cursor[0]
            return ["down"] * step + ["up"] * -step + ["enter"]
        return None
    non_empty = [c for c in (_strip_box_sides(ln) for ln in lines) if c.strip()]
    if not non_empty:
        return None
    last_line = non_empty[-1]
    if _INLINE_YN.search(last_line):
        inline_text = "\n".join(non_empty[-2:])
        if _FORBIDDEN_AUTO_DIALOG_RE.search(inline_text):
            return None
        if any(ask in inline_text.lower() for ask in UPDATE_ASKS):
            return ["n", "enter"]
    tail_block = "\n".join(non_empty[-8:])
    tail_low = tail_block.lower()
    if (not _FORBIDDEN_AUTO_DIALOG_RE.search(tail_block)
            and any(ask in tail_low for ask in UPDATE_ASKS)
            and ("press esc" in tail_low or "esc to dismiss" in tail_low or "esc to skip" in tail_low)):
        return ["escape"]
    return None


# Codex wraps the warning and option labels at word boundaries on narrow terminals.
_HOOK_REVIEW_DIALOG = re.compile((
    r"Hooks need review\n(?:1 hook is|[1-9]\d* hooks are) new or changed\.\n"
    r"Hooks can run outside the sandbox after you trust them\.\n"
    r"(› )?1\. Review hooks\n"
    r"(› )?2\. Trust all and continue\n"
    r"(› )?3\. Continue without trusting \(hooks won't run\)\n"
    r"enter confirm · esc skip"
).replace(" ", r"\s+"))


def is_hook_review_dialog(screen):
    """Recognize the active Codex hook menu before attempting to type a brief."""
    lines = (_strip_box_sides(line).strip() for line in _active_viewport_lines(screen))
    match = _HOOK_REVIEW_DIALOG.fullmatch("\n".join(line for line in lines if line))
    return bool(match and sum(bool(cursor) for cursor in match.groups()) == 1)


def _raw_path(val):
    if val is None:
        return ""
    s = os.fspath(val) if isinstance(val, (str, os.PathLike)) else str(val)
    if not s or any(ch in s for ch in ("\0", "\n", "\r")):
        return ""
    return s


def _expand_display_path(val):
    s = _raw_path(val)
    if s == "~" or s.startswith(("~/", "~\\")):
        with contextlib.suppress(RuntimeError, OSError):
            return str(Path(s).expanduser())
    return s


def _same_dir(a, b):
    """Compare two workspace paths without stripping significant spaces; expands `~` and resolves symlinks."""
    sa, sb = _expand_display_path(a), _expand_display_path(b)
    if not sa or not sb:
        return False
    pa, pb = Path(sa), Path(sb)
    if ".." in pa.parts or ".." in pb.parts:
        return False
    if os.path.normpath(sa) == os.path.normpath(sb):
        return True
    if pa.is_absolute() and pb.is_absolute():
        with contextlib.suppress(OSError):
            return pa.resolve() == pb.resolve()
    return False


_PATH_LINE_RE = re.compile(r"^(?:~(?:/|\\|$)|/|\\|[A-Za-z]:[\\/]).+")
_YOU_ARE_IN_RE = re.compile(r"(?:^|\b)you are in (?P<path>(?:~(?:/|\\)|/|[A-Za-z]:[\\/]).+)$", re.I)
_INLINE_PATH_RE = re.compile(r"(?P<path>(?:~(?:/|\\)|/|[A-Za-z]:[\\/])[^\s?]+)")
_REPO_ROOT_MARKER = "apply to the repository root"


def _looks_like_path_line(line):
    s = line.strip()
    if not s or not _PATH_LINE_RE.match(s):
        return False
    low = s.lower()
    if s.endswith("?") or any(ask in low for ask in TRUST_ASKS) or any(ask in low for ask in _CLAUDE_SAFETY_ASK):
        return False
    return True


def _extract_path_after(lines, idx, inline_rest=""):
    """Collect a path starting at `inline_rest` or the next non-empty line after `idx` (joining wrapped path rows)."""
    rest = inline_rest.strip()
    if rest and _looks_like_path_line(rest):
        parts = [rest]
        k = idx + 1
    else:
        k = idx + 1
        while k < len(lines) and not lines[k].strip():
            k += 1
        if k >= len(lines) or not _looks_like_path_line(lines[k]):
            return None
        parts = [lines[k].strip()]
        k += 1
    # Join wrapped continuation rows for long unbroken paths (no spaces in the path or continuation).
    while " " not in parts[0] and k < len(lines):
        nxt = lines[k].strip()
        if not nxt or " " in nxt or nxt.endswith(("?", ":", ".")) or _looks_like_path_line(nxt):
            break
        parts.append(nxt)
        k += 1
    return "".join(parts)


def trust_dialog_paths(screen):
    """Extract `(displayed_dir, repo_root)` from an active trust dialog (Agy, Claude, Codex, or inline).
    For Codex subdirectory trust (`apply to the repository root:`), `displayed_dir` is the top subdirectory path
    (if shown) and `repo_root` is the repository root that will receive trust; otherwise `repo_root` is None."""
    if not screen:
        return None, None
    agy = agy_workspace_dialog(screen)
    if agy:
        return agy[0], None
    lines = _active_viewport_lines(screen)
    if not lines:
        return None, None
    extracted = _extract_tail_options(lines, _TRUST_OPTION_RE)
    if extracted:
        header_lines = [ln.strip() for ln in extracted[0] if ln.strip()]
        # 1. Codex subdirectory trust explicitly states the repository root that will be trusted.
        for i, ln in enumerate(header_lines):
            low = ln.lower()
            pos = low.find(_REPO_ROOT_MARKER)
            if pos >= 0:
                after = ln[pos + len(_REPO_ROOT_MARKER):].lstrip(" :：")
                repo_root = _extract_path_after(header_lines, i, inline_rest=after)
                top_paths = []
                j = 0
                while j < i:
                    if _looks_like_path_line(header_lines[j]):
                        joined = _extract_path_after(header_lines[:i], j - 1)
                        if joined and joined not in top_paths:
                            top_paths.append(joined)
                        j += 1
                        while j < i and " " not in header_lines[j] and not _looks_like_path_line(header_lines[j]) and not header_lines[j].endswith(("?", ":", ".")):
                            j += 1
                        continue
                    j += 1
                displayed = top_paths[0] if len(top_paths) == 1 else None
                return displayed, repo_root
        # 2. Claude Code ("Accessing workspace:\n<path>")
        for i, ln in enumerate(header_lines):
            if ln.lower().startswith("accessing workspace:"):
                after = ln.split(":", 1)[1]
                return _extract_path_after(header_lines, i, inline_rest=after), None
        # 3. Codex old ("> You are in <path>")
        for ln in header_lines:
            cleaned = ln.lstrip(">›❯▸▶●•* ")
            m = _YOU_ARE_IN_RE.search(cleaned)
            if m:
                return m.group("path").strip(), None
        # 4. Codex v0.172+ ("Trust this folder?\n<path>") or any single unambiguous path line in header.
        candidates = []
        i = 0
        while i < len(header_lines):
            if _looks_like_path_line(header_lines[i]):
                joined = _extract_path_after(header_lines, i - 1)
                if joined and joined not in candidates:
                    candidates.append(joined)
                i += 1
                while i < len(header_lines) and " " not in header_lines[i] and not _looks_like_path_line(header_lines[i]) and not header_lines[i].endswith(("?", ":", ".")):
                    i += 1
                continue
            i += 1
        return (candidates[0] if len(candidates) == 1 else None), None
    non_empty = [c.strip() for c in (_strip_box_sides(ln) for ln in lines) if c.strip()]
    if non_empty and _INLINE_YN.search(non_empty[-1]):
        m = _INLINE_PATH_RE.search("\n".join(non_empty[-2:]))
        if m:
            return m.group("path"), None
    return None, None


def trust_dialog_dir(screen):
    """Effective target workspace directory displayed by an active trust dialog, or None when unambiguous dir absent."""
    displayed, repo_root = trust_dialog_paths(screen)
    return repo_root or displayed


def known_prompt_action(
    screen,
    *,
    allow_trust=False,
    trust_dir=None,
    trust_repo=None,
    agent_kind="",
    require_trust_dir=False,
):
    """Return (kind, keys) for a known safe prompt that the harness can auto-handle, else (None, None)."""
    if not screen:
        return None, None
    # A modified permission menu must not fall through to generic trust/update matching.
    native_menu = agy_confirmation_menu(screen, agent_kind=agent_kind)
    if native_menu and any(marker in screen for marker in ("Accessing workspace:", _AGY_PERMISSION,
                                                         "Workspace Trust Required", _AGY_QUESTION)):
        dialog = agy_workspace_dialog(screen)
        # Only Agy's own default (Yes selected) is confirmed; a cursor moved to "No, exit" stays with a person.
        if allow_trust and dialog and _same_dir(dialog[0], trust_dir) and dialog[1] == ["enter"]:
            return "trust", dialog[1]
        return None, None
    uk = update_keys(screen)
    if uk:
        return "update", uk
    if allow_trust and not native_menu and agent_kind != "agy":
        tk = trust_keys(screen)
        if tk:
            if require_trust_dir:
                displayed, repo_root = trust_dialog_paths(screen)
                if repo_root is not None:
                    exact_root = bool(trust_dir and _same_dir(repo_root, trust_dir))
                    worktree_root = bool(
                        trust_dir and trust_repo and displayed
                        and _same_dir(displayed, trust_dir)
                        and _same_dir(repo_root, trust_repo)
                    )
                    if not (exact_root or worktree_root):
                        return None, None
                elif not (displayed and trust_dir and _same_dir(displayed, trust_dir)):
                    return None, None
            return "trust", tk
    return None, None


# Screen kinds that represent a real interactive confirmation/selection dialog (or login gate) vs non-dialog
# CLI/API errors sitting above an idle/regular composer without interactive choice prompts.
INTERACTIVE_DIALOG_KINDS = frozenset({"trust", "update", "hook_review", "mcp", "permission"})
NON_DIALOG_ERROR_KINDS = frozenset({"api_error", "quota"})
BLOCKING_PROMPT_KINDS = INTERACTIVE_DIALOG_KINDS | frozenset({"auth"})

# Explicit CLI error/banner prefix (never assistant reply bullets like `●` or markdown `-` / `*`).
_CLI_ERROR_PREFIX_RE = re.compile(
    r"^(?:"
    r"[⚠✖✗✕❌⎿]\s*"
    r"|::\s*"
    r"|\[(?:error|err|warn|warning|api|auth|quota)\]\s*"
    r"|(?:api\s+|http\s+|request\s+|model\s+)?(?:error|fatal|warning)\s*[:\-]\s*"
    r"|(?:错误|报错|警告)\s*[:：]\s*"
    r")+",
    re.I,
)
_API_ERROR_LINE_RE = re.compile(
    r"^(?:"
    r"(?:[⚠✖✗✕❌⎿]\s*|::\s*)*(?:api|http|request|model|upstream|stream)\s+error\s*[:\-]"
    r"|(?:[⚠✖✗✕❌⎿]\s*|::\s*)+(?:error\s*[:\-]\s*)?"
    r"(?:the response stopped arriving|stream\s+(?:error|interrupted|closed|idle\s+timeout|disconnected)|"
    r"upstream\s+(?:error|timeout|unavailable)|service\s+unavailable|internal\s+server\s+error|"
    r"bad\s+gateway|gateway\s+timeout|overloaded(?:_error)?|server\s+overloaded|api\s+is\s+overloaded|"
    r"request\s+timed\s+out|network\s+error|connection\s+(?:error|reset|refused|lost)|"
    r"(?:http\s+)?5(?:00|02|03|04|29)\b)"
    r")",
    re.I,
)
_ASSISTANT_BULLET_RE = re.compile(r"^[●•]\s+")
_QUOTA_RE = re.compile(
    r"(?:\b429\b|ratelimiterror\b|rate[\s_-]*limit(?:ed|[\s_-]*error|[\s_-]*exceeded|[\s_-]*reached)?|"
    r"quota[\s_-]*exceeded|insufficient_quota|resource_exhausted|usage[\s_-]*limit|hit your limit|"
    r"too many requests|credits? exhausted|out of credits|billing limit|overloaded_error|capacity exceeded|"
    r"配额(?:已用尽|不足|超限)|超出配额|额度(?:已用尽|不足)|请求过于频繁|触发限流|已被限流)",
    re.I,
)
_QUOTA_STANDALONE_RE = re.compile(
    r"^(?:"
    r"(?:http\s+)?429\s+(?:too\s+many\s+requests|rate[\s_-]*limit|quota|resource_exhausted)"
    r"|ratelimiterror\b"
    r"|rate[\s_-]*limit(?:[\s_-]*(?:error|exceeded|reached)|ed)\b"
    r"|quota[\s_-]*exceeded\b"
    r"|insufficient_quota\b"
    r"|resource_exhausted\b"
    r"|too many requests\b"
    r"|(?:you(?:'ve| have)\s+)?(?:hit|reached)\s+(?:your\s+)?(?:usage\s+|rate\s+|billing\s+)?limit\b"
    r"|usage[\s_-]*limit\s+(?:exceeded|reached)\b"
    r"|billing[\s_-]*limit\s+(?:exceeded|reached)\b"
    r"|credits?\s+exhausted\b"
    r"|out of credits\b"
    r"|overloaded_error\b"
    r"|capacity exceeded\b"
    r")|"
    r'"(?:type|code|status)"\s*:\s*"(?:rate_limit_error|insufficient_quota|overloaded_error|RESOURCE_EXHAUSTED)"',
    re.I,
)
_AUTH_RE = re.compile(
    r"(?:\b401\b|not logged in|please log ?in|authentication[\s_-]*(?:failed|error)|"
    r"invalid[\s_-]*api[\s_-]*key|unauthorized|token expired|sign in to continue|login required|"
    r"未登录|鉴权失败|登录已过期|请先登录)",
    re.I,
)
_AUTH_STANDALONE_RE = re.compile(
    r"^(?:"
    r"(?:http\s+)?401\s+(?:unauthorized|authentication|invalid[\s_-]*api[\s_-]*key)"
    r"|authentication[\s_-]*(?:failed|error)\b"
    r"|invalid[\s_-]*api[\s_-]*key\b"
    r"|not logged in\b"
    r"|please log ?in\b"
    r"|sign in to continue\b"
    r"|login required\b"
    r"|token expired\b"
    r"|unauthorized\s*[:!\-]"
    r")|"
    r'"(?:type|code)"\s*:\s*"(?:authentication_error|invalid_api_key|unauthorized)"',
    re.I,
)
_HOOK_REVIEW_RE = re.compile(r"^(?:[⚠✖✗✕❌⎿]\s*)?(?:(?:\d+\s+)?hook[s]?\s+needs?\s+review|review\s+hook)", re.I)
_MCP_RE = re.compile(r"^(?:[⚠✖✗✕❌⎿]\s*)?(?:new mcp server|use this mcp server|approve mcp)", re.I)
_PERM_RE = re.compile(
    r"^(?:[⚠✖✗✕❌⎿]\s*)?"
    r"(?:do you want to (?:proceed|run|allow|execute|create|edit|delete|remove|apply)\b|"
    r"(?:allow|approve)\s+(?:this\s+)?(?:command|tool|bash|edit|write|once)\b|"
    r"(?:run|execute)\s+(?:this\s+)?(?:command|bash|shell)\b|"
    r"permission\s+required\b|requires?\s+(?:your\s+)?(?:approval|permission)\b)",
    re.I,
)
_DIALOG_CUE_RE = re.compile(
    r"(?:\[(?:y/n|Y/n|y/N)\]|\((?:y/n|Y/n|y/N)\)|"
    r"enter (?:to )?(?:confirm|continue|select)|"
    r"esc(?:ape)? to (?:cancel|dismiss|skip|back)|"
    r"press esc|↑/↓\s*navigate)",
    re.I,
)


def _match_cli_error_line(lines, framed_re, standalone_re):
    """Return the last bottom-area line matching a real CLI error banner, ignoring ordinary prose."""
    for ln in reversed(lines):
        m_pre = _CLI_ERROR_PREFIX_RE.match(ln)
        if m_pre:
            if framed_re.search(ln[m_pre.end():]):
                return ln
        elif standalone_re.search(ln):
            return ln
    return None


def _is_idle_tail_line(line):
    """True when a bottom line is an empty/placeholder composer prompt or status footer."""
    s = line.strip()
    if not s:
        return True
    m = _COMPOSER_PROMPT_RE.match(s)
    if m:
        body = (m.group(2) or "").strip()
        return (not body) or bool(_IDLE_PLACEHOLDER_RE.fullmatch(body))
    return bool(_COMPOSER_FOOTER_RE.fullmatch(s) or _AGY_STATUS_LINE.fullmatch(s))


def _match_api_error_excerpt(lines):
    """Return the active bottom CLI API error banner (joining wrapped continuation lines), or None.

    Ignores historical errors superseded by a newer assistant reply or non-empty user prompt below them.
    """
    end = len(lines)
    while end > 0 and _is_idle_tail_line(lines[end - 1]):
        end -= 1
    if end <= 0:
        return None
    for idx in range(end - 1, -1, -1):
        ln = lines[idx]
        if _API_ERROR_LINE_RE.match(ln):
            parts = [ln]
            for j in range(idx + 1, min(end, idx + 4)):
                nxt = lines[j]
                if (
                    _ASSISTANT_BULLET_RE.match(nxt)
                    or _COMPOSER_PROMPT_RE.match(nxt)
                    or _COMPOSER_FOOTER_RE.fullmatch(nxt)
                    or _AGY_STATUS_LINE.fullmatch(nxt)
                    or _CLI_ERROR_PREFIX_RE.match(nxt)
                    or _API_ERROR_LINE_RE.match(nxt)
                    or _DIALOG_CUE_RE.search(nxt)
                    or _MENU_CHOICE_RE.match(nxt)
                ):
                    break
                parts.append(nxt)
            return strip_screen_env_anchors(" ".join(parts)).strip()
        if _DIALOG_CUE_RE.search(ln):
            return None
        if _ASSISTANT_BULLET_RE.match(ln):
            return None
        m_prompt = _COMPOSER_PROMPT_RE.match(ln)
        if m_prompt and (m_prompt.group(2) or "").strip():
            return None
    return None


def _clean_screen_excerpt(screen, width=160):
    cleaned = strip_screen_env_anchors(screen)
    lines = [s.strip() for s in _active_viewport_lines(cleaned) if s.strip().strip("─━│╭╮╰╯ ")]
    return clip(" / ".join(lines[-3:] if len(lines) > 3 else lines), width) if lines else ""


def classify_stuck_screen(screen):
    """Classify the active bottom viewport into a structured conclusion {kind, summary} for the PM (no raw dump)."""
    tail_lines = _active_viewport_lines(screen)
    text = "\n".join(tail_lines)
    summary = _clean_screen_excerpt(text, width=160)
    if agy_workspace_dialog(screen):
        return {"kind": "trust", "summary": "Do you trust the contents of this project?"}
    if is_hook_review_dialog(screen):
        hook_lines = [
            strip_screen_env_anchors(_strip_box_sides(ln)).strip()
            for ln in tail_lines
            if strip_screen_env_anchors(_strip_box_sides(ln)).strip()
        ]
        hook_summary = clip(" / ".join(hook_lines[:2]), 160) if hook_lines else summary
        return {"kind": "hook_review", "summary": hook_summary}
    non_empty = [
        c.strip()
        for c in (strip_screen_env_anchors(_strip_box_sides(ln)) for ln in tail_lines)
        if c.strip()
    ]
    active_lines = non_empty[-10:]
    if any(_HOOK_REVIEW_RE.search(ln) for ln in active_lines):
        return {"kind": "hook_review", "summary": summary}
    if any(_MCP_RE.search(ln) for ln in active_lines):
        return {"kind": "mcp", "summary": summary}
    if any(_PERM_RE.search(ln) for ln in active_lines):
        return {"kind": "permission", "summary": summary}
    if trust_keys(screen) or agy_workspace_drawing(screen):
        return {"kind": "trust", "summary": summary}
    if update_keys(screen):
        return {"kind": "update", "summary": summary}
    active_tail = "\n".join(active_lines)
    active_tail_low = active_tail.lower()
    if _DIALOG_CUE_RE.search(active_tail):
        if any(ask in active_tail_low for ask in TRUST_ASKS):
            return {"kind": "trust", "summary": summary}
        if any(ask in active_tail_low for ask in UPDATE_ASKS):
            return {"kind": "update", "summary": summary}
    quota_hit = _match_cli_error_line(active_lines, _QUOTA_RE, _QUOTA_STANDALONE_RE)
    if quota_hit:
        return {"kind": "quota", "summary": clip(strip_screen_env_anchors(quota_hit), 160)}
    auth_hit = _match_cli_error_line(active_lines, _AUTH_RE, _AUTH_STANDALONE_RE)
    if auth_hit:
        return {"kind": "auth", "summary": clip(strip_screen_env_anchors(auth_hit), 160)}
    api_err_hit = _match_api_error_excerpt(active_lines)
    if api_err_hit:
        return {"kind": "api_error", "summary": clip(api_err_hit, 160)}
    return {"kind": "unknown", "summary": summary}


def is_non_dialog_api_error_screen(screen: str) -> dict[str, str] | None:
    """Return `classify_stuck_screen(screen)` when the screen shows a plain CLI API/quota error without any
    active interactive confirmation menu or Y/N prompt; otherwise return None."""
    if not screen or not str(screen).strip():
        return None
    if (
        agy_workspace_dialog(screen)
        or is_hook_review_dialog(screen)
        or trust_keys(screen)
        or update_keys(screen)
        or agy_confirmation_menu(screen)
    ):
        return None
    classified = classify_stuck_screen(screen)
    if classified.get("kind") not in NON_DIALOG_ERROR_KINDS:
        return None
    tail_lines = _active_viewport_lines(screen)
    if _extract_tail_options(tail_lines, _TRUST_OPTION_RE) or _extract_tail_options(tail_lines, _UPDATE_OPTION):
        return None
    non_empty = [
        c.strip()
        for c in (strip_screen_env_anchors(_strip_box_sides(ln)) for ln in tail_lines)
        if c.strip()
    ]
    active_tail = "\n".join(non_empty[-10:])
    if _DIALOG_CUE_RE.search(active_tail):
        return None
    return classified


def screen_line(term, width=160, *, host=None):
    """What a terminal shows, as one line for the task log."""
    raw = strip_screen_env_anchors(host.read(term) if host is not None else screen_of(term))
    lines = [s.strip() for s in raw.splitlines() if s.strip().strip("─━│╭╮╰╯ ")]
    return clip(" / ".join(lines[:3]), width) or "(empty screen)"
