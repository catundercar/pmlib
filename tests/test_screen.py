"""Regression tests for pmlib.terminals.screen prompt detection and option-block boundaries."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from pmlib.terminals.screen import (  # noqa: E402
    _TRUST_OPTION_RE,
    _extract_tail_options,
    agy_confirmation_menu,
    agy_workspace_dialog,
    agy_workspace_drawing,
    classify_stuck_screen,
    is_hook_review_dialog,
    known_prompt_action,
    trust_keys,
    update_keys,
)


CODEX_V0172_TRUST_FIRST = """\
Trust this folder?
/home/dev/work/issues

Codex can read and modify files in this folder, and run commands here. Only continue if you
trust these files.

› 1. Trust and continue
  2. Back to Agent Command Center

Press enter to continue
"""

# Bottom of the captured #496 screen, with only the local home path anonymized.
CODEX_SUBDIRECTORY_TRUST = """\
  /home/dev/.herdr/worktrees/pmlib/sync-pmlib-9fd092e

  Note: You’re in a subdirectory of a Git project. Trusting will apply to the repository root:
  /home/dev/project/repos/pmlib

  Trust this folder? Codex can read, edit, and run files here, subject to your permission settings. Folder settings can run code automatically, even without a model request. Continue only if you
  trust these files. Your trust decision will be saved.

› 1. Trust and continue
  2. Back to Agent Command Center

  enter continue · esc back
"""

CODEX_HOOK_REVIEW = """\
  Hooks need review
  2 hooks are new or changed.
  Hooks can run outside the sandbox after you trust them.

› 1. Review hooks
  2. Trust all and continue
  3. Continue without trusting (hooks won't run)

  enter confirm · esc skip
"""

CODEX_V0172_TRUST_TIGHT_WRAP = """\
Trust this folder?
trust these files.

› 1. Trust and continue
  2. Back to Agent Command Center
"""

CODEX_V0172_TRUST_NO_BLANK = """\
Trust this folder?
trust these files.
› 1. Trust and continue
  2. Back to Agent Command Center
"""

CODEX_V0172_TRUST_SECOND = """\
Trust this folder?
/home/dev/work/issues

Codex can read and modify files in this folder, and run commands here. Only continue if you
trust these files.

  1. Trust and continue
› 2. Back to Agent Command Center

Press enter to continue
"""

CODEX_V0172_BOXED = """\
╭────────────────────────────────────────────────────────────────────╮
│ Trust this folder?                                                 │
│ /home/dev/work/issues                                              │
│                                                                    │
│ Only continue if you                                               │
│ trust these files.                                                 │
│                                                                    │
│ › 1. Trust and continue                                            │
│   2. Back to Agent Command Center                                  │
│                                                                    │
│ Press enter to continue                                            │
╰────────────────────────────────────────────────────────────────────╯
"""


class CodexV0172TrustPromptTests(unittest.TestCase):
    def test_codex_v0172_trust_prompt_cursor_on_first_option(self) -> None:
        for screen in (CODEX_SUBDIRECTORY_TRUST, CODEX_V0172_TRUST_FIRST, CODEX_V0172_TRUST_TIGHT_WRAP, CODEX_V0172_TRUST_NO_BLANK, CODEX_V0172_BOXED):
            with self.subTest(first_line=screen.splitlines()[0], has_box="╭" in screen):
                self.assertEqual(trust_keys(screen), ["enter"])
                self.assertEqual(known_prompt_action(screen, allow_trust=True), ("trust", ["enter"]))
                self.assertEqual(known_prompt_action(screen, allow_trust=False), (None, None))
                self.assertEqual(classify_stuck_screen(screen)["kind"], "trust")

    def test_hook_review_dialog_requires_the_complete_active_menu(self) -> None:
        second = CODEX_HOOK_REVIEW.replace("› 1.", "  1.").replace("  2.", "› 2.")
        narrow = CODEX_HOOK_REVIEW.replace("sandbox after", "sandbox\n  after").replace("(hooks won't", "(hooks\n     won't")
        for screen in (CODEX_HOOK_REVIEW, second, narrow):
            self.assertTrue(is_hook_review_dialog(screen))
            self.assertEqual(classify_stuck_screen(screen)["kind"], "hook_review")
        for screen in (
            "Hooks need review",
            CODEX_HOOK_REVIEW.replace("›", " "),
            CODEX_HOOK_REVIEW.replace("Review hooks", "Review command"),
            "Quoted terminal output:\n" + CODEX_HOOK_REVIEW,
            CODEX_HOOK_REVIEW + "\n› Ask Codex",
        ):
            with self.subTest(screen=screen):
                self.assertFalse(is_hook_review_dialog(screen))

    def test_codex_v0172_header_not_swallowed_into_options(self) -> None:
        extracted = _extract_tail_options(CODEX_V0172_TRUST_TIGHT_WRAP.splitlines(), _TRUST_OPTION_RE)
        self.assertIsNotNone(extracted)
        header_lines, option_lines, _ = extracted
        self.assertIn("Trust this folder?", header_lines)
        self.assertIn("trust these files.", header_lines)
        self.assertEqual(option_lines, ["› 1. Trust and continue", "  2. Back to Agent Command Center"])

    def test_codex_v0172_trust_prompt_cursor_on_second_option(self) -> None:
        self.assertEqual(trust_keys(CODEX_V0172_TRUST_SECOND), ["up", "enter"])
        self.assertEqual(known_prompt_action(CODEX_V0172_TRUST_SECOND, allow_trust=True), ("trust", ["up", "enter"]))
        self.assertEqual(known_prompt_action(CODEX_V0172_TRUST_SECOND, allow_trust=False), (None, None))

    def test_codex_v0172_bare_back_and_option_like_footer(self) -> None:
        screen = (
            "Trust this folder?\n"
            "Only continue if you\n"
            "trust these files.\n\n"
            "› 1. Trust and continue\n"
            "  2. Back\n\n"
            "Exit with Ctrl+C\n"
        )
        self.assertEqual(known_prompt_action(screen, allow_trust=True), ("trust", ["enter"]))

    def test_existing_claude_codex_agy_and_inline_prompts_still_work(self) -> None:
        claude = (
            " Accessing workspace:\n\n"
            " /Users/me/.herdr/worktrees/dudu/dev-x\n\n"
            " Quick safety check: Is this a project you created or one you trust?\n\n"
            " ❯ No, exit\n"
            "   Yes, I trust this folder\n\n"
            " Enter to confirm · Esc to cancel\n"
        )
        codex_old = (
            "> You are in ~/.herdr/worktrees/dudu/dev-x\n\n"
            "  Do you trust the contents of this directory?\n\n"
            "› 1. Yes, continue\n"
            "  2. No, quit\n"
        )
        agy = (
            "Accessing workspace: /Users/me/.dudu/quick/q-1/work\n\n"
            "Do you trust the contents of this project?\n\n"
            "> Yes, I trust this folder\n"
            "  No, exit\n"
        )
        agy_second = (
            "Do you trust the contents of this project?\n"
            "  Yes, I trust this folder\n"
            "> No, exit\n"
        )
        inline = "Do you trust this folder /Users/me/.herdr/worktrees/dudu/dev-x? [y/N]"
        codex_update = (
            "Update available! 0.171.0 -> 0.172.0\n"
            "  ❯ 1. Update now\n"
            "    2. Skip until next version\n"
        )
        self.assertEqual(known_prompt_action(claude, allow_trust=True), ("trust", ["down", "enter"]))
        self.assertEqual(known_prompt_action(codex_old, allow_trust=True), ("trust", ["enter"]))
        self.assertEqual(known_prompt_action(agy, allow_trust=True), ("trust", ["enter"]))
        self.assertEqual(known_prompt_action(agy_second, allow_trust=True), ("trust", ["up", "enter"]))
        self.assertEqual(known_prompt_action(inline, allow_trust=True), ("trust", ["y", "enter"]))
        self.assertEqual(update_keys(codex_update), ["down", "enter"])
        self.assertEqual(known_prompt_action(codex_update, allow_trust=False), ("update", ["down", "enter"]))

    def test_normal_conversation_prose_mentioning_trust_and_back_never_triggers(self) -> None:
        prose_cases = [
            (
                "plain_reply",
                "I inspected the Codex v0.172.0 screen:\n"
                "Trust this folder?\n"
                "Trust and continue\n"
                "Back to Agent Command Center\n",
            ),
            (
                "numbered_without_cursor",
                "The Codex prompt asks Trust this folder? with choices:\n"
                "1. Trust and continue\n"
                "2. Back to Agent Command Center\n",
            ),
            (
                "blockquote_and_blank_line",
                "The prompt asks:\n"
                "> Trust this folder?\n\n"
                "Back to investigating the failure.\n",
            ),
            (
                "blockquote_and_flush_left_prose",
                "Codex showed Trust this folder? on startup:\n"
                "> Trust and continue\n"
                "Back to checking the worker log.\n",
            ),
            (
                "wrapped_markdown_bullet",
                "We saw Trust this folder? during startup:\n"
                "* Trust and continue was highlighted, then went\n"
                "  back to the previous screen.\n",
            ),
            (
                "markdown_bullet_list",
                "Codex options for Trust this folder?:\n"
                "* Trust and continue\n"
                "* Back to Agent Command Center\n",
            ),
            (
                "interleaved_markdown_bullets",
                "Notes on Trust this folder?:\n"
                "* Trust A\n"
                "  Back to B\n"
                "* Trust C\n",
            ),
            (
                "forbidden_command_with_back",
                "Trust this folder? Do you want to run `rm -rf ./tmp`?\n\n"
                "› 1. Trust and continue\n"
                "  2. Back to Agent Command Center\n",
            ),
        ]
        for name, screen in prose_cases:
            with self.subTest(case=name):
                self.assertIsNone(trust_keys(screen))
                self.assertEqual(known_prompt_action(screen, allow_trust=True), (None, None))


# hc read rows of Agy 1.5.25's menu, captured in an isolated tmux pane (paths replaced with placeholders).
AGY_WRAPPED_PATH = """Accessing workspace:
/Users/user-a/.herdr/worktrees/repo-a/fix-some-long-branch-name-for-wrap-
testing-here
Do you trust the contents of this project?
Antigravity CLI requires permission to read, edit, and execute files here.
> Yes, I trust this folder
  No, exit
  ↑/↓ Navigate · enter Confirm
                                                                       Gemini 4 Neon · medium"""
AGY_NARROW_PANE = """Accessing workspace:
/Users/user-a/.herdr/worktrees/repo-b/task-1
Do you trust the contents of this project?
Antigravity CLI requires permission to read, edit, and
execute files here.
> Yes, I trust this folder
  No, exit
  ↑/↓ Navigate · enter Confirm
                               auto · Gemini 4 Neon · medium"""


class AgyWrappedTrustMenuTests(unittest.TestCase):
    long_tree = "/Users/user-a/.herdr/worktrees/repo-a/fix-some-long-branch-name-for-wrap-testing-here"
    tree = "/Users/user-a/.herdr/worktrees/repo-b/task-1"

    def test_wrapped_path_and_sentence_are_read_back_whole(self):
        for screen, tree in ((AGY_WRAPPED_PATH, self.long_tree), (AGY_NARROW_PANE, self.tree)):
            with self.subTest(tree=tree):
                self.assertEqual(agy_workspace_dialog(screen), (tree, ["enter"]))
                self.assertEqual(known_prompt_action(screen, allow_trust=True, trust_dir=tree, agent_kind="agy"),
                                 ("trust", ["enter"]))
                self.assertEqual(known_prompt_action(screen, allow_trust=True, trust_dir=tree + "-x", agent_kind="agy"),
                                 (None, None))
                self.assertEqual(known_prompt_action(screen, allow_trust=False, trust_dir=tree, agent_kind="agy"),
                                 (None, None))

    def test_anything_short_of_the_default_yes_menu_is_left_to_a_person(self):
        no_cursor = AGY_NARROW_PANE.replace("> Yes", "  Yes").replace("  No, exit", "> No, exit")
        spaced = AGY_NARROW_PANE.replace("/task-1", "/task\n1")  # a path that wrapped at a space loses it
        extra = AGY_NARROW_PANE.replace("execute files here.", "execute files here.\nRun: rm -rf ~")
        for screen in (no_cursor, spaced, extra, AGY_NARROW_PANE.split("> Yes")[0]):
            with self.subTest(screen=screen):
                self.assertEqual(known_prompt_action(screen, allow_trust=True, trust_dir=self.tree, agent_kind="agy"),
                                 (None, None))
                self.assertTrue(agy_confirmation_menu(screen, agent_kind="agy"))

    def test_a_half_drawn_workspace_menu_is_told_apart_from_other_menus(self):
        self.assertTrue(agy_workspace_drawing("Accessing workspace:\n/Users/user-a/.herdr/worktrees/re"))
        self.assertFalse(agy_workspace_drawing("Allow this command?\n> Yes\n  No\n  ↑/↓ Navigate · enter Confirm"))


if __name__ == "__main__":
    unittest.main()
