"""Regression tests for pmlib.terminals.screen prompt detection and option-block boundaries."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from pmlib.osutil import strip_screen_env_anchors  # noqa: E402
from pmlib.terminals.hc import HcHost  # noqa: E402
from pmlib.terminals.screen import (  # noqa: E402
    BLOCKING_PROMPT_KINDS,
    INTERACTIVE_DIALOG_KINDS,
    NON_DIALOG_ERROR_KINDS,
    _TRUST_OPTION_RE,
    _clean_screen_excerpt,
    _extract_tail_options,
    agy_confirmation_menu,
    agy_workspace_dialog,
    agy_workspace_drawing,
    classify_stuck_screen,
    composer_box_state,
    is_hook_review_dialog,
    is_non_dialog_api_error_screen,
    known_prompt_action,
    screen_has_unsubmitted_input,
    screen_line,
    trust_keys,
    update_keys,
)


AGY_STARTUP = """Accessing workspace:

{directory}

Do you trust the contents of this project?

Antigravity CLI requires permission to read, edit, and execute files here.

> Yes, I trust this folder
  No, exit

  ↑/↓ Navigate · enter Confirm
                                         auto · Gemini 4 Neon · medium"""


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
            diag = classify_stuck_screen(screen)
            self.assertEqual(diag["kind"], "hook_review")
            self.assertIn("Hooks need review", diag["summary"])
            self.assertIn("new or changed", diag["summary"])
            self.assertIsNone(trust_keys(screen))
            self.assertIsNone(update_keys(screen))
            self.assertEqual(
                known_prompt_action(screen, allow_trust=True, trust_dir="/work/demo", agent_kind="codex"),
                (None, None),
            )
        single = CODEX_HOOK_REVIEW.replace("2 hooks are", "1 hook is")
        self.assertTrue(is_hook_review_dialog(single))
        self.assertIn("1 hook is new or changed.", classify_stuck_screen(single)["summary"])
        self.assertEqual(
            known_prompt_action(single, allow_trust=True, trust_dir="/work/demo", agent_kind="codex"),
            (None, None),
        )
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

    def test_agy_native_update_can_still_be_deferred(self) -> None:
        screen = "Update available\n> Update now\n  Skip for now\n↑/↓ Navigate · enter Confirm"
        self.assertEqual(known_prompt_action(screen), ("update", ["down", "enter"]))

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
            "Accessing workspace: /project-a/task-1\n\n"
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
        self.assertEqual(known_prompt_action(agy, allow_trust=True, trust_dir="/project-a/task-1"), ("trust", ["enter"]))
        self.assertEqual(known_prompt_action(agy_second, allow_trust=True), (None, None))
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


class ClassifyStuckScreenTests(unittest.TestCase):
    def test_normal_pm_reply_mentioning_401_429_or_dialog_words_is_unknown(self) -> None:
        prose_screens = [
            (
                "staging_401_reply",
                "● （clean-staging-a 实测 staging-a /api/* 确实开启了鉴权返回 401，仅 ext-plugin 已为空基线；"
                "已派 clean-staging-and-pack（hc:t2t1）直接按 env-cli 的鉴权方式完成 staging-a 清理并同步封装 env-clean skill。）\n"
                "────────────────────────────────────────────\n"
                "> \n"
                "────────────────────────────────────────────\n"
                "                                auto · Gemini 4 Neon · high\n",
            ),
            (
                "chinese_429_quota_rate_limit_prose",
                "● 接口压测返回 429，已加上退避重试并核查配额和限流策略。\n> \n",
            ),
            (
                "chinese_auth_prose",
                "● 已修复未登录跳转和接口鉴权失败时的提示文案。\n> \n",
            ),
            (
                "english_http_status_prose",
                "● The backend test verified 401 Unauthorized and 429 Too Many Requests under rate limit.\n> \n",
            ),
            (
                "wrapped_bare_401_and_429",
                "实测 /api/* 确实开启了鉴权返回\n"
                "401，仅 ext-plugin 为空；压测偶发\n"
                "429 状态码已加退避。\n> \n",
            ),
            (
                "prose_mentioning_trust_and_update",
                "● Checked the trust this folder prompt and noted an update available in the release notes.\n> \n",
            ),
            (
                "old_scrollback_error_above_active_tail",
                "Error: 401 Unauthorized\n"
                + "\n".join(f"normal output line {i}" for i in range(12))
                + "\n> \n",
            ),
        ]
        for name, screen in prose_screens:
            with self.subTest(case=name):
                self.assertEqual(classify_stuck_screen(screen)["kind"], "unknown")

    def test_real_cli_error_banners_and_dialogs_still_classify(self) -> None:
        cases = [
            ("quota", "Error: 429 Too Many Requests - quota exceeded for model claude-opus.\nPlease wait or switch models.\n"),
            ("quota", 'API Error: 429 {"type":"error","error":{"type":"rate_limit_error","message":"slow down"}}\n'),
            ("quota", "You've hit your limit · resets 3pm (America/New_York)\n> \n"),
            ("quota", "╭────────────────────────────╮\n│ ✖ 429 Too Many Requests    │\n╰────────────────────────────╯\n"),
            ("auth", "⎿  API Error: 401 Invalid API key · Please run /login\n"),
            ("auth", "Authentication failed: token expired. Please login again.\n"),
            ("auth", "Not logged in · Please run /login\n"),
            ("auth", "HTTP 401 Unauthorized: invalid credentials\n"),
            ("permission", "Do you want to run `rm -rf /tmp/x`?\n❯ 1. Yes\n  2. No\n"),
        ]
        for expected, screen in cases:
            with self.subTest(expected=expected, line=screen.splitlines()[0]):
                self.assertEqual(classify_stuck_screen(screen)["kind"], expected)

    def test_api_error_above_empty_double_line_composer_is_not_interactive_dialog(self) -> None:
        exact_repro = (
            "> #env_01d289835838_9ca57986\n"
            "  Can the platform knowledge base also be used as agent knowledge?\n"
            "\n"
            "  Ran 2 shell commands · 1 failed\n"
            "\n"
            ":: API Error: The response stopped arriving. The response above may be incomplete.\n"
            "\n"
            "────────────────────────────────────\n"
            "────────────────────────────────────\n"
        )
        wrapped_repro = (
            "> #env_01d289835838_9ca57986\n"
            "  Can the platform knowledge base also be\n"
            "  used as agent knowledge?\n"
            "\n"
            "  Ran 2 shell commands · 1 failed\n"
            "\n"
            ":: API Error: The response stopped\n"
            "arriving. The response above may be\n"
            "incomplete.\n"
            "\n"
            "────────────────────────────────────\n"
            "────────────────────────────────────\n"
        )
        for name, screen in (("exact", exact_repro), ("wrapped", wrapped_repro)):
            with self.subTest(case=name):
                diag = classify_stuck_screen(screen)
                self.assertEqual(diag["kind"], "api_error")
                self.assertNotIn(diag["kind"], INTERACTIVE_DIALOG_KINDS)
                self.assertNotIn(diag["kind"], BLOCKING_PROMPT_KINDS)
                self.assertIn(diag["kind"], NON_DIALOG_ERROR_KINDS)
                self.assertIn("The response stopped arriving", diag["summary"])
                self.assertIn("incomplete.", diag["summary"])
                self.assertNotIn("#env_", diag["summary"])
                self.assertIsNotNone(is_non_dialog_api_error_screen(screen))
                self.assertEqual(known_prompt_action(screen, allow_trust=True), (None, None))
                # Empty double-line composer must not scan upward into historical `> #env_...` lines.
                self.assertEqual(composer_box_state(screen), (True, ""))
                self.assertEqual(screen_has_unsubmitted_input(screen), "")

        variants = [
            ("api_error", ":: API Error: overloaded\n────\n────\n"),
            ("api_error", "API Error: 503 Service Unavailable\n────\n❯ \n────\n"),
            ("quota", ":: API Error: 429 rate limit exceeded\n────\n────\n"),
        ]
        for expected_kind, scr in variants:
            with self.subTest(variant=expected_kind, line=scr.splitlines()[0]):
                diag = classify_stuck_screen(scr)
                self.assertEqual(diag["kind"], expected_kind)
                self.assertNotIn(diag["kind"], BLOCKING_PROMPT_KINDS)
                self.assertIsNotNone(is_non_dialog_api_error_screen(scr))

        # Historical API error superseded by a newer assistant reply is no longer an active API error.
        recovered = (
            ":: API Error: The response stopped arriving. The response above may be incomplete.\n"
            "● Retried and completed the check.\n"
            "────────────────────────────────────\n"
            "────────────────────────────────────\n"
        )
        self.assertEqual(classify_stuck_screen(recovered)["kind"], "unknown")
        self.assertIsNone(is_non_dialog_api_error_screen(recovered))

        # Plain `1 failed` without an API error is never classified as an interactive dialog.
        only_failed = (
            "  Ran 2 shell commands · 1 failed\n"
            "────────────────────────────────────\n"
            "────────────────────────────────────\n"
        )
        self.assertEqual(classify_stuck_screen(only_failed)["kind"], "unknown")
        self.assertIsNone(is_non_dialog_api_error_screen(only_failed))

        # A real interactive confirmation dialog below an API error MUST still be treated as interactive.
        perm_after_err = (
            ":: API Error: The response stopped arriving.\n"
            "Do you want to proceed?\n"
            "❯ 1. Yes\n"
            "  2. No\n"
        )
        self.assertEqual(classify_stuck_screen(perm_after_err)["kind"], "permission")
        self.assertIsNone(is_non_dialog_api_error_screen(perm_after_err))

        yn_after_err = (
            ":: API Error: The response stopped arriving.\n"
            "Retry the request? [y/N]\n"
        )
        self.assertIsNone(is_non_dialog_api_error_screen(yn_after_err))

    def test_screen_excerpts_and_screen_line_strip_env_anchor_lines(self) -> None:
        raw = (
            "> #env_01d289835838_9ca57986\n"
            "❯ #env_01a256009cb1_fc677be5\n"
            "│ #env_01a25600f4a5_d9f3c022 │\n"
            "Check status #env_01a256014f92_828cf54f now\n"
            "Keep #env_short untouched\n"
            "Ran 2 shell commands · 1 failed\n"
        )
        stripped = strip_screen_env_anchors(raw)
        self.assertNotIn("01d289835838_9ca57986", stripped)
        self.assertNotIn("01a256009cb1_fc677be5", stripped)
        self.assertNotIn("01a25600f4a5_d9f3c022", stripped)
        self.assertNotIn("01a256014f92_828cf54f", stripped)
        self.assertIn("Check status now", stripped)
        self.assertIn("Keep #env_short untouched", stripped)

        excerpt = _clean_screen_excerpt(raw, width=200)
        self.assertNotIn("01d289835838_9ca57986", excerpt)
        self.assertIn("Ran 2 shell commands · 1 failed", excerpt)

        class _StubHost:
            def read(self, _term: str) -> str:
                return raw

        line = screen_line("t1", width=200, host=_StubHost())
        self.assertNotIn("01d289835838_9ca57986", line)
        self.assertIn("Check status now", line)

        hc_host = HcHost(runner=lambda *args, **kw: {"text": raw})
        hc_line = hc_host.screen_line("t1", width=200)
        self.assertNotIn("01d289835838_9ca57986", hc_line)
        self.assertIn("Check status now", hc_line)


if __name__ == "__main__":
    unittest.main()
