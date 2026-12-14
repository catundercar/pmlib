"""Regression tests for internal protocol header stripping and supervisor/deliverer input-state protection.

Covers:
1. Stripping `#env_<hex>_<hex>` anchors (leading, inline, EOL, double/triple adhesion) and glued
   `[from pm.py supervisor ...]` / `[from pm.py deliver ...]` tails (with or without newline), while
   preserving user prose, ordinary square brackets, and fenced code blocks, and filtering pure-internal text.
2. End-to-end hook / mailbox consumption / conversation / session view / Discord mirror sanitization.
3. Root-cause input-state guards: clearing TUI auto-refilled drafts after zero-output `Esc` interrupts or
   API failures (Claude/Codex `ctrl+c` with cooldown; Agy/Pi/stateless `ctrl+e`/`ctrl+u`), preserving genuine
   human drafts (`waiting_draft`), and nudging unconsumed `typed` prompts instead of gluing envelopes.
"""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

TESTS_DIR = Path(__file__).resolve().parent
SCRIPTS_DIR = TESTS_DIR.parent / "src"
for _p in (str(SCRIPTS_DIR), str(TESTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fakes import FakeClock, FakeHc, FakeProcs, make_ctx  # noqa: E402
from pmlib import hooks  # noqa: E402
from pmlib.caller import Caller  # noqa: E402
from pmlib.discord import DiscordMirror  # noqa: E402
from pmlib.events.deliver import is_bare_hc_notice, prompt_kind, split_piggyback_batch  # noqa: E402
from pmlib.events.supervisor import EndpointDriver, ProjectSupervisor, _composer_clear_keys  # noqa: E402
from pmlib.home import project_slug  # noqa: E402
from pmlib.messaging.address import Endpoint, LogicalAddress  # noqa: E402
from pmlib.messaging.envelope import (  # noqa: E402
    P1_USER,
    P2_RESUME,
    Envelope,
    new_env_id,
    split_trailing_internal_block,
    strip_env_anchors,
    strip_internal_protocol,
)
from pmlib.messaging.principal import Principal  # noqa: E402
from pmlib.messaging.router import EndpointSnapshot, Router, RoutingSnapshot  # noqa: E402
from pmlib.messaging.transport import DeliverOutcome, InterruptOutcome  # noqa: E402
from pmlib.messaging.transports.fake import FakeTransport  # noqa: E402
from pmlib.project.conversation import Conversation  # noqa: E402
from pmlib.project.readmodel import Projects  # noqa: E402
from pmlib.project.turn_state import TurnTracker  # noqa: E402
from pmlib.terminals.screen import composer_input_text, screen_has_unsubmitted_input  # noqa: E402
from pmlib.views.project import _sanitize_transcript_items  # noqa: E402
from test_recovery_ladders import FakePmAgentHarness  # noqa: E402


class ProtocolStripUnitTests(unittest.TestCase):
    """Pure stripping and classification tests for `#env_` and `[from pm.py ...]` leaks."""

    def test_strips_leading_and_inline_double_and_triple_env_adhesion(self) -> None:
        raw_double = (
            "#env_01a256009cb1_fc677be5\n"
            " 【release-check 是否合入并部署】合进去后推送并部署#env_01a25600f4a5_d9f3c022\n"
            "错了，不合。"
        )
        expected = "【release-check 是否合入并部署】合进去后推送并部署\n错了，不合。"
        self.assertEqual(strip_env_anchors(raw_double), expected)
        self.assertEqual(strip_internal_protocol(raw_double), expected)
        self.assertEqual(prompt_kind(raw_double), ("user", "", expected))

        raw_triple = (
            "#env_01a256009cb1_fc677be5\n"
            "第一句#env_01a25600f4a5_d9f3c022\n"
            "第二句#env_01a256014f92_828cf54f\n"
            "第三句"
        )
        self.assertEqual(strip_internal_protocol(raw_triple), "第一句\n第二句\n第三句")
        self.assertEqual(prompt_kind(raw_triple), ("user", "", "第一句\n第二句\n第三句"))

        # Inline with spaces collapses cleanly to a single space; EOL anchor leaves clean line.
        self.assertEqual(strip_env_anchors("hello #env_01a25600f4a5_d9f3c022 world"), "hello world")
        self.assertEqual(strip_env_anchors("检查一下#env_01a25600f4a5_d9f3c022"), "检查一下")

    def test_strips_glued_no_newline_supervisor_and_deliver_tails_preserving_user_body(self) -> None:
        glued_sup = (
            "#env_01a255fb9596_5fcdf347\n"
            "本地的pull下，push到远端，加上远端的功能和本地的一起部署最新的"
            "[from pm.py supervisor #env_01a255fdb2ef_b85bcce9] The previous turn was interrupted "
            "before replying (reason: terminal screen stopped updating). The user's message has not "
            'been answered yet: "本地的pull下，push到远端". First run `pm.py status`.'
        )
        expected_body = "本地的pull下，push到远端，加上远端的功能和本地的一起部署最新的"
        self.assertEqual(strip_internal_protocol(glued_sup), expected_body)
        self.assertEqual(prompt_kind(glued_sup), ("user", "", expected_body))

        glued_dlv = (
            "先修这个构建问题"
            "[from pm.py deliver] 1 event(s) (10-40) #env_01a25600f4a5_d9f3c022\n"
            "1. [worker hc:t9] #1 fix: review"
        )
        self.assertEqual(strip_internal_protocol(glued_dlv), "先修这个构建问题")
        self.assertEqual(prompt_kind(glued_dlv), ("user", "", "先修这个构建问题"))
        primary, tail = split_piggyback_batch(glued_dlv)
        self.assertEqual(primary, "先修这个构建问题")
        self.assertTrue(tail.startswith("[from pm.py deliver] 1 event(s) (10-40)"))

        # Glued deliver with env_id inside bracket header.
        glued_dlv_bracket = "请核对变更[from pm.py deliver #env_01a25600f4a5_d9f3c022] 1 event(s) (20-80)\n1. ok"
        self.assertEqual(strip_internal_protocol(glued_dlv_bracket), "请核对变更")

    def test_preserves_ordinary_brackets_literal_mentions_and_fenced_code_blocks(self) -> None:
        ordinary = "[TODO] 检查 [feature-flag] 的 arr[0] 和 [from alice] 以及 [Image #1] 与 #env_short #env_12345678_zzzzzz"
        self.assertEqual(strip_internal_protocol(ordinary), ordinary)
        self.assertEqual(prompt_kind(ordinary), ("user", "", ordinary))

        # Literal prose discussing `[from pm.py supervisor]` or `[from pm.py deliver]` without a real `#env_` anchor
        # must NEVER truncate trailing text.
        literal_sup = "为什么会出现 [from pm.py supervisor] 这种东西？另外帮我看下构建日志"
        self.assertEqual(split_trailing_internal_block(literal_sup), (literal_sup, "", ""))
        self.assertEqual(strip_internal_protocol(literal_sup), literal_sup)
        self.assertEqual(prompt_kind(literal_sup), ("user", "", literal_sup))

        literal_dlv = "请问 [from pm.py deliver] 是什么触发的？后面还有一段问题"
        self.assertEqual(split_trailing_internal_block(literal_dlv), (literal_dlv, "", ""))
        self.assertEqual(strip_internal_protocol(literal_dlv), literal_dlv)
        self.assertEqual(prompt_kind(literal_dlv), ("user", "", literal_dlv))

        # Literal `[from pm.py deliver]` on line 1 must not match an unrelated `#env_` on line 2.
        cross_line = "为什么会出现 [from pm.py deliver] 前缀？\n#env_01a25600f4a5_d9f3c022\n另外看下这段"
        self.assertEqual(split_trailing_internal_block(cross_line), (cross_line, "", ""))
        self.assertEqual(strip_internal_protocol(cross_line), "为什么会出现 [from pm.py deliver] 前缀？\n另外看下这段")

        fenced = (
            "请看这段日志：\n"
            "```\n"
            "#env_01a256009cb1_fc677be5\n"
            "[from pm.py supervisor #env_01a255fdb2ef_b85bcce9] example\n"
            "```"
        )
        self.assertEqual(strip_internal_protocol(fenced), fenced)
        self.assertEqual(split_trailing_internal_block(fenced), (fenced, "", ""))

    def test_pure_internal_messages_strip_empty_and_filter_as_system(self) -> None:
        pure_sup = "[from pm.py supervisor #env_01a255fdb2ef_b85bcce9] The previous turn was interrupted."
        self.assertEqual(strip_internal_protocol(pure_sup), "")
        self.assertEqual(prompt_kind(pure_sup)[0], "supervisor")

        anchored_sup = "#env_01a255fb9596_5fcdf347\n" + pure_sup
        self.assertEqual(strip_internal_protocol(anchored_sup), "")
        self.assertEqual(prompt_kind(anchored_sup)[0], "supervisor")

        pure_dlv = "[from pm.py deliver] 1 event(s) (0-50) #env_01a25600f4a5_d9f3c022\n1. done"
        self.assertEqual(strip_internal_protocol(pure_dlv), "")
        self.assertEqual(prompt_kind(pure_dlv)[0], "batch")

        bare_anchor = "#env_01a256009cb1_fc677be5\n   "
        self.assertEqual(strip_internal_protocol(bare_anchor), "")
        self.assertEqual(prompt_kind(bare_anchor), ("other", "", ""))

        double_bare = "#env_01a256009cb1_fc677be5\n#env_01a25600f4a5_d9f3c022"
        self.assertEqual(strip_internal_protocol(double_bare), "")
        self.assertEqual(prompt_kind(double_bare), ("other", "", ""))

    def test_leading_wrapper_stripping_for_transcript_views(self) -> None:
        self.assertEqual(
            strip_internal_protocol("[from pm.py cmd #env_01a227a31fd7_d72af66f] 你好 [保留]", strip_leading_wrapper=True),
            "你好 [保留]",
        )
        self.assertEqual(
            strip_internal_protocol("[from pm.py cmd\n#env_01a227b0f9b5_7d38b588] 继续", strip_leading_wrapper=True),
            "继续",
        )
        sanitized = _sanitize_transcript_items([
            {"type": "user", "text": "[from pm.py cmd #env_01a227a31fd7_d72af66f] 查一下 [cfg]"},
            {"type": "user", "text": "[from pm.py supervisor #env_01a255fdb2ef_b85bcce9] Continue"},
            {"type": "user", "text": "#env_01a256009cb1_fc677be5\n第一句#env_01a25600f4a5_d9f3c022\n第二句"},
            {"type": "text", "text": "好的"},
        ])
        self.assertEqual(
            [(it["type"], it["text"]) for it in sanitized],
            [
                ("user", "查一下 [cfg]"),
                ("user", "第一句\n第二句"),
                ("text", "好的"),
            ],
        )

    def test_bare_hc_notifications_filtered_as_other_without_catching_user_prose_or_peer_sends(self) -> None:
        # Bare <hc>...</hc> notifications injected by herdr-core (single, multi-line, multi-block, wrapped)
        bare_cases = [
            "<hc>t17m exited (exit 0). Read: hc read t17m</hc>",
            "  <hc>t17m exited (signal 9). Read: hc read t17m</hc>\n",
            "<HC>t17m exited (exit 0). Read: hc read t17m</HC>",
            "<hc>\nt17m is blocked.\nRead: hc read t17m\n</hc>",
            '<hc type="exit">t17m exited (exit 0). Read: hc read t17m</hc>',
            "<hc>t17m exited with from=foo</hc>",
            "<hc>t17m exited (exit 0). Read: hc read t17m</hc>\n<hc>t18n exited (exit 1). Read: hc read t18n</hc>",
        ]
        for raw in bare_cases:
            self.assertTrue(is_bare_hc_notice(raw), f"expected bare hc notice: {raw!r}")
            self.assertEqual(prompt_kind(raw), ("other", "", ""), f"expected other for: {raw!r}")

        # Wrapped in <pasted_content> or preceded by occupation hint or #env_ anchor
        wrapped_pasted = '<pasted_content id="1">\n<hc>t17m exited (exit 0). Read: hc read t17m</hc>\n</pasted_content id="1">'
        self.assertEqual(prompt_kind(wrapped_pasted), ("other", "", ""))
        wrapped_hint = "〔占用提示〕当前空闲\n<hc>t17m exited (exit 0). Read: hc read t17m</hc>"
        self.assertEqual(prompt_kind(wrapped_hint), ("other", "", ""))
        wrapped_env = "#env_01a256009cb1_fc677be5\n<hc>t17m exited (exit 0). Read: hc read t17m</hc>"
        self.assertEqual(prompt_kind(wrapped_env), ("other", "", ""))

        # Peer sends carrying `from="..."` (with or without extra attributes like `reach="..."`) remain `agent`/`batch`
        peer_plain = '<hc from="t3">worker ping</hc>'
        self.assertFalse(is_bare_hc_notice(peer_plain))
        self.assertEqual(prompt_kind(peer_plain), ("agent", "hc:t3", "worker ping"))
        peer_reach = '<hc from="t3 lead" reach="hc send t3 when done or stuck">Review src/x.py</hc>'
        self.assertFalse(is_bare_hc_notice(peer_reach))
        self.assertEqual(prompt_kind(peer_reach), ("agent", "hc:t3 lead", "Review src/x.py"))
        peer_batch = '<hc from="t3">[from pm.py deliver] 1 event(s) (0-40)\n1. done</hc>'
        self.assertEqual(prompt_kind(peer_batch)[0], "batch")

        # Normal user sentences mentioning `<hc>` (middle, start, unclosed, trailing prose, interleaved) MUST stay `user`
        user_cases = [
            "为什么 <hc>t17m exited (exit 0). Read: hc read t17m</hc> 会出现在对话气泡里？",
            "<hc> 标签为什么会泄露到用户气泡里？",
            "<hc>t17m exited (exit 0). Read: hc read t17m</hc> 这条通知怎么出现在对话里了？",
            "<hc>foo</hc> 为什么变成了 <hc>bar</hc>",
            "<hc>a</hc> 和 <hc>b</hc> 都需要检查",
            "帮我修一下 <hc>...</hc> 过滤逻辑",
            "<hc>",
            "<hc-custom>hello</hc-custom>",
            '<hc from="t3">worker ping</hc> 这条消息是怎么触发的？',
        ]
        for sentence in user_cases:
            self.assertFalse(is_bare_hc_notice(sentence), f"must not misclassify user sentence: {sentence!r}")
            self.assertEqual(prompt_kind(sentence), ("user", "", sentence), f"expected user for: {sentence!r}")


class HookAndPresentationLeakTests(unittest.TestCase):
    """End-to-end hook, mailbox, conversation read-model, and Discord mirror leak protection."""

    def _setup_project(self, tmp: str):
        root = Path(tmp)
        repo = root / "demo"
        repo.mkdir()
        clock = FakeClock("2026-12-08 10:00:00")
        hc = FakeHc(
            terminals={
                "t7": {
                    "address": "t7",
                    "state": "live",
                    "status": {"state": "idle", "ms": int(clock.time() * 1000)},
                    "turn": 1,
                    "foreground": {"pid": 4100, "argv": ["claude"]},
                    "labels": {"pm": "demo", "pm.seat": "1"},
                },
            },
            clock=clock,
        )
        ctx = make_ctx(root / "ledger", pane="hc:t7", hc=hc, clock=clock, config={"lang": "zh"})
        ctx.caller = Caller(ctx)
        slug = project_slug(repo)
        ep = Endpoint(runtime="hc", machine=None, terminal="t7", fg_pid=4100, epoch=1, agent_kind="claude")
        ctx.store.change_registration(slug, lambda _c: {
            "name": f"pm-{slug}",
            "project": "demo",
            "repo": str(repo),
            "pane": "hc:t7",
            "terminal": "t7",
            "runtime": "hc",
            "seat": True,
            "agent": "claude",
            "epoch": 1,
            "endpoint": ep.to_dict(),
        })
        tracker = TurnTracker(ctx, repo)
        return ctx, repo, slug, clock, tracker

    def _run_prompt_hook(self, ctx, repo: Path, prompt: str) -> None:
        payload = json.dumps({
            "hook_event_name": "UserPromptSubmit",
            "session_id": "sess-1",
            "cwd": str(repo),
            "prompt": prompt,
        })
        with mock.patch.object(sys, "stdin", io.StringIO(payload)), contextlib.redirect_stdout(io.StringIO()):
            hooks.cmd_hook_turn(None, ctx=ctx)

    def test_hook_consumes_triple_glued_user_envelopes_without_duplicate_dirty_bubble(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ctx, repo, _slug, clock, tracker = self._setup_project(tmp)
            now_ms = int(clock.time() * 1000)
            s1 = tracker.send_user_message(msg_id="m1", text="合进去后推送并部署")
            s2 = tracker.send_user_message(msg_id="m2", text="错了，不合。")
            s3 = tracker.send_user_message(msg_id="m3", text="继续")
            for s in (s1, s2, s3):
                tracker.pm_mailbox.transition(s["env_id"], "typed", now_ms=now_ms)
            # Mark s1 and s2 already consumed (as happened after zero-output API failures) and s3 typed.
            tracker.pm_mailbox.transition(s1["env_id"], "consumed", turn_id="seq:1", now_ms=now_ms)
            tracker.pm_mailbox.transition(s2["env_id"], "consumed", turn_id="seq:2", now_ms=now_ms)

            glued = (
                f"#{s1['env_id']}\n 合进去后推送并部署#{s2['env_id']}\n"
                f"错了，不合。#{s3['env_id']}\n继续"
            )
            self._run_prompt_hook(ctx, repo, glued)

            self.assertEqual(tracker.pm_mailbox.get(s3["env_id"]).state, "consumed")
            user_rows = [e["text"] for e in Conversation(ctx, repo).events() if e.get("type") == "user"]
            self.assertEqual(user_rows, ["合进去后推送并部署", "错了，不合。", "继续"])

    def test_hook_consumes_glued_user_plus_supervisor_without_leaking_bubble(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ctx, repo, slug, clock, tracker = self._setup_project(tmp)
            now_ms = int(clock.time() * 1000)
            u_sent = tracker.send_user_message(msg_id="u1", text="部署最新版本")
            tracker.pm_mailbox.transition(u_sent["env_id"], "typed", now_ms=now_ms)
            tracker.pm_mailbox.transition(u_sent["env_id"], "consumed", turn_id="seq:1", now_ms=now_ms)

            sup_env = Envelope(
                env_id=new_env_id(now_ms + 500),
                idempotency_key="resume:inc1:2",
                schema_version=1,
                created_ms=now_ms + 500,
                kind="cmd.resume_turn",
                sender=Principal.supervisor(slug),
                recipient=LogicalAddress.pm(slug),
                project=slug,
                cause={"kind": "recovery", "original_cause": "user", "msg_ids": ["u1"]},
                priority=P2_RESUME,
                body={"text": "[from pm.py supervisor] The previous turn was interrupted."},
                require_reply=True,
            )
            tracker.pm_mailbox.enqueue(sup_env, initial_state="typed", now_ms=now_ms + 500)

            glued = (
                f"#{u_sent['env_id']}\n"
                f"部署最新版本[from pm.py supervisor #{sup_env.env_id}] "
                "The previous turn was interrupted before replying."
            )
            self._run_prompt_hook(ctx, repo, glued)

            self.assertEqual(tracker.pm_mailbox.get(sup_env.env_id).state, "consumed")
            user_rows = [e["text"] for e in Conversation(ctx, repo).events() if e.get("type") == "user"]
            self.assertEqual(user_rows, ["部署最新版本"])

    def test_hook_readmodel_tail_and_transcript_filter_bare_hc_without_dropping_user_mentions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ctx, repo, slug, _clock, tracker = self._setup_project(tmp)

            # 1) UserPromptSubmit hook ignores bare <hc>...</hc> exit notifications completely
            bare_exit = "<hc>t17m exited (exit 0). Read: hc read t17m</hc>"
            self._run_prompt_hook(ctx, repo, bare_exit)
            self.assertEqual([e for e in Conversation(ctx, repo).events() if e.get("type") == "user"], [])
            self.assertEqual(int(tracker.read().get("turn_seq") or 0), 0)

            # 2) UserPromptSubmit hook preserves normal user messages mentioning <hc>
            user_prose = "为什么 <hc>t17m exited (exit 0). Read: hc read t17m</hc> 会出现在对话里？"
            self._run_prompt_hook(ctx, repo, user_prose)
            self.assertEqual(
                [e["text"] for e in Conversation(ctx, repo).events() if e.get("type") == "user"],
                [user_prose],
            )
            self.assertEqual(int(tracker.read().get("turn_seq") or 0), 1)

            # 3) Historical leaked bare <hc>...</hc> rows in conversation.jsonl are filtered by readmodel & tail
            conv = Conversation(ctx, repo)
            conv.record("pm", text="已排查。")
            conv.record("user", text=bare_exit)
            conv.record("user", text="#env_01a256009cb1_fc677be5\n" + bare_exit)
            conv.record("user", text="<hc> 标签过滤什么时候生效？")

            proj_events = Projects(ctx.store).events(slug)["events"]
            self.assertEqual(
                [e["text"] for e in proj_events if e.get("type") == "user"],
                [user_prose, "<hc> 标签过滤什么时候生效？"],
            )
            self.assertEqual(
                conv.tail(turns=6),
                [
                    {"user": user_prose, "pm": "已排查。"},
                    {"user": "<hc> 标签过滤什么时候生效？", "pm": ""},
                ],
            )

            # 4) Transcript sanitizer filters bare <hc>...</hc> while preserving peer <hc from=...> & user prose
            sanitized = _sanitize_transcript_items([
                {"type": "user", "text": bare_exit},
                {"type": "user", "text": '<hc from="t3">Please check tests</hc>'},
                {"type": "user", "text": "<hc> 标签为什么会泄露？"},
                {"type": "text", "text": "收到"},
            ])
            self.assertEqual(
                [(it["type"], it["text"]) for it in sanitized],
                [
                    ("user", '<hc from="t3">Please check tests</hc>'),
                    ("user", "<hc> 标签为什么会泄露？"),
                    ("text", "收到"),
                ],
            )

    def test_readmodel_conversation_tail_and_discord_mirror_strip_historical_leaks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ctx, repo, slug, _clock, _tracker = self._setup_project(tmp)
            conv = Conversation(ctx, repo)
            conv.record(
                "user",
                text=(
                    "#env_01a255fb9596_5fcdf347\n"
                    "拉取远端更新[from pm.py supervisor #env_01a255fdb2ef_b85bcce9] The previous turn was interrupted."
                ),
            )
            conv.record("pm", text="已处理。")
            conv.record(
                "user",
                text="#env_01a256009cb1_fc677be5\n第一句#env_01a25600f4a5_d9f3c022\n第二句",
            )
            conv.record("user", text="[from pm.py supervisor #env_01a255fdb2ef_b85bcce9] pure internal")
            conv.record("user", text="#env_01a256009cb1_fc677be5")
            conv.record("user", text="保留 [TODO] 方括号")

            ev_out = Projects(ctx.store).events(slug, limit=50)
            user_texts = [e["text"] for e in ev_out["events"] if e.get("type") == "user"]
            self.assertEqual(user_texts, ["拉取远端更新", "第一句\n第二句", "保留 [TODO] 方括号"])

            tail = conv.tail(turns=6)
            self.assertEqual(tail[0]["user"], "拉取远端更新")
            self.assertEqual(tail[1]["user"], "第一句\n第二句\n保留 [TODO] 方括号")

            posted: list[str] = []
            ctx.home.config.write_text(json.dumps({"discord": True}), encoding="utf-8")
            mirror = DiscordMirror(ctx, api_fn=lambda _m, _p, body: posted.append(body["content"]) or {"id": "1"})
            rec = {"name": f"pm-{slug}", "discord": {"channel_id": "123456"}}
            mirror.mirror(rec, "**你**\n#env_01a256009cb1_fc677be5\n正文[from pm.py supervisor #env_01a255fdb2ef_b85bcce9] oops")
            mirror.mirror(rec, "**你**\n[from pm.py supervisor #env_01a255fdb2ef_b85bcce9] pure internal")
            self.assertEqual(posted, ["**你**\n正文"])


class ContinueTurnAndDeliveryInputProtectionTests(unittest.TestCase):
    """Tests for composer draft detection, stale refill clearing, and human draft preservation."""

    def test_screen_input_detector_distinguishes_composer_draft_from_scrollback_and_placeholders(self) -> None:
        # Scrollback `#env_...` above an empty bottom prompt is NOT an unsubmitted draft.
        scrollback = (
            "#env_01a255fb9596_5fcdf347\n"
            "本地的pull下\n"
            "● Done.\n"
            "────────────────────────\n"
            "❯ \n"
            "────────────────────────\n"
            "? for shortcuts\n"
        )
        self.assertEqual(composer_input_text(scrollback), "")
        self.assertEqual(screen_has_unsubmitted_input(scrollback, env_ids=["env_01a255fb9596_5fcdf347"]), "")

        # Active auto-refilled `#env_...` sitting in the bottom composer IS detected.
        refilled = (
            "● Interrupted\n"
            "────────────────────────\n"
            "❯ #env_01a255fb9596_5fcdf347\n"
            "本地的pull下，push到远端\n"
            "────────────────────────\n"
            "? for shortcuts\n"
        )
        self.assertIn("#env_01a255fb9596_5fcdf347", composer_input_text(refilled))
        self.assertEqual(screen_has_unsubmitted_input(refilled), "env_anchor")

        # Empty placeholders and menu options are ignored.
        self.assertEqual(screen_has_unsubmitted_input("› Ask Codex\n? for shortcuts"), "")
        self.assertEqual(screen_has_unsubmitted_input("❯ Try \"fix lint\""), "")
        self.assertEqual(screen_has_unsubmitted_input("Update available!\n1. Update\n❯ 2. Skip\n"), "")
        self.assertEqual(screen_has_unsubmitted_input("Thinking spinner frame 3..."), "")

        # Arbitrary human-typed text in bottom composer is detected as `input_text`.
        self.assertEqual(screen_has_unsubmitted_input("❯ 正在手打一段草稿"), "input_text")

    def test_empty_composer_with_custom_claude_statusline_and_codex_placeholders_never_triggers_waiting_draft(self) -> None:
        # 1. Claude Code empty composer with custom statusLine (both middle-dot and arbitrary custom text) below divider.
        claude_custom_status = (
            "#env_01a255fb9596_5fcdf347\n"
            "上一轮已完成的消息\n"
            "● Done.\n"
            "────────────────────────────────────────\n"
            "❯ \n"
            "────────────────────────────────────────\n"
            "Opus 5.5 · repo · main\n"
        )
        self.assertEqual(composer_input_text(claude_custom_status), "")
        self.assertEqual(screen_has_unsubmitted_input(claude_custom_status, env_ids=["env_01a255fb9596_5fcdf347"]), "")

        claude_arbitrary_status = (
            "────────────────────────────────────────\n"
            "❯ \n"
            "────────────────────────────────────────\n"
            "custom-branch-indicator [clean]\n"
        )
        self.assertEqual(composer_input_text(claude_arbitrary_status), "")
        self.assertEqual(screen_has_unsubmitted_input(claude_arbitrary_status), "")

        # 2. Codex empty composer with `Ask a follow-up question` placeholder and status bar (bordered & unbordered).
        codex_followup_unbordered = (
            "• Completed the check.\n"
            "\n"
            "› Ask a follow-up question\n"
            "\n"
            "  gpt-5.4 · 95% left · ~/repo\n"
        )
        self.assertEqual(composer_input_text(codex_followup_unbordered), "")
        self.assertEqual(screen_has_unsubmitted_input(codex_followup_unbordered), "")

        codex_empty_unbordered_custom_footer = (
            "• Ready.\n"
            "› \n"
            "\n"
            "  custom footer line without dots\n"
        )
        self.assertEqual(composer_input_text(codex_empty_unbordered_custom_footer), "")
        self.assertEqual(screen_has_unsubmitted_input(codex_empty_unbordered_custom_footer), "")

        # 3. Active refilled `#env_` inside the bordered box stops cleanly at the bottom divider (excludes statusLine).
        claude_refilled_with_status = (
            "────────────────────────────────────────\n"
            "❯ #env_01a255fb9596_5fcdf347\n"
            "本地的pull下并部署\n"
            "────────────────────────────────────────\n"
            "Opus 5.5 · repo · main\n"
        )
        extracted = composer_input_text(claude_refilled_with_status)
        self.assertEqual(extracted, "#env_01a255fb9596_5fcdf347\n本地的pull下并部署")
        self.assertNotIn("Opus 5.5", extracted)
        self.assertEqual(screen_has_unsubmitted_input(claude_refilled_with_status), "env_anchor")

        # 4. End-to-end: W2 recovery on an empty Claude composer with custom statusLine must NOT stall in
        #    `waiting_draft` and must NOT send spurious `ctrl+c` even after a zero-output error!
        with tempfile.TemporaryDirectory() as tmp:
            h = FakePmAgentHarness(Path(tmp))
            env_id = h.send_user_message("执行发布检查", msg_id="u_statusline")
            h.pump_delivery()
            h.supervisor.tracker.pm_mailbox.transition(env_id, "consumed", turn_id="seq:1", clear_intent=True)
            h.supervisor.tracker.append_observation(
                {"src": "hook", "kind": "hook_prompt", "t": h.now_ms(), "cause": "user", "msg_ids": ["u_statusline"]},
                reduce_now=True,
            )
            h.set_terminal(agent_status="error", screen=claude_custom_status)
            h.tick_supervisor(2.0, screen=claude_custom_status)

            h.set_terminal(agent_status="idle", screen=claude_custom_status, has_draft=False)
            st_after, _ = h.tick_supervisor(21.0, screen=claude_custom_status)
            self.assertNotEqual((st_after.get("incident") or {}).get("step_name"), "waiting_draft")
            h.pump_delivery()
            self.assertEqual(h.transport.unblocks, [])
            resumes = [d for d in h.transport.deliveries if "[from pm.py supervisor" in d["text"]]
            self.assertEqual(len(resumes), 1)

        # 5. End-to-end: Codex empty `Ask a follow-up question` placeholder also delivers `continue_turn` cleanly
        #    without `waiting_draft` or spurious `ctrl+c`.
        with tempfile.TemporaryDirectory() as tmp2:
            h2 = FakePmAgentHarness(Path(tmp2))
            h2.ep = Endpoint(runtime="hc", machine=None, terminal="t7", fg_pid=4100, epoch=1, agent_kind="codex")
            h2.reg = {**h2.reg, "agent": "codex", "endpoint": h2.ep.to_dict()}
            h2.ctx.store.change_registration(h2.slug, lambda _c: dict(h2.reg))
            env_id2 = h2.send_user_message("检查构建", msg_id="u_codex_ph")
            h2.pump_delivery()
            h2.supervisor.tracker.pm_mailbox.transition(env_id2, "consumed", turn_id="seq:1", clear_intent=True)
            h2.supervisor.tracker.append_observation(
                {"src": "hook", "kind": "hook_prompt", "t": h2.now_ms(), "cause": "user", "msg_ids": ["u_codex_ph"]},
                reduce_now=True,
            )
            h2.set_terminal(agent_status="error", screen=codex_followup_unbordered)
            h2.tick_supervisor(2.0, screen=codex_followup_unbordered)

            h2.set_terminal(agent_status="idle", screen=codex_followup_unbordered, has_draft=False)
            st_after2, _ = h2.tick_supervisor(21.0, screen=codex_followup_unbordered)
            self.assertNotEqual((st_after2.get("incident") or {}).get("step_name"), "waiting_draft")
            h2.pump_delivery()
            self.assertEqual(h2.transport.unblocks, [])
            resumes2 = [d for d in h2.transport.deliveries if "[from pm.py supervisor" in d["text"]]
            self.assertEqual(len(resumes2), 1)

    def test_composer_clear_keys_safe_per_agent_kind(self) -> None:
        ep_claude = Endpoint(runtime="hc", terminal="t7", agent_kind="claude")
        ep_codex = Endpoint(runtime="hc", terminal="t8", agent_kind="codex")
        ep_agy = Endpoint(runtime="hc", terminal="t9", agent_kind="agy")
        ep_pi = Endpoint(runtime="hc", terminal="t10", agent_kind="pi")
        idle_reported = {"state": "live", "status": {"state": "idle"}, "reported": True}
        stateless = {"state": "live", "status": None, "reported": False}

        self.assertEqual(_composer_clear_keys(ep_claude, idle_reported), ("ctrl+c",))
        self.assertEqual(_composer_clear_keys(ep_codex, idle_reported), ("ctrl+c",))
        self.assertEqual(_composer_clear_keys(ep_claude, stateless), ("ctrl+e", "ctrl+u"))
        self.assertEqual(_composer_clear_keys(ep_agy, idle_reported), ("ctrl+e", "ctrl+u"))
        self.assertEqual(_composer_clear_keys(ep_pi, idle_reported), ("ctrl+e", "ctrl+u"))

    def test_w5_esc_refill_clears_stale_composer_before_continue_turn_without_double_ctrl_c(self) -> None:
        """W5 Esc interrupt repro: consumed user prompt gets auto-refilled by TUI after Esc interrupt;
        EndpointDriver clears the stale refill once (`ctrl+c`) right before typing `cmd.resume_turn`."""
        with tempfile.TemporaryDirectory() as tmp:
            h = FakePmAgentHarness(Path(tmp))
            env_id = h.send_user_message("本地的pull下并部署", msg_id="u_w5")
            h.pump_delivery()
            # Hook confirms consumption of `env_id` (`state == "consumed"`), turn enters generating with 0 steps.
            h.supervisor.tracker.pm_mailbox.transition(env_id, "consumed", turn_id="seq:1", clear_intent=True)
            h.supervisor.tracker.append_observation(
                {"src": "hook", "kind": "hook_prompt", "t": h.now_ms(), "cause": "user", "msg_ids": ["u_w5"]},
                reduce_now=True,
            )
            h.set_terminal(agent_status="working", screen="Generating... (frozen)")
            h.transport.configure(h.ep, next_interrupt=InterruptOutcome(status="stopped", key_sent="Escape", detail="stopped"))

            # Freeze screen for >= 45s -> W5 opens -> classify_screen -> interrupt_turn(Esc) stops turn.
            for _ in range(14):
                h.tick_supervisor(5.0, screen="Generating... (frozen)")
                if h.transport.interrupts:
                    break
            self.assertEqual(len(h.transport.interrupts), 1)

            # Claude Code auto-refills the interrupted `#env_...` prompt back into the idle composer!
            refilled_screen = f"❯ #{env_id}\n本地的pull下并部署\n? for shortcuts"
            h.set_terminal(agent_status="idle", turn=2, screen=refilled_screen, has_draft=False)
            h.tick_supervisor(1.0, screen=refilled_screen)

            # `continue_turn` enqueued `cmd.resume_turn`; now `EndpointDriver` clears the stale refill ONCE before typing.
            h.pump_delivery()
            clear_calls = [keys for _uid, keys in h.transport.unblocks if keys == ("ctrl+c",)]
            self.assertEqual(len(clear_calls), 1, h.transport.unblocks)
            resumes = [d["text"] for d in h.transport.deliveries if "[from pm.py supervisor" in d["text"]]
            self.assertEqual(len(resumes), 1)

    def test_zero_output_failure_clears_refilled_msg_a_before_typing_msg_b(self) -> None:
        """Zero-output failure repro: Message A fails with 0 steps -> TUI refills Message A into composer ->
        User sends Message B ('错了，不合。') -> EndpointDriver clears Message A (`ctrl+c`), never submits A,
        and types Message B into a clean composer."""
        with tempfile.TemporaryDirectory() as tmp:
            h = FakePmAgentHarness(Path(tmp))
            env_a = h.send_user_message("合进去后推送并部署", msg_id="u_a")
            h.pump_delivery()
            h.supervisor.tracker.pm_mailbox.transition(env_a, "consumed", turn_id="seq:1", clear_intent=True)
            h.supervisor.tracker.append_observation(
                {"src": "hook", "kind": "hook_prompt", "t": h.now_ms(), "cause": "user", "msg_ids": ["u_a"]},
                reduce_now=True,
            )
            h.set_terminal(agent_status="working", screen="Working...")
            h.tick_supervisor(2.0, screen="Working...")

            # Upstream API fails with 0 assistant steps -> terminal returns to `idle` and refills Message A.
            refilled_a = f"❯ #{env_a}\n合进去后推送并部署\n? for shortcuts"
            h.set_terminal(agent_status="idle", turn=2, screen=refilled_a, has_draft=False)
            h.tick_supervisor(2.0, screen=refilled_a)
            self.assertEqual(h.supervisor.tracker.read()["last_turn"]["outcome"], "silent")
            self.assertEqual(h.supervisor.tracker.read()["last_turn"]["steps"], 0)

            # User changes their mind and sends Message B!
            h.send_user_message("错了，不合。", msg_id="u_b")
            h.pump_delivery()

            # Must have sent `ctrl+c` to clear Message A (NEVER `enter` to re-submit A!), then typed Message B.
            self.assertIn((h.ep.uid, ("ctrl+c",)), h.transport.unblocks)
            self.assertNotIn((h.ep.uid, ("enter",)), h.transport.unblocks)
            self.assertTrue(any("错了，不合。" in d["text"] for d in h.transport.deliveries))

    def test_continue_turn_preserves_human_draft_and_router_holds_resume_on_draft(self) -> None:
        router = Router()
        ep = Endpoint(runtime="hc", terminal="t7", agent_kind="claude")
        resume_env = Envelope(
            env_id=new_env_id(1000),
            idempotency_key="resume:inc:0",
            schema_version=1,
            created_ms=1000,
            kind="cmd.resume_turn",
            sender=Principal.supervisor("proj"),
            recipient=LogicalAddress.pm("proj"),
            project="proj",
            cause={"kind": "recovery"},
            priority=P2_RESUME,
            body={"text": "[from pm.py supervisor] continue"},
            require_reply=True,
        )
        snap = RoutingSnapshot(
            project="proj",
            now_ms=1000,
            endpoints={"pm://proj": ep},
            endpoint_states={"pm://proj": EndpointSnapshot(endpoint=ep, agent_state="idle", has_draft=True)},
        )
        dec = router.route(resume_env, snap)
        self.assertEqual(dec.action, "hold")
        self.assertEqual(dec.hold_reason, "waiting_draft")

        # End-to-end: human draft in terminal defers `continue_turn` in `waiting_draft`, never clears or pastes onto it.
        with tempfile.TemporaryDirectory() as tmp:
            h = FakePmAgentHarness(Path(tmp))
            env_id = h.send_user_message("检查状态", msg_id="u_draft")
            h.pump_delivery()
            h.supervisor.tracker.pm_mailbox.transition(env_id, "consumed", turn_id="seq:1", clear_intent=True)
            h.supervisor.tracker.append_observation(
                {"src": "hook", "kind": "hook_prompt", "t": h.now_ms(), "cause": "user", "msg_ids": ["u_draft"]},
                reduce_now=True,
            )
            h.supervisor.tracker.append_observation(
                {"src": "claude", "kind": "step_tool", "t": h.now_ms(), "tool": "Bash", "summary": "git status"},
                reduce_now=True,
            )
            h.set_terminal(agent_status="error")
            h.tick_supervisor(2.0)

            # At +21s, human is actively typing a draft in the terminal!
            h.set_terminal(agent_status="idle", screen="❯ 我正在打字还没发", has_draft=True)
            st_wait, _ = h.tick_supervisor(21.0, screen="❯ 我正在打字还没发")
            self.assertEqual(st_wait["incident"]["step_name"], "waiting_draft")
            self.assertEqual(h.transport.unblocks, [])
            self.assertEqual([d for d in h.transport.deliveries if "[from pm.py supervisor" in d["text"]], [])

            # Once the human clears their draft, `continue_turn` proceeds cleanly after the 10s recheck.
            h.set_terminal(agent_status="idle", screen="❯ ", has_draft=False)
            h.tick_supervisor(11.0, screen="❯ ")
            h.pump_delivery()
            resumes = [d for d in h.transport.deliveries if "[from pm.py supervisor" in d["text"]]
            self.assertEqual(len(resumes), 1)

    def test_continue_turn_nudges_enter_when_unconsumed_typed_user_prompt_sits_in_composer(self) -> None:
        """If our own `typed` (never consumed) `chat.user` is still sitting unsubmitted in the composer when
        `continue_turn` fires, submit it cleanly with Enter instead of gluing `[from pm.py supervisor ...]`."""
        with tempfile.TemporaryDirectory() as tmp:
            h = FakePmAgentHarness(Path(tmp))
            env_id = h.send_user_message("未提交的原消息", msg_id="u_unsub")
            h.pump_delivery(run_hook=False)
            # Item stays `typed` (unconsumed); simulate error closing the provisional turn -> W2 continue_turn.
            self.assertEqual(h.supervisor.tracker.pm_mailbox.get(env_id).state, "typed")
            h.set_terminal(agent_status="error", screen=f"❯ #{env_id}\n未提交的原消息")
            h.tick_supervisor(2.0, screen=f"❯ #{env_id}\n未提交的原消息")

            h.set_terminal(agent_status="idle", screen=f"❯ #{env_id}\n未提交的原消息", has_draft=False)
            h.tick_supervisor(21.0, screen=f"❯ #{env_id}\n未提交的原消息")
            h.pump_delivery(run_hook=False)

            self.assertIn((h.ep.uid, ("enter",)), h.transport.unblocks)
            self.assertEqual([d for d in h.transport.deliveries if "[from pm.py supervisor" in d["text"]], [])

    def test_consecutive_user_message_holds_and_nudges_when_prev_unconsumed_in_composer(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h = FakePmAgentHarness(Path(tmp))
            env1 = h.send_user_message("第一句", msg_id="u_c1")
            h.transport.configure(
                h.ep,
                next_deliver=DeliverOutcome(status="typed", started_turn=False, observed_turn=1, detail="unstarted"),
            )
            h.pump_delivery(run_hook=False)
            self.assertEqual(h.supervisor.tracker.pm_mailbox.get(env1).state, "typed")

            # First message is still visibly sitting unsubmitted in the composer when second message arrives.
            stuck_screen = f"❯ #{env1}\n第一句"
            h.set_terminal(agent_status="idle", screen=stuck_screen, has_draft=False)
            env2 = h.send_user_message("第二句", msg_id="u_c2")
            h.pump_delivery(run_hook=False)

            # Must have nudged Enter to submit message 1 and held message 2 instead of pasting `#env2` onto `第一句`.
            self.assertIn((h.ep.uid, ("enter",)), h.transport.unblocks)
            self.assertEqual(h.supervisor.tracker.pm_mailbox.get(env2).state, "accepted")
            self.assertEqual(h.supervisor.tracker.pm_mailbox.get(env2).hold_reason, "waiting_prev_submit")
            self.assertFalse(any("第二句" in d["text"] for d in h.transport.deliveries))


if __name__ == "__main__":
    unittest.main()
