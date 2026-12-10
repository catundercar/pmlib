"""Native session resume and a bound channel using isolated transports and a loopback model."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
import uuid
from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "src"), str(HERE)]
from fakes import make_ctx
from test_claude_foreground import events
from pmlib.agents.sessions import claude_folder
from pmlib.discord import DiscordMirror
from pmlib.manager.foreground import VERIFIED_VERSIONS, ForegroundSeat, serve_registered_seat
from pmlib.manager.foreground_channel import connected_channel
from pmlib.project.operations import Operations


def pinned_cli(engine):
    """True when the installed CLI is the exact version the seat's `request_model` accepts (it refuses any other)."""
    binary = shutil.which(engine)
    if not binary:
        return False
    try:
        out = subprocess.run([binary, "--version"], stdin=subprocess.DEVNULL, capture_output=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return False
    return out.returncode == 0 and out.stdout.strip() == VERIFIED_VERSIONS[engine]


class ChannelModel(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.inputs.append(req)
        data = b"".join(events([{"type": "text", "text": "sample reply"}]))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class ReconnectTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.ctx = make_ctx(self.root, pane="hc:seat-a", config={"discord": True})
        self.repo = self.root / "project-a"
        self.repo.mkdir()
        self.reg = {"name": "pm-project-a", "slug": "project-a", "repo": str(self.repo), "runtime": "hc",
                    "pane": "hc:seat-a", "terminal": "seat-a", "agent": "claude", "epoch": 1,
                    "discord": {"channel_id": "101", "users": ["201"]}}
        self.ctx.store.change_registration("project-a", lambda _: self.reg)

    @unittest.skipUnless(pinned_cli("claude"),
                         f"needs Claude Code {VERIFIED_VERSIONS['claude'].decode()} (the version request_model verifies)")
    def test_requested_session_reaches_native_model_with_empty_tool_table(self):
        with ThreadingHTTPServer(("127.0.0.1", 0), ChannelModel) as server:
            server.inputs = []
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                profile = self.root / "source"
                env = dict(PATH=os.environ["PATH"], HOME=str(self.root), USERPROFILE=str(self.root),
                           CLAUDE_CONFIG_DIR=str(profile), CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1",
                           HTTPS_PROXY="http://127.0.0.1:1", HTTP_PROXY="http://127.0.0.1:1", NO_PROXY="127.0.0.1",
                           ANTHROPIC_API_KEY="sample", ANTHROPIC_BASE_URL=f"http://127.0.0.1:{server.server_port}")
                sid = str(uuid.uuid4())
                r = subprocess.run(["claude", "--session-id", sid, "--tools", "", "--setting-sources", "",
                                    "--strict-mcp-config", "--mcp-config", '{"mcpServers":{}}', "--disable-slash-commands",
                                    "-p", "--", "session marker"], cwd=self.repo, env=env, capture_output=True, timeout=15)
                self.assertEqual(r.returncode, 0)
                self.ctx.claude_projects = profile / "projects"
                transcript = self.ctx.claude_projects / claude_folder(self.repo.resolve()) / (sid + ".jsonl")
                original = transcript.read_bytes()
                self.ctx.env.update(env)
                queue = Operations(self.ctx, "project-a")
                observed = []

                def one_turn(seat):
                    observed.append(seat.infer("resume probe", 8))
                    self.ctx.store.change_registration("project-a", lambda rec: {**rec, "epoch": 2})
                    return True

                with ExitStack() as resources, patch.object(ForegroundSeat, "next", one_turn):
                    serve_registered_seat(self.ctx, "project-a", self.reg, "claude", "claude", queue,
                                          ["--engine", "claude", "--resume", sid], resources)
                self.assertEqual(observed[0]["text"], "sample reply")
                self.assertIn("session marker", json.dumps(server.inputs[-1]["messages"]))
                self.assertIn("resume probe", json.dumps(server.inputs[-1]["messages"]))
                self.assertFalse(server.inputs[-1].get("tools"))
                self.assertEqual(transcript.read_bytes(), original)
            finally:
                server.shutdown()

    def test_channel_handshake_binds_sender_and_deduplicates_ingress(self):
        plugin = self.root / "plugin"
        plugin.mkdir()
        # Use Python as the stdio peer so this protocol test also runs without a channel installation.
        peer = plugin / "peer.py"
        peer.write_text(
            'import json,sys\n'
            'init=json.loads(sys.stdin.readline())\n'
            'assert init["method"]=="initialize"\n'
            'print(json.dumps({"id":1,"result":{"capabilities":{"experimental":{"claude/channel":{}}}}}),flush=True)\n'
            'assert json.loads(sys.stdin.readline())["method"]=="notifications/initialized"\n'
            'for channel,user in [("102","201"),("101","202"),("101","201"),("101","201")]:\n'
            ' print(json.dumps({"method":"notifications/claude/channel","params":{"content":"sample",'
            '"meta":{"chat_id":channel,"user_id":user,"message_id":"301"}}}),flush=True)\n'
            'sys.stdin.read()\n')
        seat = ForegroundSeat(self.ctx, "project-a", 1, lambda *_: {"action": "reply", "text": "answer"})
        got = threading.Event()
        real_append = self.ctx.store.append_event
        def append(*args, **kwargs):
            result = real_append(*args, **kwargs)
            if args[1].get("source") == "discord":
                got.set()
            return result
        real_popen = subprocess.Popen
        def open_peer(argv, **kwargs):
            self.assertEqual(argv, ["bun", "run", "--cwd", str(plugin), "--shell=bun", "--silent", "start"])
            return real_popen([sys.executable, str(peer)], **kwargs)
        sent = threading.Event()
        with patch.object(self.ctx.store, "append_event", side_effect=append), \
                patch.object(DiscordMirror, "plugin_root", return_value=plugin), \
                patch("pmlib.manager.foreground_channel.subprocess.Popen", side_effect=open_peer), \
                patch.object(DiscordMirror, "mirror", side_effect=lambda reg, text: sent.set() if
                             reg["discord"]["channel_id"] == "101" and text == "answer" else None), \
                connected_channel(seat, "101", self.repo):
            self.assertTrue(got.wait(3))
            self.assertTrue(seat.next())
            self.assertTrue(sent.wait(2))
        self.assertIsNone(seat.on_reply)
        rows = self.ctx.store.all_events("project-a")
        self.assertEqual([r["text"] for r in rows], ["sample", "answer"])
        self.assertFalse(seat.queue.has_work())
