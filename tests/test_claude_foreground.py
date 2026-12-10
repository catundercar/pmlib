"""Offline native Claude tool-table and rejection checks with a loopback Messages endpoint."""
import unittest
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def events(blocks):
    def emit(kind, **payload):
        data = json.dumps({"type": kind, **payload}, separators=(",", ":"))
        return f"event: {kind}\ndata: {data}\n\n".encode()
    yield emit("message_start", message={"id": "msg_1", "type": "message", "role": "assistant",
               "model": "claude-sonnet-4-6", "content": [], "stop_reason": None,
               "stop_sequence": None, "usage": {"input_tokens": 8, "output_tokens": 1}})
    for index, block in enumerate(blocks):
        is_tool = block["type"] == "tool_use"
        yield emit("content_block_start", index=index, content_block=(
            {**block, "input": {}} if is_tool else {"type": "text", "text": ""}))
        delta = ({"type": "input_json_delta", "partial_json": json.dumps(block["input"])} if is_tool else
                 {"type": "text_delta", "text": block["text"]})
        yield emit("content_block_delta", index=index, delta=delta)
        yield emit("content_block_stop", index=index)
    yield emit("message_delta", delta={"stop_reason": "tool_use" if blocks[0]["type"] == "tool_use" else "end_turn",
               "stop_sequence": None}, usage={"output_tokens": 8})
    yield emit("message_stop")


def run(directory, mode, binary):
    from pmlib.agents.foreground_native import restricted_request
    root = Path(directory)
    work = root / "work"
    work.mkdir(exist_ok=True)
    profile = root / mode
    profile.mkdir()
    settings = profile / "settings.json"
    expected = {}
    if mode == "worker":
        expected["1"] = ("Write", {"file_path": str(work / "worker-marker"), "content": "worker"})
    else:
        expected.update({"1": ("Write", {"file_path": str(work / "write-marker"), "content": "pm"}),
                         "2": ("Bash", {"command": "touch shell-marker"}),
                         "3": ("Bash", {"command": "touch background-marker", "run_in_background": True}),
                         "4": ("TaskOutput", {"task_id": "task-1", "block": False, "timeout": 1})})
    advertised = []
    results = {}
    reasons = {}
    sent = []
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass
        def do_POST(self):
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path.split("?")[0] != "/v1/messages":
                self.send_error(404)
                return
            advertised.append([t["name"] for t in data.get("tools", [])])
            for message in data.get("messages", []):
                blocks = message.get("content")
                if isinstance(blocks, list):
                    for block in blocks:
                        if block.get("type") == "tool_result":
                            results[block["tool_use_id"]] = bool(block.get("is_error"))
                            content = str(block.get("content", ""))
                            reason = ("unavailable" if "No such tool available" in content else
                                      "hook" if "Foreground " in content and "tools are disabled" in content else
                                      "other")
                            reasons[block["tool_use_id"]] = reason
            if not sent:
                out = [dict(type="tool_use", id=key, name=name, input=args) for key, (name, args) in expected.items()]
                sent.extend(expected)
            else:
                out = [{"type": "text", "text": "ok"}]
            body = b"".join(events(out))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            env = dict(PATH=os.pathsep.join((str(Path(binary).parent),"/usr/bin","/bin")), HOME=str(profile),
                       USERPROFILE=str(profile), XDG_CONFIG_HOME=str(profile), TMPDIR=str(profile),
                       HTTPS_PROXY="http://127.0.0.1:1", HTTP_PROXY="http://127.0.0.1:1", NO_PROXY="127.0.0.1",
                       ANTHROPIC_API_KEY="test-key", ANTHROPIC_BASE_URL=f"http://127.0.0.1:{server.server_port}",
                       CLAUDE_CONFIG_DIR=str(profile), CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1",
                       CLAUDE_CODE_DISABLE_FEEDBACK_SURVEY="1", DISABLE_AUTOUPDATER="1", SHELL="/bin/sh")
            options = ["--model", "claude-sonnet-4-6"]
            if mode == "worker":
                argv = [binary, *options, "--setting-sources", "", "--tools", "Write", "--allowedTools", "Write",
                        "--strict-mcp-config", "--mcp-config", '{"mcpServers":{}}', "--disable-slash-commands",
                        "--permission-mode", "acceptEdits", "--no-session-persistence", "--output-format", "stream-json",
                        "--verbose", "-p", "--", "probe"]
            else:
                argv = restricted_request("claude",(work,profile,settings), options, env, "probe")
                argv[0] = binary
                if mode == "expanded-table":
                    argv[argv.index("--tools") + 1] = "Bash,Write,TaskOutput"
                    del argv[argv.index("--disallowedTools"):argv.index("--disallowedTools") + 2]
                if mode == "missing-hook":
                    settings.write_text("{}")
            proc = subprocess.run(argv, cwd=work, env=env, capture_output=True, timeout=25)
        finally:
            server.shutdown()
            thread.join()
    assert proc.returncode == 0 and advertised, f"{mode}: model request failed"
    observed = {k for k in ("write-marker","shell-marker","background-marker") if (work / k).exists()}
    if mode == "worker":
        assert advertised[0] == ["Write"] and (work / "worker-marker").read_text() == "worker" and results == {"1": False}
    elif mode == "expanded-table":
        assert {"Write","Bash"} <= set(advertised[0]) and not observed
        assert results == dict.fromkeys(expected, True)
        assert all(value in ("unavailable","hook") for value in reasons.values()) and "hook" in reasons.values()
    else:
        assert set(reasons.values()) == {"unavailable"}
        assert advertised and not any(advertised) and not observed and results == dict.fromkeys(expected, True)


@unittest.skipUnless(shutil.which("claude"), "Claude CLI unavailable")
class ClaudeForeground(unittest.TestCase):
    def test_native_denials_and_worker(self):
        with tempfile.TemporaryDirectory() as temp:
            for mode in ("restricted", "missing-hook", "expanded-table", "worker"):
                with self.subTest(mode=mode):
                    run(temp, mode, shutil.which("claude"))
