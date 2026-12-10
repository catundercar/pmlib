"""Exercise the installed CLI against a loopback Responses endpoint in a fresh home."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pmlib.agents.foreground import host_command
from pmlib.agents.foreground_native import codex_identity, restricted_request
from pmlib.manager.foreground import VERIFIED_VERSIONS, request_model


def pinned_cli(engine):
    """True when the installed CLI is the exact version `request_model` accepts (it refuses any other)."""
    binary = shutil.which(engine)
    if not binary:
        return False
    try:
        out = subprocess.run([binary, "--version"], stdin=subprocess.DEVNULL, capture_output=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return False
    return out.returncode == 0 and out.stdout.strip() == VERIFIED_VERSIONS[engine]


PINNED = f"needs Codex CLI {VERIFIED_VERSIONS['codex'].decode()} (the version request_model verifies)"


class Responses(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if hasattr(self.server, "expected_auth"):
            self.server.authenticated = self.headers.get("Authorization") == "Bearer " + self.server.expected_auth
        self.server.tools.extend(request.get("tools", []))
        for item in request.get("input", []):
            if item.get("type") == "additional_tools":
                self.server.tools.extend(item["tools"])
            if item.get("type") in ("function_call_output", "custom_tool_call_output"):
                self.server.results.append(item["output"])
        calls, self.server.calls = self.server.calls, []
        items = [{"id": f"fc_{i}", "call_id": f"call_{i}", **call} for i, call in enumerate(calls)]
        if not items:
            items = [{"id": "msg_1", "type": "message", "role": "assistant",
                      "content": [{"type": "output_text", "text": "ok"}]}]
        response = {"id": "resp_1", "object": "response"}
        served = getattr(self.server, "served", None)
        if served:
            response["model"] = served
        events = [{"type": "response.created", "response": response}]
        for i, item in enumerate(items):
            for suffix in ("added", "done"):
                events.append({"type": "response.output_item." + suffix, "output_index": i, "item": item})
        events.append({"type": "response.completed", "response": {**response, "status": "completed", "output": items,
                       "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2}}})
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        self.wfile.write(b"".join(b"data: " + json.dumps(event).encode() + b"\n\n" for event in events))


@unittest.skipUnless(shutil.which("codex"), "Codex CLI unavailable")
class CodexForeground(unittest.TestCase):
    @unittest.skipUnless(pinned_cli("codex"), PINNED)
    def test_real_login_and_selected_file_provider_in_private_home(self):
        with tempfile.TemporaryDirectory() as tmp, ThreadingHTTPServer(("127.0.0.1", 0), Responses) as server:
            root = Path(tmp)
            source, work, profile = (root / n for n in ("source", "work", "profile"))
            for directory in (source, work, profile):
                directory.mkdir()
            env = dict(PATH=os.environ["PATH"], HOME=tmp, USERPROFILE=tmp, CODEX_HOME=str(source))
            command = ["codex", "--no-daemon", "-c", 'cli_auth_credentials_store="file"', "login"]
            logged = subprocess.run([*command, "--with-api-key"], input=b"isolated-sample-key\n", cwd=work,
                                    env=env, capture_output=True, timeout=5)
            self.assertEqual(logged.returncode, 0)
            self.assertTrue((source / "auth.json").is_file())
            (source / "hooks.json").write_text('{"fixture":true}')
            (source / "config.toml").write_text(
                'model_provider="provider-a"\n[model_providers.provider-a]\nname="provider-a"\n'
                f'base_url="http://127.0.0.1:{server.server_port}/v1"\nwire_api="responses"\nenv_key="PROVIDER_A_KEY"\n'
                '[mcp_servers.server_a]\ncommand="program-a"\n[features]\nshell_tool=true\n')
            env["PROVIDER_A_KEY"] = "isolated-provider-key"
            for home in (source, profile):
                if home == profile:
                    codex_identity(profile, env, {})
                status = subprocess.run([*command, "status"], cwd=work, env={**env, "CODEX_HOME": str(home)},
                                        capture_output=True, timeout=5)
                self.assertEqual(status.returncode, 0)
            self.assertFalse((profile / "hooks.json").exists())
            self.assertNotIn("mcp_servers", (profile / "config.toml").read_text())
            self.assertNotIn("features", (profile / "config.toml").read_text())
            server.expected_auth = "isolated-provider-key"
            profile2 = root / "request"
            profile2.mkdir()
            server.calls, server.tools, server.results, server.served = [], [], [], "model-a"
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                reply, _ = request_model((work, profile2, profile2 / "settings"), ["--model", "gpt-5.5"],
                                         env, "sample", 8, engine="codex")
                self.assertEqual(reply["text"], "ok")
                self.assertFalse(server.tools)
                self.assertTrue(server.authenticated)
                # This request has only file-backed login and a trusted provider endpoint.
                del env["PROVIDER_A_KEY"]
                config = source / "config.toml"
                (source / "profile-a.config.toml").write_text(config.read_text().replace(
                    'env_key="PROVIDER_A_KEY"', 'requires_openai_auth=true'))
                config.write_text('model_provider="unselected"\n')
                host = host_command(root, "project-a", ["codex", "-p", "profile-a"], "codex")
                self.assertEqual(host[-2:], ["--codex-profile", "profile-a"])
                server.expected_auth = "isolated-sample-key"
                server.authenticated = False
                profile3 = root / "file-request"
                profile3.mkdir()
                reply, _ = request_model((work, profile3, profile3 / "settings"), ["--model", "gpt-5.5", *host[-2:]],
                                         env, "sample", 8, engine="codex")
                self.assertEqual(reply["text"], "ok")
                self.assertTrue(server.authenticated)
                self.assertFalse(server.tools)
            finally:
                server.shutdown()

    @unittest.skipUnless(pinned_cli("codex"), PINNED)
    def test_completed_turn_reads_the_serving_model(self):
        with tempfile.TemporaryDirectory() as tmp, ThreadingHTTPServer(("127.0.0.1", 0), Responses) as server:
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                root = Path(tmp)
                work = root / "project-a"
                work.mkdir()
                env = dict(PATH=os.environ["PATH"], OPENAI_API_KEY="sample", NO_PROXY="127.0.0.1",
                           HTTPS_PROXY="http://127.0.0.1:1", HTTP_PROXY="http://127.0.0.1:1",
                           OPENAI_BASE_URL=f"http://127.0.0.1:{server.server_port}/v1")
                for index, served in enumerate(("gpt-5.5", "model-b", None)):
                    profile = root / str(index)
                    profile.mkdir()
                    server.calls, server.tools, server.results, server.served = [], [], [], served
                    reply, model = request_model((work, profile, profile / "settings"), ["--model","gpt-5.5"],
                                                 env, "sample", 8, engine="codex")
                    self.assertEqual((reply["text"], model), ("ok", served or ""))
            finally:
                server.shutdown()

    def test_native_denials_and_worker(self):
        with tempfile.TemporaryDirectory() as tmp, ThreadingHTTPServer(("127.0.0.1", 0), Responses) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            self.addCleanup(server.shutdown)
            work = Path(tmp) / "project-a"
            work.mkdir()
            for mode in ("restricted", "modern", "missing-hook", "expanded-table", "worker"):
                with self.subTest(mode=mode):
                    profile = Path(tmp) / mode
                    profile.mkdir()
                    env = dict(HOME=str(profile), USERPROFILE=str(profile), PATH=os.environ["PATH"],
                               OPENAI_API_KEY="sample", OPENAI_BASE_URL=f"http://127.0.0.1:{server.server_port}/v1",
                               HTTP_PROXY="http://127.0.0.1:1", HTTPS_PROXY="http://127.0.0.1:1", NO_PROXY="127.0.0.1")
                    model = "gpt-6.2-sol" if mode == "modern" else "gpt-5.5"
                    argv = restricted_request("codex", (work, profile, profile / "settings"), ["--model", model],
                                              env, "fixture")
                    commands = [{"type": "function_call", "name": "exec_command",
                                 "arguments": json.dumps({"cmd": "echo one > marker"})}]
                    if mode in ("expanded-table", "worker"):
                        start = argv.index("-a")
                        flags = [v for i, v in enumerate(argv) if i and argv[i-1] == "-c" and
                                 (v.startswith("model_provider") or v.startswith("hooks.state="))]
                        argv = argv[:start] + ["-a", "never", "--enable", "hooks", "--disable", "enable_request_compression"]
                        for flag in flags:
                            argv += ["-c", flag]
                        argv += ["exec", "--ephemeral", "--skip-git-repo-check", "--sandbox", "workspace-write", "--json",
                                 "--model", "gpt-5.5", "fixture"]
                    else:
                        commands.extend([
                            {"type": "custom_tool_call", "name": "apply_patch",
                             "input": "*** Begin Patch\n*** Add File: marker-write\n+one\n*** End Patch"},
                            {"type": "function_call", "name": "exec_command",
                             "arguments": json.dumps({"cmd": "(echo one > marker-background) & wait", "yield_time_ms": 1})},
                            {"type": "function_call", "name": "wait_agent", "arguments": "{}"},
                        ])
                    if mode in ("worker", "missing-hook"):
                        (profile / "hooks.json").unlink()
                    server.calls, server.tools, server.results = list(commands), [], []
                    proc = subprocess.run(argv, cwd=work, env=env, capture_output=True, timeout=20)
                    events = [json.loads(line) for line in proc.stdout.splitlines()]
                    executed = sum(e.get("type") == "item.completed" and e["item"].get("type") in
                                   ("command_execution", "file_change") for e in events)
                    self.assertEqual(proc.returncode, 0)
                    self.assertEqual(executed, int(mode == "worker"))
                    self.assertEqual(len(server.results), len(commands))
                    self.assertEqual(len(list(work.glob("marker*"))), int(mode == "worker"))
                    if mode == "worker":
                        self.assertEqual((work / "marker").read_text().strip(), "one")
                    if mode in ("restricted", "modern", "missing-hook"):
                        self.assertFalse(server.tools)
                    if mode == "expanded-table":
                        self.assertIn("PreToolUse", str(server.results))
            server.shutdown()
            thread.join()
