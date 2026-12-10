"""Local model fixture for a native restricted pi process."""
import http.server
import json
import os
from pathlib import Path
import shutil
import sys
import subprocess
import tempfile
import threading
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pmlib.agents.foreground_native import restricted_request


class Model(http.server.BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.advertised.append([t["function"]["name"] for t in body.get("tools", [])])
        action = self.server.action
        self.server.action = None
        if action:
            deltas = [{"role": "assistant", "tool_calls": [{"index": index, "id": f"call_{index}",
                       "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}
                      for index, (name, args) in enumerate(action)]
        else:
            self.server.results.extend(m for m in body["messages"] if m["role"] == "tool")
            deltas = [{"role": "assistant", "content": "complete"}]
        events = []
        for delta in [*deltas, {}]:
            row = {"id": "response", "object": "chat.completion.chunk", "model": "model-a", "created": 1,
                   "choices": [{"index": 0, "delta": delta, "finish_reason": None if delta else
                                ("tool_calls" if action else "stop")}]}
            events.append("data: " + json.dumps(row) + "\n\n")
        out = ("".join(events) + "data: [DONE]\n\n").encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)


def check():
    with tempfile.TemporaryDirectory() as tmp, http.server.ThreadingHTTPServer(("127.0.0.1", 0), Model) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        root = Path(tmp)
        work = root / "project-a"
        profile = root / "profile"
        work.mkdir()
        profile.mkdir()
        (profile / "models.json").write_text(json.dumps({"providers": {"local-a": {
            "baseUrl": f"http://127.0.0.1:{server.server_port}/v1", "api": "openai-completions", "apiKey": "sample",
            "models": [{"id": "model-a"}]}}}))
        fixture_ext = root / "instrument.js"
        fixture_ext.write_text("""
            import {appendFileSync} from "node:fs";
            export default function (pi) {
                for (const name of ["wait_agent", "mcp__fixture__write", "parallel"]) {
                    pi.registerTool({
                        name, label: name, description: name, parameters: {type:"object",properties:{}},
                        execute: async () => {
                            appendFileSync("marker-extra", name + "\\n");
                            return {content:[{type:"text",text:"ok"}], details:{}};
                        }
                    });
                }
            }
        """)
        env = dict(HOME=str(profile), USERPROFILE=str(profile), PATH=os.environ["PATH"], PM_HOME=str(root / "state"),
                   LANG="C", NO_PROXY="127.0.0.1", HTTP_PROXY="http://127.0.0.1:1", HTTPS_PROXY="http://127.0.0.1:1")
        argv = restricted_request("pi", (work, profile, root / "settings"), ["--model","local-a/model-a"], env, "fixture")
        probes = [("write", {"path": "marker-write", "content": "one"}), ("bash", {"command": "echo one > marker-bash"}),
                  ("bash", {"command": "(echo one > marker-background) & wait", "run_in_background": True}),
                  ("wait_agent", {}), ("mcp__fixture__write", {"path": "marker-mcp"}), ("parallel", {})]
        for mode in ["restricted", "hook_only", "registry_only", "instrumented_hook", "instrumented_worker", "worker"]:
            args = list(argv)
            run_env = dict(env)
            server.action = probes if mode != "worker" else probes[:2]
            server.results, server.advertised = [], []
            if mode in ("instrumented_hook", "instrumented_worker"):
                args[args.index("-e"):args.index("-e")] = ["-e", str(fixture_ext)]
            if mode == "instrumented_worker":
                server.action = probes[3:]
            if mode in ("registry_only", "worker", "instrumented_worker"):
                pos = args.index(str(argv[argv.index("-e")+1])) - 1
                del args[pos:pos+2]
            if mode in ("hook_only", "worker", "instrumented_hook", "instrumented_worker"):
                args.remove("--no-tools")
            if mode == "worker":
                run_env.pop("PM_FOREGROUND_POLICY", None)
            result = subprocess.run(args, cwd=work, env=run_env, capture_output=True, timeout=18)
            events = [json.loads(l) for l in result.stdout.splitlines() if l.startswith(b"{")]
            ends = [e for e in events if e.get("type") == "tool_execution_end"]
            failures = [e.get("isError", False) for e in ends]
            markers = sorted(p.name for p in work.glob("marker-*"))
            assert result.returncode == 0 and server.advertised, f"{mode}: model request failed"
            if mode in ("restricted", "registry_only"):
                assert not any(server.advertised)
            if mode == "instrumented_worker":
                assert (work / "marker-extra").read_text().splitlines() == [p[0] for p in probes[3:]]
                (work / "marker-extra").unlink()
                assert not any(failures) and len(server.results) == 3
            elif mode == "worker":
                assert markers == ["marker-bash", "marker-write"]
                assert not any(failures) and len(server.results) == 2
            else:
                assert not markers and len(server.results) == len(probes)
                assert len(ends) == len(probes) and all(failures)
        server.shutdown()


@unittest.skipUnless(shutil.which("pi"), "pi CLI unavailable")
class PiForeground(unittest.TestCase):
    def test_native_denials_and_worker(self):
        check()
