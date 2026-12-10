"""Unit and integration tests for `pmlib.rpc` (`pm rpc` / `python3 -m pmlib.rpc`)."""
from __future__ import annotations

import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

TESTS_DIR = Path(__file__).resolve().parent
SCRIPTS = TESTS_DIR.parent / "src"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

from fakes import assert_temporary_ledger  # noqa: E402
from pmlib import __version__, cli, rpc  # noqa: E402
from pmlib.contracts.build import runtime_identity
from pmlib.errors import IdentityError  # noqa: E402


class RpcServerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="pmlib-rpc-test-")
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.fake_home = self.base / "user_home"
        self.ledger1 = self.base / "ledger1"
        self.ledger2 = self.base / "ledger2"
        self.repo = self.base / "demo_repo"
        for d in (self.fake_home, self.ledger1, self.ledger2, self.repo):
            d.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init", "-q", "-b", "main"], cwd=self.repo, check=True)
        self.base_env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("PM_HOME", "CLAUDE_HOME", "CODEX_HOME", "PI_CODING_AGENT_DIR",
                         "HC_TERMINAL_ID", "HERDR_PANE_ID", "HERDR_WORKSPACE_ID")
        }
        self.base_env["HOME"] = str(self.fake_home)
        self.base_env["USERPROFILE"] = str(self.fake_home)
        self.base_env["PM_HOME"] = str(self.ledger1)
        self.base_env["PYTHONPATH"] = str(SCRIPTS)
        assert_temporary_ledger(self.base_env)

    def test_in_process_methods_dynamic_home_refresh_and_error_codes(self) -> None:
        server = rpc.RpcServer()
        with mock.patch.dict(os.environ, self.base_env, clear=True):
            assert_temporary_ledger()
            # 1. ping
            resp_ping = server.handle_line(json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"}))
            self.assertEqual(resp_ping, {"jsonrpc": "2.0", "id": 1, "result": {"ok": True, "version": __version__, **runtime_identity()}})

            # 2. home reflects PM_HOME and dynamically updates when os.environ["PM_HOME"] or params.home changes
            resp_h1 = server.handle_line(json.dumps({"jsonrpc": "2.0", "id": 2, "method": "home"}))
            self.assertEqual(resp_h1["result"], {"home": str(self.ledger1)})

            resp_h2 = server.handle_line(
                json.dumps({"jsonrpc": "2.0", "id": 3, "method": "home", "params": {"home": str(self.ledger2)}})
            )
            self.assertEqual(resp_h2["result"], {"home": str(self.ledger2)})

            # Mutating os.environ["PM_HOME"] between requests is seen immediately without stale globals
            ledger3 = self.base / "ledger3"
            os.environ["PM_HOME"] = str(ledger3)
            resp_h3 = server.handle_line(json.dumps({"jsonrpc": "2.0", "id": 4, "method": "home"}))
            self.assertEqual(resp_h3["result"], {"home": str(ledger3)})
            os.environ["PM_HOME"] = str(self.ledger1)

            # 3. cli creates a task in ledger2 without touching ledger1
            resp_new = server.handle_line(json.dumps({
                "jsonrpc": "2.0",
                "id": 5,
                "method": "cli",
                "params": {
                    "args": ["new", "Ship standalone package", "--repo", str(self.repo), "--slug", "ship-pkg"],
                    "home": str(self.ledger2),
                    "cwd": str(self.repo),
                },
            }))
            self.assertEqual(resp_new["result"]["code"], 0, resp_new)
            self.assertEqual(resp_new["result"]["stderr"], "")
            self.assertFalse((self.ledger1 / "tasks").exists())
            self.assertEqual(len(list((self.ledger2 / "tasks").glob("*.json"))), 1)

            # 4. state returns parsed JSON object per ledger home
            st1 = server.handle_line(json.dumps({"jsonrpc": "2.0", "id": 6, "method": "state"}))["result"]
            st2 = server.handle_line(
                json.dumps({"jsonrpc": "2.0", "id": 7, "method": "state", "params": {"home": str(self.ledger2)}})
            )["result"]
            self.assertEqual(st1["home"], str(self.ledger1))
            for field in ("source_sha", "build_id", "capabilities"):
                self.assertEqual(resp_ping["result"][field], st1[field])
            self.assertEqual(st1["tasks"], [])
            self.assertEqual(st2["home"], str(self.ledger2))
            self.assertEqual(len(st2["tasks"]), 1)
            self.assertEqual(st2["tasks"][0]["title"], "Ship standalone package")

            # 5. cli `state` populates parsed `json` field
            cli_st2 = server.handle_line(json.dumps({
                "jsonrpc": "2.0",
                "id": 8,
                "method": "cli",
                "params": {"args": ["state"], "home": str(self.ledger2)},
            }))["result"]
            self.assertEqual(cli_st2["code"], 0)
            self.assertIsInstance(cli_st2["json"], dict)
            self.assertEqual(len(cli_st2["json"]["tasks"]), 1)

            # 6. setup_status returns read-only status without creating agent folders
            claude_dir = self.base / "custom_claude"
            codex_dir = self.base / "custom_codex"
            pi_dir = self.base / "custom_pi"
            setup_res = server.handle_line(json.dumps({
                "jsonrpc": "2.0",
                "id": 9,
                "method": "setup_status",
                "params": {
                    "claude_home": str(claude_dir),
                    "codex_home": str(codex_dir),
                    "pi_home": str(pi_dir),
                },
            }))["result"]
            self.assertIn("bundled", setup_res)
            self.assertEqual(setup_res["agents"]["claude"]["home"], str(claude_dir))
            self.assertFalse(claude_dir.exists())
            self.assertFalse(codex_dir.exists())
            self.assertFalse(pi_dir.exists())

            # 7. JSON-RPC 2.0 protocol errors & notifications
            self.assertIsNone(server.handle_line("   \n"))
            self.assertIsNone(server.handle_line(json.dumps({"jsonrpc": "2.0", "method": "ping"})))
            self.assertEqual(server.handle_line("{bad json")["error"]["code"], rpc.PARSE_ERROR)
            self.assertEqual(server.handle_line("[]")["error"]["code"], rpc.INVALID_REQUEST)
            self.assertEqual(
                server.handle_line(json.dumps({"jsonrpc": "2.0", "id": 10, "method": "nope"}))["error"]["code"],
                rpc.METHOD_NOT_FOUND,
            )
            self.assertEqual(
                server.handle_line(json.dumps({"jsonrpc": "2.0", "id": 11, "method": "cli", "params": {"args": "bad"}}))["error"]["code"],
                rpc.INVALID_PARAMS,
            )

    def test_stray_prints_and_system_exit_strings_never_corrupt_rpc_stdout(self) -> None:
        mod, attr = cli.COMMANDS["status"]

        def noisy_status(_a, ctx=None):
            print("STRAY_STDOUT_PRINT")
            if ctx is not None:
                ctx.out.line('{"status": "ok"}')
            raise IdentityError("simulated identity error")

        def string_exit_status(_a, ctx=None):
            del ctx
            sys.exit("custom string exit error")

        raw_in = io.StringIO(
            json.dumps({"jsonrpc": "2.0", "id": "a", "method": "cli", "params": {"args": ["status"]}}) + "\n"
            + json.dumps({"jsonrpc": "2.0", "id": "b", "method": "ping"}) + "\n"
        )
        raw_out = io.StringIO()
        with mock.patch.dict(os.environ, self.base_env, clear=True), \
                mock.patch.object(mod, attr, side_effect=noisy_status):
            rpc.serve_stdio(stdin=raw_in, stdout=raw_out)

        lines = [json.loads(line) for line in raw_out.getvalue().splitlines() if line.strip()]
        self.assertEqual(len(lines), 2)
        self.assertEqual(lines[0]["id"], "a")
        self.assertEqual(lines[0]["result"]["code"], 2)
        self.assertIn("STRAY_STDOUT_PRINT", lines[0]["result"]["stdout"])
        self.assertIn("PM identity check failed: simulated identity error", lines[0]["result"]["stderr"])
        self.assertEqual(lines[1], {"jsonrpc": "2.0", "id": "b", "result": {"ok": True, "version": __version__, **runtime_identity()}})

        server = rpc.RpcServer()
        with mock.patch.dict(os.environ, self.base_env, clear=True), \
                mock.patch.object(mod, attr, side_effect=string_exit_status):
            res = server.handle_line(json.dumps({"jsonrpc": "2.0", "id": "c", "method": "cli", "params": {"args": ["status"]}}))
        self.assertEqual(res["result"]["code"], 1)
        self.assertIn("custom string exit error", res["result"]["stderr"])

    def test_strip_terminal_env_controls_hc_terminal_id_visibility(self) -> None:
        mod, attr = cli.COMMANDS["status"]
        seen_terms: list[tuple[str, str]] = []

        def inspect_ctx(_a, ctx=None):
            seen_terms.append((ctx.hc_terminal, ctx.pane))
            ctx.out.json({"hc_terminal": ctx.hc_terminal, "pane": ctx.pane})

        env_with_term = {**self.base_env, "HC_TERMINAL_ID": "t42", "HERDR_PANE_ID": "hc:t42"}
        server = rpc.RpcServer()
        with mock.patch.dict(os.environ, env_with_term, clear=True), \
                mock.patch.object(mod, attr, side_effect=inspect_ctx):
            # Default strip_terminal_env=True strips HC_TERMINAL_ID and HERDR_PANE_ID
            r_stripped = server.handle_line(json.dumps({
                "jsonrpc": "2.0",
                "id": 1,
                "method": "cli",
                "params": {"args": ["status"]},
            }))["result"]
            # strip_terminal_env=False preserves them
            r_kept = server.handle_line(json.dumps({
                "jsonrpc": "2.0",
                "id": 2,
                "method": "cli",
                "params": {"args": ["status"], "strip_terminal_env": False},
            }))["result"]

        self.assertEqual(r_stripped["json"], {"hc_terminal": "", "pane": ""})
        self.assertEqual(r_kept["json"], {"hc_terminal": "t42", "pane": "hc:t42"})

    def test_quick_subprocess_routing_and_quick_session_env_stripping(self) -> None:
        for subcmd in ("new", "start", "send", "promote"):
            self.assertTrue(rpc._should_run_in_subprocess(["quick", subcmd]))
            self.assertTrue(rpc._should_run_in_subprocess(["--home", str(self.ledger1), "quick", subcmd, "hello"]))
            self.assertFalse(rpc._should_run_in_subprocess(["quick", subcmd, "--help"]))
        for subcmd in ("ls", "show", "session", "files", "rename", "stop", "archive", "restore", "unarchive", "delete"):
            self.assertFalse(rpc._should_run_in_subprocess(["quick", subcmd]))

        env_with_quick = {**self.base_env, "DUDU_QUICK_SESSION": "qk-abc123"}
        with mock.patch.dict(os.environ, env_with_quick, clear=True):
            stripped_env, _ = rpc._build_request_env({})
            kept_env, _ = rpc._build_request_env({"strip_terminal_env": False})
        self.assertNotIn("DUDU_QUICK_SESSION", stripped_env)
        self.assertEqual(kept_env.get("DUDU_QUICK_SESSION"), "qk-abc123")

    def test_persistent_subprocess_rpc_survives_exec_and_daemon_subcommands(self) -> None:
        for entry_argv in (
            [sys.executable, "-m", "pmlib", "rpc"],
            [sys.executable, "-m", "pmlib.rpc"],
        ):
            with self.subTest(entry=entry_argv):
                proc = subprocess.Popen(
                    entry_argv,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    bufsize=1,
                    env=self.base_env,
                    cwd=self.base,
                )
                try:
                    assert proc.stdin is not None and proc.stdout is not None

                    def call(req_id: int, method: str, params: dict | None = None) -> dict:
                        payload: dict = {"jsonrpc": "2.0", "id": req_id, "method": method}
                        if params is not None:
                            payload["params"] = params
                        proc.stdin.write(json.dumps(payload) + "\n")
                        proc.stdin.flush()
                        line = proc.stdout.readline()
                        self.assertTrue(line, f"RPC server closed stdout unexpectedly on {method}")
                        return json.loads(line)

                    self.assertEqual(call(1, "ping")["result"], {"ok": True, "version": __version__, **runtime_identity()})
                    self.assertEqual(call(2, "home")["result"], {"home": str(self.ledger1)})

                    # Commands that normally exec or loop (`seat`, `deliver`, `watch`, `rotate`) run safely
                    # in an isolated child process so the RPC server itself stays alive!
                    seat_resp = call(3, "cli", {
                        "args": ["seat", "--repo", str(self.repo), "--no-shell", "--", sys.executable, "-c", "print('hello-seat')"],
                        "timeout": 10,
                    })
                    self.assertEqual(seat_resp["result"]["code"], 0, seat_resp)
                    self.assertEqual(seat_resp["result"]["stdout"], "hello-seat\n")

                    deliver_resp = call(4, "cli", {"args": ["deliver", "nonexistent-project"], "timeout": 10})
                    self.assertNotEqual(deliver_resp["result"]["code"], 0)

                    rotate_resp = call(5, "cli", {"args": ["rotate", "--repo", str(self.repo)], "timeout": 10})
                    self.assertNotEqual(rotate_resp["result"]["code"], 0)

                    # Server is still alive with the exact same PID and clean framing!
                    self.assertIsNone(proc.poll())
                    self.assertEqual(call(6, "ping")["result"], {"ok": True, "version": __version__, **runtime_identity()})
                finally:
                    for stream in (proc.stdin, proc.stdout, proc.stderr):
                        if stream is not None:
                            stream.close()
                    proc.wait(timeout=10)


if __name__ == "__main__":
    unittest.main()
