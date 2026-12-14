"""Unit and integration tests for P1 reference-based secrets management.

All tests run against isolated temporary PM_HOME directories and mock Keychain backends
(`MemorySecretBackend`, fake runner `KeychainBackend`, or isolated `sitecustomize.py` fake Keychain)
— never touching real macOS Keychain or real `~/.dudu`.
"""
from __future__ import annotations

import base64
import contextlib
import io
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from unittest import mock
import urllib.parse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pmlib import cli
from pmlib.commands import approvals as approvals_cmd, secrets as secrets_cmd, services as services_cmd
from pmlib.errors import NotFound, Refused, SecretDetected
from pmlib.ledger.ledger import Ledger
from pmlib.messaging.principal import Principal
from pmlib.project.approvals import SECRET_EXPORT_TOOL, SECRET_USE_TOOL, Approvals, request_card
from pmlib.project.services import Services, process_started
from pmlib.secrets.backend import (
    B64_PREFIX,
    MAX_SECRET_BYTES,
    SECURITY_INTERACTIVE_MAX_LINE,
    KeychainBackend,
    MemorySecretBackend,
)
from pmlib.secrets.handles import (
    SecretHandle,
    extract_handles,
    parse_env_spec,
    parse_handle,
    parse_handle_candidates,
    parse_secrets_toml,
    parse_secrets_toml_text,
)
from pmlib.secrets.perms import audit_permissions
from pmlib.secrets.redact import Redactor, secret_variants
from pmlib.secrets.runner import run_with_secrets
from pmlib.secrets.store import SecretStore, fingerprint8
from pmlib.workers import brief as brief_mod
from pmlib.workers.dispatch import write_thin_brief_for
from pmlib.workers.service import DispatchRequest, Workers
from tests.fakes import make_ctx

POSIX = os.name == "posix"
SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "src"
PM_LAUNCHER = SCRIPTS_DIR / "pm.py"

# Synthetic test-only secret values (never real credentials).
SYNTH_API_KEY = "sk-ant-" + "p1-test-fake-0123456789abcdef012345"
SYNTH_DB_URL = "postgres://devuser:p1_Fake+Pass/word=99@db.local:5432/app?ssl=true"
SYNTH_MULTILINE = "line1\"quote\\slash\nline2-synthetic-secret-token"
SYNTH_OPAQUE = "opaque-p1-nonpattern-token-9876543210"
SYNTH_UNREGISTERED = "sk-" + "unregistered-fake-0123456789abcdef01"


class _FakeTty:
    """In-memory `/dev/tty` pair that echoes the shown 6-char code back (or a custom wrong answer)."""

    def __init__(self, *, override_answer: str | None = None) -> None:
        self.override_answer = override_answer
        self.written: list[str] = []

    def open(self) -> tuple[Any, Any]:
        parent = self
        code_box: list[str] = []

        class _Writer:
            def write(self, text: str) -> int:
                parent.written.append(text)
                m = re.search(r"(?:Type|输入)\s+([A-Z0-9]{6})\s+", text)
                if m:
                    code_box.append(m.group(1))
                return len(text)

            def flush(self) -> None:
                pass

            def close(self) -> None:
                pass

        class _Reader:
            def fileno(self) -> int:
                raise io.UnsupportedOperation("fileno")

            def readline(self) -> str:
                if parent.override_answer is not None:
                    return parent.override_answer + "\n"
                return (code_box[-1] if code_box else "") + "\n"

            def close(self) -> None:
                pass

        return _Reader(), _Writer()


def _no_ancestors(pid: int | None = None) -> list[str]:
    del pid
    return []


def _claude_ancestors(pid: int | None = None) -> list[str]:
    del pid
    return ["claude (pid 4242)"]


def _no_tty() -> tuple[Any, Any]:
    raise OSError("no controlling terminal")


def _run_secret_cli(ctx: Any, argv: list[str], *, stdin_text: str | None = None) -> int:
    parser = cli.build_parser()
    args = parser.parse_args(["secret", *argv])
    cm = mock.patch.object(sys, "stdin", io.StringIO(stdin_text)) if stdin_text is not None else contextlib.nullcontext()
    with cm:
        try:
            secrets_cmd.cmd_secret(args, ctx)
            return 0
        except SystemExit as exc:
            if isinstance(exc.code, str) and exc.code:
                ctx.out.err_line(exc.code)
                return 1
            return int(exc.code) if isinstance(exc.code, int) else 1


def _run_service_cli(ctx: Any, argv: list[str]) -> int:
    parser = cli.build_parser()
    args = parser.parse_args(["service", *argv])
    try:
        services_cmd.cmd_service(args, ctx)
        return 0
    except SystemExit as exc:
        if isinstance(exc.code, str) and exc.code:
            ctx.out.err_line(exc.code)
            return 1
        return int(exc.code) if isinstance(exc.code, int) else 1


class HandleAndTomlTests(unittest.TestCase):
    def test_parse_full_and_shorthand_handles(self):
        h1 = parse_handle("secret://global/OPENAI_API_KEY")
        self.assertEqual(h1, SecretHandle("global", "OPENAI_API_KEY"))
        self.assertEqual(h1.canonical, "secret://global/OPENAI_API_KEY")
        self.assertEqual(h1.account, "global/OPENAI_API_KEY")
        self.assertEqual(h1.placeholder, "«secret://global/OPENAI_API_KEY»")

        h2 = parse_handle("secret://project:dudu/GATEWAY_KEY@v2")
        self.assertEqual(h2.scope, "project:dudu")
        self.assertEqual(h2.name, "GATEWAY_KEY")
        self.assertEqual(h2.version, "v2")
        self.assertEqual(h2.canonical, "secret://project:dudu/GATEWAY_KEY")
        self.assertEqual(h2.uri, "secret://project:dudu/GATEWAY_KEY@v2")

        h3 = parse_handle("secret://machine:studio-m3/SSH_DEPLOY_KEY")
        self.assertEqual(h3.scope, "machine:studio-m3")
        self.assertEqual(h3.scope_kind, "machine")
        self.assertEqual(h3.scope_target, "studio-m3")

        self.assertEqual(parse_handle("dudu/API_KEY"), SecretHandle("project:dudu", "API_KEY"))
        self.assertEqual(parse_handle("API_KEY", default_project="dudu"), SecretHandle("project:dudu", "API_KEY"))
        self.assertEqual(parse_handle("API_KEY"), SecretHandle("global", "API_KEY"))

    def test_resolution_candidates_prefer_project_over_global(self):
        cands = parse_handle_candidates("OPENAI_API_KEY", default_project="acme")
        self.assertEqual(
            [c.canonical for c in cands],
            ["secret://project:acme/OPENAI_API_KEY", "secret://global/OPENAI_API_KEY"],
        )
        explicit = parse_handle_candidates("secret://global/OPENAI_API_KEY", default_project="acme")
        self.assertEqual([c.canonical for c in explicit], ["secret://global/OPENAI_API_KEY"])

    def test_invalid_handles_and_plaintext_specs_rejected(self):
        for bad in ("", "secret://bad/KEY", "secret://global/lower_case", "secret://project:../KEY", "secret://global/A/B"):
            with self.subTest(bad=bad):
                with self.assertRaises(Refused):
                    parse_handle(bad)
        with self.assertRaises(Refused) as err:
            parse_env_spec(f"OPENAI_API_KEY={SYNTH_API_KEY}", require_scheme=True)
        self.assertNotIn(SYNTH_API_KEY, str(err.exception))

    def test_parse_secrets_toml_env_and_files(self):
        toml_text = textwrap.dedent("""\
            [env]
            OPENAI_API_KEY = "secret://project:acme/GATEWAY_CLIENT_KEY"
            DATABASE_URL = "secret://global/DEV_PG_URL"

            [files]
            GCP_SA_FILE = "secret://project:acme/GCP_KEY_JSON"
        """)
        env_h, file_h = parse_secrets_toml_text(toml_text, default_project="acme")
        self.assertEqual(env_h["OPENAI_API_KEY"].canonical, "secret://project:acme/GATEWAY_CLIENT_KEY")
        self.assertEqual(env_h["DATABASE_URL"].canonical, "secret://global/DEV_PG_URL")
        self.assertEqual(file_h["GCP_SA_FILE"].canonical, "secret://project:acme/GCP_KEY_JSON")

        bad_toml = f'[env]\nOPENAI_API_KEY = "{SYNTH_API_KEY}"\n'
        with self.assertRaises(Refused) as err:
            parse_secrets_toml_text(bad_toml)
        self.assertNotIn(SYNTH_API_KEY, str(err.exception))

        self.assertEqual(
            extract_handles("use secret://project:demo/A and secret://global/B and secret://project:demo/A"),
            ["secret://project:demo/A", "secret://global/B"],
        )


class KeychainBackendMockTests(unittest.TestCase):
    def _make_apple_security_runner(
        self,
        stored: dict[tuple[str, str], bytes],
        calls: list[tuple[list[str], str | None]],
        *,
        fail_put_acct: set[str] | None = None,
        fail_delete_acct: set[str] | None = None,
        fail_get_acct: set[str] | None = None,
        timeout_after_commit_acct: set[str] | None = None,
    ):
        """Mock `/usr/bin/security` enforcing real Apple constraints:
        - Interactive `-i` rejects any line >= 4096 bytes.
        - `find-generic-password -w` emits lowercase hex when stored bytes contain newlines/control/non-ASCII.
        - Never allows `-A` or `dump-keychain -d`.
        """
        def fake_runner(argv, *, input_text=None, timeout=15.0):
            del timeout
            calls.append((list(argv), input_text))
            if argv[1:] == ["-i"]:
                assert input_text is not None
                for line in input_text.splitlines():
                    self.assertLess(len(line.encode("utf-8")), SECURITY_INTERACTIVE_MAX_LINE)
                    self.assertNotIn(" -A", line)
                    self.assertIn("add-generic-password", line)
                    self.assertIn("-T ", line)
                    svce = re.search(r'-s "([^"]+)"', line).group(1)
                    acct = re.search(r'-a "([^"]+)"', line).group(1)
                    if fail_put_acct and acct in fail_put_acct:
                        return subprocess.CompletedProcess(argv, 1, "", f"simulated put failure for {acct}")
                    w_match = re.search(r'-w "([^"]*)"', line)
                    x_match = re.search(r"-X ([0-9a-fA-F]+)", line)
                    if w_match:
                        stored[(svce, acct)] = w_match.group(1).encode("utf-8")
                    elif x_match:
                        stored[(svce, acct)] = bytes.fromhex(x_match.group(1))
                    else:
                        raise AssertionError(f"missing -w/-X in security -i line: {line}")
                    if timeout_after_commit_acct and acct in timeout_after_commit_acct:
                        raise subprocess.TimeoutExpired(argv, 15.0)
                return subprocess.CompletedProcess(argv, 0, "", "")
            if argv[1] == "find-generic-password":
                svce = argv[argv.index("-s") + 1]
                acct = argv[argv.index("-a") + 1]
                if fail_get_acct and acct in fail_get_acct:
                    return subprocess.CompletedProcess(argv, 36, "", "User interaction is not allowed (keychain locked)")
                if (svce, acct) not in stored:
                    return subprocess.CompletedProcess(argv, 44, "", "The specified item could not be found in the keychain.")
                raw_bytes = stored[(svce, acct)]
                if any(b < 0x20 or b >= 0x7F for b in raw_bytes):
                    out = raw_bytes.hex() + "\n"
                else:
                    out = raw_bytes.decode("ascii") + "\n"
                return subprocess.CompletedProcess(argv, 0, out, "")
            if argv[1] == "delete-generic-password":
                svce = argv[argv.index("-s") + 1]
                acct = argv[argv.index("-a") + 1]
                if fail_delete_acct and acct in fail_delete_acct:
                    return subprocess.CompletedProcess(argv, 1, "", f"simulated delete failure for {acct}")
                if (svce, acct) not in stored:
                    return subprocess.CompletedProcess(argv, 44, "", "could not be found")
                del stored[(svce, acct)]
                return subprocess.CompletedProcess(argv, 0, "", "")
            if argv[1] == "dump-keychain":
                self.assertNotIn("-d", argv)
                blocks = []
                for (svce, acct) in sorted(stored):
                    blocks.append(
                        f'keychain: "/tmp/fake.keychain-db"\n'
                        f'class: "genp"\n'
                        f'attributes:\n'
                        f'    "acct"<blob>="{acct}"\n'
                        f'    "svce"<blob>="{svce}"\n'
                    )
                blocks.append('keychain: "/tmp/fake.keychain-db"\nclass: "genp"\n    "acct"<blob>="other"\n    "svce"<blob>="otherapp"\n')
                return subprocess.CompletedProcess(argv, 0, "".join(blocks), "")
            raise AssertionError(f"unexpected argv: {argv}")

        return fake_runner

    def test_keychain_put_get_delete_list_pem_unicode_and_over_4096_bytes(self):
        stored: dict[tuple[str, str], bytes] = {}
        calls: list[tuple[list[str], str | None]] = []
        kb = KeychainBackend(
            runner=self._make_apple_security_runner(stored, calls),
            python_executable="/usr/local/bin/python3",
        )

        # 1. Multiline PEM private key + non-ASCII Unicode round-trip cleanly via dudu-b64:
        pem_secret = (
            "-----BEGIN RSA PRIVATE KEY-----\n"
            + ("MIIEowIBAAKCAQEA0123456789abcdef" * 4 + "\n") * 6
            + "-----END RSA PRIVATE KEY-----\n"
        )
        unicode_secret = "密码-secret-🔑\nline2\"quote\\slash"
        ref_pem = kb.put("project:dudu", "TLS_KEY", pem_secret)
        ref_uni = kb.put("project:dudu", "UNI_KEY", unicode_secret)
        self.assertEqual(kb.get(ref_pem), pem_secret)
        self.assertEqual(kb.get(ref_uni), unicode_secret)

        # Plaintext never appears in any argv passed to `/usr/bin/security`.
        for argv, _stdin in calls:
            joined = " ".join(argv)
            self.assertNotIn(pem_secret, joined)
            self.assertNotIn(unicode_secret, joined)
            self.assertNotIn("-A", argv)

        # 2. Large >4096B payload (5200 bytes) chunks transparently with generational keys (<4096B per line).
        large_pem = "-----BEGIN PRIVATE KEY-----\n" + ("ABCDEF0123456789" * 4 + "\n") * 80 + "-----END PRIVATE KEY-----\n"
        self.assertGreater(len(large_pem.encode("utf-8")), 4096)
        ref_large = kb.put("project:dudu", "LARGE_PEM", large_pem)
        self.assertEqual(kb.get(ref_large), large_pem)
        # Internal `#g<gen>#<idx>` accounts are hidden from `list()`.
        listed = kb.list()
        self.assertEqual(
            listed,
            [
                "keychain:dudu/project:dudu/LARGE_PEM",
                "keychain:dudu/project:dudu/TLS_KEY",
                "keychain:dudu/project:dudu/UNI_KEY",
            ],
        )
        self.assertFalse(any("#g" in r for r in listed))
        self.assertTrue(any("#g1_" in acct for _, acct in stored))

        # Rotating large chunked secret down to small value cleans up stale generation chunks.
        kb.put("project:dudu", "LARGE_PEM", "small-after-rotate")
        self.assertEqual(kb.get(ref_large), "small-after-rotate")
        self.assertFalse(any(acct.startswith("project:dudu/LARGE_PEM#") for _, acct in stored))

        # Deleting a chunked secret removes both chunks and manifest.
        kb.put("project:dudu", "LARGE_PEM", large_pem)
        self.assertTrue(kb.delete(ref_large))
        self.assertFalse(any("LARGE_PEM" in acct for _, acct in stored))
        self.assertFalse(kb.delete(ref_large))
        with self.assertRaises(NotFound):
            kb.get(ref_large)

        # Exceeding MAX_SECRET_BYTES raises Refused.
        with self.assertRaises(Refused):
            kb.put("project:dudu", "TOO_BIG", "x" * (MAX_SECRET_BYTES + 1))

    def test_keychain_generational_chunk_rotation_rolls_back_on_second_chunk_failure(self):
        stored: dict[tuple[str, str], bytes] = {}
        calls: list[tuple[list[str], str | None]] = []
        fail_g2_chunk1 = [False]
        base_runner = self._make_apple_security_runner(stored, calls)

        def runner(argv, *, input_text=None, timeout=15.0):
            if fail_g2_chunk1[0] and argv[1:] == ["-i"] and input_text and "#g2_" in input_text and "#1\"" in input_text:
                return subprocess.CompletedProcess(argv, 1, "", "simulated chunk #1 write failure")
            return base_runner(argv, input_text=input_text, timeout=timeout)

        kb = KeychainBackend(runner=runner, python_executable="/usr/local/bin/python3")
        old_val = ("OLD-CHUNK-DATA-" * 527)[:7900]
        new_val = ("NEW-CHUNK-DATA-" * 527)[:7900]
        self.assertEqual(len(old_val.encode("utf-8")), 7900)
        self.assertEqual(len(new_val.encode("utf-8")), 7900)

        ref = kb.put("project:dudu", "BIG_KEY", old_val)
        self.assertEqual(kb.get(ref), old_val)
        self.assertTrue(any(acct.startswith("project:dudu/BIG_KEY#g1_") and acct.endswith("#1") for _, acct in stored))

        # Inject write failure on the 2nd chunk of generation 2.
        fail_g2_chunk1[0] = True
        with self.assertRaises(Refused):
            kb.put("project:dudu", "BIG_KEY", new_val)

        # Old value MUST remain 100% intact (no mixed old/new chunks), and partial g2#0 rolled back.
        self.assertEqual(kb.get(ref), old_val)
        self.assertFalse(any("#g2_" in acct for _, acct in stored))

        # Once failure clears, rotation switches atomically to g2 and cleans up g1 chunks.
        fail_g2_chunk1[0] = False
        kb.put("project:dudu", "BIG_KEY", new_val)
        self.assertEqual(kb.get(ref), new_val)
        self.assertFalse(any("#g1_" in acct for _, acct in stored))
        self.assertTrue(any("#g2_" in acct for _, acct in stored))

    def test_keychain_rotation_fail_closed_on_manifest_read_error_and_safe_on_manifest_timeout(self):
        stored: dict[tuple[str, str], bytes] = {}
        calls: list[tuple[list[str], str | None]] = []
        fail_get: set[str] = set()
        timeout_commit: set[str] = set()
        kb = KeychainBackend(
            runner=self._make_apple_security_runner(
                stored, calls, fail_get_acct=fail_get, timeout_after_commit_acct=timeout_commit
            ),
            python_executable="/usr/local/bin/python3",
        )
        old_val = ("V1-PAYLOAD-" * 720)[:7900]
        new_val = ("V2-PAYLOAD-" * 720)[:7900]
        ref = kb.put("project:dudu", "SAFE_ROT", old_val)
        g1_accounts = {acct for _, acct in stored if "#g1_" in acct}
        self.assertTrue(g1_accounts)

        # (a) If reading the old manifest fails (keychain locked), `put` MUST fail closed without touching g1!
        fail_get.add("project:dudu/SAFE_ROT")
        with self.assertRaises(Refused):
            kb.put("project:dudu", "SAFE_ROT", new_val)
        fail_get.clear()
        self.assertEqual(kb.get(ref), old_val)
        self.assertTrue(g1_accounts.issubset({acct for _, acct in stored}))

        # (b) If writing the new manifest times out AFTER committing to Keychain, read-back confirms g2 is
        #     active and MUST NOT delete g2 chunks!
        timeout_commit.add("project:dudu/SAFE_ROT")
        kb.put("project:dudu", "SAFE_ROT", new_val)
        timeout_commit.clear()
        self.assertEqual(kb.get(ref), new_val)
        self.assertTrue(any("#g2_" in acct for _, acct in stored))
        self.assertFalse(any("#g1_" in acct for _, acct in stored))

    def test_keychain_large_to_small_and_chunk_write_timeout_recovery_with_doctor_fix(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        stored: dict[tuple[str, str], bytes] = {}
        calls: list[tuple[list[str], str | None]] = []
        fail_del: set[str] = set()
        timeout_commit: set[str] = set()
        kb = KeychainBackend(
            runner=self._make_apple_security_runner(
                stored, calls, fail_delete_acct=fail_del, timeout_after_commit_acct=timeout_commit
            ),
            python_executable="/usr/local/bin/python3",
        )
        ctx = make_ctx(tmp.name, secret_backend=kb)
        store = SecretStore(ctx)

        # (a) Large-to-small rotation times out AFTER committing small value + old chunk #0 fails cleanup:
        #     must read back small value, sync index.json fp8 & audit, record old chunk #0 in orphan_chunks,
        #     and `secret doctor --fix` must clean it to zero!
        big_v1 = ("BIG-TO-SMALL-V1-" * 500)[:7900]
        small_v2 = "small-value-after-timeout"
        store.set("secret://project:dudu/SHRINK_KEY", big_v1)
        g1_chunk0 = next(
            acct for _, acct in stored if acct.startswith("project:dudu/SHRINK_KEY#g1_") and acct.endswith("#0")
        )
        timeout_commit.add("project:dudu/SHRINK_KEY")
        fail_del.add(g1_chunk0)
        rotated = store.rotate("secret://project:dudu/SHRINK_KEY", small_v2)
        timeout_commit.clear()
        self.assertEqual(rotated["fp8"], fingerprint8(small_v2))
        self.assertEqual(store.get_value("secret://project:dudu/SHRINK_KEY")[2], small_v2)
        self.assertEqual(rotated.get("orphan_chunks"), [g1_chunk0])
        self.assertIn("rotate", [a["action"] for a in store.read_audit()])

        fail_del.clear()
        fix_ctx = make_ctx(tmp.name, secret_backend=kb)
        rc_fix = _run_secret_cli(fix_ctx, ["doctor", "--fix", "--json"])
        self.assertEqual(rc_fix, 0, fix_ctx.out.stdout + fix_ctx.out.stderr)
        self.assertTrue(json.loads(fix_ctx.out.stdout)["ok"])
        self.assertFalse(any("#g1_" in acct for _, acct in stored))

        # (b) Chunk write times out AFTER committing chunk #1 + rollback delete of chunk #1 fails transiently:
        #     must fail closed keeping old value intact, record uncommitted chunk #1 in orphan_chunks,
        #     and `secret doctor --fix` cleans chunk #1 without touching the active secret!
        big_v2 = ("CHUNK-TIMEOUT-V2-" * 500)[:7900]
        big_v3 = ("CHUNK-TIMEOUT-V3-" * 500)[:7900]
        store.rotate("secret://project:dudu/SHRINK_KEY", big_v2)
        base_runner = self._make_apple_security_runner(stored, calls, fail_delete_acct=fail_del)
        timed_out_chunk: list[str] = []

        def chunk1_timeout_runner(argv, *, input_text=None, timeout=15.0):
            if argv[1:] == ["-i"] and input_text and "#1\"" in input_text and "#g2_" in input_text:
                m = re.search(r'-a "([^"]+)"', input_text)
                assert m is not None
                acct = m.group(1)
                timed_out_chunk.append(acct)
                fail_del.add(acct)
                res = base_runner(argv, input_text=input_text, timeout=timeout)
                del res
                raise subprocess.TimeoutExpired(argv, 15.0)
            return base_runner(argv, input_text=input_text, timeout=timeout)

        kb2 = KeychainBackend(runner=chunk1_timeout_runner, python_executable="/usr/local/bin/python3")
        ctx2 = make_ctx(tmp.name, secret_backend=kb2)
        store2 = SecretStore(ctx2)
        with self.assertRaises(Refused):
            store2.rotate("secret://project:dudu/SHRINK_KEY", big_v3)
        self.assertEqual(len(timed_out_chunk), 1)
        self.assertEqual(store2.get_value("secret://project:dudu/SHRINK_KEY")[2], big_v2)
        _, meta_after = store2.resolve("secret://project:dudu/SHRINK_KEY")
        self.assertIn(timed_out_chunk[0], meta_after.get("orphan_chunks") or [])

        fail_del.clear()
        fix_ctx2 = make_ctx(tmp.name, secret_backend=kb)
        rc_fix2 = _run_secret_cli(fix_ctx2, ["doctor", "--fix", "--json"])
        self.assertEqual(rc_fix2, 0, fix_ctx2.out.stdout + fix_ctx2.out.stderr)
        self.assertNotIn(("dudu", timed_out_chunk[0]), stored)
        self.assertEqual(store.get_value("secret://project:dudu/SHRINK_KEY")[2], big_v2)

    def test_orphan_chunk_cleanup_refuses_cross_account_or_primary_targets(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        stored: dict[tuple[str, str], bytes] = {}
        calls: list[tuple[list[str], str | None]] = []
        kb = KeychainBackend(
            runner=self._make_apple_security_runner(stored, calls),
            python_executable="/usr/local/bin/python3",
        )
        ctx = make_ctx(tmp.name, secret_backend=kb)
        store = SecretStore(ctx)
        store.set("secret://project:dudu/KEY_A", "val-a")
        store.set("secret://project:dudu/KEY_B", "val-b")
        stored[("dudu", "project:dudu/KEY_B#g1_deadbeef#0")] = b"dudu-chunk:AAAA"

        # Tamper index.json so KEY_A lists KEY_B's primary/chunk accounts and KEY_A's own primary account.
        for bad_orphan in (
            "project:dudu/KEY_B",
            "project:dudu/KEY_B#g1_deadbeef#0",
            "project:dudu/KEY_A",
            "global/OTHER#g1_deadbeef#0",
        ):
            with self.subTest(bad_orphan=bad_orphan):
                idx = json.loads(store.index_path.read_text(encoding="utf-8"))
                idx["secrets"]["project:dudu/KEY_A"]["orphan_chunks"] = [bad_orphan]
                store.index_path.write_text(json.dumps(idx), encoding="utf-8")
                with self.assertRaises(Refused):
                    store.audit_orphan_chunks(fix=True)
                with self.assertRaises(Refused):
                    store.rm("secret://project:dudu/KEY_A")
                # KEY_B, KEY_B's chunk, and KEY_A MUST remain 100% untouched!
                self.assertEqual(kb.get("keychain:dudu/project:dudu/KEY_B"), "val-b")
                self.assertEqual(kb.get("keychain:dudu/project:dudu/KEY_A"), "val-a")
                self.assertIn(("dudu", "project:dudu/KEY_B#g1_deadbeef#0"), stored)

    def test_keychain_orphan_chunk_cleanup_failure_tracked_and_repaired_by_doctor(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        stored: dict[tuple[str, str], bytes] = {}
        calls: list[tuple[list[str], str | None]] = []
        fail_del: set[str] = set()
        kb = KeychainBackend(
            runner=self._make_apple_security_runner(stored, calls, fail_delete_acct=fail_del),
            python_executable="/usr/local/bin/python3",
        )
        ctx = make_ctx(tmp.name, secret_backend=kb)
        store = SecretStore(ctx)
        v1 = ("ORPHAN-V1-" * 800)[:7900]
        v2 = ("ORPHAN-V2-" * 800)[:7900]
        store.set("secret://project:dudu/ORPH_KEY", v1)
        g1_chunk0 = next(acct for _, acct in stored if acct.startswith("project:dudu/ORPH_KEY#g1_") and acct.endswith("#0"))

        # Make deletion of old chunk #0 fail transiently during rotation.
        fail_del.add(g1_chunk0)
        rot_ctx = make_ctx(tmp.name, secret_backend=kb)
        rc_rot = _run_secret_cli(
            rot_ctx,
            ["rotate", "secret://project:dudu/ORPH_KEY", "--stdin"],
            stdin_text=v2,
        )
        self.assertEqual(rc_rot, 0)
        self.assertIn("orphan chunk", rot_ctx.out.stderr)
        _, meta = store.resolve("secret://project:dudu/ORPH_KEY")
        self.assertEqual(meta.get("orphan_chunks"), [g1_chunk0])
        self.assertEqual(store.get_value("secret://project:dudu/ORPH_KEY")[2], v2)

        # `secret doctor` (without --fix) reports the pending orphan chunk as an issue!
        doc_ctx = make_ctx(tmp.name, secret_backend=kb)
        rc_doc = _run_secret_cli(doc_ctx, ["doctor", "--json"])
        self.assertEqual(rc_doc, 1)
        doc_data = json.loads(doc_ctx.out.stdout)
        self.assertFalse(doc_data["ok"])
        self.assertEqual(doc_data["orphan_chunks"]["pending"][0]["chunks"], [g1_chunk0])

        # Once transient failure clears, `secret doctor --fix` cleans up the orphan chunk and clears index metadata!
        fail_del.clear()
        fix_ctx = make_ctx(tmp.name, secret_backend=kb)
        rc_fix = _run_secret_cli(fix_ctx, ["doctor", "--fix", "--json"])
        self.assertEqual(rc_fix, 0, fix_ctx.out.stdout + fix_ctx.out.stderr)
        fix_data = json.loads(fix_ctx.out.stdout)
        self.assertTrue(fix_data["ok"])
        self.assertEqual(fix_data["orphan_chunks"]["cleaned"][0]["chunks"], [g1_chunk0])
        self.assertNotIn(("dudu", g1_chunk0), stored)
        _, meta_clean = store.resolve("secret://project:dudu/ORPH_KEY")
        self.assertNotIn("orphan_chunks", meta_clean)

    def test_keychain_chunk_delete_failure_preserves_index_for_idempotent_retry(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        stored: dict[tuple[str, str], bytes] = {}
        calls: list[tuple[list[str], str | None]] = []
        fail_del: set[str] = set()
        kb = KeychainBackend(
            runner=self._make_apple_security_runner(stored, calls, fail_delete_acct=fail_del),
            python_executable="/usr/local/bin/python3",
        )
        ctx = make_ctx(tmp.name, secret_backend=kb)
        store = SecretStore(ctx)
        big_val = ("DELETE-RETRY-PAYLOAD-" * 400)[:7900]
        store.set("secret://project:dudu/BIG_DEL", big_val)
        chunk1_acct = next(acct for _, acct in stored if acct.startswith("project:dudu/BIG_DEL#g1_") and acct.endswith("#1"))

        # Fail deletion of chunk #1 -> rm MUST fail, keep manifest and index entry intact.
        fail_del.add(chunk1_acct)
        with self.assertRaises(Refused):
            store.rm("secret://project:dudu/BIG_DEL")
        self.assertTrue(store.exists("secret://project:dudu/BIG_DEL"))
        self.assertIn(("dudu", "project:dudu/BIG_DEL"), stored)
        self.assertIn(("dudu", chunk1_acct), stored)

        # Retry after transient failure clears -> idempotently removes remaining chunks, manifest, and index entry.
        fail_del.clear()
        removed = store.rm("secret://project:dudu/BIG_DEL")
        self.assertEqual(removed["handle"], "secret://project:dudu/BIG_DEL")
        self.assertFalse(store.exists("secret://project:dudu/BIG_DEL"))
        self.assertFalse(any("BIG_DEL" in acct for _, acct in stored))

    def test_keychain_hex_safe_decoding_all_hex_b64_legacy_pem_and_0a_plaintext(self):
        stored: dict[tuple[str, str], bytes] = {}
        calls: list[tuple[list[str], str | None]] = []
        kb = KeychainBackend(
            runner=self._make_apple_security_runner(stored, calls),
            python_executable="/usr/local/bin/python3",
        )
        # 3000B UTF-8 whose base64 is literally `"ccac" * 1000` (100% lowercase hex characters!).
        hex_b64_utf8 = "q\u019c" * 1000
        self.assertEqual(len(hex_b64_utf8.encode("utf-8")), 3000)
        self.assertEqual(base64.b64encode(hex_b64_utf8.encode("utf-8")).decode("ascii"), "ccac" * 1000)
        ref_ccac = kb.put("project:dudu", "HEX_B64_CCAC", hex_b64_utf8)
        self.assertEqual(kb.get(ref_ccac), hex_b64_utf8)

        # Legacy raw multiline PEM stored directly in Keychain: Apple security -w outputs hex -> decoded cleanly!
        legacy_pem = "-----BEGIN EC PRIVATE KEY-----\nline1\nline2\n-----END EC PRIVATE KEY-----\n"
        stored[("dudu", "global/LEGACY_PEM")] = legacy_pem.encode("utf-8")
        self.assertEqual(kb.get("keychain:dudu/global/LEGACY_PEM"), legacy_pem)

        # Legacy plaintext `"0a"` and `"61620a63"` (pure hex whose bytes decode to `"ab\nc"`)
        # MUST be returned verbatim (never misdecoded into newlines)!
        stored[("dudu", "global/LEGACY_0A")] = b"0a"
        self.assertEqual(kb.get("keychain:dudu/global/LEGACY_0A"), "0a")
        stored[("dudu", "global/LEGACY_HEX_61620A63")] = b"61620a63"
        self.assertEqual(kb.get("keychain:dudu/global/LEGACY_HEX_61620A63"), "61620a63")

        # Explicit `0x` hex-prefixed value IS decoded cleanly.
        stored[("dudu", "global/EXPLICIT_0X")] = ("0x" + "line1\nline2".encode("utf-8").hex()).encode("ascii")
        self.assertEqual(kb.get("keychain:dudu/global/EXPLICIT_0X"), "line1\nline2")

        # Plain ASCII hex API token must also stay verbatim.
        hex_token = "deadbeef0123456789abcdef01234567"
        stored[("dudu", "global/HEX_TOKEN")] = hex_token.encode("ascii")
        self.assertEqual(kb.get("keychain:dudu/global/HEX_TOKEN"), hex_token)

        # Hex-encoded `dudu-b64:` output (if ever returned hex-encoded) still unwraps cleanly.
        encoded_wrapper = (B64_PREFIX + base64.b64encode("line1\nline2".encode("utf-8")).decode("ascii")).encode("ascii")
        stored[("dudu", "global/HEX_WRAPPED")] = encoded_wrapper.hex().encode("ascii")
        self.assertEqual(kb.get("keychain:dudu/global/HEX_WRAPPED"), "line1\nline2")

        # And `dispatch` exact-value redaction MUST catch `61620a63` stored as a legacy raw item!
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        ctx = make_ctx(tmp.name, secret_backend=kb)
        store = SecretStore(ctx)
        store.set("secret://global/HEX_PASS", "placeholder")
        # Overwrite backend with raw legacy `61620a63` bytes (simulating pre-existing Keychain item).
        stored[("dudu", "global/HEX_PASS")] = b"61620a63"
        san_text, hits = brief_mod.replace_registered_secrets_for(ctx, "password is 61620a63 here")
        self.assertEqual(san_text, "password is secret://global/HEX_PASS here")
        self.assertEqual(hits, ["secret://global/HEX_PASS"])


class StoreMetadataAndAuditTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.backend = MemorySecretBackend()
        self.ctx = make_ctx(self.tmp.name, secret_backend=self.backend)
        self.store = SecretStore(self.ctx)

    def test_index_and_audit_permissions_schema_and_zero_plaintext(self):
        meta = self.store.set(
            "secret://project:demo/API_KEY",
            SYNTH_API_KEY,
            allow_task=True,
            allow_services=["api"],
            allow_machines=["dev"],
            requester=Principal.user("demo"),
        )
        self.assertEqual(meta["name"], "API_KEY")
        self.assertEqual(meta["scope"], "project:demo")
        self.assertEqual(meta["backend"], "keychain")
        self.assertEqual(meta["ref"], "keychain:dudu/project:demo/API_KEY")
        self.assertEqual(meta["fp8"], fingerprint8(SYNTH_API_KEY))
        self.assertEqual(meta["allow"], {"tasks": True, "services": ["api"], "machines": ["dev"]})
        self.assertNotIn(SYNTH_API_KEY, json.dumps(meta))

        raw_index = self.store.index_path.read_text(encoding="utf-8")
        raw_audit = self.store.audit_path.read_text(encoding="utf-8")
        self.assertNotIn(SYNTH_API_KEY, raw_index)
        self.assertNotIn(SYNTH_API_KEY, raw_audit)

        if POSIX:
            self.assertEqual(stat.S_IMODE(self.store.dir.stat().st_mode), 0o700)
            self.assertEqual(stat.S_IMODE(self.store.index_path.stat().st_mode), 0o600)
            self.assertEqual(stat.S_IMODE(self.store.audit_path.stat().st_mode), 0o600)
            self.assertEqual(stat.S_IMODE(self.store.lock_path.stat().st_mode), 0o600)
            doc_report = audit_permissions(self.ctx.home, fix=False)
            self.assertTrue(doc_report["ok"], doc_report)

        # Scope priority: project:<slug> overrides global for bare NAME.
        self.store.set("secret://global/API_KEY", SYNTH_OPAQUE)
        h_proj, _, val_proj = self.store.get_value("API_KEY", default_project="demo")
        self.assertEqual(h_proj.canonical, "secret://project:demo/API_KEY")
        self.assertEqual(val_proj, SYNTH_API_KEY)
        h_glob, _, val_glob = self.store.get_value("API_KEY", default_project="other")
        self.assertEqual(h_glob.canonical, "secret://global/API_KEY")
        self.assertEqual(val_glob, SYNTH_OPAQUE)

        # Rotate changes fp8 and appends rotate audit entry.
        rotated = self.store.rotate("API_KEY", SYNTH_DB_URL, default_project="demo")
        self.assertEqual(rotated["fp8"], fingerprint8(SYNTH_DB_URL))
        self.assertNotEqual(rotated["fp8"], meta["fp8"])
        self.assertNotIn(SYNTH_DB_URL, self.store.index_path.read_text(encoding="utf-8"))
        self.assertNotIn(SYNTH_DB_URL, self.store.audit_path.read_text(encoding="utf-8"))

        # Remove deletes from backend and index.
        removed = self.store.rm("API_KEY", default_project="demo")
        self.assertEqual(removed["handle"], "secret://project:demo/API_KEY")
        with self.assertRaises(NotFound):
            self.store.resolve("secret://project:demo/API_KEY")
        self.assertEqual([a["action"] for a in self.store.read_audit()], ["set", "set", "rotate", "rm"])

    def test_corrupt_index_json_fails_closed_and_preserves_original_file(self):
        # Seed a valid secret first, then corrupt index.json.
        self.store.set("secret://global/EXISTING_KEY", SYNTH_API_KEY)
        self.backend.calls.clear()
        corrupt_cases = [
            "{not valid json",
            json.dumps({"version": 1, "secrets": ["not-a-dict"]}),
            json.dumps({"version": 1, "secrets": {"global/BAD": {"name": "BAD"}}}),
        ]
        for payload in corrupt_cases:
            with self.subTest(payload=payload[:30]):
                self.store.index_path.write_text(payload, encoding="utf-8")
                with self.assertRaises(Refused):
                    self.store.set("secret://global/NEW_KEY", SYNTH_OPAQUE)
                with self.assertRaises(Refused):
                    self.store.list()
                with self.assertRaises(Refused):
                    self.store.resolve("secret://global/EXISTING_KEY")
                with self.assertRaises(Refused):
                    self.store.load_exact_pairs()
                # Original corrupt index file MUST be preserved untouched, and backend.put must not run.
                self.assertEqual(self.store.index_path.read_text(encoding="utf-8"), payload)
                self.assertFalse(any(op == "put" for op, _ in self.backend.calls))


class TempSecretCleanupSafetyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        temp_root = mock.patch.object(tempfile, "tempdir", self.tmp.name)
        temp_root.start()
        self.addCleanup(temp_root.stop)
        self.ctx = make_ctx(self.tmp.name, secret_backend=MemorySecretBackend())

    @unittest.skipUnless(POSIX, "symlink/hardlink replacement test requires POSIX")
    def test_temp_file_symlink_replacement_does_not_corrupt_victim(self):
        victim = Path(self.tmp.name) / "victim.txt"
        victim_content = "IMPORTANT-HOST-FILE-DO-NOT-TOUCH\n"
        victim.write_text(victim_content, encoding="utf-8")

        script = textwrap.dedent(f"""\
            import os
            p = os.environ["SECRET_FILE"]
            os.unlink(p)
            os.symlink({str(victim)!r}, p)
        """)
        rc = run_with_secrets(
            self.ctx,
            [sys.executable, "-c", script],
            env_map={},
            file_map={"SECRET_FILE": SYNTH_API_KEY},
            redact_pairs=[("secret://global/K", SYNTH_API_KEY)],
        )
        self.assertEqual(rc, 0)
        self.assertEqual(victim.read_text(encoding="utf-8"), victim_content)

    @unittest.skipUnless(POSIX, "hardlink replacement test requires POSIX")
    def test_temp_file_hardlink_replacement_does_not_corrupt_or_unlink_victim(self):
        victim = Path(self.tmp.name) / "victim-hard.txt"
        victim_content = "HARDLINK-VICTIM-DATA-INTACT\n"
        victim.write_text(victim_content, encoding="utf-8")
        replaced_path_holder = Path(self.tmp.name) / "replaced-path.txt"

        script = textwrap.dedent(f"""\
            import os
            p = os.environ["SECRET_FILE"]
            os.unlink(p)
            os.link({str(victim)!r}, p)
            open({str(replaced_path_holder)!r}, "w").write(p)
        """)
        rc = run_with_secrets(
            self.ctx,
            [sys.executable, "-c", script],
            env_map={},
            file_map={"SECRET_FILE": SYNTH_API_KEY},
            redact_pairs=[("secret://global/K", SYNTH_API_KEY)],
        )
        self.assertEqual(rc, 0)
        self.assertEqual(victim.read_text(encoding="utf-8"), victim_content)
        replaced = Path(replaced_path_holder.read_text(encoding="utf-8"))
        # Cleanup must not unlink the non-matching inode placed by the child.
        self.assertTrue(replaced.exists())
        replaced.unlink()
        replaced.parent.rmdir()


class RedactorTests(unittest.TestCase):
    def test_exact_value_and_encoding_variants_redacted(self):
        red = Redactor([
            ("secret://project:demo/DB_URL", SYNTH_DB_URL),
            ("secret://project:demo/MULTI", SYNTH_MULTILINE),
        ])
        b64 = base64.b64encode(SYNTH_DB_URL.encode("utf-8")).decode("ascii")
        b64_nopad = b64.rstrip("=")
        b64_url = base64.urlsafe_b64encode(SYNTH_DB_URL.encode("utf-8")).decode("ascii")
        url_pct = urllib.parse.quote(SYNTH_DB_URL, safe="")
        json_esc = json.dumps(SYNTH_MULTILINE)[1:-1]

        sample = f"raw={SYNTH_DB_URL}\nb64={b64}\nnopad={b64_nopad}\nurlb64={b64_url}\npct={url_pct}\njson={json_esc}\n"
        out = red.redact_text(sample)
        for leaked in (SYNTH_DB_URL, SYNTH_MULTILINE, b64, b64_nopad, b64_url, url_pct, json_esc):
            self.assertNotIn(leaked, out)
        self.assertEqual(out.count("«secret://project:demo/DB_URL»"), 5)
        self.assertIn("«secret://project:demo/MULTI»", out)

    def test_streaming_across_1byte_chunks_and_overlapping_prefixes(self):
        short_sec = "prefix-secret-123"
        long_sec = "prefix-secret-123-extended-456"
        red = Redactor([
            ("secret://global/SHORT", short_sec),
            ("secret://global/LONG", long_sec),
        ])
        b64_long = base64.b64encode(long_sec.encode("utf-8")).decode("ascii")
        payload = f"start {long_sec} mid {short_sec} enc={b64_long} end {long_sec}".encode("utf-8")

        # Feed 1 byte at a time across every chunk boundary.
        stream = red.stream()
        chunks = [stream.feed(payload[i:i + 1]) for i in range(len(payload))]
        chunks.append(stream.flush())
        result = b"".join(chunks).decode("utf-8")

        self.assertNotIn(short_sec, result)
        self.assertNotIn(long_sec, result)
        self.assertNotIn(b64_long, result)
        self.assertEqual(
            result,
            "start «secret://global/LONG» mid «secret://global/SHORT» enc=«secret://global/LONG» end «secret://global/LONG»",
        )


class SecretCliTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.backend = MemorySecretBackend()
        self.repo = Path(self.tmp.name) / "demo-repo"
        self.repo.mkdir()

    def _ctx(self, **kwargs):
        return make_ctx(self.tmp.name, secret_backend=self.backend, **kwargs)

    def test_set_ls_rotate_rm_never_output_plaintext_and_enforce_d4_agent_policy(self):
        # Human with --stdin succeeds.
        ctx = self._ctx()
        rc = _run_secret_cli(
            ctx,
            ["set", "secret://project:demo/API_KEY", "--stdin", "--allow-task", "--allow-service", "web", "--json"],
            stdin_text=SYNTH_API_KEY + "\n",
        )
        self.assertEqual(rc, 0, ctx.out.stderr)
        data = json.loads(ctx.out.stdout)
        self.assertEqual(data["handle"], "secret://project:demo/API_KEY")
        self.assertEqual(data["fp8"], fingerprint8(SYNTH_API_KEY))
        self.assertEqual(data["allow"], {"tasks": True, "services": ["web"], "machines": []})
        self.assertNotIn(SYNTH_API_KEY, ctx.out.stdout + ctx.out.stderr)

        # Agent with --stdin is allowed (D4) and recorded in audit.
        agent_ctx = self._ctx(pane="hc:t9", env={"HC_TERMINAL_ID": "t9"})
        rc = _run_secret_cli(agent_ctx, ["set", "secret://global/GEN_PASS", "--stdin"], stdin_text=SYNTH_OPAQUE)
        self.assertEqual(rc, 0, agent_ctx.out.stderr)
        self.assertNotIn(SYNTH_OPAQUE, agent_ctx.out.stdout + agent_ctx.out.stderr)

        # Agent WITHOUT --stdin is refused (D4).
        agent_ctx2 = self._ctx(pane="hc:t9", env={"HC_TERMINAL_ID": "t9"})
        rc = _run_secret_cli(agent_ctx2, ["set", "secret://global/OTHER"])
        self.assertEqual(rc, 1)
        self.assertIn("--stdin", agent_ctx2.out.stderr)

        # `ls` reads metadata only (never calls backend.get).
        self.backend.calls.clear()
        ls_ctx = self._ctx()
        rc = _run_secret_cli(ls_ctx, ["ls", "--project", "demo", "--json"])
        self.assertEqual(rc, 0, ls_ctx.out.stderr)
        ls_data = json.loads(ls_ctx.out.stdout)
        self.assertEqual([r["handle"] for r in ls_data["secrets"]], ["secret://project:demo/API_KEY"])
        self.assertNotIn(SYNTH_API_KEY, ls_ctx.out.stdout)
        self.assertFalse(any(op == "get" for op, _ in self.backend.calls))

        # `rotate --stdin` updates fp8 without leaking plaintext.
        rot_ctx = self._ctx()
        rc = _run_secret_cli(rot_ctx, ["rotate", "secret://project:demo/API_KEY", "--stdin", "--json"], stdin_text=SYNTH_DB_URL)
        self.assertEqual(rc, 0, rot_ctx.out.stderr)
        rot_data = json.loads(rot_ctx.out.stdout)
        self.assertEqual(rot_data["fp8"], fingerprint8(SYNTH_DB_URL))
        self.assertNotIn(SYNTH_DB_URL, rot_ctx.out.stdout + rot_ctx.out.stderr)

        # `rm` deletes metadata + backend item.
        rm_ctx = self._ctx()
        rc = _run_secret_cli(rm_ctx, ["rm", "secret://project:demo/API_KEY"])
        self.assertEqual(rc, 0, rm_ctx.out.stderr)
        self.assertIn("removed secret://project:demo/API_KEY", rm_ctx.out.stdout)

    def test_ls_on_remote_machine_uses_hc_exec_and_strips_unexpected_value_fields(self):
        ctx = self._ctx(config={"machines": {"dev": {"pm": "python3 ~/pm.py"}}})
        recorded: list[tuple[list[str], str]] = []

        def fake_hc_exec(argv, *, on="", cwd="", timeout=60, stdin=None):
            del cwd, timeout, stdin
            recorded.append((list(argv), on))
            return {
                "code": 0,
                "stdout": json.dumps({
                    "secrets": [{
                        "name": "DEPLOY_KEY",
                        "scope": "machine:dev",
                        "backend": "keychain",
                        "ref": "keychain:dudu/machine:dev/DEPLOY_KEY",
                        "fp8": "12345678",
                        "created": "2026-12-06T00:00:00Z",
                        "rotated": "2026-12-06T00:00:00Z",
                        "used_by": [],
                        "allow": {"tasks": False, "services": [], "machines": ["dev"]},
                        "value": SYNTH_API_KEY,  # rogue field must be stripped
                    }],
                }),
                "stderr": "",
            }

        ctx.hc.exec = fake_hc_exec
        rc = _run_secret_cli(ctx, ["ls", "--on", "dev", "--json"])
        self.assertEqual(rc, 0, ctx.out.stderr)
        self.assertEqual(recorded[0][1], "dev")
        self.assertIn("secret ls --json", " ".join(recorded[0][0]))
        self.assertNotIn(SYNTH_API_KEY, ctx.out.stdout)
        payload = json.loads(ctx.out.stdout)
        self.assertEqual(payload["machine"], "dev")
        self.assertEqual(payload["secrets"][0]["handle"], "secret://machine:dev/DEPLOY_KEY")
        self.assertNotIn("value", payload["secrets"][0])

    def test_secret_run_redacts_stdout_stderr_preserves_exit_code_and_cleans_tempfiles(self):
        ctx = self._ctx()
        store = SecretStore(ctx)
        store.set("secret://project:demo/API_KEY", SYNTH_API_KEY, allow_task=True)
        store.set("secret://global/GCP_JSON", SYNTH_MULTILINE, allow_task=True)

        toml_path = Path(self.tmp.name) / "secrets.toml"
        toml_path.write_text(
            '[env]\nAPI_KEY = "secret://project:demo/API_KEY"\n\n[files]\nGCP_PATH = "secret://global/GCP_JSON"\n',
            encoding="utf-8",
        )
        script = textwrap.dedent("""\
            import base64, os, pathlib, sys, urllib.parse
            val = os.environ["API_KEY"]
            fpath = pathlib.Path(os.environ["GCP_PATH"])
            fval = fpath.read_text(encoding="utf-8")
            # Split secret across writes to exercise streaming redactor
            sys.stdout.write("OUT=" + val[:10])
            sys.stdout.flush()
            sys.stdout.write(val[10:] + " B64=" + base64.b64encode(val.encode()).decode() + "\\n")
            sys.stdout.write("FILE_PATH=" + str(fpath) + " MODE=" + oct(fpath.stat().st_mode & 0o777) + "\\n")
            sys.stdout.write("FVAL=" + fval + "\\n")
            sys.stderr.write("ERR=" + urllib.parse.quote(val, safe="") + "\\n")
            sys.exit(42)
        """)
        rc = _run_secret_cli(
            ctx,
            ["run", "--project", "demo", "--from", str(toml_path), "--", sys.executable, "-c", script],
        )
        self.assertEqual(rc, 42)
        combined = ctx.out.stdout + ctx.out.stderr
        self.assertNotIn(SYNTH_API_KEY, combined)
        self.assertNotIn(SYNTH_MULTILINE, combined)
        self.assertIn("OUT=«secret://project:demo/API_KEY»", ctx.out.stdout)
        self.assertIn("B64=«secret://project:demo/API_KEY»", ctx.out.stdout)
        self.assertIn("FVAL=«secret://global/GCP_JSON»", ctx.out.stdout)
        self.assertIn("ERR=«secret://project:demo/API_KEY»", ctx.out.stderr)

        # Temp file was 0600 and deleted after process exit.
        m = re.search(r"FILE_PATH=(\S+) MODE=(0o[0-7]+)", ctx.out.stdout)
        self.assertIsNotNone(m, ctx.out.stdout)
        if POSIX:
            self.assertEqual(m.group(2), "0o600")
        self.assertFalse(Path(m.group(1)).exists())

        # Audit log recorded run without plaintext.
        audits = [a for a in store.read_audit() if a["action"] == "run"]
        self.assertEqual(len(audits), 2)
        self.assertNotIn(SYNTH_API_KEY, store.audit_path.read_text(encoding="utf-8"))

    def test_no_redact_allowed_only_for_human_tty_and_refused_for_agents(self):
        ctx = self._ctx()
        SecretStore(ctx).set("secret://global/API_KEY", SYNTH_API_KEY, allow_task=True)

        # Agent caller refused --no-redact.
        agent_ctx = self._ctx(pane="hc:t5", env={"HC_TERMINAL_ID": "t5"})
        rc = _run_secret_cli(
            agent_ctx,
            ["run", "--env", "API_KEY=secret://global/API_KEY", "--no-redact", "--", sys.executable, "-c", "import os; print(os.environ['API_KEY'])"],
        )
        self.assertEqual(rc, 1)
        self.assertIn("--no-redact", agent_ctx.out.stderr)
        self.assertNotIn(SYNTH_API_KEY, agent_ctx.out.stdout + agent_ctx.out.stderr)

        # Human caller without TTY refused --no-redact.
        with mock.patch.object(approvals_cmd, "agent_ancestors", _no_ancestors), \
             mock.patch.object(approvals_cmd, "_open_tty", _no_tty):
            rc = _run_secret_cli(
                ctx,
                ["run", "--env", "API_KEY=secret://global/API_KEY", "--no-redact", "--", sys.executable, "-c", "import os; print(os.environ['API_KEY'])"],
            )
            self.assertEqual(rc, 1)
            self.assertNotIn(SYNTH_API_KEY, ctx.out.stdout)

        # Human caller with interactive TTY allowed --no-redact.
        ctx_ok = self._ctx()
        tty = _FakeTty()
        with mock.patch.object(approvals_cmd, "agent_ancestors", _no_ancestors), \
             mock.patch.object(approvals_cmd, "_open_tty", lambda: tty.open()):
            rc = _run_secret_cli(
                ctx_ok,
                ["run", "--env", "API_KEY=secret://global/API_KEY", "--no-redact", "--", sys.executable, "-c", "import os; print(os.environ['API_KEY'])"],
            )
            self.assertEqual(rc, 0, ctx_ok.out.stderr)
            self.assertIn(SYNTH_API_KEY, ctx_ok.out.stdout)

    def test_secret_export_requires_human_tty_onetime_code_and_rejects_agents(self):
        ctx = self._ctx()
        store = SecretStore(ctx)
        store.set("secret://global/API_KEY", SYNTH_API_KEY)

        # Agent caller unconditionally refused.
        agent_ctx = self._ctx(pane="hc:t1", env={"HC_TERMINAL_ID": "t1"})
        rc = _run_secret_cli(agent_ctx, ["export", "secret://global/API_KEY"])
        self.assertEqual(rc, 1)
        self.assertNotIn(SYNTH_API_KEY, agent_ctx.out.stdout + agent_ctx.out.stderr)

        # Human shell started by agent ancestor refused.
        ctx_anc = self._ctx()
        with mock.patch.object(approvals_cmd, "agent_ancestors", _claude_ancestors):
            rc = _run_secret_cli(ctx_anc, ["export", "secret://global/API_KEY"])
        self.assertEqual(rc, 1)
        self.assertNotIn(SYNTH_API_KEY, ctx_anc.out.stdout + ctx_anc.out.stderr)

        # Human with wrong TTY code refused.
        ctx_wrong = self._ctx()
        wrong_tty = _FakeTty(override_answer="WRONG1")
        with mock.patch.object(approvals_cmd, "agent_ancestors", _no_ancestors), \
             mock.patch.object(approvals_cmd, "_open_tty", lambda: wrong_tty.open()):
            rc = _run_secret_cli(ctx_wrong, ["export", "secret://global/API_KEY"])
        self.assertEqual(rc, 1)
        self.assertNotIn(SYNTH_API_KEY, ctx_wrong.out.stdout + ctx_wrong.out.stderr)
        # Prompt on TTY showed metadata only, never plaintext.
        self.assertNotIn(SYNTH_API_KEY, "".join(wrong_tty.written))

        # Human with matching TTY code succeeds and records export audit.
        ctx_ok = self._ctx()
        ok_tty = _FakeTty()
        with mock.patch.object(approvals_cmd, "agent_ancestors", _no_ancestors), \
             mock.patch.object(approvals_cmd, "_open_tty", lambda: ok_tty.open()):
            rc = _run_secret_cli(ctx_ok, ["export", "secret://global/API_KEY"])
        self.assertEqual(rc, 0, ctx_ok.out.stderr)
        self.assertEqual(ctx_ok.out.stdout.strip(), SYNTH_API_KEY)
        self.assertIn("export", [a["action"] for a in store.read_audit()])
        self.assertNotIn(SYNTH_API_KEY, store.audit_path.read_text(encoding="utf-8"))

    def test_secret_check_detects_registered_nonpattern_exact_value(self):
        ctx = self._ctx()
        SecretStore(ctx).set("secret://global/OPAQUE_KEY", SYNTH_OPAQUE)
        rc = _run_secret_cli(ctx, ["check", "--stdin", "--json"], stdin_text=f"token={SYNTH_OPAQUE}\n")
        self.assertEqual(rc, 1)
        out = json.loads(ctx.out.stdout)
        self.assertFalse(out["ok"])
        self.assertEqual(out["findings"][0]["kind"], "registered_secret")
        self.assertEqual(out["findings"][0]["suggested_ref"], "secret://global/OPAQUE_KEY")
        self.assertNotIn(SYNTH_OPAQUE, ctx.out.stdout)

    def test_secret_run_redacts_non_injected_registered_secrets_and_fails_closed_on_backend_error(self):
        ctx = self._ctx()
        store = SecretStore(ctx)
        store.set("secret://project:demo/INJECTED", SYNTH_API_KEY, allow_task=True)
        store.set("secret://global/OTHER_GLOBAL", SYNTH_OPAQUE)
        store.set("secret://project:demo/OTHER_PROJ", SYNTH_DB_URL)

        script = textwrap.dedent(f"""\
            import os, sys
            print("INJ=" + os.environ["INJECTED"])
            print("OTH_G=" + {SYNTH_OPAQUE!r})
            sys.stderr.write("OTH_P=" + {SYNTH_DB_URL!r} + "\\n")
        """)
        rc = _run_secret_cli(
            ctx,
            ["run", "--project", "demo", "--env", "INJECTED=secret://project:demo/INJECTED", "--", sys.executable, "-c", script],
        )
        self.assertEqual(rc, 0, ctx.out.stderr)
        combined = ctx.out.stdout + ctx.out.stderr
        for leaked in (SYNTH_API_KEY, SYNTH_OPAQUE, SYNTH_DB_URL):
            self.assertNotIn(leaked, combined)
        self.assertIn("INJ=«secret://project:demo/INJECTED»", ctx.out.stdout)
        self.assertIn("OTH_G=«secret://global/OTHER_GLOBAL»", ctx.out.stdout)
        self.assertIn("OTH_P=«secret://project:demo/OTHER_PROJ»", ctx.out.stderr)

        # If backend read fails for a registered secret, `secret run` and `secret check` MUST fail closed.
        self.backend.delete("keychain:dudu/global/OTHER_GLOBAL")
        ctx_fail = self._ctx()
        rc_fail = _run_secret_cli(
            ctx_fail,
            ["run", "--project", "demo", "--env", "INJECTED=secret://project:demo/INJECTED", "--", sys.executable, "-c", "print('should-not-run')"],
        )
        self.assertEqual(rc_fail, 1)
        self.assertNotIn("should-not-run", ctx_fail.out.stdout)
        self.assertIn("failing closed", ctx_fail.out.stderr)

        ctx_chk = self._ctx()
        rc_chk = _run_secret_cli(ctx_chk, ["check", "--stdin"], stdin_text="clean text\n")
        self.assertEqual(rc_chk, 1)
        self.assertIn("failing closed", ctx_chk.out.stderr)

    def test_unbound_agent_cannot_bypass_secret_use_approval(self):
        ctx = self._ctx()
        store = SecretStore(ctx)
        store.set("secret://global/LOCKED_KEY", SYNTH_API_KEY)  # allow.tasks is False

        # Case A: agent terminal (`hc:t9`) not bound to any PM or task -> MUST NOT be treated as user!
        unbound_pane = self._ctx(pane="hc:t9", env={"HC_TERMINAL_ID": "t9"})
        rc1 = _run_secret_cli(
            unbound_pane,
            ["run", "--env", "K=secret://global/LOCKED_KEY", "--", sys.executable, "-c", "print('LEAK')"],
        )
        self.assertEqual(rc1, 1)
        self.assertNotIn("LEAK", unbound_pane.out.stdout)
        self.assertIn("not allowed", unbound_pane.out.stderr)

        # Case B: agent env var (`AI_AGENT=1`) without pane or task -> MUST NOT be treated as user!
        unbound_env = self._ctx(env={"AI_AGENT": "1"})
        rc2 = _run_secret_cli(
            unbound_env,
            ["run", "--env", "K=secret://global/LOCKED_KEY", "--", sys.executable, "-c", "print('LEAK')"],
        )
        self.assertEqual(rc2, 1)
        self.assertNotIn("LEAK", unbound_env.out.stdout)
        self.assertIn("not allowed", unbound_env.out.stderr)

        # Once explicitly allowed with --allow-task, unbound agent can run and audit records role="agent" (not "user").
        store.grant_allow("secret://global/LOCKED_KEY", tasks=True)
        unbound_ok = self._ctx(pane="hc:t9", env={"HC_TERMINAL_ID": "t9"})
        rc3 = _run_secret_cli(
            unbound_ok,
            ["run", "--env", "K=secret://global/LOCKED_KEY", "--", sys.executable, "-c", "import os; print('OK=' + os.environ['K'])"],
        )
        self.assertEqual(rc3, 0, unbound_ok.out.stderr)
        self.assertIn("OK=«secret://global/LOCKED_KEY»", unbound_ok.out.stdout)
        run_audits = [a for a in store.read_audit() if a["action"] == "run"]
        self.assertEqual(run_audits[-1]["requester"]["role"], "agent")
        self.assertEqual(run_audits[-1]["requester"]["actor_id"], "agent:hc:t9")


class ServiceDispatchApprovalIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.backend = MemorySecretBackend()
        self.repo = Path(self.tmp.name) / "demo"
        self.repo.mkdir()
        self.ctx = make_ctx(self.tmp.name, secret_backend=self.backend)
        self.ctx.store.change_registration(
            "demo",
            lambda _: {
                "slug": "demo",
                "repo": str(self.repo),
                "name": "pm-demo",
                "pane": "hc:t1",
                "runtime": "hc",
                "folders": [{"alias": "demo", "path": str(self.repo)}],
            },
        )
        self.ctx.hc.terminals["t1"] = {
            "state": "live",
            "labels": {"pm": "demo"},
        }

    def test_service_start_records_env_refs_wraps_in_secret_run_and_blocks_plaintext(self):
        store = SecretStore(self.ctx)
        store.set("secret://project:demo/API_KEY", SYNTH_API_KEY, allow_services=["api"])
        store.set("secret://global/DB_URL", SYNTH_DB_URL, allow_services=["api"])

        toml_path = self.repo / "secrets.toml"
        toml_path.write_text('[env]\nDB_URL = "secret://global/DB_URL"\n', encoding="utf-8")

        services = Services(self.ctx, self.repo, slug="demo")
        with mock.patch("pmlib.project.services.process_started", lambda pid: f"started-{pid}"):
            rec = services.start(
                "api",
                [sys.executable, "-c", "print('ok')"],
                cwd=self.repo,
                secrets_file=toml_path,
                env_specs=["API_KEY=secret://project:demo/API_KEY"],
            )
        self.assertEqual(
            rec["env_refs"],
            {"API_KEY": "secret://project:demo/API_KEY", "DB_URL": "secret://global/DB_URL"},
        )
        # services.json has env_refs ONLY, zero plaintext!
        raw_services = services.path.read_text(encoding="utf-8")
        self.assertNotIn(SYNTH_API_KEY, raw_services)
        self.assertNotIn(SYNTH_DB_URL, raw_services)
        self.assertIn("secret://project:demo/API_KEY", raw_services)

        # Launch argv wraps command in `secret run` without plaintext in argv.
        self.assertEqual(len(self.ctx.procs.detached), 1)
        launched = self.ctx.procs.detached[0]["argv"]
        self.assertIn("secret", launched)
        self.assertIn("run", launched)
        self.assertIn("--service", launched)
        self.assertNotIn(SYNTH_API_KEY, " ".join(launched))
        self.assertNotIn(SYNTH_DB_URL, " ".join(launched))

        # Plaintext --env is refused.
        with self.assertRaises(Refused) as err:
            services.start("bad", ["echo", "hi"], cwd=self.repo, env_specs=[f"API_KEY={SYNTH_API_KEY}"])
        self.assertNotIn(SYNTH_API_KEY, str(err.exception))

    @unittest.skipUnless(POSIX, "real detached process group test requires POSIX")
    def test_real_detached_service_redacts_log_with_mock_keychain_subprocess(self):
        """End-to-end real subprocess test using sitecustomize fake Keychain (never touches real OS Keychain)."""
        sub_tmp = tempfile.TemporaryDirectory()
        self.addCleanup(sub_tmp.cleanup)
        root = Path(sub_tmp.name)
        pm_home = root / "pm_home"
        repo = root / "svcproj"
        repo.mkdir()
        kc_file = root / "fake-keychain.json"
        site_dir = root / "site"
        site_dir.mkdir()
        (site_dir / "sitecustomize.py").write_text(
            textwrap.dedent(f"""\
                import json
                from pathlib import Path
                from pmlib.errors import NotFound, Refused
                from pmlib.secrets import backend as _b

                _KC = Path({str(kc_file)!r})

                class _FileMockBackend(_b.SecretBackend):
                    name = "keychain"
                    def make_ref(self, scope, name):
                        return f"keychain:dudu/{{scope}}/{{name}}"
                    def _load(self):
                        return json.loads(_KC.read_text("utf-8")) if _KC.is_file() else {{}}
                    def _save(self, data):
                        _KC.write_text(json.dumps(data), "utf-8")
                    def put(self, scope, name, value):
                        data = self._load()
                        ref = self.make_ref(scope, name)
                        data[ref] = value
                        self._save(data)
                        return ref
                    def get(self, ref):
                        data = self._load()
                        if ref not in data:
                            raise NotFound(ref)
                        return data[ref]
                    def delete(self, ref):
                        data = self._load()
                        if ref in data:
                            del data[ref]
                            self._save(data)
                            return True
                        return False
                    def list(self):
                        return sorted(self._load().keys())

                _orig_resolve = _b.resolve_backend
                def _patched_resolve(ctx, backend_name="keychain"):
                    if getattr(ctx, "secret_backend", None) is not None:
                        return _orig_resolve(ctx, backend_name)
                    return _FileMockBackend()
                _b.resolve_backend = _patched_resolve
            """),
            encoding="utf-8",
        )
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": str(root),
            "PM_HOME": str(pm_home),
            "PYTHONPATH": str(site_dir) + os.pathsep + str(SCRIPTS_DIR),
        }

        # 1. Register secret via CLI --stdin (with --allow-service so agent-started service is authorized)
        set_proc = subprocess.run(
            [
                sys.executable, str(PM_LAUNCHER), "secret", "set",
                "secret://project:svcproj/API_KEY", "--stdin", "--allow-service", "demo-svc",
            ],
            input=SYNTH_API_KEY + "\n",
            env=env,
            cwd=str(repo),
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(set_proc.returncode, 0, set_proc.stderr)
        self.assertNotIn(SYNTH_API_KEY, set_proc.stdout + set_proc.stderr)

        # 2. Start detached service while inheriting `AI_AGENT=1`: verified ledger record MUST allow it!
        agent_env = {**env, "AI_AGENT": "1"}
        svc_code = (
            "import base64, os, sys, time; "
            "v = os.environ['API_KEY']; "
            "print('SVC_RAW=' + v, flush=True); "
            "print('SVC_B64=' + base64.b64encode(v.encode()).decode(), flush=True); "
            "time.sleep(30)"
        )
        start_proc = subprocess.run(
            [
                sys.executable, str(PM_LAUNCHER), "service", "start", "demo-svc",
                "--repo", str(repo),
                "--env", "API_KEY=secret://project:svcproj/API_KEY",
                "--", sys.executable, "-c", svc_code,
            ],
            env=agent_env,
            cwd=str(repo),
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(start_proc.returncode, 0, start_proc.stderr)
        log_path = pm_home / "projects" / "svcproj" / "services" / "demo-svc.log"
        svc_json = pm_home / "projects" / "svcproj" / "services.json"

        try:
            deadline = time.monotonic() + 10.0
            log_text = ""
            while time.monotonic() < deadline:
                if log_path.is_file():
                    log_text = log_path.read_text(encoding="utf-8", errors="replace")
                    if "SVC_B64=" in log_text:
                        break
                time.sleep(0.1)
            self.assertIn("SVC_RAW=«secret://project:svcproj/API_KEY»", log_text)
            self.assertIn("SVC_B64=«secret://project:svcproj/API_KEY»", log_text)
            self.assertNotIn(SYNTH_API_KEY, log_text)
            self.assertNotIn(base64.b64encode(SYNTH_API_KEY.encode()).decode(), log_text)

            raw_json = svc_json.read_text(encoding="utf-8")
            self.assertNotIn(SYNTH_API_KEY, raw_json)
            self.assertIn("env_refs", raw_json)
        finally:
            subprocess.run(
                [sys.executable, str(PM_LAUNCHER), "service", "stop", "demo-svc", "--repo", str(repo)],
                env=env,
                cwd=str(repo),
                capture_output=True,
                text=True,
                timeout=15,
            )

    def test_dispatch_replaces_registered_exact_values_and_appends_required_secrets_hint(self):
        store = SecretStore(self.ctx)
        store.set("secret://project:demo/API_KEY", SYNTH_API_KEY, allow_task=True)
        store.set("secret://global/DB_URL", SYNTH_DB_URL, allow_task=True)

        # Also declare a secret in projects/demo/secrets.toml.
        toml_path = self.ctx.home.project("demo").secrets_toml
        toml_path.parent.mkdir(parents=True, exist_ok=True)
        toml_path.write_text('[env]\nDATABASE_URL = "secret://global/DB_URL"\n', encoding="utf-8")

        # 1. Brief with registered exact secret -> replaced with handle (NOT rejected), hint appended!
        task_id = "demo-secret-task"
        task_path = self.ctx.home.task(task_id)
        task_path.parent.mkdir(parents=True, exist_ok=True)
        task_path.write_text(json.dumps({
            "id": task_id,
            "title": "Use registered key",
            "repo": str(self.repo),
            "project_slug": "demo",
            "status": "in_progress",
        }), encoding="utf-8")
        sent_path = brief_mod.keep_sent_for(
            self.ctx,
            task_id,
            f"Deploy using key {SYNTH_API_KEY} in staging.",
        )
        sent_text = sent_path.read_text(encoding="utf-8")
        self.assertNotIn(SYNTH_API_KEY, sent_text)
        self.assertIn("secret://project:demo/API_KEY", sent_text)
        self.assertIn("secret://global/DB_URL", sent_text)
        self.assertIn("secret run -- <cmd>", sent_text)
        self.assertTrue("Required secrets:" in sent_text or "需要的密钥：" in sent_text)

        # 2. Brief with UNREGISTERED suspected secret -> STILL rejected with SecretDetected!
        with self.assertRaises(SecretDetected):
            brief_mod.keep_sent_for(self.ctx, task_id, f"Leak unregistered {SYNTH_UNREGISTERED}")

        # 3. Workers.dispatch dry-run with registered exact secret in --ask (NO --title/--label):
        #    MUST replace plaintext BEFORE deriving title, label, name, and brief_preview!
        workers = Workers(self.ctx)
        req_san = DispatchRequest(
            repo=str(self.repo),
            here=True,
            ask=f"Use {SYNTH_API_KEY} to call staging",
            dry_run=True,
        )
        res = workers.dispatch(req_san)
        self.assertIsNotNone(res.dry_run_plan)
        plan_json = json.dumps(res.dry_run_plan, ensure_ascii=False)
        self.assertNotIn(SYNTH_API_KEY, plan_json)
        self.assertNotIn(SYNTH_API_KEY[:18], req_san.title or "")
        self.assertNotIn(SYNTH_API_KEY[:18], req_san.label or "")
        self.assertNotIn(SYNTH_API_KEY[:18], res.dry_run_plan["name"])
        self.assertIn("secret://project:demo/API_KEY", res.dry_run_plan["brief_preview"])
        # And writing the thin brief using the derived label produces a clean filename.
        thin_path = write_thin_brief_for(self.ctx, req_san.label, res.dry_run_plan["brief_preview"])
        self.assertTrue(thin_path.name.startswith("thin-"))
        self.assertNotIn(SYNTH_API_KEY[:18], thin_path.name)
        self.assertNotIn(SYNTH_API_KEY, thin_path.read_text(encoding="utf-8"))

        # 4. Explicit `--name` containing registered secret is sanitized, and unregistered secret is rejected!
        req_named = DispatchRequest(
            title="normal task",
            name=f"w-{SYNTH_API_KEY}",
            repo=str(self.repo),
            here=True,
            ask="run check",
            dry_run=True,
        )
        res_named = workers.dispatch(req_named)
        self.assertIsNotNone(res_named.dry_run_plan)
        self.assertNotIn(SYNTH_API_KEY, json.dumps(res_named.dry_run_plan, ensure_ascii=False))
        self.assertNotIn(SYNTH_API_KEY[:18], req_named.name or "")
        self.assertNotIn(SYNTH_API_KEY[:18], res_named.dry_run_plan["name"])

        for bad_name in (SYNTH_UNREGISTERED, f"w-{SYNTH_UNREGISTERED}"):
            with self.subTest(bad_name=bad_name[:12]):
                with self.assertRaises(SecretDetected):
                    workers.dispatch(DispatchRequest(
                        title="normal task",
                        name=bad_name,
                        repo=str(self.repo),
                        here=True,
                        ask="run check",
                        dry_run=True,
                    ))

        # 4b. Unrelated `projects/demo/secrets.toml` MUST NOT mangle normal Chinese `--label`/`--name`/`--tab`!
        req_zh = DispatchRequest(
            title="正常中文任务",
            label="测试队列",
            name="构建服务",
            tab="测试队列",
            repo=str(self.repo),
            here=True,
            ask="执行常规构建检查",
            dry_run=True,
        )
        res_zh = workers.dispatch(req_zh)
        self.assertIsNotNone(res_zh.dry_run_plan)
        self.assertEqual(req_zh.label, "测试队列")
        self.assertEqual(req_zh.name, "构建服务")
        self.assertEqual(req_zh.tab, "测试队列")
        self.assertEqual(res_zh.dry_run_plan["name"], "构建服务")

        # 5. Unregistered secret in --ask (with no --title) MUST be rejected before title/label derivation.
        with self.assertRaises(SecretDetected):
            workers.dispatch(DispatchRequest(
                repo=str(self.repo),
                here=True,
                ask=f"Use {SYNTH_UNREGISTERED} to call staging",
                dry_run=True,
            ))

        # 6. Backend read failure during dispatch MUST fail-closed (never silently skip redaction & write plaintext).
        self.backend.delete("keychain:dudu/project:demo/API_KEY")
        fail_task = "demo-fail-closed"
        with self.assertRaises(Refused) as err:
            brief_mod.keep_sent_for(self.ctx, fail_task, f"Plaintext {SYNTH_API_KEY} must not land on disk")
        self.assertIn("failing closed", str(err.exception))
        self.assertFalse((self.ctx.home.sent_dir / f"{fail_task}.md").exists())

    def test_approval_secret_use_and_export_tools_and_allow_writeback(self):
        store = SecretStore(self.ctx)
        store.set("secret://project:demo/API_KEY", SYNTH_API_KEY)

        box = Approvals(self.ctx, "demo")

        # Plaintext or forbidden `value` key in secret.use / secret.export args is rejected!
        with self.assertRaises(Refused):
            box.request(
                requester="pm",
                tool=SECRET_USE_TOOL,
                args={"handle": "secret://project:demo/API_KEY", "value": SYNTH_API_KEY},
                reason="bad",
            )
        with self.assertRaises(Refused):
            box.request(
                requester="pm",
                tool=SECRET_EXPORT_TOOL,
                args=SYNTH_API_KEY,
                reason="bad",
            )

        # Valid `secret.export` approval request contains handle only on card.
        exp_ap = box.request(
            requester="pm",
            tool=SECRET_EXPORT_TOOL,
            args={"handle": "secret://project:demo/API_KEY"},
            risk="critical",
            reason="need user to verify key rotation",
        )
        title, card_text = request_card(self.ctx, {**exp_ap, "args": exp_ap["args_canonical"]})
        self.assertIn("secret.export", title)
        self.assertIn("secret://project:demo/API_KEY", card_text)
        self.assertNotIn(SYNTH_API_KEY, card_text)

        # Agent calling `secret run` without allow.tasks creates a `secret.use` approval and refuses.
        pm_ctx = make_ctx(
            self.tmp.name,
            pane="hc:t1",
            hc_terminal="t1",
            secret_backend=self.backend,
            hc=self.ctx.hc,
        )
        rc = _run_secret_cli(
            pm_ctx,
            ["run", "--project", "demo", "--env", "API_KEY=secret://project:demo/API_KEY", "--", sys.executable, "-c", "print('hi')"],
        )
        self.assertEqual(rc, 1)
        self.assertIn("secret.use", pm_ctx.out.stderr)
        open_aps = [r for r in box.list() if r["tool"] == SECRET_USE_TOOL]
        self.assertEqual(len(open_aps), 1)
        use_ap_id = open_aps[0]["id"]

        # Approving `secret.use` writes `allow.tasks = True` into index.json!
        box.decide(use_ap_id, "approved", by="user")
        _, meta_after = store.resolve("secret://project:demo/API_KEY")
        self.assertTrue(meta_after["allow"]["tasks"])

        # Now PM's `secret run` succeeds and redacts output!
        pm_ctx2 = make_ctx(
            self.tmp.name,
            pane="hc:t1",
            hc_terminal="t1",
            secret_backend=self.backend,
            hc=self.ctx.hc,
        )
        rc = _run_secret_cli(
            pm_ctx2,
            [
                "run", "--project", "demo", "--env", "API_KEY=secret://project:demo/API_KEY",
                "--", sys.executable, "-c", "import os; print('GOT=' + os.environ['API_KEY'])",
            ],
        )
        self.assertEqual(rc, 0, pm_ctx2.out.stderr)
        self.assertIn("GOT=«secret://project:demo/API_KEY»", pm_ctx2.out.stdout)
        self.assertNotIn(SYNTH_API_KEY, pm_ctx2.out.stdout)

        # Service allow flow: agent calling `service start --env` without allow.services triggers `secret.use` for service.
        pm_ctx3 = make_ctx(
            self.tmp.name,
            pane="hc:t1",
            hc_terminal="t1",
            secret_backend=self.backend,
            hc=self.ctx.hc,
        )
        rc = _run_service_cli(
            pm_ctx3,
            [
                "start", "worker-svc", "--repo", str(self.repo),
                "--env", "API_KEY=secret://project:demo/API_KEY",
                "--", sys.executable, "-c", "print('svc')",
            ],
        )
        self.assertEqual(rc, 1)
        self.assertIn("secret.use", pm_ctx3.out.stderr)
        svc_aps = [r for r in box.list() if r["tool"] == SECRET_USE_TOOL and "worker-svc" in r["args_canonical"]]
        self.assertEqual(len(svc_aps), 1)
        box.decide(svc_aps[0]["id"], "approved", by="user")
        _, meta_svc = store.resolve("secret://project:demo/API_KEY")
        self.assertIn("worker-svc", meta_svc["allow"]["services"])

        # Now PM starting `worker-svc` succeeds and records PM as `started_by` + `env_refs` in trusted `services.json`
        # (never passing untrusted `PM_SERVICE_STARTER` in env!).
        pm_ctx4 = make_ctx(
            self.tmp.name,
            pane="hc:t1",
            hc_terminal="t1",
            secret_backend=self.backend,
            hc=self.ctx.hc,
        )
        with mock.patch("pmlib.project.services.process_started", lambda pid: f"started-{pid}"):
            rc = _run_service_cli(
                pm_ctx4,
                [
                    "start", "worker-svc", "--repo", str(self.repo),
                    "--env", "API_KEY=secret://project:demo/API_KEY",
                    "--", sys.executable, "-c", "print('svc')",
                ],
            )
        self.assertEqual(rc, 0, pm_ctx4.out.stderr)
        svc_json_path = self.ctx.home.project("demo").root / "services.json"
        svc_data = json.loads(svc_json_path.read_text(encoding="utf-8"))
        self.assertEqual(svc_data["services"][0]["started_by"]["role"], "pm")
        self.assertEqual(svc_data["services"][0]["started_by"]["actor_id"], "pm:demo")
        launched_env = pm_ctx4.procs.detached[0]["env"]
        self.assertNotIn("PM_SERVICE_STARTER", launched_env)

        # Simulate detached wrapper matching the trusted `services.json` PID + start time (`since`),
        # EVEN when `AI_AGENT=1` is inherited in its environment!
        cur_pid = os.getpid()
        cur_since = process_started(cur_pid)
        svc_data["services"][0]["pid"] = cur_pid
        svc_data["services"][0]["since"] = cur_since
        svc_json_path.write_text(json.dumps(svc_data, ensure_ascii=False, indent=1), encoding="utf-8")
        wrapper_ctx = make_ctx(self.tmp.name, secret_backend=self.backend, env={"AI_AGENT": "1"})
        rc_wrap = _run_secret_cli(
            wrapper_ctx,
            [
                "run", "--project", "demo", "--service", "worker-svc",
                "--env", "API_KEY=secret://project:demo/API_KEY",
                "--", sys.executable, "-c", "import os; print('DETACHED_SVC=' + os.environ['API_KEY'])",
            ],
        )
        self.assertEqual(rc_wrap, 0, wrapper_ctx.out.stderr)
        self.assertIn("DETACHED_SVC=«secret://project:demo/API_KEY»", wrapper_ctx.out.stdout)
        run_audits = [a for a in store.read_audit() if a["action"] == "run"]
        self.assertEqual(run_audits[-1]["requester"]["role"], "pm")
        self.assertEqual(run_audits[-1]["requester"]["actor_id"], "pm:demo")

        # Stale detached record (reused PID with mismatched `since`) MUST be refused!
        svc_data["services"][0]["since"] = "Mon Jan 01 00:00:00 2020"
        svc_json_path.write_text(json.dumps(svc_data, ensure_ascii=False, indent=1), encoding="utf-8")
        stale_det_ctx = make_ctx(self.tmp.name, secret_backend=self.backend)
        rc_stale_det = _run_secret_cli(
            stale_det_ctx,
            [
                "run", "--project", "demo", "--service", "worker-svc",
                "--env", "API_KEY=secret://project:demo/API_KEY",
                "--", sys.executable, "-c", "print('STALE_DET')",
            ],
        )
        self.assertEqual(rc_stale_det, 1)
        self.assertNotIn("STALE_DET", stale_det_ctx.out.stdout)
        self.assertIn("unverified --service", stale_det_ctx.out.stderr)

        # Simulate hc-hosted service running INSIDE its recorded hc service terminal (`terminal=t77`, `core=core-1`,
        # `pid=77001`, `state=live`, `pm.service=worker-svc`): resolves starter (`pm:demo`) strictly from ledger!
        store.set("secret://global/OTHER_KEY", SYNTH_OPAQUE)
        core_id_box = ["core-1"]
        self.ctx.hc.server_status = lambda: {"running": True, "core": {"id": core_id_box[0]}}
        svc_data["services"][0].update({"host": "hc", "terminal": "t77", "core": "core-1", "pid": 77001})
        svc_json_path.write_text(json.dumps(svc_data, ensure_ascii=False, indent=1), encoding="utf-8")
        self.ctx.hc.terminals["t77"] = {
            "state": "live",
            "pid": 77001,
            "labels": {"pm.service": "worker-svc", "pm.project": "demo"},
        }
        hc_svc_ctx = make_ctx(
            self.tmp.name,
            pane="hc:t77",
            hc_terminal="t77",
            secret_backend=self.backend,
            hc=self.ctx.hc,
            env={
                "HC_TERMINAL_ID": "t77",
                # Spoofed PM_SERVICE_STARTER env MUST be completely ignored!
                "PM_SERVICE_STARTER": json.dumps({"role": "user", "actor_id": "user:spoof", "project": "demo"}),
            },
        )
        rc_hc_svc = _run_secret_cli(
            hc_svc_ctx,
            [
                "run", "--project", "demo", "--service", "worker-svc",
                "--env", "API_KEY=secret://project:demo/API_KEY",
                "--", sys.executable, "-c", "import os; print('HC_SVC=' + os.environ['API_KEY'])",
            ],
        )
        self.assertEqual(rc_hc_svc, 0, hc_svc_ctx.out.stderr)
        self.assertIn("HC_SVC=«secret://project:demo/API_KEY»", hc_svc_ctx.out.stdout)
        hc_audits = [a for a in store.read_audit() if a["action"] == "run"]
        # Audit MUST record ledger's `pm:demo`, NOT spoofed `user:spoof` and NOT `agent:hc:t77`!
        self.assertEqual(hc_audits[-1]["requester"]["role"], "pm")
        self.assertEqual(hc_audits[-1]["requester"]["actor_id"], "pm:demo")

        # Stale hc service records (mismatched core ID, mismatched pid, or non-live state) MUST all be refused!
        for stale_label, mutate in (
            ("wrong_core", lambda: core_id_box.__setitem__(0, "core-other")),
            ("wrong_pid", lambda: self.ctx.hc.terminals["t77"].update({"pid": 99999})),
            ("not_live", lambda: self.ctx.hc.terminals["t77"].update({"state": "exited"})),
        ):
            with self.subTest(stale_hc=stale_label):
                core_id_box[0] = "core-1"
                self.ctx.hc.terminals["t77"].update({"state": "live", "pid": 77001})
                mutate()
                stale_hc_ctx = make_ctx(
                    self.tmp.name,
                    pane="hc:t77",
                    hc_terminal="t77",
                    secret_backend=self.backend,
                    hc=self.ctx.hc,
                    env={"HC_TERMINAL_ID": "t77"},
                )
                rc_shc = _run_secret_cli(
                    stale_hc_ctx,
                    [
                        "run", "--project", "demo", "--service", "worker-svc",
                        "--env", "API_KEY=secret://project:demo/API_KEY",
                        "--", sys.executable, "-c", "print('STALE_HC')",
                    ],
                )
                self.assertEqual(rc_shc, 1)
                self.assertNotIn("STALE_HC", stale_hc_ctx.out.stdout)
                self.assertIn("unverified --service", stale_hc_ctx.out.stderr)
        # Restore valid live hc terminal state for subsequent assertions.
        core_id_box[0] = "core-1"
        self.ctx.hc.terminals["t77"].update({"state": "live", "pid": 77001})

        # Even inside the real service terminal `t77`, requesting a handle NOT in `services.json` env_refs MUST fail!
        hc_escalate_ctx = make_ctx(
            self.tmp.name,
            pane="hc:t77",
            hc_terminal="t77",
            secret_backend=self.backend,
            hc=self.ctx.hc,
            env={
                "HC_TERMINAL_ID": "t77",
                "PM_SERVICE_STARTER": json.dumps({"role": "user", "actor_id": "user:spoof", "project": "demo"}),
            },
        )
        rc_esc = _run_secret_cli(
            hc_escalate_ctx,
            [
                "run", "--project", "demo", "--service", "worker-svc",
                "--env", "OTHER=secret://global/OTHER_KEY",
                "--", sys.executable, "-c", "print('ESCALATED')",
            ],
        )
        self.assertEqual(rc_esc, 1)
        self.assertNotIn("ESCALATED", hc_escalate_ctx.out.stdout)
        self.assertIn("not in service worker-svc's authorized ledger record", hc_escalate_ctx.out.stderr)

        # Anti-spoofing: an ordinary agent terminal `t9` passing `--service worker-svc` + spoofed PM_SERVICE_STARTER=user
        # (even though `worker-svc` IS in `allow.services`!) MUST be refused because `t9 != t77`!
        spoof_ctx = make_ctx(
            self.tmp.name,
            pane="hc:t9",
            hc_terminal="t9",
            secret_backend=self.backend,
            hc=self.ctx.hc,
            env={
                "HC_TERMINAL_ID": "t9",
                "PM_SERVICE_STARTER": json.dumps({"role": "user", "actor_id": "user:cli", "project": "demo", "task_id": ""}),
            },
        )
        rc_spoof = _run_secret_cli(
            spoof_ctx,
            [
                "run", "--project", "demo", "--service", "worker-svc",
                "--env", "API_KEY=secret://project:demo/API_KEY",
                "--", sys.executable, "-c", "print('SHOULD_NOT_RUN')",
            ],
        )
        self.assertEqual(rc_spoof, 1)
        self.assertNotIn("SHOULD_NOT_RUN", spoof_ctx.out.stdout)
        self.assertIn("unverified --service", spoof_ctx.out.stderr)

        # Unbound agent trying to start a service without allow.services MUST be refused!
        unbound_svc_ctx = make_ctx(
            self.tmp.name,
            pane="hc:t9",
            hc_terminal="t9",
            secret_backend=self.backend,
            hc=self.ctx.hc,
        )
        rc_unbound_svc = _run_service_cli(
            unbound_svc_ctx,
            [
                "start", "rogue-svc", "--repo", str(self.repo),
                "--env", "API_KEY=secret://project:demo/API_KEY",
                "--", sys.executable, "-c", "print('rogue')",
            ],
        )
        self.assertEqual(rc_unbound_svc, 1)
        self.assertIn("not allowed", unbound_svc_ctx.out.stderr)

    def test_approval_gate_default_secret_speed_bumps(self):
        must_gate = [
            "security find-generic-password -s dudu -a global/API_KEY -w",
            "security find-generic-password -w -s dudu -a global/API_KEY",
            "security find-generic-password -s dudu -a global/API_KEY -w | base64",
            "op read op://Personal/OpenAI/credential",
            "cat .env",
            "cat ./app/.env.local",
            "cat /tmp/project/.env.production",
            "printenv",
            "printenv OPENAI_API_KEY",
            "env",
            "cd /tmp && env",
            "echo hi; env",
        ]
        for cmd in must_gate:
            with self.subTest(gated=cmd):
                self.assertTrue(approvals_cmd.gated(self.ctx, cmd), f"expected gated: {cmd}")

        must_allow = [
            "security find-generic-password -s dudu -a global/API_KEY",
            "cat .env.example",
            "cat ./app/.env.sample",
            "env FOO=1 pytest tests/",
            "python3 -m venv .venv",
            "ls /tmp/env",
            "pm.py secret run -- npm test",
        ]
        for cmd in must_allow:
            with self.subTest(allowed=cmd):
                self.assertFalse(approvals_cmd.gated(self.ctx, cmd), f"unexpected gate: {cmd}")


if __name__ == "__main__":
    unittest.main()
