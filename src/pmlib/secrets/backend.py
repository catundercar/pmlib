"""Secret storage backends (`SecretBackend`, macOS `KeychainBackend`, and in-memory backend). Layer 1.

Backends store and retrieve raw secret values by backend reference (`keychain:dudu/<scope>/<NAME>`).
`KeychainBackend` uses `/usr/bin/security` with `service="dudu"`, `account="<scope>/<NAME>"`,
never passes `-A`, authorizes the Python executable via `-T`, and sends values via `security -i`
stdin so plaintext never appears in process argv.

Encoding, generational chunking, orphan tracking, and atomic deletion:
- Every value stored by `KeychainBackend` is wrapped in pure printable single-line ASCII:
  - Single entry: `dudu-b64:<base64>`
  - Chunked entry: manifest `dudu-chunks:g<seq>_<rand8>:<count>` at `<account>`, with each chunk
    stored as `dudu-chunk:<base64_part>` at `<account>#g<seq>_<rand8>#<idx>`.
- Apple's `security find-generic-password -w` always returns pure single-line ASCII verbatim.
  Decoding handles `dudu-b64:` / `dudu-chunks:` / `dudu-chunk:` directly (or hex-unwrapped),
  supports legacy Apple hex-encoded multiline PEM / UTF-8 secrets (containing printable text
  alongside newlines/non-ASCII without disallowed C0 control bytes), and leaves short/pure hex
  tokens like `"0a"` or `"deadbeef..."` untouched.
- Chunked rotation fails closed if the previous manifest cannot be read, writes all chunks of a
  unique new generation `g<seq>_<rand8>` before updating the manifest, reads back the active
  manifest on uncertain manifest-write errors (never deleting an active generation), and records
  any failed old-chunk cleanups as pending orphan chunks for retry by subsequent `rotate`/`rm`/`doctor`.
- Deletion removes all chunks strictly BEFORE removing the manifest; any failure raises `Refused`
  so the manifest and metadata index remain intact for idempotent retry.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
import base64
from pathlib import Path
import re
import secrets as py_secrets
import subprocess
import sys
from typing import Any, Callable, Mapping, Sequence

from ..errors import NotFound, Refused

KEYCHAIN_SERVICE = "dudu"
KEYCHAIN_PREFIX = "keychain:"
DEFAULT_SECURITY_BIN = "/usr/bin/security"

B64_PREFIX = "dudu-b64:"
CHUNKS_PREFIX = "dudu-chunks:"
CHUNK_VALUE_PREFIX = "dudu-chunk:"
LEGACY_CHUNK_MARKER = "#chunk:"
SECURITY_INTERACTIVE_MAX_LINE = 4096
SECURITY_INTERACTIVE_SAFE_LINE = 3600
MAX_SECRET_BYTES = 64 * 1024

_DUDU_PREFIXES = (B64_PREFIX, CHUNKS_PREFIX, CHUNK_VALUE_PREFIX)
_DUDU_PREFIX_HEXES = tuple(p.encode("ascii").hex() for p in _DUDU_PREFIXES)

_DUMP_CLASS_RE = re.compile(r'class:\s*"([^"]+)"')
_DUMP_SVCE_RE = re.compile(r'"svce"<blob>="([^"]*)"')
_DUMP_ACCT_RE = re.compile(r'"acct"<blob>="([^"]*)"')
_HEX_RE = re.compile(r"^[0-9a-fA-F]+$")
_CHUNK_ACCT_RE = re.compile(r"(?:#chunk:\d+|#g\d+(?:_[0-9a-f]+)?#\d+)$")
_GEN_MANIFEST_RE = re.compile(r"^(g(\d+)(?:_[0-9a-f]+)?):(\d+)$")
_PEM_BLOCK_RE = re.compile(r"^-----BEGIN [A-Z0-9 ]+-----\r?\n[\s\S]*\r?\n-----END [A-Z0-9 ]+-----\r?\n?$")


def is_owned_chunk_account(owner_account: str, chunk_acct: str) -> bool:
    """True iff `chunk_acct` is strictly a chunk key owned by `owner_account` (`<owner>#g...#<idx>` or `<owner>#chunk:<idx>`)."""
    owner = str(owner_account or "").strip()
    cand = str(chunk_acct or "").strip()
    if not owner or not cand or not cand.startswith(owner + "#"):
        return False
    suffix = cand[len(owner):]
    return bool(_CHUNK_ACCT_RE.fullmatch(suffix))


class SecretBackend(ABC):
    """Abstract secret storage backend (`get` / `put` / `delete` / `list`)."""

    name: str = "generic"

    @abstractmethod
    def make_ref(self, scope: str, name: str) -> str:
        """Build the backend-specific reference string for `(scope, name)`."""

    @abstractmethod
    def get(self, ref: str) -> str:
        """Fetch plaintext secret for `ref`; raise `NotFound` if absent."""

    @abstractmethod
    def put(self, scope: str, name: str, value: str) -> str:
        """Store `value` under `(scope, name)` and return its backend `ref`."""

    @abstractmethod
    def delete(self, ref: str) -> bool:
        """Delete `ref` from the backend; return True if deleted, False if already absent."""

    @abstractmethod
    def list(self) -> list[str]:
        """Return backend refs managed by this backend (never values)."""

    def drain_orphan_chunks(self) -> list[str]:
        """Return and clear any chunk account names that failed cleanup during the last operation."""
        return []

    def cleanup_orphan_chunks(
        self,
        orphan_accounts: Sequence[str],
        *,
        owner_account: str = "",
    ) -> tuple[list[str], list[str]]:
        """Attempt to delete pending orphan chunk accounts owned by `owner_account`; return `(cleaned, remaining)`."""
        del owner_account
        return [], list(orphan_accounts)


def _default_runner(
    argv: Sequence[str],
    *,
    input_text: str | None = None,
    timeout: float = 15.0,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        list(argv),
        input=input_text,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def _quote_security_arg(text: str) -> str:
    """Double-quote one argument for `/usr/bin/security -i` interactive stdin commands."""
    escaped = str(text).replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _python_acl_paths(python_exe: str | None = None) -> list[str]:
    raw = str(python_exe or sys.executable or "").strip()
    paths: list[str] = []
    if raw:
        paths.append(raw)
        try:
            resolved = str(Path(raw).resolve())
            if resolved and resolved not in paths:
                paths.append(resolved)
        except OSError:
            pass
    if DEFAULT_SECURITY_BIN not in paths:
        paths.append(DEFAULT_SECURITY_BIN)
    return paths


def _strip_single_newline(text: str) -> str:
    if text.endswith("\r\n"):
        return text[:-2]
    if text.endswith("\n"):
        return text[:-1]
    return text


def _decode_apple_security_output(raw_stdout: str) -> str:
    """Normalize stdout of `security find-generic-password -w` without misdecoding pure hex secrets.

    Decoding rules:
    - Values starting directly with `dudu-b64:` / `dudu-chunks:` / `dudu-chunk:` are returned verbatim.
    - Explicit `0x` / `0X` hex-prefixed values are hex-decoded.
    - Unprefixed hex strings are decoded ONLY when their decoded UTF-8 is explicitly a `dudu-*:` wrapper
      OR a standard PEM block (`-----BEGIN ...-----END ...`).
    - All other plaintext (including `"0a"`, `"61620a63"`, and pure hex tokens) is returned verbatim.
    """
    raw = _strip_single_newline(raw_stdout)
    if raw.startswith(_DUDU_PREFIXES):
        return raw
    if len(raw) >= 4 and raw[:2] in ("0x", "0X") and len(raw) % 2 == 0 and _HEX_RE.fullmatch(raw[2:]):
        try:
            return bytes.fromhex(raw[2:]).decode("utf-8")
        except (ValueError, UnicodeDecodeError):
            return raw
    low = raw.lower()
    if len(raw) >= 2 and len(raw) % 2 == 0 and _HEX_RE.fullmatch(raw):
        if low.startswith(_DUDU_PREFIX_HEXES):
            try:
                decoded = bytes.fromhex(raw).decode("utf-8")
                if decoded.startswith(_DUDU_PREFIXES):
                    return decoded
            except (ValueError, UnicodeDecodeError):
                pass
        if raw == low:
            try:
                decoded_text = bytes.fromhex(raw).decode("utf-8")
            except (ValueError, UnicodeDecodeError):
                return raw
            if _PEM_BLOCK_RE.fullmatch(decoded_text):
                return decoded_text
    return raw


def _decode_b64_payload(payload: str, *, account: str) -> str:
    try:
        return base64.b64decode(payload.encode("ascii"), validate=True).decode("utf-8")
    except (ValueError, UnicodeDecodeError) as err:
        raise Refused(f"corrupt encoded keychain payload for {account}") from err


def _parse_chunk_manifest(raw: str) -> tuple[str, int, int] | None:
    """Parse `dudu-chunks:g<seq>[_<rand>]:<count>` (or legacy `dudu-chunks:<count>`) into `(gen_id, seq, count)`."""
    if not raw.startswith(CHUNKS_PREFIX):
        return None
    body = raw[len(CHUNKS_PREFIX):].strip()
    m = _GEN_MANIFEST_RE.fullmatch(body)
    if m:
        gen_id, seq, count = m.group(1), int(m.group(2)), int(m.group(3))
        if seq >= 1 and count >= 1:
            return gen_id, seq, count
        raise Refused("corrupt chunked keychain manifest")
    try:
        count = int(body)
    except ValueError as err:
        raise Refused("corrupt chunked keychain manifest") from err
    if count <= 0:
        raise Refused("corrupt chunked keychain manifest")
    return "", 0, count


def _chunk_account(account: str, *, gen_id: str, idx: int) -> str:
    if not gen_id:
        return f"{account}{LEGACY_CHUNK_MARKER}{idx}"
    return f"{account}#{gen_id}#{idx}"


def _next_generation_id(old_manifest: tuple[str, int, int] | None) -> str:
    next_seq = (old_manifest[1] + 1) if old_manifest is not None else 1
    return f"g{next_seq}_{py_secrets.token_hex(4)}"


class KeychainBackend(SecretBackend):
    """macOS Keychain backend backed by `/usr/bin/security`.

    Entries use `service="dudu"`, `account="<scope>/<NAME>"`, `-T <python>` ACLs (never `-A`),
    `dudu-b64:` printable ASCII encoding, unique generational chunking for `>4096B` interactive limits,
    orphan chunk tracking for retryable cleanup, and strict chunk-first deletion.
    """

    name = "keychain"

    def __init__(
        self,
        *,
        service: str = KEYCHAIN_SERVICE,
        security_bin: str = DEFAULT_SECURITY_BIN,
        python_executable: str | None = None,
        runner: Callable[..., Any] | None = None,
    ) -> None:
        self.service = str(service or KEYCHAIN_SERVICE)
        self.security_bin = str(security_bin or DEFAULT_SECURITY_BIN)
        self.python_executable = python_executable
        self._runner = runner or _default_runner
        self._pending_orphans: list[str] = []

    def drain_orphan_chunks(self) -> list[str]:
        items = list(self._pending_orphans)
        self._pending_orphans.clear()
        return items

    def _record_orphans(self, failed_accounts: Sequence[str]) -> None:
        for acct in failed_accounts:
            if acct and acct not in self._pending_orphans:
                self._pending_orphans.append(acct)

    def make_ref(self, scope: str, name: str) -> str:
        return f"{KEYCHAIN_PREFIX}{self.service}/{scope}/{name}"

    def _parse_ref(self, ref: str) -> tuple[str, str]:
        raw = str(ref or "").strip()
        if not raw.startswith(KEYCHAIN_PREFIX):
            raise Refused(f"invalid keychain ref: {raw!r}")
        body = raw[len(KEYCHAIN_PREFIX):]
        if "/" not in body:
            raise Refused(f"invalid keychain ref: {raw!r}")
        service, account = body.split("/", 1)
        if not service or not account:
            raise Refused(f"invalid keychain ref: {raw!r}")
        return service, account

    def _exec(self, argv: Sequence[str], *, input_text: str | None = None) -> Any:
        try:
            return self._runner(list(argv), input_text=input_text, timeout=15.0)
        except FileNotFoundError as err:
            raise Refused(f"macOS Keychain CLI not available: {self.security_bin}") from err
        except subprocess.TimeoutExpired as err:
            raise Refused("macOS Keychain command timed out (keychain may be locked)") from err
        except OSError as err:
            raise Refused(f"macOS Keychain command failed: {err}") from err

    @staticmethod
    def _is_not_found(rc: int, stderr: str) -> bool:
        low = str(stderr or "").lower()
        return rc == 44 or "could not be found" in low or "itemnotfound" in low

    def _build_add_command(self, account: str, ascii_payload: str) -> str:
        parts = [
            "add-generic-password",
            "-U",
            "-s",
            _quote_security_arg(self.service),
            "-a",
            _quote_security_arg(account),
        ]
        for app_path in _python_acl_paths(self.python_executable):
            parts.extend(["-T", _quote_security_arg(app_path)])
        parts.extend(["-w", _quote_security_arg(ascii_payload)])
        return " ".join(parts) + "\n"

    def _put_raw_account(self, account: str, ascii_payload: str) -> None:
        line = self._build_add_command(account, ascii_payload)
        if len(line.encode("utf-8")) >= SECURITY_INTERACTIVE_MAX_LINE:
            raise Refused(f"keychain interactive command line exceeded 4096-byte limit for {account}")
        res = self._exec([self.security_bin, "-i"], input_text=line)
        rc = int(getattr(res, "returncode", 1))
        if rc != 0:
            raise Refused(f"keychain store failed for {account} (exit {rc})")

    def _get_raw_account(self, service: str, account: str) -> str:
        res = self._exec([self.security_bin, "find-generic-password", "-s", service, "-a", account, "-w"])
        rc = int(getattr(res, "returncode", 1))
        stderr = str(getattr(res, "stderr", "") or "")
        if rc != 0:
            if self._is_not_found(rc, stderr):
                raise NotFound(f"secret not found in keychain: {account}")
            raise Refused(f"keychain lookup failed for {account} (exit {rc})")
        return _decode_apple_security_output(str(getattr(res, "stdout", "") or ""))

    def _delete_raw_account(self, service: str, account: str) -> bool:
        res = self._exec([self.security_bin, "delete-generic-password", "-s", service, "-a", account])
        rc = int(getattr(res, "returncode", 1))
        stderr = str(getattr(res, "stderr", "") or "")
        if rc == 0:
            return True
        if self._is_not_found(rc, stderr):
            return False
        raise Refused(f"keychain delete failed for {account} (exit {rc})")

    def _read_existing_manifest(self, service: str, account: str) -> tuple[str, int, int] | None:
        """Read current manifest at `(service, account)`.

        Returns `None` ONLY when the item does not exist (`NotFound`) or is a non-chunked item.
        Any backend lookup failure (`Refused`) propagates (fail-closed!).
        """
        try:
            existing = self._get_raw_account(service, account)
        except NotFound:
            return None
        return _parse_chunk_manifest(existing)

    def _cleanup_chunks(
        self,
        service: str,
        account: str,
        *,
        gen_id: str,
        indices: Sequence[int],
        strict: bool,
    ) -> list[str]:
        """Delete chunk accounts; when `strict=False`, return any chunk accounts that failed deletion."""
        failed: list[str] = []
        for idx in indices:
            acct = _chunk_account(account, gen_id=gen_id, idx=idx)
            if strict:
                self._delete_raw_account(service, acct)
            else:
                try:
                    self._delete_raw_account(service, acct)
                except Refused:
                    failed.append(acct)
        return failed

    def cleanup_orphan_chunks(
        self,
        orphan_accounts: Sequence[str],
        *,
        owner_account: str = "",
    ) -> tuple[list[str], list[str]]:
        """Retry deletion of pending orphan chunk accounts strictly owned by `owner_account`.

        Refuses any chunk account that does not strictly belong to `owner_account` (`<owner>#g...#<idx>`
        or `<owner>#chunk:<idx>`), preventing corrupt metadata from ever deleting another secret.
        Also refuses to delete any chunk belonging to the currently active generation of `owner_account`.
        """
        owner = str(owner_account or "").strip()
        if not owner:
            raise Refused("orphan chunk cleanup requires explicit owner_account")
        active_chunk_set: set[str] = set()
        active_manifest = self._read_existing_manifest(self.service, owner)
        if active_manifest is not None:
            active_gen_id, _seq, active_count = active_manifest
            active_chunk_set = {
                _chunk_account(owner, gen_id=active_gen_id, idx=idx) for idx in range(active_count)
            }
        cleaned: list[str] = []
        remaining: list[str] = []
        for acct in orphan_accounts:
            clean_acct = str(acct or "").strip()
            if not clean_acct:
                continue
            if not is_owned_chunk_account(owner, clean_acct):
                raise Refused(
                    f"refusing to delete orphan chunk {clean_acct!r}: does not belong to account {owner!r}"
                )
            if clean_acct in active_chunk_set:
                # Active generation chunk is NOT an orphan: protect it and drop from pending list.
                cleaned.append(clean_acct)
                continue
            try:
                self._delete_raw_account(self.service, clean_acct)
                cleaned.append(clean_acct)
            except Refused:
                remaining.append(clean_acct)
        return cleaned, remaining

    def put(self, scope: str, name: str, value: str) -> str:
        if not isinstance(value, str) or value == "":
            raise Refused("secret value cannot be empty")
        raw_bytes = value.encode("utf-8")
        if len(raw_bytes) > MAX_SECRET_BYTES:
            raise Refused(
                f"secret value exceeds maximum supported size ({len(raw_bytes)} > {MAX_SECRET_BYTES} bytes)"
            )
        account = f"{scope}/{name}"
        b64 = base64.b64encode(raw_bytes).decode("ascii")
        single_payload = f"{B64_PREFIX}{b64}"

        # Fail-closed: if reading the existing manifest fails (e.g. locked keychain/timeout),
        # refuse rather than guessing gen 1 or risking orphaned/overwritten chunks.
        old_manifest = self._read_existing_manifest(self.service, account)

        if len(self._build_add_command(account, single_payload).encode("utf-8")) <= SECURITY_INTERACTIVE_SAFE_LINE:
            try:
                self._put_raw_account(account, single_payload)
            except BaseException:
                # Uncertain outcome (e.g. timeout right after commit): read back `<account>`!
                try:
                    current_raw = self._get_raw_account(self.service, account)
                except (NotFound, Refused):
                    raise
                if current_raw != single_payload:
                    # Confirmed new small value did NOT commit; old value/manifest stays intact.
                    raise
            if old_manifest is not None:
                old_gen_id, _old_seq, old_count = old_manifest
                failed = self._cleanup_chunks(
                    self.service, account, gen_id=old_gen_id, indices=range(old_count), strict=False
                )
                self._record_orphans(failed)
            return self.make_ref(scope, name)

        # Unique unpredictable generational chunking (`g<seq>_<rand8>`).
        next_gen_id = _next_generation_id(old_manifest)
        overhead = len(
            self._build_add_command(
                _chunk_account(account, gen_id=next_gen_id, idx=9999), CHUNK_VALUE_PREFIX
            ).encode("utf-8")
        )
        chunk_size = max(256, SECURITY_INTERACTIVE_SAFE_LINE - overhead)
        chunks = [b64[i:i + chunk_size] for i in range(0, len(b64), chunk_size)]
        attempted: list[int] = []
        try:
            for idx, chunk in enumerate(chunks):
                # Track `idx` BEFORE writing so a timeout after commit is still rolled back / tracked!
                attempted.append(idx)
                self._put_raw_account(
                    _chunk_account(account, gen_id=next_gen_id, idx=idx),
                    f"{CHUNK_VALUE_PREFIX}{chunk}",
                )
        except BaseException:
            # Manifest has NOT been touched yet: guaranteed safe to roll back all `attempted` chunks.
            failed = self._cleanup_chunks(
                self.service, account, gen_id=next_gen_id, indices=attempted, strict=False
            )
            self._record_orphans(failed)
            raise

        # Atomic switch: write manifest pointing to `next_gen_id`.
        new_manifest_str = f"{CHUNKS_PREFIX}{next_gen_id}:{len(chunks)}"
        try:
            self._put_raw_account(account, new_manifest_str)
        except BaseException:
            # Uncertain outcome (e.g. timeout right after commit): read back active manifest first!
            # NEVER delete a generation that might already be active!
            try:
                active = self._read_existing_manifest(self.service, account)
            except Refused:
                # Cannot verify which generation is active -> leave both intact, record both candidate sets
                # as pending orphans (`cleanup_orphan_chunks` protects whichever generation is active once readable).
                candidate_orphans = [_chunk_account(account, gen_id=next_gen_id, idx=idx) for idx in attempted]
                if old_manifest is not None:
                    old_gen_id, _old_seq, old_count = old_manifest
                    candidate_orphans.extend(
                        _chunk_account(account, gen_id=old_gen_id, idx=idx) for idx in range(old_count)
                    )
                self._record_orphans(candidate_orphans)
                raise
            if active is not None and active[0] == next_gen_id:
                # Confirmed committed! Keep `next_gen_id`, clean up old generation if any.
                if old_manifest is not None:
                    old_gen_id, _old_seq, old_count = old_manifest
                    failed = self._cleanup_chunks(
                        self.service, account, gen_id=old_gen_id, indices=range(old_count), strict=False
                    )
                    self._record_orphans(failed)
                return self.make_ref(scope, name)
            # Confirmed NOT active -> safe to roll back `next_gen_id` chunks and propagate failure.
            failed = self._cleanup_chunks(
                self.service, account, gen_id=next_gen_id, indices=attempted, strict=False
            )
            self._record_orphans(failed)
            raise

        if old_manifest is not None:
            old_gen_id, _old_seq, old_count = old_manifest
            failed = self._cleanup_chunks(
                self.service, account, gen_id=old_gen_id, indices=range(old_count), strict=False
            )
            self._record_orphans(failed)
        return self.make_ref(scope, name)

    def get(self, ref: str) -> str:
        service, account = self._parse_ref(ref)
        raw = self._get_raw_account(service, account)
        if raw.startswith(B64_PREFIX):
            return _decode_b64_payload(raw[len(B64_PREFIX):], account=account)
        manifest = _parse_chunk_manifest(raw)
        if manifest is not None:
            gen_id, _seq, count = manifest
            parts: list[str] = []
            for idx in range(count):
                chunk_raw = self._get_raw_account(service, _chunk_account(account, gen_id=gen_id, idx=idx))
                if chunk_raw.startswith(CHUNK_VALUE_PREFIX):
                    parts.append(chunk_raw[len(CHUNK_VALUE_PREFIX):])
                else:
                    parts.append(chunk_raw)
            return _decode_b64_payload("".join(parts), account=account)
        return raw

    def delete(self, ref: str) -> bool:
        service, account = self._parse_ref(ref)
        manifest = self._read_existing_manifest(service, account)
        if manifest is not None:
            gen_id, _seq, count = manifest
            # Strict chunk-first deletion: if any chunk fails to delete, raise BEFORE deleting
            # the manifest so a subsequent `rm` retry can still locate and clean up every chunk.
            self._cleanup_chunks(service, account, gen_id=gen_id, indices=range(count), strict=True)
        return self._delete_raw_account(service, account)

    def list(self) -> list[str]:
        # Never pass `-d` to dump-keychain (only metadata attributes are inspected).
        res = self._exec([self.security_bin, "dump-keychain"])
        rc = int(getattr(res, "returncode", 1))
        if rc != 0:
            raise Refused(f"keychain list failed (exit {rc})")
        stdout = str(getattr(res, "stdout", "") or "")
        refs: list[str] = []
        seen: set[str] = set()
        blocks = stdout.split("keychain:")
        for block in blocks:
            cls_match = _DUMP_CLASS_RE.search(block)
            if not cls_match or cls_match.group(1) != "genp":
                continue
            svce_match = _DUMP_SVCE_RE.search(block)
            acct_match = _DUMP_ACCT_RE.search(block)
            if not svce_match or not acct_match:
                continue
            if svce_match.group(1) != self.service:
                continue
            acct = acct_match.group(1)
            if _CHUNK_ACCT_RE.search(acct):
                continue
            ref = f"{KEYCHAIN_PREFIX}{self.service}/{acct}"
            if ref not in seen:
                seen.add(ref)
                refs.append(ref)
        return sorted(refs)


class MemorySecretBackend(SecretBackend):
    """In-memory `SecretBackend` for isolated unit tests (never touches OS Keychain)."""

    name = "keychain"

    def __init__(
        self,
        initial: Mapping[str, str] | None = None,
        *,
        service: str = KEYCHAIN_SERVICE,
        backend_name: str = "keychain",
    ) -> None:
        self.name = backend_name
        self.service = service
        self._data: dict[str, str] = dict(initial or {})
        self.calls: list[tuple[str, str]] = []

    def make_ref(self, scope: str, name: str) -> str:
        return f"{self.name}:{self.service}/{scope}/{name}"

    def get(self, ref: str) -> str:
        self.calls.append(("get", ref))
        if ref not in self._data:
            raise NotFound(f"secret not found in {self.name}: {ref}")
        return self._data[ref]

    def put(self, scope: str, name: str, value: str) -> str:
        if not isinstance(value, str) or value == "":
            raise Refused("secret value cannot be empty")
        ref = self.make_ref(scope, name)
        self.calls.append(("put", ref))
        self._data[ref] = value
        return ref

    def delete(self, ref: str) -> bool:
        self.calls.append(("delete", ref))
        return self._data.pop(ref, None) is not None

    def list(self) -> list[str]:
        self.calls.append(("list", ""))
        return sorted(self._data.keys())


def resolve_backend(ctx: Any, backend_name: str = "keychain") -> SecretBackend:
    """Resolve the active `SecretBackend` for `backend_name` (honoring `ctx.secret_backend` override)."""
    override = getattr(ctx, "secret_backend", None)
    if override is not None:
        if isinstance(override, Mapping):
            chosen = override.get(backend_name)
            if chosen is not None:
                return chosen
        elif isinstance(override, SecretBackend):
            if backend_name in ("", override.name):
                return override
    if backend_name in ("", "keychain"):
        return KeychainBackend()
    raise Refused(f"unsupported secret backend {backend_name!r} (P1 supports: keychain)")


def backend_for_ref(ctx: Any, ref: str, *, backend_name: str = "") -> SecretBackend:
    """Dispatch a backend reference (`keychain:...`) to its `SecretBackend`."""
    raw = str(ref or "").strip()
    if raw.startswith(KEYCHAIN_PREFIX):
        return resolve_backend(ctx, "keychain")
    if backend_name:
        return resolve_backend(ctx, backend_name)
    raise Refused(f"unsupported secret backend reference: {raw!r}")
