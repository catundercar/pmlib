"""Secret metadata store (`~/.dudu/secrets/index.json`) and audit log (`~/.dudu/secrets/audit.jsonl`). Layer 1.

Strict invariants:
- `index.json` (0600) NEVER stores plaintext values — only `{name, scope, backend, ref, fp8, created, rotated, used_by, allow}`.
- `audit.jsonl` (0600) NEVER stores plaintext values — only `{ts, action, handle, name, scope, fp8, requester, task_id, argv0}`.
- Every directory under `~/.dudu/secrets/` is 0700 and every file is 0600.
"""
from __future__ import annotations

import contextlib
import datetime
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

from .. import osutil
from ..errors import NotFound, Refused
from ..store import file_lock, valid_slug, write_atomic
from .backend import SecretBackend, backend_for_ref, resolve_backend
from .handles import SecretHandle, parse_handle, parse_handle_candidates, validate_machine_name
from .perms import PRIVATE_FILE_MODE, ensure_private_dir, tighten_private_file

INDEX_VERSION = 1
METADATA_FIELDS = ("name", "scope", "backend", "ref", "fp8", "created", "rotated", "used_by", "allow", "orphan_chunks")


def fingerprint8(value: str) -> str:
    """First 8 hex characters of SHA-256(value) — safe metadata identifier, never reversible."""
    return hashlib.sha256(str(value).encode("utf-8")).hexdigest()[:8]


def _iso_utc(ctx: Any) -> str:
    ts = float(ctx.clock.time()) if getattr(ctx, "clock", None) is not None else 0.0
    return datetime.datetime.fromtimestamp(ts, tz=datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _normalize_allow(raw: Any) -> dict[str, Any]:
    src = raw if isinstance(raw, Mapping) else {}
    tasks = bool(src.get("tasks", False))
    services = sorted({str(s).strip() for s in (src.get("services") or ()) if str(s or "").strip()})
    machines = sorted({str(m).strip() for m in (src.get("machines") or ()) if str(m or "").strip()})
    return {"tasks": tasks, "services": services, "machines": machines}


def _normalize_requester(requester: Any) -> dict[str, Any]:
    if requester is None:
        return {"role": "user", "actor_id": "user:cli", "project": ""}
    if hasattr(requester, "to_dict") and callable(requester.to_dict):
        data = requester.to_dict()
        return {
            "role": str(data.get("role") or "user"),
            "actor_id": str(data.get("actor_id") or ""),
            "project": str(data.get("project") or ""),
            "task_id": str(data.get("task_id") or ""),
        }
    if isinstance(requester, Mapping):
        return {
            "role": str(requester.get("role") or "user"),
            "actor_id": str(requester.get("actor_id") or ""),
            "project": str(requester.get("project") or ""),
            "task_id": str(requester.get("task_id") or ""),
        }
    return {"role": "user", "actor_id": str(requester), "project": ""}


def sanitize_metadata_entry(entry: Mapping[str, Any]) -> dict[str, Any]:
    """Return a clean metadata dict containing strictly the allowed non-secret fields (plus derived `handle`)."""
    scope = str(entry.get("scope") or "global")
    name = str(entry.get("name") or "")
    used_by = sorted({str(u).strip() for u in (entry.get("used_by") or ()) if str(u or "").strip()})
    orphans = sorted({str(o).strip() for o in (entry.get("orphan_chunks") or ()) if str(o or "").strip()})
    out: dict[str, Any] = {
        "handle": f"secret://{scope}/{name}",
        "name": name,
        "scope": scope,
        "backend": str(entry.get("backend") or "keychain"),
        "ref": str(entry.get("ref") or ""),
        "fp8": str(entry.get("fp8") or ""),
        "created": str(entry.get("created") or ""),
        "rotated": str(entry.get("rotated") or ""),
        "used_by": used_by,
        "allow": _normalize_allow(entry.get("allow")),
    }
    if orphans:
        out["orphan_chunks"] = orphans
    return out


class SecretStore:
    """Coordinates `SecretBackend`, `~/.dudu/secrets/index.json`, and `~/.dudu/secrets/audit.jsonl`."""

    def __init__(self, ctx: Any, *, backend: SecretBackend | None = None) -> None:
        self.ctx = ctx
        self._explicit_backend = backend
        self.dir: Path = Path(ctx.home.secrets_dir)
        self.index_path: Path = Path(ctx.home.secrets_index)
        self.lock_path: Path = Path(ctx.home.secrets_lock)
        self.audit_path: Path = Path(ctx.home.secrets_audit)

    def _backend(self, backend_name: str = "keychain") -> SecretBackend:
        if self._explicit_backend is not None:
            return self._explicit_backend
        return resolve_backend(self.ctx, backend_name)

    def _backend_for_entry(self, entry: Mapping[str, Any]) -> SecretBackend:
        if self._explicit_backend is not None:
            return self._explicit_backend
        return backend_for_ref(self.ctx, str(entry.get("ref") or ""), backend_name=str(entry.get("backend") or "keychain"))

    def _ensure_dir(self) -> None:
        ensure_private_dir(self.dir, within=self.ctx.home.root)

    @contextlib.contextmanager
    def _locked(self):
        self._ensure_dir()
        old_umask = None if osutil.WINDOWS else os.umask(0o077)
        try:
            with file_lock(self.lock_path):
                tighten_private_file(self.lock_path, within=self.ctx.home.root)
                yield
        finally:
            if old_umask is not None:
                os.umask(old_umask)

    def _read_index(self) -> dict[str, dict[str, Any]]:
        """Read and validate `secrets/index.json`.

        Returns `{}` ONLY when `index.json` does not exist yet. If `index.json` exists but is
        unreadable, invalid JSON, or structurally malformed, raises `Refused` (fail-closed)
        so existing records are never silently dropped or overwritten.
        """
        if not self.index_path.exists() and not self.index_path.is_symlink():
            return {}
        try:
            text = self.index_path.read_text(encoding="utf-8")
        except OSError as err:
            raise Refused(
                f"cannot read secrets index {self.index_path}: {err}; refusing to proceed (fail-closed)"
            ) from err
        try:
            raw = json.loads(text)
        except ValueError as err:
            raise Refused(
                f"corrupt secrets index {self.index_path}: invalid JSON ({err}); "
                "original file preserved, repair or restore it before modifying secrets"
            ) from err
        if not isinstance(raw, dict) or not isinstance(raw.get("secrets"), dict):
            raise Refused(
                f"corrupt secrets index {self.index_path}: expected JSON object with 'secrets' mapping; "
                "original file preserved"
            )
        table = raw["secrets"]
        out: dict[str, dict[str, Any]] = {}
        for key, row in table.items():
            if not isinstance(row, Mapping):
                raise Refused(
                    f"corrupt secrets index entry {key!r} in {self.index_path}: expected object; "
                    "original file preserved"
                )
            clean = {k: row[k] for k in METADATA_FIELDS if k in row}
            if not clean.get("name") or not clean.get("scope"):
                raise Refused(
                    f"corrupt secrets index entry {key!r} in {self.index_path}: missing name/scope; "
                    "original file preserved"
                )
            clean["used_by"] = sorted({str(u).strip() for u in (clean.get("used_by") or ()) if str(u or "").strip()})
            clean["allow"] = _normalize_allow(clean.get("allow"))
            clean["orphan_chunks"] = sorted(
                {str(o).strip() for o in (clean.get("orphan_chunks") or ()) if str(o or "").strip()}
            )
            out[str(key)] = clean
        return out

    def _write_index(self, table: Mapping[str, Mapping[str, Any]]) -> None:
        self._ensure_dir()
        clean_table: dict[str, dict[str, Any]] = {}
        for key in sorted(table.keys()):
            row = table[key]
            item: dict[str, Any] = {
                "name": str(row["name"]),
                "scope": str(row["scope"]),
                "backend": str(row.get("backend") or "keychain"),
                "ref": str(row.get("ref") or ""),
                "fp8": str(row.get("fp8") or ""),
                "created": str(row.get("created") or ""),
                "rotated": str(row.get("rotated") or ""),
                "used_by": sorted({str(u).strip() for u in (row.get("used_by") or ()) if str(u or "").strip()}),
                "allow": _normalize_allow(row.get("allow")),
            }
            orphans = sorted({str(o).strip() for o in (row.get("orphan_chunks") or ()) if str(o or "").strip()})
            if orphans:
                item["orphan_chunks"] = orphans
            clean_table[key] = item
        payload = json.dumps({"version": INDEX_VERSION, "secrets": clean_table}, ensure_ascii=False, indent=2) + "\n"
        write_atomic(self.index_path, payload.encode("utf-8"), mode=PRIVATE_FILE_MODE)
        tighten_private_file(self.index_path, within=self.ctx.home.root)

    def append_audit(
        self,
        *,
        action: str,
        handle: SecretHandle,
        fp8: str = "",
        requester: Any = None,
        task_id: str = "",
        argv0: str = "",
        extra: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Append one JSONL audit record to `~/.dudu/secrets/audit.jsonl` (0600, never contains values)."""
        self._ensure_dir()
        req_dict = _normalize_requester(requester)
        eff_task = str(task_id or req_dict.get("task_id") or "")
        record: dict[str, Any] = {
            "ts": _iso_utc(self.ctx),
            "action": str(action),
            "handle": handle.canonical,
            "name": handle.name,
            "scope": handle.scope,
            "fp8": str(fp8 or ""),
            "requester": req_dict,
            "task_id": eff_task,
            "argv0": str(argv0 or ""),
        }
        if extra:
            for k, v in extra.items():
                if k in ("value", "plaintext", "secret", "secret_value"):
                    continue
                record[str(k)] = v
        line = (json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8")
        old_umask = None if osutil.WINDOWS else os.umask(0o077)
        try:
            fd = os.open(str(self.audit_path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, PRIVATE_FILE_MODE)
            try:
                os.write(fd, line)
            finally:
                os.close(fd)
        finally:
            if old_umask is not None:
                os.umask(old_umask)
        tighten_private_file(self.audit_path, within=self.ctx.home.root)
        return record

    def read_audit(self) -> list[dict[str, Any]]:
        """Read all audit JSONL records (newest last)."""
        if not self.audit_path.is_file():
            return []
        out: list[dict[str, Any]] = []
        try:
            for line in self.audit_path.read_text(encoding="utf-8", errors="replace").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if isinstance(row, dict):
                    out.append(row)
        except OSError:
            return []
        return out

    def set(
        self,
        raw_ref: str | SecretHandle,
        value: str,
        *,
        default_project: str = "",
        backend_name: str = "keychain",
        allow_task: bool | None = None,
        allow_services: Sequence[str] = (),
        allow_machines: Sequence[str] = (),
        requester: Any = None,
        task_id: str = "",
    ) -> dict[str, Any]:
        """Store or update a secret in the backend and record its metadata in `index.json`."""
        if not isinstance(value, str) or value == "":
            raise Refused("secret value cannot be empty")
        handle = raw_ref if isinstance(raw_ref, SecretHandle) else parse_handle(raw_ref, default_project=default_project)
        backend = self._backend(backend_name)
        for m in allow_machines:
            if str(m or "").strip():
                validate_machine_name(str(m).strip())
        fp8 = fingerprint8(value)
        now = _iso_utc(self.ctx)
        with self._locked():
            # Validate/load index BEFORE touching the backend so a corrupt index fails closed
            # without overwriting existing metadata or stranding an orphan backend write.
            table = self._read_index()
            existing = table.get(handle.key) or {}
            prev_orphans = list(existing.get("orphan_chunks") or ())
            if prev_orphans:
                _, prev_orphans = backend.cleanup_orphan_chunks(prev_orphans, owner_account=handle.account)
            try:
                ref = backend.put(handle.scope, handle.name, value)
            except BaseException:
                failed_orphans = sorted(set(prev_orphans) | set(backend.drain_orphan_chunks()))
                if existing and failed_orphans != list(existing.get("orphan_chunks") or ()):
                    table[handle.key] = {**existing, "orphan_chunks": failed_orphans}
                    self._write_index(table)
                raise
            new_orphans = backend.drain_orphan_chunks()
            all_orphans = sorted(set(prev_orphans) | set(new_orphans))
            allow = _normalize_allow(existing.get("allow"))
            if allow_task is not None:
                allow["tasks"] = bool(allow_task)
            if allow_services:
                allow["services"] = sorted(set(allow["services"]) | {str(s).strip() for s in allow_services if str(s).strip()})
            if allow_machines:
                allow["machines"] = sorted(set(allow["machines"]) | {str(m).strip() for m in allow_machines if str(m).strip()})
            entry: dict[str, Any] = {
                "name": handle.name,
                "scope": handle.scope,
                "backend": backend.name,
                "ref": ref,
                "fp8": fp8,
                "created": str(existing.get("created") or now),
                "rotated": now,
                "used_by": list(existing.get("used_by") or ()),
                "allow": allow,
            }
            if all_orphans:
                entry["orphan_chunks"] = all_orphans
            table[handle.key] = entry
            self._write_index(table)
            extra = {"orphan_chunks": all_orphans} if all_orphans else None
            self.append_audit(action="set", handle=handle, fp8=fp8, requester=requester, task_id=task_id, extra=extra)
        return sanitize_metadata_entry(entry)

    def _resolve_in_table(
        self,
        table: Mapping[str, dict[str, Any]],
        raw_ref: str | SecretHandle,
        *,
        default_project: str = "",
    ) -> tuple[SecretHandle, dict[str, Any]]:
        if isinstance(raw_ref, SecretHandle):
            candidates = [raw_ref]
        else:
            candidates = parse_handle_candidates(raw_ref, default_project=default_project)
        for cand in candidates:
            if cand.key in table:
                return cand, table[cand.key]
        tried = ", ".join(c.canonical for c in candidates)
        raise NotFound(f"secret not registered: {tried}")

    def resolve(self, raw_ref: str | SecretHandle, *, default_project: str = "") -> tuple[SecretHandle, dict[str, Any]]:
        """Resolve a handle (`project:<slug>` -> `global` priority) to `(SecretHandle, metadata)`."""
        table = self._read_index()
        handle, entry = self._resolve_in_table(table, raw_ref, default_project=default_project)
        return handle, sanitize_metadata_entry(entry)

    def exists(self, raw_ref: str | SecretHandle, *, default_project: str = "") -> bool:
        try:
            self.resolve(raw_ref, default_project=default_project)
            return True
        except NotFound:
            return False

    def get_value(self, raw_ref: str | SecretHandle, *, default_project: str = "") -> tuple[SecretHandle, dict[str, Any], str]:
        """Resolve metadata and fetch plaintext value from the secret's backend (runtime injection / export only)."""
        handle, entry = self.resolve(raw_ref, default_project=default_project)
        backend = self._backend_for_entry(entry)
        value = backend.get(entry["ref"])
        return handle, entry, value

    def rotate(
        self,
        raw_ref: str | SecretHandle,
        value: str,
        *,
        default_project: str = "",
        requester: Any = None,
        task_id: str = "",
    ) -> dict[str, Any]:
        """Replace an existing secret's value, update its `fp8` and `rotated` timestamp, and audit."""
        if not isinstance(value, str) or value == "":
            raise Refused("secret value cannot be empty")
        with self._locked():
            table = self._read_index()
            handle, existing = self._resolve_in_table(table, raw_ref, default_project=default_project)
            backend = self._backend_for_entry(existing)
            prev_orphans = list(existing.get("orphan_chunks") or ())
            if prev_orphans:
                _, prev_orphans = backend.cleanup_orphan_chunks(prev_orphans, owner_account=handle.account)
            try:
                new_ref = backend.put(handle.scope, handle.name, value)
            except BaseException:
                failed_orphans = sorted(set(prev_orphans) | set(backend.drain_orphan_chunks()))
                if failed_orphans != list(existing.get("orphan_chunks") or ()):
                    table[handle.key] = {**existing, "orphan_chunks": failed_orphans}
                    self._write_index(table)
                raise
            all_orphans = sorted(set(prev_orphans) | set(backend.drain_orphan_chunks()))
            old_fp8 = str(existing.get("fp8") or "")
            new_fp8 = fingerprint8(value)
            now = _iso_utc(self.ctx)
            entry = {
                **existing,
                "ref": new_ref,
                "fp8": new_fp8,
                "rotated": now,
                "orphan_chunks": all_orphans,
            }
            table[handle.key] = entry
            self._write_index(table)
            extra: dict[str, Any] = {"prev_fp8": old_fp8}
            if all_orphans:
                extra["orphan_chunks"] = all_orphans
            self.append_audit(
                action="rotate",
                handle=handle,
                fp8=new_fp8,
                requester=requester,
                task_id=task_id,
                extra=extra,
            )
        return sanitize_metadata_entry(entry)

    def rm(
        self,
        raw_ref: str | SecretHandle,
        *,
        default_project: str = "",
        requester: Any = None,
        task_id: str = "",
    ) -> dict[str, Any]:
        """Delete a secret (and any pending orphan chunks) from its backend and `index.json`, and audit."""
        with self._locked():
            table = self._read_index()
            handle, existing = self._resolve_in_table(table, raw_ref, default_project=default_project)
            backend = self._backend_for_entry(existing)
            prev_orphans = list(existing.get("orphan_chunks") or ())
            if prev_orphans:
                _, remaining = backend.cleanup_orphan_chunks(prev_orphans, owner_account=handle.account)
                if remaining:
                    table[handle.key] = {**existing, "orphan_chunks": remaining}
                    self._write_index(table)
                    raise Refused(
                        f"failed to delete {len(remaining)} orphan chunk(s) for {handle.canonical}; "
                        "index entry preserved so `pm.py secret rm` can be retried"
                    )
            backend.delete(existing["ref"])
            removed = sanitize_metadata_entry(table.pop(handle.key))
            self._write_index(table)
            self.append_audit(
                action="rm",
                handle=handle,
                fp8=removed["fp8"],
                requester=requester,
                task_id=task_id,
            )
        return removed

    def audit_orphan_chunks(self, *, fix: bool = False) -> dict[str, Any]:
        """Inspect (and with `fix=True`, retry cleanup of) pending orphan chunks recorded in `index.json`."""
        if not self.index_path.exists() and not self.index_path.is_symlink():
            return {"ok": True, "pending": [], "cleaned": []}
        pending: list[dict[str, Any]] = []
        cleaned_rows: list[dict[str, Any]] = []
        with self._locked():
            table = self._read_index()
            dirty = False
            for key in sorted(table.keys()):
                row = table[key]
                orphans = list(row.get("orphan_chunks") or ())
                if not orphans:
                    continue
                handle_str = f"secret://{row['scope']}/{row['name']}"
                owner_account = f"{row['scope']}/{row['name']}"
                if fix:
                    backend = self._backend_for_entry(row)
                    cleaned, remaining = backend.cleanup_orphan_chunks(orphans, owner_account=owner_account)
                    if cleaned:
                        cleaned_rows.append({"handle": handle_str, "chunks": cleaned})
                    if remaining != orphans:
                        table[key] = {**row, "orphan_chunks": remaining}
                        dirty = True
                    if remaining:
                        pending.append({"handle": handle_str, "chunks": remaining})
                else:
                    pending.append({"handle": handle_str, "chunks": orphans})
            if dirty:
                self._write_index(table)
        return {"ok": len(pending) == 0, "pending": pending, "cleaned": cleaned_rows}

    def list(self, *, project: str = "") -> list[dict[str, Any]]:
        """Return metadata records from `index.json` (never queries backend for values)."""
        table = self._read_index()
        proj = str(project or "").strip()
        if proj and not valid_slug(proj):
            raise Refused(f"invalid project slug {proj!r}")
        rows: list[dict[str, Any]] = []
        for key in sorted(table.keys()):
            entry = table[key]
            if proj and entry.get("scope") != f"project:{proj}":
                continue
            rows.append(sanitize_metadata_entry(entry))
        return rows

    def record_use(
        self,
        handle: SecretHandle,
        *,
        used_by: str = "",
        requester: Any = None,
        task_id: str = "",
        argv0: str = "",
        action: str = "run",
    ) -> dict[str, Any]:
        """Record `used_by` on metadata (when non-empty) and append an audit entry."""
        with self._locked():
            table = self._read_index()
            entry = table.get(handle.key)
            fp8 = str((entry or {}).get("fp8") or "")
            if entry is not None and used_by:
                ub = sorted(set(entry.get("used_by") or ()) | {str(used_by).strip()})
                if ub != list(entry.get("used_by") or ()):
                    entry = {**entry, "used_by": ub}
                    table[handle.key] = entry
                    self._write_index(table)
            self.append_audit(
                action=action,
                handle=handle,
                fp8=fp8,
                requester=requester,
                task_id=task_id,
                argv0=argv0,
            )
        return sanitize_metadata_entry(entry) if entry is not None else {"handle": handle.canonical}

    def grant_allow(
        self,
        raw_ref: str | SecretHandle,
        *,
        default_project: str = "",
        tasks: bool | None = None,
        service: str = "",
        machine: str = "",
        requester: Any = None,
    ) -> dict[str, Any]:
        """Update `allow` rules for a registered secret (e.g. after a `secret.use` approval)."""
        if machine:
            validate_machine_name(machine)
        with self._locked():
            table = self._read_index()
            handle, existing = self._resolve_in_table(table, raw_ref, default_project=default_project)
            allow = _normalize_allow(existing.get("allow"))
            if tasks is not None:
                allow["tasks"] = bool(tasks)
            if service:
                allow["services"] = sorted(set(allow["services"]) | {str(service).strip()})
            if machine:
                allow["machines"] = sorted(set(allow["machines"]) | {str(machine).strip()})
            entry = {**existing, "allow": allow}
            table[handle.key] = entry
            self._write_index(table)
            self.append_audit(
                action="allow",
                handle=handle,
                fp8=str(entry.get("fp8") or ""),
                requester=requester,
                extra={"allow": allow},
            )
        return sanitize_metadata_entry(entry)

    @staticmethod
    def is_allowed(
        entry: Mapping[str, Any],
        *,
        role: str = "user",
        is_agent: bool | None = None,
        service: str = "",
        machine: str = "",
    ) -> bool:
        """Check whether `entry['allow']` permits usage by `role` / `is_agent` / `service` / `machine`.

        An agent caller (`is_agent=True` or `role != 'user'`) is NEVER downgraded to `user` even
        when unbound to a specific task or PM.
        """
        allow = _normalize_allow(entry.get("allow"))
        if machine and machine not in allow["machines"]:
            return False
        agent_caller = bool(is_agent) if is_agent is not None else (role != "user")
        if service:
            if not agent_caller and role == "user":
                return True
            return service in allow["services"] or "*" in allow["services"]
        if not agent_caller and role == "user":
            return True
        return bool(allow["tasks"])

    def load_exact_pairs(self, *, project: str = "", strict: bool = True) -> list[tuple[str, str]]:
        """Load `[(canonical_handle, plaintext), ...]` for all registered secrets (project -> global -> other).

        Returns `[]` immediately when `index.json` does not exist. When `strict=True` (default, fail-closed),
        any corrupt index or backend read failure raises `Refused` instead of silently skipping redaction.
        """
        if not self.index_path.exists() and not self.index_path.is_symlink():
            return []
        table = self._read_index()
        if not table:
            return []
        proj_scope = f"project:{project}" if (project and valid_slug(project)) else ""

        def _priority(item: tuple[str, dict[str, Any]]) -> tuple[int, str]:
            key, row = item
            scope = str(row.get("scope") or "")
            if proj_scope and scope == proj_scope:
                return (0, key)
            if scope == "global":
                return (1, key)
            return (2, key)

        pairs: list[tuple[str, str]] = []
        for _key, row in sorted(table.items(), key=_priority):
            handle_str = f"secret://{row['scope']}/{row['name']}"
            try:
                backend = self._backend_for_entry(row)
                val = backend.get(str(row.get("ref") or ""))
            except (NotFound, Refused) as err:
                if strict:
                    raise Refused(
                        f"cannot load registered secret {handle_str} from backend for redaction/scanning ({err}); "
                        "failing closed (unlock keychain or remove stale entry with `pm.py secret rm`)"
                    ) from err
                continue
            if val:
                pairs.append((handle_str, val))
        return pairs
