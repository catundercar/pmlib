"""Secrets management: scanning, permissions, backends, handles, redactor, and runner. Layer 1.

Note: `SecretStore` lives in `pmlib.secrets.store` (imported explicitly by callers) so importing
`pmlib.secrets.scan` from `pmlib.store` never creates a circular import.
"""
from __future__ import annotations

from .backend import (
    KEYCHAIN_PREFIX,
    KEYCHAIN_SERVICE,
    KeychainBackend,
    MemorySecretBackend,
    SecretBackend,
    backend_for_ref,
    resolve_backend,
)
from .handles import (
    SCHEME,
    SecretHandle,
    extract_handles,
    parse_env_spec,
    parse_handle,
    parse_handle_candidates,
    parse_secrets_toml,
    parse_secrets_toml_text,
    validate_env_name,
    validate_machine_name,
    validate_name,
    validate_scope,
)
from .perms import audit_permissions, ensure_private_dir, is_within_root, tighten_private_file
from .redact import Redactor, StreamRedactor, secret_variants
from .runner import run_with_secrets
from .scan import (
    DISCORD_BLOCKED_PLACEHOLDER,
    SECRET,
    has_secret,
    parse_since_seconds,
    sanitize_path,
    scan_argv,
    scan_file,
    scan_text,
    scrub_dry_run,
)

__all__ = [
    "DISCORD_BLOCKED_PLACEHOLDER",
    "KEYCHAIN_PREFIX",
    "KEYCHAIN_SERVICE",
    "KeychainBackend",
    "MemorySecretBackend",
    "Redactor",
    "SCHEME",
    "SECRET",
    "SecretBackend",
    "SecretHandle",
    "StreamRedactor",
    "audit_permissions",
    "backend_for_ref",
    "ensure_private_dir",
    "extract_handles",
    "has_secret",
    "is_within_root",
    "parse_env_spec",
    "parse_handle",
    "parse_handle_candidates",
    "parse_secrets_toml",
    "parse_secrets_toml_text",
    "parse_since_seconds",
    "resolve_backend",
    "run_with_secrets",
    "sanitize_path",
    "scan_argv",
    "scan_file",
    "scan_text",
    "scrub_dry_run",
    "secret_variants",
    "tighten_private_file",
    "validate_env_name",
    "validate_machine_name",
    "validate_name",
    "validate_scope",
]
