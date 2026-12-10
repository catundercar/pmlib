"""Secret handle parsing (`secret://<scope>/<NAME>[@<version>]`) and `secrets.toml` declarations. Layer 1.

Handles never hold plaintext secret values. Scope resolution prefers `project:<slug>` over `global`.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any

from ..agents import _tomllib as tomllib
from ..errors import Refused

SCHEME = "secret://"
_SLUG_RE = re.compile(r"^[a-z0-9_][a-z0-9_-]*$")
NAME_RE = re.compile(r"^[A-Z][A-Z0-9_]{0,63}$")
ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
MACHINE_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,63}$")
VERSION_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
HANDLE_IN_TEXT_RE = re.compile(
    r"secret://(?:global|project:[a-z0-9_][a-z0-9_-]*|machine:[a-z0-9][a-z0-9_.-]{0,63})"
    r"/[A-Z][A-Z0-9_]{0,63}(?:@[A-Za-z0-9._-]{1,64})?"
)


def _valid_slug(slug: object) -> bool:
    return isinstance(slug, str) and bool(_SLUG_RE.match(slug))


@dataclass(frozen=True)
class SecretHandle:
    """Validated reference to a registered secret: `secret://<scope>/<NAME>[@<version>]`."""

    scope: str
    name: str
    version: str = ""

    @property
    def account(self) -> str:
        """Backend account identifier (`<scope>/<NAME>`)."""
        return f"{self.scope}/{self.name}"

    @property
    def key(self) -> str:
        """Index key in `secrets/index.json` (`<scope>/<NAME>`)."""
        return self.account

    @property
    def canonical(self) -> str:
        """Canonical handle without version (`secret://<scope>/<NAME>`)."""
        return f"{SCHEME}{self.scope}/{self.name}"

    @property
    def uri(self) -> str:
        """Full URI including `@<version>` when present."""
        if self.version:
            return f"{self.canonical}@{self.version}"
        return self.canonical

    @property
    def placeholder(self) -> str:
        """Redaction placeholder emitted in place of plaintext (`«secret://<scope>/<NAME>»`)."""
        return f"«{self.canonical}»"

    @property
    def scope_kind(self) -> str:
        if self.scope == "global":
            return "global"
        if self.scope.startswith("project:"):
            return "project"
        return "machine"

    @property
    def scope_target(self) -> str:
        if ":" in self.scope:
            return self.scope.split(":", 1)[1]
        return ""


def validate_name(raw: str) -> str:
    """Validate a secret `NAME` (`[A-Z][A-Z0-9_]{0,63}`)."""
    name = str(raw or "").strip()
    if not NAME_RE.fullmatch(name):
        raise Refused(f"invalid secret name {name!r}: expected [A-Z][A-Z0-9_]{{0,63}}")
    return name


def validate_env_name(raw: str) -> str:
    """Validate an environment variable name for injection."""
    name = str(raw or "").strip()
    if not ENV_NAME_RE.fullmatch(name):
        raise Refused(f"invalid environment variable name {name!r}")
    return name


def validate_machine_name(raw: str) -> str:
    """Validate a machine scope or `--on` machine name."""
    name = str(raw or "").strip()
    if not MACHINE_RE.fullmatch(name):
        raise Refused(f"invalid machine name {name!r}")
    return name


def validate_scope(raw: str) -> str:
    """Validate a secret scope (`global`, `project:<slug>`, or `machine:<name>`)."""
    scope = str(raw or "").strip()
    if scope == "global":
        return "global"
    if scope.startswith("project:"):
        slug = scope[len("project:"):]
        if not _valid_slug(slug):
            raise Refused(f"invalid project scope {scope!r}")
        return f"project:{slug}"
    if scope.startswith("machine:"):
        machine = scope[len("machine:"):]
        validate_machine_name(machine)
        return f"machine:{machine}"
    raise Refused(f"invalid secret scope {scope!r}: expected global, project:<slug>, or machine:<name>")


def _split_version(raw: str) -> tuple[str, str]:
    if "@" not in raw:
        return raw, ""
    base, ver = raw.rsplit("@", 1)
    if not VERSION_RE.fullmatch(ver):
        raise Refused(f"invalid secret version {ver!r}")
    return base, ver


def _parse_scoped_body(body: str, *, allow_project_shorthand: bool) -> tuple[str, str]:
    if "/" not in body:
        raise Refused(f"invalid secret handle: expected <scope>/<NAME>, got {body!r}")
    raw_scope, raw_name = body.split("/", 1)
    if "/" in raw_name:
        raise Refused(f"invalid secret handle {body!r}: unexpected extra '/'")
    if raw_scope in ("global",) or raw_scope.startswith(("project:", "machine:")):
        scope = validate_scope(raw_scope)
    elif allow_project_shorthand and _valid_slug(raw_scope):
        scope = f"project:{raw_scope}"
    else:
        raise Refused(f"invalid secret scope {raw_scope!r}: expected global, project:<slug>, or machine:<name>")
    return scope, validate_name(raw_name)


def parse_handle(
    raw: str,
    *,
    default_project: str = "",
    allow_shorthand: bool = True,
) -> SecretHandle:
    """Parse a full `secret://<scope>/<NAME>[@<version>]` handle (or shorthand when allowed).

    Shorthand rules (when `allow_shorthand=True`):
    - `global/<NAME>`, `project:<slug>/<NAME>`, `machine:<name>/<NAME>` -> explicit scope
    - `<slug>/<NAME>` -> `project:<slug>/<NAME>`
    - `<NAME>` -> `project:<default_project>/<NAME>` if `default_project` is set, else `global/<NAME>`
    """
    text = str(raw or "").strip()
    if not text:
        raise Refused("secret handle cannot be empty")
    if text.startswith(SCHEME):
        body, ver = _split_version(text[len(SCHEME):])
        scope, name = _parse_scoped_body(body, allow_project_shorthand=False)
        return SecretHandle(scope=scope, name=name, version=ver)
    if not allow_shorthand:
        raise Refused("secret reference must use `secret://<scope>/<NAME>` syntax (never pass plaintext values)")
    body, ver = _split_version(text)
    if "/" in body:
        scope, name = _parse_scoped_body(body, allow_project_shorthand=True)
        return SecretHandle(scope=scope, name=name, version=ver)
    name = validate_name(body)
    proj = str(default_project or "").strip()
    if proj:
        if not _valid_slug(proj):
            raise Refused(f"invalid project slug {proj!r}")
        return SecretHandle(scope=f"project:{proj}", name=name, version=ver)
    return SecretHandle(scope="global", name=name, version=ver)


def parse_handle_candidates(raw: str, *, default_project: str = "") -> list[SecretHandle]:
    """Return candidate handles in lookup priority order (`project:<slug>` -> `global` for bare `NAME`)."""
    text = str(raw or "").strip()
    if not text:
        raise Refused("secret handle cannot be empty")
    if text.startswith(SCHEME) or "/" in text:
        return [parse_handle(text, default_project=default_project, allow_shorthand=True)]
    body, ver = _split_version(text)
    name = validate_name(body)
    out: list[SecretHandle] = []
    proj = str(default_project or "").strip()
    if proj and _valid_slug(proj):
        out.append(SecretHandle(scope=f"project:{proj}", name=name, version=ver))
    out.append(SecretHandle(scope="global", name=name, version=ver))
    return out


def extract_handles(text: str | None) -> list[str]:
    """Extract canonical `secret://<scope>/<NAME>` handles referenced in `text`, deduplicated in order."""
    raw = str(text or "")
    if SCHEME not in raw:
        return []
    found: list[str] = []
    seen: set[str] = set()
    for match in HANDLE_IN_TEXT_RE.finditer(raw):
        token = match.group(0)
        try:
            handle = parse_handle(token, allow_shorthand=False)
        except Refused:
            continue
        if handle.canonical not in seen:
            seen.add(handle.canonical)
            found.append(handle.canonical)
    return found


def parse_env_spec(
    raw: str,
    *,
    default_project: str = "",
    require_scheme: bool = False,
) -> tuple[str, list[SecretHandle]]:
    """Parse `NAME=<ref>` into `(env_name, candidate_handles)`. Never echoes any invalid value."""
    text = str(raw or "").strip()
    if "=" not in text:
        raise Refused("invalid --env specification: expected NAME=secret://<scope>/<NAME>")
    env_name, ref_raw = text.split("=", 1)
    env_name = validate_env_name(env_name)
    ref_text = ref_raw.strip()
    if require_scheme and not ref_text.startswith(SCHEME):
        raise Refused(
            f"--env {env_name}=... must reference a `secret://<scope>/<NAME>` handle, never a plaintext value"
        )
    if ref_text.startswith(SCHEME):
        return env_name, [parse_handle(ref_text, allow_shorthand=False)]
    return env_name, parse_handle_candidates(ref_text, default_project=default_project)


def parse_secrets_toml_text(
    text: str,
    *,
    default_project: str = "",
) -> tuple[dict[str, SecretHandle], dict[str, SecretHandle]]:
    """Parse `secrets.toml` content into `(env_handles, file_handles)`.

    Accepts `[env]` (injected as environment variables) and optional `[files]` (injected as 0600 temp files
    whose path is placed in the named environment variable). Every entry MUST be a `secret://` handle.
    """
    try:
        doc: Any = tomllib.loads(text) if str(text or "").strip() else {}
    except tomllib.TOMLDecodeError as err:
        raise Refused(f"invalid secrets.toml syntax: {err}") from err
    if not isinstance(doc, dict):
        raise Refused("invalid secrets.toml: expected a TOML table")

    allowed_sections = {"env", "files"}
    unknown = sorted(set(doc.keys()) - allowed_sections)
    if unknown:
        raise Refused(f"unsupported section(s) in secrets.toml: {', '.join(unknown)} (expected [env] or [files])")

    def _parse_section(section_name: str) -> dict[str, SecretHandle]:
        raw_sec = doc.get(section_name)
        if raw_sec is None:
            return {}
        if not isinstance(raw_sec, dict):
            raise Refused(f"invalid [{section_name}] section in secrets.toml: expected key = \"secret://...\" table")
        out: dict[str, SecretHandle] = {}
        for k, v in raw_sec.items():
            env_key = validate_env_name(str(k))
            if not isinstance(v, str) or not v.strip().startswith(SCHEME):
                raise Refused(
                    f"secrets.toml [{section_name}].{env_key} must be a `secret://<scope>/<NAME>` handle "
                    "(never put plaintext values in secrets.toml)"
                )
            out[env_key] = parse_handle(v.strip(), default_project=default_project, allow_shorthand=False)
        return out

    return _parse_section("env"), _parse_section("files")


def parse_secrets_toml(
    path: Path | str,
    *,
    default_project: str = "",
) -> tuple[dict[str, SecretHandle], dict[str, SecretHandle]]:
    """Read and parse a `secrets.toml` file into `(env_handles, file_handles)`."""
    target = Path(path)
    if not target.is_file():
        raise Refused(f"secrets declaration file not found: {target}")
    try:
        content = target.read_text(encoding="utf-8")
    except OSError as err:
        raise Refused(f"cannot read secrets declaration file {target}: {err}") from err
    return parse_secrets_toml_text(content, default_project=default_project)
