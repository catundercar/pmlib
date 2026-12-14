"""Layer 0 cross-language data contracts and lightweight Draft 2020-12 JSON Schema validator.

Zero external dependencies; Python 3.9+ compatible.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any, Mapping


STATE_CONTRACT_VERSION = 1
TOKENS_CONTRACT_VERSION = 1
REMOTE_STATES_CONTRACT_VERSION = 1
FLYWHEEL_CONTRACT_VERSION = 1

CONTRACT_VERSIONS: dict[str, int] = {
    "state": STATE_CONTRACT_VERSION,
    "tokens": TOKENS_CONTRACT_VERSION,
    "remote-states": REMOTE_STATES_CONTRACT_VERSION,
    "flywheel": FLYWHEEL_CONTRACT_VERSION,
}

CONTRACTS_DIR = Path(__file__).resolve().parent
FIXTURES_DIR = CONTRACTS_DIR / "fixtures"

_SCHEMA_CACHE: dict[str, dict[str, Any]] = {}


def schema_path(name: str) -> Path:
    """Return the path to `<name>.schema.json` under `pmlib/contracts/`."""
    return CONTRACTS_DIR / f"{name}.schema.json"


def fixture_path(name: str) -> Path:
    """Return the path to `<name>.fixture.json` under `pmlib/contracts/fixtures/`."""
    return FIXTURES_DIR / f"{name}.fixture.json"


def load_schema(name: str) -> dict[str, Any]:
    """Load and parse a contract JSON Schema by short name (`state`, `tokens`, `remote-states`)."""
    cached = _SCHEMA_CACHE.get(name)
    if cached is not None:
        return cached
    data = json.loads(schema_path(name).read_text(encoding="utf-8"))
    _SCHEMA_CACHE[name] = data
    return data


def load_fixture(name: str) -> dict[str, Any]:
    """Load and parse a sanitized golden fixture by short name."""
    return json.loads(fixture_path(name).read_text(encoding="utf-8"))


def _matches_type(value: Any, expected: str) -> bool:
    if expected == "object":
        return isinstance(value, dict)
    if expected == "array":
        return isinstance(value, list)
    if expected == "string":
        return isinstance(value, str)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "null":
        return value is None
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    return True


def _resolve_pointer(root: Mapping[str, Any], pointer: str) -> Mapping[str, Any]:
    if not pointer or pointer == "#":
        return root
    if not pointer.startswith("#/"):
        raise ValueError(f"unsupported JSON pointer: {pointer!r}")
    node: Any = root
    for raw_part in pointer[2:].split("/"):
        part = raw_part.replace("~1", "/").replace("~0", "~")
        if not isinstance(node, Mapping) or part not in node:
            raise ValueError(f"unresolved JSON pointer {pointer!r} at {part!r}")
        node = node[part]
    if not isinstance(node, Mapping):
        raise ValueError(f"JSON pointer {pointer!r} did not resolve to an object schema")
    return node


def _resolve_ref(
    ref: str,
    root_schema: Mapping[str, Any],
    base_dir: Path,
) -> tuple[Mapping[str, Any], Mapping[str, Any], Path]:
    if ref.startswith("#"):
        return _resolve_pointer(root_schema, ref), root_schema, base_dir
    file_part, _, frag = ref.partition("#")
    target_path = (base_dir / file_part).resolve()
    target_root = json.loads(target_path.read_text(encoding="utf-8"))
    pointer = f"#{frag}" if frag else "#"
    return _resolve_pointer(target_root, pointer), target_root, target_path.parent


def _validate(
    instance: Any,
    schema: Mapping[str, Any],
    root_schema: Mapping[str, Any],
    base_dir: Path,
    path: str,
    errors: list[str],
) -> None:
    if "$ref" in schema:
        target, new_root, new_dir = _resolve_ref(str(schema["$ref"]), root_schema, base_dir)
        _validate(instance, target, new_root, new_dir, path, errors)
        # Allow sibling keywords alongside $ref (Draft 2020-12) by continuing below if present.

    if "const" in schema and instance != schema["const"]:
        errors.append(f"{path}: expected const {schema['const']!r}, got {instance!r}")
        return

    if "enum" in schema and instance not in schema["enum"]:
        errors.append(f"{path}: expected one of {schema['enum']!r}, got {instance!r}")
        return

    if "type" in schema:
        raw_types = schema["type"]
        allowed = [raw_types] if isinstance(raw_types, str) else list(raw_types)
        if not any(_matches_type(instance, t) for t in allowed):
            errors.append(f"{path}: expected type {raw_types!r}, got {type(instance).__name__}")
            return

    if "oneOf" in schema:
        sub_matches = 0
        sub_errors: list[list[str]] = []
        for sub in schema["oneOf"]:
            branch_errs: list[str] = []
            _validate(instance, sub, root_schema, base_dir, path, branch_errs)
            if not branch_errs:
                sub_matches += 1
            else:
                sub_errors.append(branch_errs)
        if sub_matches != 1:
            errors.append(f"{path}: expected exactly 1 oneOf match, got {sub_matches}")

    if "anyOf" in schema:
        matched = False
        for sub in schema["anyOf"]:
            branch_errs = []
            _validate(instance, sub, root_schema, base_dir, path, branch_errs)
            if not branch_errs:
                matched = True
                break
        if not matched:
            errors.append(f"{path}: value did not match anyOf branches")

    if isinstance(instance, str):
        if "minLength" in schema and len(instance) < int(schema["minLength"]):
            errors.append(f"{path}: string length {len(instance)} < minLength {schema['minLength']}")
        if "pattern" in schema and re.search(str(schema["pattern"]), instance) is None:
            errors.append(f"{path}: string {instance!r} does not match pattern {schema['pattern']!r}")

    if isinstance(instance, (int, float)) and not isinstance(instance, bool):
        if "minimum" in schema and instance < schema["minimum"]:
            errors.append(f"{path}: number {instance!r} < minimum {schema['minimum']!r}")
        if "maximum" in schema and instance > schema["maximum"]:
            errors.append(f"{path}: number {instance!r} > maximum {schema['maximum']!r}")

    if isinstance(instance, list):
        if "minItems" in schema and len(instance) < int(schema["minItems"]):
            errors.append(f"{path}: array length {len(instance)} < minItems {schema['minItems']}")
        if "maxItems" in schema and len(instance) > int(schema["maxItems"]):
            errors.append(f"{path}: array length {len(instance)} > maxItems {schema['maxItems']}")
        if "items" in schema and isinstance(schema["items"], Mapping):
            item_schema = schema["items"]
            for idx, item in enumerate(instance):
                _validate(item, item_schema, root_schema, base_dir, f"{path}[{idx}]", errors)

    if isinstance(instance, dict):
        if "minProperties" in schema and len(instance) < int(schema["minProperties"]):
            errors.append(f"{path}: object properties {len(instance)} < minProperties {schema['minProperties']}")
        req = schema.get("required") or ()
        for key in req:
            if key not in instance:
                errors.append(f"{path}: missing required key {key!r}")
        props = schema.get("properties") if isinstance(schema.get("properties"), Mapping) else {}
        add_props = schema.get("additionalProperties", True)
        for key, val in instance.items():
            child_path = f"{path}.{key}"
            if key in props:
                _validate(val, props[key], root_schema, base_dir, child_path, errors)
            elif add_props is False:
                errors.append(f"{path}: unexpected additional property {key!r}")
            elif isinstance(add_props, Mapping):
                _validate(val, add_props, root_schema, base_dir, child_path, errors)


def validate_schema(
    instance: Any,
    schema: Mapping[str, Any],
    *,
    root_schema: Mapping[str, Any] | None = None,
    base_dir: Path | None = None,
    path: str = "$",
) -> list[str]:
    """Validate `instance` against `schema` (Draft 2020-12 subset) and return a list of error strings."""
    errors: list[str] = []
    _validate(
        instance,
        schema,
        schema if root_schema is None else root_schema,
        CONTRACTS_DIR if base_dir is None else base_dir,
        path,
        errors,
    )
    return errors


def validate_contract(name: str, instance: Any) -> list[str]:
    """Validate `instance` against `<name>.schema.json` under `pmlib/contracts/`."""
    schema = load_schema(name)
    return validate_schema(instance, schema, root_schema=schema, base_dir=CONTRACTS_DIR)
