"""Profiles and `WorkerSpec`: the words a dispatch picks a worker by (light, standard, hard, deep, and config.json's
own), who reviews each, what Fable falls back to, and the ladder escalate climbs. Layer 1."""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Callable, Mapping

from .. import config as config_mod
from ..errors import Refused
from . import base as base_mod


def is_fable(model: str | None) -> bool:
    return "fable" in (model or "").lower()


# Profiles: a PM picks a word (`dispatch --profile hard`), not a model ID. config.json's `profiles` replaces or adds
# whole entries ({"profiles": {"hard": {"kind": "codex", "effort": "xhigh"}}}); a profile without a kind is Claude's.
PROFILES = {
    "light": {"kind": "claude", "model": "sonnet", "effort": "medium"},
    "standard": {"kind": "claude", "model": "opus"},
    "hard": {"kind": "claude", "model": "opus", "effort": "xhigh", "advisor": "fable"},
    "deep": {"kind": "claude", "model": "fable", "effort": "high"},
}


# The user decides before these start, as before any Fable worker (asks_first): dispatch only asks, until --confirmed.
ASK_FIRST = ("deep",)


# Who reviews a profile's work, a model other than the one that wrote it; config.json's `review` changes entries.
# A value is a Claude model, or {"kind": ..., "model": ..., "effort": ...}.
REVIEW_MODELS = {"light": "opus", "standard": "fable", "hard": "fable", "deep": "opus"}


# Without Fable (config.json {"fable": false}: Bedrock, Vertex, a gateway, an account without it): hard runs without
# its Fable advisor, deep is not offered, and a review the table gave to Fable goes to this model, not Opus, so the
# model that wrote the code does not review it. Profiles and review entries the user wrote still win.
NO_FABLE_REVIEWER = "sonnet"


# What a Claude process that runs on Fable falls back to when Fable cannot be used (`--fallback-model`).
FABLE_FALLBACK = {"worker": "opus", "reviewer": "sonnet"}


# One step at a time, light to deep. Deep asks the user first, as any Fable worker does (asks_first).
LADDER = ("light", "standard", "hard", "deep")


@dataclass
class WorkerSpec:
    """Typed worker configuration replacing mutated `argparse.Namespace` bags."""

    profile: str = ""
    kind: str = ""
    model: str = ""
    effort: str = ""
    advisor: str = ""
    advisor_dropped: str = ""
    fallback: str = ""
    codex_profile: str = ""
    provider: str = ""
    pool_said: str = ""
    preapproved: bool = False
    pool_before: int = 0
    name: str = ""
    branch: str = ""
    dry_run: bool = False
    fast: bool = False

    @classmethod
    def from_args(cls, a: Any) -> WorkerSpec:
        if isinstance(a, cls):
            return cls(
                profile=a.profile,
                kind=a.kind,
                model=a.model,
                effort=a.effort,
                advisor=a.advisor,
                advisor_dropped=a.advisor_dropped,
                fallback=a.fallback,
                codex_profile=a.codex_profile,
                provider=a.provider,
                pool_said=a.pool_said,
                preapproved=a.preapproved,
                pool_before=a.pool_before,
                name=a.name,
                branch=a.branch,
                dry_run=a.dry_run,
                fast=a.fast,
            )
        return cls(
            profile=getattr(a, "profile", None) or "",
            kind=getattr(a, "kind", None) or "",
            model=getattr(a, "model", None) or "",
            effort=getattr(a, "effort", None) or "",
            advisor=getattr(a, "advisor", None) or "",
            advisor_dropped=getattr(a, "advisor_dropped", None) or "",
            fallback=getattr(a, "fallback", None) or "",
            codex_profile=getattr(a, "codex_profile", None) or "",
            provider=getattr(a, "provider", None) or "",
            pool_said=getattr(a, "pool_said", None) or "",
            preapproved=bool(getattr(a, "preapproved", False)),
            pool_before=int(getattr(a, "pool_before", 0) or 0),
            name=getattr(a, "name", None) or "",
            branch=getattr(a, "branch", None) or "",
            dry_run=bool(getattr(a, "dry_run", False)),
            fast=bool(getattr(a, "fast", False)),
        )

    def apply_to(self, a: Any) -> Any:
        """Write resolved fields back onto a legacy Namespace or duck-typed object."""
        a.profile = self.profile
        a.kind = self.kind
        a.model = self.model
        a.effort = self.effort
        a.advisor = self.advisor
        a.advisor_dropped = self.advisor_dropped
        a.fallback = self.fallback
        return a

    def asks_first(self) -> bool:
        return self.profile in ASK_FIRST or is_fable(self.model)

    def to_record(self) -> dict[str, str]:
        record = {
            "profile": self.profile,
            "kind": self.kind,
            "model": self.model,
            "effort": self.effort,
            "advisor": self.advisor,
        }
        if self.provider:
            record["provider"] = self.provider
        return record

    def summary(self) -> str:
        kind = f"{self.kind} -p {self.provider}" if self.provider else self.kind
        said = " ".join(x for x in (kind, self.model, self.effort) if x) + (
            f", advisor {self.advisor}" if self.advisor else ""
        )
        return f"{self.profile}: {said}" if self.profile else said

    def engine_label(self) -> str:
        model = self.model or self.kind
        return "·".join(x for x in (model[:1].upper() + model[1:], self.effort) if x)

    def fallback_said(self, tr_fn: Callable[[str, str], str] | None = None) -> str:
        if not self.fallback:
            return ""
        translate = config_mod.tr if tr_fn is None else tr_fn
        return translate(
            f"; falls back to {self.fallback} if Fable cannot be used",
            f"；Fable 不可用时会退到 {self.fallback}",
        )


def asks_first(a: Any) -> bool:
    """The user decides before a Fable worker starts (the user's words: "deep 档先问我"): a profile in ASK_FIRST,
    or any Fable model, however it was named. A Fable advisor is hard's, which the PM picks on its own."""
    return getattr(a, "profile", "") in ASK_FIRST or is_fable(getattr(a, "model", ""))


def fable_on(cfg: Mapping[str, Any] | None = None) -> bool:
    """Fable can be used here: true unless config.json says {"fable": false}."""
    cfg_map = config_mod.config() if cfg is None else cfg
    return cfg_map.get("fable", True) is not False


def builtin_profiles(cfg: Mapping[str, Any] | None = None) -> dict[str, dict[str, Any]]:
    if fable_on(cfg):
        return PROFILES
    return {
        k: {f: x for f, x in v.items() if not (f == "advisor" and is_fable(x))}
        for k, v in PROFILES.items()
        if not is_fable(v.get("model"))
    }


def profiles(cfg: Mapping[str, Any] | None = None) -> dict[str, dict[str, Any]]:
    cfg_map = config_mod.config() if cfg is None else cfg
    mine = cfg_map.get("profiles") or {}
    return {**builtin_profiles(cfg_map), **{k: v for k, v in mine.items() if isinstance(v, dict)}}


def profile_summaries(cfg: Mapping[str, Any] | None = None) -> list[dict[str, str]]:
    """Compact summary list of available profiles (`[{name, kind, model, effort}]`) for state and config views."""
    table = profiles(cfg)
    out: list[dict[str, str]] = []
    for name, raw in table.items():
        if not isinstance(raw, Mapping):
            continue
        out.append({
            "name": str(name),
            "kind": str(raw.get("kind") or "claude"),
            "model": str(raw.get("model") or ""),
            "effort": str(raw.get("effort") or ""),
        })
    return out


_ANSI_CSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]")
_WHITESPACE_CTRL_RE = re.compile(r"[\r\n\t]+")
_MULTI_SPACE_RE = re.compile(r" {2,}")
_SAFE_KIND_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_SAFE_MODEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/@+-]{0,127}$")
_SAFE_EFFORT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,31}$")
_LABEL_MAX_LEN = 80
_PROFILE_NAME_MAX_LEN = 64


def _clean_label(raw: Any) -> str:
    if not isinstance(raw, str):
        return ""
    text = _ANSI_CSI_RE.sub("", raw)
    text = _WHITESPACE_CTRL_RE.sub(" ", text)
    text = _CONTROL_CHAR_RE.sub("", text)
    text = _MULTI_SPACE_RE.sub(" ", text).strip()
    if len(text) > _LABEL_MAX_LEN:
        text = text[:_LABEL_MAX_LEN].rstrip()
    return text


def _clean_kind(raw: Any) -> str:
    if not isinstance(raw, str) or _CONTROL_CHAR_RE.search(raw):
        return ""
    val = raw.strip()
    return val if _SAFE_KIND_RE.fullmatch(val) else ""


def _clean_model(raw: Any) -> str:
    if not isinstance(raw, str) or _CONTROL_CHAR_RE.search(raw):
        return ""
    val = raw.strip()
    if not _SAFE_MODEL_RE.fullmatch(val):
        return ""
    if ".." in val or "//" in val or ":/" in val:
        return ""
    return val


def _clean_effort(raw: Any) -> str:
    if not isinstance(raw, str) or _CONTROL_CHAR_RE.search(raw):
        return ""
    val = raw.strip()
    return val if _SAFE_EFFORT_RE.fullmatch(val) else ""


def _clean_profile_name(raw: Any) -> str:
    if not isinstance(raw, str) or _CONTROL_CHAR_RE.search(raw):
        return ""
    val = raw.strip()
    if not val or len(val) > _PROFILE_NAME_MAX_LEN:
        return ""
    if any(ch.isspace() for ch in val) or "/" in val or "\\" in val or ".." in val or val.startswith("-"):
        return ""
    return val


def _clean_models(raw: Any) -> list[dict[str, str]]:
    if not isinstance(raw, list):
        return []
    out: list[dict[str, str]] = []
    seen: set[str] = set()
    for item in raw:
        if isinstance(item, str):
            val = _clean_model(item)
            lbl = val
        elif isinstance(item, Mapping):
            val = _clean_model(item.get("value"))
            lbl = _clean_label(item.get("label")) or val
        else:
            continue
        if not val or val in seen:
            continue
        seen.add(val)
        out.append({"value": val, "label": lbl})
    return out


def _has_nonempty_argv(raw_spec: Mapping[str, Any]) -> bool:
    argv = raw_spec.get("argv")
    return isinstance(argv, list) and any(isinstance(x, str) and x.strip() for x in argv)


def provider_catalog(cfg: Mapping[str, Any] | None = None) -> dict[str, Any] | None:
    """Sanitized display catalog extracted from `config.json` for `dash_state` (`labels`, `agents`, `profiles`).

    Returns `None` when `config.json` defines no provider display aliases, agent presets, or user profiles so
    snapshots without custom configuration stay backward compatible. Never exposes `argv`, `env`, API keys,
    tokens, secrets, or local filesystem paths.
    """
    cfg_map = config_mod.config() if cfg is None else cfg
    if not isinstance(cfg_map, Mapping):
        return None

    labels: dict[str, str] = {}
    raw_labels = cfg_map.get("provider_labels")
    if isinstance(raw_labels, Mapping):
        for raw_kind, raw_label in raw_labels.items():
            kind = _clean_kind(raw_kind)
            label = _clean_label(raw_label)
            if kind and label:
                labels[kind] = label

    agents: list[dict[str, Any]] = []
    raw_agents = cfg_map.get("agents")
    if isinstance(raw_agents, Mapping):
        seen_kinds: set[str] = set()
        for raw_kind, raw_spec in raw_agents.items():
            if not isinstance(raw_spec, Mapping):
                continue
            kind = _clean_kind(raw_kind)
            if not kind or kind in seen_kinds:
                continue
            label = _clean_label(raw_spec.get("label"))
            if label:
                # agents.<kind>.label overrides provider_labels.<kind> on conflict.
                labels[kind] = label
            primary = raw_spec.get("primary") if isinstance(raw_spec.get("primary"), bool) else None
            models = _clean_models(raw_spec.get("models"))
            has_display = bool(label) or primary is not None or bool(models)
            is_custom_runnable = kind not in base_mod.AGENT_KINDS and _has_nonempty_argv(raw_spec)
            if not (has_display or is_custom_runnable):
                continue
            seen_kinds.add(kind)
            entry: dict[str, Any] = {"kind": kind}
            if label:
                entry["label"] = label
            if primary is not None:
                entry["primary"] = primary
            if models:
                entry["models"] = models
            agents.append(entry)

    profiles_out: list[dict[str, str]] = []
    raw_profiles = cfg_map.get("profiles")
    if isinstance(raw_profiles, Mapping):
        seen_profiles: set[str] = set()
        for raw_name, raw_spec in raw_profiles.items():
            if not isinstance(raw_spec, Mapping):
                continue
            name = _clean_profile_name(raw_name)
            if not name or name in seen_profiles:
                continue
            raw_kind = raw_spec.get("kind")
            if raw_kind is None or (
                isinstance(raw_kind, str) and not _CONTROL_CHAR_RE.search(raw_kind) and not raw_kind.strip()
            ):
                kind = "claude"
            else:
                kind = _clean_kind(raw_kind)
            if not kind:
                continue
            seen_profiles.add(name)
            item: dict[str, str] = {"name": name, "kind": kind}
            label = _clean_label(raw_spec.get("label"))
            if label:
                item["label"] = label
            model = _clean_model(raw_spec.get("model"))
            if model:
                item["model"] = model
            effort = _clean_effort(raw_spec.get("effort"))
            if effort:
                item["effort"] = effort
            profiles_out.append(item)

    if not labels and not agents and not profiles_out:
        return None
    return {
        "labels": labels,
        "agents": agents,
        "profiles": profiles_out,
    }


def review_models(cfg: Mapping[str, Any] | None = None) -> dict[str, Any]:
    cfg_map = config_mod.config() if cfg is None else cfg
    table = REVIEW_MODELS if fable_on(cfg_map) else {
        k: NO_FABLE_REVIEWER if is_fable(v) else v for k, v in REVIEW_MODELS.items()
    }
    return {**table, **(cfg_map.get("review") or {})}


def fable_fallback(kind: str, model: str, role: str = "worker", *, cfg: Mapping[str, Any] | None = None) -> str:
    """The --fallback-model for a Claude process that runs on Fable, else "". Claude switches without a word (only
    its session log says so), so the dispatch and review notes name it. A Fable advisor is not covered: an advisor
    that cannot be used makes Claude exit at once whatever the fallback (see hold_exited). config.json
    claude.fable_fallback: one model for every role instead."""
    cfg_map = config_mod.config() if cfg is None else cfg
    mine = (cfg_map.get("claude") or {}).get("fable_fallback") or ""
    return (mine or FABLE_FALLBACK[role]) if kind == "claude" and is_fable(model) else ""


def fallback_said(a: Any, *, tr_fn: Callable[[str, str], str] | None = None) -> str:
    fallback = getattr(a, "fallback", "")
    if not fallback:
        return ""
    translate = config_mod.tr if tr_fn is None else tr_fn
    return translate(
        f"; falls back to {fallback} if Fable cannot be used",
        f"；Fable 不可用时会退到 {fallback}",
    )


def resolve_worker_spec(
    given: Any,
    role: str = "worker",
    *,
    cfg: Mapping[str, Any] | None = None,
    kinds: Mapping[str, Mapping[str, Any]] | None = None,
    tr_fn: Callable[[str, str], str] | None = None,
) -> WorkerSpec:
    """Resolve a `WorkerSpec` from CLI flags/spec, profile table, config.json, and agent capabilities.
    Raises `Refused` when an unknown profile is requested."""
    cfg_map = config_mod.config() if cfg is None else cfg
    kinds_map = base_mod.agent_kinds(cfg_map) if kinds is None else kinds
    translate = config_mod.tr if tr_fn is None else tr_fn

    spec = WorkerSpec.from_args(given)
    role_cfg = cfg_map.get(role) or cfg_map.get("worker") or {}
    explicit_profile = getattr(given, "profile", None) or ""
    name = explicit_profile or role_cfg.get("profile") or ""
    base: dict[str, Any] = dict(role_cfg) if isinstance(role_cfg, Mapping) else {}
    if name:
        table = profiles(cfg_map)
        if name not in table:
            off = name in PROFILES and not fable_on(cfg_map)
            raise Refused(translate(
                f"no profile {name}; known: {', '.join(table)}"
                + (' (config.json has "fable": false: no Fable here)' if off else ""),
                f"没有档位 {name}；已有：{', '.join(table)}"
                + ('（config.json 里设了 "fable": false，这里用不了 Fable）' if off else ""),
            ))
        base = {"kind": "claude", **table[name]}
        if not explicit_profile:
            extra = {k: v for k, v in role_cfg.items() if k != "profile"}
            if extra.get("kind") and extra["kind"] != base["kind"]:
                base = {}  # the profile's model, effort and advisor are its program's, not this one's
            base.update(extra)

    default = base.get("kind") or "codex"
    spec.kind = spec.kind or default
    # A configured model or effort belongs to the configured program, not to another one named on the command line.
    mine = base if spec.kind == default else {}
    spec.model = spec.model or mine.get("model") or ""
    spec.effort = spec.effort or mine.get("effort") or ""
    given_advisor = getattr(given, "advisor", None)
    spec.advisor = "" if given_advisor == "none" else given_advisor or mine.get("advisor") or ""
    # Only some programs take an advisor; for the others it is left out, and the dispatch note says so.
    spec.advisor_dropped = spec.advisor if spec.advisor and not (kinds_map.get(spec.kind) or {}).get("advisor") else ""
    if spec.advisor_dropped:
        spec.advisor = ""
    spec.fallback = fable_fallback(spec.kind, spec.model, "reviewer" if role == "reviewer" else "worker", cfg=cfg_map)
    spec.profile = name
    return spec


def worker_record(a: Any) -> dict[str, str]:
    """The task's `worker` field: what the worker was actually started with."""
    if isinstance(a, WorkerSpec):
        return a.to_record()
    record = {"profile": a.profile, "kind": a.kind, "model": a.model, "effort": a.effort, "advisor": a.advisor}
    if getattr(a, "provider", ""):
        record["provider"] = a.provider  # the codex profile (`codex -p <name>`) it runs on
    return record


def worker_summary(a: Any) -> str:
    """"hard: claude opus xhigh, advisor fable", or "codex" without a profile, as the dispatch note says it."""
    if isinstance(a, WorkerSpec):
        return a.summary()
    kind = f"{a.kind} -p {a.provider}" if getattr(a, "provider", "") else a.kind
    said = " ".join(x for x in (kind, a.model, a.effort) if x) + (f", advisor {a.advisor}" if a.advisor else "")
    return f"{a.profile}: {said}" if a.profile else said


def ladder(cfg: Mapping[str, Any] | None = None) -> tuple[str, ...]:
    """The steps there are here: without Fable ({"fable": false}) it ends at hard, unless config.json's `profiles`
    brings deep back."""
    known = profiles(cfg)
    return tuple(p for p in LADDER if p in known)


def engine_label(b: Any) -> str:
    """"Opus·xhigh": the model (else the program) and effort a worker runs with, as the task log says it."""
    if isinstance(b, WorkerSpec):
        return b.engine_label()
    model = b.model or b.kind
    return "·".join(x for x in (model[:1].upper() + model[1:], b.effort) if x)
