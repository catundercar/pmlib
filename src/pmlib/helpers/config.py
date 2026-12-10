"""Helper settings: limits, timeouts and defaults from config.json, and where and how a helper terminal starts.
Layer 3.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping

from ..agents.base import agent_kinds
from ..agents.profiles import PROFILES, WorkerSpec, fable_fallback, fable_on, profile_summaries, profiles
from ..context import Context
from ..errors import NotFound, Refused
from ..procs import SESSION_ENV
from ..project.project import ProjectRegistry
from ..store import change_global_config, registration_slug, valid_slug
from ..terminals.tabs import hc_name


HELPER_MAX = 3           # default concurrent helpers per agent (PM or worker); config.json helpers.max
HELPER_PROJECT_MAX = 10  # default concurrent active threads + helpers per project; config.json helpers.project_max
HELPER_TIMEOUT = 1800    # default helper timeout in seconds (30 min); config.json helpers.timeout
HELPER_SCREEN_LINES = 60 # lines captured from terminal screen when a helper stops without writing its result file
HELPER_WAIT_MAX_PRINT = 4000

ADVISOR_HELPER_NAME = "advisor"
ADVISOR_MAX_CALLS = 2         # default advisor calls per task; config.json advisor.max_calls
ADVISOR_TIMEOUT = 300         # default per-call wait timeout in seconds; config.json advisor.timeout
ADVISOR_DIFF_STAT_MAX = 4000  # max chars for `git diff --stat` attached via --diff
ADVISOR_DIFF_MAX = 16000      # max chars for `git diff` body attached via --diff
ADVISOR_FILE_MAX = 8000       # max chars per file attached via --files
ADVISOR_FILES_TOTAL_MAX = 24000  # max total chars across all --files attachments
ADVISOR_OFF_VALUES = frozenset({"", "off", "none"})

HELPER_DEFAULT_PROFILES = ("opus", "neon", "light")


def _strict_positive_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        n = int(value)
    except (TypeError, ValueError):
        return None
    return n if n > 0 else None


def _positive_int(value: Any, default: int) -> int:
    parsed = _strict_positive_int(value)
    return parsed if parsed is not None else default


def _normalize_advisor_profile_value(value: Any) -> str:
    text = str(value or "").strip()
    return "" if text.lower() in ADVISOR_OFF_VALUES else text


def _is_legacy_pm_advisor_usage(raw: Mapping[str, Any]) -> bool:
    """Detect legacy PM runtime usage dicts stored under `pms/<slug>.json` `advisor` before `advisor_usage`."""
    return "calls" in raw and "helper" in raw


def helpers_cfg_for(ctx: Context) -> dict[str, Any]:
    cfg = ctx.config.read().get("helpers")
    return cfg if isinstance(cfg, dict) else {}


def helpers_max_for(ctx: Context) -> int:
    return _positive_int(helpers_cfg_for(ctx).get("max"), HELPER_MAX)


def helpers_project_max_for(ctx: Context) -> int:
    return _positive_int(helpers_cfg_for(ctx).get("project_max"), HELPER_PROJECT_MAX)


def helpers_timeout_for(ctx: Context) -> int:
    return _positive_int(helpers_cfg_for(ctx).get("timeout"), HELPER_TIMEOUT)


def advisor_cfg_for(ctx: Context) -> dict[str, Any]:
    cfg = ctx.config.read().get("advisor")
    return cfg if isinstance(cfg, dict) else {}


def project_advisor_override(rec: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Return normalized per-project advisor override `{profile, max_calls}` from `pms/<slug>.json`, or `None`.

    Fields not explicitly overridden on the project registration are `None`; an explicit `profile: ""` (or
    `off`/`none`) is preserved as `""` so a project can disable a globally configured advisor.
    """
    if not isinstance(rec, Mapping):
        return None
    raw = rec.get("advisor")
    if not isinstance(raw, Mapping) or _is_legacy_pm_advisor_usage(raw):
        return None
    has_profile = "profile" in raw and raw.get("profile") is not None
    parsed_max = _strict_positive_int(raw.get("max_calls")) if "max_calls" in raw else None
    if not has_profile and parsed_max is None:
        return None
    return {
        "profile": _normalize_advisor_profile_value(raw.get("profile")) if has_profile else None,
        "max_calls": parsed_max,
    }


def global_advisor_config(ctx: Context, *, cfg: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Return global advisor settings `{profile, max_calls}` from `config.json` (with default `max_calls=2`)."""
    cfg_map = ctx.config.read() if cfg is None else cfg
    acfg = cfg_map.get("advisor") if isinstance(cfg_map.get("advisor"), dict) else {}
    raw_profile = acfg.get("profile") if "profile" in acfg else cfg_map.get("advisor_profile")
    return {
        "profile": _normalize_advisor_profile_value(raw_profile),
        "max_calls": _positive_int(acfg.get("max_calls"), ADVISOR_MAX_CALLS),
    }


def effective_advisor_config(
    ctx: Context,
    *,
    project_rec: Mapping[str, Any] | None = None,
    cli_profile: str | None = None,
    cli_max_calls: int | None = None,
    cfg: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Resolve effective `{profile, max_calls, source}` with priority: CLI > project > global > default(max_calls=2)."""
    glob = global_advisor_config(ctx, cfg=cfg)
    proj = project_advisor_override(project_rec)

    if cli_profile is not None and str(cli_profile).strip():
        eff_profile = _normalize_advisor_profile_value(cli_profile)
    elif proj is not None and proj["profile"] is not None:
        eff_profile = str(proj["profile"])
    else:
        eff_profile = str(glob["profile"])

    cli_mc = _strict_positive_int(cli_max_calls)
    if cli_mc is not None:
        eff_max_calls = cli_mc
    elif proj is not None and proj["max_calls"] is not None:
        eff_max_calls = int(proj["max_calls"])
    else:
        eff_max_calls = int(glob["max_calls"])

    if not eff_profile:
        source = "none"
    elif proj is not None and (proj["profile"] is not None or proj["max_calls"] is not None):
        source = "project"
    else:
        source = "global"

    return {
        "profile": eff_profile,
        "max_calls": eff_max_calls,
        "source": source,
    }


def pm_advisor_state(
    ctx: Context,
    rec: Mapping[str, Any] | None,
    *,
    cfg: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Effective advisor state for a single PM entry in `pm.py state` (`dash_state`)."""
    override = project_advisor_override(rec)
    eff = effective_advisor_config(ctx, project_rec=rec, cfg=cfg)
    return {
        "profile": eff["profile"],
        "max_calls": eff["max_calls"],
        "source": eff["source"],
        "override": override,
    }


def advisor_max_calls_for(
    ctx: Context,
    *,
    project_rec: Mapping[str, Any] | None = None,
    max_calls: int | None = None,
) -> int:
    """Resolve advisor max calls with priority: CLI > project override > global config > default(2)."""
    return int(effective_advisor_config(ctx, project_rec=project_rec, cli_max_calls=max_calls)["max_calls"])


def advisor_timeout_for(ctx: Context) -> int:
    return _positive_int(advisor_cfg_for(ctx).get("timeout"), ADVISOR_TIMEOUT)


def advisor_profile_for(ctx: Context, *, project_rec: Mapping[str, Any] | None = None) -> str:
    """Resolve advisor profile with priority: project override > global config (`advisor.profile` / `advisor_profile`)."""
    return str(effective_advisor_config(ctx, project_rec=project_rec)["profile"])


def resolve_advisor_spec(
    ctx: Context,
    profile: str | None = None,
    *,
    project_rec: Mapping[str, Any] | None = None,
) -> WorkerSpec:
    """Resolve an advisor's `WorkerSpec` with priority: explicit `--profile` > project `pms/<pm>.json` `advisor` >
    global `config.json` (`advisor.profile` / `advisor_profile`). Raises `Refused` when unconfigured or unknown."""
    cfg = ctx.config.read()
    table = profiles(cfg)
    explicit = str(profile or "").strip()
    proj = project_advisor_override(project_rec)
    if explicit:
        name = explicit
    elif proj is not None and proj["profile"] is not None:
        name = str(proj["profile"])
    else:
        name = str(global_advisor_config(ctx)["profile"])
    if not name:
        known = ", ".join(table)
        cfg_path = ctx.config.path()
        if not explicit and proj is not None and proj["profile"] == "":
            proj_slug = registration_slug(project_rec) or str((project_rec or {}).get("project") or "project")
            raise Refused(ctx.config.tr(
                f"advisor is disabled for project {proj_slug}: pass `--profile <name>`, "
                f"run `pm.py advise config --project {proj_slug} --profile <name>`, or `--clear` to inherit global; "
                f"known profiles: {known}",
                f"项目 {proj_slug} 已关闭 advisor：请传 `--profile <档位>`，"
                f"或运行 `pm.py advise config --project {proj_slug} --profile <档位>` / `--clear` 恢复继承全局；"
                f"可用档位：{known}",
            ))
        raise Refused(ctx.config.tr(
            f"no advisor profile configured: pass `--profile <name>`, run `pm.py advise config --profile <name>`, "
            f"or set `\"advisor\": {{\"profile\": \"<name>\"}}` in {cfg_path}; "
            f"known profiles: {known}",
            f"未配置 advisor 档位：请传 `--profile <档位>`、运行 `pm.py advise config --profile <档位>`，"
            f"或在 {cfg_path} 里设置 `\"advisor\": {{\"profile\": \"<档位>\"}}`；可用档位：{known}",
        ))
    if name not in table:
        off = name in PROFILES and not fable_on(cfg)
        raise Refused(ctx.config.tr(
            f"no profile {name}; known: {', '.join(table)}"
            + (' (config.json has "fable": false: no Fable here)' if off else ""),
            f"没有档位 {name}；已有：{', '.join(table)}"
            + ("（config.json 里设了 \"fable\": false，这里用不了 Fable）" if off else ""),
        ))
    base = {"kind": "claude", **table[name]}
    spec = WorkerSpec(
        profile=name,
        kind=str(base.get("kind") or "claude"),
        model=str(base.get("model") or ""),
        effort=str(base.get("effort") or ""),
        advisor="",
    )
    spec.fallback = fable_fallback(spec.kind, spec.model, "worker", cfg=cfg)
    return spec


def _resolve_single_project_target(ctx: Context, target: str) -> tuple[str, dict[str, Any]]:
    raw = str(target or "").strip()
    if not raw:
        raise Refused(ctx.config.tr(
            "project/pm identifier cannot be empty",
            "项目 / PM 名称不能为空",
        ))
    candidates: list[str] = [raw]
    if raw.startswith("pm-") and len(raw) > 3:
        candidates.append(raw[3:])
    for cand in candidates:
        if valid_slug(cand):
            direct = ctx.store.registration(cand)
            if isinstance(direct, dict):
                return registration_slug(direct) or cand, direct
    regs = ctx.store.registrations()
    for key in ("name", "slug", "project", "display_name"):
        matches = [r for r in regs if str(r.get(key) or "").strip() == raw]
        if len(matches) == 1:
            rec = matches[0]
            return registration_slug(rec) or raw, rec
        if len(matches) > 1:
            names = ", ".join(registration_slug(r) or str(r.get("name") or "") for r in matches)
            raise Refused(ctx.config.tr(
                f"ambiguous project target {raw!r}; matches: {names}",
                f"项目目标 {raw!r} 匹配到多个项目：{names}",
            ))
    if Path(raw).expanduser().is_dir():
        found = ProjectRegistry(ctx).pm_record(raw)
        if isinstance(found, dict):
            return registration_slug(found) or raw, found
    known = ", ".join(sorted({registration_slug(r) or str(r.get("name") or "") for r in regs if r}))
    raise NotFound(ctx.config.tr(
        f"no registered project/PM matching {raw!r}" + (f"; known: {known}" if known else ""),
        f"找不到已注册的项目或 PM：{raw!r}" + (f"；已有：{known}" if known else ""),
    ))


def resolve_project_target(
    ctx: Context,
    *,
    project: str | None = None,
    pm: str | None = None,
) -> tuple[str | None, dict[str, Any] | None]:
    """Resolve optional `--project` / `--pm` flags to `(slug, registration_dict)`, or `(None, None)` for global scope."""
    proj_raw = str(project).strip() if project is not None else ""
    pm_raw = str(pm).strip() if pm is not None else ""
    if project is not None and not proj_raw:
        raise Refused(ctx.config.tr("--project cannot be empty", "--project 不能为空"))
    if pm is not None and not pm_raw:
        raise Refused(ctx.config.tr("--pm cannot be empty", "--pm 不能为空"))
    if not proj_raw and not pm_raw:
        return None, None
    if proj_raw and pm_raw:
        slug_p, rec_p = _resolve_single_project_target(ctx, proj_raw)
        slug_m, _rec_m = _resolve_single_project_target(ctx, pm_raw)
        if slug_p != slug_m:
            raise Refused(ctx.config.tr(
                f"--project {proj_raw!r} ({slug_p}) and --pm {pm_raw!r} ({slug_m}) refer to different projects",
                f"--project {proj_raw!r}（{slug_p}）与 --pm {pm_raw!r}（{slug_m}）指向不同项目",
            ))
        return slug_p, rec_p
    return _resolve_single_project_target(ctx, proj_raw or pm_raw)


def advisor_config_view(
    ctx: Context,
    *,
    project: str | None = None,
    pm: str | None = None,
) -> dict[str, Any]:
    """Read current global + optional project advisor configuration and available profiles."""
    _slug, rec = resolve_project_target(ctx, project=project, pm=pm)
    cfg = ctx.config.read()
    return {
        "global": global_advisor_config(ctx),
        "project": project_advisor_override(rec) if rec is not None else None,
        "effective": effective_advisor_config(ctx, project_rec=rec),
        "available_profiles": profile_summaries(cfg),
    }


def update_advisor_config(
    ctx: Context,
    *,
    profile: str | None = None,
    max_calls: int | None = None,
    clear: bool = False,
    project: str | None = None,
    pm: str | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Read or mutate global (`config.json`) or per-project (`pms/<slug>.json`) advisor settings."""
    slug, rec = resolve_project_target(ctx, project=project, pm=pm)

    if max_calls is not None and _strict_positive_int(max_calls) is None:
        raise Refused(ctx.config.tr(
            "--max-calls must be a positive integer",
            "--max-calls 必须是正整数",
        ))

    profile_given = profile is not None
    norm_profile = _normalize_advisor_profile_value(profile) if profile_given else ""
    if clear and (max_calls is not None or (profile_given and norm_profile)):
        raise Refused(ctx.config.tr(
            "--clear cannot be combined with a non-empty --profile or --max-calls",
            "--clear 不能与非空 --profile 或 --max-calls 同时使用",
        ))

    if profile_given and norm_profile and not force:
        cfg = ctx.config.read()
        table = profiles(cfg)
        if norm_profile not in table:
            off = norm_profile in PROFILES and not fable_on(cfg)
            raise Refused(ctx.config.tr(
                f"unknown advisor profile {norm_profile!r}; known profiles: {', '.join(table)}"
                + (' (config.json has "fable": false: no Fable here)' if off else "")
                + " (pass --force to save anyway)",
                f"未知的 advisor 档位 {norm_profile!r}；已有档位：{', '.join(table)}"
                + ("（config.json 里设了 \"fable\": false，这里用不了 Fable）" if off else "")
                + "（如需强制写入请加 --force）",
            ))

    mutating = clear or profile_given or (max_calls is not None)
    if mutating:
        if slug is None:
            def _mutate_global(data: dict[str, Any]) -> dict[str, Any]:
                if clear:
                    data.pop("advisor", None)
                    data.pop("advisor_profile", None)
                    return data
                adv = dict(data.get("advisor") or {}) if isinstance(data.get("advisor"), dict) else {}
                if profile_given:
                    data.pop("advisor_profile", None)
                    if norm_profile:
                        adv["profile"] = norm_profile
                    else:
                        adv.pop("profile", None)
                if max_calls is not None:
                    adv["max_calls"] = int(max_calls)
                if adv:
                    data["advisor"] = adv
                else:
                    data.pop("advisor", None)
                return data

            change_global_config(ctx, _mutate_global)
        else:
            def _mutate_project(cur: dict[str, Any] | None) -> dict[str, Any] | None:
                if cur is None:
                    return None
                updated = dict(cur)
                raw_adv = updated.get("advisor")
                if isinstance(raw_adv, Mapping) and _is_legacy_pm_advisor_usage(raw_adv):
                    updated.setdefault("advisor_usage", dict(raw_adv))
                if clear:
                    updated.pop("advisor", None)
                    return updated
                existing = project_advisor_override(updated) or {"profile": None, "max_calls": None}
                adv: dict[str, Any] = {}
                if existing["profile"] is not None:
                    adv["profile"] = existing["profile"]
                if existing["max_calls"] is not None:
                    adv["max_calls"] = existing["max_calls"]
                if profile_given:
                    adv["profile"] = norm_profile
                if max_calls is not None:
                    adv["max_calls"] = int(max_calls)
                if adv:
                    updated["advisor"] = adv
                else:
                    updated.pop("advisor", None)
                return updated

            rec = ctx.store.change_registration(slug, _mutate_project)

    cfg = ctx.config.read()
    return {
        "global": global_advisor_config(ctx),
        "project": project_advisor_override(rec) if rec is not None else None,
        "effective": effective_advisor_config(ctx, project_rec=rec),
        "available_profiles": profile_summaries(cfg),
    }


def resolve_helper_spec(ctx: Context, spec_or_args: Any) -> WorkerSpec:
    """Resolve a helper's profile, kind, model, effort and advisor into a `WorkerSpec`.

    Priority: CLI flags > explicit --profile > config helpers.profile (or helper.profile) > first configured among
    ("opus", "neon", "light"). Passing --kind without --profile respects that kind without forcing the default
    profile's model. Raises `Refused` on an unknown profile.
    """
    cfg = ctx.config.read()
    hcfg = cfg.get("helpers") if isinstance(cfg.get("helpers"), dict) else {}
    legacy = cfg.get("helper") if isinstance(cfg.get("helper"), dict) else {}
    table = profiles(cfg)
    spec = WorkerSpec.from_args(spec_or_args)
    given_profile = spec.profile or ""
    given_kind = spec.kind or ""
    if given_profile:
        name = given_profile
    elif given_kind:
        name = ""
    else:
        name = (hcfg.get("profile") or legacy.get("profile")
                or next((p for p in HELPER_DEFAULT_PROFILES if p in table), "light"))
    base: dict[str, Any] = {}
    if name:
        if name not in table:
            off = name in PROFILES and not fable_on(cfg)
            raise Refused(ctx.config.tr(
                f"no profile {name}; known: {', '.join(table)}"
                + (' (config.json has "fable": false: no Fable here)' if off else ""),
                f"没有档位 {name}；已有：{', '.join(table)}"
                + ("（config.json 里设了 \"fable\": false，这里用不了 Fable）" if off else ""),
            ))
        base = {"kind": "claude", **table[name]}
    elif legacy:
        base = {k: v for k, v in legacy.items() if k != "profile"}
    default_kind = base.get("kind") or "claude"
    spec.kind = given_kind or default_kind
    mine = base if spec.kind == default_kind else {}
    spec.model = spec.model or mine.get("model") or ""
    spec.effort = spec.effort or mine.get("effort") or ""
    given_adv = getattr(spec_or_args, "advisor", None)
    spec.advisor = "" if given_adv == "none" else (given_adv or mine.get("advisor") or "")
    kinds = agent_kinds(cfg)
    spec.advisor_dropped = spec.advisor if spec.advisor and not (kinds.get(spec.kind) or {}).get("advisor") else ""
    if spec.advisor_dropped:
        spec.advisor = ""
    spec.fallback = fable_fallback(spec.kind, spec.model, "worker", cfg=cfg)
    spec.profile = name
    return spec


def helper_placement_for(ctx: Context, parent: str | None = None) -> list[str]:
    """How `hc run` places a helper: as a normal sub-agent of its caller's terminal (ends when its caller ends;
    no --outlive-parent), with --no-notify so results flow through the conclusion file and ledger/deliver."""
    if parent:
        return ["--parent", parent, "--no-notify"]
    return ["--parent", ctx.pane[3:], "--no-notify"] if ctx.pane.startswith("hc:") else ["--no-parent"]


def helper_env_for(ctx: Context, owner_id: str, name: str, slug: str) -> dict[str, str]:
    """Environment handed to a helper's hc run: inherits HC_SESSION and PM_HOME, drops parent session IDs so hooks
    and tools never confuse the helper with its caller, and sets PM_HELPER_* as belt-and-suspenders identity."""
    env = {k: v for k, v in ctx.env.items()
           if k not in ("HERDR_PANE_ID", "HERDR_WORKSPACE_ID", *SESSION_ENV)}
    env["PM_HELPER_OF"] = owner_id
    env["PM_HELPER_NAME"] = name
    env["PM_HELPER_PROJECT"] = slug
    return env


def helper_hc_name_for(ctx: Context, owner_dir: str, name: str) -> str:
    """A live-unique hc terminal name (1-32 of a-z 0-9 - _) for a helper."""
    prefix = hc_name(f"h-{name}", 24)
    if prefix == "worker":
        prefix = hc_name(f"h-{owner_dir}-{name}", 24)
    rows = ctx.hc.live_rows() or {}
    taken = {str(r.name if hasattr(r, "name") else (r.get("name") or "")) for r in rows.values()}
    if prefix not in taken:
        return prefix
    for i in range(2, 100):
        cand = f"{prefix[:28].rstrip('-')}-{i}"
        if cand not in taken:
            return cand
    return f"{prefix[:27].rstrip('-')}-{os.urandom(2).hex()}"


# ── Legacy module-level shims (Stages 1-5 compatibility bridge) ─────────────────────────────────────────────


def helpers_cfg() -> dict[str, Any]:
    return helpers_cfg_for(Context.from_env())


def helpers_max() -> int:
    return helpers_max_for(Context.from_env())


def helpers_project_max() -> int:
    return helpers_project_max_for(Context.from_env())


def helpers_timeout() -> int:
    return helpers_timeout_for(Context.from_env())


def helper_defaults(a: Any) -> Any:
    spec = resolve_helper_spec(Context.from_env(), a)
    return spec.apply_to(a)


def helper_placement() -> list[str]:
    return helper_placement_for(Context.from_env())


def helper_env(owner_id: str, name: str, slug: str) -> dict[str, str]:
    return helper_env_for(Context.from_env(), owner_id, name, slug)


def helper_hc_name(owner_dir: str, name: str) -> str:
    return helper_hc_name_for(Context.from_env(), owner_dir, name)
