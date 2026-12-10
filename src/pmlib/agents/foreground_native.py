"""One-shot native requests in a fresh, private engine home."""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

from . import _tomllib

try:
    import tomllib
except ImportError:  # Python 3.9/3.10
    tomllib = _tomllib

from ..errors import Refused
from ..osutil import shell_join
from ..procs import pi_compact_ext
from .codex_hooks import trust_entry
from .foreground import POLICY, entrypoint


def _provider_config(source, name):
    paths = [source / "config.toml"]
    if name:
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", name):
            raise Refused("restricted_codex_profile_invalid")
        paths.append(source / (name + ".config.toml"))
    config, providers = {}, {}
    for path in paths:
        try:
            with path.open("rb") as f:
                layer = tomllib.load(f)
        except FileNotFoundError:
            if name and path == paths[-1]:
                raise Refused("restricted_codex_profile_not_found")
            continue
        except (OSError, ValueError) as exc:
            raise Refused("restricted_codex_config_unreadable") from exc
        definitions = layer.get("model_providers", {})
        if not isinstance(definitions, dict):
            raise Refused("restricted_codex_provider_invalid")
        for key, definition in definitions.items():
            if not isinstance(definition, dict):
                raise Refused("restricted_codex_provider_invalid")
            providers.setdefault(key, {}).update(definition)
        config.update(layer)
    config["model_providers"] = providers
    return config


def codex_identity(profile, source_env, env, name=None):
    """Import the selected provider's transport settings into a private Codex profile."""
    user_home = source_env.get("HOME") or source_env.get("USERPROFILE")
    source = source_env.get("CODEX_HOME") or (Path(user_home) / ".codex" if user_home else None)
    if not source:
        return False
    source = Path(source)
    if not source.is_absolute():
        raise Refused("restricted_codex_home_invalid")
    config = _provider_config(source, name)
    provider = config.get("model_provider", "openai")
    if not isinstance(provider, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", provider):
        raise Refused("restricted_codex_provider_invalid")
    lines = ['cli_auth_credentials_store = "file"']
    custom = config["model_providers"].get(provider)
    if custom is not None:
        if not isinstance(custom, dict) or "auth" in custom:
            raise Refused("restricted_codex_provider_auth_unsupported")
        lines += ["model_provider = " + json.dumps(provider), "[model_providers." + provider + "]"]
        for field in ("name", "base_url", "wire_api", "experimental_bearer_token"):
            if field in custom and isinstance(custom[field], str):
                lines.append(field + " = " + json.dumps(custom[field], ensure_ascii=False))
        if "requires_openai_auth" in custom:
            lines.append("requires_openai_auth = " + ("true" if custom["requires_openai_auth"] is True else "false"))
        if "env_key" in custom:
            if not isinstance(custom["env_key"], str):
                raise Refused("restricted_codex_provider_invalid")
            lines.append('env_key = "PM_CODEX_PROVIDER_KEY"')
            if custom["env_key"] in source_env:
                env["PM_CODEX_PROVIDER_KEY"] = source_env[custom["env_key"]]
        for field in ("http_headers", "env_http_headers", "query_params"):
            fields = custom.get(field, {})
            if not isinstance(fields, dict):
                raise Refused("restricted_codex_provider_invalid")
            if fields:
                lines.append("[model_providers." + provider + "." + field + "]")
            for i, (key, value) in enumerate(fields.items()):
                if not isinstance(value, str):
                    raise Refused("restricted_codex_provider_invalid")
                if field == "env_http_headers":
                    alias = "PM_CODEX_PROVIDER_HEADER_" + str(i)
                    if value in source_env:
                        env[alias] = source_env[value]
                    value = alias
                lines.append(json.dumps(key) + " = " + json.dumps(value, ensure_ascii=False))
    elif provider != "openai":
        raise Refused("restricted_codex_provider_unsupported")
    elif isinstance(config.get("openai_base_url"), str):
        lines.append("openai_base_url = " + json.dumps(config["openai_base_url"]))
    target = profile / "config.toml"
    fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    auth = source / "auth.json"
    if auth.is_file():
        dest = profile / "auth.json"
        try:
            dest.symlink_to(auth)
        except OSError:  # Windows can require a privilege to create symlinks.
            with auth.open("rb") as src, os.fdopen(os.open(dest, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as dst:
                shutil.copyfileobj(src, dst)
    return custom is not None


def restricted_request(engine, paths, options, env, prompt, timeout=1, *, custom_provider=False, binary=None):
    work, profile, settings = paths
    env["PM_FOREGROUND_POLICY"] = POLICY
    command = shell_join([sys.executable, "-I", str(entrypoint()), "pretool"])
    group = {"matcher": "*", "hooks": [{"type": "command", "command": command, "timeout": 2}]}
    if engine == "claude":
        env.update(CLAUDE_CONFIG_DIR=str(profile), CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="1",
                   DISABLE_AUTOUPDATER="1")
        settings.write_text(json.dumps({"hooks": {"PreToolUse": [group]}}))
        return [binary or "claude", *options, "--setting-sources", "", "--settings", str(settings), "--tools", "",
                "--disallowedTools", "Bash,Write,Edit,Agent,Task,TaskOutput,WebFetch,WebSearch",
                "--strict-mcp-config", "--mcp-config", '{"mcpServers":{}}', "--disable-slash-commands",
                "--permission-mode", "dontAsk", "--no-session-persistence", "--verbose",
                "--output-format", "stream-json", "-p", "--", prompt]
    if engine == "pi":
        env.update(PI_CODING_AGENT_DIR=str(profile), PI_OFFLINE="1")
        # pi obtains provider endpoints from its private model catalog.
        providers = {name: {"baseUrl": env[key]} for name, key in
                     (("anthropic", "ANTHROPIC_BASE_URL"), ("openai", "OPENAI_BASE_URL")) if env.get(key)}
        if providers:
            (profile / "models.json").write_text(json.dumps({"providers": providers}))
        extension = pi_compact_ext()
        env["PM_FOREGROUND_HOOK"] = str(entrypoint())
        env["PM_FOREGROUND_PYTHON"] = sys.executable
        return [binary or "pi", *options, "--no-tools", "--no-mcp", "--no-extensions", "-e", str(extension),
                "--no-skills", "--no-context-files", "--no-approve", "--no-prompt-templates",
                "--offline", "--no-session", "--mode", "json", "-p", "--", prompt]
    if engine == "codex":
        env["CODEX_HOME"] = str(profile)
        return codex_request(work, profile, env, options, group, prompt, timeout, custom_provider=custom_provider, binary=binary)
    raise Refused("此版本暂不支持受限 PM")


def codex_request(work, profile, env, options, group, prompt, timeout, *, custom_provider=False, binary=None):
    binary = [binary or "codex", "--no-daemon"]
    result = subprocess.run([*binary, "debug", "models", "--bundled"], cwd=work, env=env,
                            stdin=subprocess.DEVNULL, capture_output=True, timeout=timeout)
    if result.returncode:
        raise Refused("restricted_model_catalog_unavailable")
    models = json.loads(result.stdout)["models"]
    name = options[options.index("--model") + 1] if "--model" in options else None
    if not name:
        visible = [m for m in models if m["visibility"] == "list" and m["supported_in_api"]]
        name = min(visible, key=lambda m: m["priority"])["slug"] if visible else None
    model = next((m for m in models if m["slug"] == name and m["supported_in_api"]), None)
    if not model:
        raise Refused("此模型版本暂不支持受限 PM")
    model.update(shell_type="disabled", apply_patch_tool_type=None, experimental_supported_tools=[],
                 supports_search_tool=False, tool_mode=None, multi_agent_version=None,
                 multi_agent_reasoning_effort=None, node_repl_disabled=True)
    catalog = profile / "models.json"
    catalog.write_text(json.dumps({"models": [model]}))
    source = profile.resolve() / "hooks.json"
    source.write_text(json.dumps({"hooks": {"PreToolUse": [group]}}))
    key, digest = trust_entry(source, "pre_tool_use", group)
    argv = [*binary, "-a", "never", "-c", f"model_catalog_json={json.dumps(str(catalog))}",
            "-c", f"hooks.state={{{key}={{trusted_hash={json.dumps(digest)}}}}}",
            "-c", "tools.experimental_request_user_input.enabled=false", "-c", 'web_search="disabled"',
            "-c", "analytics.enabled=false", "--enable", "hooks"]
    for feature in ("multi_agent", "multi_agent_v2", "multi_agent_v2_dynamic_tools", "shell_tool",
                    "unified_exec", "code_mode", "apps", "sleep_tool", "view_image", "computer_use",
                    "browser_use", "goals", "enable_request_compression"):
        argv += ["--disable", feature]
    if not custom_provider and env.get("OPENAI_API_KEY"):
        argv += ["-c", 'model_provider="foreground"', "-c", 'model_providers.foreground.name="foreground"',
                 "-c", 'model_providers.foreground.env_key="OPENAI_API_KEY"',
                 "-c", 'model_providers.foreground.wire_api="responses"', "-c",
                 "model_providers.foreground.base_url=" + json.dumps(env.get("OPENAI_BASE_URL") or "https://api.openai.com/v1")]
    return [*argv, "exec", "--ephemeral", "--skip-git-repo-check", "--sandbox", "read-only",
            "--json", "--model", name, "--", prompt]
