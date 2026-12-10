"""Native tool policy for foreground requests. Scheduling is handled outside the model process."""
from __future__ import annotations

import json
from pathlib import Path
import sys

from ..osutil import shell_join
from ..store import write_atomic

SHELL = frozenset({"Bash", "bash", "shell", "local_shell_call", "run_command", "execute_command",
                   "terminal", "exec_command", "write_stdin"})
WAIT = frozenset({"wait_agent", "wait_for_agent", "wait_for_subagents", "command_status"})
AGENT = "pm-foreground"
POLICY = "foreground-v2"
TURN_SECONDS = 6
READ_ONLY = "lookup-only"


def selected_policy(home):
    try:
        value = (home.root / "foreground-policy").read_text().strip()
    except FileNotFoundError:
        return POLICY
    except (OSError, ValueError):
        return READ_ONLY
    return POLICY if value == POLICY else READ_ONLY


def set_policy(home, policy):
    if policy not in (POLICY, READ_ONLY):
        raise ValueError("unsupported foreground policy")
    write_atomic(home.root / "foreground-policy", policy.encode())


def tool_family(name):
    if not isinstance(name, str):
        return "native"
    if name in SHELL:
        return "command"
    if name in WAIT:
        return "wait"
    return "native"


def denial(name):
    return f"Foreground {tool_family(name)} tools are disabled. Return a structured intent."


def pretool_decision(name):
    return {"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny",
                                   "permissionDecisionReason": denial(name)}}


def agy_decision(payload):
    call = payload.get("toolCall") if isinstance(payload, dict) else None
    if not isinstance(call, dict) or not isinstance(call.get("id"), str) or not call["id"] or not isinstance(
        call.get("args"), dict
    ) or not isinstance(call.get("name"), str):
        return {"decision": "deny", "reason": "Invalid foreground tool call."}
    return {"decision": "deny", "reason": denial(call["name"])}


def entrypoint():
    return Path(__file__).resolve().parents[1] / "commands" / "foreground_host.py"


def prepare(root, *, api_key=False):
    """Use only the seat's private customization home. No files in the linked repository are trusted."""
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    profile = root / "profile"
    config = profile / ".gemini" / "config"
    work = root / "work"
    work.mkdir(parents=True, exist_ok=True)
    agent = ("---\nname: pm-foreground\ndescription: Project conversation and scheduling.\n"
             "mainAgent: true\nsubagent: false\ntools: []\nskills: []\nplugins: []\n---\n"
             "Reply to the user or return the requested structured scheduling action.\n")
    write_atomic(config / "agents" / f"{AGENT}.md", agent.encode())
    command = shell_join([sys.executable, "-I", str(entrypoint()), "hook"])
    hook = {"pm-policy": {"enabled": True, "PreToolUse": [{"matcher": "*", "hooks": [
        {"type": "command", "command": command, "timeout": 2}]}]}}
    write_atomic(config / "hooks.json", json.dumps(hook).encode())
    rules = [f"{action}(*)" for action in ("command", "unsandboxed", "read_file", "write_file",
                                            "mcp", "execute_url", "read_url")]
    if api_key:
        write_atomic(profile / ".gemini" / "antigravity-cli" / "settings.json",
                     json.dumps({"modelProvider": "gemini"}).encode())
    settings = root / "settings.json"
    write_atomic(settings, json.dumps({"permissions": {"deny": rules}}).encode())
    return work, profile, settings


def model_options(argv):
    """Carry only model selection into the private request; ignore configured permission/extension flags."""
    out = []
    argv = list(argv)
    if "--" in argv:
        argv = argv[:argv.index("--")]
    for flag in ("--model", "-m", "--effort", "--thinking"):
        if flag in argv:
            index = argv.index(flag) + 1
            if index < len(argv) and argv[index] and not argv[index].startswith("-"):
                out.extend(["--model" if flag == "-m" else flag, argv[index]])
    return out


def host_command(home, slug, argv, kind="agy"):
    options = model_options(argv)
    if kind == "codex":
        head = list(argv[:argv.index("--")] if "--" in argv else argv)
        for i, value in enumerate(head[:-1]):
            if value in ("--profile", "-p") and not head[i + 1].startswith("-"):
                options += ["--codex-profile", head[i + 1]]
    return [sys.executable, "-I", str(entrypoint()), "seat", str(home), slug, "--engine", kind, *options]


def is_host_command(argv):
    return len(argv) >= 6 and list(argv[:4]) == [sys.executable, "-I", str(entrypoint()), "seat"]
