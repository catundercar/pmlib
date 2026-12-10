# pmlib

Zero-dependency Python 3.9+ package providing the PM task ledger, coding-agent coordinator, persistent JSON-RPC 2.0 stdio server, and self-contained coding-agent skill installer.

## Features

- **100% Python standard library at runtime** (`dependencies = []`, Python `>=3.9`).
- **Layered package (`pmlib`)** plus compatibility sibling modules (`pm`, `pm_store`, `pm_project`, `pm_sessions`, `pm_events`).
- **Self-contained skill installer (`pm-setup` / `pm setup` / `python3 -m pmlib.installer`)**: stages `SKILL.md`, `assets/`, `references/`, `scripts/pm.py`, `scripts/pm_pi_compact.js`, and the full `pmlib` runtime into `~/.claude/skills/pm`, `~/.codex/skills/pm`, or `~/.pi/agent/skills/pm` along with agent hooks, so agent hooks run regardless of which `python3` is on `PATH`.
- **Persistent JSON-RPC 2.0 stdio server (`pm rpc` / `python3 -m pmlib.rpc`)**: line-delimited JSON-RPC 2.0 server with isolated stdout descriptor protection and fresh per-request ledger context resolution.

## Installation

Install into a managed virtual environment (e.g. with `uv`):

```bash
uv venv ~/.local/share/dudu/venv
uv pip install --python ~/.local/share/dudu/venv/bin/python3 -e .
```

Or build and install a standalone wheel:

```bash
uv build --wheel
uv pip install dist/pmlib-0.1.0-py3-none-any.whl
```

## Entry Points

- `pm <subcommand>` / `python3 -m pmlib <subcommand>`: PM CLI (`state`, `status`, `new`, `update`, `dispatch`, `project`, `rpc`, `setup`, ...).
- `pm-setup [--status] [--dry-run] [--uninstall] [--agents claude,codex,pi]`: install, inspect, or remove the bundled PM skill and coding-agent hooks (`python3 -m pmlib.installer` and `pm setup` accept the same flags).
- `pm rpc` / `python3 -m pmlib.rpc`: persistent line-delimited JSON-RPC 2.0 server over `stdin`/`stdout`.

## JSON-RPC 2.0 Methods (`pm rpc`)

Each request is a single JSON line (`{"jsonrpc": "2.0", "id": 1, "method": "...", "params": {...}}`):

- `ping`: returns `ok`, `version`, and the same `source_sha`, `build_id`, and `capabilities` as `state`. The SHA-256 fingerprint identifies the shared core source and schemas.
- `home`: returns `{"home": "<ledger_home>"}` (honors `params.home` or `PM_HOME`).
- `state`: returns the parsed `dash_state` object (`{home, lang, pms, tasks, events, counts, ...}`).
- `cli`: runs `pmlib` CLI (`params: {"args": [...], "home"?: "...", "cwd"?: "...", "strip_terminal_env"?: true}`) and returns `{"code": int, "stdout": str, "stderr": str, "json": any}`.
- `setup_status`: returns `Setup.status()` (`params: {"claude_home"?: "...", "codex_home"?: "...", "pi_home"?: "..."}`).

## Running Tests

Always run tests with isolated temporary `HOME` and `PM_HOME` directories:

```bash
TMP_TEST=$(mktemp -d)
HOME="$TMP_TEST/home" PM_HOME="$TMP_TEST/ledger" python3 -m unittest
rm -rf "$TMP_TEST"
```
