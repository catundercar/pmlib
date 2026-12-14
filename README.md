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
uv pip install dist/pmlib-0.2.0-py3-none-any.whl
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

```bash
python3 tests/run_checks.py
```

It runs every test in `tests/` in parallel, each shard in its own process with its own empty `HOME`, `PM_HOME` and
`TMPDIR`, so no test reaches your real ledger or your agents' sessions. Do not run a bare `python3 -m unittest`
here: the tests would get your own home. `--only TEXT` narrows the run, `--keep` keeps the logs.

The `Checks` workflow runs the same command on every pull request, on Linux and macOS, with Python 3.9 and 3.12.

## Where this code is used

This repository is the one place the code, the `pm` skill text and their tests are edited. Two products ship a
copy of it, pinned to a release of this repository, and neither edits its copy:

- [dudu](https://github.com/catundercar/dudu), the mod for the Herdr desktop app: `mods/pm-dash/skill/` is the
  skill this package installs. Its releases up to v0.4.2 carry a copy made before this rule; later ones are
  written from a tag of this repository by `scripts/vendor_pmlib.py`.
- [dudu-app](https://github.com/catundercar/dudu-app): bundles `src/` from a pinned commit
  (`scripts/backend-source.lock.json`).

A change to the ledger, the orchestrator's rules or the skill text goes here first, is released as a tag, and
each product then moves its pin.
