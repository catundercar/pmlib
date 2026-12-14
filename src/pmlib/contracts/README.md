# pmlib Cross-Language Contracts (Layer 0)

`src/pmlib/contracts/` in the pmlib repository is the single source of truth for cross-language data boundaries shared across `pmlib` (the Python core), `dudu` (Herdr GPUI mods; it carries a copy of a pmlib release at `mods/pm-dash/skill/scripts/pmlib/contracts/`), and `dudu-app` (TypeScript + Rust `dudu-daemon`).

## Contracts

| Contract | Producer | Schema | Golden Fixture | Current `contract_version` |
|---|---|---|---|---|
| `state` (`pm.py state` / `dash_state`) | `pmlib.views.state` | `state.schema.json` | `fixtures/state.fixture.json` | `1` |
| `tokens` (`pm.py tokens --json` / `token_analytics`) | `pmlib.views.tokens` | `tokens.schema.json` | `fixtures/tokens.fixture.json` | `1` |
| `remote-states` (`<ledger_home>/cache/remote-states.json`) | `mods/pm-nav` (`WRITE_REMOTE_CACHE`) | `remote-states.schema.json` | `fixtures/remote-states.fixture.json` | `1` |
| `flywheel` (`pm.py flywheel view --json` / `<ledger_home>/cache/flywheel-analytics.json`) | `pmlib.commands.flywheel.flywheel_view` | `flywheel.schema.json` | `fixtures/flywheel.fixture.json` | `1` |

## Versioning Policy

- `contract_version` is a positive integer starting at `1`.
- Only breaking schema changes (removing/renaming required fields, changing field types such as `pm.worktrees` remaining a `string`, or changing metric semantics) increment `contract_version`.
- Additive optional fields may be introduced without bumping `contract_version`, provided the schema and golden fixtures are updated in the same commit.

## Token `Saved` (`cache_savings_usd`) Formula

`cache_savings_usd` measures **net** prompt-cache savings vs uncached input list rates:

```text
read_discount   = cache_read_tokens * max(0.0, rates["input"] - rates["cache_read"])
write_surcharge = cache_write_5m_tokens * max(0.0, rates["cache_write_5m"] - rates["input"])
                + cache_write_1h_tokens * max(0.0, rates["cache_write_1h"] - rates["input"])
raw_savings_usd = (read_discount - write_surcharge) / 1_000_000.0
```

At every rollup boundary (`kpi`, `pm`, `pm.by_agent`, `by_model`, `by_task`, `by_agent`), negative sums are clamped to `0.0`:

```text
cache_savings_usd = round(max(0.0, total_raw_savings_usd), 4)
```

## Price-Weighted Effective Tokens (`weighted_tokens`) & `estimated_cost_usd`

To avoid raw `cache_read_tokens` dominating headline comparisons, every rollup (`kpi`, `pm`, `pm.by_agent`, `buckets`, `by_model`, `by_task`, `by_agent`) also reports additive `weighted_tokens` (normalized to uncached input token units) and `estimated_cost_usd` (matching `cost_usd`):

```text
weighted_tokens = round(
    input_tokens * (rates["input"] / base)
  + output_tokens * (rates["output"] / base)
  + cache_read_tokens * (rates["cache_read"] / base)
  + cache_write_5m_tokens * (rates["cache_write_5m"] / base)
  + cache_write_1h_tokens * (rates["cache_write_1h"] / base)
)   # where base = rates["input"] (or FALLBACK_PRICING["input"] if <= 0)
```

## `remote-states.json` Single-Writer & Concurrency Protocol

1. **Single canonical writer**: In `dudu`, `mods/pm-nav` (`WRITE_REMOTE_CACHE`) is the only component permitted to write `<ledger_home>/cache/remote-states.json`. All other mods (`pm-list`, `pm-dash`) are read-only consumers. (`dudu-app` / `dudu-daemon` must either invoke `pmlib` or write its own separate cache file rather than racing on `remote-states.json`.)
2. **Envelope**: `{"contract_version": 1, "at": <epoch_ms>, "states": {<machine>: <state_payload>}}`. Readers tolerate legacy `{at, states}` envelopes (and `pm-list` tolerates bare `{machine: state}` maps) during transition, and return `null` on unreadable/corrupt payloads so callers retain the last good snapshot.
3. **Read-failure retention**: When a connected machine's poll fails or returns invalid JSON, `pm-nav` retains its previous snapshot in `remoteStates` rather than dropping it. Only machines no longer in `connected` state are deleted.
4. **Locking & atomic replacement**: `WRITE_REMOTE_CACHE` acquires an exclusive advisory lock on `<cache_dir>/.remote-states.lock` (`fcntl.flock` on POSIX, `msvcrt.locking` on Windows; lock file is never unlinked), rejects stale writes where `existing.at > at` (unless `existing.at > now_ms + 60_000`, allowing recovery after a system clock rollback), skips unchanged `states` rewrites, writes to a sibling temporary file with `flush()` + `os.fsync()`, and atomically replaces `remote-states.json` via `os.replace()` (with Windows sharing-violation retry).

## Flywheel Read Model (`flywheel-analytics.json`)

- **Local-only gate**: nothing is built unless this machine's `config.json` has `"flywheel": {"enabled": true}` (literal `true`; default `false`). Closed, `pm.py flywheel view` opens or creates no ledger, writes no cache and returns `{contract_version, version, enabled: false, generated_at, scope}`; `apply|dismiss` receipts report `cache: "disabled"`. The cache file is always written with mode `0600`.
- One payload holds every active (non-archived) project plus the `__all__` bucket, each with `7d`, `30d` and `all` slices (`summary`, `pm_relay`, `module_profile_roi`, `review_gate`, `reviewer_models`) and its `pending` proposals tagged with `slug`.
- `__all__` slices are computed from the merged raw rows of all projects (task ids namespaced `<slug>/<task_id>`), so hop P50/P90 are exact, not averages of per-project percentiles.
- Only a full `pm.py flywheel view` (no `--project`) replaces the cache, atomically, under `cache/flywheel-analytics.lock`; pending proposals are read after taking that lock, so a concurrent `apply|dismiss` is never written back as pending. A project whose ledger cannot be read reports `error`, has empty slices and is left out of every `__all__` window. `pm.py flywheel apply|dismiss` rewrites only the cached proposal lists and `proposals_updated_at`; an unreadable cache is removed so the next view rebuilds it.
- `apply|dismiss --json` receipts follow `$defs/receipt`: `{ok, action, proposal_id, slug, pending_proposals_count, cache}` on top of the legacy result keys; a failure prints `{ok: false, action, proposal_id, slug, error}` and exits non-zero.

## Regenerating Golden Fixtures

Golden fixtures are sanitized (`PM_HOME=/workspace/...`, UTC timestamps, no private paths or hostnames) and verified in `tests/test_contracts.py`. When an intentional schema/output change is made, regenerate them with:

```bash
PM_UPDATE_GOLDEN=1 python3 -m unittest tests/test_contracts.py   # in the pmlib repository
```
