"""The deliverer itself (`pm.py deliver`, one per project): `Deliverer(ctx, repo)` runs the loop that looks at the PM,
its workers, and injected watchers/holds, and sends the batch once the PM is idle. Layer 3.
"""
from __future__ import annotations

from pathlib import Path
import re
import subprocess
import sys
import threading
from typing import Any, Callable, Iterable

from ..agents.base import HOOKED_KINDS
from ..agents.foreground import entrypoint
from ..context import Context
from ..home import project_slug
from ..ledger.archive import sweep_archive
from ..ledger.plan import has_pending_review_step, post_merge_steps
from ..ledger.task import hc_terminal_of
from ..project.diff_policy import RISK_TAGS, inspect_branch_diff, risk_text_reasons, task_brief_body, task_plan_texts
from ..project.rotation import Rotation
from ..messaging.address import LogicalAddress
from ..messaging.envelope import P4_BATCH, Envelope, extract_env_id, new_env_id
from ..messaging.principal import Principal
from ..messaging.router import DELIVER_UNKNOWN_WAIT, EndpointSnapshot, evaluate_batch_readiness
from ..osutil import own_group, unfailing
from ..procs import code_mark, supervisor_env
from ..project.conversation import Conversation
from ..project.operations import Operations, seat_snapshot
from ..project import dormancy as dormancy_mod
from ..project import stale
from ..project.approvals import Approvals
from ..project.outbox import Outbox
from ..project.timers import SystemTimers, Timers, enqueue_timer_event
from ..project.turn_reducer import incident_holds_batch, record_endpoint
from ..project.turn_state import TurnTracker
from ..terminals.screen import BLOCKING_PROMPT_KINDS, classify_stuck_screen
from .agy_watch import agy_compact_sync_pending, clear_agy_compact_sync, format_agy_compact_sync
from .deliver import Delivery, DeliveryPolicy, event_age_seconds, review_verdict
from .stalls import StallWatcher
from .supervisor import HEARTBEAT_INTERVAL_S, EndpointDriver, ProjectSupervisor, _status_parts, touch_heartbeat

DELIVER_PAUSE = 5      # seconds between looks at a PM that is neither working nor ready
DELIVER_GONE = 30      # seconds the PM may be gone (a claim being written, hc restarting) before the deliverer leaves
DELIVER_GAP = 1        # seconds at least between two looks: an agent busy with tools reports its status often
DELIVER_WARN_SECONDS = 900  # seconds an undelivered batch may wait before a one-shot deliver-stall event is logged
WORKER_REAP_INTERVAL_S = 300.0  # throttle interval for periodic finished-worker auto-reap housekeeping

_TURN_LOG_LINE = re.compile(r"^\d{4}-\d\d-\d\d \d\d:\d\d \[([^\]]+)\] (UserPromptSubmit|Stop):")
_BLOCKING_DIALOG_KINDS = BLOCKING_PROMPT_KINDS


def script_mark() -> list[tuple[str, int, int, int]] | None:
    """What tells this code from the code an install puts in its place (`procs.code_mark`); the name tests patch."""
    return code_mark()


_DEFAULT_SCRIPT_MARK = script_mark


class Deliverer(Delivery):
    """Per-project desktop-app event deliverer over an explicit `Context`, with injected `watchers` and `holds`."""

    def __init__(
        self,
        ctx: Context,
        repo: str | Path = "",
        *,
        slug: str | None = None,
        watchers: Iterable[Any] | None = None,
        holds: Iterable[Any] | None = None,
        settle: float | None = None,
        pause: float | None = None,
        gone: float | None = None,
        gap: float | None = None,
        warn_seconds: float | None = None,
        unknown_wait: float | None = None,
        script_mark_fn: Callable[[], Any] | None = None,
        coalesce_seconds: float | None = None,
        coalesce_max: int | None = None,
        passive_confirmations: bool | None = None,
        auto_triage_review: bool | None = None,
        auto_triage_approve_fn: Callable[..., Any] | None = None,
        auto_triage_verify_fn: Callable[..., Any] | None = None,
        finished_worker_reaper: Callable[..., Any] | None = None,
        worker_reap_interval: float | None = None,
    ) -> None:
        super().__init__(ctx, repo, slug=slug, watchers=watchers, holds=holds, settle=settle)
        self._pause = DELIVER_PAUSE if pause is None else pause
        self._gone = DELIVER_GONE if gone is None else gone
        self._gap = DELIVER_GAP if gap is None else gap
        self._warn_seconds_override = warn_seconds
        self._unknown_wait_override = unknown_wait
        self._script_mark_fn = script_mark_fn
        self._coalesce_seconds_override = coalesce_seconds
        self._coalesce_max_override = coalesce_max
        self._passive_confirmations_override = passive_confirmations
        self._auto_triage_review_override = auto_triage_review
        self._auto_triage_approve_fn = auto_triage_approve_fn
        self._auto_triage_verify_fn = auto_triage_verify_fn
        self._finished_worker_reaper = finished_worker_reaper
        self._worker_reap_interval = (
            WORKER_REAP_INTERVAL_S if worker_reap_interval is None else max(0.0, float(worker_reap_interval))
        )
        self._pump = None
        self._next_pump_check = 0.0
        self._next_archive_sweep = 0.0
        self._next_worker_reap = 0.0
        self._stalls = StallWatcher(ctx)
        sup_target = self.slug or self.repo
        self._supervisor = ProjectSupervisor(ctx, sup_target)
        self._driver = EndpointDriver(ctx, sup_target)
        self._waiting_since: float | None = None
        self._stall_warned: bool = False
        self._coalesce_since: float | None = None
        self._coalesce_anchor: int | None = None
        self._triage_cache: dict[tuple[str, str], str] = {}
        self._triage_inflight: dict[tuple[str, str], dict[str, Any]] = {}
        self._bg_sent_stop_offset: int | None = None
        self._bg_sent_stop_seq: int | None = None
        self._quiet_looks = 0                      # P4: quiet looks in a row towards a dormancy sleep
        self._quiet_since_ms: int | None = None    # P4: since when the PM has been seen quiet (wall clock)
        self._quiet_mark: tuple[Any, ...] | None = None

    def _effective_policy(self) -> DeliveryPolicy:
        pol = self.delivery_policy()
        updates: dict[str, Any] = {}
        if self._coalesce_seconds_override is not None:
            updates["coalesce_seconds"] = max(0.0, float(self._coalesce_seconds_override))
        if self._coalesce_max_override is not None:
            updates["coalesce_max"] = max(1, int(self._coalesce_max_override))
        if self._passive_confirmations_override is not None:
            updates["passive_confirmations"] = bool(self._passive_confirmations_override)
        if self._auto_triage_review_override is not None:
            updates["auto_triage_review"] = bool(self._auto_triage_review_override)
        if not updates:
            return pol
        return DeliveryPolicy(**{**pol.__dict__, **updates})

    def _reset_coalesce(self) -> None:
        self._coalesce_since = None
        self._coalesce_anchor = None

    def _coalesce_decision(
        self,
        items: list[dict[str, Any]],
        start: int,
        *,
        has_urgent_mailbox: bool,
        has_queued_batch: bool,
        policy: DeliveryPolicy,
    ) -> tuple[str, float | None]:
        """Decide how to handle pending conversation items:
        - `"empty"`: nothing pending;
        - `"passive_only"`: only passive confirmations pending (never wake PM alone; preserve offset for piggyback);
        - `"wait"`: non-urgent items accumulating inside coalesce window, returning remaining seconds;
        - `"flush"`: ready to enqueue/deliver all pending items (including any piggybacked passive items)."""
        if not items:
            self._reset_coalesce()
            return "empty", None
        urgent, coalesced, _passive = self.classify_items(items, policy=policy)
        waking = urgent + coalesced
        if not waking:
            self._reset_coalesce()
            return "passive_only", None
        if urgent or has_urgent_mailbox or has_queued_batch:
            self._reset_coalesce()
            return "flush", None
        if policy.coalesce_seconds <= 0 or policy.coalesce_max <= 1 or len(waking) >= policy.coalesce_max:
            self._reset_coalesce()
            return "flush", None

        now_mono = self.ctx.clock.monotonic()
        if self._coalesce_since is None or self._coalesce_anchor != start:
            self._coalesce_since = now_mono
            self._coalesce_anchor = start
        mono_elapsed = max(0.0, now_mono - self._coalesce_since)
        oldest_age = event_age_seconds(waking[0]["event"], self.ctx.clock)
        elapsed = max(mono_elapsed, oldest_age) if oldest_age is not None else mono_elapsed
        remaining = policy.coalesce_seconds - elapsed
        if remaining <= 0:
            self._reset_coalesce()
            return "flush", None
        return "wait", max(0.1, remaining)

    def _merge_tree_has_conflicts(self, repo: str, base: str, branch: str) -> bool:
        """Read-only merge conflict check via `git merge-tree --write-tree`; returns False if unsupported."""
        res = self.ctx.git.run_raw(repo, "merge-tree", "--write-tree", base, branch, timeout=15)
        if res is None or res.ok:
            return False
        combined = f"{res.stdout}\n{res.stderr}"
        if "CONFLICT" in combined:
            return True
        return False

    def _try_auto_triage(
        self,
        items: list[dict[str, Any]],
        policy: DeliveryPolicy,
    ) -> tuple[bool, set[str], float | None]:
        """When `delivery.auto_triage_review` is enabled, automatically approve clearly safe small-diff review
        events (clean small diff in an isolated worktree, no UI/binary/deletion/risk/branch-only markers, and
        verify checks passing asynchronously off the deliverer loop). Fail-closed: any ineligibility, missing
        verify/worktree, stale status/commit, or failure falls back to normal PM delivery without blocking."""
        if not policy.auto_triage_review or not items:
            return False, set(), None
        reg = self._projects.app_pm(self.slug or self.repo)
        if not reg or reg.get("runtime") == "tui":
            return False, set(), None
        approve_fn = self._auto_triage_approve_fn or getattr(self.ctx, "auto_triage_approve", None)
        if not callable(approve_fn):
            return False, set(), None
        verify_fn = self._auto_triage_verify_fn or getattr(self.ctx, "auto_triage_verify", None)
        slug = self.slug or project_slug(self.repo)
        triaged_any = False
        inflight_tids: set[str] = set()
        active_keys: set[tuple[str, str]] = set()

        for item in items:
            e = item.get("event") if isinstance(item, dict) else None
            if not isinstance(e, dict) or e.get("type") != "thread":
                continue
            status = str(e.get("status") or "")
            raw_tid = str(e.get("task") or "")
            if not raw_tid:
                continue
            raw_task = self.ctx.store.task(raw_tid) or {}
            rev_parent = str(e.get("review_of") or raw_task.get("review_of") or "")
            is_passed_review = False
            if rev_parent:
                if status != "done":
                    continue
                if review_verdict(e.get("text")) != "passed":
                    continue
                tid = rev_parent
                is_passed_review = True
            else:
                if status != "review":
                    continue
                tid = raw_tid

            task = self.ctx.store.task(tid)
            if not isinstance(task, dict):
                continue
            if task.get("status") != "review" or task.get("land_approved") or task.get("landed") or task.get("review_of"):
                continue
            if task.get("machine") or task.get("require_pm_review") or task.get("risk"):
                continue
            if task.get("brief_mode") == "readonly":
                continue
            pane = str(task.get("pane") or "")
            if pane and not pane.startswith("hc:"):
                continue
            raw_tags = task.get("tags")
            if isinstance(raw_tags, (list, tuple, set)) and any(str(t).strip().lower() in RISK_TAGS for t in raw_tags):
                continue
            if post_merge_steps(task):
                continue
            if not is_passed_review:
                if not task.get("no_review") and has_pending_review_step(task):
                    continue
                ar = task.get("auto_review") if isinstance(task.get("auto_review"), dict) else {}
                if ar.get("status") in ("starting", "running", "blockers", "soft_pass", "failed"):
                    continue

            repo, branch, base = str(task.get("repo") or ""), str(task.get("branch") or ""), str(task.get("base") or "")
            if not (repo and branch and base):
                continue
            branch_head = self.ctx.git.rev_parse(repo, f"{branch}^{{commit}}", quiet=True) or ""
            if not branch_head:
                continue
            reported_commit = str(task.get("commit") or "")
            if reported_commit:
                resolved_rep = self.ctx.git.rev_parse(repo, f"{reported_commit}^{{commit}}", quiet=True) or ""
                if not resolved_rep or resolved_rep != branch_head:
                    continue

            cache_key = (tid, branch_head)
            if cache_key in self._triage_cache:
                continue

            recent_logs = [
                str(entry.get("text") or "")
                for entry in (task.get("log") or [])[-5:]
                if isinstance(entry, dict)
            ]
            risk_texts = risk_text_reasons(
                (
                    task.get("title") or "",
                    task_brief_body(task.get("brief")),
                    *task_plan_texts(task),
                    e.get("text") or "",
                    e.get("worker_note") or "",
                    *recent_logs,
                ),
                extra_patterns=policy.auto_triage_risk_texts,
            )
            if risk_texts:
                self._triage_cache[cache_key] = f"risk_text:{','.join(risk_texts[:3])}"
                continue

            diff = inspect_branch_diff(
                self.ctx.git,
                repo,
                branch,
                base,
                worktree=task.get("worktree"),
                max_source=policy.auto_triage_max_source,
                max_total=policy.auto_triage_max_total,
                extra_risk_paths=policy.auto_triage_risk_paths,
                require_worktree=True,
            )
            if diff is None or not diff.get("small"):
                reasons = ",".join(diff["reasons"][:3]) if isinstance(diff, dict) else "diff_failed"
                self._triage_cache[cache_key] = f"not_small:{reasons}"
                continue

            wt_head = self.ctx.git.rev_parse(str(diff["repo"]), "HEAD", quiet=True) or ""
            if not wt_head or wt_head != branch_head:
                self._triage_cache[cache_key] = "worktree_head_mismatch"
                continue

            if self._merge_tree_has_conflicts(repo, diff["base"], branch):
                self._triage_cache[cache_key] = "merge_conflict"
                continue

            # Auto-triage always requires executable verify checks to exist and pass (fail-closed regardless of
            # `require_verify` configuration).
            if not policy.auto_triage_run_verify:
                self._triage_cache[cache_key] = "verify_disabled"
                continue
            if not callable(verify_fn):
                self._triage_cache[cache_key] = "no_verify_runner"
                continue
            active_keys.add(cache_key)
            job = self._triage_inflight.get(cache_key)
            if job is None:
                done_ev = threading.Event()
                job = {"done": done_ev, "result": None, "error": None, "diff": diff}
                self._triage_inflight[cache_key] = job
                wake_path = self.ctx.home.deliver_wake(slug)

                def _run_verify(
                    t_snap: dict[str, Any] = dict(task),
                    wt: str = str(diff["repo"]),
                    t_out: float = float(policy.auto_triage_verify_timeout),
                    j: dict[str, Any] = job,
                    w_path: Path = wake_path,
                    clock: Any = self.ctx.clock,
                ) -> None:
                    try:
                        j["result"] = verify_fn(t_snap, worktree=wt, timeout=t_out)
                    except Exception as exc:  # noqa: BLE001
                        j["error"] = str(exc)
                    finally:
                        j["done"].set()
                        try:
                            w_path.parent.mkdir(parents=True, exist_ok=True)
                            w_path.write_text(f"{clock.time()}\n", encoding="utf-8")
                        except OSError:
                            pass

                th = threading.Thread(
                    target=_run_verify,
                    name=f"auto-triage-verify-{tid}",
                    daemon=True,
                )
                th.start()
                inflight_tids.add(tid)
                inflight_tids.add(raw_tid)
                continue
            if not job["done"].is_set():
                inflight_tids.add(tid)
                inflight_tids.add(raw_tid)
                continue
            self._triage_inflight.pop(cache_key, None)
            if job["error"] is not None:
                self._triage_cache[cache_key] = f"verify_error:{job['error']}"
                continue
            v_ok, has_checks, v_detail = job["result"]
            if not v_ok:
                self._triage_cache[cache_key] = f"verify_failed:{v_detail}"
                continue
            if not has_checks:
                self._triage_cache[cache_key] = "no_verify_file"
                continue

            # Re-verify task state, recorded commit, branch head, and worktree HEAD right before approving
            # (in addition to Landing's locked atomic check).
            fresh_task = self.ctx.store.task(tid) or {}
            if (
                fresh_task.get("status") != "review"
                or fresh_task.get("land_approved")
                or fresh_task.get("landed")
                or fresh_task.get("review_of")
            ):
                continue
            fresh_commit = str(fresh_task.get("commit") or "")
            if fresh_commit:
                resolved_fresh = self.ctx.git.rev_parse(repo, f"{fresh_commit}^{{commit}}", quiet=True) or ""
                if not resolved_fresh or resolved_fresh != branch_head:
                    self._triage_cache[cache_key] = "stale_or_unresolvable_commit"
                    continue
            fresh_head = self.ctx.git.rev_parse(repo, f"{branch}^{{commit}}", quiet=True) or ""
            if not fresh_head or fresh_head != branch_head:
                continue
            wt_head_now = self.ctx.git.rev_parse(str(diff["repo"]), "HEAD", quiet=True) or ""
            if not wt_head_now or wt_head_now != branch_head:
                self._triage_cache[cache_key] = "worktree_head_mismatch"
                continue

            try:
                note = self.ctx.config.tr(
                    f"auto-triage: small diff ({diff['source_lines']} src / {diff['total_lines']} total lines, gates green)",
                    f"规则自动分流：小改动（源码 {diff['source_lines']} 行 / 总计 {diff['total_lines']} 行，门禁全绿）",
                )
                approve_fn(
                    tid,
                    principal=Principal.supervisor(slug),
                    via=policy.auto_triage_via,
                    note=note,
                    expected_status="review",
                    expected_commit=branch_head,
                )
                self._triage_cache[cache_key] = "approved"
                triaged_any = True
            except Exception as exc:  # noqa: BLE001
                self._triage_cache[cache_key] = f"approve_error:{exc}"
                continue

        for stale_key in list(self._triage_inflight):
            if stale_key not in active_keys and self._triage_inflight[stale_key]["done"].is_set():
                self._triage_inflight.pop(stale_key, None)

        triage_due = 0.5 if inflight_tids else None
        return triaged_any, inflight_tids, triage_due

    def _resolve_inflight_triage(
        self,
        items: list[dict[str, Any]],
        inflight_tids: set[str],
        policy: DeliveryPolicy,
    ) -> tuple[bool, set[str]]:
        """When async auto-triage verify is running for some items, return `(hold_batch, remaining_inflight)`:
        - If another item in `items` is urgent (e.g. another task went `blocked`), mark verifying items as
          handed to PM and flush the whole batch immediately so no urgent event waits and offsets stay intact.
        - Otherwise hold the conversation batch (do not advance cursor) while letting mailbox items deliver."""
        if not inflight_tids:
            return False, set()
        ready_items = [
            it for it in items
            if str((it.get("event") or {}).get("task") or "") not in inflight_tids
        ]
        urgent_ready, _, _ = self.classify_items(ready_items, policy=policy)
        if urgent_ready:
            for key in list(self._triage_inflight):
                if key[0] in inflight_tids:
                    self._triage_cache[key] = "delivered_with_urgent"
            return False, set()
        return True, inflight_tids

    def _warn_seconds(self) -> float:
        if self._warn_seconds_override is not None:
            return float(self._warn_seconds_override)
        raw = self.ctx.config.get("deliver_warn_seconds")
        if isinstance(raw, (int, float)) and not isinstance(raw, bool) and raw >= 0:
            return float(raw)
        return float(DELIVER_WARN_SECONDS)

    def _unknown_wait(self) -> float:
        if self._unknown_wait_override is not None:
            return max(0.0, float(self._unknown_wait_override))
        raw = self.ctx.config.get("deliver_unknown_wait")
        if isinstance(raw, (int, float)) and not isinstance(raw, bool) and raw >= 0:
            return float(raw)
        return float(DELIVER_UNKNOWN_WAIT)

    def _turn_log_state(self, term: str) -> tuple[str, int]:
        """Return `("stopped"|"working"|"", offset)` for `hc:{term}` from `turns.log`."""
        path = self.ctx.home.turn_log
        try:
            size = path.stat().st_size
        except OSError:
            return "", 0
        if size <= 0:
            return "", 0
        if self._bg_sent_stop_offset is not None and size < self._bg_sent_stop_offset:
            self._bg_sent_stop_offset = None  # turns.log was truncated/replaced
        read_from = max(0, size - 65536)
        try:
            with open(path, "rb") as f:
                f.seek(read_from)
                raw = f.read()
        except OSError:
            return "", 0
        pane = f"hc:{term}"
        pos = read_from
        if read_from > 0:
            nl = raw.find(b"\n")
            if nl < 0:
                return "", 0
            pos += nl + 1
            raw = raw[nl + 1:]
        last_event = ""
        last_offset = 0
        for chunk in raw.splitlines(keepends=True):
            pos += len(chunk)
            line = chunk.decode("utf-8", errors="replace").strip()
            m = _TURN_LOG_LINE.match(line)
            if m and m.group(1) == pane:
                last_event = m.group(2)
                last_offset = pos
        if last_event == "Stop":
            return "stopped", last_offset
        if last_event == "UserPromptSubmit":
            return "working", last_offset
        return "", 0


    def _note_undelivered(self, term: str, info: dict[str, Any], count: int, due: float, *, held: bool) -> float:
        """Track how long a non-empty batch has waited undelivered and log a one-shot `deliver-stall` event
        once `deliver_warn_seconds` elapses."""
        now_mono = self.ctx.clock.monotonic()
        if self._waiting_since is None:
            self._waiting_since = now_mono
        warn_after = self._warn_seconds()
        if warn_after > 0 and not self._stall_warned:
            elapsed = now_mono - self._waiting_since
            if elapsed >= warn_after:
                self._record_deliver_stall(term, info, count, elapsed, held=held)
                self._stall_warned = True
            else:
                due = min(due, warn_after - elapsed)
        return due

    def _record_deliver_stall(
        self,
        term: str,
        info: dict[str, Any],
        count: int,
        elapsed: float,
        *,
        held: bool,
    ) -> None:
        status = info.get("status") if isinstance(info.get("status"), dict) else {}
        state = str(status.get("state") or "unknown")
        msg = str(status.get("msg") or status.get("message") or "").strip()
        if held:
            detail_en = f"held back (state={state}" + (f", {msg}" if msg else "") + ")"
            detail_zh = f"被扣住（状态={state}" + (f"，{msg}" if msg else "") + "）"
        elif msg:
            detail_en = f"state={state} ({msg})"
            detail_zh = f"状态={state}（{msg}）"
        else:
            detail_en = f"state={state}"
            detail_zh = f"状态={state}"
        mins = max(1, int(elapsed // 60))
        text = self.ctx.config.tr(
            f"{count} pending event(s) undelivered to hc:{term} for {mins} min ({detail_en}).",
            f"有 {count} 条待投递事件已等待 {mins} 分钟未能送达 hc:{term}（{detail_zh}）。",
        )
        Conversation(self.ctx, self.repo, slug=self.slug or None).record(
            "event",
            by=f"hc:{term}",
            source="deliver-stall",
            wake=False,
            text=text,
        )

    def _undelivered_alert(self, item: Any, alert_env: Any, decision: Any) -> None:
        """`alert.undelivered` to the human channels its route names besides the project view and `pm.py status`
        / `state` (which read the mailbox, the hub's board through `state` too): each `ctx.alert_sinks` entry
        (Discord, when configured), none of which may fail the loop."""
        alert = {**dict(alert_env.body or {}), "targets": list(getattr(decision, "targets", ()) or ()),
                 "kind": item.envelope.kind}
        slug = project_slug(self.repo)
        for sink in tuple(getattr(self.ctx, "alert_sinks", ()) or ()):
            unfailing(sink, slug, self.repo, alert)

    def current_script_mark(self) -> Any:
        if self._script_mark_fn is not None:
            return self._script_mark_fn()
        if getattr(self.ctx, "_legacy", False) and script_mark is not _DEFAULT_SCRIPT_MARK:
            return script_mark()
        return self.ctx.procs.code_mark()

    def _heartbeat_interval(self) -> float:
        cfg = self._supervisor.tracker.turn_config()
        return max(0.5, min(HEARTBEAT_INTERVAL_S, (cfg.heartbeat_stale_ms / 1000.0) / 3.0))

    def _wait_with_heartbeat(self, changes: Any, timeout: float) -> bool:
        """Sleep inside `changes.wait` in short chunks so `pm-turn.beat` stays fresh while idle without polling `hc get`."""
        remaining = max(0.0, float(timeout))
        if remaining <= 0:
            return bool(changes.wait(0))
        deadline = self.ctx.clock.monotonic() + remaining
        while remaining > 0:
            chunk = min(remaining, self._heartbeat_interval())
            if changes.wait(chunk):
                return True
            touch_heartbeat(
                self._supervisor.tracker.files.pm_turn_beat,
                float(self.ctx.clock.time()),
                min_interval_s=max(0.5, chunk * 0.8),
            )
            remaining = deadline - self.ctx.clock.monotonic()
        return False

    def timers_look(self) -> float | None:
        """Fire the project's due timers and dispatch its user outbox; return how long the loop may wait before the
        next timer or held notice is due (at most `timers.RECHECK_S`), or None when nothing waits. A PM timer becomes
        one `event.timer` in the PM's mailbox (see `project.timers`); a `system` timer runs its job here, with no
        model (the hourly stale scan, `project.stale`), and the outbox sends what its policy lets go now. Deferred
        approvals (`project.approvals`) expire on time here, and an answer or request card still owed is finished. The
        stale scan is armed once per deliverer. Never raises: a table it cannot read costs one pause."""
        try:
            # The project folder the PM's mailbox lives in is the one that keeps its timers and outbox.
            tracker = TurnTracker(self.ctx, self.slug or self.repo, slug=self.slug or None)
            timers = Timers(self.ctx, tracker.slug)
            if not getattr(self, "_system_armed", False):
                try:
                    stale.ensure_scan_timer(self.ctx, tracker.slug)
                    self._system_armed = True  # once per deliverer
                except Exception:  # noqa: BLE001 - a busy table (another deliverer arming it): try again next round
                    pass
            now_ms = int(float(self.ctx.clock.time()) * 1000)
            migrated: list[bool] = []

            def run_job(row: dict[str, Any], occurrence_ms: int, missed: int) -> None:
                stale.run_system_job(self.ctx, tracker.slug, row, now_ms)  # an unknown job is skipped

            def emit(row: dict[str, Any], occurrence_ms: int, missed: int) -> None:
                if row.get("kind") == "system":
                    return  # never the PM's: system timers belong in their own file
                if not migrated:
                    tracker.ensure_mailbox_migrated()
                    migrated.append(True)
                enqueue_timer_event(self.ctx, tracker.pm_mailbox, tracker.slug, row, occurrence_ms, missed,
                                    now_ms=now_ms)

            timers.fire_due(emit, now_ms=now_ms)
            system = SystemTimers(self.ctx, tracker.slug)
            system.fire_due(run_job, now_ms=now_ms)
            outbox = Outbox(self.ctx, tracker.slug)
            approvals = Approvals(self.ctx, tracker.slug, outbox=outbox)
            if approvals.exists():
                # Expire what ran out; finish request cards and answers a crash or a failed delivery left owed.
                if not migrated:
                    tracker.ensure_mailbox_migrated()
                    migrated.append(True)
                approvals.sweep(pm_mailbox=tracker.pm_mailbox)
            outbox.dispatch(now_ms=now_ms)
            waits = [w for w in (timers.wait_seconds(), system.wait_seconds(), outbox.wait_seconds(),
                                 approvals.wait_seconds()) if w is not None]
            return min(waits) if waits else None
        except Exception:  # noqa: BLE001 - a locked or half-written table: look again after a pause
            return float(self._pause)

    def run(self) -> bool:
        """Deliver and watch until the PM is gone (returns False) or an install replaced this script (True).

        It also fires the project's due timers and dispatches its user outbox each round, and never waits past the
        next one due (`timers_look`).
        It wakes on what can change the answer: a line appended to the log, the registration rewritten (a rotation,
        a claim, an archive), and hc facts about the PM's terminal and the open tasks' workers; a reconciliation
        every RECONCILE s covers missed notifications. While the PM works it waits for its turn to end; hc holds a
        send back while the user has an unsent draft in that terminal."""
        script, seen, d = self.current_script_mark(), None, self._project_dir()
        rec_path = self.ctx.home.registration(self.slug or project_slug(self.repo))
        self.start_mark(self._projects.app_pm(self.slug or self.repo) or self.managed_tui())
        stops: dict[Any, Any] = {}
        bases: dict[Any, Any] = {}
        gone: float | None = None
        failed = 0
        looked = 0.0
        # tasks/: a task file saved after its log line (a commit, a new worker to watch) wakes it too.
        with self.ctx.hc.change_waiter(
            [d, self.ctx.home.registrations, self.ctx.home.root],
            [],
            files=[d / "conversation.jsonl", d / "pm-turn.json", d / "pm-turn-journal.jsonl", rec_path],
            terminals=set(),
            folders=[self.ctx.home.tasks],
        ) as changes:
            wake = self.ctx.home.deliver_wake(self.slug or project_slug(self.repo))
            follow_urgent = getattr(changes, "set_urgent_files", None)
            if follow_urgent:
                wake.parent.mkdir(parents=True, exist_ok=True)
                follow_urgent([wake])
            while True:
                pause = max(0.0, self._gap - (self.ctx.clock.monotonic() - looked))
                if follow_urgent:
                    changes.wait_urgent(pause)
                elif pause:
                    self.ctx.clock.sleep(pause)
                looked = self.ctx.clock.monotonic()
                now_mark = self.current_script_mark()
                if script and now_mark and now_mark != script:
                    if now_mark == seen:
                        return True
                    seen = now_mark
                    changes.wait(min(self._gap, 1.0) if self._gap > 0 else 1.0)
                    continue
                else:
                    seen = None
                if not self.ctx.home.root.is_dir():
                    return False  # the ledger home is gone
                # Due timers go into the mailbox before the look, which then delivers them like any event.
                timer_wait = self.timers_look()
                try:
                    timeout = self.look(changes, stops, bases)
                    if follow_urgent:
                        follow_urgent([wake, *self.watched_files()])
                    failed = 0
                except Exception:  # noqa: BLE001 - a half-written file, a removed task (PmError/NotFound), or
                    # an hc that does not answer costs one look
                    failed += 1
                    if failed >= 12:
                        return False
                    timeout = self._pause
                if timeout is None:  # no PM to deliver to now
                    gone = gone or self.ctx.clock.monotonic()
                    if self.ctx.clock.monotonic() - gone >= self._gone:
                        return False
                    timeout = self._pause
                else:
                    gone = None
                if timer_wait is not None:
                    timeout = min(timeout, timer_wait)  # sleep until the next timer is due, not past it
                if timeout > 0:
                    self._wait_with_heartbeat(changes, timeout)
                else:
                    changes.wait(timeout)

    def dormant_look(self, dorm: Any, tasks: list[dict[str, Any]], stops: dict[Any, Any],
                     bases: dict[Any, Any] | None) -> float:
        """A look at a sleeping PM (Always-on PM P4): type nothing into its terminal; when anything is owed to it (a
        batch of events, an envelope in its mailbox: a user message, a worker report, an `event.timer`, an
        `event.approval`) ask its seat for one wake, which `Dormancy.request_wake` makes single-flight. Workers are
        still watched and timers still fire (`run` stays up while the seat lives), so they too can wake it."""
        self._quiet_looks, self._quiet_since_ms = 0, None
        due = self._stalls.watch_workers(tasks, stops, {} if bases is None else bases)
        due = self.watchers_look(stops, bases, due)
        tracker = TurnTracker(self.ctx, self.slug or self.repo, slug=self.slug or None)
        policy = self._effective_policy()
        start, _end, items = self.pending_batch(settle=False)
        inflight_tids: set[str] = set()
        triage_due: float | None = None
        if items and policy.auto_triage_review:
            triaged_any, inflight_tids, triage_due = self._try_auto_triage(items, policy)
            if triaged_any:
                start, _end, items = self.pending_batch(settle=False)
        hold_verifying, inflight_tids = self._resolve_inflight_triage(items, inflight_tids, policy)
        if not inflight_tids:
            triage_due = None
        waiting = tracker.pm_mailbox.pending_for_endpoint() if tracker.files.pm_mailbox.is_dir() else []
        has_urgent_mailbox = any(it.envelope.kind != "event.batch" for it in waiting)
        has_queued_batch = any(it.envelope.kind == "event.batch" for it in waiting)
        if hold_verifying:
            decision, coalesce_due = "verifying", triage_due
        else:
            decision, coalesce_due = self._coalesce_decision(
                items,
                start,
                has_urgent_mailbox=has_urgent_mailbox,
                has_queued_batch=has_queued_batch,
                policy=policy,
            )
        should_wake = decision == "flush" or bool(waiting) or dorm.state() == "waking"
        if should_wake:
            if dorm.state() == "sleeping":
                try:
                    wake_items = items if decision == "flush" else []
                    dorm.request_wake(dormancy_mod.wake_kinds(wake_items, waiting), by="deliverer",
                                      timeout=dormancy_mod.WAKE_LOCK_TIMEOUT_S)
                except Exception:  # noqa: BLE001 - dormancy.lock busy: asked again on the next look
                    pass
            return min(due, 1.0)  # look again soon: deliver the merged batch as soon as the seat has resumed it
        if decision in ("wait", "verifying") and coalesce_due is not None:
            return min(due, coalesce_due)
        return min(due, float(self._pause) * 12)

    def sleep_look(self, due: float, *, dorm: Any, rec: dict[str, Any], ep: Any, info: dict[str, Any], term: str,
                   tracker: Any, seat_state: dict[str, Any], rotation_hold: Any, rotation: Any,
                   tasks: list[dict[str, Any]], end: int) -> float:
        """With nothing to deliver, decide whether the PM may sleep now (Always-on PM P4, see `project.dormancy`).
        On by default: a project without a setting is checked too; one the user turned off stops at the first check."""
        now_ms = int(float(self.ctx.clock.time()) * 1000)
        tr_state, tr_seq = tracker.turn_state(term)
        mailbox_busy = bool(tracker.files.pm_mailbox.is_dir()
                            and tracker.pm_mailbox.active_items(("accepted", "queued", "typed")))
        why = dormancy_mod.sleep_blocker(
            self.ctx, dorm=dorm, rec=rec, ep=ep, info=info, seat=seat_state, term=term, rotation_hold=rotation_hold,
            rotation_files=(rotation.pending, rotation.marker, rotation.candidate), tasks=tasks,
            mailbox_busy=mailbox_busy or self._driver.has_inflight(), turn_state=tr_state, now_ms=now_ms)
        if why:
            self._quiet_looks, self._quiet_since_ms = 0, None
            if why == "keep_warm":
                left = (int(dorm.read().get("keep_warm_until_ms") or 0) - now_ms) / 1000.0
                return min(due, max(1.0, left))
            return due
        status_ms = int(info.get("status_ms") or 0)
        mark = (end, tr_seq, seat_state.get("agent_pid"))
        if self._quiet_since_ms is None or mark != self._quiet_mark:
            self._quiet_since_ms, self._quiet_looks, self._quiet_mark = now_ms, 0, mark
        if status_ms > self._quiet_since_ms:
            self._quiet_since_ms = min(now_ms, status_ms)  # the PM's own last change of state
        self._quiet_looks += 1
        left = dorm.idle_s() - (now_ms - self._quiet_since_ms) / 1000.0
        if left > 0 or self._quiet_looks < dormancy_mod.QUIET_LOOKS:
            return min(due, max(left, float(self._gap), 1.0))
        files = tracker.files
        slept, _why = dormancy_mod.put_to_sleep(
            self.ctx, dorm, mailbox=tracker.pm_mailbox, ep=ep, rec=rec, seat=seat_state,
            read_seat=lambda: seat_snapshot(self.ctx, tracker.slug, rec),
            still_idle=lambda: self._pm_still_idle(tracker, term),
            checkpoint={"conversation_offset": end, "turn_seq": tr_seq, "slept_at": self.ctx.clock.now(),
                        "pm_mailbox": str(files.pm_mailbox)})
        self._quiet_looks, self._quiet_since_ms = 0, None
        return min(due, float(self._pause)) if slept else due

    def _pm_still_idle(self, tracker: Any, term: str) -> bool:
        """Asked again under the typist lease right before a sleep: the PM's turn has ended and its terminal reports
        it idle now (not the look's sample from before)."""
        if tracker.turn_state(term)[0] == "working":
            return False
        info = self.ctx.hc.get_raw(term) or {}
        status = info.get("status") if isinstance(info.get("status"), dict) else {}
        return info.get("state") == "live" and status.get("state") in ("idle", "done")

    def deliver_managed_batch(self, tracker, ep, due):
        tracker.ensure_mailbox_migrated()
        now_ms = int(self.ctx.clock.time() * 1000)
        tracker.sync_mailbox_projection(now_ms)
        policy = self._effective_policy()
        start, end, items = self.pending_batch(settle=True)
        inflight_tids: set[str] = set()
        triage_due: float | None = None
        if items and policy.auto_triage_review and ep.runtime != "tui":
            triaged_any, inflight_tids, triage_due = self._try_auto_triage(items, policy)
            if triaged_any:
                start, end, items = self.pending_batch(settle=True)
        hold_verifying, inflight_tids = self._resolve_inflight_triage(items, inflight_tids, policy)
        if not inflight_tids:
            triage_due = None
        pending_mb = tracker.pm_mailbox.pending_for_endpoint() if tracker.files.pm_mailbox.is_dir() else []
        has_urgent_mailbox = any(it.envelope.kind != "event.batch" for it in pending_mb)
        has_queued_batch = any(it.envelope.kind == "event.batch" for it in pending_mb)
        if hold_verifying:
            decision, coalesce_due = "verifying", triage_due
        else:
            decision, coalesce_due = self._coalesce_decision(
                items,
                start,
                has_urgent_mailbox=has_urgent_mailbox,
                has_queued_batch=has_queued_batch,
                policy=policy,
            )
        if decision == "flush" and items:
            env_id = new_env_id(now_ms)
            slug = tracker.slug
            batch = Envelope(env_id=env_id, idempotency_key=f"batch:{slug}:{start}-{end}", schema_version=1,
                             created_ms=now_ms, kind="event.batch", sender=Principal.supervisor(slug),
                             recipient=LogicalAddress.pm(slug), project=slug, cause={"kind": "deliver_batch"},
                             priority=P4_BATCH, body={"text": self.batch_text(start, end, items, env_id=env_id, policy=policy),
                                                      "start": start, "end": end}, require_reply=True)
            tracker.pm_mailbox.enqueue(batch, now_ms=now_ms, target_endpoint_uid=ep.uid, endpoint_epoch=ep.epoch)
            self.advance_delivered(end)
        elif decision == "empty":
            self.advance_delivered(end)
        elif decision in ("wait", "verifying") and coalesce_due is not None:
            return min(due, coalesce_due)
        return min(due, 2)

    def look(self, changes: Any, stops: dict[Any, Any], bases: dict[Any, Any] | None = None) -> float | None:
        """One look: the PM, the workers, then the batch. Returns how long to wait for a change before the next
        look, or None when there is no PM to deliver to (no registration, archived, not a desktop-app terminal,
        not live)."""
        rec = self._projects.app_pm(self.slug or self.repo)
        tui = self.managed_tui() if not rec else None
        if not rec and not tui:
            self._driver.cancel_stale_sends(None)
            return None
        folder = self._project_dir()
        if (folder / "operations.sqlite3").is_file():
            now = self.ctx.clock.monotonic()
            if now >= self._next_pump_check and (self._pump is None or self._pump.poll() is not None):
                self._next_pump_check = now + 2
                if Operations(self.ctx, folder.name).has_work():
                    self._pump = subprocess.Popen(
                        [sys.executable, "-I", str(entrypoint()), "drain", str(self.ctx.home.root), folder.name],
                        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                        env=supervisor_env(self.ctx.procs.clean_session_env()), **own_group(background=True))
        registration = rec or tui
        rotation = Rotation(self.ctx, folder.name, registration.get("repo") or folder.name)
        rotation_hold = rotation.reconcile()
        if rotation_hold == "changed":
            return 0  # Read back the registration and endpoint together before typing.
        if tui:
            if rotation_hold:
                return self._pause
            ep = record_endpoint(tui)
            live = seat_snapshot(self.ctx, folder.name, tui)
            if (ep and ep.runtime == "tui" and not ep.machine and ep.terminal == tui.get("pane")
                    and live.get("foreground_host") and live.get("agent_pid") and live.get("terminal") == ep.terminal):
                tracker = TurnTracker(self.ctx, self.slug or self.repo, slug=self.slug or None)
                return self.deliver_managed_batch(tracker, ep, self._pause)
            return self._pause
        records = self._ledger.project_tasks(self.slug or self.repo, readonly=True)
        now = self.ctx.clock.monotonic()
        if now >= self._next_archive_sweep:
            self._next_archive_sweep = now + 3600
            unfailing(sweep_archive, self.ctx, project=self.slug or project_slug(self.repo),
                      candidates=(t.raw for t in records))
        if now >= self._next_worker_reap:
            self._next_worker_reap = now + self._worker_reap_interval
            reaper = self._finished_worker_reaper or getattr(self.ctx, "finished_worker_reaper", None)
            if callable(reaper):
                unfailing(reaper, self.slug or self.repo, candidates=[t.raw for t in records])
        ep = record_endpoint(rec)
        if ep is None or not ep.hc_target:
            self._driver.cancel_stale_sends(None)
            return None
        if not self._driver.cancel_stale_sends(ep):
            return 0.5
        term = ep.hc_target
        tasks = [
            t.raw
            for t in records
            if self._stalls.watched_worker(t.raw)
        ]
        # Follow the terminals before looking at them: a change between the look and the follow would wake nobody.
        changes.terminals = {term, *(hc_terminal_of(t) for t in tasks), *self.watched_terminals()}
        info = self.ctx.hc.get_raw(term, errors=True)
        if not info:
            return self._pause if rotation_hold else None
        error = info.get("error")
        if error:
            if not isinstance(error, dict) or error.get("kind") not in ("not_found", "finished"):
                return None
            info = {"state": "offline"}
        if info.get("address") and info["address"] not in (term, ep.terminal):
            self._driver.cancel_stale_sends(None)
            return None  # A sample from another terminal must never authorize a mailbox intent.
        if info.get("state") == "live" and not self._projects.owns_pm_label(rec, info.get("labels")):
            self._driver.cancel_stale_sends(None)
            return self._pause  # Wait for the claim/label change without adopting the terminal or touching its queue.
        seat_dead = info.get("state") == "live" and not self._projects.seat_says_alive(self.repo or self.slug, rec, info)
        if info.get("state") != "live" or seat_dead:
            eff_info = {**info, "state": "exited"} if seat_dead else info
            st_off, sup_due = self._supervisor.observe_and_reduce(rec, eff_info)
            if (st_off.get("incident") or {}).get("status") in ("open", "recovering"):
                return sup_due or self._pause
            return None
        dorm = dormancy_mod.for_registration(self.ctx, folder.name, rec)
        if dorm.path.exists():
            dorm.reconcile()  # a sleep stored but never carried out (the stop never came): awake again
        if dorm.dormant():
            return self.dormant_look(dorm, tasks, stops, bases)
        tracker = TurnTracker(self.ctx, self.slug or self.repo, slug=self.slug or None)
        due = self._stalls.watch_workers(tasks, stops, {} if bases is None else bases)
        due = self.watchers_look(stops, bases, due)
        seat_state = seat_snapshot(self.ctx, tracker.slug, rec)
        managed = seat_state.get("foreground_host") and seat_state.get("terminal") == term
        if not managed:
            st_sup, sup_due = self._supervisor.observe_and_reduce(rec, info)
            if sup_due is not None:
                due = min(due, sup_due)
            outbox_due = tracker.drain_outbox_and_check_stall(term, info)
            if outbox_due is not None:
                due = min(due, outbox_due)
        if managed:
            if rotation_hold:
                return self._pause
            return self.deliver_managed_batch(tracker, ep, due)
        policy = self._effective_policy()
        start, end, items = self.pending_batch(settle=True)
        inflight_tids: set[str] = set()
        triage_due: float | None = None
        if items and policy.auto_triage_review:
            triaged_any, inflight_tids, triage_due = self._try_auto_triage(items, policy)
            if triaged_any:
                start, end, items = self.pending_batch(settle=True)
        hold_verifying, inflight_tids = self._resolve_inflight_triage(items, inflight_tids, policy)
        if not inflight_tids:
            triage_due = None
        log = self._project_dir() / "conversation.jsonl"
        if log.exists() and log.stat().st_size > end:
            due = min(due, self._settle or self._pause)  # lines written just now: judged once they settle
        pending_mailbox = (
            tracker.pm_mailbox.pending_for_endpoint()
            if tracker.files.pm_mailbox.is_dir()
            else []
        )
        queued_batches_pre = [it for it in pending_mailbox if it.envelope.kind == "event.batch"]
        has_urgent_mailbox = any(it.envelope.kind != "event.batch" for it in pending_mailbox)
        if hold_verifying:
            decision, coalesce_due = "verifying", triage_due
        else:
            decision, coalesce_due = self._coalesce_decision(
                items,
                start,
                has_urgent_mailbox=has_urgent_mailbox,
                has_queued_batch=bool(queued_batches_pre),
                policy=policy,
            )
        # An in-flight send must still be polled (and its typist lease renewed) even when the hook already
        # consumed its envelope and nothing else is pending.
        if decision in ("empty", "passive_only") and not self._driver.has_inflight() and not pending_mailbox:
            self._waiting_since = None
            self._stall_warned = False
            if decision == "empty":
                self.advance_delivered(end)
            return self.sleep_look(due, dorm=dorm, rec=rec, ep=ep, info=info, term=term, tracker=tracker,
                                   seat_state=seat_state, rotation_hold=rotation_hold, rotation=rotation,
                                   tasks=[t.raw for t in records], end=end if decision == "empty" else start)
        if decision in ("wait", "verifying") and not self._driver.has_inflight() and not pending_mailbox:
            self._waiting_since = None
            self._stall_warned = False
            self._quiet_looks, self._quiet_since_ms = 0, None
            return min(due, coalesce_due) if coalesce_due is not None else due
        self._quiet_looks, self._quiet_since_ms = 0, None

        state = str((info.get("status") or {}).get("state") or "")
        if state in ("idle", "done"):
            self._bg_sent_stop_offset = None
            self._bg_sent_stop_seq = None
        tr_state, tr_seq = tracker.turn_state(term)
        if self._bg_sent_stop_seq is not None and tr_seq < self._bg_sent_stop_seq:
            self._bg_sent_stop_seq = None  # pm-turn.json was reset/replaced
        # 1-version read-only fallback to turns.log only when pm-turn.json has no hook-confirmed turn state (§4.8).
        st_cur = tracker.read() if tr_state == "working" else {}
        use_turn_log_fallback = (not tr_state) or (tr_state == "working" and not st_cur.get("hook_confirmed"))
        log_state, log_offset = self._turn_log_state(term) if use_turn_log_fallback else ("", 0)
        fresh_log_after_send = (
            log_state == "stopped"
            and self._bg_sent_stop_offset is not None
            and log_offset > self._bg_sent_stop_offset
        )
        provisional_deliver = False
        if tr_state == "working" and fresh_log_after_send:
            provisional_deliver = (not st_cur.get("hook_confirmed")) and st_cur.get("cause") == "deliver"
        if log_state == "working" or (tr_state == "working" and not provisional_deliver):
            turn_stopped: bool | None = False
        elif log_state == "stopped" or tr_state == "stopped":
            if self._bg_sent_stop_offset is not None or self._bg_sent_stop_seq is not None:
                fresh_log = log_state == "stopped" and (
                    self._bg_sent_stop_offset is None or log_offset > self._bg_sent_stop_offset
                )
                fresh_tr = tr_state == "stopped" and (
                    self._bg_sent_stop_seq is None or tr_seq > self._bg_sent_stop_seq
                )
                turn_stopped = True if (fresh_log or fresh_tr) else False
            else:
                turn_stopped = True
        else:
            turn_stopped = None
        has_bg_work = False
        if state == "working" and turn_stopped is True:
            has_bg_work = bool(self.ctx.procs.background_work(info))
        unknown_wait = self._unknown_wait()
        waited = 0.0
        blocking_dialog = False
        if state == "" and turn_stopped is None:
            now_mono = self.ctx.clock.monotonic()
            waited = 0.0 if self._waiting_since is None else max(0.0, now_mono - self._waiting_since)
            if waited >= unknown_wait:
                screen = self.ctx.hc.read(term)
                blocking_dialog = bool(
                    screen and classify_stuck_screen(screen)["kind"] in _BLOCKING_DIALOG_KINDS
                )

        t_state, a_state, s_msg, _, _, reported = _status_parts(info)
        v2_phase = str(((st_sup or {}).get("turn") or {}).get("phase") or "")
        ep_snap = EndpointSnapshot(
            endpoint=ep,
            live_state=t_state or "live",
            agent_state=a_state,
            status_msg=s_msg,
            can_report_status=bool(reported),
            can_interrupt=True,
            link_state="connected",
            turn_phase=(
                "recovering"
                if v2_phase == "recovering"
                else ("idle" if turn_stopped is True else ("generating" if turn_stopped is False else ""))
            ),
            last_turn_stopped=turn_stopped,
            bg_work=has_bg_work,
            blocking_dialog=bool(blocking_dialog or a_state == "blocked"),
            seat_starting=rotation_hold == "starting",
            rotation_hold=rotation_hold,
            recovery_hold=incident_holds_batch(st_sup),
            waited_ms=int(waited * 1000),
        )
        flush_items = items if decision == "flush" else []
        ready, _if_idle, _reason = evaluate_batch_readiness(ep_snap, unknown_wait_ms=int(unknown_wait * 1000))
        held = self.is_held_back()
        if not ready and not held and flush_items and state == "" and turn_stopped is None:
            if waited < unknown_wait:
                due = min(due, max(0.0, unknown_wait - waited))
            elif blocking_dialog:
                due = min(due, self._pause)

        now_ms = int(float(self.ctx.clock.time()) * 1000)
        slug = self._driver.slug
        batch_env_id = ""
        if flush_items:
            queued_batches = [
                it for it in tracker.pm_mailbox.active_items(("accepted",)) if it.envelope.kind == "event.batch"
            ]
            # A batch whose send is in flight or came back uncertain (`intent` set) may already be on the terminal:
            # neither supersede it nor stack a wider batch over it until it settles, or its events are typed twice.
            unsettled = next((it for it in queued_batches if it.intent), None)
            idem_key = f"batch:{slug}:{start}-{end}"
            existing_batch = unsettled if unsettled is not None else tracker.pm_mailbox.get_by_key(idem_key)
            if existing_batch is not None:
                batch_env_id = existing_batch.envelope.env_id
            else:
                # Supersede any older queued batch at the same start offset before enqueueing the wider stretch.
                for old_it in queued_batches:
                    ob = old_it.envelope.body if isinstance(old_it.envelope.body, dict) else {}
                    if int(ob.get("start") or 0) == start and int(ob.get("end") or 0) < end:
                        tracker.pm_mailbox.transition(
                            old_it.envelope.env_id, "superseded", now_ms=now_ms, hold_reason="widened_batch"
                        )
                batch_env_id = new_env_id(now_ms)
                payload_text = self.batch_text(start, end, flush_items, env_id=batch_env_id, policy=policy)
                compact_sync_attached = False
                if agy_compact_sync_pending(self.ctx, self.repo):
                    sync_block = format_agy_compact_sync(self.ctx, self.repo)
                    if sync_block:
                        payload_text = f"{payload_text}\n\n{sync_block}"
                        compact_sync_attached = True
                batch_body: dict[str, Any] = {"text": payload_text, "start": start, "end": end}
                if compact_sync_attached:
                    batch_body["compact_sync"] = True
                batch_env = Envelope(
                    env_id=batch_env_id,
                    idempotency_key=idem_key,
                    schema_version=1,
                    created_ms=now_ms,
                    kind="event.batch",
                    sender=Principal.supervisor(slug),
                    recipient=LogicalAddress.pm(slug),
                    project=slug,
                    cause={"kind": "deliver_batch", "start": start, "end": end},
                    priority=P4_BATCH,
                    body=batch_body,
                    require_reply=True,
                )
                tracker.pm_mailbox.enqueue(
                    batch_env,
                    initial_state="accepted",
                    now_ms=now_ms,
                    target_endpoint_uid=ep.uid,
                    endpoint_epoch=ep.epoch,
                )

        passive_piggyback: tuple[int, int, str] | None = None
        if (
            decision == "passive_only"
            and items
            and not inflight_tids
            and ep.agent_kind not in HOOKED_KINDS
            and any(it.envelope.kind in ("chat.user", "event.timer", "event.approval") for it in pending_mailbox)
        ):
            pb_text = self.batch_text(start, end, items, include_git_state=False, policy=policy)
            if pb_text:
                passive_piggyback = (start, end, pb_text)

        typed_events: list[tuple[Any, Any]] = []
        outcome, drv_due = self._driver.drive_pm_endpoint(
            rec,
            info,
            held=held,
            ep_snap_override=ep_snap,
            on_typed=lambda it, out: typed_events.append((it, out)),
            on_undelivered_alert=self._undelivered_alert,
            passive_piggyback=passive_piggyback,
        )
        if flush_items and typed_events and (self._projects.app_pm(self.slug or self.repo) or {}).get("terminal") == term:
            typed_item, _ = typed_events[0]
            if typed_item.envelope.kind == "event.batch" or (
                batch_env_id and typed_item.envelope.env_id == batch_env_id
            ):
                self._waiting_since = None
                self._stall_warned = False
                self._reset_coalesce()
                # An async send settles on a later look, when `end` may have grown: the cursor moves to the end of
                # the batch that was typed, never past events it did not carry.
                tb = typed_item.envelope.body if isinstance(typed_item.envelope.body, dict) else {}
                t_start = int(tb["start"]) if "start" in tb else start
                t_end = int(tb["end"]) if "end" in tb else end
                if not _if_idle:
                    _, post_tr_seq = tracker.turn_state(term)
                    post_log_offset = self._turn_log_state(term)[1] if use_turn_log_fallback else 0
                    best_log = max(log_offset, post_log_offset)
                    best_seq = max(tr_seq, post_tr_seq)
                    if best_log > 0 or best_seq > 0:
                        self._bg_sent_stop_offset = best_log if best_log > 0 else None
                        self._bg_sent_stop_seq = best_seq if best_seq > 0 else None
                # `EndpointDriver._settle_deliver_outcome` already recorded `send_submitted` with the real
                # `started_turn` flag when transitioning `accepted -> typed`; do not emit a duplicate `started=True`
                # observation here.
                if tb.get("compact_sync"):
                    unfailing(clear_agy_compact_sync, self.ctx, self.repo)
                self.advance_delivered(t_end)
                return 0
            return 0 if drv_due == 0 else min(due, drv_due or due)

        if not flush_items:
            self._waiting_since = None
            self._stall_warned = False
            if typed_events and (self._projects.app_pm(self.slug or self.repo) or {}).get("terminal") == term:
                for typed_item, _ in typed_events:
                    pb_end = typed_item.meta.get("piggyback_end") if isinstance(typed_item.meta, dict) else None
                    if isinstance(pb_end, int) and not isinstance(pb_end, bool) and pb_end > 0:
                        self.advance_delivered(pb_end)
            if decision == "empty":
                self.advance_delivered(end)
            next_due = min(due, coalesce_due) if (decision in ("wait", "verifying") and coalesce_due is not None) else due
            return min(next_due, drv_due) if drv_due is not None else next_due

        pause_due = drv_due if drv_due is not None else (due if (not ready or held) else self._pause)
        return self._note_undelivered(term, info, len(flush_items), pause_due, held=held)


# ── Legacy module-level wrappers (Stages 1-5 compatibility bridge) ─────────────────────────────────────────────


def deliver_look(repo: str | Path, changes: Any, stops: dict[Any, Any], bases: dict[Any, Any] | None = None) -> float | None:
    return Deliverer(Context.from_env(), repo).look(changes, stops, bases)
