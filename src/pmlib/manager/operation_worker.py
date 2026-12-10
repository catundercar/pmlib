"""Detached, typed operation executor. Only this side can reach the rotation service."""
from __future__ import annotations

from contextlib import contextmanager
import json
import shlex
import sqlite3
import threading
import time
import uuid

from ..errors import PmError, Refused, VersionConflict
from ..osutil import pid_alive
from ..procs import pid_matches_or_descendant
from ..project.operations import Operations, TERMINAL, allowed_target, foreground_report, normalize, seat_snapshot
from ..project.rotation import Rotation
from ..project.project import ProjectRegistry
from ..project.turn_reducer import record_endpoint
from ..store import LockTimeoutError, file_lock, valid_slug
from ..workers.remote import MachineProfile, RemoteWorkspace, DEFAULT_REMOTE_PM
from .rotate import resolve_rotate_target
from .service import ManagerSessions


class TargetBusy(Refused):
    """The target became busy before the rotation service was invoked."""


class TemporarilyUnavailable(Refused):
    """No effect has been attempted while the authenticated transport is offline."""


def remote_seat_request(ctx, slug, request):
    """Owner-side endpoint reached through the configured hc account."""
    if not isinstance(request, dict) or request.get("protocol") != 1:
        raise Refused("rotation_protocol_unsupported")
    backend = SeatBackend(ctx)
    target = {"machine": "local", "project": slug}
    verb = request.get("verb")
    fields = {"observe": set(), "plan": {"desired"}, "change": {"desired", "before"}}
    if (not isinstance(verb, str) or verb not in fields or set(request) != {"protocol", "verb"} | fields[verb]
            or not valid_slug(slug)):
        raise Refused("invalid_target")
    before = backend.observe(target)
    if verb == "observe":
        return before
    desired = normalize({"operation": "pm.set_agent", "target": target, "desired": request["desired"]})["desired"]
    plan = backend.plan(desired, before)
    if verb == "plan":
        return plan
    if request.get("before") != before:
        raise Refused("target_version_changed")
    if not before["ready"] or before["busy"]:
        raise Refused("target_not_ready")
    backend.change(target, plan, before)
    return {"requested": True}


class SeatBackend:
    def __init__(self, ctx):
        self.ctx = ctx

    def remote(self, target, verb, **fields):
        machine, slug = target["machine"], target["project"]
        machines = self.ctx.config.get("machines") or {}
        profile = machines.get(machine, {}) if isinstance(machines, dict) else {}
        if not isinstance(profile, dict) or not isinstance(profile.get("pm", ""), str):
            raise Refused("invalid_target_transport")
        workspace = RemoteWorkspace(self.ctx, MachineProfile(machine, ""))
        argv = shlex.split(profile.get("pm") or DEFAULT_REMOTE_PM)
        try:
            argv = [workspace.abspath(arg) if arg.startswith("~/") else arg for arg in argv]
            reply = workspace.exec([*argv, "rotate", "--repo", slug, "--operation-stdio"],
                                   stdin=json.dumps({"protocol": 1, "verb": verb, **fields}),
                                   what="pm.set_agent", timeout=15, check=False)
        except Refused as exc:
            raise TemporarilyUnavailable("target_offline") from exc
        if reply.get("code") != 0:
            raise Refused("target_rotation_protocol_unsupported")
        try:
            data = json.loads(reply.get("stdout") or "")
            if data["protocol"] != 1 or data["project"] != slug:
                raise ValueError()
            if data.get("error"):
                raise Refused(data["error"] if data["error"] in (
                    "target_version_changed", "target_busy", "rotation_profile_mismatch", "target_unavailable",
                    "active_seat_unverified", "target_not_ready") else "target_rotation_refused")
            result = data["result"]
            if not isinstance(result, dict):
                raise ValueError()
            if verb == "observe":
                if (result["project"] != slug or result["machine"] != "local" or not result["terminal"]
                        or type(result["epoch"]) is not int or result["epoch"] < 1
                        or not isinstance(result["agent_kind"], str) or not isinstance(result["model"], str)
                        or any(type(result[k]) is not bool for k in ("busy", "effective", "ready"))):
                    raise ValueError()
                return {**result, "machine": machine}
            return result
        except (ValueError, TypeError, KeyError) as exc:
            raise Refused("invalid_target_response") from exc

    def observe(self, target):
        if target["machine"] != "local":
            return self.remote(target, "observe")
        slug = target["project"]
        reg = self.ctx.store.registration(slug)
        if not reg or reg.get("archived") or reg.get("machine"):
            raise Refused("target_unavailable")
        ep = record_endpoint(reg)
        if not ep or ep.machine or ep.runtime not in ("hc", "tui"):
            raise Refused("target_transport_unsupported")
        seat = seat_snapshot(self.ctx, slug, reg)
        rotating = Rotation(self.ctx, slug, reg.get("repo") or slug).exists()
        tui = ep.runtime == "tui"
        term = reg.get("pane") if tui else reg.get("terminal")
        if (not term or seat.get("terminal") != term or not seat.get("agent_pid") or not pid_alive(seat["agent_pid"])):
            raise Refused("active_seat_unverified")
        if tui:
            if (not seat.get("foreground_host") or not reg.get("session") or self.ctx.tui.socket_session() != reg["session"]
                    or not reg.get("workspace") or (self.ctx.tui.pane_get(term) or {}).get("workspace_id") != reg["workspace"]):
                raise Refused("active_seat_unverified")
            info = {}
        else:
            info = self.ctx.hc.get_raw(term)
            if (not info or info.get("state") != "live" or info.get("address") != term
                    or not ProjectRegistry(self.ctx).owns_pm_label(reg, info.get("labels"))):
                raise Refused("active_seat_unverified")
        status = info.get("status") or {}
        status = status if isinstance(status, dict) else {}
        kind = self.ctx.agents.terminal_kind({"foreground": info.get("foreground"), "status": status})
        effective_model = status.get("model") or ""
        foreground = info.get("foreground") or {}
        seat_kind = seat.get("kind") or ""
        pid_ok = (
            pid_matches_or_descendant(foreground.get("pid"), seat["agent_pid"])
            if self.ctx.agents.has_launcher(seat_kind)
            else foreground.get("pid") == seat["agent_pid"]
        )
        effective = pid_ok and kind == seat.get("kind") == reg.get("agent")
        ready = status.get("state") in ("idle", "done") and effective
        busy = status.get("state") == "working"
        epoch = int(reg.get("epoch") or 1)
        if seat.get("foreground_host"):
            host = foreground_report(self.ctx, slug, reg, seat)
            ready = host.get("state") == "ready"
            busy = host.get("state") == "working"
            effective = host.get("inference_verified") is True
            kind, effective_model = reg.get("agent"), host.get("effective_model", "") if effective else ""
        return {"project": slug, "machine": "local", "terminal": term, "epoch": epoch,
                "agent_kind": kind, "model": effective_model, "effective": effective,
                "busy": busy, "ready": ready and not rotating}

    def plan(self, desired, before):
        if before.get("machine") != "local":
            plan = self.remote(before, "plan", desired=desired)
            if (plan.get("agent_kind") != desired["agent_kind"] or plan.get("profile") != desired.get("profile")
                    or not isinstance(plan.get("model"), str)
                    or (desired.get("model") and desired["model"] != plan["model"])):
                raise Refused("rotation_profile_mismatch")
            return plan
        kind, model = desired["agent_kind"], desired.get("model", "")
        profile = desired.get("profile")
        if profile:
            pk, pm, _ = resolve_rotate_target(profile, None, before["agent_kind"], ctx=self.ctx)
            if pk != kind or (model and model != pm):
                raise Refused("rotation_profile_mismatch")
            model = pm
        return {"agent_kind": kind, "model": model, "profile": profile}

    def change(self, target, plan, before):
        if target["machine"] != "local":
            desired = {k: v for k, v in plan.items() if v}
            return self.remote(target, "change", desired=desired, before={**before, "machine": "local"})

        def check_seat():
            observed = self.observe(target)
            if observed.get("busy") and all(observed[k] == before[k] for k in ("epoch", "terminal", "agent_kind")):
                raise TargetBusy("target_busy")
            if observed != before:
                raise Refused("target_version_changed")

        slug = target["project"]
        ManagerSessions(self.ctx).rotate(slug, slug=slug, kind=plan["agent_kind"], profile=plan["profile"],
                                         model=plan["model"] or None, reason="pm.set_agent", check_seat=check_seat,
                                         expected={**before, "desired_kind": plan["agent_kind"],
                                                   "desired_model": plan["model"]})


def matches(observed, plan, target):
    return (observed.get("project") == target["project"] and observed.get("machine") == target["machine"]
            and observed.get("ready") is True and observed.get("effective", True) is True
            and observed.get("agent_kind") == plan["agent_kind"]
            and (not plan.get("model") or observed.get("model") == plan["model"]))


@contextmanager
def renew_during_execution(queue, claimed):
    done = threading.Event()

    def heartbeat():
        while not done.wait(queue.lease_seconds / 3):
            try:
                if not queue.renew(claimed["id"], claimed["owner"]):
                    return
            except sqlite3.OperationalError:
                continue  # Contention cannot extend an expired lease.

    thread = threading.Thread(target=heartbeat, daemon=True)
    thread.start()
    try:
        yield
    finally:
        done.set()
        thread.join()


def wait_for_idle(queue, row, *, effect_possible, reason="target_busy"):
    now = time.time()
    if effect_possible and queue.row(row["id"])["cancel_requested"]:
        return queue.transition(row, "uncertain", {"reason": "cancel_effect_unverified"})
    if now - row["created"] >= 300:
        state = "uncertain" if effect_possible else "failed"
        return queue.transition(row, state, {"reason": reason + "_timeout"})
    # After a possible write, resume verification only. Before a write, another claimant may execute.
    evidence = json.loads(row["evidence"]) if effect_possible else {}
    evidence["reason"] = reason
    return queue.transition(row, "verifying" if effect_possible else "accepted", evidence, retry_after=2)


def execute(queue, row, backend):
    intent = json.loads(row["intent"])
    target = intent["target"]
    may_have_changed = row["state"] in ("running", "verifying")
    plan = json.loads(row["evidence"]).get("plan")
    try:
        before = backend.observe(target)
        if before.get("busy"):
            return wait_for_idle(queue, row, effect_possible=may_have_changed)
        if not may_have_changed:
            plan = backend.plan(intent["desired"], before)
        if not plan:
            raise Refused("previous_effect_unverified")
        if matches(before, plan, target):
            return queue.transition(row, "succeeded", before)
        if may_have_changed:
            return queue.transition(row, "uncertain", {"reason": "previous_effect_unverified"})
        if (before["agent_kind"] == plan["agent_kind"] and not plan.get("model")
                and before.get("effective") is False):
            return queue.transition(row, "uncertain", {"reason": "effective_agent_unverified"})
        if not before["ready"]:
            raise Refused("target_not_ready")
        row = queue.transition(row, "running", {"plan": plan, "before": before})
        may_have_changed = True
        if queue.row(row["id"])["cancel_requested"]:
            return queue.transition(row, "cancelled", {"reason": "cancelled_before_execution"})
        backend.change(target, plan, before)
        row = queue.transition(row, "verifying", {"plan": plan, "before": before})
        deadline = time.monotonic() + 10
        while True:
            try:
                observed = backend.observe(target)
            except (OSError, Refused) as exc:
                observed = {"reason": str(exc)[:240]}
            if matches(observed, plan, target):
                return queue.transition(row, "succeeded", observed)
            if queue.row(row["id"])["cancel_requested"]:
                return queue.transition(row, "uncertain", {**observed, "reason": "cancel_effect_unverified"})
            if observed.get("busy"):
                return wait_for_idle(queue, row, effect_possible=True)
            if time.monotonic() >= deadline:
                return queue.transition(row, "uncertain", {**observed, "reason": "effective_seat_unverified"})
            time.sleep(0.2)
    except TemporarilyUnavailable:
        return wait_for_idle(queue, row, effect_possible=may_have_changed, reason="target_offline")
    except TargetBusy:
        return wait_for_idle(queue, row, effect_possible=False)
    except VersionConflict:
        raise
    except (PmError, OSError, ValueError) as exc:
        if may_have_changed and plan:
            try:
                observed = backend.observe(target)
                if matches(observed, plan, target):
                    return queue.transition(row, "succeeded", observed)
            except (PmError, OSError, ValueError):
                pass
        return queue.transition(row, "uncertain" if may_have_changed else "failed", {"reason": str(exc)[:240]})


def drain(ctx, slug, backend=None, *, worker_handler=None):
    queue = Operations(ctx, slug)
    backend = backend or SeatBackend(ctx)
    for row in queue.pending():
        if not row["receipt"]:
            queue.publish(row, receipt=True)
        if row["state"] in TERMINAL:
            queue.publish(row)
            continue
        intent = json.loads(row["intent"])
        worker = intent["operation"].startswith("worker.")
        if worker and worker_handler is None:
            raise ValueError("worker operation handler required")
        target = intent["target"]
        # One resource lock on the owner across all source projects. A killed process releases it.
        lock = ctx.home.root / "locks" / ("operation-" + target["machine"] + "." + target["project"] + ".lock")
        try:
            with file_lock(lock, timeout=0):
                claimed = queue.claim(row, uuid.uuid4().hex)
                if not claimed:
                    continue
                if not allowed_target(ctx.store.registration(slug), slug, target):
                    state = "uncertain" if claimed["state"] in ("running", "verifying") else "failed"
                    final = queue.transition(claimed, state, {"reason": "scope_denied"})
                else:
                    with renew_during_execution(queue, claimed):
                        if worker:
                            final = worker_handler(queue, claimed, intent)
                        else:
                            final = execute(queue, claimed, backend)
                queue.publish(final)
        except (LockTimeoutError, VersionConflict):
            continue
