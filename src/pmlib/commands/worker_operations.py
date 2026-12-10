"""Typed project operations delegated by the restricted foreground seat."""
import json
import time

from ..workers.self_hosted import is_offsite_task
from ..errors import CapacityFull, PmError, Refused, VersionConflict
from ..landing import ApproveRequest, Landing
from ..ledger.ledger import Ledger
from ..messaging.principal import Principal
from ..messaging.typist import TypistLease, endpoint_mailbox
from ..project.operations import scoped_task
from ..project.project import ProjectRegistry
from ..review.review import ReviewRequest, Reviews
from ..workers.send import send_tui_operation, tui_operation_mailbox, tui_send_receipt, tui_worker_endpoint, worker_endpoint
from ..workers.service import DispatchRequest, Workers


def message_item(ctx, term, key):
    endpoint = worker_endpoint(term)
    return endpoint_mailbox(ctx, endpoint).get_by_key(key) if endpoint else None


def delivery_evidence(item):
    fields = {"message_state": item.state if item else ""}
    if item and item.state == "typed":
        fields["turn_started"] = item.meta.get("typed_started")
    if item and item.state == "failed" and item.last_error in ("started_false", "timeout_uncertain"):
        fields["delivery_error"] = item.last_error
    return fields


def worker_evidence(ctx, op, intent, task, terminal):
    kind = intent["operation"]
    project = intent["target"]["project"]
    reg = ctx.store.registration(project) or {}
    tui = task and reg.get("runtime") == "tui" and not (task.get("pane") or "").startswith("hc:")
    if tui and kind in ("worker.approve", "worker.send"):
        tui_worker_endpoint(ctx, task, reg)
        item = (tui_send_receipt(ctx, task, reg, op) if kind == "worker.send"
                else tui_operation_mailbox(ctx, task, reg).get_by_key(op))
        if not item or item.envelope.cause.get("task_id") != task["id"]:
            return {}
        if kind == "worker.send":
            return {"task_id": task["id"], "terminal": task["pane"], **delivery_evidence(item)}
        approval = task.get("land_approved") or {}
        if (approval.get("by") == "operation:" + op and approval.get("executor_pane") == task["pane"]
                and approval.get("commit") and item.state in ("typed", "consumed", "answered")):
            return {"task_id": task["id"], "executor": "worker", "commit": approval["commit"], "reason": "merge_delegated"}
        return {}
    if kind == "worker.approve":
        approval = task.get("land_approved") or {}
        if approval.get("by") == "operation:" + op and approval.get("commit"):
            executor = approval.get("executor")
            term = (approval.get("executor_pane") or "").removeprefix("hc:")
            item = message_item(ctx, term, op) if executor == "worker" else None
            if ((item and item.state in
                 ("accepted", "typed", "consumed", "answered")) or (executor == "helper" and term)):
                return {"task_id": task["id"], "executor": executor, "commit": approval["commit"],
                        "reason": "merge_delegated"}
    elif kind == "worker.send":
        item = message_item(ctx, terminal, op)
        if item:
            return {"task_id": task["id"], "terminal": terminal, **delivery_evidence(item)}
    elif kind in ("worker.dispatch", "worker.review"):
        for record in Ledger(ctx).project_tasks(project):
            if record.get("brief_operation_id") == op and (not terminal or record.get("pane") in (terminal, "hc:" + terminal)):
                return {"task_id": record.id, "terminal": (record.get("pane") or "").removeprefix("hc:"), "reason": "brief_delivered"}
    return {}


def execute_worker(queue, row, intent):
    ctx = queue.ctx
    slug = intent["target"]["project"]
    desired, kind, op = intent["desired"], intent["operation"], row["id"]
    approval_published = False
    started = row["state"] in ("running", "verifying")
    terminal = json.loads(row["evidence"]).get("terminal", "")
    tui = False
    try:
        reg = ctx.store.registration(slug)
        if not reg or reg.get("archived") or reg.get("machine") or intent["target"]["machine"] != "local":
            raise Refused("target_unavailable")
        tui = reg.get("runtime") == "tui"
        if tui:
            if (not reg.get("session") or ctx.tui.socket_session() != reg["session"] or not reg.get("workspace")
                    or (ctx.tui.pane_get(reg.get("pane")) or {}).get("workspace_id") != reg["workspace"]):
                raise Refused("active_seat_unverified")
        else:
            if reg.get("runtime") != "hc" or not reg.get("terminal"):
                raise Refused("target_unavailable")
            parent = ctx.hc.get_raw(reg["terminal"]) or {}
            if parent.get("state") != "live" or not ProjectRegistry(ctx).owns_pm_label(reg, parent.get("labels")):
                raise Refused("active_seat_unverified")
        task = scoped_task(ctx, intent)
        if kind in ("worker.send", "worker.approve") and not started:
            terminal = (task.get("pane") or "").removeprefix("hc:")
        if kind == "worker.send" and not started and not terminal:
            raise Refused("worker_unavailable")
        resume = ""
        if started and not tui and kind in ("worker.dispatch", "worker.review"):
            tagged = [t for t in (ctx.hc.ls(all=True) or []) if t.label("operation") == op]
            if len(tagged) == 1:
                terminal = tagged[0].address
                registered = any(t.get("pane") == "hc:" + terminal for t in Ledger(ctx).project_tasks(slug))
                if tagged[0].is_live and not registered and not tagged[0].label("task"):
                    resume = terminal
        if started:
            evidence = worker_evidence(ctx, op, intent, task, terminal)
            if not resume or queue.row(op)["cancel_requested"]:
                return finish_worker(queue, row, evidence, terminal)
        else:
            row = queue.transition(row, "running", {"terminal": terminal})
            started = True
            if queue.row(op)["cancel_requested"]:
                return queue.transition(row, "cancelled", {"reason": "cancelled_before_execution"})

        def checkpoint():
            current = queue.row(op)
            if current["owner"] != row["owner"] or current["version"] != row["version"] or current["lease"] <= time.time():
                raise VersionConflict("stale_operation_lease")
            if current["cancel_requested"]:
                raise Refused("cancel_effect_unverified")

        workers = Workers(ctx)
        if kind == "worker.dispatch":
            branch = (task or {}).get("branch") or "dev/" + op
            req = DispatchRequest(title=desired.get("title"), ask=desired.get("brief"), branch=branch,
                                  repo=reg.get("repo") or slug, profile=desired.get("profile"),
                                  task=desired.get("task_id"), label=op)
            result = workers.dispatch(req, operation_id=op, project=slug, resume_terminal=resume, checkpoint=checkpoint)
            if result.asked:
                return queue.transition(row, "needs_input", {"task_id": result.task_id})
            terminal = result.pane.removeprefix("hc:")
        elif kind == "worker.review":
            result = Reviews(ctx).start(ReviewRequest(id=task["id"]), operation_id=op, resume_terminal=resume, checkpoint=checkpoint)
            terminal = (ctx.store.task(result.review_id)["pane"]).removeprefix("hc:")
        elif kind == "worker.send" and tui and not (task.get("pane") or "").startswith("hc:"):
            send_tui_operation(ctx, task, reg, desired["text"], op, "cmd.send")
        elif kind == "worker.send":
            sent = workers.send(task["id"], desired["text"], idempotency_key=op,
                                principal=Principal.pm(slug, epoch=reg.get("epoch") or 1))
            terminal = sent.terminal
        elif kind == "worker.approve":
            tui_task = tui and task.get("pane") and not task["pane"].startswith("hc:")
            info = ctx.hc.get_raw(terminal) if terminal and not tui_task and "/" not in terminal else None
            via = "worker" if info and info.get("state") == "live" else "helper"
            if via == "worker" and (info.get("labels") or {}).get("task") != task["id"]:
                raise Refused("worker_identity_unverified")
            if tui_task:
                tui_worker_endpoint(ctx, task, reg)
                via = "worker"
            principal = Principal.supervisor(slug, actor_id="operation:" + op)

            def check_approval(grant_published):
                nonlocal approval_published
                approval_published = grant_published
                checkpoint()

            try:
                if tui and via == "helper":
                    raise CapacityFull("no_helper_parent")
                Landing(ctx).approve(ApproveRequest(id=task["id"], via=via), principal=principal,
                                     operation_id=op, checkpoint=check_approval)
            except CapacityFull as full:
                # A replacement executor must own the same local task and receive a fresh pinned grant.
                pin = full.payload if isinstance(full.payload, dict) else {}
                if not pin or not task.get("pane") or is_offsite_task(task) or not workers.offline_now(task):
                    raise
                checkpoint()
                workers.reattach(task["id"], approval_operation=op, checkpoint=checkpoint)
                task = scoped_task(ctx, intent)
                if task.get("branch") != pin["branch"] or ctx.git.merge_target(task["repo"], task["base"]) != pin["base"]:
                    raise Refused("target_version_changed")
                pane = task.get("pane") or ""
                if tui and not pane.startswith("hc:"):
                    tui_worker_endpoint(ctx, task, reg)
                else:
                    replacement = ctx.hc.get_raw(pane[3:]) if pane.startswith("hc:") else {}
                    if not replacement or (replacement.get("labels") or {}).get("task") != task["id"]:
                        raise Refused("worker_identity_unverified")
                checkpoint()
                Landing(ctx).approve(ApproveRequest(id=task["id"], via="worker", commit=pin["commit"]), principal=principal,
                                     operation_id=op, checkpoint=check_approval)
            task = scoped_task(ctx, intent)
        else:
            raise Refused("invalid_action")
        evidence = worker_evidence(ctx, op, intent, task, terminal)
        return finish_worker(queue, row, evidence, terminal)
    except VersionConflict:
        raise
    except CapacityFull:
        remaining = row["created"] + 300 - time.time()
        delay = min(30, max(2, (time.time() - row["created"]) / 2))
        return queue.transition(row, "accepted" if remaining > 0 else "failed", {"reason": "helper_pool_full"},
                                retry_after=min(remaining, delay) if remaining > 0 else None)
    except (PmError, OSError, ValueError) as exc:
        reason = str(exc)
        if kind == "worker.approve" and reason == "cancel_effect_unverified":
            task = scoped_task(ctx, intent)
            approval = task.get("land_approved") or {}
            present = approval.get("by") == "operation:" + op
            if not approval_published and not present:
                return queue.transition(row, "cancelled", {"reason": "cancelled_before_approval", "task_id": task["id"]})
            return queue.transition(row, "uncertain", {"reason": "approval_handoff_stopped", "task_id": task["id"],
                                                       "approval_present": present, "approval_was_published": True})
        if reason == "cancel_effect_unverified" and not tui:
            tagged = [t.address for t in (ctx.hc.ls(all=True) or []) if t.label("operation") == op]
            terminal = tagged[0] if len(tagged) == 1 else ""
        elif reason not in ("scope_denied", "target_unavailable", "worker_unavailable", "active_seat_unverified", "worker_identity_unverified"):
            reason = "worker_action_unverified" if started else "worker_action_refused"
        return queue.transition(row, "uncertain" if started else "failed", {"reason": reason, "terminal": terminal})


def finish_worker(queue, row, evidence, terminal):
    state = evidence.get("message_state")
    if state == "accepted" and queue.row(row["id"])["cancel_requested"]:
        intent = json.loads(row["intent"])
        task = scoped_task(queue.ctx, intent)
        reg = queue.ctx.store.registration(intent["target"]["project"]) or {}
        if reg.get("runtime") == "tui" and task and not (task.get("pane") or "").startswith("hc:"):
            ep = tui_worker_endpoint(queue.ctx, task, reg)
            mailbox = tui_operation_mailbox(queue.ctx, task, reg)
        else:
            ep = worker_endpoint(terminal)
            mailbox = endpoint_mailbox(queue.ctx, ep)
        lease = TypistLease(queue.ctx, ep, mailbox)
        if lease.try_acquire():
            try:
                item = mailbox.get_by_key(row["id"])
                if item and item.state == "accepted" and not (item.intent or item.attempts or item.typed_ms):
                    item = mailbox.transition(item.envelope.env_id, "superseded", from_states=["accepted"])
                state = item.state if item else ""
                evidence.update(delivery_evidence(item))
            finally:
                lease.release()
            if state == "superseded":
                return queue.transition(row, "cancelled", {**evidence, "reason": "withdrawn_before_delivery"})
    if evidence and ("message_state" not in evidence or state in ("consumed", "answered")
                     or (state == "typed" and evidence.get("turn_started") is True)):
        return queue.transition(row, "succeeded", evidence)
    if state in ("accepted", "typed") and time.time() - row["created"] < 300:
        return queue.transition(row, "verifying", evidence, retry_after=2)
    if state in ("failed", "expired"):
        result = "uncertain" if evidence.get("delivery_error") == "timeout_uncertain" else "failed"
        return queue.transition(row, result, {**evidence, "reason": "message_delivery_" + state})
    return queue.transition(row, "uncertain", {**evidence, "terminal": terminal, "reason": "previous_effect_unverified"})
