"""Durable handoff between rotate, end-session, a (possibly older) seat, and delivery."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
import re
import sys
import uuid

from .. import osutil
from ..agents.base import APP_KINDS, READY_MARKS, normalize_session_kind
from ..errors import Refused
from ..messaging.address import parse_legacy_endpoint
from ..procs import _process_table, pid_is_zombie, pid_matches_or_descendant
from ..project.operations import _seat_lock_held, foreground_report, legacy_seat_files, seat_snapshot
from ..project.project import ProjectRegistry
from ..project.turn_reducer import record_endpoint
from ..project.turn_state import TurnTracker
from ..store import file_lock, valid_slug, write_atomic
from ..terminals.screen import classify_stuck_screen
from .rotation_marker import START_WAIT, fresh, read


def write(path, data):
    write_atomic(path, (json.dumps(data, ensure_ascii=False) + "\n").encode())


def epoch(reg):
    ep = record_endpoint(reg)
    return int(reg.get("epoch") or (ep.epoch if ep else 1))


def start_hc_retirement(ctx, args):
    """hc exec reaps its descendants on return. Have hc own the cleanup process instead."""
    argv = [sys.executable, "-X", "utf8", str(ctx.procs.launcher()), "--home", str(ctx.home.root), *args]
    started = ctx.hc.run(argv, cwd=ctx.home.root, no_parent=True, placement=["--no-notify", "--rm"])
    return (started or {}).get("address")


def terminal_root_pid(ctx, address):
    info = (ctx.hc.get_raw(address) or {}) if address else {}
    pid = info.get("pid")
    if info.get("address") == address and info.get("state") == "live" and type(pid) is int and pid > 0:
        return pid
    return None


def split_jobs(items):
    """Background jobs as (work, services). A plain string is work, as `background_work` reports it."""
    work, services = [], []
    for item in items or ():
        if isinstance(item, dict):
            job = {k: item[k] for k in ("pid", "command", "age_s", "ports") if item.get(k) is not None}
            (services if item.get("kind") == "service" else work).append(job)
        else:
            work.append({"command": str(item)})
    return work, services


def services_reason(ctx, services):
    def label(job):
        ports = ",".join(str(p) for p in job.get("ports") or ())
        return f"{job.get('command', '')} (pid {job.get('pid')}{', port ' + ports if ports else ''})"
    listed = "; ".join(label(job) for job in services)
    cmd = ctx.procs.pm_command()
    return ctx.config.tr(
        f"the outgoing PM still hosts {len(services)} resident service(s): {listed}. Have a worker restart them with "
        f"`{cmd} service start <name> -- <command>` and stop the old ones, or rotate with --force (which may end them)",
        f"旧 PM 下还挂着 {len(services)} 个常驻服务：{listed}。请让 worker 用 `{cmd} service start <名称> -- <命令>` "
        f"在独立终端重启并停掉旧的，或用 --force 轮换（可能一并结束这些服务）",
    )


class Rotation:
    """All mutable rotation files share the project lock; the registration has its own CAS check."""

    def __init__(self, ctx, slug, repo):
        self.ctx = ctx
        self.slug = slug
        self.repo = repo or slug
        primary = ctx.home.project(slug) if (slug and valid_slug(slug)) else ctx.home.project_for(self.repo)
        files = primary
        if slug and valid_slug(slug) and not primary.seat_state.exists() and not _seat_lock_held(primary.seat_lock):
            reg = ctx.store.registration(slug) if getattr(ctx, "store", None) is not None else None
            legacy = legacy_seat_files(ctx, slug, reg, require_lock=True)
            if legacy is not None:
                files = legacy
        self.files = files
        self.marker = self.files.next_session
        self.pending = self.files.root / "rotation-pending.json"
        self.candidate = self.files.root / "rotation-candidate.json"
        self.lock = primary.root / "rotation.lock"

    @contextmanager
    def migration(self, reg):
        # A legacy PM has no fixed seat. Its replacement may bootstrap in another terminal
        # while the registry and mailbox still point exclusively to the original one.
        self.files.ensure()
        write(self.candidate, {"source": reg.get("pane"), "source_epoch": epoch(reg),
                               "expires": self.ctx.clock.time() + 2 * START_WAIT})
        try:
            yield
        finally:
            self.candidate.unlink(missing_ok=True)

    def stage_candidate(self, reg):
        write(self.candidate, dict(read(self.candidate), target=reg))

    def candidate_registration(self, current, pane):
        record = read(self.candidate)
        target = record.get("target") or {}
        if (record.get("expires", 0) > self.ctx.clock.time()
                and current.get("pane") == record.get("source") and epoch(current) == record.get("source_epoch")
                and not current.get("archived") and target.get("pane") == pane):
            return target
        return {}

    def wait_candidate(self, target):
        baseline = None
        deadline = self.ctx.clock.monotonic() + START_WAIT
        while self.ctx.clock.monotonic() < deadline:
            term = target.get("terminal")
            info = (self.ctx.hc.get_raw(term) or {}) if term else {}
            seat = seat_snapshot(self.ctx, self.slug, target)
            if self.identity(target, seat, info) and seat.get("kind") == target["agent"]:
                baseline = self.start_baseline(seat, info, baseline)
                if self.ready(target, seat, info, baseline):
                    return
            self.ctx.clock.sleep(0.2)
        raise Refused("successor foreground did not become ready")

    def start_baseline(self, seat, info, previous):
        """Old seats did not write started_ms. Fence their reports at our first sight of this child."""
        if seat.get("foreground_host") or seat.get("started_ms"):
            return None
        if previous and previous["pid"] == seat["agent_pid"]:
            return previous
        return {"pid": seat["agent_pid"], "started_ms": max(int(self.ctx.clock.time() * 1000), info.get("status_ms") or 0) + 1,
                "base_turn": info.get("turn")}

    def ready(self, reg, seat, info, baseline=None):
        if seat.get("foreground_host"):
            return foreground_report(self.ctx, self.slug, reg, seat).get("state") == "ready"
        state = self.status(info)
        status = info.get("status")
        app = status.get("app") if isinstance(status, dict) else ""
        if app and APP_KINDS.get(app, "agy" if app == "antigravity" else app) != seat.get("kind"):
            return False
        screen = self.ctx.hc.read(seat["terminal"])
        if classify_stuck_screen(screen or "")["kind"] != "unknown" or state in ("blocked", "error"):
            return False
        start = baseline or seat
        if start.get("base_turn") is not None and (info.get("turn") or 0) > start["base_turn"]:
            return True
        if not state and info.get("reported") is not False:
            seat_kind = seat.get("kind") or ""
            if self.ctx.agents.has_launcher(seat_kind):
                marks = READY_MARKS.get(seat_kind, ())
                if marks and screen and any(m in screen for m in marks):
                    pre_sha = str(seat.get("pre_screen_sha") or "")
                    norm_scr = "\n".join(line.rstrip() for line in screen.splitlines()).strip()
                    if pre_sha and hashlib.sha256(norm_scr.encode("utf-8", "replace")).hexdigest() == pre_sha:
                        return False
                    started_ms = start.get("started_ms") or 0
                    if not started_ms or int(self.ctx.clock.time() * 1000) >= started_ms + 2000:
                        return True
        if state not in ("idle", "working", "done") or info.get("reported") is False:
            return False
        if start.get("started_ms"):
            return (info.get("status_ms") or 0) >= start["started_ms"]
        return True  # Current registered foreground; candidate callers always supply a startup fence.

    @staticmethod
    def status(info):
        status = info.get("status")
        return status.get("state") if isinstance(status, dict) else status

    @classmethod
    def reported_idle(cls, info):
        return info.get("reported") is not False and cls.status(info) in ("idle", "done")

    def exists(self):
        return self.pending.exists() or self.marker.exists()

    def prepare(self, reg, seat, spec, reason):
        """Caller holds rotation.lock. The seat may consume the launch file as soon as it appears."""
        if self.exists():
            raise Refused("rotation_already_pending")
        txn = dict(spec, rotation_id=uuid.uuid4().hex, project=self.slug, epoch=epoch(reg),
                   registered_agent=reg.get("agent"), outgoing_pid=seat["agent_pid"], seat_pid=seat.get("pid"), session_seq=seat.get("session_seq"),
                   reason=reason)
        if reg.get("runtime") == "tui" and self.ctx.env.get("HC_SCOPE"):
            # The submitting CLI verified this session. The hc-owned monitor has a different default socket.
            txn["tui_session"] = reg["session"]
        write(self.pending, txn)
        write(self.marker, txn)
        return txn

    def result(self, txn, **fields):
        if not re.fullmatch(r"[a-f0-9]{32}", txn["rotation_id"]):
            raise Refused("invalid rotation identity")
        folder = self.files.root / "rotation-results"
        folder.mkdir(exist_ok=True)
        path = folder / (txn["rotation_id"] + ".json")
        processes = {key: txn[key] for key in ("monitor_pid", "monitor_terminal", "worker_pid") if key in txn}
        write(path, {"exit_code": None, **read(path), **processes, "rotation_id": txn["rotation_id"],
                     "at": self.ctx.clock.now(), **fields})

    def notice(self, txn, status, text):
        self.ctx.store.append_event(self.slug, {
            "event_key": f"rotation:{txn['rotation_id']}:{status}", "type": "pm", "notice": True,
            "at": self.ctx.clock.now_sec(), "at_ms": int(self.ctx.clock.time() * 1000),
            "by": txn["previous"].get("pane", ""), "text": text,
        }, dedup_since=0)

    def owns_marker(self, txn):
        try:
            raw = self.marker.read_bytes()
        except FileNotFoundError:
            return False
        if hashlib.sha256(raw).hexdigest()[:32] == txn["rotation_id"]:
            return True
        try:
            spec = json.loads(raw)
        except ValueError:
            return False
        return isinstance(spec, dict) and spec.get("rotation_id") == txn["rotation_id"]

    def clear(self, txn):
        if self.owns_marker(txn):
            self.marker.unlink(missing_ok=True)
        self.pending.unlink(missing_ok=True)

    def cancel(self, txn, reason):
        self.result(txn, state="cancelled", reason=reason)
        self.notice(txn, "cancelled", self.ctx.config.tr(
            f"PM rotation cancelled ({reason}). Keeping the current PM.", f"PM 轮换已取消（{reason}），保留当前 PM。"))
        self.clear(txn)

    def check_registration(self, reg, txn):
        prev = txn["previous"]
        return (reg and not reg.get("archived") and not reg.get("machine")
                and (reg.get("terminal") or reg.get("pane")) == prev.get("terminal")
                and epoch(reg) == txn["epoch"] and reg.get("agent") == txn.get("registered_agent", prev.get("agent")))

    def identity(self, reg, seat, info, tui_session=None):
        """Prove the child belongs to this project and is the foreground of its registered terminal."""
        term = reg.get("pane") if reg.get("runtime") == "tui" else reg.get("terminal")
        pid = seat.get("agent_pid")
        if seat.get("terminal") != term or type(pid) is not int or pid < 1 or not osutil.pid_alive(pid):
            return False
        if reg.get("runtime") == "tui":
            if not seat.get("foreground_host") or not reg.get("session") or not reg.get("workspace"):
                return False
            if tui_session:
                if reg["session"] != tui_session or not any(
                    row["name"] == tui_session and row["running"] for row in self.ctx.tui.sessions()
                ):
                    return False
                pane = self.ctx.tui.pane_get(term, session=tui_session)
            else:
                if reg["session"] != self.ctx.tui.socket_session():
                    return False
                pane = self.ctx.tui.pane_get(term)
            return reg["workspace"] == (pane or {}).get("workspace_id")
        if (info.get("state") != "live" or info.get("address") != term
                or not ProjectRegistry(self.ctx).owns_pm_label(reg, info.get("labels"))):
            return False
        if seat.get("foreground_host"):
            return True  # The managed child authenticates its PID with its own ready report.
        fg = info.get("foreground") or {}
        kind = self.ctx.agents.terminal_kind({"foreground": fg, "status": info.get("status") if isinstance(info.get("status"), dict) else {}})
        seat_kind = seat.get("kind") or ""
        pid_ok = (
            pid_matches_or_descendant(fg.get("pid"), pid)
            if self.ctx.agents.has_launcher(seat_kind)
            else fg.get("pid") == pid
        )
        return pid_ok and kind == seat.get("kind")

    @staticmethod
    def _is_aborted(txn, seat=None):
        if not isinstance(txn, dict):
            return False
        if txn.get("failure") or txn.get("aborted"):
            return True
        aborted_pid = txn.get("aborted_pid")
        if aborted_pid is not None and isinstance(seat, dict) and seat.get("agent_pid") == aborted_pid:
            return True
        return False

    @staticmethod
    def _pid_live(pid):
        return type(pid) is int and pid >= 1 and osutil.pid_alive(pid) and not pid_is_zombie(pid)

    def abort_startup(self, rotation_id, pid, reason):
        """Mark an active startup attempt failed/aborted under rotation.lock before sending SIGTERM.

        Returns True if the pending transaction still matched `rotation_id` and was marked aborted
        (caller should proceed to stop `pid`), or False if the transaction already completed/changed
        (caller must not kill an already-committed successor)."""
        with file_lock(self.lock):
            txn = read(self.pending)
            if not txn or txn.get("rotation_id") != rotation_id:
                return False
            reg = self.ctx.store.registration(self.slug) or {}
            if (not reg.get("archived") and reg.get("rotation_id") == rotation_id
                    and epoch(reg) == txn["epoch"] + 1):
                self.reconcile_locked()
                return False
            updated = dict(txn, aborted=True, aborted_pid=pid)
            if not updated.get("failure"):
                updated["failure"] = reason
            write(self.pending, updated)
            self.result(updated, state="aborted", reason=updated["failure"], agent_pid=pid)
            return True

    def commit(self, reg, txn, seat):
        """Caller holds rotation.lock. Refuses to commit an aborted/failed transaction or a dead/zombie child."""
        kind, prev = txn["kind"], txn["previous"]
        term, target_epoch = prev["terminal"], txn["epoch"] + 1
        replay = reg.get("rotation_id") == txn["rotation_id"]
        if not replay:
            live_txn = read(self.pending)
            if (not live_txn or live_txn.get("rotation_id") != txn["rotation_id"]
                    or self._is_aborted(txn, seat) or self._is_aborted(live_txn, seat)):
                return False
            if not self._pid_live(seat.get("agent_pid")):
                return False

        def publish(cur):
            if not self.check_registration(cur, txn):
                raise Refused("target_version_changed")
            if cur.get("runtime") == "hc":
                ep = parse_legacy_endpoint(f"hc:{term}", str(cur.get("workspace") or ""), agent_kind=kind,
                                           epoch=target_epoch, fg_pid=seat["agent_pid"] if txn.get("fallback") else None)
                cur["endpoint"] = ep.to_dict()
            else:
                cur["endpoint"] = {**(cur.get("endpoint") or {}), "runtime": "tui", "terminal": term,
                                   "agent_kind": kind, "epoch": target_epoch}
            retired = list(cur.get("retired_sessions") or [])
            for session in (prev.get("agent_session"), cur.get("agent_session")):
                sid = session.get("id") if isinstance(session, dict) else None
                if sid and sid not in retired:
                    retired.append(sid)
            if retired:
                cur["retired_sessions"] = retired[-8:]
            cur["agent_session"] = None
            if txn.get("space_id") and not cur.get("space_id"):
                cur["space_id"] = txn["space_id"]
            cur.update(epoch=target_epoch, agent=kind, previous=prev, claimed=self.ctx.clock.now(), seat=True,
                       rotation_id=txn["rotation_id"], rotations=cur.get("rotations", 0) + 1)
            return cur

        if not replay:
            reg = self.ctx.store.change_registration(self.slug, publish)
        ep = record_endpoint(reg)
        TurnTracker(self.ctx, self.repo, slug=self.slug).pm_mailbox.requeue_unconsumed_on_epoch_change(
            target_epoch, endpoint_uid=ep.uid)
        reason = txn["reason"]
        if txn.get("fallback"):
            self.cancel(txn, txn["fallback"])
            return True
        self.notice(txn, "ready", self.ctx.config.tr(f"PM session swapped ({reason}); taken over from the ledger.",
                                                     f"PM 会话已切换（原因：{reason}），已从台账接手。"))
        self.result(txn, state="ready", agent_pid=seat.get("agent_pid"))
        self.clear(txn)
        return True

    def reconcile(self):
        if not self.exists():
            return ""
        with file_lock(self.lock):
            return self.reconcile_locked()

    def reconcile_locked(self):
        if not self.exists():
            return ""
        reg = self.ctx.store.registration(self.slug) or {}
        txn = read(self.pending)
        seat = seat_snapshot(self.ctx, self.slug, reg)
        term = reg.get("terminal")
        now = self.ctx.clock.time()
        marker = read(self.marker)
        if txn.get("legacy"):
            return self.reconcile_legacy(reg, txn, seat, now)
        if not txn:
            if not self.marker.exists():
                return "rotation_identity_unverified" if self.pending.exists() else ""
            return self.reconcile_legacy(reg, marker, seat, now)
        info = (self.ctx.hc.get_raw(term) or {}) if term else {}
        if (not reg.get("archived") and reg.get("rotation_id") == txn["rotation_id"]
                and epoch(reg) == txn["epoch"] + 1):
            self.commit(reg, txn, seat)  # Replay the mailbox and notice after a crash at commit.
            return "changed"
        bound = self.check_registration(reg, txn)
        verified = bound and self.identity(reg, seat, info, txn.get("tui_session"))
        same_seat = not txn.get("seat_pid") or seat.get("pid") == txn["seat_pid"]
        outgoing = same_seat and seat.get("agent_pid") == txn["outgoing_pid"]
        successor = (verified and same_seat and not outgoing and not self.marker.exists()
                     and seat.get("kind") == txn["kind"]
                     and (txn.get("session_seq") is None or seat.get("session_seq") ==
                         txn.get("fallback_seq", txn["session_seq"] + 1)))
        if successor and not self._is_aborted(txn, seat):
            target = dict(reg, epoch=txn["epoch"] + 1, agent=txn["kind"])
            baseline = self.start_baseline(seat, info, txn.get("startup_observation"))
            if baseline and baseline != txn.get("startup_observation"):
                txn["startup_observation"] = baseline
                write(self.pending, txn)
            if self.ready(target, seat, info, baseline) and self.commit(reg, txn, seat):
                return "changed"
        previous_engine = verified and seat.get("kind") == txn["previous"]["agent"]
        replacement = (previous_engine and not outgoing and not successor
                       and seat.get("agent_pid") != txn.get("aborted_pid"))
        if replacement and not seat.get("foreground_host"):
            # A cached status.app cannot establish the identity of a replacement child.
            replacement = self.ctx.agents.kind_from_argv((info.get("foreground") or {}).get("argv") or []) == seat["kind"]
        reason = txn.get("failure")
        if not reason and (not fresh(self.pending, now, txn) or (marker and not fresh(self.marker, now, marker))):
            reason = "rotation deadline expired"
        awaiting_retirement = not txn.get("retiring") and (self.marker.exists() or outgoing)
        if not reason and (awaiting_retirement or replacement):
            if not osutil.pid_alive(txn.get("monitor_pid")):
                reason = "end-session monitor exited before handoff"
            elif txn.get("worker_pid") and not osutil.pid_alive(txn["worker_pid"]):
                reason = "end-session worker exited before handoff"
        if not reason and txn.get("retiring") and now - txn["retiring"] >= START_WAIT:
            reason = "successor did not become ready"
        if not reason:
            return "starting"
        if (reg and not bound and not reg.get("machine") and not reg.get("archived")
                and epoch(reg) > txn["epoch"] and self.identity(reg, seat, info)
                and seat.get("kind") == reg.get("agent") and self.ready(reg, seat, info)):
            self.cancel(txn, "registration superseded by a verified session")
            return "changed"
        if previous_engine and (outgoing or replacement):
            if not seat.get("foreground_host") and replacement:
                # The original engine has a different child now. Fence old hook/typist intents
                # and requeue its unconsumed envelopes just as for a seat-initiated fallback.
                txn = {k: v for k, v in txn.items() if k not in ("failure", "aborted", "aborted_pid")}
                txn.update(fallback=reason, kind=seat["kind"])
                write(self.pending, txn)
                if self.commit(reg, txn, seat):
                    return "changed"
            host_state = foreground_report(self.ctx, self.slug, reg, seat).get("state") if seat.get("foreground_host") else None
            if not seat.get("foreground_host") or host_state in ("ready", "working"):
                self.cancel(txn, reason)
                return "changed"
        # The registration is still the outgoing one. Withdraw its launch request even if hc is unavailable.
        # Keep the transaction for a later identity check before allowing a send.
        if marker.get("rotation_id") == txn["rotation_id"]:
            self.marker.unlink(missing_ok=True)
        if not txn.get("warned"):
            write(self.pending, dict(txn, failure=reason, warned=True))
            self.result(txn, state="unverified", reason=reason)
            self.notice(txn, "unverified", self.ctx.config.tr(
                f"PM rotation failed ({reason}). Waiting to verify the foreground before delivery.",
                f"PM 轮换失败（{reason}），等待核实前台后继续投递。"))
        return "rotation_identity_unverified"

    def legacy_exit(self, original, reason, exit_code=1):
        with file_lock(self.lock):
            if self.pending.exists() or not self.marker.exists() or read(self.marker) != original:
                return
            key = hashlib.sha256(self.marker.read_bytes()).hexdigest()[:32]
            txn = dict(original, rotation_id=key, legacy=True, failure=reason)
            write(self.pending, txn)
            self.marker.unlink(missing_ok=True)
            self.result(txn, exit_code=exit_code, reason=reason)
            self.reconcile_locked()

    def reconcile_legacy(self, reg, spec, seat, now):
        timely = not spec.get("failure") and fresh(self.marker, now, spec)
        prev = spec.get("previous") if isinstance(spec.get("previous"), dict) else {}
        term = prev.get("terminal")
        pid = seat.get("agent_pid")
        tui = reg.get("runtime") == "tui"
        if not tui and term and pid and not spec.get("legacy"):
            # A still-running old helper cannot observe a newer writer's cancellation fence.
            rows, _ = _process_table()
            signature = re.compile(r"(?:^|\s)end-session\s+" + re.escape(str(term))
                                   + r"\s+--repo\s+[\x22\x27]?" + re.escape(str(self.repo))
                                   + r"[\x22\x27]?\s+--agent-pid\s+" + str(pid) + r"(?:\s|$)")
            if not rows or any(signature.search(cmd) for _, _, cmd in rows.values()):
                if not timely:
                    txn = dict(spec, previous=prev, rotation_id=hashlib.sha256(json.dumps(spec).encode()).hexdigest()[:32])
                    self.notice(txn, "unverified", self.ctx.config.tr(
                        "Expired rotation: cannot confirm the old end-session helper has exited.",
                        "轮换已过期，尚未确认旧交接进程已退出。"))
                return "starting" if timely else "rotation_identity_unverified"
        elif timely:
            return "starting"
        key = spec.get("rotation_id") if spec.get("legacy") else ""
        if not key:
            try:
                key = hashlib.sha256(self.marker.read_bytes()).hexdigest()[:32]
            except FileNotFoundError:
                return ""
        txn = dict(spec, rotation_id=key, previous=prev)
        # Old writers have no transaction ID or source epoch. Match their exact previous-session
        # record and target binding under the registration lock.
        def matches(cur):
            if not cur or cur.get("runtime") != reg.get("runtime") or cur.get("runtime") not in ("hc", "tui"):
                return False
            bound_term = cur.get("pane") if tui else cur.get("terminal")
            if tui and (not cur.get("seat") or cur.get("session") != reg.get("session")
                        or cur.get("workspace") != reg.get("workspace")):
                return False
            ep = cur.get("endpoint") or {}
            if ep and (ep.get("runtime", cur["runtime"]) != cur["runtime"] or ep.get("machine")
                       or ep.get("terminal") != bound_term or ep.get("epoch") != epoch(cur)):
                return False
            saved = cur.get("previous") or {}
            return (prev.get("at") and saved.get("at") == prev["at"]
                    and prev.get("terminal") == saved.get("terminal") == bound_term
                    and prev.get("pane") == cur.get("pane") and cur.get("agent") == spec.get("kind")
                    and not cur.get("archived") and not cur.get("machine"))

        reason = spec.get("failure") or ("legacy end-session process exited" if timely else "legacy rotation deadline expired")
        if reg.get("rotation_rollback") == key:
            self.cancel(txn, reason)
            return "changed"
        info = (self.ctx.hc.get_raw(reg["terminal"]) or {}) if not tui and reg.get("terminal") else {}
        original_epoch = epoch(reg) - 1 if tui else epoch(reg)
        prior = dict(reg, agent=prev.get("agent"), epoch=original_epoch)
        def verified_original(current, current_seat):
            if current_seat.get("kind") != prev.get("agent") or not self.identity(current, current_seat, info):
                return False
            return not tui or (original_epoch > 0 and foreground_report(
                self.ctx, self.slug, prior, current_seat).get("state") == "ready")

        if not matches(reg) or not verified_original(reg, seat):
            self.notice(txn, "unverified", self.ctx.config.tr("Expired PM rotation: foreground identity unverified.",
                                                              "PM 轮换已过期，尚未核实前台身份。"))
            return "rotation_identity_unverified"

        def restore(cur):
            if not spec.get("legacy") and not self.owns_marker(txn):
                raise Refused("rotation launch request changed")
            if not matches(cur) or epoch(cur) != epoch(reg):
                raise Refused("target_version_changed")
            if tui:
                current_seat = seat_snapshot(self.ctx, self.slug, cur)
                if current_seat.get("agent_pid") != seat["agent_pid"] or not verified_original(cur, current_seat):
                    return None
            kind = prev["agent"]
            session = prev.get("agent_session") or cur.get("agent_session")
            if not isinstance(session, dict) or normalize_session_kind(session.get("kind")) != normalize_session_kind(kind):
                session = None
            if tui:
                # The old host accepts turns only at its own reported epoch and pane.
                endpoint = dict(cur.get("endpoint") or {}, runtime="tui", terminal=cur["pane"],
                                workspace=(cur.get("endpoint") or {}).get("workspace") or cur["session"],
                                agent_kind=kind, epoch=original_epoch, fg_pid=seat["agent_pid"],
                                session_id=(session or {}).get("id", ""))
            else:
                endpoint = parse_legacy_endpoint(f"hc:{cur['terminal']}", str(cur.get("workspace") or ""),
                    agent_kind=kind, epoch=original_epoch, fg_pid=seat["agent_pid"],
                    session_id=(session or {}).get("id", "")).to_dict()
            cur.update(agent=kind, epoch=original_epoch, endpoint=endpoint, agent_session=session, rotation_rollback=key)
            if session:
                cur["retired_sessions"] = [s for s in cur.get("retired_sessions", []) if s != session.get("id")]
            return cur

        restored = self.ctx.store.change_registration(self.slug, restore)
        if not restored or restored.get("rotation_rollback") != key:
            return "rotation_identity_unverified"
        self.cancel(txn, reason)
        return "changed"

    def fallback(self, spec, reason, seq):
        with file_lock(self.lock):
            txn = read(self.pending)
            if txn.get("rotation_id") != spec.get("rotation_id"):
                return False
            updated = {
                k: v for k, v in txn.items()
                if k not in ("failure", "aborted", "aborted_pid", "warned", "startup_observation")
            }
            updated.update(kind=txn["previous"]["agent"], fallback=reason, fallback_seq=seq)
            if updated.get("retiring"):
                updated["retiring"] = self.ctx.clock.time()
            write(self.pending, updated)
            self.result(updated, state="fallback", reason=reason)
            return True

    def start_retirement(self, txn, force):
        args = ["end-session", txn["previous"]["terminal"], "--repo", str(self.repo),
                "--agent-pid", str(txn["outgoing_pid"])]
        if force:
            args.append("--force")
        if self.ctx.env.get("HC_SCOPE"):
            address = start_hc_retirement(self.ctx, [*args, "--monitor", self.slug, txn["rotation_id"]])
            pid = terminal_root_pid(self.ctx, address)
            if pid is None:
                reason = "end-session monitor terminal could not start or be verified"
                self.cancel(txn, reason)
                raise Refused(reason)
            write(self.pending, dict(txn, monitor_pid=pid, monitor_terminal=address))
        else:
            env = dict(self.ctx.procs.env, PM_HOME=str(self.ctx.home.root), PM_ROTATION_ID=txn["rotation_id"],
                       PM_ROTATION_PROJECT=self.slug, PM_ROTATION_WORKER="0")
            proc = self.ctx.procs.spawn_pm(args, cwd=self.ctx.home.root, env=env)
            if proc is None:
                self.cancel(txn, "end-session could not start")
                raise Refused("end-session could not start")
            write(self.pending, dict(txn, monitor_pid=proc.pid))

    def record_worker_failure(self, rotation_id, exc):
        with file_lock(self.lock):
            current = read(self.pending)
            if current.get("rotation_id") == rotation_id and not current.get("failure"):
                reason = f"{type(exc).__name__}: {exc}"
                write(self.pending, dict(current, failure=reason))
                self.result(current, reason=reason)

    def monitor(self, rotation_id, args):
        """Outlive the submitting CLI and retain the actual wait status, including fatal signals."""
        env = dict(self.ctx.procs.env, PM_HOME=str(self.ctx.home.root), PM_ROTATION_ID=rotation_id,
                   PM_ROTATION_PROJECT=self.slug, PM_ROTATION_WORKER="1")
        with file_lock(self.lock):
            txn = read(self.pending)
            if txn.get("rotation_id") != rotation_id or txn.get("worker_pid"):
                return
            if txn.get("monitor_terminal"):
                if txn["monitor_terminal"] != self.ctx.hc_terminal or txn["monitor_pid"] not in (os.getpid(), os.getppid()):
                    return
                # A Python launcher can be the terminal root and the interpreter its direct child.
                txn = dict(txn, monitor_pid=os.getpid())
            elif txn.get("monitor_pid") != os.getpid():
                return
            proc = self.ctx.procs.spawn_pm(args, cwd=self.ctx.home.root, env=env)
            if proc is not None:
                write(self.pending, dict(txn, worker_pid=proc.pid))
        code = proc.wait() if proc else None
        with file_lock(self.lock):
            current = read(self.pending)
            reason = (current.get("failure") if current.get("rotation_id") == rotation_id else None)
            if not reason and code != 0:
                reason = f"end-session exited with code {code}" if proc else "end-session worker could not start"
            self.result(txn, exit_code=code, worker_pid=proc.pid if proc else None,
                        **({"reason": reason} if reason else {}))
            if current.get("rotation_id") == rotation_id:
                if reason:
                    write(self.pending, dict(current, failure=reason))
                self.reconcile_locked()

    def retire(self, rotation_id, background_work, timeout, force, poll):
        deadline = self.ctx.clock.time() + timeout
        quiet = unreadable = 0
        while True:
            with file_lock(self.lock):
                txn = read(self.pending)
                if txn.get("rotation_id") != rotation_id or txn.get("worker_pid") != os.getpid():
                    return
                reg = self.ctx.store.registration(self.slug) or {}
                seat = seat_snapshot(self.ctx, self.slug, reg)
                term = reg.get("terminal")
                info = (self.ctx.hc.get_raw(term) or {}) if term else {}
                pid = txn["outgoing_pid"]
                if not self.marker.exists() and seat.get("agent_pid") != pid and not txn.get("failure"):
                    return  # The seat already took the successor.
                verified = (seat.get("agent_pid") == pid and self.check_registration(reg, txn)
                            and self.identity(reg, seat, info, txn.get("tui_session"))
                            and seat.get("kind") == txn["previous"]["agent"]
                            and (not txn.get("seat_pid") or seat.get("pid") == txn["seat_pid"]))
                state = self.status(info)
                idle = self.reported_idle(info)
                if verified and seat.get("foreground_host"):
                    state = foreground_report(self.ctx, self.slug, reg, seat).get("state")
                    verified = state in ("working", "ready")
                    idle = state == "ready"
                unreadable = 0 if verified else unreadable + 1
                now = self.ctx.clock.time()
                marker = read(self.marker)
                if marker.get("rotation_id") != rotation_id and not txn.get("failure"):
                    raise Refused("rotation launch request changed")
                if txn.get("failure") or now >= deadline or not fresh(self.marker, now, marker) or unreadable >= 2:
                    reason = txn.get("failure") or ("outgoing foreground unreadable" if not verified
                                                    else "end-session deadline expired")
                    write(self.pending, dict(txn, failure=reason))
                    self.result(txn, reason=reason, observed={"state": info.get("state") or "unavailable",
                                "status": state, "reported": info.get("reported"), "seat_pid": seat.get("agent_pid"),
                                "foreground_pid": (info.get("foreground") or {}).get("pid")})
                    raise Refused(reason)
                work, services = split_jobs(() if force else background_work({"pid": pid}))
                busy = not verified or not idle or bool(work)
                quiet = 0 if busy else quiet + 1
                if verified and not force and quiet >= 2 and services:
                    # Only resident services are left: they never finish, so waiting out the deadline cannot help,
                    # and ending the session might take them down. Leave the PM in place and say what holds it.
                    reason = services_reason(self.ctx, services)
                    write(self.pending, dict(txn, failure=reason))
                    self.result(txn, reason=reason, services=services, observed={"state": info.get("state"),
                                "status": state, "seat_pid": seat.get("agent_pid")})
                    raise Refused(reason)
                if verified and (force or quiet >= 2):
                    def stop_if_current(current):
                        if not self.check_registration(current, txn):
                            raise Refused("registration changed before retirement")
                        live = seat_snapshot(self.ctx, self.slug, current)
                        if live.get("agent_pid") == pid and live.get("session_seq") == seat.get("session_seq"):
                            write(self.pending, dict(txn, retiring=now))
                            osutil.stop_pid_group(pid)
                        return None
                    self.ctx.store.change_registration(self.slug, stop_if_current)
                    return
            self.ctx.clock.sleep(poll)
