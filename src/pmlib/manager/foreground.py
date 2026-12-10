"""A host-owned inference request per turn. The model receives data, never an executable scheduling tool."""
from __future__ import annotations

from contextlib import ExitStack
import json
import os
import re
from pathlib import Path
import shutil
import sqlite3
import subprocess
import tempfile
import threading
import time

from ..events.deliver import Delivery
from ..agents.foreground_native import codex_identity, restricted_request
from ..agents.foreground import AGENT, POLICY, READ_ONLY, TURN_SECONDS, selected_policy, model_options, prepare
from ..errors import PmError, Refused, StoreError
from ..messaging.address import LogicalAddress
from ..messaging.envelope import Envelope, P4_BATCH, new_env_id
from ..messaging.principal import Principal
from ..osutil import engine_search_path, own_group, stop_group
from ..project.operations import Operations, allowed_target, explicit_switch, input_category, local_user_message, normalize, scoped_task, seat_snapshot, submitted_intent
from ..project.rotation import Rotation
from ..project.rotation_marker import read
from ..project.turn_state import TurnTracker
from ..store import registration_slug, write_atomic
from ..agents.sessions import claude_folder
from .foreground_channel import connected_channel
from .handover import handover_text


class TurnBudget:
    def __init__(self, seconds=TURN_SECONDS, clock=time.monotonic):
        self.clock = clock
        self.deadline = clock() + seconds
        self.queries = 0
        self.closed = False
        self.lock = threading.Lock()

    def remaining(self):
        left = self.deadline - self.clock()
        if left <= 0 or self.closed:
            raise Refused("foreground_turn_closed")
        return left

    def reserve(self, action):
        with self.lock:
            left = self.remaining()
            if action == "lookup" and self.queries < 2:
                self.queries += 1
                return min(left, 0.5)
            self.closed = True
            if action in ("submit", "ask", "reply"):
                return min(left, 0.45)
            raise Refused("foreground_tool_budget_exhausted")


def request_model(paths, options, env, prompt, timeout, *, engine="agy"):
    deadline = time.monotonic() + timeout
    _, profile, _ = paths
    # The native engine must not discover repository plugins or the user's global hooks/MCP servers.
    keys = ("PATH", "LANG", "LC_ALL", "TMPDIR", "TMP", "TEMP", "SystemRoot", "GEMINI_API_KEY",
            "AGY_CLI_AUTO_COMPACT_OVERRIDE", "GOOGLE_GEMINI_BASE_URL", "HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY", "SSL_CERT_FILE")
    native_env = {k: env[k] for k in keys if k in env}
    providers = {"claude": ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_BASE_URL"),
                 "codex": ("OPENAI_API_KEY", "OPENAI_BASE_URL"),
                 "pi": ("ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL", "OPENAI_API_KEY", "OPENAI_BASE_URL",
                        "GEMINI_API_KEY")}
    if engine != "agy":
        native_env.pop("GEMINI_API_KEY", None)
        native_env.update({k: env[k] for k in providers.get(engine, ()) if k in env})
    native_env.update(HOME=str(profile), USERPROFILE=str(profile), XDG_CONFIG_HOME=str(profile / ".config"))
    native_env["PATH"] = engine_search_path(env)
    return _native_request(paths, options, prompt, deadline, timeout, engine, native_env, env)


VERIFIED_VERSIONS = {"agy": b"1.5.21", "claude": b"2.1.333 (Claude Code)",
                     "pi": b"1.3.0", "codex": b"codex-cli 0.171.0"}


def verified_engine(engine, work, env, timeout):
    if engine not in VERIFIED_VERSIONS:
        raise Refused("restricted_engine_version_unverified")
    binary = shutil.which(engine, path=env["PATH"])
    if not binary:
        raise Refused("restricted_engine_missing")
    try:
        version = subprocess.run([binary, "--version"], cwd=work, env=env, stdin=subprocess.DEVNULL,
                                 capture_output=True, timeout=timeout)
    except OSError as exc:
        raise Refused("restricted_engine_missing") from exc
    if version.returncode:
        raise Refused("restricted_engine_probe_failed")
    if version.stdout.strip() != VERIFIED_VERSIONS[engine]:
        raise Refused("restricted_engine_version_unverified")
    return binary


def codex_completed_model(diagnostics):
    """Read the serving model from the final Responses completion received by this CLI process."""
    model = ""
    for line in diagnostics.splitlines():
        match = re.match(rb"^\S+ TRACE codex_api::sse::responses: SSE event: (.+)$", line)
        if not match:
            continue
        try:
            event = json.loads(match[1])
        except ValueError:
            continue
        if not isinstance(event, dict) or event.get("type") != "response.completed":
            continue
        response = event.get("response") or {}
        value = response.get("model") if isinstance(response, dict) and response.get("status") == "completed" else None
        model = value if isinstance(value, str) and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._:/-]{0,127}", value) else ""
    return model


def _native_request(paths, options, prompt, deadline, timeout, engine, native_env, source_env):
    work, profile, settings = paths
    binary = verified_engine(engine, work, native_env, timeout)
    codex_profile = options[options.index("--codex-profile") + 1] if "--codex-profile" in options else None
    custom_provider = engine == "codex" and codex_identity(profile, source_env, native_env, codex_profile)
    if engine == "agy":
        argv = [binary, *options, "--agent", AGENT, "--settings", str(settings), "--disable-slash-commands",
                "--output-format", "stream-json", "--print-timeout", f"{timeout:.3f}s", "-p", prompt]
    else:
        argv = restricted_request(engine, paths, options, native_env, prompt, max(0, deadline - time.monotonic()),
                                  custom_provider=custom_provider, binary=binary)
    # The hook counts attempts in a directory unique to this inference. A delayed hook cannot close the next one.
    with tempfile.TemporaryDirectory(dir=work.parent) as counter:
        native_env["PM_NATIVE_ATTEMPTS"] = counter
        if engine == "codex":
            native_env["RUST_LOG"] = "codex_api::sse::responses=trace"
        proc = subprocess.Popen(argv, cwd=work, env=native_env, stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE if engine == "codex" else subprocess.DEVNULL,
                                **own_group())
        try:
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise Refused("foreground_deadline")
                if (Path(counter) / "stop").exists():
                    raise Refused("foreground_tool_budget_exhausted")
                try:
                    out, diagnostics = proc.communicate(timeout=min(0.05, remaining))
                    break
                except subprocess.TimeoutExpired:
                    continue
        finally:
            stop_group(proc)
            if proc.stdout is not None:
                proc.stdout.close()
            if proc.stderr is not None:
                proc.stderr.close()
        if (Path(counter) / "stop").exists():
            raise Refused("foreground_tool_budget_exhausted")
    if proc.returncode:
        if engine == "claude":
            for line in out.splitlines():
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if isinstance(event, dict) and event.get("error") == "authentication_failed":
                    raise Refused("restricted_engine_auth_failed")
        raise Refused("restricted_engine_unavailable")
    session = model = ""
    response = None
    completed = False
    for line in out.splitlines():
        event = json.loads(line)
        if engine == "claude":
            if event.get("type") == "system" and event.get("subtype") == "init":
                if event.get("tools") != [] or event.get("mcp_servers") != []:
                    raise Refused("restricted_tool_table_changed")
                session, model = event.get("session_id"), event.get("model")
                if "--resume" in options and session != options[options.index("--resume") + 1]:
                    raise Refused("resume_session_mismatch")
            elif event.get("type") == "result" and session and event.get("session_id") == session and not event.get("is_error"):
                response = event.get("result")
        elif engine == "pi":
            if event.get("type") == "agent_end":
                last = (event.get("messages") or [{}])[-1]
                if last.get("role") == "assistant" and last.get("stopReason") in ("stop", "length"):
                    model = last.get("model")
                    response = "".join(p["text"] for p in last.get("content", []) if p.get("type") == "text")
        elif engine == "codex":
            if event.get("type") == "turn.completed":
                completed = True
            if event.get("type") == "item.completed" and (event.get("item") or {}).get("type") == "agent_message":
                response = event["item"].get("text")
        elif event.get("event") == "init":
            init = event.get("init") or {}
            if session or init.get("agent") != AGENT:
                raise Refused("invalid_engine_session")
            session = event.get("conversation_id")
            model = init.get("model")
        elif event.get("event") == "result":
            result = event.get("result") or {}
            if not session or result.get("conversation_id") != session or result.get("status") != "SUCCESS":
                raise Refused("invalid_engine_session")
            response = result.get("response")
    if engine == "codex":
        if not completed:
            raise Refused("invalid_engine_session")
        model = codex_completed_model(diagnostics)
    if not isinstance(response, str) or len(response) > 8192:
        raise Refused("invalid_engine_response")
    try:
        action = json.loads(response)
    except ValueError:
        action = None
    return (action if isinstance(action, dict) else {"action": "reply", "text": response},
            model if isinstance(model, str) else "")


def foreground_error_text(reason, kind, tr):
    messages = {
        "restricted_engine_missing": ("The CLI was not found. Check its installation and the service PATH.",
                                      "找不到引擎命令，请检查安装位置和服务的 PATH。"),
        "restricted_engine_probe_failed": ("The version check failed. Check the CLI and its runtime.",
                                           "版本检查失败，请检查引擎及其运行时是否已安装。"),
        "restricted_engine_version_unverified": ("This engine version has not been verified for restricted mode.",
                                                 "此引擎版本尚未通过受限模式验证。"),
        "restricted_engine_auth_failed": ("Authentication failed. Check the credentials available to the PM service.",
                                          "认证失败，请检查 PM 服务可用的模型凭据。"),
        "restricted_engine_unavailable": ("The model request failed. Check the service credentials, model and connection.",
                                          "模型请求失败，请检查服务凭据、所选模型和网络连接。"),
        "scope_denied": ("This request is outside the authorized scope.", "请求超出当前授权范围。"),
        "foreground_lookup_only": ("This seat currently accepts only operation lookups.", "当前席位只接受操作状态查询。"),
        "foreground_deadline": ("The request timed out. Try again.", "请求超时，请重试。"),
        "foreground_turn_closed": ("The request timed out. Try again.", "请求超时，请重试。"),
    }
    message = messages.get(reason)
    if not message and re.fullmatch(r"[a-z][a-z0-9_]+", reason):
        message = ("The request could not complete under the current policy. Check the request and restricted settings.",
                   "当前策略下无法完成请求，请检查请求内容和受限模式设置。")
    if not message:
        return reason
    return tr(f"Restricted PM ({kind}): {message[0]}", f"受限 PM（{kind}）：{message[1]}")


class ForegroundSeat:
    def __init__(self, ctx, slug, epoch, infer):
        self.ctx = ctx
        self.slug = slug
        self.epoch = epoch
        self.infer = infer
        self.policy = selected_policy(ctx.home)
        self.terminal = ctx.hc_terminal or ctx.pane
        self.session = ctx.caller.herdr_session() if not ctx.hc_terminal and ctx.pane else ""
        self.kind = (ctx.store.registration(slug) or {}).get("agent")
        self.on_state = lambda state: None
        self.on_reply = None
        self.queue = Operations(ctx, slug)
        self.tracker = TurnTracker(ctx, slug, slug=slug)
        self.mailbox = self.tracker.pm_mailbox

    def current(self, reg):
        if (not reg or reg.get("archived") or reg.get("machine") or reg.get("agent") != self.kind
                or not self.terminal or int(reg.get("epoch") or 1) != self.epoch):
            return False
        if self.ctx.hc_terminal:
            return reg.get("runtime") == "hc" and reg.get("terminal") == self.terminal
        return (reg.get("pane") == self.terminal and reg.get("runtime") != "hc"
                and reg.get("workspace") == self.ctx.workspace
                and bool(reg.get("session")) and reg["session"] == self.session)

    def _pending_passive_piggyback(self):
        """Return `(delivery, start, end, text)` when only passive confirmations are pending in `conversation.jsonl`."""
        reg = self.ctx.store.registration(self.slug) or {}
        delivery = Delivery(self.ctx, reg.get("repo") or self.slug, slug=self.slug)
        start, end, pending = delivery.pending_batch(settle=False)
        if not pending or delivery.is_received(start, end):
            return None
        policy = delivery.delivery_policy()
        urgent, coalesced, passive = delivery.classify_items(pending, policy=policy)
        if urgent or coalesced or not passive:
            return None
        pb_text = delivery.batch_text(start, end, pending, include_git_state=False, policy=policy)
        if not pb_text:
            return None
        return delivery, start, end, pb_text

    def handle(self, item, budget=None, *, passive_ack=None):
        env = item.envelope
        if (env.project != self.slug or env.recipient != LogicalAddress.pm(self.slug)
                or not self.current(self.ctx.store.registration(self.slug))):
            raise Refused("scope_denied")
        budget = budget or TurnBudget()
        message = env.body.get("msg_id") or env.env_id
        text = env.body.get("text") or ""
        user = local_user_message(env, self.slug, message)
        try:
            explicit = json.loads(text) if user else None
        except ValueError:
            explicit = None
        if explicit is None and user:
            explicit = explicit_switch(text, self.slug)
        action = explicit if isinstance(explicit, dict) and "action" in explicit else None
        if action is not None and action.get("action") not in ("submit", "lookup", "ask"):
            raise Refused("invalid_action")
        if self.policy == READ_ONLY and (not action or action.get("action") != "lookup"):
            raise Refused("foreground_lookup_only")
        authorized = submitted_intent(action, message) if action is not None and action["action"] == "submit" else None
        direct_lookup = action is not None and action["action"] == "lookup"
        history = []
        passive_bundle = None
        if action is None:
            history = [dict(role=r["type"], text=str(r.get("text") or "")[:1000])
                       for r in self.ctx.store.events(self.slug, limit=12)["events"]
                       if r.get("type") in ("pm", "user") and r.get("msg_id") != message]
            if env.kind in ("chat.user", "event.timer", "event.approval"):
                passive_bundle = self._pending_passive_piggyback()
        observations = []
        passive_delivered = False
        while True:
            if action is None:
                payload = {"project": self.slug, "history": history, "message": text,
                           "observations": observations, "question": env.body.get("question", "")}
                if passive_bundle is not None:
                    payload["passive_updates"] = passive_bundle[3]
                prompt = ("Return JSON. Reply with action=reply and text. To read a local operation use "
                          "action=lookup and operation_id. For an explicit model switch use action=submit, "
                          "operation=pm.set_agent, target={machine,project}, desired={agent_kind, optional model}. "
                          "Other submit operations are worker.dispatch (title and brief, or existing task_id; optional profile), "
                          "worker.send (task_id, text), worker.review and worker.approve (task_id), and "
                          "operation.cancel (operation_id). Put these fields in desired. For a missing choice "
                          "use action=ask with question and optional options (strings), recommend (boolean). "
                          "Discussion does not authorize a change. Conversation data follows.\n"
                          + json.dumps(payload, ensure_ascii=False))
                action = self.infer(prompt, budget.remaining())
                if passive_bundle is not None and not passive_delivered:
                    passive_delivered = True
                    if passive_ack is not None:
                        passive_ack.append(passive_bundle[:3])
                    else:
                        passive_bundle[0].ack_delivery(passive_bundle[1], passive_bundle[2])
            if not isinstance(action, dict):
                raise Refused("invalid_action")
            verb = action.get("action")
            if verb == "lookup":
                if not user or set(action) != {"action", "operation_id"}:
                    raise Refused("scope_denied")
                timeout = budget.reserve(verb)
                observed = {}
                def lookup(reg):
                    if not self.current(reg):
                        raise Refused("scope_denied")
                    observed.update(self.queue.lookup(action["operation_id"], min(timeout, budget.remaining())))
                self.ctx.store.change_registration(self.slug, lookup, timeout=timeout)
                if direct_lookup:
                    return {"text": json.dumps(observed, ensure_ascii=False)}
                observations.append(observed)
                action = None
                continue
            timeout = budget.reserve(verb)
            if verb == "reply":
                if not isinstance(action.get("text"), str):
                    raise Refused("invalid_reply")
                return {"text": action["text"][:8192]}
            if not user:
                raise Refused("scope_denied")
            if verb == "ask":
                fields = dict(action)
                fields.pop("action")
                if fields.pop("source_message_id", message) != message:
                    raise Refused("invalid_source")
                authorized = normalize({"operation": "question", "target": {"machine": "local", "project": self.slug},
                                        "desired": fields})
            if authorized is None:
                proposed = submitted_intent(action, message)
                return {"text": self.ctx.config.tr("Confirm the action by sending ", "确认执行请发送 ")
                        + json.dumps({"action": "submit", **proposed}, ensure_ascii=False)}
            receipt = {}
            def admit(reg):
                if not self.current(reg) or not allowed_target(reg, self.slug, authorized["target"]):
                    raise Refused("scope_denied")
                scoped_task(self.ctx, authorized)
                floor = self.ctx.home.project(self.slug).conversation
                left = budget.deadline - time.monotonic()
                if left <= 0:
                    raise Refused("foreground_deadline")
                receipt.update(self.queue.accept(message, 0, authorized, floor.stat().st_size if floor.exists() else 0,
                                                 timeout=min(timeout, left), seat_epoch=self.epoch))
                return None
            # A rotation cannot replace the endpoint between authorization and the durable insert.
            self.ctx.store.change_registration(self.slug, admit, timeout=timeout)
            return receipt

    def next(self):
        reg = self.ctx.store.registration(self.slug) or {}
        if not self.current(reg):
            return False
        rotation = Rotation(self.ctx, self.slug, reg.get("repo") or self.slug)
        if rotation.reconcile():
            return False
        items = self.mailbox.active_items(("accepted", "typed", "consumed"))
        items = [i for i in items if i.envelope.kind in ("chat.user", "event.batch", "chat.message", "event.notify", "event.timer", "event.approval", "chat.agent", "cmd.send")]
        if not items:
            return False
        item = min(items, key=lambda i: (i.envelope.priority, i.seq))
        env = item.envelope
        if (env.kind == "cmd.send" and env.cause.get("kind") == "seat_opening_prompt"
                and item.endpoint_epoch != self.epoch):
            self.mailbox.transition(env.env_id, "superseded")
            return True
        self.policy = selected_policy(self.ctx.home)
        budget = TurnBudget()
        message_id = env.body.get("msg_id") if env.kind == "chat.user" else None
        seq = None
        def begin(reg):
            nonlocal seq
            if self.current(reg):
                self.on_state("working")
                self.mailbox.transition(env.env_id, "consumed", bound_turn_id=env.env_id)
                if message_id:
                    self.queue.record_ingress(message_id, self.kind, input_category(env.body["text"], self.slug),
                                              env.created_ms)
                    self.queue.mark_message(message_id, "consumed")
                seq = self.tracker.begin_turn(terminal=self.terminal, agent_kind=self.kind,
                                              cause="user" if env.kind == "chat.user" else "deliver",
                                              msg_ids=[env.body["msg_id"]] if env.body.get("msg_id") else [],
                                              session_id=f"foreground-{self.epoch}", from_hook=True)
        self.ctx.store.change_registration(self.slug, begin, timeout=0.45)
        if seq is None:
            return False
        passive_ack = []
        try:
            result = self.handle(item, budget, passive_ack=passive_ack)
        except (PmError, OSError, subprocess.TimeoutExpired, sqlite3.Error, ValueError) as exc:
            if isinstance(exc, subprocess.TimeoutExpired):
                reason = "foreground_deadline"
            elif isinstance(exc, (OSError, sqlite3.Error)):
                reason = "store_unavailable"
            else:
                reason = str(exc) if isinstance(exc, PmError) else "invalid_engine_response"
            result = {"text": foreground_error_text(reason, self.kind, self.ctx.config.tr), "error": reason}
        def finish(reg):
            if not self.current(reg):
                return None
            if result.get("state") == "accepted":
                row = self.queue.row(result["operation_id"])
                self.queue.publish(row, receipt=json.loads(row["intent"])["operation"] != "question")
            else:
                event = {"type": "pm", "at": self.ctx.clock.now_sec(), "msg_id": env.body.get("msg_id"),
                         "event_key": f"foreground/{env.env_id}", "text": result.get("text") or json.dumps(result)}
                if env.kind == "event.batch":
                    event.update(after="deliver", batch=[env.body.get("start"), env.body.get("end")])
                self.ctx.store.append_event(self.slug, event, dedup_since=item.meta.get("event_floor", 0), timeout=0.45)
                if message_id:
                    self.queue.mark_message(message_id, "t2")
            if not result.get("error"):
                for delivery, pb_start, pb_end in passive_ack:
                    delivery.ack_delivery(pb_start, pb_end)
            self.mailbox.transition(env.env_id, "answered")
            self.tracker.end_turn(expected_seq=seq, has_reply=True)
            self.on_state("ready")
            if message_id:
                reason = result.get("error")
                outcome = "timeout" if reason in ("foreground_deadline", "foreground_turn_closed") else "error" if reason else "ok"
                self.queue.mark_message(message_id, "t3", outcome=outcome)
            return None

        self.ctx.store.change_registration(self.slug, finish, timeout=0.45)
        if self.on_reply and env.cause.get("kind") == "discord_channel":
            self.on_reply(env, result)
        return True


def run_seat(ctx, slug, options):
    terminal = ctx.hc_terminal or ctx.pane
    if not terminal:
        raise Refused("restricted_seat_identity_unavailable")
    kind = options[1] if options[:1] == ["--engine"] and len(options) > 1 else "agy"
    engine = "agy" if kind == "antigravity" else kind
    # The terminal is created just before its registration and seat PID are published.
    deadline = time.monotonic() + 30
    while True:
        reg = ctx.store.registration(slug) or {}
        rotation = Rotation(ctx, registration_slug(reg, slug), reg.get("repo") or slug)
        reg = rotation.candidate_registration(reg, ctx.pane) or reg
        if ctx.hc_terminal and reg.get("terminal") != ctx.hc_terminal:
            candidates = [r for r in ctx.store.registrations() if r.get("terminal") == ctx.hc_terminal
                          and r.get("runtime") == "hc" and not r.get("archived")]
            reg = candidates[0] if len(candidates) == 1 else {}
        live = seat_snapshot(ctx, slug, reg)
        rotation = Rotation(ctx, registration_slug(reg, slug), reg.get("repo") or slug)
        pending = read(rotation.pending)
        if (pending and not pending.get("legacy") and rotation.check_registration(reg, pending) and not rotation.marker.exists()
                and pending["kind"] == live.get("kind") == kind and live.get("agent_pid") == os.getpid()
                and pending["outgoing_pid"] != os.getpid()):
            reg = dict(reg, agent=kind, epoch=pending["epoch"] + 1)
        if ((reg.get("terminal") if ctx.hc_terminal else reg.get("pane")) == terminal and reg.get("agent") == kind
                and live.get("terminal") == terminal and live.get("agent_pid") == os.getpid()
                and live.get("foreground_host")):
            break
        if time.monotonic() >= deadline:
            raise Refused("restricted_seat_identity_unavailable")
        time.sleep(0.05)
    slug = registration_slug(reg, slug)
    queue = Operations(ctx, slug)
    with ExitStack() as resources:
        return serve_registered_seat(ctx, slug, reg, kind, engine, queue, options, resources)


def serve_registered_seat(ctx, slug, reg, kind, engine, queue, options, resources):
    def option(name):
        if name not in options:
            return None
        index = options.index(name)
        if index + 1 == len(options) or not options[index + 1] or options[index + 1].startswith("--"):
            raise Refused("invalid_foreground_option")
        return options[index + 1]

    resume, channel = option("--resume"), option("--discord-channel")
    codex_profile = option("--codex-profile")
    options = model_options(options)
    if engine == "codex" and codex_profile:
        options += ["--codex-profile", codex_profile]
    if engine == "agy":
        paths = prepare(queue.root / POLICY, api_key=bool(ctx.env.get("GEMINI_API_KEY")))
    if resume:
        if engine != "claude" or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", resume):
            raise Refused("invalid_resume_session")
        project_dir = ctx.agents.claude_projects / claude_folder(Path(reg.get("repo") or queue.root).resolve())
        transcript = project_dir / (resume + ".jsonl")
        if project_dir.is_symlink() or not transcript.is_file() or transcript.is_symlink():
            raise Refused("resume_session_not_found_in_project")
        root = Path(resources.enter_context(tempfile.TemporaryDirectory(dir=queue.root)))
        work, profile = root / "work", root / "profile"
        work.mkdir()
        private = profile / "projects" / claude_folder(work.resolve()) / transcript.name
        private.parent.mkdir(parents=True)
        shutil.copyfile(transcript, private)
        paths = (work, profile, root / "settings.json")
        options.extend(["--resume", resume])
    epoch = int(reg.get("epoch") or 1)
    attempted = verified = False
    effective_model = ""

    def infer(prompt, timeout):
        nonlocal attempted, verified, effective_model
        attempted, verified, effective_model = True, False, ""
        if engine == "agy":
            response, effective_model = request_model(paths, options, ctx.env, prompt, timeout)
        elif resume:
            response, effective_model = request_model(paths, options, ctx.env, prompt, timeout, engine=engine)
        else:
            with tempfile.TemporaryDirectory(dir=queue.root) as tmp:
                root = Path(tmp)
                work, profile = root / "work", root / "profile"
                work.mkdir()
                profile.mkdir()
                response, effective_model = request_model((work, profile, root / "settings.json"),
                    options, ctx.env, prompt, timeout, engine=engine)
        verified = True
        return response

    seat = ForegroundSeat(ctx, slug, epoch, infer)

    def report_state(state):
        status = {"pid": os.getpid(), "epoch": epoch, "state": state, "policy": seat.policy,
                  "agent_kind": kind, "inference_verified": verified, "inference_failed": attempted and not verified,
                  "effective_model": effective_model}
        write_atomic(queue.root / "foreground-ready.json", json.dumps(status).encode())
    seat.kind = kind
    rotation = Rotation(ctx, slug, reg.get("repo") or slug)
    resources.enter_context(connected_channel(seat, channel, reg.get("repo") or str(queue.root)))
    if rotation.candidate_registration(ctx.store.registration(slug) or {}, ctx.pane):
        report_state("ready")
        deadline = time.monotonic() + 60
        while rotation.candidate.exists() and not seat.current(ctx.store.registration(slug)):
            if time.monotonic() >= deadline:
                raise Refused("restricted_seat_identity_unavailable")
            time.sleep(0.05)
    if rotation.pending.exists() and not seat.current(ctx.store.registration(slug)):
        report_state("ready")
        rotation.reconcile()
    if not seat.current(ctx.store.registration(slug)):
        raise Refused("restricted_seat_identity_unavailable")
    opening = ctx.env.get("PM_FOREGROUND_OPENING")
    if opening:
        now_ms = int(ctx.clock.time() * 1000)
        snapshot = handover_text(reg.get("repo") or str(queue.root), ctx=ctx)
        envelope = Envelope(env_id=new_env_id(now_ms), idempotency_key=f"seat-opening:{slug}:{epoch}",
                            schema_version=1, created_ms=now_ms, kind="cmd.send", sender=Principal.supervisor(slug),
                            recipient=LogicalAddress.pm(slug), project=slug, cause={"kind": "seat_opening_prompt"},
                            priority=P4_BATCH, body={"text": opening + "\n\n" + snapshot[:8192]}, require_reply=True)
        seat.mailbox.enqueue(envelope, endpoint_epoch=epoch)
    seat.on_state = report_state
    report_state("ready")
    if not ctx.hc_terminal:
        Delivery(ctx, reg.get("repo") or slug, slug=slug).ensure_running()
    while seat.current(ctx.store.registration(slug)):
        try:
            handled = seat.next()
        except (OSError, sqlite3.OperationalError, StoreError):
            handled = False  # The envelope and any accepted operation survive temporary storage contention.
        if not handled:
            time.sleep(0.15)
