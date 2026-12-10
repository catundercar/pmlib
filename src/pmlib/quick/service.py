"""`QuickSessions(ctx)`: Layer 3 service for independent No Workspace / Quick Agents."""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
from pathlib import Path
import shutil
from typing import Any, Iterable, Mapping, Sequence

from ..agents.base import agent_kinds, build_agent_kind, launch_wrap
from ..agents.profiles import WorkerSpec, fable_fallback, resolve_worker_spec
from ..agents.sessions import QUESTION_TOOLS, claude_folder, first_cwd, pi_folder, pm_sessions, sessions_reader
from ..context import Context
from ..errors import NotFound, Refused
from ..home import QuickSessionFiles
from ..manager.service import ManagerSessions
from ..messaging.address import LogicalAddress
from ..messaging.principal import Principal
from ..messaging.transports.remote_hc import RemoteHcTransport
from ..messaging.typist import interrupt_endpoint
from ..osutil import clip
from ..project.conversation import Conversation
from ..store import file_lock
from ..terminals.screen import known_prompt_action
from ..workers.lifecycle import term_status
from ..workers.send import (
    deliver_failure_reason,
    deliver_now_for,
    is_trusted_dir,
    queue_send_for,
    send_ready_later_for,
    send_when_ready_for,
    terminal_envelope,
    worker_endpoint,
)
from ..workers.sessions import _agy_read_summary_workspaces, _codex_read_meta_head
from .store import (
    ARCHIVED_STATE_LIMIT,
    DEFAULT_IDLE_TTL_HOURS,
    change_session,
    copy_attachments,
    count_scratch_files,
    derive_title,
    find_prompt_by_msg_id,
    find_session_by_msg_id,
    list_scratch_files,
    load_all_sessions,
    new_quick_id,
    read_prompts,
    read_scratch_file,
    read_session,
    validate_msg_id,
    validate_rel_path,
    valid_quick_id,
    write_session,
    append_prompt,
)

_QUICK_SPEC_KEYS = ("profile", "kind", "model", "effort", "advisor")
_QUICK_CREATE_LOCK_TIMEOUT = 90.0
_QUICK_SEND_LOCK_TIMEOUT = 90.0
_REMOTE_LIST_FILES_PY = (
    "import json,os,sys;"
    "root=sys.argv[1];limit=int(sys.argv[2]);"
    "skip={'__pycache__','.git','.venv','node_modules'};"
    "rows=[];"
    "\nif os.path.isdir(root):\n"
    " for r,ds,fs in os.walk(root,followlinks=False):\n"
    "  ds[:]=[d for d in sorted(ds) if not d.startswith('.') and d not in skip]\n"
    "  for f in sorted(fs):\n"
    "   if f.startswith('.') or f in skip: continue\n"
    "   p=os.path.join(r,f)\n"
    "   if os.path.islink(p) or not os.path.isfile(p): continue\n"
    "   st=os.stat(p);rows.append({'path':os.path.relpath(p,root).replace(os.sep,'/'),'size':int(st.st_size),'mtime_ms':int(st.st_mtime*1000)})\n"
    "   if len(rows)>=limit: break\n"
    "  if len(rows)>=limit: break\n"
    "print(json.dumps(rows))"
)


def _norm_path(raw: str | Path | None) -> str:
    if not raw:
        return ""
    try:
        return str(Path(raw).resolve())
    except OSError:
        return str(raw).strip().rstrip("/") or "/"


def _cwd_variants(cwd: str) -> list[str]:
    out: list[str] = []
    raw = str(cwd or "").strip()
    if raw:
        out.append(raw)
        norm = _norm_path(raw)
        if norm and norm not in out:
            out.append(norm)
    return out


def _pi_meta_head(path: Path) -> tuple[str, str]:
    if pm_sessions is not None and hasattr(pm_sessions, "pi_read_meta_head"):
        return pm_sessions.pi_read_meta_head(path)
    try:
        with open(path, "rb") as f:
            head = f.read(16 << 10).decode("utf-8", "replace")
    except OSError:
        return "", ""
    for line in head.split("\n")[:16]:
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and row.get("type") == "session":
            return str(row.get("id") or ""), str(row.get("cwd") or "")
    return "", ""


def _pi_sid_from_path(path: Path) -> str:
    stem = path.stem
    if "_" in stem:
        tail = stem.rsplit("_", 1)[1]
        if tail:
            return tail
    return stem


def _existing_file(raw: str) -> Path | None:
    if not raw or "\x00" in raw:
        return None
    try:
        p = Path(raw)
        return p if p.is_file() else None
    except OSError:
        return None


def _infer_kind_from_path(path: str) -> str:
    norm = str(path or "").replace("\\", "/")
    if "/antigravity-cli/" in norm:
        return "agy"
    if "/.codex/" in norm:
        return "codex"
    if "/.pi/" in norm:
        return "pi"
    if "/.claude/" in norm:
        return "claude"
    return ""


def _session_dict_from(val: Any) -> dict[str, Any] | None:
    if isinstance(val, Mapping) and val.get("id"):
        out: dict[str, Any] = {"id": str(val["id"])}
        if val.get("kind"):
            out["kind"] = str(val["kind"])
        if val.get("path"):
            out["path"] = str(val["path"])
        return out
    return None


def _session_id_of(val: Any) -> str:
    if isinstance(val, str):
        return val.strip()
    if isinstance(val, Mapping):
        return str(val.get("id") or "").strip()
    return ""


class QuickSessions:
    """Layer 3 service owning independent No Workspace / Quick Agent sessions."""

    def __init__(self, ctx: Context) -> None:
        self.ctx = ctx

    def _tr(self, en: str, zh: str) -> str:
        return self.ctx.config.tr(en, zh) if self.ctx.config is not None else en

    def _load(self, qid: str) -> tuple[QuickSessionFiles, dict[str, Any]]:
        if not valid_quick_id(qid):
            raise NotFound(self._tr(f"invalid quick session id: {qid}", f"无效的无工作区会话 ID：{qid}"))
        qf = self.ctx.home.quick_session(qid)
        rec = read_session(qf)
        if rec is None:
            raise NotFound(self._tr(f"no quick session {qid}", f"找不到无工作区会话 {qid}"))
        rec.setdefault("id", qid)
        return qf, rec

    def _resolve_spec(
        self,
        *,
        profile: str = "",
        kind: str = "",
        model: str = "",
        effort: str = "",
        advisor: str = "",
    ) -> WorkerSpec:
        raw_cfg = self.ctx.config.read() if self.ctx.config is not None else {}
        cfg = dict(raw_cfg) if isinstance(raw_cfg, Mapping) else {}
        quick_cfg = cfg.get("quick") if isinstance(cfg.get("quick"), Mapping) else {}
        quick_agent_cfg = {k: quick_cfg[k] for k in _QUICK_SPEC_KEYS if quick_cfg.get(k)}
        role = "worker"
        if quick_agent_cfg:
            cfg["quick"] = quick_agent_cfg
            role = "quick"
        given = WorkerSpec(
            profile=str(profile or "").strip(),
            kind=str(kind or "").strip(),
            model=str(model or "").strip(),
            effort=str(effort or "").strip(),
            advisor=str(advisor or "").strip(),
        )
        return resolve_worker_spec(given, role=role, cfg=cfg, tr_fn=self._tr)

    def _agent_kind_obj(self, kind: str) -> Any:
        cfg = self.ctx.config.read() if self.ctx.config is not None else {}
        return build_agent_kind(kind, agent_kinds(cfg).get(kind))

    def _guidance_text(self, work_dir: str) -> str:
        cmd = self.ctx.procs.pm_command()
        return self._tr(
            f"[No Workspace Sandbox] You are running in an isolated empty sandbox directory: {work_dir}\n"
            "- Write any scripts, data files, or reports inside this sandbox directory.\n"
            "- Do not modify existing code repositories or system configuration unless the user explicitly names the path and asks you to.\n"
            f"- Check personal preferences with `{cmd} recall` if needed; use your native question tool (`AskUserQuestion` / `ask_question` / `request_user_input`) when the user needs to choose.",
            f"【无工作区沙箱】你当前运行在独立空沙箱目录：{work_dir}\n"
            "- 生成的脚本、临时数据与报告请直接写在该沙箱目录内。\n"
            "- 未经用户明确指定路径并要求，不要修改现有代码仓库或系统级配置。\n"
            f"- 需要查用户个人偏好记忆时可运行 `{cmd} recall`；需要用户拍板做选择时直接调用原生提问工具（`AskUserQuestion` / `ask_question` / `request_user_input`）。",
        )

    def _format_user_prompt(
        self,
        text: str,
        *,
        attachments: Sequence[Mapping[str, Any]] = (),
        question: str = "",
        inline_guidance: str = "",
    ) -> str:
        parts: list[str] = []
        if inline_guidance:
            parts.append(inline_guidance)
        if question:
            parts.append(self._tr(f"[Question answered: {question}]", f"【已答复问题：{question}】"))
        parts.append(text.strip())
        if attachments:
            att_lines = "\n".join(f"- {a.get('path') or a.get('name')}" for a in attachments)
            parts.append(self._tr(f"[Attachments]\n{att_lines}", f"【附件】\n{att_lines}"))
        return "\n\n".join(p for p in parts if p)

    def _build_start_argv(
        self,
        spec: WorkerSpec,
        *,
        guidance: str = "",
        prompt_text: str | None = None,
    ) -> list[str]:
        agent = self._agent_kind_obj(spec.kind)
        argv = agent.start_argv(spec.model, spec.effort, advisor=spec.advisor, fallback=spec.fallback)
        if spec.kind == "claude" and guidance:
            argv += ["--append-system-prompt", guidance]
        if prompt_text and agent.takes_prompt:
            if spec.kind == "claude":
                argv += ["--", prompt_text]
            else:
                argv.append(prompt_text)
        return argv

    def _build_resume_argv(self, spec: WorkerSpec, sess_kind: str, sid: str) -> list[str] | None:
        cfg = self.ctx.config.read() if self.ctx.config is not None else {}
        agent = build_agent_kind(sess_kind, agent_kinds(cfg).get(sess_kind))
        same_kind = sess_kind == spec.kind
        model = spec.model if same_kind else ""
        effort = spec.effort if same_kind else ""
        advisor = spec.advisor if same_kind else ""
        fallback = spec.fallback if same_kind else fable_fallback(sess_kind, model, "worker", cfg=cfg)
        return agent.resume_argv(sid, model, effort, advisor=advisor, fallback=fallback)

    def _ensure_remote_sandbox(self, qid: str, machine: str) -> str:
        transport = RemoteHcTransport(self.ctx)
        transport.forget_machine_state()
        view = transport.machine_view(machine)
        if str(view.get("state") or "") != "connected":
            raise Refused(self._tr(
                f"machine {machine} is {view.get('detail') or view.get('state')}: cannot start quick session",
                f"机器 {machine} 当前 {view.get('detail') or view.get('state')}：无法启动无工作区会话",
            ))
        res = self.ctx.hc.exec(["sh", "-c", 'printf %s "$HOME"'], on=machine, timeout=30)
        if not isinstance(res, Mapping) or res.get("error") or res.get("timed_out") or int(res.get("code") or 0) != 0:
            raise Refused(self._tr(f"could not resolve $HOME on {machine}", f"无法读取 {machine} 的 $HOME"))
        remote_home = str(res.get("stdout") or "").strip().rstrip("/")
        if not remote_home or not remote_home.startswith("/"):
            raise Refused(self._tr(f"invalid $HOME on {machine}: {remote_home!r}", f"{machine} 返回了无效的 $HOME：{remote_home!r}"))
        remote_work = f"{remote_home}/.dudu/quick/{qid}/work"
        if remote_work == remote_home:
            raise Refused("quick sandbox cwd cannot be $HOME")
        mk = self.ctx.hc.exec(["mkdir", "-p", remote_work], on=machine, timeout=30)
        if not isinstance(mk, Mapping) or mk.get("error") or mk.get("timed_out") or int(mk.get("code") or 0) != 0:
            raise Refused(self._tr(f"could not create quick sandbox on {machine}", f"无法在 {machine} 上创建沙箱目录"))
        return remote_work

    def _spawn_agent(
        self,
        qid: str,
        work_dir: str,
        argv: Sequence[str],
        *,
        kind: str,
        machine: str = "",
    ) -> tuple[str, str]:
        if not machine:
            home_dir = Path.home().resolve()
            if Path(work_dir).resolve() == home_dir:
                raise Refused("quick sandbox cwd cannot be user home (~)")
        cfg = self.ctx.config.read() if self.ctx.config is not None else {}
        wrapped = launch_wrap(kind, argv, cfg=cfg)
        env = self.ctx.procs.clean_session_env()
        env["DUDU_QUICK_SESSION"] = qid
        labels = (f"quick={qid}", "dudu.role=quick")
        kw: dict[str, Any] = {"on": machine} if machine else {}
        made = self.ctx.hc.start_terminal(f"quick-{qid}", work_dir, wrapped, (), labels=labels, env=env, **kw)
        if not made:
            raise Refused(self._tr(
                f"could not start quick agent terminal (is herdr-core running?)",
                f"无法启动无工作区 Agent 终端（herdr-core 是否在运行？）",
            ))
        term = made if (not machine or "/" in made) else f"{machine}/{made}"
        return term, f"hc:{term}"

    def _has_startup_prompt(self, term: str, *, allow_trust: bool) -> bool:
        """True only when `term`'s active bottom viewport shows a verified interactive trust/update dialog."""
        screen = self.ctx.hc.read(term)
        if not screen:
            return False
        return bool(known_prompt_action(screen, allow_trust=allow_trust)[1])

    def _confirm_startup_prompts(
        self,
        qf: QuickSessionFiles,
        term: str,
        *,
        kind: str = "",
        work_dir: str = "",
        async_send: bool = False,
    ) -> None:
        """Auto-confirm folder-trust / update startup prompts for `takes_prompt=True` agents (`claude`/`codex`/`pi`)."""
        trust_dir = work_dir or str(qf.work)
        if async_send:
            pending_file = qf.root / f".pending-{os.getpid()}-{os.urandom(2).hex()}.txt"
            pending_file.write_text("", encoding="utf-8")
            send_ready_later_for(
                self.ctx,
                term,
                pending_file,
                kind=kind,
                trust=trust_dir,
                strict=False,
                stop_on_exit=True,
                unlink=True,
            )
            return
        # Short sync window (<= 5s): confirm any startup trust/update dialog, and release as soon as the agent
        # reports status or renders non-empty output without blocking 60s on hooks.
        send_when_ready_for(
            self.ctx,
            term,
            "",
            tries=10,
            pause=0.5,
            strict=False,
            trust=trust_dir,
            stop_on_exit=True,
            kind=kind,
        )

    def _deliver_to_terminal(
        self,
        qf: QuickSessionFiles,
        term: str,
        text: str,
        *,
        kind: str = "",
        work_dir: str = "",
        msg_id: str = "",
        async_send: bool = False,
        freshly_spawned: bool = False,
    ) -> str:
        ep = worker_endpoint(term, kind=kind)
        if ep is None:
            raise Refused(self._tr(f"invalid terminal address {term!r}", f"无效终端地址 {term!r}"))
        trust_dir = work_dir or str(qf.work)
        allow_trust = is_trusted_dir(self.ctx, trust_dir, term=term)
        strict = kind in ("claude", "codex")
        needs_ready_wait = freshly_spawned or self._has_startup_prompt(term, allow_trust=allow_trust)
        if async_send and needs_ready_wait:
            pending_file = qf.root / f".pending-{os.getpid()}-{os.urandom(2).hex()}.txt"
            pending_file.write_text(text, encoding="utf-8")
            send_ready_later_for(
                self.ctx,
                term,
                pending_file,
                kind=kind,
                trust=trust_dir,
                strict=strict,
                stop_on_exit=True,
                unlink=True,
            )
            return "queued"
        if async_send:
            env = terminal_envelope(
                self.ctx,
                text,
                kind="cmd.send",
                target=term,
                idempotency_key=f"quick:{qf.root.name}:{msg_id}" if msg_id else "",
                cause={"quick_id": qf.root.name, "react": False},
            )
            queue_send_for(self.ctx, term, env)
            return "queued"
        if needs_ready_wait:
            ok = send_when_ready_for(
                self.ctx,
                term,
                text,
                tries=30,
                pause=2.0,
                strict=strict,
                trust=trust_dir,
                stop_on_exit=True,
                kind=kind,
            )
            if not ok:
                raise Refused(self._tr(
                    f"quick agent in hc:{term} did not become ready in time",
                    f"hc:{term} 中的无工作区 Agent 未及时就绪",
                ))
            return "delivered"
        env = terminal_envelope(
            self.ctx,
            text,
            kind="cmd.send",
            target=term,
            idempotency_key=f"quick:{qf.root.name}:{msg_id}" if msg_id else "",
            cause={"quick_id": qf.root.name},
        )
        out = deliver_now_for(self.ctx, ep, env, timeout_s=60.0)
        if out.status != "typed":
            if self._has_startup_prompt(term, allow_trust=allow_trust):
                ok = send_when_ready_for(
                    self.ctx,
                    term,
                    text,
                    tries=30,
                    pause=2.0,
                    strict=strict,
                    trust=trust_dir,
                    stop_on_exit=True,
                    kind=kind,
                )
                if ok:
                    return "delivered"
            raise Refused(deliver_failure_reason(self.ctx, out, term))
        return "delivered"

    def _is_term_live(self, term: str) -> tuple[bool, Mapping[str, Any] | None]:
        if not term:
            return False, None
        info = self.ctx.hc.get_raw(term, errors=True)
        if isinstance(info, Mapping) and not info.get("error") and info.get("state") == "live":
            return True, info
        return False, info if isinstance(info, Mapping) else None

    def _cleanup_remote_quick_dir(self, qid: str, cwd: str, machine: str) -> None:
        """Best-effort removal of remote `~/.dudu/quick/<id>` sandbox directory."""
        if not machine or not valid_quick_id(qid):
            return
        suffix = f"/.dudu/quick/{qid}/work"
        if not cwd or not cwd.endswith(suffix):
            return
        remote_dir = cwd[:-len("/work")]
        if not remote_dir or remote_dir == "/":
            return
        with contextlib.suppress(Exception):
            self.ctx.hc.exec(["rm", "-rf", remote_dir], on=machine, timeout=15)

    def _create_lock(self, msg_id: str) -> contextlib.AbstractContextManager[Any]:
        """Shard quick create serialization by non-empty msg_id so unrelated creates never block each other."""
        if not msg_id:
            return contextlib.nullcontext()
        digest = hashlib.sha256(msg_id.encode("utf-8")).hexdigest()[:24]
        return file_lock(self.ctx.home.lock(f"quick-create-{digest}"), timeout=_QUICK_CREATE_LOCK_TIMEOUT)

    def create(
        self,
        *,
        text: str = "",
        title: str = "",
        profile: str = "",
        kind: str = "",
        model: str = "",
        effort: str = "",
        advisor: str = "",
        machine: str = "",
        attachments: Sequence[str | Path] = (),
        msg_id: str = "",
        async_send: bool = False,
    ) -> dict[str, Any]:
        """Create a new QuickSession sandbox, optionally launch its 1-hop agent, and send the opening message."""
        clean_msg_id = validate_msg_id(msg_id) if msg_id else ""
        clean_text = str(text or "").strip()
        clean_machine = str(machine or "").strip()
        if clean_machine == "local":
            clean_machine = ""

        with self._create_lock(clean_msg_id):
            if clean_msg_id:
                existing = find_session_by_msg_id(self.ctx.home, clean_msg_id)
                if existing is not None:
                    return {
                        "ok": True,
                        "deduped": True,
                        "id": existing["id"],
                        "msg_id": clean_msg_id,
                        "terminal": existing.get("terminal") or "",
                        "pane": existing.get("pane") or "",
                        "session": existing,
                    }

            spec = self._resolve_spec(profile=profile, kind=kind, model=model, effort=effort, advisor=advisor)
            now_sec = self.ctx.clock.now_sec()
            now_ms = int(float(self.ctx.clock.time()) * 1000)

            explicit_title = " ".join(str(title or "").split())
            eff_title = explicit_title or derive_title(clean_text)
            title_source = "user" if explicit_title else "auto"

            for _ in range(32):
                qid = new_quick_id(self.ctx.clock, self.ctx.home.quick)
                qf = self.ctx.home.quick_session(qid)
                try:
                    qf.root.parent.mkdir(parents=True, exist_ok=True)
                    qf.root.mkdir(exist_ok=False)
                    break
                except FileExistsError:
                    continue
            else:
                raise Refused("could not allocate unique quick session directory")

            term = ""
            pane = ""
            delivery_status = "created"
            work_dir = ""
            att_meta: list[dict[str, Any]] = []
            try:
                qf.ensure()
                work_dir = self._ensure_remote_sandbox(qid, clean_machine) if clean_machine else str(qf.work)
                att_meta = copy_attachments(qf, attachments) if attachments else []
                if clean_text:
                    guidance = self._guidance_text(work_dir)
                    agent = self._agent_kind_obj(spec.kind)
                    inline_guidance = "" if spec.kind == "claude" else guidance
                    delivered_text = self._format_user_prompt(
                        clean_text,
                        attachments=att_meta,
                        inline_guidance=inline_guidance,
                    )
                    if agent.takes_prompt:
                        argv = self._build_start_argv(spec, guidance=guidance, prompt_text=delivered_text)
                        term, pane = self._spawn_agent(qid, work_dir, argv, kind=spec.kind, machine=clean_machine)
                        self._confirm_startup_prompts(
                            qf,
                            term,
                            kind=spec.kind,
                            work_dir=work_dir,
                            async_send=async_send,
                        )
                        delivery_status = "started"
                    else:
                        argv = self._build_start_argv(spec, guidance=guidance, prompt_text=None)
                        term, pane = self._spawn_agent(qid, work_dir, argv, kind=spec.kind, machine=clean_machine)
                        delivery_status = self._deliver_to_terminal(
                            qf,
                            term,
                            delivered_text,
                            kind=spec.kind,
                            work_dir=work_dir,
                            msg_id=clean_msg_id,
                            async_send=async_send,
                            freshly_spawned=True,
                        )
            except BaseException:
                if term:
                    with contextlib.suppress(Exception):
                        self.ctx.hc.kill(term)
                if clean_machine and work_dir:
                    self._cleanup_remote_quick_dir(qid, work_dir, clean_machine)
                shutil.rmtree(qf.root, ignore_errors=True)
                raise

            if clean_text:
                append_prompt(qf, {
                    "seq": 1,
                    "msg_id": clean_msg_id,
                    "text": clean_text,
                    "attachments": att_meta,
                    "ts": now_sec,
                    "ts_ms": now_ms,
                })

            record: dict[str, Any] = {
                "id": qid,
                "title": eff_title,
                "title_source": title_source,
                "status": "working" if clean_text else "idle",
                "profile": spec.profile,
                "kind": spec.kind,
                "model": spec.model,
                "effort": spec.effort,
                "machine": clean_machine,
                "terminal": term,
                "pane": pane,
                "cwd": work_dir,
                "agent_session": None,
                "prior_sessions": [],
                "turn_count": 1 if clean_text else 0,
                "scratch_files_count": 0,
                "question": None,
                "created_at": now_sec,
                "updated_at": now_sec,
                "last_active_ms": now_ms,
                "archived_at": None,
                "promoted_to": None,
            }
            if clean_msg_id:
                record["first_msg_id"] = clean_msg_id
            if spec.advisor:
                record["advisor"] = spec.advisor
            write_session(qf, record)
            return {
                "ok": True,
                "deduped": False,
                "id": qid,
                "status": delivery_status,
                "terminal": term,
                "pane": pane,
                "cwd": work_dir,
                "session": record,
            }

    def send(
        self,
        qid: str,
        text: str,
        *,
        msg_id: str = "",
        question: str = "",
        attachments: Sequence[str | Path] = (),
        async_send: bool = False,
    ) -> dict[str, Any]:
        """Send a follow-up message (or question answer) to an existing QuickSession, auto-resuming if hibernated."""
        qf, _ = self._load(qid)
        clean_text = str(text or "").strip()
        if not clean_text:
            raise ValueError("message text must not be empty")
        clean_msg_id = validate_msg_id(msg_id) if msg_id else ""

        with file_lock(qf.root / "send.lock", timeout=_QUICK_SEND_LOCK_TIMEOUT):
            qf, rec = self._load(qid)
            if rec.get("status") == "archived" or rec.get("archived_at"):
                raise Refused(self._tr(
                    f"quick session {qid} is archived; restore it first",
                    f"无工作区会话 {qid} 已归档；请先恢复后再发送",
                ))
            if clean_msg_id and find_prompt_by_msg_id(qf, clean_msg_id) is not None:
                return {
                    "ok": True,
                    "deduped": True,
                    "id": qid,
                    "msg_id": clean_msg_id,
                    "terminal": rec.get("terminal") or "",
                    "pane": rec.get("pane") or "",
                    "session": rec,
                }

            att_meta = copy_attachments(qf, attachments) if attachments else []
            now_sec = self.ctx.clock.now_sec()
            now_ms = int(float(self.ctx.clock.time()) * 1000)

            term = str(rec.get("terminal") or "")
            machine = str(rec.get("machine") or "")
            spec = self._resolve_spec(
                profile=str(rec.get("profile") or ""),
                kind=str(rec.get("kind") or ""),
                model=str(rec.get("model") or ""),
                effort=str(rec.get("effort") or ""),
                advisor=str(rec.get("advisor") or ""),
            )
            live, _ = self._is_term_live(term)
            resumed = False
            moved_prior: list[Any] = []
            cleared_agent_session = False
            spawned_term = ""

            work_dir = str(rec.get("cwd") or str(qf.work))
            try:
                if live:
                    delivered_text = self._format_user_prompt(
                        clean_text, attachments=att_meta, question=str(question or "")
                    )
                    delivery_status = self._deliver_to_terminal(
                        qf,
                        term,
                        delivered_text,
                        kind=spec.kind,
                        work_dir=work_dir,
                        msg_id=clean_msg_id,
                        async_send=async_send,
                        freshly_spawned=False,
                    )
                else:
                    agent_sess = self.resolve_agent_session(rec, persist=False)
                    resume_argv: list[str] | None = None
                    if agent_sess and agent_sess.get("kind") == spec.kind and agent_sess.get("id"):
                        resume_argv = self._build_resume_argv(spec, str(agent_sess["kind"]), str(agent_sess["id"]))
                    if not machine:
                        qf.ensure()
                    if resume_argv:
                        spawned_term, _ = self._spawn_agent(
                            qid,
                            work_dir,
                            resume_argv,
                            kind=str(agent_sess["kind"]),  # type: ignore[index]
                            machine=machine,
                        )
                        term = spawned_term
                        delivered_text = self._format_user_prompt(
                            clean_text, attachments=att_meta, question=str(question or "")
                        )
                        delivery_status = self._deliver_to_terminal(
                            qf,
                            term,
                            delivered_text,
                            kind=str(agent_sess["kind"]),  # type: ignore[index]
                            work_dir=work_dir,
                            msg_id=clean_msg_id,
                            async_send=async_send,
                            freshly_spawned=True,
                        )
                        resumed = True
                    else:
                        if agent_sess:
                            moved_prior.append(agent_sess)
                            cleared_agent_session = True
                        prior_prompts = read_prompts(qf, limit=6)
                        earlier = [
                            str(p.get("text") or "").strip()
                            for p in prior_prompts
                            if str(p.get("text") or "").strip()
                        ]
                        guidance = self._guidance_text(work_dir)
                        summary_prefix = ""
                        if earlier:
                            snippets = " | ".join(clip(x, 100) for x in earlier[-3:])
                            summary_prefix = self._tr(
                                f"[Resumed quick session {qid}; prior user prompts: {snippets}]",
                                f"【续接无工作区会话 {qid}；此前用户提问：{snippets}】",
                            )
                        inline_parts = [p for p in ("" if spec.kind == "claude" else guidance, summary_prefix) if p]
                        delivered_text = self._format_user_prompt(
                            clean_text,
                            attachments=att_meta,
                            question=str(question or ""),
                            inline_guidance="\n\n".join(inline_parts),
                        )
                        agent = self._agent_kind_obj(spec.kind)
                        if agent.takes_prompt:
                            argv = self._build_start_argv(spec, guidance=guidance, prompt_text=delivered_text)
                            spawned_term, _ = self._spawn_agent(qid, work_dir, argv, kind=spec.kind, machine=machine)
                            term = spawned_term
                            self._confirm_startup_prompts(
                                qf,
                                term,
                                kind=spec.kind,
                                work_dir=work_dir,
                                async_send=async_send,
                            )
                            delivery_status = "started"
                        else:
                            argv = self._build_start_argv(spec, guidance=guidance, prompt_text=None)
                            spawned_term, _ = self._spawn_agent(qid, work_dir, argv, kind=spec.kind, machine=machine)
                            term = spawned_term
                            delivery_status = self._deliver_to_terminal(
                                qf,
                                term,
                                delivered_text,
                                kind=spec.kind,
                                work_dir=work_dir,
                                msg_id=clean_msg_id,
                                async_send=async_send,
                                freshly_spawned=True,
                            )
                        resumed = bool(earlier)
            except BaseException:
                if spawned_term:
                    with contextlib.suppress(Exception):
                        self.ctx.hc.kill(spawned_term)
                raise

            # Commit msg_id to prompts.jsonl ONLY after terminal spawn/delivery succeeded so retries never drop messages.
            append_prompt(qf, {
                "msg_id": clean_msg_id,
                "text": clean_text,
                "question": str(question or ""),
                "attachments": att_meta,
                "ts": now_sec,
                "ts_ms": now_ms,
            })

            def _update(cur: dict[str, Any] | None) -> dict[str, Any] | None:
                if cur is None:
                    return None
                cur["terminal"] = term
                cur["pane"] = f"hc:{term}" if term else ""
                cur["status"] = "working"
                cur["question"] = None
                cur["turn_count"] = int(cur.get("turn_count") or 0) + 1
                cur["updated_at"] = now_sec
                cur["last_active_ms"] = now_ms
                cur.pop("hibernated_at", None)
                if cur.get("title_source") == "auto" and not cur.get("title"):
                    cur["title"] = derive_title(clean_text)
                if moved_prior:
                    prior = list(cur.get("prior_sessions") or [])
                    known_ids = {_session_id_of(x) for x in prior}
                    for item in moved_prior:
                        sid = _session_id_of(item)
                        if sid and sid not in known_ids:
                            prior.append(item)
                            known_ids.add(sid)
                    cur["prior_sessions"] = prior
                if cleared_agent_session:
                    cur["agent_session"] = None
                return cur

            updated = change_session(qf, _update) or rec
            return {
                "ok": True,
                "deduped": False,
                "resumed": resumed,
                "id": qid,
                "status": delivery_status,
                "terminal": term,
                "pane": updated.get("pane") or "",
                "session": updated,
            }

    def _sessions_reader(self, *, cache: bool = True) -> Any:
        return sessions_reader(
            cache=cache,
            home=self.ctx.home,
            claude_projects=self.ctx.agents.claude_projects,
            agy_dir=self.ctx.agents.agy_dir,
            codex_sessions=self.ctx.agents.codex_sessions,
            pi_sessions=self.ctx.agents.pi_sessions,
        )

    def _discover_claude_session(self, cwd: str, exclude_ids: set[str]) -> dict[str, Any] | None:
        norm_target = _norm_path(cwd)
        if not norm_target:
            return None
        folders: list[Path] = []
        seen_folders: set[str] = set()
        for variant in _cwd_variants(cwd):
            fname = claude_folder(variant)
            if fname in seen_folders:
                continue
            seen_folders.add(fname)
            folder = self.ctx.agents.claude_projects / fname
            if folder.is_dir():
                folders.append(folder)
        if not folders:
            return None
        candidates: list[tuple[float, Path]] = []
        seen_paths: set[str] = set()
        for folder in folders:
            try:
                for p in folder.glob("*.jsonl"):
                    if p.is_file() and p.stem not in exclude_ids:
                        sp = str(p)
                        if sp in seen_paths:
                            continue
                        seen_paths.add(sp)
                        with contextlib.suppress(OSError):
                            candidates.append((p.stat().st_mtime, p))
            except OSError:
                continue
        if not candidates:
            return None
        candidates.sort(key=lambda item: item[0], reverse=True)
        for _, chosen in candidates:
            rec_cwd = first_cwd(chosen)
            if rec_cwd and _norm_path(rec_cwd) != norm_target:
                continue
            return {"kind": "claude", "id": chosen.stem, "path": str(chosen)}
        return None

    def _discover_codex_session(self, cwd: str, exclude_ids: set[str]) -> dict[str, Any] | None:
        c_root = self.ctx.agents.codex_sessions
        if not c_root.is_dir():
            return None
        norm_target = _norm_path(cwd)
        if not norm_target:
            return None
        candidates: list[tuple[float, Path]] = []
        try:
            for p in c_root.rglob("*.jsonl"):
                if p.is_file():
                    with contextlib.suppress(OSError):
                        candidates.append((p.stat().st_mtime, p))
        except OSError:
            return None
        candidates.sort(key=lambda item: item[0], reverse=True)
        for _, p in candidates:
            sid, meta_cwd = _codex_read_meta_head(p)
            if not sid or sid in exclude_ids:
                continue
            if meta_cwd and _norm_path(meta_cwd) == norm_target:
                return {"kind": "codex", "id": sid, "path": str(p)}
        return None

    def _discover_agy_session(self, cwd: str, exclude_ids: set[str]) -> dict[str, Any] | None:
        agy_dir = self.ctx.agents.agy_dir
        brain = agy_dir / "brain"
        if not brain.is_dir():
            return None
        norm_target = _norm_path(cwd)
        if not norm_target:
            return None
        summaries = _agy_read_summary_workspaces(agy_dir)
        matched_cids = {
            cid for cid, ws_paths in summaries.items()
            if cid not in exclude_ids and any(_norm_path(wp) == norm_target for wp in ws_paths)
        }
        candidates: list[tuple[float, str, Path]] = []
        for cid in matched_cids:
            logs_dir = brain / cid / ".system_generated" / "logs"
            for fname in ("transcript.jsonl", "transcript_full.jsonl"):
                tr = logs_dir / fname
                if tr.is_file():
                    with contextlib.suppress(OSError):
                        candidates.append((tr.stat().st_mtime, cid, tr))
                    break
        if candidates:
            candidates.sort(key=lambda item: item[0], reverse=True)
            _, cid, tr = candidates[0]
            return {"kind": "agy", "id": cid, "path": str(tr)}
        # Strict cwd isolation: never fall back to substring scans or global recent conversations.
        return None

    def _discover_pi_session(self, cwd: str, exclude_ids: set[str]) -> dict[str, Any] | None:
        p_root = self.ctx.agents.pi_sessions
        if not p_root.is_dir():
            return None
        norm_target = _norm_path(cwd)
        if not norm_target:
            return None
        exact_folders: list[Path] = []
        seen_folders: set[str] = set()
        for variant in _cwd_variants(cwd):
            fname = pi_folder(variant)
            if fname in seen_folders:
                continue
            seen_folders.add(fname)
            folder = p_root / fname
            if folder.is_dir():
                exact_folders.append(folder)

        def _pick_from(paths: Iterable[Path]) -> dict[str, Any] | None:
            scored: list[tuple[float, Path]] = []
            for p in paths:
                if p.is_file():
                    with contextlib.suppress(OSError):
                        scored.append((p.stat().st_mtime, p))
            scored.sort(key=lambda item: item[0], reverse=True)
            for _, p in scored[:200]:
                sid, meta_cwd = _pi_meta_head(p)
                if not meta_cwd or _norm_path(meta_cwd) != norm_target:
                    continue
                eff_sid = sid or _pi_sid_from_path(p)
                if not eff_sid or eff_sid in exclude_ids:
                    continue
                return {"kind": "pi", "id": eff_sid, "path": str(p)}
            return None

        if exact_folders:
            direct_paths: list[Path] = []
            for folder in exact_folders:
                with contextlib.suppress(OSError):
                    direct_paths.extend(folder.glob("*.jsonl"))
            hit = _pick_from(direct_paths)
            if hit is not None:
                return hit

        # Bounded scan across pi_sessions for non-standard folder encodings; still requires exact realpath cwd match.
        all_paths: list[Path] = []
        with contextlib.suppress(OSError):
            all_paths = list(p_root.rglob("*.jsonl"))
        return _pick_from(all_paths)

    def _validate_recorded_agent_session(
        self,
        rec: Mapping[str, Any],
        recorded: Mapping[str, Any] | None,
        *,
        reader: Any = None,
    ) -> dict[str, Any] | None:
        """Return a validated agent_session dict if consistent with `rec['kind']` and `rec['cwd']`, else None."""
        desc = _session_dict_from(recorded)
        if desc is None:
            return None
        rec_kind = str(desc.get("kind") or "").strip()
        expected_kind = str(rec.get("kind") or "").strip()
        if not rec_kind:
            return None
        if expected_kind and rec_kind != expected_kind:
            return None
        raw_path = str(desc.get("path") or "").strip()
        if raw_path:
            inferred = _infer_kind_from_path(raw_path)
            if inferred and inferred != rec_kind:
                return None
        if rec.get("machine"):
            return desc

        cwd = str(rec.get("cwd") or "")
        norm_target = _norm_path(cwd)
        hints = [cwd] if cwd else []
        found_path: Path | None = None
        existing_raw = _existing_file(raw_path)
        if reader is not None and rec_kind in reader.supported_kinds:
            found_path = reader.transcript({**desc, "hints": hints})
            if existing_raw is not None and found_path is None:
                return None

        if norm_target:
            target_path = found_path or existing_raw
            if rec_kind == "agy":
                cid = str(desc.get("id") or "")
                agy_dir = self.ctx.agents.agy_dir
                db_exists = (agy_dir / "conversation_summaries.db").is_file()
                if db_exists:
                    summaries = _agy_read_summary_workspaces(agy_dir)
                    ws_paths = summaries.get(cid) or []
                    if not any(_norm_path(wp) == norm_target for wp in ws_paths):
                        return None
                elif target_path is not None:
                    # A local agy transcript without summary DB proof cannot be verified for this cwd.
                    return None
            elif rec_kind == "codex":
                if target_path is not None:
                    _, meta_cwd = _codex_read_meta_head(target_path)
                    if not meta_cwd or _norm_path(meta_cwd) != norm_target:
                        return None
            elif rec_kind == "pi":
                if target_path is not None:
                    _, meta_cwd = _pi_meta_head(target_path)
                    if not meta_cwd or _norm_path(meta_cwd) != norm_target:
                        return None
            elif rec_kind == "claude":
                if target_path is not None:
                    rec_cwd = first_cwd(target_path)
                    if rec_cwd and _norm_path(rec_cwd) != norm_target:
                        return None
                    try:
                        c_root = self.ctx.agents.claude_projects.resolve()
                        rp = target_path.resolve()
                        if rp.is_relative_to(c_root):
                            expected_folders = {claude_folder(v) for v in _cwd_variants(cwd)}
                            if rp.parent.name not in expected_folders:
                                return None
                    except OSError:
                        pass

        if found_path is not None:
            return {**desc, "path": str(found_path)}
        return desc

    def resolve_agent_session(self, rec: Mapping[str, Any], *, persist: bool = True) -> dict[str, Any] | None:
        """Resolve or deterministically discover the agent transcript descriptor for `rec`.

        Strict isolation:
        - Recorded `agent_session` is validated against `rec['kind']` and `rec['cwd']`; invalid or
          polluted descriptors are discarded and re-discovered.
        - Discovery queries ONLY the engine matching `rec['kind']` and requires exact realpath `cwd`
          match; never falls back across kinds or to global recent sessions.
        """
        reader = self._sessions_reader(cache=True)
        raw_recorded = _session_dict_from(rec.get("agent_session"))
        valid_recorded = self._validate_recorded_agent_session(rec, raw_recorded, reader=reader)
        if valid_recorded is not None:
            return valid_recorded

        had_invalid_recorded = raw_recorded is not None
        cwd = str(rec.get("cwd") or "")
        found: dict[str, Any] | None = None
        if cwd and not rec.get("machine"):
            exclude_ids = {_session_id_of(x) for x in (rec.get("prior_sessions") or []) if _session_id_of(x)}
            kind = str(rec.get("kind") or "").strip()
            if kind == "claude":
                found = self._discover_claude_session(cwd, exclude_ids)
            elif kind == "codex":
                found = self._discover_codex_session(cwd, exclude_ids)
            elif kind == "agy":
                found = self._discover_agy_session(cwd, exclude_ids)
            elif kind == "pi":
                found = self._discover_pi_session(cwd, exclude_ids)

        if persist and rec.get("id") and (found is not None or had_invalid_recorded):
            qf = self.ctx.home.quick_session(str(rec["id"]))

            def _save(cur: dict[str, Any] | None) -> dict[str, Any] | None:
                if cur is None:
                    return None
                cur_rec = _session_dict_from(cur.get("agent_session"))
                if cur_rec is not None:
                    if self._validate_recorded_agent_session(cur, cur_rec, reader=reader) is not None:
                        return None
                    cur["agent_session"] = found
                    return cur
                if found is None:
                    return None
                cur["agent_session"] = found
                return cur

            change_session(qf, _save)
        return found

    def reap_idle_terminals(self, *, live_rows: Mapping[str, Any] | None = None) -> list[str]:
        """Hibernate QuickSessions whose PTY has been idle past `quick.idle_ttl_hours` (default 12h)."""
        cfg = self.ctx.config.read() if self.ctx.config is not None else {}
        quick_cfg = cfg.get("quick") if isinstance(cfg.get("quick"), Mapping) else {}
        raw_ttl = quick_cfg.get("idle_ttl_hours", DEFAULT_IDLE_TTL_HOURS)
        try:
            ttl_hours = float(raw_ttl)
        except (TypeError, ValueError):
            ttl_hours = DEFAULT_IDLE_TTL_HOURS
        if ttl_hours <= 0:
            return []

        if live_rows is None:
            fetched = self.ctx.hc.live_rows()
            if fetched is None:
                return []
            rows_map: dict[str, Mapping[str, Any]] = {k: v.raw for k, v in fetched.items()}
        else:
            rows_map = {
                k: (v.raw if hasattr(v, "raw") else v)
                for k, v in live_rows.items()
                if isinstance(v, Mapping) or hasattr(v, "raw")
            }

        now_ms = int(float(self.ctx.clock.time()) * 1000)
        now_sec = self.ctx.clock.now_sec()
        ttl_ms = int(ttl_hours * 3600.0 * 1000.0)
        reaped: list[str] = []

        for rec in load_all_sessions(self.ctx.home):
            qid = str(rec.get("id") or "")
            term = str(rec.get("terminal") or "")
            if not qid or not term or rec.get("status") == "archived" or rec.get("archived_at"):
                continue
            if rec.get("machine") or "/" in term:
                continue  # Never infer remote terminal state from local `hc ls` (I4).
            qf = self.ctx.home.quick_session(qid)
            row = rows_map.get(term)
            if row is None:
                def _clear_gone(cur: dict[str, Any] | None) -> dict[str, Any] | None:
                    if cur is None or not cur.get("terminal"):
                        return None
                    cur["terminal"] = ""
                    cur["pane"] = ""
                    if cur.get("status") == "working":
                        cur["status"] = "blocked" if cur.get("question") else "idle"
                    cur["updated_at"] = now_sec
                    return cur

                change_session(qf, _clear_gone)
                continue

            tstate = term_status(dict(row))
            if tstate in ("working", "blocked") or rec.get("status") == "blocked" or rec.get("question"):
                continue
            row_status_ms = int(row.get("status_ms") or 0) if isinstance(row.get("status_ms"), (int, float)) else 0
            last_ms = max(int(rec.get("last_active_ms") or 0), row_status_ms)
            if last_ms <= 0 or (now_ms - last_ms) < ttl_ms:
                continue
            self.ctx.hc.kill(term)

            def _hibernate(cur: dict[str, Any] | None) -> dict[str, Any] | None:
                if cur is None:
                    return None
                cur["terminal"] = ""
                cur["pane"] = ""
                cur["status"] = "idle"
                cur["hibernated_at"] = now_sec
                cur["updated_at"] = now_sec
                return cur

            change_session(qf, _hibernate)
            reaped.append(qid)
        return reaped

    def _fused_entry(
        self,
        rec: Mapping[str, Any],
        *,
        live_rows: Mapping[str, Any] | None = None,
        sessions: Any = None,
    ) -> dict[str, Any]:
        qid = str(rec.get("id") or "")
        qf = self.ctx.home.quick_session(qid)
        machine = str(rec.get("machine") or "")
        term = str(rec.get("terminal") or "")
        archived = rec.get("status") == "archived" or bool(rec.get("archived_at"))
        status = "archived" if archived else str(rec.get("status") or "idle")
        question = rec.get("question") if isinstance(rec.get("question"), Mapping) else None

        if not archived and term and live_rows is not None and not machine and "/" not in term:
            raw_row = live_rows.get(term)
            row = raw_row.raw if hasattr(raw_row, "raw") else raw_row
            if isinstance(row, Mapping):
                tstate = term_status(dict(row))
                if tstate == "working":
                    status = "working"
                elif tstate == "blocked":
                    status = "blocked"
                elif tstate in ("idle", "done"):
                    status = "blocked" if question else "idle"
                elif tstate == "error":
                    status = "blocked"
            else:
                term = ""
                status = "blocked" if question else "idle"
        elif not archived and question and status != "working":
            status = "blocked"

        if not machine:
            scratch_count = count_scratch_files(qf.work)
        else:
            scratch_count = int(rec.get("scratch_files_count") or 0)

        agent_sess = self._validate_recorded_agent_session(
            rec, _session_dict_from(rec.get("agent_session")), reader=sessions
        )
        ctx_tokens = 0
        if sessions is not None and agent_sess is not None and not machine:
            hints = [str(rec.get("cwd") or "")] if rec.get("cwd") else []
            with contextlib.suppress(Exception):
                ctx_tokens = int(sessions.context_tokens({**agent_sess, "hints": hints}) or 0)

        entry: dict[str, Any] = {
            "id": qid,
            "title": str(rec.get("title") or derive_title("")),
            "title_source": str(rec.get("title_source") or "auto"),
            "status": status,
            "profile": str(rec.get("profile") or ""),
            "kind": str(rec.get("kind") or ""),
            "model": str(rec.get("model") or ""),
            "effort": str(rec.get("effort") or ""),
            "terminal": term,
            "pane": f"hc:{term}" if term else "",
            "cwd": str(rec.get("cwd") or ""),
            "turn_count": int(rec.get("turn_count") or 0),
            "scratch_files_count": scratch_count,
            "created_at": str(rec.get("created_at") or ""),
            "updated_at": str(rec.get("updated_at") or ""),
            "last_active_ms": int(rec.get("last_active_ms") or 0),
            "archived_at": rec.get("archived_at"),
            "promoted_to": rec.get("promoted_to"),
        }
        if machine:
            entry["machine"] = machine
        if ctx_tokens > 0:
            entry["context_tokens"] = ctx_tokens
        if question is not None:
            entry["question"] = dict(question)
        if agent_sess is not None:
            entry["agent_session"] = agent_sess
        if rec.get("hibernated_at"):
            entry["hibernated_at"] = str(rec["hibernated_at"])
        return entry

    def state_entries(
        self,
        *,
        live_rows: Mapping[str, Any] | None = None,
        sessions: Any = None,
    ) -> list[dict[str, Any]]:
        """Return active + recent archived QuickSessions for `pm.py state`."""
        all_recs = load_all_sessions(self.ctx.home)
        active: list[dict[str, Any]] = []
        archived: list[dict[str, Any]] = []
        for rec in all_recs:
            entry = self._fused_entry(rec, live_rows=live_rows, sessions=sessions)
            if entry["status"] == "archived" or entry["archived_at"] is not None:
                archived.append(entry)
            else:
                active.append(entry)
        active.sort(key=lambda x: (-int(x.get("last_active_ms") or 0), x["id"]))
        archived.sort(key=lambda x: (-int(x.get("last_active_ms") or 0), x["id"]))
        return active + archived[:ARCHIVED_STATE_LIMIT]

    def ls(self, *, include_archived: bool = False, archived_only: bool = False) -> list[dict[str, Any]]:
        """List QuickSessions fused with live terminal status (after reaping 12h idle PTYs)."""
        fetched = self.ctx.hc.live_rows()
        live_rows = None if fetched is None else {k: v.raw for k, v in fetched.items()}
        if live_rows is not None:
            self.reap_idle_terminals(live_rows=live_rows)
        sessions = self._sessions_reader(cache=True)
        rows = [
            self._fused_entry(rec, live_rows=live_rows, sessions=sessions)
            for rec in load_all_sessions(self.ctx.home)
        ]
        if sessions is not None:
            sessions.flush()
        if archived_only:
            rows = [r for r in rows if r["status"] == "archived" or r["archived_at"] is not None]
        elif not include_archived:
            rows = [r for r in rows if r["status"] != "archived" and r["archived_at"] is None]
        rows.sort(key=lambda x: (-int(x.get("last_active_ms") or 0), x["id"]))
        return rows

    def show(self, qid: str) -> dict[str, Any]:
        """Return detailed metadata and scratch file list for one QuickSession."""
        qf, rec = self._load(qid)
        if not rec.get("machine"):
            resolved = self.resolve_agent_session(rec, persist=True)
            rec = {**rec, "agent_session": resolved}
        fetched = self.ctx.hc.live_rows()
        live_rows = None if fetched is None else {k: v.raw for k, v in fetched.items()}
        sessions = self._sessions_reader(cache=True)
        entry = self._fused_entry(rec, live_rows=live_rows, sessions=sessions)
        if sessions is not None:
            sessions.flush()
        entry["scratch_files"] = (
            list_scratch_files(qf.work) if not rec.get("machine") else []
        )
        entry["prompts"] = read_prompts(qf, limit=50)
        return entry

    def session_turns(
        self,
        qid: str,
        *,
        before: int | None = None,
        after: int | None = None,
        limit: int = 120,
    ) -> dict[str, Any]:
        """Read paginated conversation turns for `qid` using `ClaudeSessions` / `AgySessions` / `CodexSessions` / `PiSessions`."""
        qf, rec = self._load(qid)
        if rec.get("machine"):
            raise Refused(self._tr(
                f"quick session {qid} runs on {rec['machine']}; read transcript via `hc exec --on {rec['machine']}`",
                f"无工作区会话 {qid} 运行在 {rec['machine']}；请通过 `hc exec --on {rec['machine']}` 读取转写",
            ))
        reader = self._sessions_reader(cache=False)
        agent_sess = self.resolve_agent_session(rec, persist=True)
        cwd = str(rec.get("cwd") or str(qf.work))
        scratch_count = count_scratch_files(qf.work)

        if reader is not None and agent_sess is not None and agent_sess.get("kind") in reader.supported_kinds:
            lookup = {**agent_sess, "hints": [cwd]}
            if reader.transcript(lookup) is not None:
                turns_obj = reader.turns(lookup, before=before, limit=limit, after=after)
                out = turns_obj.to_dict()
                out["quick_id"] = qid
                out["scratch_files_count"] = scratch_count
                out["prompts_pending"] = self._pending_prompts(qf, out.get("items") or [])
                if rec.get("question") is None:
                    detected = self._tail_pending_question(out.get("items") or [])
                    if detected is not None:
                        out["pending_question"] = detected
                return out

        # Fallback for newly started sessions before transcript file appears (or unsupported kinds).
        prompts = read_prompts(qf, limit=limit)
        items = [
            {
                "role": "user",
                "text": str(p.get("text") or ""),
                "ts": str(p.get("ts") or ""),
                "msg_id": str(p.get("msg_id") or ""),
            }
            for p in prompts
        ]
        return {
            "kind": str((agent_sess or {}).get("kind") or rec.get("kind") or ""),
            "session_id": str((agent_sess or {}).get("id") or ""),
            "items": items,
            "from": 0,
            "offset": len(items),
            "more": False,
            "quick_id": qid,
            "scratch_files_count": scratch_count,
            "prompts_pending": [],
        }

    @staticmethod
    def _pending_prompts(qf: QuickSessionFiles, items: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        prompts = read_prompts(qf, limit=20)
        if not prompts:
            return []
        seen_texts = [
            str(it.get("text") or "").strip()
            for it in items
            if isinstance(it, Mapping) and (it.get("role") == "user" or it.get("type") == "user")
        ]

        def _seen(txt: str) -> bool:
            return any(s == txt or s.endswith("\n\n" + txt) for s in seen_texts)

        return [
            p for p in prompts
            if str(p.get("text") or "").strip() and not _seen(str(p.get("text") or "").strip())
        ]

    @staticmethod
    def _tail_pending_question(items: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
        if not items:
            return None
        tail = items[-1]
        if not isinstance(tail, Mapping) or tail.get("role") != "assistant":
            return None
        for call in tail.get("tools") or ():
            if isinstance(call, Mapping) and call.get("name") in QUESTION_TOOLS and not call.get("done"):
                return {"tool": call["name"], "input": call.get("input")}
        return None

    def files(self, qid: str, *, read_path: str | None = None, limit: int = 500) -> dict[str, Any]:
        """List or safely read files inside `quick/<id>/work/`."""
        qf, rec = self._load(qid)
        machine = str(rec.get("machine") or "")
        if not machine:
            if read_path:
                data = read_scratch_file(qf.work, read_path)
                return {"id": qid, **data}
            rows = list_scratch_files(qf.work, limit=limit)
            return {"id": qid, "cwd": str(qf.work), "files": rows}

        remote_work = str(rec.get("cwd") or "")
        if read_path:
            clean = validate_rel_path(read_path)
            res = self.ctx.hc.file_read(f"{remote_work}/{clean}", on=machine, timeout=30)
            if not isinstance(res, Mapping) or res.get("error"):
                err = res.get("error") if isinstance(res, Mapping) else None
                raise NotFound(f"remote scratch file unavailable: {clean} ({err})")
            return {
                "id": qid,
                "machine": machine,
                "path": clean,
                "binary": False,
                "text": str(res.get("text") or ""),
            }
        res = self.ctx.hc.exec(
            ["python3", "-c", _REMOTE_LIST_FILES_PY, remote_work, str(max(1, int(limit)))],
            on=machine,
            timeout=30,
        )
        if not isinstance(res, Mapping) or res.get("error") or int(res.get("code") or 0) != 0:
            raise Refused(self._tr(f"could not list remote files on {machine}", f"无法列出 {machine} 上的沙箱文件"))
        try:
            rows = json.loads(str(res.get("stdout") or "[]"))
        except ValueError:
            rows = []
        return {"id": qid, "machine": machine, "cwd": remote_work, "files": rows}

    def rename(self, qid: str, title: str) -> dict[str, Any]:
        """Rename a QuickSession title."""
        qf, _ = self._load(qid)
        clean_title = " ".join(str(title or "").split())
        if not clean_title:
            raise ValueError("title must not be empty")
        clipped = clip(clean_title, 120)
        now_sec = self.ctx.clock.now_sec()

        def _apply(cur: dict[str, Any] | None) -> dict[str, Any] | None:
            if cur is None:
                return None
            cur["title"] = clipped
            cur["title_source"] = "user"
            cur["updated_at"] = now_sec
            return cur

        updated = change_session(qf, _apply)
        assert updated is not None
        return {"ok": True, "id": qid, "title": clipped, "session": updated}

    def stop(self, qid: str, *, close: bool = False) -> dict[str, Any]:
        """Interrupt the current turn (via `interrupt_endpoint`) or kill the backing PTY (`close=True`)."""
        qf, rec = self._load(qid)
        term = str(rec.get("terminal") or "")
        now_sec = self.ctx.clock.now_sec()
        interrupted = False
        killed = False
        if term:
            live, _ = self._is_term_live(term)
            if close:
                if live:
                    self.ctx.hc.kill(term)
                killed = True
            elif live:
                ep = worker_endpoint(term, kind=str(rec.get("kind") or ""))
                if ep is not None:
                    interrupt_endpoint(
                        self.ctx,
                        ep,
                        sender=Principal.user("quick"),
                        recipient=LogicalAddress.worker(qid, "quick"),
                        project="quick",
                        cause={"kind": "quick_stop", "quick_id": qid},
                    )
                    interrupted = True

        def _apply(cur: dict[str, Any] | None) -> dict[str, Any] | None:
            if cur is None:
                return None
            if close:
                cur["terminal"] = ""
                cur["pane"] = ""
            if cur.get("status") != "archived":
                cur["status"] = "idle"
            cur["question"] = None
            cur["updated_at"] = now_sec
            return cur

        updated = change_session(qf, _apply)
        return {
            "ok": True,
            "id": qid,
            "interrupted": interrupted,
            "closed": killed,
            "session": updated,
        }

    def archive(self, qid: str) -> dict[str, Any]:
        """Archive a QuickSession: kill any live PTY while preserving `work/` and `session.json`."""
        qf, rec = self._load(qid)
        term = str(rec.get("terminal") or "")
        if term:
            live, _ = self._is_term_live(term)
            if live:
                self.ctx.hc.kill(term)
        now_sec = self.ctx.clock.now_sec()

        def _apply(cur: dict[str, Any] | None) -> dict[str, Any] | None:
            if cur is None:
                return None
            cur["status"] = "archived"
            cur["archived_at"] = cur.get("archived_at") or now_sec
            cur["terminal"] = ""
            cur["pane"] = ""
            cur["question"] = None
            cur["updated_at"] = now_sec
            return cur

        updated = change_session(qf, _apply)
        return {"ok": True, "id": qid, "archived": True, "session": updated}

    def restore(self, qid: str) -> dict[str, Any]:
        """Restore an archived QuickSession back to `idle`."""
        qf, _ = self._load(qid)
        now_sec = self.ctx.clock.now_sec()

        def _apply(cur: dict[str, Any] | None) -> dict[str, Any] | None:
            if cur is None:
                return None
            cur["status"] = "idle"
            cur["archived_at"] = None
            cur["updated_at"] = now_sec
            return cur

        updated = change_session(qf, _apply)
        return {"ok": True, "id": qid, "restored": True, "session": updated}

    def delete(self, qid: str) -> dict[str, Any]:
        """Permanently delete a QuickSession and its `quick/<id>/` sandbox directory."""
        qf, rec = self._load(qid)
        term = str(rec.get("terminal") or "")
        if term:
            with contextlib.suppress(Exception):
                live, _ = self._is_term_live(term)
                if live:
                    self.ctx.hc.kill(term)
        machine = str(rec.get("machine") or "")
        if machine:
            self._cleanup_remote_quick_dir(qid, str(rec.get("cwd") or ""), machine)
        if qf.root.exists():
            shutil.rmtree(qf.root)
        return {"ok": True, "id": qid, "deleted": True}

    @staticmethod
    def _copy_work_tree(src_dir: Path, dst_dir: Path) -> list[str]:
        """Copy non-hidden sandbox files from `src_dir` into `dst_dir` and return relative paths."""
        copied: list[str] = []
        if not src_dir.is_dir():
            return copied
        dst_dir.mkdir(parents=True, exist_ok=True)
        for item in list_scratch_files(src_dir, limit=2000):
            rel = item["path"]
            src_f = src_dir / rel
            dst_f = dst_dir / rel
            dst_f.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_f, dst_f)
            copied.append(rel)
        return copied

    def promote(
        self,
        qid: str,
        *,
        name: str | None = None,
        folders: Sequence[str | Path] | None = None,
        kind: str | None = None,
        model: str | None = None,
        git_init: bool = False,
        keep_quick: bool = False,
        no_app_space: bool = False,
    ) -> dict[str, Any]:
        """Promote a QuickSession into a formal Project, migrating sandbox artifacts and session IDs."""
        qf, rec = self._load(qid)
        if rec.get("machine"):
            raise Refused(self._tr(
                f"remote quick session {qid} on {rec['machine']} cannot be promoted locally yet",
                f"远端机器 {rec['machine']} 上的无工作区会话 {qid} 暂不支持本机一键转正",
            ))
        if rec.get("promoted_to"):
            raise Refused(self._tr(
                f"quick session {qid} was already promoted to project {rec['promoted_to']}",
                f"无工作区会话 {qid} 已转正为项目 {rec['promoted_to']}",
            ))

        resolved_sess = self.resolve_agent_session(rec, persist=True)
        if resolved_sess:
            _, rec = self._load(qid)
        eff_name = " ".join(str(name or rec.get("title") or qid).split())
        folder_list = [Path(p).expanduser() for p in (folders or ())]

        migrated_files: list[str] = []
        docs_pending = False
        if folder_list:
            first_dir = folder_list[0]
            first_empty = (not first_dir.exists()) or (first_dir.is_dir() and not any(first_dir.iterdir()))
            if first_empty:
                first_dir.mkdir(parents=True, exist_ok=True)
                migrated_files = self._copy_work_tree(qf.work, first_dir)
                if git_init and not (first_dir / ".git").exists():
                    self.ctx.git.run(first_dir, "init")
            else:
                docs_pending = True
            start_folders: list[str | Path] = [str(p) for p in folder_list]
        else:
            start_folders = []
            docs_pending = True

        start_res = ManagerSessions(self.ctx).start(
            folders=start_folders,
            name=eff_name,
            kind=kind,
            model=model,
            no_app_space=no_app_space,
        )

        if docs_pending:
            proj_docs = self.ctx.home.project(start_res.slug).docs
            dst = (proj_docs / f"quick-{qid}") if folder_list else proj_docs
            migrated_files = self._copy_work_tree(qf.work, dst)

        # Collect all validated session descriptors/IDs for seamless token attribution migration.
        migrated_sessions: list[dict[str, Any]] = []
        seen_sids: set[str] = set()
        expected_kind = str(rec.get("kind") or "").strip()
        for cand in [resolved_sess, *(rec.get("prior_sessions") or [])]:
            if isinstance(cand, Mapping) and cand.get("id"):
                cand_kind = str(cand.get("kind") or expected_kind or "").strip()
                if expected_kind and cand_kind and cand_kind != expected_kind:
                    continue
                sid = str(cand["id"])
                if sid not in seen_sids:
                    seen_sids.add(sid)
                    migrated_sessions.append({
                        "kind": cand_kind,
                        "id": sid,
                        **({"path": str(cand["path"])} if cand.get("path") else {}),
                    })
            elif isinstance(cand, str) and cand.strip() and cand.strip() not in seen_sids:
                sid = cand.strip()
                seen_sids.add(sid)
                migrated_sessions.append({"kind": expected_kind, "id": sid})

        now_sec = self.ctx.clock.now_sec()

        def _attach_promoted_meta(pm_rec: dict[str, Any] | None) -> dict[str, Any] | None:
            if pm_rec is None:
                return None
            retired = list(pm_rec.get("retired_sessions") or [])
            existing_ids = {_session_id_of(x) for x in retired}
            for item in migrated_sessions:
                if item["id"] not in existing_ids:
                    retired.append(item)
                    existing_ids.add(item["id"])
            pm_rec["retired_sessions"] = retired
            promoted_list = list(pm_rec.get("promoted_from_quick") or [])
            promoted_list.append({
                "id": qid,
                "cwd": str(rec.get("cwd") or ""),
                "at": now_sec,
            })
            pm_rec["promoted_from_quick"] = promoted_list
            return pm_rec

        self.ctx.store.change_registration(start_res.slug, _attach_promoted_meta)

        prompts = read_prompts(qf, limit=20)
        prompt_lines = "\n".join(f"- {clip(str(p.get('text') or ''), 160)}" for p in prompts[-4:] if p.get("text"))
        file_lines = "\n".join(f"- {f}" for f in migrated_files[:20])
        summary_parts = [
            self._tr(
                f"Promoted from QuickSession {qid} ({rec.get('title') or qid}).",
                f"由无工作区会话 {qid}（{rec.get('title') or qid}）升级立项。",
            )
        ]
        if prompt_lines:
            summary_parts.append(self._tr("Recent prompts:\n", "最近提问：\n") + prompt_lines)
        if file_lines:
            summary_parts.append(self._tr("Migrated sandbox files:\n", "已迁移沙箱文件：\n") + file_lines)
        Conversation(self.ctx, start_res.cwd, slug=start_res.slug).record(
            "event",
            subtype="promoted_from_quick",
            quick_id=qid,
            text="\n\n".join(summary_parts),
            files=migrated_files,
        )

        if not keep_quick and rec.get("terminal"):
            live, _ = self._is_term_live(str(rec["terminal"]))
            if live:
                self.ctx.hc.kill(str(rec["terminal"]))

        def _mark_promoted(cur: dict[str, Any] | None) -> dict[str, Any] | None:
            if cur is None:
                return None
            cur["promoted_to"] = start_res.slug
            cur["updated_at"] = now_sec
            if not keep_quick:
                cur["status"] = "archived"
                cur["archived_at"] = cur.get("archived_at") or now_sec
                cur["terminal"] = ""
                cur["pane"] = ""
                cur["question"] = None
            return cur

        updated = change_session(qf, _mark_promoted)
        return {
            "ok": True,
            "id": qid,
            "slug": start_res.slug,
            "name": start_res.name,
            "display_name": start_res.display_name,
            "cwd": start_res.cwd,
            "terminal": start_res.terminal,
            "space_id": start_res.space_id,
            "migrated_files": migrated_files,
            "migrated_sessions": migrated_sessions,
            "session": updated,
        }

    # --- Hook integration helpers -------------------------------------------------------------------------------

    def identify_caller_session(self, *, cwd: str = "") -> str:
        """Return the QuickSession ID of the current hook caller, or ''."""
        env_qid = str((self.ctx.env or {}).get("DUDU_QUICK_SESSION") or "").strip()
        if valid_quick_id(env_qid) and read_session(self.ctx.home.quick_session(env_qid)) is not None:
            return env_qid
        term = str(self.ctx.hc_terminal or "")
        if term:
            info = self.ctx.hc.get_raw(term) or {}
            labels = info.get("labels") if isinstance(info, Mapping) else {}
            lbl_qid = str((labels or {}).get("quick") or "").strip() if isinstance(labels, Mapping) else ""
            if valid_quick_id(lbl_qid) and read_session(self.ctx.home.quick_session(lbl_qid)) is not None:
                return lbl_qid
        if cwd:
            try:
                cwd_real = Path(cwd).resolve()
                quick_real = self.ctx.home.quick.resolve()
                if quick_real in cwd_real.parents:
                    rel = cwd_real.relative_to(quick_real)
                    if rel.parts and valid_quick_id(rel.parts[0]):
                        cand = rel.parts[0]
                        if read_session(self.ctx.home.quick_session(cand)) is not None:
                            return cand
            except OSError:
                pass
        return ""

    @staticmethod
    def _build_session_descriptor(kind_hint: str, transcript_path: str, session_id: str) -> dict[str, Any] | None:
        sid = str(session_id or "").strip()
        path = str(transcript_path or "").strip()
        inferred = _infer_kind_from_path(path) if path else ""
        kind = inferred or str(kind_hint or "").strip()
        if not sid and path:
            p = Path(path)
            if p.parent.name == "logs" and p.parent.parent.name == ".system_generated":
                sid = p.parent.parent.parent.name
                kind = kind or "agy"
            elif kind == "pi" and p.suffix == ".jsonl":
                meta_sid, _ = _pi_meta_head(p) if p.is_file() else ("", "")
                sid = meta_sid or _pi_sid_from_path(p)
            elif p.suffix == ".jsonl":
                sid = p.stem
        if not sid and not path:
            return None
        if not kind:
            kind = "claude"
        out: dict[str, Any] = {"kind": kind}
        if sid:
            out["id"] = sid
        if path:
            out["path"] = path
        return out

    def handle_session_start(self, qid: str, *, transcript_path: str = "", session_id: str = "") -> None:
        """Record `agent_session` when a QuickSession's agent starts."""
        qf, rec = self._load(qid)
        raw_desc = self._build_session_descriptor(str(rec.get("kind") or ""), transcript_path, session_id)
        desc = self._validate_recorded_agent_session(rec, raw_desc, reader=self._sessions_reader(cache=False))
        if desc is None:
            return

        def _apply(cur: dict[str, Any] | None) -> dict[str, Any] | None:
            if cur is None or cur.get("agent_session") == desc:
                return None
            cur["agent_session"] = desc
            cur["updated_at"] = self.ctx.clock.now_sec()
            return cur

        change_session(qf, _apply)

    def record_question(
        self,
        qid: str,
        *,
        tool_name: str,
        tool_input: Mapping[str, Any],
        questions: Sequence[Mapping[str, Any]] = (),
    ) -> None:
        """Capture an interactive native question tool call onto `session.json` and mark `blocked`."""
        qf, _ = self._load(qid)
        now_sec = self.ctx.clock.now_sec()
        now_ms = int(float(self.ctx.clock.time()) * 1000)
        norm_questions = [
            {
                "header": str(q.get("header") or ""),
                "question": str(q.get("question") or ""),
                "options": [
                    {
                        "label": str(opt[0]),
                        "why": str(opt[1]),
                        "recommended": bool(opt[2]),
                    }
                    if isinstance(opt, (list, tuple)) and len(opt) >= 3
                    else dict(opt)
                    for opt in (q.get("options") or ())
                ],
            }
            for q in questions
        ]
        payload = {
            "tool": tool_name,
            "questions": norm_questions,
            "raw_input": dict(tool_input) if isinstance(tool_input, Mapping) else {},
            "asked_at": now_sec,
        }

        def _apply(cur: dict[str, Any] | None) -> dict[str, Any] | None:
            if cur is None:
                return None
            cur["question"] = payload
            if cur.get("status") != "archived":
                cur["status"] = "blocked"
            cur["updated_at"] = now_sec
            cur["last_active_ms"] = now_ms
            return cur

        change_session(qf, _apply)

    def handle_turn_hook(
        self,
        qid: str,
        *,
        event: str,
        transcript_path: str = "",
        session_id: str = "",
        last_message: str = "",
    ) -> None:
        """Sync `session.json` status and `agent_session` on `UserPromptSubmit` / `Stop` hooks."""
        del last_message
        qf, rec = self._load(qid)
        raw_desc = self._build_session_descriptor(str(rec.get("kind") or ""), transcript_path, session_id)
        desc = self._validate_recorded_agent_session(rec, raw_desc, reader=self._sessions_reader(cache=False))
        now_sec = self.ctx.clock.now_sec()
        now_ms = int(float(self.ctx.clock.time()) * 1000)

        def _apply(cur: dict[str, Any] | None) -> dict[str, Any] | None:
            if cur is None:
                return None
            if desc is not None:
                cur["agent_session"] = desc
            if cur.get("status") != "archived":
                if event == "UserPromptSubmit":
                    cur["status"] = "working"
                    cur["question"] = None
                elif event == "Stop":
                    cur["status"] = "blocked" if cur.get("question") else "idle"
            cur["updated_at"] = now_sec
            cur["last_active_ms"] = now_ms
            return cur

        change_session(qf, _apply)
