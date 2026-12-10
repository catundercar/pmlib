"""`QuickSessions(ctx)`: Layer 3 service for independent No Workspace / Quick Agents."""
from __future__ import annotations

import contextlib
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
from typing import Any, Iterable, Mapping, Sequence

from ..agents.base import agent_kinds, build_agent_kind, launch_wrap, normalize_session_kind
from ..agents.codex_hooks import inject_codex_hook_args
from ..agents.profiles import WorkerSpec, fable_fallback, resolve_worker_spec
from ..agents.sessions import (
    PENDING_PROMPT_IDLE_GRACE_MS,
    QUESTION_TOOLS,
    claude_folder,
    extract_pending_question,
    first_cwd,
    pi_folder,
    pm_sessions,
    sessions_reader,
)
from ..context import Context
from ..errors import NotFound, Refused, SecretDetected
from ..events.deliver import Delivery
from ..home import QuickSessionFiles
from ..manager.service import ManagerSessions
from ..messaging.address import LogicalAddress
from ..messaging.envelope import strip_internal_protocol
from ..messaging.principal import Principal
from ..messaging.transports.remote_hc import RemoteHcTransport
from ..messaging.typist import drain_endpoint, endpoint_mailbox, interrupt_endpoint
from ..osutil import clip, unfailing
from ..project.conversation import Conversation
from ..project.project import ProjectRegistry, project_display_name
from ..project.turn_state import TurnTracker
from ..secrets.scan import scan_text
from ..store import LockTimeoutError, file_lock, local_tz_offset, project_folders, registration_slug
from ..terminals.hc import is_shell_terminal
from ..terminals.screen import agy_confirmation_menu, is_hook_review_dialog, known_prompt_action
from ..workers.lifecycle import term_status
from ..workers.send import (
    deliver_failure_reason,
    deliver_now_for,
    is_trusted_dir,
    queue_send_for,
    send_reactions_for,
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
    count_failed_prompts_by_msg_id,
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
    update_prompt_delivery,
    validate_msg_id,
    validate_rel_path,
    valid_quick_id,
    write_session,
    append_prompt,
)

_QUICK_SPEC_KEYS = ("profile", "kind", "model", "effort", "advisor")
_QUICK_CREATE_LOCK_TIMEOUT = 90.0
_QUICK_SEND_LOCK_TIMEOUT = 90.0
_PROMPT_TS_RE = re.compile(
    r"^(\d{4}-\d{2}-\d{2})[T ](\d{2}:\d{2}:\d{2})(?:\.(\d+))?(Z|z|[+-]\d{2}:?\d{2})?$"
)
_PROMPT_TS_MIN_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})[T ](\d{2}:\d{2})$")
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


def _parse_stamp_ms(val: Any) -> int | None:
    """Parse an epoch timestamp or ISO/local datetime string into UTC epoch milliseconds."""
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        if val <= 0:
            return None
        return int(val if val >= 1e11 else val * 1000)
    if not isinstance(val, str):
        return None
    raw = val.strip()
    if not raw:
        return None
    m = _PROMPT_TS_RE.fullmatch(raw)
    if m:
        try:
            dt = datetime.datetime.strptime(f"{m.group(1)} {m.group(2)}", "%Y-%m-%d %H:%M:%S")
        except ValueError:
            return None
        micro = int(((m.group(3) or "") + "000000")[:6])
        dt = dt.replace(microsecond=micro)
        zone = m.group(4)
        if zone:
            if zone in ("Z", "z"):
                tz = datetime.timezone.utc
            else:
                sign = -1 if zone[0] == "-" else 1
                digits = zone[1:].replace(":", "")
                minutes = int(digits[:2]) * 60 + int(digits[2:4])
                tz = datetime.timezone(datetime.timedelta(minutes=sign * minutes))
            dt = dt.replace(tzinfo=tz)
        return int(dt.timestamp() * 1000)
    m_min = _PROMPT_TS_MIN_RE.fullmatch(raw)
    if m_min:
        try:
            dt = datetime.datetime.strptime(f"{m_min.group(1)} {m_min.group(2)}", "%Y-%m-%d %H:%M")
        except ValueError:
            return None
        return int(dt.timestamp() * 1000)
    return None


def _prompt_ts_ms(prompt: Mapping[str, Any]) -> int | None:
    """Return a prompt record's delivery timestamp in UTC epoch milliseconds, if available."""
    for key in ("ts_ms", "ts", "at"):
        parsed = _parse_stamp_ms(prompt.get(key))
        if parsed is not None:
            return parsed
    return None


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


class _TerminalNameTaken(Refused):
    """Internal marker raised when `hc run --name quick-<id>` fails with `name_taken`."""


def _format_hc_error(err: Mapping[str, Any] | None) -> str:
    if not isinstance(err, Mapping):
        return ""
    inner = err.get("error") if isinstance(err.get("error"), Mapping) else err
    kind = str(inner.get("kind") or "").strip()
    msg = str(inner.get("message") or "").strip()
    if kind and msg and msg != kind:
        return f"{kind}: {msg}"
    return msg or kind


class QuickSessions:
    """Layer 3 service owning independent No Workspace / Quick Agent sessions."""

    def __init__(self, ctx: Context) -> None:
        self.ctx = ctx

    def _tr(self, en: str, zh: str) -> str:
        return self.ctx.config.tr(en, zh) if self.ctx.config is not None else en

    def _scan_secret_inputs(self, *texts: str, project_slug: str = "") -> None:
        """Reject suspected plaintext secrets before persisting or delivering quick session text."""
        scope = f"project:{project_slug}" if project_slug else "global"
        findings: list[dict[str, Any]] = []
        for raw in texts:
            if raw:
                findings.extend(scan_text(str(raw), scope=scope))
        if findings:
            refs = ", ".join(dict.fromkeys(str(f["suggested_ref"]) for f in findings))
            raise SecretDetected(
                findings,
                self._tr(
                    f"suspected secret detected ({len(findings)} match(es); suggested: {refs}). "
                    "Use `pm.py secret set` or the app secret form instead.",
                    f"检测到疑似密钥（{len(findings)} 处；建议句柄：{refs}）。"
                    "请改用 `pm.py secret set` 或 app 安全表单录入后再用句柄引用。",
                ),
            )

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

    def _is_pm_caller(self) -> bool:
        """True when invoked from a registered PM terminal (read-only observer for QuickSessions)."""
        caller = getattr(self.ctx, "caller", None)
        if caller is not None and getattr(caller, "terminal", ""):
            labels = getattr(caller, "labels", None)
            if isinstance(labels, Mapping) and labels.get("pm"):
                return True
        term = str(getattr(self.ctx, "hc_terminal", "") or (self.ctx.env or {}).get("HC_TERMINAL_ID") or "").strip()
        if term:
            info = self.ctx.hc.get_raw(term)
            labels = info.get("labels") if isinstance(info, Mapping) else None
            if isinstance(labels, Mapping) and labels.get("pm"):
                return True
        return False

    def _resolve_project_ref(self, project: str, *, allow_archived: bool = False) -> dict[str, Any]:
        """Resolve a project slug/name/folder to its registered project metadata."""
        raw = str(project or "").strip()
        if not raw:
            raise ValueError("project slug must not be empty")
        slug = ProjectRegistry(self.ctx).resolve_project_slug(raw)
        reg = self.ctx.store.registration(slug) if slug else None
        if reg is None:
            raise NotFound(self._tr(f"no project {raw}", f"找不到项目 {raw}"))
        if not allow_archived and reg.get("archived"):
            raise Refused(self._tr(f"project {slug} is archived", f"项目 {slug} 已归档"))
        repo = str(reg.get("repo") or "")
        folders = project_folders(reg)
        display = project_display_name(reg, repo)
        return {
            "slug": slug,
            "name": display or slug,
            "repo": repo,
            "folders": folders,
            "machine": str(reg.get("machine") or ""),
            "registration": reg,
        }

    def _project_context_for_record(self, rec: Mapping[str, Any]) -> dict[str, Any] | None:
        """Build lightweight linked-project context for `rec`, or None when unlinked."""
        slug = str(rec.get("project_slug") or "").strip()
        if not slug:
            return None
        reg = self.ctx.store.registration(slug)
        if reg is not None:
            repo = str(reg.get("repo") or "")
            return {
                "slug": slug,
                "name": project_display_name(reg, repo) or slug,
                "repo": repo,
                "folders": project_folders(reg),
                "machine": str(reg.get("machine") or ""),
            }
        return {
            "slug": slug,
            "name": str(rec.get("project_name") or "").strip() or slug,
            "repo": "",
            "folders": [],
            "machine": "",
        }

    def _project_names_index(self) -> dict[str, str]:
        """Return `{slug: display_name}` for registered projects to avoid repeated disk lookups."""
        out: dict[str, str] = {}
        for reg in self.ctx.store.registrations():
            slug = registration_slug(reg)
            if slug:
                out[slug] = project_display_name(reg, str(reg.get("repo") or "")) or slug
        return out

    def _guidance_text(
        self,
        work_dir: str,
        *,
        project_ctx: Mapping[str, Any] | None = None,
        machine: str = "",
    ) -> str:
        cmd = self.ctx.procs.pm_command()
        if not project_ctx:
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
        proj_slug = str(project_ctx.get("slug") or "")
        proj_name = str(project_ctx.get("name") or proj_slug)
        same_host = (not machine) or (str(project_ctx.get("machine") or "") == machine)
        folders = list(project_ctx.get("folders") or ()) if same_host else []
        folder_lines = "\n".join(
            f"  - {f.get('alias') or Path(str(f.get('path') or '')).name}: {f.get('path')}"
            for f in folders
            if isinstance(f, Mapping) and f.get("path")
        )
        en_folders = (
            f"- Readable project folders:\n{folder_lines}"
            if folder_lines
            else "- Linked project currently has no local folders attached."
        )
        zh_folders = (
            f"- 可读取的项目目录上下文：\n{folder_lines}"
            if folder_lines
            else "- 该关联项目当前未挂载本地目录。"
        )
        return self._tr(
            f"[Temporary Session · Project {proj_name} ({proj_slug})] You are running in an isolated sandbox directory: {work_dir}\n"
            f"- Linked project: {proj_name} ({proj_slug}).\n"
            f"{en_folders}\n"
            f"- You may read files under the linked project folders for context; write any scripts, drafts, or scratch reports inside {work_dir}.\n"
            "- Do not modify project repositories, create tasks/branches/worktrees, or contact the PM unless the user explicitly asks; this session is independent of the PM's context.\n"
            f"- Check personal preferences with `{cmd} recall` if needed; use your native question tool (`AskUserQuestion` / `ask_question` / `request_user_input`) when the user needs to choose.",
            f"【临时会话 · 关联项目 {proj_name}（{proj_slug}）】你当前运行在独立沙箱目录：{work_dir}\n"
            f"- 关联项目：{proj_name}（{proj_slug}）。\n"
            f"{zh_folders}\n"
            f"- 你可以读取上述项目目录中的代码或文档进行讨论；生成的草稿、脚本与临时报告请写在沙箱目录 {work_dir} 内。\n"
            "- 未经用户明确要求，不要修改项目代码仓、不要创建任务/分支/worktree、也不要打扰 PM；本会话独立于项目 PM 上下文。\n"
            f"- 需要查用户个人偏好记忆时可运行 `{cmd} recall`；需要用户拍板做选择时直接调用原生提问工具（`AskUserQuestion` / `ask_question` / `request_user_input`）。",
        )

    def _project_context_note(self, project_ctx: Mapping[str, Any], *, machine: str = "") -> str:
        """Compact one-time context note injected on the next turn after mid-session `quick link`."""
        proj_slug = str(project_ctx.get("slug") or "")
        proj_name = str(project_ctx.get("name") or proj_slug)
        same_host = (not machine) or (str(project_ctx.get("machine") or "") == machine)
        folders = list(project_ctx.get("folders") or ()) if same_host else []
        folder_desc = ", ".join(
            f"{f.get('alias') or Path(str(f.get('path') or '')).name}: {f.get('path')}"
            for f in folders
            if isinstance(f, Mapping) and f.get("path")
        )
        if folder_desc:
            return self._tr(
                f"[Linked to project {proj_name} ({proj_slug}); readable folders: {folder_desc}. Do not modify repo files or create tasks/branches unless asked.]",
                f"【已关联项目 {proj_name}（{proj_slug}）；可读目录：{folder_desc}。未经明确要求不要修改代码仓或创建任务/分支。】",
            )
        return self._tr(
            f"[Linked to project {proj_name} ({proj_slug}). Independent temporary session; do not create tasks/branches unless asked.]",
            f"【已关联项目 {proj_name}（{proj_slug}）。独立临时会话，未经明确要求不要创建任务/分支。】",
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

    def _format_spawn_error(self, *, qid: str, machine: str, err: Mapping[str, Any] | None) -> str:
        detail = _format_hc_error(err)
        if detail:
            if machine:
                return self._tr(
                    f"could not start quick agent terminal on {machine} ({detail})",
                    f"无法在 {machine} 上启动无工作区 Agent 终端（{detail}）",
                )
            return self._tr(
                f"could not start quick agent terminal ({detail})",
                f"无法启动无工作区 Agent 终端（{detail}）",
            )
        running = False
        with contextlib.suppress(Exception):
            st = self.ctx.hc.server_status()
            running = bool(isinstance(st, Mapping) and st.get("running"))
        if running:
            if machine:
                return self._tr(
                    f"could not start quick agent terminal on {machine} (herdr-core returned no terminal address)",
                    f"无法在 {machine} 上启动无工作区 Agent 终端（herdr-core 未返回终端地址）",
                )
            return self._tr(
                f"could not start quick agent terminal (herdr-core is running, but hc run for quick-{qid} returned no terminal address)",
                f"无法启动无工作区 Agent 终端（herdr-core 运行中，但 hc run 未返回 quick-{qid} 的终端地址）",
            )
        if machine:
            return self._tr(
                f"could not start quick agent terminal on {machine} (is herdr-core running?)",
                f"无法在 {machine} 上启动无工作区 Agent 终端（herdr-core 是否在运行？）",
            )
        return self._tr(
            "could not start quick agent terminal (is herdr-core running?)",
            "无法启动无工作区 Agent 终端（herdr-core 是否在运行？）",
        )

    def _format_probe_error(self, *, term: str, err: Mapping[str, Any] | None) -> str:
        detail = _format_hc_error(err)
        if detail:
            return self._tr(
                f"could not verify quick agent terminal hc:{term} ({detail})",
                f"无法确认无工作区 Agent 终端 hc:{term} 的存活状态（{detail}）",
            )
        return self._tr(
            f"could not verify quick agent terminal hc:{term} (is herdr-core running?)",
            f"无法确认无工作区 Agent 终端 hc:{term} 的存活状态（herdr-core 是否在运行？）",
        )

    def _spawn_agent(
        self,
        qid: str,
        work_dir: str,
        argv: Sequence[str],
        *,
        kind: str,
        machine: str = "",
        project_slug: str = "",
    ) -> tuple[str, str]:
        if not machine:
            home_dir = Path.home().resolve()
            if Path(work_dir).resolve() == home_dir:
                raise Refused("quick sandbox cwd cannot be user home (~)")
        cfg = self.ctx.config.read() if self.ctx.config is not None else {}
        launch_argv = (
            inject_codex_hook_args(self.ctx, kind, argv, work_dir, work_dir)
            if not machine and kind == "codex"
            else argv
        )
        wrapped = launch_wrap(kind, launch_argv, cfg=cfg)
        env = self.ctx.procs.clean_session_env()
        env["DUDU_QUICK_SESSION"] = qid
        labels: list[str] = [f"quick={qid}", "dudu.role=quick"]
        if project_slug:
            labels.append(f"quick.project={project_slug}")
        kw: dict[str, Any] = {"on": machine} if machine else {}
        made = self.ctx.hc.start_terminal(f"quick-{qid}", work_dir, wrapped, (), labels=tuple(labels), env=env, **kw)
        if not made:
            raw_err = getattr(self.ctx.hc, "last_start_error", None)
            err_map = raw_err if isinstance(raw_err, Mapping) else None
            msg = self._format_spawn_error(qid=qid, machine=machine, err=err_map)
            if err_map is not None and str(err_map.get("kind") or "").strip() == "name_taken":
                raise _TerminalNameTaken(msg)
            raise Refused(msg)
        term = made if (not machine or "/" in made) else f"{machine}/{made}"
        return term, f"hc:{term}"

    def _has_startup_prompt(self, term: str, *, allow_trust: bool, kind: str) -> bool:
        """True only when `term`'s active bottom viewport shows a verified interactive trust/update/hook dialog."""
        screen = self.ctx.hc.read(term)
        if not screen:
            return False
        return bool(
            is_hook_review_dialog(screen)
            or agy_confirmation_menu(screen, agent_kind=kind)
            or known_prompt_action(screen, allow_trust=allow_trust)[1]
        )

    def _confirm_startup_prompts(
        self,
        qf: QuickSessionFiles,
        term: str,
        *,
        kind: str = "",
        work_dir: str = "",
        async_send: bool = False,
        msg_id: str = "",
        delivery_id: str = "",
    ) -> dict[str, Any]:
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
                quick_id=qf.root.name,
                msg_id=msg_id,
                delivery_id=delivery_id,
            )
            return {"ok": True, "blocked_reason": ""}
        # Short sync window (<= 5s): confirm any startup trust/update dialog, and release as soon as the agent
        # reports status or renders non-empty output without blocking 60s on hooks.
        seen: dict[str, Any] = {}
        ok = send_when_ready_for(
            self.ctx,
            term,
            "",
            tries=10,
            pause=0.5,
            strict=False,
            trust=trust_dir,
            stop_on_exit=True,
            kind=kind,
            seen=seen,
        )
        blocked_reason = ""
        if not ok:
            if seen.get("hook_review"):
                blocked_reason = "hook_review"
            elif seen.get("agy_dialog"):
                blocked_reason = str(seen["agy_dialog"])
        return {"ok": ok, "blocked_reason": blocked_reason}

    def _deliver_to_terminal(
        self,
        qf: QuickSessionFiles,
        term: str,
        text: str,
        *,
        kind: str = "",
        work_dir: str = "",
        msg_id: str = "",
        delivery_id: str = "",
        attempt: int = 1,
        async_send: bool = False,
        freshly_spawned: bool = False,
    ) -> str:
        ep = worker_endpoint(term, kind=kind)
        if ep is None:
            raise Refused(self._tr(f"invalid terminal address {term!r}", f"无效终端地址 {term!r}"))
        idem_key = ""
        if msg_id:
            mb = endpoint_mailbox(self.ctx, ep)
            cur_attempt = max(1, int(attempt))
            while True:
                cand_key = f"quick:{qf.root.name}:{msg_id}" if cur_attempt <= 1 else f"quick:{qf.root.name}:{msg_id}:r{cur_attempt}"
                existing_item = mb.get_by_key(cand_key)
                if existing_item is None or existing_item.state not in ("failed", "expired"):
                    idem_key = cand_key
                    break
                cur_attempt += 1
        trust_dir = work_dir or str(qf.work)
        allow_trust = is_trusted_dir(self.ctx, trust_dir, term=term)
        strict = kind in ("claude", "codex")
        needs_ready_wait = freshly_spawned or self._has_startup_prompt(term, allow_trust=allow_trust, kind=kind)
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
                quick_id=qf.root.name,
                msg_id=msg_id,
                delivery_id=delivery_id,
            )
            return "queued"
        if async_send:
            env = terminal_envelope(
                self.ctx,
                text,
                kind="cmd.send",
                target=term,
                idempotency_key=idem_key,
                cause={
                    "quick_id": qf.root.name,
                    "msg_id": msg_id,
                    "delivery_id": delivery_id,
                    "react": True,
                },
            )
            queue_send_for(self.ctx, term, env)
            return "queued"
        if needs_ready_wait:
            seen: dict[str, Any] = {}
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
                seen=seen,
            )
            if not ok:
                if seen.get("hook_review"):
                    raise Refused(self._tr(
                        f"quick agent in hc:{term} is blocked on Codex Hooks need review; open Review hooks in hc:{term}",
                        f"hc:{term} 中的无工作区 Agent 卡在 Codex Hooks need review；请在 hc:{term} 中打开 Review hooks 核验",
                    ))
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
            idempotency_key=idem_key,
            cause={"quick_id": qf.root.name},
        )
        out = deliver_now_for(self.ctx, ep, env, timeout_s=60.0)
        if out.status != "typed":
            if self._has_startup_prompt(term, allow_trust=allow_trust, kind=kind):
                seen_retry: dict[str, Any] = {}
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
                    seen=seen_retry,
                )
                if ok:
                    return "delivered"
                if seen_retry.get("hook_review"):
                    raise Refused(self._tr(
                        f"quick agent in hc:{term} is blocked on Codex Hooks need review; open Review hooks in hc:{term}",
                        f"hc:{term} 中的无工作区 Agent 卡在 Codex Hooks need review；请在 hc:{term} 中打开 Review hooks 核验",
                    ))
            raise Refused(deliver_failure_reason(self.ctx, out, term))
        return "delivered"

    def deliver_ready_for_quick(
        self,
        qid: str,
        term: str,
        text: str,
        *,
        kind: str = "",
        trust: str = "",
        strict: bool = False,
        stop_on_exit: bool = True,
        msg_id: str = "",
        delivery_id: str = "",
    ) -> bool:
        """Background `_deliver-ready` runner for QuickSession async sends; persists delivered/failed receipt."""
        seen: dict[str, Any] = {}
        ok = send_when_ready_for(
            self.ctx,
            term,
            text,
            tries=30,
            pause=2.0,
            strict=strict,
            trust=trust or None,
            stop_on_exit=stop_on_exit,
            kind=kind,
            seen=seen,
        )
        now_ms = int(float(self.ctx.clock.time()) * 1000)
        now_sec = self.ctx.clock.now_sec()
        qf = self.ctx.home.quick_session(qid) if valid_quick_id(qid) else None
        if ok:
            update_prompt_delivery(
                self.ctx.home,
                qid,
                msg_id=msg_id,
                delivery_id=delivery_id,
                terminal=term,
                status="delivered",
                now_ms=now_ms,
            )
            if qf is not None and qf.session.is_file():
                def _clear_startup_block(cur: dict[str, Any] | None) -> dict[str, Any] | None:
                    if cur is None or cur.get("status") != "blocked" or cur.get("question"):
                        return None
                    if not cur.get("blocked_reason"):
                        return None
                    cur["status"] = "working"
                    cur.pop("blocked_reason", None)
                    cur["updated_at"] = now_sec
                    return cur

                change_session(qf, _clear_startup_block)
            return True

        blocked_reason = ""
        probe_state = ""
        if seen.get("hook_review"):
            blocked_reason = "hook_review"
            err = self._tr(
                f"quick agent in hc:{term} is blocked on Codex Hooks need review",
                f"hc:{term} 中的无工作区 Agent 卡在 Codex Hooks need review",
            )
        elif seen.get("agy_dialog"):
            blocked_reason = str(seen["agy_dialog"])
            err = self._tr(
                f"quick agent in hc:{term} is blocked on startup dialog ({blocked_reason})",
                f"hc:{term} 中的无工作区 Agent 卡在启动弹窗（{blocked_reason}）",
            )
        else:
            probe_state, _ = self._probe_terminal_state(term)
            if probe_state in ("gone", "exited"):
                err = self._tr(
                    f"quick terminal hc:{term} exited before delivery",
                    f"无工作区终端 hc:{term} 在消息送达前已退出",
                )
            else:
                err = self._tr(
                    f"quick agent in hc:{term} did not become ready in time",
                    f"hc:{term} 中的无工作区 Agent 未及时就绪",
                )

        update_prompt_delivery(
            self.ctx.home,
            qid,
            msg_id=msg_id,
            delivery_id=delivery_id,
            terminal=term,
            status="failed",
            error=err,
            blocked_reason=blocked_reason,
            now_ms=now_ms,
        )
        if qf is not None and qf.session.is_file():
            def _record_fail(cur: dict[str, Any] | None) -> dict[str, Any] | None:
                if cur is None or cur.get("status") == "archived" or cur.get("archived_at"):
                    return None
                if blocked_reason:
                    cur["status"] = "blocked"
                    cur["blocked_reason"] = blocked_reason
                    cur["updated_at"] = now_sec
                    return cur
                if probe_state in ("gone", "exited") and str(cur.get("terminal") or "") == term:
                    cur["terminal"] = ""
                    cur["pane"] = ""
                    cur["status"] = "idle"
                    cur["updated_at"] = now_sec
                    return cur
                if cur.get("status") == "working":
                    cur["status"] = "idle"
                    cur["updated_at"] = now_sec
                    return cur
                return None

            change_session(qf, _record_fail)
        return False

    def _probe_terminal_state(self, term: str) -> tuple[str, dict[str, Any] | None]:
        """Real-time `hc get` probe returning `(state, info)` where state is `live`, `exited`, `gone`, or `unknown`."""
        if not term:
            return "gone", None
        info = self.ctx.hc.get_raw(term, errors=True)
        if not isinstance(info, Mapping):
            return "unknown", None
        err = info.get("error")
        if err:
            kind = str(err.get("kind") or "").strip() if isinstance(err, Mapping) else ""
            if kind == "not_found":
                return "gone", dict(info)
            return "unknown", dict(info)
        state = str(info.get("state") or "").strip()
        if state == "live":
            return "live", dict(info)
        if state:
            return "exited", dict(info)
        return "unknown", dict(info)

    def _is_term_live(self, term: str) -> tuple[bool, Mapping[str, Any] | None]:
        probe_state, info = self._probe_terminal_state(term)
        return probe_state == "live", info

    @staticmethod
    def _matches_quick_terminal(qid: str, machine: str, addr: str, row: Mapping[str, Any]) -> tuple[bool, int]:
        """Return `(matched, priority)` for a live terminal row belonging to `(qid, machine)`."""
        if not qid or not addr:
            return False, 0
        row_state = str(row.get("state") or "live").strip()
        if row_state != "live":
            return False, 0
        addr_machine = addr.split("/", 1)[0] if "/" in addr else ""
        if addr_machine != machine:
            return False, 0
        labels = row.get("labels") if isinstance(row.get("labels"), Mapping) else None
        if labels is not None:
            lbl_qid = str(labels.get("quick") or "").strip()
            if lbl_qid:
                return (True, 2) if lbl_qid == qid else (False, 0)
        if str(row.get("name") or "").strip() == f"quick-{qid}":
            return True, 1
        return False, 0

    @classmethod
    def _match_live_quick_rows(
        cls,
        qid: str,
        machine: str,
        rows_map: Mapping[str, Any],
    ) -> list[tuple[str, Mapping[str, Any]]]:
        """Return matching live terminals for `(qid, machine)` sorted by match priority then address."""
        scored: list[tuple[int, str, Mapping[str, Any]]] = []
        for raw_addr, raw_row in rows_map.items():
            row = raw_row.raw if hasattr(raw_row, "raw") else raw_row
            if not isinstance(row, Mapping):
                continue
            addr = str(raw_addr or row.get("address") or row.get("id") or "").strip()
            matched, prio = cls._matches_quick_terminal(qid, machine, addr, row)
            if matched:
                scored.append((-prio, addr, row))
        scored.sort(key=lambda item: (item[0], item[1]))
        return [(addr, row) for _, addr, row in scored]

    def _find_live_quick_terminal(
        self,
        qid: str,
        *,
        machine: str = "",
        live_rows: Mapping[str, Any] | None = None,
    ) -> tuple[str, dict[str, Any]] | None:
        """Discover and real-time verify an existing live terminal owned by QuickSession `qid` on `machine`."""
        expected_name = f"quick-{qid}"
        query_name = f"{machine}/{expected_name}" if machine else expected_name
        probe_state, info = self._probe_terminal_state(query_name)
        if probe_state == "live" and info is not None:
            raw_addr = str(info.get("address") or info.get("id") or "").strip()
            if raw_addr:
                cand_addr = raw_addr if (not machine or "/" in raw_addr) else f"{machine}/{raw_addr}"
                matched, _ = self._matches_quick_terminal(qid, machine, cand_addr, info)
                if matched and not is_shell_terminal(info):
                    return cand_addr, info

        if live_rows is None:
            fetched = self.ctx.hc.live_rows()
            if fetched is None:
                return None
            rows_map: Mapping[str, Any] = {k: v.raw for k, v in fetched.items()}
        else:
            rows_map = live_rows

        for cand_addr, _ in self._match_live_quick_rows(qid, machine, rows_map):
            c_state, c_info = self._probe_terminal_state(cand_addr)
            if c_state != "live" or c_info is None:
                continue
            raw_addr = str(c_info.get("address") or c_info.get("id") or cand_addr).strip()
            eff_addr = raw_addr if (not machine or "/" in raw_addr) else f"{machine}/{raw_addr}"
            matched, _ = self._matches_quick_terminal(qid, machine, eff_addr, c_info)
            if matched and not is_shell_terminal(c_info):
                return eff_addr, c_info
        return None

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
        project: str = "",
        attachments: Sequence[str | Path] = (),
        msg_id: str = "",
        async_send: bool = False,
    ) -> dict[str, Any]:
        """Create a new QuickSession sandbox (optionally linked to a project), launch its 1-hop agent, and send the opening message."""
        clean_msg_id = validate_msg_id(msg_id) if msg_id else ""
        clean_text = str(text or "").strip()
        clean_machine = str(machine or "").strip()
        if clean_machine == "local":
            clean_machine = ""
        clean_project = str(project or "").strip()
        project_ctx = self._resolve_project_ref(clean_project) if clean_project else None
        self._scan_secret_inputs(
            clean_text,
            str(title or ""),
            project_slug=project_ctx["slug"] if project_ctx is not None else "",
        )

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
                        "project_slug": existing.get("project_slug"),
                        "project_name": existing.get("project_name"),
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
            blocked_reason = ""
            work_dir = ""
            att_meta: list[dict[str, Any]] = []
            proj_slug = project_ctx["slug"] if project_ctx is not None else ""
            delivery_id = f"qdel-{qid}-{now_ms}-{os.urandom(2).hex()}" if (clean_text and async_send) else ""
            prompt_appended = False
            try:
                qf.ensure()
                work_dir = self._ensure_remote_sandbox(qid, clean_machine) if clean_machine else str(qf.work)
                att_meta = copy_attachments(qf, attachments) if attachments else []
                if clean_text:
                    guidance = self._guidance_text(work_dir, project_ctx=project_ctx, machine=clean_machine)
                    agent = self._agent_kind_obj(spec.kind)
                    inline_guidance = "" if spec.kind == "claude" else guidance
                    delivered_text = self._format_user_prompt(
                        clean_text,
                        attachments=att_meta,
                        inline_guidance=inline_guidance,
                    )
                    if agent.takes_prompt:
                        argv = self._build_start_argv(spec, guidance=guidance, prompt_text=delivered_text)
                        term, pane = self._spawn_agent(
                            qid, work_dir, argv, kind=spec.kind, machine=clean_machine,
                            **({"project_slug": proj_slug} if proj_slug else {}),
                        )
                        if async_send:
                            append_prompt(qf, {
                                "seq": 1,
                                "msg_id": clean_msg_id,
                                "delivery_id": delivery_id,
                                "delivery_status": "queued",
                                "text": clean_text,
                                "attachments": att_meta,
                                "terminal": term,
                                "ts": self.ctx.clock.now_sec(),
                                "ts_ms": int(float(self.ctx.clock.time()) * 1000),
                            })
                            prompt_appended = True
                        startup = self._confirm_startup_prompts(
                            qf,
                            term,
                            kind=spec.kind,
                            work_dir=work_dir,
                            async_send=async_send,
                            msg_id=clean_msg_id,
                            delivery_id=delivery_id,
                        )
                        if startup.get("blocked_reason"):
                            delivery_status = "blocked"
                            blocked_reason = str(startup["blocked_reason"])
                        else:
                            delivery_status = "started"
                    else:
                        argv = self._build_start_argv(spec, guidance=guidance, prompt_text=None)
                        term, pane = self._spawn_agent(
                            qid, work_dir, argv, kind=spec.kind, machine=clean_machine,
                            **({"project_slug": proj_slug} if proj_slug else {}),
                        )
                        if async_send:
                            append_prompt(qf, {
                                "seq": 1,
                                "msg_id": clean_msg_id,
                                "delivery_id": delivery_id,
                                "delivery_status": "queued",
                                "text": clean_text,
                                "attachments": att_meta,
                                "terminal": term,
                                "ts": self.ctx.clock.now_sec(),
                                "ts_ms": int(float(self.ctx.clock.time()) * 1000),
                            })
                            prompt_appended = True
                        delivery_status = self._deliver_to_terminal(
                            qf,
                            term,
                            delivered_text,
                            kind=spec.kind,
                            work_dir=work_dir,
                            msg_id=clean_msg_id,
                            delivery_id=delivery_id,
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

            delivered_sec = self.ctx.clock.now_sec()
            delivered_ms = int(float(self.ctx.clock.time()) * 1000)
            started_turn = bool(clean_text) and delivery_status != "blocked"
            if started_turn and not prompt_appended:
                append_prompt(qf, {
                    "seq": 1,
                    "msg_id": clean_msg_id,
                    "delivery_status": "delivered",
                    "text": clean_text,
                    "attachments": att_meta,
                    "terminal": term,
                    "ts": delivered_sec,
                    "ts_ms": delivered_ms,
                })

            record: dict[str, Any] = {
                "id": qid,
                "title": eff_title,
                "title_source": title_source,
                "status": "blocked" if delivery_status == "blocked" else ("working" if clean_text else "idle"),
                "profile": spec.profile,
                "kind": spec.kind,
                "model": spec.model,
                "effort": spec.effort,
                "machine": clean_machine,
                "terminal": term,
                "pane": pane,
                "cwd": work_dir,
                "project_slug": project_ctx["slug"] if project_ctx is not None else None,
                "project_name": project_ctx["name"] if project_ctx is not None else None,
                "agent_session": None,
                "prior_sessions": [],
                "turn_count": 1 if started_turn else 0,
                "scratch_files_count": 0,
                "question": None,
                "created_at": now_sec,
                "updated_at": delivered_sec,
                "last_active_ms": delivered_ms,
                "archived_at": None,
                "promoted_to": None,
            }
            if blocked_reason:
                record["blocked_reason"] = blocked_reason
            if project_ctx is not None:
                record["project_linked_at"] = now_sec
                if started_turn:
                    record["project_context_synced_slug"] = project_ctx["slug"]
            if clean_msg_id and started_turn:
                record["first_msg_id"] = clean_msg_id
            if spec.advisor:
                record["advisor"] = spec.advisor
            write_session(qf, record)
            resp: dict[str, Any] = {
                "ok": True,
                "deduped": False,
                "id": qid,
                "status": delivery_status,
                "terminal": term,
                "pane": pane,
                "cwd": work_dir,
                "project_slug": record["project_slug"],
                "project_name": record["project_name"],
                "session": record,
            }
            if blocked_reason:
                resp["blocked_reason"] = blocked_reason
            return resp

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
            self._scan_secret_inputs(
                clean_text,
                str(question or ""),
                project_slug=str(rec.get("project_slug") or ""),
            )
            if rec.get("status") == "archived" or rec.get("archived_at"):
                raise Refused(self._tr(
                    f"quick session {qid} is archived; restore it first",
                    f"无工作区会话 {qid} 已归档；请先恢复后再发送",
                ))
            existing_prompt = find_prompt_by_msg_id(qf, clean_msg_id) if clean_msg_id else None
            if existing_prompt is not None:
                existing_status = str(existing_prompt.get("delivery_status") or "").strip()
                if not async_send and existing_status == "queued":
                    existing_term = str(existing_prompt.get("terminal") or rec.get("terminal") or "").strip()
                    ep_existing = worker_endpoint(existing_term, kind=str(rec.get("kind") or "")) if existing_term else None
                    if ep_existing is not None:
                        mb_existing = endpoint_mailbox(self.ctx, ep_existing)
                        stuck_ids = [
                            it.envelope.env_id
                            for it in mb_existing.pending_for_endpoint(ep_existing.uid)
                            if it.state == "accepted"
                            and (
                                (
                                    isinstance(it.envelope.cause, Mapping)
                                    and str(it.envelope.cause.get("quick_id") or "") == qid
                                    and str(it.envelope.cause.get("msg_id") or "") == clean_msg_id
                                )
                                or str(it.envelope.idempotency_key or "") == f"quick:{qid}:{clean_msg_id}"
                            )
                        ]
                        if stuck_ids:
                            probe_state, _ = self._probe_terminal_state(existing_term)
                            if probe_state == "live":
                                on_typed, on_failed = send_reactions_for(
                                    self.ctx, ep_existing.hc_target or ep_existing.terminal
                                )
                                drain_endpoint(
                                    self.ctx,
                                    ep_existing,
                                    wait_for=stuck_ids,
                                    timeout_s=60.0,
                                    on_typed=on_typed,
                                    on_failed=on_failed,
                                )
                                refreshed = find_prompt_by_msg_id(qf, clean_msg_id)
                                if refreshed is not None:
                                    existing_status = str(refreshed.get("delivery_status") or existing_status).strip()
                return {
                    "ok": True,
                    "deduped": True,
                    "id": qid,
                    "msg_id": clean_msg_id,
                    "status": existing_status or "delivered",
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
            live = False
            if term:
                probe_state, probe_info = self._probe_terminal_state(term)
                if probe_state == "live":
                    live = True
                elif probe_state == "unknown":
                    raise Refused(self._format_probe_error(term=term, err=probe_info))
            if not live:
                found_live = self._find_live_quick_terminal(qid, machine=machine)
                if found_live is not None:
                    term, _ = found_live
                    live = True
            resumed = False
            moved_prior: list[Any] = []
            cleared_agent_session = False
            spawned_term = ""

            work_dir = str(rec.get("cwd") or str(qf.work))
            project_ctx = self._project_context_for_record(rec)
            proj_slug = project_ctx["slug"] if project_ctx is not None else ""
            synced_slug = str(rec.get("project_context_synced_slug") or "")
            context_note = ""
            if project_ctx is not None and proj_slug and synced_slug != proj_slug:
                context_note = self._project_context_note(project_ctx, machine=machine)
            synced_on_send = False
            blocked_reason = ""
            attempt_num = (count_failed_prompts_by_msg_id(qf, clean_msg_id) + 1) if clean_msg_id else 1
            delivery_id = f"qdel-{qid}-{now_ms}-{os.urandom(2).hex()}" if async_send else ""
            prompt_appended = False

            def _record_async_prompt(target_term: str) -> None:
                nonlocal prompt_appended
                if prompt_appended:
                    return
                append_prompt(qf, {
                    "msg_id": clean_msg_id,
                    "delivery_id": delivery_id,
                    "delivery_status": "queued",
                    "text": clean_text,
                    "question": str(question or ""),
                    "attachments": att_meta,
                    "terminal": target_term,
                    "ts": self.ctx.clock.now_sec(),
                    "ts_ms": int(float(self.ctx.clock.time()) * 1000),
                })
                prompt_appended = True

            def _deliver_live(target_term: str) -> str:
                if async_send:
                    if worker_endpoint(target_term, kind=spec.kind) is None:
                        raise Refused(self._tr(f"invalid terminal address {target_term!r}", f"无效终端地址 {target_term!r}"))
                    _record_async_prompt(target_term)
                live_text = self._format_user_prompt(
                    clean_text,
                    attachments=att_meta,
                    question=str(question or ""),
                    inline_guidance=context_note,
                )
                return self._deliver_to_terminal(
                    qf,
                    target_term,
                    live_text,
                    kind=spec.kind,
                    work_dir=work_dir,
                    msg_id=clean_msg_id,
                    delivery_id=delivery_id,
                    attempt=attempt_num,
                    async_send=async_send,
                    freshly_spawned=False,
                )

            try:
                if live:
                    delivery_status = _deliver_live(term)
                    synced_on_send = bool(proj_slug)
                else:
                    try:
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
                                **({"project_slug": proj_slug} if proj_slug else {}),
                            )
                            term = spawned_term
                            if async_send:
                                _record_async_prompt(term)
                            delivered_text = self._format_user_prompt(
                                clean_text,
                                attachments=att_meta,
                                question=str(question or ""),
                                inline_guidance=context_note,
                            )
                            delivery_status = self._deliver_to_terminal(
                                qf,
                                term,
                                delivered_text,
                                kind=str(agent_sess["kind"]),  # type: ignore[index]
                                work_dir=work_dir,
                                msg_id=clean_msg_id,
                                delivery_id=delivery_id,
                                attempt=attempt_num,
                                async_send=async_send,
                                freshly_spawned=True,
                            )
                            resumed = True
                            synced_on_send = bool(proj_slug)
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
                            guidance = self._guidance_text(work_dir, project_ctx=project_ctx, machine=machine)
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
                                spawned_term, _ = self._spawn_agent(
                                    qid, work_dir, argv, kind=spec.kind, machine=machine,
                                    **({"project_slug": proj_slug} if proj_slug else {}),
                                )
                                term = spawned_term
                                if async_send:
                                    _record_async_prompt(term)
                                startup = self._confirm_startup_prompts(
                                    qf,
                                    term,
                                    kind=spec.kind,
                                    work_dir=work_dir,
                                    async_send=async_send,
                                    msg_id=clean_msg_id,
                                    delivery_id=delivery_id,
                                )
                                if startup.get("blocked_reason"):
                                    delivery_status = "blocked"
                                    blocked_reason = str(startup["blocked_reason"])
                                else:
                                    delivery_status = "started"
                            else:
                                argv = self._build_start_argv(spec, guidance=guidance, prompt_text=None)
                                spawned_term, _ = self._spawn_agent(
                                    qid, work_dir, argv, kind=spec.kind, machine=machine,
                                    **({"project_slug": proj_slug} if proj_slug else {}),
                                )
                                term = spawned_term
                                if async_send:
                                    _record_async_prompt(term)
                                delivery_status = self._deliver_to_terminal(
                                    qf,
                                    term,
                                    delivered_text,
                                    kind=spec.kind,
                                    work_dir=work_dir,
                                    msg_id=clean_msg_id,
                                    delivery_id=delivery_id,
                                    attempt=attempt_num,
                                    async_send=async_send,
                                    freshly_spawned=True,
                                )
                            resumed = bool(earlier)
                            synced_on_send = bool(proj_slug)
                    except _TerminalNameTaken:
                        recovered = self._find_live_quick_terminal(qid, machine=machine)
                        if recovered is None:
                            raise
                        spawned_term = ""
                        moved_prior.clear()
                        cleared_agent_session = False
                        resumed = False
                        term = recovered[0]
                        delivery_status = _deliver_live(term)
                        synced_on_send = bool(proj_slug)
            except BaseException as exc:
                if prompt_appended and delivery_id:
                    with contextlib.suppress(Exception):
                        update_prompt_delivery(
                            self.ctx.home,
                            qid,
                            msg_id=clean_msg_id,
                            delivery_id=delivery_id,
                            terminal=term,
                            status="failed",
                            error=str(exc) or "delivery failed",
                            now_ms=int(float(self.ctx.clock.time()) * 1000),
                        )
                if spawned_term:
                    with contextlib.suppress(Exception):
                        self.ctx.hc.kill(spawned_term)
                raise

            # Commit msg_id to prompts.jsonl ONLY after terminal spawn/delivery succeeded so retries never drop messages.
            # Refresh delivery clock after spawn/ready-wait so the pending grace window starts at actual delivery.
            now_sec = self.ctx.clock.now_sec()
            now_ms = int(float(self.ctx.clock.time()) * 1000)
            turn_started = delivery_status != "blocked"
            if turn_started and not prompt_appended:
                append_prompt(qf, {
                    "msg_id": clean_msg_id,
                    "delivery_status": "delivered",
                    "text": clean_text,
                    "question": str(question or ""),
                    "attachments": att_meta,
                    "terminal": term,
                    "ts": now_sec,
                    "ts_ms": now_ms,
                })

            def _update(cur: dict[str, Any] | None) -> dict[str, Any] | None:
                if cur is None:
                    return None
                cur["terminal"] = term
                cur["pane"] = f"hc:{term}" if term else ""
                cur["status"] = "blocked" if not turn_started else "working"
                if blocked_reason:
                    cur["blocked_reason"] = blocked_reason
                else:
                    cur.pop("blocked_reason", None)
                cur["question"] = None
                if turn_started:
                    cur["turn_count"] = int(cur.get("turn_count") or 0) + 1
                cur["updated_at"] = now_sec
                cur["last_active_ms"] = now_ms
                cur.pop("hibernated_at", None)
                if turn_started and synced_on_send and proj_slug and cur.get("project_slug") == proj_slug:
                    cur["project_context_synced_slug"] = proj_slug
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
            resp_send: dict[str, Any] = {
                "ok": True,
                "deduped": False,
                "resumed": resumed,
                "id": qid,
                "status": delivery_status,
                "terminal": term,
                "pane": updated.get("pane") or "",
                "session": updated,
            }
            if blocked_reason:
                resp_send["blocked_reason"] = blocked_reason
            return resp_send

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
            chosen: Path | None = None
            for fname in ("transcript_full.jsonl", "transcript.jsonl"):
                tr = logs_dir / fname
                if tr.is_file():
                    if fname == "transcript_full.jsonl":
                        compact = logs_dir / "transcript.jsonl"
                        try:
                            if tr.stat().st_size == 0 and compact.is_file() and compact.stat().st_size > 0:
                                continue
                        except OSError:
                            pass
                    chosen = tr
                    break
            if chosen is not None:
                with contextlib.suppress(OSError):
                    candidates.append((chosen.stat().st_mtime, cid, chosen))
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
        rec_kind = normalize_session_kind(desc.get("kind"))
        expected_kind = normalize_session_kind(rec.get("kind"))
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
            found_path = reader.transcript({**desc, "kind": rec_kind, "hints": hints})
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
            if (
                persist
                and rec.get("id")
                and raw_recorded is not None
                and valid_recorded.get("path") != raw_recorded.get("path")
                and Path(str(raw_recorded.get("path") or "")).name == "transcript.jsonl"
                and Path(str(valid_recorded.get("path") or "")).name == "transcript_full.jsonl"
            ):
                qf = self.ctx.home.quick_session(str(rec["id"]))

                def _upgrade_full(cur: dict[str, Any] | None) -> dict[str, Any] | None:
                    if cur is None:
                        return None
                    cur_rec = _session_dict_from(cur.get("agent_session"))
                    if cur_rec != raw_recorded:
                        return None
                    cur["agent_session"] = valid_recorded
                    return cur

                change_session(qf, _upgrade_full)
            return valid_recorded

        had_invalid_recorded = raw_recorded is not None
        cwd = str(rec.get("cwd") or "")
        found: dict[str, Any] | None = None
        if cwd and not rec.get("machine"):
            exclude_ids = {_session_id_of(x) for x in (rec.get("prior_sessions") or []) if _session_id_of(x)}
            kind = normalize_session_kind(rec.get("kind"))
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

    def reap_idle_terminals(
        self,
        *,
        live_rows: Mapping[str, Any] | None = None,
        sessions_list: Sequence[Mapping[str, Any]] | None = None,
    ) -> list[str]:
        """Hibernate QuickSessions whose PTY has been idle past `quick.idle_ttl_hours` (default 12h)."""
        cfg = self.ctx.config.read() if self.ctx.config is not None else {}
        quick_cfg = cfg.get("quick") if isinstance(cfg.get("quick"), Mapping) else {}
        raw_ttl = quick_cfg.get("idle_ttl_hours", DEFAULT_IDLE_TTL_HOURS)
        if raw_ttl is False:
            return []
        if isinstance(raw_ttl, bool):
            ttl_hours = float(DEFAULT_IDLE_TTL_HOURS)
        else:
            try:
                ttl_hours = float(raw_ttl)
            except (TypeError, ValueError):
                ttl_hours = float(DEFAULT_IDLE_TTL_HOURS)
        if not math.isfinite(ttl_hours) or ttl_hours <= 0:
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

        def _clear_gone_if_matches(qf_arg: QuickSessionFiles, expected_term: str) -> None:
            def _clear_gone(cur: dict[str, Any] | None) -> dict[str, Any] | None:
                if cur is None or str(cur.get("terminal") or "") != expected_term:
                    return None
                cur["terminal"] = ""
                cur["pane"] = ""
                if cur.get("status") == "working":
                    cur["status"] = "blocked" if cur.get("question") else "idle"
                cur["updated_at"] = now_sec
                return cur

            change_session(qf_arg, _clear_gone)

        recs = sessions_list if sessions_list is not None else load_all_sessions(self.ctx.home, readonly=True)
        for rec in recs:
            qid = str(rec.get("id") or "")
            term = str(rec.get("terminal") or "")
            if not qid or not term or rec.get("status") == "archived" or rec.get("archived_at"):
                continue
            if rec.get("machine") or "/" in term:
                continue  # Never infer remote terminal state from local `hc ls` (I4).
            qf = self.ctx.home.quick_session(qid)
            row = rows_map.get(term)
            if row is None:
                # Never clear based on a potentially stale `hc ls` snapshot: confirm live status via real-time `hc get`.
                probe_state, live_info = self._probe_terminal_state(term)
                if probe_state == "live" and live_info is not None:
                    row = live_info
                elif probe_state in ("gone", "exited"):
                    try:
                        with file_lock(qf.root / "send.lock", timeout=0.0):
                            fresh_rec = read_session(qf)
                            if fresh_rec is None or str(fresh_rec.get("terminal") or "") != term:
                                continue
                            _clear_gone_if_matches(qf, term)
                    except LockTimeoutError:
                        pass
                    continue
                else:
                    continue

            tstate = term_status(dict(row))
            if (
                tstate in ("working", "blocked")
                or rec.get("status") == "blocked"
                or (rec.get("status") == "working" and tstate not in ("idle", "done"))
                or rec.get("question")
            ):
                continue
            row_status_ms = int(row.get("status_ms") or 0) if isinstance(row.get("status_ms"), (int, float)) else 0
            last_ms = max(int(rec.get("last_active_ms") or 0), row_status_ms)
            if last_ms <= 0 or (now_ms - last_ms) < ttl_ms:
                continue

            try:
                with file_lock(qf.root / "send.lock", timeout=0.0):
                    fresh_rec = read_session(qf)
                    if (
                        fresh_rec is None
                        or str(fresh_rec.get("terminal") or "") != term
                        or fresh_rec.get("status") in ("archived", "blocked")
                        or fresh_rec.get("archived_at")
                        or fresh_rec.get("question")
                    ):
                        continue
                    confirm_state, live_info = self._probe_terminal_state(term)
                    if confirm_state in ("gone", "exited"):
                        _clear_gone_if_matches(qf, term)
                        continue
                    if confirm_state != "live" or live_info is None:
                        continue
                    live_labels = live_info.get("labels") if isinstance(live_info.get("labels"), Mapping) else {}
                    lbl_role = str(live_labels.get("dudu.role") or "").strip().lower()
                    lbl_quick = str(live_labels.get("quick") or "").strip()
                    if (
                        live_labels.get("pm")
                        or live_labels.get("task")
                        or live_labels.get("helper")
                        or lbl_role in ("pm", "worker", "helper")
                        or (lbl_quick and lbl_quick != qid)
                    ):
                        continue
                    live_tstate = term_status(dict(live_info))
                    if live_tstate in ("working", "blocked") or (
                        fresh_rec.get("status") == "working" and live_tstate not in ("idle", "done")
                    ):
                        continue
                    live_status_ms = (
                        int(live_info.get("status_ms") or 0)
                        if isinstance(live_info.get("status_ms"), (int, float))
                        else 0
                    )
                    fresh_last_ms = max(int(fresh_rec.get("last_active_ms") or 0), live_status_ms)
                    if fresh_last_ms <= 0 or (now_ms - fresh_last_ms) < ttl_ms:
                        continue
                    if self.ctx.hc.kill(term) is None:
                        continue

                    def _hibernate(cur: dict[str, Any] | None) -> dict[str, Any] | None:
                        if cur is None or str(cur.get("terminal") or "") != term:
                            return None
                        cur["terminal"] = ""
                        cur["pane"] = ""
                        cur["status"] = "idle"
                        cur["hibernated_at"] = now_sec
                        cur["updated_at"] = now_sec
                        return cur

                    change_session(qf, _hibernate)
                    reaped.append(qid)
            except LockTimeoutError:
                continue
        return reaped

    def _fused_entry(
        self,
        rec: Mapping[str, Any],
        *,
        live_rows: Mapping[str, Any] | None = None,
        sessions: Any = None,
        project_names: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        qid = str(rec.get("id") or "")
        qf = self.ctx.home.quick_session(qid)
        machine = str(rec.get("machine") or "")
        term = str(rec.get("terminal") or "")
        archived = rec.get("status") == "archived" or bool(rec.get("archived_at"))
        status = "archived" if archived else str(rec.get("status") or "idle")
        question = rec.get("question") if isinstance(rec.get("question"), Mapping) else None

        if not archived and live_rows is not None and not machine and "/" not in term:
            row: Mapping[str, Any] | None = None
            confirmed_gone = False
            if term:
                raw_row = live_rows.get(term)
                cand_row = raw_row.raw if hasattr(raw_row, "raw") else raw_row
                if isinstance(cand_row, Mapping):
                    row = cand_row
                else:
                    probe_state, live_info = self._probe_terminal_state(term)
                    if probe_state == "live" and live_info is not None:
                        row = live_info
                    elif probe_state in ("gone", "exited"):
                        confirmed_gone = True
            if row is None and (not term or confirmed_gone):
                for cand_addr, _ in self._match_live_quick_rows(qid, "", live_rows):
                    if cand_addr == term and confirmed_gone:
                        continue
                    c_state, c_info = self._probe_terminal_state(cand_addr)
                    if (
                        c_state == "live"
                        and c_info is not None
                        and self._matches_quick_terminal(qid, "", cand_addr, c_info)[0]
                        and not is_shell_terminal(c_info)
                    ):
                        term = cand_addr
                        row = c_info
                        confirmed_gone = False
                        break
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
            elif confirmed_gone:
                term = ""
                status = "blocked" if question else "idle"
            elif question and status != "working":
                status = "blocked"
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

        raw_slug = str(rec.get("project_slug") or "").strip()
        proj_slug: str | None = raw_slug or None
        proj_name: str | None = None
        if proj_slug is not None:
            if project_names is not None and proj_slug in project_names:
                proj_name = project_names[proj_slug]
            else:
                reg = self.ctx.store.registration(proj_slug)
                if reg is not None:
                    proj_name = project_display_name(reg, str(reg.get("repo") or "")) or proj_slug
                else:
                    proj_name = str(rec.get("project_name") or "").strip() or proj_slug

        last_active_ms = int(rec.get("last_active_ms") or rec.get("last_activity_ms") or 0)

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
            "project_slug": proj_slug,
            "project_name": proj_name,
            "turn_count": int(rec.get("turn_count") or 0),
            "scratch_files_count": scratch_count,
            "created_at": str(rec.get("created_at") or ""),
            "updated_at": str(rec.get("updated_at") or ""),
            "last_active_ms": last_active_ms,
            "last_activity_ms": last_active_ms,
            "archived_at": rec.get("archived_at"),
            "promoted_to": rec.get("promoted_to"),
        }
        if machine:
            entry["machine"] = machine
        if ctx_tokens > 0:
            entry["context_tokens"] = ctx_tokens
        if question is not None:
            entry["question"] = dict(question)
        if not archived and status == "blocked" and rec.get("blocked_reason"):
            entry["blocked_reason"] = str(rec["blocked_reason"])
        if agent_sess is not None:
            entry["agent_session"] = agent_sess
        if rec.get("hibernated_at"):
            entry["hibernated_at"] = str(rec["hibernated_at"])
        return entry

    def _extract_recent_summary(
        self,
        qf: QuickSessionFiles,
        rec: Mapping[str, Any],
        *,
        limit: int = 6,
        read_only: bool = True,
    ) -> dict[str, Any]:
        """Extract concise read-only recent turns and summary without invoking any LLM."""
        prompts = read_prompts(qf, limit=max(1, int(limit)))
        recent_turns: list[dict[str, Any]] = []
        last_prompt = ""
        last_reply = ""

        if not rec.get("machine"):
            reader = self._sessions_reader(cache=False)
            agent_sess = self.resolve_agent_session(rec, persist=not read_only)
            cwd = str(rec.get("cwd") or str(qf.work))
            sess_kind = normalize_session_kind(agent_sess.get("kind")) if agent_sess is not None else ""
            if reader is not None and agent_sess is not None and sess_kind in reader.supported_kinds:
                lookup = {**agent_sess, "kind": sess_kind, "hints": [cwd]}
                if reader.transcript(lookup) is not None:
                    with contextlib.suppress(Exception):
                        turns_obj = reader.turns(lookup, limit=max(1, int(limit) * 3))
                        items = turns_obj.to_dict().get("items") or []
                        for item in items:
                            if not isinstance(item, Mapping):
                                continue
                            raw_role = str(item.get("role") or item.get("type") or "").strip().lower()
                            if raw_role == "user":
                                role = "user"
                            elif raw_role in ("assistant", "text"):
                                role = "assistant"
                            else:
                                continue
                            raw_txt = str(item.get("text") or "")
                            if role == "user" and ("#env_" in raw_txt or "[from" in raw_txt.lower()):
                                raw_txt = strip_internal_protocol(raw_txt, strip_leading_wrapper=True)
                            txt = " ".join(raw_txt.split())
                            if not txt:
                                continue
                            recent_turns.append({
                                "role": role,
                                "text": clip(txt, 400),
                                "ts": str(item.get("at") or item.get("ts") or ""),
                            })
                        if len(recent_turns) > limit:
                            recent_turns = recent_turns[-limit:]

        if not recent_turns and prompts:
            for p in prompts[-limit:]:
                txt = " ".join(str(p.get("text") or "").split())
                if txt:
                    recent_turns.append({
                        "role": "user",
                        "text": clip(txt, 400),
                        "ts": str(p.get("ts") or ""),
                    })

        for turn in reversed(recent_turns):
            if not last_reply and turn["role"] == "assistant":
                last_reply = clip(turn["text"], 300)
            elif not last_prompt and turn["role"] == "user":
                last_prompt = clip(turn["text"], 200)
            if last_prompt and last_reply:
                break

        if not last_prompt and prompts:
            for p in reversed(prompts):
                txt = " ".join(str(p.get("text") or "").split())
                if txt:
                    last_prompt = clip(txt, 200)
                    break

        if last_prompt and last_reply:
            recent_summary = f"Q: {clip(last_prompt, 120)} | A: {clip(last_reply, 200)}"
        elif last_reply:
            recent_summary = clip(last_reply, 240)
        elif last_prompt:
            recent_summary = clip(last_prompt, 240)
        else:
            recent_summary = str(rec.get("title") or "")

        return {
            "last_prompt": last_prompt,
            "last_reply": last_reply,
            "recent_summary": recent_summary,
            "recent_turns": recent_turns,
        }

    def state_entries(
        self,
        *,
        live_rows: Mapping[str, Any] | None = None,
        sessions: Any = None,
        project_names: Mapping[str, str] | None = None,
        sessions_list: Sequence[Mapping[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        """Return active + recent archived QuickSessions for `pm.py state`."""
        all_recs = sessions_list if sessions_list is not None else load_all_sessions(self.ctx.home, readonly=True)
        names = project_names if project_names is not None else self._project_names_index()
        active: list[dict[str, Any]] = []
        archived: list[dict[str, Any]] = []
        for rec in all_recs:
            entry = self._fused_entry(rec, live_rows=live_rows, sessions=sessions, project_names=names)
            if entry["status"] == "archived" or entry["archived_at"] is not None:
                archived.append(entry)
            else:
                active.append(entry)
        active.sort(key=lambda x: (-int(x.get("last_active_ms") or 0), x["id"]))
        archived.sort(key=lambda x: (-int(x.get("last_active_ms") or 0), x["id"]))
        return active + archived[:ARCHIVED_STATE_LIMIT]

    def ls(
        self,
        *,
        include_archived: bool = False,
        archived_only: bool = False,
        project: str = "",
        unlinked: bool = False,
        with_summary: bool = False,
        read_only: bool | None = None,
    ) -> list[dict[str, Any]]:
        """List QuickSessions fused with live terminal status, optionally filtered by project or unlinked."""
        clean_proj = str(project or "").strip()
        if clean_proj and unlinked:
            raise ValueError("cannot pass both --project and --unlinked")
        target_slug = ""
        if clean_proj:
            target_slug = ProjectRegistry(self.ctx).resolve_project_slug(clean_proj)
        effective_ro = self._is_pm_caller() if read_only is None else bool(read_only)
        fetched = self.ctx.hc.live_rows()
        live_rows = None if fetched is None else {k: v.raw for k, v in fetched.items()}
        if live_rows is not None and not effective_ro:
            self.reap_idle_terminals(live_rows=live_rows)
        sessions = self._sessions_reader(cache=True)
        names = self._project_names_index()
        want_summary = bool(with_summary or target_slug)
        rows: list[dict[str, Any]] = []
        for rec in load_all_sessions(self.ctx.home, readonly=True):
            entry = self._fused_entry(rec, live_rows=live_rows, sessions=sessions, project_names=names)
            if target_slug and entry.get("project_slug") != target_slug:
                continue
            if unlinked and entry.get("project_slug"):
                continue
            if archived_only:
                if entry["status"] != "archived" and entry["archived_at"] is None:
                    continue
            elif not include_archived:
                if entry["status"] == "archived" or entry["archived_at"] is not None:
                    continue
            if want_summary:
                qf = self.ctx.home.quick_session(entry["id"])
                summ = self._extract_recent_summary(qf, rec, limit=4, read_only=True)
                entry["last_prompt"] = summ["last_prompt"]
                entry["last_reply"] = summ["last_reply"]
                entry["recent_summary"] = summ["recent_summary"]
            rows.append(entry)
        if sessions is not None and not effective_ro:
            sessions.flush()
        rows.sort(key=lambda x: (-int(x.get("last_active_ms") or 0), x["id"]))
        return rows

    def show(self, qid: str, *, read_only: bool | None = None) -> dict[str, Any]:
        """Return detailed metadata, recent summary, and scratch file list for one QuickSession."""
        qf, rec = self._load(qid)
        effective_ro = self._is_pm_caller() if read_only is None else bool(read_only)
        if not rec.get("machine"):
            resolved = self.resolve_agent_session(rec, persist=not effective_ro)
            rec = {**rec, "agent_session": resolved}
        fetched = self.ctx.hc.live_rows()
        live_rows = None if fetched is None else {k: v.raw for k, v in fetched.items()}
        sessions = self._sessions_reader(cache=True)
        entry = self._fused_entry(rec, live_rows=live_rows, sessions=sessions)
        if sessions is not None and not effective_ro:
            sessions.flush()
        entry["scratch_files"] = (
            list_scratch_files(qf.work) if not rec.get("machine") else []
        )
        entry["prompts"] = read_prompts(qf, limit=50)
        summ = self._extract_recent_summary(qf, rec, limit=6, read_only=True)
        entry["last_prompt"] = summ["last_prompt"]
        entry["last_reply"] = summ["last_reply"]
        entry["recent_summary"] = summ["recent_summary"]
        entry["handoffs"] = list(rec.get("handoffs") or [])
        proj_ctx = self._project_context_for_record(rec)
        if proj_ctx is not None:
            entry["project_folders"] = proj_ctx["folders"]
        return entry

    def summary(self, qid: str, *, limit: int = 8) -> dict[str, Any]:
        """Strictly read-only metadata and recent conversation summary for a QuickSession (PM-safe, zero LLM tokens)."""
        qf, rec = self._load(qid)
        fetched = self.ctx.hc.live_rows()
        live_rows = None if fetched is None else {k: v.raw for k, v in fetched.items()}
        sessions = self._sessions_reader(cache=False)
        entry = self._fused_entry(rec, live_rows=live_rows, sessions=sessions)
        summ = self._extract_recent_summary(qf, rec, limit=max(1, int(limit)), read_only=True)
        scratch = list_scratch_files(qf.work, limit=50) if not rec.get("machine") else []
        return {
            "id": entry["id"],
            "title": entry["title"],
            "status": entry["status"],
            "project_slug": entry["project_slug"],
            "project_name": entry["project_name"],
            "kind": entry["kind"],
            "model": entry["model"],
            "turn_count": entry["turn_count"],
            "scratch_files_count": entry["scratch_files_count"],
            "scratch_files": [f["path"] for f in scratch],
            "created_at": entry["created_at"],
            "updated_at": entry["updated_at"],
            "last_active_ms": entry["last_active_ms"],
            "last_activity_ms": entry["last_activity_ms"],
            "archived_at": entry["archived_at"],
            "last_prompt": summ["last_prompt"],
            "last_reply": summ["last_reply"],
            "recent_summary": summ["recent_summary"],
            "recent_turns": summ["recent_turns"],
            "handoffs": list(rec.get("handoffs") or []),
        }

    def link(self, qid: str, project: str) -> dict[str, Any]:
        """Link or switch a QuickSession to an existing registered project without creating tasks/branches/worktrees."""
        qf, rec = self._load(qid)
        proj = self._resolve_project_ref(project)
        now_sec = self.ctx.clock.now_sec()
        prev_slug = rec.get("project_slug") or None

        def _apply(cur: dict[str, Any] | None) -> dict[str, Any] | None:
            if cur is None:
                return None
            cur["project_slug"] = proj["slug"]
            cur["project_name"] = proj["name"]
            cur["project_linked_at"] = now_sec
            cur["updated_at"] = now_sec
            if cur.get("project_context_synced_slug") != proj["slug"]:
                cur.pop("project_context_synced_slug", None)
            return cur

        updated = change_session(qf, _apply)
        assert updated is not None
        return {
            "ok": True,
            "id": qid,
            "project_slug": proj["slug"],
            "project_name": proj["name"],
            "previous_project_slug": prev_slug,
            "folders": proj["folders"],
            "session": updated,
        }

    def unlink(self, qid: str) -> dict[str, Any]:
        """Unlink a QuickSession from its project, turning it back into an unlinked temporary session."""
        qf, rec = self._load(qid)
        now_sec = self.ctx.clock.now_sec()
        prev_slug = rec.get("project_slug") or None

        def _apply(cur: dict[str, Any] | None) -> dict[str, Any] | None:
            if cur is None:
                return None
            cur["project_slug"] = None
            cur["project_name"] = None
            cur.pop("project_linked_at", None)
            cur.pop("project_context_synced_slug", None)
            cur["updated_at"] = now_sec
            return cur

        updated = change_session(qf, _apply)
        assert updated is not None
        return {
            "ok": True,
            "id": qid,
            "project_slug": None,
            "project_name": None,
            "previous_project_slug": prev_slug,
            "unlinked": True,
            "session": updated,
        }

    def _compose_auto_handoff_body(self, qf: QuickSessionFiles, rec: Mapping[str, Any]) -> str:
        """Build a concise zero-token summary from recent turns/prompts and scratch files."""
        summ = self._extract_recent_summary(qf, rec, limit=6, read_only=True)
        lines: list[str] = []
        if summ["recent_turns"]:
            for t in summ["recent_turns"][-4:]:
                prefix = "User" if t["role"] == "user" else "Assistant"
                lines.append(f"- {prefix}: {clip(t['text'], 220)}")
        elif summ["recent_summary"]:
            lines.append(summ["recent_summary"])
        else:
            lines.append(str(rec.get("title") or rec.get("id") or ""))
        if not rec.get("machine"):
            scratch = list_scratch_files(qf.work, limit=20)
            if scratch:
                files_str = ", ".join(f["path"] for f in scratch[:10])
                lines.append(self._tr(f"Scratch files: {files_str}", f"沙箱文件：{files_str}"))
        return "\n".join(lines).strip()

    def handoff(
        self,
        qid: str,
        *,
        to: str = "pm",
        project: str = "",
        text: str = "",
        doc_path: str = "",
        if_version: str | None = None,
        msg_id: str = "",
    ) -> dict[str, Any]:
        """Lightweight user exit: send a concise summary/note to the linked project PM or save to project Library."""
        target = str(to or "pm").strip().lower()
        if target not in ("pm", "library"):
            raise ValueError(f"handoff target must be 'pm' or 'library', got {to!r}")
        qf, rec = self._load(qid)
        raw_proj = str(project or "").strip() or str(rec.get("project_slug") or "").strip()
        if not raw_proj:
            raise Refused(self._tr(
                f"quick session {qid} is not linked to a project; pass --project <slug> or run `pm.py quick link {qid} --project <slug>`",
                f"临时会话 {qid} 尚未关联项目；请传 --project <slug> 或先执行 `pm.py quick link {qid} --project <slug>`",
            ))
        proj = self._resolve_project_ref(raw_proj)
        slug = proj["slug"]
        title = str(rec.get("title") or qid)
        now_sec = self.ctx.clock.now_sec()
        now_ms = int(float(self.ctx.clock.time()) * 1000)
        clean_text = str(text or "").strip()
        self._scan_secret_inputs(clean_text, project_slug=slug)
        body = clean_text or self._compose_auto_handoff_body(qf, rec)

        if target == "pm":
            eff_msg_id = validate_msg_id(msg_id) if msg_id else f"quick-handoff-{qid}-{now_ms}"
            header = self._tr(
                f"[Temp session handoff · {title} ({qid})]",
                f"【临时会话摘要 · {title}（{qid}）】",
            )
            pm_body = f"{header}\n{body}"
            if proj["repo"]:
                unfailing(Delivery(self.ctx, proj["repo"], slug=slug).ensure_running)
            delivery = TurnTracker(self.ctx, slug).send_user_message(
                msg_id=eff_msg_id,
                text=pm_body,
            )
            receipt = {
                "target": "pm",
                "project_slug": slug,
                "msg_id": eff_msg_id,
                "status": str(delivery.get("status") or "accepted"),
                "at": now_sec,
                "preview": clip(body, 200),
            }

            def _record_pm(cur: dict[str, Any] | None) -> dict[str, Any] | None:
                if cur is None:
                    return None
                items = list(cur.get("handoffs") or [])
                if not any(isinstance(x, Mapping) and x.get("msg_id") == eff_msg_id for x in items):
                    items.append(receipt)
                cur["handoffs"] = items[-20:]
                cur["updated_at"] = now_sec
                return cur

            change_session(qf, _record_pm)
            return {
                "ok": True,
                "id": qid,
                "target": "pm",
                "project_slug": slug,
                "project_name": proj["name"],
                "msg_id": eff_msg_id,
                "text": pm_body,
                "delivery": delivery,
            }

        rel_path = str(doc_path or "").strip() or f"quick/{qid}.md"
        if clean_text:
            doc_text = clean_text.rstrip() + "\n"
        else:
            doc_text = (
                f"# {title}\n\n"
                f"- QuickSession: `{qid}`\n"
                f"- Project: `{slug}`\n"
                f"- Captured at: {now_sec}\n\n"
                f"{body}\n"
            )
        doc_res = self.ctx.store.save_doc(slug, rel_path, doc_text.encode("utf-8"), if_version=if_version)
        receipt = {
            "target": "library",
            "project_slug": slug,
            "root": doc_res["root"],
            "path": doc_res["path"],
            "version": doc_res["version"],
            "at": now_sec,
        }

        def _record_lib(cur: dict[str, Any] | None) -> dict[str, Any] | None:
            if cur is None:
                return None
            items = list(cur.get("handoffs") or [])
            items.append(receipt)
            cur["handoffs"] = items[-20:]
            cur["updated_at"] = now_sec
            return cur

        change_session(qf, _record_lib)
        return {
            "ok": True,
            "id": qid,
            "target": "library",
            "project_slug": slug,
            "project_name": proj["name"],
            "doc": doc_res,
        }

    def send_to_pm(
        self,
        qid: str,
        *,
        project: str = "",
        text: str = "",
        msg_id: str = "",
    ) -> dict[str, Any]:
        """Convenience wrapper: send a QuickSession summary or custom note to the linked project PM."""
        return self.handoff(qid, to="pm", project=project, text=text, msg_id=msg_id)

    def session_turns(
        self,
        qid: str,
        *,
        before: int | None = None,
        after: int | None = None,
        limit: int = 120,
        read_only: bool | None = None,
    ) -> dict[str, Any]:
        """Read paginated conversation turns for `qid` using `ClaudeSessions` / `AgySessions` / `CodexSessions` / `PiSessions`."""
        qf, rec = self._load(qid)
        if rec.get("machine"):
            raise Refused(self._tr(
                f"quick session {qid} runs on {rec['machine']}; read transcript via `hc exec --on {rec['machine']}`",
                f"无工作区会话 {qid} 运行在 {rec['machine']}；请通过 `hc exec --on {rec['machine']}` 读取转写",
            ))
        effective_ro = self._is_pm_caller() if read_only is None else bool(read_only)
        reader = self._sessions_reader(cache=False)
        agent_sess = self.resolve_agent_session(rec, persist=not effective_ro)
        cwd = str(rec.get("cwd") or str(qf.work))
        scratch_count = count_scratch_files(qf.work)
        now_ms = int(float(self.ctx.clock.time()) * 1000)
        server_tz = local_tz_offset(self.ctx.clock.datetime_now())
        archived = rec.get("status") == "archived" or bool(rec.get("archived_at"))
        rec_blocked_reason = str(rec.get("blocked_reason") or "").strip()

        sess_kind = normalize_session_kind(agent_sess.get("kind")) if agent_sess is not None else ""
        if reader is not None and agent_sess is not None and sess_kind in reader.supported_kinds:
            lookup = {**agent_sess, "kind": sess_kind, "hints": [cwd]}
            if reader.transcript(lookup) is not None:
                turns_obj = reader.turns(lookup, before=before, limit=limit, after=after)
                out = turns_obj.to_dict()
                if isinstance(out.get("items"), list):
                    cleaned_items: list[dict[str, Any]] = []
                    for it in out["items"]:
                        if not isinstance(it, Mapping):
                            continue
                        is_user = it.get("type") == "user" or it.get("role") == "user"
                        if is_user and isinstance(it.get("text"), str):
                            raw_txt = it["text"]
                            if "#env_" in raw_txt or "[from" in raw_txt.lower():
                                stripped = strip_internal_protocol(raw_txt, strip_leading_wrapper=True)
                                if not stripped:
                                    continue
                                if stripped != raw_txt:
                                    cleaned_items.append({**it, "text": stripped})
                                    continue
                        cleaned_items.append(dict(it))
                    out["items"] = cleaned_items
                out["quick_id"] = qid
                out["scratch_files_count"] = scratch_count
                out["server_now_ms"] = now_ms
                out["server_tz"] = server_tz
                out["pending_grace_ms"] = PENDING_PROMPT_IDLE_GRACE_MS
                term_live = False
                term_state = ""
                live_term = ""
                if before is None and not out.get("more"):
                    term_live, term_state, live_term = self._quick_terminal_state(qid, rec)
                    # For incremental `--after` queries, evaluate `prompts_pending` and `pending_question`
                    # against the session tail waterline instead of only the delta slice.
                    if after is not None and not out.get("reset"):
                        raw_wl = reader.turns(lookup, limit=24).items
                        waterline_items = []
                        for it in raw_wl:
                            if not isinstance(it, Mapping):
                                continue
                            is_user = it.get("type") == "user" or it.get("role") == "user"
                            if is_user and isinstance(it.get("text"), str):
                                raw_txt = it["text"]
                                if "#env_" in raw_txt or "[from" in raw_txt.lower():
                                    stripped = strip_internal_protocol(raw_txt, strip_leading_wrapper=True)
                                    if not stripped:
                                        continue
                                    if stripped != raw_txt:
                                        waterline_items.append({**it, "text": stripped})
                                        continue
                            waterline_items.append(dict(it))
                    else:
                        waterline_items = out.get("items") or []
                    out["prompts_pending"] = self._pending_prompts(
                        qf,
                        waterline_items,
                        terminal_live=term_live,
                        terminal_status=term_state,
                        current_terminal=live_term,
                        now_ms=now_ms,
                        archived=archived,
                    )
                    if rec.get("question") is None:
                        detected = extract_pending_question(waterline_items)
                        if detected is not None:
                            out["pending_question"] = detected
                else:
                    out["prompts_pending"] = []
                if rec_blocked_reason and not archived and (
                    term_state == "blocked"
                    or (rec.get("status") == "blocked" and term_state not in ("working", "idle", "done"))
                ):
                    out["blocked_reason"] = rec_blocked_reason
                return out

        # Fallback for newly started sessions before transcript file appears (or unsupported kinds).
        prompts = self._drop_superseded_failed_prompts(read_prompts(qf, limit=limit))
        items: list[dict[str, Any]] = []
        failed_prompts: list[dict[str, Any]] = []
        for idx, p in enumerate(prompts, start=1):
            seq_val = p.get("seq") or idx
            it: dict[str, Any] = {
                "type": "user",
                "at": str(p.get("ts") or ""),
                "text": str(p.get("text") or ""),
                "offset": None,
                "item_seq": f"prompt:{seq_val}",
                "msg_id": str(p.get("msg_id") or ""),
            }
            if isinstance(p.get("ts_ms"), int):
                it["ts_ms"] = p["ts_ms"]
            if p.get("delivery_status"):
                it["delivery_status"] = str(p["delivery_status"])
            if p.get("delivery_error") or p.get("error"):
                err_txt = str(p.get("delivery_error") or p.get("error") or "")
                it["delivery_error"] = err_txt
                it["error"] = err_txt
            if p.get("blocked_reason"):
                it["blocked_reason"] = str(p["blocked_reason"])
            items.append(it)
            if not archived and p.get("delivery_status") == "failed":
                failed_prompts.append(p)
        fallback: dict[str, Any] = {
            "kind": str((agent_sess or {}).get("kind") or rec.get("kind") or ""),
            "id": str((agent_sess or {}).get("id") or ""),
            "session_id": str((agent_sess or {}).get("id") or ""),
            "started": str(rec.get("created_at") or ""),
            "ended": str(prompts[-1].get("ts") or "") if prompts else "",
            "items": items,
            "from": 0,
            "offset": None,
            "earlier": False,
            "more": False,
            "reset": False,
            "quick_id": qid,
            "scratch_files_count": scratch_count,
            "prompts_pending": failed_prompts,
            "server_now_ms": now_ms,
            "server_tz": server_tz,
            "pending_grace_ms": PENDING_PROMPT_IDLE_GRACE_MS,
        }
        if rec_blocked_reason and not archived and rec.get("status") == "blocked":
            fallback["blocked_reason"] = rec_blocked_reason
        return fallback

    def _quick_terminal_state(self, qid: str, rec: Mapping[str, Any]) -> tuple[bool, str, str]:
        """Return `(is_live, status, terminal)` for local QuickSession `qid`.

        Conservative on transient `hc` errors (`probe_state == 'unknown'`): treats the terminal as live and falls
        back to `rec['status']` so an `hc` hiccup never prematurely drops a freshly sent in-flight prompt.
        """
        if rec.get("status") == "archived" or rec.get("archived_at"):
            return False, "archived", ""
        term = str(rec.get("terminal") or "").strip()
        machine = str(rec.get("machine") or "").strip()
        rec_status = str(rec.get("status") or "").strip()

        if term:
            probe_state, info = self._probe_terminal_state(term)
            if probe_state == "live" and info is not None:
                tstate = term_status(info)
                return True, tstate or rec_status, term
            if probe_state == "unknown":
                return True, rec_status, term
            found = self._find_live_quick_terminal(qid, machine=machine)
            if found is not None:
                found_term, f_info = found
                return True, term_status(f_info) or rec_status, found_term
            return False, probe_state, ""

        found = self._find_live_quick_terminal(qid, machine=machine)
        if found is not None:
            found_term, f_info = found
            return True, term_status(f_info) or rec_status, found_term
        return False, "gone", ""

    @staticmethod
    def _drop_superseded_failed_prompts(prompts: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        """Drop older `delivery_status == 'failed'` prompt attempts superseded by a later retry with the same `msg_id`."""
        last_idx_by_msg_id: dict[str, int] = {}
        for idx, p in enumerate(prompts):
            mid = str(p.get("msg_id") or "").strip()
            if mid:
                last_idx_by_msg_id[mid] = idx
        out: list[dict[str, Any]] = []
        for idx, p in enumerate(prompts):
            mid = str(p.get("msg_id") or "").strip()
            if (
                mid
                and str(p.get("delivery_status") or "").strip() == "failed"
                and last_idx_by_msg_id.get(mid, idx) > idx
            ):
                continue
            out.append(dict(p))
        return out

    @staticmethod
    def _pending_prompts(
        qf: QuickSessionFiles,
        items: Sequence[Mapping[str, Any]],
        *,
        terminal_live: bool = True,
        terminal_status: str = "",
        current_terminal: str = "",
        now_ms: int | None = None,
        idle_grace_ms: int = PENDING_PROMPT_IDLE_GRACE_MS,
        archived: bool = False,
    ) -> list[dict[str, Any]]:
        if archived:
            return []
        all_prompts = QuickSessions._drop_superseded_failed_prompts(read_prompts(qf, limit=200))
        if not all_prompts:
            return []

        seen_user_texts: list[str] = []
        earliest_user_ms: int | None = None
        latest_turn_ms: int | None = None
        for it in items:
            if not isinstance(it, Mapping):
                continue
            role = it.get("role")
            itype = it.get("type")
            is_user = role == "user" or itype == "user"
            is_reply = role == "assistant" or itype == "text"
            item_ms = _parse_stamp_ms(it.get("at") or it.get("ts") or it.get("ts_ms"))
            if is_user:
                seen_user_texts.append(str(it.get("text") or "").strip())
                if item_ms is not None and (earliest_user_ms is None or item_ms < earliest_user_ms):
                    earliest_user_ms = item_ms
            if (is_user or is_reply) and item_ms is not None:
                if latest_turn_ms is None or item_ms > latest_turn_ms:
                    latest_turn_ms = item_ms

        consumed_indices: set[int] = set()

        def _matches_user_text(s: str, txt: str, *, has_attachments: bool = False) -> bool:
            if s == txt or s.endswith("\n\n" + txt):
                return True
            if has_attachments:
                for marker in ("\n\n[Attachments]\n", "\n\n【附件】\n"):
                    idx = s.find(marker)
                    if idx > 0:
                        head = s[:idx]
                        if head == txt or head.endswith("\n\n" + txt):
                            return True
            return False

        def _consume_seen(txt: str, *, has_attachments: bool = False) -> bool:
            for idx, s in enumerate(seen_user_texts):
                if idx in consumed_indices:
                    continue
                if _matches_user_text(s, txt, has_attachments=has_attachments):
                    consumed_indices.add(idx)
                    return True
            return False

        is_idle = terminal_status in ("idle", "done")
        # Consume transcript user turns 1-to-1 in chronological order so repeated short prompts
        # ("继续", "ok", "retry") are never prematurely satisfied by an earlier turn with the same text.
        # Prompts strictly older than the window's earliest user turn are already historical and must not
        # consume slots belonging to turns inside the window.
        unseen_prompts: list[dict[str, Any]] = []
        for p in all_prompts:
            txt = str(p.get("text") or "").strip()
            if not txt:
                continue
            p_ms = _prompt_ts_ms(p)
            if (
                p_ms is not None
                and earliest_user_ms is not None
                and latest_turn_ms is not None
                and p_ms < (earliest_user_ms - 60_000)
                and p_ms < latest_turn_ms
            ):
                continue
            if _consume_seen(txt, has_attachments=bool(p.get("attachments"))):
                continue
            unseen_prompts.append(p)

        pending: list[dict[str, Any]] = []
        for p in unseen_prompts[-20:]:
            prompt_ms = _prompt_ts_ms(p)
            is_failed = str(p.get("delivery_status") or "").strip() == "failed"
            # Failed deliveries persist across dead terminals and grace windows until superseded by a newer turn.
            if is_failed:
                if prompt_ms is not None and latest_turn_ms is not None and latest_turn_ms > prompt_ms:
                    continue
                pending.append(p)
                continue
            if not terminal_live:
                continue
            prompt_term = str(p.get("terminal") or "").strip()
            # Rule 2b: Prompt belonged to a previous (exited/replaced) terminal instance.
            if prompt_term and current_terminal and prompt_term != current_terminal:
                continue
            # Rule 1: Transcript has already progressed to a newer user turn or assistant reply.
            # A legacy/malformed prompt without a parseable timestamp also expires once transcript has turns
            # or the terminal is idle, so it can never remain a permanent zombie in prompts_pending.
            if prompt_ms is None:
                if is_idle or latest_turn_ms is not None:
                    continue
            else:
                if latest_turn_ms is not None and latest_turn_ms > prompt_ms:
                    continue
                # Rule 3: Terminal is live and idle past the delivery grace period without ingesting this prompt.
                if (
                    is_idle
                    and now_ms is not None
                    and (now_ms - prompt_ms) >= idle_grace_ms
                ):
                    continue
            pending.append(p)
        return pending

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
        qf, rec = self._load(qid)
        clean_title = " ".join(str(title or "").split())
        if not clean_title:
            raise ValueError("title must not be empty")
        self._scan_secret_inputs(clean_title, project_slug=str(rec.get("project_slug") or ""))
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
        """Interrupt the current turn (via `interrupt_endpoint`) or kill the backing PTY (`close=True`) under `send.lock`."""
        qf, _ = self._load(qid)
        with file_lock(qf.root / "send.lock", timeout=_QUICK_SEND_LOCK_TIMEOUT):
            qf, rec = self._load(qid)
            term = str(rec.get("terminal") or "").strip()
            machine = str(rec.get("machine") or "").strip()
            now_sec = self.ctx.clock.now_sec()
            live = False
            if term:
                probe_state, probe_info = self._probe_terminal_state(term)
                if probe_state == "live":
                    live = True
                elif probe_state == "unknown":
                    raise Refused(self._format_probe_error(term=term, err=probe_info))
            if not live:
                found_live = self._find_live_quick_terminal(qid, machine=machine)
                if found_live is not None:
                    term, _ = found_live
                    live = True

            interrupted = False
            killed = False
            clear_terminal = False
            interrupt_status = ""
            interrupt_detail = ""
            key_sent = ""

            if close:
                if live and term:
                    if self.ctx.hc.kill(term) is None:
                        raise Refused(self._tr(
                            f"could not close quick agent terminal hc:{term}",
                            f"无法关闭无工作区 Agent 终端 hc:{term}",
                        ))
                killed = bool(term or rec.get("terminal"))
                clear_terminal = True
            elif live and term:
                ep = worker_endpoint(term, kind=str(rec.get("kind") or ""))
                if ep is None:
                    raise Refused(self._tr(f"invalid terminal address {term!r}", f"无效终端地址 {term!r}"))
                out = interrupt_endpoint(
                    self.ctx,
                    ep,
                    sender=Principal.user("quick"),
                    recipient=LogicalAddress.worker(qid, "quick"),
                    project="quick",
                    cause={"kind": "quick_stop", "quick_id": qid},
                )
                interrupt_status = str(out.status or "")
                interrupt_detail = str(out.detail or "")
                key_sent = str(out.key_sent or "")
                if out.status == "stopped":
                    interrupted = True
                elif out.status == "unknown" and out.key_sent:
                    interrupted = True
                elif out.status in ("exited", "endpoint_gone"):
                    interrupted = out.status == "exited"
                    clear_terminal = True
                else:
                    detail_part = f": {out.detail}" if out.detail else ""
                    raise Refused(self._tr(
                        f"could not interrupt quick agent in hc:{term} ({out.status}{detail_part})",
                        f"无法中断 hc:{term} 中的无工作区 Agent（{out.status}{detail_part}）",
                    ))
            else:
                clear_terminal = bool(rec.get("terminal"))

            def _apply(cur: dict[str, Any] | None) -> dict[str, Any] | None:
                if cur is None:
                    return None
                if close or clear_terminal:
                    cur["terminal"] = ""
                    cur["pane"] = ""
                elif live and term and cur.get("terminal") != term:
                    cur["terminal"] = term
                    cur["pane"] = f"hc:{term}"
                if cur.get("status") != "archived":
                    cur["status"] = "idle"
                cur["question"] = None
                cur.pop("blocked_reason", None)
                cur["updated_at"] = now_sec
                return cur

            updated = change_session(qf, _apply)
            eff_term = "" if (close or clear_terminal) else term
            resp: dict[str, Any] = {
                "ok": True,
                "id": qid,
                "terminal": eff_term,
                "pane": f"hc:{eff_term}" if eff_term else "",
                "interrupted": interrupted,
                "closed": killed,
                "session": updated,
            }
            if interrupt_status:
                resp["interrupt_status"] = interrupt_status
            if key_sent:
                resp["key_sent"] = key_sent
            if interrupt_detail:
                resp["interrupt_detail"] = interrupt_detail
            return resp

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
        kind = inferred or normalize_session_kind(kind_hint)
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
