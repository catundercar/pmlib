"""`pm.py approval request|ls|approve|deny|cancel|consume` and the PreToolUse gate: deferred approval of high-risk
operations (`project.approvals`, Always-On PM P3). Layer 4.

Who may do what (fail closed: an identity that cannot be read is refused, never taken for the user):

- `request`: the project's PM or a task's worker, for itself only (the requester is who runs it, never a name it
  passes). The user needs no approval.
- `approve` / `deny`: the user only, and only as a person at a terminal (`require_user`): not from a PM or worker
  terminal, not from a shell carrying an agent session's environment, not from a process with an agent among its
  ancestors, and only after typing back a one-time code shown on the controlling terminal (`/dev/tty`). A
  subprocess without a controlling terminal cannot answer, whatever environment it cleared (`env -i`). This holds
  against an agent's own commands, not against a process that detaches from the agent and drives a pseudo-terminal
  of its own: an unforgeable answer needs a credential held outside this user account (design §5.4, credential
  proxy), which this does not claim.
- `cancel`: the requester its own; the PM and the user any of the project.
- `consume`: the requester only, with the grant its `event.approval` carried (or, for a gated shell command, the
  hook on the requester's identical command).
- `ls`: the PM and the user see the project's; a worker its own.

The gate (`gate_command`, called by `hooks.cmd_hook_pre_tool` for every shell tool call of a PM or worker in a
herdr session): a command matching a pattern of `approval_gate` in config.json (default `DEFAULT_GATE`: force pushes,
pushes to main/master, recursive deletes of `/` or the home folder) is refused and becomes an approval request;
once the user approves, the identical command run again by the same requester uses the grant and passes, once.
Its boundary: it sees the command text a hook is given, before the engine's own permission dialog; it does not
convert native dialogs (trust, permission, update prompts stay in the terminal; the deliverer still only holds
deliveries while one is open), it is not a sandbox (a command spelled to dodge the patterns is not caught), and an
engine without a PreToolUse hook is not gated."""
from __future__ import annotations

import json
import os
import re
import secrets
import select
import subprocess
from typing import Any, Mapping

from ..context import Context
from ..errors import PmError, Refused
from ..ledger.task import hc_terminal_of
from ..messaging.envelope import Envelope
from ..messaging.typist import endpoint_mailbox
from ..procs import SESSION_ENV
from ..project import approvals as approvals_mod
from ..project.approval_policy import (
    allow_project_rule,
    clear_project_policy,
    command_allowed_by_policy,
    command_has_default_gated_git_push,
    project_approval_policy,
    revoke_project_rule,
    show_project_policy,
)
from ..project.approvals import RISKS, TYPED, Approvals, WorkerChannel, args_text
from ..project.timers import fmt_ms, parse_duration
from ..workers.self_hosted import is_self_hosted_task, queue_for_self_hosted, self_hosted_endpoint
from ..workers.send import queue_send_for, worker_endpoint
from .emit import exit_with
from ._spec import COMMON_PROJECT_REPO_JSON, add_subcommands
from .timers import Actor, _wake_deliverer, caller_actor, resolve_project

# An agent terminal or session leaves these in the environment of every command it runs: their presence means the
# command does not come from the user's own shell.
AGENT_ENV = ("HERDR_PANE_ID", "HERDR_ENV", "HC_TERMINAL_ID", "AI_AGENT", "CODEX_THREAD_ID", "CODEX_SANDBOX",
             "CODEX_MANAGED_BY_NPM", "PI_CODING_AGENT", *SESSION_ENV)
# Programs that run agents: one of them among a process's ancestors means an agent started it.
AGENT_PROGRAMS = frozenset({"claude", "codex", "agy", "antigravity", "gemini", "pi", "cursor-agent", "aider",
                            "opencode", "goose", "amp", "qwen"})
CONFIRM_TIMEOUT_S = 120
_CODE_ALPHABET = "ABCDEFGHJKMNPQRSTUVWXYZ23456789"

# The default gate: operations that are irreversible, outward-facing, or direct secret-reading commands
# that no worker is expected to run without explicit user approval (speed bump, not a sandbox).
DEFAULT_GATE = (
    r"\bgit\s+push\b[^;&|\n]*(?:\s--force(?:-(?:with-lease|if-includes))?(?:=|\b)|\s--(?:delete|mirror|prune|receive-pack|exec|upload-pack)(?:=|\b)|\s-[a-np-zA-Z]*[fd][a-zA-Z]*(?:\s|['\";&|]|$)|\s\+\S|\s:\S)",
    r"\bgit\s+push\b[^;&|\n]*\s(?:\S+:)?(?:refs/heads/)?(?:main|master)(?:\s|['\";&|]|$)",
    r"\brm\s+(?:-[a-zA-Z]*\s+)*-[a-zA-Z]*r[a-zA-Z]*\s+(?:-[a-zA-Z]+\s+)*(?:/|~/?|\$HOME/?|/\*)(?:\s|$|;|&)",
    r"\bsecurity\s+find-generic-password\b[^|;\n]*\s-w(?:\s|$|;|&|\|)",
    r"\bop\s+read\b",
    r"\bcat\s+(?:-[a-zA-Z]+\s+)*\S*\.env(?!(?:\.example|\.sample|\.template)\b)(?:\b|\.)",
    r"\bprintenv\b",
    r"(?:^|[;&|]\s*)env\s*$",
)
_NON_GIT_DEFAULT_PATTERNS = tuple(re.compile(p) for p in DEFAULT_GATE[2:])
GATE_TOOL = "shell"


# ── who answers ─────────────────────────────────────────────────────────────────────────────────────────────────


def _process_table() -> dict[int, tuple[int, str]]:
    """pid -> (ppid, argv text) of every process (`ps`). Raises when it cannot be read."""
    out = subprocess.run(["ps", "-A", "-o", "pid=,ppid=,args="], capture_output=True, text=True, timeout=10,
                         check=True).stdout
    rows: dict[int, tuple[int, str]] = {}
    for line in out.splitlines():
        parts = line.split(None, 2)
        if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
            rows[int(parts[0])] = (int(parts[1]), parts[2] if len(parts) > 2 else "")
    return rows


def _program_names(argv: str) -> set[str]:
    words = argv.split()[:2]  # the program, or the interpreter and its script (`node .../claude`)
    return {os.path.basename(w).lower() for w in words}


def agent_ancestors(pid: int | None = None) -> list[str]:
    """The agent programs among the ancestors of `pid` (this process). Fail closed: a table that cannot be read
    is reported as an unknown ancestor."""
    try:
        rows = _process_table()
    except Exception as err:  # noqa: BLE001 - no process table: cannot tell who started this
        return [f"unknown ({type(err).__name__})"]
    cur = os.getppid() if pid is None else rows.get(pid, (0, ""))[0]
    found: list[str] = []
    seen: set[int] = set()
    while cur > 1 and cur not in seen and cur in rows:
        seen.add(cur)
        ppid, argv = rows[cur]
        hits = _program_names(argv) & AGENT_PROGRAMS
        if hits:
            found.append(f"{sorted(hits)[0]} (pid {cur})")
        cur = ppid
    return found


def _open_tty() -> tuple[Any, Any]:
    """The controlling terminal, for reading and writing; OSError when there is none (a detached subprocess, an
    agent's tool call)."""
    fd = os.open("/dev/tty", os.O_RDWR | getattr(os, "O_NOCTTY", 0))
    reader = os.fdopen(fd, "r", encoding="utf-8", errors="replace", closefd=True)
    writer = open("/dev/tty", "w", encoding="utf-8")
    return reader, writer


def confirm_tty_code(ctx: Context, prompt_body: str, verb: str) -> None:
    """Display `prompt_body` on `/dev/tty` and require typing back a one-time confirmation code shown only there."""
    tr = ctx.config.tr
    try:
        reader, writer = _open_tty()
    except OSError:
        raise Refused(tr("this operation needs you at an interactive terminal; this process has no "
                         "controlling terminal (an agent's command or a detached process cannot confirm)",
                         "该操作需要你在交互式终端里操作；当前进程没有控制终端（agent 的命令或脱离终端的进程无法确认）")) \
            from None
    code = "".join(secrets.choice(_CODE_ALPHABET) for _ in range(6))
    try:
        writer.write(
            "\n"
            + prompt_body
            + tr(f"Type {code} to {verb} (anything else cancels): ",
                 f"输入 {code} 以确认（输入其他内容则取消）：")
        )
        writer.flush()
        try:
            ready = select.select([reader], [], [], CONFIRM_TIMEOUT_S)[0]
        except (OSError, ValueError):  # not a real file descriptor (no select on it): read it directly
            ready = [reader]
        answer = reader.readline() if ready else ""
    finally:
        for f in (reader, writer):
            try:
                f.close()
            except OSError:
                pass
    if answer.strip().upper() != code:
        raise Refused(tr("not confirmed: the code typed did not match; nothing was changed",
                         "未确认：输入的确认码不匹配，未做任何改动"))


def confirm_on_tty(ctx: Context, rec: Mapping[str, Any], verb: str) -> None:
    """Show the stored operation on the controlling terminal and ask for a one-time code shown only there."""
    tr = ctx.config.tr
    body = (
        tr(f"{verb.upper()} approval {rec['id']} of {rec['requester']} (risk {rec['risk']})",
           f"{'批准' if verb == 'approve' else '拒绝'}审批 {rec['id']}（{rec['requester']}，风险 {rec['risk']}）")
        + f"\n  {tr('reason', '理由')}: {rec['reason']}\n  {tr('tool', '工具')}: {rec['tool']}\n  "
        + tr("arguments", "参数") + ":\n    " + args_text(rec["args_canonical"]).replace("\n", "\n    ")
        + f"\n  {tr('fingerprint', '指纹')}: {rec['fingerprint'][:16]}\n"
    )
    confirm_tty_code(ctx, body, verb)


def require_user(
    ctx: Context,
    actor: Actor,
    rec: Mapping[str, Any] | None = None,
    verb: str = "approve",
    *,
    purpose: str = "decide",
) -> None:
    """Only the person at the machine answers an approval or modifies a project's approval policy: not the PM,
    not a worker, not a shell carrying an agent session's environment, and not a process started by an agent.
    When `rec` is provided, also require typing back a one-time code shown on `/dev/tty`."""
    is_policy = purpose == "policy"
    if actor.role != "user":
        who = "the PM" if actor.role == "pm" else f"the worker of {actor.task}"
        if is_policy:
            raise Refused(f"only the user may change a project's approval policy; {who} may not modify approval rules")
        raise Refused(f"only the user answers an approval; {who} may not approve or deny one (its own included)")
    env = getattr(ctx, "env", None) or {}
    marks = sorted(k for k in AGENT_ENV if str(env.get(k) or ""))
    if marks:
        if is_policy:
            raise Refused("only the user may change a project's approval policy, from outside agent terminals; "
                          f"this shell carries an agent session ({', '.join(marks)})")
        raise Refused("only the user answers an approval, from a shell outside the agent terminals; this one "
                      f"carries an agent session ({', '.join(marks)})")
    agents = agent_ancestors()
    if agents:
        if is_policy:
            raise Refused("only the user may change a project's approval policy; this command was started by an agent "
                          f"({', '.join(agents)})")
        raise Refused("only the user answers an approval; this command was started by an agent "
                      f"({', '.join(agents)})")
    if rec is not None:
        confirm_on_tty(ctx, rec, verb)


# ── how a worker is reached ─────────────────────────────────────────────────────────────────────────────────────


class TerminalChannel(WorkerChannel):
    """A worker's own endpoint: its herdr-core terminal (`hc:<term>`, also on another machine) or its self-hosted
    node (`sh:<task>`). A TUI pane or a terminal that is not live is not reachable: the answer stays owed."""

    def _task(self, ctx: Any, slug: str, task_id: str) -> Any:
        task = ctx.store.task(task_id)
        if not task or task.get("closed") or ctx.store._task_slug(task, ctx.store._reg_index()) != slug:
            return None
        return task

    def target(self, ctx: Any, slug: str, task_id: str) -> str:
        task = self._task(ctx, slug, task_id)
        if task is None:
            return ""
        if is_self_hosted_task(task):
            return f"sh:{task_id}"
        term = hc_terminal_of(task)
        if not term:
            return ""
        if "/" not in term and (ctx.hc.get_raw(term) or {}).get("state") != "live":
            return ""
        return f"hc:{term}"

    def _mailbox(self, ctx: Any, slug: str, task_id: str, target: str) -> Any:
        if target.startswith("sh:"):
            task = ctx.store.task(task_id)
            ep = self_hosted_endpoint(task) if task else None
        else:
            ep = worker_endpoint(target[3:])
        return endpoint_mailbox(ctx, ep) if ep is not None else None

    def send(self, ctx: Any, slug: str, task_id: str, target: str, env: Envelope) -> None:
        if target.startswith("sh:"):
            task = self._task(ctx, slug, task_id)
            if task is None:
                raise RuntimeError(f"task {task_id} is gone")
            out = queue_for_self_hosted(ctx, task, env)
            if out.status == "rejected":
                raise RuntimeError(f"self-hosted node refused it ({out.detail})")
            return
        queue_send_for(ctx, target[3:], env, timeout=180)

    def state(self, ctx: Any, slug: str, task_id: str, target: str, key: str) -> str | None:
        mailbox = self._mailbox(ctx, slug, task_id, target)
        item = mailbox.get_by_key(key) if mailbox is not None and key else None
        return item.state if item is not None else None

    def withdraw(self, ctx: Any, slug: str, task_id: str, target: str, key: str) -> str:
        mailbox = self._mailbox(ctx, slug, task_id, target)
        item = mailbox.get_by_key(key) if mailbox is not None and key else None
        if item is None or item.state in approvals_mod.GONE:
            return "gone"
        if item.state in TYPED:
            return "typed"
        if item.state == "accepted":
            after = mailbox.transition(item.envelope.env_id, "superseded", from_states=("accepted",),
                                       unclaimed=True, hold_reason="approval_moved")
            if after.state == "superseded":
                return "gone"
        return "in_flight"


deliver_to_worker = TerminalChannel()
approvals_mod.set_worker_channel(deliver_to_worker)


# ── the gate ────────────────────────────────────────────────────────────────────────────────────────────────────


def _uses_default_gate(ctx: Context) -> bool:
    return ctx.config.get("approval_gate", None) is None


def gate_patterns(ctx: Context) -> list[re.Pattern[str]]:
    raw = ctx.config.get("approval_gate", None)
    pats = list(DEFAULT_GATE) if raw is None else [str(p) for p in raw if str(p).strip()]
    out = []
    for p in pats:
        try:
            out.append(re.compile(p))
        except re.error:
            continue
    return out


def _raw_gated(ctx: Context, command: str) -> bool:
    text = str(command or "")
    if not text.strip():
        return False
    if any(p.search(text) for p in gate_patterns(ctx)):
        return True
    if _uses_default_gate(ctx) and command_has_default_gated_git_push(text):
        return True
    return False


def gated(ctx: Context, command: str, *, slug: str | None = None, cwd: str = "") -> bool:
    """Whether `command` requires approval (honoring `slug`'s project `approval_policy` when given)."""
    if not _raw_gated(ctx, command):
        return False
    if slug:
        if any(p.search(command) for p in _NON_GIT_DEFAULT_PATTERNS):
            return True
        reg = ctx.store.registration(slug)
        policy = project_approval_policy(reg)
        if policy["allow"] and command_allowed_by_policy(
            command,
            policy,
            registration=reg,
            cwd=cwd,
            env=getattr(ctx, "env", None),
        ):
            return False
    return True


def gate_command(ctx: Context, command: str, *, description: str = "", cwd: str = "") -> str | None:
    """The PreToolUse decision for one shell command of an agent: None lets it run; a text refuses it and says
    why. A gated command runs only on an approval of exactly it, consumed here once — unless the project's
    `approval_policy` explicitly allows the pure, in-project fast-forward command and no Hard-Floor triggers."""
    if not _raw_gated(ctx, command):
        return None
    tr = ctx.config.tr
    cmd = ctx.procs.pm_command()
    try:
        actor = caller_actor(ctx)
    except Refused as err:
        return tr(f"This command needs the user's approval, and this session cannot ask for it ({err}). Ask the "
                  "user to run it themselves.",
                  f"这条命令需要用户审批，但当前会话无法申请（{err}）。请让用户自己执行。")
    if actor.role not in ("pm", "worker") or not actor.slug:
        return tr("This command needs the user's approval; ask the user to run it.",
                  "这条命令需要用户审批；请让用户自己执行。")
    if not gated(ctx, command, slug=actor.slug, cwd=cwd):
        return None
    box = Approvals(ctx, actor.slug)
    rec = box.find(requester=actor.owner, tool=GATE_TOOL, args=command)
    if rec is not None and rec["state"] == "approved":
        try:
            box.consume(rec["id"], requester=actor.owner, token=None, tool=GATE_TOOL, args=command, gate=True)
            return None  # approved for exactly this command, used now, once
        except Refused as err:
            return tr(f"Approval {rec['id']} cannot be used ({err}); do not run it.",
                      f"审批 {rec['id']} 无法使用（{err}）；不要执行。")
    if rec is not None and rec["state"] == "pending":
        return tr(f"This command waits for the user's approval {rec['id']} (asked {fmt_ms(int(rec['created_ms']))}). "
                  "Do not run it or work around it: end your turn; the answer comes as an event.approval.",
                  f"这条命令正在等待用户审批 {rec['id']}（{fmt_ms(int(rec['created_ms']))} 申请）。不要执行也不要绕过："
                  "结束本轮，结果会以 event.approval 送达。")
    reason = str(description or "").strip() or tr("a gated shell command", "被门控的 shell 命令")
    try:
        new = box.request(requester=actor.owner, tool=GATE_TOOL, args=command, risk="high", reason=reason[:1000],
                          created_by=f"hook:{ctx.pane or 'cli'}")
    except Refused as err:
        return tr(f"This command needs the user's approval and the request failed ({err}); do not run it.",
                  f"这条命令需要用户审批，申请失败（{err}）；不要执行。")
    _wake_deliverer(ctx, actor.slug)
    return tr(f"This command needs the user's approval: requested as {new['id']}; the user got a card with it. "
              "Do not run it or work around it. End your turn now: the answer comes as an event.approval; once "
              f"approved, run exactly the same command again and it passes once. `{cmd} approval ls` shows it.",
              f"这条命令需要用户审批：已申请 {new['id']}，用户已收到卡片。不要执行也不要绕过。现在结束本轮："
              f"结果会以 event.approval 送达；批准后原样重新执行同一条命令即可放行一次。`{cmd} approval ls` 可查看。")


def _line(rec: Mapping[str, Any]) -> str:
    state = rec["state"]
    if state == "pending":
        state += f" until {fmt_ms(int(rec['expires_ms']))}"
    elif state == "approved":
        state += f", grant until {fmt_ms(int(rec['grant_expires_ms']))}"
    elif rec.get("note"):
        state += f" ({rec['note']})"
    args = str(rec.get("args_canonical") or "")
    return "\t".join((rec["id"], state, rec["risk"], rec["requester"], rec["tool"],
                      args if len(args) <= 120 else args[:117] + "...", rec["reason"][:80]))


def _format_policy_rule(rule: Mapping[str, Any]) -> str:
    return f"{rule['action']} (remote={rule['remote']}, branch={rule['branch']})"


def _policy_text(slug: str, res: Mapping[str, Any], sub: str) -> str:
    allow = res.get("allow") or []
    hard_floor = ", ".join(res.get("hard_floor") or ())
    if sub == "allow":
        rule_str = _format_policy_rule(res["rule"])
        head = f"allowed in project {slug}: {rule_str}" if res.get("changed") else f"already allowed in project {slug}: {rule_str}"
        return f"{head}\n  hard floor always gated: {hard_floor}"
    if sub == "revoke":
        rule_str = _format_policy_rule(res["rule"])
        return f"revoked in project {slug}: {rule_str}" if res.get("changed") else f"rule not present in project {slug}: {rule_str}"
    if sub == "clear":
        return f"cleared approval policy for project {slug} (default protection restored)" if res.get("changed") else f"project {slug} already uses default approval policy"
    if not allow:
        return f"project {slug}: default approval policy (no allow rules)\n  hard floor always gated: {hard_floor}"
    lines = [f"project {slug}: custom approval policy ({len(allow)} allow rule(s)):"]
    for rule in allow:
        lines.append(f"  - {_format_policy_rule(rule)}")
    lines.append(f"  hard floor always gated: {hard_floor}")
    return "\n".join(lines)


def cmd_approval(a: Any, ctx: Context | None = None) -> None:
    """Request, list, answer, cancel, consume deferred approvals, or manage per-project approval policies."""
    ctx = Context.from_env() if ctx is None else ctx
    try:
        slug, actor = resolve_project(ctx, getattr(a, "project", None), getattr(a, "repo", ".") or ".")
        cmd = a.approval_cmd
        if cmd == "policy":
            sub = a.policy_cmd
            if sub == "show":
                out: Any = show_project_policy(ctx, slug)
            else:
                require_user(ctx, actor, purpose="policy")
                if sub == "allow":
                    out = allow_project_rule(
                        ctx,
                        slug,
                        action=a.action,
                        remote=getattr(a, "remote", "*"),
                        branch=getattr(a, "branch", "*"),
                    )
                elif sub == "revoke":
                    out = revoke_project_rule(
                        ctx,
                        slug,
                        action=a.action,
                        remote=getattr(a, "remote", "*"),
                        branch=getattr(a, "branch", "*"),
                    )
                else:  # clear
                    out = clear_project_policy(ctx, slug)
            text = _policy_text(slug, out, sub)
            ctx.out.line(json.dumps(out, ensure_ascii=False) if a.json else text)
            return
        box = Approvals(ctx, slug)
        who = f"hc:{ctx.hc_terminal}" if getattr(ctx, "hc_terminal", "") else (ctx.pane or "user")
        if cmd == "ls":
            box.sweep()
            items = box.list(include_done=a.all, requester=actor.owner if actor.role == "worker" else None)
            if a.json:
                ctx.out.line(json.dumps({"project": slug, "approvals": items}, ensure_ascii=False))
            else:
                for rec in items:
                    ctx.out.line(_line(rec))
                if not items:
                    ctx.out.line(f"no {'approvals' if a.all else 'open approvals'} in project {slug}")
            return
        if cmd == "request":
            if actor.role == "user":
                raise Refused("an approval is requested by the project's PM or a worker for itself; the user "
                              "needs none")
            ttl = parse_duration(a.ttl) if a.ttl else None
            out: Any = box.request(requester=actor.owner, tool=a.tool, args=a.args, risk=a.risk, reason=a.reason,
                                   ttl_s=ttl, key=a.key or "", created_by=who)
            _wake_deliverer(ctx, slug)
            state = out["state"]
            if state == "pending":
                text = ctx.config.tr(
                    f"{'requested' if out['created'] else 'already requested'}: {out['id']} ({out['tool']}), "
                    f"expires {fmt_ms(int(out['expires_ms']))}. Do not run the operation. End your turn now: the "
                    "answer comes as an event.approval (with a one-use grant if approved).",
                    f"{'已申请' if out['created'] else '此前已申请'}：{out['id']}（{out['tool']}），"
                    f"{fmt_ms(int(out['expires_ms']))} 过期。不要执行该操作，现在结束本轮：结果会以 event.approval 送达"
                    "（批准时附一次性授权）。")
            else:
                text = ctx.config.tr(f"approval {out['id']} for this operation is already {state}",
                                     f"该操作的审批 {out['id']} 已是 {state}")
        elif cmd in ("approve", "deny"):
            require_user(ctx, actor)  # before anything is read or shown
            box.sweep()
            shown = box.get(approvals_mod.parse_id(a.id))
            if shown is None:
                raise Refused(f"no approval {a.id} in project {slug}")
            if shown["state"] != "pending":
                raise Refused(f"approval {shown['id']} is already {shown['state']}; nothing was changed")
            confirm_on_tty(ctx, shown, cmd)
            out = box.decide(shown["id"], "approved" if cmd == "approve" else "denied", by=who, note=a.note or "",
                             expect_fingerprint=shown["fingerprint"])
            _wake_deliverer(ctx, slug)
            text = f"{out['state']}: {_line(out)}"
            if out.get("notified"):
                text += f"\n  told {out['requester']}"
            elif out.get("notify_pending"):
                text += f"\n  {out['requester']} will be told as soon as it can be reached"
        elif cmd == "cancel":
            out = box.cancel(a.id, by=who if actor.role == "user" else actor.owner,
                             only_requester=actor.owner if actor.role == "worker" else None)
            _wake_deliverer(ctx, slug)
            text = f"cancelled: {_line(out)}"
        else:  # consume
            if actor.role == "user":
                raise Refused("a grant is used by the agent that requested it")
            out = box.consume(a.id, requester=actor.owner, token=a.token, tool=a.tool, args=a.args)
            text = ctx.config.tr(
                f"grant of {out['id']} used: run exactly {out['tool']} {out['args_canonical']} now, once",
                f"{out['id']} 的授权已消费：现在原样执行一次 {out['tool']} {out['args_canonical']}")
    except PmError as err:
        exit_with(ctx, err)
        return
    ctx.out.line(json.dumps(out, ensure_ascii=False) if a.json else text)


def register_approval_command(sub):
    ap = sub.add_parser("approval", help="deferred approval of high-risk operations")
    asub = add_subcommands(ap, "approval_cmd", [
        ("request", "ask the user to approve an operation", [
            ("--tool", "operation", {"required": True}), ("--args", "exact arguments", {"default": ""}),
            ("--risk", {"choices": RISKS, "default": "high"}), ("--reason", "why needed", {"required": True}),
            ("--ttl", "expire unanswered after", {"metavar": "DURATION"}), ("--key", "idempotency key"),
        ]),
        ("ls", "list open approvals", [("--all", True, "include answered, expired, cancelled and used")]),
        ("approve", "approve a pending request (the user only)", ["id", ("--note", "a word to the requester")]),
        ("deny", "deny a pending request (the user only)", ["id", ("--note", "a word to the requester")]),
        ("cancel", "withdraw an open request or unused approval", ["id"]),
        ("consume", "use an approval's one-use grant right before running the operation", [
            "id", ("--token", "grant token", {"required": True}), ("--tool", {"required": True}), ("--args", {"default": ""}),
        ]),
    ], common=COMMON_PROJECT_REPO_JSON)
    pol = asub.add_parser("policy", help="manage per-project approval rules (hard floor cannot be bypassed)")
    add_subcommands(pol, "policy_cmd", [
        ("show", "show this project's approval policy and hard floor", []),
        ("allow", "allow a non-destructive action without approval (user only)", [
            "action",
            ("--remote", "optional remote name or glob (default: *)", {"default": "*"}),
            ("--branch", "optional branch name or glob (default: *)", {"default": "*"}),
        ]),
        ("revoke", "revoke a previously allowed rule (user only)", [
            "action",
            ("--remote", "remote name or glob of the rule to revoke (default: *)", {"default": "*"}),
            ("--branch", "branch name or glob of the rule to revoke (default: *)", {"default": "*"}),
        ]),
        ("clear", "clear all custom approval rules and restore defaults (user only)", []),
    ], common=COMMON_PROJECT_REPO_JSON)
