"""`ManagerSessions` service: project PM lifecycle (`launch`, `claim`, `start`, `archive`, `restore`, `rotate`,
`seat`, `end_session`, `name_agent`, `handover`) over an explicit `Context`. Layer 3."""
from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
import hashlib
import os
from pathlib import Path
import select
import signal
import sys
import threading
import types
from typing import Any, Callable, Mapping, Sequence

try:
    import termios
except ImportError:
    termios = None

from .. import discord as discord_mod, osutil
from ..agents.base import disable_interactive_shell_job_control
from ..agents.sessions import context_tokens
from ..caller import Caller
from ..context import Context
from ..contracts.build import runtime_identity
from ..errors import NotFound, PmError, Refused
from ..events import deliver as deliver_mod
from ..home import project_slug
from ..ledger.ledger import Ledger
from ..ledger.task import ACTIVE
from ..messaging.address import parse_legacy_endpoint
from ..osutil import shell_join, slugify
from ..procs import pid_is_zombie, supervisor_env
from ..project.conversation import Conversation
from ..project.operations import legacy_seat_files
from ..project.project import (
    ProjectRegistry,
    backfill_space_id,
    pm_name,
    project_display_name,
    validate_project_display_name,
)
from ..project.turn_reducer import record_endpoint
from ..project.turn_state import TurnTracker
from ..store import (
    disambiguate_folder_alias,
    file_lock,
    lock_file,
    normalize_folder_alias,
    project_folders,
    registration_slug,
    sync_registration_folders,
    unlock_file,
    valid_slug,
)
from ..terminals.hc import is_shell_terminal
from ..terminals.tabs import pm_tab_name
from . import launch as launch_mod, rotate as rotate_mod, seat as seat_mod
from ..project.rotation import Rotation, epoch, services_reason, split_jobs
from ..project import dormancy as dormancy_mod
from ..project.services import Services
from ..project.rotation_marker import read
from .claim import end_pm, move_pm_tasks_to_pane
from .handover import handover_text
from .launch import build_pm_seat_command, build_pm_seat_parts, pm_argv, pm_model, seat_argv, successor_argv
from .rotate import (
    NAME_WAIT,
    RETIRE_LOOK,
    build_fallback_spec,
    name_agent as _name_agent,
    retire_session_for_fallback,
    still_running,
    successor_env,
    takeover_prompt,
)
from .seat import (
    RETIRE_WAIT,
    SEAT_NEXT_MAX_AGE,
    _close_win_job,
    _create_win_kill_job,
    _drain_seat_child,
    _hand_tty_to_child,
    _is_real_hc,
    _reclaim_tty,
    _reset_seat_tty,
    _seat_prompt_sender,
    _spawn_seat_child,
    _wait_seat_session,
    in_seat,
    is_seat_terminal,
    outgoing_agent_args,
    pop_next_session,
    read_seat_state,
    record_swap_notice,
    seat_running,
    swap_reason_text,
    write_seat_state,
)


# Statuses of open work that an archive pauses; a restore puts each back.
ARCHIVE_PAUSES = ("proposed", "in_progress", "review", "blocked")

# Legacy seat replacement timing knobs (`pm.py seat upgrade`).
SEAT_UPGRADE_SELF_WAIT_S = 180
SEAT_UPGRADE_IDLE_POLL_S = 0.5
SEAT_UPGRADE_START_TIMEOUT_S = 5.0
SEAT_UPGRADE_CONFIRM_S = 1.2
SEAT_UPGRADE_AGENT_CONFIRM_S = 0.6


def _bind_hc_session(rec: dict[str, Any], term: str, kind: str, epoch: int) -> None:
    """Publish the address used by hc get and the mailbox route together, under the registration lock."""
    ep = parse_legacy_endpoint(f"hc:{term}", str(rec.get("workspace") or ""), agent_kind=kind, epoch=epoch)
    if ep is None:
        raise ValueError("empty PM terminal")
    rec.update(runtime="hc", pane=ep.legacy_pane, terminal=ep.hc_target, endpoint=ep.to_dict(), epoch=ep.epoch)


@dataclass
class ClaimResult:
    pane: str
    name: str
    project: str
    lines: list[str] = field(default_factory=list)
    exec_argv: list[str] | None = None


@dataclass
class StartResult:
    terminal: str
    lines: list[str] = field(default_factory=list)
    stderr_lines: list[str] = field(default_factory=list)
    slug: str = ""
    name: str = ""
    display_name: str = ""
    cwd: str = ""
    space_id: str = ""
    space_name: str = ""
    folders: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class ArchiveResult:
    project: str
    paused: int
    already_archived: str | None = None
    lines: list[str] = field(default_factory=list)
    slug: str = ""
    space_id: str = ""
    terminal: str = ""
    space_closed: bool = False
    space_kept: bool = False


@dataclass
class RestoreResult:
    project: str
    restored: int
    terminal: str = ""
    not_archived: bool = False
    lines: list[str] = field(default_factory=list)
    stderr_lines: list[str] = field(default_factory=list)
    slug: str = ""
    name: str = ""
    display_name: str = ""
    cwd: str = ""
    space_id: str = ""
    space_name: str = ""
    space_reused: bool = False


@dataclass
class RotateResult:
    mode: str
    lines: list[str] = field(default_factory=list)


@dataclass
class SeatResult:
    exit_code: int = 0
    exec_shell: bool = False


@dataclass
class SeatUpgradeResult:
    mode: str
    slug: str
    terminal: str = ""
    previous_terminal: str = ""
    session_id: str = ""
    lines: list[str] = field(default_factory=list)


@dataclass
class RenameResult:
    slug: str
    name: str
    project: str
    display_name: str
    previous_name: str
    tab_renamed: bool = False
    space_renamed: bool = False


def _tty_has_input(tty_fd: int) -> bool:
    """Whether a line was typed into the seat's terminal while its PM sleeps (read and dropped: it only wakes it)."""
    if osutil.WINDOWS:
        return False
    try:
        ready, _, _ = select.select([tty_fd], [], [], 0)
        if not ready:
            return False
        os.read(tty_fd, 4096)
        return True
    except (OSError, ValueError):
        return False


def _resume_command(ctx: Context, repo: str, slug: str, cur: Mapping[str, Any]) -> list[str] | None:
    """The PM command that resumes a sleeping PM's stored session natively (P4), or None when its engine cannot."""
    sess = cur.get("session") if isinstance(cur.get("session"), Mapping) else {}
    kind = str(cur.get("kind") or sess.get("kind") or "claude")
    sid = str(sess.get("id") or "")
    if not sid:
        return None
    raw_argv = cur.get("argv") or []
    unwrapped = ctx.agents.unwrap_launcher_args(kind, raw_argv)
    model = dormancy_mod.model_of(unwrapped if unwrapped is not None else raw_argv) or pm_model(kind, ctx=ctx)
    try:
        argv = ctx.agents.resume_argv(kind, sid, model)
    except Exception:  # noqa: BLE001 - an unknown kind
        return None
    return pm_argv(kind, argv, repo, slug=slug, ctx=ctx) if argv else None


class ManagerSessions:
    """Layer 3 service coordinating a project's PM session lifecycle over an explicit `Context`."""

    def __init__(
        self,
        ctx: Context,
        *,
        _claim_hook: Callable[[str, str, str, bool], Any] | None = None,
    ) -> None:
        self.ctx = ctx
        self.projects = ProjectRegistry(ctx)
        self.ledger = Ledger(ctx)
        self._claim_hook = _claim_hook

    def _caller(self) -> Caller:
        if self.ctx.caller is not None:
            return self.ctx.caller
        return Caller(self.ctx)

    def _ensure_pm_workspace_trusted(
        self,
        kind: str,
        cwd: str | Path | None,
        *,
        repo: str | Path | None = None,
    ) -> None:
        if getattr(self.ctx, "agents", None) is None or not kind or not cwd:
            return
        osutil.unfailing(self.ctx.agents.ensure_workspace_trusted, kind, cwd, repo=repo or None)

    def _start_pm_terminal_result(
        self,
        repo: str,
        argv: Sequence[str],
        space: str | None = None,
        new_space: str = "",
        *,
        display_name: str | None = None,
        no_app_space: bool = False,
    ) -> launch_mod.StartTerminalResult:
        if getattr(self.ctx, "_legacy", False) and launch_mod.start_pm_terminal is not launch_mod._DEFAULT_START_PM_TERMINAL:
            return launch_mod.StartTerminalResult(
                terminal=launch_mod.start_pm_terminal(repo, argv, space, new_space),
                has_tab=True,
            )
        return launch_mod._start_pm_terminal_result(
            repo,
            argv,
            space,
            new_space,
            display_name=display_name,
            no_app_space=no_app_space,
            ctx=self.ctx,
        )


    def _end_session_later(
        self,
        repo: str,
        term: str,
        *,
        agent_pid: int | None = None,
        kill_terminal: bool = False,
        force: bool = False,
        after_migration: tuple[str, str] | None = None,
    ) -> str | None:
        if getattr(self.ctx, "_legacy", False) and rotate_mod.end_session_later is not rotate_mod._DEFAULT_END_SESSION_LATER:
            return rotate_mod.end_session_later(repo, term, agent_pid=agent_pid, kill_terminal=kill_terminal)
        return rotate_mod._end_session_later_impl(
            repo, term, agent_pid=agent_pid, kill_terminal=kill_terminal, force=force,
            after_migration=after_migration, ctx=self.ctx
        )

    def _background_work(self, info: dict[str, Any]) -> list[str]:
        if rotate_mod.background_work is not rotate_mod._DEFAULT_BACKGROUND_WORK:
            return rotate_mod.background_work(info)
        return self.ctx.procs.background_work(info)

    def _background_jobs(self, info: dict[str, Any], repo: str | Path | None) -> list[Any]:
        """Background jobs of an outgoing PM, each `work` or `service`; the project's registered services are left
        out. A legacy `background_work` override reports work only."""
        if rotate_mod.background_work is not rotate_mod._DEFAULT_BACKGROUND_WORK:
            return list(rotate_mod.background_work(info))
        exclude = Services(self.ctx, repo).live_pids() if repo else set()
        return self.ctx.procs.background_jobs(info, exclude_pids=exclude)

    def _discord(self) -> discord_mod.DiscordMirror:
        if getattr(self.ctx, "_legacy", False):
            home_override = (
                discord_mod.DISCORD_HOME
                if discord_mod.DISCORD_HOME != discord_mod._DEFAULT_DISCORD_HOME else None
            )
            plugin_override = (
                discord_mod.DISCORD_PLUGIN_ROOT
                if discord_mod.DISCORD_PLUGIN_ROOT != discord_mod._DEFAULT_DISCORD_PLUGIN_ROOT else None
            )
            return discord_mod.DiscordMirror(
                self.ctx, discord_home=home_override, plugin_root_dir=plugin_override
            )
        return discord_mod.DiscordMirror(self.ctx)

    def launch_command(self, repo: str | Path, *, resume: str | None = None) -> str:
        """Build the seat command for this project's selected launch mode."""
        reg = self.projects.pm_record(repo) or {}
        slug = registration_slug(reg) or project_slug(repo)
        kind = reg.get("agent") or (self.ctx.config.read().get("pm") or {}).get("kind") or "claude"
        _, inner, prompt = launch_mod.build_pm_seat_parts(str(repo), kind, slug=slug, wrap=False, ctx=self.ctx)
        options = []
        if resume:
            if kind != "claude":
                raise Refused("native session resume is supported for Claude seats")
            options.extend(["--resume", resume])
        channel = (reg.get("discord") or {}).get("channel_id")
        if channel and self._discord().is_on():
            if kind in ("codex", "pi", *launch_mod.AGY_KINDS) and not launch_mod.is_host_command(inner):
                # These CLIs receive channel messages through the bound channel host.
                inner = launch_mod.host_command(self.ctx.home.root, slug, inner, kind)
            if launch_mod.is_host_command(inner):
                options.extend(["--discord-channel", str(channel)])
            elif kind == "claude":
                options.extend(["--mcp-config", str(self._discord().mcp_config_path(repo)),
                                "--dangerously-load-development-channels", "server:" + discord_mod.MCP_SERVER])
        if launch_mod.is_host_command(inner):
            inner = [*inner, *options]
        else:
            inner = [inner[0], *options, *inner[1:]] if inner else list(options)
            inner = self.ctx.agents.launch_wrap(kind, inner)
        seat = seat_argv(
            str(repo),
            inner,
            kind=kind,
            slug=slug,
            prompt=launch_mod.seat_prompt(kind, inner, prompt, self.ctx),
            ctx=self.ctx,
        )
        return shell_join(seat, powershell=True)

    def launch(self, repo_arg: str | Path, *, resume: str | None = None) -> str:
        repo = self.projects.project_root_for(repo_arg)
        if not repo:
            raise Refused(f"{repo_arg} is not a directory")
        return self.launch_command(repo, resume=resume)

    def _allocate_slug(self, base_name: str, *, existing_slug: str = "") -> str:
        if existing_slug and valid_slug(existing_slug):
            return existing_slug
        raw = slugify(base_name)[:28].strip("-")
        if not raw or not valid_slug(raw):
            raw = "project"
        cand = raw
        n = 2
        while (
            self.ctx.store.has_project(cand)
            or (self.ctx.home.registrations / f"{cand}.json").exists()
        ):
            suffix = f"-{n}"
            cand = f"{raw[:28 - len(suffix)].strip('-') or 'project'}{suffix}"
            n += 1
        return cand

    def _build_folder_entries(self, raw_folders: Sequence[str | Path]) -> list[dict[str, Any]]:
        tr = self.ctx.config.tr
        entries: list[dict[str, Any]] = []
        seen_resolved: set[str] = set()
        for raw in raw_folders:
            raw_str = str(raw or "").strip()
            if not raw_str:
                continue
            expanded = Path(raw_str).expanduser()
            if not expanded.is_dir():
                raise Refused(tr(f"{raw_str} is not a directory", f"{raw_str} 不是有效目录"))
            resolved = str(expanded.resolve())
            if resolved in seen_resolved:
                continue
            seen_resolved.add(resolved)
            is_git, default_branch = self._folder_git_info(Path(resolved))
            alias = disambiguate_folder_alias(Path(resolved), [f["alias"] for f in entries])
            item: dict[str, Any] = {"path": resolved, "alias": alias, "git": is_git}
            if default_branch:
                item["default_branch"] = default_branch
            entries.append(item)
        return entries

    def claim(
        self,
        repo_arg: str | Path,
        *,
        pane: str | None = None,
        kind: str | None = None,
        from_start: bool = False,
        display_name: str | None = None,
        discord_channel: str | None = None,
        discord_users: str | None = None,
        slug: str | None = None,
        folders: list[dict[str, Any]] | None = None,
        space_id: str | None = None,
    ) -> ClaimResult:
        eff_pane = pane or self.ctx.pane
        if not eff_pane:
            raise Refused("not running inside a herdr pane; pass --pane")
        eff_slug = str(slug or "").strip() if (slug and valid_slug(slug)) else ""
        if folders is not None and len(folders) > 0 and Path(repo_arg).is_dir():
            repo: str | None = str(Path(repo_arg).resolve())
        else:
            repo = self.projects.project_root_for(repo_arg, slug=eff_slug or None)
        if not repo:
            raise Refused(f"{repo_arg} is not a directory")
        existing_rec = (self.ctx.store.registration(eff_slug) if eff_slug else self.projects.pm_record(repo)) or {}
        if not eff_slug:
            eff_slug = registration_slug(existing_rec) or project_slug(repo)
        explicit_display = str(display_name or "").strip()
        is_zero_folder = folders is not None and len(folders) == 0
        eff_display = explicit_display or project_display_name(existing_rec, "" if is_zero_folder else repo) or eff_slug
        pm = self.projects.find_pm(repo=eff_slug if (is_zero_folder or slug or existing_rec) else repo)
        if pm and pm["pane_id"] != eff_pane:
            raise Refused(f"PM for {eff_display} already exists at {pm['pane_id']}; ask the user before replacing it")
        name = f"pm-{eff_slug}" if slug else pm_name(repo)
        eff_kind = kind or ""
        restricted_tui = not eff_pane.startswith("hc:") and launch_mod.restricted_pm(
            self.ctx, eff_slug, eff_kind or (self.ctx.config.read().get("pm") or {}).get("kind", "claude"))
        if restricted_tui:
            if eff_pane == self.ctx.pane or any(a.get("pane_id") == eff_pane for a in self.ctx.tui.agents()):
                raise Refused("restricted_seat_requires_empty_pane")
            eff_kind = eff_kind or (self.ctx.config.read().get("pm") or {}).get("kind") or "claude"
        channel = discord_channel
        dm = self._discord() if channel else None
        if dm is not None:
            dm.require_on()
        if dm is not None and not dm.token():
            raise Refused(f"no bot token: put DISCORD_BOT_TOKEN=... in {dm.token_file}")
        start_seat_in_pane = False
        seated = False
        info: dict[str, Any] = {}
        pm_label = eff_slug if (folders is not None or slug) else Path(repo).name
        if eff_pane.startswith("hc:"):
            workspace = ""
            term = eff_pane[3:]
            info = self.ctx.hc.get_raw(term) or {}
            labels = info.get("labels") or {}
            if labels.get("pm") and not self.projects.owns_pm_label(
                {"repo": repo, "slug": eff_slug}, labels
            ):
                raise Refused(f"cannot claim hc:{term}: its PM label belongs to another project")
            cfg = self.ctx.config.read().get("pm") or {}
            if from_start or is_seat_terminal(info) or seat_running(repo, slug=eff_slug, ctx=self.ctx):
                seated = True
            elif is_shell_terminal(info):
                seated = True
                start_seat_in_pane = True
                eff_kind = eff_kind or cfg.get("kind") or "claude"
            else:
                # External claim on a bare/mocked terminal without an active agent uses seat mode; an already-running
                # non-seat session claiming itself (`pane == PANE` inside Claude) rotates into a seat on its next rotate.
                seated = eff_pane != self.ctx.pane and not (info.get("foreground") or {}).get("argv")
            detected = self.ctx.agents.terminal_kind(info)
            if not (from_start or start_seat_in_pane) and launch_mod.restricted_pm(self.ctx, eff_slug, eff_kind or detected):
                state = read_seat_state(repo, slug=eff_slug, ctx=self.ctx)
                if not (state.get("foreground_host") and state.get("terminal") == term and state.get("agent_pid")):
                    raise Refused("start a managed seat to register a restricted PM")
            labels = [f"pm={pm_label}", *(["pm.seat=1"] if seated else [])]
            if self.ctx.hc.label(term, *labels) is None:
                raise Refused(f"hc label {term} failed")
            if seated:
                self.ctx.hc.keep(term)
            self.ctx.hc.name_tab(term, pm_tab_name(repo, eff_display))
            eff_kind = eff_kind or detected
        elif eff_pane == self.ctx.pane:
            workspace = self.ctx.workspace
            if not self.ctx.tui.agent_rename(self.ctx.pane, name):
                raise Refused(f"herdr agent rename {self.ctx.pane} {name} failed")
        else:
            # A shell pane has no agent to rename yet: start it with `herdr agent start <name>`.
            pane_info = self.ctx.tui.pane_get(eff_pane) or {}
            workspace = pane_info.get("workspace_id") or ""
            if not workspace:
                raise Refused(f"no herdr pane {eff_pane}")
        # Which herdr session the pane is in: pane ids repeat between sessions (see identity_inventory).
        session = self._caller().herdr_session() if not eff_pane.startswith("hc:") else ""
        if restricted_tui:
            session = self._caller().socket_session()
            processes = self.ctx.tui.pane_process_info(eff_pane, session=session).get("foreground_processes") or []
            if len(processes) != 1 or not is_shell_terminal({"state": "live", "foreground": processes[0]}):
                raise Refused("restricted_seat_requires_empty_pane")
        sdir, discord_entry = None, None
        if channel and dm is not None:
            users = discord_users.split(",") if discord_users else dm.default_users()
            sdir = dm.write_state(repo, channel, users)
            discord_entry = {"channel_id": str(channel), "state_dir": str(sdir), "users": users}
        was_app = False
        prev_panes: set[str] = set()
        detected_space_id = str(space_id or "").strip()
        if not detected_space_id and eff_pane.startswith("hc:"):
            detected_space_id = str((info.get("labels") or {}).get("herdr.space") or "").strip()

        def _claim(cur: dict[str, Any] | None) -> dict[str, Any]:
            nonlocal was_app
            rec = dict(cur) if cur is not None else {}
            previous_ep = record_endpoint(rec)
            old_pane = rec.get("pane")
            if old_pane:
                prev_panes.add(old_pane)
            prev_prev = (rec.get("previous") or {}).get("pane") if isinstance(rec.get("previous"), dict) else ""
            if prev_prev:
                prev_panes.add(prev_prev)
            proj_field = eff_slug if is_zero_folder else Path(repo).name
            rec.update({"project": proj_field, "repo": "" if is_zero_folder else repo, "name": name,
                        "pane": eff_pane, "workspace": workspace, "claimed": self.ctx.clock.now()})
            if folders is not None:
                sync_registration_folders(rec, folders, slug=eff_slug)
            elif slug:
                rec["slug"] = eff_slug
            if explicit_display:
                rec["display_name"] = explicit_display
            if detected_space_id and (space_id or not rec.get("space_id")):
                rec["space_id"] = detected_space_id
            effective_kind = eff_kind or rec.get("agent") or ""
            if (eff_pane == self.ctx.pane and not start_seat_in_pane and self.ctx.env.get("CLAUDE_CODE_SESSION_ID")
                    and effective_kind in ("", "claude")):
                rec["agent_session"] = {"kind": "claude", "id": self.ctx.env["CLAUDE_CODE_SESSION_ID"]}
            elif eff_pane != self.ctx.pane or old_pane != eff_pane or start_seat_in_pane or effective_kind not in ("", "claude"):
                # External claim (including `start` restarting an offline PM) or pane/agent change: clear any stale
                # session so `state` does not misattribute an older session or fall back to stale taken-in.json.
                rec["agent_session"] = None
            if session:
                rec["session"] = session
            else:
                rec.pop("session", None)
            if discord_entry is not None:
                rec["discord"] = discord_entry
            if eff_kind:
                rec["agent"] = eff_kind  # which program this PM is: its successor is started the same way
            was_app = rec.get("runtime") == "hc"
            for key in ("runtime", "terminal", "seat"):
                rec.pop(key, None)
            if eff_pane.startswith("hc:"):
                epoch = previous_ep.epoch if previous_ep else 1
                if previous_ep and (from_start or previous_ep.legacy_pane != eff_pane or start_seat_in_pane):
                    epoch += 1
                _bind_hc_session(rec, eff_pane[3:], effective_kind, epoch)
                if seated:
                    rec["seat"] = True
            elif restricted_tui:
                epoch = int(rec.get("epoch") or 0) + 1
                rec.update(seat=True, runtime="tui", epoch=epoch,
                           endpoint={"runtime": "tui", "terminal": eff_pane, "agent_kind": effective_kind,
                                     "workspace": session, "epoch": epoch})
            elif previous_ep and previous_ep.legacy_pane != eff_pane:
                rec.pop("endpoint", None)
                rec["epoch"] = previous_ep.epoch + 1
            return rec

        if restricted_tui:
            seat, _, _ = launch_mod.build_pm_seat_parts(repo, eff_kind, slug=eff_slug, ctx=self.ctx)
            command = shell_join(seat, powershell=True)
            if self.ctx.tui.bootstrap_pane_exec(eff_pane, command, session=session) is None:
                raise Refused("restricted_seat_start_failed")
        self.ctx.store.change_registration(eff_slug, _claim)
        if eff_pane.startswith("hc:") and prev_panes:
            move_pm_tasks_to_pane(repo, prev_panes, eff_pane, slug=eff_slug, ctx=self.ctx)
        lines = [f"{eff_pane} is now {name} (PM for {eff_display})"]
        exec_argv: list[str] | None = None
        if eff_pane.startswith("hc:"):
            if not was_app:
                # A new desktop-app PM (or one that ran in the herdr TUI, which had its inbox): what the log already
                # holds is for the handover, not a delivery.
                log = self.ctx.home.project(eff_slug).ensure() / "conversation.jsonl"
                deliver_mod.Delivery(self.ctx, repo, slug=eff_slug).advance_delivered(log.stat().st_size if log.exists() else 0)
            if start_seat_in_pane:
                s_argv, _ = build_pm_seat_command(repo, eff_kind, "", slug=eff_slug, display_name=eff_display, ctx=self.ctx)
                if eff_pane == self.ctx.pane and _is_real_hc(self.ctx) and sys.stdin.isatty() and sys.stdout.isatty():
                    deliver_mod.Delivery(self.ctx, repo, slug=eff_slug).ensure_running()
                    return ClaimResult(pane=eff_pane, name=name, project=eff_slug if is_zero_folder else Path(repo).name, lines=lines, exec_argv=s_argv)
                self.ctx.hc.bootstrap_shell_exec(eff_pane[3:], "exec " + shell_join(s_argv))
            deliver_mod.Delivery(self.ctx, repo, slug=eff_slug).ensure_running()
        if sdir and eff_pane == self.ctx.pane and self.ctx.env.get("DISCORD_STATE_DIR") != str(sdir):
            lines.append("restart to connect Discord:\n  " + self.launch_command(repo, resume="<session id>" if eff_kind == "claude" else None))
        return ClaimResult(pane=eff_pane, name=name, project=eff_slug if is_zero_folder else Path(repo).name, lines=lines, exec_argv=exec_argv)

    def handover(self, repo_arg: str | Path, *, turns: int = 6, full: bool = False, compact: bool = False) -> str:
        repo = self.projects.project_root_for(repo_arg)
        if not repo:
            raise Refused(f"{repo_arg} is not a directory")
        return handover_text(repo, turns=turns, full=full, compact=compact, ctx=self.ctx)

    def start(
        self,
        repo_arg: str | Path | None = None,
        *,
        folders: Sequence[str | Path] | None = None,
        kind: str | None = None,
        model: str | None = None,
        name: str | None = None,
        space: str | None = "new",
        space_id: str | None = None,
        prompt: str | None = None,
        no_app_space: bool = False,
        slug: str | None = None,
    ) -> StartResult:
        """Start a PM session of any agent kind for a project (0..N equal folders) in a fixed PM seat (`pm.py seat`)
        and hand it the project's record."""
        tr = self.ctx.config.tr
        if slug is not None and str(slug).strip() and not valid_slug(str(slug).strip()):
            raise Refused(tr(f"invalid project slug: {slug}", f"无效的项目标识：{slug}"))
        explicit_name = (name or "").strip()
        if explicit_name:
            try:
                explicit_name = validate_project_display_name(explicit_name, tr=tr)
            except ValueError as err:
                raise Refused(str(err)) from err

        folder_inputs: list[str | Path] = list(folders) if folders is not None else []
        if repo_arg is not None and str(repo_arg).strip():
            folder_inputs.append(repo_arg)

        folder_entries: list[dict[str, Any]] | None = None
        if folders is not None:
            folder_entries = self._build_folder_entries(folder_inputs)
            if folder_entries:
                first_repo = folder_entries[0]["path"]
                existing_rec = self.projects.registration_for_start(
                    first_repo, slug=slug, name=explicit_name, exact_folder=True
                ) or {}
                target_slug = (
                    str(slug).strip()
                    if (slug and valid_slug(slug))
                    else (registration_slug(existing_rec) if isinstance(existing_rec, dict) and registration_slug(existing_rec)
                          else self._allocate_slug(explicit_name or Path(first_repo).name))
                )
                work_dir = first_repo
            else:
                if not explicit_name and not (slug and valid_slug(slug)):
                    raise Refused(tr("a 0-folder project requires --name", "零文件夹项目必须指定 --name 项目名称"))
                target_slug = (
                    str(slug).strip()
                    if (slug and valid_slug(slug))
                    else self._allocate_slug(explicit_name)
                )
                existing_rec = self.ctx.store.registration(target_slug) or {}
                work_dir = str(self.ctx.home.project(target_slug).ensure())
        else:
            if not folder_inputs:
                if explicit_name or (slug and valid_slug(slug)):
                    target_slug = (
                        str(slug).strip()
                        if (slug and valid_slug(slug))
                        else self._allocate_slug(explicit_name)
                    )
                    existing_rec = self.ctx.store.registration(target_slug) or {}
                    existing_folders = project_folders(existing_rec) if isinstance(existing_rec, dict) else []
                    if existing_folders:
                        folder_entries = existing_folders
                        work_dir = existing_folders[0]["path"]
                    else:
                        folder_entries = []
                        work_dir = str(self.ctx.home.project(target_slug).ensure())
                else:
                    raise Refused("missing --repo or --name")
            else:
                raw_repo = folder_inputs[0]
                if not Path(raw_repo).is_dir():
                    raise Refused(f"{raw_repo} is not a directory")
                repo = self.projects.project_root_for(raw_repo, slug=slug)
                if not repo:
                    raise Refused(f"{raw_repo} is not a directory")
                existing_rec = self.projects.registration_for_start(repo, slug=slug, name=explicit_name) or {}
                target_slug = (
                    str(slug).strip()
                    if (slug and valid_slug(slug))
                    else (registration_slug(existing_rec) if isinstance(existing_rec, dict) and registration_slug(existing_rec)
                          else project_slug(repo))
                )
                work_dir = repo
                if not existing_rec and not slug and self.ctx.store.registration(target_slug):
                    target_slug = self._allocate_slug(explicit_name or Path(repo).name)
                if isinstance(existing_rec, dict) and "folders" in existing_rec:
                    folder_entries = project_folders(existing_rec)

        rec = existing_rec if isinstance(existing_rec, dict) else {}
        existing_display = project_display_name(rec, "" if (folder_entries == []) else work_dir) or target_slug
        conflict = self.projects.find_display_name_conflict(explicit_name, exclude_slug=target_slug) if explicit_name else None
        archived = rec if rec.get("archived") else conflict
        if archived and archived.get("archived"):
            archived_name = project_display_name(archived) or target_slug
            raise Refused(tr(
                f"{archived_name} is archived ({archived['archived']}); bring it back with `pm.py restore`",
                f"{archived_name} 已归档（{archived['archived']}）；用 `pm.py restore` 恢复",
            ))
        if folder_entries is not None or slug or rec:
            pm = self.projects.find_pm(repo=target_slug)
        else:
            pm = self.projects.find_pm(repo=work_dir)
        if pm:
            raise Refused(f"PM for {existing_display} already exists at {pm['pane_id']}; use `pm.py rotate` to replace it")
        was_existing = bool(rec and Conversation(self.ctx, work_dir, slug=target_slug).events())
        cfg = self.ctx.config.read().get("pm") or {}
        eff_kind = kind or cfg.get("kind") or "claude"
        if conflict:
            raise Refused(tr(
                f'a project named "{explicit_name}" already exists',
                f'已存在名为「{explicit_name}」的项目',
            ))
        eff_name = explicit_name or existing_display
        own = (self.ctx.hc.get_raw(self.ctx.hc_terminal) or {}) if self.ctx.hc_terminal else {}
        current = (space or "new") == "current"
        stderr_lines: list[str] = []
        explicit_prompt = bool(prompt)  # restore passes prompt=...
        s_argv, _, _ = build_pm_seat_parts(work_dir, eff_kind, model, prompt=prompt, display_name=eff_name,
                                           slug=target_slug, folders=folder_entries, ctx=self.ctx)
        self._ensure_pm_workspace_trusted(eff_kind, work_dir, repo=work_dir)
        made: str | None = None
        # If a previous seat exited to a recovery shell in the fixed PM terminal, revive `pm.py seat` in that same terminal.
        old_term = rec.get("terminal") if rec.get("runtime") == "hc" and rec.get("seat") else ""
        pm_label_expected = {
            x for x in (target_slug, Path(work_dir).name, str(rec.get("project") or "")) if x
        }
        if old_term and not seat_running(work_dir, slug=target_slug, rec=rec, ctx=self.ctx):
            old_info = self.ctx.hc.get_raw(old_term) or {}
            if ((old_info.get("labels") or {}).get("pm") in pm_label_expected and is_shell_terminal(old_info)
                    and self.ctx.hc.bootstrap_shell_exec(old_term, "exec " + shell_join(s_argv)) is not None):
                made = old_term
                self.ctx.hc.keep(made)
                self.ctx.hc.label(made, f"pm={target_slug if (folder_entries is not None or slug) else Path(work_dir).name}", "pm.seat=1")
        started_tab = True
        resolved_space_id = str(space_id or "").strip()
        if not made:
            req_space = resolved_space_id or (own.get("labels") or {}).get("herdr.space")
            req_new_space = "" if (current or resolved_space_id) else eff_name
            started = self._start_pm_terminal_result(
                work_dir,
                s_argv,
                req_space,
                req_new_space,
                display_name=eff_name,
                no_app_space=no_app_space,
            )
            made = started.terminal
            started_tab = started.has_tab
            if started.space_id:
                resolved_space_id = started.space_id
        if not made:
            raise Refused("could not start the PM session (is herdr-core running?)")
        if not resolved_space_id and not no_app_space:
            made_info = self.ctx.hc.get_raw(made) or {}
            resolved_space_id = str((made_info.get("labels") or {}).get("herdr.space") or "").strip()
        claim_lines: list[str] = []
        try:
            if self._claim_hook is not None:
                self._claim_hook(work_dir, f"hc:{made}", eff_kind, True)
            else:
                claim_kw: dict[str, Any] = {
                    "pane": f"hc:{made}",
                    "kind": eff_kind,
                    "from_start": True,
                    "display_name": explicit_name or None,
                    "slug": target_slug,
                }
                if folder_entries is not None:
                    claim_kw["folders"] = folder_entries
                if resolved_space_id:
                    claim_kw["space_id"] = resolved_space_id
                claim_res = self.claim(work_dir, **claim_kw)
                claim_lines.extend(claim_res.lines)
        except (SystemExit, PmError):
            if made != old_term:
                self.ctx.hc.kill(made)
                self.ctx.hc.remove(made)
            raise
        if not started_tab and not no_app_space:
            claim_lines.append(launch_mod.no_tab_warning(made, ctx=self.ctx))
        if was_existing and not explicit_prompt:
            record_swap_notice(work_dir, tr("session recovery", "重启恢复"), by=f"hc:{made}", slug=target_slug, ctx=self.ctx)

        def _finalize_start(cur: dict[str, Any] | None) -> dict[str, Any] | None:
            if cur is None:
                return None
            if explicit_name:
                cur["display_name"] = explicit_name
            elif folder_entries is not None and not cur.get("display_name"):
                cur["display_name"] = eff_name
            if (not current or resolved_space_id) and not no_app_space:
                cur["space_name"] = cur.get("space_name") or eff_name if (current and resolved_space_id) else eff_name
            elif no_app_space and explicit_name:
                cur["space_name"] = explicit_name
            if resolved_space_id:
                cur["space_id"] = resolved_space_id
            if folder_entries is not None:
                sync_registration_folders(cur, folder_entries, slug=target_slug)
            elif target_slug:
                cur["slug"] = target_slug
            return cur

        final_rec = self.ctx.store.change_registration(target_slug, _finalize_start) or {}
        if isinstance(final_rec, dict) and final_rec:
            launch_mod.sync_pm_folder_settings(self.ctx, target_slug, final_rec)
        return StartResult(
            terminal=made,
            lines=claim_lines,
            stderr_lines=stderr_lines,
            slug=target_slug,
            name=str(final_rec.get("name") or f"pm-{target_slug}"),
            display_name=project_display_name(final_rec, "" if folder_entries == [] else work_dir) or eff_name,
            cwd=work_dir,
            space_id=str(final_rec.get("space_id") or resolved_space_id or ""),
            space_name=str(final_rec.get("space_name") or ""),
            folders=project_folders(final_rec),
        )

    def set_space(
        self,
        project: str | Path,
        space_id: str,
        *,
        space_name: str | None = None,
    ) -> dict[str, Any]:
        """Bind `space_id` (and optional `space_name`) to a project registration (`pms/<slug>.json`)."""
        tr = self.ctx.config.tr
        slug = self.projects.resolve_project_slug(str(project))
        rec = self.ctx.store.registration(slug) if slug else None
        if not isinstance(rec, dict):
            raise NotFound(f"no project {project}")
        repo_hint = str(rec.get("repo") or slug)
        role, _ = self._caller().memory_writer(repo_hint)
        if role not in ("user", "pm"):
            raise Refused(tr(
                "project space bindings are managed by the user (or the PM), not by a worker",
                "项目空间绑定只能由用户（或 PM）修改，worker 不能改",
            ))
        clean_id = str(space_id or "").strip()
        if not clean_id:
            raise Refused(tr("space_id cannot be empty", "space_id 不能为空"))
        clean_name = ""
        if space_name is not None and str(space_name).strip():
            try:
                clean_name = validate_project_display_name(space_name, tr=tr)
            except ValueError as err:
                raise Refused(str(err)) from err

        def _apply(cur: dict[str, Any] | None) -> dict[str, Any] | None:
            if cur is None:
                return None
            cur["space_id"] = clean_id
            if clean_name:
                cur["space_name"] = clean_name
            return cur

        updated = self.ctx.store.change_registration(slug, _apply)
        if not isinstance(updated, dict):
            raise NotFound(f"no project {project}")
        return {
            "ok": True,
            "slug": slug,
            "space_id": str(updated.get("space_id") or clean_id),
            "space_name": str(updated.get("space_name") or ""),
        }

    def rename(self, project: str | Path, new_name: str) -> RenameResult:
        """Rename a project's user-facing display name without changing its slug, tasks, or history."""
        tr = self.ctx.config.tr
        slug = self.projects.resolve_project_slug(str(project))
        rec = self.ctx.store.registration(slug) if slug else None
        if not isinstance(rec, dict):
            raise NotFound(f"no project {project}")
        repo = str(rec.get("repo") or "")
        role, _ = self._caller().memory_writer(repo or ".")
        if role not in ("user", "pm"):
            raise Refused(tr(
                "projects are renamed by the user (or the PM), not by a worker",
                "项目只能由用户（或 PM）重命名，worker 不能改",
            ))
        try:
            clean_name = validate_project_display_name(new_name, tr=tr)
        except ValueError as err:
            raise Refused(str(err)) from err
        if self.projects.find_display_name_conflict(clean_name, exclude_slug=slug):
            raise Refused(tr(
                f'a project named "{clean_name}" already exists',
                f'已存在名为「{clean_name}」的项目',
            ))
        previous_name = ""
        old_space_name = ""

        def _apply_rename(cur: dict[str, Any] | None) -> dict[str, Any] | None:
            nonlocal previous_name, old_space_name
            if cur is None:
                return None
            previous_name = project_display_name(cur, cur.get("repo"))
            old_space_name = str(cur.get("space_name") or "").strip()
            cur["display_name"] = clean_name
            if "space_name" in cur:
                cur["space_name"] = clean_name
            return cur

        updated = self.ctx.store.change_registration(slug, _apply_rename)
        if not isinstance(updated, dict):
            raise NotFound(f"no project {project}")
        tab_renamed = False
        space_renamed = False
        if updated.get("runtime") == "hc" and updated.get("terminal") and not updated.get("archived"):
            term = str(updated["terminal"])
            tab_renamed = bool(self.ctx.hc.name_tab(term, pm_tab_name(repo or slug, clean_name), wait=0))
            if clean_name != previous_name:
                old_candidates = {n for n in (previous_name, old_space_name, Path(repo).name if repo else "") if n}
                try:
                    open_spaces = self.ctx.hc.app_spaces()
                except Exception:
                    open_spaces = []
                want_repo = launch_mod._norm_dir(repo) if repo else ""
                for sp in open_spaces:
                    if not isinstance(sp, dict) or not sp.get("id") or sp.get("machine"):
                        continue
                    has_term = any(
                        t.get("terminal") == term
                        for tab in (sp.get("tabs") or [])
                        for t in (tab.get("terminals") or [])
                    )
                    if not has_term:
                        continue
                    sp_name = str(sp.get("name") or "").strip()
                    same_folder = bool(want_repo and launch_mod._norm_dir(sp.get("folder")) == want_repo)
                    if sp_name in old_candidates and (same_folder or (old_space_name and sp_name == old_space_name)):
                        if sp_name != clean_name:
                            try:
                                res_sp = self.ctx.hc.app_do("space.rename", {"id": sp["id"], "name": clean_name}, timeout=5)
                                space_renamed = res_sp.returncode == 0
                            except Exception:
                                space_renamed = False
                        break
        return RenameResult(
            slug=slug,
            name=str(updated.get("name") or f"pm-{slug}"),
            project=str(updated.get("project") or ""),
            display_name=clean_name,
            previous_name=previous_name,
            tab_renamed=tab_renamed,
            space_renamed=space_renamed,
        )

    def _folder_git_info(self, folder_path: Path) -> tuple[bool, str]:
        if not folder_path.is_dir():
            return False, ""
        is_git = bool(self.ctx.git.main_root(folder_path))
        default_branch = str(self.ctx.git.base_branch(folder_path) or "") if is_git else ""
        return is_git, default_branch

    def _notify_workspace_change(self, slug: str, rec: dict[str, Any], text: str) -> None:
        launch_mod.sync_pm_folder_settings(self.ctx, slug, rec)
        is_live_hc = bool(rec.get("runtime") == "hc" and rec.get("terminal") and not rec.get("archived"))
        repo = str(rec.get("repo") or "")
        Conversation(self.ctx, repo, slug=slug).record(
            "event",
            source="workspace",
            text=text,
            **({"wake": True} if is_live_hc else {}),
        )
        if is_live_hc:
            deliver_mod.Delivery(self.ctx, repo, slug=slug).ensure_running()

    def list_folders(self, project: str | Path) -> dict[str, Any]:
        """List all equal-status workspace folders linked to `project` with live directory/git status."""
        slug = self.projects.resolve_project_slug(str(project))
        rec = self.ctx.store.registration(slug) if slug else None
        if not isinstance(rec, dict):
            raise NotFound(f"no project {project}")
        enriched: list[dict[str, Any]] = []
        for entry in project_folders(rec):
            p = Path(entry["path"])
            exists = p.is_dir()
            if "git" in entry:
                is_git = bool(entry["git"])
                default_branch = str(entry.get("default_branch") or "")
                if is_git and not default_branch and exists:
                    default_branch = str(self.ctx.git.base_branch(p) or "")
            else:
                is_git, default_branch = self._folder_git_info(p)
            row: dict[str, Any] = {
                "path": entry["path"],
                "alias": entry["alias"],
                "git": is_git,
                "exists": exists,
            }
            if default_branch:
                row["default_branch"] = default_branch
            enriched.append(row)
        return {"project": slug, "folders": enriched}

    def add_folder(self, project: str | Path, folder_path: str, *, alias: str | None = None) -> dict[str, Any]:
        """Link an additional equal-status workspace folder to `project`."""
        tr = self.ctx.config.tr
        slug = self.projects.resolve_project_slug(str(project))
        rec = self.ctx.store.registration(slug) if slug else None
        if not isinstance(rec, dict):
            raise NotFound(f"no project {project}")
        repo_hint = str(rec.get("repo") or slug)
        role, _ = self._caller().memory_writer(repo_hint)
        if role not in ("user", "pm"):
            raise Refused(tr(
                "workspace folders are managed by the user (or the PM), not by a worker",
                "关联文件夹只能由用户（或 PM）增删，worker 不能改",
            ))
        raw_path = Path(str(folder_path or "").strip()).expanduser()
        if not str(folder_path or "").strip() or not raw_path.is_dir():
            raise Refused(tr(f"{folder_path} is not a directory", f"{folder_path} 不是有效目录"))
        resolved = raw_path.resolve()
        resolved_str = str(resolved)
        is_git, default_branch = self._folder_git_info(resolved)
        added_entry: dict[str, Any] = {}

        def _apply(cur: dict[str, Any] | None) -> dict[str, Any] | None:
            nonlocal added_entry
            if cur is None:
                return None
            folders: list[dict[str, Any]] = []
            for f in project_folders(cur):
                item = dict(f)
                if "git" not in item:
                    fg, fb = self._folder_git_info(Path(item["path"]))
                    item["git"] = fg
                    if fb:
                        item["default_branch"] = fb
                folders.append(item)
            for f in folders:
                with contextlib.suppress(OSError):
                    if str(Path(f["path"]).resolve()) == resolved_str:
                        raise Refused(tr(
                            f"{resolved_str} is already linked to {slug} as {f['alias']}",
                            f"{resolved_str} 已关联到 {slug}（别名 {f['alias']}）",
                        ))
            try:
                clean_alias = disambiguate_folder_alias(
                    resolved, [f["alias"] for f in folders], explicit_alias=alias
                )
            except ValueError as err:
                raise Refused(str(err)) from err
            added_entry = {"path": resolved_str, "alias": clean_alias, "git": is_git}
            if default_branch:
                added_entry["default_branch"] = default_branch
            folders.append(added_entry)
            return sync_registration_folders(cur, folders, slug=slug)

        updated = self.ctx.store.change_registration(slug, _apply)
        if not isinstance(updated, dict):
            raise NotFound(f"no project {project}")
        self._notify_workspace_change(slug, updated, f"[workspace] added folder {added_entry['alias']}: {resolved_str}")
        return {"ok": True, "project": slug, "added": added_entry, "folders": list(updated.get("folders") or [])}

    def remove_folder(self, project: str | Path, target: str, *, force: bool = False) -> dict[str, Any]:
        """Unlink a folder (by alias or path) from `project` without deleting files on disk."""
        tr = self.ctx.config.tr
        slug = self.projects.resolve_project_slug(str(project))
        rec = self.ctx.store.registration(slug) if slug else None
        if not isinstance(rec, dict):
            raise NotFound(f"no project {project}")
        repo_hint = str(rec.get("repo") or slug)
        role, _ = self._caller().memory_writer(repo_hint)
        if role not in ("user", "pm"):
            raise Refused(tr(
                "workspace folders are managed by the user (or the PM), not by a worker",
                "关联文件夹只能由用户（或 PM）增删，worker 不能改",
            ))

        def _match_idx(folders: list[dict[str, Any]]) -> int:
            for idx, f in enumerate(folders):
                if f.get("alias") == target:
                    return idx
            target_path = Path(target).expanduser()
            target_res = ""
            with contextlib.suppress(OSError):
                target_res = str(target_path.resolve())
            for idx, f in enumerate(folders):
                if f.get("path") == target:
                    return idx
                if target_res:
                    with contextlib.suppress(OSError):
                        if str(Path(f["path"]).resolve()) == target_res:
                            return idx
            return -1

        cur_folders = project_folders(rec)
        idx = _match_idx(cur_folders)
        if idx < 0:
            raise NotFound(tr(f"folder {target!r} is not linked to {slug}", f"项目 {slug} 未关联文件夹 {target!r}"))
        matched = cur_folders[idx]
        matched_res = ""
        with contextlib.suppress(OSError):
            matched_res = str(Path(matched["path"]).resolve())
        active_here: list[str] = []
        for t in self.ledger.project_tasks(slug):
            if t.status not in ACTIVE:
                continue
            t_repo = ""
            if t.repo:
                with contextlib.suppress(OSError):
                    t_repo = str(Path(t.repo).resolve())
            if (matched_res and t_repo == matched_res) or (matched.get("alias") and t.folder_alias == matched["alias"]):
                active_here.append(t.id)
        if active_here and not force:
            raise Refused(tr(
                f"{len(active_here)} active thread(s) still run in {matched['alias']} ({', '.join(active_here[:5])}); pass --force to unlink anyway",
                f"「{matched['alias']}」下仍有 {len(active_here)} 个进行中线程（{', '.join(active_here[:5])}），加 --force 可强制解除关联",
            ))

        removed_entry: dict[str, Any] = {}

        def _apply(cur: dict[str, Any] | None) -> dict[str, Any] | None:
            nonlocal removed_entry
            if cur is None:
                return None
            folders = project_folders(cur)
            hit = _match_idx(folders)
            if hit < 0:
                raise NotFound(tr(f"folder {target!r} is not linked to {slug}", f"项目 {slug} 未关联文件夹 {target!r}"))
            removed_entry = folders.pop(hit)
            return sync_registration_folders(cur, folders, slug=slug)

        updated = self.ctx.store.change_registration(slug, _apply)
        if not isinstance(updated, dict):
            raise NotFound(f"no project {project}")
        self._notify_workspace_change(
            slug, updated, f"[workspace] removed folder {removed_entry['alias']}: {removed_entry['path']}"
        )
        return {"ok": True, "project": slug, "removed": removed_entry, "folders": list(updated.get("folders") or [])}

    def rename_folder_alias(self, project: str | Path, target: str, new_alias: str) -> dict[str, Any]:
        """Rename a linked workspace folder's alias within `project`."""
        tr = self.ctx.config.tr
        slug = self.projects.resolve_project_slug(str(project))
        rec = self.ctx.store.registration(slug) if slug else None
        if not isinstance(rec, dict):
            raise NotFound(f"no project {project}")
        repo_hint = str(rec.get("repo") or slug)
        role, _ = self._caller().memory_writer(repo_hint)
        if role not in ("user", "pm"):
            raise Refused(tr(
                "workspace folders are managed by the user (or the PM), not by a worker",
                "关联文件夹只能由用户（或 PM）增删，worker 不能改",
            ))
        try:
            clean_alias = normalize_folder_alias(new_alias)
        except ValueError as err:
            raise Refused(str(err)) from err

        previous_alias = ""
        updated_entry: dict[str, Any] = {}

        def _apply(cur: dict[str, Any] | None) -> dict[str, Any] | None:
            nonlocal previous_alias, updated_entry
            if cur is None:
                return None
            folders = project_folders(cur)
            hit = -1
            for idx, f in enumerate(folders):
                if f.get("alias") == target:
                    hit = idx
                    break
            if hit < 0:
                target_res = ""
                with contextlib.suppress(OSError):
                    target_res = str(Path(target).expanduser().resolve())
                for idx, f in enumerate(folders):
                    if f.get("path") == target:
                        hit = idx
                        break
                    if target_res:
                        with contextlib.suppress(OSError):
                            if str(Path(f["path"]).resolve()) == target_res:
                                hit = idx
                                break
            if hit < 0:
                raise NotFound(tr(f"folder {target!r} is not linked to {slug}", f"项目 {slug} 未关联文件夹 {target!r}"))
            for idx, f in enumerate(folders):
                if idx != hit and str(f.get("alias") or "").casefold() == clean_alias.casefold():
                    raise Refused(tr(
                        f"folder alias {clean_alias!r} already exists in {slug}",
                        f"项目 {slug} 中已存在别名 {clean_alias!r}",
                    ))
            previous_alias = str(folders[hit].get("alias") or "")
            folders[hit] = {**folders[hit], "alias": clean_alias}
            updated_entry = dict(folders[hit])
            return sync_registration_folders(cur, folders, slug=slug)

        updated = self.ctx.store.change_registration(slug, _apply)
        if not isinstance(updated, dict):
            raise NotFound(f"no project {project}")
        return {
            "ok": True,
            "project": slug,
            "previous_alias": previous_alias,
            "alias": clean_alias,
            "folder": updated_entry,
            "folders": list(updated.get("folders") or []),
        }

    def _resolve_project_record(self, project: str | Path) -> tuple[str, dict[str, Any], str]:
        """Resolve `(slug, reg_dict, work_dir)` for a project given as folder, slug, PM name, or display name."""
        raw = str(project)
        slug = self.projects.resolve_project_slug(raw)
        rec = self.ctx.store.registration(slug) if (slug and valid_slug(slug)) else None
        if isinstance(rec, dict):
            rslug = registration_slug(rec) or slug
            folders = project_folders(rec)
            repo_val = str(rec.get("repo") or (folders[0]["path"] if folders else "") or "")
            work_dir = repo_val or str(self.ctx.home.project(rslug).root)
            return rslug, rec, work_dir
        repo = self.projects.registered_repo(project)
        rec2 = self.projects.pm_record(repo) if repo else None
        if isinstance(rec2, dict) and repo:
            rslug = registration_slug(rec2) or project_slug(repo)
            return rslug, rec2, repo
        raise NotFound(f"no PM registered for {project}")

    def _find_local_space_for_pm(
        self,
        open_spaces: Sequence[Mapping[str, Any]],
        *,
        space_id: str = "",
        terminal: str = "",
    ) -> Mapping[str, Any] | None:
        local = [s for s in open_spaces if isinstance(s, Mapping) and s.get("id") and not s.get("machine")]
        if space_id:
            for sp in local:
                if str(sp.get("id") or "") == space_id:
                    return sp
        if terminal:
            for sp in local:
                for tab in sp.get("tabs") or ():
                    for term in tab.get("terminals") or ():
                        if term.get("terminal") == terminal:
                            return sp
        return None

    def _close_idle_project_space(self, sp: Mapping[str, Any], pm_term: str) -> tuple[bool, bool]:
        """D1 smart close: fail-closed unless every non-PM terminal is confirmed finished or an idle default shell."""
        sp_id = str(sp.get("id") or "").strip()
        if not sp_id:
            return False, False
        tabs = sp.get("tabs")
        if not isinstance(tabs, Sequence) or isinstance(tabs, (str, bytes)):
            return False, True
        for tab in tabs:
            if not isinstance(tab, Mapping):
                return False, True
            raw_terms = tab.get("terminals")
            if not isinstance(raw_terms, Sequence) or isinstance(raw_terms, (str, bytes)):
                return False, True
            terms = [t for t in raw_terms if isinstance(t, Mapping)]
            if len(terms) != len(raw_terms):
                return False, True
            panes_count = tab.get("panes")
            if isinstance(panes_count, int) and panes_count > len(terms):
                return False, True
            for t in terms:
                addr = str(t.get("terminal") or "").strip()
                if not addr:
                    return False, True
                if pm_term and addr == pm_term:
                    continue
                try:
                    t_info = self.ctx.hc.get_raw(addr)
                except Exception:
                    return False, True
                if not isinstance(t_info, Mapping) or not t_info:
                    return False, True
                state = str(t_info.get("state") or "").strip()
                if state == "finished":
                    continue
                if state != "live":
                    return False, True
                if not is_shell_terminal(t_info) or bool(self._background_work(t_info)):
                    return False, True
        try:
            res = self.ctx.hc.app_do("space.close", {"id": sp_id, "confirmed": True}, timeout=10)
        except OSError:
            return False, True
        err_msg = launch_mod._app_reply_error(res)
        if res.returncode == 0 and not err_msg:
            return True, False
        return False, True

    def archive(self, project: str | Path) -> ArchiveResult:
        """Put a project away: its PM's session ends, its open tasks are paused, and its dedicated Space closes
        automatically when only the PM or idle shells remain (D1). The ledger, conversation, and handover stay."""
        tr = self.ctx.config.tr
        slug, rec, work_dir = self._resolve_project_record(project)
        repo_str = str(rec.get("repo") or "")
        label_name = Path(repo_str).name if repo_str else slug
        display_name = Path(repo_str).name if repo_str else (project_display_name(rec, "") or slug)
        pm_term = str(rec.get("terminal") or "").strip()
        if rec.get("archived"):
            already_archived = rec["archived"]
            return ArchiveResult(
                project=display_name,
                paused=0,
                already_archived=already_archived,
                lines=[tr(
                    f"{display_name} is already archived ({already_archived})",
                    f"{display_name} 已经归档（{already_archived}）",
                )],
                slug=slug,
                space_id=str(rec.get("space_id") or "").strip(),
                terminal=pm_term,
            )
        pm_info = (self.ctx.hc.get_raw(pm_term) or {}) if (rec.get("runtime") == "hc" and pm_term) else {}
        captured_space_id = str(
            rec.get("space_id") or (pm_info.get("labels") or {}).get("herdr.space") or ""
        ).strip()
        open_spaces = self.ctx.hc.app_spaces() if rec.get("runtime") == "hc" else []
        matched_space = self._find_local_space_for_pm(
            open_spaces, space_id=captured_space_id, terminal=pm_term
        ) if open_spaces else None
        if matched_space and not captured_space_id:
            captured_space_id = str(matched_space.get("id") or "").strip()
        already_archived = None

        def _archive_reg(cur: dict[str, Any] | None) -> dict[str, Any] | None:
            nonlocal already_archived
            if cur is None:
                return None
            if cur.get("archived"):
                already_archived = cur["archived"]
                return None
            cur["agent_session"] = None
            cur["archived"] = self.ctx.clock.now()[:10]
            if captured_space_id and not cur.get("space_id"):
                cur["space_id"] = captured_space_id
            return cur

        rec = self.ctx.store.change_registration(slug, _archive_reg)
        if already_archived:
            return ArchiveResult(
                project=display_name,
                paused=0,
                already_archived=already_archived,
                lines=[tr(
                    f"{display_name} is already archived ({already_archived})",
                    f"{display_name} 已经归档（{already_archived}）",
                )],
                slug=slug,
                space_id=captured_space_id,
                terminal=pm_term,
            )
        if not rec:
            raise NotFound(f"no PM registered for {project}")
        paused = 0
        for task in self.ledger.project_tasks(slug):
            if task.status in ARCHIVE_PAUSES:
                did_pause = False

                def _pause_task(cur: Any, ch: Any) -> dict[str, Any] | None:
                    nonlocal did_pause
                    if cur is None:
                        return None
                    raw = cur.raw
                    if raw["status"] not in ARCHIVE_PAUSES:
                        return None
                    raw["paused_from"], raw["status"] = raw["status"], "paused"
                    ch.note(tr("project archived", "项目归档"))
                    did_pause = True
                    return raw

                self.ledger.change(task.id, _pause_task)
                if did_pause:
                    paused += 1
        lines = [tr(f"{display_name} archived: {paused} tasks paused", f"{display_name} 已归档：{paused} 个任务暂停")]
        lines.append(end_pm(rec, label_name, ctx=self.ctx))  # last: the PM may be the session running this command
        space_closed, space_kept = (
            self._close_idle_project_space(matched_space, pm_term)
            if matched_space is not None
            else (False, False)
        )
        return ArchiveResult(
            project=display_name,
            paused=paused,
            lines=lines,
            slug=slug,
            space_id=captured_space_id,
            terminal=pm_term,
            space_closed=space_closed,
            space_kept=space_kept,
        )

    def _space_used_by_other_active(self, space_id: str, exclude_slug: str) -> bool:
        for other in self.ctx.store.registrations():
            if not isinstance(other, Mapping):
                continue
            oslug = registration_slug(other)
            if oslug == exclude_slug or other.get("archived"):
                continue
            if str(other.get("space_id") or "").strip() == space_id:
                return True
        return False

    def restore(
        self,
        project: str | Path,
        *,
        kind: str | None = None,
        model: str | None = None,
        no_app_space: bool = False,
    ) -> RestoreResult:
        """Bring an archived project back: its paused tasks return to where they were and a fresh PM starts from
        the handover, reusing its dedicated Space when still open or recreating it by original name."""
        tr = self.ctx.config.tr
        slug, rec, work_dir = self._resolve_project_record(project)
        folders_list = project_folders(rec)
        has_explicit = ("folders" in rec) or bool(rec.get("slug"))
        repo = str(rec.get("repo") or (folders_list[0]["path"] if folders_list else "") or "")
        display_name = project_display_name(rec, "" if not repo else repo) or slug
        archived = rec.get("archived")
        if not archived:
            return RestoreResult(
                project=display_name,
                restored=0,
                not_archived=True,
                lines=[tr(f"{display_name} is not archived", f"{display_name} 没有归档")],
                slug=slug,
            )
        # What would make the start fail, checked before anything changes.
        if folders_list:
            if not any(Path(f["path"]).is_dir() for f in folders_list):
                missing = folders_list[0]["path"]
                raise Refused(tr(f"{missing} is gone; {display_name} stays archived",
                                 f"{missing} 不存在了；{display_name} 仍是归档状态"))
        elif has_explicit:
            self.ctx.home.project(slug).ensure()
        else:
            if not repo or not Path(repo).is_dir():
                raise Refused(tr(f"{repo or slug} is gone; {display_name} stays archived",
                                 f"{repo or slug} 不存在了；{display_name} 仍是归档状态"))
        live = self.projects.find_pm(repo=slug if (has_explicit and not folders_list) else (repo or slug))
        if live:
            raise Refused(tr(
                f"the old PM of {display_name} still runs at {live['pane_id']}; end it first. {display_name} stays archived",
                f"{display_name} 的旧 PM 还在 {live['pane_id']} 运行，先把它关掉；{display_name} 仍是归档状态",
            ))
        if self.ctx.hc.server_status() is None:
            raise Refused(tr(f"herdr-core is not reachable; {display_name} stays archived",
                             f"herdr-core 连不上；{display_name} 仍是归档状态"))

        saved_space_id = str(rec.get("space_id") or "").strip()
        reuse_space_id = ""
        if not no_app_space and saved_space_id and not self._space_used_by_other_active(saved_space_id, slug):
            open_spaces = self.ctx.hc.app_spaces()
            if any(isinstance(s, Mapping) and not s.get("machine") and str(s.get("id") or "") == saved_space_id
                   for s in open_spaces):
                reuse_space_id = saved_space_id

        def _unarchive(cur: dict[str, Any] | None) -> dict[str, Any] | None:
            if cur is None:
                return None
            cur.pop("archived", None)
            return cur

        self.ctx.store.change_registration(slug, _unarchive)
        restored: dict[str, str] = {}
        for task in self.ledger.project_tasks(slug):
            if task.status == "paused" and task.get("paused_from"):
                prev_status: str | None = None

                def _restore_task(cur: Any, ch: Any) -> dict[str, Any] | None:
                    nonlocal prev_status
                    if cur is None:
                        return None
                    raw = cur.raw
                    if raw["status"] != "paused" or not raw.get("paused_from"):
                        return None
                    prev_status = raw.pop("paused_from")
                    raw["status"] = prev_status
                    ch.note(tr("project restored", "项目恢复"))
                    return raw

                self.ledger.change(task.id, _restore_task)
                if prev_status is not None:
                    restored[task.id] = prev_status
        handover = f"{self.ctx.procs.pm_script()} handover"
        prompt = "[from pm.py restore] " + tr(
            f"You are the PM of the {display_name} project (pm skill); the project was archived and has just been restored. "
            f"First run `{handover}` and take over from what it prints, nothing else. Then tell the user in three or "
            "four sentences what you took over and what is waiting for them.",
            f"你是 {display_name} 项目的 PM（pm skill），这个项目刚从归档中恢复。"
            f"先运行 `{handover}`，只按它给出的内容接手，"
            "然后用三四句话告诉用户：你接手了哪些在办的事、哪些事在等他。")
        start_folders: list[str] | None = [f["path"] for f in folders_list] if ("folders" in rec or not repo) else None
        start_repo: str | None = None if start_folders is not None else repo
        try:
            started = self.start(
                start_repo,
                folders=start_folders,
                kind=kind or rec.get("agent"),
                model=model,
                name="",
                space="current" if reuse_space_id else "new",
                space_id=reuse_space_id or None,
                prompt=prompt,
                no_app_space=no_app_space,
                slug=slug,
            )
        except (SystemExit, PmError) as stop:
            # Put it back as it was: archived, with the same tasks paused.
            self.ctx.store.change_registration(slug, lambda cur: {**(cur or rec), "archived": archived})
            for task_id, status in restored.items():
                def _repause(cur: Any, ch: Any, _st: str = status) -> dict[str, Any] | None:
                    if cur is None:
                        return None
                    raw = cur.raw
                    raw["status"], raw["paused_from"] = "paused", _st
                    ch.note(tr("restore failed; paused again", "恢复失败，重新暂停"))
                    return raw

                self.ledger.change(task_id, _repause)
            raise Refused(tr(f"{display_name} was not restored ({stop}); it stays archived",
                             f"{display_name} 没有恢复（{stop}）；仍是归档状态")) from stop
        lines = [*started.lines, tr(f"{display_name} restored: {len(restored)} tasks back",
                                    f"{display_name} 已恢复：{len(restored)} 个任务恢复原状态")]
        return RestoreResult(
            project=display_name,
            restored=len(restored),
            terminal=started.terminal,
            lines=lines,
            stderr_lines=started.stderr_lines,
            slug=started.slug or slug,
            name=started.name,
            display_name=started.display_name or display_name,
            cwd=started.cwd or work_dir,
            space_id=started.space_id or reuse_space_id or saved_space_id,
            space_name=started.space_name or str(rec.get("space_name") or display_name),
            space_reused=bool(reuse_space_id),
        )

    def rotate(
        self,
        repo_arg: str | Path,
        *,
        slug: str | None = None,
        notes: str | None = None,
        reason: str | None = None,
        model: str | None = None,
        profile: str | None = None,
        kind: str | None = None,
        transcript: str | None = None,
        force: bool = False,
        expected: dict[str, Any] | None = None,
        check_seat: Callable[[], None] | None = None,
    ) -> RotateResult:
        """Replace the PM session of a project with a fresh one that starts from `handover`."""
        eff_slug = str(slug or "").strip() if (slug and valid_slug(str(slug).strip())) else ""
        rec: dict[str, Any] | None = None
        repo: str | None = None
        if eff_slug:
            rec = self.ctx.store.registration(eff_slug)
            if rec:
                folders = project_folders(rec)
                repo = str(rec.get("repo") or (folders[0]["path"] if folders else "") or self.ctx.home.project(eff_slug).ensure())
        elif isinstance(repo_arg, str) and valid_slug(repo_arg):
            direct = self.ctx.store.registration(repo_arg)
            if direct is not None:
                rec = direct
                eff_slug = registration_slug(rec) or repo_arg
                folders = project_folders(rec)
                repo = str(rec.get("repo") or (folders[0]["path"] if folders else "") or self.ctx.home.project(eff_slug).ensure())
        if rec is None:
            repo = self.projects.project_root_for(repo_arg, slug=eff_slug or None)
            rec = self.projects.pm_record(repo) if repo else None
            if not rec and isinstance(repo_arg, str) and valid_slug(repo_arg):
                rec = self.ctx.store.registration(repo_arg)
        if not rec:
            raise NotFound("no PM registered for this project")
        resolved_slug = eff_slug or registration_slug(rec) or (project_slug(repo) if repo else str(repo_arg))
        if not repo:
            folders = project_folders(rec)
            repo = str(rec.get("repo") or (folders[0]["path"] if folders else "") or self.ctx.home.project(resolved_slug).ensure())
        with file_lock(self.ctx.home.project(resolved_slug).root / "rotation.lock"):
            reg = self.ctx.store.registration(resolved_slug)
            if not reg or reg.get("archived"):
                raise Refused("target_unavailable")
            if expected and (resolved_slug != expected["project"] or (reg.get("terminal") or reg.get("pane")) != expected["terminal"]
                             or int(reg.get("epoch") or 1) != expected["epoch"]):
                raise Refused("target_version_changed")
            if check_seat:
                check_seat()
            rotation = Rotation(self.ctx, resolved_slug, repo)
            if rotation.exists():
                if rotation.reconcile_locked() != "changed":
                    raise Refused("rotation_already_pending")
                reg = self.ctx.store.registration(resolved_slug)
                if expected:
                    raise Refused("target_version_changed")
            return self._rotate_registered(repo, reg, resolved_slug, notes, reason, model, profile, transcript, force, expected, kind)

    def _rotate_registered(self, repo, rec, slug, notes, reason, model, profile, transcript, force, expected, requested_kind):
        tr = self.ctx.config.tr
        d = self.ctx.home.project(slug).ensure()
        is_self = rec.get("pane") == self.ctx.pane
        eff_transcript = transcript or (self.ctx.agents.own_transcript() if is_self else "")
        rotation = Rotation(self.ctx, slug, repo)
        notes_text = f"Written {self.ctx.clock.now()} by the outgoing PM ({rec.get('pane')}).\n\n{notes.strip()}\n" if notes else ""
        (d / "handover.md").write_text(notes_text)
        previous: dict[str, Any] = {
            "pane": rec.get("pane"),
            "transcript": eff_transcript,
            "at": self.ctx.clock.now(),
            "tokens": context_tokens(eff_transcript) if eff_transcript else 0,
        }
        if isinstance(rec.get("agent_session"), dict):
            previous["agent_session"] = rec["agent_session"]
        name, handover = Path(repo).name, f"{self.ctx.procs.pm_script()} handover"
        display_name = project_display_name(rec, repo)
        eff_reason = swap_reason_text(reason=reason, model=model, profile=profile, ctx=self.ctx)
        snapshot = read_seat_state(repo, slug=slug, ctx=self.ctx)
        tui_seat = (rec.get("runtime") == "tui" and rec.get("seat") and snapshot.get("foreground_host")
                    and snapshot.get("terminal") == rec.get("pane") and snapshot.get("agent_pid"))
        if tui_seat and self.ctx.tui.socket_session() != rec.get("session"):
            raise Refused("active_seat_unverified")
        if rec.get("runtime") != "hc" and not tui_seat:
            # The herdr TUI: the new PM opens in a tab of its own, so it says what it took over, as before.
            prompt = "[from pm.py rotate] " + tr(
                f"You are the PM of the {display_name} project (pm skill), replacing the session that was just rotated "
                "out. If the startup notice says another PM exists, that is the one you replace; the registration is "
                f"about to move to you. First run `{handover}` and take over from what it prints, nothing else. Then tell "
                "the user in three or four sentences what you took over and what is waiting for them.",
                f"你是 {display_name} 项目的 PM（pm skill），接替刚轮换下去的上一任会话。"
                "启动提示里如果说另有一个 PM，那就是你要接替的那一个，登记马上会转到你名下。"
                f"先运行 `{handover}`，只按它给出的内容接手，"
                "然后用三四句话告诉用户：你接手了哪些在办的事、哪些事在等他。")
            args_bag = types.SimpleNamespace(repo=repo, notes=notes, reason=reason, model=model, kind=requested_kind, profile=profile, transcript=transcript)
            if getattr(self.ctx, "_legacy", False) and rotate_mod.rotate_herdr is not rotate_mod._DEFAULT_ROTATE_HERDR:
                res = rotate_mod.rotate_herdr(args_bag, repo, rec, previous, prompt, is_self)
                return RotateResult(mode="tui", lines=list(res) if isinstance(res, list) else [])
            lines = rotate_mod._rotate_herdr_impl(args_bag, repo, rec, previous, prompt, is_self, ctx=self.ctx)
            return RotateResult(mode="tui", lines=lines)

        prompt = "[from pm.py rotate] " + takeover_prompt(display_name, handover, eff_reason, ctx=self.ctx)
        term = rec["pane"] if tui_seat else rec["terminal"]
        old = {} if tui_seat else self.ctx.hc.get_raw(term) or {}
        if not tui_seat and rec.get("seat") and old.get("state") != "live" and snapshot.get("agent_pid"):
            raise Refused("active_seat_unverified")
        if old.get("state") == "live" and not self.projects.owns_pm_label(rec, old.get("labels")):
            raise Refused(f"cannot rotate hc:{term}: its PM label does not identify {slug}")
        prev_kind = rec.get("agent") or self.ctx.agents.terminal_kind(old) or "claude"
        kind, target_model, target_effort = rotate_mod.resolve_rotate_target(profile, model, prev_kind, kind=requested_kind, ctx=self.ctx)
        if expected and (kind != expected["desired_kind"] or target_model != expected["desired_model"]):
            raise Refused("rotation_profile_changed")
        eff_model = pm_model(kind, target_model or None, ctx=self.ctx)
        if kind != prev_kind:
            old_args = []
            argv = launch_mod.pm_start_argv(repo, kind, eff_model, prompt, slug=slug, wrap=False, ctx=self.ctx)
        else:
            old_args = outgoing_agent_args(repo, old, kind, slug=slug, ctx=self.ctx)
            argv = pm_argv(
                kind,
                successor_argv(kind, old_args, eff_model, prompt, ctx=self.ctx),
                repo,
                slug=slug,
                wrap=False,
                ctx=self.ctx,
            )
        if snapshot.get("foreground_host") and not launch_mod.is_host_command(argv):
            argv = launch_mod.host_command(self.ctx.home.root, slug, argv, kind)
        if target_effort and kind == "claude":
            argv = rotate_mod._apply_claude_effort(argv, target_effort)
        if not launch_mod.is_host_command(argv):
            argv = self.ctx.agents.launch_wrap(kind, argv)
        self._ensure_pm_workspace_trusted(kind, repo, repo=repo)

        if tui_seat or in_seat(repo, rec, old, slug=slug, ctx=self.ctx):
            seat = read_seat_state(repo, slug=slug, ctx=self.ctx)
            agent_pid = seat.get("agent_pid") if isinstance(seat.get("agent_pid"), int) else None
            spec = {
                "argv": argv,
                "kind": kind,
                "prompt": launch_mod.seat_prompt(kind, argv, prompt, self.ctx),
                "at": self.ctx.clock.now(),
                "space_id": (old.get("labels") or {}).get("herdr.space"),
                "created_ts": self.ctx.clock.time(),
                "previous": {**previous, "terminal": term, "agent": prev_kind, "args": old_args},
            }
            if not agent_pid or seat.get("terminal") != term:
                raise Refused("active_seat_unverified")
            txn = rotation.prepare(rec, seat, spec, eff_reason)
            rotation.start_retirement(txn, force)
            if tui_seat:
                return RotateResult(mode="seat", lines=["restricted seat rotation queued"])
            deliver_mod.Delivery(self.ctx, repo, slug=slug).ensure_running()
            lines = [tr(
                f"next PM session queued in seat hc:{term} (in the same terminal); the outgoing session ends once its turn "
                "is over" + (". End this turn briefly (one short line); the new session takes over next." if is_self else "."),
                f"下一任 PM 会话已排入座位 hc:{term}（同一个终端）；当前会话在这一轮结束后退出并交棒"
                + ("。简短结束这一轮即可（一句话收尾），下一任会话马上接手。" if is_self else "。"))]
            return RotateResult(mode="seat", lines=lines)

        # Legacy non-seat PM: perform one last terminal rotation so the PM enters a fixed `pm.py seat` terminal.
        s_argv = seat_argv(
            repo,
            argv,
            kind=kind,
            slug=slug,
            prompt=launch_mod.seat_prompt(kind, argv, prompt, self.ctx),
            ctx=self.ctx,
        )
        pm_label = slug if (rec.get("slug") or "folders" in rec or slug != project_slug(repo)) else name
        with rotation.migration(rec):
            started = self._start_pm_terminal_result(repo, s_argv, (old.get("labels") or {}).get("herdr.space"), display_name=display_name)
            made = started.terminal
            if not made:
                raise Refused("could not start the new PM seat; the old PM stays registered")
            retired = term
            self.ctx.hc.keep(made)
            self.ctx.hc.label(made, f"pm={pm_label}", "pm.seat=1")

            def _rotate_legacy_into_seat(cur: dict[str, Any] | None) -> dict[str, Any]:
                if not cur or cur.get("archived") or cur.get("pane") != rec.get("pane") or epoch(cur) != epoch(rec):
                    raise Refused("target_version_changed")
                fresh = dict(cur)
                fresh["agent_session"] = None
                cur_ep = record_endpoint(fresh)
                _bind_hc_session(fresh, made, kind, (cur_ep.epoch if cur_ep else 1) + 1)
                sp_id = str(
                    started.space_id
                    or ((self.ctx.hc.get_raw(made) or {}).get("labels") or {}).get("herdr.space")
                    or (old.get("labels") or {}).get("herdr.space")
                    or ""
                ).strip()
                if sp_id and not fresh.get("space_id"):
                    fresh["space_id"] = sp_id
                fresh.update({"seat": True, "claimed": self.ctx.clock.now(), "agent": kind,
                              "previous": {**previous, "terminal": retired},
                              "rotations": fresh.get("rotations", 0) + 1})
                return fresh

            target = _rotate_legacy_into_seat(rec)
            rotation.stage_candidate(target)
            try:
                rotation.wait_candidate(target)
                scoped = bool(self.ctx.env.get("HC_SCOPE"))
                if scoped:
                    # Arm cleanup while the source still owns the registration. The helper waits for publication.
                    self._end_session_later(repo, retired, kill_terminal=True, force=force, after_migration=(slug, made))
                self.ctx.store.change_registration(slug, _rotate_legacy_into_seat)
            except Exception:
                self.ctx.hc.kill(made)
                raise
            self.ctx.hc.label(retired, "pm=")
        rotated_ep = parse_legacy_endpoint(f"hc:{made}", runtime_hint="hc")
        new_reg_after = self.ctx.store.registration(slug) or {}
        TurnTracker(self.ctx, repo, slug=slug).pm_mailbox.requeue_unconsumed_on_epoch_change(
            int(new_reg_after.get("epoch") or 1), endpoint_uid=rotated_ep.uid if rotated_ep else ""
        )
        old_pm_panes = {rec.get("pane"), f"hc:{retired}", (rec.get("previous") or {}).get("pane")
                        if isinstance(rec.get("previous"), dict) else ""}
        move_pm_tasks_to_pane(repo, old_pm_panes, f"hc:{made}", slug=slug, ctx=self.ctx)
        record_swap_notice(repo, eff_reason, by=f"hc:{made}", slug=slug, ctx=self.ctx)
        deliver_mod.Delivery(self.ctx, repo, slug=slug).ensure_running()
        self.ctx.hc.name_tab(made, pm_tab_name(repo, display_name))
        self.ctx.hc.name_tab(retired, "", only_if=pm_tab_name(repo, display_name))
        warn = None if scoped else self._end_session_later(repo, retired, kill_terminal=True, force=force)
        no_tab = [] if started.has_tab else [launch_mod.no_tab_warning(made, ctx=self.ctx)]
        lines = [*([] if not warn else [warn]), *no_tab, tr(
            f"new PM seat started in hc:{made} (migrated from legacy PM hc:{retired}); hc:{retired} ends once its "
            "turn is over"
            + (". End this turn briefly (one short line); the new session takes over next." if is_self else "."),
            f"新 PM 座位已在 hc:{made} 启动（从旧式 PM hc:{retired} 迁入座位）；hc:{retired} 在这一轮结束后自动关掉"
            + ("。简短结束这一轮即可（一句话收尾），下一任会话马上接手。" if is_self else "。"))]
        return RotateResult(mode="legacy_to_seat", lines=lines)

    def seat(
        self,
        repo_arg: str | Path,
        argv_raw: Sequence[str],
        *,
        slug: str = "",
        kind: str = "",
        prompt: str = "",
        no_shell: bool = False,
    ) -> SeatResult:
        """Run inside the project's fixed PM terminal and host one PM session after another across rotations."""
        tr = self.ctx.config.tr
        if slug and not valid_slug(slug):
            raise Refused(tr("Invalid project identifier.", "项目标识无效。"))
        repo = self.projects.project_root_for(repo_arg, slug=slug or None)
        if not repo:
            raise Refused(f"{repo_arg} is not a directory")
        argv = list(argv_raw[1:] if list(argv_raw[:1]) == ["--"] else argv_raw)
        if not argv:
            raise Refused("pm.py seat requires an agent command after `--`")
        seat_registration = (self.ctx.store.registration(slug) if slug else self.projects.pm_record(repo)) or {}
        owner_slug = slug or registration_slug(seat_registration) or project_slug(repo)
        proj_files = self.ctx.home.project(owner_slug)
        lock_path = proj_files.ensure() / "seat.lock"
        lock_fh = open(lock_path, "a+")
        try:
            lock_file(lock_fh)
        except OSError:
            holder = read_seat_state(repo, slug=owner_slug, ctx=self.ctx)
            lock_fh.close()
            where = f" in hc:{holder['terminal']}" if holder.get("terminal") else ""
            label = owner_slug if (slug or seat_registration) else Path(repo).name
            raise Refused(f"PM seat for {label} is already running{where} (pid {holder.get('pid') or '?'})")
        if not osutil.WINDOWS:
            with contextlib.suppress(OSError):
                os.set_inheritable(lock_fh.fileno(), False)
        legacy_live = legacy_seat_files(self.ctx, owner_slug, seat_registration, require_lock=True)
        if legacy_live is not None:
            holder = read_seat_state(repo, slug=owner_slug, rec=seat_registration, ctx=self.ctx)
            unlock_file(lock_fh)
            lock_fh.close()
            where = f" in hc:{holder['terminal']}" if holder.get("terminal") else ""
            label = owner_slug if (slug or seat_registration) else Path(repo).name
            raise Refused(f"PM seat for {label} is already running{where} (pid {holder.get('pid') or '?'})")
        live = self.projects.find_pm(repo=owner_slug if (slug or seat_registration) else repo)
        rotation = Rotation(self.ctx, owner_slug, repo)
        if live and self.ctx.pane and live["pane_id"] != self.ctx.pane and rotation.candidate.exists():
            limit = self.ctx.clock.monotonic() + seat_mod.SEAT_START_WAIT
            while rotation.candidate.exists() and self.ctx.clock.monotonic() < limit:
                current = self.ctx.store.registration(rotation.slug) or {}
                if rotation.candidate_registration(current, self.ctx.pane):
                    live = None
                    break
                if read(rotation.candidate).get("target"):
                    break
                self.ctx.clock.sleep(0.1)
        if live and self.ctx.pane and live["pane_id"] != self.ctx.pane:
            unlock_file(lock_fh)
            lock_fh.close()
            label = owner_slug if (slug or seat_registration) else Path(repo).name
            raise Refused(f"PM for {label} already exists at {live['pane_id']}; refusing second seat")
        hc_term = self.ctx.hc_terminal
        loaded_source_sha = str(runtime_identity().get("source_sha") or "")
        reloaded = seat_mod.pop_seat_reload(repo, slug=owner_slug, terminal=hc_term or self.ctx.pane, ctx=self.ctx)
        dorm = dormancy_mod.Dormancy(self.ctx, owner_slug, seat_root=proj_files.root)
        if reloaded is None:
            # Discard any leftover next-session.json from before this seat process started.
            proj_files.next_session.unlink(missing_ok=True)
            # A sleep left behind by an earlier seat of this terminal (it ended or crashed while the PM slept): this seat
            # starts the PM afresh, so the project PM is awake again (P4).
            dorm.reset("seat started")
        elif reloaded.get("mode") != "sleep" and not reloaded.get("keep_dormancy"):
            dorm.reset("seat reloaded")

        tty_fd, saved_termios = None, None
        if not osutil.WINDOWS and sys.stdin.isatty() and sys.stdout.isatty():
            try:
                tty_fd = os.dup(sys.stdin.fileno())
                os.set_inheritable(tty_fd, False)
                if termios is not None:
                    saved_termios = termios.tcgetattr(tty_fd)
            except OSError:
                if tty_fd is not None:
                    with contextlib.suppress(OSError):
                        os.close(tty_fd)
                tty_fd, saved_termios = None, None

        stopping, active_proc = [False], [None]
        saved_signals: dict[Any, Any] = {}

        def _on_stop(signum: int, _frame: Any) -> None:
            stopping[0] = True
            proc = active_proc[0]
            if proc is not None and proc.poll() is None:
                if osutil.WINDOWS:
                    osutil.stop_pid_group(proc.pid)
                else:
                    with contextlib.suppress(OSError):
                        os.killpg(proc.pid, signum)

        if osutil.WINDOWS:
            for sig_name in ("SIGTERM", "SIGBREAK"):
                sig = getattr(signal, sig_name, None)
                if sig is not None:
                    with contextlib.suppress(OSError, ValueError):
                        saved_signals[sig] = signal.getsignal(sig)
                        signal.signal(sig, _on_stop)
        else:
            for sig_name, handler in (("SIGINT", signal.SIG_IGN), ("SIGTTOU", signal.SIG_IGN),
                                      ("SIGTTIN", signal.SIG_IGN), ("SIGTERM", _on_stop), ("SIGHUP", _on_stop)):
                sig = getattr(signal, sig_name, None)
                if sig is not None:
                    with contextlib.suppress(OSError, ValueError):
                        saved_signals[sig] = signal.getsignal(sig)
                        signal.signal(sig, handler)

        win_job = _create_win_kill_job() if osutil.WINDOWS else None
        last_rc = 0
        managed = False
        reexecing = False
        patrol = seat_mod.SeatPatrol(self.ctx, repo, owner_slug)

        def _try_reexec(payload: Mapping[str, Any], target_kind: str, fallback_argv: Sequence[str]) -> bool:
            """Write `seat-reload.json`, restore cooked/sane PTY termios, and `os.execv` into updated `pm.py seat`.

            Returns True only when a test-injected `reexec_seat` returned instead of replacing the process;
            in production `os.execv` never returns, and on `OSError` we record failure backoff and continue in-process."""
            if not seat_mod.can_reexec_seat(self.ctx):
                patrol.record_reexec_failure()
                return False
            reexec_cmd = [
                sys.executable,
                str(self.ctx.procs.launcher()),
                "--home", str(self.ctx.home.root),
                "seat", "--repo", repo,
                *(["--slug", owner_slug] if owner_slug else []),
                *(["--kind", target_kind] if target_kind else []),
                *(["--no-shell"] if no_shell else []),
                "--", *list(fallback_argv),
            ]
            # Restore original cooked PTY termios (ECHO|ICANON) before os.execv so the new seat captures sane
            # terminal attributes instead of raw mode left behind by the outgoing TUI agent.
            _reclaim_tty(tty_fd)
            _reset_seat_tty(tty_fd, saved_termios, flush_input=True)
            seat_mod.write_seat_reload(repo, payload, slug=owner_slug, ctx=self.ctx)
            try:
                seat_mod.reexec_seat(reexec_cmd)
            except OSError:
                patrol.record_reexec_failure()
                with contextlib.suppress(OSError):
                    seat_mod.seat_reload_path(repo, slug=owner_slug, ctx=self.ctx).unlink(missing_ok=True)
                return False
            return True

        try:
            if tty_fd is not None:
                _drain_seat_child(None, tty_fd)
                if termios is not None:
                    with contextlib.suppress(OSError):
                        saved_termios = termios.tcgetattr(tty_fd)
            seq = int(reloaded.get("seq") or 0) if isinstance(reloaded, Mapping) else 0
            if isinstance(reloaded, Mapping) and reloaded.get("mode") == "sleep":
                _reclaim_tty(tty_fd)
                _reset_seat_tty(tty_fd, saved_termios, flush_input=True)
                sleep_kind = str(reloaded.get("kind") or kind or self.ctx.agents.kind_from_argv(argv) or "claude")
                spec = self._sleep_in_seat(
                    repo, owner_slug, dorm, rotation, Rotation(self.ctx, owner_slug, repo),
                    sleep_kind, stopping, tty_fd, seq, patrol=patrol, source_sha=loaded_source_sha,
                )
            elif isinstance(reloaded, Mapping) and isinstance(reloaded.get("spec"), Mapping) and reloaded["spec"].get("argv"):
                spec = dict(reloaded["spec"])
            else:
                spec = {
                    "argv": argv,
                    "kind": kind or self.ctx.agents.kind_from_argv(argv) or "claude",
                    "prompt": prompt or "",
                    "rotated_in": False,
                    "is_fallback": False,
                }
            while spec is not None and not stopping[0]:
                if spec.get("_reexec_sleep"):
                    sleep_kind = str(spec.get("kind") or kind or "claude")
                    if _try_reexec(
                        {"mode": "sleep", "kind": sleep_kind, "seq": seq,
                         "terminal": hc_term or self.ctx.pane, "reason": str(spec.get("reason") or "code_upgrade"),
                         "keep_dormancy": True},
                        sleep_kind,
                        argv,
                    ):
                        reexecing = True
                        break
                    spec = self._sleep_in_seat(
                        repo, owner_slug, dorm, rotation, Rotation(self.ctx, owner_slug, repo),
                        sleep_kind, stopping, tty_fd, seq, patrol=patrol, source_sha=loaded_source_sha,
                    )
                    continue
                seq += 1
                patrol.reset_session()
                _reclaim_tty(tty_fd)
                _reset_seat_tty(
                    tty_fd,
                    saved_termios,
                    flush_input=(seq > 1 or reloaded is not None),
                    clear_screen=(seq > 1 or reloaded is not None),
                )
                cur_kind = spec.get("kind") or self.ctx.agents.kind_from_argv(spec["argv"]) or "claude"
                base_turn = ((self.ctx.hc.get_raw(hc_term) or {}).get("turn") or 0) if hc_term else 0
                if spec.get("rotated_in") and hc_term:
                    rot_label = (
                        owner_slug
                        if (slug or seat_registration.get("slug") or "folders" in seat_registration or owner_slug != project_slug(repo))
                        else Path(repo).name
                    )
                    self.ctx.hc.label(hc_term, f"pm={rot_label}", "pm.seat=1")
                seat_slug = owner_slug
                if not launch_mod.is_host_command(spec["argv"]):
                    if managed or launch_mod.restricted_pm(self.ctx, seat_slug, cur_kind, spec["argv"]):
                        spec["argv"] = launch_mod.host_command(self.ctx.home.root, seat_slug, spec["argv"], cur_kind)
                managed = launch_mod.is_host_command(spec["argv"])
                child_env = successor_env(kind=cur_kind, argv=spec["argv"], ctx=self.ctx)
                applied_compact_env = launch_mod.pm_compact_env(cur_kind, spec["argv"], ctx=self.ctx)
                if managed:
                    child_env["PM_FOREGROUND_OPENING"] = spec.get("prompt") or ""
                else:
                    child_env["PATH"] = osutil.engine_search_path(child_env)
                    agent_kind = self.ctx.agents.get(cur_kind)
                    if spec["argv"]:
                        if (
                            (agent_kind.program and Path(str(spec["argv"][0])).name == agent_kind.program)
                            or self.ctx.agents.is_launcher_wrapped(cur_kind, spec["argv"])
                        ):
                            spec["argv"] = self.ctx.agents.launch_wrap(cur_kind, spec["argv"])
                        else:
                            spec["argv"] = disable_interactive_shell_job_control(spec["argv"])
                    if (cur_kind in launch_mod.AGY_KINDS and spec.get("prompt")
                            and len(agent_kind.spec.argv) == 1
                            and seat_mod.agy_interactive_prompt(spec["argv"], child_env, repo)):
                        spec["argv"] = [*spec["argv"], "--prompt-interactive", spec["prompt"]]
                        spec["prompt"] = ""
                transaction = Rotation(self.ctx, spec.get("project") or owner_slug, repo)
                self._ensure_pm_workspace_trusted(cur_kind, repo, repo=repo)
                pre_screen: str | None = None
                pre_screen_sha = ""
                if hc_term and not managed:
                    with contextlib.suppress(Exception):
                        pre_screen = self.ctx.hc.read(hc_term) or ""
                    pre_marks = seat_mod.READY_MARKS.get(cur_kind, ())
                    if pre_screen and pre_marks and any(m in pre_screen for m in pre_marks):
                        norm_pre = "\n".join(line.rstrip() for line in pre_screen.splitlines()).strip()
                        pre_screen_sha = hashlib.sha256(norm_pre.encode("utf-8", "replace")).hexdigest()
                started_ms = int(self.ctx.clock.time() * 1000)
                try:
                    proc = _spawn_seat_child(spec["argv"], repo, child_env, win_job=win_job)
                except OSError as exc:
                    if not spec.get("rotation_id") or spec.get("is_fallback"):
                        raise
                    why = f"successor launch failed: {exc}"
                    transaction.fallback(spec, why, seq + 1)
                    spec = build_fallback_spec(repo, spec, why, slug=owner_slug, ctx=self.ctx)
                    continue
                active_proc[0] = proc
                _hand_tty_to_child(tty_fd, proc.pid)
                write_seat_state(repo, {"pid": os.getpid(), "terminal": hc_term or self.ctx.pane, "agent_pid": proc.pid,
                                        "kind": cur_kind, "argv": spec["argv"], "started_at": self.ctx.clock.now(),
                                        "started_ms": started_ms, "base_turn": base_turn,
                                        "session_seq": seq, "foreground_host": managed,
                                        "source_sha": loaded_source_sha,
                                        **({"pre_screen_sha": pre_screen_sha} if pre_screen_sha else {}),
                                        **({"compact_env": applied_compact_env} if applied_compact_env else {}),
                                        # P4: this seat waits for a wake when its agent is put to sleep; an older
                                        # seat would end instead, so the deliverer never puts its agent to sleep.
                                        **({} if managed else {"dormancy": dormancy_mod.SEAT_CAPABILITY})},
                                       slug=owner_slug, ctx=self.ctx)
                if spec.get("wake_id"):
                    # P4: the PM was asleep. A native resume must come up; one that ends first (an unknown session,
                    # an engine that cannot resume) is replaced by a new session from the handover.
                    woke, how = (dormancy_mod.confirm_resume(self.ctx, proc, hc_term, cur_kind, started_ms, baseline_screen=pre_screen)
                                 if spec.get("resume_of") else (True, "fallback"))
                    if not woke:
                        active_proc[0] = None
                        if proc.poll() is None:
                            _drain_seat_child(proc.pid, tty_fd, force_stop=True)
                        proc.wait()
                        _drain_seat_child(proc.pid, tty_fd)
                        _reclaim_tty(tty_fd)
                        spec = self._dormancy_fallback(repo, seat_slug, dorm, spec, how)
                        continue
                    dorm.finish_wake(spec["wake_id"], mode="fallback" if spec.get("is_fallback") else "resumed",
                                     reason=spec.get("wake_reason") or how, agent_pid=proc.pid)
                    if spec.get("resume_of"):
                        reg_now = (self.ctx.store.registration(seat_slug) if seat_slug else None) or self.projects.pm_record(repo)
                        if isinstance(reg_now, Mapping):
                            osutil.unfailing(
                                dormancy_mod.remember_pm_session_for,
                                self.ctx, reg_now, session_id=str(spec["resume_of"]), kind=cur_kind,
                            )
                elif spec.get("reloaded_resume") and spec.get("resume_of"):
                    woke, how = dormancy_mod.confirm_resume(self.ctx, proc, hc_term, cur_kind, started_ms, baseline_screen=pre_screen)
                    if not woke:
                        active_proc[0] = None
                        if proc.poll() is None:
                            _drain_seat_child(proc.pid, tty_fd, force_stop=True)
                        proc.wait()
                        _drain_seat_child(proc.pid, tty_fd)
                        _reclaim_tty(tty_fd)
                        spec = self._dormancy_fallback(repo, seat_slug, dorm, spec, how)
                        continue
                    reg_now = (self.ctx.store.registration(seat_slug) if seat_slug else None) or self.projects.pm_record(repo)
                    if isinstance(reg_now, Mapping):
                        osutil.unfailing(
                            dormancy_mod.remember_pm_session_for,
                            self.ctx, reg_now, session_id=str(spec["resume_of"]), kind=cur_kind,
                        )
                    reload_why = str(spec.get("reload_reason") or "seat reload")
                    by = f"hc:{hc_term}" if hc_term else self.ctx.pane
                    Conversation(self.ctx, repo, slug=seat_slug).record(
                        "event",
                        source="seat-reload",
                        event="seat_reloaded",
                        reason=reload_why,
                        session_id=str(spec["resume_of"]),
                        by=by,
                        wake=False,
                        notice=True,
                        text=tr(
                            f"PM seat reloaded smoothly ({reload_why}) and resumed the active session.",
                            f"PM 座位已平滑重载（{reload_why}），并无损续接原会话。",
                        ),
                    )
                elif dorm.state() != "awake":
                    dorm.reset("another session started")
                if not managed and hc_term and spec.get("prompt"):
                    _seat_prompt_sender(proc, hc_term, cur_kind, spec["prompt"], repo=repo, slug=seat_slug, ctx=self.ctx)
                startup_aborted = False
                startup_abort_reason = ""
                if spec.get("rotation_id") and not managed:
                    deadline = self.ctx.clock.monotonic() + seat_mod.SEAT_START_WAIT
                    while proc.poll() is None and not stopping[0] and transaction.pending.exists():
                        transaction.reconcile()
                        if not transaction.pending.exists():
                            break
                        if self.ctx.clock.monotonic() >= deadline:
                            abort_why = f"successor did not become ready within {seat_mod.SEAT_START_WAIT}s"
                            if transaction.abort_startup(spec["rotation_id"], proc.pid, abort_why):
                                startup_aborted = True
                                startup_abort_reason = abort_why
                                osutil.stop_pid_group(proc.pid)
                            break
                        self.ctx.clock.sleep(seat_mod.SEAT_POLL)

                pending_reload: list[dict[str, Any]] = []

                def _on_patrol_tick() -> bool:
                    if not patrol.due():
                        return False
                    plan = patrol.check_smooth_reload(
                        proc.pid, cur_kind, spec["argv"],
                        term=hc_term, managed=managed, rotation=transaction, dorm=dorm,
                    )
                    if plan is not None:
                        resume_argv = _resume_command(
                            self.ctx, repo, owner_slug,
                            {"kind": cur_kind, "argv": spec["argv"], "session": plan["session"]},
                        )
                        if resume_argv and patrol.execute_smooth_stop(proc.pid, plan, term=hc_term, rotation=transaction):
                            pending_reload.append({**plan, "resume_argv": resume_argv})
                            return True
                    patrol.check_idle_compact(
                        proc.pid, cur_kind, spec["argv"],
                        term=hc_term, managed=managed, rotation=transaction, dorm=dorm,
                    )
                    return False

                started, reason = _wait_seat_session(repo, proc, cur_kind, base_turn,
                    rotated_in=bool(spec.get("rotated_in") and not managed and not spec.get("rotation_id")),
                    stopping=stopping, slug=owner_slug,
                    on_tick=None if managed else _on_patrol_tick, ctx=self.ctx,
                    baseline_screen=pre_screen)
                if stopping[0] and proc.poll() is None:
                    _drain_seat_child(proc.pid, tty_fd, force_stop=True)
                last_rc = proc.wait()
                _drain_seat_child(proc.pid, tty_fd)
                if spec.get("rotation_id"):
                    started = (not startup_aborted) and (not transaction.pending.exists())
                    if startup_abort_reason and not reason:
                        reason = startup_abort_reason
                active_proc[0] = None
                _reclaim_tty(tty_fd)
                write_seat_state(repo, {"pid": os.getpid(), "terminal": hc_term or self.ctx.pane, "agent_pid": None,
                                        "kind": cur_kind, "argv": spec["argv"], "started_at": self.ctx.clock.now(),
                                        "session_seq": seq, "foreground_host": managed,
                                        "source_sha": loaded_source_sha},
                                       slug=owner_slug, ctx=self.ctx)
                if stopping[0]:
                    break
                with file_lock(rotation.lock):
                    nxt, expired_nxt = pop_next_session(repo, slug=owner_slug, ctx=self.ctx)
                if nxt is not None:
                    next_spec = {**nxt, "rotated_in": True, "is_fallback": False}
                    patrol.check_code_upgrade()
                    if patrol.code_stale and launch_mod.pm_auto_reload_seat(ctx=self.ctx) and patrol.can_attempt_reexec(explicit=False):
                        if _try_reexec(
                            {"mode": "spec", "spec": next_spec, "seq": seq,
                             "terminal": hc_term or self.ctx.pane, "reason": "code_upgrade"},
                            str(next_spec.get("kind") or cur_kind),
                            next_spec["argv"],
                        ):
                            reexecing = True
                            break
                    spec = next_spec
                    continue
                if expired_nxt is not None:
                    why = tr(f"queued rotation expired after {SEAT_NEXT_MAX_AGE}s",
                             f"排队的轮换已超过 {SEAT_NEXT_MAX_AGE} 秒过期")
                    if expired_nxt.get("rotation_id"):
                        transaction.fallback(expired_nxt, why, seq + 1)
                    spec = build_fallback_spec(repo, expired_nxt, why, slug=owner_slug, ctx=self.ctx)
                    continue
                if pending_reload:
                    plan = pending_reload.pop()
                    resume_spec = {
                        "argv": plan["resume_argv"],
                        "kind": cur_kind,
                        "prompt": "",
                        "rotated_in": False,
                        "is_fallback": False,
                        "resume_of": str(plan["session"].get("id") or ""),
                        "reloaded_resume": True,
                        "reload_reason": str(plan.get("reason") or "seat reload"),
                        "_checkpoint": {"kind": cur_kind, "session": plan["session"]},
                    }
                    if plan.get("reexec"):
                        if _try_reexec(
                            {"mode": "resume", "spec": resume_spec, "seq": seq,
                             "terminal": hc_term or self.ctx.pane, "reason": resume_spec["reload_reason"]},
                            cur_kind,
                            plan["resume_argv"],
                        ):
                            reexecing = True
                            break
                    spec = resume_spec
                    continue
                if not managed and dorm.slept(proc.pid):
                    # P4: the deliverer put this PM to sleep. Keep the terminal, wait for one wake, then resume.
                    woke_spec = self._sleep_in_seat(
                        repo, owner_slug, dorm, rotation, transaction,
                        cur_kind, stopping, tty_fd, seq, patrol=patrol, source_sha=loaded_source_sha,
                    )
                    if (woke_spec is not None and not woke_spec.get("_reexec_sleep")
                            and patrol.check_code_upgrade() and launch_mod.pm_auto_reload_seat(ctx=self.ctx)
                            and patrol.can_attempt_reexec(explicit=False)):
                        if _try_reexec(
                            {"mode": "spec", "spec": woke_spec, "seq": seq,
                             "terminal": hc_term or self.ctx.pane, "reason": "code_upgrade",
                             "keep_dormancy": True},
                            str(woke_spec.get("kind") or cur_kind),
                            woke_spec["argv"],
                        ):
                            reexecing = True
                            break
                    spec = woke_spec
                    continue
                if spec.get("rotated_in") and not spec.get("is_fallback") and (
                        not started or (managed and last_rc and not spec.get("rotation_id"))):
                    why = reason or f"successor exited with code {last_rc}"
                    if spec.get("rotation_id"):
                        transaction.fallback(spec, why, seq + 1)
                    spec = build_fallback_spec(repo, spec, why, slug=owner_slug, ctx=self.ctx)
                    continue
                spec = None
        finally:
            _reclaim_tty(tty_fd)
            _reset_seat_tty(tty_fd, saved_termios, flush_input=False)
            if tty_fd is not None:
                with contextlib.suppress(OSError):
                    os.close(tty_fd)
            _close_win_job(win_job)
            if not reexecing:
                with contextlib.suppress(Exception):
                    dorm.reset("seat ended")
                proj_files.seat_state.unlink(missing_ok=True)
                if stopping[0]:
                    proj_files.next_session.unlink(missing_ok=True)
            with contextlib.suppress(OSError):
                unlock_file(lock_fh)
            lock_fh.close()
            for sig, prev_handler in saved_signals.items():
                with contextlib.suppress(OSError, ValueError):
                    signal.signal(sig, prev_handler)

        return SeatResult(exit_code=last_rc, exec_shell=False)

    def _confirm_upgraded_seat_live(
        self,
        repo: str,
        slug: str,
        reg: Mapping[str, Any],
        made: str,
        *,
        start_timeout_s: float = SEAT_UPGRADE_START_TIMEOUT_S,
        confirm_s: float = SEAT_UPGRADE_CONFIRM_S,
    ) -> tuple[bool, str]:
        """Briefly probe a newly launched upgraded seat terminal so an immediate resume crash (e.g. non-zero exit)
        is detected BEFORE switching registration or reporting success."""
        info = self.ctx.hc.get_raw(made, errors=True)
        if not isinstance(info, Mapping) or info.get("error") or info.get("state") != "live":
            exit_code = info.get("exit_code") if isinstance(info, Mapping) else None
            suffix = f" (exit {exit_code})" if exit_code is not None else ""
            return False, f"terminal hc:{made} exited immediately{suffix}"
        raw_pid = info.get("pid")
        new_pid = raw_pid if (isinstance(raw_pid, int) and not isinstance(raw_pid, bool) and raw_pid > 1) else None
        if not _is_real_hc(self.ctx) and new_pid is None:
            # Pure mock FakeHc without a spawned OS process: terminal is reported live.
            return True, ""

        probe_reg = dict(reg)
        probe_reg["terminal"] = made
        probe_reg["pane"] = f"hc:{made}"

        def _proc_dead() -> bool:
            return bool(new_pid and (not osutil.pid_alive(new_pid) or pid_is_zombie(new_pid)))

        def _term_failure(cur_info: Any) -> str:
            if not isinstance(cur_info, Mapping) or cur_info.get("error") or cur_info.get("state") != "live":
                code = cur_info.get("exit_code") if isinstance(cur_info, Mapping) else None
                return f"terminal hc:{made} exited{f' (exit {code})' if code is not None else ''}"
            return ""

        start_deadline = self.ctx.clock.monotonic() + max(0.5, float(start_timeout_s))
        lock_seen_at: float | None = None
        agent_seen_at: float | None = None
        observed_agent_pid: int | None = None
        while self.ctx.clock.monotonic() < start_deadline:
            fail = _term_failure(self.ctx.hc.get_raw(made, errors=True))
            if fail:
                return False, fail
            if _proc_dead():
                return False, f"seat process {new_pid} exited during startup"
            if seat_running(repo, slug=slug, rec=probe_reg, ctx=self.ctx):
                if lock_seen_at is None:
                    lock_seen_at = self.ctx.clock.monotonic()
                st = read_seat_state(repo, slug=slug, rec=probe_reg, ctx=self.ctx)
                cur_agent_pid = (
                    st.get("agent_pid")
                    if isinstance(st.get("agent_pid"), int) and not isinstance(st.get("agent_pid"), bool) and st.get("agent_pid") > 1
                    else None
                )
                if cur_agent_pid is not None:
                    observed_agent_pid = cur_agent_pid
                    agent_seen_at = self.ctx.clock.monotonic()
                    break
                if st.get("session_seq") and not st.get("dormant") and st.get("agent_pid") is None:
                    return False, f"resumed agent in hc:{made} exited immediately"
            self.ctx.clock.sleep(0.05)

        if lock_seen_at is None:
            fail = _term_failure(self.ctx.hc.get_raw(made, errors=True))
            if fail:
                return False, fail
            if _proc_dead():
                return False, f"seat process {new_pid} exited during startup"
            return False, f"seat in hc:{made} did not acquire seat.lock within {start_timeout_s:.1f}s"
        if observed_agent_pid is None:
            return False, f"resumed agent in hc:{made} did not start within {start_timeout_s:.1f}s"

        stable_until = max(lock_seen_at + max(0.2, float(confirm_s)), (agent_seen_at or lock_seen_at) + SEAT_UPGRADE_AGENT_CONFIRM_S)
        while self.ctx.clock.monotonic() < stable_until:
            fail = _term_failure(self.ctx.hc.get_raw(made, errors=True))
            if fail:
                return False, fail
            if _proc_dead():
                return False, f"seat process {new_pid} exited right after launch"
            if not seat_running(repo, slug=slug, rec=probe_reg, ctx=self.ctx):
                return False, f"seat in hc:{made} released seat.lock right after launch"
            st = read_seat_state(repo, slug=slug, rec=probe_reg, ctx=self.ctx)
            cur_agent_pid = (
                st.get("agent_pid")
                if isinstance(st.get("agent_pid"), int) and not isinstance(st.get("agent_pid"), bool) and st.get("agent_pid") > 1
                else None
            )
            if cur_agent_pid is None and not st.get("dormant"):
                return False, f"resumed agent in hc:{made} exited right after launch"
            if cur_agent_pid is not None:
                observed_agent_pid = cur_agent_pid
            if observed_agent_pid and (not osutil.pid_alive(observed_agent_pid) or pid_is_zombie(observed_agent_pid)):
                return False, f"resumed agent process {observed_agent_pid} exited right after launch"
            self.ctx.clock.sleep(0.05)

        fail = _term_failure(self.ctx.hc.get_raw(made, errors=True))
        if fail:
            return False, fail
        if _proc_dead() or not seat_running(repo, slug=slug, rec=probe_reg, ctx=self.ctx):
            return False, f"seat in hc:{made} exited during resume confirmation"
        if observed_agent_pid and (not osutil.pid_alive(observed_agent_pid) or pid_is_zombie(observed_agent_pid)):
            return False, f"resumed agent process {observed_agent_pid} exited during resume confirmation"
        return True, ""

    def upgrade_seat(
        self,
        repo_arg: str | Path | None = None,
        *,
        slug: str | None = None,
        force: bool = False,
        reload_only: bool = False,
        wait_s: float = 10.0,
        wait_idle_s: float = 0.0,
    ) -> SeatUpgradeResult:
        """One-shot session-preserving seat upgrade/reload (`pm.py seat upgrade|reload --project <slug>`).

        - On a current seat (`seat.json` has `source_sha` and re-exec is supported): drops `seat-reload.request`
          so the seat reloads in place via `os.execv` without changing terminals.
        - On a legacy seat (e.g. an older `pm.py seat` process that ignores `seat-reload.request` and lacks
          `AGY_CLI_AUTO_COMPACT_OVERRIDE`): cleanly stops the old seat process under `rotation.lock` + `typist.lock`,
          waits for `seat.lock` release, and launches a fresh `pm.py seat` terminal in the same Herdr space resuming
          the exact same native PM session (`--resume <session_id>`) with current `pmlib` and compaction env."""
        tr = self.ctx.config.tr
        eff_slug = str(slug or "").strip() if (slug and valid_slug(str(slug).strip())) else ""
        rec: dict[str, Any] | None = None
        repo: str = ""
        if eff_slug:
            rec = self.ctx.store.registration(eff_slug)
            if rec:
                folders = project_folders(rec)
                repo = str(rec.get("repo") or (folders[0]["path"] if folders else "") or self.ctx.home.project(eff_slug).ensure())
        elif isinstance(repo_arg, str) and valid_slug(repo_arg):
            direct = self.ctx.store.registration(repo_arg)
            if direct is not None:
                rec = direct
                eff_slug = registration_slug(rec) or repo_arg
                folders = project_folders(rec)
                repo = str(rec.get("repo") or (folders[0]["path"] if folders else "") or self.ctx.home.project(eff_slug).ensure())
        if rec is None:
            target = "." if repo_arg is None else repo_arg
            repo = self.projects.project_root_for(target, slug=eff_slug or None) or ""
            rec = self.projects.pm_record(repo) if repo else None
        if not rec:
            raise NotFound(tr("no PM registered for this project", "未找到该项目的 PM 注册记录"))
        resolved_slug = eff_slug or registration_slug(rec) or (project_slug(repo) if repo else "")
        if not repo:
            folders = project_folders(rec)
            repo = str(rec.get("repo") or (folders[0]["path"] if folders else "") or self.ctx.home.project(resolved_slug).ensure())
        if rec.get("archived"):
            raise Refused(tr("cannot upgrade an archived project's PM seat", "已归档项目的 PM 座位不能升级"))
        if rec.get("machine") or rec.get("runtime") != "hc":
            raise Refused(tr("seat upgrade only supports local hc PM seats", "seat 升级仅支持本机 hc PM 座位"))

        seat = read_seat_state(repo, slug=resolved_slug, rec=rec, ctx=self.ctx)
        if seat.get("foreground_host"):
            raise Refused(tr("restricted foreground host seats do not use seat upgrade", "受限前台座位不支持 seat 升级"))
        old_term = str(rec.get("terminal") or (rec["pane"][3:] if str(rec.get("pane") or "").startswith("hc:") else ""))
        old_info = self.ctx.hc.get_raw(old_term, errors=True) if old_term else None
        term_live = isinstance(old_info, Mapping) and not old_info.get("error") and old_info.get("state") == "live"
        kind = str(seat.get("kind") or rec.get("agent") or "claude").strip().lower()
        if kind in launch_mod.AGY_KINDS:
            kind = "agy"
        cur_sess = rec.get("agent_session") if isinstance(rec.get("agent_session"), Mapping) else {}
        sess_id = str(cur_sess.get("id") or "")
        sess = dormancy_mod.resumable_session(self.ctx, rec, kind)
        fb_path = ""
        if sess is not None and not sess_id:
            if kind == "agy":
                fb_full = dormancy_mod.agy_transcript_fallback_session(self.ctx, rec)
                fb_path = str((fb_full or {}).get("path") or "")
            osutil.unfailing(
                dormancy_mod.remember_pm_session_for,
                self.ctx,
                rec,
                transcript=fb_path,
                session_id=str(sess["id"]),
                kind=kind,
            )
            sess_id = str(sess["id"])
        health = seat_mod.inspect_seat_health(
            self.ctx, repo, rec, slug=resolved_slug, seat=seat, term_info=old_info if term_live else None,
        )
        seat_live = seat_running(repo, slug=resolved_slug, rec=rec, ctx=self.ctx)
        is_new_seat = bool(seat.get("source_sha")) and seat_live

        # Modern seat: use in-place `seat-reload.request` when the host supports `os.execv` (POSIX) and terminal is live.
        if is_new_seat and term_live and not osutil.WINDOWS:
            if not reload_only and not force and health and health["ok"]:
                return SeatUpgradeResult(
                    mode="noop",
                    slug=resolved_slug,
                    terminal=old_term,
                    previous_terminal=old_term,
                    session_id=sess_id,
                    lines=[tr(
                        f"PM seat for {resolved_slug} (hc:{old_term}) is already healthy and up to date.",
                        f"项目 {resolved_slug} 的 PM 座位（hc:{old_term}）已是最新且健康，无需升级。",
                    )],
                )
            seat_mod.request_seat_reload(
                repo, slug=resolved_slug,
                reason="manual reload" if reload_only else "seat upgrade",
                reexec=True,
                ctx=self.ctx,
            )
            return SeatUpgradeResult(
                mode="requested_reload",
                slug=resolved_slug,
                terminal=old_term,
                previous_terminal=old_term,
                session_id=sess_id,
                lines=[tr(
                    f"Smooth in-place reload queued for {resolved_slug} (hc:{old_term}); "
                    "the seat will exec the updated pmlib and resume the active session once idle.",
                    f"已为 {resolved_slug}（hc:{old_term}）排入原地平滑重载；"
                    "座位空闲后将原地加载最新 pmlib 并无损续接原会话。",
                )],
            )

        # Legacy seat (no `source_sha` — ignores `seat-reload.request`) or dead/Windows seat:
        # cleanly stop the old seat process and launch a new `pm.py seat` terminal resuming the exact native session.
        if sess is None:
            raise Refused(tr(
                f"PM session for {resolved_slug} has no natively resumable {kind} session; run `pm.py rotate` instead.",
                f"项目 {resolved_slug} 当前没有可原生续接的 {kind} 会话；请改用 `pm.py rotate`。",
            ))
        old_argv = list(seat.get("argv") or [])
        resume_argv = _resume_command(self.ctx, repo, resolved_slug, {"kind": kind, "argv": old_argv, "session": sess})
        if not resume_argv:
            raise Refused(tr(
                f"cannot build native resume command for {kind} session {sess['id']}",
                f"无法为 {kind} 会话 {sess['id']} 构造原生续接命令",
            ))

        is_self = bool(self.ctx.pane and rec.get("pane") == self.ctx.pane)
        if is_self:
            det_args = ["seat", "upgrade", "--project", resolved_slug]
            if force:
                det_args.append("--force")
            else:
                eff_wait = int(wait_idle_s) if wait_idle_s > 0 else SEAT_UPGRADE_SELF_WAIT_S
                det_args.extend(["--wait-idle", str(eff_wait)])
            started_det = self.ctx.procs.spawn_pm(det_args, env=supervisor_env(self.ctx.env), cwd=repo)
            if started_det is None:
                raise Refused(tr(
                    f"could not spawn detached seat upgrade; run `pm.py seat upgrade --project {resolved_slug}` from an external shell",
                    f"无法启动独立升级进程；请在外部终端运行 `pm.py seat upgrade --project {resolved_slug}`",
                ))
            return SeatUpgradeResult(
                mode="scheduled_legacy_replace",
                slug=resolved_slug,
                terminal=old_term,
                previous_terminal=old_term,
                session_id=str(sess["id"]),
                lines=[tr(
                    f"Detached legacy seat upgrade started for {resolved_slug}; end this turn briefly so the new seat can resume session {sess['id']}.",
                    f"已启动独立的旧座位升级任务（{resolved_slug}）；请简短结束当前轮次，新座位将无损续接会话 {sess['id']}。",
                )],
            )

        proj_files = self.ctx.home.project(resolved_slug)
        proj_files.ensure()
        idle_deadline = (
            self.ctx.clock.monotonic() + max(0.0, float(wait_idle_s))
            if (not force and float(wait_idle_s) > 0)
            else 0.0
        )

        while True:
            retry_busy_msg = ""
            with file_lock(proj_files.root / "rotation.lock"):
                reg = self.ctx.store.registration(resolved_slug)
                if not reg or reg.get("archived"):
                    raise Refused("target_unavailable")
                rotation = Rotation(self.ctx, resolved_slug, repo)
                if rotation.exists():
                    if rotation.reconcile_locked() != "changed":
                        raise Refused("rotation_already_pending")
                    reg = self.ctx.store.registration(resolved_slug) or reg
                old_term = str(reg.get("terminal") or (reg["pane"][3:] if str(reg.get("pane") or "").startswith("hc:") else ""))
                old_info = self.ctx.hc.get_raw(old_term, errors=True) if old_term else None
                if isinstance(old_info, Mapping) and isinstance(old_info.get("error"), Mapping):
                    ek = str(old_info["error"].get("kind") or "")
                    if ek not in ("not_found", "finished"):
                        raise Refused(tr(
                            f"cannot verify hc terminal {old_term} ({ek}); refusing to stop legacy seat",
                            f"无法确认 hc 终端 {old_term} 状态（{ek}），拒绝停止旧座位",
                        ))
                term_live = isinstance(old_info, Mapping) and not old_info.get("error") and old_info.get("state") == "live"
                if term_live and not self.projects.owns_pm_label(reg, old_info.get("labels")):
                    raise Refused("PM terminal ownership unconfirmed")

                seat = read_seat_state(repo, slug=resolved_slug, rec=reg, ctx=self.ctx)
                seat_was_running = seat_running(repo, slug=resolved_slug, rec=reg, ctx=self.ctx)
                if not force and seat.get("source_sha") and seat_was_running and term_live:
                    cur_health = seat_mod.inspect_seat_health(
                        self.ctx, repo, reg, slug=resolved_slug, seat=seat, term_info=old_info,
                    )
                    if cur_health and cur_health["ok"]:
                        cur_s = reg.get("agent_session") if isinstance(reg.get("agent_session"), Mapping) else {}
                        return SeatUpgradeResult(
                            mode="noop",
                            slug=resolved_slug,
                            terminal=old_term,
                            previous_terminal=old_term,
                            session_id=str(cur_s.get("id") or sess["id"]),
                            lines=[tr(
                                f"PM seat for {resolved_slug} (hc:{old_term}) is already healthy and up to date.",
                                f"项目 {resolved_slug} 的 PM 座位（hc:{old_term}）已是最新且健康，无需升级。",
                            )],
                        )

                old_seat_pid = seat.get("pid") if isinstance(seat.get("pid"), int) and not isinstance(seat.get("pid"), bool) else None
                old_agent_pid = seat.get("agent_pid") if isinstance(seat.get("agent_pid"), int) and not isinstance(seat.get("agent_pid"), bool) else None

                tracker = TurnTracker(self.ctx, repo, slug=resolved_slug)
                tracker.ensure_mailbox_migrated()
                mailbox = tracker.pm_mailbox
                ep = record_endpoint(reg) or (parse_legacy_endpoint(old_term, runtime_hint="hc") if old_term else None)
                owner_pid = os.getpid()
                owner = f"{owner_pid}:seat_upgrade:{os.urandom(4).hex()}"
                now_ms = int(float(self.ctx.clock.time()) * 1000)
                have_lease = False
                if ep is not None:
                    have_lease = mailbox.acquire_typist_lease(ep.uid, owner_pid, ttl_ms=60_000, now_ms=now_ms, owner=owner)
                    if not have_lease and not force:
                        retry_busy_msg = tr(
                            "PM terminal typist is busy; retry once idle or pass --force",
                            "PM 终端正在投递中；请空闲后重试或加 --force",
                        )
                try:
                    if not retry_busy_msg and not force and term_live:
                        status = (old_info.get("status") or {}) if isinstance(old_info.get("status"), Mapping) else {}
                        if status.get("state") not in (None, "", "idle", "done") or tracker.turn_state(old_term)[0] == "working":
                            retry_busy_msg = tr(
                                "PM is currently working; wait until idle or pass --force",
                                "PM 正在执行中；请等空闲后再升级或加 --force",
                            )
                        elif seat_was_running and old_agent_pid and old_agent_pid > 1:
                            try:
                                if self.ctx.procs.background_jobs({"pid": old_agent_pid}):
                                    retry_busy_msg = tr(
                                        "PM has active background work; wait until finished or pass --force",
                                        "PM 下仍有后台任务运行；请等待完成或加 --force",
                                    )
                            except Refused:
                                raise
                            except Exception:  # noqa: BLE001
                                pass
                            if not retry_busy_msg and dormancy_mod.services_sharing_group(self.ctx, repo, old_agent_pid):
                                raise Refused(tr(
                                    "a registered service shares the PM process group; restart it with `pm.py service` first",
                                    "有常驻服务共享 PM 进程组；请先迁移到 `pm.py service`",
                                ))

                    if retry_busy_msg:
                        if idle_deadline > 0 and self.ctx.clock.monotonic() < idle_deadline:
                            # Release typist lease & rotation.lock before sleeping so the active turn can finish.
                            pass
                        else:
                            raise Refused(retry_busy_msg)
                    else:
                        old_space_id = str(
                            ((old_info or {}).get("labels") or {}).get("herdr.space")
                            or reg.get("space_id")
                            or ""
                        ).strip()
                        display_name = project_display_name(reg, repo)
                        pm_label = (
                            resolved_slug
                            if (reg.get("slug") or "folders" in reg or resolved_slug != project_slug(repo))
                            else Path(repo).name
                        )

                        # Discard any stale next-session.json so the legacy seat exits cleanly instead of spawning another child.
                        proj_files.next_session.unlink(missing_ok=True)
                        legacy_files = legacy_seat_files(self.ctx, resolved_slug, reg, require_lock=False)
                        if legacy_files is not None:
                            legacy_files.next_session.unlink(missing_ok=True)

                        # Cleanly terminate the legacy seat ONLY when `seat.lock` is actually held; NEVER signal a stale
                        # `seat.json` PID that no longer owns the lock (prevents PID-reuse false kills).
                        hc_killed = False
                        if seat_was_running:
                            signalled_pid: int | None = None
                            term_pid = (
                                old_info.get("pid")
                                if (term_live and isinstance(old_info, Mapping) and isinstance(old_info.get("pid"), int)
                                    and not isinstance(old_info.get("pid"), bool))
                                else None
                            )
                            for cand in (old_seat_pid, term_pid):
                                if cand and cand > 1 and cand != os.getpid():
                                    # When hc confirms this exact live PM terminal's root PID matches the seated PID
                                    # while seat.lock is held, it cannot be an unrelated reused PID; otherwise verify
                                    # the live command line before signaling.
                                    substrings = () if (term_live and term_pid and cand == term_pid) else ("pm.py", "seat")
                                    if self.ctx.procs.terminate_pid(cand, expected_substrings=substrings):
                                        signalled_pid = cand
                                        break
                            deadline = self.ctx.clock.monotonic() + max(1.0, float(wait_s))
                            agent_escalated = False
                            while self.ctx.clock.monotonic() < deadline:
                                still_locked = seat_running(repo, slug=resolved_slug, rec=reg, ctx=self.ctx)
                                seat_up = bool(
                                    signalled_pid and signalled_pid > 1
                                    and osutil.pid_alive(signalled_pid) and not pid_is_zombie(signalled_pid)
                                )
                                agent_up = bool(
                                    still_locked and old_agent_pid and old_agent_pid > 1
                                    and osutil.pid_alive(old_agent_pid) and not pid_is_zombie(old_agent_pid)
                                )
                                if not still_locked and not seat_up:
                                    break
                                elapsed = max(0.0, float(wait_s) - (deadline - self.ctx.clock.monotonic()))
                                if elapsed >= 2.0 and still_locked and agent_up and not agent_escalated and old_agent_pid:
                                    agent_escalated = True
                                    with contextlib.suppress(OSError):
                                        osutil.stop_pid_group(old_agent_pid)
                                if elapsed >= 3.0 and old_term and not hc_killed:
                                    hc_killed = True
                                    with contextlib.suppress(Exception):
                                        self.ctx.hc.kill(old_term)
                                self.ctx.clock.sleep(0.1)
                            if seat_running(repo, slug=resolved_slug, rec=reg, ctx=self.ctx):
                                raise Refused(tr(
                                    f"legacy seat for {resolved_slug} (pid {old_seat_pid or '?'}) did not stop in time",
                                    f"旧座位进程（pid {old_seat_pid or '?'}）未在限定时间内退出，已取消升级",
                                ))
                        if old_term:
                            with contextlib.suppress(Exception):
                                self.ctx.hc.label(old_term, "pm=")
                            if term_live and not hc_killed:
                                with contextlib.suppress(Exception):
                                    self.ctx.hc.kill(old_term)

                        # Launch the brand-new `pm.py seat` running current on-disk `pmlib` and resuming the exact session.
                        self._ensure_pm_workspace_trusted(kind, repo, repo=repo)
                        s_argv = seat_argv(repo, resume_argv, kind=kind, slug=resolved_slug, prompt="", ctx=self.ctx)
                        started = self._start_pm_terminal_result(repo, s_argv, old_space_id or None, display_name=display_name)
                        made = started.terminal
                        if not made:
                            raise Refused(tr(
                                f"legacy seat stopped, but starting upgraded PM seat failed; resume manually: {shell_join(resume_argv)}",
                                f"旧座位已停止，但启动新座位失败；请手动续接：{shell_join(resume_argv)}",
                            ))
                        self.ctx.hc.keep(made)
                        self.ctx.hc.label(made, f"pm={pm_label}", "pm.seat=1")

                        # Probe the new seat briefly so an immediate resume crash does not get reported as success.
                        live_ok, live_reason = self._confirm_upgraded_seat_live(repo, resolved_slug, reg, made)
                        if not live_ok:
                            with contextlib.suppress(Exception):
                                self.ctx.hc.label(made, "pm=")
                            with contextlib.suppress(Exception):
                                self.ctx.hc.kill(made)
                            raise Refused(tr(
                                f"upgraded PM seat in hc:{made} exited during resume ({live_reason}); resume manually: {shell_join(resume_argv)}",
                                f"新座位 hc:{made} 续接会话时异常退出（{live_reason}）；请手动续接：{shell_join(resume_argv)}",
                            ))

                        def _upgrade_reg(cur: dict[str, Any] | None) -> dict[str, Any]:
                            if not cur or cur.get("archived") or epoch(cur) != epoch(reg):
                                raise Refused("target_version_changed")
                            fresh = dict(cur)
                            cur_ep = record_endpoint(fresh)
                            next_ep = (cur_ep.epoch if cur_ep else 1) + 1
                            _bind_hc_session(fresh, made, kind, next_ep)
                            # Preserve the native session ID (and transcript path if known) so the resumed session stays attached.
                            kept_sess = dict(sess)
                            if fb_path and "path" not in kept_sess:
                                kept_sess["path"] = fb_path
                            elif (
                                isinstance(cur.get("agent_session"), Mapping)
                                and cur["agent_session"].get("id") == sess["id"]
                                and cur["agent_session"].get("path")
                            ):
                                kept_sess["path"] = cur["agent_session"]["path"]
                            fresh["agent_session"] = kept_sess
                            sp_id = str(
                                started.space_id
                                or ((self.ctx.hc.get_raw(made) or {}).get("labels") or {}).get("herdr.space")
                                or old_space_id
                                or ""
                            ).strip()
                            if sp_id:
                                fresh["space_id"] = sp_id
                            fresh.update({
                                "seat": True,
                                "claimed": self.ctx.clock.now(),
                                "agent": kind,
                                "previous": {
                                    "terminal": old_term,
                                    "pane": reg.get("pane") or (f"hc:{old_term}" if old_term else ""),
                                    "agent": kind,
                                    "agent_session": dict(sess),
                                    "at": self.ctx.clock.now(),
                                },
                            })
                            return fresh

                        updated = self.ctx.store.change_registration(resolved_slug, _upgrade_reg)
                        new_ep = parse_legacy_endpoint(f"hc:{made}", runtime_hint="hc")
                        tracker.pm_mailbox.requeue_unconsumed_on_epoch_change(
                            int(updated.get("epoch") or 1),
                            endpoint_uid=new_ep.uid if new_ep else "",
                        )
                        old_pm_panes = {reg.get("pane"), f"hc:{old_term}" if old_term else ""}
                        move_pm_tasks_to_pane(repo, {p for p in old_pm_panes if p}, f"hc:{made}", slug=resolved_slug, ctx=self.ctx)
                        self.ctx.hc.name_tab(made, pm_tab_name(repo, display_name))
                        if old_term and old_term != made:
                            self.ctx.hc.name_tab(old_term, "", only_if=pm_tab_name(repo, display_name))
                        deliver_mod.Delivery(self.ctx, repo, slug=resolved_slug).ensure_running()
                        Conversation(self.ctx, repo, slug=resolved_slug).record("pm", by=f"hc:{made}", notice=True, text=tr(
                            f"PM seat upgraded from legacy hc:{old_term or '?'} to hc:{made} with updated pmlib/env; resumed session {sess['id']}.",
                            f"PM 座位已从旧进程 hc:{old_term or '?'} 升级至 hc:{made}（新 pmlib 与环境变量生效），无损续接原会话 {sess['id']}。",
                        ))
                        lines = [
                            *([] if started.has_tab else [launch_mod.no_tab_warning(made, ctx=self.ctx)]),
                            tr(
                                f"upgraded legacy PM seat for {resolved_slug}: hc:{old_term or '?'} -> hc:{made} (resumed {kind} session {sess['id']})",
                                f"已无损升级 {resolved_slug} 的旧 PM 座位：hc:{old_term or '?'} -> hc:{made}（已续接 {kind} 会话 {sess['id']}）",
                            ),
                        ]
                        return SeatUpgradeResult(
                            mode="replaced_legacy_seat",
                            slug=resolved_slug,
                            terminal=made,
                            previous_terminal=old_term,
                            session_id=str(sess["id"]),
                            lines=lines,
                        )
                finally:
                    if ep is not None and have_lease:
                        mailbox.release_typist_lease(ep.uid, owner_pid, owner=owner)

            self.ctx.clock.sleep(SEAT_UPGRADE_IDLE_POLL_S)

    def _sleep_in_seat(self, repo: str, slug: str, dorm: Any, rotation: Any, transaction: Any, kind: str,
                       stopping: list[bool], tty_fd: int | None, seq: int, *,
                       patrol: seat_mod.SeatPatrol | None = None,
                       source_sha: str = "") -> dict[str, Any] | None:
        """The PM sleeps (P4): the seat keeps its terminal and waits for the one wake (or a rotation, or its own
        end), then returns the session to start: the native resume of the stored session, or a new session from the
        handover when the engine cannot resume. Return input typed into the terminal wakes it too."""
        tr = self.ctx.config.tr
        hc_term = self.ctx.hc_terminal
        write_seat_state(repo, {"pid": os.getpid(), "terminal": hc_term or self.ctx.pane, "agent_pid": None,
                                "kind": kind, "dormant": True, "session_seq": seq, "foreground_host": False,
                                **({"source_sha": source_sha} if source_sha else {}),
                                "dormancy": dormancy_mod.SEAT_CAPABILITY},
                         slug=slug, ctx=self.ctx)
        if tty_fd is not None:
            with contextlib.suppress(OSError):
                os.write(tty_fd, ("\r\n" + tr("PM is resting · a new message wakes it (or press Return)",
                                               "PM 休眠中 · 来消息自动唤醒（也可按回车）") + "\r\n").encode("utf-8"))
        while True:
            if stopping[0]:
                return None
            if seat_mod._check_next_session_ready(repo, self.ctx, slug=slug):
                with file_lock(rotation.lock):
                    nxt, expired_nxt = pop_next_session(repo, slug=slug, ctx=self.ctx)
                if nxt is not None:
                    dorm.reset("rotation")
                    return {**nxt, "rotated_in": True, "is_fallback": False}
                if expired_nxt is not None:
                    dorm.reset("rotation")
                    why = tr(f"queued rotation expired after {SEAT_NEXT_MAX_AGE}s",
                             f"排队的轮换已超过 {SEAT_NEXT_MAX_AGE} 秒过期")
                    if expired_nxt.get("rotation_id"):
                        transaction.fallback(expired_nxt, why, seq + 1)
                    return build_fallback_spec(repo, expired_nxt, why, slug=slug, ctx=self.ctx)
            cur = dorm.read()
            if cur.get("state") == "waking" and isinstance(cur.get("wake"), dict):
                return self._wake_spec(repo, slug, dorm, cur)
            if cur.get("state") not in ("sleeping", "waking"):
                # Reset under it (`dormancy off` asks for a wake instead; this is a hand-edited file): resume anyway.
                moved = {"state": "waking", "wake": {"id": "", "reason": "state reset"}}
                return self._wake_spec(repo, slug, dorm, {**cur, **moved})
            if patrol is not None and patrol.due():
                req = seat_mod.peek_seat_reload_request(repo, slug=slug, ctx=self.ctx)
                stale = patrol.check_code_upgrade()
                explicit_req = req is not None
                want = explicit_req or (stale and launch_mod.pm_auto_reload_seat(ctx=self.ctx))
                if want and patrol.can_attempt_reexec(explicit=explicit_req):
                    if req is not None:
                        seat_mod.clear_seat_reload_request(repo, slug=slug, ctx=self.ctx)
                    return {
                        "_reexec_sleep": True,
                        "kind": kind,
                        "reason": str((req or {}).get("reason") or "code_upgrade"),
                    }
                if explicit_req and not patrol.can_attempt_reexec(explicit=True):
                    seat_mod.clear_seat_reload_request(repo, slug=slug, ctx=self.ctx)
            if tty_fd is not None and _tty_has_input(tty_fd):
                dorm.request_wake("input in the PM terminal", by="user")
                continue
            self.ctx.clock.sleep(dormancy_mod.WAKE_POLL_S)

    def _wake_spec(self, repo: str, slug: str, dorm: Any, cur: Mapping[str, Any]) -> dict[str, Any]:
        wake = cur.get("wake") if isinstance(cur.get("wake"), dict) else {}
        kind = str(cur.get("kind") or "claude")
        base = {"kind": kind, "prompt": "", "rotated_in": False, "is_fallback": False,
                "wake_id": str(wake.get("id") or ""), "wake_reason": str(wake.get("reason") or "")}
        argv = _resume_command(self.ctx, repo, slug, cur)
        if argv:
            sess = cur.get("session") if isinstance(cur.get("session"), dict) else {}
            return {**base, "argv": argv, "resume_of": str(sess.get("id") or "")}
        tr = self.ctx.config.tr
        return self._dormancy_fallback(repo, slug, dorm, {**base, "_checkpoint": dict(cur)},
                                       tr(f"{kind} cannot resume a session here", f"{kind} 不支持在此原生续接会话"))

    def _dormancy_fallback(self, repo: str, slug: str, dorm: Any, spec: Mapping[str, Any],
                           why: str) -> dict[str, Any]:
        """A new session from the handover, carrying the sleep's checkpoint, when the native resume cannot be had;
        said once in the project conversation and in dormancy.log."""
        tr = self.ctx.config.tr
        cur = spec.get("_checkpoint") if isinstance(spec.get("_checkpoint"), dict) else dorm.read()
        kind = str(spec.get("kind") or cur.get("kind") or "claude")
        rec = (self.ctx.store.registration(slug) if slug else None) or self.projects.pm_record(repo) or {}
        name = project_display_name(rec, repo)
        prompt = dormancy_mod.fallback_prompt(self.ctx, name, why,
                                              dormancy_mod.checkpoint_summary(self.ctx, dorm.slug, cur))
        argv = launch_mod.pm_start_argv(repo, kind, pm_model(kind, ctx=self.ctx), prompt, slug=slug, ctx=self.ctx)

        eff_slug = registration_slug(rec) or slug
        chk_sess = cur.get("session") if isinstance(cur.get("session"), Mapping) else {}
        retire_session_for_fallback(
            self.ctx,
            repo,
            eff_slug,
            kind=kind,
            rec=rec,
            extra_sids=(spec.get("resume_of"), chk_sess.get("id")),
            suppress_reg_error=True,
        )
        dorm._log("resume_failed", wake=spec.get("wake_id"), reason=why)
        by = f"hc:{self.ctx.hc_terminal}" if self.ctx.hc_terminal else rec.get("pane", "")
        Conversation(self.ctx, repo, slug=slug).record("pm", by=by, notice=True, text=tr(
            f"The PM woke from dormancy but its session could not be resumed natively ({why}); it continues in a new "
            "session from the handover.",
            f"PM 从休眠唤醒时原生续接会话失败（{why}），已改为新会话并从交接继续。"))
        return {"argv": argv, "kind": kind, "prompt": launch_mod.seat_prompt(kind, argv, prompt, self.ctx),
                "rotated_in": True, "is_fallback": True, "wake_id": spec.get("wake_id") or "",
                "wake_reason": why}

    def end_session(
        self,
        terminal: str,
        *,
        repo_arg: str | Path | None = None,
        slug: str | None = None,
        agent_pid: int | None = None,
        kill_terminal: bool = False,
        timeout: float = RETIRE_WAIT,
        force: bool = False,
        monitor: Sequence[str] | None = None,
        after_migration: Sequence[str] | None = None,
    ) -> None:
        """Wait until the outgoing PM session finishes its turn and any non-wait background commands (two quiet looks in
        a row), then end its process group (or stop immediately without waiting when `force=True`)."""
        tr = self.ctx.config.tr
        eff_slug = str(slug or "").strip() if (slug and valid_slug(str(slug).strip())) else ""
        if not eff_slug and monitor and len(monitor) >= 1 and valid_slug(str(monitor[0])):
            eff_slug = str(monitor[0])
        if not eff_slug and after_migration and len(after_migration) >= 1 and valid_slug(str(after_migration[0])):
            eff_slug = str(after_migration[0])
        if not eff_slug and valid_slug(self.ctx.env.get("PM_ROTATION_PROJECT") or ""):
            eff_slug = str(self.ctx.env["PM_ROTATION_PROJECT"])
        repo = self.projects.project_root_for(repo_arg, slug=eff_slug or None) if repo_arg else ""
        if not eff_slug and repo:
            rec = self.projects.pm_record(repo) or {}
            eff_slug = registration_slug(rec) or project_slug(repo)
        if after_migration:
            mig_slug, successor = after_migration
            if not kill_terminal or not valid_slug(mig_slug) or not successor or terminal == successor:
                raise Refused("invalid migration cleanup target")
            with file_lock(self.ctx.home.project(mig_slug).root / "rotation.lock", timeout=timeout):
                reg = self.ctx.store.registration(mig_slug) or {}
                if (reg.get("archived") or reg.get("machine") or reg.get("runtime") != "hc"
                        or reg.get("terminal") != successor or (reg.get("previous") or {}).get("terminal") != terminal):
                    return
        if monitor and (not repo or kill_terminal or not valid_slug(monitor[0]) or not monitor[1]):
            raise Refused("invalid end-session monitor target")
        rotation_id = monitor[1] if monitor else self.ctx.env.get("PM_ROTATION_ID")
        if rotation_id and repo and not kill_terminal:
            rot_slug = monitor[0] if monitor else self.ctx.env["PM_ROTATION_PROJECT"]
            rotation = Rotation(self.ctx, rot_slug, repo)
            if not monitor and self.ctx.env.get("PM_ROTATION_WORKER") == "1":
                try:
                    rotation.retire(rotation_id, lambda info: self._background_jobs(info, repo), timeout, force,
                                    RETIRE_LOOK)
                except Exception as exc:
                    rotation.record_worker_failure(rotation_id, exc)
                    raise
            else:
                args = ["end-session", terminal, "--repo", str(repo), "--timeout", str(int(timeout))]
                if force:
                    args.append("--force")
                rotation.monitor(rotation_id, args)
            return
        legacy = None
        original = None
        if repo and not kill_terminal:
            rec = (self.ctx.store.registration(eff_slug) if eff_slug else None) or self.projects.pm_record(repo) or {}
            legacy_slug = eff_slug or registration_slug(rec) or project_slug(repo)
            legacy = Rotation(self.ctx, legacy_slug, repo)
            with file_lock(legacy.lock):
                if legacy.pending.exists():
                    return
                if legacy.marker.exists():
                    original = read(legacy.marker)

        def failed_observation(reason):
            if original is not None:
                legacy.legacy_exit(original, reason)
                raise Refused(reason)

        def stop_original(pid):
            if legacy is None:
                return
            with file_lock(legacy.lock):
                if legacy.pending.exists() or (read(legacy.marker) if legacy.marker.exists() else None) != original:
                    return
                if read_seat_state(repo, slug=eff_slug or None, ctx=self.ctx).get("agent_pid") == pid:
                    osutil.stop_pid_group(pid)

        target_pid = agent_pid
        if force:
            info = self.ctx.hc.get_raw(terminal) or {}
            if info.get("state") != "live":
                failed_observation("outgoing terminal unavailable")
                return
            if kill_terminal:
                if not (info.get("labels") or {}).get("pm"):
                    self.ctx.hc.kill(terminal)
                return
            seat = read_seat_state(repo, slug=eff_slug or None, ctx=self.ctx) if (repo or eff_slug) else {}
            cur_pid = seat.get("agent_pid")
            pid = target_pid or cur_pid
            if not pid:
                failed_observation("outgoing PID unavailable")
                return
            if target_pid and cur_pid is not None and cur_pid != target_pid:
                return
            if osutil.pid_alive(pid):
                stop_original(pid)
            return
        deadline, quiet = self.ctx.clock.time() + timeout, 0
        while self.ctx.clock.time() < deadline:
            info = self.ctx.hc.get_raw(terminal) or {}
            if info.get("state") != "live":
                failed_observation("outgoing terminal unavailable")
                return
            if kill_terminal:
                if (info.get("labels") or {}).get("pm"):
                    return
                work, services = split_jobs(self._background_jobs(info, repo))
                busy = not Rotation.reported_idle(info) or bool(work)
                quiet = 0 if busy else quiet + 1
                if quiet >= 2 and services:
                    # Killing the terminal would take its resident services down: leave it and say so now.
                    still_running(terminal, [job["command"] for job in services], ctx=self.ctx, services=True)
                    return
                if quiet >= 2:
                    self.ctx.hc.kill(terminal)
                    return
            else:
                seat = read_seat_state(repo, slug=eff_slug or None, ctx=self.ctx) if (repo or eff_slug) else {}
                cur_pid = seat.get("agent_pid")
                pid = target_pid or cur_pid
                if not pid:
                    failed_observation("outgoing PID unavailable")
                    return
                if target_pid and cur_pid is not None and cur_pid != target_pid:
                    return  # `seat` has already started the next session
                if not osutil.pid_alive(pid):
                    return
                work, services = split_jobs(self._background_jobs({"pid": pid}, repo))
                busy = not Rotation.reported_idle(info) or bool(work)
                quiet = 0 if busy else quiet + 1
                if quiet >= 2 and services:
                    # Resident services never finish; do not wait out the deadline for them or end them silently.
                    if original is not None:
                        legacy.legacy_exit(original, services_reason(self.ctx, services), exit_code=0)
                    return
                if quiet >= 2:
                    seat_now = read_seat_state(repo, slug=eff_slug or None, ctx=self.ctx) if (repo or eff_slug) else {}
                    if target_pid and seat_now.get("agent_pid") not in (None, target_pid):
                        return
                    stop_original(pid)
                    return
            self.ctx.clock.sleep(RETIRE_LOOK)
        if kill_terminal:
            still_running(terminal, self._background_work(self.ctx.hc.get_raw(terminal) or {}), ctx=self.ctx)
            return
        if repo or eff_slug:
            seat_now = read_seat_state(repo, slug=eff_slug or None, ctx=self.ctx)
            if target_pid and seat_now.get("agent_pid") not in (None, target_pid):
                return  # already rotated into a newer session
            if original is not None:
                work = self._background_work({"pid": target_pid or seat_now.get("agent_pid") or 0})
                reason = "end-session deadline expired" + (": " + ", ".join(work) if work else "")
                legacy.legacy_exit(original, reason, exit_code=0)

    def name_agent(self, pane: str, name: str, *, wait: float = NAME_WAIT) -> bool:
        return _name_agent(pane, name, wait=wait, ctx=self.ctx)
