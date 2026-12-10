"""Shared CLI command handlers and parser registration. Layer 4."""
from .. import caller, discord, hooks
from .. import reports as reports_mod  # noqa: F401
from . import (
    dispatch as dispatch_cmd,
    dream as dream_cmd,
    events as events_cmd,
    flywheel as flywheel_cmd,
    foreground_host,  # eagerly load the installed seat entry point
    helpers as helpers_cmd,
    ledger as ledger_cmd,
    manager as manager_cmd,
    memory as memory_cmd,
    nodes as nodes_cmd,
    project as project_cmd,
    quick as quick_cmd,
    task_archive as task_archive_cmd,
    review as review_cmd,
    secrets as secrets_cmd,
    services as services_cmd,
    timers as timers_cmd,
    outbox as outbox_cmd,
    approvals as approvals_cmd,
    dormancy as dormancy_cmd,
    workbench as workbench_cmd,
    workers as workers_cmd,
)
from ..events import agy_watch, deliver as events_deliver, deps_watch  # noqa: F401
from ..helpers import watch as helpers_watch  # noqa: F401
from ..ledger import board as ledger_board, ledger as ledger_mod  # noqa: F401
from ..manager import seat as manager_seat  # noqa: F401
from ..project import project as project_mod  # noqa: F401
from ..views import (
    dash as dash_view,
    project as project_view,  # noqa: F401
    state as state_view,
    status as status_view,
    tokens as tokens_view,
)


CORE_COMMANDS = {
    "task": (task_archive_cmd, "cmd_task"),
    "new": (ledger_cmd, "cmd_new"),
    "update": (ledger_cmd, "cmd_update"),
    "remote-sync": (ledger_cmd, "cmd_remote_sync"),
    "worker": (nodes_cmd, "cmd_worker"),
    "mailbox-sync": (nodes_cmd, "cmd_mailbox_sync"),
    "worker-hub": (nodes_cmd, "cmd_worker_hub"),
    "worker-agent": (nodes_cmd, "cmd_worker_agent"),
    "log": (status_view, "cmd_log"),
    "show": (status_view, "cmd_show"),
    "board": (status_view, "cmd_board"),
    "status": (status_view, "cmd_status"),
    "diff": (status_view, "cmd_diff"),
    "find": (status_view, "cmd_find"),
    "claim": (manager_cmd, "cmd_claim"),
    "guard": (ledger_cmd, "cmd_guard"),
    "launch": (manager_cmd, "cmd_launch"),
    "start": (manager_cmd, "cmd_start"),
    "archive": (manager_cmd, "cmd_archive"),
    "restore": (manager_cmd, "cmd_restore"),
    "deliver": (events_cmd, "cmd_deliver"),
    "event": (events_cmd, "cmd_event"),
    "notify": (events_cmd, "cmd_notify"),
    "watch": (events_cmd, "cmd_watch"),
    "codex-cmd": (workers_cmd, "cmd_codex_cmd"),
    "dispatch": (dispatch_cmd, "cmd_dispatch"),
    "wait": (workers_cmd, "cmd_wait"),
    "approve": (review_cmd, "cmd_approve"),
    "triage": (review_cmd, "cmd_triage"),
    "send": (workers_cmd, "cmd_send"),
    "_drain-endpoint": (workers_cmd, "cmd__drain_endpoint"),
    "_deliver-ready": (workers_cmd, "cmd__deliver_ready"),
    "land": (review_cmd, "cmd_land"),
    "review": (review_cmd, "cmd_review"),
    "escalate": (workers_cmd, "cmd_escalate"),
    "reattach": (workers_cmd, "cmd_reattach"),
    "retab": (workers_cmd, "cmd_retab"),
    "retire": (workers_cmd, "cmd_retire"),
    "idle-workers": (workers_cmd, "cmd_idle_workers"),
    "close-worker": (workers_cmd, "cmd_close_worker"),
    "state": (state_view, "cmd_state"),
    "tokens": (tokens_view, "cmd_tokens"),
    "project": (project_cmd, "cmd_project"),
    "quick": (quick_cmd, "cmd_quick"),
    "helper": (helpers_cmd, "cmd_helper"),
    "secret": (secrets_cmd, "cmd_secret"),
    "service": (services_cmd, "cmd_service"),
    "timer": (timers_cmd, "cmd_timer"),
    "outbox": (outbox_cmd, "cmd_outbox"),
    "approval": (approvals_cmd, "cmd_approval"),
    "dormancy": (dormancy_cmd, "cmd_dormancy"),
    "workbench": (workbench_cmd, "cmd_workbench"),
    "advise": (helpers_cmd, "cmd_advise"),
    "dash": (dash_view, "cmd_dash"),
    "decide": (memory_cmd, "cmd_decide"),
    "remember": (memory_cmd, "cmd_remember"),
    "recall": (memory_cmd, "cmd_recall"),
    "forget": (memory_cmd, "cmd_forget"),
    "adopt": (memory_cmd, "cmd_adopt"),
    "memory": (memory_cmd, "cmd_memory"),
    "dream": (dream_cmd, "cmd_dream"),
    "flywheel": (flywheel_cmd, "cmd_flywheel"),
    "handover": (manager_cmd, "cmd_handover"),
    "decisions": (memory_cmd, "cmd_decisions"),
    "conversation": (ledger_cmd, "cmd_conversation"),
    "context": (memory_cmd, "cmd_context"),
    "rotate": (manager_cmd, "cmd_rotate"),
    "seat": (manager_cmd, "cmd_seat"),
    "end-session": (manager_cmd, "cmd_end_session"),
    "name-agent": (manager_cmd, "cmd_name_agent"),
    "home": (project_cmd, "cmd_home"),
    "turn-journal": (project_cmd, "cmd_turn_journal"),
    "turns": (project_cmd, "cmd_turns"),
    "backfill-numbers": (ledger_cmd, "cmd_backfill_numbers"),
    "hook-session-start": (hooks, "cmd_hook_session_start"),
    "hook-pre-compact": (hooks, "cmd_hook_pre_compact"),
    "hook-pre-tool": (hooks, "cmd_hook_pre_tool"),
    "hook-turn": (hooks, "cmd_hook_turn"),
    "hook-mirror": (hooks, "cmd_hook_mirror"),
}


def register_core_commands(sub):
    task_archive_cmd.register_task_archive(sub)
    ledger_cmd.register_task_commands(sub)
    status_view.register_status_views(sub)
    manager_cmd.register_claim_command(sub)
    ledger_cmd.register_guard_command(sub)
    ledger_cmd.register_remote_sync_command(sub)
    nodes_cmd.register_node_commands(sub)
    manager_cmd.register_manager_lifecycle_commands(sub)
    events_cmd.register_event_commands(sub)
    workers_cmd.register_codex_cmd_command(sub)
    dispatch_cmd.register_dispatch_command(sub)
    workers_cmd.register_wait_command(sub)
    review_cmd.register_approve_triage_commands(sub)
    workers_cmd.register_send_commands(sub)
    review_cmd.register_land_review_commands(sub)
    workers_cmd.register_worker_lifecycle_commands(sub)
    state_view.register_state_view(sub)
    tokens_view.register_tokens_view(sub)
    project_cmd.register_project_command(sub)
    quick_cmd.register_quick_command(sub)
    helpers_cmd.register_helper_commands(sub)
    secrets_cmd.register_secret_command(sub)
    services_cmd.register_service_command(sub)
    timers_cmd.register_timer_command(sub)
    outbox_cmd.register_outbox_command(sub)
    approvals_cmd.register_approval_command(sub)
    dormancy_cmd.register_dormancy_command(sub)
    workbench_cmd.register_workbench_command(sub)
    helpers_cmd.register_advise_command(sub)
    dash_view.register_dash_view(sub)
    memory_cmd.register_memory_commands(sub)
    dream_cmd.register_dream_commands(sub)
    flywheel_cmd.register_flywheel_commands(sub)
    manager_cmd.register_handover_command(sub)
    memory_cmd.register_decisions_command(sub)
    ledger_cmd.register_conversation_command(sub)
    memory_cmd.register_context_command(sub)
    manager_cmd.register_manager_session_commands(sub)
    project_cmd.register_home_command(sub)
    project_cmd.register_turn_journal_command(sub)
    project_cmd.register_turns_command(sub)
    ledger_cmd.register_backfill_numbers_command(sub)
    hooks.register_hook_commands(sub)
