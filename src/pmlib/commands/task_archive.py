"""Task archive operations for the CLI and project views."""
import json

from ..ledger.archive import configure_archive, set_archived, sweep_archive


def cmd_task(a, ctx):
    if a.action == "config":
        result = configure_archive(ctx, a.project, days=a.days, clear=a.clear)
        message = f"auto_days={result['auto_days']} ({result['source']})"
    elif a.action == "sweep":
        ids = sweep_archive(ctx, project=a.project)
        result = {"archived": ids}
        message = f"archived {len(ids)} task(s)"
    else:
        task = set_archived(ctx, a.id, restore=a.action == "restore")
        result = {"id": task["id"], "archived_at": task.get("archived_at")}
        message = f"{task['id']}: {'archived' if result['archived_at'] else 'restored'}"
    ctx.out.line(json.dumps(result, ensure_ascii=False) if a.json else message)


def register_task_archive(sub):
    task = sub.add_parser("task", help="archive or restore tasks and configure automatic archiving")
    actions = task.add_subparsers(dest="action", required=True)
    for name in ("archive", "restore"):
        op = actions.add_parser(name, help=f"{name} one task")
        op.add_argument("id", help="task id or number")
        op.add_argument("--json", action="store_true")
    config = actions.add_parser("config", help="show or set automatic task archiving")
    group = config.add_mutually_exclusive_group()
    group.add_argument("--show", action="store_true")
    group.add_argument("--days", type=int, help="archive after N days, or 0 to disable")
    group.add_argument("--clear", action="store_true", help="inherit the default or global policy")
    sweep = actions.add_parser("sweep", help="archive eligible tasks now")
    for op in (config, sweep):
        op.add_argument("--project", metavar="SLUG", help="limit to this project")
        op.add_argument("--json", action="store_true")
