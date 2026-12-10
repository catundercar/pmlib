"""No Workspace / Quick Agents CLI commands (`pm.py quick ...`). Layer 4."""
from __future__ import annotations

import json
from pathlib import Path
import sys

from ..agents.sessions import pm_sessions
from ..context import Context
from ..errors import IdentityError, PmError, SecretDetected, StoreError
from ..quick.service import QuickSessions
from ._spec import add_subcommands
from ..store import VersionConflict, local_tz_offset
from .emit import exit_with


def _read_text_input(a, *, words_attr: str = "words", allow_empty: bool = False) -> str:
    if getattr(a, "from_file", None) is not None:
        raw = sys.stdin.read() if a.from_file == "-" else Path(a.from_file).read_text(encoding="utf-8")
    elif getattr(a, "text", None) is not None:
        raw = a.text
    elif getattr(a, words_attr, None):
        raw = " ".join(a.words)
    else:
        raw = ""
    text = raw.strip()
    if not text and not allow_empty:
        raise ValueError("give the message text positionally or with --text / --from")
    return text


def cmd_quick(a, ctx=None):
    ctx = Context.from_env() if ctx is None else ctx
    svc = QuickSessions(ctx)
    cmd = a.quick_cmd
    session_err = pm_sessions.SessionError if pm_sessions is not None else ()
    try:
        if cmd in ("new", "start"):
            text = _read_text_input(a, allow_empty=(cmd == "new"))
            out = svc.create(
                text=text,
                title=a.title or "",
                profile=a.profile or "",
                kind=a.kind or "",
                model=a.model or "",
                effort=a.effort or "",
                advisor=a.advisor or "",
                machine=a.machine or "",
                project=a.project or "",
                attachments=a.attachment or (),
                msg_id=a.msg_id or "",
                async_send=bool(a.async_send),
            )
            if a.json:
                ctx.out.line(json.dumps(out, ensure_ascii=False))
            else:
                tag = " (deduped)" if out.get("deduped") else ""
                proj_part = f"  project={out['project_slug']}" if out.get("project_slug") else ""
                ctx.out.line(f"{out['id']}{tag}{proj_part}  pane={out.get('pane') or '-'}  cwd={out.get('cwd') or ''}")
            return

        if cmd == "send":
            text = _read_text_input(a, allow_empty=False)
            out = svc.send(
                a.id,
                text,
                msg_id=a.msg_id or "",
                question=a.question or "",
                attachments=a.attachment or (),
                async_send=bool(a.async_send),
            )
            if a.json:
                ctx.out.line(json.dumps(out, ensure_ascii=False))
            else:
                tag = " (deduped)" if out.get("deduped") else (" (resumed)" if out.get("resumed") else "")
                ctx.out.line(f"{out['id']}{tag}  pane={out.get('pane') or '-'}  status={out.get('status') or 'sent'}")
            return

        if cmd == "ls":
            rows = svc.ls(
                include_archived=bool(a.all),
                archived_only=bool(a.archived),
                project=a.project or "",
                unlinked=bool(a.unlinked),
                with_summary=bool(a.summary),
            )
            if a.json:
                ctx.out.line(json.dumps({
                    "quick_sessions": rows,
                    "server_now_ms": int(float(ctx.clock.time()) * 1000),
                    "server_tz": local_tz_offset(ctx.clock.datetime_now()),
                }, ensure_ascii=False))
            else:
                for row in rows:
                    where = f"@{row['machine']}" if row.get("machine") else "local"
                    proj = f"  project={row['project_slug']}" if row.get("project_slug") else ""
                    summ = f"  — {row['recent_summary']}" if row.get("recent_summary") else ""
                    ctx.out.line(f"{row['id']}  [{row['status']}]  {where}{proj}  {row.get('kind') or '-'}  {row['title']}{summ}")
                if not rows:
                    ctx.out.line("no quick sessions")
            return

        if cmd == "show":
            out = svc.show(a.id)
            if a.json:
                ctx.out.line(json.dumps(out, ensure_ascii=False))
            else:
                proj = f"  project={out['project_slug']}" if out.get("project_slug") else ""
                ctx.out.line(f"{out['id']}  [{out['status']}]{proj}  {out['title']}")
                ctx.out.line(f"  cwd={out['cwd']}  pane={out.get('pane') or '-'}  files={out.get('scratch_files_count', 0)}")
                if out.get("recent_summary"):
                    ctx.out.line(f"  summary={out['recent_summary']}")
            return

        if cmd == "summary":
            out = svc.summary(a.id, limit=a.limit)
            if a.json:
                ctx.out.line(json.dumps(out, ensure_ascii=False))
            else:
                proj = f"  project={out['project_slug']}" if out.get("project_slug") else ""
                ctx.out.line(f"{out['id']}  [{out['status']}]{proj}  {out['title']}")
                if out.get("recent_summary"):
                    ctx.out.line(f"  {out['recent_summary']}")
                for t in out.get("recent_turns") or ():
                    ctx.out.line(f"  [{t['role']}] {t['text']}")
            return

        if cmd == "link":
            out = svc.link(a.id, a.project)
            if a.json:
                ctx.out.line(json.dumps(out, ensure_ascii=False))
            else:
                ctx.out.line(f"{out['id']} linked -> {out['project_slug']} ({out['project_name']})")
            return

        if cmd == "unlink":
            out = svc.unlink(a.id)
            if a.json:
                ctx.out.line(json.dumps(out, ensure_ascii=False))
            else:
                ctx.out.line(f"{out['id']} unlinked")
            return

        if cmd in ("handoff", "send-to-pm"):
            text = _read_text_input(a, allow_empty=True)
            to_target = "pm" if cmd == "send-to-pm" else (a.to or "pm")
            out = svc.handoff(
                a.id,
                to=to_target,
                project=a.project or "",
                text=text,
                doc_path=getattr(a, "doc_path", None) or "",
                if_version=getattr(a, "if_version", None),
                msg_id=a.msg_id or "",
            )
            if a.json:
                ctx.out.line(json.dumps(out, ensure_ascii=False))
            elif out.get("target") == "library":
                doc = out.get("doc") or {}
                ctx.out.line(f"{out['id']} -> {out['project_slug']} docs/{doc.get('path', '')} (v={doc.get('version', '')})")
            else:
                deliv = out.get("delivery") or {}
                ctx.out.line(f"{out['id']} -> pm:{out['project_slug']} ({deliv.get('status') or 'sent'}, msg_id={out.get('msg_id') or ''})")
            return

        if cmd == "session":
            out = svc.session_turns(a.id, before=a.before, after=a.after, limit=a.limit)
            ctx.out.line(json.dumps(out, ensure_ascii=False))
            return

        if cmd == "files":
            target_path = a.read_path or a.path
            out = svc.files(a.id, read_path=target_path, limit=a.limit)
            if a.json:
                ctx.out.line(json.dumps(out, ensure_ascii=False))
            elif target_path:
                if out.get("binary"):
                    ctx.out.line(f"[binary file: {out['path']} ({out.get('size', 0)} bytes)]")
                else:
                    ctx.out.line(out.get("text") or "")
            else:
                for item in out.get("files") or ():
                    ctx.out.line(f"{item['path']}  ({item['size']} bytes)")
                if not out.get("files"):
                    ctx.out.line("no scratch files")
            return

        if cmd == "rename":
            out = svc.rename(a.id, a.title)
            if a.json:
                ctx.out.line(json.dumps(out, ensure_ascii=False))
            else:
                ctx.out.line(f"{out['id']} -> {out['title']}")
            return

        if cmd == "stop":
            out = svc.stop(a.id, close=bool(a.close))
            if a.json:
                ctx.out.line(json.dumps(out, ensure_ascii=False))
            else:
                ctx.out.line(f"{out['id']} stopped" + (" (terminal closed)" if out.get("closed") else ""))
            return

        if cmd == "archive":
            out = svc.archive(a.id)
            if a.json:
                ctx.out.line(json.dumps(out, ensure_ascii=False))
            else:
                ctx.out.line(f"{out['id']} archived")
            return

        if cmd in ("restore", "unarchive"):
            out = svc.restore(a.id)
            if a.json:
                ctx.out.line(json.dumps(out, ensure_ascii=False))
            else:
                ctx.out.line(f"{out['id']} restored")
            return

        if cmd == "delete":
            out = svc.delete(a.id)
            if a.json:
                ctx.out.line(json.dumps(out, ensure_ascii=False))
            else:
                ctx.out.line(f"{out['id']} deleted")
            return

        if cmd == "promote":
            out = svc.promote(
                a.id,
                name=a.name,
                folders=a.folders,
                kind=a.kind,
                model=a.model,
                git_init=bool(a.git_init),
                keep_quick=bool(a.keep_quick),
                no_app_space=bool(a.no_app_space),
            )
            if a.json:
                ctx.out.line(json.dumps(out, ensure_ascii=False))
            else:
                ctx.out.line(f"{out['id']} promoted -> {out['slug']} ({out['cwd']})")
            return

        raise ValueError(f"unknown quick command: {cmd}")
    except SecretDetected as exc:
        if getattr(a, "json", False):
            ctx.out.line(json.dumps(exc.payload, ensure_ascii=False))
            sys.exit(exc.code)
        exit_with(ctx, exc)
    except VersionConflict as exc:
        ctx.out.line(json.dumps({"error": "conflict", "message": str(exc), "current": exc.current}, ensure_ascii=False))
        sys.exit(4)
    except (StoreError, IdentityError):
        raise
    except PmError as exc:
        exit_with(ctx, exc)
    except session_err as exc:
        sys.exit(str(exc))
    except (ValueError, FileNotFoundError) as exc:
        sys.exit(str(exc).strip("'\""))


def register_quick_command(sub):
    qk = sub.add_parser("quick", help="manage independent No Workspace / Quick Agent sessions")
    _j = ("--json", True, "output JSON")
    _from = ("--from", "file containing text (- for stdin)", {"dest": "from_file"})
    _async = ("--async", "deliver asynchronously", {"dest": "async_send", "action": "store_true"})
    _start_args = [
        ("--text", "opening prompt text"), _from, ("--title", "explicit session title"),
        ("--profile", "worker profile"), ("--kind", "agent kind (claude, agy, codex, pi)"),
        ("--model", "explicit model override"), ("--effort", "reasoning effort override"),
        ("--advisor", "advisor override"), ("--on", "run on a connected remote hc machine", {"dest": "machine"}),
        ("--project", "optional registered project slug to link"),
        ("--attachment", "attachment file path (repeatable)", {"action": "append"}),
        ("--msg-id", "client-generated unique message id for idempotency"), _async, _j,
        ("words", "opening prompt text", {"nargs": "*"}),
    ]
    _id_json = [("id", "quick session id"), _j]
    add_subcommands(qk, "quick_cmd", [
        ("new", "create a quick session sandbox (and optionally send the opening prompt)", _start_args),
        ("start", "create a quick session sandbox, launch the agent, and send the opening prompt", _start_args),
        ("send", "send a follow-up message or question answer to a quick session", [
            ("id", "quick session id"), ("--text", "message text"), _from,
            ("--question", "question key this message answers", {"default": ""}),
            ("--attachment", "attachment file path", {"action": "append"}),
            ("--msg-id", "unique message id"), _async, _j, ("words", "message text", {"nargs": "*"}),
        ]),
        ("ls", "list quick sessions", [
            ("--all", True, "include archived"), ("--archived", True, "only archived"),
            ("--project", "filter by project slug"), ("--unlinked", True, "only unlinked"),
            ("--summary", True, "include recent read-only summary"), _j,
        ]),
        ("show", "show one quick session's metadata and scratch files", _id_json),
        ("summary", "read-only metadata and recent conversation summary of a quick session", [
            ("id", "quick session id"), ("--limit", "max recent turns", {"type": int, "default": 8}), _j,
        ]),
        ("link", "link or switch a quick session to an existing registered project", [
            ("id", "quick session id"), ("--project", "target project slug/name/folder", {"required": True}), _j,
        ]),
        ("unlink", "unlink a quick session from its project", _id_json),
        ("handoff", "send a quick session summary/note to the linked project PM or Library docs", [
            ("id", "quick session id"), ("--to", "destination: pm or library", {"choices": ("pm", "library"), "default": "pm"}),
            ("--project", "override target project slug"), ("--text", "explicit summary/note"), _from,
            ("--path", "relative docs/ path", {"dest": "doc_path"}), ("--if-version", "expected version", {"dest": "if_version"}),
            ("--msg-id", "idempotent message id"), _j, ("words", "explicit summary/note", {"nargs": "*"}),
        ]),
        ("send-to-pm", "send a quick session summary or note to the linked project PM", [
            ("id", "quick session id"), ("--project", "override target project slug"),
            ("--text", "explicit summary/note"), _from, ("--msg-id", "idempotent message id"),
            _j, ("words", "explicit summary/note", {"nargs": "*"}),
        ]),
        ("session", "read paginated conversation transcript for a quick session as JSON", [
            ("id", "quick session id"), ("--before", "byte offset before", {"type": int}),
            ("--after", "byte offset after", {"type": int}), ("--limit", "max items", {"type": int, "default": 120}),
        ]),
        ("files", "list or safely read files in a quick session's work/ sandbox", [
            ("id", "quick session id"), ("path", "relative path inside work/", {"nargs": "?"}),
            ("--read", "relative path inside work/", {"dest": "read_path"}),
            ("--limit", "max files", {"type": int, "default": 500}), _j,
        ]),
        ("rename", "rename a quick session", [("id", "quick session id"), ("title", "new session title"), _j]),
        ("stop", "interrupt the active turn or close the backing PTY", [
            ("id", "quick session id"), ("--close", True, "kill backing PTY"), _j,
        ]),
        ("archive", "archive a quick session (stops live PTY, preserves files)", _id_json),
        ("restore", "restore an archived quick session", _id_json),
        ("unarchive", "restore an archived quick session", _id_json),
        ("delete", "permanently delete a quick session and its sandbox files", _id_json),
        ("promote", "promote a quick session to a formal Project", [
            ("id", "quick session id"), ("--name", "new project display name"),
            ("--folder", "workspace folder path (repeatable)", {"dest": "folders", "action": "append"}),
            ("--kind", "PM agent kind override"), ("--model", "PM model override"),
            ("--git-init", True, "run git init"), ("--keep-quick", True, "do not archive quick session"),
            ("--no-app-space", True, "skip creating Herdr space"), _j,
        ]),
    ])
