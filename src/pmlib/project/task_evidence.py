"""Extract paths from a bound transcript. Never evaluate a command or interpret output as a path."""
from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
import hashlib
import os
import json
from pathlib import Path
import re
import shlex

from ..agents.base import normalize_session_kind
from ..agents.sessions import pm_sessions
from ..store import write_atomic
from .task_repos import as_mapping, key, task_prior_session_ids, task_session, task_session_id


def _path(cwd, path):
    if not isinstance(path, str) or not path or "\0" in path:
        return None
    p = Path(path)
    if p.is_absolute():
        return p
    if cwd and Path(cwd).is_absolute():
        return Path(cwd) / p
    return None


def _call(name, args, cwd):
    if name in ("apply_patch", "functions.apply_patch"):
        patch = args if isinstance(args, str) else args.get("patch", "") if isinstance(args, dict) else ""
        if not isinstance(patch, str) or not patch.startswith("*** Begin Patch\n"):
            return []
        ops = {"Add File": "write", "Delete File": "delete", "Update File": "edit", "Move to": "write"}
        return [(ops[kind], _path(cwd, path)) for kind, path in re.findall(
            r"^\*\*\* (Add File|Delete File|Update File|Move to): (.+)$", patch, re.M)]
    if not isinstance(args, dict):
        return []
    if name in ("write_to_file", "replace_file_content", "multi_replace_file_content"):
        return [("write" if name == "write_to_file" else "edit", _path(cwd, args.get("TargetFile")))]
    if name in ("Write", "write", "Edit", "edit", "MultiEdit", "NotebookEdit"):
        return [("write" if name.lower() == "write" else "edit",
                 _path(cwd, args.get("file_path") or args.get("path") or args.get("notebook_path")))]
    if name not in ("Bash", "bash", "exec_command", "functions.exec_command", "run_command"):
        return []
    cmd = args.get("command") or args.get("cmd") or args.get("CommandLine")
    if not isinstance(cmd, str) or re.search(r"[\n\r;&|<>`$*?{}()~\\]", cmd):
        return []
    try:
        argv = shlex.split(cmd)
    except ValueError:
        return []
    if not argv or argv.pop(0) != "git":
        return []
    directory = _path(cwd, args.get("workdir") or args.get("Cwd") or ".")
    if argv[:1] == ["-C"] and len(argv) >= 3:
        directory = _path(directory, argv[1])
        argv = argv[2:]
    if argv and argv[0] in ("status", "log", "diff", "show", "branch", "rev-parse", "ls-files", "commit"):
        return [("commit" if argv[0] == "commit" else "probe", directory)]
    return []


def _finish(pending, call_id, success, output=""):
    actions = pending.pop(call_id, []) if isinstance(call_id, str) else []
    if not success:
        return []
    results = []
    for op, path in actions:
        if path is None:
            continue
        commit = None
        if op == "commit":
            match = re.match(r"^\[[^\]\n]+ ([a-f0-9]{7,64})\] ", output) if isinstance(output, str) else None
            commit = match[1] if match else None
            op = "commit" if commit else "probe"
        results.append((op, path, commit))
    return results


def bound_events(task, sessions, others, cache, authority, permitted):
    session = task_session(task)
    sid = task_session_id(task)
    kind = normalize_session_kind(session.get("kind"))
    worker = task.get("worker")
    worker_kind = normalize_session_kind(
        worker.get("kind") if isinstance(worker, Mapping) else worker if isinstance(worker, str) else None
    )
    prior = task_prior_session_ids(task)
    if (not sessions or not pm_sessions or not pm_sessions.valid_session_id(sid) or sid in others or sid in prior
            or kind not in ("codex", "claude", "pi", "agy") or (worker_kind or kind) != kind):
        return [], bool(sid)
    hints = [task[k] for k in ("worktree", "in_place", "repo") if isinstance(task.get(k), str) and task[k]]
    transcript = sessions.transcript({**session, "kind": kind, "hints": hints})
    if not transcript:
        return [], True
    checkpoint = cache / key("e", task["id"], sid, task.get("session_since"), authority)
    try:
        saved = json.loads(checkpoint.read_bytes())
        if not isinstance(saved, dict):
            saved = {}
    except (OSError, ValueError):
        saved = {}
    with Path(transcript).open("rb") as stream:
        st = os.fstat(stream.fileno())
        ident = [st.st_dev, st.st_ino]
        size = st.st_size
        offset = saved.get("offset", 0)
        if (not isinstance(offset, int) or isinstance(offset, bool) or offset < 0
                or ident != saved.get("identity") or offset > size):
            saved = {}
        if saved:
            stream.seek(max(0, offset - 256))
            if hashlib.sha256(stream.read(min(256, offset))).hexdigest() != saved.get("anchor"):
                saved = {}
        start = saved.get("offset", max(0, size - (4 << 20)))
        stream.seek(start)
        if start and not saved:
            stream.readline(4 << 20)
        partial = saved.get("partial", bool(start))
        raw_events = saved.get("events")
        events = [(op, Path(path), commit) for op, path, commit in (raw_events if isinstance(raw_events, list) else ())]
        raw_pending = saved.get("pending")
        pending = {
            cid: [(op, Path(p)) for op, p in pairs]
            for cid, pairs in (raw_pending.items() if isinstance(raw_pending, dict) else ())
        }
        cwd = saved.get("cwd") if isinstance(saved.get("cwd"), str) else None
        for _ in range(2000):
            before = stream.tell()
            remaining = min(size, start + (4 << 20)) - before
            if remaining <= 0:
                break
            raw = stream.readline(remaining)
            if not raw.endswith(b"\n"):
                stream.seek(before)
                break
            try:
                row = json.loads(raw)
            except (ValueError, UnicodeError):
                continue
            if not isinstance(row, dict) or row.get("isSidechain"):
                continue
            ts = row.get("timestamp") or row.get("created_at")
            since = task.get("session_since") or as_mapping(task.get("worker")).get("started_at")
            if since and ts:
                try:
                    if datetime.fromisoformat(str(ts).replace("Z", "+00:00")).timestamp() < since:
                        continue
                except (TypeError, ValueError):
                    continue
            payload = row.get("payload") or {}
            typ = row.get("type")
            if kind == "codex" and isinstance(payload, dict):
                if typ == "session_meta" and payload.get("id") != sid:
                    return [], True
                if typ in ("session_meta", "turn_context") and isinstance(payload.get("cwd"), str):
                    cwd = payload["cwd"]
                call_id = payload.get("call_id")
                if not isinstance(call_id, str):
                    continue
                if typ == "response_item" and payload.get("type") in ("function_call", "custom_tool_call"):
                    args = payload.get("input", payload.get("arguments"))
                    if isinstance(args, str) and payload.get("type") == "function_call":
                        try:
                            args = json.loads(args)
                        except ValueError:
                            continue
                    pending[call_id] = _call(payload.get("name"), args, cwd)
                elif typ == "event_msg" and payload.get("type") in ("patch_apply_end", "exec_command_end"):
                    ok = payload.get("success") is True or payload.get("exit_code") == 0
                    events.extend(_finish(pending, call_id, ok, payload.get("stdout", "")))
                elif typ == "response_item" and payload.get("type") in ("function_call_output", "custom_tool_call_output"):
                    result = payload.get("output")
                    if isinstance(result, str):
                        try:
                            result = json.loads(result)
                        except ValueError:
                            continue
                    if isinstance(result, dict):
                        meta = result.get("metadata") if isinstance(result.get("metadata"), dict) else result
                        events.extend(_finish(pending, call_id, meta.get("exit_code") == 0, result.get("output")))
            elif kind == "agy" and row.get("status") == "DONE":
                if typ == "PLANNER_RESPONSE" and row.get("source") == "MODEL":
                    for call in row.get("tool_calls") or []:
                        if not isinstance(call, dict) or not isinstance(call.get("id"), str):
                            continue
                        args = call.get("args", call.get("arguments"))
                        if isinstance(args, str):
                            try:
                                args = json.loads(args)
                            except ValueError:
                                continue
                        pending[call["id"]] = _call(call.get("name"), args, row.get("cwd"))
                elif typ == "GENERIC":
                    events.extend(_finish(pending, row.get("tool_call_id") or row.get("call_id"),
                                          not (row.get("is_error") or row.get("error")), row.get("content")))
            elif kind in ("claude", "pi"):
                if kind == "claude" and row.get("sessionId") != sid:
                    continue
                if typ == "session" and kind == "pi":
                    if row.get("id") != sid:
                        return [], True
                    cwd = row.get("cwd")
                msg = row.get("message")
                if not isinstance(msg, dict):
                    continue
                role = msg.get("role")
                if kind == "pi" and role == "toolResult":
                    events.extend(_finish(pending, msg.get("toolCallId"), msg.get("isError") is False))
                content = msg.get("content")
                for block in content if isinstance(content, list) else ():
                    if not isinstance(block, dict):
                        continue
                    if role == "assistant" and block.get("type") in ("tool_use", "toolCall") and isinstance(block.get("id"), str):
                        pending[block["id"]] = _call(block.get("name"), block.get("input", block.get("arguments")),
                                                      row.get("cwd") or cwd)
                    elif role == "user" and block.get("type") == "tool_result":
                        events.extend(_finish(pending, block.get("tool_use_id"), not block.get("is_error"),
                                              block.get("content")))
        offset = stream.tell()
        events = list(dict.fromkeys((op, p, c) for op, p, c in events if permitted(op, p)))
        partial = partial or len(events) > 2000 or len(pending) > 2000
        events = events[-2000:]
        stream.seek(max(0, offset - 256))
        state = dict(identity=ident, offset=offset, anchor=hashlib.sha256(stream.read(min(offset, 256))).hexdigest(),
                     partial=partial, cwd=cwd if cwd and permitted("probe", Path(cwd)) else None,
                     events=[[op, str(p), c] for op, p, c in events],
                     pending={cid: [[op, str(p)] for op, p in pairs if permitted(op, p)]
                              for cid, pairs in list(pending.items())[-2000:]})
        if offset != saved.get("offset") or not saved:
            write_atomic(checkpoint, json.dumps(state).encode())
    return events, partial or offset < size
