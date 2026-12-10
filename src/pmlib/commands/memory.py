"""Memory, decision and context commands (`remember`, `recall`, `forget`, `adopt`, `memory`, `decide`, `context`,
`decisions`). Layer 4."""
from pathlib import Path
import sys

from ..agents.sessions import context_tokens, own_transcript
from ..context import Context
from ..errors import IdentityError, PmError, StoreError
from ..ledger.ledger import Ledger
from ..manager.launch import COMPACT_TOKENS
from ..memory.candidates import MemoryCandidates
from ..memory.decisions import Decisions
from ..memory.layer import (
    MEMORY_TYPES,
    TOPICS,
    MemoryLayer,
    MemoryRefused,
    find_memory_in,
    recall_text,
    squash,
)
from ..messaging.outbox import WorkerState
from ..osutil import clip
from ..project.conversation import Conversation
from ..store import project_folders, valid_slug
from ._spec import add_args
from ..reports import LocalFacts, ReportClient, memory_report
from . import workers
from .emit import exit_with


def cmd_remember(a, ctx=None):
    ctx = Context.from_env() if ctx is None else ctx
    tr = ctx.config.tr
    repo = ctx.git.project_root(a.repo)
    if not repo:
        sys.exit(f"{a.repo} is not a directory")
    try:
        body = Path(a.body_file).read_text(encoding="utf-8") if a.body_file else ""
        # A `report.memory_write` envelope, applied here; the writer is this session as its caller resolves it.
        env = memory_report(
            ctx, repo, personal=a.personal, text=a.text, type=a.type, name=a.name, quote=a.quote or "",
            verified=a.verified or "", body=body, expires=a.expires or "", new=a.new, topic=getattr(a, "topic", None),
        )
        got = ReportClient(ctx).submit(env, local=LocalFacts(memory_writer=ctx.caller.memory_writer(repo)))
    except (StoreError, IdentityError):
        raise
    except (MemoryRefused, OSError) as e:
        sys.exit(str(e))
    except PmError as e:
        exit_with(ctx, e)
    m = {"name": str(got.result.get("name") or "")}
    notes = [str(n) for n in (got.result.get("notes") or [])]
    ctx.out.line(tr(f"remembered ({'personal' if a.personal else 'project'}): {m['name']}",
                    f"记住了（{'个人' if a.personal else '项目'}）：{m['name']}"))
    for line in notes:
        ctx.out.line(f"[pm] {line}")
    if any("limit" in line or "上限" in line for line in notes):
        sys.exit(3)


def _state_hits(rows, word, kind, topic, *, personal=False) -> list[str]:
    """Index lines of a worker state's memories that mention `word` (and are of `kind` / in `topic`, when given;
    only the person's with `personal`)."""
    word = squash(word)
    hits = []
    for m in rows:
        if personal and m.get("shared") != "personal":
            continue
        name = str(m.get("name") or "")
        desc = str(m.get("description") or "")
        body = str(m.get("body") or "")
        mtype = str(m.get("type") or "")
        mtopic = str(m.get("topic") or "")
        if word in squash(name + desc + body) and kind in (None, mtype) and topic in (None, mtopic):
            hits.append(f"- [{name}]({name}.md) — {desc} ({mtype})")
    return hits


def _recall_layers(ctx, repo, *, personal=False) -> list[MemoryLayer]:
    """The layers `recall` reads, the project's first: the project is the one that links `repo`, found by its
    unique slug, never another project that only shares the folder's name (then: the person's layer alone). An
    unlinked folder keeps the folder-named layer `remember` writes for it. `personal`: the person's layer alone."""
    mine = MemoryLayer(ctx, None)
    if personal:
        return [mine]
    slug = ctx.store.folder_project_slug(repo)
    reg = ctx.store.registration(slug) if valid_slug(slug) else None
    if isinstance(reg, dict):
        where = Path(repo).resolve()
        roots = [Path(f["path"]).expanduser().resolve() for f in project_folders(reg) if f.get("path")]
        roots.append(ctx.home.project(slug).root.resolve())
        if not any(where == r or r in where.parents for r in roots):
            return [mine]
    elif not valid_slug(slug):
        return [mine]
    return [MemoryLayer(ctx, repo, slug=slug), mine]


def _layer_hits(layers, word, kind, topic) -> list[str]:
    """Index lines of the layers' memories that mention `word` (of `kind` / in `topic`)."""
    word = squash(word)
    return [
        mem_layer.index_line(m)
        for mem_layer in layers
        for m in mem_layer.memories()
        if word in squash(m["name"] + m["description"] + m["body"] + m.get("quote", ""))
        and kind in (None, m["type"]) and topic in (None, m["topic"])
    ]


def _recall_from_worker_state(a, ctx, state):
    """§6.5 offline recall on a remote/self-hosted node from `<worker_state>/context.json`."""
    tr = ctx.config.tr
    rows = [m for m in (state.context.get("memories") or []) if isinstance(m, dict)]
    kind, topic = getattr(a, "type", None), getattr(a, "topic", None)
    personal = bool(getattr(a, "personal", False))
    if a.search or kind or topic:
        hits = _state_hits(rows, a.search or "", kind, topic, personal=personal)
        ctx.out.line("\n".join(hits) if hits else tr("(no memory mentions that)", "（没有提到它的记忆）"))
        return
    if not a.name:
        sys.exit("name a memory, or search: recall --search <word>")
    target = Path(a.name).stem
    hit = next((m for m in rows if str(m.get("name") or "") in (a.name, target)
                and (not personal or m.get("shared") == "personal")), None)
    if not hit:
        hits = _state_hits(rows, a.name, None, None, personal=personal)  # `recall <keyword>`, as briefs point workers to
        if hits:
            ctx.out.line("\n".join(hits))
            return
        sys.exit(f"no memory called {a.name} (`pm.py memory` lists them)")
    layer = None if hit.get("shared") == "personal" else str(state.context.get("project") or "project")
    # context.json leaves empty fields out (a memory with no body): read them as empty, not as a crash.
    hit = {"description": "", "body": "", "type": "project", **hit}
    ctx.out.line(MemoryLayer(ctx, layer).recall_text(hit))


def cmd_recall(a, ctx=None):
    ctx = Context.from_env() if ctx is None else ctx
    tr = ctx.config.tr
    state = WorkerState.from_env(getattr(ctx, "env", None))
    if state is not None and isinstance(state.context.get("memories"), list):
        _recall_from_worker_state(a, ctx, state)
        return
    repo = ctx.git.project_root(a.repo)
    if not repo:
        sys.exit(f"{a.repo} is not a directory")
    kind, topic = getattr(a, "type", None), getattr(a, "topic", None)
    layers = _recall_layers(ctx, repo, personal=bool(a.personal))
    if a.search or kind or topic:
        hits = _layer_hits(layers, a.search or "", kind, topic)
        ctx.out.line("\n".join(hits) if hits else tr("(no memory mentions that)", "（没有提到它的记忆）"))
        return
    if not a.name:
        sys.exit("name a memory, or search: recall --search <word>")
    found = next(((lay, m) for lay in layers for m in (lay.read(lay.dir / f"{Path(a.name).stem}.md"),) if m),
                 (None, None))
    reader, m = found
    if not m:
        if not layers[0].is_personal:
            slug = Path(a.name).stem
            proj_layer = layers[0]
            kept = proj_layer.history(slug)
            if kept:
                old = proj_layer.read(kept[0]["file"])
                into = str((old or {}).get("extra", {}).get("merged_into") or "").strip()
                if into:
                    target = proj_layer.read(proj_layer.dir / f"{Path(into).stem}.md")
                    if target:
                        ctx.out.line(tr(
                            f"{slug} was merged into {into}",
                            f"{slug} 已并入 {into}",
                        ))
                        ctx.out.line(proj_layer.recall_text(target))
                        return
        hits = _layer_hits(layers, a.name, None, None)  # `recall <keyword>`, as briefs point workers to
        if hits:
            ctx.out.line("\n".join(hits))
            return
        sys.exit(f"no memory called {a.name} (`pm.py memory` lists them)")
    ctx.out.line(reader.recall_text(m))


def cmd_forget(a, ctx=None):
    ctx = Context.from_env() if ctx is None else ctx
    tr = ctx.config.tr
    repo = ctx.git.project_root(a.repo)
    if not repo:
        sys.exit(f"{a.repo} is not a directory")
    layer, m = find_memory_in(ctx, repo, a.name, personal=a.personal)
    if not m:
        sys.exit(f"no memory called {a.name}")
    try:
        MemoryLayer(ctx, layer).forget(m, writer=ctx.caller.memory_writer(repo), why=a.why or "")
    except MemoryRefused as e:
        sys.exit(str(e))
    ctx.out.line(tr(f"forgot {m['name']} (kept in .history)", f"已忘掉 {m['name']}（旧内容留在 .history）"))


def adopt_memory_candidate(a, ctx=None):
    """Take a candidate (what a worker's own memory saved) into the project's memory, through `remember`'s checks,
    or drop it."""
    ctx = Context.from_env() if ctx is None else ctx
    tr = ctx.config.tr
    repo = ctx.git.project_root(a.repo)
    if not repo:
        sys.exit(f"{a.repo} is not a directory")
    try:
        res = MemoryCandidates(ctx, repo).adopt(
            a.candidate,
            writer=ctx.caller.memory_writer(repo),
            drop=bool(a.drop),
            text=a.text,
            name=a.name,
            kind=a.type,
            topic=getattr(a, "topic", None),
            quote=a.quote or "",
            verified=a.verified or "",
        )
    except (StoreError, IdentityError):
        raise
    except PmError as e:
        exit_with(ctx, e)
    if res.dropped:
        ctx.out.line(tr(f"dropped {res.worker}/{res.source_name}", f"已丢弃 {res.worker}/{res.source_name}"))
        return
    ctx.out.line(tr(f"adopted {res.worker}/{res.source_name} as {res.memory['name']}",
                    f"已收编 {res.worker}/{res.source_name}，名字是 {res.memory['name']}"))
    for line in res.notes:
        ctx.out.line(f"[pm] {line}")


def cmd_adopt(a, ctx=None):
    """Adopt a worker's memory candidate (`<worker>/<name>`) into project memory, or adopt an idle orphan task
    worker (`<task id>`) under the current PM seat."""
    ctx = Context.from_env() if ctx is None else ctx
    mem_only = any(getattr(a, f, None) for f in ("drop", "text", "name", "type", "topic", "quote", "verified"))
    if "/" in a.candidate or mem_only:
        return adopt_memory_candidate(a, ctx=ctx)
    resolved = Ledger(ctx).try_resolve_id(a.candidate)
    if resolved and ctx.home.task(resolved).is_file():
        a.candidate = resolved
        return workers.adopt_task(a, ctx=ctx)
    if getattr(a, "confirmed", False):
        return workers.adopt_task(a, ctx=ctx)
    repo = ctx.git.project_root(a.repo)
    if repo and any(m["name"] == Path(a.candidate).stem for _, m in MemoryCandidates(ctx, repo).list()):
        return adopt_memory_candidate(a, ctx=ctx)
    sys.exit(f"no task or memory candidate called {a.candidate} (`pm.py status` or `pm.py memory --candidates`)")


def cmd_memory(a, ctx=None):
    ctx = Context.from_env() if ctx is None else ctx
    tr = ctx.config.tr
    repo = ctx.git.project_root(a.repo)
    if not repo:
        sys.exit(f"{a.repo} is not a directory")
    if a.candidates:
        rows = [f"- {who}/{m['name']} ({m['type']}) — {clip(m['description'], 150)}"
                for who, m in MemoryCandidates(ctx, repo).list()]
        ctx.out.line("\n".join(rows) if rows else tr("(no candidates)", "（没有候选）"))
        return
    ctx.out.line(MemoryLayer(ctx, repo).memory_block() or tr("(no memories yet)", "（还没有记忆）"))


def cmd_decide(a, ctx=None):
    ctx = Context.from_env() if ctx is None else ctx
    tr = ctx.config.tr
    repo = ctx.git.project_root(a.repo)
    if not repo:
        sys.exit(f"{a.repo} is not a directory")
    once = bool(getattr(a, "once", False))
    tag = "[once] " if once else ""
    line = f"- {ctx.clock.now()[:10]} {tag}{a.text}" + (tr(f' — the user\'s words: "{a.quote}"', f" — 用户原话：「{a.quote}」") if a.quote else "")
    with open(ctx.home.project_for(repo).ensure() / "decisions.md", "a", encoding="utf-8") as f:
        f.write(line + "\n")
    Conversation(ctx, repo).record("decision", text=a.text, quote=a.quote or "", **({"once": True} if once else {}))
    ctx.out.line(line)
    if once:
        return
    # A decision that is to hold is also a memory, which later sessions and every worker are given; a one-off
    # instruction (--once) stays in the log alone.
    try:
        layer = MemoryLayer(ctx, None if getattr(a, "personal", False) else repo)
        m, notes = layer.remember(
            a.text,
            writer=ctx.caller.memory_writer(repo),
            kind=getattr(a, "type", None) or "project",
            quote=a.quote or "",
            name=getattr(a, "name", None),
            auto_name=True,
            topic=getattr(a, "topic", None),
            project_repo=repo,
        )
    except (StoreError, IdentityError):
        raise
    except (MemoryRefused, OSError) as e:
        ctx.out.line(tr(f"(not remembered: {e})", f"（没有写进记忆：{e}）"))
        return
    ctx.out.line(tr(f"remembered as {m['name']}", f"已写进记忆：{m['name']}"))
    for note_line in notes:
        ctx.out.line(f"[pm] {note_line}")


def cmd_context(a, ctx=None):
    ctx = Context.from_env() if ctx is None else ctx
    path = a.transcript or own_transcript(env=ctx.env, claude_projects=ctx.agents.claude_projects)
    if not path:
        sys.exit("no transcript: pass --transcript")
    used = context_tokens(path)
    ctx.out.line(f"{used // 1000}k context tokens (auto-compact target {COMPACT_TOKENS // 1000}k)")


def cmd_decisions(a, ctx=None):
    """Print the decisions the user has made, with their words: what a handover shortens to the latest ones."""
    ctx = Context.from_env() if ctx is None else ctx
    tr = ctx.config.tr
    repo = ctx.git.project_root(a.repo)
    if not repo:
        sys.exit(f"{a.repo} is not a directory")
    lines = Decisions(ctx, repo).lines()
    ctx.out.line("\n".join(lines[-a.last:] if a.last else lines) if lines else tr("(no decisions recorded)", "（还没有记录决定）"))


def register_memory_commands(sub):
    _type = ("--type", {"choices": MEMORY_TYPES})
    _topic = ("--topic", {"choices": TOPICS})
    _repo = ("--repo", {"default": "."})
    _pers = ("--personal", True)
    for name, about, specs in [
        ("decide", "record a decision the user made, for every later PM session", [
            "text", ("--quote", "the user's own words"), ("--once", True, "logged, not written to memory"),
            _type, _topic, _pers, ("--name", "short English name"), _repo,
        ]),
        ("remember", "write a memory for later sessions and workers", [
            ("text", "memory sentence or rule"), ("--name", "short English slug"), _type, _topic,
            ("--quote", "user's own words"), ("--verified", "how you know"), _pers,
            ("--body-file", "file with full text"), ("--expires", "YYYY-MM-DD"), ("--new", True, "keep beside similar"), _repo,
        ]),
        ("recall", "print one memory in full, or list matching memories", [
            ("name", {"nargs": "?"}), ("--search", "search term"), _type, _topic, _pers, _repo,
        ]),
        ("forget", "remove a memory (kept in .history)", ["name", ("--why", "reason"), _pers, _repo]),
        ("adopt", "adopt an idle orphan task worker, or promote a memory candidate", [
            ("candidate", "<task id> or <worker>/<name>"), ("--confirmed", True, "restart even without resumable session"),
            ("--text", "replacement sentence"), "--name", _type, _topic, ("--quote", "user's words"),
            ("--verified", "how known"), ("--drop", True, "discard candidate"), _repo,
        ]),
        ("memory", "print both memory indexes", [("--candidates", True, "list worker candidates"), _repo]),
    ]:
        add_args(sub.add_parser(name, help=about), specs)


def register_decisions_command(sub):
    add_args(sub.add_parser("decisions", help="print the decisions the user has made"), [("--repo", {"default": "."}), ("--last", "latest N", {"type": int, "default": 0})])


def register_context_command(sub):
    add_args(sub.add_parser("context", help="context tokens held by this session"), ["--transcript"])
