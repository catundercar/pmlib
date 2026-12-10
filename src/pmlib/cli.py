"""Command-line assembly, startup registrations and entry point (`build_parser`, `main`, `COMMANDS`). Layer 4.

Every command, view and hook module is imported eagerly at startup so a long-running process (deliverer, seat) stays
on one version from start to end rather than importing new modules after an install replaces files under it.
"""
import argparse
from importlib import import_module
from importlib.util import find_spec
import os
import sys

from . import context
from .commands.registry import CORE_COMMANDS, register_core_commands
from .errors import IdentityError, PmError, StoreError

# Only the standalone distribution ships a package entry point and its two extensions.
_STANDALONE = find_spec(f"{__package__}.__main__") is not None
COMMANDS = dict(CORE_COMMANDS)
if _STANDALONE:
    rpc = import_module(".rpc", __package__)
    installer = import_module(".installer", __package__)
    COMMANDS.update(rpc=(rpc, "cmd_rpc"), setup=(installer, "cmd_setup"))


def build_parser():
    p = argparse.ArgumentParser(prog="pm.py")
    sub = p.add_subparsers(dest="cmd", required=True)
    register_core_commands(sub)
    if _STANDALONE:
        rpc.register_rpc_command(sub)
        installer.register_setup_command(sub)
    return p


_PROJECT_SEND_VALUE_FLAGS = frozenset({"--msg-id", "--question", "--text", "--from"})


def _parse_cli_args(parser: argparse.ArgumentParser, argv):
    """Parse CLI arguments, preserving `--` tails and leading-`-` payloads on `project send`."""
    raw = list(sys.argv[1:] if argv is None else argv)
    if len(raw) >= 2 and raw[0] == "project" and raw[1] == "send":
        if "--" in raw:
            idx = raw.index("--")
            head, tail = raw[:idx], raw[idx + 1:]
        else:
            head, tail = raw, []
        has_msg_id = any(x == "--msg-id" or x.startswith("--msg-id=") for x in head[2:])
        cleaned_head = ["project", "send"]
        extra_words = []
        i = 2
        while i < len(head):
            tok = head[i]
            if tok in _PROJECT_SEND_VALUE_FLAGS:
                if i + 1 < len(head):
                    cleaned_head.append(f"{tok}={head[i + 1]}")
                    i += 2
                    continue
                cleaned_head.append(tok)
                i += 1
                continue
            if any(tok.startswith(f"{flag}=") for flag in _PROJECT_SEND_VALUE_FLAGS):
                cleaned_head.append(tok)
                i += 1
                continue
            if tok in ("-h", "--help") and not has_msg_id:
                cleaned_head.append(tok)
                i += 1
                continue
            if tok.startswith("-") and tok != "-":
                extra_words.append(tok)
                i += 1
                continue
            cleaned_head.append(tok)
            i += 1
        ns = parser.parse_args(cleaned_head)
        ns.words = list(getattr(ns, "words", ()) or ()) + extra_words + list(tail)
        return ns
    return parser.parse_args(raw)


_PARSER_CACHE_KEY = None
_PARSER_CACHE = None


def _get_parser():
    """Return a cached CLI parser for `main()` while honoring monkeypatches to `build_parser` or `register_core_commands`."""
    global _PARSER_CACHE_KEY, _PARSER_CACHE
    key = (_STANDALONE, id(build_parser), id(register_core_commands))
    if _PARSER_CACHE is None or _PARSER_CACHE_KEY != key:
        _PARSER_CACHE = build_parser()
        _PARSER_CACHE_KEY = key
    return _PARSER_CACHE


def main(argv=None, ctx=None):
    p = _get_parser()
    raw = list(sys.argv[1:] if argv is None else argv)
    home = None
    if _STANDALONE and raw[:1] == ["--home"] and len(raw) > 2:
        home = raw[1]
        if argv is None:
            os.environ["PM_HOME"] = home
        del raw[:2]
    a = _parse_cli_args(p, raw)
    run_ctx = context.Context.from_env(home) if ctx is None else ctx
    try:
        mod, fn_name = COMMANDS[a.cmd]
        getattr(mod, fn_name)(a, ctx=run_ctx)
    except IdentityError as e:
        run_ctx.out.err_line(f"PM identity check failed: {e}")
        p.exit(2)
    except StoreError as e:
        run_ctx.out.err_line(f"ledger store error: {e}")
        p.exit(1)
    except PmError as e:
        if e.payload is not None:
            run_ctx.out.json(e.payload, stream="stdout" if e.stream == "stdout" else "stderr")
            p.exit(e.code)
        elif e.stream == "stdout":
            if str(e):
                run_ctx.out.line(str(e))
            p.exit(e.code)
        else:
            if str(e):
                run_ctx.out.err_line(str(e))
            p.exit(e.code)
