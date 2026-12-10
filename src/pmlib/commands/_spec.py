"""Declarative argparse helper for CLI command modules. Layer 4."""
from __future__ import annotations

from typing import Any, Sequence


def add_args(p: Any, specs: Sequence[Any]) -> Any:
    """Register argument specs on `p`:
    - `str`: `p.add_argument(s)`
    - `(name_or_names, True)`: `action="store_true"`
    - `(name_or_names, str)`: `help=s`
    - `(name_or_names, True, str)`: `action="store_true", help=s`
    - `(name_or_names, dict)`: `**kw`
    - `("mutex", [...])`: mutually exclusive group
    """
    for spec in specs:
        if isinstance(spec, str):
            p.add_argument(spec)
            continue
        head = spec[0]
        if head == "mutex":
            add_args(p.add_mutually_exclusive_group(), spec[1])
            continue
        names = head if isinstance(head, tuple) else (head,)
        if len(spec) == 2:
            val = spec[1]
            if val is True:
                p.add_argument(*names, action="store_true")
            elif isinstance(val, dict):
                p.add_argument(*names, **val)
            else:
                p.add_argument(*names, help=val)
        elif len(spec) == 3 and spec[1] is True:
            p.add_argument(*names, action="store_true", help=spec[2])
        else:
            p.add_argument(*names, help=spec[1], **spec[2])
    return p


COMMON_PROJECT_REPO_JSON: tuple[Any, ...] = (
    ("--project", "project slug (default: this terminal's project, else the one of --repo)"),
    ("--repo", {"default": "."}),
    ("--json", True),
)


def add_subcommands(
    parent: Any,
    dest: str,
    commands: Sequence[tuple[str, str, Sequence[Any]]],
    *,
    required: bool = True,
    common: Sequence[Any] = (),
) -> Any:
    """Attach a declarative table of `(name, help, arg_specs)` subcommands to `parent`."""
    sub = parent.add_subparsers(dest=dest, required=required)
    for name, help_text, specs in commands:
        sp = sub.add_parser(name, help=help_text)
        add_args(sp, specs)
        if common:
            add_args(sp, common)
    return sub
