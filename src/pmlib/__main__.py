"""Allow running pmlib via `python3 -m pmlib <subcommand>`. Layer 4."""
from __future__ import annotations

from . import cli


def main() -> None:
    cli.main()


if __name__ == "__main__":
    main()
