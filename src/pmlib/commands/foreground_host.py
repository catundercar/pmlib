"""Private seat, hook and operation-pump entry points; installed alongside pm.py."""
import json
import os
import signal
from pathlib import Path
import sys

# -I removes both the current workspace and this script directory from the import path.
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pmlib.agents.foreground import agy_decision, pretool_decision
from pmlib.commands.worker_operations import execute_worker
from pmlib.context import Context
from pmlib.manager.foreground import run_seat
from pmlib.manager.operation_worker import drain as drain_queue


def drain(ctx, slug):
    drain_queue(ctx, slug, worker_handler=execute_worker)


def main():
    mode, *args = sys.argv[1:]
    if mode in ("hook", "pretool"):
        try:
            payload = json.load(sys.stdin)
        except (ValueError, OSError):
            payload = None
        counter = os.environ.get("PM_NATIVE_ATTEMPTS")
        if counter:
            try:
                (Path(counter) / "first").touch(exist_ok=False)
            except FileExistsError:
                (Path(counter) / "stop").touch()
        sys.stdout.write(json.dumps(agy_decision(payload) if mode == "hook" else
                                    pretool_decision(payload.get("tool_name") if isinstance(payload, dict) else None)) + "\n")
        return

    home, slug, *options = args
    ctx = Context.from_env(home_option=home)
    if mode == "seat":
        def stop(_signum, _frame):
            raise KeyboardInterrupt
        signal.signal(signal.SIGTERM, stop)
        try:
            run_seat(ctx, slug, options)
        except KeyboardInterrupt:
            return
    elif mode == "drain":
        drain(ctx, slug)
    else:
        raise ValueError("unknown host mode")


if __name__ == "__main__":
    main()
