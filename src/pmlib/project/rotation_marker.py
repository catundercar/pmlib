"""Shared deadline for the seat launch file and its durable rotation transaction."""
import json
import math

START_WAIT = 60
MAX_AGE = 3600


def read(path):
    try:
        value = json.loads(path.read_bytes())
    except (FileNotFoundError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def fresh(path, now, spec):
    try:
        mtime = path.stat().st_mtime
    except FileNotFoundError:
        return False
    created = spec.get("created_ts", mtime)
    return (type(created) in (int, float) and math.isfinite(created)
            and 0 <= now - created < MAX_AGE and now - mtime < MAX_AGE)


def waiting(files, now):
    for path in (files.root / "rotation-pending.json", files.next_session):
        if path.is_file():
            spec = read(path)
            return not spec.get("failure") and fresh(path, now, spec)
    return False
