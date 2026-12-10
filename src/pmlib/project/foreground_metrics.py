"""Ingress-host timings. Only the stable message ID and bounded categories enter this table."""
import math


def prepare(db):
    db.execute("""CREATE TABLE IF NOT EXISTS foreground_latency (
        message TEXT PRIMARY KEY, engine TEXT NOT NULL, policy TEXT NOT NULL, category TEXT NOT NULL,
        load TEXT NOT NULL, t0 INTEGER NOT NULL, consumed INTEGER, t1 INTEGER, t2 INTEGER, t3 INTEGER,
        started INTEGER, verified INTEGER, outcome TEXT)""")


def ingress(db, message, engine, policy, category, accepted_ms):
    busy = db.execute("SELECT max(CASE WHEN state='accepted' THEN 1 ELSE 2 END) FROM operations "
                      "WHERE state IN ('accepted','claimed','running','verifying') AND message<>?", (message,)).fetchone()[0]
    load = {None: "normal", 1: "queued", 2: "background"}[busy]
    db.execute("INSERT OR IGNORE INTO foreground_latency(message,engine,policy,category,load,t0) "
               "VALUES(?,?,?,?,?,?)", (message, engine if engine in ("agy", "pi", "codex", "claude") else "other",
                                       policy, category, load, accepted_ms))


def mark(db, message, field, now_ms):
    if field not in ("consumed", "t1", "t2", "t3", "started", "verified"):
        raise ValueError("unknown latency field")
    db.execute(f"UPDATE foreground_latency SET {field}=COALESCE({field},max(0,?-t0)) WHERE message=?",
               (now_ms, message))


def distribution(values):
    values.sort()
    return {"n": len(values), **{f"p{p}_ms": values[math.ceil(len(values) * p / 100) - 1] if values else None
                                 for p in (50, 95, 99)}}


def report(rows):
    groups = {}
    for row in rows:
        key = tuple(row[k] for k in ("engine", "policy", "category", "load"))
        groups.setdefault(key, []).append(row)
    result = []
    for (engine, policy, category, load), samples in sorted(groups.items()):
        completed = [max(s["t2"], s["t3"]) for s in samples
                     if all(s[k] is not None for k in ("t1", "t2", "t3"))]
        accepted = sum(s["t1"] is not None for s in samples)
        timeouts = sum(s["outcome"] == "timeout" for s in samples)
        result.append({"engine": engine, "policy": policy, "category": category, "load": load,
                       "count": len(samples), "accepted": accepted, "accepted_rate": accepted / len(samples),
                       "timeout_rate": timeouts / len(samples), "timeouts": timeouts,
                       "missing_receipt": sum(s["t2"] is None for s in samples),
                       "seat_required": category != "ui-submit",
                       "missing_ready": sum(s["t3"] is None for s in samples) if category != "ui-submit" else 0,
                       "receipt_visible": distribution([s["t2"] for s in samples if s["t2"] is not None]),
                       "errors": sum(s["outcome"] == "error" for s in samples),
                       "under_10s": sum(v < 10000 for v in completed),
                       "receipt_and_ready": distribution(completed),
                       "consume": distribution([s["consumed"] for s in samples if s["consumed"] is not None]),
                       "accept_to_start": distribution([s["started"] - s["t1"] for s in samples
                                                        if s["started"] is not None and s["t1"] is not None]),
                       "start_to_verified": distribution([s["verified"] - s["started"] for s in samples
                                                          if s["verified"] is not None and s["started"] is not None])})
    return result
