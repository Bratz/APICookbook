"""The alerts, in SQLite. Thresholds are kept as text, exactly as sent."""

import os
import sqlite3
from datetime import datetime, timezone

DB = os.environ.get("ALERTS_DB", "alerts.db")
SCHEMA = """CREATE TABLE IF NOT EXISTS alert (
  id INTEGER PRIMARY KEY,
  account_reference TEXT NOT NULL,
  threshold TEXT NOT NULL CHECK (CAST(threshold AS REAL) >= 0),
  seen INTEGER NOT NULL DEFAULT 0 CHECK (seen IN (0, 1)),
  created_at TEXT NOT NULL
)"""
COLUMNS = "SELECT id, account_reference, threshold, seen FROM alert"


def db() -> sqlite3.Connection:
    connection = sqlite3.connect(DB)
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute(SCHEMA)
    return connection


def as_json(row) -> dict:
    return {"id": row[0], "accountReference": row[1], "threshold": row[2], "seen": bool(row[3])}


def create(reference: str, threshold: str) -> int:
    with db() as connection:
        return connection.execute("INSERT INTO alert (account_reference, threshold, created_at) VALUES (?, ?, ?)",
                                  (reference, threshold, datetime.now(timezone.utc).isoformat())).lastrowid


def listed(limit: int, offset: int) -> list[dict]:
    with db() as connection:
        rows = connection.execute(f"{COLUMNS} ORDER BY id LIMIT ? OFFSET ?", (limit, offset)).fetchall()
    return [as_json(r) for r in rows]


def every() -> list[dict]:
    with db() as connection:
        return [as_json(r) for r in connection.execute(f"{COLUMNS} ORDER BY id").fetchall()]


def one(aid: int):
    """The alert, or None when there is no such alert."""
    with db() as connection:
        row = connection.execute(f"{COLUMNS} WHERE id = ?", (aid,)).fetchone()
    return as_json(row) if row else None


def change(aid: int, threshold: str):
    """The alert after the change, or None when there is no such alert."""
    with db() as connection:
        if not connection.execute("UPDATE alert SET threshold = ? WHERE id = ?", (threshold, aid)).rowcount:
            return None
    return one(aid)


def set_seen(aid: int, seen: bool) -> None:
    with db() as connection:
        connection.execute("UPDATE alert SET seen = ? WHERE id = ?", (int(seen), aid))


def delete(aid: int) -> bool:
    """False when there is no such alert."""
    with db() as connection:
        return bool(connection.execute("DELETE FROM alert WHERE id = ?", (aid,)).rowcount)
