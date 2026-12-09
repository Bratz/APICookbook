"""The watchlist, in SQLite: one row per account, with its note."""

import os
import sqlite3
from datetime import datetime, timezone

DB = os.environ.get("WATCHLIST_DB", "watchlist.db")
SCHEMA = """CREATE TABLE IF NOT EXISTS watchlist (
  account_reference TEXT PRIMARY KEY CHECK (account_reference GLOB '[0-9]*'),
  note TEXT NOT NULL CHECK (length(note) BETWEEN 1 AND 200),
  added_at TEXT NOT NULL
)"""


def db() -> sqlite3.Connection:
    connection = sqlite3.connect(DB)
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute(SCHEMA)
    return connection


def add(reference: str, note: str) -> bool:
    """False when the account is already on the watchlist."""
    with db() as connection:
        try:
            connection.execute("INSERT INTO watchlist VALUES (?, ?, ?)",
                               (reference, note, datetime.now(timezone.utc).isoformat()))
        except sqlite3.IntegrityError:
            return False
    return True


def listed(limit: int, offset: int) -> list[tuple[str, str]]:
    """(account reference, note) pairs, oldest first."""
    with db() as connection:
        return connection.execute("SELECT account_reference, note FROM watchlist ORDER BY added_at LIMIT ? OFFSET ?",
                                  (limit, offset)).fetchall()


def change(reference: str, note: str) -> bool:
    """False when the account is not on the watchlist."""
    with db() as connection:
        return bool(connection.execute("UPDATE watchlist SET note = ? WHERE account_reference = ?",
                                       (note, reference)).rowcount)


def remove(reference: str) -> bool:
    """False when the account is not on the watchlist."""
    with db() as connection:
        return bool(connection.execute("DELETE FROM watchlist WHERE account_reference = ?", (reference,)).rowcount)
