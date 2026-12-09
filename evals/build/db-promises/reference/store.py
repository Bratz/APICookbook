"""The promises and their history, in SQLite. Amounts are kept as text, exactly as sent."""

import os
import sqlite3
from datetime import datetime, timezone

DB = os.environ.get("PROMISES_DB", "promises.db")
SCHEMA = """
CREATE TABLE IF NOT EXISTS promise (
  id INTEGER PRIMARY KEY,
  loan_reference TEXT NOT NULL,
  amount TEXT NOT NULL CHECK (CAST(amount AS REAL) > 0),
  due_date TEXT NOT NULL CHECK (due_date GLOB '[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]'),
  created_at TEXT NOT NULL,
  deleted_at TEXT
);
CREATE TABLE IF NOT EXISTS promise_history (
  id INTEGER PRIMARY KEY,
  promise_id INTEGER NOT NULL REFERENCES promise(id),
  field TEXT NOT NULL,
  old TEXT,
  new TEXT,
  at TEXT NOT NULL
);
"""
COLUMNS = {"amount": "amount", "dueDate": "due_date"}


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def db() -> sqlite3.Connection:
    connection = sqlite3.connect(DB)
    connection.execute("PRAGMA foreign_keys = ON")
    connection.executescript(SCHEMA)
    return connection


def as_json(row) -> dict:
    return {"id": row[0], "loanReference": row[1], "amount": row[2], "dueDate": row[3]}


def _live(connection, pid: int):
    return connection.execute("SELECT id, loan_reference, amount, due_date FROM promise WHERE id = ? "
                              "AND deleted_at IS NULL", (pid,)).fetchone()


def _log(connection, pid: int, field: str, old, new) -> None:
    connection.execute("INSERT INTO promise_history (promise_id, field, old, new, at) VALUES (?, ?, ?, ?, ?)",
                       (pid, field, old, new, now()))


def create(loan: str, amount: str, due: str) -> dict:
    with db() as connection:
        pid = connection.execute("INSERT INTO promise (loan_reference, amount, due_date, created_at) "
                                 "VALUES (?, ?, ?, ?)", (loan, amount, due, now())).lastrowid
        _log(connection, pid, "created", None, f"{amount} due {due}")
    return {"id": pid, "loanReference": loan, "amount": amount, "dueDate": due}


def listed(loan: str, limit: int, offset: int) -> list[dict]:
    with db() as connection:
        rows = connection.execute("SELECT id, loan_reference, amount, due_date FROM promise WHERE loan_reference = ? "
                                  "AND deleted_at IS NULL ORDER BY due_date, id LIMIT ? OFFSET ?",
                                  (loan, limit, offset)).fetchall()
    return [as_json(r) for r in rows]


def change(pid: int, fields: dict):
    """The promise after the change, or None when there is no such promise. Each changed field is logged."""
    with db() as connection:
        row = _live(connection, pid)
        if row is None:
            return None
        old = as_json(row)
        for field, value in fields.items():
            if value != old[field]:
                connection.execute(f"UPDATE promise SET {COLUMNS[field]} = ? WHERE id = ?", (value, pid))
                _log(connection, pid, field, old[field], value)
        return as_json(_live(connection, pid))


def delete(pid: int) -> bool:
    """A soft delete: the row and its history stay. False when there is no such promise."""
    with db() as connection:
        if _live(connection, pid) is None:
            return False
        connection.execute("UPDATE promise SET deleted_at = ? WHERE id = ?", (now(), pid))
        _log(connection, pid, "deleted", None, None)
    return True


def history(pid: int) -> list[dict]:
    with db() as connection:
        rows = connection.execute("SELECT field, old, new, at FROM promise_history WHERE promise_id = ? ORDER BY id",
                                  (pid,)).fetchall()
    return [{"field": f, "old": o, "new": n, "at": a} for f, o, n, a in rows]
