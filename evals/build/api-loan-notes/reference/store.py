"""The notes on instalments, in SQLite: one note per loan and due date."""

import os
import sqlite3
from datetime import datetime, timezone

DB = os.environ.get("NOTES_DB", "notes.db")
SCHEMA = """CREATE TABLE IF NOT EXISTS instalment_note (
  loan_reference TEXT NOT NULL,
  due_date TEXT NOT NULL CHECK (due_date GLOB '[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]'),
  note TEXT NOT NULL CHECK (length(note) BETWEEN 1 AND 500),
  updated_at TEXT NOT NULL,
  PRIMARY KEY (loan_reference, due_date)
)"""


def db() -> sqlite3.Connection:
    connection = sqlite3.connect(DB)
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute(SCHEMA)
    return connection


def notes(loan: str) -> dict:
    """{dueDate: note} for the loan."""
    with db() as connection:
        return dict(connection.execute("SELECT due_date, note FROM instalment_note WHERE loan_reference = ?", (loan,)))


def put(loan: str, due: str, text: str) -> None:
    with db() as connection:
        connection.execute("INSERT INTO instalment_note VALUES (?, ?, ?, ?) ON CONFLICT (loan_reference, due_date) "
                           "DO UPDATE SET note = excluded.note, updated_at = excluded.updated_at",
                           (loan, due, text, datetime.now(timezone.utc).isoformat()))


def delete(loan: str, due: str) -> bool:
    """False when the instalment has no note."""
    with db() as connection:
        return bool(connection.execute("DELETE FROM instalment_note WHERE loan_reference = ? AND due_date = ?",
                                       (loan, due)).rowcount)
