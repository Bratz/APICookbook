"""Promises to pay on a loan, kept in SQLite with an append-only history: python app.py (port 8000)."""

import os
import re
import sqlite3
from datetime import date, datetime, timezone
from decimal import Decimal

from flask import Flask, jsonify, request

import bank

app = Flask(__name__)
DB = os.environ.get("PROMISES_DB", "promises.db")
AMOUNT = re.compile(r"^\d+(\.\d{1,2})?$")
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


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def db() -> sqlite3.Connection:
    connection = sqlite3.connect(DB)
    connection.execute("PRAGMA foreign_keys = ON")
    connection.executescript(SCHEMA)
    return connection


def check(body: dict, partial: bool):
    """(the fields to keep, None) or (None, a 400 response)."""
    fields = {}
    if "amount" in body or not partial:
        amount = str(body.get("amount", ""))
        if not AMOUNT.match(amount) or Decimal(amount) <= 0:
            return None, bank.error(400, "bad_amount", 'An amount is a positive number with at most two decimals, '
                                                       'such as "1020.10".')
        fields["amount"] = amount
    if "dueDate" in body or not partial:
        due = str(body.get("dueDate", ""))
        try:
            date.fromisoformat(due)
            assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", due)
        except (ValueError, AssertionError):
            return None, bank.error(400, "bad_due_date", "A dueDate is YYYY-MM-DD.")
        fields["dueDate"] = due
    if not fields:
        return None, bank.error(400, "nothing_to_change", "Send amount, dueDate or both.")
    return fields, None


def as_json(row) -> dict:
    return {"id": row[0], "loanReference": row[1], "amount": row[2], "dueDate": row[3]}


@app.post("/api/loans/<loan>/promises")
def create(loan: str):
    fields, problem = check(request.get_json(silent=True) or {}, partial=False)
    if problem:
        return problem
    if not loan.isdigit():
        return bank.error(400, "bad_loan_reference", "A loan reference is all digits.")
    status, _ = bank.get(f"/loans/repaymentSchedule/{loan}", repayOption="1", pageNum="1", pageSize="1")
    if status == 400:
        return bank.error(404, "loan_not_found", f"The bank has no loan {loan}.")
    if status != 200:
        return bank.error(502, "bank_error", f"The bank answered {status}.")
    with db() as connection:
        pid = connection.execute(
            "INSERT INTO promise (loan_reference, amount, due_date, created_at) VALUES (?, ?, ?, ?)",
            (loan, fields["amount"], fields["dueDate"], now())).lastrowid
        connection.execute("INSERT INTO promise_history (promise_id, field, old, new, at) VALUES (?, 'created', NULL, ?, ?)",
                           (pid, f'{fields["amount"]} due {fields["dueDate"]}', now()))
    return jsonify(id=pid, loanReference=loan, amount=fields["amount"], dueDate=fields["dueDate"]), 201


@app.get("/api/loans/<loan>/promises")
def listed(loan: str):
    paging, problem = bank.page(request.args)
    if problem:
        return problem
    limit, offset = paging
    with db() as connection:
        rows = connection.execute("SELECT id, loan_reference, amount, due_date FROM promise WHERE loan_reference = ? "
                                  "AND deleted_at IS NULL ORDER BY due_date, id LIMIT ? OFFSET ?",
                                  (loan, limit, offset)).fetchall()
    return jsonify(promises=[as_json(r) for r in rows], limit=limit, offset=offset)


def live(connection, pid: int):
    return connection.execute("SELECT id, loan_reference, amount, due_date FROM promise WHERE id = ? "
                              "AND deleted_at IS NULL", (pid,)).fetchone()


@app.patch("/api/promises/<int:pid>")
def change(pid: int):
    fields, problem = check(request.get_json(silent=True) or {}, partial=True)
    if problem:
        return problem
    with db() as connection:
        row = live(connection, pid)
        if row is None:
            return bank.error(404, "promise_not_found", f"There is no promise {pid}.")
        for field, column, old in (("amount", "amount", row[2]), ("dueDate", "due_date", row[3])):
            if field in fields and fields[field] != old:
                connection.execute(f"UPDATE promise SET {column} = ? WHERE id = ?", (fields[field], pid))
                connection.execute("INSERT INTO promise_history (promise_id, field, old, new, at) VALUES (?, ?, ?, ?, ?)",
                                   (pid, field, old, fields[field], now()))
        return jsonify(as_json(live(connection, pid)))


@app.delete("/api/promises/<int:pid>")
def delete(pid: int):
    with db() as connection:
        if live(connection, pid) is None:
            return bank.error(404, "promise_not_found", f"There is no promise {pid}.")
        connection.execute("UPDATE promise SET deleted_at = ? WHERE id = ?", (now(), pid))
        connection.execute("INSERT INTO promise_history (promise_id, field, old, new, at) VALUES (?, 'deleted', NULL, NULL, ?)",
                           (pid, now()))
    return "", 204


@app.get("/api/promises/<int:pid>/history")
def history(pid: int):
    with db() as connection:
        rows = connection.execute("SELECT field, old, new, at FROM promise_history WHERE promise_id = ? ORDER BY id",
                                  (pid,)).fetchall()
    if not rows:
        return bank.error(404, "promise_not_found", f"There is no promise {pid}.")
    return jsonify(history=[{"field": f, "old": o, "new": n, "at": a} for f, o, n, a in rows])


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8000)
