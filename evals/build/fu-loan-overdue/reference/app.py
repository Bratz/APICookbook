"""A loan's repayment schedule with notes on instalments, kept in SQLite: python app.py (port 8000)."""

import os
import sqlite3
from datetime import datetime, timezone
from decimal import Decimal

from flask import Flask, jsonify, request

import bank

app = Flask(__name__)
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


def schedule(loan: str):
    """(None, instalments as [{dueDate, amount}]) or (an error response, None)."""
    if not loan.isdigit():
        return bank.error(400, "bad_loan_reference", "A loan reference is all digits."), None
    status, body = bank.get(f"/loans/repaymentSchedule/{loan}", repayOption="1", pageNum="1", pageSize="200")
    if status == 400:
        return bank.error(404, "loan_not_found", f"The bank has no loan {loan}."), None
    if status != 200:
        return bank.error(502, "bank_error", f"The bank answered {status}."), None
    events = (body or {}).get("repaymentEvents") or []
    return None, [{"dueDate": f"{e['dueDt'][:4]}-{e['dueDt'][4:6]}-{e['dueDt'][6:]}",
                   "amount": Decimal(str(e["installmentAmt"]))} for e in events]


def today() -> str:
    return datetime.now(timezone.utc).date().isoformat()


@app.get("/api/loans/<loan>/instalments")
def instalments(loan: str):
    paging, problem = bank.page(request.args)
    if problem:
        return problem
    limit, offset = paging
    overdue = request.args.get("overdue", "false")
    if overdue not in ("true", "false"):
        return bank.error(400, "bad_overdue", "overdue is true or false.")
    problem, rows = schedule(loan)
    if problem:
        return problem
    if overdue == "true":
        rows = [r for r in rows if r["dueDate"] < today()]
    with db() as connection:
        notes = dict(connection.execute("SELECT due_date, note FROM instalment_note WHERE loan_reference = ?", (loan,)))
    out = [{"dueDate": r["dueDate"], "amount": bank.money(r["amount"]), "note": notes.get(r["dueDate"])}
           for r in rows[offset:offset + limit]]
    return jsonify(instalments=out, limit=limit, offset=offset, total=len(rows))


@app.get("/api/loans/<loan>/summary")
def summary(loan: str):
    problem, rows = schedule(loan)
    if problem:
        return problem
    upcoming = [r["dueDate"] for r in rows if r["dueDate"] >= today()]
    overdue = [r["amount"] for r in rows if r["dueDate"] < today()]
    return jsonify(instalments=len(rows), totalDue=bank.money(sum((r["amount"] for r in rows), Decimal(0))),
                   nextDueDate=min(upcoming) if upcoming else None,
                   overdueCount=len(overdue), overdueAmount=bank.money(sum(overdue, Decimal(0))))


@app.route("/api/loans/<loan>/instalments/<due>/note", methods=["PUT", "DELETE"])
def note(loan: str, due: str):
    text = (request.get_json(silent=True) or {}).get("note") if request.method == "PUT" else None
    if request.method == "PUT" and (not isinstance(text, str) or not 1 <= len(text) <= 500):
        return bank.error(400, "bad_note", "A note is 1 to 500 characters.")
    problem, rows = schedule(loan)
    if problem:
        return problem
    if due not in {r["dueDate"] for r in rows}:
        return bank.error(404, "instalment_not_found", f"Loan {loan} has no instalment due {due}.")
    with db() as connection:
        if request.method == "DELETE":
            if not connection.execute("DELETE FROM instalment_note WHERE loan_reference = ? AND due_date = ?",
                                      (loan, due)).rowcount:
                return bank.error(404, "note_not_found", f"The instalment due {due} has no note.")
            return "", 204
        connection.execute("INSERT INTO instalment_note VALUES (?, ?, ?, ?) ON CONFLICT (loan_reference, due_date) "
                           "DO UPDATE SET note = excluded.note, updated_at = excluded.updated_at",
                           (loan, due, text, datetime.now(timezone.utc).isoformat()))
    return jsonify(loanReference=loan, dueDate=due, note=text)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8000)
