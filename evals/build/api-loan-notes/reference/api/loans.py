"""The loan routes: the bank's schedule with the notes from store, and the note routes."""

from datetime import date
from decimal import Decimal

from flask import Blueprint, jsonify, request

import bank
import store

loans = Blueprint("loans", __name__)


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


@loans.get("/api/loans/<loan>/instalments")
def instalments(loan: str):
    paging, problem = bank.page(request.args)
    if problem:
        return problem
    limit, offset = paging
    problem, rows = schedule(loan)
    if problem:
        return problem
    notes = store.notes(loan)
    out = [{"dueDate": r["dueDate"], "amount": bank.money(r["amount"]), "note": notes.get(r["dueDate"])}
           for r in rows[offset:offset + limit]]
    return jsonify(instalments=out, limit=limit, offset=offset, total=len(rows))


@loans.get("/api/loans/<loan>/summary")
def summary(loan: str):
    problem, rows = schedule(loan)
    if problem:
        return problem
    today = date.today().isoformat()
    upcoming = [r["dueDate"] for r in rows if r["dueDate"] >= today]
    return jsonify(instalments=len(rows), totalDue=bank.money(sum((r["amount"] for r in rows), Decimal(0))),
                   nextDueDate=min(upcoming) if upcoming else None)


@loans.route("/api/loans/<loan>/instalments/<due>/note", methods=["PUT", "DELETE"])
def note(loan: str, due: str):
    text = (request.get_json(silent=True) or {}).get("note") if request.method == "PUT" else None
    if request.method == "PUT" and (not isinstance(text, str) or not 1 <= len(text) <= 500):
        return bank.error(400, "bad_note", "A note is 1 to 500 characters.")
    problem, rows = schedule(loan)
    if problem:
        return problem
    if due not in {r["dueDate"] for r in rows}:
        return bank.error(404, "instalment_not_found", f"Loan {loan} has no instalment due {due}.")
    if request.method == "DELETE":
        if not store.delete(loan, due):
            return bank.error(404, "note_not_found", f"The instalment due {due} has no note.")
        return "", 204
    store.put(loan, due, text)
    return jsonify(loanReference=loan, dueDate=due, note=text)
