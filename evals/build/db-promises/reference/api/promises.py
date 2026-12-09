"""The promise routes: check the input, ask the bank about the loan, keep the data with store."""

import re
from datetime import date
from decimal import Decimal

from flask import Blueprint, jsonify, request

import bank
import store

promises = Blueprint("promises", __name__)
AMOUNT = re.compile(r"^\d+(\.\d{1,2})?$")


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


@promises.post("/api/loans/<loan>/promises")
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
    return jsonify(store.create(loan, fields["amount"], fields["dueDate"])), 201


@promises.get("/api/loans/<loan>/promises")
def listed(loan: str):
    paging, problem = bank.page(request.args)
    if problem:
        return problem
    limit, offset = paging
    return jsonify(promises=store.listed(loan, limit, offset), limit=limit, offset=offset)


@promises.patch("/api/promises/<int:pid>")
def change(pid: int):
    fields, problem = check(request.get_json(silent=True) or {}, partial=True)
    if problem:
        return problem
    changed = store.change(pid, fields)
    if changed is None:
        return bank.error(404, "promise_not_found", f"There is no promise {pid}.")
    return jsonify(changed)


@promises.delete("/api/promises/<int:pid>")
def delete(pid: int):
    if not store.delete(pid):
        return bank.error(404, "promise_not_found", f"There is no promise {pid}.")
    return "", 204


@promises.get("/api/promises/<int:pid>/history")
def history(pid: int):
    rows = store.history(pid)
    if not rows:
        return bank.error(404, "promise_not_found", f"There is no promise {pid}.")
    return jsonify(history=rows)
