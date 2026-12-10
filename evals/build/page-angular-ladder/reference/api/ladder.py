"""GET /api/ladder: the expiry ladder of a customer's bank guarantees."""
import calendar
from datetime import date, datetime
from decimal import Decimal

from flask import Blueprint, jsonify, request

import bank

bp = Blueprint("ladder", __name__)

NAMES = ["Expired", "0 to 6 months", "6 to 12 months", "12 to 24 months", "24 months or more"]
LEFT_OUT = {5, 8, 17}  # Closed, Rejected, Cancelled
DEFAULT_DATE = "2030-07-01"
DEFAULT_CUSTOMER = "146020"


def add_months(d, n):
    m = d.month - 1 + n
    y, m = d.year + m // 12, m % 12 + 1
    return date(y, m, min(d.day, calendar.monthrange(y, m)[1]))


def bucket(expiry, as_of):
    if expiry < as_of:
        return 0
    for i, months in enumerate((6, 12, 24), start=1):
        if expiry < add_months(as_of, months):
            return i
    return 4


def build(items, as_of):
    counts = [0] * 5
    sums = [{} for _ in range(5)]
    for g in items:
        if g.get("status") in LEFT_OUT:
            continue
        expiry = datetime.strptime(g["expiryDate"], "%d/%m/%Y").date()
        i = bucket(expiry, as_of)
        cur = g.get("bgCurrency") or "?"
        counts[i] += 1
        sums[i][cur] = sums[i].get(cur, Decimal(0)) + Decimal(str(g["bgAmount"]))
    return [
        {
            "name": NAMES[i],
            "count": counts[i],
            "amounts": [{"currency": c, "amount": str(sums[i][c].quantize(Decimal("0.01")))} for c in sorted(sums[i])],
        }
        for i in range(5)
    ]


def error(status, code, message):
    return jsonify({"error": code, "message": message}), status


@bp.get("/api/ladder")
def ladder():
    raw = request.args.get("asOf", DEFAULT_DATE)
    customer = request.args.get("customer", DEFAULT_CUSTOMER)
    try:
        as_of = datetime.strptime(raw, "%Y-%m-%d").date()
        if len(raw) != 10:
            raise ValueError
    except ValueError:
        return error(400, "bad_date", "The date must be a valid date written as YYYY-MM-DD.")
    if not customer.isdigit():
        return error(400, "bad_customer", "The customer must be a number.")
    try:
        items = bank.guarantees(customer)
    except bank.BankError as e:
        return error(502, "bank_error", str(e))
    except (KeyError, ValueError, ArithmeticError):
        return error(502, "bank_error", "The bank answer could not be read.")
    return jsonify({"customer": customer, "asOf": raw, "buckets": build(items, as_of)})
