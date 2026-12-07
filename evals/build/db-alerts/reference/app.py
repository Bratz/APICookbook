"""Balance alerts kept in SQLite: python app.py (port 8000).

A fired alert marked seen stays quiet until the balance goes back above its threshold and falls below
it again (the visitor's rule): a check that finds the balance at or above the threshold re-arms it.
"""

import os
import re
import sqlite3
from datetime import datetime, timezone
from decimal import Decimal

from flask import Flask, jsonify, request

import bank

app = Flask(__name__)
DB = os.environ.get("ALERTS_DB", "alerts.db")
AMOUNT = re.compile(r"^\d+(\.\d{1,2})?$")
SCHEMA = """CREATE TABLE IF NOT EXISTS alert (
  id INTEGER PRIMARY KEY,
  account_reference TEXT NOT NULL,
  threshold TEXT NOT NULL CHECK (CAST(threshold AS REAL) >= 0),
  seen INTEGER NOT NULL DEFAULT 0 CHECK (seen IN (0, 1)),
  created_at TEXT NOT NULL
)"""


def db() -> sqlite3.Connection:
    connection = sqlite3.connect(DB)
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute(SCHEMA)
    return connection


def threshold_from(body):
    value = str((body or {}).get("threshold", ""))
    return value if AMOUNT.match(value) else None


def as_json(row) -> dict:
    return {"id": row[0], "accountReference": row[1], "threshold": row[2], "seen": bool(row[3])}


def balance(reference: str):
    """(status, available balance as Decimal, currency) from the bank."""
    status, body = bank.get(f"/accountManagement/account/balanceDetails/{reference}")
    if status != 200:
        return status, None, None
    amount = body["accountBalanceDetails"]["balance"]["amount"]
    return status, Decimal(str(amount["accountBalance"])), amount["balanceAmountCurrency"]


@app.post("/api/alerts")
def create():
    body = request.get_json(silent=True) or {}
    reference, threshold = str(body.get("accountReference") or ""), threshold_from(body)
    if not reference.isdigit():
        return bank.error(400, "bad_account_reference", "accountReference is all digits.")
    if threshold is None:
        return bank.error(400, "bad_threshold", 'A threshold is a number of 0 or more, such as "500.00".')
    status, _, _ = balance(reference)
    if status == 400:
        return bank.error(404, "account_not_found", f"The bank has no account {reference}.")
    if status != 200:
        return bank.error(502, "bank_error", f"The bank answered {status}.")
    with db() as connection:
        aid = connection.execute("INSERT INTO alert (account_reference, threshold, created_at) VALUES (?, ?, ?)",
                                 (reference, threshold, datetime.now(timezone.utc).isoformat())).lastrowid
    return jsonify(id=aid, accountReference=reference, threshold=threshold, seen=False), 201


@app.get("/api/alerts")
def listed():
    paging, problem = bank.page(request.args)
    if problem:
        return problem
    limit, offset = paging
    with db() as connection:
        rows = connection.execute("SELECT id, account_reference, threshold, seen FROM alert ORDER BY id LIMIT ? OFFSET ?",
                                  (limit, offset)).fetchall()
    return jsonify(alerts=[as_json(r) for r in rows], limit=limit, offset=offset)


def one(connection, aid: int):
    return connection.execute("SELECT id, account_reference, threshold, seen FROM alert WHERE id = ?", (aid,)).fetchone()


@app.patch("/api/alerts/<int:aid>")
def change(aid: int):
    threshold = threshold_from(request.get_json(silent=True))
    if threshold is None:
        return bank.error(400, "bad_threshold", 'A threshold is a number of 0 or more, such as "500.00".')
    with db() as connection:
        if one(connection, aid) is None:
            return bank.error(404, "alert_not_found", f"There is no alert {aid}.")
        connection.execute("UPDATE alert SET threshold = ? WHERE id = ?", (threshold, aid))
        return jsonify(as_json(one(connection, aid)))


@app.delete("/api/alerts/<int:aid>")
def delete(aid: int):
    with db() as connection:
        if not connection.execute("DELETE FROM alert WHERE id = ?", (aid,)).rowcount:
            return bank.error(404, "alert_not_found", f"There is no alert {aid}.")
    return "", 204


def firing(row):
    """(fires now, the balance, the currency) for one alert row."""
    status, available, currency = balance(row[1])
    return status == 200 and available < Decimal(row[2]), available, currency


@app.get("/api/alerts/check")
def check():
    fired = []
    with db() as connection:
        for row in connection.execute("SELECT id, account_reference, threshold, seen FROM alert ORDER BY id").fetchall():
            fires, available, currency = firing(row)
            if not fires and row[3] and available is not None:
                connection.execute("UPDATE alert SET seen = 0 WHERE id = ?", (row[0],))  # back above: re-arm
            if fires and not row[3]:
                fired.append({"id": row[0], "accountReference": row[1], "threshold": row[2],
                              "availableBalance": bank.money(available), "currency": currency})
    return jsonify(fired=fired)


@app.post("/api/alerts/<int:aid>/seen")
def seen(aid: int):
    with db() as connection:
        row = one(connection, aid)
        if row is None:
            return bank.error(404, "alert_not_found", f"There is no alert {aid}.")
        if not firing(row)[0]:
            return bank.error(409, "not_fired", f"Alert {aid} has not fired.")
        connection.execute("UPDATE alert SET seen = 1 WHERE id = ?", (aid,))
        return jsonify(as_json(one(connection, aid)))


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8000)
