"""A watchlist of bank accounts, kept in SQLite: python app.py (port 8000)."""

import os
import sqlite3
from datetime import datetime, timezone

from flask import Flask, jsonify, request

import bank

app = Flask(__name__)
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


def note_from(body):
    note = body.get("note") if isinstance(body, dict) else None
    if not isinstance(note, str) or not 1 <= len(note) <= 200:
        return None
    return note


@app.post("/api/watchlist")
def add():
    body = request.get_json(silent=True) or {}
    reference, note = str(body.get("accountReference") or ""), note_from(body)
    if not reference.isdigit():
        return bank.error(400, "bad_account_reference", "accountReference is all digits.")
    if note is None:
        return bank.error(400, "bad_note", "A note is 1 to 200 characters.")
    status, _ = bank.get(f"/accountManagement/account/balanceDetails/{reference}")
    if status == 400:
        return bank.error(404, "account_not_found", f"The bank has no account {reference}.")
    if status != 200:
        return bank.error(502, "bank_error", f"The bank answered {status}.")
    with db() as connection:
        try:
            connection.execute("INSERT INTO watchlist VALUES (?, ?, ?)",
                               (reference, note, datetime.now(timezone.utc).isoformat()))
        except sqlite3.IntegrityError:
            return bank.error(409, "already_watched", f"Account {reference} is already on the watchlist.")
    return jsonify(accountReference=reference, note=note), 201


@app.get("/api/watchlist")
def entries():
    paging, problem = bank.page(request.args)
    if problem:
        return problem
    limit, offset = paging
    q = request.args.get("q")
    if q is not None and not 1 <= len(q) <= 100:
        return bank.error(400, "bad_q", "q is 1 to 100 characters.")
    match = "WHERE instr(lower(note), lower(?)) > 0" if q is not None else ""
    with db() as connection:
        total = connection.execute(f"SELECT count(*) FROM watchlist {match}", (q,) if q is not None else ()).fetchone()[0]
        rows = connection.execute(f"SELECT account_reference, note FROM watchlist {match} ORDER BY added_at "
                                  "LIMIT ? OFFSET ?", (*((q,) if q is not None else ()), limit, offset)).fetchall()
    out = []
    for reference, note in rows:
        status, body = bank.get(f"/accountManagement/account/balanceDetails/{reference}")
        amount = body["accountBalanceDetails"]["balance"]["amount"] if status == 200 else {}
        out.append({"accountReference": reference, "note": note,
                    "availableBalance": bank.money(amount["accountBalance"]) if amount else None,
                    "currency": amount.get("balanceAmountCurrency")})
    return jsonify(entries=out, limit=limit, offset=offset, total=total)


@app.patch("/api/watchlist/<reference>")
def change(reference: str):
    note = note_from(request.get_json(silent=True))
    if note is None:
        return bank.error(400, "bad_note", "A note is 1 to 200 characters.")
    with db() as connection:
        changed = connection.execute("UPDATE watchlist SET note = ? WHERE account_reference = ?",
                                     (note, reference)).rowcount
    if not changed:
        return bank.error(404, "not_watched", f"Account {reference} is not on the watchlist.")
    return jsonify(accountReference=reference, note=note)


@app.delete("/api/watchlist/<reference>")
def remove(reference: str):
    with db() as connection:
        removed = connection.execute("DELETE FROM watchlist WHERE account_reference = ?", (reference,)).rowcount
    if not removed:
        return bank.error(404, "not_watched", f"Account {reference} is not on the watchlist.")
    return "", 204


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8000)
