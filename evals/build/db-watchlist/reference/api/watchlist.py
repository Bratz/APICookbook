"""The watchlist routes: check the input, ask the bank about the account, keep the entries with store."""

from flask import Blueprint, jsonify, request

import bank
import store

watchlist = Blueprint("watchlist", __name__)


def note_from(body):
    note = body.get("note") if isinstance(body, dict) else None
    if not isinstance(note, str) or not 1 <= len(note) <= 200:
        return None
    return note


@watchlist.post("/api/watchlist")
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
    if not store.add(reference, note):
        return bank.error(409, "already_watched", f"Account {reference} is already on the watchlist.")
    return jsonify(accountReference=reference, note=note), 201


@watchlist.get("/api/watchlist")
def entries():
    paging, problem = bank.page(request.args)
    if problem:
        return problem
    limit, offset = paging
    out = []
    for reference, note in store.listed(limit, offset):
        status, body = bank.get(f"/accountManagement/account/balanceDetails/{reference}")
        amount = body["accountBalanceDetails"]["balance"]["amount"] if status == 200 else {}
        out.append({"accountReference": reference, "note": note,
                    "availableBalance": bank.money(amount["accountBalance"]) if amount else None,
                    "currency": amount.get("balanceAmountCurrency")})
    return jsonify(entries=out, limit=limit, offset=offset)


@watchlist.patch("/api/watchlist/<reference>")
def change(reference: str):
    note = note_from(request.get_json(silent=True))
    if note is None:
        return bank.error(400, "bad_note", "A note is 1 to 200 characters.")
    if not store.change(reference, note):
        return bank.error(404, "not_watched", f"Account {reference} is not on the watchlist.")
    return jsonify(accountReference=reference, note=note)


@watchlist.delete("/api/watchlist/<reference>")
def remove(reference: str):
    if not store.remove(reference):
        return bank.error(404, "not_watched", f"Account {reference} is not on the watchlist.")
    return "", 204
