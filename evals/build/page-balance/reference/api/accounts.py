"""The balance route: check the reference, ask the bank, answer with the amount exact."""

from flask import Blueprint, jsonify

import bank

accounts = Blueprint("accounts", __name__)


@accounts.get("/api/accounts/<reference>/balance")
def balance(reference: str):
    if not reference.isdigit():
        return bank.error(400, "bad_account_reference", "An account reference is all digits.")
    status, body = bank.get(f"/accountManagement/account/balanceDetails/{reference}")
    if status == 400:
        return bank.error(404, "account_not_found", f"The bank has no account {reference}.")
    if status != 200:
        return bank.error(502, "bank_error", f"The bank answered {status}.")
    amount = body["accountBalanceDetails"]["balance"]["amount"]
    return jsonify(accountReference=reference, currency=amount["balanceAmountCurrency"],
                   availableBalance=bank.money(amount["accountBalance"]))
