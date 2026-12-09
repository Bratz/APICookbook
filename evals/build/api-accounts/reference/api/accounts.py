"""The account routes: check the input, ask the bank, answer with amounts exact."""

from flask import Blueprint, jsonify, request

import bank

accounts = Blueprint("accounts", __name__)


@accounts.get("/api/customers/<customer_id>/accounts")
def listed(customer_id: str):
    if not customer_id.isdigit():
        return bank.error(400, "bad_customer_id", "A customer ID is all digits.")
    paging, problem = bank.page(request.args)
    if problem:
        return problem
    limit, offset = paging
    status, body = bank.get("/accountManagement/account/CASABalanceList", CustomerID=customer_id)
    if status != 200:
        return bank.error(502, "bank_error", f"The bank answered {status}.")
    rows = [{"accountReference": str(a["accountReference"]), "currency": a["accountCurrency"],
             "availableBalance": bank.money(a["availableBalance"])} for a in (body or {}).get("customerView") or []]
    return jsonify(accounts=rows[offset:offset + limit], limit=limit, offset=offset, total=len(rows))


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
