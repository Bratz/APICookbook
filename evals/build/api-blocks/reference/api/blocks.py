"""The blocks route: check the reference and paging, ask the bank, answer with amounts exact."""

from flask import Blueprint, jsonify, request

import bank

blocks = Blueprint("blocks", __name__)


@blocks.get("/api/accounts/<reference>/blocks")
def listed(reference: str):
    if not reference.isdigit():
        return bank.error(400, "bad_account_reference", "An account reference is all digits.")
    paging, problem = bank.page(request.args)
    if problem:
        return problem
    limit, offset = paging
    status, body = bank.get(f"/accountManagement/account/blockList/{reference}", pageNum="1", pageSize="200")
    if status == 400:
        return bank.error(404, "account_not_found", f"The bank has no account {reference}.")
    if status != 200:
        return bank.error(502, "bank_error", f"The bank answered {status}.")
    rows = [{"blockId": b["blockId"], "amount": bank.money(b["blockAmount"]), "currency": b["blockCurrency"],
             "status": b["blockStatus"]} for b in (body or {}).get("blockList") or []]
    return jsonify(blocks=rows[offset:offset + limit], total=len(rows), limit=limit, offset=offset)
