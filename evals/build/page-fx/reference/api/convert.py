"""The converter routes: the currencies the page offers, and a conversion at the bank's rate."""

from decimal import Decimal, InvalidOperation

from flask import Blueprint, jsonify, request

import bank

convert = Blueprint("convert", __name__)
CURRENCIES = ["USD", "EUR", "GBP", "INR", "MXN"]


@convert.get("/api/currencies")
def currencies():
    return jsonify(currencies=CURRENCIES)


@convert.get("/api/convert")
def converted():
    source, target = request.args.get("from", "").upper(), request.args.get("to", "").upper()
    try:
        amount = Decimal(request.args.get("amount", ""))
    except InvalidOperation:
        amount = Decimal(0)
    if not amount.is_finite() or amount <= 0:
        return bank.error(400, "bad_amount", "The amount must be a positive number.")
    if not (len(source) == 3 and source.isalpha() and len(target) == 3 and target.isalpha()):
        return bank.error(400, "bad_currency", "A currency is a three-letter code such as USD.")
    status, body = bank.get("/marketInformation/directory/exchangeRate", BroughtCurrency=source,
                            SoldCurrency=target, BroughtAmount=str(amount))
    rate = ((body or {}).get("exchangeRate") or {}).get("targetAmount")
    if status != 200 or rate is None:
        return bank.error(404, "no_rate", f"The bank has no rate from {source} to {target}.")
    return jsonify(**{"from": source, "to": target, "amount": str(amount), "converted": bank.money(rate)})
