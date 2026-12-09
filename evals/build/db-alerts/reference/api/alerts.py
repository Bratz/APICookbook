"""The alert routes: check the input, ask the bank for balances, keep the alerts with store.

A fired alert marked seen stays quiet until the balance goes back above its threshold and falls below
it again (the visitor's rule): a check that finds the balance at or above the threshold re-arms it.
"""

import re
from decimal import Decimal

from flask import Blueprint, jsonify, request

import bank
import store

alerts = Blueprint("alerts", __name__)
AMOUNT = re.compile(r"^\d+(\.\d{1,2})?$")


def threshold_from(body):
    value = str((body or {}).get("threshold", ""))
    return value if AMOUNT.match(value) else None


def balance(reference: str):
    """(status, available balance as Decimal, currency) from the bank."""
    status, body = bank.get(f"/accountManagement/account/balanceDetails/{reference}")
    if status != 200:
        return status, None, None
    amount = body["accountBalanceDetails"]["balance"]["amount"]
    return status, Decimal(str(amount["accountBalance"])), amount["balanceAmountCurrency"]


def firing(alert: dict):
    """(fires now, the balance, the currency) for one alert."""
    status, available, currency = balance(alert["accountReference"])
    return status == 200 and available < Decimal(alert["threshold"]), available, currency


@alerts.post("/api/alerts")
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
    aid = store.create(reference, threshold)
    return jsonify(id=aid, accountReference=reference, threshold=threshold, seen=False), 201


@alerts.get("/api/alerts")
def listed():
    paging, problem = bank.page(request.args)
    if problem:
        return problem
    limit, offset = paging
    return jsonify(alerts=store.listed(limit, offset), limit=limit, offset=offset)


@alerts.patch("/api/alerts/<int:aid>")
def change(aid: int):
    threshold = threshold_from(request.get_json(silent=True))
    if threshold is None:
        return bank.error(400, "bad_threshold", 'A threshold is a number of 0 or more, such as "500.00".')
    changed = store.change(aid, threshold)
    if changed is None:
        return bank.error(404, "alert_not_found", f"There is no alert {aid}.")
    return jsonify(changed)


@alerts.delete("/api/alerts/<int:aid>")
def delete(aid: int):
    if not store.delete(aid):
        return bank.error(404, "alert_not_found", f"There is no alert {aid}.")
    return "", 204


@alerts.get("/api/alerts/check")
def check():
    fired = []
    for alert in store.every():
        fires, available, currency = firing(alert)
        if not fires and alert["seen"] and available is not None:
            store.set_seen(alert["id"], False)  # back above: re-arm
        if fires and not alert["seen"]:
            fired.append({"id": alert["id"], "accountReference": alert["accountReference"],
                          "threshold": alert["threshold"], "availableBalance": bank.money(available),
                          "currency": currency})
    return jsonify(fired=fired)


@alerts.post("/api/alerts/<int:aid>/seen")
def seen(aid: int):
    alert = store.one(aid)
    if alert is None:
        return bank.error(404, "alert_not_found", f"There is no alert {aid}.")
    if not firing(alert)[0]:
        return bank.error(409, "not_fired", f"Alert {aid} has not fired.")
    store.set_seen(aid, True)
    return jsonify(store.one(aid))
