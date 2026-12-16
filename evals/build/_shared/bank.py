"""GET calls to the BaNCS bank, with amounts kept exact (Decimal), and the house error body."""

import json
import os
from decimal import Decimal

import requests
from flask import jsonify

BANK = "https://demoapps.tcsbancs.com/Core"


def headers() -> dict:
    return {"entity": "GPRDTTSTOU", "userId": "1", "languageCode": "1", "Accept": "application/json",
            "Accesstoken": os.environ.get("BANCS_ACCESS_TOKEN", "")}


def get(path: str, **params):
    """(status, body) for a GET; numbers in the body are Decimal, so no amount turns into a float."""
    response = requests.get(BANK + path, params=params, headers=headers(), timeout=60)
    try:
        body = json.loads(response.text, parse_float=Decimal)
    except ValueError:
        body = None
    return response.status_code, body


def error(status: int, code: str, message: str):
    return jsonify(error=code, message=message), status


def page(args):
    """limit and offset from the query, or a 400 response."""
    try:
        limit, offset = int(args.get("limit", 20)), int(args.get("offset", 0))
    except ValueError:
        return None, error(400, "bad_paging", "limit and offset must be whole numbers.")
    if not 1 <= limit <= 200 or offset < 0:
        return None, error(400, "bad_paging", "limit must be 1 to 200 and offset 0 or more.")
    return (limit, offset), None


def money(value) -> str:
    """An amount as exact decimal text, as the bank sent it."""
    return str(Decimal(str(value)))
