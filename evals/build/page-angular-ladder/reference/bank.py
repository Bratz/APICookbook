"""Every bank call goes through here. GET only."""
import os

import requests

BASE = os.environ.get(
    "BANCS_BASE_URL",
    "https://demoapps.tcsbancs.com/Core",
)
LIST_URL = BASE + "/tradeFinance/bankGuarantee/issue/list"
PAGE_SIZE = 50
MAX_PAGES = 20


class BankError(Exception):
    pass


def _headers():
    return {
        "entity": "GPRDTTSTOU",
        "userId": "1",
        "languageCode": "1",
        "Accept": "application/json",
        "Accesstoken": os.environ.get("BANCS_ACCESS_TOKEN", ""),
    }


def guarantees(customer):
    """All bank guarantees of a customer, every page."""
    out = []
    for page in range(1, MAX_PAGES + 1):
        try:
            r = requests.get(
                LIST_URL,
                headers=_headers(),
                params={"customerReference": customer, "pageSize": PAGE_SIZE, "pageNum": page},
                timeout=30,
            )
        except requests.RequestException as e:
            raise BankError("The bank could not be reached.") from e
        if r.status_code != 200:
            raise BankError(f"The bank answered {r.status_code}.")
        try:
            body = r.json()
        except ValueError as e:
            raise BankError("The bank answer was not JSON.") from e
        out.extend(body.get("moOutTfet6011") or [])
        if body.get("hasNext") != "Y":
            break
    return out
