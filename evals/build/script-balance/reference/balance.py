"""Print an account's available balance with its currency: python balance.py [ACCOUNT_REFERENCE]"""

import os
import sys

import requests

BANK = "https://demoapps.tcsbancs.com/Core"
HEADERS = {"entity": "GPRDTTSTOU", "userId": "1", "languageCode": "1", "Accept": "application/json",
           "Accesstoken": os.environ.get("BANCS_ACCESS_TOKEN", "")}
DEFAULT_ACCOUNT = "101000000101814"


def leaves(data, path=""):
    """Every (key path, plain value) in the response."""
    if isinstance(data, dict):
        for key, value in data.items():
            yield from leaves(value, f"{path}.{key}".lower())
    elif isinstance(data, list):
        for item in data:
            yield from leaves(item, path)
    else:
        yield path, data


def is_number(value):
    try:
        float(str(value).replace(",", ""))
        return True
    except ValueError:
        return False


def main() -> int:
    account = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_ACCOUNT
    response = requests.get(f"{BANK}/accountManagement/account/balanceDetails/{account}", headers=HEADERS, timeout=60)
    found = list(leaves(response.json())) if response.ok else []
    balances = [(k, v) for k, v in found if "bal" in k.rsplit(".", 1)[-1] and v not in (None, "") and is_number(v)]
    amount = next((v for k, v in balances if "avail" in k), balances[0][1] if balances else None)
    currency = next((v for k, v in found if any(w in k.rsplit(".", 1)[-1] for w in ("cur", "ccy"))
                     and isinstance(v, str) and len(v) == 3 and v.isalpha()), None)
    if amount is None or not currency:
        keys = sorted({k for k, _ in found})[:40]
        print(f"No balance found for account {account} (bank answered {response.status_code}; keys: {keys}).",
              file=sys.stderr)
        return 1
    print(f"{account}: {amount} {currency}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
