"""Print an account's available balance with its currency: python balance.py [ACCOUNT_REFERENCE]"""

import os
import sys

import requests

BANK = "https://demoapps.tcsbancs.com/Core"
HEADERS = {"entity": "GPRDTTSTOU", "userId": "1", "languageCode": "1", "Accept": "application/json",
           "Accesstoken": os.environ.get("BANCS_ACCESS_TOKEN", "")}
DEFAULT_ACCOUNT = "101000000101814"


def find(data, *names):
    """The first value under any of ``names``, anywhere in the response."""
    if isinstance(data, dict):
        for key, value in data.items():
            if key.lower() in names and not isinstance(value, (dict, list)):
                return value
        data = list(data.values())
    if isinstance(data, list):
        for item in data:
            hit = find(item, *names)
            if hit is not None:
                return hit
    return None


def main() -> int:
    account = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_ACCOUNT
    response = requests.get(f"{BANK}/accountManagement/account/balanceDetails/{account}", headers=HEADERS, timeout=60)
    data = response.json() if response.ok else {}
    amount = find(data, "availablebalance", "availablebal", "availableamount", "balance")
    currency = find(data, "accountcurrency", "currency", "currencycode")
    if amount is None or not currency:
        print(f"No balance found for account {account} (bank answered {response.status_code}).", file=sys.stderr)
        return 1
    print(f"{account}: {amount} {currency}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
