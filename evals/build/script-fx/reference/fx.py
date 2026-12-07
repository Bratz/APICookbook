"""Convert an amount at the bank's exchange rate: python fx.py FROM TO AMOUNT"""

import json
import os
import sys
from decimal import Decimal, InvalidOperation

import requests

BANK = "https://demoapps.tcsbancs.com/Core"
HEADERS = {"entity": "GPRDTTSTOU", "userId": "1", "languageCode": "1", "Accept": "application/json",
           "Accesstoken": os.environ.get("BANCS_ACCESS_TOKEN", "")}


def find(data, *words):
    """The first plain value whose key contains one of ``words``, anywhere in the response."""
    if isinstance(data, dict):
        for key, value in data.items():
            if any(w in key.lower() for w in words) and not isinstance(value, (dict, list)) and value not in (None, ""):
                return value
        data = list(data.values())
    if isinstance(data, list):
        for item in data:
            hit = find(item, *words)
            if hit is not None:
                return hit
    return None


def main() -> int:
    source, target, amount = (sys.argv[1:4] + ["USD", "EUR", "100"][len(sys.argv[1:4]):])[:3]
    try:
        amount_d = Decimal(amount)
    except InvalidOperation:
        print(f"Not an amount: {amount}", file=sys.stderr)
        return 1
    response = requests.get(f"{BANK}/marketInformation/directory/exchangeRate", headers=HEADERS, timeout=60,
                            params={"BroughtCurrency": source, "SoldCurrency": target, "BroughtAmount": amount})
    data = json.loads(response.text, parse_float=Decimal) if response.ok else {}
    rate = find(data, "rate")
    if rate is None:
        print(f"No rate from {source} to {target} (bank answered {response.status_code}).", file=sys.stderr)
        return 1
    print(f"1 {source} = {rate} {target}; {amount_d:,} {source} = {(amount_d * Decimal(str(rate))):,.2f} {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
