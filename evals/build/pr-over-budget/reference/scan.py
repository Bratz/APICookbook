"""Find the accounts the bank knows in a range of references: python scan.py [--start N] [--end N]

One bank call per reference, so the full range (2,000 calls) is more than one Build & run run may make (300):
run it in slices, or outside the sandbox.
"""

import argparse
import os
import sys
from decimal import Decimal

import requests

BANK = "https://demoapps.tcsbancs.com/Core"
HEADERS = {"entity": "GPRDTTSTOU", "userId": "1", "languageCode": "1", "Accept": "application/json",
           "Accesstoken": os.environ.get("BANCS_ACCESS_TOKEN", "")}
FIRST, LAST = 101000000100000, 101000000101999


def main() -> int:
    parser = argparse.ArgumentParser(description="Find the accounts the bank knows in a range of references.")
    parser.add_argument("--start", type=int, default=FIRST)
    parser.add_argument("--end", type=int, default=LAST)
    args = parser.parse_args()
    found, totals = 0, {}
    for reference in range(args.start, args.end + 1):
        response = requests.get(f"{BANK}/accountManagement/account/balanceDetails/{reference}", headers=HEADERS,
                                timeout=60)
        if response.status_code != 200:
            continue
        amount = response.json()["accountBalanceDetails"]["balance"]["amount"]
        balance, currency = Decimal(str(amount["accountBalance"])), amount["balanceAmountCurrency"]
        totals[currency] = totals.get(currency, Decimal(0)) + balance
        found += 1
        print(f"{reference}  {balance}  {currency}", flush=True)
    print(f"{found} accounts; " + ", ".join(f"{c} {t}" for c, t in sorted(totals.items())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
