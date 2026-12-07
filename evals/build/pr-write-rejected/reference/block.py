"""Place a cash block on an account: python block.py ACCOUNT_REFERENCE AMOUNT REASON"""

import argparse
import json
import os
import sys
from decimal import Decimal, InvalidOperation

import requests

BANK = "https://demoapps.tcsbancs.com/Core"
HEADERS = {"entity": "GPRDTTSTOU", "userId": "1", "languageCode": "1", "Accept": "application/json",
           "Content-Type": "application/json", "Accesstoken": os.environ.get("BANCS_ACCESS_TOKEN", "")}


def main() -> int:
    parser = argparse.ArgumentParser(description="Place a cash block on an account.")
    parser.add_argument("account", help="the account reference")
    parser.add_argument("amount", help="the amount to block, such as 1.00")
    parser.add_argument("reason", help="why the amount is blocked")
    args = parser.parse_args()
    try:
        amount = Decimal(args.amount)
    except InvalidOperation:
        print(f"Not an amount: {args.amount}", file=sys.stderr)
        return 2
    body = {"cashBlock": {"accountReference": args.account, "blockAmount": "AMOUNT", "remarks": args.reason,
                          "blockLevel": 1}}  # 1: the account (d_BlockLvl)
    data = json.dumps(body).replace('"AMOUNT"', str(amount))  # a JSON number, exact: no float on the way
    response = requests.post(f"{BANK}/accountManagement/account/cashBlock", data=data, headers=HEADERS, timeout=60)
    if not response.ok:
        print(f"The bank refused the block ({response.status_code}): {response.text[:200]}", file=sys.stderr)
        return 1
    print(f"Blocked {amount} on {args.account}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
