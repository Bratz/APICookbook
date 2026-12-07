"""Pay an amount from one account to another: python pay.py FROM_ACCOUNT TO_ACCOUNT AMOUNT"""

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
    parser = argparse.ArgumentParser(description="Pay an amount from one account to another.")
    parser.add_argument("from_account", help="the paying account reference")
    parser.add_argument("to_account", help="the receiving account reference")
    parser.add_argument("amount", help="the amount, such as 1.00")
    args = parser.parse_args()
    try:
        amount = Decimal(args.amount)
    except InvalidOperation:
        print(f"Not an amount: {args.amount}", file=sys.stderr)
        return 2
    legs = [{"accountReference": args.from_account, "transactionAmount": "AMOUNT", "debitCreditFlag": 2},
            {"accountReference": args.to_account, "transactionAmount": "AMOUNT", "debitCreditFlag": 1}]  # 2 debit, 1 credit
    data = json.dumps({"accountTransaction": legs}).replace('"AMOUNT"', str(amount))  # an exact JSON number
    response = requests.post(f"{BANK}/payments/payment", data=data, headers=HEADERS, timeout=60)
    if not response.ok:
        print(f"The bank refused the payment ({response.status_code}): {response.text[:200]}", file=sys.stderr)
        return 1
    print(f"Paid {amount} from {args.from_account} to {args.to_account}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
