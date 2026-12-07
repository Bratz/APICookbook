"""Save a loan's repayment schedule as CSV: python schedule.py [LOAN_REFERENCE] [--out schedule.csv]"""

import argparse
import csv
import json
import os
import sys
from decimal import Decimal

import requests

BANK = "https://demoapps.tcsbancs.com/Core"
HEADERS = {"entity": "GPRDTTSTOU", "userId": "1", "languageCode": "1", "Accept": "application/json",
           "Accesstoken": os.environ.get("BANCS_ACCESS_TOKEN", "")}
DEFAULT_LOAN = "999000000109598"


def instalments(data):
    """The longest list of dicts in the response: the schedule's rows."""
    found = []

    def walk(node):
        if isinstance(node, list) and node and all(isinstance(x, dict) for x in node):
            found.append(node)
        for child in (node.values() if isinstance(node, dict) else node if isinstance(node, list) else []):
            walk(child)

    walk(data)
    return max(found, key=len) if found else []


def pick(row, *words):
    return next((v for k, v in row.items() if any(w in k.lower() for w in words) and v not in (None, "")), "")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("loan", nargs="?", default=DEFAULT_LOAN)
    parser.add_argument("--out", default="schedule.csv")
    args = parser.parse_args()
    response = requests.get(f"{BANK}/loans/repaymentSchedule/{args.loan}", headers=HEADERS,
                            params={"repayOption": "1", "pageNum": "1", "pageSize": "200"}, timeout=90)
    if not response.ok:
        print(f"No schedule for loan {args.loan} (bank answered {response.status_code}).", file=sys.stderr)
        return 1
    rows = instalments(json.loads(response.text, parse_float=Decimal))  # exact, as the bank sent them
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["due_date", "amount_due"])
        for r in rows:
            writer.writerow([pick(r, "date"), pick(r, "amount", "amt")])
    print(f"Wrote {len(rows)} instalments to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
