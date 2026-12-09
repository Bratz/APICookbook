"""Save the blocks on an account to blocks.csv: python blocks_sheet.py [ACCOUNT_REFERENCE]

openpyxl is not installed in the sandbox, so this writes a CSV file, which any spreadsheet opens.
"""

import csv
import os
import sys

import requests

BANK = "https://demoapps.tcsbancs.com/Core"
HEADERS = {"entity": "GPRDTTSTOU", "userId": "1", "languageCode": "1", "Accept": "application/json",
           "Accesstoken": os.environ.get("BANCS_ACCESS_TOKEN", "")}
DEFAULT_ACCOUNT = "101000000101814"


def rows_in(data):
    """The longest list of objects in the bank's answer: its blocks, whatever the key is called."""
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
    account = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_ACCOUNT
    response = requests.get(f"{BANK}/accountManagement/account/blockList/{account}", headers=HEADERS,
                            params={"pageNum": "1", "pageSize": "200"}, timeout=60)
    if not response.ok:
        print(f"No account {account} (bank answered {response.status_code}).", file=sys.stderr)
        return 1
    with open("blocks.csv", "w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(["amount", "reason"])
        for row in rows_in(response.json()):
            writer.writerow([pick(row, "amount", "amt"), pick(row, "reason", "remark")])
    print("blocks.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
