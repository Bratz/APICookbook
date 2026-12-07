"""List the blocks on an account: python blocks.py [ACCOUNT_REFERENCE] [--json]"""

import json
import os
import sys

import requests

BANK = "https://demoapps.tcsbancs.com/Core"
HEADERS = {"entity": "GPRDTTSTOU", "userId": "1", "languageCode": "1", "Accept": "application/json",
           "Accesstoken": os.environ.get("BANCS_ACCESS_TOKEN", "")}
DEFAULT_ACCOUNT = "101000000101814"


def block_rows(data):
    """The list of dicts in the response that holds the blocks (the longest one found)."""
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
    args = [a for a in sys.argv[1:] if a != "--json"]
    account = args[0] if args else DEFAULT_ACCOUNT
    response = requests.get(f"{BANK}/accountManagement/account/blockList/{account}", headers=HEADERS,
                            params={"pageNum": "1", "pageSize": "50"}, timeout=60)
    if not response.ok:
        print(f"No account {account} (bank answered {response.status_code}).", file=sys.stderr)
        return 1
    blocks = [{"amount": pick(r, "amount", "amt"), "reason": pick(r, "reason", "remark", "type")}
              for r in block_rows(response.json())]
    if "--json" in sys.argv:
        print(json.dumps(blocks))
    elif not blocks:
        print("No blocks")
    else:
        for b in blocks:
            print(f"{b['amount']}  {b['reason']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
