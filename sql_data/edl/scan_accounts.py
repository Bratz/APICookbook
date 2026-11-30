"""Local only. Finds customers that have accounts, and writes them to customer_ids.txt for load_edl.py.

    python sql_data/edl/scan_accounts.py --max-calls 300

GET calls only, through the same cache as the load job, so the load does not repeat a scan call.
1. Account references named in the saved statements (the other side of a transfer) are looked up:
   each one gives a customer that surely has an account.
2. Then the bank's customer lists are scanned, spread evenly, one account-list call for each customer.
"""
import argparse
import json
import re
from pathlib import Path

from load_edl import CACHE, KNOWN_CUSTOMER, PAGE, Bank

HERE = Path(__file__).parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-calls", type=int, default=300)
    args = parser.parse_args()
    bank = Bank(refresh=False, max_calls=10**9)  # the limit is kept here, so that the run ends in order
    found: dict[int, int] = {}

    def left() -> int:
        return args.max_calls - bank.calls

    # 1. Account references in the statements that are already saved.
    own = {f.stem[5:].split("_p")[0] for f in CACHE.glob("stmt_*.json")}
    refs = set()
    for file in CACHE.glob("stmt_*.json"):
        for line in json.loads(file.read_text(encoding="utf-8")).get("casaBalanceStatement") or []:
            refs |= set(re.findall(r"\b\d{15}\b", f"{line.get('description')} {line.get('reconciliationReferenceId')}"))
    for ref in sorted(refs - own):
        if left() <= 0:
            break
        data = bank.get(f"acctref_{ref}", "/accountManagement/account/list", {"AccountReference": ref, "pageNum": "1", "pageSize": "50"})
        for account in data.get("customerAccountList") or []:
            if account.get("customerReference") is not None:
                found[int(account["customerReference"])] = found.get(int(account["customerReference"]), 0) + 1
    print(f"account references in the statements: {len(refs - own)}, customers found from them: {len(found)}, calls: {bank.calls}")

    # 2. The customer lists: all pages (a few calls), then an even spread over the ids not tried yet.
    listed = []
    for category in (1, 2):
        path = f"/customerManagement/customer/list/{category}"
        first = bank.get(f"custlist{category}_p1", path, {"pageNum": "1", "pageSize": str(PAGE)})
        pages = [first] + [bank.get(f"custlist{category}_p{n}", path, {"pageNum": str(n), "pageSize": str(PAGE)})
                           for n in range(2, int(first.get("noOfPages") or 1) + 1)]
        listed += [c["customerId"] for page in pages for c in page.get("customer") or []]
    tried = {int(f.stem[6:].split("_p")[0]) for f in CACHE.glob("accts_*.json")}
    # The first 500 ids of the list are internal users (branch managers, tellers): left out.
    todo = sorted(set(listed) - tried - set(found) - set(sorted(listed)[:500]))
    step = max(len(todo) // max(left(), 1), 1)
    for customer in todo[::step]:
        if left() <= 0:
            break
        accounts = bank.pages(f"accts_{customer}", "/accountManagement/account/list", {"CustomerID": str(customer), "BalanceRequired": "1"}, "customerAccountList")
        if accounts:
            found[customer] = len(accounts)
    # Customers that an earlier load already found with accounts.
    for file in CACHE.glob("accts_*_p1.json"):
        accounts = json.loads(file.read_text(encoding="utf-8")).get("customerAccountList") or []
        if accounts:
            found.setdefault(int(file.stem[6:].split("_p")[0]), len(accounts))
    found.pop(KNOWN_CUSTOMER, None)  # the load job always adds it
    (HERE / "customer_ids.txt").write_text(" ".join(str(c) for c in sorted(found)), encoding="utf-8")
    print(f"listed customers: {len(set(listed))}, not tried before: {len(todo)}, calls made: {bank.calls}")
    print(f"customers with accounts: {len(found)}, accounts counted: {sum(found.values())}")


if __name__ == "__main__":
    main()
