"""Local only. GET calls to the BaNCS demo bank for the field map. Never anything but GET.

    python sql_data/edl/api_get.py            # runs the calls listed in CALLS and saves each answer

The paths are in this file, not on the command line: Git Bash rewrites an argument that starts
with "/" into a Windows path.
"""
import json
import sys
from pathlib import Path

import httpx

HERE = Path(__file__).parent
BASE = "https://demoapps.tcsbancs.com/Core"
HEADERS = {"entity": "GPRDTTSTOU", "userId": "1", "languageCode": "1", "Accept": "application/json"}
CUSTOMER, ACCOUNT = "146020", "101123400113666"

# name -> (path, query parameters)
CALLS = {
    "account_details": (f"/accountManagement/account/details/{ACCOUNT}", {}),
    "account_balance": (f"/accountManagement/account/balanceDetails/{ACCOUNT}", {}),
    "account_list": ("/accountManagement/account/list", {"CustomerID": CUSTOMER, "BalanceRequired": "1", "pageNum": "1", "pageSize": "50"}),
    # second round (field map with real data)
    "account_view": ("/accountManagement/account/view", {"accountReference": ACCOUNT}),
    "account_wrapper": (f"/accountManagement/account/accountDetailsWithAddress/{ACCOUNT}", {}),
    "balance_list": ("/accountManagement/account/balanceList", {"CustomerID": CUSTOMER, "pageNum": "1", "pageSize": "50"}),
    "customer_list_1": ("/customerManagement/customer/list/1", {"pageNum": "1", "pageSize": "10"}),
    "customer_list_2": ("/customerManagement/customer/list/2", {"pageNum": "1", "pageSize": "10"}),
    "customer_details": ("/customerManagement/customer/details", {"CustomerID": CUSTOMER}),
    "casa_statement": (f"/accountManagement/account/CASATransactions/{ACCOUNT}",
                       {"balanceType": "1", "fromDate": "20260101", "toDate": "20261130", "pageNum": "1", "pageSize": "20"}),
    "casa_statement_2030": (f"/accountManagement/account/CASATransactions/{ACCOUNT}",
                            {"balanceType": "1", "fromDate": "20300101", "toDate": "20311231", "pageNum": "1", "pageSize": "20"}),
    "account_view_other": ("/accountManagement/account/view", {"accountReference": "101000000114437"}),
    "syscodes_accstat": ("/referenceData/systemcodes/list", {"CodeName": "d_AccStat", "pageNum": "1", "pageSize": "50"}),
    "syscodes_defn": ("/referenceData/systemcodes/definitionList", {"pageNum": "1", "pageSize": "10"}),
    "syscodes_all": ("/referenceData/systemcodes/list", {"pageNum": "1", "pageSize": "10"}),
    "syscodes_byname": ("/referenceData/systemCodes/d_AccStat/details", {}),
    "account_list_all": ("/accountManagement/account/list", {"pageNum": "1", "pageSize": "10"}),
    "account_count": ("/accountManagement/account/accountCount", {}),
    "client_count": ("/customerManagement/customer/clientCount", {}),
    "account_relations": (f"/accountManagement/accountManagement/account/accountRelations/{ACCOUNT}", {}),
    "account_enterprise": ("/accountManagement/account/enterpriseaccountdetails", {"AccountReference": ACCOUNT}),
    "txn_history": (f"/accountManagement/account/transactionHistory/{ACCOUNT}", {"pageNum": "1", "pageSize": "10"}),
    "customer_list_1_p100": ("/customerManagement/customer/list/1", {"pageNum": "1", "pageSize": "100"}),
    "customer_list_1_p500": ("/customerManagement/customer/list/1", {"pageNum": "1", "pageSize": "500"}),
}


def main() -> None:
    out = HERE / "api_samples"
    out.mkdir(exist_ok=True)
    names = sys.argv[1:] or list(CALLS)
    with httpx.Client(timeout=30.0, headers=HEADERS) as client:
        for name in names:
            path, params = CALLS[name]
            response = client.get(BASE + path, params=params)
            body = response.text
            (out / f"{name}.json").write_text(body, encoding="utf-8")
            keys = ""
            try:
                data = response.json()
                keys = ", ".join(list(data)[:12]) if isinstance(data, dict) else f"list of {len(data)}"
            except ValueError:
                keys = body[:120].replace("\n", " ")
            print(f"{name}: HTTP {response.status_code}, {len(body)} bytes | {keys}")
            with (out / "_calls_round2.log").open("a", encoding="utf-8") as log:  # one line for each call made
                log.write(f"{name}\t{path}\t{json.dumps(params)}\t{response.status_code}\t{len(body)}\n")


if __name__ == "__main__":
    main()
