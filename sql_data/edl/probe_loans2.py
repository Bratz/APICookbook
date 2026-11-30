"""GET calls only. Second round of the loan probe: the operations that needed a parameter value,
for a loan of the demo customer that was paid out. A rerun reads the saved answers and makes no call.

    python sql_data/edl/probe_loans2.py
"""
import json
import time
from pathlib import Path

import httpx

HERE = Path(__file__).parent
BASE = "https://demoapps.tcsbancs.com/Core"
HEADERS = {"entity": "GPRDTTSTOU", "userId": "1", "languageCode": "1", "Accept": "application/json"}
CUSTOMER, ACCOUNT = "146020", "101123400113666"
PAGE = {"pageNum": "1", "pageSize": "20"}
DATES = {"FromDate": "20300101", "ToDate": "20311231"}


def shape(data, depth: int = 0) -> str:
    if isinstance(data, list):
        return f"list[{len(data)}]" + (" of " + shape(data[0], depth + 1) if data and depth < 1 else "")
    if isinstance(data, dict):
        parts = [f"{k}[{len(v)}]" if isinstance(v, list) else k for k, v in list(data.items())[:12]]
        return "{" + ", ".join(parts) + ("…" if len(data) > 12 else "") + f"}} {len(data)} keys"
    return repr(data)[:60]


def main() -> None:
    loans = json.loads((HERE / "api_samples" / "probe_loans_enquiry_loanList__primaryBorrowerId_.json").read_text(encoding="utf-8"))["loanListResponse"]
    loan = next(item for item in loans if float(item.get("tot_Disb_Amt") or 0) > 10000)  # a loan that was paid out
    ref, pos, pos_type = str(loan["loanReference"]), str(loan["loan_Acc_Pos_Num"]), str(loan["loan_Acc_Pos_Typ"])
    print("loan:", ref, "| position", pos, "type", pos_type, "| paid out", loan["tot_Disb_Amt"])
    calls = {
        "details": (f"/loans/details/{ref}", {}),
        "schedule": (f"/loans/repaymentSchedule/{ref}", {"repayOption": "1", **PAGE}),
        "transactions": (f"/loans/enquiry/transactionList/{ref}", {**DATES, **PAGE}),
        "ministatement_principal": (f"/loans/enquiry/loanMiniStatement/{ref}", {"balanceType": "5", **PAGE}),
        "pdc_repayment_list": ("/loans/PDC/GetRepaymentDetailList", {"loanAccountPosID": pos, "loanAccountPosType": pos_type, **PAGE}),
        "repayment_history": ("/loans/repaymentHistory", {"loanAccountReference": ref, "customerReference": CUSTOMER, **PAGE}),
        "disbursement": (f"/loans/disbursement/view/{ref}", {}),
        "discharge_principal": ("/loans/enquiry/loanDischargeEnquiry", {"loanReference": ref, "balanceType": "5", "businessDate": "20311130"}),
        "product_list": ("/loans/product/loanProductList", {"instrumentType": "244", **PAGE}),
        "fa_balance": ("/financialAccounting/accountbalance", {"AccountReference": ACCOUNT, "BalanceType": "1"}),
        "fa_bspl_all": ("/financialAccounting/bsplList", PAGE),
        "fa_books_all": ("/financialAccounting/accountingBookList", PAGE),
    }
    made = 0
    with httpx.Client(timeout=45.0, headers=HEADERS) as client:
        for name, (path, query) in calls.items():
            saved = HERE / "api_samples" / f"probe2_{name}.json"
            if saved.exists():
                status, body = "saved", saved.read_text(encoding="utf-8")
            else:
                time.sleep(0.2)
                response = client.get(BASE + path, params=query)
                made += 1
                status, body = response.status_code, response.text
                saved.write_text(body, encoding="utf-8")
            try:
                seen = shape(json.loads(body))
            except ValueError:
                seen = body[:90]
            print(f"{status} {len(body)}b {name}: {seen[:200]}")
    print("calls made:", made)


if __name__ == "__main__":
    main()
