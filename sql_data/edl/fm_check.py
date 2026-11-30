"""Offline checks on the saved samples (no network)."""
import json
from collections import Counter
from pathlib import Path
S = Path(__file__).parent / "api_samples"
ld = lambda n: json.loads((S / (n + ".json")).read_text(encoding="utf-8"))
st = ld("casa_statement_2030")["casaBalanceStatement"]
print("statement rows", len(st), "distinct transactionRef", len({r["transactionRef"] for r in st}),
      "distinct (ref,dc,amount)", len({(r["transactionRef"], r["debitCreditFlag"], r["amount"]) for r in st}))
print("statement always-null fields", [k for k in st[0] if all(r[k] in (None, "") for r in st)])
print("recon ids", Counter(r["reconciliationReferenceId"] for r in st))
h = ld("txn_history")["transactionHistory"]
print("history always-null", [k for k in h[0] if all(r[k] in (None, "") for r in h)])
sc = ld("syscodes_accstat")["data"]
print("accstat list: languages", Counter(r["languageCode"] for r in sc), "codeIds", Counter(r["codeId"] for r in sc), "valueTypes", Counter(r["codeValueType"] for r in sc))
bn = ld("syscodes_byname")["systemCodeDetails"]
print("accstat byname: languages", Counter(r["languageCode"] for r in bn), "n", len(bn))
al = ld("account_list")["customerAccountList"]; bl = ld("balance_list")["accountBalanceList"]
print("account list", len(al), "balance list", len(bl), "only in list", sorted({a["accountReference"] for a in al} - {b["accountReference"] for b in bl}))
print("list always-null", [k for k in al[0] if all(r[k] in (None, "") for r in al)])
print("ballist always-null", [k for k in bl[0] if all(r[k] in (None, "") for r in bl)])
print("list statuses", Counter((a["status"], a["statusDescription"], a["accountType"], a["accountEntityType"]) for a in al))
print("bal instrumentType/accountType", Counter((b["instrumentType"], b["accountType"], b["productType"]) for b in bl))
for n in ("customer_list_1_p500", "customer_list_2"):
    c = ld(n)["customer"]; print(n, "status", Counter(r["status"] for r in c).most_common(6))
print("sysall first codes", [(r["codeId"], r["codeName"], r["languageCode"]) for r in ld("syscodes_all")["data"]][:10])
