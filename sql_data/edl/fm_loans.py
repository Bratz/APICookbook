"""Draft field map for the loan views and the BSPL code list (2026-11-30). It writes
field_map_loans.json and field_map_loans_report.md from the drafts in map_loans/, and checks every
source against a real answer of the demo bank saved in api_samples/. It calls nothing.

    python sql_data/edl/fm_loans.py              (from the repo root: the loan set)
    python sql_data/edl/fm_loans.py reference    (the reference lists: banks, branches, products, rates)
    python sql_data/edl/fm_loans.py deposits     (the term deposit views)
    python sql_data/edl/fm_loans.py tf           (trade finance)

For another set the files are map_<set>/, field_map_<set>.json and field_map_<set>_report.md.

map_loans/<VIEW>.json is a model's draft: which field of which answer fills each column, with a
confidence and the questions it raises. The format of a column in the output is the one of
field_map.json: source "<operationId>.<json path>", confidence sure / likely / guess / none,
real_data seen / null / missing. Sources that are not API fields:
  $request.<name>       a parameter of the call (the loan reference, the customer id)
  $invented.row_number  a number the load job makes, because the bank gives no id (a key column)
  $fixed.<n>            the same number for every row (a key column that the bank does not give)
"""
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE.parent.parent / "sql_runtime" / "src")]
from decode.semantics import ossie  # noqa: E402
from decode.semantics.store import SemanticStore  # noqa: E402

SPEC = json.loads((HERE.parent.parent / "api_specs" / "api-docs.json").read_text(encoding="utf-8"))["paths"]
CODES_OP = "QZET0403FtchSysCodes_POSTUsingGET"
# alias -> (path in the spec, saved real answer, calls it costs)
SET = sys.argv[1] if len(sys.argv) > 1 else "loans"
OPS_BY_SET = {"loans": {
    "LIST": ("/loans/enquiry/loanList/{primaryBorrowerId}", "probe_loans_enquiry_loanList__primaryBorrowerId_", "1 for each customer, more if over 500 loans"),
    "BAL": ("/loans/listWithBalance/{primaryBorrowerId}", "probe_loans_listWithBalance__primaryBorrowerId_", "1 for each customer"),
    "DET": ("/loans/details/{loanReference}", "probe2_details", "1 for each loan"),
    "SCH": ("/loans/repaymentSchedule/{loanReference}", "probe2_schedule", "1 for each loan"),
    "TXN": ("/loans/enquiry/transactionList/{loanReference}", "probe2_transactions", "1 for each loan"),
    "HIST": ("/loans/repaymentHistory", "probe2_repayment_history", "1 for each loan"),
    "DISB": ("/loans/disbursement/view/{loanAccountNumber}", "probe2_disbursement", "1 for each loan"),
    "DIS": ("/loans/enquiry/loanDischargeEnquiry", "probe2_discharge_principal", "1 for each loan and balance type"),
    "IB": ("/loans/loan/detailsIB/{loanReference}", "probe3_details_ib", "1 for each loan"),
    "BSPL": ("/financialAccounting/bsplList", "probe2_fa_bspl_all", "7 in all (138 codes)"),
}, "reference": {
    "BANK": ("/bankstructure/bank/list", "probe_bankstructure_bank_list", "1 in all"),
    "OU": ("/bankstructure/operationalUnit/entityList", "probe_bankstructure_operationalUnit_entityList", "1 in all"),
    "PROD": ("/referenceData/product/list", "probe_referenceData_product_list", "1 for each customer that is asked for its products"),
    "PCUR": ("/productSetUp/productCurrency/list", "probe4_prod_currency_inst", "1 for each product"),
    "CINT": ("/productSetUp/instruments/currencyInterest/list", "probe4_prod_curint_inst", "1 for each product"),
    "CDET": ("/productSetUp/instruments/currencyInterestDetails/{interestConditionNumber}", "probe4_prod_curint_details", "the bank refused the one call that was tried"),
    "FX": ("/marketInformation/exchangeRatesAsOnDate", "probe4_fx_all", "1 in all (17 rates)"),
    "RATES": ("/referenceData/directory/interestRates", "probe_referenceData_directory_interestRates", "3 in all (53 rates)"),
    "ACCT": ("/accountManagement/account/accountDetailsWithAddress/{accountReference}", "account_wrapper", "none: already saved for each account"),
    "LOANIB": ("/loans/loan/detailsIB/{loanReference}", "probe3_details_ib", "none: already saved for each loan"),
}, "deposits": {
    "DLIST": ("/deposits/depositList", "probe5_deposits_146020", "1 for each customer"),
    "DDET": ("/deposits/{dealId}", "probe5_dep__dealId_", "1 for each deposit"),
    "DDET2": ("/deposits/{dealId}/details", "probe5_dep__dealId__details", "1 for each deposit"),
    "DMAT": ("/deposits/maturedDeposit/{dealId}", "probe5_dep_maturedDeposit__dealId_", "1 for each deposit"),
    "DEVT": ("/deposits/dealEventList/{dealId}/{dealType}", "probe5_dep_dealEventList__dealId___dealType_", "1 for each deposit"),
    "DSTMT": ("/deposits/deposit/statement/{depositAccountReference}", "probe5_dep_deposit_statement__depositAccountReference_", "1 for each deposit"),
    "DREL": ("/deposits/fetchDepositRelations", "probe5_dep_fetchDepositRelations", "1 for each deposit"),
    "DRD": ("/deposits/{dealPosNum}/{dealPosTyp}", "probe5_dep__dealPosNum___dealPosTyp_", "1 for each deposit"),
}, "tf": {
    "BGL": ("/tradeFinance/bankGuarantee/issue/list", "probe7_tf_bg_list_one", "5 in all (87 guarantees)"),
    "BGB": ("/tradeFinance/bankGuarantee/modify/{bgReferenceExternal}/bgBasicDetails", "probe7_tf_bg_modify_basic", "1 for each guarantee"),
    "BGM": ("/tradeFinance/bankGuarantee/issue/{bgReferenceExternal}/marginDetails", "probe7_tf_bg_marginDetails", "1 for each guarantee"),
    "BGMM": ("/tradeFinance/bankGuarantee/modify/{bgReferenceExternal}/bgMarginDetails", "probe7_tf_bg_modify_margin", "1 for each guarantee"),
    "BGE": ("/tradeFinance/bankGuarantee/{bgReferenceExternal}/bgEventsList", "probe7_tf_bg_events", "1 for each guarantee"),
    "BGH": ("/tradeFinance/bankGuarantee/{bgReferenceExternal}/marginHistory", "probe7_tf_bg_marginHistory", "1 for each guarantee"),
    "ELCL": ("/tradeFinance/exportLetterOfCredit/registration/list", "probe6_tf_exportLetterOfCredit_registration_list", "3 in all (49 letters of credit)"),
    "ELCR": ("/tradeFinance/exportLetterOfCredit/registration/{elcAdvisingReference}", "probe7_tf_elc_registration", "1 for each letter of credit"),
    "ELCD": ("/tradeFinance/exportLetterOfCredit/documentDetails/{elcAdvisingReference}", "probe7_tf_elc_documents", "1 for each letter of credit"),
    "ELCS": ("/tradeFinance/exportLetterOfCredit/shipmentDetails/{elcAdvisingReference}", "probe7_tf_elc_shipment", "1 for each letter of credit"),
    "ELCF": ("/tradeFinance/exportLetterOfCredit/draftDetails/{elcAdvisingreference}", "probe7_tf_elc_draft", "1 for each letter of credit"),
    "ELCC": ("/tradeFinance/exportLetterOfCredit/closure/{elcAdvisingReference}", "probe7_tf_elc_closure", "1 for each letter of credit"),
    "ELCA": ("/tradeFinance/exportLetterOfCredit/amendment/detailedList", "probe7_tf_elc_amend_detailed", "1 for each letter of credit"),
    "ELCE": ("/tradeFinance/{externalReference}/events", "probe7_tf_elc_common_events", "1 for each letter of credit"),
    "EBLL": ("/tradeFinance/exportLetterOfCredit/bills/list", "probe6_tf_exportLetterOfCredit_bills_list", "1 in all (12 bills)"),
    "EBLV": ("/tradeFinance/exportLetterOfCredit/bills/view", "probe7_tf_ebl_view", "1 for each bill"),
    "EBLD": ("/tradeFinance/exportLetterOfCredit/bills/documentList", "probe7_tf_ebl_documents", "1 for each bill"),
    "EBLF": ("/tradeFinance/exportLetterOfCredit/bills/draftView", "probe7_tf_ebl_draft", "1 for each bill"),
    "EBLP": ("/tradeFinance/exportLetterOfCredit/bills/partyView", "probe7_tf_ebl_party", "1 for each bill"),
    "EBLS": ("/tradeFinance/exportLetterOfCredit/bills/shipmentView", "probe7_tf_ebl_shipment", "1 for each bill"),
    "EBLX": ("/tradeFinance/exportLetterOfCredit/bills/discrepancyList", "probe7_tf_ebl_discrepancies", "1 for each bill"),
    "EBLQ": ("/tradeFinance/exportLetterOfCredit/bills/search", "probe7_tf_ebl_search", "1 for each bill"),
    "EBLA": ("/tradeFinance/exportLetterOfCredit/bills/amendment/list", "probe7_tf_ebl_amend_list", "1 in all (8 amendments)"),
    "EBLPL": ("/tradeFinance/exportLetterOfCredit/billPayment/list", "probe6_tf_exportLetterOfCredit_billPayment_list", "1 in all (8 payments)"),
    "EDCL": ("/tradeFinance/exportCollectionBills/list", "probe6_tf_exportCollectionBills_list", "2 in all (39 bills)"),
    "EDCQ": ("/tradeFinance/exportCollectionBills/search", "probe7_tf_edc_search", "1 for each bill"),
    "EDCV": ("/tradeFinance/exportCollectionBills/view", "probe7_tf_edc_view", "1 for each bill"),
    "EDCI": ("/tradeFinance/exportCollectionBills/{billTransactionId}/{eventLegId}", "probe7_tf_edc_by_id", "1 for each bill"),
    "EDCD": ("/tradeFinance/exportCollectionBills/documentList", "probe7_tf_edc_documents", "1 for each bill"),
    "EDCF": ("/tradeFinance/exportCollectionBills/draftView", "probe7_tf_edc_draft", "1 for each bill"),
    "EDCP": ("/tradeFinance/exportCollectionBills/partyView", "probe7_tf_edc_party", "1 for each bill"),
    "EDCS": ("/tradeFinance/exportCollectionBills/shipmentView", "probe7_tf_edc_shipment", "1 for each bill"),
    "EDCA": ("/tradeFinance/exportCollectionBills/amendment/list", "probe7_tf_edc_amend_list", "2 in all (24 amendments)"),
    "EDCE": ("/tradeFinance/{externalReference}/events", "probe7_tf_edc_common_events", "1 for each bill"),
    "EDCPL": ("/tradeFinance/exportCollectionBills/payments/list", "probe6_tf_exportCollectionBills_payments_list", "1 in all (8 payments)"),
    "EDCPV": ("/tradeFinance/exportCollectionBills/payments/view", "probe7_tf_edc_payment", "1 for each payment"),
}}
OPS = OPS_BY_SET[SET]
TITLE = {"loans": "the loan views and the BSPL code list", "reference": "the reference lists: banks, branches, products and rates",
         "deposits": "the term deposit views", "tf": "the trade finance views: bank guarantees, export letters of credit and export collection bills"}[SET]
LEVELS = ("sure", "likely", "guess")
ANSWERS_BY_SET = {"reference": [], "tf": [
    "Key columns with no API field get a number made by the load job: the sequence id of the guarantee history and of the payment credit lines.",
    "A bill payment under a letter of credit: the key is the payment's own id with its type (1115), not the parent letter.",
    "The two amendment lists (bills of letters of credit, collection bills): only the rows of our entity are loaded. They may be plain bills and not real amendments.",
    "Only deals of our entity (GPRDTTSTOU) are loaded. The lists hold deals of other entities too.",
    "The guarantee history is loaded from the event list of a guarantee.",
], "deposits": [
    "The deposit's key is the deal id with its own position type (such as 551), not the account position: the same rule as for loans.",
    "A deposit's transactions go into the movement view, with the deposit's position in the account key columns and the position type built into the movement id.",
    "Settlement details is left out for now: its key allows one row for a deposit, and the bank gives a list.",
], "loans": [
    "The loan's key is the loan id with position type 12, not the account position with type 17.",
    "Key columns with no API field get a number made by the load job: the holder relation id, the interest condition number, the repayment event id, and the repayment id of a schedule line (its instalment number).",
    "Loan contract: the account sub id is always 1.",
    "The loan's account status is the business status.",
    "A loan's transactions go into the movement view, with the loan's position in the account key columns and the position type built into the movement id.",
    "BSPL code list: the key is the BSPL reference. The BSPL code repeats (8 codes in 20 entries), so it goes into its own column.",
    "Loan balances: load it. The loan details for internet banking give the balances as plain fields, so the list of balance parts is not used.",
    "The three views with no source: three more calls were made and found nothing; they stay empty.",
]}
ANSWERS = ANSWERS_BY_SET[SET]


def op_id(alias: str) -> str:
    return SPEC[OPS[alias][0]]["get"]["operationId"]


def expand(source: str) -> str:
    if source.startswith("$"):
        return source
    alias, _, rest = source.partition(".")
    return f"{op_id(alias)}.{rest}"


def real(source: str) -> str | None:
    """seen: the real answer has a value; null: the field is there, with no value; missing: it is not there."""
    if source.startswith("$"):
        return None
    alias, _, rest = source.partition(".")
    values = [json.loads((HERE / "api_samples" / f"{OPS[alias][1]}.json").read_text(encoding="utf-8"))]
    for part in rest.split("."):
        name, step = part.removesuffix("[]"), []
        for value in values:
            if isinstance(value, dict) and name in value:
                step += (value[name] or []) if part.endswith("[]") else [value[name]]
        if not step:
            return "missing"
        values = step
    return "seen" if any(v not in (None, "") for v in values) else "null"


def build() -> dict:
    store = SemanticStore(HERE / "test_store")
    datasets = {d["name"]: d for m in store.models().values() for d in m["datasets"]}
    pairs = {}  # (view, code column) -> value column, from the drafts: the loan views are not published yet
    for model in store.models().values():
        for relation in model.get("relationships", []):
            if ossie.get_ext(relation).get("kind") == "code_pair":
                code_column, value_column = relation["from_columns"]
                pairs[(relation["from"], code_column)] = value_column
    views, problems = {}, []
    for path in sorted((HERE / f"map_{SET}").glob("*.json")):
        name, draft = path.stem, json.loads(path.read_text(encoding="utf-8"))
        dataset = datasets[name]
        names = [f["name"] for f in dataset["fields"]]
        key = list(dataset.get("primary_key", []))
        mapping = draft.get("columns", {})
        problems += [f"{name}.{c}: not a column of the view" for c in mapping if c not in names]
        columns, code_pairs = [], []
        for column in names:
            source, confidence, note = (list(mapping.get(column, [])) + [None, "none", ""])[:3] if column in mapping else (None, "none", "")
            if source and (confidence not in LEVELS or (not source.startswith("$") and source.partition(".")[0] not in OPS)):
                problems.append(f"{name}.{column}: bad source or confidence: {source!r} {confidence!r}")
                source, confidence = None, "none"
            entry = {"column": column, "source": expand(source) if source else None, "confidence": confidence,
                     "note": note or "", "real_data": real(source) if source else None}
            if entry["real_data"] == "missing":
                problems.append(f"{name}.{column}: the source {source} is not in the real answer")
            code_list = (draft.get("code_lists") or {}).get(column)
            if code_list and (name, column) in pairs:
                code_pairs.append({"value_column": pairs[(name, column)], "code_column": column, "system_code_name": code_list})
                entry.update(source=CODES_OP + ".data[].codeId", confidence="likely", real_data=None,
                             note=f"The code id of the list {code_list}, which the API spec names for {pairs[(name, column)]}.")
            elif code_list:
                problems.append(f"{name}.{column}: a code list is named, but the column is not the code column of a pair")
            if column in key:
                entry["primary_key"] = True
            columns.append(entry)
        aliases = sorted({c[0].partition(".")[0] for c in mapping.values() if c and c[0] and not c[0].startswith("$")} & set(OPS))
        weak = [c["column"] for c in columns if c.get("primary_key") and c["confidence"] not in ("sure", "likely")]
        views[name] = {
            "one_row_is": draft.get("one_row_is", ""), "row_from": draft.get("row_from", ""),
            "load": "no" if draft.get("load") == "no" else ("yes" if not weak else "not yet: a key column has no sure or likely source"),
            "why_not": draft.get("why_not", ""),
            "operations": {op_id(a): {"path": OPS[a][0], "calls": OPS[a][2]} for a in aliases},
            "primary_key": key, "code_pairs": code_pairs,
            "counts": dict(Counter(c["confidence"] for c in columns)),
            "key_columns_without_sure_or_likely_source": weak,
            "questions": draft.get("questions", []),
            "columns": columns,
        }
    return {"generated": "2026-11-30", "status": ("draft by a model, with the owner's answers of 2026-11-30" if ANSWERS else "draft by a model: no owner answer yet") + "; no row is loaded from it",
            "evidence": "real GET answers of the demo bank, one of each operation, saved in api_samples/",
            "source_format": "<operationId>.<json path>; $request.x is a parameter of the call; $invented.row_number is made by the load job",
            "owner_answers": ANSWERS, "problems_found_by_the_check": problems, "views": views}


def report(data: dict) -> str:
    lines = [f"# Field map for {TITLE} (draft, 2026-11-30)", "",
             f"The full map is `field_map_{SET}.json`; `fm_loans.py` writes both files from the drafts in `map_{SET}/`. No row is loaded from this map yet.", "",
             "A model drafted it from one real answer of each operation, for one demo customer and one loan that was paid out. Nobody who knows the bank has reviewed it.", "",
             "| View | One row is | Columns | sure | likely | guess | none | Seen with a value | Can it load |", "|---|---|---|---|---|---|---|---|---|"]
    for name, view in data["views"].items():
        counts = view["counts"]
        seen = sum(1 for c in view["columns"] if c["real_data"] == "seen")
        can = view["load"] + (f": {view['why_not']}" if view["load"] == "no" and view["why_not"] else "")
        lines.append(f"| `{name}` | {view['one_row_is']} | {len(view['columns'])} | {counts.get('sure', 0)} | {counts.get('likely', 0)} | {counts.get('guess', 0)} | {counts.get('none', 0)} | {seen} | {can} |")
    lines += ["", "## Calls", ""] + [f"- `{op_id(a)}` (`{p}`): {calls}" for a, (p, _, calls) in OPS.items()]
    if data["owner_answers"]:
        lines += ["", "## The owner's answers (2026-11-30)", ""] + [f"- {a}" for a in data["owner_answers"]]
    lines += ["", "## Questions still open (most ask if a column with no source may stay empty)", ""]
    for name, view in data["views"].items():
        if view["questions"]:
            lines += [f"### `{name}`", ""] + [f"- {q}" for q in view["questions"]] + [""]
    if data["problems_found_by_the_check"]:
        lines += ["## Problems the check found in the draft", ""] + [f"- {p}" for p in data["problems_found_by_the_check"]]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    result = build()
    (HERE / f"field_map_{SET}.json").write_text(json.dumps(result, indent=1), encoding="utf-8", newline="\n")
    (HERE / f"field_map_{SET}_report.md").write_text(report(result), encoding="utf-8", newline="\n")
    for view_name, view_data in result["views"].items():
        print(f"{view_name}: {view_data['counts']} | load: {view_data['load']} | weak keys: {view_data['key_columns_without_sure_or_likely_source']}")
    print("problems:", len(result["problems_found_by_the_check"]), result["problems_found_by_the_check"][:8])
