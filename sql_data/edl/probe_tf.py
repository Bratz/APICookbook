"""GET calls only. One deal in each trade finance family that has data in the demo bank: a bank
guarantee, an export letter of credit with a bill and a bill payment, and an export collection bill
with a payment. It shows which read operations answer with data.

    python sql_data/edl/probe_tf.py        (from the repo root)

Each answer is saved in api_samples/probe7_tf_<name>.json; a rerun reads the saved answer and makes
no call. At most MAX_CALLS calls are made in one run.
"""
import json
import time
from pathlib import Path

import httpx

OUT = Path(__file__).parent / "api_samples"
BASE = "https://demoapps.tcsbancs.com/Core/tradeFinance"
ENTITY = "GPRDTTSTOU"
HEADERS = {"entity": ENTITY, "userId": "1", "languageCode": "1", "Accept": "application/json"}
MAX_CALLS = 60
PAGE = {"pageNum": "1", "pageSize": "20"}

# The deals, taken from the lists of the first probe (probe6_tf_*.json). The letter of credit and the
# collection bill belong to the demo customer 146020.
BG = "0000000270010007"
ELC, ELC_ID, ELC_TYPE = "2030ILC0000061", "61", "1112"
EBL, EBL_ID, EBL_TYPE = "203000EBL0000024", "24", "1113"
ELC_PAY = "203000IBP0000010"
EDC, EDC_ID, EDC_TYPE = "203001EDC0000021", "21", "1117"
EDC_PAY = "203001ECP0000015"

ebl = {"Entity1": ENTITY, "TransactionID": EBL_ID, "TransactionType": EBL_TYPE, **PAGE}
edc = {"Entity1": ENTITY, "TransactionID": EDC_ID, "TransactionType": EDC_TYPE, "TransactionEventID": "1", **PAGE}
CALLS = [  # (name of the saved file, path, query)
    ("bg_marginDetails", f"/bankGuarantee/issue/{BG}/marginDetails", {}),
    ("bg_modify_basic", f"/bankGuarantee/modify/{BG}/bgBasicDetails", {}),
    ("bg_modify_margin", f"/bankGuarantee/modify/{BG}/bgMarginDetails", {}),
    ("bg_events", f"/bankGuarantee/{BG}/bgEventsList", PAGE),
    ("bg_marginHistory", f"/bankGuarantee/{BG}/marginHistory", {}),
    ("bg_common_events", f"/{BG}/events", PAGE),
    ("bg_notes", f"/{BG}/notesAndMemo", {"transactionType": "1111", **PAGE}),
    ("bg_list_one", "/bankGuarantee/issue/list", {"bgTransactionId": "10007", **PAGE}),
    ("elc_registration", f"/exportLetterOfCredit/registration/{ELC}", {}),
    ("elc_documents", f"/exportLetterOfCredit/documentDetails/{ELC}", PAGE),
    ("elc_draft", f"/exportLetterOfCredit/draftDetails/{ELC}", {}),
    ("elc_shipment", f"/exportLetterOfCredit/shipmentDetails/{ELC}", {}),
    ("elc_closure", f"/exportLetterOfCredit/closure/{ELC}", {}),
    ("elc_amendment", f"/exportLetterOfCredit/amendment/{ELC}", {"eventLegId": "1"}),
    ("elc_amend_detailed", "/exportLetterOfCredit/amendment/detailedList", {"transactionId": ELC_ID, **PAGE}),
    ("elc_amend_documents", f"/exportLetterOfCredit/amendment/documentDetails/list/{ELC}", PAGE),
    ("elc_common_events", f"/{ELC}/events", PAGE),
    ("elc_notes", f"/{ELC}/notesAndMemo", {"transactionType": ELC_TYPE, **PAGE}),
    ("ebl_view", "/exportLetterOfCredit/bills/view", {"EblTransactionId": EBL_ID, "EblTransactionType": EBL_TYPE, "ElcTransactionId": ELC_ID,
                                                       "ElcTransactionType": ELC_TYPE, "EntityID": ENTITY, **PAGE}),
    ("ebl_documents", "/exportLetterOfCredit/bills/documentList", ebl),
    ("ebl_draft", "/exportLetterOfCredit/bills/draftView", ebl),
    ("ebl_party", "/exportLetterOfCredit/bills/partyView", ebl),
    ("ebl_shipment", "/exportLetterOfCredit/bills/shipmentView", ebl),
    ("ebl_discrepancies", "/exportLetterOfCredit/bills/discrepancyList", ebl),
    ("ebl_search", "/exportLetterOfCredit/bills/search", {"EblTransactionId": EBL_ID, **PAGE}),
    ("ebl_amend_list", "/exportLetterOfCredit/bills/amendment/list", PAGE),
    ("ebl_common_events", f"/{EBL}/events", PAGE),
    ("elc_payment", f"/exportLetterOfCredit/billPayment/{ELC_PAY}", {}),
    ("edc_search", "/exportCollectionBills/search", {"billexternalReference": EDC, **PAGE}),
    ("edc_view", "/exportCollectionBills/view", {"EdcPosId": EDC_ID, "EdcPosType": EDC_TYPE, "EntityId": ENTITY, "EvntLegId": "1", **PAGE}),
    ("edc_by_id", f"/exportCollectionBills/{EDC_ID}/1", {}),
    ("edc_documents", "/exportCollectionBills/documentList", edc),
    ("edc_draft", "/exportCollectionBills/draftView", edc),
    ("edc_party", "/exportCollectionBills/partyView", edc),
    ("edc_shipment", "/exportCollectionBills/shipmentView", edc),
    ("edc_amend_list", "/exportCollectionBills/amendment/list", PAGE),
    ("edc_purchase_orders", "/exportCollectionBills/purchaseOrder/fetchList", PAGE),
    ("edc_common_events", f"/{EDC}/events", PAGE),
    ("edc_payment", "/exportCollectionBills/payments/view", {"BillReference": EDC, "PaymentexternalReference": EDC_PAY, **PAGE}),
    ("corr_list", "/generalCorrList", PAGE),
    ("name_check", "/amkNameCheckList", {"TransactionId": ELC_ID, "TransactionTyp": ELC_TYPE, **PAGE}),
    ("shipping_master", "/tfShippingMaster/shipping", PAGE),
    ("cryst_list", "/prePostShipment/crystallization/list", PAGE),
    ("loan_accounts", "/prePostShipment/loan/loanAccountsList", PAGE),
    ("ibg_amend_list", "/incomingBankGuarantee/amend/list", PAGE),
]


def summary(data) -> str:
    if not isinstance(data, dict):
        return type(data).__name__
    if data.get("errorDetails"):
        return "ERROR " + str(data["errorDetails"][0].get("description"))[:90]
    filled = sum(1 for v in data.values() if v not in (None, "", [], {}))
    lists = {k: len(v) for k, v in data.items() if isinstance(v, list)}
    return f"{filled} of {len(data)} top fields filled; lists {lists}"


def main() -> None:
    assert len({name for name, _, _ in CALLS}) == len(CALLS)
    made = 0
    with httpx.Client(timeout=45.0, headers=HEADERS) as client:
        for name, path, query in CALLS:
            saved = OUT / f"probe7_tf_{name}.json"
            if not saved.exists():
                if made >= MAX_CALLS:
                    print("call limit reached before", name)
                    break
                time.sleep(0.2)
                response = client.get(BASE + path, params=query)
                made += 1
                saved.write_text(response.text, encoding="utf-8")
            try:
                print(f"{name:22}", summary(json.loads(saved.read_text(encoding="utf-8"))))
            except ValueError:
                print(f"{name:22}", "NOT JSON", saved.read_text(encoding="utf-8")[:90].replace("\n", " "))
    print("calls made:", made)


if __name__ == "__main__":
    main()
