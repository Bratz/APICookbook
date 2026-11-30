"""GET calls only. One call for each candidate operation that might fill an empty EDL view, for the
known demo customer and one of its accounts. It shows which operations answer with data.

    python sql_data/edl/probe_views.py

Each answer is saved in api_samples/probe_<name>.json. A rerun reads the saved answer and makes no call.
"""
import json
from pathlib import Path

import httpx

HERE = Path(__file__).parent
ROOT = HERE.parent.parent
BASE = "https://demoapps.tcsbancs.com/Core"
HEADERS = {"entity": "GPRDTTSTOU", "userId": "1", "languageCode": "1", "Accept": "application/json"}
CUSTOMER, ACCOUNT = "146020", "101123400113666"

# EDL view(s) -> path of the candidate operation, as in api_specs/api-docs.json
CANDIDATES = {
    "ACCOUNT_INTEREST_CONDITION_VIEW": "/accountManagement/account/interestCondition",
    "ACCOUNT_SWEEP_VIEW": "/accountManagement/casaSweep/{accountReference}",
    "CASH_BLOCKS_VIEW": "/accountManagement/account/blockList/{accountReference}",
    "ACCOUNT_STATISTICS_VIEW": "/accountManagement/accountStatistic",
    "ACCOUNT_OPERATIONS_MANDATE_VIEW": "/accountManagement/accountManagement/account/mandateMatrix/{accountReference}",
    "ACCOUNT_MANDATE_VIEW": "/accountManagement/account/mandateSignaturesDetails",
    "ACCOUNT_RELATIONS_VIEW": "/accountManagement/accountDetailsRelation/{accountReference}",
    "ACCOUNT_VIEW (4 more columns)": "/accountManagement/account/details/{accountReference}",
    "ACCOUNT_PRICING_VIEW?": "/accountManagement/account/product/{accountReference}",
    "NOMINEE_VIEW": "/customerManagement/customer/nomineeDetails",
    "REPORT_SUBSCRIPTION_VIEW": "/customerManagement/list/reportSubscription",
    "ADDRESS_CONTACT_DETAILS_VIEW": "/customerManagement/customer/communicationList",
    "ADDRESS_DETAILS_VIEW": "/customerManagement/customer/communicationDetails",
    "IDENTIFICATION_DETAILS_VIEW": "/customerManagement/customer/identificationList",
    "DOCUMENT_DETAILS_VIEW": "/customerManagement/customer/documentList",
    "CUSTOMER_EMPLOYMENT_DETAILS_VIEW": "/customerManagement/customer/employmentDetails",
    "BP_RISK_PROFILE_VIEW": "/customerManagement/customer/riskRatingDetails",
    "FATCA_DETAILS_VIEW": "/customerManagement/customer/{customerId}/fatcaDetails/retail",
    "PARTY_CONSENT_DETAILS_VIEW": "/customerManagement/customer/consentDetails",
    "RELATIONS_VIEW": "/customerManagement/customer/relationshipList",
    "CUSTOMER_ADDITIONAL_DETAILS_VIEW": "/customerManagement/customer/miscellaneousDetails",
    "PARTY_VIEW (tax columns)": "/customerManagement/customer/taxDetails",
    "COUNTRY_DIRECTORY_VIEW": "/referenceData/directory/details/{countryCode}",
    "QZ_DATES_VIEW / holidays": "/referenceData/bank/holidayList",
    "deposit accounts of the customer": "/deposits/depositList",
    "deposit accounts (account side)": "/accountManagement/fecthDepositList",
    "loan accounts of the customer": "/loans/enquiry/loanList/{primaryBorrowerId}",
    "loans with balance": "/loans/listWithBalance/{primaryBorrowerId}",
}


def value_for(name: str) -> str | None:
    low = name.lower()
    if "country" in low:
        return "IN"
    if "account" in low or "acnt" in low or "acct" in low:
        return ACCOUNT
    if "customer" in low or "borrower" in low or low in ("bpid", "partyid", "cif", "clientid"):
        return CUSTOMER
    if low == "pagenum":
        return "1"
    if low == "pagesize":
        return "20"
    return None


def shape(data, depth: int = 0) -> str:
    """The keys of the answer, with the length of each list: enough to see if it holds rows."""
    if isinstance(data, list):
        return f"list[{len(data)}]" + (" of " + shape(data[0], depth + 1) if data and depth < 1 else "")
    if isinstance(data, dict):
        parts = [f"{k}[{len(v)}]" if isinstance(v, list) else k for k, v in list(data.items())[:14]]
        return "{" + ", ".join(parts) + ("…" if len(data) > 14 else "") + f"}} {len(data)} keys"
    return repr(data)[:60]


def main() -> None:
    spec = json.loads((ROOT / "api_specs" / "api-docs.json").read_text(encoding="utf-8"))["paths"]
    out = HERE / "api_samples"
    out.mkdir(exist_ok=True)
    calls = 0
    with httpx.Client(timeout=45.0, headers=HEADERS) as client:
        for view, path in CANDIDATES.items():
            operation = spec[path]["get"]
            query, missing = {}, []
            url = path
            for parameter in operation.get("parameters", []):
                name, where = parameter["name"], parameter.get("in")
                if where == "header":
                    continue
                value = value_for(name)
                if where == "path":
                    url = url.replace("{" + name + "}", value or CUSTOMER)
                elif value is not None:
                    query[name] = value
                elif parameter.get("required"):
                    missing.append(name)
            saved = out / ("probe_" + "".join(c if c.isalnum() else "_" for c in path.strip("/")) + ".json")
            if saved.exists():
                status, body = "saved", saved.read_text(encoding="utf-8")
            else:
                response = client.get(BASE + url, params=query)
                calls += 1
                status, body = response.status_code, response.text
                saved.write_text(body, encoding="utf-8")
            try:
                seen = shape(json.loads(body))
            except ValueError:
                seen = body[:90].replace("\n", " ")
            note = f" | required but not sent: {missing}" if missing else ""
            print(f"{view}\n   {status} {len(body)}b  sent {sorted(query)}{note}\n   {seen[:230]}")
    print("calls made:", calls)


if __name__ == "__main__":
    main()
