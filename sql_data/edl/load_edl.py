"""Local only. E1 load job: fills the core EDL tables from the BaNCS demo bank, by the field map.

    python sql_data/edl/load_edl.py               # system codes + about 50 customers
    python sql_data/edl/load_edl.py --customers 5 --no-codes
    python sql_data/edl/load_edl.py --refresh     # call the bank again instead of reading the cache

- GET calls only. Every answer is kept in api_cache/, so a second run makes no call and
  writes the same rows. --max-calls stops the run before the demo bank is loaded too much.
- The rows go to a database of their own (edl_api) in the local test cluster on port 54330. The
  invented rows of the first test stay in the database "postgres", untouched.
- Only columns that the field map marks "sure" or "likely" are filled.
- The 13 views of field_map_more.json are filled too. Seven need no call (their rows are in answers
  the first load saved). Six need about 370 calls and are loaded only with --more.
- With --loans the loan views and the BSPL code list of field_map_loans.json are filled too: one list
  call for each customer, six calls for each loan, and the BSPL list. A customer can have over a
  hundred loans, so --loans-per-customer caps the loans that are fetched for each customer; a loan
  whose answers are saved already is always loaded.
- With --reference the reference lists of field_map_reference.json are filled too: banks, products with
  their currencies and interest conditions (two calls for each product), and exchange rates. No
  operation lists branches: a branch row is made for each branch that a loaded account or loan names.
- With --deposits the term deposit views of field_map_deposits.json are filled too: one list call for
  each customer and five calls for each deposit.
- With --tf the trade finance views of field_map_tf.json are filled too: bank guarantees (three calls
  for each), export letters of credit (three calls), their bills (five calls) and export collection
  bills (five calls, and one for each payment). Only deals of our entity are loaded.
- With --lc the limit and collateral views of field_map_lc.json are filled too: one list call for
  each, one call for each limit, and one call for each collateral of a kind that has a detail operation.
- The movement id is invented (owner's decision, 2026-11-30): account position id * 1,000,000 + the
  row's number in the account, oldest first.
"""
import argparse
import hashlib
import json
import os
import re
import time
from collections import Counter, defaultdict
from datetime import datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path

import httpx
import psycopg

HERE = Path(__file__).parent
CACHE = HERE / "api_cache"
BASE = "https://demoapps.tcsbancs.com/Core"
HEADERS = {"entity": "GPRDTTSTOU", "userId": "1", "languageCode": "1", "Accept": "application/json"}
ADMIN = f"postgresql://postgres@127.0.0.1:{os.environ.get('EDL_PG_PORT', '54330')}/"  # the local test cluster
DB = "edl_api"
KNOWN_CUSTOMER = 146020  # the demo customer of the field map: it has accounts and movements
PAGE = 500  # the largest page size that was tried on the demo bank
STATEMENT = {"balanceType": "1", "fromDate": "20000101", "toDate": "20991231"}  # bank dates: the demo rows are in 2030-2031

# operationId -> (cache name, path, query); {c} = customer id, {a} = account reference
PER_CUSTOMER = {
    "CBPET0106GetBPDetailsUsingGET": ("cust_{c}", "/customerManagement/customer/details", {"CustomerID": "{c}"}),
}
PER_ACCOUNT = {
    "AMET2020GetAcntDetails_wrapperUsingGET": ("wrap_{a}", "/accountManagement/account/accountDetailsWithAddress/{a}", {}),
    "AMET0316GetAcntDtlsW_POSTUsingGET": ("rel_{a}", "/accountManagement/accountManagement/account/accountRelations/{a}", {}),
}
# ponytail: three per-account operations of the map are not called (view, enterprise details, details):
# they give 4 columns and cost 3 calls for each account. Add them here when those columns matter.
ACCOUNT_LIST, BALANCE_LIST = "AMET0319FetchAcntLstUsingGET", "AMET0395GetAcntUsrBlncsUsingGET"
DET, REL, ADDR = "CBPET0106GetBPDetailsUsingGET", "AMET0316GetAcntDtlsW_POSTUsingGET", "AMET2020GetAcntDetails_wrapperUsingGET"
MATRIX, INTEREST, BLOCKS = "AMET0807ViewMandateMatrix_POSTUsingGET", "AMET1703GetInstConDtls_POSTUsingGET", "AMET0117FtchBlckLstUsingGET"
RISK, FATCA, COUNTRY = "BRET0303GetRiskRatingUsingGET", "BRET1592FetchRetailsFatcaDetailsUsingGET", "QZET0113FetchCountryCodesUsingGET"
# The views of field_map_more.json that need calls of their own: loaded only with --more.
NEED_CALLS = {"ACCOUNT_MANDATE_VIEW", "ACCOUNT_INTEREST_CONDITION_VIEW", "CASH_BLOCKS_VIEW", "BP_RISK_PROFILE_VIEW",
              "FATCA_DETAILS_VIEW", "COUNTRY_DIRECTORY_VIEW"}
# The operations of field_map_loans.json.
LOAN_LIST, LOAN_BALANCES, LOAN_DETAILS = "CRET1401GetCRLoanLst_POSTUsingGET", "CBCETGetLoanAccountListUsingGET", "CRET0101FetchLoanDetailsUsingGET"
LOAN_IB, LOAN_DISB, LOAN_SCHEDULE = "CBCETGetLoanDetailsIBUsingGET", "CRET0601GtDsbrsmntSchdlLst_GETUsingGET", "CRET2811GetRpymntDtls_POSTUsingGET"
LOAN_HISTORY, LOAN_TXN, BSPL = "CRET0317FetchRepymntListUsingGET", "CBCET2001CalcRNGBal_POSTUsingGET", "FAET0301GetBSPLLst_POSTUsingGET"
# The operations of field_map_reference.json.
BANKS, PRODUCTS, PRODUCT_CURRENCIES = "BSET0804FtchBankLst_POSTUsingGET", "FIETGetProductDtlsUsingGET", "FIET3302GetPdtCrnLst_GETUsingGET"
PRODUCT_INTEREST, EXCHANGE_RATES = "FIET1401GetCrncyIntrLst_POSTUsingGET", "MIET1210ListOthrPrpsEXRTUsingGET"
# The operations of field_map_deposits.json.
DEP_LIST, DEP_DETAILS, DEP_MATURED = "DEPET0203GetDealLst_POSTUsingGET_1", "DEPET0202GetDealDtlsWrapperUsingGET", "DEPET0715MtrdDpstAmt_POSTUsingGET"
DEP_EVENTS, DEP_STATEMENT, DEP_RELATIONS = "DEPET0401GetDealEvntLst_POSTUsingGET", "AMET8290AcntBalStatmntUsingGET_1", "DEPET0316GetNomineeRlts_GETUsingGET"
DEPOSIT_MOVEMENTS = "MOVEMENT_VIEW/deposits"
LOAN_MOVEMENTS = "MOVEMENT_VIEW/loans"  # the loan map's rows for the movement view; merged into MOVEMENT_VIEW before it is written
# The operations of field_map_lc.json, and the view that each kind of collateral fills (with the list of its answer).
LC_LIST, LIMIT_LIST, LIMIT_VIEW = "CRET1803FetchCltrlMrtrLstUsingGET", "RMET2020FtchLmtDtlsRestAPIUsingGET", "RMET1234GetLmtDtlsUsingGET"
LC_KIND = {14: ("CLTRL_PROPETY_DETAILS_VIEW", None), 15: ("CLTRL_VEHICLE_MACHINERY_VIEW", None),
           17: ("CLTRL_DEPOSITS_VIEW", "collateralBankDepositDetails"), 24: ("CLTRL_GUARANTEE_VIEW", "collateralGuarantee"),
           21: ("CLTRL_INSURANCE_SECURITIES_VIEW", "collateralInsuranceAndValueDoc"), 22: ("CLTRL_INVOICES_VIEW", "collateralInvoiceReceivable")}
STATEMENT_OP, HISTORY_OP, CODES_OP = "AMET8290AcntBalStatmntUsingGET", "CBCET2001CalcRNGBalUsingGET", "QZET0403FtchSysCodes_POSTUsingGET"


class Bank:
    def __init__(self, refresh: bool, max_calls: int) -> None:
        self.refresh, self.max_calls, self.calls, self.failed = refresh, max_calls, 0, []
        self.client = httpx.Client(timeout=60.0, headers=HEADERS)
        CACHE.mkdir(exist_ok=True)

    def get(self, name: str, path: str, params: dict) -> dict | None:
        """The JSON answer, from the cache if it is there. None when the bank refused the call."""
        file = CACHE / f"{name}.json"
        if file.exists() and not self.refresh:
            data = json.loads(file.read_text(encoding="utf-8"))
            if data.get("_failed"):
                self.failed.append(name)
            return data
        if self.calls >= self.max_calls:
            raise SystemExit(f"Stopped: the limit of {self.max_calls} calls is reached. Run again to continue from the cache.")
        self.calls += 1
        time.sleep(0.2)  # be gentle with a shared demo bank
        try:
            response = self.client.get(BASE + path, params=params)
            data = response.json() if response.status_code == 200 else None
        except (httpx.HTTPError, ValueError):
            data = None
        if not isinstance(data, dict):
            self.failed.append(name)
            data = {"_failed": True}
        file.write_text(json.dumps(data), encoding="utf-8")  # a refusal is cached too: no retry storm
        return data

    def pages(self, name: str, path: str, params: dict, key: str) -> list:
        rows, page = [], 1
        while True:
            data = self.get(f"{name}_p{page}", path, {**params, "pageNum": str(page), "pageSize": str(PAGE)})
            rows += data.get(key) or []
            if data.get("hasNext") != "Y":
                return rows
            page += 1


def pick(source: str, ctx: dict):
    """The value of one map source, "<operationId>.<json path>", in the context of one row."""
    op, _, path = source.partition(".")
    node = ctx.get(op)
    for part in path.split("."):
        if node is None:
            return None
        if part.endswith("[]"):  # the row's own item of that list was chosen by the caller
            node = ctx.get((op, part))
        elif part.endswith("[0]"):
            node = (node.get(part[:-3]) or [None])[0]
        elif isinstance(node, dict):
            node = node.get(part)
        else:
            return None
    return node


def convert(value, data_type: str, column: str):
    """A value of the API as the column's type. Raises ValueError when it does not fit."""
    if value is None or value == "":
        return None
    text = str(value).strip()
    if data_type in ("integer", "bigint"):
        if column.endswith("_TM") and len(text) == 14:  # a time column fed by a date-time: keep HHMMSS
            text = text[8:]
        number = Decimal(text)
        if number != number.to_integral_value():
            raise ValueError(text)
        if abs(number) >= 2 ** (31 if data_type == "integer" else 63):
            raise ValueError(text)  # too large for the column: reported, not loaded
        return int(number)
    if data_type == "numeric":
        return Decimal(text)
    if data_type.startswith("timestamp"):
        if re.fullmatch(r"\d{2}/\d{2}/\d{4}", text):  # trade finance lists give day/month/year
            return datetime.strptime(text, "%d/%m/%Y")
        digits = re.sub(r"\D", "", text)
        if len(digits) == 14 and column.endswith("_TM"):
            return datetime.strptime(digits, "%Y%m%d%H%M%S")
        return datetime.strptime(digits[:8], "%Y%m%d")
    return text


class View:
    def __init__(self, name: str, spec: dict, conn: psycopg.Connection, code_ids: dict, code_values: dict | None = None) -> None:
        self.code_values = code_values or {}
        self.name, self.rows, self.skipped, self.bad = name, {}, Counter(), Counter()
        self.sources = {c["column"]: c["source"] for c in spec["columns"] if c["confidence"] in ("sure", "likely")}
        self.code_of = {p["code_column"]: (p["value_column"], code_ids.get(p["system_code_name"]), p["system_code_name"]) for p in spec.get("code_pairs", [])}
        found = conn.execute(
            "select upper(column_name), data_type, character_maximum_length, is_nullable from information_schema.columns"
            " where table_schema='edl' and table_name=%s", (name.lower(),)).fetchall()
        self.types = {c: (t, n) for c, t, n, _ in found}
        self.required = [c for c, _, _, nullable in found if nullable == "NO"]
        self.key = [c["column"] if isinstance(c, dict) else c for c in spec["primary_key"]]

    def add(self, ctx: dict, extra: dict | None = None) -> None:
        row = {}
        for column, source in self.sources.items():
            if column not in self.types:
                continue
            if source.startswith(CODES_OP) and column in self.code_of:
                value_column, code_id, code_name = self.code_of[column]  # the code id of the pair, when the row has a value
                held = row.get(value_column) if row.get(value_column) is not None else pick(self.sources.get(value_column, "x.x"), ctx)
                # A code list can have several ids: a base list and variants of it. Take the lowest id that holds
                # this value, so that the join to the code list finds a row. Which variant the demo entity uses is not known.
                value = None if held in (None, "") else self.code_values.get((code_name, str(held).strip().split(".")[0]), code_id)
            elif "$request.path.accountReference" in source or source == "$request.accountReference":
                value = ctx.get("account_ref")
            elif source == "$request.CustomerID":
                value = ctx.get("customer")
            elif source == "$invented.row_number":
                value = ctx.get("row_number")
            elif source == "$request.loanReference":
                value = ctx.get("loan_ref")
            elif source == "$request.entity":
                value = HEADERS["entity"]
            elif source == "$request.instrumentId":
                value = ctx.get("instrument")
            elif source.startswith("$fixed."):
                value = source[7:]  # the same number for every row
            else:
                value = pick(source, ctx)
            data_type, size = self.types[column]
            try:
                value = convert(value, data_type, column)
            except (ValueError, InvalidOperation):
                self.bad[column] += 1
                value = None
            if isinstance(value, str) and size and len(value) > size:
                self.bad[column] += 1
                value = None
            row[column] = value
        row.update(extra or {})
        missing = [c for c in self.required if row.get(c) is None]
        if missing:
            self.skipped["no value for " + ", ".join(missing)] += 1
            return
        key = tuple(row.get(c) for c in self.key) if self.key else (len(self.rows),)  # a view with no key keeps every row
        if key in self.rows:
            self.skipped["key seen twice"] += 1
            return
        self.rows[key] = row

    def write(self, conn: psycopg.Connection) -> str:
        table = f"edl.{self.name.lower()}"
        conn.execute(f"truncate {table}")
        columns = sorted({c for row in self.rows.values() for c in row})
        if self.rows:
            sql = f"insert into {table} ({', '.join(columns)}) values ({', '.join(['%s'] * len(columns))})"
            with conn.cursor() as cursor:
                cursor.executemany(sql, [[row.get(c) for c in columns] for row in self.rows.values()])
        digest = hashlib.md5()
        for line in conn.execute(f"select t::text from {table} t order by 1"):
            digest.update(line[0].encode())
        return digest.hexdigest()[:12]


def prepare_database() -> psycopg.Connection:
    with psycopg.connect(ADMIN + "postgres", autocommit=True) as admin:
        if not admin.execute("select 1 from pg_database where datname=%s", (DB,)).fetchone():
            admin.execute(f"create database {DB}")
    conn = psycopg.connect(ADMIN + DB)
    if not conn.execute("select 1 from information_schema.schemata where schema_name='edl'").fetchone():
        conn.execute((HERE / "edl_schema.local.sql").read_text(encoding="utf-8"))
        conn.execute("grant usage on schema edl to edl_reader")
        conn.execute("grant select on all tables in schema edl to edl_reader")
        conn.commit()
    return conn


def choose_customers(bank: Bank, count: int) -> list[int]:
    """The demo customer, then individuals and companies spread over the END of the bank's lists.

    The first hundreds of the list are internal users (branch managers, tellers): the bank refuses
    the details call for most of them. Two list calls for each category.
    """
    def tail(category: int) -> list[int]:
        path = f"/customerManagement/customer/list/{category}"
        first = bank.get(f"custlist{category}_p1", path, {"pageNum": "1", "pageSize": str(PAGE)})
        last = int(first.get("noOfPages") or 1)
        page = first if last == 1 else bank.get(f"custlist{category}_p{last}", path, {"pageNum": str(last), "pageSize": str(PAGE)})
        rows = (first.get("customer") or [])[len(first.get("customer") or []) // 2:] if last == 1 else page.get("customer") or []
        return [c["customerId"] for c in rows]

    def spread(ids: list[int], wanted: int) -> list[int]:
        return ids[:: max(len(ids) // max(wanted, 1), 1)][:wanted]

    firms = spread(tail(2), count // 5)
    people = spread(tail(1), max(count - 1 - len(firms), 0))
    return list(dict.fromkeys([KNOWN_CUSTOMER] + people + firms))[:count]


def load_deposits(bank: Bank, views: dict, customer: int) -> None:
    """The term deposits of one customer: one list call, then five calls for each deposit. The deposit's
    key is the deal id with its own position type (the owner's rule for loans, agreed for deposits)."""
    for deposit in bank.pages(f"deposits_{customer}", "/deposits/depositList", {"CustomerID": str(customer)}, "deposit"):
        deal, kind, ref = str(deposit["dealId"]), str(deposit["dealType"]), str(deposit["accountReference"])
        details = bank.get(f"depdet_{deal}", f"/deposits/{deal}/details", {})
        matured = bank.get(f"depmat_{deal}", f"/deposits/maturedDeposit/{deal}", {})
        ctx = {DEP_LIST: {}, (DEP_LIST, "deposit[]"): deposit, DEP_DETAILS: details, DEP_MATURED: matured, "customer": customer, "account_ref": ref}
        views["DEPOSIT_VIEW"].add(ctx)
        views["DEPOSIT_BALANCES_VIEW"].add(ctx)
        for item in bank.pages(f"depevt_{deal}", f"/deposits/dealEventList/{deal}/{kind}", {}, "dealEventList"):
            views["DEPOSIT_ACTIVITY_VIEW"].add({**ctx, DEP_EVENTS: {}, (DEP_EVENTS, "dealEventList[]"): item})
        relations = bank.get(f"deprel_{deal}", "/deposits/fetchDepositRelations", {"AccountReference": ref})
        for item in relations.get("br_Account_Relations_Response") or []:
            views["DEP_ACC_RELATION_DETAILS_VIEW"].add({**ctx, DEP_RELATIONS: relations, (DEP_RELATIONS, "br_Account_Relations_Response[]"): item})
        statement = bank.pages(f"depstmt_{deal}", f"/deposits/deposit/statement/{ref}", {"fromDate": STATEMENT["fromDate"], "toDate": STATEMENT["toDate"]},
                               "depositAccountStatement")
        ordered = sorted(statement, key=lambda i: (str(i.get("transactionDate")), str(i.get("transactionId"))))
        for count, item in enumerate(ordered, start=1):
            # The position type is in the id (such as 551), so it never equals an account's or a loan's id.
            movement_id = int(kind) * 10**12 + int(deal) * 1_000_000 + count
            views[DEPOSIT_MOVEMENTS].add({**ctx, DEP_STATEMENT: {}, (DEP_STATEMENT, "depositAccountStatement[]"): item}, {"MOVEMENT_ID": movement_id})


def load_tf(bank: Bank, views: dict, ops: dict) -> None:
    """Trade finance: bank guarantees, export letters of credit with their bills, and export collection
    bills with their payments. Owner's decisions (2026-11-30): only deals of our entity; a sequence id
    with no API field is the item's number in the bank's list; the amendment lists are loaded as they are."""
    T, entity, one = "/tradeFinance", HEADERS["entity"], {"pageNum": "1", "pageSize": str(PAGE)}

    def ours(item: dict) -> bool:
        return any(v == entity for k, v in item.items() if k.lower().startswith("entity"))

    def lists(node, found: dict) -> dict:
        """Every list in an answer, by its name: a source that goes through a list reads its first item."""
        if isinstance(node, dict):
            for name, value in node.items():
                if isinstance(value, list):
                    found.setdefault(name, value)
                else:
                    lists(value, found)
        return found

    def answer(ctx: dict, path: str, name: str, url: str, params: dict) -> dict:
        data = bank.get(name, T + url, params)
        if data.get("errorDetails") and name not in bank.failed:
            bank.failed.append(name)  # the bank answered "no data": the views of this answer get no row
        op = ops.get(T + path, path)
        ctx[op] = data
        for list_name, items in lists(data, {}).items():
            ctx[(op, list_name + "[]")] = items[0] if items else None
        return data

    def put(view: str, ctx: dict, path: str | None = None, list_name: str | None = None) -> None:
        """One row, or one row for each item of a list of the answer of `path`."""
        if view not in views:
            return
        if list_name is None:
            views[view].add(ctx)
            return
        op = ops.get(T + path, path)
        for number, item in enumerate(lists(ctx.get(op), {}).get(list_name) or [], start=1):
            views[view].add({**ctx, (op, list_name + "[]"): item, "row_number": number})

    def listed(path: str, name: str, key: str):
        op = ops.get(T + path, path)
        for item in bank.pages(name, T + path, {}, key):
            if ours(item):
                yield {op: {}, (op, key + "[]"): item}, item

    for ctx, deal in listed("/bankGuarantee/issue/list", "tf_bg", "moOutTfet6011"):
        ref = deal["bgExternalReference"]
        basic = answer(ctx, "/bankGuarantee/modify/{bgReferenceExternal}/bgBasicDetails", f"tf_bgb_{ref}", f"/bankGuarantee/modify/{ref}/bgBasicDetails", {})
        answer(ctx, "/bankGuarantee/issue/{bgReferenceExternal}/marginDetails", f"tf_bgm_{ref}", f"/bankGuarantee/issue/{ref}/marginDetails", {})
        answer(ctx, "/bankGuarantee/{bgReferenceExternal}/bgEventsList", f"tf_bge_{ref}", f"/bankGuarantee/{ref}/bgEventsList", one)
        # ponytail: the changed margin details (one more call for each guarantee) are not fetched: they fill one column.
        put("BG_DETAILS_VIEW", ctx)
        if not basic.get("errorDetails") and not basic.get("_failed"):
            put("TF_BG_APPLICANT_DETAILS_VIEW", ctx)
        put("TF_MARGIN_DETAILS_VIEW", ctx, "/bankGuarantee/issue/{bgReferenceExternal}/marginDetails", "tfBankGuaranteeMarginDetails")
        put("TF_BG_HISOTRY_VIEW", ctx, "/bankGuarantee/{bgReferenceExternal}/bgEventsList", "bgEventDetails")

    for ctx, deal in listed("/exportLetterOfCredit/registration/list", "tf_elc", "registeredElcList"):
        ref = deal["elcAdvisingReference"]
        details = answer(ctx, "/exportLetterOfCredit/registration/{elcAdvisingReference}", f"tf_elcr_{ref}", f"/exportLetterOfCredit/registration/{ref}", {})
        if details.get("errorDetails") or details.get("_failed"):
            continue
        answer(ctx, "/exportLetterOfCredit/documentDetails/{elcAdvisingReference}", f"tf_elcd_{ref}", f"/exportLetterOfCredit/documentDetails/{ref}", one)
        shipment = answer(ctx, "/exportLetterOfCredit/shipmentDetails/{elcAdvisingReference}", f"tf_elcs_{ref}", f"/exportLetterOfCredit/shipmentDetails/{ref}", {})
        # ponytail: the draft details (one more call for each letter) are not fetched: they fill one column of the shipment view.
        put("ELC_DETAILS_VIEW", ctx)
        put("ELC_DOCUMENT_DETAILS_VIEW", ctx, "/exportLetterOfCredit/documentDetails/{elcAdvisingReference}", "documentDetails")
        if not shipment.get("errorDetails") and not shipment.get("_failed"):
            put("ELC_SHIPMENT_DETAILS_VIEW", ctx)

    B = "/exportLetterOfCredit/bills"
    for ctx, bill in listed(B + "/list", "tf_ebl", "moOutBlDtlsElc"):
        number, kind = str(bill["eblTransactionId"]), str(bill["eblTransactionType"])
        query = {"Entity1": entity, "TransactionID": number, "TransactionType": kind, **one}
        got = {"view": answer(ctx, B + "/view", f"tf_eblv_{number}", B + "/view", {
            "EblTransactionId": number, "EblTransactionType": kind, "ElcTransactionId": str(bill["elcTransactionId"]),
            "ElcTransactionType": str(bill["elcTransactionType"]), "EntityID": entity, **one})}
        for part, path in (("d", "/documentList"), ("f", "/draftView"), ("p", "/partyView"), ("s", "/shipmentView")):
            got[part] = answer(ctx, B + path, f"tf_ebl{part}_{number}", B + path, query)
        good = {part: not (data.get("errorDetails") or data.get("_failed")) for part, data in got.items()}
        if good["view"]:
            put("ELC_BILL_LODGMENT_DETAILS_VIEW", ctx)
            put("ELC_BILL_INVOICE_DETAILS_VIEW", ctx, B + "/view", "elcBillInvoiceDtls")
        put("ELC_BILL_DOCUMENT_DETAILS_VIEW", ctx, B + "/documentList", "moOutDocDtlsElc")
        for part, view in (("f", "ELC_BILL_DRAFT_DETAILS_VIEW"), ("p", "ELC_BILL_PARTY_DETAILS_VIEW"), ("s", "ELC_BILL_SHIPMENT_DETAILS_VIEW")):
            if good[part]:
                put(view, ctx)
    for ctx, _ in listed(B + "/amendment/list", "tf_ebla", "elcAmendList"):
        put("ELC_BILL_AMEND_DETAILS_VIEW", ctx)
    for ctx, _ in listed("/exportLetterOfCredit/billPayment/list", "tf_eblpay", "moOutBlPayDtlsElcM"):
        put("ELC_BILL_PAYMENT_DETAILS_VIEW", ctx)

    C = "/exportCollectionBills"
    for ctx, bill in listed(C + "/list", "tf_edc", "moOutDcBlDtlsEdc"):
        number, kind, leg = str(bill["edcPosId"]), str(bill["edcPosType"]), str(bill["evntLegId"])
        query = {"Entity1": entity, "TransactionID": number, "TransactionType": kind, "TransactionEventID": leg, **one}
        got = {"view": answer(ctx, C + "/view", f"tf_edcv_{number}_{leg}", C + "/view", {"EdcPosId": number, "EdcPosType": kind, "EntityId": entity, "EvntLegId": leg, **one})}
        for part, path in (("d", "/documentList"), ("f", "/draftView"), ("p", "/partyView"), ("s", "/shipmentView")):
            got[part] = answer(ctx, C + path, f"tf_edc{part}_{number}_{leg}", C + path, query)
        good = {part: not (data.get("errorDetails") or data.get("_failed")) for part, data in got.items()}
        if good["view"]:
            put("EDC_BILL_LODGEMENT_DETAILS_VIEW", ctx)
            put("EDC_BILL_INVOICE_DETAILS_VIEW", ctx, C + "/view", "edcBillInvoiceDtls")
        put("EDC_BILL_DOCUMENT_DETAILS_VIEW", ctx, C + "/documentList", "moOutDocDtlsEdc")
        put("EDC_BILL_SHIPMENT_DOC_VIEW", ctx, C + "/shipmentView", "edcBillShipmentDocDtls")
        for part, view in (("f", "EDC_BILL_DRAFT_DETAILS_VIEW"), ("p", "EDC_BILL_PARTY_DETAILS_VIEW"), ("s", "EDC_BILL_SHIPMENT_DETAILS_VIEW")):
            if good[part]:
                put(view, ctx)
    for ctx, _ in listed(C + "/amendment/list", "tf_edca", "moOutEdcBillAmend"):
        put("EDC_BILL_AMENDMENT_DETAILS_VIEW", ctx)
    for ctx, payment in listed(C + "/payments/list", "tf_edcpay", "moOutBlPayDtlsEdc"):
        ref = payment.get("externalReference")
        if not ref:
            continue
        data = answer(ctx, C + "/payments/view", f"tf_edcpv_{ref}", C + "/payments/view",
                      {"BillReference": str(payment.get("edcReferenceExtrnl")), "PaymentexternalReference": ref, **one})
        if not data.get("errorDetails") and not data.get("_failed"):
            put("EDC_BILL_PAYMENT_DETAILS_VIEW", ctx)
            put("EDC_BILL_PAYMENT_CREDIT_DETAILS_VIEW", ctx, C + "/payments/view", "edcBillPayCreditDtls")


def load_lc(bank: Bank, views: dict, lc: dict) -> None:
    """Limits and collateral. Six operations give a collateral's details, one for each kind, and name the
    same thing in different ways: lc["aliases"] says which names are one thing (see fm_lc.py)."""
    aliases = lc["aliases"]

    def first(node, names):
        return next((node[n] for n in names if isinstance(node, dict) and node.get(n) is not None), None)

    def named(node, alias: str) -> dict:
        return {name: first(node, real) for name, real in aliases[alias].items() if not name.startswith("_")}

    for item in bank.pages("col_list", "/collateral/list", {"BusinessStatus": "1"}, "collateralListDetails"):
        ref, kind = item["collateralReference"], lc["detail_operations"].get(str(item["collateralType"]))
        detail = bank.get(f"col_{ref}", kind["path"].replace("{collateralReference}", str(ref)), {}) if kind else {}
        if detail.get("_failed") or detail.get("errorDetails"):
            detail = {}
        owners = [named(o, "COLO") for o in first(detail, aliases["COLO"]["_list"]) or []]
        ctx = {LC_LIST: {}, (LC_LIST, "collateralListDetails[]"): item, "COLO": owners[0] if owners else {}, "COLL": {},
               "COLM": named(first(detail, aliases["COLM"]["_object"]) or {}, "COLM")}
        views["CLTRL_BASIC_DETAILS_VIEW"].add(ctx)
        for number, owner in enumerate(owners, start=1):
            views["CLTRL_OWNER_DETAILS_VIEW"].add({**ctx, "COLO": owner, "row_number": number})
        for number, link in enumerate(first(detail, aliases["COLL"]["_list"]) or [], start=1):
            views["CLTRL_ENTITY_LINKAGE_VIEW"].add({**ctx, "COLL": named(link, "COLL"), "row_number": number})
        if not detail:
            continue
        view, list_name = LC_KIND[item["collateralType"]]
        ctx[kind["operation"]] = detail
        if list_name is None:
            views[view].add(ctx)
        for number, part in enumerate(detail.get(list_name) or [] if list_name else [], start=1):
            views[view].add({**ctx, (kind["operation"], list_name + "[]"): part, "row_number": number})

    for item in bank.pages("lim_list", "/riskManagement/limit/details", {}, "limitDetails"):
        view = bank.get(f"lim_{item['limitref']}", f"/riskManagement/limit/details/{item['limitref']}", {})
        if view.get("_failed") or view.get("errorDetails"):
            view = {}
        limit = view.get("limit") or {}
        on, on_kind = limit.get("limitonno"), limit.get("limitontyp")  # 1: the limit is on a customer; 4: on an account
        views["LIMIT_DETAILS_VIEW"].add({LIMIT_LIST: {}, (LIMIT_LIST, "limitDetails[]"): item, LIMIT_VIEW: view},
                                        {"PARTY_ID": on if on_kind == 1 else None, "ACCOUNT_REF": on if on_kind == 4 else None})


def load_reference(bank: Bank, views: dict, branches: dict) -> None:
    """Banks, products with their currencies and interest conditions, exchange rates, and the branches
    that the loaded accounts and loans name. Owner's decision: the product id is the instrument id."""
    for item in bank.pages("banks", "/bankstructure/bank/list", {}, "data"):
        views["BANK_MASTER_VIEW"].add({BANKS: {}, (BANKS, "data[]"): item})
    for item in bank.pages("fx", "/marketInformation/exchangeRatesAsOnDate", {}, "exchangeRate"):
        views["EXCHANGE_RATE_VIEW"].add({EXCHANGE_RATES: {}, (EXCHANGE_RATES, "exchangeRate[]"): item})
    seen = set()
    # The product list needs a customer: it is asked for the demo customer of the field map.
    for product in bank.pages("products", "/referenceData/product/list", {"CustomerID": str(KNOWN_CUSTOMER)}, "product"):
        instrument = str(product.get("instrumentId"))
        ctx = {PRODUCTS: {}, (PRODUCTS, "product[]"): product, "instrument": instrument}
        views["PRODUCT_VIEW"].add(ctx)
        if instrument in seen:
            continue  # two products share this instrument: its currencies and interest were fetched already
        seen.add(instrument)
        currencies = bank.pages(f"prodcur_{instrument}", "/productSetUp/productCurrency/list",
                                {"instrumentId": instrument, "currencyRestart": "0", "instrumentRestart": "0"}, "data")
        for item in currencies:
            views["PRODUCT_CURRENCY_VIEW"].add({**ctx, PRODUCT_CURRENCIES: {}, (PRODUCT_CURRENCIES, "data[]"): item})
        interest = bank.get(f"prodint_{instrument}", "/productSetUp/instruments/currencyInterest/list",
                            {"instrumentReference": instrument, "pageNum": "1", "pageSize": str(PAGE)})
        status = (interest.get("moCurrencyInterestResponse") or [None])[0]
        for item in interest.get("currencyInterestResponse") or []:
            views["CURRENCY_INTEREST_VIEW"].add({**ctx, PRODUCT_INTEREST: {}, (PRODUCT_INTEREST, "currencyInterestResponse[]"): item,
                                                 (PRODUCT_INTEREST, "moCurrencyInterestResponse[]"): status})
    for branch_id in sorted(branches):
        account, loan = branches[branch_id].get("account") or {}, branches[branch_id].get("loan")
        if loan is None:  # the branch is named by an account only: take what the account answer has
            loan = {"branchId": account.get("branchId"), "branchName": account.get("branchName"), "ifscCode": account.get("ifsCcode")}
        views["BRANCH_MASTER_VIEW"].add({LOAN_IB: {}, (LOAN_IB, "loanDetailsResponse[]"): loan, ADDR: {"accountDetailsWithAddress": account}})


def load_loans(bank: Bank, views: dict, customer: int, cap: int, branches: dict) -> None:
    """The loans of one customer: one list call, then six calls for each loan. Owner's decisions of
    2026-11-30: the loan's key is the loan id with position type 12; key columns that the bank does not
    give are numbered here, in a fixed order, so that a rerun gives a row the same number."""
    def number(items: list, *fields: str) -> list:
        return list(enumerate(sorted(items, key=lambda i: tuple(str(i.get(f)) for f in fields)), start=1))

    loans = bank.pages(f"loans_{customer}", f"/loans/enquiry/loanList/{customer}", {}, "loanListResponse")
    if not loans:
        return  # no loan: no balance list call
    balances = by_reference(bank.pages(f"loanbals_{customer}", f"/loans/listWithBalance/{customer}", {}, "loanAccountList"), "loanReference")
    for position, loan in enumerate(loans):
        ref = str(loan["loanReference"])
        if position >= cap and not (CACHE / f"loandet_{ref}.json").exists():
            views["LOAN_ACCOUNT_VIEW"].skipped["over the cap of loans for a customer"] += 1
            continue  # not fetched: a shared demo bank, and a sample is enough
        details = bank.get(f"loandet_{ref}", f"/loans/details/{ref}", {})
        ctx = {LOAN_LIST: {}, (LOAN_LIST, "loanListResponse[]"): loan, LOAN_DETAILS: details, "loan_ref": ref, "customer": customer,
               LOAN_BALANCES: {}, (LOAN_BALANCES, "loanAccountList[]"): balances.get(ref)}
        for view in ("LOAN_ACCOUNT_VIEW", "LOAN_CONTRACT_VIEW", "APPLICATION_DETAILS_VIEW"):
            views[view].add(ctx)
        for count, item in number(details.get("accountRelations") or [], "customerReference", "relationType"):
            views["LOAN_HOLDER_VIEW"].add({**ctx, (LOAN_DETAILS, "accountRelations[]"): item, "row_number": count})
        for count, item in number(details.get("interestDetails") or [], "interestCategory", "interestRateType"):
            views["LOAN_INTEREST_DETAILS_VIEW"].add({**ctx, (LOAN_DETAILS, "interestDetails[]"): item, "row_number": count})
        banking = bank.get(f"loanib_{ref}", f"/loans/loan/detailsIB/{ref}", {"loanReference": ref, "primaryBorrowerId": str(customer)})
        for item in (banking.get("loanDetailsResponse") or [])[:1]:
            if item.get("branchId") is not None:
                branches.setdefault(str(item["branchId"]), {}).setdefault("loan", item)
            views["LOAN_LOC_BALANCE_VIEW"].add({**ctx, LOAN_IB: {}, (LOAN_IB, "loanDetailsResponse[]"): item})
        schedule = bank.get(f"loandisb_{ref}", f"/loans/disbursement/view/{ref}", {})
        for item in schedule.get("moDisbursementSchedule") or []:
            views["LOAN_DISBURSEMENT_SCHEDULE_VIEW"].add({**ctx, LOAN_DISB: schedule, (LOAN_DISB, "moDisbursementSchedule[]"): item})
        events = bank.pages(f"loansch_{ref}", f"/loans/repaymentSchedule/{ref}", {"repayOption": "1"}, "repaymentEvents")
        for count, item in number(events, "dueDt"):
            views["REPAYMENT_SCHEDULE_VIEW"].add({**ctx, LOAN_SCHEDULE: {}, (LOAN_SCHEDULE, "repaymentEvents[]"): item, "row_number": count})
        history = bank.pages(f"loanhist_{ref}", "/loans/repaymentHistory", {"loanAccountReference": ref, "customerReference": str(customer)}, "loanrepaymentHistory")
        for count, item in number(history, "executionDate", "transactionReference"):
            views["REPAYMENT_MASTER_VIEW"].add({**ctx, LOAN_HISTORY: {}, (LOAN_HISTORY, "loanrepaymentHistory[]"): item, "row_number": count})
        transactions = bank.pages(f"loantxn_{ref}", f"/loans/enquiry/transactionList/{ref}", {"FromDate": STATEMENT["fromDate"], "ToDate": STATEMENT["toDate"]},
                                  "transactionListDetailsResponseArray")
        for count, item in number(transactions, "txnDt", "bookingId"):
            # The position type is in the id (12 for a loan), so a loan's id never equals an account's id, which starts with its position number.
            movement_id = int(loan["pos_Typ"]) * 10**12 + int(loan["loanId"]) * 1_000_000 + count
            views[LOAN_MOVEMENTS].add({**ctx, LOAN_TXN: {}, (LOAN_TXN, "transactionListDetailsResponseArray[]"): item}, {"MOVEMENT_ID": movement_id})


def by_reference(items: list, field: str = "accountReference") -> dict:
    return {str(i.get(field)): i for i in items}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--customers", type=int, default=50)
    parser.add_argument("--max-calls", type=int, default=800)
    parser.add_argument("--no-codes", action="store_true")
    parser.add_argument("--ids", default="", help="customer ids, separated by commas; added to the ids in customer_ids.txt")
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--loans", action="store_true", help="also load the loan views and the BSPL code list of field_map_loans.json")
    parser.add_argument("--tf", action="store_true", help="also load the trade finance views of field_map_tf.json")
    parser.add_argument("--deposits", action="store_true", help="also load the term deposit views of field_map_deposits.json")
    parser.add_argument("--reference", action="store_true", help="also load the reference lists of field_map_reference.json")
    parser.add_argument("--lc", action="store_true", help="also load the limit and collateral views of field_map_lc.json")
    parser.add_argument("--loans-per-customer", type=int, default=10, help="fetch at most this many loans for a customer; saved loans are always loaded")
    parser.add_argument("--more", action="store_true", help="also load the six views of field_map_more.json that need calls of their own")
    args = parser.parse_args()

    spec = json.loads((HERE / "field_map.json").read_text(encoding="utf-8"))["views"]
    more = json.loads((HERE / "field_map_more.json").read_text(encoding="utf-8"))["views"]
    spec.update({name: view for name, view in more.items() if args.more or name not in NEED_CALLS})
    if args.loans:
        loans = json.loads((HERE / "field_map_loans.json").read_text(encoding="utf-8"))["views"]
        spec.update({(LOAN_MOVEMENTS if name == "MOVEMENT_VIEW" else name): view for name, view in loans.items() if view["load"] == "yes"})
    bank = Bank(args.refresh, args.max_calls)
    conn = prepare_database()

    codes = [] if args.no_codes else bank.pages("codes", "/referenceData/systemcodes/list", {}, "data")
    code_ids, code_values = {}, {}
    for row in codes:
        code_ids.setdefault(row.get("codeName"), row.get("codeId"))
        key = (row.get("codeName"), str(row.get("codeValue")))
        code_values[key] = min(code_values.get(key, row.get("codeId")), row.get("codeId"))
    if args.deposits:
        deposits = json.loads((HERE / "field_map_deposits.json").read_text(encoding="utf-8"))["views"]
        spec.update({(DEPOSIT_MOVEMENTS if name == "MOVEMENT_VIEW" else name): view for name, view in deposits.items() if view["load"] == "yes"})
    tf_ops: dict = {}  # path in the spec -> operationId, as the sources of field_map_tf.json name it
    if args.tf:
        tf = json.loads((HERE / "field_map_tf.json").read_text(encoding="utf-8"))["views"]
        spec.update({name: view for name, view in tf.items() if view["load"] == "yes"})
        tf_ops = {o["path"]: op for view in tf.values() for op, o in view["operations"].items()}
    if args.reference:
        reference = json.loads((HERE / "field_map_reference.json").read_text(encoding="utf-8"))["views"]
        spec.update({name: view for name, view in reference.items() if view["load"] == "yes"})
    lc: dict = {}
    if args.lc:
        lc = json.loads((HERE / "field_map_lc.json").read_text(encoding="utf-8"))
        spec.update(lc["views"])
    views = {name: View(name.split("/")[0], spec[name], conn, code_ids, code_values) for name in spec}
    branches: dict = {}  # branch id -> the account answer and the loan answer that name it
    for row in codes:
        views["SYSTEM_CODES_VIEW"].add({CODES_OP: {}, (CODES_OP, "data[]"): row})

    ids_file = HERE / "customer_ids.txt"  # one id on each line; kept so that a rerun loads the same customers
    known = ids_file.read_text(encoding="utf-8").split() if ids_file.exists() else []
    given = list(dict.fromkeys(known + [i for i in re.split(r"[\s,]+", args.ids) if i]))
    if any(not i.isdigit() for i in given):
        raise SystemExit("A customer id must be a number.")
    if given:
        ids_file.write_text(" ".join(given), encoding="utf-8")
    countries: set = set()  # every country code in the loaded rows, for the country directory
    customers = list(dict.fromkeys([KNOWN_CUSTOMER] + [int(i) for i in given])) if given else choose_customers(bank, args.customers)
    for customer in customers:
        def fill(template: tuple, **names) -> tuple:
            name, path, query = template
            return name.format(**names), path.format(**names), {k: v.format(**names) for k, v in query.items()}

        ctx = {op: bank.get(*fill(t, c=customer)) for op, t in PER_CUSTOMER.items()}
        ctx["customer"] = customer
        details = ctx[DET]
        if not details.get("_failed"):
            views["PARTY_VIEW"].add(ctx)
            for item in details.get("addressDetailsMultirow") or []:
                views["ADDRESS_DETAILS_VIEW"].add({**ctx, (DET, "addressDetailsMultirow[]"): item})
                countries.add(item.get("countryCode"))
            if details.get("contactDetails"):
                views["ADDRESS_CONTACT_DETAILS_VIEW"].add({**ctx, "row_number": 1})
            # A fixed order, so that a rerun gives a row the same number.
            identifications = sorted(details.get("identificationDetails") or [], key=lambda i: (str(i.get("identifierType")), str(i.get("identifierValue"))))
            for number, item in enumerate(identifications, start=1):
                views["IDENTIFICATION_DETAILS_VIEW"].add({**ctx, (DET, "identificationDetails[]"): item, "row_number": number})
                countries.add(item.get("issueCountry"))
            documents = sorted(details.get("documentDetails") or [], key=lambda i: (str(i.get("documentCode")), str(i.get("documentPurpose")), str(i.get("documentLevel"))))
            for number, item in enumerate(documents, start=1):
                views["DOCUMENT_DETAILS_VIEW"].add({**ctx, (DET, "documentDetails[]"): item, "row_number": number})
            if args.more:
                for item in bank.pages(f"risk_{customer}", "/customerManagement/customer/riskRatingDetails", {"CustomerID": str(customer)}, "riskRatingDetails"):
                    views["BP_RISK_PROFILE_VIEW"].add({RISK: {}, (RISK, "riskRatingDetails[]"): item})
                for item in bank.pages(f"fatca_{customer}", f"/customerManagement/customer/{customer}/fatcaDetails/retail", {}, "retailFatcaDetailsResponse"):
                    views["FATCA_DETAILS_VIEW"].add({FATCA: {}, (FATCA, "retailFatcaDetailsResponse[]"): item})
                    countries.update(item.get(k) for k in ("nationality", "countryofBirth", "countryOfTaxResidency1"))
        if args.deposits and not details.get("_failed"):
            load_deposits(bank, views, customer)
        if args.loans and not details.get("_failed"):
            load_loans(bank, views, customer, args.loans_per_customer, branches)
        accounts = bank.pages(f"accts_{customer}", "/accountManagement/account/list", {"CustomerID": str(customer), "BalanceRequired": "1"}, "customerAccountList")
        if not accounts:
            continue  # no account: no balance call
        balances = by_reference(bank.pages(f"bals_{customer}", "/accountManagement/account/balanceList", {"CustomerID": str(customer)}, "accountBalanceList"))
        for account in accounts:
            ref = str(account["accountReference"])
            actx = {ACCOUNT_LIST: {}, (ACCOUNT_LIST, "customerAccountList[]"): account, "account_ref": ref}
            for op, template in PER_ACCOUNT.items():
                actx[op] = bank.get(*fill(template, a=ref))
            mandate = (actx["AMET0316GetAcntDtlsW_POSTUsingGET"].get("mandateHistoryMultirow") or [None])[0]
            actx[("AMET0316GetAcntDtlsW_POSTUsingGET", "mandateHistoryMultirow[]")] = mandate
            actx[BALANCE_LIST] = {}
            actx[(BALANCE_LIST, "accountBalanceList[]")] = balances.get(ref)
            views["ACCOUNT_VIEW"].add(actx)
            if ref in balances:
                views["ACCOUNT_BALANCES_VIEW"].add(actx)
            if mandate is None:
                continue  # no account key: its movements cannot be keyed either
            actx["customer"] = customer
            wrapper = actx[ADDR].get("accountDetailsWithAddress") or {}
            if wrapper.get("branchId") is not None:
                branches.setdefault(str(wrapper["branchId"]), {}).setdefault("account", wrapper)
            # Owner's decision: "effective from" is the valid-from date of the customer's address with the same purpose.
            same_purpose = [a for a in (details.get("addressDetailsMultirow") or []) if str(a.get("addressPurpose")) == str(wrapper.get("addressPurpose"))]
            views["ACCOUNT_ADDRESS_VIEW"].add({**actx, DET: details, (DET, "addressDetailsMultirow[]"): same_purpose[0] if same_purpose else None})
            for item in actx[REL].get("accountRelationsResponse") or []:
                views["ACCOUNT_RELATIONS_VIEW"].add({**actx, (REL, "accountRelationsResponse[]"): item})
            history_rows = sorted(actx[REL].get("mandateHistoryMultirow") or [], key=lambda i: str(i.get("validFrom")))
            for number, item in enumerate(history_rows, start=1):
                # The id is the only key column of this view, so it must differ between accounts.
                views["ACCOUNT_OPERATIONS_MANDATE_VIEW"].add({**actx, "row_number": int(mandate["posNum"]) * 1000 + number,
                                                              (REL, "mandateHistoryMultirow[]"): item})
            if args.more:
                matrix = bank.pages(f"matrix_{ref}", f"/accountManagement/accountManagement/account/mandateMatrix/{ref}", {}, "mandateMatrix")
                for number, item in enumerate(sorted(matrix, key=lambda i: (str(i.get("transactionType")), str(i.get("thresholdAmt")))), start=1):
                    views["ACCOUNT_MANDATE_VIEW"].add({**actx, MATRIX: {}, (MATRIX, "mandateMatrix[]"): item, "row_number": number})
                # ponytail: one page of 500 interest steps for an account. Page it when an account has more.
                interest = bank.get(f"interest_{ref}", "/accountManagement/account/interestCondition", {"accountReference": ref, "pageNum": "1", "pageSize": str(PAGE)})
                masters = {m.get("interestConditionNumber"): m for m in interest.get("interestConditionMaster") or []}
                for item in interest.get("interestConditionDetail") or []:
                    views["ACCOUNT_INTEREST_CONDITION_VIEW"].add({**actx, INTEREST: {}, (INTEREST, "interestConditionDetail[]"): item,
                                                                  (INTEREST, "interestConditionMaster[]"): masters.get(item.get("interestConditionNumber"))})
                for item in bank.pages(f"blocks_{ref}", f"/accountManagement/account/blockList/{ref}", {}, "blockList"):
                    views["CASH_BLOCKS_VIEW"].add({**actx, BLOCKS: {}, (BLOCKS, "blockList[]"): item})
            statement = bank.pages(f"stmt_{ref}", f"/accountManagement/account/CASATransactions/{ref}", STATEMENT, "casaBalanceStatement")
            history = defaultdict(list)
            if statement:
                for item in bank.pages(f"hist_{ref}", f"/accountManagement/account/transactionHistory/{ref}", {}, "transactionHistory"):
                    history[(item.get("transactionRef"), item.get("debitCreditFlag"), str(item.get("movementAmount")))].append(item)
            # Oldest first, so that a movement keeps its number when newer rows arrive. The statement is newest first.
            ordered = sorted(reversed(statement), key=lambda r: str(r.get("transactionDate")))
            for number, line in enumerate(ordered, start=1):
                same = history[(line.get("transactionRef"), line.get("debitCreditFlag"), str(line.get("amount")))]
                mctx = {**actx, STATEMENT_OP: {}, (STATEMENT_OP, "casaBalanceStatement[]"): line,
                        HISTORY_OP: {}, (HISTORY_OP, "transactionHistory[]"): same.pop() if same else {"entityCode": HEADERS["entity"]}}
                views["MOVEMENT_VIEW"].add(mctx, {"MOVEMENT_ID": int(mandate["posNum"]) * 1_000_000 + number})

    if args.more:
        for code in sorted(c for c in countries if isinstance(c, str) and len(c) == 2):
            for item in bank.pages(f"country_{code}", f"/referenceData/directory/details/{code}", {}, "countryDirectory"):
                views["COUNTRY_DIRECTORY_VIEW"].add({COUNTRY: {}, (COUNTRY, "countryDirectory[]"): item})

    if args.reference:
        load_reference(bank, views, branches)
    if args.tf:
        load_tf(bank, views, tf_ops)
    if args.lc:
        load_lc(bank, views, lc)
    if args.loans:
        for item in bank.pages("bspl", "/financialAccounting/bsplList", {}, "bsplList"):
            views["BSPL_CODE_VIEW"].add({BSPL: {}, (BSPL, "bsplList[]"): item})
    # One table, several maps: the loan and deposit rows are written with the account rows.
    for extra in [name for name in views if "/" in name]:
        movements = views.pop(extra)
        for key, row in movements.rows.items():
            if key in views["MOVEMENT_VIEW"].rows:
                movements.skipped["key seen twice"] += 1
            else:
                views["MOVEMENT_VIEW"].rows[key] = row
        print(f"{extra}: {len(movements.rows)} rows | left out: {dict(movements.skipped)} | values that did not fit: {dict(movements.bad)}")

    print(f"calls made: {bank.calls} | calls the bank refused: {len(bank.failed)} {bank.failed[:8]}")
    for name, view in views.items():
        if name == "SYSTEM_CODES_VIEW" and args.no_codes:
            continue
        filled = sorted({c for row in view.rows.values() for c, v in row.items() if v is not None})
        print(f"{name}: {len(view.rows)} rows, {len(filled)} columns with a value, checksum {view.write(conn)}"
              f" | rows left out: {dict(view.skipped)} | values that did not fit: {dict(view.bad)}")
    conn.commit()
    conn.close()


if __name__ == "__main__":
    main()
