"""Builds field_map.json and field_map_report.md from the workbook columns and the hand-made mapping below.
Run from the repo root: sql_runtime/.venv/Scripts/python.exe sql_data/edl/fm_build.py
Sources come from the spec's response schema and are checked against the real responses saved in api_samples/ (see real())."""
import json
from collections import Counter
import openpyxl

WB = "sql_data/edl/workbook.xlsx"
OUT = "sql_data/edl/"

# operation aliases -> operationId + root json path
A = {
    "LIST": "AMET0319FetchAcntLstUsingGET.customerAccountList[]",
    "VIEW": "RSTETViewAcntActv_POSTUsingGET.account",
    "ADDR": "AMET2020GetAcntDetails_wrapperUsingGET.accountDetailsWithAddress",
    "BAL": "AMET0395GetAcntUsrBlncsUsingGET.accountBalanceList[]",
    "ENT": "AMETGetAccountDetails_POSTUsingGET.accountDetailsForEnterpriseChannel",
    "BASIC": "CBPETGetAccountDetailsUsingGET.accountDetail.account",
    "REL": "AMET0316GetAcntDtlsW_POSTUsingGET",
    "STM": "AMET8290AcntBalStatmntUsingGET.casaBalanceStatement[]",
    "HIST": "CBCET2001CalcRNGBalUsingGET.transactionHistory[]",
    "DET": "CBPET0106GetBPDetailsUsingGET",
    "SYS": "QZET0403FtchSysCodes_POSTUsingGET.data[]",
}

# operationId -> saved real response in api_samples/
SAMPLES = {
    "AMET0319FetchAcntLstUsingGET": "account_list", "RSTETViewAcntActv_POSTUsingGET": "account_view_other",
    "AMET2020GetAcntDetails_wrapperUsingGET": "account_wrapper", "AMET0395GetAcntUsrBlncsUsingGET": "balance_list",
    "AMETGetAccountDetails_POSTUsingGET": "account_enterprise", "CBPETGetAccountDetailsUsingGET": "account_details",
    "AMET0316GetAcntDtlsW_POSTUsingGET": "account_relations", "AMET8290AcntBalStatmntUsingGET": "casa_statement_2030",
    "CBCET2001CalcRNGBalUsingGET": "txn_history", "CBPET0106GetBPDetailsUsingGET": "customer_details",
    "QZET0403FtchSysCodes_POSTUsingGET": "syscodes_accstat", "CBPETGetAccountBalanceUsingGET": "account_balance",
    "CBPET0105BPQBEUsingGET": "customer_list_1", "QZETGetSysCodeDefn_POSTUsingGET": "syscodes_defn",
}

OPS = {
    "AMET0319FetchAcntLstUsingGET": ("GET", "/accountManagement/account/list", "CustomerID or IdentifierValue or AccountReference (the spec says optional; the real API answers HTTP 400 without one); pageNum, pageSize optional"),
    "RSTETViewAcntActv_POSTUsingGET": ("GET", "/accountManagement/account/view", "accountReference (query, required). Real data: HTTP 400 NO_DATA_FOUND for the demo account, HTTP 200 for another account of the same customer"),
    "AMET2020GetAcntDetails_wrapperUsingGET": ("GET", "/accountManagement/account/accountDetailsWithAddress/{accountReference}", "accountReference (path, required)"),
    "AMET0395GetAcntUsrBlncsUsingGET": ("GET", "/accountManagement/account/balanceList", "CustomerID (query, required); pageNum, pageSize, balanceOnDate optional"),
    "AMETGetAccountDetails_POSTUsingGET": ("GET", "/accountManagement/account/enterpriseaccountdetails", "AccountReference (query, required)"),
    "CBPETGetAccountDetailsUsingGET": ("GET", "/accountManagement/account/details/{accountReference}", "accountReference (path, required)"),
    "AMET0316GetAcntDtlsW_POSTUsingGET": ("GET", "/accountManagement/accountManagement/account/accountRelations/{accountReference}", "accountReference (path, required)"),
    "CBPETGetAccountBalanceUsingGET": ("GET", "/accountManagement/account/balanceDetails/{accountReference}", "accountReference (path, required)"),
    "AMET8290AcntBalStatmntUsingGET": ("GET", "/accountManagement/account/CASATransactions/{accountReference}", "accountReference (path), balanceType, fromDate, toDate (query, YYYYMMDD) required; pageNum, pageSize optional. The dates are bank dates: the demo rows are in 2030 and 2031"),
    "CBCET2001CalcRNGBalUsingGET": ("GET", "/accountManagement/account/transactionHistory/{accountReference}", "accountReference (path, required); fromDate, toDate, pageNum, pageSize optional"),
    "CBPET0106GetBPDetailsUsingGET": ("GET", "/customerManagement/customer/details", "CustomerID (query; optional in the spec, needed in practice)"),
    "CBPET0105BPQBEUsingGET": ("GET", "/customerManagement/customer/list/{customerCategory}", "customerCategory (path, required: 1 individual, 2 company); pageNum, pageSize optional"),
    "QZET0403FtchSysCodes_POSTUsingGET": ("GET", "/referenceData/systemcodes/list", "none required; CodeName, pageNum, pageSize optional"),
    "QZETGetSysCodeDefn_POSTUsingGET": ("GET", "/referenceData/systemcodes/definitionList", "none required; pageNum, pageSize optional"),
}

VIEW_OPS = {
    "ACCOUNT_VIEW": ["AMET0319FetchAcntLstUsingGET", "RSTETViewAcntActv_POSTUsingGET", "AMET2020GetAcntDetails_wrapperUsingGET",
                     "AMET0395GetAcntUsrBlncsUsingGET", "AMETGetAccountDetails_POSTUsingGET", "CBPETGetAccountDetailsUsingGET",
                     "AMET0316GetAcntDtlsW_POSTUsingGET"],
    "ACCOUNT_BALANCES_VIEW": ["AMET0395GetAcntUsrBlncsUsingGET", "AMET2020GetAcntDetails_wrapperUsingGET", "AMET0316GetAcntDtlsW_POSTUsingGET",
                              "AMET0319FetchAcntLstUsingGET", "CBPETGetAccountBalanceUsingGET"],
    "PARTY_VIEW": ["CBPET0105BPQBEUsingGET", "CBPET0106GetBPDetailsUsingGET"],
    "MOVEMENT_VIEW": ["AMET8290AcntBalStatmntUsingGET", "CBCET2001CalcRNGBalUsingGET", "AMET2020GetAcntDetails_wrapperUsingGET", "AMET0316GetAcntDtlsW_POSTUsingGET"],
    "SYSTEM_CODES_VIEW": ["QZET0403FtchSysCodes_POSTUsingGET", "QZETGetSysCodeDefn_POSTUsingGET"],
}

WHY = {
    "ACCOUNT_VIEW": "Family ACCOUNT. One row for each account (key: pos type, pos id, sub id); 101 columns of master data.",
    "ACCOUNT_BALANCES_VIEW": "Family ACCOUNT. The only view with total, available and blocked balance for each account.",
    "PARTY_VIEW": "Family CUSTOMER_PARTY. One row for each party (key: PARTY_ID); 184 columns of master data.",
    "MOVEMENT_VIEW": "Family MOVEMENT. One row for each posting on an account (amount, debit/credit flag, dates, narration). "
                     "The RETAIL_TRANSACTION views hold one transaction type each (transfers, cards, banker cheques), so they are not the main view.",
    "SYSTEM_CODES_VIEW": "Family STATIC_REFERENCE_DATA. Key CODE_ID, CODE_VAL, LNG_CODE; all code pairs join to it.",
}

S, L, G = "sure", "likely", "guess"
POS_NOTE = ("Real data: the mandate history row of the account relations operation gives posNum 101850, posType 1, subaccountId 1 for the demo account. "
            "The basic details operation gives the same pair as accountSchema.secondaryIdentification = '1-101850' (pos type, dash, pos id). "
            "The view account operation gives account.pos_Id, but it answered HTTP 400 for the demo account and 200 for another one.")
SUB_NOTE = ("Real data: subaccountId = 1 in the mandate history row of the demo account. No other operation returns a sub account id, "
            "and it is not known if every account has a mandate history row. Ask whether 1 is right for all customer accounts.")

M = {}
M["ACCOUNT_VIEW"] = {
    "ACCOUNT_IBAN": ("LIST.ibanNumber", S, "In the demo data it holds the same value as the account reference."),
    "PRODUCT_ID": ("LIST.instrumentId", L, "Real data: LIST.instrumentId (5237) = ADDR.instrumentId = VIEW.instrmntId = BAL.productId. LIST.productId is another number (1037). Which one the EDL wants is open."),
    "BSPL_ID": ("LIST.bsplcodeid", L, "Real value '100007'; null for some accounts."),
    "ACCOUNT_TYPE_VAL": ("LIST.accountEntityType", L, "Real values 40 (savings) and 48 (current); the same as ADDR.typeOfAccount and BAL.accountType."),
    "ACCOUNT_REF": ("LIST.accountReference", S, ""),
    "ACCOUNT_NAME": ("ADDR.accountName", S, "BAL.accountName is null in the real data."),
    "ACCOUNT_USAGE_VAL": ("LIST.accountUsage", S, "Domain d_AccUsage. Returned as text ('1')."),
    "ACCOUNT_PRODUCT": ("LIST.instrumentShortName", S, "Real value 'A_Basic_Account'."),
    "ACCOUNT_CURRENCY": ("LIST.currency", S, ""),
    "ACCOUNT_STATUS_VAL": ("LIST.status", S, "Domain d_AccStat. Real values 1, 2, 4, 16; LIST.statusDescription gives the text."),
    "PRODUCT_TYPE_VAL": ("ADDR.instrumnetType", S, "Domain d_InstrTyp; real value 34. The field name is spelled instrumnetType. BAL.instrumentType returns 1 in real data, so it is not this value."),
    "PARTY_ID": ("LIST.customerReference", S, ""),
    "PARTY_NAME": ("BAL.accountHolderName", L, ""),
    "ENTITY_ID": ("LIST.entityCode", S, ""),
    "BRANCH_CODE": ("ADDR.branchId", S, ""),
    "BRANCH_NAME": ("ADDR.branchName", S, ""),
    "BUSINESS_STATUS_VAL": ("LIST.bussinessStatus", S, "Domain d_BsnsStats. Real values 11 and 23. The field name is spelled bussinessStatus."),
    "SALARTY_ACCOUNT_FLAG": ("ADDR.accountSubType", G, "Derived from the sub type, not a yes/no field. BASIC.accountSubType is text ('CurrentAccount') in real data, not a code as the spec says."),
    "CHEQUEBOOK_ALLOWED": ("BAL.chequeBookAllowed", S, "1 yes, 2 no."),
    "ACCOUNT_OPEN_DATE": ("LIST.openingDate", S, "Format YYYYMMDD. The view account operation returns the same date with a time (YYYYMMDDHHMMSS)."),
    "ACCOUNT_CLOSE_DATE": ("ADDR.closingDate", S, ""),
    "NEXT_CREDIT_INT_DATE": ("ADDR.nextInterestApplicationDate", G, "The API has one next interest date and does not say credit or debit."),
    "ACCOUNT_PORTFOLIONUMBER": ("LIST.portfolioId", L, ""),
    "ACCOUNT_MANAGER": ("ENT.rm", G, "rm is the relation manager; it is 0 for the demo account."),
    "RELATIONSHIP_MANAGER": ("ENT.rm", L, "0 for the demo account."),
    "GROUP_ID": ("LIST.groupId", L, ""),
    "EXTERNAL_REFERENCE_1": ("VIEW.externalReferenceNum", L, "Real data: it holds the account number, as the EDL text says. The view account operation fails for some accounts; then use the account reference."),
    "ACNT_POS_TYPE_VAL": ("REL.mandateHistoryMultirow[].posType", S, POS_NOTE + " ADDR.accountType and LIST.accountType give the same value (1)."),
    "ACNT_POS_ID": ("REL.mandateHistoryMultirow[].posNum", S, POS_NOTE),
    "ACNT_SUB_ID": ("REL.mandateHistoryMultirow[].subaccountId", L, SUB_NOTE),
    "LAST_MODIFIED_DATE": ("BAL.lastUpdateDate", G, ""),
    "FA_CLASSIFICATION_VAL": ("VIEW.faClassification", L, "For general ledger and nostro accounts."),
    "ACCOUNT_NICK_NAME": ("BASIC.nickName", S, "LIST.shortName holds the same value."),
    "BRANCH_NUMBER": ("ADDR.branchId", G, "No description in the workbook; assumed the same as BRANCH_CODE."),
    "ADDRESS_LVL_IND": ("ADDR.accountAddressDescription", G, "No description in the workbook. Real value 'Customer Level Address'."),
}
M["ACCOUNT_BALANCES_VIEW"] = {
    "ACCOUNT_REF": ("BAL.accountReference", S, ""),
    "ACCOUNT_IBAN": ("BAL.iban", S, ""),
    "ACNT_POS_ID": ("REL.mandateHistoryMultirow[].posNum", S, POS_NOTE + " The balance operations do not return it; one extra call for each account."),
    "ACNT_POS_TYPE_VAL": ("REL.mandateHistoryMultirow[].posType", S, "ADDR.accountType gives the same value (1)."),
    "ACCOUNT_SUB_ID": ("REL.mandateHistoryMultirow[].subaccountId", L, SUB_NOTE),
    "ENTITY_ID": ("LIST.entityCode", S, "Joined on the account reference; also the entity header of the request."),
    "PARTY_ID": ("BAL.customerReference", S, "Primary owner of the account."),
    "PARTY_NAME": ("BAL.accountHolderName", L, ""),
    "TOTAL_BALANCE": ("BAL.currentBalance", L, "Ledger balance. Real data: ENT.totalBalance is the available balance (ledger + limit - block), not the ledger balance."),
    "BLOCKED_AMOUNT": ("BAL.blockAmount", S, ""),
    "SANCTIONED_LIMIT": ("BAL.limitAmount", L, ""),
    "AVAILABLE_BALANCE": ("BAL.availableBalance", S, ""),
    "CURRENT_DR_BALANCE": ("BAL.currentBalance", G, "Derived: the ledger balance when it is negative (seen: -6011.0)."),
    "AVAILABLE_LIMIT": ("ADDR.effectiveLimit", G, "Real data: equal to the available balance, so it may not be the unused limit."),
    "ACCRUED_INTEREST": ("ADDR.accruedInterest", S, ""),
    "BALANCE_DATE": ("CBPETGetAccountBalanceUsingGET.accountBalanceDetails.balance.dateTime", G,
                     "BAL.creationDate is null in real data. The balance details operation returns dateTime ('20261130', the calendar date of the call); this field is not in the spec."),
    "BRANCH_CODE": ("ADDR.branchId", S, ""),
    "CURRENCY": ("BAL.currency", S, ""),
    "LAST_MODIFIED_DATE": ("BAL.lastUpdateDate", G, ""),
}
M["MOVEMENT_VIEW"] = {
    "ACCOUNT_REF": ("AMET8290AcntBalStatmntUsingGET.$request.path.accountReference", S, "The account the statement was asked for."),
    "ACCOUNT_INSTRUMENT_ID": ("ADDR.instrumentId", S, "From the account, joined on the account reference."),
    "ACCOUNT_INSTRUMENT_TYPE_VAL": ("ADDR.instrumnetType", S, "Domain d_InstrTyp; real value 34."),
    "TXN_POS_ID": ("STM.transactionId", S, "Real data: transactionRef is '271-10167' = transaction type, dash, transaction id, the same pattern as the account pos type and pos id."),
    "TXN_POS_TYPE_VAL": ("STM.transactionType", S, "Domain d_PosTyp; real value 271."),
    "ACCOUNT_SUB_ID": ("REL.mandateHistoryMultirow[].subaccountId", L, SUB_NOTE),
    "ACNT_POS_ID": ("REL.mandateHistoryMultirow[].posNum", S, POS_NOTE),
    "ACNT_POS_TYPE_VAL": ("REL.mandateHistoryMultirow[].posType", S, ""),
    "MOVEMENT_DESCRIPTION": ("STM.description", L, "Real value 'TREV 271-10167:Loan Repayment Reversal'."),
    "DEBIT_CREDIT_FLAG": ("STM.debitCreditFlag", S, "1 credit, 2 debit."),
    "MOVEMENT_AMT": ("STM.amount", S, "The history operation returns the same value as movementAmount."),
    "MOVEMENT_CRNCY": ("STM.currency", L, "The history operation calls it accountCurrency."),
    "TRANSACTION_DT": ("STM.transactionDate", S, ""),
    "VALUE_DT": ("STM.valueDate", S, ""),
    "ACCOUNTING_DT": ("STM.accountingDate", S, ""),
    "MOVEMENT_GEN_DT": ("HIST.transactionDateTime", L, "Real value '20240422110028': the calendar date and time of the posting (the bank date of the same row is 20310901)."),
    "MOVEMENT_GEN_TM": ("HIST.transactionDateTime", L, "The time part. STM.bookingTime (called Movement Generation Time in the spec) is null in every real row."),
    "TXN_COMPONENT_TYPE_VAL": ("STM.componentType", G, ""),
    "TXN_NARRATION": ("HIST.transactionDescription", G, "The API has one description (the same text as STM.description); the EDL has a description and a narration."),
    "ENTITY_ID": ("HIST.entityCode", S, "Also the entity header sent with the request."),
    "PRODUCT_ID": ("ADDR.instrumentId", G, "From the account."),
    "BRANCH_CODE": ("ADDR.branchId", G, "The branch of the account, not of the movement."),
    "BRANCH_NAME": ("ADDR.branchName", G, "The branch of the account, not of the movement."),
    "RECONCELIATION_REF": ("STM.reconciliationReferenceId", G, "Real data: every row holds the account number here, so it is probably not a reconciliation reference."),
    "SOURCE_CHANNEL": ("STM.transactionSource", G, ""),
    "DEBIT_CREDIT_FLAG_VAL": ("STM.debitCreditFlag", L, "Domain d_CrDrFlg."),
    "TRANSACTION_ID": ("STM.transactionRef", L, "Real value '271-10167'."),
}
D = "DET.customerDetails."
I = "DET.individualDetails."
C = "DET.corporateDetails."
M["PARTY_VIEW"] = {
    "PARTY_ID": (D + "customerId", S, "The customer list operation gives the same id as customer[].customerId."),
    "BRANCH_CODE": (D + "branchCode", L, ""),
    "PARTY_CTGRY_VAL": (D + "customerCategory", S, "1 individual, 2 company, 3 bank."),
    "PARTY_SUB_CTGRY_VAL": (D + "custSubLegalCtgry", S, "Spec description: BP_SUB_CTGRY."),
    "PARTY_TYPE_VAL": (D + "customerSubType", L, "Spec description: BP_TYPE."),
    "FAMILY_NAME": (D + "lastName", S, ""),
    "FRST_NAME": (I + "firstName", S, ""),
    "FRST_NAME_L01": (D + "firstNameLocalLang", L, ""),
    "MRTL_STAT_VAL": (I + "maritalStatus", S, ""),
    "SEX_IND_VAL": (I + "gender", S, ""),
    "DT_OF_BIRTH": (D + "dateOfOrigin", L, "One field for date of birth and date of incorporation."),
    "PARTY_TL_VAL": (I + "salutation", L, ""),
    "MDLE_NM": (D + "middleName", S, ""),
    "MDLE_NM_L01": (I + "middleNameLocalLang", L, "The EDL text says English, the name says language 1."),
    "MTHR_NM": (I + "motherName", S, ""),
    "BRTH_PLC": (I + "birthPlace", S, ""),
    "PARTY_NAME": (D + "customerName", S, ""),
    "NTNLTY1": (D + "nationality", S, ""),
    "DMCL": (D + "domicile", S, ""),
    "CNTRY_OF_RISK": (D + "countryOfRisk", S, ""),
    "EXT_REF_ID": (D + "externalReference", L, "CRM id."),
    "REGISTERED_ID": ("DET.identificationDetails[].identifierValue", G, "Which identifier type is the register id is not known."),
    "DATE_OF_DOBORDOI": (D + "dateOfOrigin", S, ""),
    "LEGAL_FORM_VAL": (C + "legalForm", S, ""),
    "FRST_RTNG_AGNCY_VAL": ("DET.custRiskRating[0].rating_Agency", L, "The API gives a list of ratings with no order rule."),
    "FRST_RTNG": ("DET.custRiskRating[0].rating", L, ""),
    "SCND_RTNG_AGNCY_VAL": ("DET.custRiskRating[1].rating_Agency", G, ""),
    "SCND_RTNG": ("DET.custRiskRating[1].rating", G, ""),
    "THRD_RTNG_AGNCY": ("DET.custRiskRating[2].rating_Agency", G, ""),
    "THRD_RTNG_VAL": ("DET.custRiskRating[2].rating", G, ""),
    "CUSTOMER_FLAG": (D + "customerRole", G, ""),
    "CUST_HOME_BRANCH_ID": (D + "branchCode", S, "Spec: customer's home branch."),
    "CUST_HOME_BRANCH_NAME": (D + "branchName", S, ""),
    "CUST_SEGMENT_VAL": (D + "customerSegment", S, "16 gold, 17 silver, 29 VIP."),
    "CUS_SEGMENT_VAL": (D + "customerSegment", G, "The EDL has two segment columns; the API has one."),
    "ACCOUNT_MNGR": (D + "relationshipmgr", G, ""),
    "STAT_CHG_DT": (D + "customerOpendate", G, "The EDL business name is Opening Date, the column name says status change."),
    "OPENING_DATE": (D + "customerOpendate", S, ""),
    "STATUS_VAL": (D + "status", S, "1 on hold, 4 active; the real data also has 13 and 14, which the spec does not explain."),
    "DT_OF_ORGN": (D + "dateOfOrigin", L, ""),
    "INDUSTRY_TYPE_VAL": (C + "cbbIndustryCode", G, ""),
    "COUNTRY_OF_INCORPORATION": (C + "countryOfIncorp", S, ""),
    "COUNTRY_OF_ACTIVITY": (C + "countryOfActivity", S, ""),
    "BLACK_LIST_INDICATOR": (D + "blackListedStatus", S, ""),
    "ENTITY_ID": (D + "entityCode", S, ""),
    "EXT_CUST_REF1": (D + "externalReference", G, ""),
    "FATHER_NAME": (I + "fatherName", S, ""),
    "TDS_ON_CASH_EXEMPT": ("DET.taxDetails.tdsExcemption", G, ""),
    "REL_MGR": (D + "relationshipmgr", S, ""),
    "PRIM_SECTOR_VAL": (I + "primarySector", L, "For a company: corporateDetails.primarySector."),
    "SECONDRY_SECTOR_VAL": (I + "secondarySector", L, "For a company: corporateDetails.secondarySector."),
    "BP_CODE_VAL": ("DET.taxDetails.taxCategory", G, "The EDL examples are tax categories, but the real value is 62, which does not fit the examples."),
    "CUST_CLASSIFICATION_VAL": (D + "customerClassification", G, "Spec description is only SCTR."),
    "RESIDENCY_VAL": (I + "residentType", G, ""),
    "SPOUSE_NAME": (I + "spouseName", S, ""),
    "RESIDENT_COUNTRY": (D + "domicile", L, "The customer search operation calls domicile the resident country."),
    "SHARE_HOLDER_DECLARATION_VAL": (C + "shareHolderDeclaration", S, ""),
    "CKYC_NUMBER": (I + "ckycNumber", S, ""),
    "CKYC_DT": (D + "kycCompDate", G, ""),
    "RM_ID": (D + "relationshipmgr", L, ""),
    "LAST_NAME_LOCAL": (D + "familyNameLocalLang", S, ""),
    "BIRTH_PLACE": (I + "birthPlace", S, ""),
}
M["SYSTEM_CODES_VIEW"] = {
    "CODE_ID": ("SYS.codeId", S, "A number; 90000 for d_AccStat. Not confirmed that the EDL uses the same numbers."),
    "CODE_VAL": ("SYS.codeValue", S, ""),
    "LNG_CODE": ("SYS.languageCode", S, "The workbook calls this column 'long code'. Real data: a number (1 and 5 seen); the same code value has one row for each language, so this is the language part of the key."),
    "DSCRPTN": ("SYS.description", S, ""),
    "MNMNC": ("SYS.mnemonic", S, ""),
}

# code id column -> system code name (domain) that the spec names for the value field
DOMAIN = {
    "ACCOUNT_VIEW": {"ACCOUNT_USAGE_CODE": "d_AccUsage", "ACCOUNT_STATUS_CODE": "d_AccStat", "PRODUCT_TYPE_CODE": "d_InstrTyp",
                     "BUSINESS_STATUS_CODE": "d_BsnsStats", "ACNT_POS_TYPE_CODE": "d_PosTyp"},
    "ACCOUNT_BALANCES_VIEW": {"ACNT_POS_TYPE_CODE": "d_PosTyp"},
    "MOVEMENT_VIEW": {"ACCOUNT_INSTRUMENT_TYPE_CODE": "d_InstrTyp", "TXN_POS_TYPE_CODE": "d_PosTyp", "ACNT_POS_TYPE_CODE": "d_PosTyp"},
    "PARTY_VIEW": {"PARTY_CTGRY_CODE": "d_BPCat", "PARTY_SUB_CTGRY_CODE": "d_BPSubCtgry", "MRTL_STAT_CODE": "d_MaritalStatus",
                   "SEX_IND_CODE": "d_SexFlg", "PARTY_TL_CODE": "d_SalutationCode", "LEGAL_FORM_CODE": "d_LegalFormCode",
                   "FRST_RTNG_AGNCY_CODE": "d_RatingAgencyCode", "SCND_RTNG_AGNCY_CODE": "d_RatingAgencyCode",
                   "CUST_SEGMENT_CODE": "d_CustomerSegment", "CUS_SEGMENT_CODE": "d_CustomerSegment", "STATUS_CODE": "d_BPStat",
                   "SHARE_HOLDER_DECLARATION_CODE": "d_cntrlngShrHldrDeclaration"},
    "SYSTEM_CODES_VIEW": {},
}
SPECIAL_PARTNER = {"ORDER_SYSTEM_CODE": "ORDERING_SYSTEM_VAL", "PRODUCT_CODE_CD": "PRODUCT_CODE"}


def expand(src):
    alias, _, rest = src.partition(".")
    if alias in A:
        root = A[alias]
        return root + ("." + rest if rest else "")
    return src


_cache = {}


def real(source):
    """('seen', example) | ('null', None) | ('missing', None) | (None, None) when there is no sample or it is a request parameter."""
    if not source or "$request" in source:
        return None, None
    op, _, path = source.partition(".")
    if op not in SAMPLES:
        return None, None
    if op not in _cache:
        _cache[op] = json.load(open(OUT + "api_samples/" + SAMPLES[op] + ".json", encoding="utf-8"))
    nodes = [_cache[op]]
    for tok in path.split("."):
        name, _, idx = tok.partition("[")
        nxt = []
        for n in nodes:
            if not isinstance(n, dict) or name not in n:
                continue
            v = n[name]
            if idx:  # "[]" all rows, "[2]" one row
                v = v if isinstance(v, list) else []
                nxt += v if idx == "]" else v[int(idx[:-1]):int(idx[:-1]) + 1]
            else:
                nxt.append(v)
        nodes = nxt
    if not nodes:
        return "missing", None
    vals = [n for n in nodes if n not in (None, "")]
    return ("seen", vals[0]) if vals else ("null", None)


def workbook_columns():
    wb = openpyxl.load_workbook(WB, read_only=True)
    it = wb["Attribute Dictionary"].iter_rows(min_row=2, values_only=True)
    head = [str(h).strip() for h in next(it)]
    cols = {v: [] for v in M}
    for r in it:
        d = dict(zip(head, r))
        v, c = d.get("View"), d.get("Attribute (technical)")
        if v in cols and c and c not in cols[v]:
            cols[v].append(c)
    it = wb["View Catalogue"].iter_rows(min_row=2, values_only=True)
    head = [str(h).strip() for h in next(it)]
    pk = {}
    for r in it:
        d = dict(zip(head, r))
        if d.get("View") in cols:
            pk[d["View"]] = [x.strip() for x in str(d["Primary key"]).split(",")]
    return cols, pk


def partner_of(col, cols):
    if col in SPECIAL_PARTNER:
        return SPECIAL_PARTNER[col]
    if col.endswith("_CODE"):
        base = col[:-5]
        for cand in (base + "_VAL", base):
            if cand in cols:
                return cand
    return None


def build():
    cols, pk = workbook_columns()
    out = {"generated": "2026-11-30", "evidence": "spec response schemas, checked against real GET responses of the demo bank (customer 146020, account 101123400113666) saved in api_samples/. real_data per column: seen = a value was in the real response; null = the field is there but empty; missing = not in the real response; not checked = no sample",
           "source_format": "<operationId>.<json path>; $request.path.x means a request parameter", "views": {}}
    stats = {}
    for view in M:
        unknown = set(M[view]) - set(cols[view])
        assert not unknown, (view, unknown)  # every mapped column must exist in the workbook
        assert set(pk[view]) <= set(cols[view]), (view, pk[view])
        entries, pairs = [], []
        for col in cols[view]:
            src, conf, note = M[view].get(col, (None, "none", ""))
            partner = partner_of(col, cols[view])
            if partner and src is None:  # a code id column
                dom = DOMAIN[view].get(col)
                vsrc = M[view].get(partner, (None,))[0]
                if dom:
                    src, conf = "SYS.codeId", G
                    note = (f"Code id for {partner}. No operation returns it with the value. Look it up once: system code list with CodeName={dom}. "
                            "The API code id is a number (90000 for d_AccStat). Not confirmed that the EDL CODE_ID uses the same numbers.")
                else:
                    note = (f"Code id for {partner}. No API gives it and the spec names no system code for the value: "
                            "the load job needs an invented code id" + ("." if vsrc else "; the value itself also has no source."))
                pairs.append({"value_column": partner, "code_column": col, "value_source": expand(vsrc) if vsrc else None,
                              "code_id_from_api": bool(dom), "system_code_name": dom})
            full = expand(src) if src else None
            state, example = real(full)
            if state == "null":
                note = (note + " " if note else "") + "Present but null or empty in the real demo response."
            elif state == "missing":
                note = (note + " " if note else "") + "NOT in the real demo response (missing, or the list was empty)."
            e = {"column": col, "source": full, "confidence": conf, "note": note, "real_data": state or ("not checked" if full else None)}
            if state == "missing" or (state == "null" and conf == S):
                print("  check:", view, col, full, state, conf)
            if col in pk[view]:
                e["primary_key"] = True
            entries.append(e)
        cnt = Counter(e["confidence"] for e in entries)
        keys = [{"column": k, "source": next(e["source"] for e in entries if e["column"] == k),
                 "confidence": next(e["confidence"] for e in entries if e["column"] == k)} for k in pk[view]]
        stats[view] = (len(entries), cnt, keys, pairs)
        out["views"][view] = {
            "why_chosen": WHY[view],
            "operations": [{"operationId": o, "method": OPS[o][0], "path": OPS[o][1], "required_parameters": OPS[o][2]} for o in VIEW_OPS[view]],
            "counts": {k: cnt.get(k, 0) for k in (S, L, G, "none")},
            "primary_key": keys,
            "key_columns_without_sure_or_likely_source": [k["column"] for k in keys if k["confidence"] in (G, "none")],
            "code_pairs": pairs,
            "columns": entries,
        }
    json.dump(out, open(OUT + "field_map.json", "w", encoding="utf-8"), indent=1)
    return stats


def report(stats, real_counts):
    L_ = ["# Field map: bank APIs to the core views (draft, 2026-11-30, with real data)", "",
          "This file holds real names. It stays in `sql_data/edl/`. The full map is `field_map.json`; `fm_build.py` writes both files.", "",
          "## What the map is based on", "",
          "- The API spec `api_specs/api-docs.json` (Swagger 2.0, base path `/Core`, 374 GET operations).",
          "- Real GET responses of the demo bank for customer 146020 and account 101123400113666, saved in `api_samples/`. "
          "24 calls returned data (3 by the coordinator, 21 in the second round; 19 of the 21 with HTTP 200, 2 with HTTP 400). `api_samples/_calls_round2.log` lists the second round.",
          "- The first 5 calls failed with HTTP 404 only because Git Bash changed the path argument into a Windows path. `api_get.py` keeps the paths in the file.",
          "- `sure` means: the names and the meanings match, and the field is in the real response or in the spec schema. "
          "Each column in `field_map.json` has `real_data`: seen, null (field there, no value for the demo customer), missing, or not checked.", "",
          "## Counts for each view", "",
          "| View | Columns | sure | likely | guess | none | Sources seen with a value | Sources null in the demo data |", "|---|---|---|---|---|---|---|---|"]
    for v, (n, cnt, keys, pairs) in stats.items():
        rc = real_counts[v]
        L_.append(f"| `{v}` | {n} | {cnt.get(S,0)} | {cnt.get(L,0)} | {cnt.get(G,0)} | {cnt.get('none',0)} | {rc.get('seen',0)} | {rc.get('null',0)} |")
    L_ += ["", "## Each view", ""]
    for v, (n, cnt, keys, pairs) in stats.items():
        L_ += [f"### `{v}`", "", WHY[v], "", "Operations:", ""]
        L_ += [f"- `{o}`: {OPS[o][0]} `{OPS[o][1]}`. Parameters: {OPS[o][2]}." for o in VIEW_OPS[v]]
        L_ += ["", "Key columns:", ""]
        L_ += [f"- `{k['column']}`: {k['confidence']}" + (f", from `{k['source']}`" if k["source"] else ", **no source**") for k in keys]
        api = sum(1 for p in pairs if p["code_id_from_api"])
        if pairs:
            L_ += ["", f"Code pairs: {len(pairs)}. The value has a source for {sum(1 for p in pairs if p['value_source'])}. "
                   f"For {api} the spec names the system code, so the code id can be looked up (a guess). "
                   f"For {len(pairs) - api} no API gives the code id: the load job needs invented code ids."]
        L_.append("")
    L_ += [
        "## Answers from the real data", "",
        "**Position id, position type, sub account id of a customer account: yes, all three exist.**", "",
        "- `AMET0316GetAcntDtlsW_POSTUsingGET` (account relations) returns `mandateHistoryMultirow[]` with `posNum` 101850, `posType` 1, `subaccountId` 1 for the demo account.",
        "- `CBPETGetAccountDetailsUsingGET` returns `accountDetail.account.accountSchema.secondaryIdentification` = `1-101850`: the same pos type and pos id in one text.",
        "- `RSTETViewAcntActv_POSTUsingGET` (view account) returns `account.pos_Id` and `account.accountType`, but it answered HTTP 400 (NO_DATA_FOUND, SYSTEM_CODES) "
        "for the demo account and HTTP 200 for account 101000000114437 (pos id 101933, type 1). Do not depend on it alone.",
        "- The sub account id comes only from the mandate history row. One account was checked.", "",
        "**System codes: a numeric code id and a language, yes.** `QZET0403FtchSysCodes_POSTUsingGET` with `CodeName=d_AccStat` returns `codeId` 90000, `codeValue`, "
        "`languageCode` (1 and 5 seen), `description`, `mnemonic`: 56 rows. With no code name it lists everything: 123,779 rows. "
        "The definition list has 2,342 code names (`codeName`, `codeType` only, no code id). "
        "`QZET0404FtchSysCodesForClientUsingGET` (by name, in the path) returns only the language of the request header: 29 rows, no paging.", "",
        "**Paging.** Query parameters `pageNum` (from 1) and `pageSize`. Response fields `pageSize`, `pageNum`, `noOfPages`, `totalNoOfRecords`, `hasNext` ('Y' or 'N'). "
        "Page sizes 10, 100 and 500 all worked on the customer list (500 rows returned); a larger size was not tested. "
        "Single-record operations answer `pageSize` 22 and ignore paging.", "",
        "**Size of the demo data.**", "",
        "- Customers: 2,384 individuals (category 1) and 120 companies (category 2) by `totalNoOfRecords` of the customer list: 2,504. "
        "`clientCount` says 2,054; the reason for the difference is not known. Banks (category 3) were not counted.",
        "- Accounts: `accountCount` says 874. The account list does not work without a customer, so there is no `totalNoOfRecords` for all accounts. "
        "Customer 146020 has 11 accounts in the account list and 9 in the balance list.",
        "- Movements: 406 rows for the demo account (bank dates 2030 to 2031).", "",
        "## Where the real data differs from the spec", "",
        "- Account list: the spec says no parameter is required. The real API answers HTTP 400 without CustomerID, IdentifierValue or AccountReference. So accounts can only be listed customer by customer.",
        "- Basic account details: `accountSubType` and `accountType` are texts ('CurrentAccount', 'Personal'), not codes.",
        "- Balance details: the real nesting is `accountBalanceDetails.balance.amount.accountBalance`, `.creditLine`, `.dateTime`, `.creditDebitIndicator` ('Credit'); the spec says `balance.balanceDetails.balanceAmount`.",
        "- Balance list: `instrumentType` returns 1 (the pos type), not the instrument type 34. `accountName`, `creationDate`, `lastUpdateDate`, `groupId` are null in all 9 rows.",
        "- Statement: `bookingTime`, `componentType`, `transactionSource`, `bookingRequestId` are null in all rows. `reconciliationReferenceId` holds the account number. "
        "`transactionRef` is the transaction type and id ('271-10167').",
        "- Customer details: the blocks `individual`, `corporate`, `address`, `contact`, `addressMultirow`, `contactMultirow` of the spec are not in the real response. Status 13 and 14 exist; the spec names only 1 and 4.",
        "- Product ids: `instrumentId` of the list = `productId` of the balance list (5237); `productId` of the list is another number (1037).", "",
        "## Key columns", "",
        "- Confirmed with real data: `ACNT_POS_ID` and `ACNT_POS_TYPE_VAL` (account view, balances view), `PARTY_ID` (both views), `ENTITY_ID`, `CODE_ID`, `CODE_VAL`, `LNG_CODE`.",
        "- Likely: the sub account id (`ACNT_SUB_ID`, `ACCOUNT_SUB_ID`): seen as 1 for one account, only in the mandate history row.",
        "- **Still no source: `MOVEMENT_VIEW.MOVEMENT_ID`.** A statement row has no id of its own. In the first 20 real rows there are only 4 different transaction references, "
        "so one transaction has several rows. The load job needs an invented id (for example a counter in the order of the statement).", "",
        "## How a load job lists all customers and accounts, and how many calls", "",
        "With page size 500:", "",
        "| Step | Operation | Calls |", "|---|---|---|",
        "| Customer list, category 1 and 2 | `CBPET0105BPQBEUsingGET` | 5 + 1 = 6 |",
        "| Customer details, one for each customer | `CBPET0106GetBPDetailsUsingGET` | 2,504 |",
        "| Account list, one for each customer (the only way to find the accounts) | `AMET0319FetchAcntLstUsingGET` | 2,504 |",
        "| Balance list, one for each customer that has an account | `AMET0395GetAcntUsrBlncsUsingGET` | up to 874 |",
        "| For each account: details with address, account relations (keys), basic details | 3 operations | 3 x 874 = 2,622 |",
        "| Statement, for each account, one page if it has 500 rows or fewer | `AMET8290AcntBalStatmntUsingGET` | about 874 |",
        "| All system codes, 123,779 rows | `QZET0403FtchSysCodes_POSTUsingGET` | 248 |",
        "| **Total** | | **about 9,600 GET calls** |", "",
        "The estimate uses 874 accounts from `accountCount`. If that count leaves out some accounts, add 5 calls for each more account. "
        "Loading only the code names that the code pairs use (about 20) needs about 20 calls in place of 248.", "",
        "## Questions for a person who knows the bank", "",
        "1. Is `posNum` / `posType` / `subaccountId` of the mandate history the EDL key of the account? Does every account have such a row? Is the sub account id always 1 for customer accounts?",
        "2. Why does the view account operation fail (HTTP 400, NO_DATA_FOUND in SYSTEM_CODES) for account 101123400113666?",
        "3. Movements: which invented key is acceptable for `MOVEMENT_ID`? Is one statement row one movement?",
        "4. Is the API `codeId` (90000 for d_AccStat) the same number as the EDL `CODE_ID`? Which code name belongs to each code pair for which the spec names none?",
        "5. Which product field is the EDL `PRODUCT_ID`: the instrument id (5237) or the product id (1037)?",
        "6. Why does `clientCount` (2,054) differ from the customer list (2,504)? Does `accountCount` (874) cover all accounts?",
        "7. Which operations give the movements of deposit and loan accounts (the statement operation is for CASA accounts)?",
        "8. Many columns have no source (interest dates, flags, statement frequency, NPA status, most party attributes). Must the load job fill them with invented values, or leave them empty?",
        "9. Other operations may fill a few more columns but were not mapped: interest condition, employment details, risk rating, active portfolio, migrated data search.", ""]
    open(OUT + "field_map_report.md", "w", encoding="utf-8").write("\n".join(L_))


if __name__ == "__main__":
    st = build()
    fm = json.load(open(OUT + "field_map.json", encoding="utf-8"))
    rc = {v: Counter(c["real_data"] for c in d["columns"] if c["source"]) for v, d in fm["views"].items()}
    report(st, rc)
    for v, (n, cnt, keys, pairs) in st.items():
        print(v, n, dict(cnt), "| real:", dict(rc[v]), "| keys:", [(k["column"], k["confidence"]) for k in keys])
