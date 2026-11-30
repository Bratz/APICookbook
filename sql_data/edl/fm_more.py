"""Draft field map for 13 more views (2026-11-30). It writes field_map_more.json and
field_map_more_report.md from the hand-made mapping below, and checks every source against a real
answer of the demo bank saved in api_samples/. It calls nothing.

    python sql_data/edl/fm_more.py        (from the repo root)

The format of a column is the one of field_map.json: source "<operationId>.<json path>", confidence
sure / likely / guess / none, real_data seen / null / missing. Two sources are not API fields:
  $request.<name>      a parameter of the call (the customer id or the account reference)
  $invented.row_number a number the load job makes, because the bank gives no id (a key column)
"""
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
SPEC = json.loads((HERE.parent.parent / "api_specs" / "api-docs.json").read_text(encoding="utf-8"))["paths"]
INDEX = json.loads((HERE / "test_store/semantics/published/v6/index.json").read_text(encoding="utf-8"))

# alias -> (path in the spec, root json path, saved real answer, calls it costs)
OPS = {
    "DET": ("/customerManagement/customer/details", "", "customer_details", "none: already saved for each customer"),
    "REL": ("/accountManagement/accountManagement/account/accountRelations/{accountReference}", "", "account_relations", "none: already saved for each account"),
    "ADDR": ("/accountManagement/account/accountDetailsWithAddress/{accountReference}", "accountDetailsWithAddress", "account_wrapper", "none: already saved for each account"),
    "MM": ("/accountManagement/accountManagement/account/mandateMatrix/{accountReference}", "mandateMatrix[]", "probe_accountManagement_accountManagement_account_mandateMatrix__accountReference_", "1 for each account"),
    "INTD": ("/accountManagement/account/interestCondition", "interestConditionDetail[]", "probe_accountManagement_account_interestCondition", "1 for each account"),
    "INTM": ("/accountManagement/account/interestCondition", "interestConditionMaster[]", "probe_accountManagement_account_interestCondition", "the same call"),
    "BLK": ("/accountManagement/account/blockList/{accountReference}", "blockList[]", "probe_accountManagement_account_blockList__accountReference_", "1 for each account, more if it has over 20 blocks"),
    "RISK": ("/customerManagement/customer/riskRatingDetails", "riskRatingDetails[]", "probe_customerManagement_customer_riskRatingDetails", "1 for each customer"),
    "FAT": ("/customerManagement/customer/{customerId}/fatcaDetails/retail", "retailFatcaDetailsResponse[]", "probe_customerManagement_customer__customerId__fatcaDetails_retail", "1 for each customer"),
    "CTRY": ("/referenceData/directory/details/{countryCode}", "countryDirectory[]", "probe_referenceData_directory_details__countryCode_", "1 for each country code in the loaded rows"),
}
CUST, ACCT, ROW = "$request.CustomerID", "$request.accountReference", "$invented.row_number"
S, L, G = "sure", "likely", "guess"
POS = {  # the account key, as in field_map.json
    "ACNT_POS_ID": ("REL.mandateHistoryMultirow[].posNum", S, "The account key, as in ACCOUNT_VIEW."),
    "ACNT_POS_TYPE_VAL": ("REL.mandateHistoryMultirow[].posType", S, ""),
    "ACNT_SUB_ID": ("REL.mandateHistoryMultirow[].subaccountId", S, "Owner confirmed 2026-11-30: always 1."),
    "ACCOUNT_REF": (ACCT, S, ""),
}

# view -> (what one row is, {column: (source, confidence, note)})
M = {
    "ADDRESS_DETAILS_VIEW": ("One address of a customer", {
        "PARTY_ID": (CUST, S, ""),
        "VLD_FRM": ("DET.addressDetailsMultirow[].validFrom", S, ""),
        "ADRS_TYPE_VAL": ("DET.addressDetailsMultirow[].addressPurpose", S, "Owner decided 2026-11-30: the code addressPurpose. The text addressType ('Legal') was the first choice, but the column is an integer key column. 16 = Legal, 67 = OtherPostal, 2 = Permanent for the demo customer."),
        "FRST_LN_OF_ADRS": ("DET.addressDetailsMultirow[].addressLine1", S, ""),
        "SCND_LN_OF_ADRS": ("DET.addressDetailsMultirow[].addressLine2", S, ""),
        "THRD_LN_OF_ADRS": ("DET.addressDetailsMultirow[].addressLine3", S, ""),
        "ADDRESS_LINE_5": ("DET.addressDetailsMultirow[].addressLine5", L, ""),
        "PIN_CODE": ("DET.addressDetailsMultirow[].postalCode", S, ""),
        "TERRITORY_AREA_PROVINCE_STATE": ("DET.addressDetailsMultirow[].state", L, ""),
        "COUNTRY": ("DET.addressDetailsMultirow[].countryCode", S, ""),
        "CITY": ("DET.addressDetailsMultirow[].city", S, ""),
        "CORRESPONDANCE": ("DET.addressDetailsMultirow[].corrrespondenceFlag", L, ""),
        "THIRD_LINE_OF_ADDRESS_LOCAL_LANGUAGE": ("DET.addressDetailsMultirow[].addressline3inLocalLanguage", L, ""),
        "FOURTH_LINE_OF_ADDRESS_LOCAL_LANGUAGE": ("DET.addressDetailsMultirow[].addressline4inLocalLanguage", L, ""),
        "CNTRY_CODE_LOCAL_LANGUAGE": ("DET.addressDetailsMultirow[].countryinLocalLanguage", G, ""),
        "REGION_CODE_LOCAL_LANGUAGE": ("DET.addressDetailsMultirow[].stateinLocalLanguage", G, ""),
    }),
    "ADDRESS_CONTACT_DETAILS_VIEW": ("The contact details of a customer", {
        "BP_ID": (CUST, S, ""),
        "CONTACT_TYPE_VAL": ("DET.contactDetails.addressPurpose", G, "Key column. The answer has one contact block with addressPurpose 31."),
        "CONTACT_DETAILS_NUMBER": (ROW, L, "Owner decided 2026-11-30: a number made by the load job. The answer has one contact block for each customer, so it is always 1."),
        "MOBILE_NUM": ("DET.contactDetails.nationalNumber", L, ""),
        "PHONE_COUNTRY_CODE": ("DET.contactDetails.countryCode", L, ""),
        "PRIMARY_EMAIL": ("DET.contactDetails.primaryEmailId", S, ""),
        "SECONDARY_EMAIL": ("DET.contactDetails.secondaryEmailId", S, ""),
    }),
    "IDENTIFICATION_DETAILS_VIEW": ("One identity document number of a customer", {
        "PARTY_ID": ("DET.identificationDetails[].customerId", S, ""),
        "PARTY_IDEN_ID": (ROW, L, "Owner decided 2026-11-30: a number made by the load job, in a fixed order, so a rerun gives the same ids."),
        "IDENTIFIER_TYP_VAL": ("DET.identificationDetails[].identifierType", S, ""),
        "IDENTIFIER_VALUE": ("DET.identificationDetails[].identifierValue", S, ""),
        "ISSUE_DATE": ("DET.identificationDetails[].issueDate", S, ""),
        "VALID_TILL": ("DET.identificationDetails[].validTill", S, ""),
        "ISS_ATHRTY": ("DET.identificationDetails[].issueAuthority", S, ""),
        "ISSUE_CNTRY": ("DET.identificationDetails[].issueCountry", S, ""),
        "PLC_OF_ISSUE": ("DET.identificationDetails[].idIssuePlace", S, ""),
    }),
    "DOCUMENT_DETAILS_VIEW": ("One document that a customer has to give or has given", {
        "PARTY_ID": ("DET.documentDetails[].customerId", S, ""),
        "DOC_TXN_NUM": ("DET.documentDetails[].documentTransactionNumber", S, ""),
        "DCMNT_SBMTD_ID": (ROW, L, "Owner decided 2026-11-30: a number made by the load job, for each document inside a customer, in the order of document code and purpose. The transaction number was the first choice, but a customer has one transaction number for all documents. documentSubmittedId is empty for nearly every document."),
        "DCMNT_TYPE_VAL": ("DET.documentDetails[].documentCode", L, ""),
        "DCMNT_PRPS_VAL": ("DET.documentDetails[].documentPurpose", S, ""),
        "DCMNT_STAT_VAL": ("DET.documentDetails[].documentStatus", S, ""),
        "ISSUE_DATE": ("DET.documentDetails[].issueDate", S, ""),
        "RCVD_DT": ("DET.documentDetails[].receivedDate", S, ""),
        "RMRKS": ("DET.documentDetails[].remarks", S, ""),
        "LVL_TYPE_VAL": ("DET.documentDetails[].documentLevel", L, "Key column."),
        "LEVEL_REFERENCE": (CUST, S, "Owner decided 2026-11-30: the customer id, for a document at customer level."),
    }),
    "BP_RISK_PROFILE_VIEW": ("One risk rating of a customer", {
        "PARTY_ID": ("RISK.customerReference", S, ""),
        "CUSTOMER_REF": ("RISK.customerReference", L, ""),
        "RATING_AGENCY_VAL": ("RISK.ratingAgency", S, ""),
        "RATING_VAL": ("RISK.rating", S, ""),
        "VALID_FROM_DATE": ("RISK.validFrom", S, "Key column."),
        "VALID_TO_DATE": ("RISK.validTill", S, ""),
        "RISK_RATING_VALID_FROM": ("RISK.validFrom", S, "Owner decided 2026-11-30: both pairs of dates take the same API dates."),
        "RISK_RATING_VALID_TILL": ("RISK.validTill", S, "Owner decided 2026-11-30: as the valid-from date."),
    }),
    "FATCA_DETAILS_VIEW": ("The tax residency statement of a customer (persons only in this draft)", {
        "PARTY_ID": ("FAT.customerReference", S, ""),
        "ARE_YOU_TX_RES_OUTSIDE_OU": ("FAT.areYouTaxResidentOutsideOuCountry", S, ""),
        "COUNTRY_OF_BIRTH": ("FAT.countryofBirth", S, ""),
        "NATIONALITY": ("FAT.nationality", S, ""),
        "HOME_COUNTRY": ("FAT.homeOrTelephoneCountry", L, ""),
        "COUNTRY_OF_TX_RESIDENCY_1": ("FAT.countryOfTaxResidency1", S, ""),
        "COUNTRY_OF_TX_RESIDENCY_2": ("FAT.countryOfTaxResidency2", S, ""),
        "COUNTRY_OF_TX_RESIDENCY_3": ("FAT.countryOfTaxResidency3", S, ""),
        "US_TIN_COUNTRY_1": ("FAT.usTinForCountry1", L, ""),
        "REASON_US_TIN_NOT_AVAILABLE_1_VAL": ("FAT.reasonForTinUnavailbleForCountry1", L, ""),
        "REASON_US_TIN_NOT_AVAILABLE_2_VAL": ("FAT.reasonForTinUnavailbleForCountry2", L, ""),
        "REASON_US_TIN_NOT_AVAILABLE_3_VAL": ("FAT.reasonForTinUnavailbleForCountry3", L, ""),
        "REASON_US_TIN_NOT_AVAILABLE_EXPLANATION_1": ("FAT.tinUnavailableCountry1Explanation", L, ""),
        "REASON_US_TIN_NOT_AVAILABLE_EXPLANATION_2": ("FAT.tinUnavailableCountry2Explanation", L, ""),
        "REASON_US_TIN_NOT_AVAILABLE_EXPLANATION_3": ("FAT.tinUnavailableCountry3Explanation", L, ""),
        "RENNOUNCING_DATE_OF_US_NATIONALITY": ("FAT.dateOfRenouncingUsaNationality", S, ""),
        "DATE_OF_USA_CLN": ("FAT.dateOfSubmittingUsaCln", L, ""),
        "USA_CERT_LOS_OF_NATIONALITY_REQ": ("FAT.usaCertificateOfLossOfNationality", L, ""),
        "FATCA_STATUS_VAL": ("FAT.fatcaStatus", S, ""),
        "FATCA_SELF_CERT_DATE": ("FAT.fatcaOrCrsSelfCertificationDate", S, ""),
        "FATCA_SELF_CERT_AVAILABLE": ("FAT.fatcaOrCrsSelfCertificationAvailable", S, ""),
        "CAPACITY_OF_SIGNATORY_VAL": ("FAT.capacityOfSignatory", S, ""),
        "TAX_IDENT_TYPE": ("FAT.taxIdentificationType", S, ""),
        "US_TIN": ("FAT.usTin", S, ""),
        "TAX_IDENT_NO_2": ("FAT.taxIdentificationNumber2", S, ""),
        "TAX_IDENT_NO_3": ("FAT.taxIdentificationNumber3", S, ""),
        "LAST_AMENDED_DATE": ("FAT.lastAmendmentDate", S, ""),
        "LAST_AMENDED_USER_ID": ("FAT.lastAmendmentUsersId", S, ""),
        "LAST_AMENDED_EMP_NAME": ("FAT.lastAmendmentemployeesName", S, ""),
        "LEI_NUMBER": ("FAT.leiNumber", S, ""),
    }),
    "ACCOUNT_ADDRESS_VIEW": ("The address that an account uses", {
        **POS,
        "PARTY_ID": ("ADDR.customerId", S, "Key column."),
        "ADDRESS_TYPE_VAL": ("ADDR.addressPurpose", L, "Key column."),
        "EFFECTIVE_FROM": ("DET.addressDetailsMultirow[].validFrom", L, "Owner decided 2026-11-30: the valid-from date of the customer's address with the same addressPurpose as the account's address. An account that finds no such address is not loaded. For the demo account: purpose 2, valid from 20300306."),
        "PIN_CODE": ("ADDR.pincode", S, ""),
        "COUNTRY": ("ADDR.country", S, ""),
        "STATE": ("ADDR.state", S, ""),
        "CITY": ("ADDR.city", S, ""),
        "ADDRESS_LINE_1": ("ADDR.addressLine1", S, ""),
        "ADDRESS_LINE_2": ("ADDR.addressLine2", S, ""),
        "ADDRESS_LINE_3": ("ADDR.addressLine3", S, ""),
        "EMAIL_PRIMARY": ("ADDR.custEmail", L, ""),
        "ADDRESS_LVL_IND": ("ADDR.accountAddressDescription", G, "The answer has a text ('Customer Level Address'), and the column looks like a flag."),
    }),
    "ACCOUNT_RELATIONS_VIEW": ("One customer who has a role on an account", {
        **POS,
        "PARTY_ID": ("REL.accountRelationsResponse[].relatedCustomerReference", S, "Owner decided 2026-11-30: the related customer is the party with the role. Key column."),
        "CUSTOMER_ID": ("REL.accountRelationsResponse[].customerReference", S, "Owner decided 2026-11-30: the owner of the account."),
        "NAME": ("REL.accountRelationsResponse[].customerName", S, ""),
        "RELATION_TYPE_VAL": ("REL.accountRelationsResponse[].relationshipType", S, ""),
        "VALID_FROM": ("REL.accountRelationsResponse[].validFrom", S, ""),
        "VALID_TILL": ("REL.accountRelationsResponse[].validTill", S, ""),
        "AUTHORITY_TO_VAL": ("REL.accountRelationsResponse[].capabilityLevel", G, ""),
    }),
    "ACCOUNT_OPERATIONS_MANDATE_VIEW": ("One period of an account's operating mandate (who may operate it)", {
        **POS,
        "MANDATE_HISTORY_ID": (ROW, L, "Owner decided 2026-11-30: a number made by the load job, in a fixed order, so a rerun gives the same ids."),
        "MANDATE_VAL": ("REL.mandateHistoryMultirow[].accountMandate", S, ""),
        "MANDATE_VALID_FROM": ("REL.mandateHistoryMultirow[].validFrom", S, ""),
        "MANDATE_VALID_TILL": ("REL.mandateHistoryMultirow[].validTill", S, ""),
        "PARTY_ID": ("ADDR.customerId", L, ""),
    }),
    "ACCOUNT_MANDATE_VIEW": ("One signing rule of an account: for a transaction type above an amount, which groups sign", {
        **POS,
        "ACCOUNT_REF": ("MM.accountReference", S, ""),
        "SEQ_ID": (ROW, L, "Owner decided 2026-11-30: a number made by the load job, in a fixed order, so a rerun gives the same ids."),
        "TRANSACTION_TYPE_VAL": ("MM.transactionType", S, ""),
        "ABOVE_AMOUNT": ("MM.thresholdAmt", L, ""),
        "SG_SG_1_VAL": ("MM.participatoryGroup1", L, ""),
        "SG_SG_2_VAL": ("MM.participatoryGroup2", L, ""),
        "SG_SG_3_VAL": ("MM.participatoryGroup3", L, ""),
        "SG_SG_4_VAL": ("MM.participatoryGroup4", L, ""),
        "SG_SG_5_VAL": ("MM.participatoryGroup5", L, ""),
        "SG_SG_6_VAL": ("MM.participatoryGroup6", L, ""),
        "MANDATE_DETAILS": ("MM.mandate", L, ""),
    }),
    "ACCOUNT_INTEREST_CONDITION_VIEW": ("One interest rate step of an account (a condition, from an amount)", {
        **POS,
        "INTR_COND_NUM": ("INTD.interestConditionNumber", S, "Key column."),
        "INTRST_CNDTN_NMBR": ("INTM.interestConditionNumber", S, "Owner decided 2026-11-30: both number columns take the condition number. Key column."),
        "AMOUNT_FROM": ("INTD.amountFrom", S, "Key column."),
        "NET_INTEREST_RATE": ("INTD.interestRate", L, ""),
        "NET_RATE": ("INTD.interestRate", L, "Owner decided 2026-11-30: both rate columns take the interest rate."),
        "RATE_TYPE_VAL": ("INTD.interestRateType", S, ""),
        "MIN_RATE": ("INTD.minRate", S, ""),
        "MAX_RATE": ("INTD.maxRate", S, ""),
        "PRODUCT_ADD_ON": ("INTD.productAddOn", S, ""),
        "THRESHOLD_FLAG": ("INTD.thresholdFlag", S, ""),
        "ACCOUNT_CURRENCY": ("INTM.currency", S, ""),
        "INTEREST_CATEGORY_VAL": ("INTM.interestCategory", S, ""),
        "APPLICATION_FREQUENCY_VAL": ("INTM.applicationFrequency", S, ""),
        "INTEREST_PRACTICE_VAL": ("INTM.interestPractice", S, ""),
        "OVERRIDE_TYPE_VAL": ("INTM.overrideType", S, ""),
        "VALID_FROM": ("INTM.effectiveFrom", L, ""),
        "DEBIT_OVERDRAFT": ("INTM.debitOverdraftFlag", L, ""),
    }),
    "CASH_BLOCKS_VIEW": ("One amount blocked on an account", {
        **POS,
        "BLOCK_REFERENCE": ("BLK.blockId", S, "Key column."),
        "BLOCKED_AMOUNT": ("BLK.blockAmount", S, ""),
        "BLOCK_AMOUNT_CURRENCY": ("BLK.blockCurrency", S, ""),
        "BLOCK_VALID_FROM": ("BLK.blockDate", L, ""),
        "BLOCK_VALID_TILL": ("BLK.releaseDate", L, ""),
        "BLOCK_PURPOSE_VAL": ("BLK.blockPurpose", S, ""),
        "BLOCK_STATUS_VAL": ("BLK.blockStatus", S, ""),
        "BLOCK_REASON": ("BLK.remarks", L, ""),
        "PARTY_ID": ("BLK.customerReference", S, ""),
        "REF_TRANS_NUM_ID": ("BLK.transactionReference", L, ""),
        "TRANSACTION_SOURCE_VAL": ("BLK.transactionSource", S, ""),
    }),
    "COUNTRY_DIRECTORY_VIEW": ("One country", {
        "COUNTRY_CODE": ("CTRY.countryCodeAlphabetic", S, "Key column."),
        "COUNTRY_ISO_CODE": ("CTRY.countryCodeNumerical", L, ""),
        "COUNTRY_NAME": ("CTRY.countryName", S, "The answer pads the name with spaces; the load job trims it."),
        "COUNTRY_LOCAL_CURRENCY": ("CTRY.currencyCodeAlphabetic", S, ""),
    }),
}
# code id column -> the code list that the API spec names for the value field. Each was checked: the list is
# among the loaded codes and holds every value that was loaded. A pair that is not here gets no code id.
CODES_OP = "QZET0403FtchSysCodes_POSTUsingGET"
DOMAIN = {
    "ADDRESS_DETAILS_VIEW": {
        "ADRS_TYPE_CODE": "d_AddrTyp"
    },
    "IDENTIFICATION_DETAILS_VIEW": {
        "IDENTIFIER_TYP_CODE": "d_BPNationalID"
    },
    "DOCUMENT_DETAILS_VIEW": {
        "DCMNT_PRPS_CODE": "d_DocRqdPurpose",
        "DCMNT_STAT_CODE": "d_DocStat",
        "LVL_TYPE_CODE": "d_DocLvl"
    },
    "BP_RISK_PROFILE_VIEW": {
        "RATING_AGENCY_CODE": "d_RatingAgencyCode",
        "RATING_CODE": "d_RatingCode"
    },
    "FATCA_DETAILS_VIEW": {
        "CAPACITY_OF_SIGNATORY_CODE": "d_SignatoryCapacity",
        "FATCA_STATUS_CODE": "d_prodFatcaStatus",
        "REASON_US_TIN_NOT_AVAILABLE_1_CODE": "d_selectReasonFatca",
        "REASON_US_TIN_NOT_AVAILABLE_2_CODE": "d_selectReasonFatca",
        "REASON_US_TIN_NOT_AVAILABLE_3_CODE": "d_selectReasonFatca"
    },
    "ACCOUNT_ADDRESS_VIEW": {
        "ADDRESS_TYPE_CODE": "d_AddrTyp",
        "ACNT_POS_TYPE_CODE": "d_PosTyp"
    },
    "ACCOUNT_RELATIONS_VIEW": {
        "RELATION_TYPE_CODE": "d_BPReln",
        "ACNT_POS_TYPE_CODE": "d_PosTyp"
    },
    "ACCOUNT_OPERATIONS_MANDATE_VIEW": {
        "ACNT_POS_TYPE_CODE": "d_PosTyp"
    },
    "ACCOUNT_MANDATE_VIEW": {
        "ACNT_POS_TYPE_CODE": "d_PosTyp"
    },
    "ACCOUNT_INTEREST_CONDITION_VIEW": {
        "APPLICATION_FREQUENCY_CODE": "d_IntrApplFreq",
        "INTEREST_CATEGORY_CODE": "d_IntrCatg",
        "INTEREST_PRACTICE_CODE": "d_IntrPractice",
        "OVERRIDE_TYPE_CODE": "d_OverrideTyp",
        "RATE_TYPE_CODE": "d_IntrstRtType",
        "ACNT_POS_TYPE_CODE": "d_PosTyp"
    },
    "CASH_BLOCKS_VIEW": {
        "ACNT_POS_TYPE_CODE": "d_PosTyp"
    }
}

NOT_MAPPED = {
    "ACCOUNT_STATISTICS_VIEW": "The operation gives total credits and debits with no date. The view holds month, quarter and year averages for a balance date, which is a key column.",
    "CUSTOMER_EMPLOYMENT_DETAILS_VIEW": "The key column (employee id) and most other fields are empty for the demo customer.",
    "CUSTOMER_ADDITIONAL_DETAILS_VIEW": "The operation returns 2 fields, both empty, for a view of 86 columns.",
}
QUESTIONS = [
    "Contact details: the key column CONTACT_TYPE_VAL has only a guessed source (the purpose code of the contact block, 31). Until it is confirmed, no contact row is loaded.",
]
ANSWERS = [
    "Address type: the code addressPurpose (the column is an integer, so the text addressType cannot be stored).",
    "Key columns with no API field (contact details number, identification id, mandate history id, mandate sequence id): a number made by the load job.",
    "Documents: the document submitted id is a number made by the load job (a customer has one transaction number for all documents); the level reference is the customer id.",
    "Risk rating: both pairs of dates take the same API dates.",
    "Account address: 'effective from' is the valid-from date of the customer's address with the same purpose.",
    "Account relations: the party id is relatedCustomerReference, the customer id is customerReference.",
    "Interest conditions: both number columns and both rate columns take the same API value.",
]


def op_id(alias: str) -> str:
    return SPEC[OPS[alias][0]]["get"]["operationId"]


def expand(source: str) -> str:
    if source.startswith("$"):
        return source
    alias, _, rest = source.partition(".")
    root = OPS[alias][1]
    return ".".join(p for p in (op_id(alias), root, rest) if p)


def real(source: str) -> str | None:
    """seen: the real answer has a value; null: the field is there, with no value; missing: it is not there."""
    if source.startswith("$"):
        return None
    alias, _, rest = source.partition(".")
    node = json.loads((HERE / "api_samples" / f"{OPS[alias][2]}.json").read_text(encoding="utf-8"))
    values = [node]
    for part in [p for p in (OPS[alias][1] + "." + rest).split(".") if p]:
        name, many = part.removesuffix("[]"), part.endswith("[]")
        step = []
        for value in values:
            if not isinstance(value, dict) or name not in value:
                continue
            step += (value[name] or []) if many else [value[name]]
        if not step:
            return "missing"
        values = step
    return "seen" if any(v not in (None, "") for v in values) else "null"


def build() -> dict:
    views = {}
    for name, (row, mapping) in M.items():
        view = INDEX["views"][name]
        names = [f if isinstance(f, str) else f["name"] for f in view["fields"]]
        unknown = set(mapping) - set(names)
        assert not unknown, f"{name}: not columns of the view: {unknown}"
        columns, pairs = [], []
        domain = DOMAIN.get(name, {})
        assert not set(domain) - set(names), f"{name}: not columns of the view: {set(domain) - set(names)}"
        for column in names:
            source, confidence, note = mapping.get(column, (None, "none", ""))
            entry = {"column": column, "source": expand(source) if source else None, "confidence": confidence,
                     "note": note, "real_data": real(source) if source else None}
            if column in domain:  # the id of the code list, filled when the value column has a value
                value_column = next(p["val"] for p in INDEX["code_pairs"] if p["view"] == name and p["code"] == column)
                pairs.append({"value_column": value_column, "code_column": column, "system_code_name": domain[column]})
                entry.update(source=CODES_OP + ".data[].codeId", confidence=L,
                             note=f"The code id of the list {domain[column]}, which the API spec names for {value_column}. Owner confirmed 2026-11-30 that the API's code id is the EDL's code id. A list can have several ids (a base list and variants): the load job takes the lowest id that holds the value.")
            if column in view["primary_key"]:
                entry["primary_key"] = True
            columns.append(entry)
        aliases = sorted({s.partition(".")[0] for s, _, _ in mapping.values() if not s.startswith("$")})
        views[name] = {
            "one_row_is": row,
            "operations": {op_id(a): {"path": OPS[a][0], "calls": OPS[a][3]} for a in aliases},
            "primary_key": view["primary_key"],
            "code_pairs": pairs,
            "counts": dict(Counter(c["confidence"] for c in columns)),
            "key_columns_without_sure_or_likely_source": [c["column"] for c in columns if c.get("primary_key") and c["confidence"] not in (S, L)],
            "columns": columns,
        }
    return {"generated": "2026-11-30", "status": "draft with the owner's answers of 2026-11-30; one point is open; no row is loaded from it",
            "evidence": "real GET answers of the demo bank for customer 146020 and account 101123400113666, saved in api_samples/",
            "source_format": "<operationId>.<json path>; $request.x is a parameter of the call; $invented.row_number is made by the load job",
            "questions": QUESTIONS, "owner_answers": ANSWERS, "not_mapped": NOT_MAPPED, "views": views}


def report(data: dict) -> str:
    lines = ["# Field map for 13 more views (draft, 2026-11-30)", "",
             "The full map is `field_map_more.json`; `fm_more.py` writes both files. No row is loaded from this map yet.", "",
             "It is based on one real answer of each operation, for one demo customer and one of its accounts.", "",
             "| View | One row is | Columns | sure | likely | guess | none | Seen with a value | Key columns with no sure or likely source |", "|---|---|---|---|---|---|---|---|---|"]
    for name, view in data["views"].items():
        counts = view["counts"]
        seen = sum(1 for c in view["columns"] if c["real_data"] == "seen")
        weak = ", ".join(f"`{c}`" for c in view["key_columns_without_sure_or_likely_source"]) or "none"
        lines.append(f"| `{name}` | {view['one_row_is']} | {len(view['columns'])} | {counts.get(S, 0)} | {counts.get(L, 0)} | {counts.get(G, 0)} | {counts.get('none', 0)} | {seen} | {weak} |")
    lines += ["", "## Calls", ""]
    for alias, (path, _, _, calls) in OPS.items():
        lines.append(f"- `{op_id(alias)}` (`{path}`): {calls}")
    lines += ["", "## Code pairs", "", "A code id is filled for these pairs. The other pairs of these views have no code list named in the API spec.", ""]
    lines += [f"- `{name}`: " + ", ".join(f"`{p['code_column']}` = {p['system_code_name']}" for p in view["code_pairs"]) for name, view in data["views"].items() if view["code_pairs"]]
    lines += ["", "## Open question", ""] + [f"- {q}" for q in data["questions"]]
    lines += ["", "## The owner's answers (2026-11-30)", ""] + [f"- {a}" for a in data["owner_answers"]]
    lines += ["", "## Views with an operation, not mapped", ""] + [f"- `{v}`: {why}" for v, why in data["not_mapped"].items()]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    result = build()
    (HERE / "field_map_more.json").write_text(json.dumps(result, indent=1), encoding="utf-8", newline="\n")
    (HERE / "field_map_more_report.md").write_text(report(result), encoding="utf-8", newline="\n")
    for view_name, view_data in result["views"].items():
        bad = [c["column"] for c in view_data["columns"] if c["real_data"] == "missing"]
        print(f"{view_name}: {view_data['counts']}" + (f" | SOURCE NOT IN THE REAL ANSWER: {bad}" if bad else ""))
