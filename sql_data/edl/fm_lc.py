"""Draft field map for limits and collateral (2026-12-01). It writes field_map_lc.json from the
hand-made mapping below. It calls nothing.

    python sql_data/edl/fm_lc.py        (from the repo root)

The format of a column is the one of field_map.json: source "<operationId>.<json path>", confidence
sure / likely / guess / none. Only "sure" and "likely" are loaded.

Six operations give the details of a collateral, one for each kind, and they name the same thing in
different ways. So three sources are not operations: the load job makes them from the answer.
  COLM   the master part of a detail answer        (ALIASES["COLM"] names the real fields)
  COLO   one owner of the collateral               (ALIASES["COLO"])
  COLL   one link of the collateral to an account  (ALIASES["COLL"])
"""
import json
from pathlib import Path

HERE = Path(__file__).parent
CODES = "QZET0403FtchSysCodes_POSTUsingGET"
CL, LL, LV = "CRET1803FetchCltrlMrtrLstUsingGET", "RMET2020FtchLmtDtlsRestAPIUsingGET", "RMET1234GetLmtDtlsUsingGET"
LAND, VEH = "CRET1802FetchPrprtyMortgageDeedsCltrlWrapperUsingGET", "CRET1809FetchVehicleCltrlDtlsGETUsingGET"
DEP, GUA = "CRET1995FetchBankDepCltrl_POSTUsingGET", "CRET1815ViewGrnteCltrlUsingGET"
INS, INV = "CRET2019FetchInsrncCltrlUsingGET", "CRET1808FetchInvoiceCltrlUsingGET"

# collateral type -> (operation, path part, calls)
DETAIL = {14: (LAND, "realEstate"), 15: (VEH, "vehicleAndHeavyMachinery"), 17: (DEP, "collateral/bankdeposit"),
          24: (GUA, "guarantee"), 21: (INS, "insuranceAndValueDoc"), 22: (INV, "agreementOfProceed")}
# name in the map -> the names the six answers use for it; the first that is there is taken
ALIASES = {
    "COLM": {"_object": ["collateralMasterDetails", "collateralMaster"],
             "shortDescription": ["shortDescription", "shortDescrption"], "description": ["description"],
             "riskCountry": ["riskCountry"], "startDate": ["startDate", "deedStartDate", "validFrom"],
             "expiryDate": ["expiryDate"], "reviewDate": ["reviewDate", "nextReviewDate"], "priority": ["priority"],
             "deferredTillDate": ["deferredTillDate"]},
    "COLO": {"_list": ["collateralOwnerDetails"],
             "customerReference": ["customerReference"],
             "name": ["customerName", "collateralOwnerName", "customerNameInEnglish", "customerNameinEnglish", "ownerName"],
             "nameLocal": ["ownerNameInLocalLanguage", "collateralOwnerNameLocal", "customerNamelocal", "ownerNameinLocalLang"],
             "identificationReference": ["identificationReference"]},
    "COLL": {"_list": ["collateralLoanLink", "collateralLink", "collateralLoanLinkDetails", "collateralLinkDetails"],
             "entityType": ["entityType"], "accountReference": ["accountReference"],
             "percent": ["allocationPercentage", "percentageAllocation"], "primary": ["primaryFlag", "isPrimary"],
             "startDate": ["startDate", "linkStartDate"], "endDate": ["linkEndDate"],
             "externalOrgName": ["externalOrgName", "externalBankName"], "status": ["linkStatus"]},
}
S, L, G = "sure", "likely", "guess"
ROW = "$invented.row_number"
NUMBER = (f"{CL}.collateralListDetails[].collateralReference", S, "")


def part(op: str, prefix: str, fields: dict) -> dict:
    return {column: (f"{op}.{prefix}{name}", how, "") for column, (name, how) in fields.items()}


# view -> (what one row is, primary key, code pairs, {column: (source, confidence, note)})
M = {
    "CLTRL_BASIC_DETAILS_VIEW": ("One collateral. Every collateral of the bank's list, also the kinds that have no detail operation.", ["COLLATERAL_NUMBER"],
        [("COLLATERAL_TYPE_VAL", "COLLATERAL_TYPE_CODE", "d_CollateralType")], {
        "COLLATERAL_NUMBER": NUMBER,
        "COLLATERAL_TYPE_VAL": (f"{CL}.collateralListDetails[].collateralType", S, "All 8 values are in the code list d_CollateralType."),
        "COLLATERAL_TYPE_CODE": (f"{CODES}.data[].codeId", S, ""),
        "COLLATERAL_GROUP_VAL": (f"{CL}.collateralListDetails[].collateralGroup", S, "No code id: d_CollateralGrp holds 12 of the 18 values."),
        "COLLATERAL_SUB_GROUP_VAL": (f"{CL}.collateralListDetails[].collateralSubGroup", S, "No code id: d_CollateralSubGrp holds 17 of the 25 values."),
        "BUSINESS_STATUS_VAL": (f"{CL}.collateralListDetails[].businessStatus", L, "No code id: the texts of d_Status do not fit a collateral."),
        "START_DATE": ("COLM.startDate", L, "Named startDate, deedStartDate or validFrom, by kind."),
        "REVIEW_DATE": ("COLM.reviewDate", S, ""),
        "SHORT_DESCRIPTION": ("COLM.shortDescription", S, ""),
        "RISK_COUNTRY": ("COLM.riskCountry", S, ""),
        "DESCRIPTION": ("COLM.description", S, ""),
        "PRIORITY_VAL": ("COLM.priority", L, ""),
        "EXPIRY_DATE": ("COLM.expiryDate", S, ""),
        "DEFERRED_TILL_DATE": ("COLM.deferredTillDate", S, "Only the invoice kind gives it."),
    }),
    "CLTRL_OWNER_DETAILS_VIEW": ("One owner of a collateral.", ["COLLATERAL_NUMBER", "CLTRL_OWNR_SEQ"], [], {
        "COLLATERAL_NUMBER": NUMBER,
        "CLTRL_OWNR_SEQ": (ROW, L, "Invented: the owner's number in the bank's answer. Only one kind gives a sequence id."),
        "CUSTOMER_REFERENCE": ("COLO.customerReference", S, "The vehicle kind does not give it."),
        "CUSTOMER_NAME": ("COLO.name", S, ""),
        "IDENTIFICATION_REFERENCE": ("COLO.identificationReference", L, "The demo rows hold the kind of document here ('Aadhar'), not a number."),
        "CUSTOMER_NAME_LOCAL_LANGUAGE": ("COLO.nameLocal", S, ""),
    }),
    "CLTRL_ENTITY_LINKAGE_VIEW": ("One link of a collateral to an account or a loan.", ["COLLATERAL_NUMBER", "COLLATERAL_LINK_ID"], [], {
        "COLLATERAL_NUMBER": NUMBER,
        "COLLATERAL_LINK_ID": (ROW, L, "Invented: the link's number in the bank's answer."),
        "START_DATE": ("COLL.startDate", S, ""),
        "END_DATE": ("COLL.endDate", S, ""),
        "ENTITY_TYPE_VAL": ("COLL.entityType", S, ""),
        "ACCOUNT_REFERENCE": ("COLL.accountReference", S, ""),
        "PERCENT_ALLOCATION": ("COLL.percent", S, ""),
        "PRIMARY_FALG": ("COLL.primary", S, ""),
        "EXTERNAL_ORG_NAME": ("COLL.externalOrgName", L, ""),
        "STATUS_VAL": ("COLL.status", L, "Only the bank deposit kind gives it."),
    }),
    "CLTRL_PROPETY_DETAILS_VIEW": ("One land or building collateral.", ["COLLATERAL_NUMBER"], [], {
        "COLLATERAL_NUMBER": NUMBER,
        "CUSTOMER_REFERENCE": ("COLO.customerReference", L, "The first owner of the answer."),
        **part(LAND, "collateralLandAndProperty.", {
            "OWNER_NAME": ("owner", S), "CO_OWNER": ("coOwner", S), "PROPERTY_NAME": ("propertyName", S),
            "PROPERTY_USE_VAL": ("propertyUsage", S), "PROPERTY_TYPE_VAL": ("propertyType", S),
            "MORTGAGE_TYPE_VAL": ("mortgageType", S), "MORTGAGE_SUB_TYPE_VAL": ("mortgageSubType", S),
            "COUNTRY": ("country", S), "ZIP_CODE": ("zipCode", S), "MAIL_BOX": ("mailBox", S), "CITY": ("city", S),
            "HOUSE_NUMBER": ("houseNumber", S), "STREET_NAME": ("street", S), "STATE": ("state", S),
            "BLOCK_NUMBER": ("blockNumber", S), "SQUARE_METER_AREA": ("squareMeterArea", S),
            "OWNERSHIP_TYPE_VAL": ("ownershipType", S), "LEASE_AGREEMENT_DATE": ("leaseAgreementDate", S),
            "ASSET_REGISTRATION_PLACE_VAL": ("agreementRegistrationPlace", L), "HOUSING_COMPANY": ("housingCompany", S),
            "PURCHASE_DATE": ("purchaseDate", S), "LAST_APPROVAL_DATE": ("lastApprovalDate", S), "LAND_COST": ("landCost", S),
            "DEED_COST": ("deedCost", S), "MAINTENANCE_COST": ("maintenanceCost", S),
            "OTHER_MISC_COST": ("otherMiscellaneousCost", S), "GROSS_VALUE": ("grossValue", S), "NET_VALUE": ("netValue", S),
            "REVALUED_NET_AMOUNT": ("revaluedNetAmount", S), "MARGIN": ("margin", S), "DISTRICT": ("district", S),
            "NUMBER_OF_ROOMS": ("noOfRooms", S), "AGE_OF_PROPERTY": ("ageOfProperty", S),
            "AGREMENT_VALIDITY_PERIOD": ("agreementValidityDay", G),  # a number of days, and the column is a date
        }),
    }),
    "CLTRL_VEHICLE_MACHINERY_VIEW": ("One vehicle or machine collateral.", ["COLLATERAL_NUMBER"], [], {
        "COLLATERAL_NUMBER": NUMBER,
        **part(VEH, "collateralVehicleMachinery.", {
            "MANUFACTURER": ("manufacturer", S), "MAKE": ("make", S), "MODEL": ("model", S), "ENGINE_NO": ("engineNumber", S),
            "CHASSIS_NUMBER": ("chassisNumber", S), "REGISTRATION_NUMBER": ("registrationNumber", S),
            "REGISTRATION_DATE": ("registrationDate", S), "REGISTERED_CITY": ("registeredCity", S),
            "REGISTRATION_COUNTRY": ("registrationCountry", S), "MARKET_VALUE": ("marketValue", S),
            "INVOICE_NUMBER": ("invoiceNumber", S), "YEAR_OF_MANUFACTURE": ("yearOfManufacturer", S),
            "INVOICE_DATE": ("invoiceDate", S), "TOTAL_PURCHASE_COST": ("totalPurchaseCost", S),
            "SAFE_LENDING_MARGIN": ("margin", L), "BANK_VALUATION": ("bankValuation", S), "REGISTRATION_ID": ("registrationId", S),
        }),
    }),
    "CLTRL_DEPOSITS_VIEW": ("One deposit that is held as a collateral.", ["COLLATERAL_NUMBER", "CLTRL_DEP_ID"], [], {
        "COLLATERAL_NUMBER": NUMBER,
        "CLTRL_DEP_ID": (ROW, L, "Invented: the deposit's number in the bank's answer."),
        **part(DEP, "collateralBankDepositDetails[].", {
            "TYPE_VAL": ("accountType", L), "TERM_DEPOSIT_REFERENCE": ("accountReference", L), "MATURITY_DATE": ("maturityDate", S),
            "HOLD_AMOUNT": ("holdAmount", S), "MARGIN": ("margin", S), "BANK_VALUATION": ("bankValuation", S),
            "HOLD_CURRENCY": ("holdAmountCurrency", S), "BANK_CURRENCY": ("bankValuationCurrency", S),
            "STATUS_VAL": ("status", L), "EXTERNAL_INTERNAL_FLAG_VAL": ("extInt", L),
        }),
    }),
    "CLTRL_GUARANTEE_VIEW": ("One guarantee collateral. The first guarantee of the answer, because the key is the collateral alone.", ["COLLATERAL_NUMBER"], [], {
        "COLLATERAL_NUMBER": NUMBER,
        **part(GUA, "collateralGuarantee[].", {
            "GUARANTEE_NUMBER": ("guaranteeNumber", S), "GUARANTEE_MARGIN": ("margin", S),
            "GUARANTEE_DOCUMENT_ISSUED_DATE": ("documentIssuedate", S), "GUARANTEE_TYPE_VAL": ("guaranteeType", S),
            "GUARANTEE_ISSUER": ("issuerName", S), "MARKET_VALUE_OF_TOTAL_COLLATERAL": ("marketValuation", L),
            "BANK_VALUATION": ("bankValuation", S),
        }),
    }),
    "CLTRL_INSURANCE_SECURITIES_VIEW": ("One insurance or value document of a collateral.", ["COLLATERAL_NUMBER", "CLTRL_INSRNC_VAL_ID"], [], {
        "COLLATERAL_NUMBER": NUMBER,
        **part(INS, "collateralInsuranceAndValueDoc[].", {
            "CLTRL_INSRNC_VAL_ID": ("collateralInsuranceValId", S), "DOCUMENT_TYPE_VAL": ("documentType", S), "ISSUER": ("issuer", S),
            "DOC_NUMBER": ("documentNumberFrom", L), "UNITS": ("units", S), "SURRENDER_VALUE": ("surrenderValue", S),
            "COLLATERAL_VALUE": ("collateralValue", S), "PREMIUM_AMT": ("premiumAmount", S), "START_DATE": ("startDate", S),
            "EXPIRY_DATE": ("expiryDate", S), "DATE_OF_BIRTH": ("dateOfBirth", S), "MARGIN": ("margin", S),
            "BANK_VALUATION": ("liquidationValue", G),
        }),
    }),
    "CLTRL_INVOICES_VIEW": ("One invoice of a collateral. The demo bank gives little more than its id.", ["COLLATERAL_NUMBER", "COLLATERAL_INVC_NUMBER"], [], {
        "COLLATERAL_NUMBER": NUMBER,
        **part(INV, "collateralInvoiceReceivable[].", {"COLLATERAL_INVC_NUMBER": ("collateralInvoiceId", S), "AMOUNT": ("assignedValue", G)}),
    }),
    "LIMIT_DETAILS_VIEW": ("One limit.", ["LIMIT_REF"], [], {
        "LIMIT_REF": (f"{LL}.limitDetails[].limitref", S, ""),
        "LIMIT_STATUS_VAL": (f"{LL}.limitDetails[].limitstatus", S, "No code id: no code list was found that fits."),
        "LIMIT_AMOUNT": (f"{LL}.limitDetails[].limitAmt", S, ""),
        "PARTY_ID": (f"{LV}.limit.limitonno", L, "Only when limitontyp is 1: the value is then a customer id. Read from the values, not from a document."),
        "ACCOUNT_REF": (f"{LV}.limit.limitonno", L, "Only when limitontyp is 4: the value is then an account reference. Read from the values."),
        **part(LV, "limit.", {
            "PARENT_LIMIT_REF": ("parentlimitRef", S), "LIMIT_TYPE_VAL": ("limittyp", S), "NO_LIMIT_CHECK": ("nolimitchk", S),
            "REVOLVING": ("rvlvng", S), "INTRADAY_LIMIT_AMOUNT": ("intradaylmtamt", S),
            "EFF_INTRADAY_LIMIT_AMOUNT": ("effIntradaylmtamt", S), "START_DATE": ("strtdt", S), "NEXT_REVIEW_DATE": ("nxtReviewdt", S),
            "EXPIRY_DATE": ("expirydt", S), "UTILIZED_AMOUNT": ("utilisedAmount", S),
            "UTILIZED_AMOUNT_IN_BASE_CURRENCY": ("utilisedAmountLcy", S), "LIMIT_AMOUNT_IN_BASE_CURRENCY": ("limitLcy", S),
            "TENURE": ("tenure", S), "TENURE_START_DATE": ("tenurestartdt", S), "TENURE_TYPE_VALUE": ("tenurebasis", L),
            "LIMIT_VALUATION_VAL": ("limitvaluation", S), "CURRENCY_RESTRICTION": ("curRestrction", S),
            "LIMIT_COUNTER_PARTY_RESTRICTION": ("counterpartyrestriction", S), "LIMIT_AMENDMENT_DATE": ("lastAmndmtdt", S),
            "UFN": ("ufn", S), "DOCUMENT_COMPLETED": ("documentcmpltd", S), "FACILITY_KEYWORD_VAL": ("facilityKeyword", S),
            "EXT_LIMIT_REF": ("externalReference2", G),
        }),
        "LIMIT_ALERT_PRECENTAGE": (f"{LV}.threshold.alertprcntg", S, ""),
    }),
}
NOT_LOADED = {
    "CLTRL_VALUATION_DETAILS_VIEW": "Its key has a valuation number and an invoice number, and the bank gives neither.",
    "CLTRL_APPRAISAL_DETAILS_VIEW": "Its key has an appraisal number, and the bank gives none.",
    "CLTRL_SHARES_BONDS_VIEW": "No detail operation for shares and bonds (21 collaterals). They are in CLTRL_BASIC_DETAILS_VIEW.",
    "CLTRL_PRECIOUS_METALS_VIEW": "No detail operation for precious metals (6 collaterals). They are in CLTRL_BASIC_DETAILS_VIEW.",
    "LIMIT_THRESHOLD_DETAILS_VIEW": "The threshold part of the answer (alert percentage, overnight amounts) has none of this view's columns.",
}


def main() -> None:
    views = {}
    for name, (one_row, key, pairs, columns) in M.items():
        views[name] = {
            "one_row_is": one_row, "load": "yes", "primary_key": key,
            "code_pairs": [{"value_column": v, "code_column": c, "system_code_name": n} for v, c, n in pairs],
            "columns": [{"column": c, "source": s, "confidence": how, "note": note, "primary_key": c in key}
                        for c, (s, how, note) in columns.items()],
        }
    out = {"generated": "2026-12-01", "status": "a model's draft; nobody who knows the bank has read it",
           "evidence": "the answers of 2 list calls and 302 detail calls of 2026-12-01, saved in api_cache/",
           "detail_operations": {str(t): {"operation": op, "path": f"/collateral/{p}/{{collateralReference}}"} for t, (op, p) in DETAIL.items()},
           "aliases": ALIASES, "not_loaded": NOT_LOADED, "views": views}
    (HERE / "field_map_lc.json").write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
    print(len(views), "views,", sum(1 for v in views.values() for c in v["columns"] if c["confidence"] in ("sure", "likely")), "columns to load")


if __name__ == "__main__":
    main()
