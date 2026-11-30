# Field map for 13 more views (draft, 2026-11-30)

The full map is `field_map_more.json`; `fm_more.py` writes both files. No row is loaded from this map yet.

It is based on one real answer of each operation, for one demo customer and one of its accounts.

| View | One row is | Columns | sure | likely | guess | none | Seen with a value | Key columns with no sure or likely source |
|---|---|---|---|---|---|---|---|---|
| `ADDRESS_DETAILS_VIEW` | One address of a customer | 52 | 9 | 6 | 2 | 35 | 9 | none |
| `ADDRESS_CONTACT_DETAILS_VIEW` | The contact details of a customer | 15 | 3 | 3 | 1 | 8 | 3 | `CONTACT_TYPE_VAL` |
| `IDENTIFICATION_DETAILS_VIEW` | One identity document number of a customer | 12 | 8 | 2 | 0 | 2 | 6 | none |
| `DOCUMENT_DETAILS_VIEW` | One document that a customer has to give or has given | 28 | 8 | 6 | 0 | 14 | 8 | none |
| `BP_RISK_PROFILE_VIEW` | One risk rating of a customer | 12 | 7 | 3 | 0 | 2 | 6 | none |
| `FATCA_DETAILS_VIEW` | The tax residency statement of a customer (persons only in this draft) | 70 | 20 | 15 | 0 | 35 | 9 | none |
| `ACCOUNT_ADDRESS_VIEW` | The address that an account uses | 32 | 12 | 5 | 1 | 14 | 13 | none |
| `ACCOUNT_RELATIONS_VIEW` | One customer who has a role on an account | 31 | 10 | 2 | 1 | 18 | 9 | none |
| `ACCOUNT_OPERATIONS_MANDATE_VIEW` | One period of an account's operating mandate (who may operate it) | 13 | 7 | 3 | 0 | 3 | 6 | none |
| `ACCOUNT_MANDATE_VIEW` | One signing rule of an account: for a transaction type above an amount, which groups sign | 24 | 5 | 10 | 0 | 9 | 8 | none |
| `ACCOUNT_INTEREST_CONDITION_VIEW` | One interest rate step of an account (a condition, from an amount) | 44 | 17 | 10 | 0 | 17 | 18 | none |
| `CASH_BLOCKS_VIEW` | One amount blocked on an account | 32 | 11 | 5 | 0 | 16 | 14 | none |
| `COUNTRY_DIRECTORY_VIEW` | One country | 5 | 3 | 1 | 0 | 1 | 4 | none |

## Calls

- `CBPET0106GetBPDetailsUsingGET` (`/customerManagement/customer/details`): none: already saved for each customer
- `AMET0316GetAcntDtlsW_POSTUsingGET` (`/accountManagement/accountManagement/account/accountRelations/{accountReference}`): none: already saved for each account
- `AMET2020GetAcntDetails_wrapperUsingGET` (`/accountManagement/account/accountDetailsWithAddress/{accountReference}`): none: already saved for each account
- `AMET0807ViewMandateMatrix_POSTUsingGET` (`/accountManagement/accountManagement/account/mandateMatrix/{accountReference}`): 1 for each account
- `AMET1703GetInstConDtls_POSTUsingGET` (`/accountManagement/account/interestCondition`): 1 for each account
- `AMET1703GetInstConDtls_POSTUsingGET` (`/accountManagement/account/interestCondition`): the same call
- `AMET0117FtchBlckLstUsingGET` (`/accountManagement/account/blockList/{accountReference}`): 1 for each account, more if it has over 20 blocks
- `BRET0303GetRiskRatingUsingGET` (`/customerManagement/customer/riskRatingDetails`): 1 for each customer
- `BRET1592FetchRetailsFatcaDetailsUsingGET` (`/customerManagement/customer/{customerId}/fatcaDetails/retail`): 1 for each customer
- `QZET0113FetchCountryCodesUsingGET` (`/referenceData/directory/details/{countryCode}`): 1 for each country code in the loaded rows

## Code pairs

A code id is filled for these pairs. The other pairs of these views have no code list named in the API spec.

- `ADDRESS_DETAILS_VIEW`: `ADRS_TYPE_CODE` = d_AddrTyp
- `IDENTIFICATION_DETAILS_VIEW`: `IDENTIFIER_TYP_CODE` = d_BPNationalID
- `DOCUMENT_DETAILS_VIEW`: `DCMNT_PRPS_CODE` = d_DocRqdPurpose, `DCMNT_STAT_CODE` = d_DocStat, `LVL_TYPE_CODE` = d_DocLvl
- `BP_RISK_PROFILE_VIEW`: `RATING_AGENCY_CODE` = d_RatingAgencyCode, `RATING_CODE` = d_RatingCode
- `FATCA_DETAILS_VIEW`: `FATCA_STATUS_CODE` = d_prodFatcaStatus, `CAPACITY_OF_SIGNATORY_CODE` = d_SignatoryCapacity, `REASON_US_TIN_NOT_AVAILABLE_1_CODE` = d_selectReasonFatca, `REASON_US_TIN_NOT_AVAILABLE_2_CODE` = d_selectReasonFatca, `REASON_US_TIN_NOT_AVAILABLE_3_CODE` = d_selectReasonFatca
- `ACCOUNT_ADDRESS_VIEW`: `ACNT_POS_TYPE_CODE` = d_PosTyp, `ADDRESS_TYPE_CODE` = d_AddrTyp
- `ACCOUNT_RELATIONS_VIEW`: `RELATION_TYPE_CODE` = d_BPReln, `ACNT_POS_TYPE_CODE` = d_PosTyp
- `ACCOUNT_OPERATIONS_MANDATE_VIEW`: `ACNT_POS_TYPE_CODE` = d_PosTyp
- `ACCOUNT_MANDATE_VIEW`: `ACNT_POS_TYPE_CODE` = d_PosTyp
- `ACCOUNT_INTEREST_CONDITION_VIEW`: `ACNT_POS_TYPE_CODE` = d_PosTyp, `OVERRIDE_TYPE_CODE` = d_OverrideTyp, `INTEREST_PRACTICE_CODE` = d_IntrPractice, `APPLICATION_FREQUENCY_CODE` = d_IntrApplFreq, `RATE_TYPE_CODE` = d_IntrstRtType, `INTEREST_CATEGORY_CODE` = d_IntrCatg
- `CASH_BLOCKS_VIEW`: `ACNT_POS_TYPE_CODE` = d_PosTyp

## Open question

- Contact details: the key column CONTACT_TYPE_VAL has only a guessed source (the purpose code of the contact block, 31). Until it is confirmed, no contact row is loaded.

## The owner's answers (2026-11-30)

- Address type: the code addressPurpose (the column is an integer, so the text addressType cannot be stored).
- Key columns with no API field (contact details number, identification id, mandate history id, mandate sequence id): a number made by the load job.
- Documents: the document submitted id is a number made by the load job (a customer has one transaction number for all documents); the level reference is the customer id.
- Risk rating: both pairs of dates take the same API dates.
- Account address: 'effective from' is the valid-from date of the customer's address with the same purpose.
- Account relations: the party id is relatedCustomerReference, the customer id is customerReference.
- Interest conditions: both number columns and both rate columns take the same API value.

## Views with an operation, not mapped

- `ACCOUNT_STATISTICS_VIEW`: The operation gives total credits and debits with no date. The view holds month, quarter and year averages for a balance date, which is a key column.
- `CUSTOMER_EMPLOYMENT_DETAILS_VIEW`: The key column (employee id) and most other fields are empty for the demo customer.
- `CUSTOMER_ADDITIONAL_DETAILS_VIEW`: The operation returns 2 fields, both empty, for a view of 86 columns.
