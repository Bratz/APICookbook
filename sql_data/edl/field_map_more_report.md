# Field map for 13 more views (draft, 2026-11-30)

The full map is `field_map_more.json`; `fm_more.py` writes both files. No row is loaded from this map yet.

It is based on one real answer of each operation, for one demo customer and one of its accounts.

| View | One row is | Columns | sure | likely | guess | none | Seen with a value | Key columns with no sure or likely source |
|---|---|---|---|---|---|---|---|---|
| `ADDRESS_DETAILS_VIEW` | One address of a customer | 52 | 8 | 6 | 2 | 36 | 9 | none |
| `ADDRESS_CONTACT_DETAILS_VIEW` | The contact details of a customer | 15 | 3 | 2 | 2 | 8 | 3 | `CONTACT_TYPE_VAL`, `CONTACT_DETAILS_NUMBER` |
| `IDENTIFICATION_DETAILS_VIEW` | One identity document number of a customer | 12 | 8 | 0 | 1 | 3 | 6 | `PARTY_IDEN_ID` |
| `DOCUMENT_DETAILS_VIEW` | One document that a customer has to give or has given | 28 | 7 | 3 | 1 | 17 | 9 | `LEVEL_REFERENCE` |
| `BP_RISK_PROFILE_VIEW` | One risk rating of a customer | 12 | 5 | 1 | 2 | 4 | 6 | none |
| `FATCA_DETAILS_VIEW` | The tax residency statement of a customer (persons only in this draft) | 70 | 20 | 10 | 0 | 40 | 9 | none |
| `ACCOUNT_ADDRESS_VIEW` | The address that an account uses | 32 | 12 | 2 | 2 | 16 | 13 | `EFFECTIVE_FROM` |
| `ACCOUNT_RELATIONS_VIEW` | One customer who has a role on an account | 31 | 8 | 2 | 1 | 20 | 9 | none |
| `ACCOUNT_OPERATIONS_MANDATE_VIEW` | One period of an account's operating mandate (who may operate it) | 13 | 7 | 1 | 1 | 4 | 6 | `MANDATE_HISTORY_ID` |
| `ACCOUNT_MANDATE_VIEW` | One signing rule of an account: for a transaction type above an amount, which groups sign | 24 | 5 | 8 | 1 | 10 | 8 | `SEQ_ID` |
| `ACCOUNT_INTEREST_CONDITION_VIEW` | One interest rate step of an account (a condition, from an amount) | 44 | 16 | 4 | 1 | 23 | 18 | none |
| `CASH_BLOCKS_VIEW` | One amount blocked on an account | 32 | 11 | 4 | 0 | 17 | 14 | none |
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

## Questions for the owner

- Q1. Address type: is the address type code of the EDL the API's addressPurpose (a code, such as 16)? The API also has addressType as a text ('Legal', 'Permanent').
- Q2. Four key columns have no API field: the contact details number, the identification id, the mandate history id and the mandate sequence id. Is a number made by the load job acceptable, as it was for the movement id?
- Q3. Documents: the document submitted id is a key column and it is empty for every document of the demo customer. Can the document transaction number stand in for it? And is the level reference the customer id for documents at customer level (level 41)?
- Q4. Risk rating: the view has two pairs of dates (valid from/to, and risk rating valid from/till). Do both take the same API dates?
- Q5. Account address: 'effective from' is a key column with no API field. Is the account's opening date acceptable?
- Q6. Account relations: is the EDL party id the API's relatedCustomerReference, and the customer id its customerReference?
- Q7. Interest conditions: the view has two columns for the condition number and two for the net rate. Do both take the same API value?

## Views with an operation, not mapped

- `ACCOUNT_STATISTICS_VIEW`: The operation gives total credits and debits with no date. The view holds month, quarter and year averages for a balance date, which is a key column.
- `CUSTOMER_EMPLOYMENT_DETAILS_VIEW`: The key column (employee id) and most other fields are empty for the demo customer.
- `CUSTOMER_ADDITIONAL_DETAILS_VIEW`: The operation returns 2 fields, both empty, for a view of 86 columns.
