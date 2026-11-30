# Field map for the reference lists: banks, branches, products and rates (draft, 2026-11-30)

The full map is `field_map_reference.json`; `fm_loans.py` writes both files from the drafts in `map_reference/`. No row is loaded from this map yet.

A model drafted it from one real answer of each operation, for one demo customer and one loan that was paid out. Nobody who knows the bank has reviewed it.

| View | One row is | Columns | sure | likely | guess | none | Seen with a value | Can it load |
|---|---|---|---|---|---|---|---|---|
| `BANK_MASTER_VIEW` | One bank of the bank structure. | 7 | 3 | 1 | 0 | 3 | 4 | yes |
| `BRANCH_MASTER_VIEW` | One distinct branch id seen on loan answers and account answers. The rows are derived, they are not a list of all branches. | 42 | 2 | 7 | 0 | 33 | 7 | yes |
| `CURRENCY_DIRECTORY_VIEW` | One currency of the currency directory. | 5 | 0 | 0 | 0 | 5 | 0 | no: There is no source for the currency name, the ISO number or the rounding rule. Only the currency code appears, on exchange rates and product currencies, and a code alone is too weak to load. |
| `CURRENCY_INTEREST_DETAILS_VIEW` | One amount slab of one interest condition of one product. | 25 | 0 | 0 | 0 | 25 | 0 | no: The only source, the interest condition details call (CDET), returned an error and no rows. The key column AMOUNT_ABOVE and the rate columns have no API field in any other answer. |
| `CURRENCY_INTEREST_VIEW` | One interest condition of one product in one currency. | 21 | 10 | 5 | 1 | 5 | 12 | yes |
| `EXCHANGE_RATE_VIEW` | One exchange rate of a quoted currency against the reference currency, for one rate purpose on one date. | 25 | 2 | 7 | 0 | 16 | 7 | yes |
| `PRODUCT_CURRENCY_VIEW` | One currency allowed for one product, in one entity. | 21 | 4 | 2 | 2 | 13 | 5 | yes |
| `PRODUCT_VIEW` | One product (instrument) of the bank. | 24 | 1 | 3 | 2 | 18 | 4 | yes |
| `SUBSIDIARY_DTLS_VIEW` | One subsidiary company of one party (customer), with owner type and ownership share. | 18 | 0 | 0 | 0 | 18 | 0 | no: Operational units do not fit this view. The view holds subsidiaries of a party with ownership data, and no API answer here has a subsidiary id, a party id of the owner or an ownership share. |

## Calls

- `BSET0804FtchBankLst_POSTUsingGET` (`/bankstructure/bank/list`): 1 in all
- `BSET0105FtchOULst_POSTUsingGET` (`/bankstructure/operationalUnit/entityList`): 1 in all
- `FIETGetProductDtlsUsingGET` (`/referenceData/product/list`): 1 for each customer that is asked for its products
- `FIET3302GetPdtCrnLst_GETUsingGET` (`/productSetUp/productCurrency/list`): 1 for each product
- `FIET1401GetCrncyIntrLst_POSTUsingGET` (`/productSetUp/instruments/currencyInterest/list`): 1 for each product
- `FIET4301GetCIntrDtls_GETUsingGET` (`/productSetUp/instruments/currencyInterestDetails/{interestConditionNumber}`): the bank refused the one call that was tried
- `MIET1210ListOthrPrpsEXRTUsingGET` (`/marketInformation/exchangeRatesAsOnDate`): 1 in all (17 rates)
- `MIET1106ListINRTUsingGET` (`/referenceData/directory/interestRates`): 3 in all (53 rates)
- `AMET2020GetAcntDetails_wrapperUsingGET` (`/accountManagement/account/accountDetailsWithAddress/{accountReference}`): none: already saved for each account
- `CBCETGetLoanDetailsIBUsingGET` (`/loans/loan/detailsIB/{loanReference}`): none: already saved for each loan

## Questions still open (most ask if a column with no source may stay empty)

### `BANK_MASTER_VIEW`

- Is the business partner number of the bank the same as the Bank CIF no (PARTY_ID)?
- BANK_CODE has no clear source. The API field mnemonic is described as the bank mnemonic but holds the word Active in the demo data. Should BANK_CODE stay empty, or take the entity (GBANK)?
- COUNTRY_OF_OPERATION and LAST_MODIFIED_DATE have no API field. Is it fine to leave them empty?

### `BRANCH_MASTER_VIEW`

- The rows are derived from the branch fields on loans and accounts. A branch with no loan and no account will be missing. Is that acceptable for this view?
- ENTITY_ID is a key column. Only the loan answer has an entity (the operational unit of the loan). Is that the unit the branch reports to, and what should a branch seen only on accounts get?
- COUNTRY is left out because the country on these answers is the customer address country, not the branch country. Agreed?
- The address lines come from the account answer and the other fields from the loan answer, joined on branchId. Is one branchId always the same branch in both?

### `CURRENCY_DIRECTORY_VIEW`

- No API operation lists currencies. Is there a currency directory call, or a code list d_CurrCode export, that gives code, name and rounding?
- The exchange rate and product currency answers give only the currency code (USD, SGD). Is a view with only CURRENCY_CODE filled worth loading?

### `CURRENCY_INTEREST_DETAILS_VIEW`

- The details call failed in the demo bank (error 19, it names the request parameter instrumentReference). Which parameters does the call need?
- The key column AMOUNT_ABOVE and all rate columns can only come from this call. Can a working answer be captured so the fields can be mapped?
- Should PRODUCT_ID and CID_REFERENCE then come from the request (instrument id and interest condition number)?

### `CURRENCY_INTEREST_VIEW`

- Is CID_REFERENCE the interest condition number (104243)?
- The dates come with 14 digits (YYYYMMDDHHMMSS). Can the load job cut them to a date and time?
- DEBIT_OVERDRAFT has no API field and the spec names no code list for category, practice or frequency. Is that acceptable?

### `EXCHANGE_RATE_VIEW`

- The view has no primary key in the data model. Which columns tell two rows apart (counter currency, reference currency, purpose, date)?
- REF_CURNCY is Integer but the API gives the currency as text (USD), so it is left out. Should the column be text, or does it hold a number code of the currency?
- RATE_SRC_VAL is Integer but the API gives the source as a word (Manual), not the code 3 of d_Source, so it is left out. Should the load job turn the word into the code?
- ENTITY_CODE has no API field. Should it take the entity the call was made for?

### `PRODUCT_CURRENCY_VIEW`

- Is the API interest calculation method the same thing as INTEREST_FRACTION_VAL?
- The spec names no code list for the accrual frequency or the calculation method. Which code lists do they use?
- The call is made once for each product (54 calls). The key of product, currency and entity looks unique. Can one product have the same currency twice in one entity?

### `PRODUCT_VIEW`

- INTERNAL_PRODUCT_NAME_VAL and EXTERNAL_PRODUCT_NAME_VAL are Integer, but the API names are text, so they are left out. Should they hold the productId number, read through d_Prod_Int_Name and d_Prod_Ext_Name?
- The labels of PRODUCT_TYPE_VAL and INSTRMNT_TYPE_VAL are crossed. Which of the two takes the API instrumentType (34)?
- Should PRODUCT_NAME take the internal or the external product name?

### `SUBSIDIARY_DTLS_VIEW`

- The columns describe the subsidiaries of a customer (owner type, ownership percentage, date of origin). Operational units of the bank are not that. Is there a customer API that lists subsidiaries?

