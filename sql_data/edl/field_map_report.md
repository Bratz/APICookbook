# Field map: bank APIs to the core views (draft, 2026-11-30, with real data)

This file holds real names. It stays in `sql_data/edl/`. The full map is `field_map.json`; `fm_build.py` writes both files.

## What the map is based on

- The API spec `api_specs/api-docs.json` (Swagger 2.0, base path `/Core`, 374 GET operations).
- Real GET responses of the demo bank for customer 146020 and account 101123400113666, saved in `api_samples/`. 24 calls returned data (3 by the coordinator, 21 in the second round; 19 of the 21 with HTTP 200, 2 with HTTP 400). `api_samples/_calls_round2.log` lists the second round.
- The first 5 calls failed with HTTP 404 only because Git Bash changed the path argument into a Windows path. `api_get.py` keeps the paths in the file.
- `sure` means: the names and the meanings match, and the field is in the real response or in the spec schema. Each column in `field_map.json` has `real_data`: seen, null (field there, no value for the demo customer), missing, or not checked.

## Counts for each view

| View | Columns | sure | likely | guess | none | Sources seen with a value | Sources null in the demo data |
|---|---|---|---|---|---|---|---|
| `ACCOUNT_VIEW` | 101 | 19 | 10 | 11 | 61 | 37 | 3 |
| `ACCOUNT_BALANCES_VIEW` | 26 | 11 | 4 | 5 | 6 | 18 | 2 |
| `MOVEMENT_VIEW` | 63 | 13 | 7 | 10 | 33 | 27 | 2 |
| `PARTY_VIEW` | 184 | 32 | 14 | 28 | 110 | 49 | 21 |
| `SYSTEM_CODES_VIEW` | 5 | 5 | 0 | 0 | 0 | 5 | 0 |

## Each view

### `ACCOUNT_VIEW`

Family ACCOUNT. One row for each account (key: pos type, pos id, sub id); 101 columns of master data.

Operations:

- `AMET0319FetchAcntLstUsingGET`: GET `/accountManagement/account/list`. Parameters: CustomerID or IdentifierValue or AccountReference (the spec says optional; the real API answers HTTP 400 without one); pageNum, pageSize optional.
- `RSTETViewAcntActv_POSTUsingGET`: GET `/accountManagement/account/view`. Parameters: accountReference (query, required). Real data: HTTP 400 NO_DATA_FOUND for the demo account, HTTP 200 for another account of the same customer.
- `AMET2020GetAcntDetails_wrapperUsingGET`: GET `/accountManagement/account/accountDetailsWithAddress/{accountReference}`. Parameters: accountReference (path, required).
- `AMET0395GetAcntUsrBlncsUsingGET`: GET `/accountManagement/account/balanceList`. Parameters: CustomerID (query, required); pageNum, pageSize, balanceOnDate optional.
- `AMETGetAccountDetails_POSTUsingGET`: GET `/accountManagement/account/enterpriseaccountdetails`. Parameters: AccountReference (query, required).
- `CBPETGetAccountDetailsUsingGET`: GET `/accountManagement/account/details/{accountReference}`. Parameters: accountReference (path, required).
- `AMET0316GetAcntDtlsW_POSTUsingGET`: GET `/accountManagement/accountManagement/account/accountRelations/{accountReference}`. Parameters: accountReference (path, required).

Key columns:

- `ACNT_POS_TYPE_VAL`: sure, from `AMET0316GetAcntDtlsW_POSTUsingGET.mandateHistoryMultirow[].posType`
- `ACNT_POS_ID`: sure, from `AMET0316GetAcntDtlsW_POSTUsingGET.mandateHistoryMultirow[].posNum`
- `ACNT_SUB_ID`: likely, from `AMET0316GetAcntDtlsW_POSTUsingGET.mandateHistoryMultirow[].subaccountId`

Code pairs: 16. The value has a source for 7. For 5 the spec names the system code, so the code id can be looked up (a guess). For 11 no API gives the code id: the load job needs invented code ids.

### `ACCOUNT_BALANCES_VIEW`

Family ACCOUNT. The only view with total, available and blocked balance for each account.

Operations:

- `AMET0395GetAcntUsrBlncsUsingGET`: GET `/accountManagement/account/balanceList`. Parameters: CustomerID (query, required); pageNum, pageSize, balanceOnDate optional.
- `AMET2020GetAcntDetails_wrapperUsingGET`: GET `/accountManagement/account/accountDetailsWithAddress/{accountReference}`. Parameters: accountReference (path, required).
- `AMET0316GetAcntDtlsW_POSTUsingGET`: GET `/accountManagement/accountManagement/account/accountRelations/{accountReference}`. Parameters: accountReference (path, required).
- `AMET0319FetchAcntLstUsingGET`: GET `/accountManagement/account/list`. Parameters: CustomerID or IdentifierValue or AccountReference (the spec says optional; the real API answers HTTP 400 without one); pageNum, pageSize optional.
- `CBPETGetAccountBalanceUsingGET`: GET `/accountManagement/account/balanceDetails/{accountReference}`. Parameters: accountReference (path, required).

Key columns:

- `ACNT_POS_ID`: sure, from `AMET0316GetAcntDtlsW_POSTUsingGET.mandateHistoryMultirow[].posNum`
- `ACNT_POS_TYPE_VAL`: sure, from `AMET0316GetAcntDtlsW_POSTUsingGET.mandateHistoryMultirow[].posType`
- `ACCOUNT_SUB_ID`: likely, from `AMET0316GetAcntDtlsW_POSTUsingGET.mandateHistoryMultirow[].subaccountId`
- `PARTY_ID`: sure, from `AMET0395GetAcntUsrBlncsUsingGET.accountBalanceList[].customerReference`

Code pairs: 1. The value has a source for 1. For 1 the spec names the system code, so the code id can be looked up (a guess). For 0 no API gives the code id: the load job needs invented code ids.

### `MOVEMENT_VIEW`

Family MOVEMENT. One row for each posting on an account (amount, debit/credit flag, dates, narration). The RETAIL_TRANSACTION views hold one transaction type each (transfers, cards, banker cheques), so they are not the main view.

Operations:

- `AMET8290AcntBalStatmntUsingGET`: GET `/accountManagement/account/CASATransactions/{accountReference}`. Parameters: accountReference (path), balanceType, fromDate, toDate (query, YYYYMMDD) required; pageNum, pageSize optional. The dates are bank dates: the demo rows are in 2030 and 2031.
- `CBCET2001CalcRNGBalUsingGET`: GET `/accountManagement/account/transactionHistory/{accountReference}`. Parameters: accountReference (path, required); fromDate, toDate, pageNum, pageSize optional.
- `AMET2020GetAcntDetails_wrapperUsingGET`: GET `/accountManagement/account/accountDetailsWithAddress/{accountReference}`. Parameters: accountReference (path, required).
- `AMET0316GetAcntDtlsW_POSTUsingGET`: GET `/accountManagement/accountManagement/account/accountRelations/{accountReference}`. Parameters: accountReference (path, required).

Key columns:

- `MOVEMENT_ID`: none, **no source**
- `ENTITY_ID`: sure, from `CBCET2001CalcRNGBalUsingGET.transactionHistory[].entityCode`

Code pairs: 9. The value has a source for 4. For 3 the spec names the system code, so the code id can be looked up (a guess). For 6 no API gives the code id: the load job needs invented code ids.

### `PARTY_VIEW`

Family CUSTOMER_PARTY. One row for each party (key: PARTY_ID); 184 columns of master data.

Operations:

- `CBPET0105BPQBEUsingGET`: GET `/customerManagement/customer/list/{customerCategory}`. Parameters: customerCategory (path, required: 1 individual, 2 company); pageNum, pageSize optional.
- `CBPET0106GetBPDetailsUsingGET`: GET `/customerManagement/customer/details`. Parameters: CustomerID (query; optional in the spec, needed in practice).

Key columns:

- `PARTY_ID`: sure, from `CBPET0106GetBPDetailsUsingGET.customerDetails.customerId`

Code pairs: 44. The value has a source for 20. For 12 the spec names the system code, so the code id can be looked up (a guess). For 32 no API gives the code id: the load job needs invented code ids.

### `SYSTEM_CODES_VIEW`

Family STATIC_REFERENCE_DATA. Key CODE_ID, CODE_VAL, LNG_CODE; all code pairs join to it.

Operations:

- `QZET0403FtchSysCodes_POSTUsingGET`: GET `/referenceData/systemcodes/list`. Parameters: none required; CodeName, pageNum, pageSize optional.
- `QZETGetSysCodeDefn_POSTUsingGET`: GET `/referenceData/systemcodes/definitionList`. Parameters: none required; pageNum, pageSize optional.

Key columns:

- `CODE_ID`: sure, from `QZET0403FtchSysCodes_POSTUsingGET.data[].codeId`
- `CODE_VAL`: sure, from `QZET0403FtchSysCodes_POSTUsingGET.data[].codeValue`
- `LNG_CODE`: sure, from `QZET0403FtchSysCodes_POSTUsingGET.data[].languageCode`

## Answers from the real data

**Position id, position type, sub account id of a customer account: yes, all three exist.**

- `AMET0316GetAcntDtlsW_POSTUsingGET` (account relations) returns `mandateHistoryMultirow[]` with `posNum` 101850, `posType` 1, `subaccountId` 1 for the demo account.
- `CBPETGetAccountDetailsUsingGET` returns `accountDetail.account.accountSchema.secondaryIdentification` = `1-101850`: the same pos type and pos id in one text.
- `RSTETViewAcntActv_POSTUsingGET` (view account) returns `account.pos_Id` and `account.accountType`, but it answered HTTP 400 (NO_DATA_FOUND, SYSTEM_CODES) for the demo account and HTTP 200 for account 101000000114437 (pos id 101933, type 1). Do not depend on it alone.
- The sub account id comes only from the mandate history row. One account was checked.

**System codes: a numeric code id and a language, yes.** `QZET0403FtchSysCodes_POSTUsingGET` with `CodeName=d_AccStat` returns `codeId` 90000, `codeValue`, `languageCode` (1 and 5 seen), `description`, `mnemonic`: 56 rows. With no code name it lists everything: 123,779 rows. The definition list has 2,342 code names (`codeName`, `codeType` only, no code id). `QZET0404FtchSysCodesForClientUsingGET` (by name, in the path) returns only the language of the request header: 29 rows, no paging.

**Paging.** Query parameters `pageNum` (from 1) and `pageSize`. Response fields `pageSize`, `pageNum`, `noOfPages`, `totalNoOfRecords`, `hasNext` ('Y' or 'N'). Page sizes 10, 100 and 500 all worked on the customer list (500 rows returned); a larger size was not tested. Single-record operations answer `pageSize` 22 and ignore paging.

**Size of the demo data.**

- Customers: 2,384 individuals (category 1) and 120 companies (category 2) by `totalNoOfRecords` of the customer list: 2,504. `clientCount` says 2,054; the reason for the difference is not known. Banks (category 3) were not counted.
- Accounts: `accountCount` says 874. The account list does not work without a customer, so there is no `totalNoOfRecords` for all accounts. Customer 146020 has 11 accounts in the account list and 9 in the balance list.
- Movements: 406 rows for the demo account (bank dates 2030 to 2031).

## Where the real data differs from the spec

- Account list: the spec says no parameter is required. The real API answers HTTP 400 without CustomerID, IdentifierValue or AccountReference. So accounts can only be listed customer by customer.
- Basic account details: `accountSubType` and `accountType` are texts ('CurrentAccount', 'Personal'), not codes.
- Balance details: the real nesting is `accountBalanceDetails.balance.amount.accountBalance`, `.creditLine`, `.dateTime`, `.creditDebitIndicator` ('Credit'); the spec says `balance.balanceDetails.balanceAmount`.
- Balance list: `instrumentType` returns 1 (the pos type), not the instrument type 34. `accountName`, `creationDate`, `lastUpdateDate`, `groupId` are null in all 9 rows.
- Statement: `bookingTime`, `componentType`, `transactionSource`, `bookingRequestId` are null in all rows. `reconciliationReferenceId` holds the account number. `transactionRef` is the transaction type and id ('271-10167').
- Customer details: the blocks `individual`, `corporate`, `address`, `contact`, `addressMultirow`, `contactMultirow` of the spec are not in the real response. Status 13 and 14 exist; the spec names only 1 and 4.
- Product ids: `instrumentId` of the list = `productId` of the balance list (5237); `productId` of the list is another number (1037).

## Key columns

- Confirmed with real data: `ACNT_POS_ID` and `ACNT_POS_TYPE_VAL` (account view, balances view), `PARTY_ID` (both views), `ENTITY_ID`, `CODE_ID`, `CODE_VAL`, `LNG_CODE`.
- Likely: the sub account id (`ACNT_SUB_ID`, `ACCOUNT_SUB_ID`): seen as 1 for one account, only in the mandate history row.
- **Still no source: `MOVEMENT_VIEW.MOVEMENT_ID`.** A statement row has no id of its own. In the first 20 real rows there are only 4 different transaction references, so one transaction has several rows. The load job needs an invented id (for example a counter in the order of the statement).

## How a load job lists all customers and accounts, and how many calls

With page size 500:

| Step | Operation | Calls |
|---|---|---|
| Customer list, category 1 and 2 | `CBPET0105BPQBEUsingGET` | 5 + 1 = 6 |
| Customer details, one for each customer | `CBPET0106GetBPDetailsUsingGET` | 2,504 |
| Account list, one for each customer (the only way to find the accounts) | `AMET0319FetchAcntLstUsingGET` | 2,504 |
| Balance list, one for each customer that has an account | `AMET0395GetAcntUsrBlncsUsingGET` | up to 874 |
| For each account: details with address, account relations (keys), basic details | 3 operations | 3 x 874 = 2,622 |
| Statement, for each account, one page if it has 500 rows or fewer | `AMET8290AcntBalStatmntUsingGET` | about 874 |
| All system codes, 123,779 rows | `QZET0403FtchSysCodes_POSTUsingGET` | 248 |
| **Total** | | **about 9,600 GET calls** |

The estimate uses 874 accounts from `accountCount`. If that count leaves out some accounts, add 5 calls for each more account. Loading only the code names that the code pairs use (about 20) needs about 20 calls in place of 248.

## Questions for a person who knows the bank

1. Is `posNum` / `posType` / `subaccountId` of the mandate history the EDL key of the account? Does every account have such a row? Is the sub account id always 1 for customer accounts?
2. Why does the view account operation fail (HTTP 400, NO_DATA_FOUND in SYSTEM_CODES) for account 101123400113666?
3. Movements: which invented key is acceptable for `MOVEMENT_ID`? Is one statement row one movement?
4. Is the API `codeId` (90000 for d_AccStat) the same number as the EDL `CODE_ID`? Which code name belongs to each code pair for which the spec names none?
5. Which product field is the EDL `PRODUCT_ID`: the instrument id (5237) or the product id (1037)?
6. Why does `clientCount` (2,054) differ from the customer list (2,504)? Does `accountCount` (874) cover all accounts?
7. Which operations give the movements of deposit and loan accounts (the statement operation is for CASA accounts)?
8. Many columns have no source (interest dates, flags, statement frequency, NPA status, most party attributes). Must the load job fill them with invented values, or leave them empty?
9. Other operations may fill a few more columns but were not mapped: interest condition, employment details, risk rating, active portfolio, migrated data search.

## Owner's answers, 2026-11-30

- Every account has a mandate-history row, and the sub account id is always 1.
- The API's code id is the same number as the EDL's code id.
- The EDL PRODUCT_ID is the instrument id (not the API's productId).
- Deposits and loans have their own domain APIs; the CASA statement is not their source.

Movement operations to check (not called yet):
- deposits: `/deposits/deposit/statement/{depositAccountReference}`
- loans: `/loans/enquiry/transactionList/{loanReference}`
- loans: `/loans/enquiry/loanMiniStatement/{loanReference}`
- loans: `/loans/repaymentHistory`

Still open:
- Which invented key is acceptable for a movement (statement rows have no id of their own)?
- Why do the customer and account counts disagree between operations?
- Why does the view-account call fail for some accounts?

Second round of answers, 2026-11-30:
- The invented key goes into the movement id column: the load job numbers the rows itself.
- Ignore the accounts for which the view-account call fails: the load job skips them and lists them.
- Still open: only the count difference between operations.
