# Field map for the term deposit views (draft, 2026-11-30)

The full map is `field_map_deposits.json`; `fm_loans.py` writes both files from the drafts in `map_deposits/`. No row is loaded from this map yet.

A model drafted it from one real answer of each operation, for one demo customer and one loan that was paid out. Nobody who knows the bank has reviewed it.

| View | One row is | Columns | sure | likely | guess | none | Seen with a value | Can it load |
|---|---|---|---|---|---|---|---|---|
| `DEP_ACC_ADDRESS_VIEW` | One address of one customer of one deposit. | 29 | 0 | 0 | 0 | 29 | 0 | no: The key columns ACCOUNT_SUB_ID and VLD_FRM have no API field, and no answer has an address type. The only address fields (DDET.depositDetails) hold values that are clearly not an address in the real answer. |
| `DEP_ACC_NOMINEE_DETAILS_VIEW` | One nominee of one deposit. | 22 | 0 | 0 | 7 | 15 | 7 | no: The key column NMN_GRDN_ID has no API field, and the only relation row in the real answer is the customer, not a nominee. No answer has nominee percentage, date of birth, guardian or address. |
| `DEP_ACC_RELATION_DETAILS_VIEW` | One relation between a deposit and a customer (holder, joint holder and so on). | 12 | 6 | 2 | 0 | 4 | 8 | yes |
| `DEP_ACC_SETTLMENT_DETAILS_VIEW` | One settlement instruction of one deposit (the account that funds it or receives interest or principal). | 51 | 3 | 4 | 3 | 41 | 10 | no: Left out for now (owner agreed, 2026-11-30): the key allows one row for a deposit, and the bank gives a list of settlement instructions. |
| `DEP_FUND_HOLD_VIEW` | One fund hold (lien) on one deposit. | 16 | 0 | 0 | 0 | 16 | 0 | no: The key column FUND_HOLD_ID has no API field. No answer lists holds; only a total lien amount and a lien marking flag exist. |
| `DEP_INTEREST_CONDITIONS_VIEW` | One interest condition (one rate band) of one deposit. | 21 | 2 | 6 | 3 | 10 | 8 | no: The key columns INTRST_CNDTN_NUM and AMT_FRM have no API field. The answers hold one interest rate per deposit, not a list of conditions. The listed columns show what could be filled if the owner accepts one fixed condition per deposit. |
| `DEPOSIT_ACTIVITY_VIEW` | One event of one deposit (creation, renewal, closure and so on). | 32 | 8 | 11 | 1 | 12 | 19 | yes |
| `DEPOSIT_BALANCES_VIEW` | The amounts and balances of one deposit as of the day of the load. | 31 | 12 | 9 | 1 | 9 | 19 | yes |
| `DEPOSIT_VIEW` | One deposit (one deal) of a customer. | 102 | 22 | 26 | 7 | 47 | 44 | yes |
| `DEPOST_DEAL_CASA_LINK_VIEW` | One link between a deposit and a current or savings account. | 16 | 2 | 3 | 3 | 8 | 8 | no: The view columns have no descriptions and no answer has a field that names a linked current or savings account. The key could be filled, but loading every deposit here would claim links that the answers do not show. |
| `MOVEMENT_VIEW` | One posting (transaction) on one deposit account. | 63 | 10 | 15 | 1 | 37 | 20 | yes |

## Calls

- `DEPET0203GetDealLst_POSTUsingGET_1` (`/deposits/depositList`): 1 for each customer
- `DEPET0202GetDealDtlsUsingGET_1` (`/deposits/{dealId}`): 1 for each deposit
- `DEPET0202GetDealDtlsWrapperUsingGET` (`/deposits/{dealId}/details`): 1 for each deposit
- `DEPET0715MtrdDpstAmt_POSTUsingGET` (`/deposits/maturedDeposit/{dealId}`): 1 for each deposit
- `DEPET0401GetDealEvntLst_POSTUsingGET` (`/deposits/dealEventList/{dealId}/{dealType}`): 1 for each deposit
- `AMET8290AcntBalStatmntUsingGET_1` (`/deposits/deposit/statement/{depositAccountReference}`): 1 for each deposit
- `DEPET0316GetNomineeRlts_GETUsingGET` (`/deposits/fetchDepositRelations`): 1 for each deposit
- `DEPET1051GetDepHeaderDtls_POSTUsingGET` (`/deposits/{dealPosNum}/{dealPosTyp}`): 1 for each deposit

## The owner's answers (2026-11-30)

- The deposit's key is the deal id with its own position type (such as 551), not the account position: the same rule as for loans.
- A deposit's transactions go into the movement view, with the deposit's position in the account key columns and the position type built into the movement id.
- Settlement details is left out for now: its key allows one row for a deposit, and the bank gives a list.

## Questions still open (most ask if a column with no source may stay empty)

### `DEP_ACC_ADDRESS_VIEW`

- DDET has address lines, but the real values are not addresses (first line 101, second line Authorised). Is there another API for the address of a deposit?
- Should this view take the customer's own address from the customer APIs instead?

### `DEP_ACC_NOMINEE_DETAILS_VIEW`

- The demo deposit has one relation (type 237, the customer). Do nominees come as rows of the same list with another relation type? Which type?
- The key column NMN_GRDN_ID (nominee guardian id) has no API field. Is there another API for nominees and guardians?

### `DEP_ACC_RELATION_DETAILS_VIEW`

- Is CUSTOMER_NAME_OF_REFERENCE the related customer (bpId) or the owner of the deposit (ownrBpId)?
- The spec names no code list for the relation type (237). Which list is it?
- The answer has no valid till date and no status. Is it right to leave VALID_TILL and STATUS_VAL empty?

### `DEP_ACC_SETTLMENT_DETAILS_VIEW`

- The key (deposit, product, entity) allows one row per deposit, but a deposit can have several settlement instructions. Should the job make one row per deposit and put each account in its own column by eventSequenceId?
- Is the deposit key the deal pair (dealId 10549, dealType 551) and not the account pair (productaccountid 10961, type 17)? DREL calls 10549 the pos id of the deposit account, and for loans the owner chose the deal-like id.
- No answer has beneficiary, bank or remittance fields. Is it right to leave all of them empty?
- Which is the number of renewals: noOfRenewals (0) or renewalNumber of the list (1)?

### `DEP_FUND_HOLD_VIEW`

- The details give only a total lien amount (0.0) and a lien flag. Is there another API that lists the holds on a deposit?

### `DEP_INTEREST_CONDITIONS_VIEW`

- No answer gives a condition number or an amount from, and both are key columns. May the job write one condition per deposit with number 1 and amount from 0?
- Is there another API that lists the interest conditions (rate bands) of a deposit?
- Is productAddOnRate (6.25, the same as the rate) a spread or the full rate?

### `DEPOSIT_ACTIVITY_VIEW`

- Is the deposit key the deal pair (dealId 10549, dealType 551) and not the account pair (productaccountid 10961, type 17)? DREL calls 10549 the pos id of the deposit account, and for loans the owner chose the deal-like id.
- Is eventId unique inside one deposit, so that deal id, deal type and eventId tell all events apart?
- TRANSACTION_DATE and VALUE_DATE have no own field. Should they repeat eventDate and eventValueDate?
- The spec names no code list for event purpose, event status and payment mode. Which lists are they?

### `DEPOSIT_BALANCES_VIEW`

- Is the deposit key the deal pair (dealId 10549, dealType 551) and not the account pair (productaccountid 10961, type 17)? DREL calls 10549 the pos id of the deposit account, and for loans the owner chose the deal-like id.
- Is BALANCE_DATE the validDate of the details answer (the day of the call)?
- INTEREST_AMOUNT has no clear source. Is it the indicative interest (93.75) or the accrued interest (0.0)?
- The list gives balance and availableBalance (both 1500) and the details give actualBalance. Is availableBalance right for AVAILABLE_BALANCE?

### `DEPOSIT_VIEW`

- Is the deposit key the deal pair (dealId 10549, dealType 551) and not the account pair (productaccountid 10961, type 17)? DREL calls 10549 the pos id of the deposit account, and for loans the owner chose the deal-like id.
- May the load job call the details (DDET2) once per deposit? About half of the columns come only from it.
- Is DEPOSIT_TYPE_VAL the instrument type (221 term deposit)?
- Which field is the ownership type: modeOfHolding or operationMode (1 single, 2 joint)?

### `DEPOST_DEAL_CASA_LINK_VIEW`

- What is a deposit to CASA link: the funding or settlement account of every deposit, or only sweep deposits tied to an account?
- The view columns have no labels or descriptions. Can the owner give their meaning (STATUS_VAL, EVENT_DATE, START_DATE, EXTERNAL_NUMBER)?
- Is there another API that lists the deposits linked to an account?

### `MOVEMENT_VIEW`

- Which deposit pair goes into ACNT_POS_ID and ACNT_POS_TYPE_VAL: the deal (10549, type 551) or the account position (10961, type 17)? Current accounts use an account position.
- The load job makes MOVEMENT_ID. How will deposit movement ids stay apart from the ids of current account and loan rows?
- The statement has no row id. If a load is repeated, how does the job know a posting is already loaded?
- TXN_NARRATION is an Integer column, so the text cannot fill it. Is the data type wrong?

