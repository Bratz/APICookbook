# ACCOUNT_VIEW: draft in the owner's voice

draft by a model in the owner's voice (2026-12-01); not reviewed by an analyst.

## Use when

One row for each account the bank holds for a customer: what it is, whose it is, and what state it is in. Start here for counts and lists of accounts, and for an account's product, currency, branch and status. The money is elsewhere. Balances live in ACCOUNT_BALANCES_VIEW and postings in MOVEMENT_VIEW; addresses are in ACCOUNT_ADDRESS_VIEW.

## Columns

| Column | Meaning | Based on |
|---|---|---|
| `ACCOUNT_IBAN` | The account's IBAN. In the loaded data it is almost always the plain account number over again, so don't expect a country code and check digits. If someone asks for an account by number, ACCOUNT_REF is the column. | data, spec |
| `ACCOUNT_BBAN` | The basic bank account number, the national form that an IBAN is built from. Empty here. | workbook |
| `PRODUCT_ID` | The product the account was opened under, as an id. The owner settled that this is the instrument id. For the product's name, read ACCOUNT_PRODUCT on the same row. | data, map |
| `BSPL_ID` | The id of the ledger account this account is booked under. Filled on about a quarter of the rows, all with one value, so it tells you little here. | data, spec |
| `ACCOUNT_TYPE_VAL` | The type of account as a code: 40 is a savings account and 48 a current account. A few rows carry 0, which nobody has explained. No code list is loaded for it, so the names cannot be looked up; filter on the numbers. | data, map |
| `ACCOUNT_TYPE_CODE` | Meant to be the code list id for ACCOUNT_TYPE_VAL. It is empty, which is why that column's names cannot be joined. | workbook |
| `ACCOUNT_REF` | The account number, the one printed for the customer. Every account has its own. It is text: quote it, and keep any leading digits as they are. | data, spec |
| `ACCOUNT_NAME` | The name on the account. Usually the customer's own name, and on most rows it matches PARTY_NAME. It is a person's name, so treat it as personal data. | data, spec |
| `ACCOUNT_USAGE_VAL` | What the account is used for. Nearly every loaded account is 1, General. The list also has values for a bank's own accounts with other banks, such as 7 for a nostro account. | data, spec |
| `ACCOUNT_USAGE_CODE` | The id of the code list behind ACCOUNT_USAGE_VAL. For the join to the codes view only. | map |
| `ACCOUNT_PRODUCT` | The product's short name, such as "Saving- Individual" or "A_SB_Salary". This is what to show when someone asks which product an account is. The names are the bank's own labels, underscores and all. | data, spec |
| `ACCOUNT_CURRENCY` | The currency the account is held in, as a three-letter code. Most loaded accounts are in USD, a few in KWD. Group by this when a question says "per currency" and is about accounts. | data, spec |
| `ACCOUNT_STATUS_VAL` | Where the account record stands in the bank's own process: 1 on hold, 2 active, 4 verified, 7 inactive, and several "modified" states in between. It is not the same thing as BUSINESS_STATUS_VAL. An account can be active here and still wait for its first deposit there. | data, spec |
| `ACCOUNT_STATUS_CODE` | The id of the code list behind ACCOUNT_STATUS_VAL. It joins to the codes view and does nothing else. | map |
| `PRODUCT_TYPE_VAL` | The broad kind of product: 34 is a cash account, 401 a line of credit. The same list has 221 for a term deposit and 247 for a recurring deposit, though none of those is in this view's rows. | data, spec |
| `PRODUCT_TYPE_CODE` | The id of the code list behind PRODUCT_TYPE_VAL. | map |
| `PARTY_ID` | The customer number of the account's owner. One customer can hold many accounts; one in the loaded data has 61. This is the column for "the accounts of customer 146020". | data, spec |
| `PARTY_NAME` | The name of the customer who owns the account. On a handful of rows the bank sent the customer number in place of a name, so don't rely on it to find a customer. Use PARTY_ID. | data, spec |
| `ENTITY_ID` | The bank entity the account belongs to. The loaded rows all say GPRDTTSTOU. The workbook's note names another entity, which was true of some other installation. | data, spec |
| `BRANCH_CODE` | The branch the account belongs to, as its number. Every loaded account sits in branch 101. | data, spec |
| `BRANCH_NAME` | The name of that branch. "Branch1" throughout the loaded data. | data, spec |
| `BUSINESS_STATUS_VAL` | The state of the account as the business sees it: 11 active, 23 pending first deposit, 2 debit freeze, 3 credit freeze, 20 blocked. The list also has 8 for inactive and 6 for dormant. When someone says an account is "frozen", "dormant" or "blocked", they mean this column, not ACCOUNT_STATUS_VAL. A few rows have no value. | data, spec |
| `BUSINESS_STATUS_CODE` | The id of the code list behind BUSINESS_STATUS_VAL. | map |
| `USER_BRANCH_ID` | The branch of the teller or user, as opposed to the account's branch. Empty. | workbook |
| `USER_BRANCH_NAME` | The name that goes with USER_BRANCH_ID. Empty too. | workbook |
| `TAX_APPLICABILITY` | Whether withholding tax applies to the account. The workbook calls it a yes or no flag. Empty, so which values stand for yes and no is unconfirmed. | workbook |
| `NEGATIVE_CREDT_APPL` | Whether negative credit interest can apply, meaning the customer pays to hold a balance. A yes or no flag by the workbook. Empty. | workbook |
| `NETTING_FLAG` | A flag for netting under limits. The workbook says no more than that, and the column is empty. | workbook |
| `SUSPEND_INT_APLCTN_FLG` | Set when interest has been stopped on the account. Empty in the loaded data. | workbook |
| `OD_ALLOWED` | Whether the account may go overdrawn. This would answer "which accounts have an overdraft", but nothing is loaded into it. | workbook |
| `POOLING_PARTICIPANT` | Whether the account takes part in balance pooling. Empty. | workbook |
| `SALARTY_ACCOUNT_FLAG` | Marks a salary account. Empty: the bank's API has no yes or no field for it, only a sub-type from which it could be guessed, and a guess was not loaded. The name is misspelt in the model. | workbook, map |
| `CARD_LINKED_FLAG` | Whether a debit card is linked to the account. Empty. | workbook |
| `OFFSET_IND` | An indicator for interest offset. Empty, and the workbook does not say what is offset against what. | workbook |
| `CHEQUEBOOK_ALLOWED` | Whether the account may have a cheque book. Read 1 as yes and 2 as no. Some rows hold 0, which is neither, and a few are empty. The workbook promises the words yes and no; the data holds numbers. | data, map |
| `ACCOUNT_OPEN_DATE` | The day the account was opened, in the bank's calendar. The loaded accounts were opened between 2020 and 2031 by that calendar. This is the date for "accounts opened in" questions. | data, spec |
| `STATUS_CHANGE_DATE` | When the account's status last changed. Empty. There is a second column with nearly the same name, STATUS_CHANGED_ON, and no note says how the two differ. | workbook |
| `ACCOUNT_CLOSE_DATE` | The day the account was closed in the books. The bank's API has the field and sends nothing, so no loaded account shows as closed. An empty value here does not prove an account is open. | workbook, spec |
| `LAST_CREDIT_INT_DATE` | The last day interest was credited to the account. Empty. | workbook |
| `NEXT_CREDIT_INT_DATE` | The next day interest will be credited. Left empty on purpose: the API gives one "next interest date" and does not say whether it is credit or debit. | workbook, map |
| `LAST_DEBIT_INT_DATE` | The last day interest was charged to the account. Empty. | workbook |
| `NEXT_DEBIT_INT_DATE` | The next day interest will be charged. Empty. | workbook |
| `LAST_PENAL_INT_DATE` | The last day penal interest was applied. Empty. | workbook |
| `NEXT_PENAL_INT_DATE` | The next day penal interest is due to be applied. Empty. | workbook |
| `DORMANT_STATUS_CHANGED_ON` | The day the account's dormancy status changed. Empty. Whether an account is dormant now is in BUSINESS_STATUS_VAL. | workbook |
| `STATUS_CHANGED_ON` | The date on which the status changed. Empty, and a near twin of STATUS_CHANGE_DATE. | workbook |
| `ACCOUNT_OPEND_USERID` | The bank user who opened the account. Empty. | workbook |
| `ACCOUNT_OPENED_CHANNEL_VAL` | The channel the account was opened through, as a code value. Empty, so "accounts opened online" cannot be answered. | workbook |
| `ACCOUNT_OPENED_CHANNEL_CODE` | The code list id for ACCOUNT_OPENED_CHANNEL_VAL. Empty. | workbook |
| `OLD_ACCOUNT_NUMBER` | The account's number in the system the bank moved from. Empty; nothing here was migrated. | workbook |
| `ACCOUNT_MANAGER` | The account manager linked to the account. Empty. The API's relation manager field was not trusted for it, as it is 0 on the sample account. | workbook, map |
| `ACCOUNT_BOOK_REF` | A book id, used when one branch keeps more than one book. Empty. | workbook |
| `ACCOUNT_PORTFOLIONUMBER` | The portfolio the account sits in. It is 1 on every row that has a value, so it separates nothing in this data. | data, spec |
| `INTEREST_APPLICABLE` | Whether interest applies to the account at all. Empty. | workbook |
| `INTEREST_COMPUTATION_METHOD_VAL` | How interest is worked out, as a code: the workbook gives 1 for daily value balance, among others. Empty. | workbook |
| `INTEREST_COMPUTATION_METHOD_CODE` | The code list id for INTEREST_COMPUTATION_METHOD_VAL. Empty. | workbook |
| `TAX_CNTRY` | The country whose tax applies, which the workbook also calls the country of risk. Empty. | workbook |
| `FEE_PCKG_ID` | The internal reference of the fee package or price contract on the account. Empty. | workbook |
| `CREDIT_RISK_RATING` | A credit risk rating for the account. Empty. A customer's risk rating is a different thing and lives with the customer. | workbook |
| `LAST_STATEMENT_DATE` | The day the last account statement was produced. Empty. | workbook |
| `STMNT_FREQENCY` | How often a statement is produced. Empty. It has a sibling, STMNT_FREQENCY_VAL, that would hold the same thing as a code. | workbook |
| `STMNT_FREQENCY_VAL` | The statement frequency as a code value. Empty. | workbook |
| `STMNT_FREQENCY_CODE` | The code list id for STMNT_FREQENCY_VAL. Empty. | workbook |
| `NPA_STATUS_VAL` | The asset classification of the account: the workbook lists 1 standard, 30 sub-standard, 9 doubtful. This is the non-performing asset status. Empty for these accounts. | workbook |
| `NPA_STATUS_CODE` | The code list id for NPA_STATUS_VAL. Empty. | workbook |
| `GROUP_ID` | The workbook calls this the group a customer belongs to. What is loaded does not look like that: it is filled on a few rows only, with a different value each time, and on some it is the account number. Don't group by it until an analyst has looked. | data, spec |
| `SOURCE_OF_ACCOUNT_VAL` | How the account was sourced, as a code: 1 an employee, 2 a business correspondent, 4 a call centre, by the workbook. Empty. | workbook |
| `SOURCE_OF_ACCOUNT_CODE` | The code list id for SOURCE_OF_ACCOUNT_VAL. Empty. | workbook |
| `EXTERNAL_REFERENCE_1` | An outside reference for the account. For customer accounts the workbook says it is simply the account number. Empty here. | workbook, map |
| `ACNT_POS_TYPE_VAL` | The kind of position this account is. It is 1, Cash, on every row of this view. With ACNT_POS_ID and ACNT_SUB_ID it makes the key, and other views join on all three. | data, spec |
| `ACNT_POS_ID` | The internal id of the account, unique on every row. It is what the other account views carry to point back here. Customers never see it; they know ACCOUNT_REF. | data, spec |
| `ACNT_SUB_ID` | The sub-account number, the third part of the key. The workbook says it matters for internal accounts held in several currencies or branches. It is 1 on every loaded row. Keep it in a join all the same. | data, spec |
| `LAST_MODIFIED_DATE` | When the account record was last changed. The API has a field for it and sends nothing. Empty. | workbook, map |
| `FA_CLASSIFICATION_VAL` | The accounting class of a ledger account: 1 assets, 2 liabilities, 3 income, 4 expenditure. It applies to the bank's own ledger and nostro accounts, not to a customer's. Empty. | workbook, spec |
| `FA_CLASSIFICATION_CODE` | The code list id for FA_CLASSIFICATION_VAL. Empty. | workbook |
| `LAST_CSTMR_INTD_TXN_DT` | The date of the last transaction the customer started, as opposed to one the bank booked, such as interest. A bank uses it to judge dormancy. Empty. | workbook |
| `DM_USERID` | The user who created or last updated the record. Empty. | workbook |
| `REF_POS_ID` | The id of another position this account refers to. The workbook says only that it joins to related tables with REF_POS_TYPE_VAL. Empty. | workbook |
| `REF_POS_TYPE_VAL` | The type that goes with REF_POS_ID. Empty. | workbook |
| `REF_POS_TYPE_CODE` | The code list id for REF_POS_TYPE_VAL. Empty. | workbook |
| `ACNT_POS_TYPE_CODE` | The id of the code list behind ACNT_POS_TYPE_VAL. | map |
| `BSPL_CODE_REF` | The reference of the ledger account that this account is linked to, by the workbook the chart of accounts reference. Empty. BSPL_ID is the one that carries a value. | workbook |
| `BSPL_DESCRIPTION` | The description of the ledger account, going by the name. The workbook only repeats the name. Empty. | name |
| `CNTR_BOOK_ID` | A contra book id, used on ledger accounts to find the right account in bookings between branches. Empty. | workbook |
| `REASON_REQUIRED_VAL` | A code that says a reason is required. For what action, nobody has written down. Empty. | name |
| `REASON_REQUIRED_CODE` | The code list id for REASON_REQUIRED_VAL. Empty. | name |
| `GST_NUMBER` | A goods and services tax number tied to the account. Empty. A tax number identifies a person or a firm, so treat it as personal data if it is ever filled. | name |
| `ACCOUNT_NICK_NAME` | A nickname the owner gave the account to tell it from their others. Empty in the loaded data. | workbook, spec |
| `ADD_ON_CARD` | Whether an add-on card was issued: 1 yes, 2 no, by the workbook. Empty. | workbook |
| `FIRST_NAME_ON_ADDON_CARD` | The first name printed on the add-on card. Empty. Personal data when filled. | workbook |
| `LAST_NAME_ON_ADDON_CARD` | The last name printed on the add-on card. Empty. Personal data when filled. | workbook |
| `SELLER_ID` | An id of a seller. Who counts as a seller of an account is not documented. Empty. | name |
| `RESTRICTED_ACCESS_VAL` | Whether access to the account is restricted: 1 yes, 2 no. Empty. | workbook |
| `RESTRICTED_ACCESS_CODE` | The code list id for RESTRICTED_ACCESS_VAL. Empty. | workbook |
| `NEGATIVE_BALANCE_BSPL_CODE` | The ledger account that takes the balance when this account goes negative. Empty. | workbook |
| `BRANCH_NUMBER` | A branch number for the account. It looks like a double of BRANCH_CODE, and the workbook has no text of its own for it. Empty; use BRANCH_CODE. | name |
| `SOURCE_OF_REFERRED_BY` | Who or what referred the account to the bank, by the name alone. Empty. | name |
| `ADDRESS_LVL_IND` | An indicator of the level the account's address is kept at, the account's own or the customer's. That reading comes from the name and one sample value. Empty. | name |
| `CUSTOMER_ADDRESS_VAL` | A code about the customer's address for this account. The workbook has nothing on it. Empty. | name |
| `CUSTOMER_ADDRESS_CODE` | The code list id for CUSTOMER_ADDRESS_VAL. Empty. | name |
| `RELATIONSHIP_MANAGER` | The relationship manager for the account, as a number. Empty. ACCOUNT_MANAGER sits beside it, and the difference between the two is not documented. | name |
