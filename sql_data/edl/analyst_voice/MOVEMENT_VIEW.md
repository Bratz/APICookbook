# MOVEMENT_VIEW: draft in the owner's voice

draft by a model in the owner's voice (2026-12-01); not reviewed by an analyst; not in the store.

## Use when

Every posting that hit an account, a loan or a term deposit lands here, one row each. Come here when the question is about transactions: what was booked, when, for how much, and whether it went in or out. It holds no balances. For what an account holds now, go to ACCOUNT_BALANCES_VIEW; for what an account is, ACCOUNT_VIEW.

## Columns

| Column | Meaning | Based on |
|---|---|---|
| `ACCOUNT_REF` | The account number the posting belongs to, as the customer knows it. For a loan it is the loan account number, for a term deposit the deposit account number. It is text, not a number, so quote it. | data, map |
| `ACCOUNT_INSTRUMENT_ID` | The product the account was opened under, as an id. Wherever it is filled it equals PRODUCT_ID. It is empty for loan movements, which is the reason to prefer PRODUCT_ID. | data, spec |
| `ACCOUNT_INSTRUMENT_TYPE_VAL` | What kind of account took the posting: 34 is a cash account, 401 a line of credit, 244 a consumer term loan, 221 a term deposit. The names sit in the codes view. | data, spec |
| `ACCOUNT_INSTRUMENT_TYPE_CODE` | The id of the code list behind ACCOUNT_INSTRUMENT_TYPE_VAL. You need it only to join to the codes view. Never filter on it by hand. | map |
| `MOVEMENT_ID` | The number that identifies one posting. With ENTITY_ID it is the key. It means nothing in business terms, so don't sort by it to get time order. The dates are for that. | data |
| `TXN_POS_ID` | The id of the transaction that caused the posting. The business name on this column says "type", and that is wrong: the type is in TXN_POS_TYPE_VAL, and this is the number that goes with it. Empty for loan movements. | data, spec, map |
| `TXN_POS_TYPE_VAL` | What kind of transaction caused the posting. This is the column to filter on for questions like "interest applications" or "loan disbursements". Find the value by its name first: 55 is Interest Application, 272 a disbursement transfer, 551 a deposit transaction, and about thirty kinds are in use. | data, spec, map |
| `TXN_POS_TYPE_CODE` | The id of the code list behind TXN_POS_TYPE_VAL. Its business name, "Originating Transaction type code", is the phrase people use for the type itself, which makes it easy to pick by mistake. It only joins to the codes view. | map |
| `BUSINESS_EVENT_ID` | By its name, a pointer to the business event behind the posting. Nothing loads into it and nothing documents it. Leave it alone until an analyst says what it holds. | name |
| `ACCOUNT_SUB_ID` | The sub-account under the account position. It is 1 wherever it is filled, and it is filled for cash accounts only. It is part of the join to ACCOUNT_VIEW, so keep it in that join. | data, spec |
| `ACNT_POS_ID` | The internal id of whatever the posting sits on. For a cash account that is the account's position. For a loan it is the loan's own id, and for a term deposit the deal id, so one column serves all three. Read it together with ACNT_POS_TYPE_VAL: the id alone does not say which kind. | data, map |
| `ACNT_POS_TYPE_VAL` | Says which kind of thing ACNT_POS_ID points at: 1 for a cash account, 12 for a loan, 551 for a term deposit. Filter on it when a question is only about loan movements, or only about deposits. | data, spec, map |
| `ACNT_POS_TYPE_CODE` | The id of the code list behind ACNT_POS_TYPE_VAL. For the join to the codes view, and for nothing else. | map |
| `MOVEMENT_DESCRIPTION` | The narrative booked with the posting. Free text. It often opens with the transaction type and id, as in "TREV 271-10167:Loan Repayment Reversal". Good to show, poor to filter on, because nobody controls the wording. It can name people. | data, spec |
| `ACNTG_ENTRY_ID` | By its name, the id of the accounting entry made for the posting. Empty, and not documented anywhere I can read. | name |
| `DEBIT_CREDIT_FLAG` | Which way the money went: 1 is a credit, 2 a debit. Stored as text. It agrees with DEBIT_CREDIT_FLAG_VAL on every row, so there is nothing to choose between the two. | data, spec |
| `MOVEMENT_AMT` | The amount of the posting, in the currency of MOVEMENT_CRNCY. It is always positive. The direction is in the debit or credit flag, not in the sign, so a net figure needs the flag. A sum across currencies means nothing. | data, spec |
| `MOVEMENT_CRNCY` | The currency the posting was booked in, as a three-letter code such as USD or KWD. This is the movement's currency. If the question is about the account's currency, ask ACCOUNT_VIEW. | data, spec |
| `BASE_CRNCY_EQVLNT_AMT` | By its name, the amount converted into the bank's base currency. Nothing is loaded here. So a question that needs every movement in one currency cannot be answered from this view today. | name |
| `BASE_CRNCY_RATE` | The rate that would turn MOVEMENT_AMT into the base currency amount. Empty, like the amount it belongs to. | name |
| `TRANSACTION_DT` | The day the transaction was done, in the bank's own calendar. That calendar is not today's: the loaded rows run from 2022 to 2033. When someone asks for "the transactions in September", this is the date they mean. | data, spec |
| `TRADE_DT` | A trade date, by its name. Empty and undocumented. Use TRANSACTION_DT. | name |
| `VALUE_DT` | The value date: the day the posting counts from. Usually the transaction date, though on a small share of rows it is another day. Reach for it only when the question says "value date". | data, spec |
| `ACCOUNTING_DT` | The date the posting was taken into the books. It is the transaction date on all but a handful of rows. Empty for loan movements. | data, spec |
| `MOVEMENT_GEN_DT` | The real calendar day on which the system wrote the posting. Don't mix it up with TRANSACTION_DT: one row can carry a bank date in 2031 and a generation date in 2024. Filled for cash accounts only. | data, spec, map |
| `MOVEMENT_GEN_TM` | The clock time that goes with MOVEMENT_GEN_DT, written as one number, hours then minutes then seconds. 155716 is 15:57:16. | data, map |
| `FUNDING_DT` | A funding date, if the name is right. Empty. No source says when it would be set. | name |
| `CUSTOMER_REFERENE` | The customer number of the borrower or of the deposit holder. Filled for loan and deposit movements only. For a cash account, reach the customer through ACCOUNT_VIEW. The name is misspelt in the model, so copy it letter for letter. | data, spec |
| `REVERSAL_TXN_POS_TYPE` | Meant for the type of the transaction that this posting reverses. Empty. A reversal still shows in MOVEMENT_DESCRIPTION, where the text says so. | name |
| `REVERSAL_TXN_POS_TYPE_CODE` | The code list id that would go with REVERSAL_TXN_POS_TYPE. Empty. | name |
| `REVERSAL_TXN_POS_NUM` | Meant for the id of the reversed transaction. Empty, so a reversal cannot be tied to its original from this view. | name |
| `TXN_COMPONENT_TYPE_VAL` | A component type for the posting. The bank's API has a field for it and sends nothing in it, so what the values would mean is unknown. | spec |
| `TXN_COMPONENT_TYPE_CODE` | The code list id for TXN_COMPONENT_TYPE_VAL. Empty with it. | name |
| `TXN_NARRATION` | A second free-text field beside MOVEMENT_DESCRIPTION. The bank's API gives one description only, so this stays empty. The model types it as a number, which looks like a slip in the workbook. | map |
| `ENTITY_ID` | The bank entity the posting belongs to, such as GPRDTTSTOU. It is the second half of the key. The loaded data has one entity. | data, spec |
| `PRODUCT_ID` | The product of the account, as an id. It is filled on every row, which ACCOUNT_INSTRUMENT_ID is not. Use this one. | data, map |
| `BRANCH_CODE` | A branch code. Empty, and on purpose: the only source gives the account's branch, not the branch where the posting was made, and those are different questions. For the account's branch, use ACCOUNT_VIEW. | map |
| `BRANCH_NAME` | The name that would go with BRANCH_CODE. Empty for the same reason. | map |
| `LAST_MODIFIED_DATE` | When the row was last changed, by its name. Empty and undocumented. | name |
| `USER_ID` | Probably the user who entered the posting. That is a reading of the name and nothing more. Empty. | name |
| `PRODUCT_CODE` | A product code. How it differs from PRODUCT_ID is not written down anywhere, and it is empty. Use PRODUCT_ID. | name |
| `PRODUCT_CODE_CD` | By its name, the code list id for PRODUCT_CODE. Empty. | name |
| `TXN_AUTH_USER_ID` | By its name, the user who authorised the transaction. Empty. An analyst should confirm it before anyone reports on it. | name |
| `REVERSAL_INDICATOR_VAL` | A mark that the posting is a reversal, if the name is right. Empty, so it cannot be used to find reversals. The description text can. | name |
| `REVERSAL_INDICATOR_CODE` | The code list id for REVERSAL_INDICATOR_VAL. Empty. | name |
| `REVERSAL_MOVEMENT_ID` | Meant to hold the MOVEMENT_ID of the posting this one reverses. Empty. | name |
| `REVERSAL_REASON` | A reason for a reversal, as text. Empty. | name |
| `CUST_EXCHANGE_RATE` | By its name, the exchange rate the customer was given. Empty. Whether it is a rate to the base currency or to the account currency is not documented. | name |
| `ORDERING_SYSTEM_VAL` | The system the posting came from, as a code value. Empty, and no code list is named for it. | name |
| `ORDER_SYSTEM_CODE` | The code list id for ORDERING_SYSTEM_VAL. Empty. Note the names do not match: ORDERING in one, ORDER in the other. | name |
| `RECONCELIATION_REF` | Named as a reconciliation reference, but what arrives is the account number again. Filled for deposit movements only. Don't try to reconcile anything with it. | data, map |
| `WITHDRAW_EXCEMPTION_FLAG` | A flag about an exemption on withdrawals, going by the name. Empty and undocumented. | name |
| `CASH_INDICATOR` | By its name, whether the posting was made in cash. Empty. Don't confuse it with a cash account, which is ACCOUNT_INSTRUMENT_TYPE_VAL 34. | name |
| `SOURCE_CHANNEL` | The channel the transaction came through. The bank's API has a field for it and leaves it empty, so no channel question can be answered here. | spec |
| `DM_USERID` | A user id of some kind. What "DM" stands for is not documented. Empty. | name |
| `PRTN_DT` | The business name says "print date". The column name reads more like a partition date. One of the two is wrong, and the column is empty, so leave it. | name |
| `CLASSIFICATION` | A classification of the posting. Of what kind, nobody has written down. Empty. | name |
| `DEBIT_CREDIT_FLAG_VAL` | The same debit or credit mark as DEBIT_CREDIT_FLAG, as a number: 1 credit, 2 debit. The two columns never differ. Either one answers the question. | data, spec |
| `TRANSACTION_ID` | The transaction as one piece of text: type, a dash, then the id, as in 271-10167. It is TXN_POS_TYPE_VAL and TXN_POS_ID put together. Handy to show. To filter, use the two columns. Empty for loan movements. | data, spec |
| `BUSINESS_EVENT_DESCRIPTION` | A description of the business event, by its name. Empty, like BUSINESS_EVENT_ID. | name |
| `INITIATE_BRANCH_ID` | By its name, the branch that started the transaction. This would be the answer to "where was it made", but it is empty. | name |
| `CHANNEL_TYPE_CODE` | The code list id for CHANNEL_TYPE_VAL. Empty. | name |
| `CHANNEL_TYPE_VAL` | The type of channel, as a code value. Empty, and no code list is named for it. | name |
