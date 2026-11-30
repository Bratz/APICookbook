# Field map for the loan views and the BSPL code list (draft, 2026-11-30)

The full map is `field_map_loans.json`; `fm_loans.py` writes both files from the drafts in `map_loans/`. No row is loaded from this map yet.

A model drafted it from one real answer of each operation, for one demo customer and one loan that was paid out. Nobody who knows the bank has reviewed it.

| View | One row is | Columns | sure | likely | guess | none | Seen with a value | Can it load |
|---|---|---|---|---|---|---|---|---|
| `APPLICATION_DETAILS_VIEW` | The loan application behind one loan: application number, sanction date, instalment type, channel and purpose. | 18 | 8 | 1 | 2 | 7 | 9 | yes |
| `BSPL_CODE_VIEW` | One balance sheet or profit and loss code of the bank, in one entity. | 19 | 5 | 1 | 0 | 13 | 6 | yes |
| `LOAN_ACCOUNT_VIEW` | One loan account of a customer, with its status, rates and main dates. | 31 | 13 | 5 | 2 | 11 | 17 | yes |
| `LOAN_CONTRACT_VIEW` | The contract of one loan: product, amounts, dates, repayment terms and status. | 133 | 26 | 20 | 8 | 79 | 41 | yes |
| `LOAN_DISBURSEMENT_LIST_DETAILS_VIEW` | One leg of a disbursement instruction: the debit of the loan or the credit to a beneficiary, with payment mode and beneficiary bank. | 25 | 0 | 0 | 0 | 25 | 0 | no: No answer has disbursement instruction legs. The key columns DISB_INSTRUCTION_SEQ_NO, TXN_POS_ID and TXN_POS_TYP have no API field, and no beneficiary or payment mode field exists in any answer. Three more calls were made for a paid-out loan (the mini statement, the loan details for internet banking, the post-dated cheque list by loan id): none holds these rows. The spec has no other read operation for them. |
| `LOAN_DISBURSEMENT_LIST_VIEW` | One disbursement transaction of one loan (the booking that paid out a tranche). | 13 | 1 | 1 | 5 | 6 | 6 | no: No answer lists disbursement transactions. The loan transaction list could give them, but its rows already go to MOVEMENT_VIEW, the rule to pick the disbursement rows is not known, and the key rests on a guess. The DISB rows belong to LOAN_DISBURSEMENT_SCHEDULE_VIEW and have no transaction id. Three more calls were made for a paid-out loan (the mini statement, the loan details for internet banking, the post-dated cheque list by loan id): none holds these rows. The spec has no other read operation for them. |
| `LOAN_DISBURSEMENT_SCHEDULE_VIEW` | One planned disbursement (tranche) of one loan, with its dates, status and amounts. | 23 | 10 | 5 | 2 | 6 | 14 | yes |
| `LOAN_HOLDER_VIEW` | One customer linked to one loan, for example the owner or a person with power of attorney. | 16 | 7 | 4 | 0 | 5 | 8 | yes |
| `LOAN_INTEREST_DETAILS_VIEW` | One interest condition of one loan, for example the debit rate or the penal rate. | 32 | 10 | 5 | 0 | 17 | 10 | yes |
| `LOAN_LOC_BALANCE_VIEW` | The balances of one loan at the time of the load | 38 | 9 | 8 | 1 | 20 | 13 | yes |
| `MOVEMENT_VIEW` | One posting (transaction) on one loan account. | 63 | 10 | 9 | 3 | 41 | 17 | yes |
| `REPAYMENT_DETAILS_VIEW` | One repayment transaction applied to one instalment: how much of the payment went to principal, interest, penal interest, insurance and charges. | 26 | 0 | 0 | 0 | 26 | 0 | no: It would take the same SCH rows as REPAYMENT_SCHEDULE_VIEW, which fits them better. The columns that make this view different (transaction pos number and type, transaction date, value date, description) have no field in SCH, and the key columns EVENT_ID and RPYMNT_ID have no API field. Three more calls were made for a paid-out loan (the mini statement, the loan details for internet banking, the post-dated cheque list by loan id): none holds these rows. The spec has no other read operation for them. |
| `REPAYMENT_MASTER_VIEW` | One repayment made on one loan (one payment transaction). | 35 | 5 | 5 | 3 | 22 | 11 | yes |
| `REPAYMENT_SCHEDULE_VIEW` | One instalment of the repayment schedule of one loan: due date, amounts due and amounts paid. | 34 | 8 | 10 | 1 | 15 | 10 | yes |

## Calls

- `CRET1401GetCRLoanLst_POSTUsingGET` (`/loans/enquiry/loanList/{primaryBorrowerId}`): 1 for each customer, more if over 500 loans
- `CBCETGetLoanAccountListUsingGET` (`/loans/listWithBalance/{primaryBorrowerId}`): 1 for each customer
- `CRET0101FetchLoanDetailsUsingGET` (`/loans/details/{loanReference}`): 1 for each loan
- `CRET2811GetRpymntDtls_POSTUsingGET` (`/loans/repaymentSchedule/{loanReference}`): 1 for each loan
- `CBCET2001CalcRNGBal_POSTUsingGET` (`/loans/enquiry/transactionList/{loanReference}`): 1 for each loan
- `CRET0317FetchRepymntListUsingGET` (`/loans/repaymentHistory`): 1 for each loan
- `CRET0601GtDsbrsmntSchdlLst_GETUsingGET` (`/loans/disbursement/view/{loanAccountNumber}`): 1 for each loan
- `CRET6827FetchLoanWriteoffDtlsUsingGET` (`/loans/enquiry/loanDischargeEnquiry`): 1 for each loan and balance type
- `CBCETGetLoanDetailsIBUsingGET` (`/loans/loan/detailsIB/{loanReference}`): 1 for each loan
- `FAET0301GetBSPLLst_POSTUsingGET` (`/financialAccounting/bsplList`): 7 in all (138 codes)

## The owner's answers (2026-11-30)

- The loan's key is the loan id with position type 12, not the account position with type 17.
- Key columns with no API field get a number made by the load job: the holder relation id, the interest condition number, the repayment event id, and the repayment id of a schedule line (its instalment number).
- Loan contract: the account sub id is always 1.
- The loan's account status is the business status.
- A loan's transactions go into the movement view, with the loan's position in the account key columns and the position type built into the movement id.
- BSPL code list: the key is the BSPL reference. The BSPL code repeats (8 codes in 20 entries), so it goes into its own column.
- Loan balances: load it. The loan details for internet banking give the balances as plain fields, so the list of balance parts is not used.
- The three views with no source: three more calls were made and found nothing; they stay empty.

## Questions still open (most ask if a column with no source may stay empty)

### `APPLICATION_DETAILS_VIEW`

- Is LOAN_POS_ID the loanId (type 12, pos_Typ) or the account position loan_Acc_Pos_Num (type 17, loan_Acc_Pos_Typ)?
- May LOAN_AMT_REQUESTED take the approved amount, or must it stay empty?
- Is MORATORIUM a flag or a number of periods?
- The margin, moratorium end date and collateral columns have no API field. Can they stay empty?

### `BSPL_CODE_VIEW`

- Is BSPL_ID the bsplCode (100007) and BSPL_CODE_REF the bsplReference (10064), or the other way round?
- Is bsplCode unique inside one entity? The key needs that.
- Which code list holds the FA classification values? The spec does not name it.
- bpCode is empty in the demo data. Does it belong to a column here, such as EXTERNLA_BSPL_REFERENCE?

### `LOAN_ACCOUNT_VIEW`

- Is LOAN_POS_ID the loanId (type 12, pos_Typ) or the account position loan_Acc_Pos_Num (type 17, loan_Acc_Pos_Typ)?
- Is ACNT_STAT_VAL the business status (loanBusinessStatus) or the workflow status (status)?
- The row comes from LIST and some columns from DET. Will the load job call DET once for each loan?
- EIR2_RATE, the EIR dates, NET_PENAL_RATE, REPAY_DAY, CLOSED_DATE and CUST_DECEASED have no API field. Can they stay empty?

### `LOAN_CONTRACT_VIEW`

- Is LOAN_POS_ID the loanId (type 12, pos_Typ) or the account position loan_Acc_Pos_Num (type 17, loan_Acc_Pos_Typ)?
- ACCOUNT_SUB_ID is a key column with no API field and gets an invented number. Is a fixed value right, and which one?
- Which status is STATUS_VAL and which is LN_STATUS_VAL: workflow status (loanStatus) or business status (loanBusinessStatus)?
- DET has four tenure fields (12, 4, 1, 8). Which fill TENOR_UNIT_VAL and LOAN_TNR_PRD_FREQ_VAL?
- Is DET loan.moratoriumType the moratorium type or the moratorium time unit?

### `LOAN_DISBURSEMENT_LIST_DETAILS_VIEW`

- Which API gives the legs of a disbursement instruction (sequence number, beneficiary account, bank, payment mode)? None of the nine answers has them.

### `LOAN_DISBURSEMENT_LIST_VIEW`

- Which transaction type marks a disbursement in the loan transaction list? Is it 272?
- Is TXN loanId really the transaction pos id (10424 in the narrative 272-10424), not the loan id?
- Is there another API that lists disbursement transactions with status, branch and reversal flag?

### `LOAN_DISBURSEMENT_SCHEDULE_VIEW`

- The loan has two position pairs: type 17 with loan_Acc_Pos_Num (product account) and type 12 with loanId (credit loan). Is the EDL loan key the type 17 pair?
- Is the disbursement number counted per loan (1, 2, 3 for each loan)? The key needs that.
- Which amount goes in DISBURSED_AMT and which in LOAN_AMOUNT: the planned tranche amount, the total disbursed, or the approved loan amount?
- Is BUSINESS_STATUS_VAL the status of the loan, or a status of the disbursement that the API does not give?
- No API field for DISB_FREQUENCY_VAL and MODE_OF_PAYMENT_VAL. May they stay empty?

### `LOAN_HOLDER_VIEW`

- Is LOAN_POS_ID the loanId (type 12, pos_Typ) or the account position loan_Acc_Pos_Num (type 17, loan_Acc_Pos_Typ)?
- RLTN_ID has no API field and gets an invented number. Could the holder's customerReference be the key instead?
- In a holder row, which is PARTY_ID and which is RELATED_PARTY_ID: customerReference or primaryBorrowerId?
- STATUS_VAL, OWNERSHIP and HOLDING_AMOUNT have no API field. Can they stay empty?

### `LOAN_INTEREST_DETAILS_VIEW`

- Is LOAN_POS_ID the loanId (type 12, pos_Typ) or the account position loan_Acc_Pos_Num (type 17, loan_Acc_Pos_Typ)?
- INTRST_CNDTN_NUM has no API field and gets an invented number. Could interestCategory serve as the condition number?
- One loan can have several interest rows. Is at most one row for each interest category sure?
- Valid from date, tier, minimum, maximum, floor and cap columns have no API field. Can they stay empty?

### `LOAN_LOC_BALANCE_VIEW`

- The view has a reporting date and a balance date, and no answer gives one. May they stay empty, or should the load job write the day of the load?
- Is PRIN_BALANC_AMT the API's principalDueAmount or its principalAmount? Both are 12345 for the test loan.

### `MOVEMENT_VIEW`

- Can a loan position stand in ACNT_POS_ID and ACNT_POS_TYPE_VAL? The types fit (both integers; 17 and 11055 against 1 and 101850). The doubt is which loan pair: type 17 with loan_Acc_Pos_Num, or type 12 with loanId.
- Is TXN loanId really the transaction pos id (10424 in the narrative 272-10424), not the loan id? TXN_POS_ID depends on it.
- The load job makes MOVEMENT_ID. How will loan movement ids stay apart from the ids already given to current and savings account rows?
- TXN_NARRATION is an Integer column, so the transaction text cannot fill it. Is the data type wrong?
- Is TRANSACTION_ID the bookingId (37743) or the pair 272-10424?

### `REPAYMENT_DETAILS_VIEW`

- Which API shows how one repayment was split over instalments, with the transaction pos number? The schedule gives amounts per instalment and the history gives payments, but nothing links them.
- If no such API exists, is this view needed, since REPAYMENT_SCHEDULE_VIEW already holds due and paid amounts per instalment?

### `REPAYMENT_MASTER_VIEW`

- EVENT_ID is a key column with no API field. May the load job number the repayments of a loan, and is HIST transactionReference a better key?
- Does HIST status fill STATUS_VAL or TXN_BUSINESS_STATUS_VAL, and which code list does it use?
- Is REPAYMENT_DATE the value date and TRANSACTION_DATE the execution date?
- Does TRANSACTION_REFERENCE hold 10172 or the pair 271-10172?
- The loan has two position pairs: type 17 with loan_Acc_Pos_Num (product account) and type 12 with loanId (credit loan). Is the EDL loan key the type 17 pair?

### `REPAYMENT_SCHEDULE_VIEW`

- RPYMNT_ID and EVENT_ID are key columns with no API field. May the load job put the instalment number in RPYMNT_ID and 0 in EVENT_ID?
- An invented instalment number changes when the loan is rescheduled. Is that acceptable, or must the real repayment id come from another API?
- The loan has two position pairs: type 17 with loan_Acc_Pos_Num (product account) and type 12 with loanId (credit loan). Is the EDL loan key the type 17 pair?
- Which column takes principalAmt and which takes expectedPrincipal: PRIN_DUE_AMT or EXP_PRIN_AMT?
- No API field for charges, insurance and the currencies. May DUE_CCY and REPAYMENT_CCY take the loan currency?

