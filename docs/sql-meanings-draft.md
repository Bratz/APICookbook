# Build with data: draft meanings for the unclear loan words

Status: live, 2026-12-17. Drafted, then approved by brato and published as semantic version 21; top-loan-customers was reworded twice and is live as written below in version 23. Checked with the question "top 5 customers by loan exposure": the answer names loan-exposure and top-loan-customers under "Rules followed" and needs no clarifying question.

Why: from 13 to 17 December about 5 questions were refused or held up because a word had two fair readings ("loan exposure", "overdue", "loan balance", "top 20 loan customers"). The CASA rule of 15 December shows that one approved rule ends a whole group of such questions.

Facts these rest on (from the live semantic layer, version 20):
- LOAN_LOC_BALANCE_VIEW has exactly one row per loan in this data (one BAL_TYPE, one BAL_SEQ_ID, REPORTING_DATE empty), so a sum over it counts each loan once and needs no date filter.
- Its amounts are in CURRENCY, so every total follows the rule currency-by-currency.
- It holds GROSS_LOAN_BALANCE (gross outstanding), TOTAL_OVERDUE (overdue of all parts), TOTAL_OVERDUE_PI (principal and interest overdue) and part balances (interest, penal, charges, insurance). It has no column for the principal outstanding alone.
- LOAN_ACCOUNT_VIEW holds the customer (PARTY_ID), the disbursed amount and OVERDUE_STAT_VAL, an asset classification (1 = standard, 30 = substandard), not an amount.

## House rules (OKF, type Rule, scope family:loans)

### loan-exposure: Loan exposure means the outstanding gross loan balance

Loan exposure (also credit exposure, loan outstanding, amount owed on loans) is the gross outstanding balance, LOAN_LOC_BALANCE_VIEW.GROSS_LOAN_BALANCE. For a customer, join LOAN_LOC_BALANCE_VIEW to LOAN_ACCOUNT_VIEW on LOAN_POS_ID and LOAN_POS_TYP_VAL and sum GROSS_LOAN_BALANCE by LOAN_ACCOUNT_VIEW.PARTY_ID, currency by currency. The disbursed or sanctioned amount is not exposure: use it only when the question says disbursed or sanctioned. Do not ask the user what loan exposure means.

### loan-balance: Loan balance means the gross loan balance unless a part is named

When a question says loan balance, outstanding balance or amount owed without naming a part, use LOAN_LOC_BALANCE_VIEW.GROSS_LOAN_BALANCE. Use a part's column only when the question names that part: interest INT_BALANCE_AMT, penal PENAL_BALANCE_AMT, charges CHARGE_BALANCE_AMT, principal overdue PRIN_OVD_BALANCE_AMT. The data has no column for the principal outstanding alone: if the question asks for it, say so instead of using another column. Do not ask the user which loan balance is meant.

### overdue-loan: An overdue loan has an overdue amount above zero

A loan is overdue when LOAN_LOC_BALANCE_VIEW.TOTAL_OVERDUE is above 0: some part (principal, interest, penal or charges) is past due. The overdue amount is TOTAL_OVERDUE; "principal and interest overdue" is TOTAL_OVERDUE_PI. LOAN_ACCOUNT_VIEW.OVERDUE_STAT_VAL is the asset classification (standard, substandard and so on), not an overdue amount: use it only when the question asks for a classification such as standard, substandard or NPA. Do not ask the user what overdue means.

### top-loan-customers: Top loan customers are ranked by loan exposure, one row per customer and currency

When a question asks for the top, biggest or largest loan customers, or customers with the most loans, and names no measure, rank by loan exposure (rule loan-exposure), highest first. Group by customer and currency, so each row is one customer in one currency, and rank those rows together in one list; never add amounts in different currencies into one total. This settles how to rank, so do not ask the user how to rank across currencies. Rank by number of loans only when the question says number or count. Say in the answer that the ranking is by loan exposure, one row per customer and currency, and that amounts are shown in their own currency, not converted.

Why the rewording: the first text said only "currency by currency", so the agent asked how to rank across currencies (version 21). "The top N for each currency" (version 22) cannot be written: the SQL checker allows one plain SELECT with no subquery, and a top N per group needs one. Ranking the customer-and-currency rows together is one plain SELECT (version 23).

## Metrics (Ossie, on LOAN_LOC_BALANCE_VIEW)

| Name | Expression | Datatype | Description |
|---|---|---|---|
| TOTAL_LOAN_EXPOSURE | SUM(GROSS_LOAN_BALANCE) | Decimal | The total outstanding gross loan balance. The view has one row for each loan, so a plain sum counts each loan once. The amounts are in CURRENCY: give the total currency by currency. |
| TOTAL_OVERDUE_AMOUNT | SUM(TOTAL_OVERDUE) | Decimal | The total overdue amount of all parts (principal, interest, penal, charges). One row for each loan, so a plain sum counts each loan once. The amounts are in CURRENCY: give the total currency by currency. |

## Left out on purpose

- **A total-balance metric on ACCOUNT_BALANCES_VIEW.** That view has one row for each account AND customer, so SUM(TOTAL_BALANCE) counts a joint account once for each holder. A correct total needs one row per account first; decide how before adding it.
- **"Top customers" outside loans** (deposits, CASA). Same joint-account question; the agent keeps asking until it is decided.

## To change them

1. In Build & run, Meanings (`#/build/meanings`), House rules: Edit a rule, change the wording, Save. It is a draft again, and every publish is refused until it is approved.
2. Approve it, then Publish. The next question uses it; the answer's "Rules followed" line names the rule.
3. A rule must ask only for SQL the checker allows: one SELECT, joins on approved joins, no subquery, no CTE.
