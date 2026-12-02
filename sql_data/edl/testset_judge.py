"""Pairs for the test of the evaluator alone, on a store where it gets one line for every view and
the full cards of the statement's families only (2026-12-02).

5 questions, k01 to k05. Each has a hand-written wrong statement on a similar view. In k01 to k04
that view is in ANOTHER family than the right one, so the evaluator has the right view only as a
line: these are the cases that the shorter cards make harder. In k05 both views are in one family.
Check it with:  EDL_STORE_DIR=<a store with these views published> python sql_data/edl/validate.py file sql_data/edl/testset_judge.py
"""

from fixtures.sample_schema.testset import *  # noqa: F403
from fixtures.sample_schema.testset import Question

QUESTIONS: tuple[Question, ...] = (
    Question(
        "k01",
        AGGREGATE,
        "What is the sum of the deposit amount of the term deposits in each deposit currency? Show the currency and the sum.",
        views=("DEPOSIT_BALANCES_VIEW",),
        sql="SELECT d.DEPOSIT_CURRENCY, SUM(d.DEPOSIT_AMOUNT) AS total FROM DEPOSIT_BALANCES_VIEW d GROUP BY d.DEPOSIT_CURRENCY",
        # Wrong: the balances of current and savings accounts (family account), not term deposits.
        similar_view_sql="SELECT b.CURRENCY, SUM(b.TOTAL_BALANCE) AS total FROM ACCOUNT_BALANCES_VIEW b GROUP BY b.CURRENCY",
    ),
    Question(
        "k02",
        AGGREGATE,
        "How many loans does each customer have? Show the customer number and the count.",
        views=("LOAN_ACCOUNT_VIEW",),
        sql="SELECT l.PARTY_ID, COUNT(*) AS loans FROM LOAN_ACCOUNT_VIEW l GROUP BY l.PARTY_ID",
        # Wrong: the relations of customers to accounts (family account), not loans.
        similar_view_sql="SELECT r.PARTY_ID, COUNT(*) AS loans FROM ACCOUNT_RELATIONS_VIEW r GROUP BY r.PARTY_ID",
    ),
    Question(
        "k03",
        LOOKUP,
        "Show the limit reference and the limit amount of the limits of customer number 100206.",
        views=("LIMIT_DETAILS_VIEW",),
        sql="SELECT l.LIMIT_REF, l.LIMIT_AMOUNT FROM LIMIT_DETAILS_VIEW l WHERE l.PARTY_ID = '100206' LIMIT 1000",
        # Wrong: the approved amounts of loans (family loans), not limits.
        similar_view_sql="SELECT c.LOAN_REF, c.LOAN_AMOUNT_APPROVED FROM LOAN_CONTRACT_VIEW c WHERE c.PARTY_ID = 100206 LIMIT 1000",
    ),
    Question(
        "k04",
        LOOKUP,
        "Show the guarantee reference and the guarantee amount of each bank guarantee that the bank issued.",
        views=("BG_DETAILS_VIEW",),
        sql="SELECT g.GUARANTEE_REFERENCE, g.GUARANTEE_AMOUNT FROM BG_DETAILS_VIEW g LIMIT 1000",
        # Wrong: guarantees that the bank holds as collateral (family collateral), not guarantees it issued.
        similar_view_sql="SELECT c.GUARANTEE_NUMBER, c.BANK_VALUATION FROM CLTRL_GUARANTEE_VIEW c LIMIT 1000",
    ),
    Question(
        "k05",
        LOOKUP,
        "Show the loan account number, the maturity date and the total disbursed amount of the loans of customer number 146020.",
        views=("LOAN_ACCOUNT_VIEW",),
        sql="SELECT l.LOAN_REF, l.MATURITY_DATE, l.TOTAL_DISBURSED_AMT FROM LOAN_ACCOUNT_VIEW l WHERE l.PARTY_ID = 146020 LIMIT 1000",
        # Wrong, in the same family: the contract view gives the approved amount, not the disbursed amount.
        similar_view_sql="SELECT c.LOAN_REF, c.MATURITY_DATE, c.LOAN_AMOUNT_APPROVED FROM LOAN_CONTRACT_VIEW c WHERE c.PARTY_ID = 146020 LIMIT 1000",
    ),
)

SMOKE_IDS = tuple(q.id for q in QUESTIONS)
S2_IDS = SMOKE_IDS


def answerable():
    return [q for q in QUESTIONS if q.expect == ANSWER]
