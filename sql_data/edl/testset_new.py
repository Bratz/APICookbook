"""Local only. Test questions on the views loaded after the first test set (database edl_api): loans,
term deposits, product interest and trade finance.

20 questions, b01 to b20. Check it with:  python sql_data/edl/validate.py new
Most of these views are drafts in the semantic store, so the agent cannot answer on them yet. The
check publishes the views of the questions in a temporary copy of the store, and leaves the real
store as it is. b11 and b12 read only published views (the movement view and the codes view).
No join of a new view is confirmed, not even the join of its code columns to the codes view, so
every question on a new view reads that view alone. The facts in the questions are real rows of the demo bank at the time of the
load (2026-11-30); the bank's dates are bank dates.
"""

from fixtures.sample_schema.testset import *  # noqa: F403
from fixtures.sample_schema.testset import Question


def codes(alias: str, pair: str) -> str:
    """The join of a code column pair (``pair``_CODE, ``pair``_VAL) to the codes view, in English."""
    return (
        f"JOIN SYSTEM_CODES_VIEW s ON {alias}.{pair}_CODE = s.CODE_ID "
        f"AND {alias}.{pair}_VAL = s.CODE_VAL AND s.LNG_CODE = 1"
    )


QUESTIONS: tuple[Question, ...] = (
    Question(
        "b01",
        LOOKUP,
        "Show the loan account number, the maturity date and the total disbursed amount of the loans of customer number 146020.",
        views=("LOAN_ACCOUNT_VIEW",),
        sql="SELECT l.LOAN_REF, l.MATURITY_DATE, l.TOTAL_DISBURSED_AMT FROM LOAN_ACCOUNT_VIEW l WHERE l.PARTY_ID = 146020 LIMIT 1000",
        # Wrong on purpose, for the test of the evaluator: the contract view gives the approved amount, not the disbursed amount.
        similar_view_sql="SELECT c.LOAN_REF, c.MATURITY_DATE, c.LOAN_AMOUNT_APPROVED FROM LOAN_CONTRACT_VIEW c WHERE c.PARTY_ID = 146020 LIMIT 1000",
    ),
    Question(
        "b02",
        CODE_FILTER,
        "List the loans whose account status is Closed: show the loan account number and the account name.",
        views=("LOAN_ACCOUNT_VIEW",),
        sql="SELECT l.LOAN_REF, l.ACCOUNT_NAME FROM LOAN_ACCOUNT_VIEW l WHERE l.ACNT_STAT_VAL = 27 LIMIT 1000",
    ),
    # A question with the readable loan status needs the join of the loan view's code pair to the
    # codes view. That join is not confirmed, so this question asks for the code value.
    Question(
        "b03",
        AGGREGATE,
        "How many loans are there for each value of the account status code? Show the status code value and the count.",
        views=("LOAN_ACCOUNT_VIEW",),
        sql="SELECT l.ACNT_STAT_VAL, COUNT(*) AS loans FROM LOAN_ACCOUNT_VIEW l GROUP BY l.ACNT_STAT_VAL",
    ),
    Question(
        "b04",
        AGGREGATE,
        "How many loans does each customer have? Show the customer number and the count.",
        views=("LOAN_ACCOUNT_VIEW",),
        sql="SELECT l.PARTY_ID, COUNT(*) AS loans FROM LOAN_ACCOUNT_VIEW l GROUP BY l.PARTY_ID",
        # Wrong on purpose, for the test of the evaluator: counts holder relations; the holder's party id is not the customer number of the loan.
        similar_view_sql="SELECT h.PARTY_ID, COUNT(*) AS loans FROM LOAN_HOLDER_VIEW h GROUP BY h.PARTY_ID",
    ),
    Question(
        "b05",
        DATE_RANGE,
        "Which loans have a maturity date in the year 2031? Show the loan account number and the maturity date.",
        views=("LOAN_ACCOUNT_VIEW",),
        sql=(
            "SELECT l.LOAN_REF, l.MATURITY_DATE FROM LOAN_ACCOUNT_VIEW l "
            "WHERE l.MATURITY_DATE >= DATE '2031-01-01' AND l.MATURITY_DATE < DATE '2032-01-01' LIMIT 1000"
        ),
        # Wrong on purpose, for the test of the evaluator: not every loan has a contract row.
        similar_view_sql="SELECT c.LOAN_REF, c.MATURITY_DATE FROM LOAN_CONTRACT_VIEW c WHERE c.MATURITY_DATE >= DATE '2031-01-01' AND c.MATURITY_DATE < DATE '2032-01-01' LIMIT 1000",
    ),
    Question(
        "b06",
        AGGREGATE,
        "How many loans have a balance record, and what is the sum of the gross loan balance, in each currency? Show the currency, the count and the sum.",
        views=("LOAN_LOC_BALANCE_VIEW",),
        sql="SELECT b.CURRENCY, COUNT(*) AS loans, SUM(b.GROSS_LOAN_BALANCE) AS total FROM LOAN_LOC_BALANCE_VIEW b GROUP BY b.CURRENCY",
        # Wrong on purpose, for the test of the evaluator: the approved amount of the contract is not the balance.
        similar_view_sql="SELECT c.LOAN_CURCODE, COUNT(*) AS loans, SUM(c.LOAN_AMOUNT_APPROVED) AS total FROM LOAN_CONTRACT_VIEW c GROUP BY c.LOAN_CURCODE",
    ),
    Question(
        "b07",
        LOOKUP,
        "Show the instalment date and the instalment amount of each line of the repayment schedule of the loan with the internal loan position id 11636.",
        views=("REPAYMENT_SCHEDULE_VIEW",),
        sql="SELECT r.REP_INST_DATE, r.REP_INST_AMT FROM REPAYMENT_SCHEDULE_VIEW r WHERE r.LOAN_POS_ID = 11636 LIMIT 1000",
    ),
    Question(
        "b08",
        CODE_FILTER,
        "List the repayment schedule lines whose instalment status is FullPaid: show the loan position id, the instalment date and the instalment amount.",
        views=("REPAYMENT_SCHEDULE_VIEW",),
        sql="SELECT r.LOAN_POS_ID, r.REP_INST_DATE, r.REP_INST_AMT FROM REPAYMENT_SCHEDULE_VIEW r WHERE r.REP_INST_STATUS_VAL = 8 LIMIT 1000",
    ),
    Question(
        "b09",
        AGGREGATE,
        "How many term deposits are there, and what is the sum of the deposit amount, in each deposit currency? Show the currency, the count and the sum.",
        views=("DEPOSIT_BALANCES_VIEW",),
        sql="SELECT d.DEPOSIT_CURRENCY, COUNT(*) AS deposits, SUM(d.DEPOSIT_AMOUNT) AS total FROM DEPOSIT_BALANCES_VIEW d GROUP BY d.DEPOSIT_CURRENCY",
        # Wrong on purpose, for the test of the evaluator: counts events of deposits, not deposits.
        similar_view_sql="SELECT a.DEPOSIT_CURRENCY, COUNT(*) AS deposits, SUM(a.EVENT_AMOUNT) AS total FROM DEPOSIT_ACTIVITY_VIEW a GROUP BY a.DEPOSIT_CURRENCY",
    ),
    Question(
        "b10",
        LOOKUP,
        "Show the deposit amount, the projected maturity value and the available balance of deposit number 101000000100386.",
        views=("DEPOSIT_BALANCES_VIEW",),
        sql=(
            "SELECT d.DEPOSIT_AMOUNT, d.PROJECTED_MATURITY_VALUE, d.AVAILABLE_BALANCE FROM DEPOSIT_BALANCES_VIEW d "
            "WHERE d.DEPOSIT_REF = '101000000100386' LIMIT 1000"
        ),
        # Wrong on purpose, for the test of the evaluator: the amounts of the events of the deposit, not its balances.
        similar_view_sql="SELECT a.EVENT_AMOUNT, a.EVENT_DATE FROM DEPOSIT_ACTIVITY_VIEW a WHERE a.DEPOSIT_REF = '101000000100386' LIMIT 1000",
    ),
    Question(
        "b11",
        CODE_FILTER,
        "List the movements whose account position type is DepositTxn: show the account number, the amount and the transaction date.",
        views=("MOVEMENT_VIEW",),
        sql="SELECT m.ACCOUNT_REF, m.MOVEMENT_AMT, m.TRANSACTION_DT FROM MOVEMENT_VIEW m WHERE m.ACNT_POS_TYPE_VAL = 551 LIMIT 1000",
    ),
    Question(
        "b12",
        AGGREGATE,
        "How many movements are there for each account position type? Show the readable description of the type and the count.",
        views=("MOVEMENT_VIEW", "SYSTEM_CODES_VIEW"),
        sql=f"SELECT s.DSCRPTN, COUNT(*) AS movements FROM MOVEMENT_VIEW m {codes('m', 'ACNT_POS_TYPE')} GROUP BY s.DSCRPTN",
    ),
    Question(
        "b13",
        AGGREGATE,
        "How many currency interest conditions of products are there in each currency? Show the currency and the count.",
        views=("CURRENCY_INTEREST_VIEW",),
        sql="SELECT c.CURRENCY, COUNT(*) AS conditions FROM CURRENCY_INTEREST_VIEW c GROUP BY c.CURRENCY",
    ),
    Question(
        "b14",
        LOOKUP,
        "Show the amount, the expiry date and the applicant name of the export letter of credit with the advising reference 2030ILC0000061.",
        views=("ELC_DETAILS_VIEW",),
        sql=(
            "SELECT e.ELC_AMOUNT, e.EXPIRY_DATE, e.APPLICANT_NAME FROM ELC_DETAILS_VIEW e "
            "WHERE e.ELC_ADVISING_REFERENCE = '2030ILC0000061' LIMIT 1000"
        ),
    ),
    Question(
        "b15",
        DATE_RANGE,
        "Which export letters of credit have an expiry date in the year 2030? Show the advising reference, the expiry date and the amount.",
        views=("ELC_DETAILS_VIEW",),
        sql=(
            "SELECT e.ELC_ADVISING_REFERENCE, e.EXPIRY_DATE, e.ELC_AMOUNT FROM ELC_DETAILS_VIEW e "
            "WHERE e.EXPIRY_DATE >= DATE '2030-01-01' AND e.EXPIRY_DATE < DATE '2031-01-01' LIMIT 1000"
        ),
    ),
    Question(
        "b16",
        AGGREGATE,
        "For the export collection bills, how many bills does each customer have and what is the sum of the bill amount? Show the customer reference, the count and the sum.",
        views=("EDC_BILL_LODGEMENT_DETAILS_VIEW",),
        sql=(
            # The owner's rule (2026-12-02): amounts are always added currency by currency.
            "SELECT b.CUSTOMER_REFERENCE, b.BL_CURRENCY, COUNT(*) AS bills, SUM(b.BILL_AMOUNT) AS total "
            "FROM EDC_BILL_LODGEMENT_DETAILS_VIEW b GROUP BY b.CUSTOMER_REFERENCE, b.BL_CURRENCY"
        ),
        # Wrong on purpose, for the test of the evaluator: counts payments, not bills.
        similar_view_sql="SELECT p.CUSTOMER_REFERENCE, COUNT(*) AS bills, SUM(p.NET_AMOUNT_PAYABLE) AS total FROM EDC_BILL_PAYMENT_DETAILS_VIEW p GROUP BY p.CUSTOMER_REFERENCE",
    ),
    Question(
        "b17",
        LOOKUP,
        "Show the guarantee reference and the guarantee amount of each history entry of the bank guarantee with the transaction id 10031.",
        views=("TF_BG_HISOTRY_VIEW",),
        sql="SELECT h.GUARANTEE_REFERENCE, h.GUARANTEE_AMOUNT FROM TF_BG_HISOTRY_VIEW h WHERE h.TRANSACTION_ID = 10031 LIMIT 1000",
    ),
    Question(
        "b18",
        AGGREGATE,
        "For the payments of export collection bills, what is the sum of the net amount payable for each customer? Show the customer reference and the sum.",
        views=("EDC_BILL_PAYMENT_DETAILS_VIEW",),
        # The owner's rule (2026-12-02): amounts are always added currency by currency.
        sql="SELECT p.CUSTOMER_REFERENCE, p.PAY_CURRENCY, SUM(p.NET_AMOUNT_PAYABLE) AS total FROM EDC_BILL_PAYMENT_DETAILS_VIEW p GROUP BY p.CUSTOMER_REFERENCE, p.PAY_CURRENCY",
        # Wrong on purpose, for the test of the evaluator: the amounts of the bills, not of their payments.
        similar_view_sql="SELECT b.CUSTOMER_REFERENCE, SUM(b.BILL_AMOUNT) AS total FROM EDC_BILL_LODGEMENT_DETAILS_VIEW b GROUP BY b.CUSTOMER_REFERENCE",
    ),
    Question(
        "b19",
        CANNOT,
        "What carbon emission figure is recorded for the shipment of the export collection bill 203000EDC0000018?",
        expect=REFUSE,
    ),
    # Two fair readings: the overdue status of the loan account, or an overdue balance above zero.
    Question("b20", UNCLEAR, "Show the loan account numbers of the overdue loans.", expect=CLARIFY),
)

SMOKE_IDS = tuple(q.id for q in QUESTIONS)
S2_IDS = ("b01", "b02", "b04", "b09", "b11", "b12", "b14", "b16")


def answerable():
    return [q for q in QUESTIONS if q.expect == ANSWER]
