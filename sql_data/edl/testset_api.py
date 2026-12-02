"""Local only. E3: the test set on the rows that load_edl.py takes from the demo bank (database edl_api).

17 questions, a01 to a17, on the five core views. Check it with:  python sql_data/edl/validate.py api
The facts in the questions (customer numbers, account numbers, dates, code values) are real rows of
the demo bank at the time of the load; the bank's dates are bank dates (2030 and 2031).
The confirmed joins used (index version 5): ACCOUNT_BALANCES_VIEW and MOVEMENT_VIEW to ACCOUNT_VIEW
on the whole three-column key, ACCOUNT_BALANCES_VIEW to PARTY_VIEW on PARTY_ID, and a code column
pair to SYSTEM_CODES_VIEW with LNG_CODE = 1. No confirmed join links ACCOUNT_VIEW or MOVEMENT_VIEW
to PARTY_VIEW, so no question needs one.
"""

from fixtures.sample_schema.testset import *  # noqa: F403
from fixtures.sample_schema.testset import Question

B_A = (
    "JOIN ACCOUNT_VIEW a ON b.ACNT_POS_TYPE_VAL = a.ACNT_POS_TYPE_VAL "
    "AND b.ACNT_POS_ID = a.ACNT_POS_ID AND b.ACCOUNT_SUB_ID = a.ACNT_SUB_ID"
)
M_A = (
    "JOIN ACCOUNT_VIEW a ON m.ACNT_POS_TYPE_VAL = a.ACNT_POS_TYPE_VAL "
    "AND m.ACNT_POS_ID = a.ACNT_POS_ID AND m.ACCOUNT_SUB_ID = a.ACNT_SUB_ID"
)
B_P = "JOIN PARTY_VIEW p ON b.PARTY_ID = p.PARTY_ID"


def codes(alias: str, pair: str) -> str:
    """The join of a code column pair (``pair``_CODE, ``pair``_VAL) to the codes view, in English."""
    return (
        f"JOIN SYSTEM_CODES_VIEW s ON {alias}.{pair}_CODE = s.CODE_ID "
        f"AND {alias}.{pair}_VAL = s.CODE_VAL AND s.LNG_CODE = 1"
    )


QUESTIONS: tuple[Question, ...] = (
    Question(
        "a01",
        LOOKUP,
        "Show the account number, the currency and the opening date of the accounts of customer number 146020.",
        views=("ACCOUNT_VIEW",),
        sql="SELECT a.ACCOUNT_REF, a.ACCOUNT_CURRENCY, a.ACCOUNT_OPEN_DATE FROM ACCOUNT_VIEW a WHERE a.PARTY_ID = 146020 LIMIT 1000",
        # Wrong on purpose, for the test of the evaluator: the balances view has no opening date, and not every account has a balance row.
        similar_view_sql="SELECT b.ACCOUNT_REF, b.CURRENCY FROM ACCOUNT_BALANCES_VIEW b WHERE b.PARTY_ID = 146020 LIMIT 1000",
    ),
    Question(
        "a02",
        LOOKUP,
        "Show the amount, the currency and the description of the movements of account number 101123400113666 with the transaction date 1 September 2031.",
        views=("MOVEMENT_VIEW",),
        sql=(
            "SELECT m.MOVEMENT_AMT, m.MOVEMENT_CRNCY, m.MOVEMENT_DESCRIPTION FROM MOVEMENT_VIEW m "
            "WHERE m.ACCOUNT_REF = '101123400113666' AND m.TRANSACTION_DT = DATE '2031-09-01' LIMIT 1000"
        ),
    ),
    Question(
        "a03",
        LOOKUP,
        "Show the nationality, the name of the home branch and the opening date of customer number 100202.",
        views=("PARTY_VIEW",),
        sql="SELECT p.NTNLTY1, p.CUST_HOME_BRANCH_NAME, p.OPENING_DATE FROM PARTY_VIEW p WHERE p.PARTY_ID = 100202 LIMIT 1000",
    ),
    Question(
        "a04",
        CODE_FILTER,
        "List the accounts whose account status is OnHold: show the account number and the name of the product.",
        views=("ACCOUNT_VIEW",),
        sql="SELECT a.ACCOUNT_REF, a.ACCOUNT_PRODUCT FROM ACCOUNT_VIEW a WHERE a.ACCOUNT_STATUS_VAL = 1 LIMIT 1000",
    ),
    Question(
        "a05",
        CODE_FILTER,
        "List the movements whose originating transaction type is Interest Application: show the account number, the amount and the transaction date.",
        views=("MOVEMENT_VIEW",),
        sql="SELECT m.ACCOUNT_REF, m.MOVEMENT_AMT, m.TRANSACTION_DT FROM MOVEMENT_VIEW m WHERE m.TXN_POS_TYPE_VAL = 55 LIMIT 1000",
    ),
    Question(
        "a06",
        TWO_VIEW,
        "Show the account number, the name of the product and the available balance of each account of customer number 100202.",
        views=("ACCOUNT_BALANCES_VIEW", "ACCOUNT_VIEW"),
        sql=f"SELECT a.ACCOUNT_REF, a.ACCOUNT_PRODUCT, b.AVAILABLE_BALANCE FROM ACCOUNT_BALANCES_VIEW b {B_A} WHERE a.PARTY_ID = 100202 LIMIT 1000",
    ),
    Question(
        "a07",
        TWO_VIEW,
        "Show each account number of customer number 135240 with the readable description of its account status.",
        views=("ACCOUNT_VIEW", "SYSTEM_CODES_VIEW"),
        sql=f"SELECT a.ACCOUNT_REF, s.DSCRPTN FROM ACCOUNT_VIEW a {codes('a', 'ACCOUNT_STATUS')} WHERE a.PARTY_ID = 135240 LIMIT 1000",
    ),
    Question(
        "a08",
        TWO_VIEW,
        "For each movement in currency KWD, show the account number, the name of the product of the account, the amount and the transaction date.",
        views=("ACCOUNT_VIEW", "MOVEMENT_VIEW"),
        sql=(
            f"SELECT m.ACCOUNT_REF, a.ACCOUNT_PRODUCT, m.MOVEMENT_AMT, m.TRANSACTION_DT FROM MOVEMENT_VIEW m {M_A} "
            "WHERE m.MOVEMENT_CRNCY = 'KWD' LIMIT 1000"
        ),
    ),
    Question(
        "a09",
        THREE_VIEW,
        "For each account in currency KWD, show the account number, the name of the product, the total balance and the first nationality of its customer.",
        views=("ACCOUNT_BALANCES_VIEW", "ACCOUNT_VIEW", "PARTY_VIEW"),
        sql=(
            f"SELECT b.ACCOUNT_REF, a.ACCOUNT_PRODUCT, b.TOTAL_BALANCE, p.NTNLTY1 FROM ACCOUNT_BALANCES_VIEW b {B_A} {B_P} "
            "WHERE b.CURRENCY = 'KWD' LIMIT 1000"
        ),
        # The agent may ask which of two columns is meant. A user would say this.
        reply="The customer is the owner of the account. The currency is the one on the balance.",
    ),
    Question(
        "a10",
        THREE_VIEW,
        "For the movements of the accounts of customer number 146020 with a transaction date in September 2031, show the account number, the amount and the readable description of the originating transaction type.",
        views=("ACCOUNT_VIEW", "MOVEMENT_VIEW", "SYSTEM_CODES_VIEW"),
        sql=(
            f"SELECT m.ACCOUNT_REF, m.MOVEMENT_AMT, s.DSCRPTN FROM MOVEMENT_VIEW m {M_A} {codes('m', 'TXN_POS_TYPE')} "
            "WHERE a.PARTY_ID = 146020 AND m.TRANSACTION_DT >= DATE '2031-09-01' AND m.TRANSACTION_DT < DATE '2031-10-01' LIMIT 1000"
        ),
        # The agent may ask which of two columns is meant. A user would say this.
        reply="Show the account number as it is on the movement. The transaction type is the movement's originating transaction type.",
    ),
    Question(
        "a11",
        AGGREGATE,
        "How many accounts are there in each account currency? Show the currency and the count.",
        views=("ACCOUNT_VIEW",),
        sql="SELECT a.ACCOUNT_CURRENCY, COUNT(*) AS accounts FROM ACCOUNT_VIEW a GROUP BY a.ACCOUNT_CURRENCY",
        # Wrong on purpose, for the test of the evaluator: counts balance rows, not accounts: six accounts have no balance row.
        similar_view_sql="SELECT b.CURRENCY, COUNT(*) AS accounts FROM ACCOUNT_BALANCES_VIEW b GROUP BY b.CURRENCY",
    ),
    Question(
        "a12",
        AGGREGATE,
        "For account number 101123400113666, how many movements are there and what is the sum of the movement amount for each value of the debit credit flag? Show the flag, the count and the sum.",
        views=("MOVEMENT_VIEW",),
        sql=(
            # The owner's rule (2026-12-02): amounts are always added currency by currency.
            "SELECT m.DEBIT_CREDIT_FLAG, m.MOVEMENT_CRNCY, COUNT(*) AS movements, SUM(m.MOVEMENT_AMT) AS total FROM MOVEMENT_VIEW m "
            "WHERE m.ACCOUNT_REF = '101123400113666' GROUP BY m.DEBIT_CREDIT_FLAG, m.MOVEMENT_CRNCY"
        ),
    ),
    Question(
        "a13",
        AGGREGATE,
        "For the accounts whose account status is Active, what is the sum of the total balance in each currency? Show the currency and the sum.",
        views=("ACCOUNT_BALANCES_VIEW", "ACCOUNT_VIEW"),
        sql=f"SELECT b.CURRENCY, SUM(b.TOTAL_BALANCE) AS total FROM ACCOUNT_BALANCES_VIEW b {B_A} WHERE a.ACCOUNT_STATUS_VAL = 2 GROUP BY b.CURRENCY",
        # The agent may ask which of two columns is meant. A user would say this.
        reply="Group by the currency of the balance.",
    ),
    Question(
        "a14",
        DATE_RANGE,
        "Which accounts were opened from 1 January 2031 to 30 September 2031? Show the account number, the name of the product and the opening date.",
        views=("ACCOUNT_VIEW",),
        sql=(
            "SELECT a.ACCOUNT_REF, a.ACCOUNT_PRODUCT, a.ACCOUNT_OPEN_DATE FROM ACCOUNT_VIEW a "
            "WHERE a.ACCOUNT_OPEN_DATE >= DATE '2031-01-01' AND a.ACCOUNT_OPEN_DATE < DATE '2031-10-01' LIMIT 1000"
        ),
        # Wrong on purpose, for the test of the evaluator: the start of a relation is not the opening date of the account.
        similar_view_sql="SELECT r.ACCOUNT_REF, r.VALID_FROM FROM ACCOUNT_RELATIONS_VIEW r WHERE r.VALID_FROM >= DATE '2031-01-01' AND r.VALID_FROM < DATE '2031-10-01' LIMIT 1000",
    ),
    Question(
        "a15",
        DATE_RANGE,
        "For the movements with a transaction date in April 2030, how many are there and what is the sum of the movement amount in each movement currency? Show the currency, the count and the sum.",
        views=("MOVEMENT_VIEW",),
        sql=(
            "SELECT m.MOVEMENT_CRNCY, COUNT(*) AS movements, SUM(m.MOVEMENT_AMT) AS total FROM MOVEMENT_VIEW m "
            "WHERE m.TRANSACTION_DT >= DATE '2030-04-01' AND m.TRANSACTION_DT < DATE '2030-05-01' GROUP BY m.MOVEMENT_CRNCY"
        ),
    ),
    Question(
        "a16",
        CANNOT,
        "What score did customer number 146020 give in the last customer satisfaction survey?",
        expect=REFUSE,
    ),
    # Two fair readings: the account status Inactive (7) or a business status.
    Question("a17", UNCLEAR, "Show the account numbers of the inactive accounts.", expect=CLARIFY),
    # Three counts with a filter on a code column (2026-12-01): a metric answers them, when code finds
    # the code value of the words. "Active" is a value of the account status AND of the business
    # status, so each question says which one it means.
    Question(
        "a18",
        AGGREGATE,
        "How many accounts whose account status is Active are there in each account currency? Show the currency and the count.",
        views=("ACCOUNT_VIEW",),
        sql="SELECT a.ACCOUNT_CURRENCY, COUNT(*) AS accounts FROM ACCOUNT_VIEW a WHERE a.ACCOUNT_STATUS_VAL = 2 GROUP BY a.ACCOUNT_CURRENCY",
    ),
    Question(
        "a19",
        AGGREGATE,
        "For the movements whose originating transaction type is Interest Application, how many are there and what is the sum of the movement amount in each movement currency? Show the currency, the count and the sum.",
        views=("MOVEMENT_VIEW",),
        sql=(
            "SELECT m.MOVEMENT_CRNCY, COUNT(*) AS movements, SUM(m.MOVEMENT_AMT) AS total FROM MOVEMENT_VIEW m "
            "WHERE m.TXN_POS_TYPE_VAL = 55 GROUP BY m.MOVEMENT_CRNCY"
        ),
    ),
    Question(
        "a20",
        AGGREGATE,
        "How many accounts are there whose business status is not Active? Show the count.",
        views=("ACCOUNT_VIEW",),
        sql="SELECT COUNT(*) AS accounts FROM ACCOUNT_VIEW a WHERE a.BUSINESS_STATUS_VAL <> 11",
    ),
)

SMOKE_IDS = tuple(q.id for q in QUESTIONS)
S2_IDS = ("a01", "a02", "a04", "a06", "a07", "a09", "a11", "a14")


def answerable():
    return [q for q in QUESTIONS if q.expect == ANSWER]
