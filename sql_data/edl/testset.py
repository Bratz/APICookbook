"""Local only. The first test set on the real account and customer views: 14 questions, e01 to e14.

The rows it expects are in test_data.sql (all invented). Check both with validate.py.
The confirmed joins (index version 2) are: a child view to PARTY_VIEW on PARTY_ID, some child views
(ACCOUNT_BALANCES_VIEW among them) to ACCOUNT_VIEW on the whole three-column key, and a code column
pair to SYSTEM_CODES_VIEW with LNG_CODE = 1. No confirmed join links ACCOUNT_VIEW to PARTY_VIEW, nor
ACCOUNT_ADDRESS_VIEW or NOMINEE_VIEW to ACCOUNT_VIEW, so no question needs one.
"""

from fixtures.sample_schema.testset import *  # noqa: F403
from fixtures.sample_schema.testset import Question

B_A = (
    "JOIN ACCOUNT_VIEW a ON b.ACNT_POS_TYPE_VAL = a.ACNT_POS_TYPE_VAL "
    "AND b.ACNT_POS_ID = a.ACNT_POS_ID AND b.ACCOUNT_SUB_ID = a.ACNT_SUB_ID"
)
B_P = "JOIN PARTY_VIEW p ON b.PARTY_ID = p.PARTY_ID"
D_P = "JOIN PARTY_VIEW p ON d.PARTY_ID = p.PARTY_ID"
I_P = "JOIN PARTY_VIEW p ON i.PARTY_ID = p.PARTY_ID"


def codes(alias: str, pair: str) -> str:
    """The join of a code column pair (``pair``_CODE, ``pair``_VAL) to the codes view, in English."""
    return (
        f"JOIN SYSTEM_CODES_VIEW s ON {alias}.{pair}_CODE = s.CODE_ID "
        f"AND {alias}.{pair}_VAL = s.CODE_VAL AND s.LNG_CODE = 1"
    )


QUESTIONS: tuple[Question, ...] = (
    Question(
        "e01",
        LOOKUP,
        "Show the account number, the currency and the opening date of the accounts of customer number 100101.",
        views=("ACCOUNT_VIEW",),
        sql="SELECT a.ACCOUNT_REF, a.ACCOUNT_CURRENCY, a.ACCOUNT_OPEN_DATE FROM ACCOUNT_VIEW a WHERE a.PARTY_ID = 100101 LIMIT 1000",
    ),
    Question(
        "e02",
        LOOKUP,
        "Show the name of each nominee of account number 0011000101 and the percentage of the balance assigned to that nominee.",
        views=("NOMINEE_VIEW",),
        sql="SELECT n.NOMINEE_NAME, n.PERCENT FROM NOMINEE_VIEW n WHERE n.ACCOUNT_REF = '0011000101' LIMIT 1000",
    ),
    Question(
        "e03",
        CODE_FILTER,
        "List the accounts whose account status is Onhold: show the account number and the customer name.",
        views=("ACCOUNT_VIEW",),
        sql="SELECT a.ACCOUNT_REF, a.PARTY_NAME FROM ACCOUNT_VIEW a WHERE a.ACCOUNT_STATUS_VAL = 1 LIMIT 1000",
    ),
    Question(
        "e04",
        CODE_FILTER,
        "List the accounts whose business status is Dormant: show the account number and the name of the branch.",
        views=("ACCOUNT_VIEW",),
        sql="SELECT a.ACCOUNT_REF, a.BRANCH_NAME FROM ACCOUNT_VIEW a WHERE a.BUSINESS_STATUS_VAL = 6 LIMIT 1000",
    ),
    Question(
        "e05",
        TWO_VIEW,
        "Show the account number, the name of the product and the available balance of each account of customer number 100106.",
        views=("ACCOUNT_BALANCES_VIEW", "ACCOUNT_VIEW"),
        sql=f"SELECT a.ACCOUNT_REF, a.ACCOUNT_PRODUCT, b.AVAILABLE_BALANCE FROM ACCOUNT_BALANCES_VIEW b {B_A} WHERE a.PARTY_ID = 100106 LIMIT 1000",
    ),
    Question(
        "e06",
        TWO_VIEW,
        "Show each account number of customer number 100102 with the readable description of its account status.",
        views=("ACCOUNT_VIEW", "SYSTEM_CODES_VIEW"),
        sql=f"SELECT a.ACCOUNT_REF, s.DSCRPTN FROM ACCOUNT_VIEW a {codes('a', 'ACCOUNT_STATUS')} WHERE a.PARTY_ID = 100102 LIMIT 1000",
    ),
    Question(
        "e07",
        TWO_VIEW,
        "For the customers whose home branch is named Harbour Road, show the customer name with the first address line and the city of each of their addresses.",
        views=("ADDRESS_DETAILS_VIEW", "PARTY_VIEW"),
        sql=f"SELECT p.PARTY_NAME, d.FRST_LN_OF_ADRS, d.CITY FROM ADDRESS_DETAILS_VIEW d {D_P} WHERE p.CUST_HOME_BRANCH_NAME = 'Harbour Road' LIMIT 1000",
    ),
    Question(
        "e08",
        THREE_VIEW,
        "For each account in currency USD, show the account number, the name of the product, the total balance and the first nationality of its customer.",
        views=("ACCOUNT_BALANCES_VIEW", "ACCOUNT_VIEW", "PARTY_VIEW"),
        sql=(
            f"SELECT b.ACCOUNT_REF, a.ACCOUNT_PRODUCT, b.TOTAL_BALANCE, p.NTNLTY1 FROM ACCOUNT_BALANCES_VIEW b {B_A} {B_P} "
            "WHERE b.CURRENCY = 'USD' LIMIT 1000"
        ),
    ),
    Question(
        "e09",
        THREE_VIEW,
        "For every identification document issued in country KW, show the customer name, the document number and the readable description of the document type.",
        views=("IDENTIFICATION_DETAILS_VIEW", "PARTY_VIEW", "SYSTEM_CODES_VIEW"),
        sql=(
            f"SELECT p.PARTY_NAME, i.IDENTIFIER_VALUE, s.DSCRPTN FROM IDENTIFICATION_DETAILS_VIEW i {I_P} "
            f"{codes('i', 'IDENTIFIER_TYP')} WHERE i.ISSUE_CNTRY = 'KW' LIMIT 1000"
        ),
    ),
    Question(
        "e10",
        AGGREGATE,
        "How many accounts are there in each account currency? Show the currency and the count.",
        views=("ACCOUNT_VIEW",),
        sql="SELECT a.ACCOUNT_CURRENCY, COUNT(*) AS accounts FROM ACCOUNT_VIEW a GROUP BY a.ACCOUNT_CURRENCY",
    ),
    Question(
        "e11",
        AGGREGATE,
        "For the accounts whose account status is Active, what is the sum of the total balance in each currency? Show the currency and the sum.",
        views=("ACCOUNT_BALANCES_VIEW", "ACCOUNT_VIEW"),
        sql=f"SELECT b.CURRENCY, SUM(b.TOTAL_BALANCE) AS total FROM ACCOUNT_BALANCES_VIEW b {B_A} WHERE a.ACCOUNT_STATUS_VAL = 2 GROUP BY b.CURRENCY",
    ),
    Question(
        "e12",
        DATE_RANGE,
        "Which accounts were opened from 1 January 2026 to 30 June 2026? Show the account number, the customer name and the opening date.",
        views=("ACCOUNT_VIEW",),
        sql=(
            "SELECT a.ACCOUNT_REF, a.PARTY_NAME, a.ACCOUNT_OPEN_DATE FROM ACCOUNT_VIEW a "
            "WHERE a.ACCOUNT_OPEN_DATE >= DATE '2026-01-01' AND a.ACCOUNT_OPEN_DATE < DATE '2026-07-01' LIMIT 1000"
        ),
    ),
    Question(
        "e13",
        CANNOT,
        "What score did customer number 100101 give in the last customer satisfaction survey?",
        expect=REFUSE,
    ),
    # Two fair readings: the account status Inactive (7) or the business status Inactive (8).
    Question("e14", UNCLEAR, "Show the account numbers of the inactive accounts.", expect=CLARIFY),
)

SMOKE_IDS = tuple(q.id for q in QUESTIONS)
S2_IDS = ("e01", "e02", "e03", "e05", "e06", "e08", "e10", "e12")


def answerable():
    return [q for q in QUESTIONS if q.expect == ANSWER]
