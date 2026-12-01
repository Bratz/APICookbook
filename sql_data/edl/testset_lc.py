"""Test questions on the limit and collateral views (database edl_api), loaded on 2026-12-01.

4 questions, c01 to c04. Check it with:  EDL_STORE_DIR=<a store where these views are published>
python sql_data/edl/validate.py lc
The views are published on the VM since 2026-12-01 and are drafts in the repository's store, so the
check needs a copy of the store with them published. The facts in the questions are real rows of the
demo bank at the time of the load.
"""

from fixtures.sample_schema.testset import *  # noqa: F403
from fixtures.sample_schema.testset import Question

QUESTIONS: tuple[Question, ...] = (
    Question(
        "c01",
        LOOKUP,
        "Show the limit amount, the start date and the expiry date of the limit with limit reference 10009.",
        views=("LIMIT_DETAILS_VIEW",),
        sql="SELECT l.LIMIT_AMOUNT, l.START_DATE, l.EXPIRY_DATE FROM LIMIT_DETAILS_VIEW l WHERE l.LIMIT_REF = 10009 LIMIT 1000",
    ),
    Question(
        "c02",
        AGGREGATE,
        "How many limits are there for each limit type value? Show the limit type value and the number of limits.",
        views=("LIMIT_DETAILS_VIEW",),
        sql="SELECT l.LIMIT_TYPE_VAL, COUNT(*) AS limits FROM LIMIT_DETAILS_VIEW l GROUP BY l.LIMIT_TYPE_VAL",
    ),
    Question(
        "c03",
        CODE_FILTER,
        "List the collaterals whose collateral type is Vehicle and Heavy Machinery: show the collateral number and the expiry date.",
        views=("CLTRL_BASIC_DETAILS_VIEW",),
        sql="SELECT b.COLLATERAL_NUMBER, b.EXPIRY_DATE FROM CLTRL_BASIC_DETAILS_VIEW b WHERE b.COLLATERAL_TYPE_VAL = 15 LIMIT 1000",
    ),
    Question(
        "c04",
        TWO_VIEW,
        "For collateral number 10376, show the name of each owner and the expiry date of the collateral.",
        views=("CLTRL_OWNER_DETAILS_VIEW", "CLTRL_BASIC_DETAILS_VIEW"),
        sql="SELECT o.CUSTOMER_NAME, b.EXPIRY_DATE FROM CLTRL_OWNER_DETAILS_VIEW o "
            "JOIN CLTRL_BASIC_DETAILS_VIEW b ON o.COLLATERAL_NUMBER = b.COLLATERAL_NUMBER WHERE o.COLLATERAL_NUMBER = 10376 LIMIT 1000",
    ),
)

SMOKE_IDS = tuple(q.id for q in QUESTIONS)
S2_IDS = SMOKE_IDS


def answerable():
    return [q for q in QUESTIONS if q.expect == ANSWER]
