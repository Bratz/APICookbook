"""Test questions from real use: answers that users marked as wrong, and refusals.

Drafted by sql_data/edl/from_queue.py and finished by a person. Check it with:
    EDL_STORE_DIR=<a store where these views are published> python sql_data/edl/validate.py file sql_data/edl/testset_users.py
The questions run on the rows loaded from the demo bank (database edl_api). LIMIT_DETAILS_VIEW is
published on the VM and a draft in the repository's store, as for testset_lc.py.
"""

from fixtures.sample_schema.testset import *  # noqa: F403
from fixtures.sample_schema.testset import Question

QUESTIONS: tuple[Question, ...] = (
    # u01, 2026-12-02: the agent refused it (writer error).
    # The agent read it as: What is the total available limit amount for each customer?
    # The owner's rule (ba_edits.py): amounts in more than one currency are never added into one
    # figure. LIMIT_DETAILS_VIEW has no currency column, and the utilised amount in the base currency
    # is empty, so a total available amount for each customer cannot be given: the agent must say so.
    Question(
        "u01",
        CANNOT,
        "total of available limit amount customer wise",
        expect=REFUSE,
    ),
    # u02, 2026-12-02: the agent refused it (meaning missing).
    # The agent read it as: List every system code together with its description.
    # The codes view holds each code in up to 11 languages; English is LNG_CODE = 1 (ba_edits.py).
    # The answer has about 117,000 rows: it goes to the long lane, which keeps 100,000.
    Question(
        "u02",
        LOOKUP,
        "list every system code with its description",
        views=("SYSTEM_CODES_VIEW",),
        sql="SELECT s.CODE_ID, s.CODE_VAL, s.DSCRPTN FROM SYSTEM_CODES_VIEW s WHERE s.LNG_CODE = 1",
    ),
    # u03, 2026-12-05: a banking leader's question, run in the browser; the user chose "Ranking only".
    # The agent ranked on placeholder amounts: 11 top-level limits with NO_LIMIT_CHECK = '1' hold
    # 999,999,999,999 ("no maximum") and took the top five places. They are left out (ba_edits.py).
    Question(
        "u03",
        AGGREGATE,
        "top 10 customers by total sanctioned limit, with their available limit",
        views=("LIMIT_DETAILS_VIEW",),
        sql=(
            "SELECT l.PARTY_ID, SUM(l.LIMIT_AMOUNT_IN_BASE_CURRENCY) AS total_limit_base_currency "
            "FROM LIMIT_DETAILS_VIEW l WHERE l.PARENT_LIMIT_REF = l.LIMIT_REF "
            "AND l.NO_LIMIT_CHECK IS DISTINCT FROM '1' "
            "GROUP BY l.PARTY_ID ORDER BY total_limit_base_currency DESC LIMIT 10"
        ),
    ),
)
