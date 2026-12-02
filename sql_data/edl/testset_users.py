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
    # AVAILABLE_LIMIT is empty on every row of this load, so the available amount is the limit amount
    # minus the utilized amount. A limit can sit under a parent limit (PARENT_LIMIT_REF): only the
    # top-level limits (PARENT_LIMIT_REF = LIMIT_REF) are added, or a sub-limit counts twice.
    # Neither fact is in the semantic layer yet, so this question fails until the analysts add them.
    # 71 top-level limits have no customer (PARTY_ID is empty); they are left out, as no customer's.
    # Some limits are 999,999,999,999, which stands for "no limit", and they are added as they are.
    Question(
        "u01",
        AGGREGATE,
        "total of available limit amount customer wise",
        views=("LIMIT_DETAILS_VIEW",),
        sql="SELECT l.PARTY_ID, SUM(l.LIMIT_AMOUNT - l.UTILIZED_AMOUNT) AS available_limit "
        "FROM LIMIT_DETAILS_VIEW l WHERE l.PARENT_LIMIT_REF = l.LIMIT_REF AND l.PARTY_ID IS NOT NULL "
        "GROUP BY l.PARTY_ID",
    ),
    # u02, 2026-12-02: the agent refused it (meaning missing).
    # The agent read it as: List every system code together with its description.
    # The codes view holds each code in up to 11 languages; English is LNG_CODE = 1, as in the other
    # test sets. The semantic layer calls LNG_CODE "long code", so this question fails until the
    # analysts give it its meaning. The answer has about 117,000 rows: it goes to the long lane.
    Question(
        "u02",
        LOOKUP,
        "list every system code with its description",
        views=("SYSTEM_CODES_VIEW",),
        sql="SELECT s.CODE_ID, s.CODE_VAL, s.DSCRPTN FROM SYSTEM_CODES_VIEW s WHERE s.LNG_CODE = 1",
    ),
)
