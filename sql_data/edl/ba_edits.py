"""Edits of the semantic layer asked for by the owner as a business analyst. It calls no model.

    python sql_data/edl/ba_edits.py              (from the repo root: into test_store's drafts)
    python sql_data/edl/ba_edits.py <store dir>  (into another store)

deploy/oci/sql/publish_edits.py applies the same EDITS on the VM and publishes them, and nothing else.
Each edit is what an analyst would type on the meanings page: a "use when" note, or a column's
meaning. A second run changes nothing.

2026-12-02, the owner: when the available amount of a limit is empty, it is the limit amount minus
the utilised amount; and amounts in more than one currency are always shown currency by currency.
The workbook gives the same rule for the available amount: its source is (L.LMT_AMT - L.UTLSD_AMT).
LIMIT_DETAILS_VIEW has no column for the currency of a limit (the workbook has none), so its amounts
cannot be grouped by currency: the note says so, and points to the base-currency column for a total.

2026-12-02, later, from the first two test questions of real use (testset_users.py): how limits nest,
and what LNG_CODE is. Checked on the demo bank rows: all 34 sub-limits are no larger than their parent,
and each parent's utilised amount holds its sub-limit's use; LNG_CODE 1 has "English" where 2 has
"Anglais" and 4 "Inglés".

2026-12-05, from a banking leader's question ("top 10 customers by total sanctioned limit"): the top five
customers were ranked on placeholder amounts. In the demo bank rows NO_LIMIT_CHECK is '1' on 11 limits, all
top-level and all 999,999,999,999 in the base currency; it is '2' on 166 and empty on 4.

2026-12-05, later: "top 10 customers, their names and their available limits" found no join from a limit
to its customer but one through parent limits and loan accounts, which names only customers with a loan.
LIMIT_DETAILS_VIEW holds PARTY_ID, the key of PARTY_VIEW: JOINS adds that join, confirmed.

2026-12-06, from "how many loan accounts are overdue, and the total overdue amount by loan product": the
checker could not rule out that LOAN_LOC_BALANCE_VIEW repeats a loan, as its key allows (balance type, event,
sequence), and held back a right statement. In the demo bank rows it has 87 rows for 87 loan positions, one
BAL_TYPE, one BAL_SEQ_ID and no REPORTING_DATE: the note says so.

2026-12-15, from "I want total CASA balances": the owner set CASA = ACCOUNT_VIEW.ACCOUNT_TYPE_VAL 40 or 48
(house rule "casa"). ACCOUNT_TYPE_CODE is empty in all 107 rows, so the code link of ACCOUNT_TYPE_VAL found no
code list, and the checker refused every value of it. DROP_JOINS removes that link; the column's meaning
says what 40, 48 and 0 are (40 = SavingsAcnt and 48 = Current in code list 100000, account usage).
"""
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE.parent.parent / "sql_runtime" / "src")]
from decode.semantics import ossie  # noqa: E402
from decode.semantics.store import SemanticStore  # noqa: E402

USER = "owner-as-ba"
LIMIT_NOTE = (
    "Use this view for the main record of a credit limit: customer, account, type, status, nature and purpose, "
    "limit amount, utilised and available amount, start, expiry and review dates, and the sanction details. One row "
    "for each limit (LIMIT_REF); PARENT_LIMIT_REF points to the limit above it. It is not for each single use of a "
    "limit (use LIMIT_UTILISATION_HISTORY_VIEW), not for the day-end figures (use LIMIT_EOD_UTILIZATION_SNAPSHOT_VIEW) "
    "and not for planned changes (use LIMIT_CHANGE_SCHEDULE_VIEW). "
    "Currency: LIMIT_AMOUNT, UTILIZED_AMOUNT and AVAILABLE_LIMIT are in the currency of each limit, and this view "
    "has no column that says which. So never add them up over limits that can be in different currencies, and never "
    "present such a total as one figure. For a total of limit amounts use LIMIT_AMOUNT_IN_BASE_CURRENCY, which is in "
    "the bank's base currency for every row. For the other amounts, show them limit by limit, or say that a total "
    "cannot be given because the currency of each limit is not in the data. "
    "Nesting: a limit whose PARENT_LIMIT_REF equals its own LIMIT_REF is a top-level limit. Any other limit is a "
    "sub-limit carved out of the limit above it, and its use is counted in that limit's utilised amount too. So when "
    "limits are added up, add only the top-level limits (PARENT_LIMIT_REF = LIMIT_REF), or a sub-limit counts twice. "
    "No limit check: a limit with NO_LIMIT_CHECK = '1' is not checked, and its amount is a placeholder for "
    "\"no maximum\" (999,999,999,999), not a sanctioned amount. Leave these limits out of every total, ranking and "
    "average of limit amounts (NO_LIMIT_CHECK IS DISTINCT FROM '1'), and say in the answer how many were left out."
)
LOAN_BALANCE_NOTE = (
    "Use this view for the balances of a loan on a reporting date: gross balance, principal, interest, penal, "
    "charge and insurance balances, overdue amounts and accrued interest. Its key is the loan (LOAN_POS_ID and "
    "LOAN_POS_TYP_VAL), balance type, event and balance sequence, but in this data each loan position has exactly "
    "one row: there is one BAL_TYPE and one BAL_SEQ_ID, and REPORTING_DATE is empty. So a count or a sum over loans "
    "counts each loan once, and no date filter is needed. The amounts are in CURRENCY, so a total is given currency "
    "by currency. It is not for the loan terms or status (use LOAN_ACCOUNT_VIEW) and not for the repayment schedule "
    "(use REPAYMENT_SCHEDULE_VIEW)."
)
ACCOUNT_TYPE_NOTE = (
    "The type of the account, as text: '40' a savings account, '48' a current account, '0' neither (in this data "
    "82, 19 and 6 accounts). Current and savings accounts together are CASA. Compare it with text values, such "
    "as ACCOUNT_TYPE_VAL IN ('40', '48'). ACCOUNT_TYPE_CODE is empty, so the values have no code list."
)

EDITS: list[tuple[str, dict]] = [
    ("ACCOUNT_VIEW", {"fields": {"ACCOUNT_TYPE_VAL": {"description": ACCOUNT_TYPE_NOTE}}}),
    ("LOAN_LOC_BALANCE_VIEW", {"use_when": LOAN_BALANCE_NOTE}),
    ("LIMIT_DETAILS_VIEW", {
        "use_when": LIMIT_NOTE,
        "fields": {
            "AVAILABLE_LIMIT": {"description": (
                "The amount of the limit that is still free to use, in the currency of the limit. The bank computes it "
                "as LIMIT_AMOUNT minus UTILIZED_AMOUNT. In this data the column is often empty: when it is, use the "
                "limit amount minus the utilised amount, written COALESCE(AVAILABLE_LIMIT, LIMIT_AMOUNT - "
                "UTILIZED_AMOUNT), and say in the answer that the figure was computed so.")},
            "LIMIT_AMOUNT": {"description": (
                "The amount of the limit, in the currency of the limit. This view does not say which currency. "
                "For a total over several limits use LIMIT_AMOUNT_IN_BASE_CURRENCY.")},
            "UTILIZED_AMOUNT": {"description": (
                "The actual utilised amount excluding the cash blocks, in the currency of the limit. This view does "
                "not say which currency.")},
            "LIMIT_AMOUNT_IN_BASE_CURRENCY": {"description": (
                "The amount of the limit converted to the bank's base currency. Every row is in that one currency, "
                "so these amounts can be added up over limits.")},
            "UTILIZED_AMOUNT_IN_BASE_CURRENCY": {"description": (
                "The utilised amount converted to the bank's base currency. Empty in this data, so the available "
                "amount in the base currency cannot be computed.")},
            "NO_LIMIT_CHECK": {"label": "no limit check", "description": (
                "'1' when the limit is not checked: its amount is then a placeholder for no maximum "
                "(999,999,999,999), not a sanctioned amount, so the limit is left out of totals and rankings of "
                "limit amounts. '2' when the limit is checked against its amount.")},
            "PARENT_LIMIT_REF": {"description": (
                "The limit this limit is carved out of. Equal to LIMIT_REF for a top-level limit. A sub-limit's amount "
                "and use are inside its parent's, so a total over limits adds only the top-level ones.")},
        },
    }),
    ("SYSTEM_CODES_VIEW", {
        "fields": {
            "LNG_CODE": {"label": "language", "description": (
                "The language of DSCRPTN. 1 is English. Every code value has one row for each language, so a list "
                "or a join on this view keeps LNG_CODE = 1 unless the question asks for another language.")},
            "DSCRPTN": {"label": "description", "description": (
                "What the code value means, in the language of LNG_CODE.")},
        },
    }),
]

# Joins an analyst confirms: (name, from view, from columns, to view, to columns). A join between the same
# two views that is already there gets these columns and is confirmed; otherwise it is added.
JOINS: list[tuple[str, str, tuple[str, ...], str, tuple[str, ...]]] = [
    ("limit_details_view__party_view", "LIMIT_DETAILS_VIEW", ("PARTY_ID",), "PARTY_VIEW", ("PARTY_ID",)),
]
WHY = "asked for by the owner, 2026-12-05: a limit's customer is its PARTY_ID (ba_edits.py)"

# Joins an analyst removes, by name: a code link whose code id column is empty in the data.
DROP_JOINS: list[str] = ["account_view__account_type__codes"]


def drop_joins(store: SemanticStore) -> None:
    for model in store.models().values():
        relations = model.get("relationships", [])
        kept = [r for r in relations if r["name"] not in DROP_JOINS]
        if len(kept) != len(relations):
            model["relationships"] = kept
            store._write_model(model)


def add_joins(store: SemanticStore) -> None:
    models = store.models()
    family_of = {d["name"]: name for name, model in models.items() for d in model["datasets"]}
    for name, a, from_columns, b, to_columns in JOINS:
        model = models[family_of[a]]
        relations = model.setdefault("relationships", [])
        relation = next((r for r in relations if r["from"] == a and r["to"] == b
                         and ossie.get_ext(r).get("kind") != "code_pair"), None)
        if relation is None:
            relation = {"name": name}
            relations.append(relation)
        relation.update({"name": name, "from": a, "to": b, "from_columns": list(from_columns), "to_columns": list(to_columns)})
        ossie.set_ext(relation, {**ossie.get_ext(relation), "confirmed": True, "source": WHY})
        store._write_model(model)


def apply(store: SemanticStore) -> list[str]:
    """Write every edit and join into the store's drafts. The names of the views that were edited."""
    for view, edit in EDITS:
        store.lock(view, USER)
        try:
            store.save_view(view, USER, edit)
        finally:
            store.unlock(view, USER)
    add_joins(store)
    drop_joins(store)
    return [view for view, _ in EDITS]


def main() -> None:
    store = SemanticStore(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "test_store")
    print("edited (drafts):", ", ".join(apply(store)))
    print("views held back by rule errors:", len(store.held_back()))


if __name__ == "__main__":
    main()
