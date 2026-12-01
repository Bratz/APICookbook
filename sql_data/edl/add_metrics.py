"""Local only. Puts the confirmed metrics into the draft store. It calls no model.

    python sql_data/edl/add_metrics.py              (from the repo root: into test_store)
    python sql_data/edl/add_metrics.py <store dir>  (into another store)

The owner confirmed these three on 2026-12-01. Each is on a view with one row for the thing it
counts. It publishes nothing. A second run changes nothing.

Left out on purpose, until someone who knows the grain of the view decides:
- SUM(TOTAL_BALANCE) on ACCOUNT_BALANCES_VIEW: one row for each account AND customer, so an account
  with two owners would count twice.
- SUM(GROSS_LOAN_BALANCE) on LOAN_LOC_BALANCE_VIEW: many rows for one loan (balance type, event,
  sequence), so a plain sum adds them all up.
"""
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE.parent.parent / "sql_runtime" / "src")]
from decode.semantics.store import SemanticStore  # noqa: E402

USER = "model-draft"
METRICS = [
    (
        "ACCOUNT_VIEW",
        "NUMBER_OF_ACCOUNTS",
        "COUNT(*)",
        "Integer",
        "How many accounts there are. The view has one row for each account, so a plain count is right.",
    ),
    (
        "MOVEMENT_VIEW",
        "NUMBER_OF_MOVEMENTS",
        "COUNT(*)",
        "Integer",
        "How many postings there are. Every posting is one row.",
    ),
    (
        "MOVEMENT_VIEW",
        "TOTAL_MOVEMENT_AMOUNT",
        "SUM(MOVEMENT_AMT)",
        "Decimal",
        "The movement amounts added up. It adds debits to credits and one currency to another, so "
        "group or filter by the movement currency and by the debit credit flag, or the total means little.",
    ),
]


def main() -> None:
    store = SemanticStore(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "test_store")
    for view, name, expression, datatype, description in METRICS:
        store.lock(view, USER)
        store.save_metric(view, USER, name, expression, description, datatype)
        store.unlock(view, USER)
        print(f"{view}: {name} = {expression}")
    errors = [e for e in store.rule_errors() if e.startswith("metric ")]
    print(f"metric rule errors: {len(errors)}", *errors, sep="\n  ")
    print(f"published version in this store: {store.index().version} (not changed by this script)")


if __name__ == "__main__":
    main()
