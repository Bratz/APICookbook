"""Local only. Puts the confirmed metrics into the draft store. It calls no model.

    python sql_data/edl/add_metrics.py              (from the repo root: into test_store)
    python sql_data/edl/add_metrics.py <store dir>  (into another store)

The owner confirmed the first three on 2026-12-01, and nine counts on views published later the same
day. Each is on a view with one row for the thing it counts. For the nine, that was read from the
view's key and checked on the demo rows (the id has as many values as the view has rows); nobody who
knows the bank has confirmed that a new row is never made for an amendment.
It publishes nothing. A second run changes nothing.

HELD is the list of confirmed metrics that must not be live: the publish step takes them off. It is
empty now. The nine were in it from the evening of 2026-12-01 to 2026-12-02: the metric agent then
read every column of every view that has a metric, on every question, and with eleven such views
its prompt was about 4.5 times as long as with two. Since prompt version 10 the agent first picks a
view from the metrics alone, so the owner put the nine back on 2026-12-02.

Left out on purpose, until someone who knows the grain of the view decides:
- SUM(TOTAL_BALANCE) on ACCOUNT_BALANCES_VIEW: one row for each account AND customer, so an account
  with two owners would count twice.
- SUM(GROSS_LOAN_BALANCE) on LOAN_LOC_BALANCE_VIEW: many rows for one loan (balance type, event,
  sequence), so a plain sum adds them all up.
- A count on EDC_BILL_LODGEMENT_DETAILS_VIEW: its key holds an event leg, so one bill can have several rows.
- Any sum on the later views: the amounts are in several currencies.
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
] + [
    (view, name, "COUNT(*)", "Integer", f"How many {things} there are. The view has one row for each {thing}.")
    for view, name, things, thing in (
        ("PARTY_VIEW", "NUMBER_OF_CUSTOMERS", "customers", "customer"),
        ("LOAN_ACCOUNT_VIEW", "NUMBER_OF_LOANS", "loans", "loan"),
        ("LIMIT_DETAILS_VIEW", "NUMBER_OF_LIMITS", "limits", "limit"),
        ("CLTRL_BASIC_DETAILS_VIEW", "NUMBER_OF_COLLATERALS", "collaterals", "collateral"),
        ("BG_DETAILS_VIEW", "NUMBER_OF_BANK_GUARANTEES", "bank guarantees", "bank guarantee"),
        ("ELC_DETAILS_VIEW", "NUMBER_OF_EXPORT_LETTERS_OF_CREDIT", "export letters of credit", "export letter of credit"),
        ("ELC_BILL_LODGMENT_DETAILS_VIEW", "NUMBER_OF_EXPORT_LC_BILLS", "bills lodged under export letters of credit", "bill"),
        ("PRODUCT_VIEW", "NUMBER_OF_PRODUCTS", "products", "product"),
        ("CASH_BLOCKS_VIEW", "NUMBER_OF_CASH_BLOCKS", "blocks on accounts", "block"),
    )
]
HELD: list[tuple[str, str, str, str, str]] = []


def main() -> None:
    store = SemanticStore(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "test_store")
    for view, name, expression, datatype, description in METRICS + HELD:
        store.lock(view, USER)
        store.save_metric(view, USER, name, expression, description, datatype)
        store.unlock(view, USER)
        print(f"{view}: {name} = {expression}")
    errors = [e for e in store.rule_errors() if e.startswith("metric ")]
    print(f"metric rule errors: {len(errors)}", *errors, sep="\n  ")
    print(f"published version in this store: {store.index().version} (not changed by this script)")


if __name__ == "__main__":
    main()
