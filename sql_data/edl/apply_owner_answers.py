"""Local only. Writes the owner's answers of 2026-11-30 into field_map.json and the report.

    python sql_data/edl/apply_owner_answers.py      # safe to run twice
"""
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
MAP, REPORT = HERE / "field_map.json", HERE / "field_map_report.md"
TAG = "Owner confirmed 2026-11-30: "

ANSWERS = {
    "account_key": "Every account has a mandate-history row, and the sub account id is always 1.",
    "code_id": "The API's code id is the same number as the EDL's code id.",
    "product_id": "The EDL PRODUCT_ID is the instrument id (not the API's productId).",
    "deposit_and_loan_movements": "Deposits and loans have their own domain APIs; the CASA statement is not their source.",
}
# From api_specs/api-docs.json. Candidates only: none has been called yet.
MOVEMENT_OPERATIONS = {
    "deposits": ["/deposits/deposit/statement/{depositAccountReference}"],
    "loans": ["/loans/enquiry/transactionList/{loanReference}", "/loans/enquiry/loanMiniStatement/{loanReference}",
              "/loans/repaymentHistory"],
}
STILL_OPEN = [
    "Which invented key is acceptable for a movement (statement rows have no id of their own)?",
    "Why do the customer and account counts disagree between operations?",
    "Why does the view-account call fail for some accounts?",
]


def note(column: dict, text: str) -> None:
    if TAG not in column["note"]:
        column["note"] = (column["note"] + " " + TAG + text).strip()


def main() -> None:
    data = json.loads(MAP.read_text(encoding="utf-8"))
    for name, view in data["views"].items():
        before = Counter(c["confidence"] for c in view["columns"])
        for column in view["columns"]:
            source = column["source"] or ""
            if source.endswith(".subaccountId"):
                column["confidence"] = "sure"
                note(column, "always 1; every account has the mandate-history row.")
            elif column["column"] == "PRODUCT_ID" and source.endswith(".instrumentId"):
                column["confidence"] = "sure"
                note(column, "PRODUCT_ID is the instrument id.")
            elif source.endswith("data[].codeId"):
                if column["confidence"] == "guess":
                    # The number is confirmed; the code name of the pair still comes from the spec.
                    column["confidence"] = "likely"
                note(column, "the API code id is the EDL code id.")
        after = Counter(c["confidence"] for c in view["columns"])
        view["counts_after_owner_answers"] = dict(after)
        print(name, dict(before), "->", dict(after))
    data["owner_answers"] = {"date": "2026-11-30", "answers": ANSWERS,
                             "movement_operations_to_check": MOVEMENT_OPERATIONS, "still_open": STILL_OPEN}
    MAP.write_text(json.dumps(data, indent=1), encoding="utf-8")

    heading = "## Owner's answers, 2026-11-30"
    report = REPORT.read_text(encoding="utf-8")
    if heading not in report:
        lines = [heading, ""] + [f"- {text}" for text in ANSWERS.values()] + ["", "Movement operations to check (not called yet):"]
        lines += [f"- {area}: `{path}`" for area, paths in MOVEMENT_OPERATIONS.items() for path in paths]
        lines += ["", "Still open:"] + [f"- {q}" for q in STILL_OPEN]
        REPORT.write_text(report.rstrip() + "\n\n" + "\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
