"""Local only. Puts the suggested joins of join_evidence.py into the draft store, not confirmed.

    python sql_data/edl/add_joins.py        (from the repo root; a second run changes nothing)

Only the suggested joins that held on the loaded rows are added (see join_evidence.md). A join is
kept in the family of its "from" view, as the workbook's joins are. Where the workbook already has
a join between the same two views with other columns, that join is corrected in place and the
workbook's columns are kept beside it, under "workbook_columns". Nothing is confirmed here: an
analyst confirms a join on the meanings page.
"""
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), "sql_runtime/src"]
from decode.semantics import ossie  # noqa: E402
from decode.semantics.store import SemanticStore  # noqa: E402
from join_evidence import SUGGESTED  # noqa: E402

# The two suggested joins that found no row: they are not added.
FAILED = {("LOAN_ACCOUNT_VIEW", "PRODUCT_VIEW"), ("LOAN_CONTRACT_VIEW", "ACCOUNT_VIEW")}
WHY = "suggested from the field maps and tested on the loaded rows of the demo bank, 2026-11-30 (join_evidence.md)"


def main() -> None:
    store = SemanticStore(HERE / "test_store")
    models = store.models()
    family_of = {d["name"]: name for name, model in models.items() for d in model["datasets"]}
    added = corrected = same = 0
    changed = set()
    for a, from_columns, b, to_columns in SUGGESTED:
        if (a, b) in FAILED:
            continue
        model = models[family_of[a]]
        relations = model.setdefault("relationships", [])
        old = next((r for r in relations if r["from"] == a and r["to"] == b and ossie.get_ext(r).get("kind") != "code_pair"), None)
        if old is None:
            relation = {"name": f"{a}__{b}".lower(), "from": a, "to": b, "from_columns": from_columns, "to_columns": to_columns}
            ossie.set_ext(relation, {"confirmed": False, "source": WHY})
            relations.append(relation)
            added += 1
        elif (old["from_columns"], old["to_columns"]) == (from_columns, to_columns):
            same += 1
            continue
        else:
            ext = ossie.get_ext(old)
            ext.setdefault("workbook_columns", {"from": old["from_columns"], "to": old["to_columns"]})
            ext.update(confirmed=False, source=WHY)
            old["from_columns"], old["to_columns"] = from_columns, to_columns
            ossie.set_ext(old, ext)
            corrected += 1
        changed.add(model["name"])
    for name in sorted(changed):
        store._write_model(models[name])  # the store has no public call that adds a join
    print(f"added: {added} | corrected in place: {corrected} | already there: {same} | families written: {sorted(changed)}")


if __name__ == "__main__":
    main()
