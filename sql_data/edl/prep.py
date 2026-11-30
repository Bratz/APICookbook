"""Local only (this folder is ignored by git). Build the scoped test store for the first EDL test.

It loads the real workbook, keeps three families, leaves out what cannot be published (a view with
no primary key, an attribute with no data type), and writes one dump file for each family: the
input for drafting the analyst text.

    python sql_data/edl/prep.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path[:0] = ["sql_runtime/src", "sql_runtime"]
from decode.semantics import loader, ossie  # noqa: E402
from decode.semantics.store import SemanticStore  # noqa: E402

FAMILIES = ("ACCOUNT", "CUSTOMER_PARTY", "STATIC_REFERENCE_DATA", "MOVEMENT")
CORRECTIONS = {"ACCOUNT_VIEW": {"ACNT_POS_TYPE": "ACNT_POS_TYPE_VAL", "ACCOUNT_SUB_ID": "ACNT_SUB_ID"}}
CODES = loader.CodesView(name="SYSTEM_CODES_VIEW", id_column="CODE_ID", value_column="CODE_VAL", language_column="LNG_CODE", language="1")


def main() -> None:
    result = loader.load_workbook(HERE / "workbook.xlsx", codes=CODES, default_schema="edl")
    left_out = {"views_with_no_primary_key": [], "attributes_with_no_data_type": [], "joins_out_of_scope_or_with_an_input_error": []}
    models = {}
    for family in FAMILIES:
        model = result.models[family]
        kept = []
        for dataset in model["datasets"]:
            if not dataset.get("primary_key"):
                left_out["views_with_no_primary_key"].append(dataset["name"])
                continue
            fields = []
            for item in dataset["fields"]:
                if item.get("datatype"):
                    fields.append(item)
                else:
                    left_out["attributes_with_no_data_type"].append(f"{dataset['name']}.{item['name']}")
            dataset["fields"] = fields
            kept.append(dataset)
        model["datasets"] = kept
        models[family] = model
    views = {d["name"]: {f["name"] for f in d["fields"]} for m in models.values() for d in m["datasets"]}
    # Corrections for the TEST only, for an analyst to confirm. The Relationships sheet names two parent
    # columns that ACCOUNT_VIEW does not have; its primary key has the columns that are meant.
    corrections = []
    for model in models.values():
        for relation in model.get("relationships", []):
            fixes = CORRECTIONS.get(relation["to"], {})
            for n, column in enumerate(relation["to_columns"]):
                if column in fixes and column not in views.get(relation["to"], set()):
                    relation["to_columns"][n] = fixes[column]
                    corrections.append(f"{relation['name']}: parent column {column} read as {fixes[column]}")
    for model in models.values():
        good = []
        for relation in model.get("relationships", []):
            ok = (
                relation["from"] in views
                and relation["to"] in views
                and set(relation["from_columns"]) <= views[relation["from"]]
                and set(relation["to_columns"]) <= views[relation["to"]]
            )
            if ok:
                good.append(relation)
            elif ossie.get_ext(relation).get("kind") != "code_pair":
                left_out["joins_out_of_scope_or_with_an_input_error"].append(relation["name"])
        model["relationships"] = good
    text_pairs = {(i.view, i.detail.split(" is ")[0]) for i in result.issues if i.kind == loader.CODE_PAIR_TYPE_DIFFERS}
    store = SemanticStore(HERE / "test_store")
    store.write_drafts(models)
    for family, model in models.items():
        dump = {"family": family, "views": []}
        for dataset in model["datasets"]:
            dump["views"].append({
                "name": dataset["name"],
                "primary_key": dataset["primary_key"],
                "joins_to": sorted({r["to"] for r in model["relationships"] if r["from"] == dataset["name"] and ossie.get_ext(r).get("kind") != "code_pair"}),
                "attributes": [
                    {"name": f["name"], "type": f["datatype"], "business_name": f.get("label", ""), "description": f.get("description", "")}
                    for f in dataset["fields"]
                ],
            })
        (HERE / f"dump_{loader.slug(family)}.json").write_text(json.dumps(dump, indent=1), encoding="utf-8")
        print(family, "views", len(dump["views"]), "attributes", sum(len(v["attributes"]) for v in dump["views"]),
              "without description", sum(1 for v in dump["views"] for a in v["attributes"] if not a["description"]))
    (HERE / "left_out.json").write_text(json.dumps({**left_out, "corrections_for_the_test": corrections, "code_pairs_with_a_text_value": sorted(f"{v}.{c}" for v, c in text_pairs if v in views)}, indent=1), encoding="utf-8")
    print({k: len(v) for k, v in left_out.items()})
    print("left out views:", left_out["views_with_no_primary_key"])
    print("rule errors now:", len(store.rule_errors()))


if __name__ == "__main__":
    main()
