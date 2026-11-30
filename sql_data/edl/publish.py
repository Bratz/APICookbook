"""Local only. Fill the scoped test store with the drafted analyst text, confirm the joins that can
be confirmed, and publish. Everything a model drafted is listed in ``drafted_by_model.json``.

    python sql_data/edl/publish.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path[:0] = ["sql_runtime/src", "sql_runtime"]
from decode.semantics import ossie  # noqa: E402
from decode.semantics.store import SemanticStore  # noqa: E402

USER = "model-draft"


def main() -> None:
    import prep  # rebuild the drafts first, so that a second run starts clean

    prep.main()
    store = SemanticStore(HERE / "test_store")
    drafted = {"use_when": [], "descriptions": [], "pii": [], "notes_for_analyst": {}}
    known = {d["name"]: {f["name"]: f for f in d["fields"]} for m in store.models().values() for d in m["datasets"]}
    for path in sorted(HERE.glob("analyst_*.json")):
        edits = json.loads(path.read_text(encoding="utf-8"))
        for view, edit in edits.items():
            if view not in known:
                print("  skipped, not a view of the test store:", view)
                continue
            fields = {}
            for name, change in (edit.get("fields") or {}).items():
                if name not in known[view]:
                    print(f"  skipped, {view} has no attribute {name}")
                    continue
                keep = {}
                # A drafted description is used only where the workbook has none.
                if change.get("description") and not known[view][name].get("description"):
                    keep["description"] = change["description"]
                    drafted["descriptions"].append(f"{view}.{name}")
                if change.get("owner_decided"):  # the owner's decision replaces the workbook's text
                    keep.update({k: change[k] for k in ("label", "description") if change.get(k)})
                    drafted.setdefault("owner_decided", []).append(f"{view}.{name}")
                if change.get("pii"):
                    keep["pii"] = True
                    drafted["pii"].append(f"{view}.{name}")
                if change.get("synonyms"):
                    keep["synonyms"] = change["synonyms"][:3]
                if keep:
                    fields[name] = keep
            store.lock(view, USER)
            store.save_view(view, USER, {"use_when": edit.get("use_when", ""), "synonyms": edit.get("synonyms", []), "fields": fields})
            drafted["use_when"].append(view)
            if edit.get("notes_for_analyst"):
                drafted["notes_for_analyst"][view] = edit["notes_for_analyst"]

    # Confirm a join only if it uses the whole key of its parent and its code value is not text.
    text_pairs = set(json.loads((HERE / "left_out.json").read_text(encoding="utf-8"))["code_pairs_with_a_text_value"])
    keys = {d["name"]: set(d.get("primary_key", [])) for m in store.models().values() for d in m["datasets"]}
    confirmed, not_confirmed = 0, []
    for model in store.models().values():
        for relation in model.get("relationships", []):
            ext = ossie.get_ext(relation)
            covered = set(relation["to_columns"]) | set(ext.get("fixed", {}))
            text_value = ext.get("kind") == "code_pair" and f"{relation['from']}.{relation['from_columns'][1]}" in text_pairs
            ok = keys[relation["to"]] <= covered and not text_value
            store.lock(relation["from"], USER)
            store.confirm_join(relation["name"], USER, ok)
            confirmed += ok
            if not ok:
                not_confirmed.append(relation["name"] + (" (text code value)" if text_value else " (not the whole key of the parent)"))
    for view in known:
        store.unlock(view, USER)
    errors = store.rule_errors()
    print("joins confirmed:", confirmed, "| not confirmed:", len(not_confirmed))
    print("rule errors:", len(errors), errors[:8])
    (HERE / "drafted_by_model.json").write_text(json.dumps({**drafted, "joins_not_confirmed": not_confirmed}, indent=1), encoding="utf-8")
    if errors:
        sys.exit(1)
    version = store.publish(codes_view="SYSTEM_CODES_VIEW")
    index = store.index()
    print("published version", version, "| views", len(index.views), "| joins", len(index.joins), "| code pairs", len(index.code_pairs),
          "| personal data columns", sum(f.pii for v in index.views.values() for f in v.fields.values()))


if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
    main()
