"""Apply the model's drafts for more views to the test store's drafts (2026-11-30). It calls no model.

    python sql_data/edl/apply_more.py [folder] [data dir]        (from the repo root)

The folder is analyst_more, or analyst_94 for the 94 views that had no text at all (2026-12-01).
The data dir is the folder that holds "semantics": the test store here, or /data on the VM, where
load_edl.sh runs this script with the mode "texts". It stops when an analyst holds a lock.
<folder>/<family>.json holds, for each view, a drafted "use when" note, other names, marks for
personal data and notes for an analyst. A file of analyst_94 also holds a meaning for each column
that had none: a column that has a meaning keeps it. This script writes them into the draft of each view, as the
user "model-draft". It publishes nothing and confirms no join.
It never replaces a "use when" note that is there already, so an analyst's text is safe and a second
run changes nothing. Everything it wrote is listed in drafted_by_model_more.json.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE.parent.parent / "sql_runtime" / "src")]
from decode.semantics.store import SemanticStore  # noqa: E402

USER = "model-draft"


def main() -> None:
    store = SemanticStore(Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "test_store")
    if store._locks():
        sys.exit("stopped, nothing was changed: an analyst is editing a view. Try again when no view is locked.")
    known = {d["name"]: d for m in store.models().values() for d in m["datasets"]}
    record_path = HERE / "drafted_by_model_more.json"
    drafted = json.loads(record_path.read_text(encoding="utf-8")) if record_path.exists() else {"use_when": [], "pii": [], "notes_for_analyst": {}}
    applied = skipped = 0
    drafted.setdefault("descriptions", [])
    for path in sorted((HERE / (sys.argv[1] if len(sys.argv) > 1 else "analyst_more")).glob("*.json")):
        for view, edit in json.loads(path.read_text(encoding="utf-8")).items():
            dataset = known.get(view)
            if dataset is None:
                print("  skipped, not a view of the store:", view)
                continue
            if dataset.get("description", "").strip():
                skipped += 1  # it has a note already: an analyst's, or this script's from an earlier run
                continue
            names = {f["name"]: f for f in dataset["fields"]}
            fields = {}
            for name, change in (edit.get("fields") or {}).items():
                if name not in names:
                    print(f"  skipped, {view} has no attribute {name}")
                    continue
                keep = {}
                if str(change.get("description", "")).strip() and not names[name].get("description", "").strip():
                    keep["description"] = str(change["description"]).strip()
                    drafted["descriptions"].append(f"{view}.{name}")
                if change.get("pii"):
                    keep["pii"] = True
                    drafted["pii"].append(f"{view}.{name}")
                if change.get("synonyms"):
                    keep["synonyms"] = [str(s) for s in change["synonyms"]][:3]
                if keep:
                    fields[name] = keep
            store.lock(view, USER)
            store.save_view(view, USER, {"use_when": str(edit.get("use_when", "")), "synonyms": list(edit.get("synonyms") or [])[:5], "fields": fields})
            store.unlock(view, USER)
            applied += 1
            drafted["use_when"].append(view)
            if edit.get("notes_for_analyst"):
                drafted["notes_for_analyst"][view] = edit["notes_for_analyst"]
    record_path.write_text(json.dumps(drafted, indent=1), encoding="utf-8", newline="\n")
    held = store.held_back()
    published = set(store.index().views)
    print(f"notes written: {applied} | views that had a note already: {skipped}")
    print(f"drafts: {len(known)} views | ready for a publish and not published yet: {len(set(known) - held - published)}"
          f" | held back by rule errors: {len(held)} | published now: {len(published)}")


if __name__ == "__main__":
    main()
