"""Local only. Puts the drafts of analyst_voice/ into the draft store. It calls no model.

    python sql_data/edl/apply_voice.py              (from the repo root: into test_store)
    python sql_data/edl/apply_voice.py <store dir>  (into another store, such as a copy for a test)

analyst_voice/<VIEW>.json holds a "use when" note and a meaning for every column of one view,
written in the owner's voice (2026-12-01) from the loaded rows, the API spec and the field maps.
This script writes both into the draft of the view, as the user "model-draft". It replaces the
texts that are there, keeps the marks for personal data and the other names, publishes nothing
and confirms no join. A second run changes nothing.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE.parent.parent / "sql_runtime" / "src")]
from decode.semantics.store import SemanticStore  # noqa: E402

USER = "model-draft"


def main() -> None:
    store = SemanticStore(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "test_store")
    known = {d["name"]: d for m in store.models().values() for d in m["datasets"]}
    for path in sorted((HERE / "analyst_voice").glob("*.json")):
        draft = json.loads(path.read_text(encoding="utf-8"))
        view, dataset = draft["view"], known.get(draft["view"])
        if dataset is None:
            print("skipped, not a view of the store:", view)
            continue
        names = {f["name"] for f in dataset["fields"]}
        unknown = sorted(set(draft["fields"]) - names)
        if unknown:
            raise SystemExit(f"{view}: the draft names columns that the view does not have: {unknown}")
        before = {f["name"]: f.get("description", "") for f in dataset["fields"]}
        fields = {name: {"description": text["description"]} for name, text in draft["fields"].items()}
        changed = sum(before[name].strip() != text["description"].strip() for name, text in fields.items())
        store.lock(view, USER)
        store.save_view(view, USER, {"use_when": draft["use_when"], "fields": fields})
        store.unlock(view, USER)
        print(f"{view}: {len(fields)} of {len(names)} columns have a text from the draft; {changed} changed in this run")
    print(f"published version in this store: {store.index().version} with {len(store.index().views)} views (not changed by this script)")


if __name__ == "__main__":
    main()
