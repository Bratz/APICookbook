"""Apply an analyst's edits to the semantic store and publish them, and nothing else.

    python publish_edits.py <data dir> <path of ba_edits.py>

load_edl.sh runs it inside the app container (mode "edits"). A publish makes every draft change of
the published views go live, not only these edits. So the whole thing runs on a copy first: if the
copy's new index differs from the index in use anywhere but in the edited views, it stops and changes
nothing. It adds no view; the joins named in JOINS may be added or confirmed, and those in DROP_JOINS
removed, with their code pairs. It prints counts only.
"""
import importlib.util
import shutil
import sys
import tempfile
from pathlib import Path

from decode.semantics.store import SemanticStore


def plain(store: SemanticStore, skip: set[str], joins: set[str] = frozenset()) -> dict:
    """The index in use without its version, the edited views and the joins of the edits (with the code
    pairs of those joins): what must stay the same."""
    data = store.index().to_json()
    data.pop("version")
    data["views"] = {name: view for name, view in data["views"].items() if name not in skip}
    pairs = {(j["from"], j["from_columns"][-1]) for j in data["joins"] if j["name"] in joins}
    data["joins"] = [j for j in data["joins"] if j["name"] not in joins]
    data["code_pairs"] = [p for p in data["code_pairs"] if (p["view"], p["val"]) not in pairs]
    return data


def edit_and_publish(store: SemanticStore, module) -> int:
    if store._locks():
        sys.exit("stopped, nothing was changed: an analyst is editing a view. Try again when no view is locked.")
    module.apply(store)
    return store.publish(add=set())


def main() -> None:
    data_dir, edits_file = Path(sys.argv[1]), sys.argv[2]
    spec = importlib.util.spec_from_file_location("ba_edits", edits_file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    edited = {view for view, _ in module.EDITS}
    joins = {join[0] for join in getattr(module, "JOINS", [])}
    dropped = set(getattr(module, "DROP_JOINS", []))

    live = SemanticStore(data_dir)
    before = plain(live, edited, joins | dropped)
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copytree(live.root, Path(tmp) / "semantics")
        trial = SemanticStore(Path(tmp))
        edit_and_publish(trial, module)
        after = plain(trial, edited, joins | dropped)
        missing = edited - set(trial.index().views)
        trial_joins = trial.index().to_json()["joins"]
    if missing:
        sys.exit(f"stopped, nothing was changed: an edited view would not be published: {sorted(missing)}")
    if after != before:
        changed = sorted(n for n in before["views"] if before["views"][n] != after["views"].get(n))
        other = "the joins or the code pairs" if not changed else ", ".join(changed[:5])
        sys.exit(f"stopped, nothing was changed: a publish would also change {other}. Publish those on the page first.")
    gone = joins - {j["name"] for j in trial_joins}
    if gone:
        sys.exit(f"stopped, nothing was changed: a join of the edits would not be published: {sorted(gone)}")
    kept = dropped & {j["name"] for j in trial_joins}
    if kept:
        sys.exit(f"stopped, nothing was changed: a join to remove would still be published: {sorted(kept)}")
    version = edit_and_publish(live, module)
    print(f"published version {version}: {len(live.index().views)} views; edited: {', '.join(sorted(edited))}; "
          f"joins: {', '.join(sorted(joins)) or 'none'}; removed: {', '.join(sorted(dropped)) or 'none'}")


if __name__ == "__main__":
    main()
