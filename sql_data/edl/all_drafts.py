"""Put every view of the workbook into the test store as a draft (2026-11-30). It calls no model.

    python sql_data/edl/all_drafts.py        (from the repo root)

store/semantics/draft/ holds what the loader wrote for all 26 families, with no analyst text.
test_store/semantics/draft/ holds the four families that analysts' text was written for.
This script adds to the test store:
  - the 22 other families, as the loader wrote them;
  - the views of the four families that the first cut left out (they have no primary key).
It changes no view that is in the test store already, and it publishes nothing. The new views have
rule errors (no "use when" note, descriptions missing), so a publish holds them back as drafts.
Safe to run again: a second run adds nothing.
"""
from pathlib import Path

import sys

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE.parent.parent / "sql_runtime" / "src")]
from decode.semantics import ossie  # noqa: E402
from decode.semantics.store import SemanticStore  # noqa: E402

RAW = HERE / "store" / "semantics" / "draft"
store = SemanticStore(HERE / "test_store")


def main() -> None:
    added_files = added_views = added_joins = 0
    for raw_path in sorted(RAW.glob("*.yaml")):
        target = store.draft / raw_path.name
        if not target.exists():
            target.write_bytes(raw_path.read_bytes())
            added_files += 1
            continue
        raw, mine = ossie.load(raw_path.read_text(encoding="utf-8")), ossie.load(target.read_text(encoding="utf-8"))
        have = {d["name"] for d in mine["datasets"]}
        new = [d for d in raw["datasets"] if d["name"] not in have]
        if not new:
            continue
        mine["datasets"] += new
        names = {d["name"] for d in new}
        joins = {r["name"] for r in mine.get("relationships", [])}
        more = [r for r in raw.get("relationships", []) if r["name"] not in joins and (r["from"] in names or r["to"] in names)]
        if more:
            mine["relationships"] = mine.get("relationships", []) + more
        target.write_text(ossie.dump(mine), encoding="utf-8")
        added_views += len(new)
        added_joins += len(more)
    models = store.models()
    views = [d["name"] for m in models.values() for d in m["datasets"]]
    held = store.held_back()
    published = set(store.index().views)
    print(f"added: {added_files} families, {added_views} views to families that were there, {added_joins} joins")
    print(f"drafts: {len(models)} families, {len(views)} views, {len(set(views))} distinct")
    print(f"published version {store.current_version()}: {len(published)} views | held back at a publish: {len(held)}"
          f" | published views with a rule error: {len(held & published)}")
    print("rule errors:", len(store.rule_errors()))


if __name__ == "__main__":
    main()
