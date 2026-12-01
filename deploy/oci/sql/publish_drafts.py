"""Publish every draft view that passes the rules, with its joins confirmed.

    python publish_drafts.py <data dir>

The owner decided on 2026-12-01: all draft views with no rule error go live, and the joins between
live views are trusted as the workbook gives them. load_edl.sh runs this inside the app container
(mode "publish").

What it does, first on a copy of the store and then on the store itself:
1. The new views are the drafts with no rule error that are not published.
2. Every unconfirmed join between two views that will be live is confirmed, when it passes the
   publish rules: its columns exist and it uses the whole key of the parent view. A join that
   breaks a rule is left unconfirmed and listed: confirmed, it would hold back its view.
   A join to the code list gets the language of the code list that the published joins use: the
   drafts of the later views carry the placeholder "?" there, and with it every code lookup on
   those views fails (found by the eval run of 2026-12-01). A code join whose code id column is
   text is left out too: the code list's id is a number, and the proxy cannot compare the two.
3. A publish with the views that are published now plus the new ones.

It stops and changes nothing when an analyst holds a lock, or when the confirmed joins would give a
view a rule error. It also makes the pending draft edits of published views live, as every publish
does. It prints counts and the names of the joins it left out.
"""
import shutil
import sys
import tempfile
from collections import Counter
from pathlib import Path

from decode.semantics import ossie
from decode.semantics.store import SemanticStore

BY = "the owner, 2026-12-01: the joins of the workbook between live views are trusted"


def problem(relation: dict, ext: dict, fields: dict, keys: dict, types: dict) -> str:
    """Why this join would break a publish rule (empty: it would not). The rules of the store."""
    source, target = relation["from"], relation["to"]
    if ext.get("kind") == "code_pair" and types.get((source, relation["from_columns"][0])) == "String":
        return "its code id column is text, and the id of the code list is a number"
    if len(relation["from_columns"]) != len(relation["to_columns"]) and ext.get("kind") != "code_pair":
        return "the two column lists have different lengths"
    if any(c not in fields[source] for c in relation["from_columns"]):
        return f"{source} does not have one of its columns"
    covered = set(relation["to_columns"]) | set(ext.get("fixed", {}))
    if any(c not in fields[target] for c in covered):
        return f"{target} does not have one of its columns"
    if keys[target] and not set(keys[target]) <= covered:
        return f"it does not use the whole key of {target}"
    return ""


def run(store: SemanticStore) -> dict:
    if store._locks():
        sys.exit("stopped, nothing was changed: an analyst is editing a view. Try again when no view is locked.")
    models = store.models()
    held = store.held_back()
    current = set(store.index().views)
    datasets = {d["name"]: d for m in models.values() for d in m["datasets"]}
    new = set(datasets) - held - current
    live = current | new
    fields = {name: {f["name"] for f in d.get("fields", [])} for name, d in datasets.items()}
    keys = {name: list(d.get("primary_key", [])) for name, d in datasets.items()}
    types = {(name, f["name"]): f.get("datatype", "") for name, d in datasets.items() for f in d.get("fields", [])}
    # The fixed columns of the code joins that are live now, for example {"LNG_CODE": "1"}.
    live_fixed = next((dict(j.fixed) for j in store.index().joins if j.fixed), {})
    confirmed, left_out = Counter(), []
    for model in models.values():
        changed = False
        for relation in model.get("relationships", []):
            ext = ossie.get_ext(relation)
            if ext.get("confirmed") or relation["from"] not in live or relation["to"] not in live:
                continue
            if ext.get("kind") == "code_pair" and live_fixed and "?" in ext.get("fixed", {}).values():
                ext["fixed"] = {k: live_fixed.get(k, v) for k, v in ext["fixed"].items()}
            why = problem(relation, ext, fields, keys, types)
            if why:
                left_out.append(f"{relation['name']}: {why}")
                continue
            ext.update(confirmed=True, confirmed_by=BY)
            ossie.set_ext(relation, ext)
            confirmed["code list" if ext.get("kind") == "code_pair" else "business"] += 1
            changed = True
        if changed:
            store._write_model(model)
    broken = store.held_back() - held
    if broken:
        sys.exit(f"stopped: the confirmed joins give {len(broken)} view(s) a rule error, for example {sorted(broken)[0]}")
    version = store.publish(add=new)
    index = store.index()
    return {"version": version, "new": len(new), "views": len(index.views), "families": len(index.families),
            "joins": len(index.joins), "confirmed": dict(confirmed), "left_out": left_out,
            "metrics": sum(len(v.metrics) for v in index.views.values())}


def main() -> None:
    live = SemanticStore(Path(sys.argv[1]))
    with tempfile.TemporaryDirectory() as tmp:  # the whole thing on a copy: a failure leaves the store as it is
        shutil.copytree(live.root, Path(tmp) / "semantics")
        run(SemanticStore(Path(tmp)))
    out = run(live)
    print(f"published version {out['version']}: {out['views']} views in {out['families']} families "
          f"({out['new']} new), {out['joins']} joins, {out['metrics']} metrics")
    print(f"joins confirmed now: {out['confirmed']}")
    print(f"joins left unconfirmed, because confirmed they would break a rule: {len(out['left_out'])}")
    for line in out["left_out"]:
        print("  " + line)


if __name__ == "__main__":
    main()
