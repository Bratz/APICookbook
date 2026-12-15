"""deploy/oci/sql/publish_edits.py: an edits file may remove a named code link, and nothing else changes."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from decode.semantics import ossie
from decode.semantics.store import SemanticStore
from fixtures.sample_schema import sample

SCRIPT = Path(__file__).parents[5] / "deploy" / "oci" / "sql" / "publish_edits.py"


def test_an_edits_file_removes_a_code_link_and_publishes_nothing_else(tmp_path, monkeypatch, capsys):
    index, _ = sample.build(tmp_path)
    pair = index.code_pairs[0]
    store = SemanticStore(tmp_path)
    name = next(
        r["name"]
        for model in store.models().values()
        for r in model.get("relationships", [])
        if ossie.get_ext(r).get("kind") == "code_pair" and r["from_columns"][-1] == pair.val_column
    )
    edits = tmp_path / "edits.py"
    edits.write_text(
        "EDITS = []\n"
        f"DROP_JOINS = [{name!r}]\n"
        "def apply(store):\n"
        "    for model in store.models().values():\n"
        "        kept = [r for r in model.get('relationships', []) if r['name'] not in DROP_JOINS]\n"
        "        if len(kept) != len(model.get('relationships', [])):\n"
        "            model['relationships'] = kept\n"
        "            store._write_model(model)\n"
        "    return []\n",
        encoding="utf-8",
    )
    spec = importlib.util.spec_from_file_location("publish_edits", SCRIPT)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    monkeypatch.setattr(sys, "argv", ["publish_edits.py", str(tmp_path), str(edits)])
    script.main()
    after = SemanticStore(tmp_path).index()
    assert after.version == index.version + 1 and f"removed: {name}" in capsys.readouterr().out
    assert after.code_pair(pair.view, pair.val_column) is None
    assert set(after.views) == set(index.views) and len(after.code_pairs) == len(index.code_pairs) - 1
