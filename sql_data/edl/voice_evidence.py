"""Local only. Prints what is known about each column of one view, for writing its meanings by hand.

    python sql_data/edl/voice_evidence.py ACCOUNT_VIEW > evidence.txt

For every column: its type, business name and present meaning; how many loaded rows have a value,
how many values differ, and the most frequent ones; the names of its code values, when it is the
value column of a code pair; and the API field that fills it, with the field's description in the
API spec and the note of the field map. It calls no model and no API.
EDL_PG_PORT names the port of the local test cluster (default 54330).
"""
import json
import os
import sys
from pathlib import Path

import psycopg

HERE = Path(__file__).parent
ROOT = HERE.parent.parent
sys.path[:0] = [str(ROOT / "sql_runtime" / "src")]
from decode.semantics.store import SemanticStore  # noqa: E402

VIEW = sys.argv[1]
MAPS = ("field_map.json", "field_map_more.json", "field_map_loans.json", "field_map_reference.json", "field_map_deposits.json", "field_map_tf.json")


def main() -> None:
    index = SemanticStore(HERE / "test_store").index()
    datasets = {d["name"]: d for m in SemanticStore(HERE / "test_store").models().values() for d in m["datasets"]}
    dataset = datasets[VIEW]
    table = f"edl.{VIEW.lower()}"
    sources: dict[str, list] = {}
    for name in MAPS:
        views = json.loads((HERE / name).read_text(encoding="utf-8"))["views"]
        for column in (views.get(VIEW) or {}).get("columns", []):
            if column.get("source"):
                sources.setdefault(column["column"], []).append((name[10:-5] or "first", column["source"], column.get("confidence"), (column.get("note") or "")[:170]))
    full = json.loads((ROOT / "api_specs" / "api-docs.json").read_text(encoding="utf-8"))
    definitions = full["definitions"]
    operations = {o["operationId"]: o for p in full["paths"].values() for o in p.values() if isinstance(o, dict) and "operationId" in o}

    def schema_of(node):
        while node and "$ref" in node:
            node = definitions[node["$ref"].split("/")[-1]]
        return node or {}

    def describe(source: str) -> str:
        op, _, path = source.partition(".")
        if op not in operations:
            return ""
        node = schema_of(operations[op]["responses"]["200"].get("schema", {}))
        for part in path.split("."):
            node = schema_of(node).get("properties", {}).get(part.removesuffix("[]"))
            if node is None:
                return ""
            if node.get("type") == "array":
                node = schema_of(node.get("items", node))
        return str(node.get("description", ""))[:200]

    connection = psycopg.connect(f"postgresql://postgres@127.0.0.1:{os.environ.get('EDL_PG_PORT', '54330')}/edl_api")
    pairs = {}
    for model in SemanticStore(HERE / "test_store").models().values():
        for relation in model.get("relationships", []):
            if relation["from"] == VIEW and "code_pair" in json.dumps(relation):
                code, value = relation["from_columns"]
                pairs[value] = code
    total = connection.execute(f"select count(*) from {table}").fetchone()[0]
    published = index.views.get(VIEW)
    print("VIEW", VIEW, "| rows", total, "| key", dataset.get("primary_key"), "| published" if published else "| draft only")
    print("USE WHEN:", dataset.get("description", ""))
    print("JOINS:", [(j.from_view, j.from_columns, j.to_view, j.to_columns) for j in index.joins if not j.fixed and VIEW in (j.from_view, j.to_view)])
    for field in dataset["fields"]:
        name = field["name"]
        filled, distinct = connection.execute(f"select count({name}), count(distinct {name}) from {table}").fetchone()
        top = [f"{str(r[0])[:26]} x{r[1]}" for r in connection.execute(
            f"select {name}::text, count(*) from {table} where {name} is not null group by 1 order by 2 desc limit 4")] if filled else []
        line = f"\n{name} [{field.get('datatype', '')}] label='{field.get('label', '')}' now='{field.get('description', '')[:130]}' | filled {filled}/{total}, distinct {distinct}, top {top}"
        if name in pairs and filled:
            names = connection.execute(
                f"select v.{name}, min(c.dscrptn), count(*) from {table} v left join edl.system_codes_view c on c.code_id::text = v.{pairs[name]}::text"
                f" and c.code_val::text = v.{name}::text and c.lng_code = 1 group by 1 order by 3 desc limit 8").fetchall()
            line += f"\n    CODES via {pairs[name]}: {[(str(a), b, n) for a, b, n in names]}"
        elif name in pairs:
            line += f"\n    CODE PAIR with {pairs[name]} (no value loaded)"
        for who, source, confidence, note in sources.get(name, []):
            line += f"\n    SRC[{who}] {source} ({confidence}) spec: {describe(source)!r} note: {note}"
        print(line)


if __name__ == "__main__":
    main()
