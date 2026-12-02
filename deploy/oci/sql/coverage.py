"""How much of the published store the test questions cover. No model, no rows, no change.

    python coverage.py <data dir> <row counts file> <test set file>...

load_edl.sh runs it inside the app container (mode "coverage"). The row counts file has one
"table|rows" line for each table of the schema edl. Only a view with rows can have a test question,
because an expected statement must return rows; so the measure is taken over the views with rows.
It prints, for each family: the views published, the views with rows, the views that a test
question reads, and the questions. Then two measures, and the views with rows that no question reads.
"""
import runpy
import sys
from collections import defaultdict
from pathlib import Path


def coverage(families: dict[str, str], sources: dict[str, str], rows: dict[str, int],
             questions: list[tuple[str, tuple[str, ...]]]) -> tuple[list[str], list[str], list[str]]:
    """``families``: view -> family; ``sources``: view -> table; ``questions``: (id, views) of the
    questions that expect an answer. The table lines, the two measures, and the views to cover."""
    filled = {v for v in families if rows.get(sources[v], 0) > 0}
    read: dict[str, set[str]] = defaultdict(set)
    for qid, views in questions:
        for view in views:
            if view in families:
                read[view].add(qid)
    table = ["| Family | Views | With rows | Read by a test | Questions |", "|---|---|---|---|---|"]
    for family in sorted(set(families.values())):
        views = [v for v in families if families[v] == family]
        asked = {q for v in views for q in read[v]}
        table.append(f"| {family} | {len(views)} | {sum(v in filled for v in views)} | "
                     f"{sum(bool(read[v]) for v in views)} | {len(asked)} |")
    fams = {families[v] for v in filled}
    covered = {families[v] for v in filled if read[v]}
    measures = [
        f"Families with rows that a test question reads: {len(covered)} of {len(fams)}"
        + (f" ({100 * len(covered) / len(fams):.0f}%)" if fams else ""),
        f"Views with rows that a test question reads: {sum(bool(read[v]) for v in filled)} of {len(filled)}"
        + (f" ({100 * sum(bool(read[v]) for v in filled) / len(filled):.0f}%)" if filled else ""),
    ]
    todo = sorted(f"{families[v]}: {v} ({rows[sources[v]]} rows)" for v in filled if not read[v])
    return table, measures, todo


def main() -> None:
    from decode.semantics.store import SemanticStore

    data_dir, rows_file, *testsets = sys.argv[1:]
    index = SemanticStore(Path(data_dir)).index()
    rows = {}
    for line in Path(rows_file).read_text(encoding="utf-8").splitlines():
        name, _, count = line.partition("|")
        if count.strip().isdigit():
            rows[name.strip()] = int(count)
    questions = []
    for path in testsets:
        for q in runpy.run_path(path)["QUESTIONS"]:
            if q.expect == "answer":
                questions.append((f"{Path(path).stem}:{q.id}", tuple(q.views)))
    table, measures, todo = coverage(
        {v.name: v.family for v in index.views.values()},
        {v.name: v.source.split(".", 1)[-1] for v in index.views.values()},
        rows, questions)
    print(f"published version {index.version}: {len(index.views)} views; test sets: {len(testsets)}, "
          f"questions that expect an answer: {len(questions)}")
    print("\n".join(table))
    print("\n".join(measures))
    print(f"views with rows that no test question reads ({len(todo)}):")
    print("\n".join("  " + t for t in todo))


def _check() -> None:
    families = {"A": "acct", "B": "acct", "C": "loan", "D": "loan", "E": "fx"}
    sources = {v: v.lower() for v in families}
    rows = {"a": 5, "b": 0, "c": 3, "d": 2}  # E has no rows: it is left out of both measures
    table, measures, todo = coverage(families, sources, rows, [("q1", ("A",)), ("q2", ("A", "X"))])
    assert measures[0].startswith("Families with rows that a test question reads: 1 of 2"), measures
    assert measures[1].startswith("Views with rows that a test question reads: 1 of 3"), measures
    assert todo == ["loan: C (3 rows)", "loan: D (2 rows)"], todo
    assert "| acct | 2 | 1 | 1 | 2 |" in table and "| fx | 1 | 0 | 0 | 0 |" in table, table


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        _check()
        print("OK")
    else:
        main()
