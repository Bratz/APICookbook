"""Local only. Makes a sheet of about 20 answers for a person to score by hand, and compares it with the eval.

    python sql_data/edl/hand_score.py           # writes hand_score/sheet.csv and hand_score/key.json
    python sql_data/edl/hand_score.py compare   # after the sheet is filled: where the person and the eval differ

The sheet has the question, a statement and its rows. The person writes "right" or "wrong" in the
column "your verdict". The eval's own verdict (the rows equal the rows of the expected statement) is
kept apart, in key.json, so that it cannot steer the person.

The statements: every statement the real model wrote for the first test set in the saved local
eval runs (eval_api/, 18 of them), and four wrong statements of the test of the evaluator. No model
is called. EDL_PG_PORT names the port of the local test cluster (default 54330).
"""
import csv
import glob
import importlib.util
import json
import os
import random
import sys
from pathlib import Path

import psycopg

HERE = Path(__file__).parent
sys.path[:0] = ["sql_runtime/src", "sql_runtime", "."]
from backend.sql_eval import as_multiset  # noqa: E402  the eval's own comparison of two answers
from decode.semantics.store import SemanticStore  # noqa: E402
from sqlcheck import checks  # noqa: E402

OUT = HERE / "hand_score"
READER = f"postgresql://edl_reader:reader@127.0.0.1:{os.environ.get('EDL_PG_PORT', '54330')}/edl_api"
SHOWN = 10  # rows of an answer that the sheet shows
WRONG = ("a01", "a11", "a14")  # their hand-written statement on a similar view goes into the sheet


def make() -> None:
    spec = importlib.util.spec_from_file_location("local_testset", HERE / "testset_api.py")
    testset = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(testset)
    questions = {q.id: q for q in testset.QUESTIONS}
    index = SemanticStore(HERE / "test_store").index()
    picked: dict[tuple[str, str], str] = {}  # (question id, statement) -> where it comes from
    for file in sorted(glob.glob(str(HERE / "eval_api" / "*.json"))):
        data = json.loads(Path(file).read_text(encoding="utf-8"))
        if data.get("dry_run") or Path(file).name.startswith("latest"):
            continue
        for run in data.get("runs", []):
            if run.get("sql") and run.get("status") == "answered":
                picked.setdefault((run["id"], " ".join(run["sql"].split())), "written by the agent")
    for qid in WRONG:
        picked[(qid, questions[qid].similar_view_sql)] = "wrong on purpose: a similar view"
    picked[("a04", questions["a04"].sql.replace("= 1 ", "= 2 "))] = "wrong on purpose: another code value"
    items = sorted(picked.items())
    random.Random(20261130).shuffle(items)  # a fixed order that does not show which are which
    OUT.mkdir(exist_ok=True)
    key, lines = {}, []
    with psycopg.connect(READER, autocommit=True) as connection:

        def rows_of(sql: str):
            report = checks.static_checks(sql, index)
            assert not report.failures, (sql, report.failures)
            return connection.execute(checks.rebuild(report, index, max_rows=1000)).fetchall()

        for number, ((qid, sql), origin) in enumerate(items, start=1):
            rows, expected = rows_of(sql), rows_of(questions[qid].sql)
            # As the eval does it: the rows in any order, and the cells of a row in any order, as text.
            same = as_multiset([list(r) for r in rows]) == as_multiset([list(r) for r in expected])
            key[str(number)] = {"question": qid, "eval": "right" if same else "wrong", "origin": origin}
            shown = "\n".join(" | ".join("" if v is None else str(v) for v in row) for row in rows[:SHOWN])
            more = f"\n... {len(rows) - SHOWN} more rows" if len(rows) > SHOWN else ""
            lines.append([number, questions[qid].question, sql, len(rows), shown + more, "", ""])
    with (OUT / "sheet.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["number", "question", "statement", "rows in the answer", f"first {SHOWN} rows", "your verdict (right / wrong)", "your note"])
        writer.writerows(lines)
    (OUT / "key.json").write_text(json.dumps(key, indent=1), encoding="utf-8", newline="\n")
    print(f"{len(lines)} statements in {OUT / 'sheet.csv'}; the eval says right for {sum(k['eval'] == 'right' for k in key.values())}")


def compare() -> None:
    key = json.loads((OUT / "key.json").read_text(encoding="utf-8"))
    with (OUT / "sheet.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.reader(handle))[1:]
    scored = [(r[0], r[5].strip().lower(), r[6]) for r in rows if r[5].strip().lower() in ("right", "wrong")]
    differ = [(n, v, note) for n, v, note in scored if key[n]["eval"] != v]
    print(f"scored by hand: {len(scored)} of {len(rows)} | the person and the eval agree on {len(scored) - len(differ)}")
    for n, verdict, note in differ:
        print(f"  {n} ({key[n]['question']}, {key[n]['origin']}): the person says {verdict}, the eval says {key[n]['eval']}. {note}")


if __name__ == "__main__":
    compare() if sys.argv[1:] == ["compare"] else make()
