"""Local only. Load the invented test rows and check the local test set against the published index
and the database, with no model.

    python sql_data/edl/validate.py
    python sql_data/edl/validate.py api    (the test set on the rows loaded from the demo bank)
    python sql_data/edl/validate.py new    (the questions on the views loaded later, most of them drafts)

"new" publishes the views of the questions in a temporary copy of the store, so the real store
stays as it is. EDL_PG_PORT names the port of the local test cluster (default 54330).

For every question that expects an answer: the expected SQL must pass checks 1 to 10, read exactly
the expected views, and return at least one row. It prints one line for each problem and ends with
"OK" only when there is none.
"""
import importlib.util
import os
import shutil
import sys
import tempfile
from pathlib import Path

import psycopg

HERE = Path(__file__).parent
sys.path[:0] = ["sql_runtime/src", "sql_runtime"]
from decode.semantics.store import SemanticStore  # noqa: E402
from sqlcheck import checks  # noqa: E402

PORT = os.environ.get("EDL_PG_PORT", "54330")
ADMIN = f"postgresql://postgres@127.0.0.1:{PORT}/postgres"
READER = f"postgresql://edl_reader:reader@127.0.0.1:{PORT}/postgres"
# "python sql_data/edl/validate.py api": the E3 test set on the rows loaded from the demo bank.
NEW = sys.argv[1:] == ["new"]
API = sys.argv[1:] == ["api"] or NEW
if API:
    ADMIN, READER = ADMIN.rsplit("/", 1)[0] + "/edl_api", READER.rsplit("/", 1)[0] + "/edl_api"
TESTSET = "testset_new.py" if NEW else "testset_api.py" if API else "testset.py"


def load_testset():
    spec = importlib.util.spec_from_file_location("local_testset", HERE / TESTSET)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> int:
    problems = []
    with psycopg.connect(ADMIN, autocommit=True) as connection:
        try:
            if not API:  # the API rows are loaded by load_edl.py
                connection.execute((HERE / "test_data.sql").read_text(encoding="utf-8"))
            connection.execute("ANALYZE")
        except psycopg.Error as exc:
            print("test_data.sql does not load:", str(exc).strip().splitlines()[0])
            return 1
        connection.execute("GRANT SELECT ON ALL TABLES IN SCHEMA edl TO edl_reader")
        filled = connection.execute(
            "SELECT relname, n_live_tup FROM pg_stat_user_tables WHERE schemaname = 'edl' AND n_live_tup > 0 ORDER BY 1"
        ).fetchall()
    testset = load_testset()
    store = SemanticStore(HERE / "test_store")
    if NEW:  # what the index would be if the views of the questions were published
        copy = Path(tempfile.mkdtemp()) / "store"
        shutil.copytree(HERE / "test_store", copy)
        store = SemanticStore(copy)
        wanted = {view for q in testset.QUESTIONS for view in q.views}
        drafts = sorted(wanted - set(store.index().views))
        store.publish(add=set(drafts))
        print("published in a temporary copy only:", ", ".join(drafts))
    index = store.index()
    ids = [q.id for q in testset.QUESTIONS]
    if len(ids) != len(set(ids)):
        problems.append("question ids repeat")
    with psycopg.connect(READER, autocommit=True) as connection:

        def query(sql, params):
            return connection.execute(sql, params or None).fetchall()

        for q in testset.QUESTIONS:
            if q.expect != "answer":
                if q.sql:
                    problems.append(f"{q.id}: a question that expects no answer must have no SQL")
                continue
            report = checks.static_checks(q.sql, index, dropped_filters=q.dropped_filters)
            if report.failures:
                problems.append(f"{q.id}: static checks fail: " + "; ".join(f"{f.check}: {f.message}" for f in report.failures))
                continue
            if set(report.views) != set(q.views):
                problems.append(f"{q.id}: the SQL reads {sorted(report.views)}, but views says {sorted(q.views)}")
            try:
                cost, failures = checks.database_checks(report, index, query, max_rows=1000)
            except psycopg.Error as exc:
                problems.append(f"{q.id}: the database refuses it: {str(exc).strip().splitlines()[0]}")
                continue
            if failures:
                problems.append(f"{q.id}: database checks fail: " + "; ".join(f"{f.check}: {f.message}" for f in failures))
                continue
            rows = query(checks.rebuild(report, index, max_rows=1000), [])
            if not rows:
                problems.append(f"{q.id}: the expected SQL returns no rows on the test data")
            else:
                print(f"  {q.id}: {len(rows)} row(s), plan cost {cost}")
    print("tables with rows:", len(filled), "| questions:", len(testset.QUESTIONS),
          "| expecting an answer:", sum(q.expect == "answer" for q in testset.QUESTIONS))
    for line in problems:
        print("PROBLEM", line)
    print("OK" if not problems else f"{len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
