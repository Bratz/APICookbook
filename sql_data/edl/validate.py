"""Local only. Load the invented test rows and check the local test set against the published index
and the database, with no model.

    python sql_data/edl/validate.py
    python sql_data/edl/validate.py api    (the test set on the rows loaded from the demo bank)
    python sql_data/edl/validate.py new    (the questions on the views loaded later, most of them drafts)
    python sql_data/edl/validate.py lc     (the questions on limits and collateral; with EDL_STORE_DIR)

EDL_STORE_DIR names another store, such as a copy where the views of the questions are published.

"new" publishes the views of the questions in a temporary copy of the store, so the real store
stays as it is. EDL_PG_PORT names the port of the local test cluster (default 54330).

For every question that expects an answer: the expected SQL must pass checks 1 to 10, read exactly
the expected views, and return at least one row. It prints one line for each problem and ends with
"OK" only when there is none.

It also checks the wrong statements that the eval gives to the agent's evaluator (the "broken
variants" of sqlcheck/variants.py, and the hand-written statement on a similar view): each must
pass the static checks, and must return other rows than the expected SQL. A wrong statement that
returns the same rows would count against the evaluator for being right.
"""
import importlib.util
import os
import re
import shutil
import sys
import tempfile
from collections import Counter
from pathlib import Path

import psycopg

HERE = Path(__file__).parent
sys.path[:0] = ["sql_runtime/src", "sql_runtime"]
from decode.semantics.store import SemanticStore  # noqa: E402
from sqlcheck import checks, variants  # noqa: E402

PORT = os.environ.get("EDL_PG_PORT", "54330")
ADMIN = f"postgresql://postgres@127.0.0.1:{PORT}/postgres"
READER = f"postgresql://edl_reader:reader@127.0.0.1:{PORT}/postgres"
# "python sql_data/edl/validate.py api": the E3 test set on the rows loaded from the demo bank.
NEW = sys.argv[1:] == ["new"]
LC = sys.argv[1:] == ["lc"]
FILE = sys.argv[2] if sys.argv[1:2] == ["file"] and len(sys.argv) == 3 else ""  # "file <path>": any test set on the API rows
API = sys.argv[1:] == ["api"] or NEW or LC or bool(FILE)
if API:
    ADMIN, READER = ADMIN.rsplit("/", 1)[0] + "/edl_api", READER.rsplit("/", 1)[0] + "/edl_api"
TESTSET = "testset_lc.py" if LC else "testset_new.py" if NEW else "testset_api.py" if API else "testset.py"


def load_testset():
    spec = importlib.util.spec_from_file_location("local_testset", FILE or HERE / TESTSET)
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
    store = SemanticStore(Path(os.environ.get("EDL_STORE_DIR", HERE / "test_store")))
    if NEW:  # what the index would be if the views of the questions were published
        copy = Path(tempfile.mkdtemp()) / "store"
        shutil.copytree(HERE / "test_store", copy)
        store = SemanticStore(copy)
        wanted = {view for q in testset.QUESTIONS for view in q.views}
        wanted |= {view for q in testset.QUESTIONS for view in re.findall(r"\b\w+_VIEW\b", q.similar_view_sql)}
        drafts = sorted(wanted - set(store.index().views))
        store.publish(add=set(drafts))
        print("published in a temporary copy only:", ", ".join(drafts))
    index = store.index()
    ids = [q.id for q in testset.QUESTIONS]
    if len(ids) != len(set(ids)):
        problems.append("question ids repeat")
    kinds: Counter = Counter()
    with psycopg.connect(READER, autocommit=True) as connection:

        def query(sql, params):
            return connection.execute(sql, params or None).fetchall()

        def rows_of(sql, dropped):
            """The rows of a statement as the eval compares them: in any order. None when it cannot run."""
            report = checks.static_checks(sql, index, dropped_filters=dropped)
            if report.failures:
                return None
            try:
                return sorted(map(repr, query(checks.rebuild(report, index, max_rows=1000), [])))
            except psycopg.Error:
                return None

        # Every code value of each code column pair, as text. backend/sql_eval.py reads them with no
        # cast, which fails on this schema: some code columns are text, and the code values are numbers.
        codes = {
            (pair.view, pair.val_column): sorted(str(row[0]) for row in query(
                f"SELECT DISTINCT c.code_val FROM {index.views[index.codes_view].source} c WHERE c.code_id::text IN "
                f"(SELECT v.{pair.code_column}::text FROM {index.views[pair.view].source} v)", None))
            for pair in index.code_pairs
        }

        for q in testset.QUESTIONS:
            if q.expect != "answer":
                if q.sql:
                    problems.append(f"{q.id}: a question that expects no answer must have no SQL")
                continue
            if not q.sql:
                problems.append(f"{q.id}: a draft with no expected SQL yet")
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
                continue
            right = rows_of(q.sql, q.dropped_filters)
            made = variants.broken_variants(q.sql, index, codes, dropped_filters=tuple(q.dropped_filters),
                                            similar_view_sql=getattr(q, "similar_view_sql", ""))
            for v in made:
                wrong = rows_of(v.sql, v.dropped_filters)
                if v.kind == variants.SIMILAR_VIEW and wrong is None:
                    problems.append(f"{q.id}: the statement on a similar view does not pass the checks or does not run")
                elif wrong == right and v.kind == variants.SIMILAR_COLUMN:
                    # The two columns hold the same values on these rows: the eval leaves it out.
                    print(f"  {q.id}: left out: the similar column returns the same rows on this data")
                elif wrong == right:
                    problems.append(f"{q.id}: the wrong statement ({v.kind}) returns the same rows as the expected SQL")
                else:
                    kinds[v.kind] += 1
            print(f"  {q.id}: {len(rows)} row(s), plan cost {cost}, wrong statements: {', '.join(v.kind for v in made) or 'none'}")
    print("tables with rows:", len(filled), "| questions:", len(testset.QUESTIONS),
          "| expecting an answer:", sum(q.expect == "answer" for q in testset.QUESTIONS))
    print("wrong statements for the evaluator, proven to differ:", dict(kinds) or "none")
    for line in problems:
        print("PROBLEM", line)
    print("OK" if not problems else f"{len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
