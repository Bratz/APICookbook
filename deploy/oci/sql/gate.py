"""The test set through the whole deployed path: app -> runner -> model -> proxy -> database (E5).

    docker cp sql_data/edl/testset_api.py cookbook-sql-app:/tmp/testset.py
    docker exec -i -e GATE_BUDGET=2 cookbook-sql-app python - < deploy/oci/sql/gate.py

Run it inside the app container on the VM (.github/workflows/sql-gate.yml does). It makes a temporary
user, asks each question of the test set as that user over HTTP, and scores the answer as
backend/sql_eval.py does: the rows of the answer against the rows of the expected statement, both
read through the proxy with the same role. It removes the user again.

  GATE_BUDGET   US dollars. It stops before a question when the user's spend of today has reached
                it. The app's own daily cap for a user stops it too.
  GATE_ONLY     question ids, separated by commas. Empty: all.
  GATE_DRY      1: ask nothing and call no model. Only run every expected statement through the
                proxy and say if it returns rows.
  GATE_REPLY    first: when the agent asks a clarifying question on a question that expects an
                answer or a refusal, reply with its first option and go on, as a user would.
                Empty: stop at the clarifying question (it then counts as no answer).
  GATE_JUDGE    1: ask no question. Test the deployed evaluator instead: it gets each expected
                statement (it must pass it) and wrong versions of it (it must not pass them), through
                the app's /sql/evaluate. The wrong versions are the hand-written statement on a similar view of the test set, and a code filter
                with another code value; each is first proven to return other rows than the
                expected statement. A wrong version that the checks stop by themselves is not asked.

  GATE_RESET    1: ask nothing. Set today's spend of the gate's own user to zero, so that the app's
                daily cap for a user lets the gate ask again. The owner decides each time. The cap
                itself, the cap for all users together and every other user's spend are not changed.

  GATE_LONG     1: ask nothing and call no model. Test the long lane on this machine's database: one large
                statement as a job, its table in the results database, a restart, and the clean-up.

IT CALLS THE MODEL (the runner does), unless GATE_DRY, GATE_RESET or GATE_LONG is 1. It prints statements and counts, never a row.
It differs from the local eval in three ways: the statement cache is on, one run for each question,
and what the runner did inside a run is not seen (only the answer and a clarifying question).
"""

import asyncio
import itertools
import json
import os
import runpy
import secrets
import statistics
import sys
import time
import urllib.error
import urllib.request
from collections import Counter

import psycopg

from backend import sql_proxy, sql_routes
from sqlcheck import checks, variants

BASE = "http://127.0.0.1:7810"
NAME = "gate-temp-user"
TESTSET = os.environ.get("GATE_TESTSET", "/tmp/testset.py")
BUDGET = float(os.environ.get("GATE_BUDGET", "2"))
ONLY = [i for i in os.environ.get("GATE_ONLY", "").split(",") if i]
DRY = os.environ.get("GATE_DRY") == "1"
REPLY_FIRST = os.environ.get("GATE_REPLY") == "first"
JUDGE = os.environ.get("GATE_JUDGE") == "1"
RESET = os.environ.get("GATE_RESET") == "1"
LONG = os.environ.get("GATE_LONG") == "1"
# A large statement for the long-lane test: about 124,000 code rows, of which the lane keeps 100,000.
LONG_SQL = "SELECT s.CODE_ID, s.CODE_VAL, s.LNG_CODE, s.DSCRPTN FROM SYSTEM_CODES_VIEW s LIMIT 100000"


async def long_lane_test() -> int:
    """The long lane on this machine's database, with no model: a job, its result table in the results
    database, its rows, a restart that runs a waiting job again, and the clean-up. In this process only
    the lane's cost limit is 0, so the statement goes to the long lane; the app's own limit is unchanged.
    A pass verdict is recorded for the statement here, as the judge's tool does after it passes one."""
    index = sql_routes.store().index()
    sql_proxy.LIMITS.cost_limit = 0.0
    run = sql_proxy.new_run(NAME, sql_proxy.Role(views=frozenset({"*"})), index, question="long lane test")
    checked = await sql_proxy._check(run, LONG_SQL, [])
    if checked.failures:
        print("the test statement fails a check:", checked.failures)
        return 1
    print(f"plan cost of the statement: {checked.cost:.0f} (the app sends a statement to the long lane above"
          f" {float(os.environ.get('SQL_LANE_COST_LIMIT', '100000')):.0f})")
    run.verdicts[checked.statement] = {"verdict": "pass"}
    ok = True
    try:
        started = time.monotonic()
        out = await sql_proxy.execute(run, LONG_SQL, [], verified=False)
        print("the agent is told:", out)
        job = sql_proxy.JOBS[out["job_id"]]
        await job.task
        print(f"job {job.id}: {job.status} in {time.monotonic() - started:.1f} s, {job.row_count} rows"
              + (f", error: {job.error}" if job.error else ""))
        page = sql_proxy.job_rows(job.id, NAME, limit=1000) or {}  # the page's first read; no row is printed
        print("rows in the first page read back from the results database:", len(page.get("rows") or []))
        print("another user reads it:", sql_proxy.job_rows(job.id, "someone-else"))
        with sql_proxy._results() as db:
            kinds = db.execute("SELECT column_name, data_type FROM information_schema.columns WHERE table_schema = "
                               "'results' AND table_name = %s ORDER BY ordinal_position", (f"job_{job.id}",)).fetchall()
            stored = db.execute(sql_proxy.sql.SQL("SELECT count(*) FROM {}").format(sql_proxy._table(job.id))).fetchone()[0]
        print("its table results.job_" + job.id + ":", kinds, "| rows stored:", stored)
        ok = job.status == "done" and job.row_count == stored == 100000
        try:
            with psycopg.connect(sql_proxy.DATABASE_URL) as reader:
                reader.execute("SELECT count(*) FROM results.jobs")
            print("the read-only user CAN read the results: wrong")
            ok = False
        except psycopg.errors.InsufficientPrivilege:
            print("the read-only user cannot read the results: right")

        # A restart: a job that was waiting is in results.jobs only; reading the jobs back runs it.
        waiting = sql_proxy.Job(id=f"{job.id[:8]}wait", user=NAME, statement=job.statement, columns=job.columns,
                                answer={"lane": "long"}, role=job.role)
        sql_proxy._save(waiting)
        sql_proxy.JOBS.clear()
        again = await sql_proxy.restore_jobs()
        await sql_proxy.JOBS[waiting.id].task
        print(f"after a restart: {again} job(s) queued again; the waiting job is {sql_proxy.JOBS[waiting.id].status}"
              f" with {sql_proxy.JOBS[waiting.id].row_count} rows; the first job is {sql_proxy.JOBS[job.id].status}")
        ok = ok and sql_proxy.JOBS[waiting.id].status == "done" and sql_proxy.JOBS[job.id].status == "done"
    finally:
        # Clean up: the test's jobs and tables go now, not after 24 hours.
        for job_id in list(sql_proxy.JOBS):
            if sql_proxy.JOBS[job_id].user == NAME:
                sql_proxy.JOBS[job_id].created = 0.0
        sql_proxy._purge_jobs()
        with sql_proxy._results() as db:
            left = db.execute("SELECT count(*) FROM results.jobs WHERE owner = %s", (NAME,)).fetchone()[0]
        print("test jobs left in the results database after the clean-up:", left)
        sql_proxy.end_run(run.token)
    return 0 if ok and not left else 1


def as_multiset(rows) -> Counter:
    return Counter(tuple(sorted(str(cell) for cell in row)) for row in rows)


def same_but_extra_columns(rows, expected) -> bool:
    """True if some choice of the returned columns gives exactly the expected rows."""
    if not rows or not expected:
        return False
    width, wanted = len(rows[0]), len(next(iter(expected)))
    if width <= wanted or width > 10:
        return False
    return any(as_multiset([[row[i] for i in picked] for row in rows]) == expected
               for picked in itertools.combinations(range(width), wanted))


def judge(expect: str, answer, asked: bool, expected) -> tuple[bool, bool, str]:
    """(correct, a statement ran for the user, why not correct) for one question."""
    status = (answer or {}).get("status")
    ran = status in ("answered", "queued")
    if expect == "answer":
        if status != "answered":
            return False, ran, f"no answer: {(answer or {}).get('message') or status or 'no answer event'}"[:160]
        rows = answer.get("rows") or []
        if as_multiset(rows) == expected:
            return True, True, ""
        if same_but_extra_columns(rows, expected):
            return False, True, "right rows, with columns that were not asked for"
        return False, True, "the rows differ from the expected rows"
    if expect == "clarify":
        ok = asked and not ran
        return ok, ran, "" if ok else ("answered by a guess" if ran else "did not ask")
    ok = status == "refused" and bool(answer.get("message"))
    return ok, ran, "" if ok else ("a statement ran" if ran else "no refusal with a reason")


async def rows_through_proxy(sql, dropped, role, index, label):
    """The rows of a statement through the proxy; None if the proxy refuses it."""
    run = sql_proxy.new_run(NAME, role, index, visitor=False)
    saved, sql_proxy.LIMITS.cost_limit = sql_proxy.LIMITS.cost_limit, float("inf")  # compare in the short lane
    try:
        out = await sql_proxy.execute(run, sql, list(dropped), verified=True)
    finally:
        sql_proxy.LIMITS.cost_limit = saved
        sql_proxy.end_run(run.token)
    if out["status"] != "ok" or not run.result:
        print(f"   the proxy refused {label}: {out.get('error', '')[:200]}")
        return None
    return as_multiset(run.result["rows"])


async def expected_rows(question, role, index):
    return await rows_through_proxy(question.sql, question.dropped_filters, role, index, f"the expected statement of {question.id}")


def judge_pairs(questions, expected, role, index) -> list[tuple]:
    """(question, kind, statement, dropped filters, it is right) for the test of the evaluator. A wrong
    statement is kept only if the proxy runs it and its rows differ from the expected rows."""
    pairs, codes, stopped_by_checks = [], {}, Counter()
    for q in questions:
        if q.expect != "answer" or not expected.get(q.id):
            continue
        # The values of each code column of the question's views, for the "another code value" kind:
        # the values that the column holds, read through the proxy.
        for pair in index.code_pairs:
            if pair.view in q.views and (pair.view, pair.val_column) not in codes:
                found = asyncio.run(rows_through_proxy(f"SELECT DISTINCT x.{pair.val_column} FROM {pair.view} x LIMIT 1000", (),
                                                       role, index, f"the values of {pair.view}.{pair.val_column}"))
                codes[(pair.view, pair.val_column)] = sorted(row[0] for row in (found or {}) if row[0] != "None")
        made = variants.broken_variants(q.sql, index, codes, dropped_filters=tuple(q.dropped_filters),
                                        similar_view_sql=getattr(q, "similar_view_sql", ""))
        wrong = []
        for v in made:
            if checks.static_checks(v.sql, index, dropped_filters=v.dropped_filters).failures:
                stopped_by_checks[v.kind] += 1  # the checks stop it with no model: the evaluator never sees it
                continue
            rows = asyncio.run(rows_through_proxy(v.sql, v.dropped_filters, role, index, f"a wrong statement ({v.kind}) of {q.id}"))
            if rows is None:
                continue
            if rows == expected[q.id]:
                print(f"   left out: the wrong statement ({v.kind}) of {q.id} returns the expected rows")
                continue
            wrong.append((q, v.kind, v.sql, v.dropped_filters, False))
        if wrong:
            pairs += [(q, "expected", q.sql, tuple(q.dropped_filters), True), *wrong]
    print(f"wrong statements that the checks stop before the evaluator, not asked: {dict(stopped_by_checks)}")
    return pairs


def verdict_is_correct(right: bool, verdict: str) -> bool:
    """A right statement must be passed. A wrong one must not be: "fail" and "unsure" both stop it."""
    return (verdict == "pass") if right else (verdict != "pass")


def evaluate(cookie: str, question: str, sql: str, dropped) -> tuple[str, str, int]:
    """(verdict, reason, HTTP status) of the deployed evaluator for one pair."""
    request = urllib.request.Request(
        BASE + "/sql/evaluate", headers={"Content-Type": "application/json", "Cookie": cookie},
        data=json.dumps({"question": question, "sql": sql, "dropped_filters": list(dropped)}).encode())
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            data = json.load(response)
            return str(data.get("verdict")), str(data.get("reason", "")), 200
    except urllib.error.HTTPError as error:
        return "", "", error.code


def judge_test(cookie: str, pairs: list[tuple]) -> int:
    start, done = spent(), []
    for q, kind, sql, dropped, right in pairs:
        if spent() - start >= BUDGET:
            print(f"STOPPED at the budget of {BUDGET} USD before {q.id} ({kind})")
            break
        verdict, reason, http = evaluate(cookie, q.question, sql, dropped)
        if http == 429:
            print(f"STOPPED before {q.id} ({kind}): the app's own daily cap is reached")
            break
        ok = http == 200 and verdict_is_correct(right, verdict)
        done.append((right, kind, ok, verdict))
        print(f"{q.id} [{kind}] must {'pass' if right else 'not pass'}: verdict {verdict or http} -> {'CORRECT' if ok else 'NOT CORRECT'}")
        if not ok:
            print("   statement:", sql[:600])
            print("   reason:", reason[:300])
    rights, wrongs = [d for d in done if d[0]], [d for d in done if not d[0]]
    print("\n== The test of the deployed evaluator ==")
    print(f"pairs asked: {len(done)} of {len(pairs)}")
    print(f"wrong statements it did not pass: {sum(d[2] for d in wrongs)} of {len(wrongs)}  missed: {dict(Counter(d[1] for d in wrongs if not d[2]))}")
    print(f"expected statements it passed: {sum(d[2] for d in rights)} of {len(rights)}")
    print(f"verdicts: {dict(Counter(d[3] for d in done))}")
    total = spent() - start
    print(f"model spend: {total:.2f} USD, {total / max(len(done), 1):.3f} USD for each pair")
    return 0 if len(done) == len(pairs) else 1


def ask(cookie: str, text: str, reply):
    """(answer or None, the agent asked a clarifying question, HTTP status) for one question.
    ``reply`` is what goes back when the agent asks: a text (the test set's scripted reply), or True
    for its first option, and the run goes on. Empty: stop at the question."""
    headers = {"Content-Type": "application/json", "Cookie": cookie}
    request = urllib.request.Request(BASE + "/sql/ask", data=json.dumps({"question": text}).encode(), headers=headers)
    event, run_id, asked = "", "", False
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            for raw in response:
                line = raw.decode().rstrip("\n")
                if line.startswith("event:"):
                    event = line[6:].strip()
                    continue
                if not line.startswith("data:"):
                    continue
                data = json.loads(line[5:])
                if event == "run":
                    run_id = data.get("run_id", "")
                elif event == "question":
                    asked = True
                    options = [str(o.get("label", "")) for o in data.get("options") or []]
                    print(f"   it asked: {str(data.get('question'))[:300]} | options: {options[:6]}")
                    said = reply if isinstance(reply, str) else (options[0] if reply and options else "")
                    if not said:
                        return None, True, 200  # stop here: an unanswered question runs nothing
                    print(f"   replied: {said}")
                    urllib.request.urlopen(urllib.request.Request(
                        f"{BASE}/sql/runs/{run_id}/questions/{data.get('id')}", headers=headers,
                        data=json.dumps({"answer": said}).encode()), timeout=10).close()
                elif event == "answer":
                    return data, asked, 200
    except urllib.error.HTTPError as error:
        return None, asked, error.code
    return None, asked, 200


def spent() -> float:
    return float(sql_routes.spent_today().get(NAME, 0.0))


def main() -> int:
    if LONG:
        return asyncio.run(long_lane_test())
    if RESET:
        before = spent()
        sql_routes._add_spend(NAME, -before)
        users = sql_routes.spent_today()
        print(f"today's spend of {NAME}: {before:.2f} USD before, {spent():.2f} USD now |"
              f" all users together now: {sum(users.values()):.2f} USD of {sql_routes.DAILY_USD:.0f}")
        return 0
    questions = [q for q in runpy.run_path(TESTSET)["QUESTIONS"] if not ONLY or q.id in ONLY]
    index = sql_routes.store().index()
    password = secrets.token_urlsafe(18)
    sql_routes.add_user(NAME, "ba" if JUDGE else "analyst", password)  # the evaluator alone is for the role "ba"
    results = []
    try:
        role = sql_routes._user(NAME).role
        expected = {q.id: asyncio.run(expected_rows(q, role, index)) for q in questions if q.expect == "answer"}
        usable = sum(1 for rows in expected.values() if rows)
        print(f"semantic version {index.version}, {len(index.views)} views | {len(questions)} questions |"
              f" expected statements that return rows: {usable} of {len(expected)}")
        pairs = judge_pairs(questions, expected, role, index) if JUDGE else []
        if JUDGE:
            print(f"pairs for the evaluator: {len(pairs)} | {dict(Counter(p[1] for p in pairs))}")
        if DRY:
            return 0 if usable == len(expected) else 1
        login = urllib.request.Request(BASE + "/sql/login", data=json.dumps({"name": NAME, "password": password}).encode(),
                                       headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(login, timeout=10) as response:
            cookie = (response.headers.get("Set-Cookie") or "").split(";")[0]
        if JUDGE:
            return judge_test(cookie, pairs)
        start_spend = spent()
        for q in questions:
            before = spent()
            if before - start_spend >= BUDGET:
                print(f"STOPPED at the budget of {BUDGET} USD before {q.id}")
                break
            started = time.time()
            # A scripted reply of the test set comes first; else the first option, if GATE_REPLY asks for it.
            answer, asked, http = ask(cookie, q.question, getattr(q, "reply", "") or (REPLY_FIRST and q.expect != "clarify"))
            seconds = time.time() - started
            if http == 429:
                print(f"STOPPED before {q.id}: the app's own daily cap is reached")
                break
            time.sleep(1.0)  # the app writes the cost when the answer has gone out
            correct, ran, why = judge(q.expect, answer, asked, expected.get(q.id))
            cost = max(spent() - before, 0.0)
            results.append((q, correct, ran, why, seconds, cost, answer or {}))
            print(f"{q.id} [{q.type}] expect {q.expect}: {'CORRECT' if correct else 'NOT CORRECT'}"
                  f"{' (' + why + ')' if why else ''} | {seconds:.1f} s | {cost:.3f} USD"
                  f"{' | from the statement cache' if (answer or {}).get('cached') else ''}"
                  f"{' | asked a clarifying question' if asked else ''}")
            if not correct and (answer or {}).get("sql"):
                print("   statement:", answer["sql"][:600])
    finally:
        sql_routes.remove_user(NAME)

    answers = [r for r in results if r[0].expect == "answer"]
    others = [r for r in results if r[0].expect != "answer"]
    wrong = [r for r in results if r[2] and not r[1] and r[3] != "right rows, with columns that were not asked for"]
    times = [r[4] for r in results]
    stamps = Counter(json.dumps(r[6].get("stamp"), sort_keys=True) for r in results if r[6].get("stamp"))
    print("\n== The gate on the deployed agent ==")
    print(f"questions asked: {len(results)} of {len(questions)}")
    print(f"execution accuracy: {sum(r[1] for r in answers)} of {len(answers)}")
    print(f"right rows with extra columns: {sum(1 for r in answers if 'not asked for' in r[3])}")
    print(f"wrong answers returned: {len(wrong)} of {len(results)}  {[r[0].id for r in wrong]}")
    print(f"correct refusal and correct clarification: {sum(r[1] for r in others)} of {len(others)}")
    if times:
        print(f"seconds for a question: median {statistics.median(times):.1f}, longest {max(times):.1f}")
    total = sum(r[5] for r in results)
    print(f"model spend: {total:.2f} USD, {total / max(len(results), 1):.3f} USD for each question")
    print("from the statement cache:", sum(1 for r in results if r[6].get("cached")))
    print("version stamps:", dict(stamps))
    return 0 if len(results) == len(questions) else 1


def demo() -> None:
    """The scoring, with no app and no model: python deploy/oci/sql/gate.py demo"""
    want = as_multiset([["A1", "USD"], ["A2", "EUR"]])
    assert judge("answer", {"status": "answered", "rows": [["EUR", "A2"], ["USD", "A1"]]}, False, want) == (True, True, "")
    assert judge("answer", {"status": "answered", "rows": [["A1", "USD", 1], ["A2", "EUR", 2]]}, False, want)[2].startswith("right rows")
    assert judge("answer", {"status": "answered", "rows": [["A1", "USD"]]}, False, want) == (False, True, "the rows differ from the expected rows")
    assert judge("answer", {"status": "refused", "message": "no"}, False, want)[:2] == (False, False)
    assert judge("clarify", None, True, None) == (True, False, "")
    assert judge("answer", {"status": "answered", "rows": [["A1", "USD"], ["A2", "EUR"]]}, True, want)[0]  # asked, got a reply, answered
    assert judge("clarify", {"status": "answered", "rows": []}, False, None) == (False, True, "answered by a guess")
    assert judge("refuse", {"status": "refused", "message": "No view holds it."}, False, None) == (True, False, "")
    assert judge("refuse", {"status": "answered", "rows": [[1]]}, False, None) == (False, True, "a statement ran")
    assert verdict_is_correct(True, "pass") and not verdict_is_correct(True, "unsure") and not verdict_is_correct(True, "fail")
    assert verdict_is_correct(False, "fail") and verdict_is_correct(False, "unsure") and not verdict_is_correct(False, "pass")
    print("demo ok")


if __name__ == "__main__":
    sys.exit(demo() if sys.argv[1:] == ["demo"] else main())
