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

IT CALLS THE MODEL (the runner does), unless GATE_DRY is 1. It prints statements and counts, never a row.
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

from backend import sql_proxy, sql_routes

BASE = "http://127.0.0.1:7810"
NAME = "gate-temp-user"
TESTSET = os.environ.get("GATE_TESTSET", "/tmp/testset.py")
BUDGET = float(os.environ.get("GATE_BUDGET", "2"))
ONLY = [i for i in os.environ.get("GATE_ONLY", "").split(",") if i]
DRY = os.environ.get("GATE_DRY") == "1"
REPLY_FIRST = os.environ.get("GATE_REPLY") == "first"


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


async def expected_rows(question, role, index):
    """The rows of the expected statement through the proxy; None if the proxy refuses it."""
    run = sql_proxy.new_run(NAME, role, index, visitor=False)
    saved, sql_proxy.LIMITS.cost_limit = sql_proxy.LIMITS.cost_limit, float("inf")  # compare in the short lane
    try:
        out = await sql_proxy.execute(run, question.sql, list(question.dropped_filters), verified=True)
    finally:
        sql_proxy.LIMITS.cost_limit = saved
        sql_proxy.end_run(run.token)
    if out["status"] != "ok" or not run.result:
        print(f"   the proxy refused the expected statement of {question.id}: {out.get('error', '')[:200]}")
        return None
    return as_multiset(run.result["rows"])


def ask(cookie: str, text: str, reply: bool):
    """(answer or None, the agent asked a clarifying question, HTTP status) for one question.
    With ``reply`` the first option of a clarifying question is sent back and the run goes on."""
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
                    if not (reply and options):
                        return None, True, 200  # stop here: an unanswered question runs nothing
                    print(f"   replied: {options[0]}")
                    urllib.request.urlopen(urllib.request.Request(
                        f"{BASE}/sql/runs/{run_id}/questions/{data.get('id')}", headers=headers,
                        data=json.dumps({"answer": options[0]}).encode()), timeout=10).close()
                elif event == "answer":
                    return data, asked, 200
    except urllib.error.HTTPError as error:
        return None, asked, error.code
    return None, asked, 200


def spent() -> float:
    return float(sql_routes.spent_today().get(NAME, 0.0))


def main() -> int:
    questions = [q for q in runpy.run_path(TESTSET)["QUESTIONS"] if not ONLY or q.id in ONLY]
    index = sql_routes.store().index()
    password = secrets.token_urlsafe(18)
    sql_routes.add_user(NAME, "analyst", password)
    results = []
    try:
        role = sql_routes._user(NAME).role
        expected = {q.id: asyncio.run(expected_rows(q, role, index)) for q in questions if q.expect == "answer"}
        usable = sum(1 for rows in expected.values() if rows)
        print(f"semantic version {index.version}, {len(index.views)} views | {len(questions)} questions |"
              f" expected statements that return rows: {usable} of {len(expected)}")
        if DRY:
            return 0 if usable == len(expected) else 1
        login = urllib.request.Request(BASE + "/sql/login", data=json.dumps({"name": NAME, "password": password}).encode(),
                                       headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(login, timeout=10) as response:
            cookie = (response.headers.get("Set-Cookie") or "").split(";")[0]
        start_spend = spent()
        for q in questions:
            before = spent()
            if before - start_spend >= BUDGET:
                print(f"STOPPED at the budget of {BUDGET} USD before {q.id}")
                break
            started = time.time()
            answer, asked, http = ask(cookie, q.question, REPLY_FIRST and q.expect != "clarify")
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
    print("demo ok")


if __name__ == "__main__":
    sys.exit(demo() if sys.argv[1:] == ["demo"] else main())
