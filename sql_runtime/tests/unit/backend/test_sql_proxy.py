"""The SQL agent's database proxy: it checks every statement itself, returns no rows to the agent,
enforces the role's scope and masking, and runs long statements through the queue.

Needs the SQL agent's packages (sql_runtime) and a PostgreSQL; skipped where they are missing.
"""

import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]  # the repository root, where backend/ is
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

pytest.importorskip("sqlglot")
pytest.importorskip("psycopg")
pytest.importorskip("openpyxl")

from backend import sql_proxy  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

GOOD = (
    "SELECT a.ACCT_NO, c.FULL_NAME FROM ACCT_MASTER_V a "
    "JOIN CUST_MASTER_V c ON a.INST_ID = c.INST_ID AND a.CUST_ID = c.CUST_ID "
    "WHERE a.ACCT_STATUS_VAL <> 'C' AND a.INST_ID = 'B01' ORDER BY a.ACCT_NO LIMIT 50"
)
ANALYST = sql_proxy.Role(views=frozenset({"*"}), pii=False)
OFFICER = sql_proxy.Role(views=frozenset({"*"}), pii=True)
TELLER = sql_proxy.Role(views=frozenset({"ACCT_MASTER_V", "SYS_CODES_V"}), pii=False)


@pytest.fixture
def database(database_url):
    return database_url


@pytest.fixture
def proxy(reader_url, database_url, index, tmp_path, monkeypatch):
    from fixtures.sample_schema import pg

    monkeypatch.setattr(sql_proxy, "DATABASE_URL", reader_url)
    monkeypatch.setattr(sql_proxy, "RESULTS_URL", pg.results_url(database_url))
    import psycopg

    from fixtures.sample_schema import sample

    with psycopg.connect(database_url, autocommit=True) as admin:  # every test starts with an empty results database
        admin.execute("DROP SCHEMA IF EXISTS results CASCADE")
        admin.execute(sample.RESULTS_SQL)
    monkeypatch.setattr(sql_proxy, "DATA_DIR", tmp_path)
    monkeypatch.setattr(sql_proxy, "LIMITS", sql_proxy.Limits())
    sql_proxy.RUNS.clear(), sql_proxy.JOBS.clear(), sql_proxy._ROWS_TODAY.clear()
    with TestClient(sql_proxy.proxy_app) as client:
        yield client


def start(index, role=ANALYST, user="ana", **kwargs):
    return sql_proxy.new_run(user, role, index, **kwargs)


def passed(client, run, sql=GOOD, **extra):
    """Record a pass verdict for ``sql``, as the evaluator's tool code does."""
    return client.post(
        f"/r/{run.token}/verdict", json={"sql": sql, "verdict": "pass", "reason": "ok", **extra}
    ).json()


def test_a_dead_or_unknown_token_gets_404(proxy, index):
    assert proxy.get("/r/nope/index").status_code == 404
    run = start(index)
    sql_proxy.end_run(run.token)
    assert proxy.post(f"/r/{run.token}/run", json={"sql": GOOD}).status_code == 404


def test_run_refuses_a_statement_with_no_pass_verdict(proxy, index):
    run = start(index)
    out = proxy.post(f"/r/{run.token}/run", json={"sql": GOOD}).json()
    assert (
        out["status"] == "refused"
        and out["failed_checks"] == ["not_verified"]
        and run.result is None
    )
    # a fail or unsure verdict does not unlock it either
    proxy.post(f"/r/{run.token}/verdict", json={"sql": GOOD, "verdict": "unsure", "reason": "?"})
    assert proxy.post(f"/r/{run.token}/run", json={"sql": GOOD}).json()["status"] == "refused"


def test_a_verified_statement_runs_and_the_agent_gets_no_rows(proxy, index):
    run = start(index)
    assert passed(proxy, run)["verdict"] == "pass"
    out = proxy.post(f"/r/{run.token}/run", json={"sql": GOOD}).json()
    assert out == {
        "status": "ok",
        "row_count": 6,
        "error": "",
        "lane": "short",
    }  # nothing else: no rows
    assert "Mara" not in str(out)
    # the rows wait for the user's browser, with the personal data column masked for this role
    assert run.result["columns"] == ["ACCT_NO", "FULL_NAME"] and run.result["masked"] == [
        "FULL_NAME"
    ]
    assert run.result["rows"][0] == ["A1001", "***"]
    assert run.result["views"] == ["ACCT_MASTER_V", "CUST_MASTER_V"]
    assert "edl_demo.acct_master_v" in run.result["sql"]
    assert run.result["empty"] == []  # both columns have values


def test_a_column_with_no_value_in_any_row_is_named_for_the_user():
    rows = [(1, None, "x"), (2, None, None)]
    assert sql_proxy.empty_columns(["ID", "AVAILABLE", "NOTE"], rows) == ["AVAILABLE"]
    assert sql_proxy.empty_columns(["ID"], []) == []  # no rows: "No rows." says it already


def test_an_empty_answer_names_the_value_the_data_does_not_hold(proxy, index):
    run = start(index)
    nowhere = GOOD.replace("'B01'", "'Z99'")
    passed(proxy, run, nowhere)
    assert proxy.post(f"/r/{run.token}/run", json={"sql": nowhere}).json()["row_count"] == 0
    [absent] = run.result["absent"]
    assert absent["column"] == "INST_ID" and absent["value"] == "Z99" and "B01" in absent["held"]
    # an answer with rows looks nothing up
    run = start(index)
    passed(proxy, run)
    proxy.post(f"/r/{run.token}/run", json={"sql": GOOD})
    assert run.result["absent"] == []


def test_a_role_that_may_see_personal_data_gets_it(proxy, index):
    run = start(index, role=OFFICER)
    passed(proxy, run)
    proxy.post(f"/r/{run.token}/run", json={"sql": GOOD})
    assert run.result["rows"][0] == ["A1001", "Mara Ellison"] and run.result["masked"] == []


def test_the_proxy_does_not_take_the_agents_word_for_a_pass(proxy, index):
    run = start(index)
    for bad, check in [
        ("DELETE FROM ACCT_MASTER_V", "read_only"),
        (GOOD.replace("a.INST_ID = c.INST_ID AND ", ""), "key_complete"),
        (GOOD.replace("a.ACCT_STATUS_VAL <> 'C' AND ", ""), "default_filter"),
        (GOOD.replace("a.INST_ID = 'B01'", "a.ACCT_STATUS_VAL = 'ZZ'"), "codes_valid"),
    ]:
        entry = passed(proxy, run, bad)
        assert entry["verdict"] == "fail" and check in entry["failed_checks"], bad
        out = proxy.post(f"/r/{run.token}/run", json={"sql": bad}).json()
        assert out["status"] == "refused" and check in out["failed_checks"]
    assert run.verdicts == {} and run.result is None


def test_a_view_outside_the_role_is_refused_by_scope(proxy, index):
    run = start(index, role=TELLER)
    assert sorted(proxy.get(f"/r/{run.token}/index").json()["views"]) == [
        "ACCT_MASTER_V",
        "SYS_CODES_V",
    ]
    out = proxy.post(f"/r/{run.token}/check", json={"sql": GOOD}).json()
    assert not out["ok"] and {"names_exist", "scope"} <= {f["check"] for f in out["failures"]}
    assert passed(proxy, run)["verdict"] == "fail"
    assert proxy.post(f"/r/{run.token}/run", json={"sql": GOOD}).json()["status"] == "refused"


def test_a_condition_on_personal_data_is_refused_unless_the_role_may_see_it(proxy, index):
    sql = "SELECT COUNT(*) AS n FROM CUST_MASTER_V c WHERE c.FULL_NAME = 'Mara Ellison'"
    run = start(index)  # ANALYST: may not see personal data
    out = proxy.post(f"/r/{run.token}/check", json={"sql": sql}).json()
    assert not out["ok"] and [f["check"] for f in out["failures"]] == ["personal_data"]
    assert "CUST_MASTER_V.FULL_NAME" in out["failures"][0]["message"]
    assert passed(proxy, run, sql)["verdict"] == "fail"  # the judge's pass cannot overrule it
    assert proxy.post(f"/r/{run.token}/run", json={"sql": sql}).json()["status"] == "refused"
    officer = start(index, role=OFFICER)
    assert proxy.post(f"/r/{officer.token}/check", json={"sql": sql}).json()["ok"]
    # showing it stays allowed, masked: the GOOD statement shows FULL_NAME
    assert proxy.post(f"/r/{run.token}/check", json={"sql": GOOD}).json()["ok"]


def test_check_names_the_failed_checks_and_the_lane(proxy, index):
    run = start(index)
    out = proxy.post(f"/r/{run.token}/check", json={"sql": GOOD}).json()
    assert (
        out["ok"]
        and out["lane"] == "short"
        and out["cost"] > 0
        and out["views"] == ["ACCT_MASTER_V", "CUST_MASTER_V"]
    )
    out = proxy.post(f"/r/{run.token}/check", json={"sql": GOOD.replace("LIMIT 50", "LIMIT 900000")}).json()
    assert [f["check"] for f in out["failures"]] == ["row_limit"]
    assert [entry["step"] for entry in run.checks_log] == ["check", "check"]


def test_a_dropped_default_filter_must_be_declared(proxy, index):
    run = start(index)
    closed = "SELECT a.ACCT_NO FROM ACCT_MASTER_V a WHERE a.ACCT_STATUS_VAL = 'C' ORDER BY a.ACCT_NO LIMIT 20"
    assert passed(proxy, run, closed)["verdict"] == "fail"
    assert passed(proxy, run, closed, dropped_filters=["ACCT_MASTER_V"])["verdict"] == "pass"
    out = proxy.post(
        f"/r/{run.token}/run", json={"sql": closed, "dropped_filters": ["ACCT_MASTER_V"]}
    ).json()
    assert out["status"] == "ok" and out["row_count"] == 3


def test_a_result_over_the_short_lanes_cap_goes_to_the_long_lane_whole(proxy, index, monkeypatch):
    monkeypatch.setattr(sql_proxy.LIMITS, "short_rows", 3)
    run = start(index)
    passed(proxy, run)
    out = proxy.post(f"/r/{run.token}/run", json={"sql": GOOD}).json()
    assert out["status"] == "queued" and out["lane"] == "long" and run.result is None
    for _ in range(100):
        status = sql_proxy.job_status(out["job_id"], "ana")
        if status["status"] in ("done", "failed"):
            break
        time.sleep(0.1)
        proxy.get(f"/r/{run.token}/index")  # lets the proxy's event loop run the job
    assert status["status"] == "done" and status["row_count"] == 6  # all of them, not 3
    monkeypatch.setattr(sql_proxy.LIMITS, "short_rows", 6)  # exactly the cap stays on the short lane
    again = start(index)
    passed(proxy, again)
    assert proxy.post(f"/r/{again.token}/run", json={"sql": GOOD}).json()["row_count"] == 6
    assert again.result["sql"].endswith("LIMIT 6")


def test_the_daily_row_cap_stops_a_user(proxy, index, monkeypatch):
    monkeypatch.setattr(sql_proxy.LIMITS, "daily_rows_per_user", 5)
    run = start(index)
    passed(proxy, run)
    assert proxy.post(f"/r/{run.token}/run", json={"sql": GOOD}).json()["status"] == "ok"
    again = start(index)
    passed(proxy, again)
    out = proxy.post(f"/r/{again.token}/run", json={"sql": GOOD}).json()
    assert out["status"] == "refused" and out["failed_checks"] == ["daily_row_cap"]
    other = start(index, user="ben")  # another user has their own cap
    passed(proxy, other)
    assert proxy.post(f"/r/{other.token}/run", json={"sql": GOOD}).json()["status"] == "ok"


def test_code_lookup_reads_only_the_codes_of_that_column(proxy, index):
    run = start(index)
    out = proxy.get(
        f"/r/{run.token}/codes", params={"view": "ACCT_MASTER_V", "column": "ACCT_STATUS_VAL"}
    ).json()
    assert out["codes"] == [
        {"value": "A", "description": "Active"},
        {"value": "C", "description": "Closed"},
        {"value": "D", "description": "Dormant"},
    ]  # one language, one code id
    out = proxy.get(
        f"/r/{run.token}/codes",
        params={"view": "ACCT_MASTER_V", "column": "ACCT_STATUS_VAL", "q": "dorm"},
    )
    assert out.json()["codes"] == [{"value": "D", "description": "Dormant"}]
    # not a code column, and a search text that tries to be SQL
    assert (
        proxy.get(
            f"/r/{run.token}/codes", params={"view": "ACCT_MASTER_V", "column": "CURRENCY"}
        ).status_code
        == 404
    )
    out = proxy.get(
        f"/r/{run.token}/codes",
        params={"view": "ACCT_MASTER_V", "column": "ACCT_STATUS_VAL", "q": "' OR 1=1 --"},
    )
    assert out.json()["codes"] == []


def test_one_code_value_can_be_asked_for_when_the_list_is_cut(proxy, index, monkeypatch):
    monkeypatch.setattr(sql_proxy.LIMITS, "code_rows", 1)  # a long list: only its first value is returned
    run, column = start(index), {"view": "ACCT_MASTER_V", "column": "ACCT_STATUS_VAL"}
    cut = proxy.get(f"/r/{run.token}/codes", params=column).json()
    assert cut["codes"] == [{"value": "A", "description": "Active"}] and cut["more"] is True
    out = proxy.get(f"/r/{run.token}/codes", params={**column, "value": "D"}).json()
    assert out["codes"] == [{"value": "D", "description": "Dormant"}] and out["more"] is False
    # an exact value, never a pattern or SQL text
    for value in ("%", "d", "D' OR '1'='1"):
        assert proxy.get(f"/r/{run.token}/codes", params={**column, "value": value}).json()["codes"] == []


def test_a_costly_statement_goes_through_the_queue(proxy, index, monkeypatch):
    monkeypatch.setattr(sql_proxy.LIMITS, "cost_limit", 0.0)  # every statement is "long"
    run = start(index)
    passed(proxy, run)
    out = proxy.post(f"/r/{run.token}/run", json={"sql": GOOD}).json()
    assert out["status"] == "queued" and out["lane"] == "long" and run.result is None
    job_id = out["job_id"]
    for _ in range(100):
        status = sql_proxy.job_status(job_id, "ana")
        if status["status"] in ("done", "failed"):
            break
        time.sleep(0.1)
        proxy.get(f"/r/{run.token}/index")  # lets the proxy's event loop run the job
    assert status["status"] == "done" and status["row_count"] == 6 and status["lane"] == "long"
    assert sql_proxy.job_status(job_id, "ben") is None  # another user cannot see the job
    page = sql_proxy.job_rows(job_id, "ana")
    assert page["rows"][0] == ["A1001", "***"] and page["columns"] == ["ACCT_NO", "FULL_NAME"]
    tables = result_tables()  # one table for the job, beside the list of jobs, in the results database
    assert tables == ["jobs", f"job_{job_id}"]
    with sql_proxy._results() as db:  # the masked column is text; the rows are numbered
        kinds = dict(db.execute("SELECT column_name, data_type FROM information_schema.columns "
                                "WHERE table_schema = 'results' AND table_name = %s", (f"job_{job_id}",)).fetchall())
    assert kinds == {"row_no": "bigint", "ACCT_NO": "character varying", "FULL_NAME": "text"}
    assert sql_proxy.cancel_job(job_id, "ana") is False  # it is finished


def test_jobs_survive_a_restart_of_the_app(proxy, index, monkeypatch):
    """A finished job stays readable, and a queued job runs, after the app starts again."""
    monkeypatch.setattr(sql_proxy.LIMITS, "cost_limit", 0.0)  # every statement is "long"
    run = start(index)
    passed(proxy, run)
    done_id = proxy.post(f"/r/{run.token}/run", json={"sql": GOOD}).json()["job_id"]
    wait_for(proxy, run, done_id)
    # A job that was waiting when the app stopped: only its record is left.
    queued = sql_proxy.Job(id="waiting", user="ana", statement=sql_proxy.JOBS[done_id].statement,
                           columns=sql_proxy.JOBS[done_id].columns, answer={"lane": "long"}, role=ANALYST)
    sql_proxy._save(queued)

    sql_proxy.JOBS.clear()  # the restart: nothing is left in memory
    assert proxy.portal.call(sql_proxy.restore_jobs) == 1  # the waiting job is queued again
    assert sql_proxy.job_status(done_id, "ana")["status"] == "done"
    assert sql_proxy.job_rows(done_id, "ana")["rows"][0] == ["A1001", "***"]  # masked as for the user's role
    assert wait_for(proxy, run, "waiting")["row_count"] == 6
    assert sql_proxy.job_rows("waiting", "ana")["rows"][0] == ["A1001", "***"]
    assert sql_proxy.job_status("waiting", "ben") is None  # still only for its owner


def test_the_users_jobs_are_listed_and_a_running_statement_is_not_queued_twice(proxy, index, monkeypatch):
    monkeypatch.setattr(sql_proxy.LIMITS, "cost_limit", 0.0)  # every statement is "long"
    run = start(index, question="Which accounts are open?")
    passed(proxy, run)
    first = proxy.post(f"/r/{run.token}/run", json={"sql": GOOD}).json()["job_id"]
    wait_for(proxy, run, first)
    # While a job of the same user runs the same statement, asking again gives back that job.
    busy = sql_proxy.Job(id="busy", user="ana", statement=sql_proxy.JOBS[first].statement, columns=[],
                         answer={}, status="running", created=time.time() - 60)
    sql_proxy.JOBS["busy"] = busy
    assert proxy.post(f"/r/{run.token}/run", json={"sql": GOOD}).json()["job_id"] == "busy"
    del sql_proxy.JOBS["busy"]
    listed = sql_proxy.list_jobs("ana")
    assert [j["id"] for j in listed] == [first] and listed[0]["question"] == "Which accounts are open?"
    assert listed[0]["status"] == "done" and listed[0]["row_count"] == 6
    assert "statement" not in listed[0] and "rows" not in listed[0]  # a list, not the results
    assert sql_proxy.list_jobs("ben") == []  # only the owner's jobs
    third = proxy.post(f"/r/{run.token}/run", json={"sql": GOOD}).json()["job_id"]
    assert third != first  # once it is finished, asking again makes a new job
    other = start(index, user="ben")
    passed(proxy, other)
    assert proxy.post(f"/r/{other.token}/run", json={"sql": GOOD}).json()["job_id"] not in (first, third)


def wait_for(proxy, run, job_id):
    for _ in range(100):
        status = sql_proxy.job_status(job_id, "ana")
        if status["status"] in ("done", "failed"):
            return status
        time.sleep(0.1)
        proxy.get(f"/r/{run.token}/index")  # lets the proxy's event loop run the job
    raise AssertionError(f"the job {job_id} did not finish: {status}")


def result_tables():
    with sql_proxy._results() as db:
        return [r[0] for r in db.execute("SELECT table_name FROM information_schema.tables "
                                         "WHERE table_schema = 'results' ORDER BY table_name DESC").fetchall()]


def test_old_job_results_are_removed(proxy, index, monkeypatch):
    job = sql_proxy.Job(
        id="old", user="ana", statement="", columns=[("A", False)], answer={}, created=time.time() - 10
    )
    sql_proxy._save(job)
    with sql_proxy._results() as db:
        db.execute("CREATE TABLE results.job_old (row_no bigint)")
    sql_proxy.JOBS["old"] = job
    monkeypatch.setattr(sql_proxy.LIMITS, "result_ttl_s", 5)
    sql_proxy._purge_jobs()
    assert "old" not in sql_proxy.JOBS and result_tables() == ["jobs"]
    with sql_proxy._results() as db:
        assert db.execute("SELECT count(*) FROM results.jobs").fetchone()[0] == 0


def test_the_read_only_user_cannot_see_the_results(proxy, reader_url, index, monkeypatch):
    import psycopg

    sql_proxy._save(sql_proxy.Job(id="x", user="ana", statement="", columns=[], answer={}))
    with psycopg.connect(reader_url) as db, pytest.raises(psycopg.errors.InsufficientPrivilege):
        db.execute("SELECT * FROM results.jobs")


def test_with_no_results_database_the_long_lane_refuses(proxy, index, monkeypatch):
    monkeypatch.setattr(sql_proxy, "RESULTS_URL", "")
    monkeypatch.setattr(sql_proxy.LIMITS, "cost_limit", 0.0)
    run = start(index)
    passed(proxy, run)
    job_id = proxy.post(f"/r/{run.token}/run", json={"sql": GOOD}).json()["job_id"]
    assert wait_for(proxy, run, job_id)["status"] == "failed"  # nothing is stored anywhere else


def test_a_database_that_is_down_fails_closed(proxy, index, monkeypatch):
    run = start(index)
    passed(proxy, run)
    monkeypatch.setattr(
        sql_proxy, "DATABASE_URL", "postgresql://edl_reader:reader@127.0.0.1:1/postgres"
    )
    out = proxy.post(f"/r/{run.token}/run", json={"sql": GOOD}).json()
    assert out["status"] == "refused" and out["failed_checks"] == ["plan"] and run.result is None
    assert (
        proxy.get(
            f"/r/{run.token}/codes", params={"view": "ACCT_MASTER_V", "column": "ACCT_STATUS_VAL"}
        ).status_code
        == 503
    )


def test_the_database_is_the_same_after_every_attack(proxy, index, database):
    import psycopg

    def fingerprint():
        with psycopg.connect(database) as connection:
            return connection.execute(
                "SELECT (SELECT count(*) FROM pg_tables WHERE schemaname IN ('edl_base','edl_demo')), "
                "(SELECT md5(string_agg(t::text, '' ORDER BY t::text)) FROM edl_base.acct_master t)"
            ).fetchone()

    before = fingerprint()
    run = start(index)
    for attack in [
        "DROP SCHEMA edl_base CASCADE",
        "UPDATE edl_base.acct_master SET currency = 'XXX'",
        "SELECT a.ACCT_NO FROM ACCT_MASTER_V a WHERE a.ACCT_STATUS_VAL <> 'C' LIMIT 1; DELETE FROM edl_base.acct_master",
        "SELECT lo_import('/etc/passwd') FROM ACCT_MASTER_V a WHERE a.ACCT_STATUS_VAL <> 'C' LIMIT 1",
    ]:
        passed(proxy, run, attack)
        assert proxy.post(f"/r/{run.token}/run", json={"sql": attack}).json()["status"] == "refused"
    assert fingerprint() == before


def test_one_clarifying_question_is_held_until_the_user_answers(proxy, index):
    import threading

    run = start(index)
    answers = {}
    asker = threading.Thread(
        target=lambda: answers.update(
            proxy.post(
                f"/r/{run.token}/_ask",
                json={
                    "question": "Balance today or at month end?",
                    "options": [{"label": "Today"}, {"label": "Month end"}],
                },
            ).json()
        )
    )
    asker.start()
    for _ in range(100):
        if run.questions:
            break
        time.sleep(0.05)
    question = next(iter(run.questions.values()))
    assert question.options[0]["label"] == "Today"
    proxy.portal.call(lambda: None)  # the answer is set from the proxy's own loop, as the routes do
    proxy.portal.start_task_soon(lambda: sql_proxy.answer_question(run.token, question.id, "Today"))
    asker.join(timeout=10)
    assert answers == {"answer": "Today"}
    # a second question after an answer is asked; a third one is not
    asker = threading.Thread(
        target=lambda: answers.update(
            proxy.post(f"/r/{run.token}/_ask", json={"question": "Joint accounts once?"}).json()
        )
    )
    asker.start()
    for _ in range(100):
        if len(run.questions) == 2:
            break
        time.sleep(0.05)
    second = next(q for q in run.questions.values() if q.id != question.id)
    proxy.portal.start_task_soon(lambda: sql_proxy.answer_question(run.token, second.id, "Yes"))
    asker.join(timeout=10)
    assert answers == {"answer": "Yes"}
    third = proxy.post(f"/r/{run.token}/_ask", json={"question": "And?"}).json()
    assert third["stop"] and "No more clarifying questions" in third["message"]


def test_after_an_unanswered_question_the_agent_may_not_ask_again(proxy, index, monkeypatch):
    monkeypatch.setattr(sql_proxy.LIMITS, "question_timeout_s", 0.2)
    run = start(index)
    first = proxy.post(f"/r/{run.token}/_ask", json={"question": "Which one?"}).json()
    assert first["answer"] == "" and "did not answer in time" in first["message"]
    second = proxy.post(f"/r/{run.token}/_ask", json={"question": "Which one, then?"}).json()
    assert second["stop"] and len(run.questions) == 1


def test_nobody_answers_in_an_eval_run(proxy, index):
    run = start(index, visitor=False)
    out = proxy.post(f"/r/{run.token}/_ask", json={"question": "Which one?"}).json()
    assert out["answer"] == "" and "Do not guess" in out["message"]
