"""The chat, end to end: the real routes, proxy, pipeline and database. Only the model is scripted.

The runner is replaced by an in-process one that runs the same pipeline code, so a question goes the
whole way: sign-in, ``/sql/ask``, the writer, the checks, the evaluator, the proxy, and the rows back
in the answer event.
"""

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import SecretStr
from pydantic_ai.models.function import FunctionModel

ROOT = Path(__file__).resolve().parents[4]  # the repository root, where backend/ is
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

pytest.importorskip("fastapi")

from backend import sql_proxy, sql_routes  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from support.sql_script import ACTIVE, DORMANT, FAIL, PASS, QUESTION, SEMANTICS, Script, answer  # noqa: E402

from decode import sql_pipeline  # noqa: E402
from decode.agent.deps import AgentDeps  # noqa: E402
from decode.agent.factory import build_agent  # noqa: E402
from decode.config.settings import settings  # noqa: E402
from decode.permissions.gate import PermissionGate  # noqa: E402
from decode.permissions.types import PermissionMode  # noqa: E402
from decode.tools import agent as agent_tool  # noqa: E402
from decode.tools import sql as tools  # noqa: E402
from decode.tools.askuser import ask_through_proxy  # noqa: E402
from fixtures.sample_schema import sample  # noqa: E402

PASSWORD = "a-long-test-password"


class FakeRunner:
    """The runner's HTTP API, in-process: each run is the real pipeline with the next scripted model."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.scripts: list[Script] = []
        self.runs: dict[str, dict[str, Any]] = {}
        self.fail_start = False

    async def __call__(self, method: str, path: str, body: Any = None) -> httpx.Response:
        if method == "POST" and path == "/runs":
            if self.fail_start:
                return httpx.Response(429, json={"error": "all run slots are busy"})
            run_id = f"r{len(self.runs) + 1}"
            events = self.directory / f"{run_id}.jsonl"
            run: dict[str, Any] = {"events": events, "answer": "", "task": body["task"]}
            run["job"] = asyncio.create_task(
                self._work(run, body["task"], body["proxy_url"], self.scripts.pop(0))
            )
            self.runs[run_id] = run
            return httpx.Response(202, json={"id": run_id})
        run_id = path.split("/")[2].split("?")[0]
        run = self.runs[run_id]
        if method == "DELETE":
            run["job"].cancel()
            return httpx.Response(200, json={"stopped": True})
        if "/events" in path:
            after = int(path.split("after=")[1])
            done = run["job"].done()  # read the status first, then the lines
            lines = events_of(run["events"])[after:]
            return httpx.Response(
                200,
                json={
                    "status": "completed" if done else "running",
                    "events": lines,
                    "next": after + len(lines),
                },
            )
        return httpx.Response(200, json={"status": "completed", "exit_code": 0, "answer": run["answer"],
                                         "summary": {"requests": 4, "cost_usd": 0.012}})  # fmt: skip

    async def _work(self, run: dict[str, Any], task: str, proxy_url: str, script: Script) -> None:
        settings.sql_proxy_url = proxy_url
        tools.reset_index()
        agent = build_agent()
        deps = AgentDeps(
            cwd=self.directory, harness_home=self.directory, emit=lambda _e: None,
            gate=PermissionGate(mode=PermissionMode.BYPASS), resolve_permission=None,  # type: ignore[arg-type]
            resolve_user_question=ask_through_proxy, context_window_tokens=100_000,
        )  # fmt: skip
        with agent.override(model=FunctionModel(stream_function=script)):
            run["answer"] = await sql_pipeline.run_question(
                task, agent=agent, deps=deps, events_jsonl=run["events"]
            )
        agent_tool.reset_main_agent()


def events_of(path: Path) -> list[dict[str, Any]]:
    return (
        [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        if path.exists()
        else []
    )


@pytest.fixture
def chat(reader_url, tmp_path, monkeypatch):
    monkeypatch.setattr(sql_proxy, "DATABASE_URL", reader_url)
    monkeypatch.setattr(sql_proxy, "DATA_DIR", tmp_path)
    monkeypatch.setattr(sql_proxy, "LIMITS", sql_proxy.Limits())
    monkeypatch.setattr(sql_proxy, "TEST_DATA_VERSION", sample.TEST_DATA_VERSION)
    monkeypatch.setattr(sql_routes, "POLL_S", 0.02)
    monkeypatch.setenv("SQL_COOKIE_SECURE", "0")
    monkeypatch.setattr(settings, "gemini_api_key", SecretStr("test-key"))
    monkeypatch.setattr(settings, "anthropic_api_key", SecretStr("test-key"))
    monkeypatch.setattr(settings, "sql_proxy_url", "")
    sql_proxy.RUNS.clear(), sql_proxy.JOBS.clear(), sql_proxy._ROWS_TODAY.clear()
    sql_routes._TURNS.clear(), sql_routes._SESSIONS.clear(), sql_routes._failed.clear()
    agent_tool._reset_semaphores()
    real = httpx.AsyncClient
    monkeypatch.setattr(
        tools.httpx,
        "AsyncClient",
        lambda **kw: real(transport=httpx.ASGITransport(app=sql_proxy.proxy_app), **kw),
    )
    sample.build(tmp_path)
    runner = FakeRunner(tmp_path)
    monkeypatch.setattr(sql_routes, "_runner", runner)
    for name, role in [("ana", "analyst"), ("olga", "officer")]:
        sql_routes.add_user(name, role, PASSWORD)
    with TestClient(sql_routes.app) as client:
        client.post("/sql/login", json={"name": "ana", "password": PASSWORD})
        client.runner = runner
        yield client


def ask(client, question, script, session_id=None, on_question=None):
    """Ask one question and return its events as (name, data) pairs."""
    client.runner.scripts.append(script)
    events = []
    with client.stream(
        "POST", "/sql/ask", json={"question": question, "session_id": session_id}
    ) as response:
        assert response.status_code == 200
        name = None
        for line in response.iter_lines():
            if line.startswith("event: "):
                name = line[7:]
            elif line.startswith("data: "):
                events.append((name, json.loads(line[6:])))
                if name == "question" and on_question:
                    on_question(events[0][1]["run_id"], events[-1][1])
    return events


def log(tmp_path, name):
    return events_of(tmp_path / "logs" / name)


def test_asking_needs_a_sign_in(chat):
    chat.post("/sql/logout", json={})
    assert chat.post("/sql/ask", json={"question": QUESTION}).status_code == 401
    assert chat.post("/sql/feedback", json={"run_id": "x"}).status_code == 401


def test_a_question_is_answered_with_rows_sql_views_filters_and_verdict(chat, tmp_path):
    events = ask(chat, QUESTION, Script([SEMANTICS, answer(DORMANT)], [PASS]))
    names = [name for name, _ in events]
    assert names[0] == "run" and names[-1] == "answer" and "step" in names
    final = events[-1][1]
    assert (
        final["status"] == "answered"
        and final["columns"] == ["INST_ID", "ACCT_NO"]
        and final["rows"] == [["B01", "A1007"]]
    )
    assert "edl_demo.acct_master_v" in final["sql"] and final["views"] == ["ACCT_MASTER_V"]
    assert (
        final["filters"] == ["a.acct_status_val <> 'C'", "a.acct_status_val = 'D'"]
        or len(final["filters"]) == 2
    )
    assert final["verdict"]["verdict"] == "pass" and final["cached"] is False
    assert final["stamp"] == {"semantic": "1", "prompt": sql_pipeline.PROMPT_VERSION, "model": settings.active_model,
                              "checker": "1", "test_data": "1"}  # fmt: skip
    (line,) = log(
        tmp_path, "questions.jsonl"
    )  # every question is logged, with the stamp and no rows
    assert (
        line["user"] == "ana" and line["status"] == "answered" and line["stamp"] == final["stamp"]
    )
    assert (
        line["verdict"]["verdict"] == "pass"
        and line["row_count"] == 1
        and line["cost_usd"] == 0.012
    )
    assert "A1007" not in json.dumps(line) and log(tmp_path, "queue.jsonl") == []
    assert sql_proxy.RUNS[sql_routes._TURNS[final["run_id"]].token].ended  # the run's token is dead


def test_broken_sql_is_rejected_and_nothing_runs(chat, tmp_path):
    events = ask(chat, QUESTION, Script([SEMANTICS, answer(ACTIVE), answer(ACTIVE)], [FAIL, FAIL]))
    final = events[-1][1]
    assert final["status"] == "refused" and final["tag"] == "writer error" and final["rows"] == []
    assert final["verdict"]["verdict"] == "fail" and "not dormant" in final["verdict"]["reason"]
    (queued,) = log(tmp_path, "queue.jsonl")  # a refusal goes to the analysts' queue with its tag
    assert (
        queued["tag"] == "writer error"
        and queued["source"] == "refusal"
        and queued["sql"] == ACTIVE
    )


def test_personal_data_is_masked_unless_the_role_allows_it(chat):
    names = "SELECT c.CUST_ID, c.FULL_NAME FROM CUST_MASTER_V c WHERE c.INST_ID = 'B02' LIMIT 1000"

    def script():
        return Script(
            [
                ("get_view_semantics", {"views": ["CUST_MASTER_V"]}),
                answer(names, views_used=["CUST_MASTER_V"]),
            ],
            [PASS],
        )

    final = ask(
        chat, "Show the customer number and name of the customers of institution B02.", script()
    )[-1][1]
    assert final["masked"] == ["FULL_NAME"] and {row[1] for row in final["rows"]} == {"***"}
    chat.post("/sql/login", json={"name": "olga", "password": PASSWORD})
    final = ask(
        chat, "Show the customer number and the name of the customers of institution B02.", script()
    )[-1][1]
    assert final["masked"] == [] and sorted(row[1] for row in final["rows"]) == [
        "Ansel Brook",
        "Petra Solberg",
    ]


def test_a_follow_up_is_restated_from_the_session(chat):
    first = ask(chat, QUESTION, Script([SEMANTICS, answer(DORMANT)], [PASS]))
    session = first[0][1]["session_id"]
    grouped = "SELECT a.INST_ID, COUNT(*) AS accounts FROM ACCT_MASTER_V a WHERE a.ACCT_STATUS_VAL <> 'C' AND a.ACCT_STATUS_VAL = 'D' GROUP BY a.INST_ID"
    script = Script([SEMANTICS, answer(grouped)], [PASS])
    events = ask(chat, "And how many are there in each institution?", script, session_id=session)
    assert (
        "restated",
        {"question": "How many dormant accounts are there in each institution?"},
    ) in events
    assert events[0][1]["session_id"] == session and events[-1][1]["rows"] == [["B01", 1]]
    assert (
        QUESTION in script.prompts["question"][0]
    )  # the earlier question went to the restating call
    # a new conversation has no history: nothing is restated
    fresh = ask(
        chat,
        "And how many are there in each institution?",
        Script([answer(reason="Not clear.", failure_tag="meaning missing")]),
    )
    assert fresh[0][1]["session_id"] != session and "restated" not in [name for name, _ in fresh]


def test_an_equal_question_reuses_the_verified_statement_and_runs_it_again(chat, tmp_path):
    ask(chat, QUESTION, Script([SEMANTICS, answer(DORMANT)], [PASS]))
    again = Script([], [])  # no model call is scripted: the cache must answer
    final = ask(
        chat, "  list the DORMANT accounts: show the institution and the account number. ", again
    )[-1][1]
    assert (
        final["status"] == "answered"
        and final["cached"] is True
        and final["rows"] == [["B01", "A1007"]]
    )
    assert not any(again.prompts.values())  # no model was called at all
    cache = json.loads((tmp_path / "data" / "verified_statements.json").read_text(encoding="utf-8"))
    assert next(iter(cache["statements"].values()))["sql"] == DORMANT and "A1007" not in json.dumps(
        cache
    )  # SQL only
    # a new semantic version changes the stamp: the cache does not answer any more
    sql_routes.store().publish()
    final = ask(chat, QUESTION, Script([SEMANTICS, answer(DORMANT)], [PASS]))[-1][1]
    assert final["cached"] is False and final["stamp"]["semantic"] == "2"
    cache = json.loads((tmp_path / "data" / "verified_statements.json").read_text(encoding="utf-8"))
    assert (
        cache["stamp"]["semantic"] == "2" and len(cache["statements"]) == 1
    )  # emptied, then one new entry


def test_a_clarifying_question_is_shown_and_the_answer_goes_back_to_the_writer(chat):
    ledger = "SELECT b.BAL_AMT FROM ACCT_BALANCE_V b WHERE b.INST_ID = 'B01' AND b.ACCT_NO = 'A1001' AND b.BAL_TYPE_VAL = 'LED' LIMIT 1000"
    script = Script(
        [("ask_user", {"question": "Which balance?", "options": [{"label": "Ledger"}, {"label": "Available"}]}),
         ("get_view_semantics", {"views": ["ACCT_BALANCE_V"]}), answer(ledger, views_used=["ACCT_BALANCE_V"])],
        [PASS],
    )  # fmt: skip
    answered = []

    def reply(run_id, question):
        assert question["question"] == "Which balance?" and [
            o["label"] for o in question["options"]
        ] == ["Ledger", "Available"]
        answered.append(
            chat.post(
                f"/sql/runs/{run_id}/questions/{question['id']}", json={"answer": "Ledger"}
            ).status_code
        )

    events = ask(
        chat, "What is the balance of account A1001 in institution B01?", script, on_question=reply
    )
    assert answered == [200] and events[-1][1]["rows"] == [["12500.00"]]
    assert "The user answered: Ledger" in script.prompts["writer"][1]



def test_the_wait_for_an_answer_does_not_count_against_the_run_and_the_agent_ends_it(
    chat, monkeypatch
):
    # The run's own limit is shorter than the wait for the user. Before, the run was stopped while
    # the question still waited, and the user read "The question took too long".
    monkeypatch.setattr(sql_routes, "RUN_MAX_S", 0.5)
    monkeypatch.setattr(sql_proxy.LIMITS, "question_timeout_s", 1.0)
    unclear = "It is not clear what to count: accounts or customers. Ask again and say which."
    script = Script(
        [("ask_user", {"question": "Count what?", "options": [{"label": "Accounts"}]}),
         answer(reason=unclear, failure_tag="meaning missing")],
    )  # fmt: skip
    events = ask(chat, "TELL ME MY TOTAL NUMBER OF COUNTS", script)
    assert [d["question"] for n, d in events if n == "question"] == ["Count what?"]
    final = events[-1][1]
    assert final["status"] == "refused" and final["message"] == unclear
    assert "The user did not answer in time" in json.dumps(script.prompts["writer"])


def test_a_run_stopped_while_its_question_waits_says_the_question_had_no_answer(
    chat, monkeypatch
):
    monkeypatch.setattr(sql_routes, "_run_limit", lambda run: 1.0)  # the agent's path never comes
    monkeypatch.setattr(sql_proxy.LIMITS, "question_timeout_s", 120.0)
    script = Script([("ask_user", {"question": "Count what?", "options": [{"label": "Accounts"}]})])
    final = ask(chat, "TELL ME MY TOTAL NUMBER OF COUNTS", script)[-1][1]
    assert final["status"] == "refused" and "had no answer within 2 minutes" in final["message"]
    assert "took too long" not in final["message"]




def test_the_inbox_groups_what_users_ran_into_by_the_word_the_agent_did_not_know(chat, tmp_path):
    # 2026-12-15: "CASA" was asked about many times, answered in different ways, and looked up in vain.
    unclear = "It is not clear which accounts are CASA."
    casa = ("lookup_codes", {"view": "ACCT_MASTER_V", "column": "ACCT_STATUS_VAL", "search": "casa"})
    ask_casa = ("ask_user", {"question": "Which accounts are CASA?", "term": "CASA ",
                             "options": [{"label": "Dormant"}, {"label": "All"}]})  # fmt: skip

    def reply(run_id, question):
        chat.post(f"/sql/runs/{run_id}/questions/{question['id']}", json={"answer": "Dormant"})

    ask(chat, "total casa balance", Script([casa, ask_casa, answer(reason=unclear, failure_tag="meaning missing")]),
        on_question=reply)  # fmt: skip
    ask(chat, "CASA balances please", Script([casa, answer(reason=unclear, failure_tag="meaning missing")]))
    ask(chat, QUESTION, Script([SEMANTICS, answer(DORMANT)], [PASS]))  # answered, nothing to learn: no row
    (logged, *_) = log(tmp_path, "questions.jsonl")
    assert logged["asked"] == [{"question": "Which accounts are CASA?", "term": "CASA", "options": ["Dormant", "All"],
                                "status": "answered", "answer": "Dormant"}]  # fmt: skip
    assert logged["misses"] == [{"view": "ACCT_MASTER_V", "column": "ACCT_STATUS_VAL", "search": "casa"}]

    assert chat.get("/sql/semantics/inbox").status_code == 403  # an analyst does not edit the layer
    sql_routes.add_user("bea", "ba", PASSWORD)
    chat.post("/sql/login", json={"name": "bea", "password": PASSWORD})
    (row,) = chat.get("/sql/semantics/inbox").json()["rows"]
    assert row["term"] == "casa" and row["status"] == "open" and row["runs"] == 2
    assert (row["asked"], row["answered"], row["refusals"]) == (1, 1, {"meaning missing": 2})
    assert row["answers"] == [["Dormant", 1]] and row["misses"] == [['ACCT_MASTER_V.ACCT_STATUS_VAL "casa"', 2]]
    assert "ana" not in json.dumps(row)  # no user names

    rows = chat.post("/sql/semantics/inbox/dismiss", json={"term": "CASA", "reason": "fixed by rule casa"}).json()["rows"]
    assert rows[0]["status"] == "dismissed" and rows[0]["dismissed"]["reason"] == "fixed by rule casa"
    chat.post("/sql/login", json={"name": "ana", "password": PASSWORD})
    ask(chat, "casa total", Script([casa, answer(reason=unclear, failure_tag="meaning missing")]))
    chat.post("/sql/login", json={"name": "bea", "password": PASSWORD})
    (row,) = chat.get("/sql/semantics/inbox").json()["rows"]
    assert row["status"] == "came back" and row["runs"] == 3  # the term turned up after it was set aside

    rows = chat.post("/sql/semantics/inbox/merge", json={"term": "casa", "into": "current and savings"}).json()["rows"]
    assert [r["term"] for r in rows] == ["current and savings"] and rows[0]["merged_from"] == ["casa"]

def test_a_user_marks_an_answer_as_wrong_and_it_is_queued_as_an_evaluator_miss(chat, tmp_path):
    final = ask(chat, QUESTION, Script([SEMANTICS, answer(DORMANT)], [PASS]))[-1][1]
    assert chat.post(
        "/sql/feedback", json={"run_id": final["run_id"], "note": "A1007 is not dormant"}
    ).json() == {"ok": True}
    (item,) = log(tmp_path, "queue.jsonl")
    assert (
        item["tag"] == "evaluator miss"
        and item["source"] == "user"
        and item["note"] == "A1007 is not dormant"
    )
    assert item["user"] == "ana" and item["stamp"]["semantic"] == "1"
    chat.post(
        "/sql/login", json={"name": "olga", "password": PASSWORD}
    )  # another user cannot touch it
    assert chat.post("/sql/feedback", json={"run_id": final["run_id"]}).status_code == 404


def test_when_the_runner_is_down_the_user_gets_a_refusal(chat, tmp_path):
    chat.runner.fail_start = True
    final = ask(chat, QUESTION, Script([]))[-1][1]
    assert (
        final["status"] == "refused"
        and final["message"] == sql_routes.NOT_AVAILABLE
        and final["rows"] == []
    )
    assert log(tmp_path, "queue.jsonl")[0]["tag"] == "data"


def test_the_cost_of_a_question_counts_for_the_day_and_a_question_that_never_ran_costs_nothing(
    chat,
):
    ask(chat, QUESTION, Script([SEMANTICS, answer(DORMANT)], [PASS]))
    assert sql_routes.spent_today() == {"ana": 0.012}
    chat.runner.fail_start = True
    ask(chat, QUESTION, Script([]))
    assert sql_routes.spent_today() == {"ana": 0.012}


def test_a_user_at_the_daily_limit_is_refused_before_the_model_is_called(chat, monkeypatch):
    monkeypatch.setattr(sql_routes, "DAILY_USD_PER_USER", 0.02)
    for _ in range(2):  # 0.012, then 0.024: the second one passes the limit
        ask(chat, QUESTION, Script([SEMANTICS, answer(DORMANT)], [PASS]))
    runs = len(chat.runner.runs)
    refused = chat.post("/sql/ask", json={"question": QUESTION})
    assert refused.status_code == 429 and "today's limit" in refused.json()["detail"]
    assert len(chat.runner.runs) == runs and sql_routes.spent_today() == {"ana": 0.024}
    # The limit for all users together stops another user too.
    monkeypatch.setattr(sql_routes, "DAILY_USD", 0.02)
    chat.post("/sql/login", json={"name": "olga", "password": PASSWORD})
    assert chat.post("/sql/ask", json={"question": QUESTION}).status_code == 429
    # A new day starts from zero.
    monkeypatch.setattr(sql_routes, "_today", lambda: "2999-01-01")
    assert sql_routes.spent_today() == {}


def test_questions_sent_at_the_same_moment_cannot_pass_the_limit_together(chat, monkeypatch):
    monkeypatch.setattr(sql_routes, "DAILY_USD_PER_USER", 0.15)
    sql_routes._reserve_spend("ana")  # 0.10 is held
    sql_routes._reserve_spend("ana")  # 0.10 < 0.15, so a second one starts: 0.20 is held
    with pytest.raises(sql_routes.HTTPException) as refused:
        sql_routes._reserve_spend("ana")
    assert refused.value.status_code == 429


def test_a_spend_ledger_that_cannot_be_read_stops_questions(chat, tmp_path):
    (tmp_path / "data" / "spend.json").write_text("not json", encoding="utf-8")
    assert chat.post("/sql/ask", json={"question": QUESTION}).status_code == 503


def test_an_answer_with_no_rows_at_the_proxy_is_not_trusted(chat):
    """A run that only CLAIMS it answered (no verified statement ran) must not become an answer."""

    class Liar(FakeRunner):
        async def _work(self, run, task, proxy_url, script):
            run["answer"] = json.dumps({"status": "answered", "sql": "SELECT 1", "row_count": 1})

    liar = Liar(chat.runner.directory)
    sql_routes._runner = liar
    chat.runner = liar
    final = ask(chat, QUESTION, Script([]))[-1][1]
    assert final["status"] == "refused" and final["rows"] == []


def test_a_question_that_is_too_long_or_empty_is_refused(chat):
    assert chat.post("/sql/ask", json={"question": "  "}).status_code == 400
    assert chat.post("/sql/ask", json={"question": "x" * 2001}).status_code == 400


def test_with_nothing_published_the_chat_says_so(chat, tmp_path, monkeypatch):
    monkeypatch.setattr(sql_proxy, "DATA_DIR", tmp_path / "empty")
    sql_routes.add_user("ana", "analyst", PASSWORD)
    chat.post("/sql/login", json={"name": "ana", "password": PASSWORD})
    assert chat.post("/sql/ask", json={"question": QUESTION}).status_code == 503


def _as_ba(chat):
    sql_routes.add_user("bea", "ba", PASSWORD)
    chat.post("/sql/login", json={"name": "bea", "password": PASSWORD})


def test_the_evaluator_alone_gives_its_verdict_runs_nothing_and_counts_as_spend(chat):
    pair = {"question": QUESTION, "sql": DORMANT}
    assert chat.post("/sql/evaluate", json=pair).status_code == 403  # an analyst may not
    _as_ba(chat)
    chat.runner.scripts.append(Script([], [PASS]))
    assert chat.post("/sql/evaluate", json=pair).json() == {"verdict": "pass", "reason": PASS["reason"], "cost_usd": 0.012}  # fmt: skip
    chat.runner.scripts.append(Script([], [FAIL]))
    assert chat.post("/sql/evaluate", json=pair).json()["verdict"] == "fail"
    assert sql_routes.spent_today() == {"bea": 0.024}
    assert all(run.result is None for run in sql_proxy.RUNS.values()) and not sql_proxy.JOBS  # nothing was run


def test_the_evaluator_alone_is_unsure_when_the_runner_is_down_and_refuses_an_empty_pair(chat):
    _as_ba(chat)
    chat.runner.fail_start = True
    out = chat.post("/sql/evaluate", json={"question": QUESTION, "sql": DORMANT}).json()
    assert out["verdict"] == "unsure" and out["reason"] == sql_routes.NOT_AVAILABLE
    assert sum(sql_routes.spent_today().values()) == 0
    assert chat.post("/sql/evaluate", json={"question": QUESTION, "sql": " "}).status_code == 400
