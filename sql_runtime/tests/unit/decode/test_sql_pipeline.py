"""The SQL pipeline with scripted models and the real proxy and database. No real model is called.

A scripted model plays the three agents. It knows which agent it is from the instructions it gets,
as a real model does. The proxy is the real ``backend.sql_proxy`` app, reached in-process.
"""

from __future__ import annotations

import inspect
import json
import sys
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import SecretStr
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models.function import AgentInfo, FunctionModel

from sqlcheck.index import Index

ROOT = Path(__file__).resolve().parents[4]  # the repository root, where backend/ is
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

pytest.importorskip("fastapi")

from backend import sql_proxy  # noqa: E402
from support.sql_script import (  # noqa: E402
    ACTIVE,
    BAD_CODE,
    CODES,
    DORMANT,
    FAIL,
    NO_FILTER,
    PASS,
    QUESTION,
    SEMANTICS,
    UNSURE,
    Script,
    answer,
)

from decode import sql_pipeline  # noqa: E402
from decode.agent.deps import AgentDeps  # noqa: E402
from decode.agent.factory import build_agent  # noqa: E402
from decode.config.settings import settings  # noqa: E402
from decode.permissions.gate import PermissionGate  # noqa: E402
from decode.permissions.types import PermissionMode  # noqa: E402
from decode.tools import agent as agent_tool  # noqa: E402
from decode.tools import sql as tools  # noqa: E402
from decode.tools.askuser import ask_through_proxy  # noqa: E402


@pytest.fixture
def run(
    reader_url: str, index: Index, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> sql_proxy.SqlRun:
    """A proxy run for user ``ana``, with the tools pointed at the proxy app in-process."""
    monkeypatch.setattr(sql_proxy, "DATABASE_URL", reader_url)
    monkeypatch.setattr(sql_proxy, "DATA_DIR", tmp_path)
    monkeypatch.setattr(sql_proxy, "LIMITS", sql_proxy.Limits())
    sql_proxy.RUNS.clear(), sql_proxy._ROWS_TODAY.clear()
    proxy_run = sql_proxy.new_run(
        "ana", sql_proxy.Role(views=frozenset({"*"})), index, visitor=False
    )
    real = httpx.AsyncClient
    monkeypatch.setattr(
        tools.httpx,
        "AsyncClient",
        lambda **kw: real(transport=httpx.ASGITransport(app=sql_proxy.proxy_app), **kw),
    )
    monkeypatch.setattr(settings, "sql_proxy_url", f"http://proxy/r/{proxy_run.token}")
    monkeypatch.setattr(settings, "gemini_api_key", SecretStr("test-key"))
    monkeypatch.setattr(settings, "anthropic_api_key", SecretStr("test-key"))
    tools.reset_index()
    agent_tool._reset_semaphores()
    return proxy_run


async def ask(
    script: Script, tmp_path: Path, task: str = QUESTION
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    agent = build_agent()
    deps = AgentDeps(
        cwd=tmp_path,
        harness_home=tmp_path,
        emit=lambda _e: None,
        gate=PermissionGate(mode=PermissionMode.BYPASS),
        resolve_permission=None,  # type: ignore[arg-type]
        resolve_user_question=ask_through_proxy,
        context_window_tokens=100_000,
    )
    events = tmp_path / "events.jsonl"
    with agent.override(model=FunctionModel(stream_function=script)):
        text = await sql_pipeline.run_question(task, agent=agent, deps=deps, events_jsonl=events)
    agent_tool.reset_main_agent()
    lines = (
        [json.loads(line) for line in events.read_text(encoding="utf-8").splitlines()]
        if events.exists()
        else []
    )
    return json.loads(text), lines


def steps(lines: list[dict[str, Any]]) -> list[str]:
    """The steps of a run in order, without the usage lines (one test checks those by themselves)."""
    return [
        line.get("step") or f"{line['type']}:{line['tool']}"
        for line in lines
        if line.get("step") != "usage"
    ]


async def test_a_correct_statement_is_checked_verified_and_run(
    run: sql_proxy.SqlRun, tmp_path: Path
) -> None:
    script = Script([SEMANTICS, CODES, answer(DORMANT)], [PASS])
    result, lines = await ask(script, tmp_path)
    assert result["status"] == "answered" and result["row_count"] == 1 and result["lane"] == "short"
    assert result["verdict"] == {"verdict": "pass", "reason": PASS["reason"], "failed_checks": []}
    assert (
        result["views"] == ["ACCT_MASTER_V"]
        and result["repairs"] == 0
        and result["semantic_version"] == 1
    )
    assert run.result is not None and run.result["rows"] == [
        ["B01", "A1007"]
    ]  # the rows are with the proxy
    assert "A1007" not in json.dumps(result)  # and not in the pipeline's result
    # Each agent leaves one usage line: what it read, wrote and cost.
    usage = [line for line in lines if line.get("step") == "usage"]
    assert [u["stage"] for u in usage] == ["sql-enhancer", "sql-writer", "sql-evaluator", "sql-evaluator"]
    assert all(u["requests"] >= 1 for u in usage)
    lines = [line for line in lines if line.get("step") != "usage"]
    assert steps(lines) == [
        "tool_call:get_view_semantics", "tool_result:get_view_semantics", "tool_call:lookup_codes",
        "tool_result:lookup_codes", "static_check", "back_translation", "verdict", "run",
    ]  # fmt: skip
    assert lines[4]["ok"] is True and lines[-1]["row_count"] == 1


async def test_no_model_prompt_holds_a_result_row(run: sql_proxy.SqlRun, tmp_path: Path) -> None:
    script = Script([SEMANTICS, answer(DORMANT)], [PASS])
    await ask(script, tmp_path)
    everything = json.dumps(script.prompts)
    assert "A1007" not in everything and "45.10" not in everything


async def test_the_first_evaluator_call_never_sees_the_question(
    run: sql_proxy.SqlRun, tmp_path: Path
) -> None:
    assert "question" not in inspect.signature(sql_pipeline.describe_prompt).parameters
    script = Script([SEMANTICS, answer(DORMANT)], [PASS])
    await ask(script, tmp_path)
    (describe,), (compare,) = script.prompts["describe"], script.prompts["compare"]
    assert QUESTION not in describe and "dormant accounts" not in describe.lower().replace(
        "= dormant", ""
    )
    assert (
        DORMANT in describe and "'D' = Dormant" in describe
    )  # the SQL, the semantics and the code meanings
    assert (
        QUESTION in compare and DORMANT not in compare
    )  # the second call: the question and the description
    assert "Default filters it applies: ACCT_MASTER_V: ACCT_STATUS_VAL <> 'C'" in compare
    # the evaluator never sees the writer's messages
    assert "get_view_semantics" not in describe + compare


async def test_the_evaluator_gets_the_meaning_of_a_value_far_down_a_long_code_list(
    run: sql_proxy.SqlRun, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The code list is cut after its first value ('A'). The statement filters on 'D': without its
    # meaning the evaluator cannot confirm the filter, and a correct statement is refused.
    monkeypatch.setattr(sql_proxy.LIMITS, "code_rows", 1)
    script = Script([SEMANTICS, answer(DORMANT)], [PASS])
    await ask(script, tmp_path)
    (describe,) = script.prompts["describe"]
    assert "'D' = Dormant" in describe and "'C' = Closed" in describe  # both values the statement uses
    assert describe.index("'D' = Dormant") < describe.index("'A' = Active")  # the used values come first
    assert "(the code list has more values than are shown here)" in describe  # a cut is never silent


async def test_a_static_failure_goes_back_to_the_writer_as_a_retry(
    run: sql_proxy.SqlRun, tmp_path: Path
) -> None:
    script = Script([SEMANTICS, answer(NO_FILTER), answer(DORMANT)], [PASS])
    result, lines = await ask(script, tmp_path)
    assert result["status"] == "answered" and result["sql"] == DORMANT
    static = [line for line in lines if line.get("step") == "static_check"]
    assert [(s["ok"], s["failed"]) for s in static] == [(False, ["default_filter"]), (True, [])]
    assert (
        "default_filter: The default filter of ACCT_MASTER_V is missing"
        in script.prompts["writer"][-1]
    )
    assert len(script.prompts["describe"]) == 1  # the evaluator saw only the statement that passed


async def test_a_rejected_statement_gets_one_repair_and_a_full_second_check(
    run: sql_proxy.SqlRun, tmp_path: Path
) -> None:
    script = Script([SEMANTICS, answer(ACTIVE), answer(DORMANT)], [FAIL, PASS])
    result, lines = await ask(script, tmp_path)
    assert result["status"] == "answered" and result["sql"] == DORMANT and result["repairs"] == 1
    assert "It lists active accounts, not dormant ones." in script.prompts["writer"][-1]
    assert "Failed checks: back_translation" in script.prompts["writer"][-1]
    assert (
        len(script.prompts["describe"]) == 2 and len(script.prompts["compare"]) == 2
    )  # checked again in full
    assert [line["verdict"] for line in lines if line.get("step") == "verdict"] == ["fail", "pass"]
    assert run.result["rows"] == [["B01", "A1007"]]  # only the repaired statement ran


async def test_a_second_fail_refuses_and_runs_nothing(
    run: sql_proxy.SqlRun, tmp_path: Path
) -> None:
    script = Script([SEMANTICS, answer(ACTIVE), answer(ACTIVE)], [FAIL, FAIL])
    result, lines = await ask(script, tmp_path)
    assert result["status"] == "refused" and result["tag"] == "writer error"
    assert "failed the check twice" in result["message"] and result["verdict"]["verdict"] == "fail"
    assert run.result is None and "run" not in steps(lines)
    assert run.verdicts == {}  # the proxy holds no pass


async def test_unsure_refuses_with_no_repair(run: sql_proxy.SqlRun, tmp_path: Path) -> None:
    script = Script([SEMANTICS, answer(DORMANT)], [UNSURE])
    result, _ = await ask(script, tmp_path)
    assert (
        result["status"] == "refused"
        and result["tag"] == "meaning missing"
        and result["repairs"] == 0
    )
    assert (
        run.result is None and len(script.prompts["writer"]) == 2
    )  # the writer was not asked again


async def test_a_database_check_fails_without_a_model_call(
    run: sql_proxy.SqlRun, tmp_path: Path
) -> None:
    script = Script([SEMANTICS, answer(BAD_CODE), answer(DORMANT)], [PASS])
    result, lines = await ask(script, tmp_path)
    assert result["status"] == "answered" and result["repairs"] == 1
    first = next(line for line in lines if line.get("step") == "verdict")
    assert first["verdict"] == "fail" and first["failed_checks"] == ["codes_valid"]
    assert len(script.prompts["describe"]) == 1  # the evaluator model saw only the second statement
    assert "Failed checks: codes_valid" in script.prompts["writer"][-1]


async def test_the_writer_can_say_that_there_is_no_answer(
    run: sql_proxy.SqlRun, tmp_path: Path
) -> None:
    script = Script(
        [answer(reason="No view holds an interest rate.", failure_tag="view not found")]
    )
    result, lines = await ask(
        script, tmp_path, "What is the interest rate of the Home Loan product?"
    )
    assert result == {
        **result,
        "status": "refused",
        "tag": "view not found",
        "message": "No view holds an interest rate.",
        "sql": "",
    }
    assert run.result is None and steps(lines) == ["writer_refused", "refused"]


async def test_a_clarifying_question_reaches_the_proxy_and_nobody_answers_in_an_eval(
    run: sql_proxy.SqlRun, tmp_path: Path
) -> None:
    ask_call = (
        "ask_user",
        {"question": "Which balance?", "options": [{"label": "Ledger"}, {"label": "Available"}]},
    )
    script = Script(
        [
            ask_call,
            answer(reason="It is not clear which balance is meant.", failure_tag="meaning missing"),
        ]
    )
    result, lines = await ask(
        script, tmp_path, "What is the balance of account A1001 in institution B01?"
    )
    assert result["status"] == "refused" and result["tag"] == "meaning missing"
    assert "tool_call:ask_user" in steps(lines)
    assert "Do not guess" in script.prompts["writer"][-1]  # what the tool told the writer


async def test_the_users_answer_to_the_clarifying_question_reaches_the_judge_and_the_cache_key(
    run: sql_proxy.SqlRun, tmp_path: Path
) -> None:
    import asyncio

    run.visitor = True  # a person is on the page

    async def the_user() -> None:  # answers on the page as soon as the question is there
        while not run.questions:
            await asyncio.sleep(0.01)
        question = next(iter(run.questions.values()))
        assert sql_proxy.answer_question(run.token, question.id, "Dormant ones only")

    ask_call = ("ask_user", {"question": "Which accounts?", "options": [{"label": "All"}, {"label": "Dormant ones only"}]})
    script = Script([ask_call, answer(DORMANT)], [PASS])
    user = asyncio.create_task(the_user())
    result, _ = await ask(script, tmp_path, "Which accounts are there in each institution?")
    await user
    assert result["status"] == "answered"
    compare = script.prompts["compare"][0]
    assert "The agent asked the user: Which accounts?" in compare and "The user answered: Dormant ones only" in compare
    # The verified statement is kept for the question WITH the answer, not for the bare question.
    keys = list(sql_proxy._load_cache()["statements"])
    assert keys and all("dormant ones only" in key for key in keys)


async def test_a_third_clarifying_question_ends_the_run_and_tells_the_user_what_was_open(
    run: sql_proxy.SqlRun, tmp_path: Path
) -> None:
    first = ("ask_user", {"question": "Which balance?", "options": [{"label": "Ledger"}, {"label": "Available"}]})
    second = ("ask_user", {"question": "Then which status means active?"})
    # A writer that asks again, and would go on asking: the run of 2026-12-02 used 40 requests this way.
    script = Script([first, second, second, second, answer(DORMANT)], [PASS])
    result, _ = await ask(script, tmp_path, "What is the balance of the active accounts?")
    assert result["status"] == "refused" and result["tag"] == "meaning missing" and result["sql"] == ""
    assert "may ask at most twice" in result["message"] and "Then which status means active?" in result["message"]
    assert len(script.writer) == 2  # it stopped at the third question: two scripted steps were never used


async def test_three_searches_of_a_code_list_with_no_match_end_the_run(
    run: sql_proxy.SqlRun, tmp_path: Path
) -> None:
    def search(word: str) -> tuple[str, dict[str, str]]:
        return ("lookup_codes", {"view": "ACCT_MASTER_V", "column": "ACCT_STATUS_VAL", "search": word})

    script = Script([search("sleeping"), search("asleep"), search("resting"), search("idle"), answer(DORMANT)], [PASS])
    result, _ = await ask(script, tmp_path, "Which accounts are sleeping?")
    assert result["status"] == "refused" and result["tag"] == "meaning missing"
    assert "'sleeping', 'asleep', 'resting'" in result["message"] and len(script.writer) == 2


async def test_a_code_column_with_an_empty_code_list_tells_the_writer_to_leave_the_condition_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from decode.tools import sql as tools

    async def no_codes(path: str, params: dict[str, str] | None = None) -> dict[str, Any]:
        return {"view": "LIMIT_V", "column": "STATUS_VAL", "codes": []}

    monkeypatch.setattr(tools, "proxy_get", no_codes)
    # Not a stop: the writer may have looked it up for a filter that the question never asked for.
    text = await tools.lookup_codes(None, "LIMIT_V", "STATUS_VAL", "active")  # type: ignore[arg-type]
    assert "holds no list of values for" in text and "answerable false" in text


async def test_a_proxy_that_is_down_fails_closed_before_any_model_call(
    run: sql_proxy.SqlRun, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sql_proxy.end_run(run.token)  # every proxy call now answers 404
    script = Script([answer(DORMANT)], [PASS])
    result, _ = await ask(script, tmp_path)
    assert (
        result["status"] == "refused"
        and result["tag"] == "data"
        and result["message"] == sql_pipeline.NOT_AVAILABLE
    )
    assert script.prompts["writer"] == [] and run.result is None


async def test_a_proxy_that_dies_after_the_statement_is_written_fails_closed(
    run: sql_proxy.SqlRun, tmp_path: Path
) -> None:
    class Dying(Script):
        async def __call__(
            self, messages: list[ModelMessage], info: AgentInfo
        ) -> AsyncIterator[Any]:
            if len(self.writer) == 1:
                sql_proxy.end_run(run.token)  # the proxy goes away while the writer answers
            async for item in super().__call__(messages, info):
                yield item

    result, _ = await ask(Dying([SEMANTICS, answer(DORMANT)], [PASS]), tmp_path)
    assert result["status"] == "refused" and result["tag"] == "data" and run.result is None


async def test_a_model_error_fails_closed(run: sql_proxy.SqlRun, tmp_path: Path) -> None:
    result, _ = await ask(Script([SEMANTICS, RuntimeError("the model is down")]), tmp_path)
    assert (
        result["status"] == "refused"
        and result["message"] == sql_pipeline.MODEL_FAILED
        and run.result is None
    )


async def test_a_writer_that_never_passes_the_static_check_fails_closed(
    run: sql_proxy.SqlRun, tmp_path: Path
) -> None:
    result, _ = await ask(Script([answer(NO_FILTER)] * 6), tmp_path)
    assert result["status"] == "refused" and result["tag"] == "writer error" and run.result is None


async def test_a_follow_up_is_restated_first(run: sql_proxy.SqlRun, tmp_path: Path) -> None:
    grouped = "SELECT a.INST_ID, COUNT(*) AS accounts FROM ACCT_MASTER_V a WHERE a.ACCT_STATUS_VAL <> 'C' AND a.ACCT_STATUS_VAL = 'D' GROUP BY a.INST_ID"
    script = Script([SEMANTICS, answer(grouped)], [PASS])
    task = json.dumps(
        {"question": "And how many are there in each institution?", "history": [QUESTION]}
    )
    result, lines = await ask(script, tmp_path, task)
    assert result["question"] == "And how many are there in each institution?"
    assert result["restated"] == "How many dormant accounts are there in each institution?"
    assert script.prompts["question"] == [
        f"Earlier questions:\n1. {QUESTION}\n\nFollow-up:\nAnd how many are there in each institution?"
    ]
    assert (
        script.prompts["writer"][0] == result["restated"]
    )  # the writer gets the complete question
    assert result["status"] == "answered" and steps(lines)[0] == "restated"


async def test_the_view_cards_are_in_the_writers_instructions_and_do_not_change(
    run: sql_proxy.SqlRun, tmp_path: Path, index: Index
) -> None:
    first = Script([answer(DORMANT)], [PASS])
    await ask(first, tmp_path)
    second = Script([answer(reason="No.", failure_tag="view not found")])
    await ask(second, tmp_path, "Another question entirely?")
    assert (
        first.instructions[0] == second.instructions[0]
    )  # the same prefix for every question: it can be cached
    assert first.instructions[0].endswith("View cards:\n" + tools.view_cards(index))


async def test_evaluate_only_judges_a_statement_and_runs_nothing(
    run: sql_proxy.SqlRun, tmp_path: Path
) -> None:
    task = json.dumps(
        {"mode": "evaluate", "question": QUESTION, "sql": ACTIVE, "dropped_filters": []}
    )
    result, _ = await ask(Script([], [FAIL]), tmp_path, task)
    assert result["status"] == "evaluated" and result["verdict"]["verdict"] == "fail"
    assert (
        result["verdict"]["failed_checks"] == ["back_translation"]
        and run.result is None
        and run.verdicts == {}
    )


def test_a_task_is_a_question_or_a_json_object() -> None:
    assert sql_pipeline.parse_task("  How many? ") == {"question": "How many?"}
    assert sql_pipeline.parse_task('{"question": "q", "history": ["a"]}') == {
        "question": "q",
        "history": ["a"],
    }
    assert sql_pipeline.parse_task("{not json") == {"question": "{not json"}


def test_the_callable_type() -> None:
    assert isinstance(Script([]), Callable)  # type: ignore[arg-type]


# --- the prompt enhancer, the intent agent and the column prune agent ------------------------------------


async def test_the_enhancer_rewrites_a_loose_question_and_the_user_sees_it(
    run: sql_proxy.SqlRun, tmp_path: Path
) -> None:
    script = Script([SEMANTICS, answer(DORMANT)], [PASS])
    script.enhanced = QUESTION
    result, lines = await ask(script, tmp_path, "dormant accts: inst + acct no")
    assert result["question"] == "dormant accts: inst + acct no" and result["restated"] == QUESTION
    assert script.prompts["question"] == ["Question:\ndormant accts: inst + acct no"]
    assert script.prompts["writer"][0] == QUESTION  # the writer gets the complete question
    assert steps(lines)[0] == "restated" and result["status"] == "answered"
    assert QUESTION in script.prompts["compare"][0]  # and the evaluator judges against it


async def test_a_complete_question_comes_back_unchanged_and_nothing_is_announced(
    run: sql_proxy.SqlRun, tmp_path: Path
) -> None:
    script = Script([SEMANTICS, answer(DORMANT)], [PASS])
    result, lines = await ask(script, tmp_path)
    assert result["restated"] == QUESTION and "restated" not in steps(lines)
    assert len(script.prompts["question"]) == 1  # the enhancer was asked once


async def test_with_the_enhancer_off_no_model_rewrites_the_question(
    run: sql_proxy.SqlRun, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "sql_enhancer", False)
    script = Script([SEMANTICS, answer(DORMANT)], [PASS])
    result, _ = await ask(script, tmp_path)
    assert script.prompts["question"] == [] and result["status"] == "answered"


async def test_an_enhancer_answer_that_is_no_rewrite_is_ignored(
    run: sql_proxy.SqlRun, tmp_path: Path
) -> None:
    script = Script([SEMANTICS, answer(DORMANT)], [PASS])
    script.enhanced = "Here is a long explanation. " * 60
    result, _ = await ask(script, tmp_path)
    assert result["restated"] == QUESTION and script.prompts["writer"][0] == QUESTION


async def test_the_intent_agent_narrows_the_view_cards_to_the_chosen_families(
    run: sql_proxy.SqlRun, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        settings, "sql_intent_min_views", 1
    )  # the sample has 8 views: make the scope "large"
    script = Script([SEMANTICS, answer(DORMANT)], [PASS])
    script.families = ["accounts", "no_such_family"]
    result, lines = await ask(script, tmp_path)
    assert result["status"] == "answered"
    intent = script.prompts["intent"][0]
    assert (
        QUESTION in intent
        and "- accounts: Accounts, their balances today" in intent
        and "ACCT_MASTER_V" in intent
    )
    cards = script.instructions[0].split("View cards:\n")[1]
    assert "4 views of 8 (the families chosen for this question: accounts)" in cards
    assert (
        "ACCT_BALANCE_V" in cards and "CUST_MASTER_V" not in cards and "TXN_JOURNAL_V" not in cards
    )
    assert "SYS_CODES_V" in cards  # the codes view stays: every family can join to it
    # The evaluator on a large store: one line for EVERY view, so that it can still name a better
    # view in a family the writer never saw, and the full cards of the families in play only.
    every, full = script.prompts["compare"][0].split("The full cards of the views in the families")
    assert "Every view, one line each:" in every
    assert "Family accounts:" in every and all(f"- {name}: " in every for name in run.index.views)
    assert "- ACCT_MASTER_V (family: accounts)" in full
    assert "CUST_MASTER_V" not in full and "TXN_JOURNAL_V" not in full
    logged = next(line for line in lines if line.get("step") == "intent")
    assert logged["families"] == ["accounts"]  # a name that is no family is dropped


async def test_an_intent_answer_with_no_known_family_keeps_every_view(
    run: sql_proxy.SqlRun, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "sql_intent_min_views", 1)
    script = Script([SEMANTICS, answer(DORMANT)], [PASS])
    script.families = ["nonsense"]
    await ask(script, tmp_path)
    assert "Semantic layer version 1. 8 views:" in script.instructions[0]


async def test_in_a_small_scope_the_intent_agent_is_not_called(
    run: sql_proxy.SqlRun, tmp_path: Path
) -> None:
    script = Script([SEMANTICS, answer(DORMANT)], [PASS])
    await ask(script, tmp_path)
    assert script.prompts["intent"] == [] and script.prompts["prune"] == []


async def test_the_column_prune_agent_picks_the_columns_of_a_wide_view(
    run: sql_proxy.SqlRun, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tools, "WIDE_VIEW_COLUMNS", 5)  # the sample's widest view has 10 columns
    script = Script([SEMANTICS, SEMANTICS, answer(DORMANT)], [PASS])
    script.columns = ["CURRENCY", "ACCT_STATUS_VAL", "NOT_A_COLUMN"]
    result, lines = await ask(script, tmp_path)
    assert result["status"] == "answered"
    assert (
        len(script.prompts["prune"]) == 1
    )  # one call for a view in a run, also when the writer asks twice
    prune = script.prompts["prune"][0]
    assert prune.startswith(f"Question:\n{QUESTION}") and "- CLOSE_DT | Closed on |" in prune
    assert "- ACCT_STATUS_VAL | Account status |" in prune and "| code column" in prune
    shown = script.prompts["writer"][1]
    assert "This view has 10 columns. The 8 that fit the question are below." in shown
    for kept in (
        "CURRENCY",
        "ACCT_STATUS_VAL",
        "ACCT_STATUS_CODE",
        "INST_ID",
        "ACCT_NO",
        "CUST_ID",
        "PRODUCT_ID",
    ):
        assert f"- {kept} (" in shown, kept  # chosen, its code partner, the key, the join columns
    assert (
        "- CLOSE_DT (" not in shown and "- OPEN_DT (" not in shown and "NOT_A_COLUMN" not in shown
    )
    # the run's log says what the agent picked and what was kept, once for the view
    (line,) = [e for e in lines if e.get("step") == "prune"]
    assert line["view"] == "ACCT_MASTER_V" and line["columns"] == 10
    assert line["picked"] == ["ACCT_STATUS_VAL", "CURRENCY"]  # real columns only, as the agent gave them
    rules = {"ACCT_STATUS_CODE", "INST_ID", "ACCT_NO", "CUST_ID", "PRODUCT_ID"}  # code partner, key, joins
    assert set(line["picked"]) | rules <= set(line["kept"])


async def test_a_prune_answer_with_no_column_shows_the_view_the_plain_way(
    run: sql_proxy.SqlRun, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tools, "WIDE_VIEW_COLUMNS", 5)
    script = Script([SEMANTICS, answer(DORMANT)], [PASS])  # script.columns is empty
    result, _ = await ask(script, tmp_path)
    assert result["status"] == "answered"
    assert (
        "Other columns (name, type, business name):" in script.prompts["writer"][1]
    )  # nothing is hidden


async def test_with_the_prune_agent_off_it_is_not_called(
    run: sql_proxy.SqlRun, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tools, "WIDE_VIEW_COLUMNS", 5)
    monkeypatch.setattr(settings, "sql_column_prune", False)
    script = Script([SEMANTICS, answer(DORMANT)], [PASS])
    script.columns = ["CURRENCY"]
    await ask(script, tmp_path)
    assert script.prompts["prune"] == []


def test_the_compare_prompt_puts_the_view_cards_first_and_ends_them_at_a_cache_point() -> None:
    from pydantic_ai import CachePoint

    cards, point, rest = sql_pipeline.compare_prompt("How many?", "A count.", ["V"], [], [], "CARDS")
    assert cards == "Task COMPARE.\n\nAll views:\nCARDS"  # the same text for every question
    assert isinstance(point, CachePoint)
    assert "How many?" in rest and "A count." in rest and "CARDS" not in rest


async def test_a_run_that_stops_at_the_step_limit_still_counts_its_model_calls(
    run: sql_proxy.SqlRun, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sql_pipeline.settings, "sql_writer_max_requests", 2)
    script = Script([SEMANTICS, CODES, answer(DORMANT)], [PASS])  # the writer needs three requests
    result, lines = await ask(script, tmp_path)
    assert result["status"] == "refused" and "too many steps" in result["message"]
    writer = [u for u in lines if u.get("step") == "usage" and u["stage"] == "sql-writer"]
    assert len(writer) == 1 and writer[0]["requests"] == 2  # the two it made before the stop


# --- the metric path -----------------------------------------------------------------------------------

METRIC_SQL = "SELECT m.INST_ID, SUM(m.AMOUNT) AS total_amount FROM TXN_JOURNAL_V m GROUP BY m.INST_ID"
PLAN = {"use": True, "metrics": ["TOTAL_AMOUNT"], "group_by": ["INST_ID"], "filters": []}


def give_a_metric(run: sql_proxy.SqlRun) -> None:
    from dataclasses import replace

    from sqlcheck.index import Metric

    view = run.index.views["TXN_JOURNAL_V"]
    metric = Metric("TOTAL_AMOUNT", "SUM(AMOUNT)", "The sum of the amounts.")
    run.index = replace(run.index, views={**run.index.views, view.name: replace(view, metrics=(metric,))})


async def test_a_metric_question_is_answered_by_code_with_no_writer(
    run: sql_proxy.SqlRun, tmp_path: Path
) -> None:
    give_a_metric(run)
    script = Script([], [PASS])  # an empty writer script: a call of the writer would fail the test
    script.metric_plan = PLAN
    result, lines = await ask(script, tmp_path)
    assert result["status"] == "answered" and result["by_metric"] is True
    assert result["sql"] == METRIC_SQL and result["views"] == ["TXN_JOURNAL_V"]
    assert run.result is not None and run.result["rows"]  # it ran, through the proxy
    stages = [u["stage"] for u in lines if u.get("step") == "usage"]
    assert stages == ["sql-enhancer", "sql-metric", "sql-metric", "sql-evaluator", "sql-evaluator"]
    pick, plan = script.prompts["metric"]
    # The first call sees the metrics and no column: every question pays for it. The second sees the columns.
    assert "Task PICK" in pick and "TOTAL_AMOUNT: The sum of the amounts." in pick and "Columns (" not in pick
    assert "Task PLAN" in plan and "- AMOUNT | " in plan


async def test_a_question_that_no_metric_fits_costs_one_small_metric_call(
    run: sql_proxy.SqlRun, tmp_path: Path
) -> None:
    give_a_metric(run)
    for pick in ({"use": False, "view": ""}, {"use": True, "view": "NOT_A_VIEW"}, {"use": True, "view": "ACCT_MASTER_V"}):
        script = Script([SEMANTICS, CODES, answer(DORMANT)], [PASS])
        script.metric_pick, script.metric_plan = pick, PLAN
        result, _ = await ask(script, tmp_path, f"Which accounts are dormant? ({pick})")  # its own text: not from the cache
        assert result["sql"] == DORMANT and "by_metric" not in result, pick
        assert len(script.prompts["metric"]) == 1 and "Columns (" not in script.prompts["metric"][0], pick


async def test_a_metric_statement_that_the_judge_rejects_falls_back_to_the_writer(
    run: sql_proxy.SqlRun, tmp_path: Path
) -> None:
    give_a_metric(run)
    script = Script([SEMANTICS, CODES, answer(DORMANT)], [FAIL, PASS])
    script.metric_plan = PLAN
    result, lines = await ask(script, tmp_path)
    assert result["status"] == "answered" and result["sql"] == DORMANT and "by_metric" not in result
    assert result["repairs"] == 0  # the writer started fresh: the fallback is not a repair
    assert "metric_fallback" in steps(lines)


async def test_a_metric_plan_that_cannot_be_built_or_fails_goes_to_the_writer(
    run: sql_proxy.SqlRun, tmp_path: Path
) -> None:
    give_a_metric(run)
    for plan in ({**PLAN, "group_by": ["NOT_A_COLUMN"]}, {"use": False}, RuntimeError("down")):
        script = Script([SEMANTICS, CODES, answer(DORMANT)], [PASS])
        script.metric_plan = plan  # type: ignore[assignment]
        result, _ = await ask(script, tmp_path)
        assert result["status"] == "answered" and result["sql"] == DORMANT, plan


async def test_without_a_published_metric_no_metric_agent_is_called(
    run: sql_proxy.SqlRun, tmp_path: Path
) -> None:
    script = Script([SEMANTICS, CODES, answer(DORMANT)], [PASS])
    await ask(script, tmp_path)
    assert script.prompts["metric"] == []


async def test_a_metric_filter_on_a_code_column_takes_its_value_from_the_code_list(
    run: sql_proxy.SqlRun, tmp_path: Path
) -> None:
    from dataclasses import replace

    from sqlcheck.index import Metric

    view = run.index.views["ACCT_MASTER_V"]
    metric = Metric("ACCOUNTS", "COUNT(*)", "How many accounts there are.")
    run.index = replace(run.index, views={**run.index.views, view.name: replace(view, metrics=(metric,))})
    plan = {"use": True, "metrics": ["ACCOUNTS"], "group_by": ["INST_ID"]}

    script = Script([], [PASS])  # no writer: the words "dormant" become the code value D
    script.metric_plan = {**plan, "filters": [{"column": "ACCT_STATUS_VAL", "op": "=", "value": "dormant"}]}
    result, _ = await ask(script, tmp_path)
    assert result["status"] == "answered" and result["by_metric"] is True
    assert result["sql"] == (
        "SELECT m.INST_ID, COUNT(*) AS accounts FROM ACCT_MASTER_V m "
        "WHERE m.ACCT_STATUS_VAL <> 'C' AND m.ACCT_STATUS_VAL = 'D' GROUP BY m.INST_ID"
    )

    # Words that name no single code value: nothing is guessed, and the writer answers.
    for words in ("sleeping", "o"):
        script = Script([SEMANTICS, CODES, answer(DORMANT)], [PASS])
        script.metric_plan = {**plan, "filters": [{"column": "ACCT_STATUS_VAL", "op": "=", "value": words}]}
        # Its own question text: an equal question would be answered from the cache of verified statements.
        result, lines = await ask(script, tmp_path, f"How many {words} accounts are there in each institution?")
        assert result["sql"] == DORMANT and "by_metric" not in result, words
        plans = [u for u in lines if u.get("step") == "metric_plan"]  # the log holds the earlier runs too
        assert plans[-1]["used"] is False and "no single code value" in plans[-1]["why"]


def test_the_metric_agent_sees_a_columns_meaning_unless_it_only_repeats_the_name(index: Index) -> None:
    from dataclasses import replace

    from sqlcheck.index import Field, Metric

    view = index.views["TXN_JOURNAL_V"]
    fields = dict(view.fields)
    fields["AMOUNT"] = replace(fields["AMOUNT"], label="Amount", description="The posted amount, " + "x" * 300)
    fields["TXN_ID"] = Field("TXN_ID", "String", "transaction number", "Transaction number.")
    view = replace(view, fields=fields, metrics=(Metric("TOTAL_AMOUNT", "SUM(AMOUNT)", "The sum."),))
    text = sql_pipeline.metric_prompt("How much?", replace(index, views={**index.views, view.name: view}), view.name)[0]
    lines = {line.split(" | ")[0][2:]: line for line in text.splitlines() if line.startswith("- ")}
    assert " | The posted amount, x" in lines["AMOUNT"] and len(lines["AMOUNT"]) < 220  # cut at 160
    assert lines["TXN_ID"] == "- TXN_ID | String | transaction number"  # a meaning that says nothing new


# --- house rules (docs/sql-rules-layer-plan.md) ---------------------------------------------------------


def test_the_house_rules_come_with_the_view_cards_and_the_metric_prompts(index: Index) -> None:
    cards = tools.view_cards(index)
    assert "House rules (semantic layer version 1" in cards
    assert "- currency-by-currency (Amounts are shown currency by currency): Amounts in different" in cards
    assert "House rules" in sql_pipeline.metric_pick_prompt("q", index)[0]
    view = next(iter(index.views))
    assert "currency-by-currency" in sql_pipeline.metric_prompt("q", index, view)[0]


def test_a_rule_about_a_view_outside_the_role_or_the_families_stays_out(index: Index) -> None:
    from dataclasses import replace

    from sqlcheck.index import Rule

    branch = Rule(id="branch-rule", title="Branches", text="About branches.", scope=("view:BRANCH_V",))
    both = replace(index, rules=(*index.rules, branch))
    assert [r.id for r in both.rules_for()] == ["currency-by-currency", "branch-rule"]
    teller = sql_proxy.scoped(both, sql_proxy.Role(views=frozenset({"ACCT_MASTER_V", "SYS_CODES_V"})))
    assert [r.id for r in teller.rules] == ["currency-by-currency"]
    home = both.views["BRANCH_V"].family
    other = next(v.family for v in both.views.values() if v.family != home)
    assert "branch-rule" in tools.view_cards(both, frozenset({home}))
    assert "branch-rule" not in tools.view_cards(both, frozenset({other}))


async def test_the_answer_names_the_rules_the_statement_follows(run: sql_proxy.SqlRun, tmp_path: Path) -> None:
    script = Script([SEMANTICS, CODES, answer(DORMANT, rules_used=["currency-by-currency"])], [PASS])
    result, _ = await ask(script, tmp_path)
    assert result["status"] == "answered"
    assert [r["id"] for r in result["rules"]] == ["currency-by-currency"]
    assert result["rules"][0]["sha256"].startswith("sha256:")


async def test_a_rule_that_does_not_exist_goes_back_to_the_writer(run: sql_proxy.SqlRun, tmp_path: Path) -> None:
    script = Script([SEMANTICS, CODES, answer(DORMANT, rules_used=["made-up"]), answer(DORMANT)], [PASS])
    result, _ = await ask(script, tmp_path)
    assert result["status"] == "answered" and result["rules"] == []
    assert "rules_used names no house rule: made-up" in script.prompts["writer"][-1]


async def test_a_metric_cut_outside_its_concept_goes_to_the_writer_and_the_prompt_says_why(
    run: sql_proxy.SqlRun, tmp_path: Path
) -> None:
    from dataclasses import replace

    give_a_metric(run)
    view = run.index.views["TXN_JOURNAL_V"]
    limited = replace(view.metrics[0], dimensions=("TXN_DT",), default_time="TXN_DT", concept="By day only.")
    run.index = replace(run.index, views={**run.index.views, view.name: replace(view, metrics=(limited,))})
    script = Script([SEMANTICS, CODES, answer(DORMANT)], [PASS])
    script.metric_plan = PLAN  # grouped by INST_ID: not a dimension
    result, lines = await ask(script, tmp_path)
    assert result["status"] == "answered" and result["sql"] == DORMANT and "by_metric" not in result
    static = next(line for line in lines if line.get("step") == "static_check")
    assert static["failed"] == ["metric_dimensions"]
    assert "Group, filter and sort it only by TXN_DT. A time period filters on TXN_DT. Why: By day only." in (
        script.prompts["metric"][1]
    )
