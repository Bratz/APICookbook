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
    return [line.get("step") or f"{line['type']}:{line['tool']}" for line in lines]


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
