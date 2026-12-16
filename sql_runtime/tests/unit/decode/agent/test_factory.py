"""Unit tests for :func:`decode.agent.factory.build_agent`.

ADR-0002 §1-2: the agent is a Pydantic AI :class:`~pydantic_ai.Agent` built on Claude. These tests
assert the *construction contract* without making any network call (building the agent issues no
model request), and drive runs through offline ``TestModel`` / ``FunctionModel`` overrides.
"""

import pytest
from pydantic import SecretStr
from pydantic_ai import ModelRetry, RunContext
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from support.agent_catalog import HELPER, REVIEWER

from decode.agent.deps import AgentDeps
from decode.agent.factory import build_agent
from decode.agents.loader import load_agent
from decode.config.settings import settings
from decode.entities.agent_def import AgentDef


@pytest.fixture(autouse=True)
def _a_key(monkeypatch):
    """The provider wants a key to build; no request is ever sent with it."""
    monkeypatch.setattr(settings, "anthropic_api_key", SecretStr("test-key"))


async def _no_user_resolver(question: str) -> str:
    raise RuntimeError("no interactive user in this test")


async def _benign_user_resolver(question: str) -> str:
    """An ``ask_user`` resolver that returns, so a TestModel run that calls every tool completes."""
    return "an answer"


def _deps(*, active_agent: AgentDef | None = None) -> AgentDeps:
    """Minimal AgentDeps; with an ``active_agent`` the ``ask_user`` resolver returns, not raises."""
    if active_agent is None:
        return AgentDeps(emit=lambda event: None, resolve_user_question=_no_user_resolver)
    return AgentDeps(
        emit=lambda event: None,
        resolve_user_question=_benign_user_resolver,
        active_agent=active_agent,
    )


def test_build_agent_builds_claude_with_the_configured_id(monkeypatch):
    monkeypatch.setattr(settings, "anthropic_model", "claude-test-model")

    agent = build_agent()

    assert isinstance(agent.model, AnthropicModel)
    assert agent.model.model_name == "claude-test-model"


def test_build_agent_threads_the_model_override_to_the_model(monkeypatch):
    monkeypatch.setattr(settings, "anthropic_model", "claude-test-model")

    agent = build_agent(model="claude-other-model")

    assert agent.model.model_name == "claude-other-model"


def test_build_agent_declares_agent_deps_type_and_text_output():
    agent = build_agent()

    # deps_type is what Pydantic AI validates `deps=` against at run time.
    assert agent.deps_type is AgentDeps
    assert agent.output_type is str


def _tool_names_called(messages: list[object]) -> set[str]:
    """Every tool name the model actually called across ``messages`` (the visible-tool proof)."""
    called: set[str] = set()
    for message in messages:
        for part in getattr(message, "parts", []):
            if isinstance(part, ToolCallPart):
                called.add(part.tool_name)
    return called


async def test_build_agent_retries_empty_model_responses_before_giving_up():
    """build_agent() raises the output-retry budget so a few empty/thinking-only turns don't abort.

    A model sometimes returns an empty (thinking-only) response after a tool call; pydantic-ai
    re-requests on an empty turn, but its default output-retry budget is 1 — a *second* empty turn
    aborts a real ``decode run`` with "Exceeded maximum output retries". Two empty turns then text must
    succeed here, which only holds because ``build_agent`` sets ``retries=AgentRetries(output=3, ...)``
    — the 2.x per-category budget — above the default 1.
    """
    calls = {"n": 0}

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls["n"] += 1
        if calls["n"] <= 2:
            return ModelResponse(parts=[])  # empty / thinking-only
        return ModelResponse(parts=[TextPart("done")])

    agent = build_agent()
    with agent.override(model=FunctionModel(model_fn)):
        result = await agent.run("hi", deps=_deps())

    assert result.output == "done"
    assert calls["n"] == 3  # two empty turns tolerated, the third returns text


async def test_build_agent_gives_tools_a_modelretry_budget_beyond_one():
    """build_agent() raises the per-tool ``ModelRetry`` budget so consecutive nags don't abort.

    Tools coach the model with ``ModelRetry`` (``edit`` "old_string not found", ``grep`` "no
    matches"); pydantic-ai's default per-tool budget of 1 turns the SECOND consecutive failure
    into ``UnexpectedModelBehavior``, killing the whole turn (the demo-2-bug-hunt crash). Three
    failures then a success must complete — which only holds because ``build_agent`` sets the
    Agent-wide ``retries`` above the default 1.
    """
    attempts = {"n": 0}

    def wobbly(ctx: RunContext[AgentDeps]) -> str:
        attempts["n"] += 1
        if attempts["n"] <= 3:
            raise ModelRetry("not yet; call wobbly again.")
        return "wobbly: ok"

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        last_parts = messages[-1].parts
        if any(
            isinstance(p, UserPromptPart)
            or (isinstance(p, ToolReturnPart) and p.outcome == "retried")
            for p in last_parts
        ):
            return ModelResponse(parts=[ToolCallPart(tool_name="wobbly", args="{}")])
        return ModelResponse(parts=[TextPart("done")])

    agent = build_agent()
    agent.tool(wobbly)  # no per-tool override: inherits the Agent default — the value under test
    with agent.override(model=FunctionModel(model_fn)):
        result = await agent.run("hi", deps=_deps())

    assert result.output == "done"
    assert attempts["n"] == 4  # three ModelRetry nags tolerated, the fourth call succeeds


# per-agent tool restriction via the per-tool prepare= callback (ADR-0003 §6)


async def test_a_persona_without_ask_user_never_sees_it():
    """With an active agent that lists no tools the model never sees ``ask_user`` (it is hidden).

    A bare ``TestModel`` calls **every** tool in the schema it is offered, so the set of tools it
    actually called == the visible tool schema for the run. An empty set is the proof that
    ``prepare= -> None`` hid the tool (ADR-0003 §6).
    """
    agent = build_agent()

    with agent.override(model=TestModel(custom_output_text="ok")):
        result = await agent.run("hi", deps=_deps(active_agent=HELPER))

    assert _tool_names_called(result.all_messages()) == set()


async def test_tool_visibility_follows_the_active_agent_per_run_without_rebuild():
    agent = build_agent()  # built ONCE
    sql = load_agent("sql-writer")

    with agent.override(model=TestModel(custom_output_text="ok")):
        helper_run = await agent.run("hi", deps=_deps(active_agent=HELPER))
        sql_run = await agent.run("hi", deps=_deps(active_agent=sql))

    assert "ask_user" not in _tool_names_called(helper_run.all_messages())
    assert "ask_user" in _tool_names_called(sql_run.all_messages())


# per-agent system prompt via the dynamic instructions hook (ADR-0003 §6,7)


async def test_active_agent_prompt_is_injected_into_the_run_instructions():
    agent = build_agent()

    with agent.override(model=TestModel(call_tools=[], custom_output_text="ok")):
        result = await agent.run("hi", deps=_deps(active_agent=REVIEWER))

    first = result.all_messages()[0]
    assert isinstance(first, ModelRequest)
    assert first.instructions is not None
    # A distinctive line from the reviewer (a test persona) body rides in the same instructions block.
    assert "reviewer test agent" in first.instructions
    # The static base prompt is still present alongside it.
    assert "one verified read-only postgresql select" in first.instructions.lower()


async def test_switching_active_agent_changes_the_prompt_on_the_next_turn():
    agent = build_agent()  # built ONCE
    sql = load_agent("sql-writer")

    with agent.override(model=TestModel(call_tools=[], custom_output_text="ok")):
        first_run = await agent.run("hi", deps=_deps(active_agent=REVIEWER))
        second_run = await agent.run("hi", deps=_deps(active_agent=sql))

    first = first_run.all_messages()[0]
    second = second_run.all_messages()[0]
    assert isinstance(first, ModelRequest)
    assert isinstance(second, ModelRequest)
    assert "reviewer test agent" in (first.instructions or "")
    assert "You write ONE PostgreSQL SELECT" in (second.instructions or "")
    assert "reviewer test agent" not in (second.instructions or "")
