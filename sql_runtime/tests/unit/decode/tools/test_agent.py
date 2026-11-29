"""Unit tests for ``run_subagent`` (``decode.tools.agent``) — ADR-0013 §5-8, ADR-0025.

The helper runs one child on a persona that declares ``subagent: true``. These tests use the real
``build_agent()`` with the model swapped for ``TestModel`` / ``FunctionModel``, and the test-only
``helper`` subagent persona from ``support.agent_catalog`` (the package ships no subagent in S0).
"""

from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import BaseModel, SecretStr
from pydantic_ai import UsageLimits
from pydantic_ai.messages import ModelMessage, ModelRequest
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from support.agent_catalog import install_test_catalog

from decode.agent.deps import AgentDeps
from decode.agent.factory import build_agent
from decode.entities.permissions import PermissionDecision, PermissionRequest
from decode.permissions.gate import PermissionGate
from decode.permissions.types import PermissionMode
from decode.tools import agent as agent_tool
from decode.tools.agent import run_subagent


class Verdict(BaseModel):
    """A structured answer, as a writer or an evaluator subagent will return."""

    ok: bool
    reason: str


async def _allow(request: PermissionRequest) -> PermissionDecision:
    return PermissionDecision.allow()


async def _answer(question: str) -> str:
    return "an answer"


@pytest.fixture
def main_agent(mocker, monkeypatch):
    """The real agent (installed as the main-agent seam) and the test catalog with ``helper``."""
    mocker.patch(
        "decode.agent.factory.settings.gemini_api_key", SecretStr("test-key"), create=False
    )
    install_test_catalog(monkeypatch)
    agent_tool._reset_semaphores()
    agent = build_agent()
    yield agent
    agent_tool.reset_main_agent()


def _ctx(cwd: Path) -> SimpleNamespace:
    """The part of a parent ``RunContext`` that ``run_subagent`` reads: its deps."""
    deps = AgentDeps(
        cwd=cwd,
        harness_home=cwd / "home",
        emit=lambda _e: None,
        gate=PermissionGate(),
        resolve_permission=_allow,
        resolve_user_question=_answer,
        context_window_tokens=1234,
    )
    return SimpleNamespace(deps=deps)


async def test_a_primary_persona_is_refused(main_agent, tmp_path):
    with (
        main_agent.override(model=TestModel()),
        pytest.raises(ValueError, match="not a subagent"),
    ):
        await run_subagent(_ctx(tmp_path), "sql-writer", "a question")  # type: ignore[arg-type]


async def test_an_unknown_persona_is_refused(main_agent, tmp_path):
    with pytest.raises(ValueError, match="no such agent"):
        await run_subagent(_ctx(tmp_path), "nope", "a question")  # type: ignore[arg-type]


async def test_a_subagent_runs_and_its_output_comes_back(main_agent, tmp_path):
    seen: dict[str, object] = {}

    async def model_fn(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        seen["instructions"] = info.instructions
        seen["tools"] = [tool.name for tool in info.function_tools]
        yield "the child's answer"

    # A child run has an event stream handler, so the model is asked for a stream.
    with main_agent.override(model=FunctionModel(stream_function=model_fn)):
        result = await run_subagent(_ctx(tmp_path), "helper", "a question")  # type: ignore[arg-type]

    assert result.output == "the child's answer"
    assert "helper test subagent" in str(seen["instructions"])  # the persona's prompt was used
    assert seen["tools"] == []  # helper lists no tools, so the child sees none


async def test_the_child_gets_fresh_bypass_deps_and_the_request_cap(main_agent, tmp_path, mocker):
    parent = _ctx(tmp_path)
    calls: list[dict[str, object]] = []

    class _Stub:
        async def run(self, prompt, **kwargs):
            calls.append({"prompt": prompt, **kwargs})
            return SimpleNamespace(output="stub")

    mocker.patch.object(agent_tool, "_require_main_agent", return_value=_Stub())
    mocker.patch.object(agent_tool.settings, "subagent_max_requests", 7)

    await run_subagent(parent, "helper", "a question")  # type: ignore[arg-type]

    (call,) = calls
    child = call["deps"]
    assert child is not parent.deps
    assert child.active_agent.name == "helper"
    assert child.gate.mode is PermissionMode.BYPASS
    assert (child.cwd, child.harness_home) == (parent.deps.cwd, parent.deps.harness_home)
    assert child.context_window_tokens == 1234
    assert call["usage_limits"] == UsageLimits(request_limit=7)
    assert call["message_history"] is None
    assert "output_type" not in call  # not passed when the caller gives none


async def test_output_type_is_passed_through(main_agent, tmp_path):
    with main_agent.override(model=TestModel(custom_output_args={"ok": True, "reason": "fine"})):
        result = await run_subagent(
            _ctx(tmp_path),  # type: ignore[arg-type]
            "helper",
            "check this",
            output_type=Verdict,
        )

    assert result.output == Verdict(ok=True, reason="fine")


async def test_message_history_is_passed_through(main_agent, tmp_path):
    seen: list[int] = []

    async def model_fn(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        seen.append(len(messages))
        yield "ok"

    with main_agent.override(model=FunctionModel(stream_function=model_fn)):
        first = await run_subagent(_ctx(tmp_path), "helper", "one")  # type: ignore[arg-type]
        await run_subagent(
            _ctx(tmp_path),  # type: ignore[arg-type]
            "helper",
            "two",
            message_history=first.all_messages(),
        )

    assert seen == [1, 3]  # the second run saw the first run's request and response too
    assert isinstance(first.all_messages()[0], ModelRequest)


async def test_exceptions_propagate(main_agent, tmp_path):
    async def model_fn(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        raise RuntimeError("the model broke")
        yield ""  # pragma: no cover - makes this an async generator

    with (
        main_agent.override(model=FunctionModel(stream_function=model_fn)),
        pytest.raises(RuntimeError, match="the model broke"),
    ):
        await run_subagent(_ctx(tmp_path), "helper", "a question")  # type: ignore[arg-type]


async def test_without_a_main_agent_the_error_says_so(monkeypatch, tmp_path):
    install_test_catalog(monkeypatch)
    agent_tool.reset_main_agent()

    with pytest.raises(RuntimeError, match="set_main_agent"):
        await run_subagent(_ctx(tmp_path), "helper", "a question")  # type: ignore[arg-type]
