"""Unit tests for the flat tool registry (``decode.tools.registry``) — ADR-0002 §7 / ADR-0003 §2.

Asserts the registry's job without a network call: every expected tool ends up on the
agent (and the scaffolding ``noop`` never does).
"""

from pydantic import SecretStr
from pydantic_ai import Agent, DeferredToolRequests
from pydantic_ai.models.test import TestModel
from support.registered_tools import registered_tools

from decode.agent.deps import AgentDeps
from decode.agent.factory import build_agent
from decode.tools.registry import TOOL_SPECS, register_tools


def _agent(mocker):
    mocker.patch(
        "decode.agent.factory.settings.anthropic_api_key", SecretStr("test-key"), create=False
    )
    return build_agent()


def test_registry_lists_the_expected_tools():
    names = {spec.name for spec in TOOL_SPECS}
    assert names == {
        # BaNCS API knowledge through the run's proxy (APICookbook fork F2a): READ_ONLY lookups.
        "search_api",
        "get_endpoint",
        "get_body_schema",
        "read",
        "glob",
        "grep",
        # The active Code Intelligence tool (task 052 / ADR-0007): READ_ONLY, like the file readers.
        "lsp",
        "write",
        "edit",
        "bash",
        "todo_write",
        "ask_user",
        # The ungated orchestration + sleep controls (task 021 / ADR-0003 §8).
        "enter_plan_mode",
        "exit_plan_mode",
        "sleep",
        # The READ_ONLY Agent tool — spawns a read-only Explore subagent (task 088 / ADR-0013).
        "agent",
    }


def test_registry_does_not_expose_the_scaffolding_noop_tool():
    # ADR-0002 §7 + AGENTS.md: the task-005 ``noop`` scaffolding is superseded by the real
    # tools (006-011) and must NOT ride on the production agent.
    assert "noop" not in {spec.name for spec in TOOL_SPECS}


def test_register_tools_registers_every_spec_on_the_agent(mocker):
    agent = _agent(mocker)

    # build_agent already registers via the registry; the real M1 tools must be on the agent...
    registered = set(registered_tools(agent))
    assert {
        "read",
        "glob",
        "grep",
        "lsp",
        "write",
        "edit",
        "bash",
        "todo_write",
        "ask_user",
        "enter_plan_mode",
        "exit_plan_mode",
        "sleep",
    } <= registered
    # ...and the scaffolding ``noop`` must NOT be (it is never registered in production).
    assert "noop" not in registered


def test_register_tools_registers_every_spec_onto_a_bare_agent():
    # The registry is the single source of truth: pointing it at a fresh agent registers
    # exactly the specs it knows about (no factory in the loop).
    bare: Agent[AgentDeps, str | DeferredToolRequests] = Agent(
        TestModel(),
        deps_type=AgentDeps,
        output_type=[str, DeferredToolRequests],
    )

    register_tools(bare)

    assert set(registered_tools(bare)) == {spec.name for spec in TOOL_SPECS}


async def test_restrict_to_active_agent_hides_disallowed_tools(monkeypatch):
    """The per-tool ``prepare=`` callback returns ``None`` for a tool the active agent omits.

    Unit-level proof of ADR-0003 §6: ``_restrict_to_active_agent("bash")`` is the prepare for the
    ``bash`` tool. Given an active agent whose ``tools`` lacks ``bash`` it returns ``None`` (hide);
    given one that includes ``bash`` it returns the unchanged definition (show).
    """
    from pydantic_ai.tools import ToolDefinition

    from decode.agents import BUILD, EXPLORE
    from decode.tools.registry import _restrict_to_active_agent

    prepare = _restrict_to_active_agent("bash")
    tool_def = ToolDefinition(name="bash", parameters_json_schema={"type": "object"})

    class _Ctx:
        def __init__(self, agent_name: str) -> None:
            self.deps = type("D", (), {"active_agent": {"build": BUILD, "explore": EXPLORE}[agent_name]})()

    # explore omits bash → hidden; build includes bash → shown (returns the same definition).
    assert await prepare(_Ctx("explore"), tool_def) is None  # type: ignore[arg-type]
    assert await prepare(_Ctx("build"), tool_def) is tool_def  # type: ignore[arg-type]
