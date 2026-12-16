"""Unit tests for the flat tool registry (``decode.tools.registry``) — ADR-0002 §7 / ADR-0003 §2.

Asserts the registry's jobs without a network call: every tool ends up on the agent, and the
per-tool ``prepare=`` callback hides a tool the active persona does not list.
"""

from pydantic import SecretStr
from pydantic_ai import Agent
from pydantic_ai.models.test import TestModel
from support.registered_tools import registered_tools

from decode.agent.deps import AgentDeps
from decode.agent.factory import build_agent
from decode.config.settings import settings
from decode.tools import KNOWN_TOOL_NAMES
from decode.tools.registry import TOOLS, register_tools


def test_registry_lists_the_sql_tools_and_ask_user():
    assert {
        "list_views",
        "get_view_semantics",
        "get_join_path",
        "lookup_codes",
        "run_sql",
        "ask_user",
    } == KNOWN_TOOL_NAMES
    assert {f.__name__ for f in TOOLS} == KNOWN_TOOL_NAMES


def test_build_agent_registers_every_tool(monkeypatch):
    monkeypatch.setattr(settings, "anthropic_api_key", SecretStr("test-key"))

    assert set(registered_tools(build_agent())) == KNOWN_TOOL_NAMES


def test_register_tools_registers_every_tool_onto_a_bare_agent():
    bare: Agent[AgentDeps, str] = Agent(TestModel(), deps_type=AgentDeps, output_type=str)

    register_tools(bare)

    assert set(registered_tools(bare)) == KNOWN_TOOL_NAMES


async def test_restrict_to_active_agent_hides_disallowed_tools():
    """The per-tool ``prepare=`` callback returns ``None`` for a tool the active agent omits."""
    from pydantic_ai.tools import ToolDefinition

    from decode.agents.loader import load_agent
    from decode.tools.registry import _restrict_to_active_agent

    sql = load_agent("sql-writer")

    class _Ctx:
        deps = type("D", (), {"active_agent": sql})()

    shown = ToolDefinition(name="ask_user", parameters_json_schema={"type": "object"})
    hidden = ToolDefinition(name="noop", parameters_json_schema={"type": "object"})

    # sql lists ask_user → shown (the same definition); it does not list noop → hidden.
    assert await _restrict_to_active_agent("ask_user")(_Ctx(), shown) is shown  # type: ignore[arg-type]
    assert await _restrict_to_active_agent("noop")(_Ctx(), hidden) is None  # type: ignore[arg-type]
