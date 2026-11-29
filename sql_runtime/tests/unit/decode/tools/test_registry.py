"""Unit tests for the flat tool registry (``decode.tools.registry``) — ADR-0002 §7 / ADR-0003 §2.

Asserts the registry's two jobs without a network call: every expected tool ends up on the
agent (and the scaffolding ``noop`` never does), and the tool-kind map matches each tool's
declared classification (the loop reads it via ``tool_kind`` when building a PermissionRequest).
"""

from pydantic import SecretStr
from pydantic_ai import Agent, DeferredToolRequests
from pydantic_ai.models.test import TestModel
from support.registered_tools import registered_tools

from decode.agent.deps import AgentDeps
from decode.agent.factory import build_agent
from decode.permissions.types import ToolKind
from decode.tools import tool_kind
from decode.tools.registry import TOOL_KIND, TOOL_SPECS, register_tools


def _agent(mocker):
    mocker.patch(
        "decode.agent.factory.settings.gemini_api_key", SecretStr("test-key"), create=False
    )
    return build_agent()


def test_registry_lists_the_expected_tools():
    # S0 of the SQL fork (ADR-0025): only ask_user. The SQL tools are appended in later milestones.
    assert "ask_user" in {spec.name for spec in TOOL_SPECS}
    removed = {"read", "write", "edit", "bash", "lsp", "todo_write", "sleep", "agent"}
    assert not removed & {spec.name for spec in TOOL_SPECS}


def test_registry_does_not_expose_the_scaffolding_noop_tool():
    # ADR-0002 §7 + AGENTS.md: the task-005 ``noop`` scaffolding is superseded by the real
    # tools (006-011) and must NOT ride on the production agent. It survives only as a
    # TEST-ONLY helper (support.noop_helper.register_noop), never in the registry.
    assert "noop" not in {spec.name for spec in TOOL_SPECS}
    assert "noop" not in TOOL_KIND
    # Unknown tools (including ``noop``) default to OTHER (mutating) via the loop's lookup.
    assert tool_kind("noop") is ToolKind.OTHER


def test_tool_kinds_match_each_spec():
    by_name = {spec.name: spec for spec in TOOL_SPECS}
    # ask_user is the human-interaction tool (ungated — never reaches the gate): OTHER.
    assert by_name["ask_user"].kind is ToolKind.OTHER
    assert {name: spec.kind for name, spec in by_name.items()} == TOOL_KIND


def test_tool_kind_reflects_the_registered_kinds():
    # The loop consults this exact function when building a PermissionRequest.
    assert tool_kind("ask_user") is ToolKind.OTHER
    # Unknown tools default to OTHER (mutating/gated).
    assert tool_kind("does-not-exist") is ToolKind.OTHER


def test_register_tools_registers_every_spec_on_the_agent(mocker):
    agent = _agent(mocker)

    # build_agent already registers via the registry: every spec must be on the agent...
    registered = set(registered_tools(agent))
    assert {spec.name for spec in TOOL_SPECS} <= registered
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


async def test_restrict_to_active_agent_hides_disallowed_tools():
    """The per-tool ``prepare=`` callback returns ``None`` for a tool the active agent omits.

    Unit-level proof of ADR-0003 §6: given an active agent whose ``tools`` lacks the tool it
    returns ``None`` (hide); given one that lists it, it returns the unchanged definition (show).
    """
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
