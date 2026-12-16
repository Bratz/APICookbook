"""The flat tool registry — the one place tools are declared and wired (ADR-0002 §7, ADR-0003 §6).

A plain tuple of tool functions: :func:`register_tools` registers each on the Agent. A tool's
name is its function name.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable

from pydantic_ai import Agent, RunContext
from pydantic_ai.tools import ToolDefinition

from decode.agent.deps import AgentDeps
from decode.tools import askuser as askuser_module
from decode.tools import sql as sql_module

logger = logging.getLogger(__name__)

# The SQL agent's tools (docs/sql-agent-plan.md). All read-only: they read the semantic index
# through the run's proxy, and ``run_sql`` returns a status and a row count, never rows.
# ``ask_user`` is the one blocking tool.
TOOLS: tuple[Callable[..., object], ...] = (
    sql_module.list_views,
    sql_module.get_view_semantics,
    sql_module.get_join_path,
    sql_module.lookup_codes,
    sql_module.run_sql,
    askuser_module.ask_user,
)


def register_tools(agent: Agent[AgentDeps, str]) -> None:
    """Register every :data:`TOOLS` function on ``agent`` with per-agent restriction (ADR-0003 §6).

    Each tool takes ``ctx: RunContext[AgentDeps]`` first, so it is registered with ``agent.tool``.
    Its ``prepare=`` callback (:func:`_restrict_to_active_agent`) hides the tool for a run whose
    ``ctx.deps.active_agent.tools`` does not list it. One Agent, no rebuild.
    """
    for func in TOOLS:
        agent.tool(func, prepare=_restrict_to_active_agent(func.__name__))
    logger.debug("registered %d tools: %s", len(TOOLS), [f.__name__ for f in TOOLS])


def _restrict_to_active_agent(
    tool_name: str,
) -> Callable[[RunContext[AgentDeps], ToolDefinition], Awaitable[ToolDefinition | None]]:
    """Build the per-tool ``prepare=`` callback hiding ``tool_name`` when the agent disallows it."""

    async def prepare(
        ctx: RunContext[AgentDeps], tool_def: ToolDefinition
    ) -> ToolDefinition | None:
        if tool_name in ctx.deps.active_agent.tools:
            return tool_def
        return None

    return prepare
