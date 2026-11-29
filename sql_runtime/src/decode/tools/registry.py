"""The flat tool registry — the one place tools are declared and wired.

A plain list of :class:`ToolSpec` (no plugin machinery): :func:`register_tools` registers each
spec's function on the Agent, and :data:`TOOL_KIND` is derived from the same list so a tool's
kind is declared exactly once. Gated tools raise :class:`pydantic_ai.ApprovalRequired` so the
loop routes them through the gate; the ungated tool (``ask_user``) never raises it and never
reaches the gate. See ADR-0002 §7, ADR-0003 §2,§8, ADR-0004 §7.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from pydantic_ai import Agent, DeferredToolRequests, RunContext
from pydantic_ai.tools import ToolDefinition

from decode.agent.deps import AgentDeps
from decode.permissions.types import ToolKind
from decode.tools import askuser as askuser_module
from decode.tools import sql as sql_module

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ToolSpec:
    """One registered tool: ``name``, ``func``, its :class:`~decode.permissions.types.ToolKind`, ``retries``.

    ``kind`` is the tool's permission classification (ADR-0003 §2): the gate evaluates it against
    the active mode to decide allow/ask/deny. ``func`` is the bare tool function (it takes ``ctx``
    as its first parameter) — Pydantic AI builds the model-facing schema from its signature and
    docstring. ``retries`` is the per-tool ``ModelRetry`` budget: ``None`` = the Agent default
    (the factory sets 5); overridden only where a tool wants its own cap.
    """

    name: str
    func: Callable[..., object]
    kind: ToolKind
    retries: int | None = None


# The flat catalogue. Source of truth for registration and the tool-kind map.
# The SQL tools are added in later milestones by appending ToolSpec entries here.
TOOL_SPECS: list[ToolSpec] = [
    # The SQL agent's tools (docs/sql-agent-plan.md). All read-only: they read the semantic index
    # through the run's proxy, and ``run_sql`` returns a status and a row count, never rows.
    ToolSpec(
        name=sql_module.LIST_VIEWS_TOOL_NAME, func=sql_module.list_views, kind=ToolKind.READ_ONLY
    ),
    ToolSpec(
        name=sql_module.VIEW_SEMANTICS_TOOL_NAME,
        func=sql_module.get_view_semantics,
        kind=ToolKind.READ_ONLY,
    ),
    ToolSpec(
        name=sql_module.JOIN_PATH_TOOL_NAME, func=sql_module.get_join_path, kind=ToolKind.READ_ONLY
    ),
    ToolSpec(
        name=sql_module.LOOKUP_CODES_TOOL_NAME,
        func=sql_module.lookup_codes,
        kind=ToolKind.READ_ONLY,
    ),
    ToolSpec(name=sql_module.RUN_SQL_TOOL_NAME, func=sql_module.run_sql, kind=ToolKind.READ_ONLY),
    # AskUser: the one blocking tool. NOT gated — gating the human-interaction tool would
    # double-prompt; it never raises ApprovalRequired (kind OTHER, never consulted).
    ToolSpec(
        name=askuser_module.ASK_USER_TOOL_NAME,
        func=askuser_module.ask_user,
        kind=ToolKind.OTHER,
    ),
]

# Each tool's kind, derived from TOOL_SPECS; unknown tools default to OTHER (mutating → gated).
TOOL_KIND: dict[str, ToolKind] = {spec.name: spec.kind for spec in TOOL_SPECS}


def register_tools(agent: Agent[AgentDeps, str | DeferredToolRequests]) -> None:
    """Register every :data:`TOOL_SPECS` function on ``agent`` with per-agent restriction (ADR-0003 §6).

    Called once by the factory. Each tool takes ``ctx: RunContext[AgentDeps]`` first, so it is
    registered with ``agent.tool`` (context-aware), not ``agent.tool_plain``. Each is registered
    with a per-tool ``prepare=`` callback (:func:`_restrict_to_active_agent`) that hides the tool —
    returns ``None`` so it is absent from the model's schema **for that run** — when it is not in
    ``ctx.deps.active_agent.tools``. One Agent, no rebuild: switching the active agent changes the
    visible tool set on the next turn (spike-confirmed against pydantic-ai 2.22). ``retries=None``
    leaves the Agent's default budget in place.
    """
    for spec in TOOL_SPECS:
        agent.tool(spec.func, prepare=_restrict_to_active_agent(spec.name), retries=spec.retries)
    logger.debug("registered %d tools: %s", len(TOOL_SPECS), [s.name for s in TOOL_SPECS])


def _restrict_to_active_agent(
    tool_name: str,
) -> Callable[[RunContext[AgentDeps], ToolDefinition], Awaitable[ToolDefinition | None]]:
    """Build the per-tool ``prepare=`` callback hiding ``tool_name`` when the agent disallows it.

    ``prepare`` runs at schema-build time per run; returning ``None`` drops the tool from the
    model-facing schema. Reading ``ctx.deps.active_agent.tools`` makes the active agent's
    allowlist take effect per turn with no rebuild (ADR-0003 §6).
    """

    async def prepare(
        ctx: RunContext[AgentDeps], tool_def: ToolDefinition
    ) -> ToolDefinition | None:
        if tool_name in ctx.deps.active_agent.tools:
            return tool_def
        return None

    return prepare
