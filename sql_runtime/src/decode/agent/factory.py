"""Build the ``decode`` Pydantic AI agent on Claude (the Anthropic API).

Tools come from the flat :mod:`decode.tools.registry` (the single source of truth).
See ADR-0002 §1-2.
"""

from __future__ import annotations

import logging

from pydantic_ai import Agent, RunContext
from pydantic_ai.agent import AgentRetries
from pydantic_ai.models import Model
from pydantic_ai.models.anthropic import AnthropicModel, AnthropicModelSettings
from pydantic_ai.providers.anthropic import AnthropicProvider

from decode.agent.deps import AgentDeps
from decode.config.settings import settings
from decode.tools.agent import set_main_agent
from decode.tools.registry import register_tools

logger = logging.getLogger(__name__)

# Static base system prompt; the persona prompt and the view cards are layered on top by the instructions hook.
_BASE_INSTRUCTIONS = (
    "You are part of a service that answers business questions about bank data with one "
    "verified read-only PostgreSQL SELECT. Never invent a view, a column or a code value, and "
    "say plainly when something cannot be answered."
)


def build_agent(*, model: str | None = None) -> Agent[AgentDeps, str]:
    """Construct the agent on Claude + register the flat tools (ADR-0002 §1-3,7).

    The key always comes from ``Settings`` (ADR-0015 §4). ``model`` is the Model Override: it
    overrides the configured model id.
    """
    built_model = _build_model(model=model)
    agent: Agent[AgentDeps, str] = Agent(
        built_model,
        deps_type=AgentDeps,
        output_type=str,
        # Per-category retry budgets, one dict since pydantic-ai 2.x (``AgentRetries``):
        # - output: Gemini 2.5 sometimes returns empty/thinking-only turns after a tool call; the
        #   default budget of 1 then aborts real multi-turn runs. Give it a few attempts.
        # - tools: tools coach the model with ModelRetry (edit "old_string not found", grep "no
        #   matches"); the default per-tool budget of 1 turns the SECOND consecutive nag into
        #   UnexpectedModelBehavior, killing the whole turn. The counter only resets when the tool
        #   *succeeds* — a re-read between two mis-aimed edits doesn't help — so give real headroom.
        retries=AgentRetries(output=3, tools=5),
    )
    register_tools(agent)
    _register_instructions(agent)
    # Subagent-spawn seam (ADR-0013 §6): ``run_subagent`` re-enters this Agent for every child,
    # reusing its model + client; one ``agent.override(model=…)`` covers parent + children.
    set_main_agent(agent)
    if settings.sql_otel:
        # pydantic-ai's own OpenTelemetry spans: one for each model request and each tool call.
        agent.instrument = True
    logger.debug("built agent on model=%s", model or settings.anthropic_model)
    return agent


def _build_model(*, model: str | None = None) -> Model:
    """Build the Claude model: ``model`` (the Model Override) or ``settings.anthropic_model``.

    Instructions and tool definitions never change within a run, so both are prompt-cached; a
    declined request reruns on another Claude model inside the call.
    """
    return AnthropicModel(
        model or settings.anthropic_model,
        provider=AnthropicProvider(api_key=settings.anthropic_api_key.get_secret_value()),
        settings=AnthropicModelSettings(
            anthropic_effort=settings.anthropic_effort,
            anthropic_cache_instructions=True,
            anthropic_cache_tool_definitions=True,
            # A question is several requests, and each one sends the tool results again: cache them.
            anthropic_cache_messages=True,
            anthropic_betas=["server-side-fallback-2026-07-01"],
            extra_body={"fallbacks": "default"},
        ),
    )


def _view_cards(persona: str) -> str:
    """The view cards for the writer, from the index the pipeline loaded for this run ("" before that)."""
    from decode.tools import sql

    if persona != "sql-writer" or sql._INDEX is None:
        return ""
    return "View cards:\n" + sql.view_cards(sql._INDEX, sql.chosen_families())


def _register_instructions(agent: Agent[AgentDeps, str]) -> None:
    """Assemble the whole system prompt as ONE instructions block (ADR-0002 §8, ADR-0003 §6-7).

    Base, persona prompt and view cards join into a single instructions source. It stays a dynamic
    per-run hook so the persona is read fresh each run with no agent rebuild; empty parts are dropped.
    """

    @agent.instructions
    def assemble_instructions(ctx: RunContext[AgentDeps]) -> str:
        parts = (
            _BASE_INSTRUCTIONS,
            ctx.deps.active_agent.prompt,
            # LAST, and the same text for every question of a role: with the rest of the
            # instructions it is the prefix the provider caches (anthropic_cache_instructions).
            _view_cards(ctx.deps.active_agent.name),
        )
        return "\n\n".join(part for part in parts if part)
