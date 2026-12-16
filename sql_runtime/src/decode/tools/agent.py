"""The in-process subagent runner: :func:`run_subagent` and its main-agent seam (ADR-0013, ADR-0025).

``run_subagent(ctx, persona, prompt)`` runs ONE child on a persona that declares
``subagent: true``. The child is the *same* Pydantic-AI Agent, re-entered with a nested
``agent.run()`` and fresh, narrowed deps (``active_agent=<persona>``, the deny ``ask_user``
resolver), so ``prepare=`` cuts the child's tools down to the persona's list. The helper returns
the run result and lets exceptions propagate: the caller decides what a failure means.

The set-once main-agent seam holds the Agent the children re-enter. A child's transcript is not
kept and its usage is not added to the parent's. This module registers no model-callable tool.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterable
from typing import TYPE_CHECKING, Any

from pydantic_ai import RunContext, UsageLimits

from decode.agent.deps import AgentDeps
from decode.config.settings import settings

if TYPE_CHECKING:
    from pydantic_ai import Agent
    from pydantic_ai.agent import AgentRunResult
    from pydantic_ai.messages import AgentStreamEvent, ModelMessage

logger = logging.getLogger(__name__)


# Set-once module seam holding the running Agent; installed by ``build_agent`` via
# :func:`set_main_agent`, so children reuse the parent's model + HTTP client.
_MAIN_AGENT: Agent[AgentDeps, str] | None = None


def set_main_agent(agent: Agent[AgentDeps, str]) -> None:
    """Install the running Agent as the subagent-spawn seam (ADR-0013 §6).

    Called once by :func:`decode.agent.factory.build_agent`; a later ``build_agent`` replaces it.
    """
    global _MAIN_AGENT
    _MAIN_AGENT = agent


def _require_main_agent() -> Agent[AgentDeps, str]:
    """Return the installed main Agent, or raise a clear misconfiguration error (ADR-0013 §6)."""
    if _MAIN_AGENT is None:
        raise RuntimeError(
            "run_subagent has no main Agent to run a subagent on — build_agent() must call "
            "set_main_agent(agent) before a run."
        )
    return _MAIN_AGENT


def reset_main_agent() -> None:
    """Clear the main-agent seam — test hermeticity (ADR-0013 §6)."""
    global _MAIN_AGENT
    _MAIN_AGENT = None


def _silent_emit(event: object) -> None:
    """The child's event sink: a child's events only log (ADR-0013 §8)."""
    logger.debug("subagent event (silent): %s", type(event).__name__)


async def _drain(_ctx: RunContext[AgentDeps], stream: AsyncIterable[AgentStreamEvent]) -> None:
    """The child's event stream handler. It reads nothing, but its presence makes pydantic-ai send
    the child's model request as a stream, as it always has."""
    async for _event in stream:
        pass


async def run_subagent(
    ctx: RunContext[AgentDeps],
    persona: str,
    prompt: str | list[Any],
    *,
    output_type: Any = None,
    message_history: list[ModelMessage] | None = None,
) -> AgentRunResult[Any]:
    """Run ONE subagent on ``persona`` with ``prompt`` and return its run result (ADR-0013 §5-8).

    Raises :class:`ValueError` unless the persona declares ``subagent: true``: a primary agent is
    never run as a child. The child gets FRESH deps (the deny ``ask_user`` resolver and
    ``active_agent=persona``) and re-enters the installed main Agent with a nested
    ``agent.run()``, capped by ``settings.subagent_max_requests``. The parent's usage is not passed in.

    ``output_type`` is passed to the run only when it is not ``None`` (a structured answer);
    ``message_history`` lets a caller continue an earlier child run. Exceptions propagate.
    """
    # Lazy imports: ``load_agent`` would form a tools -> agents -> tools cycle at module load.
    from decode.agents.loader import load_agent
    from decode.tools.askuser import deny_user_question_resolver

    child_agent = load_agent(persona)
    if not child_agent.subagent:
        raise ValueError(f"agent {persona!r} is not a subagent (it must declare subagent: true)")

    child_deps = AgentDeps(
        emit=_silent_emit,
        resolve_user_question=deny_user_question_resolver,
        active_agent=child_agent,
    )
    # ``output_type`` only when given: without it the run keeps the Agent's own output type.
    extra: dict[str, Any] = {} if output_type is None else {"output_type": output_type}

    logger.debug("running subagent %r (prompt=%r)", persona, prompt)
    return await _require_main_agent().run(
        prompt,
        deps=child_deps,
        usage_limits=UsageLimits(request_limit=settings.subagent_max_requests),
        event_stream_handler=_drain,
        message_history=message_history,
        # A child here makes one request. Storing its prompt in the cache costs a quarter more
        # and nothing reads it again, so the automatic caching is off; a CachePoint that the
        # caller puts in the prompt still works.
        model_settings={
            "anthropic_cache_instructions": False,
            "anthropic_cache_tool_definitions": False,
            "anthropic_cache_messages": False,
        },  # type: ignore[typeddict-unknown-key]
        **extra,
    )
