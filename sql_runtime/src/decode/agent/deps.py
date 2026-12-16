"""The dependency object Pydantic AI injects into the agent run (ADR-0002 §1-3).

:class:`AgentDeps` is what ``agent.run(deps=...)`` hands every tool call and instructions hook
as ``ctx.deps``. Field meaning, one line each:

* ``emit`` — the event sink (``ask_user`` announces its question on it).
* ``resolve_user_question`` — async hook for ``ask_user``; the headless default raises so it fails cleanly.
* ``active_agent`` — the persona (prompt + tool allowlist) read fresh per run.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from decode.entities import events

if TYPE_CHECKING:
    # Typing-only import: a runtime import would form a cycle (agents loader → decode.tools →
    # this module); the __future__ annotations keep the field annotation a string.
    from decode.entities.agent_def import AgentDef


def _default_active_agent() -> AgentDef:
    """The default persona: ``sql-writer`` (ADR-0003 §7, ADR-0025). Lazy import avoids the cycle."""
    from decode.agents.loader import load_agent

    return load_agent("sql-writer")


EventSink = Callable[[events.Event], None]
# Resolve an ``ask_user`` question into the human's typed answer.
# (str) -> str; a resolver that shows choices also takes ``options=[...]`` (at most two, APICookbook fork).
UserQuestionResolver = Callable[..., Awaitable[str]]


@dataclass(slots=True)
class AgentDeps:
    """What the agent run carries: the event sink, the ``ask_user`` resolver and the persona."""

    emit: EventSink
    resolve_user_question: UserQuestionResolver
    active_agent: AgentDef = field(default_factory=_default_active_agent)
