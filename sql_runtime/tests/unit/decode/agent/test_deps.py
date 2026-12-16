"""Unit tests for :class:`decode.agent.deps.AgentDeps`.

The deps object is what the agent run hands to Pydantic AI as ``deps``: an event sink, the
``ask_user`` resolver and the active persona.
"""

import dataclasses

from decode.agent.deps import AgentDeps
from decode.agents.loader import load_agent
from decode.entities import events


async def _user_resolver(question: str) -> str:
    return "test answer"


def test_agent_deps_carries_the_event_sink_and_the_resolver():
    seen: list[events.Event] = []
    deps = AgentDeps(emit=seen.append, resolve_user_question=_user_resolver)

    event = events.AskUserRequested(tool_call_id="t", question="?")
    deps.emit(event)
    assert seen == [event]
    assert deps.resolve_user_question is _user_resolver


def test_agent_deps_active_agent_defaults_to_sql():
    # The active agent (ADR-0003 §7) defaults to the SQL fork's main persona (ADR-0025).
    deps = AgentDeps(emit=lambda _e: None, resolve_user_question=_user_resolver)

    assert deps.active_agent.name == "sql-writer"


def test_agent_deps_carries_a_supplied_active_agent():
    other = dataclasses.replace(load_agent("sql-writer"), name="other")
    deps = AgentDeps(emit=lambda _e: None, resolve_user_question=_user_resolver, active_agent=other)

    assert deps.active_agent is other
