"""Scripted-agent builder shared by the Headless Runtime tests (ADR-0008).

A ``FunctionModel``-backed real decode agent (all tools registered), injected through the
``_build_headless_agent`` seam so a run round-trips offline with no network model call.
Import it as ``from support.runtime_agents import make_scripted_agent``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from pydantic_ai import Agent
from pydantic_ai.agent import AgentRetries
from pydantic_ai.messages import ModelResponse
from pydantic_ai.models.function import AgentInfo, FunctionModel

from decode.agent.deps import AgentDeps
from decode.tools.registry import register_tools

# A model leg: a callable producing the next ``ModelResponse`` from the message history.
ModelLeg = Callable[[list[ModelResponse], AgentInfo], ModelResponse]


def make_scripted_agent(
    responses: Sequence[ModelResponse],
    *,
    name: str = "decode-runtime",
) -> tuple[Agent[AgentDeps, str], dict[str, int]]:
    """Build a real decode agent (all tools registered) on a scripted ``FunctionModel``.

    ``responses`` is replayed one per model leg (the last one repeats if the agent asks for more).
    Returns the agent plus a mutable ``{"legs": n}`` counter the caller can assert against.
    """
    counter = {"legs": 0}

    def model_fn(messages: list[ModelResponse], info: AgentInfo) -> ModelResponse:
        index = min(counter["legs"], len(responses) - 1)
        counter["legs"] += 1
        return responses[index]

    agent: Agent[AgentDeps, str] = Agent(
        FunctionModel(model_fn),
        deps_type=AgentDeps,
        output_type=str,
        name=name,
        retries=AgentRetries(output=3, tools=5),  # as build_agent() sets them
    )
    register_tools(agent)
    return agent, counter
