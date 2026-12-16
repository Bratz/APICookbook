"""Unit tests for the :class:`decode.entities.agent_def.AgentDef` entity (ADR-0003 §5).

``AgentDef`` is a persona's ``name`` / ``tools`` allowlist / system ``prompt``. The entity owns the
*validation*: an unknown tool name or an empty name/prompt must each fail loudly with a clear
message.
"""

import dataclasses

import pytest

from decode.entities.agent_def import AgentDef


def test_agent_def_carries_its_fields():
    agent = AgentDef(
        name="build",
        tools=("ask_user",),
        prompt="You are the build agent.",
    )

    assert agent.name == "build"
    assert agent.tools == ("ask_user",)
    assert agent.prompt == "You are the build agent."


def test_agent_def_is_frozen_and_hashable():
    agent = AgentDef(
        name="explore",
        tools=("ask_user",),
        prompt="Explore.",
    )

    hash(agent)  # frozen + slotted -> hashable
    with pytest.raises(dataclasses.FrozenInstanceError):
        agent.name = "mutated"  # type: ignore[misc]


# validation


def test_agent_def_rejects_an_unknown_tool_name():
    with pytest.raises(ValueError, match="nope"):
        AgentDef(
            name="bad",
            tools=("ask_user", "nope"),
            prompt="x",
        )


def test_agent_def_rejects_an_empty_name():
    with pytest.raises(ValueError, match="name"):
        AgentDef(
            name="   ",
            tools=("ask_user",),
            prompt="x",
        )


def test_agent_def_rejects_an_empty_prompt():
    with pytest.raises(ValueError, match="prompt"):
        AgentDef(
            name="build",
            tools=("ask_user",),
            prompt="   ",
        )


def test_agent_def_accepts_orchestration_tool_names():
    agent = AgentDef(
        name="build",
        tools=("read", "enter_plan_mode", "exit_plan_mode", "sleep"),
        prompt="x",
    )

    assert "enter_plan_mode" in agent.tools
    assert "sleep" in agent.tools


def test_the_two_personas_and_their_prompts():
    from decode.agents import BUILD, EXPLORE

    assert (BUILD.name, EXPLORE.name) == ("build", "explore")
    assert BUILD.prompt.startswith("You are the build agent")
    assert EXPLORE.prompt.startswith("You are the explore agent")
    assert EXPLORE.tools == ("read", "glob", "grep", "lsp")
