"""Unit tests for the :class:`decode.entities.agent_def.AgentDef` entity (ADR-0003 §5).

``AgentDef`` is the parsed + validated result of one Agents Catalog Markdown file: a persona's
``name`` / ``description`` / ``tools`` allowlist / system-prompt ``body``. The entity owns the
*validation* (the loader just feeds it parsed frontmatter): an unknown tool name or an empty
name/prompt must each fail loudly with a clear message. These tests pin that contract
without going through the file loader (the loader has its own tests).
"""

import dataclasses

import pytest

from decode.entities.agent_def import AgentDef


def test_agent_def_carries_its_fields():
    agent = AgentDef(
        name="build",
        description="a capable build agent",
        tools=("ask_user",),
        prompt="You are the build agent.",
    )

    assert agent.name == "build"
    assert agent.description == "a capable build agent"
    assert agent.tools == ("ask_user",)
    assert agent.prompt == "You are the build agent."


def test_agent_def_subagent_defaults_to_false():
    # No ``subagent`` key → a primary persona, selectable as the main agent (ADR-0013 §3). The
    # default keeps every existing persona a primary with no other change.
    agent = AgentDef(
        name="build",
        description="read the codebase",
        tools=("ask_user",),
        prompt="Build.",
    )

    assert agent.subagent is False


def test_agent_def_carries_the_subagent_flag_when_set():
    # A subagent-only persona (explore) declares ``subagent: true`` — it may only be spawned via
    # the Agent tool, never selected as the main agent (ADR-0013 §3).
    agent = AgentDef(
        name="explore",
        description="read the codebase",
        tools=("ask_user",),
        prompt="Explore.",
        subagent=True,
    )

    assert agent.subagent is True


def test_agent_def_is_frozen_and_hashable():
    agent = AgentDef(
        name="explore",
        description="x",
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
            description="x",
            tools=("ask_user", "nope"),
            prompt="x",
        )


def test_agent_def_rejects_an_empty_name():
    with pytest.raises(ValueError, match="name"):
        AgentDef(
            name="   ",
            description="x",
            tools=("ask_user",),
            prompt="x",
        )


def test_agent_def_rejects_an_empty_prompt():
    with pytest.raises(ValueError, match="prompt"):
        AgentDef(
            name="build",
            description="x",
            tools=("ask_user",),
            prompt="   ",
        )


def test_agent_def_accepts_orchestration_tool_names():
    agent = AgentDef(
        name="build",
        description="x",
        tools=("read", "enter_plan_mode", "exit_plan_mode", "sleep"),
        prompt="x",
    )

    assert "enter_plan_mode" in agent.tools
    assert "sleep" in agent.tools
