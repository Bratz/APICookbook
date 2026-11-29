"""Unit tests for the Agents Catalog loader (``decode.agents.loader``) — ADR-0003 §5.

Pins the ``sql`` built-in (tools/mode), the packaged-data path (``importlib.resources``, not a
hard-coded repo path), ``load_agent`` / ``load_primary_agent`` error messages, and the
frontmatter/body parsing rules. Later milestones add personas (ADR-0025), so the built-in tests
ask for ``sql`` to be there, not for it to be alone.
"""

import importlib.resources

import pytest
from support.agent_catalog import install_test_catalog

from decode.agents import loader
from decode.entities.agent_def import AgentDef
from decode.permissions.types import PermissionMode

_REMOVED_NAMES = {"build", "plan", "explore", "code-reviewer"}


# the built-ins


def test_load_builtin_agents_returns_the_sql_persona():
    agents = loader.load_builtin_agents()

    assert "sql-writer" in agents
    assert not _REMOVED_NAMES & set(agents)
    assert all(isinstance(a, AgentDef) for a in agents.values())
    assert all(name == agent.name for name, agent in agents.items())


def test_sql_agent_is_a_default_mode_primary_with_ask_user():
    sql = loader.load_agent("sql-writer")

    assert sql.mode is PermissionMode.DEFAULT
    assert sql.subagent is False
    assert "ask_user" in sql.tools
    assert sql.prompt.strip()


# packaged-data loading


def test_builtin_files_are_packaged_data_not_a_repo_path():
    # Load through the installed package's resources, not a hard-coded filesystem path.
    files = importlib.resources.files("decode.agents.builtin")
    names = {entry.name for entry in files.iterdir() if entry.name.endswith(".md")}

    assert "sql-writer.md" in names
    assert not {f"{name}.md" for name in _REMOVED_NAMES} & names
    # Each is readable as package data.
    for md in names:
        assert (files / md).read_text(encoding="utf-8").strip()


# load_agent errors


def test_load_agent_unknown_name_lists_the_available_agents(monkeypatch):
    catalog = install_test_catalog(monkeypatch)

    with pytest.raises(ValueError) as excinfo:
        loader.load_agent("nope")

    message = str(excinfo.value)
    assert "nope" in message
    for name in catalog:
        assert name in message


def test_load_builtin_agents_is_independent_per_call():
    # No shared mutable state leaking between calls.
    first = loader.load_builtin_agents()
    second = loader.load_builtin_agents()

    assert first == second
    assert first is not second


# load_primary_agent


def test_load_primary_agent_returns_a_primary():
    sql = loader.load_primary_agent("sql-writer")

    assert sql.name == "sql-writer"
    assert sql.subagent is False


def test_load_primary_agent_rejects_a_subagent_listing_only_primaries(monkeypatch):
    # A subagent cannot be selected as the main agent — the friendly line offers only the
    # primaries, never the subagent-only ``helper`` (a test persona).
    install_test_catalog(monkeypatch)

    with pytest.raises(ValueError) as excinfo:
        loader.load_primary_agent("helper")

    message = str(excinfo.value)
    assert "helper" in message  # names what the user tried
    assert "subagent" in message  # explains why it was rejected
    assert "available agents: planner, reviewer, sql" in message


def test_load_primary_agent_unknown_name_lists_only_primaries(monkeypatch):
    install_test_catalog(monkeypatch)

    with pytest.raises(ValueError) as excinfo:
        loader.load_primary_agent("nope")

    message = str(excinfo.value)
    assert "nope" in message
    assert "available agents: planner, reviewer, sql" in message


# frontmatter / body parsing


def test_parse_agent_file_splits_frontmatter_and_body():
    text = (
        "---\n"
        "name: demo\n"
        "description: a demo agent\n"
        "tools: [ask_user]\n"
        "mode: default\n"
        "---\n"
        "You are the demo agent.\n"
    )

    agent = loader.parse_agent_file(text)

    assert agent.name == "demo"
    assert agent.tools == ("ask_user",)
    assert agent.mode is PermissionMode.DEFAULT
    assert agent.prompt.strip() == "You are the demo agent."


def test_parse_agent_file_rejects_a_missing_frontmatter_block():
    with pytest.raises(ValueError, match="frontmatter"):
        loader.parse_agent_file("no frontmatter here, just a body\n")


def test_parse_agent_file_rejects_a_bad_mode():
    text = "---\nname: demo\ndescription: x\ntools: [ask_user]\nmode: turbo\n---\nBody.\n"

    with pytest.raises(ValueError, match="mode"):
        loader.parse_agent_file(text)


def test_parse_agent_file_rejects_an_unknown_tool():
    text = "---\nname: demo\ndescription: x\ntools: [ask_user, nope]\nmode: default\n---\nBody.\n"

    with pytest.raises(ValueError, match="nope"):
        loader.parse_agent_file(text)


def test_parse_agent_file_reads_the_subagent_flag():
    text = "---\nname: demo\ndescription: x\ntools: [ask_user]\nmode: default\nsubagent: true\n---\nB.\n"

    agent = loader.parse_agent_file(text)

    assert agent.subagent is True


def test_parse_agent_file_defaults_subagent_to_false_when_absent():
    text = "---\nname: demo\ndescription: x\ntools: [ask_user]\nmode: default\n---\nBody.\n"

    agent = loader.parse_agent_file(text)

    assert agent.subagent is False


def test_parse_agent_file_rejects_a_non_bool_subagent():
    # Present-but-not-a-bool is a catalog authoring error surfaced loudly (mirrors the ``allow`` /
    # ``deny`` list validation) — ``not-a-bool`` parses to a YAML string, not a boolean.
    text = (
        "---\nname: demo\ndescription: x\ntools: [ask_user]\nmode: default\n"
        "subagent: not-a-bool\n---\nBody.\n"
    )

    with pytest.raises(ValueError, match="subagent"):
        loader.parse_agent_file(text)


def test_parse_agent_file_ignores_unknown_frontmatter_keys():
    # A future ``model`` key (step 3) must not break the loader (forward-compatible).
    text = (
        "---\n"
        "name: demo\n"
        "description: x\n"
        "tools: [ask_user]\n"
        "mode: default\n"
        "model: gemini-2.5-pro\n"
        "---\n"
        "Body.\n"
    )

    agent = loader.parse_agent_file(text)

    assert agent.name == "demo"
    assert not hasattr(agent, "model")
