"""A test-only Agents Catalog: the real personas plus two made-up ones.

Tests of personas and of subagents need shapes the package does not ship: a second primary and a
bare subagent. :func:`install_test_catalog` puts them in by patching the loader, so no test-only
file ships in the package.
"""

from __future__ import annotations

import pytest

from decode.agents import loader
from decode.entities.agent_def import AgentDef

REVIEWER = AgentDef(
    name="reviewer",
    description="A test primary.",
    tools=("ask_user",),
    prompt="You are the reviewer test agent.",
)
HELPER = AgentDef(
    name="helper",
    description="A test subagent.",
    tools=(),
    subagent=True,
    prompt="You are the helper test subagent.",
)


def install_test_catalog(monkeypatch: pytest.MonkeyPatch) -> dict[str, AgentDef]:
    """Make the loader return the built-ins + ``reviewer`` + ``helper`` for this test."""
    catalog = {
        **loader.load_builtin_agents(),
        "reviewer": REVIEWER,
        "helper": HELPER,
    }
    monkeypatch.setattr(loader, "load_builtin_agents", lambda: dict(catalog))
    return catalog
