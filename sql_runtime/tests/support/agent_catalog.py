"""A test-only Agents Catalog: the real ``sql`` persona plus three made-up ones.

The SQL fork ships one persona in S0 (ADR-0025). Tests of agent selection and of subagents need
more shapes than that: a second primary with another mode, a primary with its own allow rule, and
a subagent. :func:`install_test_catalog` puts them in by patching the loader, so no test-only file
ships in the package.
"""

from __future__ import annotations

import pytest

from decode.agents import loader
from decode.entities.agent_def import AgentDef
from decode.permissions.types import PermissionMode

PLANNER = AgentDef(
    name="planner",
    description="A test primary that starts in plan mode.",
    tools=("ask_user",),
    mode=PermissionMode.PLAN,
    prompt="You are the planner test agent.",
)
REVIEWER = AgentDef(
    name="reviewer",
    description="A test primary with its own allow rule.",
    tools=("ask_user",),
    mode=PermissionMode.DEFAULT,
    allow=("bash(git *)",),
    prompt="You are the reviewer test agent.",
)
HELPER = AgentDef(
    name="helper",
    description="A test subagent.",
    tools=(),
    mode=PermissionMode.DEFAULT,
    subagent=True,
    prompt="You are the helper test subagent.",
)


def install_test_catalog(monkeypatch: pytest.MonkeyPatch) -> dict[str, AgentDef]:
    """Make the loader return ``sql`` + ``planner`` + ``reviewer`` + ``helper`` for this test."""
    catalog = {
        **loader.load_builtin_agents(),
        "planner": PLANNER,
        "reviewer": REVIEWER,
        "helper": HELPER,
    }
    monkeypatch.setattr(loader, "load_builtin_agents", lambda: dict(catalog))
    return catalog
