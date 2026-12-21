"""Unit tests for :class:`decode.agent.deps.AgentDeps`.

The deps object is what the agent loop hands to Pydantic AI as ``deps``. It carries the
working directory; task 011 adds the
``resolve_user_question`` hook (route the ``ask_user`` tool's question to the human), and the
permission ``mode`` the gated tools read.
"""

from pathlib import Path

from decode.agent.deps import AgentDeps
from decode.agents import EXPLORE
from decode.permissions.types import PermissionMode


async def _user_resolver(question: str) -> str:
    return "test answer"


def test_agent_deps_carries_the_resolver_and_defaults_to_default_mode():
    deps = AgentDeps(
        cwd=Path("."),
        resolve_user_question=_user_resolver,
    )

    assert deps.resolve_user_question is _user_resolver
    assert deps.mode is PermissionMode.DEFAULT


def test_agent_deps_active_agent_defaults_to_build(mocker):
    # The active agent (ADR-0003 §7) defaults to `build` (the full-tool persona) so a deps built
    # without one behaves as M1 did. `run_app` / the selection helper override it.
    deps = AgentDeps(
        cwd=Path("."),
        resolve_user_question=_user_resolver,
    )

    assert deps.active_agent.name == "build"
    mocker.patch("decode.config.settings.settings.bancs_role", "checks")  # the independent test writer
    checks = AgentDeps(cwd=Path("."), resolve_user_question=_user_resolver).active_agent
    assert checks.name == "checks" and "never see the build's code" in checks.prompt
    assert "ask_user" not in checks.tools and "agent" not in checks.tools


def test_agent_deps_active_agent_is_mutable(mocker):
    # `/agent` (task 022) mutates `deps.active_agent` in place — no agent rebuild (ADR-0003 §7).
    deps = AgentDeps(
        cwd=Path("."),
        resolve_user_question=_user_resolver,
    )
    plan = EXPLORE

    deps.active_agent = plan

    assert deps.active_agent is plan


def test_agent_deps_carries_a_supplied_active_agent():
    plan = EXPLORE
    deps = AgentDeps(
        cwd=Path("."),
        resolve_user_question=_user_resolver,
        active_agent=plan,
    )

    assert deps.active_agent is plan


def test_agent_deps_harness_home_defaults_to_cwd():
    # ADR-0012 §6: a deps built without ``harness_home`` (every none-mode caller + pre-split test) gets
    # ``harness_home == cwd`` — the equal-roots back-compat case, byte-identical to before the split.
    deps = AgentDeps(
        cwd=Path("/tmp/project"),
        resolve_user_question=_user_resolver,
    )

    assert deps.harness_home == Path("/tmp/project")
    assert deps.harness_home == deps.cwd


def test_agent_deps_harness_home_is_independent_of_cwd_when_supplied():
    # A sandbox launch splits them: ``cwd`` = the Workspace (tool scope), ``harness_home`` = the launch
    # cwd (artifact root). They are carried independently (ADR-0012 §6).
    deps = AgentDeps(
        cwd=Path("/tmp/project/.decode/sandbox"),
        harness_home=Path("/tmp/project"),
        resolve_user_question=_user_resolver,
    )

    assert deps.cwd == Path("/tmp/project/.decode/sandbox")
    assert deps.harness_home == Path("/tmp/project")
    assert deps.harness_home != deps.cwd
