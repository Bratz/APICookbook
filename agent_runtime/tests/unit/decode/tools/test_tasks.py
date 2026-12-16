"""Unit tests for the gated ``todo_write`` tool (``decode.tools.tasks``) — ADR-0002 §3,7.

Pins the tool's two states (unapproved → raises; approved → confirms the list) and one run through
a real agent with ``TestModel`` forcing the call under ``BYPASS``. No network.
"""

from pathlib import Path

import pytest
from pydantic import SecretStr
from pydantic_ai import ApprovalRequired, RunContext
from pydantic_ai.messages import ToolReturnPart
from pydantic_ai.models.test import TestModel

from decode.agent.deps import AgentDeps
from decode.agent.factory import build_agent
from decode.entities.task import Task
from decode.permissions.types import PermissionMode
from decode.tools import tasks as tasks_module
from decode.tools.askuser import deny_user_question_resolver


def _ctx(*, approved: bool) -> RunContext[AgentDeps]:
    deps = AgentDeps(cwd=Path("."), resolve_user_question=deny_user_question_resolver)
    return RunContext(deps=deps, model=None, usage=None, tool_call_approved=approved)  # type: ignore[arg-type]


def test_todo_write_requires_approval_when_not_approved():
    with pytest.raises(ApprovalRequired):
        tasks_module.todo_write(_ctx(approved=False), tasks=[])


def test_todo_write_confirms_the_list_when_approved():
    new = [
        Task(id="1", content="design", status="completed"),
        Task(id="2", content="build", status="in_progress"),
    ]

    assert (
        tasks_module.todo_write(_ctx(approved=True), tasks=new) == "Updated task list (2 task(s))."
    )


# end-to-end: a real agent forced to call the tool


async def test_todo_write_runs_inline_through_a_real_agent_under_bypass(mocker):
    """TestModel forces the ``todo_write`` call; under BYPASS (every headless run) it runs inline."""
    mocker.patch(
        "decode.agent.factory.settings.anthropic_api_key", SecretStr("test-key"), create=False
    )
    agent = build_agent()
    deps = AgentDeps(
        cwd=Path("."),
        resolve_user_question=deny_user_question_resolver,
        mode=PermissionMode.BYPASS,
    )

    with agent.override(model=TestModel(call_tools=["todo_write"])):
        result = await agent.run("track the work", deps=deps)

    returns = [
        part.content
        for message in result.all_messages()
        for part in message.parts
        if isinstance(part, ToolReturnPart) and part.tool_name == "todo_write"
    ]
    assert returns and returns[0].startswith("Updated task list")
