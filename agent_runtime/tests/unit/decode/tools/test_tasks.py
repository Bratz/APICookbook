"""Unit tests for the gated ``todo_write`` tool (``decode.tools.tasks``) — ADR-0002 §3,7.

Pins the tool's two states (unapproved → raises; approved → replaces ``ctx.deps.task_store``
in place + emits ``TaskListUpdated``), the replace semantics, and one run through a real agent
with ``TestModel`` forcing the call under ``BYPASS``. No network.
"""

from pathlib import Path

import pytest
from pydantic import SecretStr
from pydantic_ai import ApprovalRequired, RunContext
from pydantic_ai.models.test import TestModel

from decode.agent.deps import AgentDeps
from decode.agent.factory import build_agent
from decode.entities import events
from decode.entities.task import Task
from decode.permissions.types import PermissionMode
from decode.tools import tasks as tasks_module
from decode.tools.askuser import deny_user_question_resolver


def _deps(*, emit=None, task_store: list[Task] | None = None) -> AgentDeps:
    return AgentDeps(
        cwd=Path("."),
        emit=emit if emit is not None else (lambda _e: None),
        resolve_user_question=deny_user_question_resolver,
        task_store=task_store if task_store is not None else [],
    )


def _ctx(deps: AgentDeps, *, approved: bool) -> RunContext[AgentDeps]:
    return RunContext(deps=deps, model=None, usage=None, tool_call_approved=approved)  # type: ignore[arg-type]


def test_todo_write_requires_approval_when_not_approved():
    deps = _deps()

    with pytest.raises(ApprovalRequired):
        tasks_module.todo_write(_ctx(deps, approved=False), tasks=[])


def test_todo_write_does_not_touch_the_store_when_unapproved():
    store = [Task(id="1", content="old")]
    deps = _deps(task_store=store)

    with pytest.raises(ApprovalRequired):
        tasks_module.todo_write(_ctx(deps, approved=False), tasks=[Task(id="2", content="new")])

    assert deps.task_store == [Task(id="1", content="old")]


def test_todo_write_replaces_the_store_in_place_when_approved():
    store = [Task(id="1", content="old", status="completed")]
    deps = _deps(task_store=store)
    new = [
        Task(id="1", content="design", status="completed"),
        Task(id="2", content="build", status="in_progress"),
        Task(id="3", content="test", status="pending"),
    ]

    tasks_module.todo_write(_ctx(deps, approved=True), tasks=new)

    # TodoWrite semantics: the whole list is replaced, not appended to.
    assert deps.task_store == new
    # Replaced *in place* -> the same list object the deps was built with.
    assert deps.task_store is store


def test_todo_write_emits_a_task_list_updated_event():
    emitted: list[events.Event] = []
    deps = _deps(emit=emitted.append)

    tasks_module.todo_write(
        _ctx(deps, approved=True),
        tasks=[
            Task(id="1", content="design", status="completed"),
            Task(id="2", content="build", status="in_progress"),
            Task(id="3", content="test", status="pending"),
        ],
    )

    updates = [e for e in emitted if isinstance(e, events.TaskListUpdated)]
    assert len(updates) == 1
    rendered = "\n".join(updates[0].tasks)
    # The event carries status-marked checklist lines the TUI can render directly.
    assert "[x] design" in rendered
    assert "[~] build" in rendered
    assert "[ ] test" in rendered


def test_todo_write_can_clear_the_store():
    emitted: list[events.Event] = []
    deps = _deps(emit=emitted.append, task_store=[Task(id="1", content="old")])

    tasks_module.todo_write(_ctx(deps, approved=True), tasks=[])

    assert deps.task_store == []
    updates = [e for e in emitted if isinstance(e, events.TaskListUpdated)]
    assert updates and updates[-1].tasks == ()


# end-to-end: a real agent forced to call the tool


def _agent(mocker):
    mocker.patch(
        "decode.agent.factory.settings.anthropic_api_key", SecretStr("test-key"), create=False
    )
    return build_agent()


async def test_todo_write_runs_inline_through_a_real_agent_under_bypass(mocker):
    """TestModel forces the ``todo_write`` call; under BYPASS (every headless run) it runs inline."""
    agent = _agent(mocker)
    emitted: list[events.Event] = []
    deps = AgentDeps(
        cwd=Path("."),
        emit=emitted.append,
        resolve_user_question=deny_user_question_resolver,
        mode=PermissionMode.BYPASS,
        task_store=[],
    )

    with agent.override(model=TestModel(call_tools=["todo_write"])):
        await agent.run("track the work", deps=deps)

    assert deps.task_store, "todo_write must populate the task store"
    assert any(isinstance(e, events.TaskListUpdated) for e in emitted)
