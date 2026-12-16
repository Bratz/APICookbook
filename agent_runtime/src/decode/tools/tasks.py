"""The gated ``todo_write`` tool — the in-memory TodoWrite task list (ADR-0002 §7).

TodoWrite *replace* semantics: the model passes the full desired list every call; the list helps
the model plan and is kept nowhere else (no TUI reads it). Self-gates via
:class:`pydantic_ai.ApprovalRequired` (no prompt under ``BYPASS``).
"""

from __future__ import annotations

import logging

from pydantic_ai import ApprovalRequired, RunContext

from decode.agent.deps import AgentDeps
from decode.entities.task import Task
from decode.tools.approval import needs_approval

logger = logging.getLogger(__name__)

TODO_WRITE_TOOL_NAME = "todo_write"


# ponytail: the docstring is the model-facing tool description, so it stays word for word; the list
# itself is no longer stored or shown anywhere.
def todo_write(ctx: RunContext[AgentDeps], tasks: list[Task]) -> str:
    """Replace the session task list with ``tasks`` and redraw it in the TUI (ADR-0002 §7).

    ``tasks`` is the **full desired list** (TodoWrite replace semantics — pass every task every
    call, not just the changes); each item is validated by :class:`~decode.entities.task.Task`.
    The per-run store on ``ctx.deps.task_store`` is overwritten in place and a
    :class:`~decode.entities.events.TaskListUpdated` event is emitted so the checklist redraws.

    Gated (ADR-0002 §3): raises :class:`pydantic_ai.ApprovalRequired` until the call is approved —
    and *before* the store is touched — so a denied call never mutates the task list. Returns a
    short confirmation string the model sees on its next leg.
    """
    if needs_approval(ctx):
        logger.debug("todo_write requires approval (%d task(s))", len(tasks))
        raise ApprovalRequired

    logger.debug("todo_write got %d task(s)", len(tasks))
    return f"Updated task list ({len(tasks)} task(s))."
