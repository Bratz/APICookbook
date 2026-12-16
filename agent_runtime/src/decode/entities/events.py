"""The events the tools emit on ``AgentDeps.emit`` (ADR-0002 §4-6).

One frozen dataclass per event kind, joined into the union :data:`Event` keyed on the ``kind``
literal. A headless run only logs them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


@dataclass(frozen=True, slots=True)
class AskUserRequested:
    """The agent asked the user a free-form question via the AskUser tool (ADR-0002 §7).

    Surfaced at a deferred-tool boundary; the TUI collects the answer.
    """

    tool_call_id: str
    question: str
    kind: Literal["ask_user_requested"] = "ask_user_requested"


@dataclass(frozen=True, slots=True)
class TaskListUpdated:
    """The in-memory task list (TodoWrite) changed; the TUI redraws it (ADR-0002 §7).

    ``tasks`` is the full current list of short task descriptions.
    """

    tasks: tuple[str, ...] = field(default_factory=tuple)
    kind: Literal["task_list_updated"] = "task_list_updated"


Event = AskUserRequested | TaskListUpdated
