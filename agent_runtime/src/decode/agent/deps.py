"""The dependency object Pydantic AI injects into the agent run (ADR-0002 §1-3, ADR-0012 §6).

:class:`AgentDeps` is what ``agent.run(deps=...)`` hands every tool call and instructions hook
as ``ctx.deps``. Field meaning, one line each:

* ``cwd`` — the tool scope: file/search tools + ``bash`` resolve paths against it (the Workspace in a sandbox mode).
* ``harness_home`` — the artifact root (launch cwd) for memory; defaults to ``cwd``.
* ``emit`` — the event sink (``ask_user`` / ``todo_write`` announce on it).
* ``resolve_user_question`` — async hook for ``ask_user``; the headless default raises so it fails cleanly.
* ``mode`` — the permission mode: ``BYPASS`` runs every gated tool inline; the plan-mode tools flip it.
* ``task_store`` — the per-run TodoWrite list the ``todo_write`` tool rewrites in place.
* ``active_agent`` — the persona (prompt + tool allowlist), read fresh per run.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from decode.entities import events
from decode.entities.task import Task
from decode.permissions.types import PermissionMode

if TYPE_CHECKING:
    # Typing-only import: a runtime import would form a cycle (agents loader → decode.tools →
    # this module); the __future__ annotations keep the field annotation a string.
    from decode.entities.agent_def import AgentDef


def _default_active_agent() -> AgentDef:
    """The default persona: ``build`` (full tool set; ADR-0003 §7). Lazy import avoids the cycle."""
    from decode.agents.loader import load_agent

    return load_agent("build")


EventSink = Callable[[events.Event], None]
# Resolve an ``ask_user`` question into the human's typed answer.
# (str) -> str; a resolver that shows choices also takes ``options=[...]`` (at most two, APICookbook fork).
UserQuestionResolver = Callable[..., Awaitable[str]]


@dataclass(slots=True)
class AgentDeps:
    """What the agent run carries: cwd, event sink, ``ask_user`` resolver, mode, task store.

    Not frozen: ``mode`` is flipped by the plan-mode tools; the factories keep mutable defaults
    per-instance.
    """

    cwd: Path
    emit: EventSink
    resolve_user_question: UserQuestionResolver
    mode: PermissionMode = PermissionMode.DEFAULT
    task_store: list[Task] = field(default_factory=list)
    active_agent: AgentDef = field(default_factory=_default_active_agent)
    # Harness-Home artifact root (ADR-0012 §6); ``None`` defaults to ``cwd`` in __post_init__.
    harness_home: Path | None = None

    def __post_init__(self) -> None:
        """Default ``harness_home`` to ``cwd`` when unset — the back-compat equal-roots case (§6)."""
        if self.harness_home is None:
            self.harness_home = self.cwd
