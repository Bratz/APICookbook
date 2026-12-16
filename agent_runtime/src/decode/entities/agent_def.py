"""The Agent (persona) entity: the two built-ins live in :mod:`decode.agents` (ADR-0003 §5).

An :class:`AgentDef` scopes a persona by ``prompt`` and ``tools`` allowlist.
There is no ``model`` field — agents ride the configured model. The entity owns its validation;
frozen + slotted like the other entities.
"""

from __future__ import annotations

from dataclasses import dataclass

from decode.tools import KNOWN_TOOL_NAMES


@dataclass(frozen=True, slots=True)
class AgentDef:
    """One persona: prompt + tool allowlist (ADR-0003 §5).

    ``tools`` is validated against :data:`decode.tools.KNOWN_TOOL_NAMES`. Construction raises
    :class:`ValueError` on the first problem.
    """

    name: str
    tools: tuple[str, ...]
    prompt: str

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("agent name must be a non-empty string")
        if not self.prompt.strip():
            raise ValueError(f"agent {self.name!r} must have a non-empty prompt")
        unknown = [tool for tool in self.tools if tool not in KNOWN_TOOL_NAMES]
        if unknown:
            known = ", ".join(sorted(KNOWN_TOOL_NAMES))
            raise ValueError(
                f"agent {self.name!r} lists unknown tool(s) {unknown}; known tools: {known}"
            )
