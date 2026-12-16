"""Tools the model calls (flat registry; ADR-0002 §7, ADR-0003 §2).

The catalogue lives in :mod:`decode.tools.registry` as a flat list of specs, one per tool.
Gated tools raise :class:`pydantic_ai.ApprovalRequired` until approved unless the run's mode is
``BYPASS`` (:func:`decode.tools.approval.needs_approval`).
"""

from __future__ import annotations

from decode.tools.orchestration import ORCHESTRATION_TOOL_NAMES
from decode.tools.registry import TOOL_SPECS

# Every tool name an agent's catalog allowlist may reference (ADR-0003 §5). The union with
# ORCHESTRATION_TOOL_NAMES is belt-and-suspenders: it keeps allowlist validation honest even if
# a name is ever declared before its registry spec lands.
KNOWN_TOOL_NAMES: frozenset[str] = (
    frozenset(spec.name for spec in TOOL_SPECS) | ORCHESTRATION_TOOL_NAMES
)

__all__ = ["KNOWN_TOOL_NAMES"]
