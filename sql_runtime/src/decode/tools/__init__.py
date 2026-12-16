"""Tools the model calls (flat registry; ADR-0002 §7, ADR-0003 §2).

The catalogue lives in :mod:`decode.tools.registry` as a flat tuple of tool functions.
"""

from __future__ import annotations

from decode.tools.registry import TOOLS

# Every tool name an agent's catalog allowlist may reference (ADR-0003 §5).
KNOWN_TOOL_NAMES: frozenset[str] = frozenset(func.__name__ for func in TOOLS)

__all__ = ["KNOWN_TOOL_NAMES"]
