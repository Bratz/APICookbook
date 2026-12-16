"""The single gated-tool approval predicate.

Every gated tool opens its body with the same guard: raise :class:`pydantic_ai.ApprovalRequired`
until approved. :func:`needs_approval` states that rule once. It reads the run's mode so the
headless ``BYPASS`` posture runs every gated tool inline — nothing resolves a deferred approval in a
headless run, and there is no wait to pause on (ADR-0019 §1).
See ADR-0003 §1,3.
"""

from __future__ import annotations

from pydantic_ai import RunContext

from decode.agent.deps import AgentDeps
from decode.permissions.types import PermissionMode


def needs_approval(ctx: RunContext[AgentDeps]) -> bool:
    """Whether a gated tool must defer for approval on this call (ADR-0003 §3; ADR-0019 §1).

    ``True`` — raise :class:`pydantic_ai.ApprovalRequired` — when the call is **not yet approved**
    *and* the mode is **not** :class:`~decode.permissions.types.PermissionMode.BYPASS`. Under
    ``BYPASS`` (and on an already-approved call) the tool runs inline.
    """
    return not (ctx.tool_call_approved or ctx.deps.mode is PermissionMode.BYPASS)
