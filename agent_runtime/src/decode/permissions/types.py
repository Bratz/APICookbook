"""The permission mode a run evaluates gated tools under (ADR-0003 §1).

Read by :func:`decode.tools.approval.needs_approval`; flipped by the plan-mode tools.
"""

from __future__ import annotations

import enum


class PermissionMode(enum.Enum):
    """How gated tools behave (ADR-0003 §1).

    ``BYPASS`` runs every gated tool inline (every headless run starts here); any other mode makes a
    gated tool defer for an approval nothing in a headless run gives, so the run stops.
    ``enter_plan_mode`` / ``exit_plan_mode`` switch to ``PLAN`` / ``EDIT``.
    """

    DEFAULT = "default"
    PLAN = "plan"
    EDIT = "edit"
    BYPASS = "bypass"
