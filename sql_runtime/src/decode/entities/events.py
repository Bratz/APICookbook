"""The events the agent run emits (ADR-0002 §4-6).

Only ``ask_user`` emits today: it announces its question before it waits for the answer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True, slots=True)
class AskUserRequested:
    """The agent asked the user a free-form question via the AskUser tool (ADR-0002 §7).

    Emitted before the tool waits for the answer.
    """

    tool_call_id: str
    question: str
    kind: Literal["ask_user_requested"] = "ask_user_requested"


Event = AskUserRequested
