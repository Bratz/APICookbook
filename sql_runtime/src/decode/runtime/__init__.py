"""The Headless Runtime — a plain ``asyncio.run`` around ``build_agent()`` for ``decode run`` (ADR-0019 §1)."""

from __future__ import annotations

from decode.runtime.headless import run_headless_task

__all__ = [
    "run_headless_task",
]
