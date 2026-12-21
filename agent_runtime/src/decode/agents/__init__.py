"""The built-in personas: Build (the main agent), Checks (the test writer) and Explore (the read-only subagent).

Each prompt is the bundled Markdown file under :mod:`decode.agents.builtin`, read as packaged data
(:mod:`importlib.resources`) so it works from an installed wheel. Explore is spawned only via the
``agent`` tool (ADR-0013).
"""

from __future__ import annotations

import importlib.resources

from decode.entities.agent_def import AgentDef


def _prompt(name: str) -> str:
    return (
        importlib.resources.files("decode.agents.builtin")
        .joinpath(f"{name}.md")
        .read_text(encoding="utf-8")
        .strip()
    )


BUILD = AgentDef(
    name="build",
    tools=(
        "search_api",
        "get_endpoint",
        "get_body_schema",
        "read",
        "glob",
        "grep",
        "lsp",
        "write",
        "edit",
        "bash",
        "todo_write",
        "ask_user",
        "sleep",
        "agent",
    ),
    prompt=_prompt("build"),
)

# The independent test writer (BANCS_ROLE=checks): its own persona, no subagents and no one to ask.
CHECKS = AgentDef(
    name="checks",
    tools=("search_api", "get_endpoint", "get_body_schema", "read", "glob", "grep", "write", "edit", "bash", "todo_write"),
    prompt=_prompt("checks"),
)

EXPLORE = AgentDef(name="explore", tools=("read", "glob", "grep", "lsp"), prompt=_prompt("explore"))
