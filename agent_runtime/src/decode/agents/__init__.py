"""The two built-in personas: Build (the main agent) and Explore (the read-only subagent).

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
        "enter_plan_mode",
        "exit_plan_mode",
        "sleep",
        "agent",
    ),
    prompt=_prompt("build"),
)

EXPLORE = AgentDef(name="explore", tools=("read", "glob", "grep", "lsp"), prompt=_prompt("explore"))
