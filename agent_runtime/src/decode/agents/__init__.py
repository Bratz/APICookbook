"""The Agents Catalog: built-in personas as bundled Markdown + a loader (ADR-0003 §5).

Each built-in agent (Build / Explore) is a frontmatter+body Markdown file under
:mod:`decode.agents.builtin`, loaded as packaged data and validated into an
:class:`~decode.entities.agent_def.AgentDef`. Build is the main agent; Explore is subagent-only,
spawned via the ``agent`` tool (ADR-0013).
"""

from __future__ import annotations

from decode.agents.loader import load_agent, load_builtin_agents

__all__ = ["load_agent", "load_builtin_agents"]
