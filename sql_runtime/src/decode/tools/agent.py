"""The in-process subagent runner: :func:`run_subagent` and its seams (ADR-0013, ADR-0025).

``run_subagent(ctx, persona, prompt)`` runs ONE child on a persona that declares
``subagent: true``. The child is the *same* Pydantic-AI Agent, re-entered with a nested
``agent.run()`` and fresh, narrowed deps (``active_agent=<persona>``, gate in BYPASS, deny
resolvers), so ``prepare=`` cuts the child's tools down to the persona's list. The helper returns
the run result and lets exceptions propagate: the caller decides what a failure means.

Three seams: the set-once main-agent seam (mirrors bash's ``_EXECUTOR``), the per-running-loop
semaphore (``subagent_max_parallel``), and the child deps. A child's transcript is not kept and
its usage is not added to the parent's. This module registers no model-callable tool.
"""

from __future__ import annotations

import asyncio
import logging
import weakref
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from pydantic_ai import DeferredToolRequests, RunContext, UsageLimits
from pydantic_ai.messages import FunctionToolCallEvent

from decode.agent.deps import AgentDeps, EventSink
from decode.config.settings import settings
from decode.entities import events
from decode.entities.permissions import PermissionDecision, PermissionRequest
from decode.permissions.types import PermissionMode

if TYPE_CHECKING:
    from collections.abc import AsyncIterable

    from pydantic_ai import Agent
    from pydantic_ai.agent import AgentRunResult, EventStreamHandler
    from pydantic_ai.messages import AgentStreamEvent, ModelMessage

logger = logging.getLogger(__name__)


# Set-once module seam holding the running Agent (mirrors bash's ``_EXECUTOR``); installed by
# ``build_agent`` via :func:`set_main_agent`, so children reuse the parent's model + HTTP client.
_MAIN_AGENT: Agent[AgentDeps, str | DeferredToolRequests] | None = None

# One semaphore per running event loop, sized to ``subagent_max_parallel``. Keyed by the loop
# (weakly) because an asyncio primitive binds to the loop it is first awaited on — a single global
# semaphore would bind to the wrong loop under Kitaru's per-call loops.
_SEMAPHORES: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore] = (
    weakref.WeakKeyDictionary()
)


def set_main_agent(agent: Agent[AgentDeps, str | DeferredToolRequests]) -> None:
    """Install the running Agent as the subagent-spawn seam (ADR-0013 §6).

    Called once by :func:`decode.agent.factory.build_agent` after ``register_tools`` +
    ``_register_instructions``, so the ``agent`` tool re-enters *this* Agent for every child. It
    simply overwrites the module reference — a later ``build_agent`` (a fresh REPL / a headless
    flow) replaces it with its own Agent.
    """
    global _MAIN_AGENT
    _MAIN_AGENT = agent


def _require_main_agent() -> Agent[AgentDeps, str | DeferredToolRequests]:
    """Return the installed main Agent, or raise a clear misconfiguration error (ADR-0013 §6)."""
    if _MAIN_AGENT is None:
        raise RuntimeError(
            "run_subagent has no main Agent to run a subagent on — build_agent() must call "
            "set_main_agent(agent) before a run (mirrors bash's executor seam)."
        )
    return _MAIN_AGENT


def reset_main_agent() -> None:
    """Clear the main-agent seam — test hermeticity, mirroring ``bash.reset_executor`` (ADR-0013 §6)."""
    global _MAIN_AGENT
    _MAIN_AGENT = None


def _semaphore() -> asyncio.Semaphore:
    """Return this running loop's child-fan-out semaphore, building it once per loop (ADR-0013 §7)."""
    loop = asyncio.get_running_loop()
    existing = _SEMAPHORES.get(loop)
    if existing is not None:
        return existing
    created = asyncio.Semaphore(settings.subagent_max_parallel)
    _SEMAPHORES[loop] = created
    return created


def _reset_semaphores() -> None:
    """Drop every cached per-loop semaphore — test hermeticity (so a re-sized cap takes effect)."""
    _SEMAPHORES.clear()


def _silent_emit(event: events.Event) -> None:
    """The child's event sink: children are silent in the TUI, so their events only log (ADR-0013 §8)."""
    logger.debug("subagent event (silent): %s", type(event).__name__)


def _make_child_emit(parent: AgentDeps, index: int) -> EventSink:
    """The child's sink: :func:`_silent_emit` by default, the PARENT's sink in Verbose Mode (§8 amendment).

    ``parent.verbose.enabled`` is read at EMIT time — never captured when the child is spawned —
    because the user presses Ctrl+O *while* a fan-out is running: the very next child event must
    obey the new state. A child's tool call rides the parent's sink tagged with ``child_index``
    (its 1-based prompt index), so decode's own renderer indents and labels it ``[child N]``.
    """

    def child_emit(event: events.Event) -> None:
        if not parent.verbose.enabled:
            _silent_emit(event)
            return
        if isinstance(event, events.ToolCallStarted):
            event = replace(event, child_index=index)
        parent.emit(event)

    return child_emit


def _make_child_stream_handler(emit: EventSink) -> EventStreamHandler[AgentDeps]:
    """Turn the child's run-event stream into decode ``ToolCallStarted`` events on ``emit``.

    A child runs as a nested ``agent.run()``, which does NOT pass through decode's own agent loop —
    so nothing would otherwise surface its tool calls at all. ``event_stream_handler`` is pydantic-ai's
    live seam for exactly that (``agent/abstract.py``): it hands us the same ``FunctionToolCallEvent``
    the parent loop maps, as the child makes each call. Attached on EVERY child (not only when
    verbose is on) — the toggle is decided downstream, at emit time, in :func:`_make_child_emit`;
    with it off these events end in ``_silent_emit`` and the TUI is byte-identical to before.
    Only the CALL is forwarded, never the result: a child's tool outputs are what its report already
    compresses, and panelling them would bury the parent's own output.
    """

    async def handler(_ctx: RunContext[AgentDeps], stream: AsyncIterable[AgentStreamEvent]) -> None:
        async for event in stream:
            if isinstance(event, FunctionToolCallEvent):
                call = event.part
                emit(
                    events.ToolCallStarted(
                        tool_call_id=call.tool_call_id,
                        name=call.tool_name,
                        args=call.args_as_json_str(),
                    )
                )

    return handler


async def _deny_permission_resolver(request: PermissionRequest) -> PermissionDecision:
    """Deny safety-net for a child's ``resolve_permission`` — never reached, a read-only child
    never resolves to an ASK; denying is the safe default for an unattended child (ADR-0013 §5)."""
    logger.debug("subagent permission resolver denying tool=%s", request.tool_name)
    return PermissionDecision.deny(reason="A subagent runs read-only with no interactive approver.")


async def run_subagent(
    ctx: RunContext[AgentDeps],
    persona: str,
    prompt: str | list[Any],
    *,
    output_type: Any = None,
    message_history: list[ModelMessage] | None = None,
) -> AgentRunResult[Any]:
    """Run ONE subagent on ``persona`` with ``prompt`` and return its run result (ADR-0013 §5-8).

    Raises :class:`ValueError` unless the persona declares ``subagent: true``: a primary agent is
    never run as a child. The child gets FRESH deps: the parent's ``cwd``, ``harness_home`` and
    ``context_window_tokens``, a new gate in BYPASS, the deny resolvers and ``active_agent=persona``.
    Under the per-loop semaphore it re-enters the installed main Agent with a nested ``agent.run()``,
    capped by ``settings.subagent_max_requests``. The parent's usage is not passed in.

    ``output_type`` is passed to the run only when it is not ``None`` (a structured answer);
    ``message_history`` lets a caller continue an earlier child run. Exceptions propagate.
    """
    # Lazy imports: ``load_agent`` would form a tools -> agents -> tools cycle at module load.
    from decode.agents.loader import load_agent
    from decode.permissions.gate import PermissionGate
    from decode.tools.askuser import deny_user_question_resolver

    child_agent = load_agent(persona)
    if not child_agent.subagent:
        raise ValueError(f"agent {persona!r} is not a subagent (it must declare subagent: true)")

    # ponytail: one child per call, so every child is labelled 1; pass a real index if a fan-out returns.
    child_emit = _make_child_emit(ctx.deps, 1)
    child_deps = AgentDeps(
        cwd=ctx.deps.cwd,
        harness_home=ctx.deps.harness_home,
        emit=child_emit,
        # A FRESH gate in BYPASS: no harness loop resolves a child's deferred approval, so its
        # tools must run inline (never raise ApprovalRequired) — ADR-0013 §2,5.
        gate=PermissionGate(mode=PermissionMode.BYPASS),
        resolve_permission=_deny_permission_resolver,
        resolve_user_question=deny_user_question_resolver,
        active_agent=child_agent,
        # Inherited, never re-resolved: the child reuses the parent's Agent and therefore its model
        # (ADR-0013 §6), so its window is the parent's.
        context_window_tokens=ctx.deps.context_window_tokens,
    )
    # ``output_type`` only when given: without it the run keeps the Agent's own output type.
    extra: dict[str, Any] = {} if output_type is None else {"output_type": output_type}

    logger.debug("running subagent %r (prompt=%r)", persona, prompt)
    async with _semaphore():
        return await _require_main_agent().run(
            prompt,
            deps=child_deps,
            usage_limits=UsageLimits(request_limit=settings.subagent_max_requests),
            # The child's live tool-call feed: a nested ``run()`` bypasses decode's loop, so this is
            # the only place its calls exist.
            event_stream_handler=_make_child_stream_handler(child_emit),
            message_history=message_history,
            # A child here makes one request. Storing its prompt in the cache costs a quarter more
            # and nothing reads it again, so the automatic caching is off; a CachePoint that the
            # caller puts in the prompt still works.
            model_settings={
                "anthropic_cache_instructions": False,
                "anthropic_cache_tool_definitions": False,
                "anthropic_cache_messages": False,
            },  # type: ignore[typeddict-unknown-key]
            **extra,
        )
