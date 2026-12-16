"""The Headless Runner: one task, one ``asyncio.run`` around ``build_agent()`` (ADR-0019 §1).

* **Bypass**: the run's mode is :data:`~decode.permissions.types.PermissionMode.BYPASS`, so every
  gated tool runs inline with no prompt. No wait, no pause, ever.
* **Workspace**: in a sandbox mode the tool scope is the warmed Workspace, while harness artifacts
  stay anchored to the launch cwd (ADR-0012 §3,6).
* **Request ceiling**: ``max_requests`` (``--max-requests``) bounds the run's model requests through
  pydantic-ai's ``UsageLimits``; past it the run raises
  :class:`~pydantic_ai.exceptions.UsageLimitExceeded`, which ``decode run`` turns into one friendly
  line and a non-zero exit. The ``finally`` still reaps the sandbox. Unset = unbounded.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from pathlib import Path
from uuid import uuid4

from pydantic_ai import Agent, DeferredToolRequests, UsageLimits, capture_run_messages
from pydantic_ai.exceptions import UsageLimitExceeded
from pydantic_ai.messages import ModelMessage

from decode.agent.deps import AgentDeps
from decode.agent.factory import build_agent
from decode.config.settings import settings
from decode.permissions.types import PermissionMode
from decode.runtime.events import event_writer
from decode.runtime.summary import (
    ExitReason,
    build_summary,
    one_line,
    summarize_usage,
    write_summary,
)
from decode.tools.askuser import deny_user_question_resolver
from decode.tools.bancs import ask_visitor
from decode.tools.bash import close_executor, warm_executor

logger = logging.getLogger(__name__)


def _build_headless_agent(model: str | None = None) -> Agent[AgentDeps, str | DeferredToolRequests]:
    """The patchable runner seam: ``build_agent()`` (ADR-0019 §1).

    The one place the headless agent is constructed, so a test can swap in a scripted-model agent.
    ``model`` is the Model Override (``--model``): ``None`` reads the settings default.
    """
    return build_agent(model=model)


def _build_headless_deps(cwd: Path) -> AgentDeps:
    """Construct the headless BYPASS :class:`~decode.agent.deps.AgentDeps` (ADR-0012 §6; ADR-0019 §1).

    ``cwd`` is the tool scope (the Workspace in a sandbox mode, else the launch cwd);
    ``harness_home`` always stays the launch cwd. The mode is BYPASS so every gated tool runs
    inline, and the ``ask_user`` resolver reaches the visitor (or, with no proxy, maps
    ``ask_user`` / ``exit_plan_mode`` to a ``ModelRetry`` instead of hanging).
    """
    home = Path.cwd()
    return AgentDeps(
        cwd=cwd,
        harness_home=home,
        mode=PermissionMode.BYPASS,
        # In a Build & run (a proxy is set) ask_user reaches the visitor's page; elsewhere nobody can answer.
        resolve_user_question=ask_visitor
        if settings.bancs_proxy_url
        else deny_user_question_resolver,
    )


async def _prepare_headless_tool_scope() -> Path:
    """The headless tool scope: the warmed Workspace in a sandbox mode, else cwd (ADR-0012 §3,6).

    The warm-up is best-effort: the first ``bash`` / file op retries lazily. A no-op in ``none``
    mode, so the sandbox import stays lazy.
    """
    if settings.sandbox_mode == "none":
        return Path.cwd()
    from decode.sandbox.workspace import workspace_dir

    workspace = workspace_dir(Path.cwd())
    try:
        await warm_executor(workspace)
    except Exception:
        logger.warning(
            "[sandbox] headless sandbox warm-up failed; degrading to lazy start", exc_info=True
        )
    return workspace


def _reap_executor() -> None:
    """Reap the run's sandbox executor at completion — best-effort (ADR-0011 §4).

    Runs the async teardown on a dedicated short-lived loop, after the run's own loop is closed:
    deliberately NOT :func:`asyncio.run`, which would reset the thread's current loop. A failure is
    logged, never raised. A no-op in ``none`` mode.
    """
    loop = asyncio.new_event_loop()
    try:
        loop.run_until_complete(close_executor())
    except Exception:
        logger.warning("headless sandbox teardown failed; continuing", exc_info=True)
    finally:
        loop.close()


@dataclass(slots=True)
class _RunState:
    """What the run's ``finally`` needs to write a summary, filled in as the run progresses.

    Mutable and shared across the ``asyncio.run`` boundary on purpose: ``run_headless_task``'s
    ``finally`` is outside the loop, and on the ``request_limit`` / ``error`` paths there is no
    result object to read. ``messages`` is the very list ``capture_run_messages`` mutates in place,
    so it holds whatever the run got through before it stopped. ``exit_reason`` starts at ``error``
    so an escape nobody classified still reports honestly.
    """

    messages: list[ModelMessage] = field(default_factory=list)
    output: str = ""
    exit_reason: ExitReason = "error"
    error: str | None = None


async def _run_task(
    task: str,
    *,
    model: str | None,
    max_requests: int | None = None,
    state: _RunState | None = None,
    events_jsonl: Path | None = None,
) -> str:
    """Run ONE task to completion through the bypass agent and return its final text (ADR-0019 §1).

    ``state`` is the caller's summary scratchpad (ADR-0022 §1): the captured message history, the
    output, how the run ended. It is filled in as the run goes, so the ``finally`` upstairs can
    report a run that never returned.
    """
    state = state if state is not None else _RunState()
    tool_scope = await _prepare_headless_tool_scope()
    agent = _build_headless_agent(model)
    deps = _build_headless_deps(tool_scope)
    # ``capture_run_messages`` is the only source that survives a raising run: the result object
    # does not exist when the request ceiling fires or the provider errors, but the messages the
    # run DID exchange are already in this list, so the summary reports what was really spent
    # (ADR-0022 §1). Bound immediately — the list is mutated in place, and a copy taken after
    # the ``with`` would only ever run on the completed path.
    with capture_run_messages() as messages:
        state.messages = messages
        # APICookbook fork F2b: the step log the website streams; without it the call is upstream's.
        extra = {"event_stream_handler": event_writer(events_jsonl)} if events_jsonl else {}
        limits = UsageLimits(request_limit=max_requests) if max_requests is not None else None
        result = await agent.run(task, deps=deps, usage_limits=limits, **extra)
    output = result.output
    if not isinstance(output, str):
        # Defensive: under BYPASS every tool runs inline, so a deferred request here is a bug.
        raise RuntimeError(
            "the headless runner expected text output but the agent deferred a tool call; "
            "BYPASS mode must run every tool inline (ADR-0019 §1)."
        )
    return output


def run_headless_task(
    task: str,
    *,
    model: str | None = None,
    max_requests: int | None = None,
    summary_json: Path | None = None,
    events_jsonl: Path | None = None,
) -> str:
    """Run ``task`` headlessly and return the agent's final text — the whole runtime (ADR-0019 §1).

    Sync by design: ``decode run`` is a Click command, and one ``asyncio.run`` is the entire
    concurrency story. The ``finally`` reaps the sandbox executor, on error too — and on a run that
    hit its ``max_requests`` ceiling, which raises
    :class:`~pydantic_ai.exceptions.UsageLimitExceeded` out of here for ``decode run`` to report.

    ``summary_json`` (``--summary-json``) writes ONE JSON object at the very end of that ``finally``
    (ADR-0022 §1). Unset, nothing at all is written; a write failure is a logged warning and never
    touches the exit code.
    """
    session_id = str(uuid4())
    logger.debug(
        "headless run starting (session_id=%s, model=%r, max_requests=%r)",
        session_id,
        model,
        max_requests,
    )
    state = _RunState()
    try:
        output = asyncio.run(
            _run_task(
                task,
                model=model,
                max_requests=max_requests,
                state=state,
                events_jsonl=events_jsonl,
            )
        )
    except UsageLimitExceeded:
        # The ceiling is not a failure: the run did exactly what it was told to do and stopped, so
        # the summary reports the spend and leaves ``error`` null (ADR-0022 §1).
        state.exit_reason = "request_limit"
        raise
    except BaseException as error:
        # Includes the KeyboardInterrupt a benchmark's agent-timeout sends: a run killed at its
        # deadline still owes the harness a summary of what it spent (ADR-0022 §4).
        state.error = one_line(error)
        raise
    else:
        state.exit_reason = "completed"
        state.output = output
        return output
    finally:
        _reap_executor()
        if summary_json is not None:
            write_summary(
                summary_json,
                build_summary(
                    session_id=session_id,
                    exit_reason=state.exit_reason,
                    error=state.error,
                    usage=summarize_usage(state.messages),
                    output=state.output,
                ),
            )
