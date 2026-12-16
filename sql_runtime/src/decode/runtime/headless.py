"""The Headless Runner: one task, one ``asyncio.run`` around ``build_agent()`` (ADR-0019 §1).

* **ask_user**: with a SQL proxy set it reaches the user's page through the proxy; without one it
  is the headless no-op resolver. No pause beyond that wait.
* **SQL**: with ``SQL_PROXY_URL`` set the task is a SQL question and
  :func:`decode.sql_pipeline.run_question` is the whole run.
* **Request ceiling**: ``max_requests`` (``--max-requests``, else ``RUNTIME_MAX_REQUESTS``) bounds
  the run's model requests through pydantic-ai's ``UsageLimits``; past it the run raises
  :class:`~pydantic_ai.exceptions.UsageLimitExceeded`, which ``decode run`` turns into one friendly
  line and a non-zero exit. Unset = unbounded.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from pathlib import Path
from uuid import uuid4

from pydantic_ai import Agent, UsageLimits, capture_run_messages
from pydantic_ai.exceptions import UsageLimitExceeded
from pydantic_ai.messages import ModelMessage

from decode.agent.deps import AgentDeps
from decode.agent.factory import build_agent
from decode.config.settings import settings
from decode.entities import events
from decode.runtime.events import event_writer
from decode.runtime.summary import (
    ExitReason,
    build_summary,
    one_line,
    summarize_usage,
    write_summary,
)
from decode.tools.askuser import ask_through_proxy, deny_user_question_resolver

logger = logging.getLogger(__name__)


def _headless_emit(event: events.Event) -> None:
    """The headless event sink: events are only logged at debug level."""
    logger.debug("headless event: %s", type(event).__name__)


def _build_headless_agent(model: str | None = None) -> Agent[AgentDeps, str]:
    """The patchable runner seam around ``build_agent()`` (ADR-0019 §1).

    The one place the headless agent is constructed, so a test can swap in a scripted-model agent.
    ``model`` is the Model Override (``--model``): ``None`` reads the settings default.
    """
    return build_agent(model=model)


def _build_headless_deps() -> AgentDeps:
    """Construct the headless :class:`~decode.agent.deps.AgentDeps` (ADR-0019 §1).

    With a proxy set, ``ask_user`` reaches the user's page; elsewhere nobody can answer, so it maps
    to a ``ModelRetry`` instead of hanging.
    """
    return AgentDeps(
        emit=_headless_emit,
        resolve_user_question=ask_through_proxy
        if settings.sql_proxy_url
        else deny_user_question_resolver,
    )


def resolve_max_requests(flag: int | None) -> int | None:
    """The run's request ceiling: the ``--max-requests`` flag, else ``RUNTIME_MAX_REQUESTS``, else none.

    The flag is per run; the setting is the operator's default for every run (a cron job's, a
    webhook's). Either is a positive count — a ``None`` at both levels leaves the run unbounded.
    """
    return flag if flag is not None else settings.runtime_max_requests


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
    """Run ONE task to completion through the agent and return its final text (ADR-0019 §1).

    ``state`` is the caller's summary scratchpad (ADR-0022 §1): the captured message history, the
    output, how the run ended. It is filled in as the run goes, so the ``finally`` upstairs can
    report a run that never returned.
    """
    state = state if state is not None else _RunState()
    agent = _build_headless_agent(model)
    deps = _build_headless_deps()
    # ``capture_run_messages`` is the only source that survives a raising run: the result object
    # does not exist when the request ceiling fires or the provider errors, but the messages the
    # run DID exchange are already in this list, so the summary reports what was really spent
    # (ADR-0022 §1). Bound immediately — the list is mutated in place, and a copy taken after
    # the ``with`` would only ever run on the completed path.
    if settings.sql_proxy_url:
        # A SQL question: the pipeline (writer, static check, evaluator, run) is the whole run. Its
        # result is one JSON object, and it fails closed inside, so it does not raise.
        from decode.sql_pipeline import run_question

        return await run_question(
            task,
            agent=agent,
            deps=deps,
            events_jsonl=events_jsonl,
            max_requests=max_requests,
            messages=state.messages,
        )
    with capture_run_messages() as messages:
        state.messages = messages
        # APICookbook fork F2b: the step log the website streams; without it the call is upstream's.
        extra = {"event_stream_handler": event_writer(events_jsonl)} if events_jsonl else {}
        limits = UsageLimits(request_limit=max_requests) if max_requests is not None else None
        result = await agent.run(task, deps=deps, usage_limits=limits, **extra)
    return result.output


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
    concurrency story. A run that hits its ``max_requests`` ceiling raises
    :class:`~pydantic_ai.exceptions.UsageLimitExceeded` out of here for ``decode run`` to report.

    ``summary_json`` (``--summary-json``) writes ONE JSON object at the very end, in the ``finally``
    (ADR-0022 §1). Unset, nothing at all is written; a write failure is a logged warning and never
    touches the exit code.
    """
    session_id = str(uuid4())
    max_requests = resolve_max_requests(max_requests)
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
