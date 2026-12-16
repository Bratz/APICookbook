"""The ``decode`` CLI entrypoint: ``decode run "<task>"``.

Thin by design: it bootstraps logging, then hands off to the headless runtime.
``init_logger()`` runs at module level before any other project import.
"""

from __future__ import annotations

from decode.logging import init_logger

init_logger()

import logging  # noqa: E402
from pathlib import Path  # noqa: E402

import click  # noqa: E402
from pydantic_ai.exceptions import UsageLimitExceeded  # noqa: E402

from decode.config.settings import settings  # noqa: E402

logger = logging.getLogger(__name__)

# Friendly line when no Anthropic key is configured, instead of a raw provider error (ADR-0002 §1).
_NO_KEY_MESSAGE = (
    "Decode: set ANTHROPIC_API_KEY in your environment or .env to start (see .env.example)."
)

# Friendly line when ``decode run`` is invoked with RUNTIME_ENABLED=false (ADR-0019 §1).
_RUNTIME_DISABLED_MESSAGE = (
    "Decode: the headless runtime is disabled — set RUNTIME_ENABLED=true in your environment "
    "or .env to use `decode run` (see .env.example)."
)

# Friendly line when a headless run hits its request ceiling (``--max-requests`` /
# ``RUNTIME_MAX_REQUESTS``): the run has no answer.
_MAX_REQUESTS_MESSAGE = (
    "Decode: the run stopped at its request ceiling ({detail}). Re-run with a larger "
    "--max-requests (or RUNTIME_MAX_REQUESTS) if the task needs more."
)


def _runtime_config_preflight() -> str | None:
    """The headless guard chain for ``decode run``; the FIRST friendly error line, or None.

    The Anthropic key first (presence only: a wrong key fails at the first model request), then
    ``RUNTIME_ENABLED`` — a disabled runtime never builds an agent.
    """
    if not settings.anthropic_api_key.get_secret_value():
        logger.debug("no Anthropic key; refusing to run")
        return _NO_KEY_MESSAGE

    if not settings.runtime_enabled:
        logger.debug("runtime disabled; refusing to run")
        return _RUNTIME_DISABLED_MESSAGE

    return None


@click.group(invoke_without_command=True)
@click.version_option(version=__import__("decode").__version__, prog_name="decode")
@click.pass_context
def cli(ctx: click.Context) -> None:
    """Decode, APICookbook fork: runs one task headlessly (``decode run "<task>"``).

    The interactive terminal REPL was removed in the fork (docs/decode-fork-plan.md): the runner
    service drives the agent through ``decode run``.
    """
    if ctx.invoked_subcommand is None:
        click.echo(ctx.get_help())


@cli.command("run")
@click.argument("task", required=False)
@click.option(
    "--model",
    "model",
    default=None,
    metavar="ID",
    help=("Override the Claude model id for this run; defaults to ANTHROPIC_MODEL."),
)
@click.option(
    "--max-requests",
    "max_requests",
    default=None,
    type=click.IntRange(min=1),
    metavar="N",
    help="Stop the run after N model requests (one friendly line, non-zero exit); overrides "
    "RUNTIME_MAX_REQUESTS. Unset = unbounded. A cron or webhook run has nobody watching its bill.",
)
@click.option(
    "--summary-json",
    "summary_json",
    default=None,
    metavar="PATH",
    type=click.Path(dir_okay=False, path_type=Path),
    help="Write this run's summary (session id, exit reason, requests, tokens, cost, output) as "
    "ONE JSON object at PATH; parent dirs are created. Nothing else changes.",
)
@click.option(
    "--events-jsonl",
    "events_jsonl",
    default=None,
    metavar="PATH",
    type=click.Path(dir_okay=False, path_type=Path),
    help="Append each step (tool call, tool result) to PATH as one JSON line while the run works, "
    "so a watcher can stream it. Nothing else changes.",
)
def run(
    task: str | None,
    model: str | None,
    max_requests: int | None,
    summary_json: Path | None,
    events_jsonl: Path | None,
) -> None:
    """Run a single TASK headlessly, then print the agent's answer (ADR-0019 §1).

    TASK is required: with none, ``decode run`` exits non-zero with one line saying so.

    ``--model ID`` overrides the Claude model id for this run. Presence, not correctness: a wrong
    id fails at the first model request.

    ``--max-requests N`` caps the run at N model requests (else ``RUNTIME_MAX_REQUESTS``, else
    unbounded): past the cap the run stops with one friendly stderr line and a non-zero exit.

    ``--summary-json PATH`` additionally writes ONE JSON object describing the run — session id,
    exit reason (``completed`` / ``request_limit`` / ``error``), requests, tokens, cost and the
    final answer (ADR-0022 §1); stdout, stderr and the exit code are untouched, and a write
    failure is a log line only.

    The agent's answer prints on **stdout** and nothing else does, so a piped ``decode run`` yields
    exactly the answer; diagnostics go to stderr.

    Guards (friendly line on stderr, non-zero exit): the Anthropic key, then ``RUNTIME_ENABLED``.
    """
    # Settle "which task?" before any guard reads config.
    from decode.runtime.task_inputs import WorkerTaskInputError, resolve_task_and_model

    try:
        task, model = resolve_task_and_model(task, model)
    except WorkerTaskInputError as exc:
        logger.debug("no runnable task for `decode run`; refusing to start", exc_info=True)
        click.echo(f"Decode: {exc}", err=True)
        raise click.exceptions.Exit(1) from exc

    # The headless guard chain; any failure exits non-zero here, before any agent is built.
    config_error = _runtime_config_preflight()
    if config_error is not None:
        click.echo(config_error, err=True)
        raise click.exceptions.Exit(1)

    from decode.runtime import run_headless_task

    logger.debug(
        "decode run starting (task=%r, model=%r, max_requests=%r, summary_json=%r)",
        task,
        model,
        max_requests,
        summary_json,
    )
    try:
        output = run_headless_task(
            task,
            model=model,
            max_requests=max_requests,
            summary_json=summary_json,
            events_jsonl=events_jsonl,
        )
    except UsageLimitExceeded as exc:
        # The request ceiling (``--max-requests`` / ``RUNTIME_MAX_REQUESTS``) fired: the run has
        # no final answer, so stdout stays empty and the one stderr line says which cap and why (ADR-0019 §1).
        logger.warning("decode run stopped at its request ceiling", exc_info=True)
        click.echo(_MAX_REQUESTS_MESSAGE.format(detail=exc), err=True)
        raise click.exceptions.Exit(1) from exc
    click.echo(output)  # stdout: only the clean agent answer (pipe-safe)


if __name__ == "__main__":
    cli()
