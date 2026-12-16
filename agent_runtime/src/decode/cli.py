"""The ``decode`` CLI entrypoint.

Thin by design: it bootstraps logging, then (from task 002 onward) hands off to the
TUI + harness. ``init_logger()`` runs at module level before any other project import.
"""

from __future__ import annotations

from decode.logging import init_logger

init_logger()

import logging  # noqa: E402
import subprocess  # noqa: E402
from pathlib import Path  # noqa: E402

import click  # noqa: E402
from pydantic_ai.exceptions import UsageLimitExceeded  # noqa: E402

from decode.config.settings import settings  # noqa: E402

logger = logging.getLogger(__name__)

# Docker daemon reachability guard — presence only; fires in both the REPL and the headless
# pre-flight (ADR-0011 §1).
_SANDBOX_DOCKER_UNREACHABLE_MESSAGE = (
    "Decode: SANDBOX_MODE=docker but the Docker daemon is not reachable — start Docker and retry "
    "(see .env.example)."
)


# Deliberately short: a healthy local daemon answers near-instantly, and startup must not hang on it.
_DOCKER_PROBE_TIMEOUT_S = 5.0

# Friendly line when a headless run hits its request ceiling (``--max-requests``).
_MAX_REQUESTS_MESSAGE = (
    "Decode: the run stopped at its request ceiling ({detail}). Re-run with a larger "
    "--max-requests if the task needs more."
)

# The one friendly line for "no task".
_NO_TASK_MESSAGE = 'decode run needs a TASK to run: pass it as an argument (decode run "<task>").'


def _provider_config_error() -> str | None:
    """One friendly line if the Anthropic key is missing, else None (ADR-0005 §6).

    Presence only — never correctness (a wrong key fails at the first model request).
    """
    if not settings.anthropic_api_key.get_secret_value():
        return (
            "Decode: set ANTHROPIC_API_KEY in your environment or .env to start (see .env.example)."
        )
    return None


def _docker_daemon_reachable() -> bool:
    """True if the local Docker daemon answers a fast ``docker info`` probe (ADR-0011 §1).

    Shells out to the docker CLI (no SDK). Reachability, not correctness: a missing binary, a
    non-zero exit, or a probe timeout all mean "not reachable" — never a crash.
    """
    try:
        result = subprocess.run(
            ["docker", "info"],
            capture_output=True,
            timeout=_DOCKER_PROBE_TIMEOUT_S,
            check=False,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0


def _sandbox_config_error() -> str | None:
    """One friendly line if the selected Sandbox Mode's backend is unavailable, else None (ADR-0011 §1).

    Presence/reachability only, wired into both the REPL startup chain and the headless pre-flight;
    ``none`` (the default) runs no probe.
    """
    mode = settings.sandbox_mode
    if mode == "docker":
        if not _docker_daemon_reachable():
            return _SANDBOX_DOCKER_UNREACHABLE_MESSAGE
        return None
    return None  # ``none``: no probe, byte-identical to the LocalExecutor path.


def _runtime_config_preflight() -> str | None:
    """The headless guard chain for ``decode run``; the FIRST friendly error line, or None.

    The provider key guard first, then the sandbox backend guard.
    """
    config_error = _provider_config_error()
    if config_error is not None:
        logger.debug("provider misconfigured; refusing to run")
        return config_error

    sandbox_error = _sandbox_config_error()
    if sandbox_error is not None:
        logger.debug("sandbox backend %s unavailable; refusing to run", settings.sandbox_mode)
        return sandbox_error

    return None


@click.group(invoke_without_command=True)
@click.version_option(version=__import__("decode").__version__, prog_name="decode")
@click.pass_context
def cli(ctx: click.Context) -> None:
    """Decode, APICookbook fork: runs one task headlessly (``decode run "<task>"``).

    The interactive terminal REPL was removed in the fork (docs/decode-fork-plan.md): the website
    drives the agent through ``decode run`` on the sandbox host.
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
    help=("Model id for this run, e.g. claude-opus-5-5 (default: ANTHROPIC_MODEL)."),
)
@click.option(
    "--max-requests",
    "max_requests",
    default=None,
    type=click.IntRange(min=1),
    metavar="N",
    help="Stop the run after N model requests (one friendly line, non-zero exit). "
    "Unset = unbounded. A cron or webhook run has nobody watching its bill.",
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

    ``decode run "<task>"`` builds the agent and drives it to completion in one ``asyncio.run``.
    Every gated tool runs inline with no prompt (the mode is bypass).

    TASK is required: with none, ``decode run`` exits non-zero with one line saying so.

    ``--model ID`` overrides the Claude model id for this run. Presence, not correctness: a wrong
    model id is not validated here (matching the key guard) — it fails at the first model request.

    ``--max-requests N`` caps the run at N model requests (unset = unbounded): past the cap the run
    stops with one friendly stderr line and a non-zero exit.

    ``--summary-json PATH`` additionally writes ONE JSON object describing the run — session id,
    exit reason (``completed`` / ``request_limit`` / ``error``), requests, tokens, cost and the final
    answer. The run's stdout, stderr and exit code are untouched, and a write failure is a log line
    only.

    The agent's answer prints on **stdout** and nothing else does, so a piped ``decode run`` yields
    exactly the answer; diagnostics go to stderr.

    Guards (one friendly line on stderr, non-zero exit): the provider config guard, then the
    sandbox backend guard.
    """
    task = (task or "").strip()
    if not task:
        logger.debug("no runnable task for `decode run`; refusing to start")
        click.echo(f"Decode: {_NO_TASK_MESSAGE}", err=True)
        raise click.exceptions.Exit(1)
    model = (model or "").strip() or None

    # The headless guard chain; any failure exits non-zero here, before any agent is built.
    config_error = _runtime_config_preflight()
    if config_error is not None:
        click.echo(config_error, err=True)
        raise click.exceptions.Exit(1)

    from decode.runtime.headless import run_headless_task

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
        # The request ceiling fired: the run has no final answer, so stdout stays empty and the one
        # stderr line says which cap (ADR-0019 §1).
        logger.warning("decode run stopped at its request ceiling", exc_info=True)
        click.echo(_MAX_REQUESTS_MESSAGE.format(detail=exc), err=True)
        raise click.exceptions.Exit(1) from exc
    click.echo(output)  # stdout: only the clean agent answer (pipe-safe)


if __name__ == "__main__":
    cli()
