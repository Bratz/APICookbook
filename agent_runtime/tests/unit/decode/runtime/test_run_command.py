"""``decode run "<task>"`` — the headless subcommand end to end (ADR-0019 §1).

Drives the real Click ``run`` subcommand through ``CliRunner`` with the runner boundary swapped at
``decode.runtime.headless.run_headless_task``. Covers the UX contract: stdout carries ONLY the
agent's answer (pipe-safe), ``--model`` threads through, and the pre-flight guard chain — provider
config, then sandbox backend — each a friendly stderr line + non-zero exit that never builds an
agent.
"""

from __future__ import annotations

import pytest
from click.testing import CliRunner
from pydantic import SecretStr

import decode.cli as cli_mod
import decode.runtime.headless as runtime_mod
from decode.cli import cli


@pytest.fixture
def _provider_ok(monkeypatch):
    """Seed the Anthropic key so the ``decode run`` provider guard passes (offline)."""
    monkeypatch.setattr(cli_mod.settings, "anthropic_api_key", SecretStr("test-key"))


def _recording_runner(monkeypatch, text: str) -> dict[str, object]:
    """Replace the headless runner with a fake recording its kwargs; it returns ``text``.

    The cli imports the runner lazily (``from decode.runtime.headless import run_headless_task``),
    so patching the attribute on ``decode.runtime.headless`` is what the ``run`` body resolves at call time.
    """
    captured: dict[str, object] = {}

    def _fake(task: str, **kwargs: object) -> str:
        captured["task"] = task
        captured.update(kwargs)
        return text

    monkeypatch.setattr(runtime_mod, "run_headless_task", _fake)
    return captured


def _no_runner_tripwire(monkeypatch) -> None:
    """Make the runner blow up if reached — a tripped guard must exit before any agent is built."""

    def _tripwire(*_args, **_kwargs):
        raise AssertionError("no agent may be built when a startup guard trips")

    monkeypatch.setattr(runtime_mod, "run_headless_task", _tripwire)


# --- the happy path: the answer, on stdout, and nothing else ------------------------------------


def test_run_command_prints_the_agents_output(monkeypatch, _provider_ok):
    _recording_runner(monkeypatch, "the headless answer")

    result = CliRunner().invoke(cli, ["run", "summarize the cli module"])

    assert result.exit_code == 0
    assert "the headless answer" in result.stdout


def test_run_stdout_is_exactly_the_answer_and_stderr_is_silent(monkeypatch, _provider_ok):
    """AC3: a piped ``decode run`` yields the answer alone — the exec_id/replay hints are gone."""
    _recording_runner(monkeypatch, "the piped answer")

    result = CliRunner().invoke(cli, ["run", "summarize the module"])

    assert result.exit_code == 0
    assert result.stdout == "the piped answer\n"
    assert result.stderr == ""


def test_run_threads_the_task_and_defaults_into_the_runner(monkeypatch, _provider_ok):
    captured = _recording_runner(monkeypatch, "answer")

    result = CliRunner().invoke(cli, ["run", "list the files"])

    assert result.exit_code == 0
    assert captured["task"] == "list the files"
    assert captured["model"] is None
    assert captured["max_requests"] is None


# --- the request ceiling: --max-requests ----------------------------------------------------------


def test_run_max_requests_flag_threads_into_the_runner(monkeypatch, _provider_ok):
    captured = _recording_runner(monkeypatch, "answer")

    result = CliRunner().invoke(cli, ["run", "--max-requests", "40", "list the files"])

    assert result.exit_code == 0
    assert captured["max_requests"] == 40


def test_run_max_requests_must_be_a_positive_count(monkeypatch, _provider_ok):
    _no_runner_tripwire(monkeypatch)

    result = CliRunner().invoke(cli, ["run", "--max-requests", "0", "list the files"])

    assert result.exit_code != 0
    assert "--max-requests" in result.output


def test_run_past_the_ceiling_is_one_friendly_line_and_a_non_zero_exit(monkeypatch, _provider_ok):
    from pydantic_ai.exceptions import UsageLimitExceeded

    def _capped(*_args, **_kwargs):
        raise UsageLimitExceeded("The next request would exceed the request_limit of 3")

    monkeypatch.setattr(runtime_mod, "run_headless_task", _capped)

    result = CliRunner().invoke(cli, ["run", "--max-requests", "3", "loop"])

    assert result.exit_code == 1
    assert result.stdout == ""  # no answer: stdout stays pipe-clean
    assert "Decode: the run stopped at its request ceiling" in result.stderr
    assert "request_limit of 3" in result.stderr
    assert "Traceback" not in result.stderr


def test_run_help_documents_the_max_requests_flag():
    result = CliRunner().invoke(cli, ["run", "--help"])

    assert result.exit_code == 0
    assert "--max-requests" in result.output


def test_run_without_a_task_is_a_friendly_line(monkeypatch, _provider_ok):
    """AC1: no task arg → ONE stderr line and a non-zero exit, no agent built."""
    _no_runner_tripwire(monkeypatch)

    result = CliRunner().invoke(cli, ["run"])

    assert result.exit_code != 0
    assert "TASK" in result.stderr
    assert "Traceback" not in result.stderr
    assert result.stdout == ""


def test_run_strips_the_task_and_a_blank_model_means_the_default(monkeypatch, _provider_ok):
    captured = _recording_runner(monkeypatch, "answer")

    assert CliRunner().invoke(cli, ["run", "--model", "  ", "  list the files \n"]).exit_code == 0
    assert captured["task"] == "list the files"
    assert captured["model"] is None

    _no_runner_tripwire(monkeypatch)
    result = CliRunner().invoke(cli, ["run", "   "])
    assert result.exit_code == 1
    assert result.stderr.startswith("Decode: decode run needs a TASK")


# --- the deleted surfaces: `decode replay` and `decode run --hitl` -------------------------------


def test_replay_command_no_longer_exists():
    """AC2: the what-if replay CLI died with the flow — Click reports no such command."""
    assert "replay" not in cli.commands

    result = CliRunner().invoke(cli, ["replay", "exec-123", "--from", "some_checkpoint"])

    assert result.exit_code != 0
    assert "No such command" in result.stderr


def test_run_hitl_flag_no_longer_exists(monkeypatch, _provider_ok):
    """AC2: HITL is removed, not deferred — upstream has no wait primitive (ADR-0019 §1)."""
    _no_runner_tripwire(monkeypatch)

    result = CliRunner().invoke(cli, ["run", "--hitl", "create config.toml"])

    assert result.exit_code != 0
    assert "No such option" in result.stderr


def test_run_help_no_longer_advertises_waits_or_replay():
    result = CliRunner().invoke(cli, ["run", "--help"])

    assert result.exit_code == 0
    assert "--hitl" not in result.output
    assert "replay" not in result.output.lower()


# --- the model override ---------------------------------------------------------------------------


def test_run_help_documents_the_model_flag():
    result = CliRunner().invoke(cli, ["run", "--help"])

    assert result.exit_code == 0
    assert "--model" in result.output
    assert "claude-opus-5-5" in result.output  # the help's example model id
    assert "ANTHROPIC_MODEL" in result.output  # names the default it overrides


def test_run_model_flag_threads_the_override_to_the_runner(monkeypatch, _provider_ok):
    captured = _recording_runner(monkeypatch, "the overridden answer")

    result = CliRunner().invoke(cli, ["run", "--model", "claude-opus-5-5", "refactor the parser"])

    assert result.exit_code == 0
    assert captured["model"] == "claude-opus-5-5"
    assert "the overridden answer" in result.stdout


# --- the guard chain: one friendly stderr line, non-zero exit, no agent built ---------------------


def test_run_command_provider_guard_fires_without_a_key(monkeypatch):
    monkeypatch.setattr(cli_mod.settings, "anthropic_api_key", SecretStr(""))
    _no_runner_tripwire(monkeypatch)

    result = CliRunner().invoke(cli, ["run", "do it"])

    assert result.exit_code != 0
    assert "ANTHROPIC_API_KEY" in result.stderr


# The sandbox backend guard shares the `decode run` pre-flight (ADR-0011 §1). The probes are PATCHED
# (no real docker daemon); ``sandbox_mode`` is pinned ``none`` suite-wide (rootdir
# conftest), overridden per test here.


def test_run_sandbox_none_default_runs_no_probe_and_runs_the_task(monkeypatch, _provider_ok):
    calls = {"docker": 0}

    def _docker() -> bool:
        calls["docker"] += 1
        return False

    monkeypatch.setattr(cli_mod, "_docker_daemon_reachable", _docker)
    _recording_runner(monkeypatch, "the headless answer")

    result = CliRunner().invoke(cli, ["run", "summarize the module"])

    assert result.exit_code == 0
    assert "the headless answer" in result.stdout
    assert calls == {"docker": 0}  # none mode probes nothing


# --- `--summary-json`: the Benchmark Job's ground truth (ADR-0022 §1) ----------------------------


def test_run_help_documents_the_summary_json_flag():
    result = CliRunner().invoke(cli, ["run", "--help"])

    assert result.exit_code == 0
    assert "--summary-json" in result.output


def test_summary_json_is_threaded_into_the_runner_as_a_path(monkeypatch, _provider_ok, tmp_path):
    captured = _recording_runner(monkeypatch, "the answer")
    target = tmp_path / "trial" / "summary.json"

    result = CliRunner().invoke(cli, ["run", "--summary-json", str(target), "do it"])

    assert result.exit_code == 0
    assert captured["summary_json"] == target
    assert result.stdout == "the answer\n"  # stdout is unchanged: the answer alone


def test_without_the_flag_the_runner_gets_no_summary_path(monkeypatch, _provider_ok):
    captured = _recording_runner(monkeypatch, "the answer")

    assert CliRunner().invoke(cli, ["run", "do it"]).exit_code == 0
    assert captured["summary_json"] is None


def test_run_sandbox_docker_unreachable_is_a_friendly_line_no_agent(monkeypatch, _provider_ok):
    monkeypatch.setattr(cli_mod.settings, "sandbox_mode", "docker")
    monkeypatch.setattr(cli_mod, "_docker_daemon_reachable", lambda: False)
    _no_runner_tripwire(monkeypatch)

    result = CliRunner().invoke(cli, ["run", "list the files"])

    assert result.exit_code != 0
    assert "SANDBOX_MODE=docker" in result.stderr
    assert "Docker daemon" in result.stderr
    assert "Traceback" not in result.stderr
