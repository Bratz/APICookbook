"""Unit tests for the ``decode`` CLI entrypoint.

``CliRunner`` feeds an empty stdin, so the REPL hits EOF (Ctrl-D) immediately and exits
cleanly without ever issuing a model request — no network. The agent is *built* at startup
(construction is offline), which needs an Anthropic key, so each test injects a dummy one via
the settings the factory reads.
"""

import subprocess
import sys

import pytest
from click.testing import CliRunner
from pydantic import SecretStr

from decode import cli as cli_mod
from decode.cli import cli


@pytest.fixture(autouse=True)
def _dummy_provider_config(mocker):
    """Seed the Anthropic key so the startup guard passes and construction succeeds (offline)."""
    mocker.patch.object(cli_mod.settings, "anthropic_api_key", SecretStr("test-key"))


def test_bare_decode_prints_help_and_exits_zero():
    result = CliRunner().invoke(cli, [])
    assert result.exit_code == 0
    assert "run" in result.output


def test_run_is_the_only_subcommand():
    """APICookbook fork (ADR-0024): ``run`` stays; the REPL, ``remote`` and ``sessions`` are gone."""
    assert set(cli.commands) == {"run"}


def test_importing_the_cli_does_not_import_a_sandbox_backend():
    """The default (``none``) REPL pulls in no sandbox backend module at all (ADR-0011 §4).

    The backends are imported **lazily**, only when ``SANDBOX_MODE`` selects one — so importing
    ``decode.cli`` (the REPL path, ``none`` by default) must never pull docker wiring in. A
    fresh interpreter keeps the check honest regardless of the rest of the suite.
    """

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import decode.cli, sys; assert 'decode.sandbox.docker_backend' not in sys.modules",
        ],
        capture_output=True,
        text=True,
    )

    assert proc.returncode == 0, proc.stderr


# the startup guards: ``_provider_config_error()`` / ``_sandbox_config_error()`` return ONE friendly
# line (or ``None``); the CLI-level tests below prove the exit code + no-traceback behaviour.


def test_sandbox_config_error_none_returns_none_and_runs_no_probe(mocker):
    mocker.patch.object(cli_mod.settings, "sandbox_mode", "none")
    docker_probe = mocker.patch("decode.cli._docker_daemon_reachable")

    assert cli_mod._sandbox_config_error() is None
    docker_probe.assert_not_called()


# task 071: the docker daemon-reachability probe (missing binary / non-zero / timeout)


# task 071: the sandbox guard in the REPL startup chain (friendly line, no traceback)


# task 082: the Workspace repo resolution + the none-mode guard (ADR-0012 §3)
#
# ``_resolve_sandbox_repo`` (--repo > SANDBOX_REPO > None) and ``_sandbox_repo_config_error`` (a repo
# requested while SANDBOX_MODE=none is a config error) are the decidable helpers; the CLI-level tests
# below prove the exit code + no-traceback behaviour and the flag threading into ``run_app``.


def test_resolve_sandbox_repo_flag_wins_over_the_setting(mocker):
    mocker.patch.object(cli_mod.settings, "sandbox_repo", "https://from.env/repo.git")

    assert cli_mod._resolve_sandbox_repo("/flag/repo") == "/flag/repo"


def test_resolve_sandbox_repo_falls_back_to_the_setting(mocker):
    mocker.patch.object(cli_mod.settings, "sandbox_repo", "https://from.env/repo.git")

    assert cli_mod._resolve_sandbox_repo(None) == "https://from.env/repo.git"


def test_resolve_sandbox_repo_none_when_neither_is_set(mocker):
    mocker.patch.object(cli_mod.settings, "sandbox_repo", "")  # the default (unset)

    assert cli_mod._resolve_sandbox_repo(None) is None


def test_sandbox_repo_config_error_repo_in_none_mode_returns_the_message(mocker):
    mocker.patch.object(cli_mod.settings, "sandbox_mode", "none")

    msg = cli_mod._sandbox_repo_config_error("/some/repo")

    assert msg is not None
    assert "--repo/SANDBOX_REPO" in msg
    assert "SANDBOX_MODE=docker" in msg
    assert ".env.example" in msg


def test_sandbox_repo_config_error_repo_in_a_sandbox_mode_returns_none(mocker):
    mocker.patch.object(cli_mod.settings, "sandbox_mode", "docker")

    assert cli_mod._sandbox_repo_config_error("/some/repo") is None


def test_sandbox_repo_config_error_no_repo_returns_none(mocker):
    mocker.patch.object(cli_mod.settings, "sandbox_mode", "none")

    assert cli_mod._sandbox_repo_config_error(None) is None


def test_cli_repo_and_local_flags_are_documented():
    result = CliRunner().invoke(cli, ["run", "--help"])

    assert result.exit_code == 0
    assert "--repo" in result.output
    assert "--local" in result.output


# --version flag


def test_cli_version_option_exists():
    """`--version` is registered on the CLI group and exits cleanly."""
    result = CliRunner().invoke(cli, ["--version"])
    assert result.exit_code == 0
    assert "decode" in result.output
    assert "0.1.0" in result.output


def test_version_option_does_not_trigger_startups():
    """--version exits before any startup guards or env checks — pure metadata."""
    # Even with no provider configured, --version must succeed (no real provider key needed).
    result = CliRunner().invoke(cli, ["--version"])
    assert result.exit_code == 0
    assert "ANTHROPIC_API_KEY" not in result.output
    assert "Traceback" not in result.output


def test_provider_config_error_anthropic_missing_key_names_the_var(mocker):
    mocker.patch.object(cli_mod.settings, "anthropic_api_key", SecretStr(""))
    assert "ANTHROPIC_API_KEY" in cli_mod._provider_config_error()


def test_provider_config_error_anthropic_present_returns_none(mocker):
    mocker.patch.object(cli_mod.settings, "anthropic_api_key", SecretStr("test-key"))
    assert cli_mod._provider_config_error() is None


def test_sandbox_config_error_docker_unreachable_returns_the_docker_line(mocker):
    mocker.patch.object(cli_mod.settings, "sandbox_mode", "docker")
    mocker.patch("decode.cli._docker_daemon_reachable", return_value=False)

    msg = cli_mod._sandbox_config_error()

    assert msg is not None
    assert "SANDBOX_MODE=docker" in msg
    assert "Docker daemon" in msg
    assert ".env.example" in msg


def test_sandbox_config_error_docker_reachable_returns_none(mocker):
    """Presence, not correctness: a reachable-but-fake docker probe passes the guard (AC)."""
    mocker.patch.object(cli_mod.settings, "sandbox_mode", "docker")
    mocker.patch("decode.cli._docker_daemon_reachable", return_value=True)

    assert cli_mod._sandbox_config_error() is None


def test_docker_daemon_reachable_true_on_zero_exit(mocker):
    mocker.patch("decode.cli.subprocess.run", return_value=mocker.Mock(returncode=0))

    assert cli_mod._docker_daemon_reachable() is True


def test_docker_daemon_reachable_false_on_nonzero_exit(mocker):
    mocker.patch("decode.cli.subprocess.run", return_value=mocker.Mock(returncode=1))

    assert cli_mod._docker_daemon_reachable() is False


def test_docker_daemon_reachable_false_when_binary_missing(mocker):
    mocker.patch("decode.cli.subprocess.run", side_effect=FileNotFoundError)

    assert cli_mod._docker_daemon_reachable() is False


def test_docker_daemon_reachable_false_on_timeout(mocker):
    import subprocess

    mocker.patch(
        "decode.cli.subprocess.run",
        side_effect=subprocess.TimeoutExpired(cmd="docker info", timeout=1.0),
    )

    assert cli_mod._docker_daemon_reachable() is False
