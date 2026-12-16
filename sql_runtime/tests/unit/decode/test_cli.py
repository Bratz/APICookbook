"""Unit tests for the ``decode`` CLI entrypoint: the group, ``--version`` and the startup guard.

``decode run`` itself is driven in ``runtime/test_run_command.py``.
"""

from click.testing import CliRunner
from pydantic import SecretStr

from decode import cli as cli_mod
from decode.cli import cli


def test_bare_decode_prints_help_and_exits_zero():
    result = CliRunner().invoke(cli, [])
    assert result.exit_code == 0
    assert "run" in result.output


def test_run_is_the_only_subcommand():
    """APICookbook fork (ADR-0024): ``run`` stays; the REPL, ``remote`` and ``sessions`` are gone."""
    assert set(cli.commands) == {"run"}


def test_cli_version_option_exists():
    """`--version` is registered on the CLI group and exits cleanly."""
    result = CliRunner().invoke(cli, ["--version"])
    assert result.exit_code == 0
    assert "decode" in result.output
    assert "0.1.0" in result.output


def test_version_option_does_not_trigger_startups(mocker):
    """--version exits before any startup guards or env checks — pure metadata."""
    mocker.patch.object(cli_mod.settings, "anthropic_api_key", SecretStr(""))
    result = CliRunner().invoke(cli, ["--version"])
    assert result.exit_code == 0
    assert "ANTHROPIC_API_KEY" not in result.output
    assert "Traceback" not in result.output


def test_preflight_without_a_key_names_the_var(mocker):
    mocker.patch.object(cli_mod.settings, "anthropic_api_key", SecretStr(""))
    assert "ANTHROPIC_API_KEY" in cli_mod._runtime_config_preflight()


def test_preflight_with_a_key_returns_none(mocker):
    mocker.patch.object(cli_mod.settings, "anthropic_api_key", SecretStr("test-key"))
    mocker.patch.object(cli_mod.settings, "runtime_enabled", True)
    assert cli_mod._runtime_config_preflight() is None


def test_preflight_refuses_a_disabled_runtime(mocker):
    mocker.patch.object(cli_mod.settings, "anthropic_api_key", SecretStr("test-key"))
    mocker.patch.object(cli_mod.settings, "runtime_enabled", False)
    assert cli_mod._runtime_config_preflight() == cli_mod._RUNTIME_DISABLED_MESSAGE
