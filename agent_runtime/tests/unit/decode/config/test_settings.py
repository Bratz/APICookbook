from pathlib import Path

import pytest
from pydantic import ValidationError

from decode.config import settings as singleton
from decode.config.settings import Settings

# Each *_ENV_VARS tuple below is cleared in default/.env tests so a developer's real
# environment cannot leak into the assertions.

# LSP / code intelligence vars (ADR-0007).
_LSP_ENV_VARS = (
    "LSP_ENABLED",
    "LSP_SERVER_COMMAND",
    "LSP_SERVER_ARGS",
    "LSP_DIAGNOSTICS_ON_EDIT",
    "LSP_REQUEST_TIMEOUT_S",
)

# Headless runtime vars (ADR-0019 §1). Only the master gate survives: the durable-flow knobs
# (RUNTIME_CHECKPOINT_STRATEGY / RUNTIME_WAIT_TIMEOUT_S) died with the flow.
_RUNTIME_ENV_VARS = ("RUNTIME_ENABLED",)

# Sandboxing vars (ADR-0011). The Credential-Proxy knobs are gone with the proxy (ADR-0016 §1) —
# a clean break: a retired key left in a ``.env`` is simply ignored (``extra="ignore"``).
_SANDBOX_ENV_VARS = (
    "SANDBOX_MODE",
    "SANDBOX_IMAGE",
)

# Subagent tuning vars (ADR-0013).
_SUBAGENT_ENV_VARS = (
    "SUBAGENT_MAX_PARALLEL",
    "SUBAGENT_MAX_REQUESTS",
    "SUBAGENT_RESULT_MAX_BYTES",
)

def test_defaults(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_MODEL", raising=False)
    s = Settings(_env_file=None)
    assert s.anthropic_model == "claude-sonnet-5-5"
    assert s.max_output_lines == 2000
    assert s.max_output_bytes == 50_000
    assert s.memory_max_lines == 200
    assert s.memory_max_bytes == 25_000
    assert s.decode_dir == Path(".decode")
    assert s.anthropic_api_key.get_secret_value() == ""


def test_reads_env(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "secret123")
    monkeypatch.setenv("ANTHROPIC_MODEL", "claude-opus-5-5")
    s = Settings(_env_file=None)
    assert s.anthropic_api_key.get_secret_value() == "secret123"
    assert s.anthropic_model == "claude-opus-5-5"


def test_loads_values_from_a_dotenv_file(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_MODEL", raising=False)
    env = tmp_path / ".env"
    env.write_text("ANTHROPIC_API_KEY=sk-from-dotenv\nANTHROPIC_MODEL=claude-opus-5-5\n")
    s = Settings(_env_file=str(env))
    assert s.anthropic_api_key.get_secret_value() == "sk-from-dotenv"
    assert s.anthropic_model == "claude-opus-5-5"


def test_process_env_var_overrides_dotenv(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("ANTHROPIC_API_KEY=sk-from-dotenv\n")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-from-process-env")
    s = Settings(_env_file=str(env))
    assert s.anthropic_api_key.get_secret_value() == "sk-from-process-env"


@pytest.mark.parametrize("placeholder", ["changeme", "CHANGEME", " change-me ", "your-key-here"])
def test_placeholder_secret_reads_as_unset(tmp_path, monkeypatch, placeholder):
    """An unfilled ``.env.example`` value must fail the startup PRESENCE check, not a provider 400."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    env = tmp_path / ".env"
    env.write_text(f"ANTHROPIC_API_KEY={placeholder}\n")
    s = Settings(_env_file=str(env))
    assert s.anthropic_api_key.get_secret_value() == ""


def test_whitespace_only_secret_reads_as_unset(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "   ")
    s = Settings(_env_file=None)
    assert s.anthropic_api_key.get_secret_value() == ""


def test_scrub_leaves_a_real_key_alone(monkeypatch):
    """The scrub is an exact-literal match: a real key that merely CONTAINS one survives."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-changeme-not-really")
    s = Settings(_env_file=None)
    assert s.anthropic_api_key.get_secret_value() == "sk-changeme-not-really"


def test_scrub_covers_every_gated_secret(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "changeme")
    monkeypatch.setenv("SANDBOX_GIT_TOKEN", "changeme")
    s = Settings(_env_file=None)
    assert s.anthropic_api_key.get_secret_value() == ""
    assert s.sandbox_git_token is not None
    assert s.sandbox_git_token.get_secret_value() == ""


def test_unset_sandbox_git_token_stays_none(monkeypatch):
    """``None`` (never set) is distinct from a scrubbed empty and must survive the scrub."""
    monkeypatch.delenv("SANDBOX_GIT_TOKEN", raising=False)
    s = Settings(_env_file=None)
    assert s.sandbox_git_token is None


def test_secret_not_in_repr():
    s = Settings(_env_file=None, anthropic_api_key="topsecret")
    assert "topsecret" not in repr(s)


def test_module_singleton_is_settings_instance():
    assert isinstance(singleton, Settings)


def test_lsp_defaults(monkeypatch):
    for var in _LSP_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    s = Settings(_env_file=None)
    assert s.lsp_enabled is True
    assert s.lsp_server_command == "ty"
    assert s.lsp_server_args == ["server"]
    assert s.lsp_diagnostics_on_edit is True
    assert s.lsp_request_timeout_s == 10.0


def test_reads_lsp_vars_from_process_env(monkeypatch):
    monkeypatch.setenv("LSP_ENABLED", "false")
    monkeypatch.setenv("LSP_SERVER_COMMAND", "pylsp")
    monkeypatch.setenv("LSP_SERVER_ARGS", '["-v"]')
    monkeypatch.setenv("LSP_DIAGNOSTICS_ON_EDIT", "false")
    monkeypatch.setenv("LSP_REQUEST_TIMEOUT_S", "2.5")
    s = Settings(_env_file=None)
    assert s.lsp_enabled is False
    assert s.lsp_server_command == "pylsp"
    assert s.lsp_server_args == ["-v"]
    assert s.lsp_diagnostics_on_edit is False
    assert s.lsp_request_timeout_s == 2.5


def test_loads_lsp_vars_from_a_dotenv_file(tmp_path, monkeypatch):
    for var in _LSP_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    env = tmp_path / ".env"
    env.write_text(
        "LSP_ENABLED=false\n"
        "LSP_SERVER_COMMAND=pylsp\n"
        'LSP_SERVER_ARGS=["--check-parent-process"]\n'
        "LSP_DIAGNOSTICS_ON_EDIT=false\n"
        "LSP_REQUEST_TIMEOUT_S=5.0\n"
    )
    s = Settings(_env_file=str(env))
    assert s.lsp_enabled is False
    assert s.lsp_server_command == "pylsp"
    assert s.lsp_server_args == ["--check-parent-process"]
    assert s.lsp_diagnostics_on_edit is False
    assert s.lsp_request_timeout_s == 5.0


@pytest.mark.parametrize("bad", ["0", "-1.0"])
def test_rejects_a_non_positive_lsp_request_timeout(monkeypatch, bad):
    """A timeout <= 0 fails fast at load, not deep in a request (Field(gt=0))."""
    for var in _LSP_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("LSP_REQUEST_TIMEOUT_S", bad)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_runtime_defaults(monkeypatch):
    for var in _RUNTIME_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    s = Settings(_env_file=None)
    assert s.runtime_enabled is True


def test_reads_runtime_vars_from_process_env(monkeypatch):
    monkeypatch.setenv("RUNTIME_ENABLED", "false")
    s = Settings(_env_file=None)
    assert s.runtime_enabled is False


def test_loads_runtime_vars_from_a_dotenv_file(tmp_path, monkeypatch):
    for var in _RUNTIME_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    env = tmp_path / ".env"
    env.write_text("RUNTIME_ENABLED=false\n")
    s = Settings(_env_file=str(env))
    assert s.runtime_enabled is False


def test_stale_durable_flow_env_vars_are_silently_ignored(monkeypatch):
    """ADR-0019 §1 (clean break): the Durable Flow's knobs are deleted, not shimmed.

    An env / ``.env`` still carrying ``RUNTIME_CHECKPOINT_STRATEGY`` or ``RUNTIME_WAIT_TIMEOUT_S``
    must change nothing and print nothing — ``extra="ignore"`` swallows it and the fields are gone,
    so no reader can branch on them. A previously *invalid* value (rejected at load by the old
    ``Literal`` / ``gt=0`` validators) must now load cleanly for the same reason.
    """
    monkeypatch.setenv("RUNTIME_CHECKPOINT_STRATEGY", "hourly")
    monkeypatch.setenv("RUNTIME_WAIT_TIMEOUT_S", "-1.0")

    s = Settings(_env_file=None)

    surviving = {"runtime_enabled", "runtime_max_requests"}
    retired = [f for f in Settings.model_fields if f.startswith("runtime_") and f not in surviving]
    assert retired == []
    assert s.runtime_enabled is True  # the surviving gate is untouched by the stale entries


def test_runtime_max_requests_is_unbounded_by_default_and_a_positive_count_when_set(monkeypatch):
    """The headless request ceiling: unset = unbounded (REPL-identical); ``0`` is not a ceiling."""
    assert Settings(_env_file=None).runtime_max_requests is None

    monkeypatch.setenv("RUNTIME_MAX_REQUESTS", "200")
    assert Settings(_env_file=None).runtime_max_requests == 200

    monkeypatch.setenv("RUNTIME_MAX_REQUESTS", "0")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


# Sandboxing — config surface only; the default ``sandbox_mode="none"`` means no sandbox var is
# required to build ``Settings``.


def test_sandbox_defaults(monkeypatch):
    for var in _SANDBOX_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    s = Settings(_env_file=None)
    assert s.sandbox_mode == "none"
    assert s.sandbox_image == "ghcr.io/astral-sh/uv:python3.12-bookworm-slim"


def test_reads_sandbox_vars_from_process_env(monkeypatch):
    monkeypatch.setenv("SANDBOX_MODE", "docker")
    monkeypatch.setenv("SANDBOX_IMAGE", "python:3.13-slim")
    s = Settings(_env_file=None)
    assert s.sandbox_mode == "docker"
    assert s.sandbox_image == "python:3.13-slim"


def test_loads_sandbox_vars_from_a_dotenv_file(tmp_path, monkeypatch):
    for var in _SANDBOX_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    env = tmp_path / ".env"
    env.write_text("SANDBOX_MODE=docker\nSANDBOX_IMAGE=python:3.11-slim\n")
    s = Settings(_env_file=str(env))
    assert s.sandbox_mode == "docker"
    assert s.sandbox_image == "python:3.11-slim"


def test_a_retired_credential_proxy_key_in_a_dotenv_is_ignored(tmp_path, monkeypatch):
    """ADR-0016 §1 (clean break): a stale ``SANDBOX_CREDENTIAL_PROXY_ENABLED`` must not blow up.

    The knobs are deleted with no shim, so an old ``.env`` carrying them still loads — ``extra="ignore"``
    swallows the retired key exactly as ADR-0015 §9 handled its own — and the field is simply gone.
    """
    for var in _SANDBOX_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    env = tmp_path / ".env"
    env.write_text(
        "SANDBOX_MODE=docker\n"
        "SANDBOX_CREDENTIAL_PROXY_ENABLED=true\n"
        "SANDBOX_PROXY_IMAGE=mitmproxy/mitmproxy\n"
    )

    s = Settings(_env_file=str(env))

    assert s.sandbox_mode == "docker"
    assert not hasattr(s, "sandbox_credential_proxy_enabled")
    assert not hasattr(s, "sandbox_proxy_image")


@pytest.mark.parametrize("mode", ["none", "docker"])
def test_sandbox_mode_accepts_each_valid_literal(monkeypatch, mode):
    monkeypatch.setenv("SANDBOX_MODE", mode)
    s = Settings(_env_file=None)
    assert s.sandbox_mode == mode


def test_sandbox_mode_rejects_unknown_value(monkeypatch):
    """A value outside {none, docker} fails fast at load, not inside the seam (Literal)."""
    for var in _SANDBOX_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("SANDBOX_MODE", "firecracker")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


# Subagents


def test_subagent_defaults(monkeypatch):
    for var in _SUBAGENT_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    s = Settings(_env_file=None)
    assert s.subagent_max_parallel == 4  # concurrent-children cap (Gemini free-tier friendly)
    assert s.subagent_max_requests == 25  # per-child UsageLimits(request_limit=…) runaway cap
    assert s.subagent_result_max_bytes == 16_000  # the child-report truncation cap


def test_reads_subagent_vars_from_process_env(monkeypatch):
    monkeypatch.setenv("SUBAGENT_MAX_PARALLEL", "8")
    monkeypatch.setenv("SUBAGENT_MAX_REQUESTS", "50")
    monkeypatch.setenv("SUBAGENT_RESULT_MAX_BYTES", "32000")
    s = Settings(_env_file=None)
    assert s.subagent_max_parallel == 8
    assert s.subagent_max_requests == 50
    assert s.subagent_result_max_bytes == 32000


@pytest.mark.parametrize(
    "var", ["SUBAGENT_MAX_PARALLEL", "SUBAGENT_MAX_REQUESTS", "SUBAGENT_RESULT_MAX_BYTES"]
)
@pytest.mark.parametrize("bad", ["0", "-1"])
def test_rejects_non_positive_subagent_caps(monkeypatch, var, bad):
    """Each subagent cap <= 0 fails fast at load, not deep in a fan-out (Field(gt=0))."""
    for name in _SUBAGENT_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(var, bad)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


# .env.example drift is covered GLOBALLY (every field, both directions, no allowlist) by
# tests/unit/decode/config/test_env_example_drift.py — it subsumes the per-section
# ``test_env_example_lists_every_*_var`` guards that used to live here (ADR-0021).
#
# The "decode never imports kitaru unless recording is configured" invariant (ADR-0021 §5) is a
# fresh-subprocess import check in tests/unit/decode/test_cli.py.
