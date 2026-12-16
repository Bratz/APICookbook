import pytest
from pydantic import ValidationError

from decode.config import settings as singleton
from decode.config.settings import Settings

# Cleared in the default tests so a developer's real environment cannot leak into the assertions.
_ANTHROPIC_ENV_VARS = ("ANTHROPIC_API_KEY", "ANTHROPIC_MODEL", "ANTHROPIC_EFFORT")


def test_defaults(monkeypatch):
    for var in _ANTHROPIC_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    s = Settings(_env_file=None)
    assert s.anthropic_model == "claude-sonnet-5-5"
    assert s.anthropic_effort == "medium"
    assert s.anthropic_api_key.get_secret_value() == ""
    assert s.active_model == "claude-sonnet-5-5"


def test_reads_env(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "secret123")
    monkeypatch.setenv("ANTHROPIC_MODEL", "claude-other-model")
    s = Settings(_env_file=None)
    assert s.anthropic_api_key.get_secret_value() == "secret123"
    assert s.active_model == "claude-other-model"


def test_loads_values_from_a_dotenv_file(tmp_path, monkeypatch):
    for var in _ANTHROPIC_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    env = tmp_path / ".env"
    env.write_text("ANTHROPIC_API_KEY=sk-from-dotenv\nANTHROPIC_MODEL=claude-other-model\n")
    s = Settings(_env_file=str(env))
    assert s.anthropic_api_key.get_secret_value() == "sk-from-dotenv"
    assert s.anthropic_model == "claude-other-model"


def test_process_env_var_overrides_dotenv(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text("ANTHROPIC_API_KEY=sk-from-dotenv\n")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-from-process-env")
    s = Settings(_env_file=str(env))
    assert s.anthropic_api_key.get_secret_value() == "sk-from-process-env"


def test_retired_provider_and_sandbox_vars_are_ignored(tmp_path, monkeypatch):
    """The deploy files still set ``LLM_PROVIDER=anthropic``: an unknown var changes nothing."""
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    env = tmp_path / ".env"
    env.write_text("GEMINI_API_KEY=x\nSANDBOX_MODE=docker\n")
    s = Settings(_env_file=str(env))
    assert not hasattr(s, "llm_provider")
    assert not hasattr(s, "sandbox_mode")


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


def test_secret_not_in_repr():
    s = Settings(_env_file=None, anthropic_api_key="topsecret")
    assert "topsecret" not in repr(s)


def test_module_singleton_is_settings_instance():
    assert isinstance(singleton, Settings)


def test_runtime_defaults_and_env(monkeypatch):
    monkeypatch.delenv("RUNTIME_ENABLED", raising=False)
    assert Settings(_env_file=None).runtime_enabled is True

    monkeypatch.setenv("RUNTIME_ENABLED", "false")
    assert Settings(_env_file=None).runtime_enabled is False


def test_runtime_max_requests_is_unbounded_by_default_and_a_positive_count_when_set(monkeypatch):
    """The headless request ceiling: unset = unbounded; ``0`` is not a ceiling."""
    monkeypatch.delenv("RUNTIME_MAX_REQUESTS", raising=False)
    assert Settings(_env_file=None).runtime_max_requests is None

    monkeypatch.setenv("RUNTIME_MAX_REQUESTS", "200")
    assert Settings(_env_file=None).runtime_max_requests == 200

    monkeypatch.setenv("RUNTIME_MAX_REQUESTS", "0")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_subagent_max_requests_default_and_env(monkeypatch):
    monkeypatch.delenv("SUBAGENT_MAX_REQUESTS", raising=False)
    assert Settings(_env_file=None).subagent_max_requests == 25

    monkeypatch.setenv("SUBAGENT_MAX_REQUESTS", "50")
    assert Settings(_env_file=None).subagent_max_requests == 50


@pytest.mark.parametrize("bad", ["0", "-1"])
def test_rejects_a_non_positive_subagent_cap(monkeypatch, bad):
    """The cap <= 0 fails fast at load, not deep in a child run (Field(gt=0))."""
    monkeypatch.setenv("SUBAGENT_MAX_REQUESTS", bad)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


# The SQL proxy (ADR-0025)


def test_sql_proxy_defaults_and_env(monkeypatch):
    monkeypatch.delenv("SQL_PROXY_URL", raising=False)
    monkeypatch.delenv("RUNNER_PROXY_PREFIX", raising=False)
    s = Settings(_env_file=None)
    assert s.sql_proxy_url == ""  # empty: ask_user has nobody to ask
    assert s.runner_proxy_prefix == "http://127.0.0.1:7801/r/"

    monkeypatch.setenv("SQL_PROXY_URL", "http://127.0.0.1:7801/r/abc")
    assert Settings(_env_file=None).sql_proxy_url == "http://127.0.0.1:7801/r/abc"


# .env.example drift is covered GLOBALLY (every field, both directions, no allowlist) by
# tests/unit/decode/config/test_env_example_drift.py.
