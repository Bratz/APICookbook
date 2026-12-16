"""Application configuration via pydantic-settings.

Import the module-level ``settings`` singleton where you need configuration; never read
``os.environ`` deep in call sites. Every variable here is mirrored in ``.env.example``.

``Settings`` is the SINGLE config surface, with ONE source chain (ADR-0021):
``init > process env > .env > defaults``.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)

# Literals that mean "I copied .env.example and have not filled this in yet", matched
# case-insensitively after stripping. A secret holding one of these reads as UNSET, so the startup
# preflight prints its one friendly line instead of the provider rejecting the placeholder mid-turn:
# presence checks (``if not key``) are the only thing standing between a half-filled ``.env`` and a
# raw 400 on the user's first message.
_PLACEHOLDER_SECRETS = frozenset({"changeme", "change-me", "your-key-here", "todo", "xxx"})

# The secret fields the placeholder scrub covers: every one gates a startup presence check.
_SCRUBBED_SECRET_FIELDS = ("anthropic_api_key",)


class Settings(BaseSettings):
    """Runtime configuration. Defaults are safe for tests, not production."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # --- Inference: Claude via the Anthropic API (APICookbook fork). ---
    anthropic_api_key: SecretStr = SecretStr("")
    anthropic_model: str = "claude-sonnet-5-5"
    # Thinking depth on Claude 5.5 models (low / medium / high / xhigh / max); "medium" is what
    # APICookbook's milestone-1 measurement chose for multi-step tool use.
    anthropic_effort: Literal["low", "medium", "high", "xhigh", "max"] = "medium"

    # --- Logging ---
    log_level: str = "INFO"

    # --- Run cost (reported by ``decode run --summary-json``) ---
    # USD per MILLION tokens, for a model the genai-prices catalog does not know. Both 0.0 (the
    # default) means "unknown", and decode reports no cost rather than inventing one (ADR-0014 §8).
    llm_cost_input_usd_per_mtok: float = Field(0.0, ge=0)
    llm_cost_output_usd_per_mtok: float = Field(0.0, ge=0)

    # --- Subagents: the model-request cap of one ``run_subagent`` child run (ADR-0013 §7, ADR-0025) ---
    subagent_max_requests: int = Field(25, gt=0)

    # --- Headless runtime (ADR-0019 §1) ---
    # ``runtime_enabled`` master-gates the WHOLE headless feature: ``False`` → ``decode run`` exits
    # with a friendly line and never builds an agent.
    runtime_enabled: bool = True
    # The default request ceiling for a headless run — the number of model requests after which
    # ``decode run`` stops with one friendly line and a non-zero exit instead of looping on. ``None``
    # (the default) is unbounded; ``decode run --max-requests N``
    # overrides it per run. A background run (a cron job, a webhook, a CI step) has nobody watching
    # its token bill, which is what this ceiling is for.
    runtime_max_requests: int | None = Field(None, gt=0)
    # --- SQL agent (ADR-0025): the run's SQL proxy, http://127.0.0.1:7801/r/<token> ---
    # Set per run by the runner. Empty: ``ask_user`` has nobody to ask.
    sql_proxy_url: str = ""
    # The only proxy prefix the runner accepts for a run.
    runner_proxy_prefix: str = "http://127.0.0.1:7801/r/"
    # How long a tool waits for the proxy before the run fails closed. A run of a statement waits twice as long.
    sql_proxy_timeout_s: float = Field(60.0, gt=0)
    # The largest LIMIT a statement may ask for (the long lane's row cap; the proxy enforces its own).
    sql_max_rows: int = Field(100000, gt=0)
    # The model-request cap of the writer for one question, when ``--max-requests`` is not given.
    # 25, not 15: a question where the writer asks the user first ran out at 15 (eval of 2026-12-01).
    sql_writer_max_requests: int = Field(25, gt=0)
    # The prompt enhancer: one model call that rewrites the question as one complete, precise question
    # (it also restates a follow-up). Off: a follow-up is not restated either.
    sql_enhancer: bool = True
    # The intent agent picks the families for a question when the user's scope has more views than
    # this; the writer then sees only their view cards. 0 turns it off.
    sql_intent_min_views: int = Field(40, ge=0)
    # The column prune agent: for a wide view, one model call picks the columns the question needs.
    sql_column_prune: bool = True
    # A question that is a published metric, grouped and filtered on its own view, gets its statement
    # built by code from one small model call, with no writer. Off: every question goes to the writer.
    sql_metric_answers: bool = True
    # What the writer is shown of a view. A view with more columns than the first number is "wide":
    # its columns are listed by name, and the meaning is given only for the key, the searched and
    # the pruned ones, for at most the second number of columns. The third is the most views that
    # one question may join. None of the three was measured when it was chosen (2026-11-29); they
    # are settings so that an eval can compare values, and the eval's stamp names the values of a run.
    sql_wide_view_columns: int = Field(30, gt=0)
    sql_max_detailed_columns: int = Field(40, gt=0)
    sql_max_views: int = Field(6, gt=0)
    # Emit OpenTelemetry spans for model requests and tool calls. They go to the tracer provider the
    # process has; with only the API package installed that is a no-op.
    sql_otel: bool = False
    # --- APICookbook fork (F1): the runner on the sandbox host (``python -m decode.runner``) ---
    # The shared secret cookbook-api sends as ``Authorization: Bearer …``; empty refuses to start.
    runner_token: SecretStr = SecretStr("")
    # Concurrent runs (1 OCPU sandbox host → 2); a start past the cap is refused with 429.
    runner_max_runs: int = Field(2, gt=0)
    # A run's wall-clock limit (seconds) and model-request cap, whatever the task asks for.
    runner_run_timeout_s: float = Field(900.0, gt=0)
    runner_max_requests: int = Field(40, gt=0)
    # Where each run's directory (its log, answer and summary) lives; a run
    # directory older than a day is deleted when the next run starts.
    runner_runs_dir: Path = Path("/var/lib/decode/runs")

    @model_validator(mode="after")
    def _scrub_placeholder_secrets(self) -> Settings:
        """Read an unfilled ``.env.example`` placeholder (``changeme``) as UNSET.

        The key guard in ``cli.py`` is a PRESENCE check, so a literal placeholder is worse
        than an empty value: it sails past the guard and the run dies on a provider 400 at the first
        message, with nothing pointing back at ``.env``. Scrubbing here means one friendly startup
        line instead.

        Whitespace-only values scrub too — ``ANTHROPIC_API_KEY=" "`` is the same mistake. Writes via
        ``object.__setattr__`` so the field keeps its "explicitly supplied" mark in
        ``model_fields_set``; the operator DID set it, they just set it to a placeholder.
        """
        for name in _SCRUBBED_SECRET_FIELDS:
            current: SecretStr | None = getattr(self, name)
            if current is None:
                continue
            value = current.get_secret_value()
            if value.strip().lower() in _PLACEHOLDER_SECRETS or not value.strip():
                if value:  # a name, never the value — the placeholder itself is not worth echoing
                    logger.debug("ignoring placeholder value for %s", name.upper())
                object.__setattr__(self, name, SecretStr(""))
        return self

    @property
    def active_model(self) -> str:
        """The configured model id — the one :func:`decode.agent.factory.build_agent` builds.

        ``--model`` overrides the id per run, which process-scoped ``Settings`` cannot see.
        """
        return self.anthropic_model


settings = Settings()
