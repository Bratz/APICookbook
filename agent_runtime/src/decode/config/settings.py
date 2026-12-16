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
_SCRUBBED_SECRET_FIELDS = ("anthropic_api_key", "sandbox_git_token")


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

    # --- Tool execution / output truncation ---
    bash_timeout_s: float = 120.0
    max_output_lines: int = 2000
    max_output_bytes: int = 50_000

    # --- Orchestration (ADR-0003 §8) ---
    # ``sleep(seconds)`` is capped to this value (never rejected) so a model cannot stall a turn.
    sleep_max_s: float = 60.0

    # --- Subagents: the ``agent`` tool + Explore-subagent runner caps (ADR-0013 §7,8; ADR-0017 §2,6) ---
    # Parallel cap enforced by a per-running-loop Semaphore (keep modest — fan-out multiplies model
    # calls) — the CONCURRENCY ceiling, distinct from the fan-out WIDTH cap (deliberately NOT a
    # setting: a module constant in ``tools/agent.py``). ``subagent_result_max_bytes`` is the SHARED fold budget: one
    # ``agent`` call divides it across its children, so the fold costs the same at any width.
    # Per-child request cap + report truncation via the shared truncate() idiom. All gt=0 — a
    # non-positive value is a misconfiguration and fails fast.
    subagent_max_parallel: int = Field(4, gt=0)
    subagent_max_requests: int = Field(25, gt=0)
    subagent_result_max_bytes: int = Field(16_000, gt=0)

    # --- Memory caps ---
    memory_max_lines: int = 200
    memory_max_bytes: int = 25_000

    # --- Harness artifacts: everything decode writes lives under <cwd>/.decode. ---
    decode_dir: Path = Path(".decode")

    # --- LSP / code intelligence (ADR-0007) ---
    # ``lsp_enabled`` master-gates the WHOLE feature (the ``lsp`` tool, the Diagnostics Enricher, any
    # server spawn): ``False`` → no Language Server is ever launched.
    lsp_enabled: bool = True
    # The swappable stdio Language Server (default ``ty server``; ``pylsp`` is a documented drop-in).
    # The spawn is ``[lsp_server_command, *lsp_server_args]`` — keep executable and args split.
    lsp_server_command: str = "ty"
    lsp_server_args: list[str] = ["server"]
    # Gates ONLY the passive Diagnostics Enricher (post-write/edit errors block), independent of the
    # active ``lsp`` tool; both ride ``lsp_enabled``.
    lsp_diagnostics_on_edit: bool = True
    # Per-request best-effort wall-clock timeout (seconds); ``initialize`` is bounded too.
    lsp_request_timeout_s: float = Field(10.0, gt=0)

    # --- Headless runtime (ADR-0019 §1) ---
    # ``runtime_enabled`` master-gates the WHOLE headless feature: ``False`` → ``decode run`` exits
    # with a friendly line and never builds an agent. The durable-flow knobs
    # (``RUNTIME_CHECKPOINT_STRATEGY`` / ``RUNTIME_WAIT_TIMEOUT_S``) died with the flow — a clean
    # break, no shim: a stale entry in a developer's ``.env`` is silently ignored.
    runtime_enabled: bool = True
    # The default request ceiling for a headless run — the number of model requests after which
    # ``decode run`` stops with one friendly line and a non-zero exit instead of looping on. ``None``
    # (the default) is unbounded, byte-identical to the REPL; ``decode run --max-requests N``
    # overrides it per run. A background run (a cron job, a webhook, a CI step) has nobody watching
    # its token bill, which is what this ceiling is for.
    runtime_max_requests: int | None = Field(None, gt=0)

    # --- Sandboxing (ADR-0012; ADR-0011 §1,§5-7 retained) ---
    # ``sandbox_mode`` selects the ``CommandExecutor`` for the whole process (chosen once at
    # startup); ``none`` (default) keeps the host ``LocalExecutor``, byte-unchanged. An unavailable
    # backend is a friendly startup / pre-flight error (presence, not correctness).
    sandbox_mode: Literal["none", "docker"] = "none"
    # The worker image docker pulls. Must include ``bash``. The uv variant of python-slim means the
    # sandbox runs python via ``uv`` out of the box (skill payloads say ``uv run …``). git is NOT in
    # the slim base, so the backend adds it.
    sandbox_image: str = "ghcr.io/astral-sh/uv:python3.12-bookworm-slim"
    # --- APICookbook fork (F1): the docker worker on the public sandbox host ---
    # The OCI runtime for the worker container: "runsc" (gVisor) on the sandbox host; empty keeps
    # docker's default (runc), as upstream.
    sandbox_docker_runtime: str = ""
    # A pre-created docker network for the worker (the host's locked one, whose only destination is
    # the BaNCS proxy); empty keeps docker's default bridge, as upstream.
    sandbox_docker_network: str = ""
    # Hardened worker: no capabilities, read-only root, the Workspace owner's uid, limits, and no
    # per-session apt install (the image bakes git, and the locked network blocks apt anyway).
    # Off keeps upstream's worker byte-identical.
    sandbox_docker_hardened: bool = False
    # --- APICookbook fork (F2a): the run's BaNCS proxy, http://10.0.0.49:7601/r/<token> ---
    # Set per run by the runner. Empty: the BaNCS tools say so and the prompt has no BaNCS part.
    bancs_proxy_url: str = ""
    # Set by the runner for each run: ask_user keeps this file while a question waits for the visitor, and
    # the runner's clock does not count that time (APICookbook docs/build-design-plan.md, decision 6).
    question_open_file: Path | None = None
    # The only proxy prefix the runner accepts for a run (cookbook-api's private proxy).
    runner_proxy_prefix: str = "http://10.0.0.49:7601/r/"
    # --- APICookbook fork (F1): the runner on the sandbox host (``python -m decode.runner``) ---
    # The shared secret cookbook-api sends as ``Authorization: Bearer …``; empty refuses to start.
    runner_token: SecretStr = SecretStr("")
    # Concurrent runs (1 OCPU sandbox host → 2); a start past the cap is refused with 429.
    runner_max_runs: int = Field(2, gt=0)
    # A run's wall-clock limit (seconds) and model-request cap, whatever the task asks for.
    runner_run_timeout_s: float = Field(900.0, gt=0)
    runner_max_requests: int = Field(40, gt=0)
    # The independent review of a project run's change: a second agent on this model, capped at this many
    # model requests (its cost counts with the run's). Empty model = no review.
    runner_review_model: str = "claude-opus-5-5"
    runner_review_max_requests: int = Field(25, gt=0)
    # AGENTS.md kept current after each accepted change: a small run on this model, capped at this many model
    # requests (its cost is in the commit message). Empty model = no update.
    runner_agents_md_model: str = "claude-haiku-5-5"
    runner_agents_md_max_requests: int = Field(12, gt=0)
    # Where each run's directory (its harness home, workspace, answer and summary) lives; a run
    # directory older than a day is deleted when the next run starts.
    runner_runs_dir: Path = Path("/var/lib/decode/runs")
    # Build & run projects, one git repository per user and project (APICookbook docs/workspaces-plan.md).
    runner_workspaces_dir: Path = Path("/var/lib/decode/workspaces")
    # The git identity preconfigured in the sandbox so a model ``git commit`` succeeds. Defaults to
    # the same identity the hand-back stamps its capture commit with (``sandbox/handback.py``);
    # override to author as yourself or a bot, set both empty to skip.
    sandbox_git_user_name: str = "decode"
    sandbox_git_user_email: str = "decode@localhost"
    # The one git token for BOTH sandboxes' git push / PRs, direct-injected into the Worker env as
    # ``GITHUB_TOKEN`` + git's credential helper — one mechanism, both backends (ADR-0016 §2). Empty
    # injects nothing: no env var, no helper — rely on the host-side hand-back, which never puts a
    # credential in the sandbox. A sandboxed process CAN read this token, so use a fine-grained,
    # revocable PAT scoped to the target repo, never a broad classic one.
    sandbox_git_token: SecretStr | None = None
    # The HOST directory bind-mounted at the docker Worker's ``/workspace`` — it IS the isolated
    # Workspace. File tools operate on it THROUGH the backend, never on the host repo tree.
    sandbox_workspace_dir: Path = Path(".decode/sandbox")
    # The repo cloned host-side into the Workspace at launch (URL or local path, ambient git creds);
    # empty → an empty Workspace. ``--repo`` overrides it; consumed only in a sandbox mode (ADR-0012 §3).
    sandbox_repo: str = ""

    @model_validator(mode="after")
    def _scrub_placeholder_secrets(self) -> Settings:
        """Read an unfilled ``.env.example`` placeholder (``changeme``) as UNSET.

        Every provider guard in ``cli.py`` is a PRESENCE check, so a literal placeholder is worse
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


settings = Settings()
