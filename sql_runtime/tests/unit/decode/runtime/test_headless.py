"""The plain headless runner — ``run_headless_task`` end to end (ADR-0019 §1).

Drives the REAL :func:`decode.runtime.headless.run_headless_task` with only the model boundary
swapped (a scripted ``FunctionModel`` agent through the ``_build_headless_agent`` seam): the
answer, the request ceiling, ``ask_user`` as a headless no-op, and the run summary. No network.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from uuid import UUID

import pytest
from pydantic_ai.exceptions import UsageLimitExceeded
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from support.runtime_agents import make_scripted_agent

import decode.runtime.headless as hl


@pytest.fixture(autouse=True)
def _in_tmp_cwd(tmp_path, monkeypatch):
    """Run every test from a throwaway cwd."""
    monkeypatch.chdir(tmp_path)


def _patch_agent(monkeypatch, responses):
    """Point the runner's agent seam at a scripted agent; return its model-leg counter."""
    agent, counter = make_scripted_agent(responses)
    monkeypatch.setattr(hl, "_build_headless_agent", lambda model=None: agent)
    return counter


def _text(content: str) -> ModelResponse:
    return ModelResponse(parts=[TextPart(content=content)])


def _call(tool: str, **args) -> ModelResponse:
    return ModelResponse(parts=[ToolCallPart(tool_name=tool, args=args)])


# --- the answer + the model override -----------------------------------------------------------


def test_run_headless_task_returns_the_agents_final_text(monkeypatch):
    _patch_agent(monkeypatch, [_text("the headless answer")])

    assert hl.run_headless_task("summarize the module") == "the headless answer"


def test_the_model_override_reaches_the_agent_build(monkeypatch):
    captured: dict[str, object] = {}

    def _build_agent(*, model=None):
        captured["model"] = model
        agent, _ = make_scripted_agent([_text("done")])
        return agent

    monkeypatch.setattr(hl, "build_agent", _build_agent)

    assert hl.run_headless_task("do it", model="gemini-2.5-pro") == "done"
    assert captured["model"] == "gemini-2.5-pro"


def test_no_model_override_passes_none_to_the_agent_build(monkeypatch):
    captured: dict[str, object] = {"model": "SENTINEL"}

    def _build_agent(*, model=None):
        captured["model"] = model
        agent, _ = make_scripted_agent([_text("done")])
        return agent

    monkeypatch.setattr(hl, "build_agent", _build_agent)

    hl.run_headless_task("do it")
    assert captured["model"] is None


# --- the request ceiling: --max-requests / RUNTIME_MAX_REQUESTS ------------------------------------


def test_a_run_past_its_request_ceiling_raises_usage_limit_exceeded(monkeypatch):
    """A model that never stops calling tools is cut off at the cap — the cost story of a background run."""
    from pydantic_ai.exceptions import UsageLimitExceeded

    counter = _patch_agent(monkeypatch, [_call("ask_user", question="again?")])

    with pytest.raises(UsageLimitExceeded):
        hl.run_headless_task("loop forever", max_requests=3)
    assert counter["legs"] == 3


def test_an_unbounded_run_passes_no_usage_limits_at_all(monkeypatch):
    """Unset at both levels → ``usage_limits=None``, byte-identical to the REPL's ``agent.run``."""
    monkeypatch.setattr(hl.settings, "runtime_max_requests", None)
    agent, _ = make_scripted_agent([_text("done")])
    seen: dict[str, object] = {}
    original_run = agent.run

    async def _spy(*args, **kwargs):
        seen.update(kwargs)
        return await original_run(*args, **kwargs)

    monkeypatch.setattr(agent, "run", _spy)
    monkeypatch.setattr(hl, "_build_headless_agent", lambda model=None: agent)

    assert hl.run_headless_task("finish") == "done"
    assert seen["usage_limits"] is None


def test_the_setting_is_the_default_ceiling_and_the_flag_wins(monkeypatch):
    monkeypatch.setattr(hl.settings, "runtime_max_requests", 7)

    assert hl.resolve_max_requests(None) == 7
    assert hl.resolve_max_requests(2) == 2


def test_the_setting_alone_caps_a_run(monkeypatch):
    from pydantic_ai.exceptions import UsageLimitExceeded

    monkeypatch.setattr(hl.settings, "runtime_max_requests", 2)
    counter = _patch_agent(monkeypatch, [_call("ask_user", question="again?")])

    with pytest.raises(UsageLimitExceeded):
        hl.run_headless_task("loop forever")
    assert counter["legs"] == 2


# --- ask_user: through the proxy, else a headless no-op ------------------------------------


def test_without_a_proxy_ask_user_has_nobody_to_ask(monkeypatch):
    monkeypatch.setattr(hl.settings, "sql_proxy_url", "")

    assert hl._build_headless_deps().resolve_user_question is hl.deny_user_question_resolver


def test_with_a_proxy_ask_user_goes_through_it(monkeypatch):
    monkeypatch.setattr(hl.settings, "sql_proxy_url", "http://127.0.0.1:7801/r/x")

    assert hl._build_headless_deps().resolve_user_question is hl.ask_through_proxy


def test_ask_user_is_a_headless_no_op_the_model_is_told_and_continues(monkeypatch):
    """``ask_user`` never hangs: the resolver refuses and the model gets a readable retry prompt."""
    agent, _counter = make_scripted_agent(
        [_call("ask_user", question="which environment?"), _text("assumed staging")]
    )
    monkeypatch.setattr(hl, "_build_headless_agent", lambda model=None: agent)

    assert hl.run_headless_task("ask me something") == "assumed staging"


def test_ask_user_feeds_the_no_interactive_user_message_back_to_the_model(monkeypatch):
    captured: list[str] = []
    agent, _counter = make_scripted_agent(
        [_call("ask_user", question="which environment?"), _text("assumed staging")]
    )

    class _Recorder:
        async def run(self, task, deps, usage_limits=None):
            result = await agent.run(task, deps=deps)
            captured.extend(
                part.content
                for message in result.all_messages()
                for part in message.parts
                if isinstance(part, ToolReturnPart)
                and part.outcome == "retried"
                and isinstance(part.content, str)
            )
            return result

    monkeypatch.setattr(hl, "_build_headless_agent", lambda model=None: _Recorder())

    hl.run_headless_task("ask me something")

    assert any("No interactive user is attached" in message for message in captured)


# --- the run summary: `--summary-json` (ADR-0022 §1) ---------------------------------------------


def _summary(path: Path) -> dict:
    """The written summary as a dict — one JSON object, nothing else in the file."""
    return json.loads(path.read_text(encoding="utf-8"))


def test_a_capped_run_reports_the_requests_it_actually_spent(monkeypatch, tmp_path):
    """AC2: usage comes from the run's messages, so the ``request_limit`` path is not blank."""
    _patch_agent(monkeypatch, [_call("ask_user", question="which?"), _text("done")])
    target = tmp_path / "summary.json"

    with pytest.raises(UsageLimitExceeded):
        hl.run_headless_task("do it", max_requests=1, summary_json=target)

    summary = _summary(target)
    assert summary["exit_reason"] == "request_limit"
    assert summary["error"] is None, "a cap is not an error — the run did exactly what it was told"
    assert summary["requests"] == 1
    assert summary["input_tokens"] > 0
    assert summary["output"] == ""


def test_a_completed_run_writes_its_summary(monkeypatch, tmp_path):
    _patch_agent(monkeypatch, [_text("the answer")])
    target = tmp_path / "trial" / "agent" / "summary.json"

    assert hl.run_headless_task("do it", summary_json=target) == "the answer"

    summary = _summary(target)
    assert summary["exit_reason"] == "completed"
    assert summary["error"] is None
    assert summary["output"] == "the answer"
    assert summary["requests"] == 1
    assert summary["input_tokens"] > 0
    assert UUID(summary["session_id"])


def test_a_failed_run_names_its_exception_type_and_message(monkeypatch, tmp_path):
    class _BoomAgent:
        async def run(self, *_args, **_kwargs):
            raise RuntimeError("the provider fell over")

    monkeypatch.setattr(hl, "_build_headless_agent", lambda model=None: _BoomAgent())
    target = tmp_path / "summary.json"

    with pytest.raises(RuntimeError):
        hl.run_headless_task("do it", summary_json=target)

    summary = _summary(target)
    assert summary["exit_reason"] == "error"
    assert summary["error"] == "RuntimeError: the provider fell over"
    assert summary["requests"] == 0


def test_without_the_flag_no_summary_file_is_written(monkeypatch, tmp_path, capsys):
    """AC5: byte-identical behaviour without ``--summary-json`` — no file, same stdout."""
    _patch_agent(monkeypatch, [_text("done")])
    before = sorted(p.name for p in tmp_path.iterdir())

    assert hl.run_headless_task("do it") == "done"

    assert sorted(p.name for p in tmp_path.iterdir()) == before
    assert list(tmp_path.rglob("*.json")) == []
    assert capsys.readouterr().out == ""


def test_a_summary_write_failure_never_changes_the_runs_outcome(monkeypatch, tmp_path, caplog):
    """Evidence, not a guard: an unwritable path costs one warning and nothing else."""
    _patch_agent(monkeypatch, [_text("done")])
    blocked = tmp_path / "file.txt"
    blocked.write_text("not a directory", encoding="utf-8")

    with caplog.at_level(logging.WARNING):
        assert hl.run_headless_task("do it", summary_json=blocked / "summary.json") == "done"

    assert caplog.records
