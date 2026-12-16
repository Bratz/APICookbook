"""Unit tests for :func:`decode.agent.factory.build_agent`.

ADR-0002 §1-2 / ADR-0005 §3-5: the agent is a Pydantic AI :class:`~pydantic_ai.Agent` built on
Claude (``_build_model()``). ``output_type=[str, DeferredToolRequests]`` keeps the deferred-tool seam
ready. These tests assert the *construction contract* without making any network call (no model
request is issued just by building the agent — every provider constructs offline).
"""

import inspect
from pathlib import Path
from types import SimpleNamespace

from pydantic import SecretStr
from pydantic_ai import ModelRetry, RunContext
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel

from decode.agent import factory
from decode.agent.deps import AgentDeps
from decode.agent.factory import build_agent
from decode.agents.loader import load_agent
from decode.entities.agent_def import AgentDef
from decode.tools import agent as agent_tool_module


class _StubSpawnAgent:
    """A stand-in main Agent for the ``agent`` tool's spawn seam (ADR-0013 §6).

    The tool-visibility tests drive ``TestModel(call_tools='all')`` to enumerate the offered schema —
    which now includes ``agent``. Calling ``agent`` for real would spawn an Explore child whose
    read-only tools a bare TestModel would drive with dummy args (``lsp`` then fails its op validation).
    Patching ``_require_main_agent`` to return this stub folds a fixed report instead, so the child is
    never spawned and the visibility assertions stay about ``prepare=``, not about sub-runs.
    """

    async def run(self, prompt, *, deps, usage_limits, event_stream_handler=None):
        return SimpleNamespace(output="explored")


async def _no_user_resolver(question: str) -> str:
    raise RuntimeError("no interactive user in this test")


async def _benign_user_resolver(question: str) -> str:
    """An ``ask_user`` resolver that returns a value so a TestModel-driven run can complete.

    A bare ``TestModel`` calls every visible tool, including ``ask_user`` (which is ungated); a
    resolver that returns rather than raises lets the visible-tool tests finish so we can inspect
    the full set of tools the model was offered.
    """
    return "an answer"


def _deps(cwd: Path, *, active_agent: AgentDef | None = None) -> AgentDeps:
    """Minimal AgentDeps for a build-and-run test (``cwd`` + an optional active agent).

    When an ``active_agent`` is supplied the run is a visible-tool / prompt probe driven by a
    ``TestModel`` that may call every tool, so the ``ask_user`` resolver returns (not raises); the
    older chat-only tests pass no ``active_agent`` and keep the raising resolver.
    """
    kwargs: dict[str, object] = {}
    resolver = _no_user_resolver
    if active_agent is not None:
        kwargs["active_agent"] = active_agent
        resolver = _benign_user_resolver
    return AgentDeps(
        cwd=cwd,
        emit=lambda event: None,
        resolve_user_question=resolver,
        **kwargs,  # type: ignore[arg-type]
    )


def _tool_names_called(messages: list[object]) -> set[str]:
    """Every tool name the model actually called across ``messages`` (the visible-tool proof)."""
    called: set[str] = set()
    for message in messages:
        for part in getattr(message, "parts", []):
            if isinstance(part, ToolCallPart):
                called.add(part.tool_name)
    return called


def test_build_agent_declares_agent_deps_type(mocker):
    mocker.patch(
        "decode.agent.factory.settings.anthropic_api_key", SecretStr("test-key"), create=False
    )

    agent = build_agent()

    # deps_type is what Pydantic AI validates `deps=` against at run time.
    assert agent.deps_type is AgentDeps


def test_build_agent_includes_deferred_tool_requests_in_output(mocker):
    """The deferred-tool seam must be present now so task 005 needs no factory rewrite."""
    from pydantic_ai import DeferredToolRequests

    mocker.patch(
        "decode.agent.factory.settings.anthropic_api_key", SecretStr("test-key"), create=False
    )

    agent = build_agent()

    # The output schema accepts both plain text and a deferred-tool-requests result.
    output_types = set(agent.output_type) if isinstance(agent.output_type, list) else set()
    assert str in output_types
    assert DeferredToolRequests in output_types


async def test_memory_is_injected_into_the_first_request_instructions(tmp_path, mocker):
    mocker.patch(
        "decode.agent.factory.settings.anthropic_api_key", SecretStr("test-key"), create=False
    )
    (tmp_path / "AGENTS.md").write_text("PROJECT RULE: always run the tests", encoding="utf-8")

    agent = build_agent()
    with agent.override(model=TestModel(call_tools=[], custom_output_text="ok")):
        result = await agent.run("hi", deps=_deps(tmp_path))

    first = result.all_messages()[0]
    assert isinstance(first, ModelRequest)
    assert first.instructions is not None
    # Both the static base prompt and the injected memory ride in the same instructions block.
    assert "decode" in first.instructions.lower()
    assert "PROJECT RULE: always run the tests" in first.instructions
    assert f"# From {tmp_path / 'AGENTS.md'}" in first.instructions


async def test_memory_injection_reads_harness_home_then_the_workspace_notes(tmp_path, mocker):
    """ADR-0012 §6: harness memory is injected from ``harness_home``, not the sandbox cwd.

    ADR-0025 §5 adds one thing for APICookbook projects: the Workspace's own ``AGENTS.md`` (the project's notes) is
    injected too, under its own header, so the model can tell the two apart.
    """
    mocker.patch(
        "decode.agent.factory.settings.anthropic_api_key", SecretStr("test-key"), create=False
    )
    home = tmp_path / "home"
    home.mkdir()
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (home / "AGENTS.md").write_text("HARNESS-HOME RULE: from home", encoding="utf-8")
    (workspace / "AGENTS.md").write_text("WORKSPACE RULE: should not load", encoding="utf-8")
    deps = AgentDeps(
        cwd=workspace,
        harness_home=home,
        emit=lambda event: None,
        resolve_user_question=_no_user_resolver,
    )

    agent = build_agent()
    with agent.override(model=TestModel(call_tools=[], custom_output_text="ok")):
        result = await agent.run("hi", deps=deps)

    first = result.all_messages()[0]
    assert isinstance(first, ModelRequest)
    assert first.instructions is not None
    assert "HARNESS-HOME RULE: from home" in first.instructions
    assert f"# From {home / 'AGENTS.md'}" in first.instructions
    notes = first.instructions.index("# From /workspace/AGENTS.md (this project's notes)")
    assert first.instructions.index("WORKSPACE RULE") > notes  # only under the project's own header


async def test_build_agent_retries_empty_model_responses_before_giving_up(tmp_path, mocker):
    """build_agent() raises the output-retry budget so a few empty/thinking-only turns don't abort.

    Gemini 2.5 sometimes returns an empty (thinking-only) response after a tool call; pydantic-ai
    re-requests on an empty turn, but its default output-retry budget is 1 — a *second* empty turn
    aborts a real ``decode run`` with "Exceeded maximum output retries". Two empty turns then text must
    succeed here, which only holds because ``build_agent`` sets ``retries=AgentRetries(output=3, ...)``
    — the 2.x per-category budget — above the default 1.
    """
    mocker.patch(
        "decode.agent.factory.settings.anthropic_api_key", SecretStr("test-key"), create=False
    )
    calls = {"n": 0}

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        calls["n"] += 1
        if calls["n"] <= 2:
            return ModelResponse(parts=[])  # empty / thinking-only, like Gemini 2.5 post-tool
        return ModelResponse(parts=[TextPart("done")])

    agent = build_agent()
    with agent.override(model=FunctionModel(model_fn)):
        result = await agent.run("hi", deps=_deps(tmp_path))

    assert result.output == "done"
    assert calls["n"] == 3  # two empty turns tolerated, the third returns text


async def test_build_agent_gives_tools_a_modelretry_budget_beyond_one(tmp_path, mocker):
    """build_agent() raises the per-tool ``ModelRetry`` budget so consecutive nags don't abort.

    Tools coach the model with ``ModelRetry`` (``edit`` "old_string not found", ``grep`` "no
    matches"); pydantic-ai's default per-tool budget of 1 turns the SECOND consecutive failure
    into ``UnexpectedModelBehavior``, killing the whole turn (the demo-2-bug-hunt crash). Three
    failures then a success must complete — which only holds because ``build_agent`` sets the
    Agent-wide ``retries`` above the default 1.
    """
    mocker.patch(
        "decode.agent.factory.settings.anthropic_api_key", SecretStr("test-key"), create=False
    )
    attempts = {"n": 0}

    def wobbly(ctx: RunContext[AgentDeps]) -> str:
        attempts["n"] += 1
        if attempts["n"] <= 3:
            raise ModelRetry("not yet; call wobbly again.")
        return "wobbly: ok"

    def model_fn(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        last_parts = messages[-1].parts
        if any(
            isinstance(p, UserPromptPart)
            or (isinstance(p, ToolReturnPart) and p.outcome == "retried")
            for p in last_parts
        ):
            return ModelResponse(parts=[ToolCallPart(tool_name="wobbly", args="{}")])
        return ModelResponse(parts=[TextPart("done")])

    agent = build_agent()
    agent.tool(wobbly)  # no per-tool override: inherits the Agent default — the value under test
    with agent.override(model=FunctionModel(model_fn)):
        result = await agent.run("hi", deps=_deps(tmp_path))

    assert result.output == "done"
    assert attempts["n"] == 4  # three ModelRetry nags tolerated, the fourth call succeeds


def test_build_agent_has_no_flow_mode_parameter():
    """ADR-0019 §1 (clean break): ``flow_mode`` + its keep-alive-free client are deleted.

    Their only rationale was Kitaru 0.18's per-call event loops, which are gone with the Durable
    Flow — so one build serves the REPL and the headless runner alike. Pinned because a re-added
    parameter would silently split the two paths again.
    """
    parameters = inspect.signature(build_agent).parameters

    assert "flow_mode" not in parameters
    assert set(parameters) == {"model"}
    assert not hasattr(factory, "_flow_mode_http_client")


def test_build_model_has_no_flow_mode_parameter():
    assert "flow_mode" not in inspect.signature(factory._build_model).parameters


async def test_memory_injection_is_evaluated_per_run(tmp_path, mocker):
    """Editing AGENTS.md takes effect on the next run without rebuilding the agent."""
    mocker.patch(
        "decode.agent.factory.settings.anthropic_api_key", SecretStr("test-key"), create=False
    )
    agents_md = tmp_path / "AGENTS.md"
    agents_md.write_text("FIRST", encoding="utf-8")

    agent = build_agent()
    with agent.override(model=TestModel(call_tools=[], custom_output_text="ok")):
        first_run = await agent.run("hi", deps=_deps(tmp_path))
        agents_md.write_text("SECOND", encoding="utf-8")
        second_run = await agent.run("hi", deps=_deps(tmp_path))

    first_instructions = first_run.all_messages()[0]
    second_instructions = second_run.all_messages()[0]
    assert isinstance(first_instructions, ModelRequest)
    assert isinstance(second_instructions, ModelRequest)
    assert "FIRST" in (first_instructions.instructions or "")
    assert "SECOND" in (second_instructions.instructions or "")
    assert "FIRST" not in (second_instructions.instructions or "")


async def test_no_memory_files_yields_only_the_static_base(tmp_path, mocker):
    """With no memory files, the instructions are just the static base (no empty headers)."""
    mocker.patch(
        "decode.agent.factory.settings.anthropic_api_key", SecretStr("test-key"), create=False
    )

    agent = build_agent()
    with agent.override(model=TestModel(call_tools=[], custom_output_text="ok")):
        result = await agent.run("hi", deps=_deps(tmp_path))

    first = result.all_messages()[0]
    assert isinstance(first, ModelRequest)
    assert first.instructions is not None
    assert "decode" in first.instructions.lower()
    assert "# From" not in first.instructions


# per-agent tool restriction via the per-tool prepare= callback (ADR-0003 §6)


async def test_explore_agent_run_omits_write_edit_and_bash_from_the_visible_tools(tmp_path, mocker):
    """With ``active_agent = explore`` the model never sees write/edit/bash (they are hidden).

    A bare ``TestModel`` calls **every** tool in the schema it is offered, so the set of tools it
    actually called == the visible tool schema for the run. Asserting the mutating tools are never
    called is the spike-confirmed proof that ``prepare= -> None`` hid them (ADR-0003 §6). The visible
    ``agent`` tool (ADR-0013 §4) IS called; its spawn seam is stubbed so no real Explore child runs.
    """
    mocker.patch(
        "decode.agent.factory.settings.anthropic_api_key", SecretStr("test-key"), create=False
    )
    mocker.patch.object(agent_tool_module, "_require_main_agent", return_value=_StubSpawnAgent())
    agent = build_agent()
    explore = load_agent("explore")

    with agent.override(model=TestModel(custom_output_text="ok")):
        result = await agent.run("hi", deps=_deps(tmp_path, active_agent=explore))

    called = _tool_names_called(result.all_messages())
    # The mutating tools are absent from the explore persona's allowlist → hidden → never called.
    assert "write" not in called
    assert "edit" not in called
    assert "bash" not in called
    # The read-only set the explore persona DOES allow is offered (and so called by TestModel).
    assert {"read", "glob", "grep"} <= called


async def test_build_agent_run_offers_the_full_mutating_tool_set(tmp_path, mocker):
    mocker.patch(
        "decode.agent.factory.settings.anthropic_api_key", SecretStr("test-key"), create=False
    )
    mocker.patch.object(agent_tool_module, "_require_main_agent", return_value=_StubSpawnAgent())
    agent = build_agent()
    build = load_agent("build")

    with agent.override(model=TestModel(custom_output_text="ok")):
        result = await agent.run("hi", deps=_deps(tmp_path, active_agent=build))

    called = _tool_names_called(result.all_messages())
    assert {"write", "edit", "bash"} <= called


async def test_tool_visibility_follows_the_active_agent_per_run_without_rebuild(tmp_path, mocker):
    mocker.patch(
        "decode.agent.factory.settings.anthropic_api_key", SecretStr("test-key"), create=False
    )
    mocker.patch.object(agent_tool_module, "_require_main_agent", return_value=_StubSpawnAgent())
    agent = build_agent()  # built ONCE
    explore = load_agent("explore")
    build = load_agent("build")

    with agent.override(model=TestModel(custom_output_text="ok")):
        explore_run = await agent.run("hi", deps=_deps(tmp_path, active_agent=explore))
        build_run = await agent.run("hi", deps=_deps(tmp_path, active_agent=build))

    assert "bash" not in _tool_names_called(explore_run.all_messages())
    assert "bash" in _tool_names_called(build_run.all_messages())


# per-agent system prompt via the dynamic instructions hook (ADR-0003 §6,7)


async def test_active_agent_prompt_is_injected_into_the_run_instructions(tmp_path, mocker):
    mocker.patch(
        "decode.agent.factory.settings.anthropic_api_key", SecretStr("test-key"), create=False
    )
    agent = build_agent()
    explore = load_agent("explore")

    with agent.override(model=TestModel(call_tools=[], custom_output_text="ok")):
        result = await agent.run("hi", deps=_deps(tmp_path, active_agent=explore))

    first = result.all_messages()[0]
    assert isinstance(first, ModelRequest)
    assert first.instructions is not None
    # A distinctive line from the explore body rides in the same instructions block.
    assert "explore agent" in first.instructions
    # The static base prompt is still present alongside it.
    assert "decode" in first.instructions.lower()


async def test_switching_active_agent_changes_the_prompt_on_the_next_turn(tmp_path, mocker):
    mocker.patch(
        "decode.agent.factory.settings.anthropic_api_key", SecretStr("test-key"), create=False
    )
    agent = build_agent()  # built ONCE
    explore = load_agent("explore")
    build = load_agent("build")

    with agent.override(model=TestModel(call_tools=[], custom_output_text="ok")):
        first_run = await agent.run("hi", deps=_deps(tmp_path, active_agent=explore))
        second_run = await agent.run("hi", deps=_deps(tmp_path, active_agent=build))

    first = first_run.all_messages()[0]
    second = second_run.all_messages()[0]
    assert isinstance(first, ModelRequest)
    assert isinstance(second, ModelRequest)
    assert "explore agent" in (first.instructions or "")
    assert "build agent" in (second.instructions or "")
    assert "explore agent" not in (second.instructions or "")


def test_build_agent_uses_an_anthropic_model_with_the_configured_id(mocker):
    mocker.patch(
        "decode.agent.factory.settings.anthropic_api_key", SecretStr("test-key"), create=False
    )
    mocker.patch("decode.agent.factory.settings.anthropic_model", "claude-sonnet-5-5", create=False)

    agent = build_agent()

    assert isinstance(agent.model, AnthropicModel)
    assert agent.model.model_name == "claude-sonnet-5-5"


def test_build_agent_threads_the_model_override_to_the_model(mocker):
    mocker.patch(
        "decode.agent.factory.settings.anthropic_api_key", SecretStr("test-key"), create=False
    )

    agent = build_agent(model="claude-opus-5-5")

    assert agent.model.model_name == "claude-opus-5-5"
