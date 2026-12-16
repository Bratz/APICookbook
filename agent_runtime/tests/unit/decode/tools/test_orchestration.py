"""Unit tests for the orchestration controls (``decode.tools.orchestration``) — ADR-0003 §8.

Both tools are ungated. Direct tests pin the mode flips, the surfaced approval cue, y/N
parsing, and the clean ``ModelRetry`` on headless/cancelled approval.
"""

import asyncio
from pathlib import Path

import pytest
from pydantic_ai import ModelRetry, RunContext

from decode.agent.deps import AgentDeps, UserQuestionResolver
from decode.entities import events
from decode.permissions.types import PermissionMode
from decode.tools import orchestration
from decode.tools.askuser import NoInteractiveUserError

# direct-call harness


async def _no_user_resolver(question: str) -> str:
    raise NoInteractiveUserError("no interactive user in this test")


def _ctx(
    *,
    mode: PermissionMode,
    resolve_user_question: UserQuestionResolver = _no_user_resolver,
    emit: object = None,
) -> RunContext[AgentDeps]:
    sink = emit if emit is not None else (lambda _e: None)
    deps = AgentDeps(
        cwd=Path("."),
        emit=sink,  # type: ignore[arg-type]
        mode=mode,
        resolve_user_question=resolve_user_question,
    )
    return RunContext(deps=deps, model=None, usage=None, tool_call_approved=False)  # type: ignore[arg-type]


# enter_plan_mode (direct)


async def test_enter_plan_mode_sets_plan_and_confirms():
    mode = PermissionMode.DEFAULT
    ctx = _ctx(mode=mode)

    result = await orchestration.enter_plan_mode(ctx)

    assert ctx.deps.mode is PermissionMode.PLAN
    assert "plan mode" in result.lower()
    assert "exit_plan_mode" in result


async def test_enter_plan_mode_is_callable_from_any_mode():
    # Even already in EDIT, entering plan mode just flips to PLAN (ungated, no gate involved).
    mode = PermissionMode.EDIT
    ctx = _ctx(mode=mode)

    await orchestration.enter_plan_mode(ctx)

    assert ctx.deps.mode is PermissionMode.PLAN


async def test_enter_plan_mode_tolerates_and_ignores_a_premature_plan_argument():
    # The tool name primes a model to pass a ``plan`` (as exit_plan_mode wants); accepting-and-
    # ignoring it flips to PLAN and returns the same confirmation, never a schema-validation crash.
    mode = PermissionMode.DEFAULT
    ctx = _ctx(mode=mode)

    result = await orchestration.enter_plan_mode(ctx, plan="a whole plan the model jumped ahead to")

    assert ctx.deps.mode is PermissionMode.PLAN
    assert "exit_plan_mode" in result  # redirected: present the plan via exit_plan_mode instead


# exit_plan_mode (direct)


async def test_exit_plan_mode_approve_switches_to_edit_and_confirms():
    mode = PermissionMode.PLAN

    async def approve(question: str) -> str:
        return "y"

    ctx = _ctx(mode=mode, resolve_user_question=approve)
    result = await orchestration.exit_plan_mode(ctx, plan="step 1; step 2")

    assert ctx.deps.mode is PermissionMode.EDIT
    assert "approved" in result.lower()


async def test_exit_plan_mode_deny_stays_in_plan_and_asks_to_refine():
    mode = PermissionMode.PLAN

    async def deny(question: str) -> str:
        return "n"

    ctx = _ctx(mode=mode, resolve_user_question=deny)
    result = await orchestration.exit_plan_mode(ctx, plan="my plan")

    assert ctx.deps.mode is PermissionMode.PLAN
    assert "not approved" in result.lower()
    assert "exit_plan_mode" in result


async def test_exit_plan_mode_surfaces_the_plan_and_approval_cue():
    emitted: list[events.Event] = []
    mode = PermissionMode.PLAN

    async def approve(question: str) -> str:
        return "yes"

    ctx = _ctx(mode=mode, resolve_user_question=approve, emit=emitted.append)
    await orchestration.exit_plan_mode(ctx, plan="THE PLAN BODY")

    asks = [e for e in emitted if isinstance(e, events.AskUserRequested)]
    assert asks, "exit_plan_mode must surface the plan + cue via an AskUserRequested event"
    assert "THE PLAN BODY" in asks[0].question
    assert "[y/N]" in asks[0].question


async def test_exit_plan_mode_passes_the_plan_and_cue_to_the_resolver():
    seen: list[str] = []
    mode = PermissionMode.PLAN

    async def resolver(question: str) -> str:
        seen.append(question)
        return "n"

    ctx = _ctx(mode=mode, resolve_user_question=resolver)
    await orchestration.exit_plan_mode(ctx, plan="research notes")

    assert len(seen) == 1
    assert "research notes" in seen[0]
    assert "Approve this plan" in seen[0]


@pytest.mark.parametrize("answer", ["y", "Y", "yes", "YES", "  yes  "])
async def test_exit_plan_mode_treats_yes_variants_as_approval(answer):
    mode = PermissionMode.PLAN

    async def resolver(question: str) -> str:
        return answer

    ctx = _ctx(mode=mode, resolve_user_question=resolver)
    await orchestration.exit_plan_mode(ctx, plan="p")

    assert ctx.deps.mode is PermissionMode.EDIT


@pytest.mark.parametrize("answer", ["n", "no", "", "maybe", "approve later", "yeah"])
async def test_exit_plan_mode_treats_everything_else_as_deny(answer):
    # The cue is ``[y/N]``: anything that is not an explicit yes keeps the safe (deny) default.
    mode = PermissionMode.PLAN

    async def resolver(question: str) -> str:
        return answer

    ctx = _ctx(mode=mode, resolve_user_question=resolver)
    await orchestration.exit_plan_mode(ctx, plan="p")

    assert ctx.deps.mode is PermissionMode.PLAN


async def test_exit_plan_mode_headless_raises_model_retry_and_stays_plan():
    # No interactive user → the resolver raises NoInteractiveUserError; exit_plan_mode maps it to a
    # model-readable ModelRetry and leaves the mode untouched (never silently exits plan mode).
    mode = PermissionMode.PLAN
    ctx = _ctx(mode=mode, resolve_user_question=_no_user_resolver)

    with pytest.raises(ModelRetry):
        await orchestration.exit_plan_mode(ctx, plan="p")

    assert ctx.deps.mode is PermissionMode.PLAN


async def test_exit_plan_mode_cancelled_raises_model_retry_and_stays_plan():
    # A cancelled approval (turn aborted / REPL shutting down) maps to a clean ModelRetry — never a
    # hang — and the mode is untouched.
    mode = PermissionMode.PLAN

    async def cancelling(question: str) -> str:
        raise asyncio.CancelledError

    ctx = _ctx(mode=mode, resolve_user_question=cancelling)

    with pytest.raises(ModelRetry):
        await orchestration.exit_plan_mode(ctx, plan="p")

    assert ctx.deps.mode is PermissionMode.PLAN


async def test_orchestration_tool_names_are_stable():
    assert orchestration.ENTER_PLAN_MODE_TOOL_NAME == "enter_plan_mode"
    assert orchestration.EXIT_PLAN_MODE_TOOL_NAME == "exit_plan_mode"
    assert orchestration.SLEEP_TOOL_NAME == "sleep"
