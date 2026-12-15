"""Unit tests for the blocking ``ask_user`` tool (``decode.tools.askuser``) — ADR-0002 §2,7.

``ask_user`` is ungated (it IS the human-interaction tool — gating it would double-prompt).
These tests pin its contract without a model or terminal: it emits ``AskUserRequested``,
returns the resolved free-text answer, and maps a missing interactive user (headless) or a
cancelled request (abort/shutdown) to a clean ``ModelRetry`` — never a hang.
"""

import asyncio
import json
from pathlib import Path

import httpx
import pytest
from pydantic_ai import ModelRetry, RunContext

from decode.agent.deps import AgentDeps, UserQuestionResolver
from decode.config.settings import settings
from decode.entities import events
from decode.entities.permissions import PermissionDecision, PermissionRequest
from decode.permissions.gate import PermissionGate
from decode.tools import askuser as askuser_module


async def _deny_permission_resolver(request: PermissionRequest) -> PermissionDecision:
    return PermissionDecision.deny()


def _ctx(
    *,
    resolve_user_question: UserQuestionResolver,
    emit: object = None,
) -> RunContext[AgentDeps]:
    sink = emit if emit is not None else (lambda _e: None)
    deps = AgentDeps(
        cwd=Path("."),
        emit=sink,  # type: ignore[arg-type]
        gate=PermissionGate(),
        resolve_permission=_deny_permission_resolver,
        resolve_user_question=resolve_user_question,
    )
    return RunContext(deps=deps, model=None, usage=None, tool_call_approved=False)  # type: ignore[arg-type]


async def test_ask_user_emits_ask_user_requested_with_the_question():
    emitted: list[events.Event] = []

    async def resolver(question: str) -> str:
        return "blue"

    ctx = _ctx(resolve_user_question=resolver, emit=emitted.append)
    await askuser_module.ask_user(ctx, question="what is your favourite colour?")

    asks = [e for e in emitted if isinstance(e, events.AskUserRequested)]
    assert asks, "ask_user must surface the question via an AskUserRequested event"
    assert asks[0].question == "what is your favourite colour?"


async def test_ask_user_passes_two_labelled_options_or_none():
    seen: list[tuple[str, object]] = []

    async def with_options(question: str, options: list[dict] | None = None) -> str:
        seen.append((question, options))
        return options[0]["label"] if options else "typed"

    async def plain(question: str) -> str:  # upstream's one-argument resolver still works
        return "typed"

    opt = askuser_module.PlanOption
    ctx = _ctx(resolve_user_question=with_options)
    picked = await askuser_module.ask_user(
        ctx,
        question="How should I scan?",
        options=[
            opt(label="Scan 250", detail="About 250 calls"),
            opt(label=" "),
            opt(label="One branch"),
        ],
    )

    assert picked == "Scan 250"
    assert seen == [  # blanks dropped, two kept, each with its trade-off
        (
            "How should I scan?",
            [
                {"label": "Scan 250", "detail": "About 250 calls"},
                {"label": "One branch", "detail": ""},
            ],
        )
    ]
    # One option is not a choice: the question goes out without options.
    await askuser_module.ask_user(ctx, question="Go?", options=[opt(label="Scan 250")])
    assert seen[-1] == ("Go?", None)
    assert (
        await askuser_module.ask_user(_ctx(resolve_user_question=plain), question="Why?") == "typed"
    )


async def test_ask_user_sends_an_interview_as_one_question_plus_at_most_two_more():
    seen: list[dict] = []

    async def resolver(
        question: str, options: list[dict] | None = None, more: list | None = None
    ) -> str:
        seen.append({"question": question, "options": options, "more": more})
        return "1. What? -> A page"

    opt, extra = askuser_module.PlanOption, askuser_module.MoreQuestion
    answer = await askuser_module.ask_user(
        _ctx(resolve_user_question=resolver),
        question="What should I build?",
        more_questions=[
            extra(
                question="Where is data kept?", options=[opt(label="SQLite"), opt(label="Nowhere")]
            ),
            extra(question=" "),
            extra(question="Which customer?"),
            extra(question="A fourth"),
        ],
    )

    assert answer == "1. What? -> A page"
    assert seen[0]["options"] == []  # the first question may be open
    assert [m["question"] for m in seen[0]["more"]] == ["Where is data kept?", "Which customer?"]
    assert seen[0]["more"][0]["options"] == [
        {"label": "SQLite", "detail": ""},
        {"label": "Nowhere", "detail": ""},
    ]


async def test_ask_user_returns_the_resolved_free_text_answer():
    async def resolver(question: str) -> str:
        return "the user typed this"

    ctx = _ctx(resolve_user_question=resolver)
    result = await askuser_module.ask_user(ctx, question="anything?")

    assert result == "the user typed this"


async def test_ask_user_passes_the_question_to_the_resolver():
    seen: list[str] = []

    async def resolver(question: str) -> str:
        seen.append(question)
        return "ok"

    ctx = _ctx(resolve_user_question=resolver)
    await askuser_module.ask_user(ctx, question="which file?")

    assert seen == ["which file?"]


async def test_ask_user_is_not_gated_runs_without_approval():
    # ask_user is the human-interaction tool itself; it must NOT raise ApprovalRequired
    # (tool_call_approved is False in _ctx) — asking before asking would double-prompt.
    async def resolver(question: str) -> str:
        return "answer"

    ctx = _ctx(resolve_user_question=resolver)
    result = await askuser_module.ask_user(ctx, question="q?")

    assert result == "answer"


async def test_ask_user_model_retries_when_no_interactive_user_is_attached():
    # The headless default raises NoInteractiveUserError; ask_user maps it to a model-readable
    # ModelRetry so an unattended run never hangs waiting for a human.
    ctx = _ctx(resolve_user_question=askuser_module.deny_user_question_resolver)

    with pytest.raises(ModelRetry) as excinfo:
        await askuser_module.ask_user(ctx, question="are you there?")

    assert "no interactive user" in str(excinfo.value).lower()


async def test_ask_user_model_retries_when_the_request_is_cancelled():
    # Abort / shutdown cancels the pending request; ask_user must surface a clean ModelRetry
    # instead of letting the CancelledError crash the turn or hang.
    async def cancelling_resolver(question: str) -> str:
        raise asyncio.CancelledError

    ctx = _ctx(resolve_user_question=cancelling_resolver)

    with pytest.raises(ModelRetry):
        await askuser_module.ask_user(ctx, question="still there?")


async def test_deny_user_question_resolver_raises_no_interactive_user_error():
    with pytest.raises(askuser_module.NoInteractiveUserError):
        await askuser_module.deny_user_question_resolver("a question")


# ask_through_proxy: the resolver of a run that has a proxy (ADR-0025)

_PROXY = "http://127.0.0.1:7801/r/tok_abcdefghijklmnop"


async def test_ask_through_proxy_returns_the_answer_or_why_there_is_none(monkeypatch):
    replies = iter(
        [
            httpx.Response(200, json={"answer": "831", "message": ""}),
            httpx.Response(200, json={"answer": "", "message": "The user skipped the question."}),
            httpx.Response(404, json={"detail": "no such run"}),
        ]
    )
    asked: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        asked.append(request)
        return next(replies)

    real = httpx.AsyncClient
    monkeypatch.setattr(
        askuser_module.httpx,
        "AsyncClient",
        lambda **kw: real(transport=httpx.MockTransport(handler), **kw),
    )
    monkeypatch.setattr(settings, "sql_proxy_url", _PROXY)

    assert await askuser_module.ask_through_proxy("Which product?") == "The user answered: 831"
    assert (
        await askuser_module.ask_through_proxy("Which branch?") == "The user skipped the question."
    )
    assert "could not be asked (404)" in await askuser_module.ask_through_proxy("Again?")
    assert str(asked[0].url) == f"{_PROXY}/_ask"
    assert json.loads(asked[0].content) == {"question": "Which product?", "options": [], "more": [], "term": ""}
    replies = iter([httpx.Response(200, json={"answer": "Scan 250", "message": ""})])
    two = [
        {"label": "Scan 250", "detail": "About 250 rows"},
        {"label": "One branch", "detail": ""},
    ]
    assert (
        await askuser_module.ask_through_proxy("How?", options=two) == "The user answered: Scan 250"
    )
    assert json.loads(asked[-1].content)["options"] == two
    replies = iter([httpx.Response(200, json={"answer": "1. What? -> A page", "message": ""})])
    more = [
        {"question": "Where?", "options": []},
        {"question": "Who?", "options": []},
        {"question": "x"},
    ]
    assert "1. What? -> A page" in await askuser_module.ask_through_proxy("What?", more=more)
    assert json.loads(asked[-1].content)["more"] == more[:2]  # three questions on a card at most

    monkeypatch.setattr(settings, "sql_proxy_url", "")
    assert "No user can answer" in await askuser_module.ask_through_proxy("Anyone?")
