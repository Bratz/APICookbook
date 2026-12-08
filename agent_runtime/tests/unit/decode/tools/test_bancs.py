"""The BaNCS knowledge tools and prompt part (APICookbook fork F2a): proxy calls, offline."""

from __future__ import annotations

import json

import httpx
import pytest

from decode.config.settings import settings
from decode.tools import bancs

PROXY = "http://10.0.0.49:7601/r/tok_abcdefghijklmnop"


@pytest.fixture
def seen(monkeypatch):
    """Route the tools' HTTP to a fake proxy; return the requests it saw."""
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path.endswith("/_kb/endpoint/missing"):
            return httpx.Response(404, json={"detail": "no such run"})
        return httpx.Response(
            200, json={"path": request.url.path, "q": request.url.params.get("q")}
        )

    real = httpx.AsyncClient
    monkeypatch.setattr(
        bancs.httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(handler), **kw)
    )
    monkeypatch.setattr(settings, "bancs_proxy_url", PROXY)
    return requests


async def test_the_tools_read_the_runs_proxy(seen):
    found = json.loads(await bancs.search_api(None, "open account"))
    endpoint = json.loads(await bancs.get_endpoint(None, "createAccount"))
    schema = json.loads(await bancs.get_body_schema(None, "a/b c"))

    assert found == {"path": "/r/tok_abcdefghijklmnop/_kb/search", "q": "open account"}
    assert endpoint["path"].endswith("/_kb/endpoint/createAccount")
    assert schema["path"].endswith("/_kb/body-schema/a/b c")  # decoded by the server...
    assert seen[-1].url.raw_path.endswith(b"/_kb/body-schema/a%2Fb%20c")  # ...but one path segment
    assert all(str(r.url).startswith(PROXY) for r in seen)


async def test_a_proxy_error_is_text_for_the_model_not_an_exception(seen):
    result = await bancs.get_endpoint(None, "missing")

    assert result.startswith("The API knowledge service answered 404")


async def test_without_a_proxy_the_tools_say_so_and_the_prompt_has_no_bancs_part(monkeypatch):
    monkeypatch.setattr(settings, "bancs_proxy_url", "")

    assert await bancs.search_api(None, "x") == bancs._NOT_CONFIGURED
    assert bancs.instructions() == ""


def test_the_prompt_names_the_proxy_base_and_the_approval_rule(monkeypatch):
    monkeypatch.setattr(settings, "bancs_proxy_url", PROXY + "/")

    text = bancs.instructions()

    assert f"{PROXY}/Core" in text  # the only address the code may call
    assert "WAITS" in text and "403" in text  # writes are held; a refusal is final
    # F5 finding: a run must find real records and act; it asks the visitor only what it cannot look up
    # (operator runs, with nobody to answer, get an immediate "no visitor" from the proxy).
    assert "find a REAL one yourself" in text and "Never ask for permission to write" in text
    assert "ask_user" in text and "at most 6 ask_user calls in a run" in text
    assert "MAKE the call" in text
    # A run scanned 2,384 customers past its 300 calls, then slept and retried for 6 minutes.
    assert "at most 300 bank calls" in text and "count the calls of the whole job" in text
    assert "Never add sleeps or" in text and "RUN_CALL_LIMIT" in text
    assert "more bank calls than" in text  # an over-budget task is a reason to ask
    # The worker cannot install: the prompt names what the image has (sandbox/Dockerfile).
    assert "nothing can be installed" in text
    # B5 faults B to E: replace a missing package, plan past the call limit, search before "no data".
    assert "do not leave code that imports it" in text
    assert "count the calls of the whole job" in text and "the command that runs the rest" in text
    assert "Reaching the limit is a failed run" in text and "never on the whole job" in text
    assert "search with two other phrasings" in text and "in the bank's words" in text
    assert "flask, fastapi, uvicorn, pytest and pandas" in text
    assert "exactly TWO" in text and "`detail`" in text  # two plans, each with its trade-off
    # The agent sizes the solution: a script unless the task needs a database, an API or a page.
    assert "Build only the layers the task asks for" in text
    # A run left a Flask server running: it had started one and the image had no pkill.
    assert "framework's test client" in text and "stop it" in text
    # What serves HTTP says how to start it and which view it gets; a script is run in the terminal.
    assert "preview.json" in text
    assert '{"kind": "page", "command": "python app.py", "port": 5000}' in text
    assert '{"kind": "api", "command": "python api.py", "port": 8000, "routes":' in text
    assert "A script needs no preview.json" in text and "command-line arguments" in text
    assert "A bank write made in a preview waits for the visitor's approval" in text
    # A larger build starts with an interview and a spec the visitor approves.
    assert "interview first, then a spec, then build" in text and "`more_questions`" in text
    assert "SPEC.md" in text and '"Build this" and "Stop here"' in text
    assert "A small task gets no interview" in text
    # A five-file report that only read the bank got no interview, in three runs with three wordings:
    # the agent goes by what is open, not by a file count, so the rule now says that.
    assert "An open build: interview first" in text and "keeps data\n  between runs" in text
    assert "The\n  number of files does not decide it" in text and "larger" not in text
    # B5 eval: API builds whose task named every route were taken for scripts and got no spec or
    # "Build this" (api-blocks 3/3, api-accounts 1/3, page-fx 1/3). Naming the routes does not make it a script.
    assert "serves no API or page is\n  a script" in text and "names what to write" not in text
    assert "A task that names every route" in text and "neither skips the spec" in text
    assert "No other reason\n     lets an open build go without SPEC.md" in text  # no "say why" way out
    assert "never with bash (`cat >`" in text  # files written with bash hide the order of the work
    # The first fix was not enough (api-accounts and page-fx still skipped it, "the task already names both
    # routes"): the spec question is a check of the agent's reading, so it is asked however complete the task is.
    assert "also when the task already names every route, field and error" in text
    assert "The spec question of an open build is always asked" in text
    # A spec kept budgets in SQLite with no way to create one: the interview asks what the user
    # can do before it asks about layers, and the spec covers create and change for what it keeps.
    assert text.index("what the user can do with each thing") < text.index('c. the layers')
    assert "ask ONE more round" in text and "Never more than two rounds" in text
    assert "complete for what it stores" in text and '"Not built:" lines' in text
    # The spec is checkable: numbered requirements with a check each, a test per requirement, and a
    # closing table. A run built without confirming the spec, so the confirmation is now a MUST.
    assert "requirements R1, R2" in text and '"Check:" line' in text and '"Out of scope:"' in text
    assert "one test for each requirement" in text and "test_r1_" in text
    assert "You MUST get the visitor's answer to this question" in text
    assert "update SPEC.md" in text  # a follow-up keeps the spec current
    # Builds stored money as REAL, let collection records be changed with no trace and showed tables
    # wider than the preview: house standards for each layer, named in the spec and tested.
    assert "House standards" in text and "never as a float or REAL" in text
    assert "textContent" in text and '{"error": "<code>", "message": "<one sentence>"}' in text
    assert "append-only history" in text and "no sideways scrolling, not even inside a box" in text
    assert "each table row becomes a card" in text  # a build let its tables scroll sideways in a box
    # A fraud radar's freeze showed the visitor a raw cashBlock payload: writes carry a business sentence
    # for the approval card, and a page asks Yes / No in business words before it writes.
    assert "`X-Approval-Summary`: one sentence in business words" in text
    assert "Before any change to bank data the page asks first" in text and "Yes / No buttons" in text
    # Built pages each looked different from the portal: they start from its house style, sent whole.
    assert "Start the page's <style> with this house style" in text and bancs.HOUSE_CSS in text
    assert bancs.HOUSE_CSS.count("{") == bancs.HOUSE_CSS.count("}") and "content:attr(data-label)" in bancs.HOUSE_CSS
    assert '"Standards:" line' in text and "one test for each house standard" in text
    # How the agent writes to the visitor, and that SPEC.md is written as a reference.
    assert "How to write to the visitor" in text and "no em dashes" in text
    assert "Never invent a fact" in text and "SPEC.md is a reference, not a conversation" in text
    # F5 finding: the one remaining miss called a path the spec does not have.
    assert "must be the `url_template` of an operation get_endpoint returned" in text
    # Questions about the API get an answer from the spec; anything off-topic is declined.
    assert "A QUESTION about the API" in text and "make no bank calls" in text
    assert "decline in\n  one sentence" in text


async def test_ask_visitor_returns_the_answer_or_why_there_is_none(monkeypatch):
    replies = iter(
        [
            httpx.Response(200, json={"answer": "831", "message": ""}),
            httpx.Response(
                200, json={"answer": "", "message": "The visitor skipped the question."}
            ),
            httpx.Response(404, json={"detail": "no such run"}),
        ]
    )
    asked: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        asked.append(request)
        return next(replies)

    real = httpx.AsyncClient
    monkeypatch.setattr(
        bancs.httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(handler), **kw)
    )
    monkeypatch.setattr(settings, "bancs_proxy_url", PROXY)

    assert await bancs.ask_visitor("Which product?") == "The visitor answered: 831"
    assert await bancs.ask_visitor("Which branch?") == "The visitor skipped the question."
    assert "could not be asked (404)" in await bancs.ask_visitor("Again?")
    assert str(asked[0].url) == f"{PROXY}/_ask"
    assert json.loads(asked[0].content) == {"question": "Which product?", "options": [], "more": []}
    replies = iter([httpx.Response(200, json={"answer": "Scan 250", "message": ""})])
    two = [
        {"label": "Scan 250", "detail": "About 250 calls"},
        {"label": "One branch", "detail": ""},
    ]
    assert await bancs.ask_visitor("How?", options=two) == "The visitor answered: Scan 250"
    assert json.loads(asked[-1].content)["options"] == two
    replies = iter([httpx.Response(200, json={"answer": "1. What? -> A page", "message": ""})])
    more = [
        {"question": "Where?", "options": []},
        {"question": "Who?", "options": []},
        {"question": "x"},
    ]
    assert "1. What? -> A page" in await bancs.ask_visitor("What?", more=more)
    assert json.loads(asked[-1].content)["more"] == more[:2]  # three questions on a card at most

    monkeypatch.setattr(settings, "bancs_proxy_url", "")
    assert "No visitor can answer" in await bancs.ask_visitor("Anyone?")
