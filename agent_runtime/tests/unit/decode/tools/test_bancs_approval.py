"""ask_visitor's part of the Kiro-style flow (APICookbook docs/build-design-plan.md, K2):
the approval kind goes to the proxy, and the run's clock mark exists only while a question waits."""

import json

import httpx

from decode.config.settings import settings
from decode.tools import bancs

PROXY = "http://10.0.0.49:7601/r/tok"


async def test_an_approval_card_reaches_the_proxy_and_the_clock_pauses_only_while_it_waits(
    monkeypatch, tmp_path
):
    mark = tmp_path / "question.open"
    asked: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        asked.append({**json.loads(request.content), "mark_while_waiting": mark.exists()})
        return httpx.Response(200, json={"answer": "Use this design", "message": ""})

    real = httpx.AsyncClient
    monkeypatch.setattr(
        bancs.httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(handler), **kw)
    )
    monkeypatch.setattr(settings, "bancs_proxy_url", PROXY)
    monkeypatch.setattr(settings, "question_open_file", mark)

    assert "Use this design" in await bancs.ask_visitor("Layout: ...", approval="design")
    await bancs.ask_visitor("Which customer?")

    assert asked[0]["approval"] == "design" and asked[0]["mark_while_waiting"]
    assert "approval" not in asked[1]
    assert not mark.exists()  # removed once the answer is in
