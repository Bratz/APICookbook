"""Build & run's BaNCS proxy and operator routes (docs/decode-fork-plan.md, F2a).

The proxy runs in-process against a fake bank, in ONE event loop (held writes wait on an
asyncio.Event, exactly as in production, where the proxy shares the app's loop).
"""

import asyncio
import io
import json
import pathlib
import tempfile
import zipfile

import httpx
import pytest

from backend import api_lookup, build_pass, build_proxy, build_routes

BANK_CALLS: list[httpx.Request] = []


def _fake_bank(request: httpx.Request) -> httpx.Response:
    BANK_CALLS.append(request)
    return httpx.Response(200, json={"bank": "ok", "path": request.url.path})


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def proxy(monkeypatch):
    BANK_CALLS.clear()
    monkeypatch.setattr(build_proxy, "_bank_client",
                        lambda: httpx.AsyncClient(transport=httpx.MockTransport(_fake_bank)))
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=build_proxy.proxy_app), base_url="http://proxy")
    run = build_proxy.new_run()
    yield client, run
    build_proxy.end_run(run.token)


@pytest.mark.anyio
async def test_a_knowledge_lookup_that_misses_its_route_never_reaches_the_bank(proxy):
    client, run = proxy
    # get_endpoint given a path: the encoded slashes break the {name} match, so it fell through to the bank.
    missed = await client.get(f"/r/{run.token}/_kb/endpoint/payments%2Ftransfers%2Flist")

    assert missed.status_code == 404 and "operation name" in missed.json()["error"]
    assert BANK_CALLS == [] and build_proxy.calls(run.token) == []  # not sent, not counted, not in the log


@pytest.mark.anyio
async def test_past_its_call_limit_a_run_gets_a_final_403_and_the_log_shows_it_once(proxy, monkeypatch):
    client, run = proxy
    monkeypatch.setattr(build_proxy, "MAX_CALLS_PER_RUN", 2)
    url = f"/r/{run.token}/Core/customerManagement/customer/list/1"
    for _ in range(2):
        assert (await client.get(url)).status_code == 200

    refused = [await client.get(url) for _ in range(3)]

    # 403, not 429: a 429 made an agent sleep and retry against a limit that never resets.
    assert {r.status_code for r in refused} == {403}
    assert refused[0].json()["code"] == "RUN_CALL_LIMIT" and "Do not retry" in refused[0].json()["error"]
    assert len(BANK_CALLS) == 2  # nothing past the limit reached the bank
    limited = [c for c in build_proxy.calls(run.token) if c.get("decision") == "limit"]
    assert len(limited) == 1  # one line in the visitor's log, not one per retry


async def _until_pending(token: str) -> dict:
    for _ in range(100):
        held = build_proxy.pending(token)
        if held:
            return held[0]
        await asyncio.sleep(0.01)
    raise AssertionError("no write was held")


@pytest.mark.anyio
async def test_a_get_passes_straight_through_with_the_bank_headers(proxy):
    client, run = proxy
    response = await client.get(f"/r/{run.token}/Core/accountManagement/account/balanceDetails/42")

    assert response.status_code == 200
    assert response.json()["path"] == "/Core/accountManagement/account/balanceDetails/42"
    sent = BANK_CALLS[-1]
    assert sent.url.host == httpx.URL(build_proxy.settings.api_base_url).host  # only ever the bank
    assert {"entity", "userid", "languagecode"} <= {k.lower() for k in sent.headers}


@pytest.mark.anyio
async def test_a_write_is_held_until_approved(proxy):
    client, run = proxy
    call = asyncio.create_task(client.post(f"/r/{run.token}/Core/customer", json={"name": "A"}))

    held = await _until_pending(run.token)
    assert held["method"] == "POST" and held["path"] == "/Core/customer" and '"A"' in held["body"]
    assert not BANK_CALLS  # nothing reached the bank while it waits

    build_proxy.decide(run.token, held["id"], approve=True)
    response = await call

    assert response.status_code == 200
    assert BANK_CALLS[-1].method == "POST"


@pytest.mark.anyio
async def test_a_held_write_carries_the_apps_summary_but_the_bank_never_sees_it(proxy):
    client, run = proxy
    call = asyncio.create_task(client.post(f"/r/{run.token}/Core/accountManagement/account/cashBlock",
                                           json={"cashBlock": {"blockAmount": 12470}},
                                           headers={"X-Approval-Summary": "Freeze account 1001:   block 12,470.00 USD"}))

    held = await _until_pending(run.token)
    assert held["summary"] == "Freeze account 1001: block 12,470.00 USD"  # one line, for the approval card
    build_proxy.decide(run.token, held["id"], approve=True)
    await call
    assert "x-approval-summary" not in {k.lower() for k in BANK_CALLS[-1].headers}


@pytest.mark.anyio
async def test_a_rejected_write_never_reaches_the_bank(proxy):
    client, run = proxy
    call = asyncio.create_task(client.delete(f"/r/{run.token}/Core/customer/7"))

    held = await _until_pending(run.token)
    build_proxy.decide(run.token, held["id"], approve=False)
    response = await call

    assert response.status_code == 403
    assert "was not sent to the bank" in response.json()["error"]
    assert not BANK_CALLS


@pytest.mark.anyio
async def test_an_unanswered_write_times_out_as_rejected(proxy, monkeypatch):
    client, run = proxy
    monkeypatch.setattr(build_proxy, "WRITE_TIMEOUT_S", 0.05)

    response = await client.put(f"/r/{run.token}/Core/customer/7", json={})

    assert response.status_code == 403
    assert "in time" in response.json()["error"]
    assert not BANK_CALLS


@pytest.mark.anyio
async def test_a_token_stops_working_when_its_run_ends(proxy):
    client, run = proxy
    build_proxy.end_run(run.token)

    assert (await client.get(f"/r/{run.token}/Core/x")).status_code == 404
    assert (await client.get("/r/not-a-token/Core/x")).status_code == 404
    assert not BANK_CALLS


@pytest.mark.anyio
async def test_ending_a_run_rejects_its_held_writes(proxy):
    client, run = proxy
    call = asyncio.create_task(client.post(f"/r/{run.token}/Core/customer", json={}))
    await _until_pending(run.token)

    build_proxy.end_run(run.token)

    assert (await call).status_code == 403
    assert not BANK_CALLS


@pytest.mark.anyio
async def test_the_knowledge_endpoints_point_the_agent_at_its_proxy(client, proxy):
    # `client` (conftest) runs the app's lifespan, which loads the knowledge base the proxy reads.
    proxy_client, run = proxy
    hits = (await proxy_client.get(f"/r/{run.token}/_kb/search", params={"q": "account balance"})).json()
    assert hits and "endpoint" in hits[0]

    endpoint = (await proxy_client.get(f"/r/{run.token}/_kb/endpoint/{hits[0]['endpoint']}")).json()

    assert endpoint["url_template"].startswith(build_proxy.public_base(run.token) + "/Core")
    assert "demoapps" not in endpoint["url_template"]  # never the bank's own host


RUN_ID = "r" * 32


@pytest.fixture
def open_build(monkeypatch, tmp_path, client):
    """Build & run open to signed-in visitors, against a fake runner, with a fresh ledger (1 run/hour/IP)."""
    monkeypatch.setenv("RUNNER_TOKEN", "x" * 40)
    monkeypatch.setenv("BUILD_PUBLIC", "true")
    monkeypatch.setenv("BUILD_PASS_SECRET", "test-secret-for-passes")
    monkeypatch.setitem(client.headers, "X-Build-Pass", build_pass.make("visitor")["pass"])
    monkeypatch.setattr(build_routes, "_GUARD",
                        build_routes.AgentGuard(tmp_path, per_hour=1, daily_usd=5, monthly_usd=50))
    build_routes._RUNS.clear()

    async def fake_runner(method, path, json=None):
        if method == "POST":
            return httpx.Response(202, json={"id": RUN_ID})
        return httpx.Response(200, json={"status": "running"})

    async def no_watcher(run_id):
        return None

    monkeypatch.setattr(build_routes, "_call_runner", fake_runner)
    monkeypatch.setattr(build_routes, "_settle_when_done", no_watcher)
    return build_routes._GUARD


def test_a_visitor_starts_a_run_and_gets_its_own_hidden_key(client, open_build):
    started = client.post("/api/build/runs", json={"task": "list customers"})

    assert started.status_code == 202
    run_id, key = started.json()["id"], started.json()["key"]
    assert run_id == RUN_ID and len(key) >= 32
    assert client.get(f"/api/build/runs/{run_id}", headers={"X-Run-Key": key}).status_code == 200
    # Another tab, or someone who only guessed the id, sees nothing.
    assert client.get(f"/api/build/runs/{run_id}").status_code == 404
    assert client.get(f"/api/build/runs/{run_id}", headers={"X-Run-Key": "x" * 32}).status_code == 404
    assert client.delete(f"/api/build/runs/{run_id}", headers={"X-Run-Key": "nope"}).status_code == 404


def test_the_per_ip_cap_answers_in_build_and_runs_own_words(client, open_build):
    assert client.post("/api/build/runs", json={"task": "a"}).status_code == 202

    refused = client.post("/api/build/runs", json={"task": "b"})

    assert refused.status_code == 429
    assert refused.json()["message"] == "You have started 1 runs in the last hour; please try again later."
    # The operator skips the per-IP limit (the USD caps still bind everyone through the ledger).
    assert client.post("/api/build/runs", json={"task": "c"},
                       headers={"Authorization": "Bearer " + "x" * 40}).status_code == 202


def test_only_an_operators_eval_run_waits_for_scripted_answers(client, open_build):
    """docs/build-eval-plan.md B1: answers "eval" lets the build eval answer; nothing else changes."""
    operator = {"Authorization": "Bearer " + "x" * 40}

    def visitor_flag(started):
        assert started.status_code == 202, started.text
        return build_proxy.RUNS[build_routes._RUNS[started.json()["id"]].token].visitor

    assert visitor_flag(client.post("/api/build/runs", json={"task": "t", "answers": "eval"}, headers=operator))
    assert not visitor_flag(client.post("/api/build/runs", json={"task": "t"}, headers=operator))  # F5, smoke
    assert visitor_flag(client.post("/api/build/runs", json={"task": "t", "answers": "eval"}))  # a visitor: as ever
    assert client.post("/api/build/runs", json={"task": "t", "answers": "yes"}, headers=operator).status_code == 422


def test_a_visitor_must_sign_in_to_start_a_run(client, open_build, monkeypatch):
    monkeypatch.delitem(client.headers, "X-Build-Pass")
    refused = client.post("/api/build/runs", json={"task": "t"})
    assert refused.status_code == 401 and refused.json()["error"] == "sign_in"
    assert client.post("/api/build/runs", json={"task": "t"}, headers={"X-Build-Pass": "forged.pass"}).status_code == 401
    assert client.post("/api/build/runs", json={"task": "t"}, headers={"X-Build-Pass": build_pass.make("v")["pass"]}).status_code == 202


def test_starting_is_closed_unless_the_mode_is_public(client, open_build, monkeypatch):
    monkeypatch.setenv("BUILD_PUBLIC", "false")

    assert client.post("/api/build/runs", json={"task": "t"}).status_code == 401
    assert client.get("/api/build/status").json()["available"] is False


def test_the_build_routes_are_off_without_a_runner_token(client, monkeypatch):
    monkeypatch.delenv("RUNNER_TOKEN", raising=False)

    assert client.post("/api/build/runs", json={"task": "t"}).status_code == 503
    assert client.get("/api/build/status").json()["available"] is False


@pytest.mark.anyio
async def test_a_runs_cost_is_recorded_once_and_its_token_ends(open_build):
    proxy = build_proxy.new_run()
    build_routes._RUNS["s" * 32] = build_routes.BuildRun(token=proxy.token, key="k" * 32)
    final = {"status": "completed", "summary": {"cost_usd": 0.21, "input_tokens": 9, "output_tokens": 1}}

    await build_routes.settle("s" * 32, final)
    await build_routes.settle("s" * 32, final)  # the stream and the watcher may both finish it

    assert open_build.status()["today_usd"] == 0.21
    assert len(open_build.ledger.read_text(encoding="utf-8").splitlines()) == 1
    assert not proxy.alive


@pytest.mark.anyio
async def test_the_stream_merges_steps_writes_and_bank_calls_then_ends(monkeypatch):
    run = build_proxy.new_run()
    held = build_proxy.HeldWrite(id="w1", method="POST", path="/Core/customer", body_preview="{}")
    run.writes["w1"] = held
    run.calls.append({"method": "GET", "path": "/Core/a", "status": 200})
    run.calls.append({"method": "POST", "path": "/Core/customer", "write_id": "w1"})  # still waiting
    pages = iter([
        {"status": "running", "events": [{"type": "tool_call", "tool": "bash"}], "next": 1},
        {"status": "completed", "events": [], "next": 1},
    ])

    async def fake_runner(method, path, json=None):
        if path.endswith("/events?after=0") or path.endswith("/events?after=1"):
            page = next(pages)
            if page["status"] == "completed":  # the visitor approved in between
                build_proxy.decide(run.token, "w1", approve=True)
                run.calls[1].update(decision="approved", status=201)
            return httpx.Response(200, json=page)
        return httpx.Response(200, json={"status": "completed", "exit_code": 0, "answer": "done", "summary": {},
                                         "acceptance": {"counts": {"passed": 1}}})

    monkeypatch.setattr(build_routes, "_call_runner", fake_runner)
    monkeypatch.setattr(build_routes, "STREAM_POLL_S", 0)

    monkeypatch.setattr(build_routes, "_GUARD", build_routes.AgentGuard(pathlib.Path(tempfile.mkdtemp())))
    build_routes._RUNS["r1"] = build_routes.BuildRun(token=run.token, key="k" * 32)
    chunks = [c async for c in build_routes.stream_run("r1", run.token)]
    kinds = [c.split("\n", 1)[0].removeprefix("event: ") for c in chunks]

    assert kinds == ["step", "write", "bank_call", "write_decided", "bank_call", "done"]
    assert '"answer": "done"' in chunks[-1] and '"acceptance": {"counts"' in chunks[-1]  # the checks reach the page
    assert not run.alive  # the stream ends the run's token with it


def test_a_runs_files_come_back_pointed_at_the_real_bank(client, open_build, monkeypatch):
    started = client.post("/api/build/runs", json={"task": "list customers"}).json()
    run_id, key = started["id"], started["key"]
    private = build_proxy.public_base(build_routes._RUNS[run_id].token)
    code = f'BASE = "{private}/Core"\nrequests.get(BASE + "/customerManagement/customer/list/1")\n'

    async def fake_runner(method, path, json=None):
        assert path == f"/runs/{run_id}/files"
        return httpx.Response(200, json={"status": "completed", "skipped": 1, "files": [
            {"path": "list.py", "content": code}, {"path": "../escape.py", "content": "x"}]})

    monkeypatch.setattr(build_routes, "_call_runner", fake_runner)

    listing = client.get(f"/api/build/runs/{run_id}/files", headers={"X-Run-Key": key}).json()
    assert [f["path"] for f in listing["files"]] == ["list.py"]  # nothing that climbs out of the folder
    assert listing["files"][0]["content"].startswith('BASE = "https://demoapps.tcsbancs.com/Core"')
    assert "/r/" not in listing["files"][0]["content"]  # the run's private proxy token is gone
    # The page builds the zip itself (a .zip request gets a 403 on some networks): it needs the README.
    assert "BANCS_ACCESS_TOKEN" in listing["readme"] and "entity: GPRDTTSTOU" in listing["readme"]

    zipped = client.get(f"/api/build/runs/{run_id}/files.zip", headers={"X-Run-Key": key})
    assert zipped.headers["content-type"] == "application/zip"
    with zipfile.ZipFile(io.BytesIO(zipped.content)) as archive:
        assert sorted(archive.namelist()) == ["bancs-run/README.txt", "bancs-run/list.py"]
        readme = archive.read("bancs-run/README.txt").decode()
        assert "entity: GPRDTTSTOU" in readme
        # It names the token variable and must not also say there is no token.
        assert "BANCS_ACCESS_TOKEN" in readme and "No sign-in or token" not in readme
    assert client.get(f"/api/build/runs/{run_id}/files").status_code == 404  # no key, nothing


def test_a_follow_up_carries_the_runs_files_and_a_short_note(client, open_build, monkeypatch):
    operator = {"Authorization": "Bearer " + "x" * 40}  # skips the 1-run-per-hour test cap
    first = client.post("/api/build/runs", json={"task": "list deposits"}, headers=operator).json()
    old_private = build_proxy.public_base(build_routes._RUNS[first["id"]].token)
    sent = {}

    async def fake_runner(method, path, json=None):
        if method == "POST":
            sent.update(json)
            return httpx.Response(202, json={"id": "f" * 32})
        if path.endswith("/files"):
            return httpx.Response(200, json={"status": "completed", "skipped": 0, "files": [
                {"path": "td.py", "content": f'B = "{old_private}/Core"\n'},
                {"path": "tests/acceptance/bankcheck.py", "content": f'# set BANK_URL ({api_lookup.BASE_URL})\n'}]})
        return httpx.Response(200, json={"status": "completed", "answer": f"Wrote td.py against {old_private}/Core."})

    monkeypatch.setattr(build_routes, "_call_runner", fake_runner)

    second = client.post("/api/build/runs", headers=operator, json={
        "task": "add the interest rate", "previous": {"id": first["id"], "key": first["key"]}})

    assert second.status_code == 202
    new_private = build_proxy.public_base(build_routes._RUNS["f" * 32].token)
    assert sent["files"] == [{"path": "td.py", "content": f'B = "{new_private}/Core"\n'},  # the new run's proxy
                             {"path": "tests/acceptance/bankcheck.py",  # the checks as written: their checksums hold
                              "content": f'# set BANK_URL ({api_lookup.BASE_URL})\n'}]
    assert sent["task"].endswith("New task: add the interest rate")
    assert "Previous task: list deposits" in sent["task"] and "td.py" in sent["task"]
    assert old_private not in sent["task"]  # the old run's token never reaches the new run
    assert build_routes._RUNS["f" * 32].task == "add the interest rate"

    stranger = client.post("/api/build/runs", headers=operator, json={
        "task": "t", "previous": {"id": first["id"], "key": "not-the-key"}})
    assert stranger.status_code == 404  # only the browser that ran it can follow it up


@pytest.mark.anyio
@pytest.mark.parametrize(("sent", "expected"), [(None, "application/json"), ("*/*", "application/json"),
                                                ("application/xml", "application/xml")])
async def test_the_proxy_asks_the_bank_for_json(proxy, sent, expected):
    # The bank answers XML to no Accept or */*, which is what requests, httpx and curl send.
    client, run = proxy
    headers = {"Accept": sent} if sent else {}
    await client.get(f"/r/{run.token}/Core/accountManagement/account/balanceDetails/42", headers=headers)
    assert BANK_CALLS[-1].headers["accept"] == expected


@pytest.mark.anyio
@pytest.mark.parametrize("agent_sent", [None, "", "something-else"])
async def test_the_proxy_sends_the_visitors_token_whatever_the_code_sent(proxy, agent_sent):
    client, run = proxy
    run.bank_token = "visitor-token-1"
    headers = {"Accesstoken": agent_sent} if agent_sent is not None else {}
    await client.get(f"/r/{run.token}/Core/accountManagement/account/balanceDetails/42", headers=headers)
    assert BANK_CALLS[-1].headers["accesstoken"] == "visitor-token-1"
    assert "visitor-token-1" not in repr(run)


def test_a_visitor_run_needs_a_bank_token_and_the_run_carries_it(client, open_build, monkeypatch):
    monkeypatch.setattr(build_proxy.settings, "bancs_token_required", True)

    refused = client.post("/api/build/runs", json={"task": "t"})
    assert refused.status_code == 401 and "Accesstoken" in refused.json()["error"]

    started = client.post("/api/build/runs", json={"task": "t"}, headers={"Accesstoken": "visitor-token-1"})
    assert started.status_code == 202
    assert build_proxy.RUNS[build_routes._RUNS[RUN_ID].token].bank_token == "visitor-token-1"
    # The operator (evals, smoke runs) does not need one.
    assert client.post("/api/build/runs", json={"task": "c"},
                       headers={"Authorization": "Bearer " + "x" * 40}).status_code == 202


@pytest.mark.anyio
async def test_an_approved_write_keeps_the_banks_answer_and_a_repeat_is_not_asked_again(proxy):
    client, run = proxy
    first = asyncio.create_task(client.post(f"/r/{run.token}/Core/customer", json={"name": "Ada"}))
    held = await _until_pending(run.token)
    build_proxy.decide(run.token, held["id"], approve=True)
    assert (await first).status_code == 200
    sent = build_proxy.calls(run.token)[-1]
    assert sent["status"] == 200 and '"bank"' in sent["answer"]  # the page shows this on the card

    # A script re-run sends the very same write: answered from the first approval, the bank not called again.
    again = await client.post(f"/r/{run.token}/Core/customer", json={"name": "Ada"})
    assert again.status_code == 200 and again.json() == (await first).json()
    assert len(BANK_CALLS) == 1 and build_proxy.pending(run.token) == []
    assert build_proxy.calls(run.token)[-1]["repeat_of"] == held["id"]

    # A different body is a different write: it is held again.
    other = asyncio.create_task(client.post(f"/r/{run.token}/Core/customer", json={"name": "Bea"}))
    held_again = await _until_pending(run.token)
    assert held_again["id"] != held["id"]
    build_proxy.decide(run.token, held_again["id"], approve=False)
    assert (await other).status_code == 403


@pytest.mark.anyio
async def test_a_rejected_write_repeated_is_refused_without_asking(proxy):
    client, run = proxy
    first = asyncio.create_task(client.delete(f"/r/{run.token}/Core/customer/7"))
    held = await _until_pending(run.token)
    build_proxy.decide(run.token, held["id"], approve=False)
    assert (await first).status_code == 403

    again = await client.delete(f"/r/{run.token}/Core/customer/7")
    assert again.status_code == 403 and "rejected the same request" in again.json()["error"]
    assert not BANK_CALLS and build_proxy.pending(run.token) == []


@pytest.mark.anyio
async def test_the_stream_sends_an_approved_write_only_once_the_bank_answered(monkeypatch):
    run = build_proxy.new_run()
    run.writes["w1"] = build_proxy.HeldWrite(id="w1", method="POST", path="/Core/customer", body_preview="{}")
    run.calls.append({"method": "POST", "path": "/Core/customer", "write_id": "w1"})
    pages = iter([
        {"status": "running", "events": [], "next": 0},  # approved, the bank not answered yet
        {"status": "running", "events": [], "next": 0},  # the bank answered
        {"status": "completed", "events": [], "next": 0},
    ])
    seen = []

    async def fake_runner(method, path, json=None):
        if "/events" in path:
            page = next(pages)
            seen.append(page)
            if len(seen) == 1:
                build_proxy.decide(run.token, "w1", approve=True)
                run.calls[0]["decision"] = "approved"
            if len(seen) == 2:
                run.calls[0].update(status=400, answer='{"description": "BP_WITH_SAME_NAME_AND_DOB_ALREADY_EXISTS"}')
            return httpx.Response(200, json=page)
        return httpx.Response(200, json={"status": "completed", "exit_code": 0, "answer": "done", "summary": {}})

    monkeypatch.setattr(build_routes, "_call_runner", fake_runner)
    monkeypatch.setattr(build_routes, "STREAM_POLL_S", 0)
    monkeypatch.setattr(build_routes, "_GUARD", build_routes.AgentGuard(pathlib.Path(tempfile.mkdtemp())))
    build_routes._RUNS["r2"] = build_routes.BuildRun(token=run.token, key="k" * 32)
    chunks = [c async for c in build_routes.stream_run("r2", run.token)]
    kinds = [c.split("\n", 1)[0].removeprefix("event: ") for c in chunks]

    # write_decided right away; the bank_call only once it carries the bank's status and answer
    assert kinds == ["write", "write_decided", "bank_call", "done"]
    bank = chunks[kinds.index("bank_call")]
    assert '"status": 400' in bank and "BP_WITH_SAME_NAME" in bank


async def _until_question(token: str) -> dict:
    for _ in range(100):
        open_ = [q for q in build_proxy.questions(token) if q["status"] == "pending"]
        if open_:
            return open_[0]
        await asyncio.sleep(0.01)
    raise AssertionError("no question was held")


@pytest.mark.anyio
async def test_the_agents_question_waits_for_the_visitors_answer(proxy, monkeypatch):
    client, run = proxy
    ask = asyncio.create_task(client.post(f"/r/{run.token}/_ask", json={"question": "Which product, 831 or 5199?"}))
    held = await _until_question(run.token)
    assert held["question"] == "Which product, 831 or 5199?" and held["timeout_s"] == 300

    assert build_proxy.answer_question(run.token, held["id"], "  831  ").status == "answered"
    assert (await ask).json() == {"answer": "831", "message": ""}
    assert build_proxy.answer_question(run.token, held["id"], "again") is None  # answered once

    monkeypatch.setattr(build_proxy, "QUESTION_TIMEOUT_S", 0.05)  # nobody answers this one
    late = await client.post(f"/r/{run.token}/_ask", json={"question": "Which branch?"})
    assert late.json()["answer"] == "" and "did not answer in time" in late.json()["message"]
    monkeypatch.setattr(build_proxy, "MAX_QUESTIONS_PER_RUN", 2)
    capped = await client.post(f"/r/{run.token}/_ask", json={"question": "One more?"})
    assert "the limit" in capped.json()["message"] and len(build_proxy.questions(run.token)) == 2


@pytest.mark.anyio
async def test_three_approval_cards_sit_outside_the_question_limit_once_each(proxy, monkeypatch):
    # docs/build-design-plan.md K2, decision 5: three approvals plus six questions pass; a second
    # design card counts against the six.
    client, run = proxy
    monkeypatch.setattr(build_proxy, "QUESTION_TIMEOUT_S", 0.01)  # nobody answers; each one is still held
    for kind in build_proxy.APPROVALS:
        await client.post(f"/r/{run.token}/_ask", json={"question": f"Approve {kind}?", "approval": kind})
    for i in range(5):
        await client.post(f"/r/{run.token}/_ask", json={"question": f"Q{i}?"})
    again = await client.post(f"/r/{run.token}/_ask", json={"question": "Design again?", "approval": "design"})
    assert "did not answer in time" in again.json()["message"]  # asked: the sixth question
    capped = await client.post(f"/r/{run.token}/_ask", json={"question": "Q6?", "approval": "nonsense"})
    assert "the limit" in capped.json()["message"]
    held = build_proxy.questions(run.token)
    assert len(held) == 9 and [q["approval"] for q in held[:3]] == list(build_proxy.APPROVALS)
    assert held[-1]["approval"] == ""  # the second design card was an ordinary question


@pytest.mark.anyio
async def test_a_question_carries_two_labelled_options_or_none(proxy):
    client, run = proxy
    ask = asyncio.create_task(client.post(f"/r/{run.token}/_ask", json={
        "question": "This needs 2,400 calls; the run has 300. How should I scan?",
        "options": [{"label": "Scan a sample of 250", "detail": "About 250 calls; " + "y" * 200},
                    {"label": ""}, {"label": "x" * 200}, "A third one"]}))
    held = await _until_question(run.token)

    # blanks dropped, two kept, label 80 and detail 120 characters at most
    assert held["options"] == [{"label": "Scan a sample of 250", "detail": ("About 250 calls; " + "y" * 200)[:120]},
                               {"label": "x" * 80, "detail": ""}]
    build_proxy.answer_question(run.token, held["id"], "Scan a sample of 250")  # the page sends the label
    assert (await ask).json()["answer"] == "Scan a sample of 250"

    # One option is not a choice, and a non-list is ignored: both go out as plain questions.
    for i, sent in enumerate(([{"label": "Only one"}], "not a list")):
        q = asyncio.create_task(client.post(f"/r/{run.token}/_ask", json={"question": f"Open {i}?", "options": sent}))
        held = await _until_question(run.token)
        assert held["question"] == f"Open {i}?" and held["options"] == []
        build_proxy.answer_question(run.token, held["id"], "")
        await q


@pytest.mark.anyio
async def test_writes_stop_after_three_refusals_until_the_visitor_answers(proxy, monkeypatch):
    client, run = proxy
    monkeypatch.setattr(build_proxy, "_bank_client",
                        lambda: httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(400, json={"description": "NO_DATA_FOUND"}))))

    async def approved_write(product):
        call = asyncio.create_task(client.post(f"/r/{run.token}/Core/accountManagement/account", json={"product": product}))
        held = await _until_pending(run.token)
        build_proxy.decide(run.token, held["id"], approve=True)
        return await call

    for product in (304, 5199, 290):
        assert (await approved_write(product)).status_code == 400

    stopped = await client.post(f"/r/{run.token}/Core/accountManagement/account", json={"product": 5237})
    assert stopped.status_code == 409 and "ask_user" in stopped.json()["error"]
    assert build_proxy.pending(run.token) == []  # the visitor was not asked about it
    assert build_proxy.calls(run.token)[-1]["decision"] == "stopped"

    # The visitor answers a question: the run may write again.
    ask = asyncio.create_task(client.post(f"/r/{run.token}/_ask", json={"question": "Which product?"}))
    build_proxy.answer_question(run.token, (await _until_question(run.token))["id"], "831")
    await ask
    assert (await approved_write(831)).status_code == 400  # held and sent again


@pytest.mark.anyio
async def test_an_interview_asks_up_to_three_questions_on_one_card(proxy):
    client, run = proxy
    two = [{"label": "Script only", "detail": "One file"}, {"label": "API with a page", "detail": "Flask"}]
    ask = asyncio.create_task(client.post(f"/r/{run.token}/_ask", json={
        "question": "What should I build?", "options": two,
        "more": [{"question": "Where should data be kept?", "options": [{"label": "SQLite"}, {"label": "Nowhere"}]},
                 {"question": "Which customer?"}, {"question": "A fourth question"}, "not a question"]}))
    held = await _until_question(run.token)

    # one card, one of the run's 3 asks: the first question plus at most two more
    assert [m["question"] for m in held["more"]] == ["Where should data be kept?", "Which customer?"]
    assert held["more"][0]["options"][0] == {"label": "SQLite", "detail": ""} and held["more"][1]["options"] == []
    assert len(build_proxy.questions(run.token)) == 1

    build_proxy.answer_question(run.token, held["id"], "", ["API with a page", "", " 3 "])
    answer = (await ask).json()["answer"]
    # the agent reads each answer next to its question; an unanswered one is its own to decide
    assert answer.splitlines() == ["1. What should I build? -> API with a page",
                                   "2. Where should data be kept? -> (no answer: decide yourself)",
                                   "3. Which customer? -> 3"]

    skipped = asyncio.create_task(client.post(f"/r/{run.token}/_ask", json={
        "question": "Build this?", "more": [{"question": "Sure?"}]}))
    held = await _until_question(run.token)
    assert build_proxy.answer_question(run.token, held["id"], "", ["", ""]).status == "skipped"  # nothing answered
    assert (await skipped).json()["answer"] == ""


def test_only_the_runs_page_can_answer_its_question(client, open_build):
    started = client.post("/api/build/runs", json={"task": "t"}).json()
    run = build_routes._RUNS[started["id"]]
    held = build_proxy.HeldQuestion(id="q1", question="Which product?")
    build_proxy.RUNS[run.token].questions["q1"] = held
    url = f"/api/build/runs/{started['id']}/questions/q1"

    assert client.post(url, json={"answer": "831"}).status_code == 404  # no run key
    answered = client.post(url, json={"answer": "831"}, headers={"X-Run-Key": started["key"]})
    assert answered.status_code == 200 and answered.json()["status"] == "answered" and held.answer == "831"
    assert client.post(url, json={"answer": "x"}, headers={"X-Run-Key": started["key"]}).status_code == 404

    # an interview card sends one answer per question
    card = build_proxy.HeldQuestion(id="q2", question="What?", more=[{"question": "Where?", "options": []}])
    build_proxy.RUNS[run.token].questions["q2"] = card
    sent = client.post(url.replace("q1", "q2"), json={"answers": ["A page", "SQLite"]},
                       headers={"X-Run-Key": started["key"]})
    assert sent.status_code == 200 and card.answer == "1. What? -> A page\n2. Where? -> SQLite"
    too_many = client.post(url.replace("q1", "q2"), json={"answers": ["a"] * 4}, headers={"X-Run-Key": started["key"]})
    assert too_many.status_code == 422


@pytest.mark.anyio
async def test_an_operator_run_gets_no_visitor_at_once(proxy):
    client, run = proxy
    run.visitor = False  # an eval or smoke run
    reply = (await client.post(f"/r/{run.token}/_ask", json={"question": "Which product?"})).json()
    assert reply["answer"] == "" and "No visitor is watching" in reply["message"]
    assert build_proxy.questions(run.token) == []


# ---------------------------------------------------------------- preview: the built app, for this run's page only
PREVIEW_FILES = [
    {"path": "app.py", "content": 'BASE = "https://demoapps.tcsbancs.com/Core"'},
    {"path": "preview.json", "content": '{"command": "python app.py", "port": 5000}'},
]


def _preview_runner(seen, files=PREVIEW_FILES, start=None):
    async def fake_runner(method, path, json=None, timeout=15.0):
        if path.endswith("/files"):
            return httpx.Response(200, json={"status": "completed", "skipped": 0, "files": files})
        if method == "POST" and path == "/previews":
            seen["start"] = json
            return start or httpx.Response(201, json={"id": "p" * 32, "expires_in": 600})
        if path.endswith("/http"):
            seen["call"] = json
            return httpx.Response(200, json={"status": 200, "content_type": "application/json", "body_b64": "e30="})
        if path.endswith("/term"):
            seen["term"] = json
            return httpx.Response(200, json={"from": 0, "data_b64": "JCA=", "alive": True})
        seen["stopped"] = path
        return httpx.Response(200, json={})
    return fake_runner


def test_a_preview_opens_only_with_the_runs_key_and_gets_its_own_proxy_session(client, open_build, monkeypatch):
    started = client.post("/api/build/runs", json={"task": "build an app"}).json()
    run_id, key = started["id"], {"X-Run-Key": started["key"]}
    seen = {}
    monkeypatch.setattr(build_routes, "_call_runner", _preview_runner(seen))
    url = f"/api/build/runs/{run_id}/preview"

    assert client.post(url).status_code == 404  # no key: there is no such run, and so no preview
    made = client.post(url, headers=key)
    assert made.status_code == 200 and made.json() == {"expires_in": 600, "kind": "page", "routes": []}

    token = build_routes._RUNS[run_id].preview["token"]
    proxy = build_proxy.RUNS[token]
    assert not proxy.visitor  # nobody answers questions in a preview
    assert seen["start"]["command"] == "python app.py" and seen["start"]["port"] == 5000
    # the app's files point at the preview's own proxy session, not at the bank and not at the run's token
    assert build_proxy.public_base(token) + "/Core" in seen["start"]["files"][0]["content"]

    relayed = client.post(url + "/http", json={"method": "GET", "path": "/api/accounts"}, headers=key)
    assert relayed.json() == {"status": 200, "content_type": "application/json", "body_b64": "e30="}
    assert seen["call"]["path"] == "/api/accounts"
    assert client.post(url + "/http", json={"method": "GET", "path": "/"}).status_code == 404  # no key

    # the terminal: input and a read offset go to the runner, its output comes back
    typed = client.post(url + "/term", json={"input_b64": "bHMK", "seen": 0, "wait_ms": 50}, headers=key)
    assert typed.json() == {"from": 0, "data_b64": "JCA=", "alive": True}
    assert seen["term"] == {"input_b64": "bHMK", "seen": 0, "wait_ms": 50}
    assert client.post(url + "/term", json={}).status_code == 404  # no key
    assert client.post(url + "/term", json={"wait_ms": 60_000}, headers=key).status_code == 422

    # a bank write from the preview is held in the preview's session, and the run's key decides it
    proxy.writes["w1"] = build_proxy.HeldWrite(id="w1", method="POST", path="/Core/customer", body_preview="{}")
    assert client.get(url + "/writes").status_code == 404  # no key
    assert [w["id"] for w in client.get(url + "/writes", headers=key).json()["writes"]] == ["w1"]
    assert client.post(url + "/writes/w1", json={"approve": False}).status_code == 404  # no key
    assert client.post(url + "/writes/w1", json={"approve": False}, headers=key).json()["decision"] == "rejected"
    assert client.post(url + "/writes/w1", json={"approve": True}, headers=key).status_code == 404  # decided

    assert client.delete(url, headers=key).json() == {"stopped": True}
    assert seen["stopped"] == "/previews/" + "p" * 32 and not proxy.alive
    assert client.post(url + "/http", json={"method": "GET", "path": "/"}, headers=key).status_code == 404
    assert client.post(url + "/term", json={}, headers=key).status_code == 404
    assert client.get(url + "/writes", headers=key).status_code == 404


def test_preview_json_picks_the_view_and_a_build_without_a_server_gets_a_terminal(client, open_build, monkeypatch):
    started = client.post("/api/build/runs", json={"task": "build"}).json()
    run_id, key = started["id"], {"X-Run-Key": started["key"]}
    url = f"/api/build/runs/{run_id}/preview"

    seen = {}
    monkeypatch.setattr(build_routes, "_call_runner", _preview_runner(seen, files=PREVIEW_FILES[:1]))
    made = client.post(url, headers=key).json()  # a script, no preview.json: the files and a shell
    assert made["kind"] == "script" and seen["start"]["command"] is None and seen["start"]["port"] is None

    api = {"kind": "api", "command": "python api.py", "port": 8000, "routes": [
        {"method": "get", "path": "/customers/146020", "label": "One customer"},
        {"path": "no-slash"}, "junk", {"method": "POST", "path": "/holds", "body": '{"amount": 1}'}]}
    files = [PREVIEW_FILES[0], {"path": "preview.json", "content": json.dumps(api)}]
    monkeypatch.setattr(build_routes, "_call_runner", _preview_runner(seen, files=files))
    made = client.post(url, headers=key).json()
    assert made["kind"] == "api" and seen["start"]["port"] == 8000
    assert made["routes"] == [
        {"method": "GET", "path": "/customers/146020", "label": "One customer", "body": ""},
        {"method": "POST", "path": "/holds", "label": "", "body": '{"amount": 1}'}]

    # a kind that needs a server, with none named: still only a terminal
    files = [PREVIEW_FILES[0], {"path": "preview.json", "content": '{"kind": "page"}'}]
    monkeypatch.setattr(build_routes, "_call_runner", _preview_runner(seen, files=files))
    assert client.post(url, headers=key).json()["kind"] == "script"

    monkeypatch.setattr(build_routes, "_call_runner", _preview_runner(seen, files=[]))
    assert client.post(url, headers=key).status_code == 422  # no files: nothing to open


def test_a_preview_says_why_an_app_did_not_start(client, open_build, monkeypatch):
    started = client.post("/api/build/runs", json={"task": "build an app"}).json()
    run_id, key = started["id"], {"X-Run-Key": started["key"]}
    url = f"/api/build/runs/{run_id}/preview"
    made = []

    class Failed:
        status_code = 422

        def json(self):
            # the app printed its bank address: the preview's private proxy token must not reach the visitor
            made.append(list(build_proxy.RUNS)[-1])  # this preview's session
            return {"log": f"connect to {build_proxy.public_base(made[-1])}/Core failed: No module named flask_x"}

    monkeypatch.setattr(build_routes, "_call_runner", _preview_runner({}, start=Failed()))
    failed = client.post(url, headers=key)
    assert failed.status_code == 422 and "No module named flask_x" in failed.json()["log"]
    assert "/r/" not in failed.json()["log"] and "demoapps.tcsbancs.com" in failed.json()["log"]
    assert build_routes._RUNS[run_id].preview is None
    assert made[-1] not in build_proxy.RUNS or not build_proxy.RUNS[made[-1]].alive  # its proxy session ended

    busy = httpx.Response(429, json={"error": "all preview slots are busy"})
    monkeypatch.setattr(build_routes, "_call_runner", _preview_runner({}, start=busy))
    assert client.post(url, headers=key).json()["error"] == "busy"


@pytest.mark.anyio
async def test_a_slow_preview_answer_goes_out_as_a_stream_that_is_still_json(monkeypatch):
    monkeypatch.setattr(build_routes, "PREVIEW_QUICK_S", 0.01)
    monkeypatch.setattr(build_routes, "PREVIEW_PING_S", 0.01)

    async def collect(work):
        response = await build_routes._slow_json(work)
        return response, "".join([chunk async for chunk in response.body_iterator])

    async def slow():
        await asyncio.sleep(0.05)
        return {"status": 201}

    response, text = await collect(slow())
    assert text.startswith(" ") and json.loads(text) == {"status": 201}  # spaces, then the answer
    assert response.media_type == "text/event-stream"  # the type Caddy flushes at once

    async def ended():
        await asyncio.sleep(0.05)
        raise build_routes.HTTPException(status_code=404, detail="the preview has ended")

    _, text = await collect(ended())
    assert json.loads(text)["status"] == 410  # the status line had gone out: the body says it

    async def quick():
        return {"status": 200}

    assert json.loads((await build_routes._slow_json(quick())).body) == {"status": 200}


def test_the_hourly_limit_counts_the_visitor_not_the_vercel_server(client, open_build):
    def start(visitor, server):
        headers = {"x-vercel-forwarded-for": visitor, "x-forwarded-for": server}
        return client.post("/api/build/runs", json={"task": "list customers"}, headers=headers)

    assert start("203.0.113.7", "76.76.21.1").status_code == 202
    again = start("203.0.113.7", "76.76.21.2")  # the same visitor, through another Vercel server
    assert again.status_code == 429 and "1 runs in the last hour" in again.json()["message"]
    assert start("203.0.113.8", "76.76.21.1").status_code == 202  # another visitor, through the first server

    # not through Vercel: the address Caddy reports
    direct = {"x-forwarded-for": "198.51.100.9"}
    assert client.post("/api/build/runs", json={"task": "x"}, headers=direct).status_code == 202
    assert client.post("/api/build/runs", json={"task": "x"}, headers=direct).status_code == 429


# ---------------------------------------------------------------- failures: a lost runner, a busy one, many previews
def test_a_run_the_sandbox_could_not_start_uses_no_quota(client, open_build, monkeypatch):
    async def busy_runner(method, path, json=None):
        return httpx.Response(429, json={})

    monkeypatch.setattr(build_routes, "_call_runner", busy_runner)
    for _ in range(3):
        assert client.post("/api/build/runs", json={"task": "a"}).json()["error"] == "busy"

    async def down_runner(method, path, json=None):
        raise build_routes.HTTPException(status_code=502, detail="the sandbox host did not answer")

    monkeypatch.setattr(build_routes, "_call_runner", down_runner)
    open_before = sum(r.alive for r in build_proxy.RUNS.values())
    assert client.post("/api/build/runs", json={"task": "a"}).status_code == 502
    assert sum(r.alive for r in build_proxy.RUNS.values()) == open_before  # no proxy session is left open

    async def free_runner(method, path, json=None):
        return httpx.Response(202, json={"id": RUN_ID})

    monkeypatch.setattr(build_routes, "_call_runner", free_runner)
    assert client.post("/api/build/runs", json={"task": "a"}).status_code == 202  # the 1 run/hour is still free


@pytest.mark.anyio
@pytest.mark.parametrize("runner", ["forgot", "silent"])
async def test_the_stream_ends_and_closes_the_bank_when_the_runner_is_lost(monkeypatch, runner):
    run = build_proxy.new_run()

    async def fake_runner(method, path, json=None):
        if runner == "forgot":  # the runner restarted and no longer knows the run
            return httpx.Response(404, json={"error": "no such run"})
        raise build_routes.HTTPException(status_code=502, detail="the sandbox host did not answer")

    monkeypatch.setattr(build_routes, "_call_runner", fake_runner)
    monkeypatch.setattr(build_routes, "STREAM_POLL_S", 0)
    monkeypatch.setattr(build_routes, "STREAM_LOST_S", 0.05)
    chunks = [c async for c in build_routes.stream_run("r1", run.token)]

    assert chunks[-1].startswith("event: done") and '"status": "lost"' in chunks[-1]
    assert "stopped answering" in chunks[-1]
    assert not run.alive  # the run can make no more bank calls


def test_a_visitors_run_gets_a_few_previews_then_a_clear_refusal(client, open_build, monkeypatch):
    started = client.post("/api/build/runs", json={"task": "build an app"}).json()
    run_id, key = started["id"], {"X-Run-Key": started["key"]}
    monkeypatch.setattr(build_routes, "_call_runner", _preview_runner({}))
    url = f"/api/build/runs/{run_id}/preview"

    for _ in range(build_routes.PREVIEWS_PER_RUN):
        assert client.post(url, headers=key).status_code == 200
    refused = client.post(url, headers=key)

    assert refused.status_code == 429 and refused.json()["error"] == "preview_limit"
    # the operator (evals, smoke) is not limited
    assert client.post(url, headers={"Authorization": "Bearer " + "x" * 40}).status_code == 200


def test_only_the_operator_can_preview_given_files_for_the_build_eval(client, monkeypatch):
    """docs/build-eval-plan.md B2: the eval's hidden tests run in a preview of files it sends."""
    monkeypatch.setenv("RUNNER_TOKEN", "x" * 40)
    sent = {}

    async def fake_runner(method, path, json=None, timeout=15.0):
        sent[(method, path.split("/")[1])] = json
        if method == "POST" and path == "/previews":
            return httpx.Response(201, json={"id": "p" * 32, "expires_in": 600})
        if path.endswith("/term"):
            return httpx.Response(200, json={"from": 0, "data_b64": "", "alive": True})
        return httpx.Response(200, json={})

    monkeypatch.setattr(build_routes, "_call_runner", fake_runner)
    files = [{"path": "fx.py", "content": 'BANK = "https://demoapps.tcsbancs.com/Core"'},
             {"path": "eval_hidden/test_hidden.py", "content": "def test(): pass"}]
    assert client.post("/api/build/eval/previews", json={"files": files}).status_code == 404  # a visitor

    operator = {"Authorization": "Bearer " + "x" * 40}
    opened = client.post("/api/build/eval/previews", json={"files": files}, headers=operator)

    assert opened.status_code == 201, opened.text
    run_id = opened.json()["id"]
    assert run_id.startswith("eval-") and opened.json()["kind"] == "script"  # no preview.json: a terminal
    preview = sent[("POST", "previews")]
    assert "demoapps.tcsbancs.com" not in preview["files"][0]["content"]  # pointed at its own proxy
    assert client.post(f"/api/build/runs/{run_id}/preview/term", json={"seen": 0}, headers=operator).status_code == 200
    assert "cols" not in sent[("POST", "previews")]  # no size given: none is passed on
    term = f"/api/build/runs/{run_id}/preview/term"
    assert client.post(term, json={"seen": 0, "cols": 120, "rows": 40}, headers=operator).status_code == 200
    assert sent[("POST", "previews")] == {"input_b64": "", "seen": 0, "wait_ms": 0, "cols": 120, "rows": 40}
    assert client.post(term, json={"seen": 0, "cols": 5000, "rows": 40}, headers=operator).status_code == 422
    assert client.delete(f"/api/build/runs/{run_id}/preview", headers=operator).status_code == 200
    assert client.post("/api/build/eval/previews", json={"files": []}, headers=operator).status_code == 422


def test_only_the_operator_can_reset_an_eval_project_and_run_on_it(client, monkeypatch):
    """docs/build-eval-plan.md B4: the eval user's fixture is deleted, made again from files, then run on."""
    monkeypatch.setenv("RUNNER_TOKEN", "x" * 40)
    calls = []

    async def fake_runner(method, path, json=None, timeout=15.0):
        calls.append((method, path, json))
        if method == "DELETE":
            return httpx.Response(404, json={"error": "no_project"})
        if path == "/projects/eval":
            return httpx.Response(201, json={"name": json["name"]})
        return httpx.Response(202, json={"id": "r" * 32})

    monkeypatch.setattr(build_routes, "_call_runner", fake_runner)
    body = {"task": "add a note field", "files": [{"path": "app.py", "content": "x = 1"}]}
    assert client.post("/api/build/eval/projects/loans/runs", json=body).status_code == 404  # a visitor

    started = client.post("/api/build/eval/projects/loans/runs", json=body,
                          headers={"Authorization": "Bearer " + "x" * 40})

    assert started.status_code == 202, started.text
    assert [(m, p) for m, p, _ in calls] == [("DELETE", "/projects/eval/loans"), ("POST", "/projects/eval"),
                                            ("POST", "/runs")]
    assert calls[1][2]["files"] == body["files"]
    assert calls[2][2]["project"] == {"user": "eval", "name": "loans"}
    assert build_proxy.RUNS[build_routes._RUNS[started.json()["id"]].token].visitor  # questions wait for the eval


@pytest.mark.anyio
async def test_the_checks_read_only_token_reads_and_refuses_every_write_at_once(proxy):
    client, _ = proxy
    check = build_proxy.new_run(read_only=True)
    try:
        assert (await client.get(f"/r/{check.token}/Core/accounts")).status_code == 200
        response = await client.post(f"/r/{check.token}/Core/customer", json={"name": "A"})
        assert response.status_code == 403 and response.json()["code"] == "READ_ONLY"
        assert [r.method for r in BANK_CALLS] == ["GET"]  # the write never reached the bank
        assert build_proxy.pending(check.token) == [] and build_proxy.writes(check.token) == []  # nor a card
        assert build_proxy.calls(check.token)[-1]["decision"] == "read_only"
        assert check.ttl_s > build_proxy.RUN_TTL_S and not check.visitor
    finally:
        build_proxy.end_run(check.token)


def test_a_run_gets_a_checks_address_and_both_tokens_end_together(client, open_build, monkeypatch):
    sent = {}

    async def runner(method, path, json=None):
        sent.update(json or {})
        return httpx.Response(202, json={"id": RUN_ID})

    monkeypatch.setattr(build_routes, "_call_runner", runner)
    response = client.post("/api/build/runs", json={"task": "list accounts"})
    assert response.status_code == 202, response.text
    run = build_routes._RUNS[RUN_ID]
    assert sent["check_proxy_url"].endswith(run.check_token) and run.check_token != run.token
    assert build_proxy.RUNS[run.check_token].read_only
    asyncio.run(build_routes.settle(RUN_ID, {"status": "completed"}))
    assert not build_proxy.RUNS[run.token].alive and not build_proxy.RUNS[run.check_token].alive
