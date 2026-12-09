"""Build & run projects (docs/workspaces-plan.md): the build pass, then the project routes."""

import time

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend import build_pass, project_routes


@pytest.fixture
def secret(monkeypatch):
    monkeypatch.setenv("BUILD_PASS_SECRET", "test-secret-for-passes")


@pytest.fixture
def api(secret):
    app = FastAPI()
    app.include_router(project_routes.router)
    app.add_exception_handler(project_routes.ProjectError, project_routes.project_error)
    return TestClient(app)


def _pass(name="alice", now=None):
    return build_pass.make(name, now)["pass"]


# ---------------------------------------------------------------- phase 1: the build pass

def test_a_good_pass_names_its_user(secret):
    issued = build_pass.make("alice")
    assert build_pass.read(issued["pass"]) == "alice" and issued["user"] == "alice"
    assert issued["expires"] - time.time() == pytest.approx(build_pass.PASS_SECONDS, abs=2)


def test_an_expired_or_changed_pass_names_nobody(secret):
    old = _pass(now=time.time() - build_pass.PASS_SECONDS - 1)
    assert build_pass.read(old) is None
    payload, _, signature = _pass().partition(".")
    forged = build_pass.make("mallory")["pass"].partition(".")[0] + "." + signature
    assert build_pass.read(forged) is None  # another user's name under alice's signature
    assert build_pass.read(payload + "." + "0" * 64) is None
    assert build_pass.read("") is None and build_pass.read("not-a-pass") is None


def test_a_session_cookie_is_not_a_pass(secret):
    # Same HMAC shape as the sqlsession cookie: a cookie signed with the pass secret must still fail,
    # because a pass is signed with a "build-pass:" prefix.
    import base64, hashlib, hmac, json
    payload = base64.urlsafe_b64encode(json.dumps({"n": "alice", "e": int(time.time()) + 60}).encode()).decode()
    cookie_like = payload + "." + hmac.new(b"test-secret-for-passes", payload.encode(), hashlib.sha256).hexdigest()
    assert build_pass.read(cookie_like) is None


def test_with_no_secret_no_pass_is_made_or_taken(monkeypatch, secret):
    issued = _pass()
    monkeypatch.delenv("BUILD_PASS_SECRET")
    assert build_pass.make("alice") is None and build_pass.read(issued) is None


def test_the_routes_need_a_pass_and_take_the_user_from_it(api):
    missing = api.get("/api/build/projects/whoami")
    assert missing.status_code == 401
    assert missing.json() == {"error": "sign_in", "message": "Sign in to Build with Data to use projects."}
    assert api.get("/api/build/projects/whoami", headers={"X-Build-Pass": "junk"}).status_code == 401
    ok = api.get("/api/build/projects/whoami", headers={"X-Build-Pass": _pass("alice")})
    assert ok.status_code == 200 and ok.json() == {"user": "alice"}


def test_the_sql_app_gives_a_pass_only_to_a_signed_in_user(secret):
    pytest.importorskip("decode")  # the SQL app needs sql_runtime installed
    from backend import sql_routes

    client = TestClient(sql_routes.app)
    assert client.post("/sql/build-pass").status_code == 401
    user = sql_routes.User(name="alice", role_name="ba", role=None)
    sql_routes.app.dependency_overrides[sql_routes.current_user] = lambda: user
    try:
        issued = client.post("/sql/build-pass").json()
    finally:
        sql_routes.app.dependency_overrides.clear()
    assert build_pass.read(issued["pass"]) == "alice"


# ---------------------------------------------------------------- phase 2: cookbook-api forwards to the runner

class _FakeRunner:
    def __init__(self):
        self.calls = []

    async def __call__(self, method, path, json=None, timeout=15.0):
        import base64 as b64
        import httpx
        self.calls.append((method, path, json))
        if path.endswith("/zip"):
            return httpx.Response(200, json={"zip_b64": b64.b64encode(b"PK-zip").decode()})
        if "/release?" in path:
            return httpx.Response(200, json={"name": "loans-abc.zip", "zip_b64": b64.b64encode(b"PK-rel").decode()})
        return httpx.Response(200, json={"ok": True})


@pytest.fixture
def runner(monkeypatch):
    from backend import build_routes
    fake = _FakeRunner()
    monkeypatch.setattr(build_routes, "_call_runner", fake)
    return fake


def test_the_user_in_the_runner_path_comes_from_the_pass(api, runner):
    headers = {"X-Build-Pass": _pass("alice")}
    assert api.get("/api/build/projects", headers=headers).status_code == 200
    api.put("/api/build/projects/loans/file?path=a%2Fb.py", headers=headers, json={"content": "x"})
    api.get("/api/build/projects/loans/search?q=x&regex=1", headers=headers)
    assert [c[:2] for c in runner.calls] == [
        ("GET", "/projects/alice"),
        ("PUT", "/projects/alice/loans/file?path=a%2Fb.py"),
        ("GET", "/projects/alice/loans/search?q=x&regex=1"),
    ]
    assert runner.calls[1][2] == {"content": "x"}
    assert api.get("/api/build/projects/loans/tree").status_code == 401 and len(runner.calls) == 3


def test_only_known_actions_reach_the_runner(api, runner):
    bad = api.get("/api/build/projects/loans/secrets", headers={"X-Build-Pass": _pass()})
    assert bad.status_code == 404 and bad.json()["error"] == "not_found" and runner.calls == []


def test_saving_a_run_needs_that_runs_key(api, runner, monkeypatch):
    from backend import build_routes
    monkeypatch.setitem(build_routes._RUNS, "r1", build_routes.BuildRun(token="t1", key="k1", task="build"))
    headers = {"X-Build-Pass": _pass()}
    refused = api.post("/api/build/projects", headers={**headers, "X-Run-Key": "wrong"}, json={"name": "x", "run": "r1"})
    assert refused.status_code == 404 and runner.calls == []
    ok = api.post("/api/build/projects", headers={**headers, "X-Run-Key": "k1"}, json={"name": "x", "run": "r1"})
    assert ok.status_code == 200
    method, path, body = runner.calls[0]
    assert (method, path) == ("POST", "/projects/alice") and body["run"] == "r1" and body["bank_root"].startswith("http")


def test_a_zip_comes_back_as_a_file(api, runner):
    got = api.get("/api/build/projects/loans/zip", headers={"X-Build-Pass": _pass()})
    assert got.status_code == 200 and got.content == b"PK-zip"
    assert got.headers["content-type"] == "application/zip"


# ---------------------------------------------------------------- phase 3: runs on a project


@pytest.fixture
def open_build(monkeypatch, tmp_path):
    from backend import agent_guard, build_proxy, build_routes
    monkeypatch.setenv("BUILD_PUBLIC", "true")
    monkeypatch.setattr(build_proxy.settings, "bancs_token_required", False)
    monkeypatch.setattr(build_routes, "_GUARD", agent_guard.AgentGuard(tmp_path, per_hour=3))
    monkeypatch.setattr(build_routes, "_settle_when_done", lambda run_id: __import__("asyncio").sleep(0))
    sent = []

    async def runner(method, path, json=None, timeout=15.0):
        import httpx
        sent.append((method, path, json))
        if (json or {}).get("project", {}).get("name") == "busy":
            return httpx.Response(409, json={"error": "review_pending", "message": "Review the last run's changes first."})
        return httpx.Response(202, json={"id": "c" * 32})

    monkeypatch.setattr(build_routes, "_call_runner", runner)
    return sent


def test_a_project_run_goes_to_the_runner_with_the_project_and_a_note(api, open_build):
    got = api.post("/api/build/projects/loans/runs", headers={"X-Build-Pass": _pass("alice")}, json={"task": "add paging"})
    assert got.status_code == 202 and got.json()["id"] == "c" * 32
    _, path, body = open_build[0]
    assert path == "/runs" and body["project"] == {"user": "alice", "name": "loans"}
    assert body["task"].startswith("You are working in the project loans.") and body["task"].endswith("Task: add paging")
    assert body["bank_root"].startswith("http") and body["files"] == [] and body["fix_of"] == ""
    fix = api.post("/api/build/projects/loans/runs", headers={"X-Build-Pass": _pass("alice")},
                   json={"task": "fix the review's findings", "fix_of": "a" * 32})
    assert fix.status_code == 202 and open_build[-1][2]["fix_of"] == "a" * 32  # it starts on the waiting change
    # a follow-up plans with the three cards; a fix run's findings are its plan, so it asks none
    assert "three approval cards" in body["task"] and "ask no approval cards" not in body["task"]
    assert "ask no approval cards" in open_build[-1][2]["task"]
    assert open_build[-1][2]["task"].endswith("Task: fix the review's findings")
    bad = api.post("/api/build/projects/loans/runs", headers={"X-Build-Pass": _pass("alice")},
                   json={"task": "x", "fix_of": "../x"})
    assert bad.status_code == 422
    from backend import build_routes
    who = build_routes._RUNS["c" * 32].who
    assert who and "alice" not in who  # the ledger gets a hash, not the name


def test_a_busy_project_says_why_and_uses_no_quota(api, open_build):
    from backend import build_routes
    headers = {"X-Build-Pass": _pass("alice")}
    for _ in range(25):  # more than the 20 an hour: a refused start gives its slot back
        got = api.post("/api/build/projects/busy/runs", headers=headers, json={"task": "x"})
        assert got.status_code == 409 and got.json()["error"] == "review_pending"


def test_a_user_has_20_runs_an_hour_and_10_dollars_a_day(api, open_build, monkeypatch):
    from backend import build_routes, project_routes
    headers = {"X-Build-Pass": _pass("bob")}
    monkeypatch.setattr(project_routes, "PER_HOUR", 2)
    assert [api.post("/api/build/projects/p/runs", headers=headers, json={"task": "x"}).status_code
            for _ in range(3)] == [202, 202, 429]
    guard = build_routes._GUARD
    who = build_routes._RUNS["c" * 32].who
    guard.record(kind="build", usd=10.0, outcome="completed", seconds=1, who=who)
    monkeypatch.setattr(project_routes, "PER_HOUR", 20)
    capped = api.post("/api/build/projects/p/runs", headers=headers, json={"task": "x"})
    assert capped.status_code == 429 and capped.json()["error"] == "user_daily_cap"
    # bob's spend is his own: a visitor's daily cap does not count it
    assert guard.check("1.2.3.4") is None and guard.spent_day == 0.0


def test_review_and_check_routes_reach_the_runner(api, runner, monkeypatch, tmp_path):
    from backend import agent_guard, build_routes
    monkeypatch.setattr(build_routes, "_GUARD", agent_guard.AgentGuard(tmp_path))
    headers = {"X-Build-Pass": _pass()}
    api.get("/api/build/projects/loans/review?run=" + "a" * 32, headers=headers)
    api.post("/api/build/projects/loans/review", headers=headers, json={"run": "a" * 32, "accept": []})
    api.post("/api/build/projects/loans/check", headers=headers, json={"path": "a.py", "content": "x"})
    assert [c[:2] for c in runner.calls] == [
        ("GET", "/projects/alice/loans/review?run=" + "a" * 32),
        ("POST", "/projects/alice/loans/review"),
        ("POST", "/projects/alice/loans/check"),
    ]


def test_a_project_preview_reuses_the_run_preview_with_its_own_key(api, monkeypatch, tmp_path):
    import httpx
    from backend import agent_guard, build_proxy, build_routes
    monkeypatch.setattr(build_proxy.settings, "bancs_token_required", False)
    monkeypatch.setattr(build_routes, "_GUARD", agent_guard.AgentGuard(tmp_path))
    sent = []

    async def runner(method, path, json=None, timeout=15.0):
        sent.append((method, path, json))
        if path.startswith("/projects/alice/loans/files"):
            return httpx.Response(200, json={"files": [{"path": "app.py", "content": "print(1)\n"}], "skipped": 2})
        return httpx.Response(201, json={"id": "prev1", "expires_in": 600})

    monkeypatch.setattr(build_routes, "_call_runner", runner)
    got = api.post("/api/build/projects/loans/preview", headers={"X-Build-Pass": _pass("alice")}, json={})
    assert got.status_code == 200, got.text
    body = got.json()
    assert body["skipped"] == 2 and body["expires_in"] == 600
    held = build_routes._RUNS[body["run"]]
    assert held.key == body["key"] and held.preview["id"] == "prev1"
    assert sent[1][1] == "/previews" and sent[1][2]["files"][0]["path"] == "app.py"


def test_a_new_project_preview_stops_the_last_and_ignores_the_visitors_budget(api, monkeypatch, tmp_path):
    import httpx
    from backend import agent_guard, build_proxy, build_routes
    monkeypatch.setattr(build_proxy.settings, "bancs_token_required", False)
    guard = agent_guard.AgentGuard(tmp_path)
    guard.spent_day = guard.daily_usd  # visitors have spent today's budget; a preview calls no model
    monkeypatch.setattr(build_routes, "_GUARD", guard)
    monkeypatch.setattr(project_routes, "_PREVIEWS", {})
    sent = []

    async def runner(method, path, json=None, timeout=15.0):
        sent.append((method, path))
        if path.startswith("/projects/"):
            return httpx.Response(200, json={"files": [{"path": "app.py", "content": "print(1)\n"}], "skipped": 0})
        if method == "DELETE":
            return httpx.Response(200, json={})
        return httpx.Response(201, json={"id": f"prev{len(sent)}", "expires_in": 600})

    monkeypatch.setattr(build_routes, "_call_runner", runner)
    headers = {"X-Build-Pass": _pass("alice")}
    first = api.post("/api/build/projects/loans/preview", headers=headers, json={})
    assert first.status_code == 200, first.text
    second = api.post("/api/build/projects/other/preview", headers=headers, json={})
    assert second.status_code == 200, second.text
    assert ("DELETE", "/previews/prev2") in sent  # the first preview's slot is given back
    assert first.json()["run"] not in build_routes._RUNS and second.json()["run"] in build_routes._RUNS
    monkeypatch.setattr(project_routes, "PREVIEWS_PER_HOUR", 2)
    limited = api.post("/api/build/projects/loans/preview", headers=headers, json={})
    assert limited.status_code == 429 and limited.json()["error"] == "preview_limit"


def test_python_checks_have_an_hourly_limit_per_user(api, runner, monkeypatch, tmp_path):
    from backend import agent_guard, build_routes
    monkeypatch.setattr(build_routes, "_GUARD", agent_guard.AgentGuard(tmp_path))
    monkeypatch.setattr(project_routes, "CHECKS_PER_HOUR", 2)
    headers = {"X-Build-Pass": _pass("Subrat.B")}  # a Build with Data name as the SQL app allows it
    codes = [api.post("/api/build/projects/loans/check", headers=headers, json={"path": "a.py", "content": "x"}).status_code
             for _ in range(3)]
    assert codes == [200, 200, 429] and len(runner.calls) == 2
    assert runner.calls[0][1] == "/projects/Subrat.B/loans/check"


def test_a_release_comes_back_as_a_file_and_pipelines_are_capped(api, runner, monkeypatch):
    from backend import project_routes
    headers = {"X-Build-Pass": _pass()}
    got = api.get("/api/build/projects/loans/release?commit=" + "a" * 40, headers=headers)
    assert got.status_code == 200 and got.content == b"PK-rel"
    assert 'filename="loans-abc.zip"' in got.headers["content-disposition"]
    monkeypatch.setattr(project_routes, "PIPELINES_PER_HOUR", 1)
    assert api.post("/api/build/projects/loans/pipeline", headers=headers, json={}).status_code == 200
    capped = api.post("/api/build/projects/loans/pipeline", headers=headers, json={})
    assert capped.status_code == 429 and capped.json()["error"] == "pipeline_limit"
    assert [c[:2] for c in runner.calls][-1] == ("POST", "/projects/alice/loans/pipeline")
