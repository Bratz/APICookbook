"""The SQL app's routes: named sign-in only, and the BA form with its rules (no model inside)."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]  # the repository root, where backend/ is
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

pytest.importorskip("sqlglot")
pytest.importorskip("psycopg")
pytest.importorskip("openpyxl")

from backend import sql_proxy, sql_routes  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from decode.semantics import loader  # noqa: E402
from decode.semantics.store import SemanticStore  # noqa: E402
from fixtures.sample_schema import sample  # noqa: E402

PASSWORD = "a-long-test-password"


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(sql_proxy, "DATA_DIR", tmp_path)
    monkeypatch.setenv("SQL_COOKIE_SECURE", "0")  # the test client speaks plain http
    sql_routes._failed.clear()
    sample.write_workbook(tmp_path / "w.xlsx")
    SemanticStore(tmp_path).write_drafts(
        loader.load_workbook(tmp_path / "w.xlsx", default_schema=sample.SCHEMA).models
    )
    for name, role in [("ana", "analyst"), ("bea", "ba"), ("bob", "ba")]:
        sql_routes.add_user(name, role, PASSWORD)
    with TestClient(sql_routes.app) as test_client:
        yield test_client


def sign_in(client, name, password=PASSWORD):
    return client.post("/sql/login", json={"name": name, "password": password})


def test_nothing_works_without_a_sign_in(client):
    for method, path in [
        ("GET", "/sql/me"),
        ("GET", "/sql/semantics/views"),
        ("GET", "/sql/jobs/x"),
        ("POST", "/sql/semantics/publish"),
    ]:
        assert client.request(method, path, json={}).status_code == 401, path


def test_sign_in_sets_a_session_and_sign_out_ends_it(client):
    assert sign_in(client, "ana", "wrong-password").status_code == 401
    assert sign_in(client, "nobody").status_code == 401
    out = sign_in(client, "ana")
    assert out.json() == {
        "name": "ana",
        "role": "analyst",
        "pii": False,
        "edit_semantics": False,
        "manage_users": False,
    }
    cookie = out.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=strict" in cookie
    assert client.get("/sql/me").json()["name"] == "ana"
    client.post("/sql/logout", json={})
    assert client.get("/sql/me").status_code == 401


def test_the_password_is_stored_only_as_a_hash(client, tmp_path):
    text = (tmp_path / "data" / "users.json").read_text(encoding="utf-8")
    assert PASSWORD not in text and set(json.loads(text)["users"]["ana"]) == {
        "role",
        "salt",
        "hash",
    }
    with pytest.raises(ValueError, match="10 characters"):
        sql_routes.add_user("x", "analyst", "short")
    with pytest.raises(ValueError, match="no role"):
        sql_routes.add_user("x", "nope", PASSWORD)


def test_only_a_role_that_manages_users_reaches_the_user_routes(client):
    new = {"role": "officer", "password": PASSWORD}
    assert client.get("/sql/users").status_code == 401
    assert client.put("/sql/users/eve", json=new).status_code == 401
    sign_in(client, "ana")
    assert client.get("/sql/users").status_code == 403
    assert client.put("/sql/users/eve", json=new).status_code == 403
    assert client.put("/sql/users/ana", json=new).status_code == 403  # no raising your own role
    assert client.delete("/sql/users/bob").status_code == 403
    assert sql_routes._user("eve") is None and sql_routes._user("bob") is not None


def test_a_user_manager_adds_changes_and_removes_users(client):
    sign_in(client, "bea")
    assert client.put("/sql/users/eve", json={"role": "analyst", "password": PASSWORD}).json() == {
        "ok": True
    }
    listed = client.get("/sql/users").json()
    assert {"name": "eve", "role": "analyst"} in listed["users"] and "ba" in listed["roles"]
    assert PASSWORD not in json.dumps(listed) and "hash" not in json.dumps(listed)
    # Refused: a short password, an unknown role, a bad name, the manager's own role or removal.
    assert (
        client.put("/sql/users/x", json={"role": "analyst", "password": "short"}).status_code == 400
    )
    assert (
        client.put("/sql/users/x", json={"role": "nope", "password": PASSWORD}).status_code == 400
    )
    assert (
        client.put("/sql/users/a b", json={"role": "analyst", "password": PASSWORD}).status_code
        == 400
    )
    assert (
        client.put("/sql/users/bea", json={"role": "analyst", "password": PASSWORD}).status_code
        == 409
    )
    assert client.delete("/sql/users/bea").status_code == 409
    assert client.delete("/sql/users/nobody").status_code == 404
    assert client.get("/sql/me").json()["role"] == "ba"
    # A removed user's session stops at once.
    with TestClient(sql_routes.app) as other:
        assert sign_in(other, "eve").status_code == 200
        assert client.delete("/sql/users/eve").json() == {"ok": True}
        assert other.get("/sql/me").status_code == 401
        assert sign_in(other, "eve").status_code == 401


def test_five_wrong_passwords_lock_the_name_for_a_while(client):
    for _ in range(5):
        assert sign_in(client, "ana", "wrong-password").status_code == 401
    assert sign_in(client, "ana").status_code == 401  # the right password waits too
    assert sign_in(client, "bea").status_code == 200  # another name is not locked


def test_a_changed_or_expired_session_is_refused(client, monkeypatch):
    cookie = sql_routes.make_session("ana")
    assert sql_routes.read_session(cookie) == "ana"
    assert sql_routes.read_session(cookie[:-1] + ("0" if cookie[-1] != "0" else "1")) is None
    forged = sql_routes.make_session("bea").split(".")[0] + "." + cookie.split(".")[1]
    assert sql_routes.read_session(forged) is None
    monkeypatch.setattr(sql_routes, "SESSION_SECONDS", -1)
    assert sql_routes.read_session(sql_routes.make_session("ana")) is None


def test_only_a_ba_role_can_edit_the_semantic_layer(client):
    sign_in(client, "ana")
    assert client.get("/sql/semantics/views").status_code == 403
    assert client.post("/sql/semantics/publish", json={}).status_code == 403


def test_the_ba_form_fills_confirms_and_publishes(client, tmp_path):
    sign_in(client, "bea")
    listing = client.get("/sql/semantics/views").json()
    assert (
        listing["published_version"] == 0 and len(listing["views"]) == 8 and listing["rule_errors"]
    )
    # publishing is refused while a rule error is open
    refused = client.post("/sql/semantics/publish", json={})
    assert refused.status_code == 409 and refused.json()["detail"]["rule_errors"]
    # an edit needs the lock
    assert client.put("/sql/semantics/views/BRANCH_V", json={"use_when": "x"}).status_code == 409
    for view, edit in sample.ANALYST_EDITS.items():
        locked = client.post(f"/sql/semantics/views/{view}/lock").json()
        assert locked["locked_by"] == "bea"
        saved = client.put(f"/sql/semantics/views/{view}", json=edit).json()
        assert saved["use_when"] == edit["use_when"]
        for join in saved["joins"]:
            assert join["confirmed"] is False  # pre-filled, not confirmed
            confirm = join["name"] not in sample.REJECTED_JOINS
            assert (
                client.post(
                    f"/sql/semantics/joins/{join['name']}", json={"confirmed": confirm}
                ).status_code
                == 200
            )
    customer = client.get("/sql/semantics/views/CUST_MASTER_V").json()
    assert [f["name"] for f in customer["fields"] if f["pii"]] == [
        "FULL_NAME",
        "ADDR_LINE",
        "PHONE_NO",
    ]
    assert client.get("/sql/semantics/views").json()["rule_errors"] == []
    out = client.post("/sql/semantics/publish", json={}).json()
    assert out["version"] == 1 and "smoke" in out["next"]
    index = SemanticStore(tmp_path).index()
    assert "txn_journal_v__acct_position_v" not in {
        j.name for j in index.joins
    }  # rejected joins are not published
    assert (
        index.to_json() == sample.build(tmp_path / "again")[0].to_json()
    )  # the form gives what the sample script gives


def test_two_analysts_cannot_edit_one_view(client):
    sign_in(client, "bea")
    assert client.post("/sql/semantics/views/BRANCH_V/lock").status_code == 200
    other = TestClient(sql_routes.app)
    sign_in(other, "bob")
    refused = other.post("/sql/semantics/views/BRANCH_V/lock")
    assert refused.status_code == 409 and "bea is editing BRANCH_V" in refused.json()["detail"]
    assert other.put("/sql/semantics/views/BRANCH_V", json={"use_when": "mine"}).status_code == 409
    assert (
        other.get("/sql/semantics/views/BRANCH_V").json()["locked_by"] == "bea"
    )  # reading is allowed
    client.delete("/sql/semantics/views/BRANCH_V/lock")
    assert other.post("/sql/semantics/views/BRANCH_V/lock").status_code == 200


def test_a_form_post_from_another_site_is_refused(client):
    sign_in(client, "bea")
    out = client.post(
        "/sql/semantics/publish",
        content="x=1",
        headers={"content-type": "application/x-www-form-urlencoded"},
    )
    assert out.status_code == 415


def test_a_job_of_another_user_is_not_found(client):
    sql_proxy.JOBS["j1"] = sql_proxy.Job(id="j1", user="bea", statement="", columns=[], answer={})
    sign_in(client, "ana")
    assert (
        client.get("/sql/jobs/j1").status_code == 404
        and client.delete("/sql/jobs/j1").status_code == 404
    )
    sign_in(client, "bea")
    assert client.get("/sql/jobs/j1").json()["status"] == "queued"
    assert client.delete("/sql/jobs/j1").json() == {"ok": True}
    assert client.get("/sql/jobs/j1").json()["status"] == "cancelled"
    # The list of "My queries": each user sees only their own jobs.
    assert [j["id"] for j in client.get("/sql/jobs").json()["jobs"]] == ["j1"]
    sign_in(client, "ana")
    assert client.get("/sql/jobs").json() == {"jobs": []}
    sql_proxy.JOBS.clear()


def test_the_page_publishes_a_chosen_set_of_views(client, tmp_path):
    sign_in(client, "bea")
    semantic_store = SemanticStore(tmp_path)
    for view, edit in sample.ANALYST_EDITS.items():
        semantic_store.lock(view, "bea")
        semantic_store.save_view(view, "bea", edit)
        semantic_store.unlock(view, "bea")
    assert client.post("/sql/semantics/publish", json={"views": "BRANCH_V"}).status_code == 400
    assert client.post("/sql/semantics/publish", json={"views": ["NOPE_V"]}).status_code == 409
    chosen = client.post("/sql/semantics/publish", json={"views": ["branch_v"]}).json()
    assert chosen["version"] == 1 and chosen["views"] == 1
    listing = client.get("/sql/semantics/views").json()
    assert [v["name"] for v in listing["views"] if v["published"]] == ["BRANCH_V"]
    # What is published stays; only the named view is added.
    more = client.post("/sql/semantics/publish", json={"views": ["CUST_MASTER_V"]}).json()
    assert more["version"] == 2 and more["views"] == 2
    # With no list, every view with no rule error is published.
    everything = client.post("/sql/semantics/publish", json={}).json()
    assert everything["views"] == len(sample.ANALYST_EDITS)


def test_an_analyst_adds_edits_and_removes_a_metric_on_the_form(client, tmp_path):
    sign_in(client, "bea")
    path = "/sql/semantics/views/TXN_JOURNAL_V/metrics"
    body = {"expression": "SUM(AMOUNT)", "description": "The sum of the amounts.", "datatype": "Decimal"}
    assert client.put(f"{path}/TOTAL_AMOUNT", json=body).status_code == 409  # no lock yet
    for view, edit in sample.ANALYST_EDITS.items():
        client.post(f"/sql/semantics/views/{view}/lock")
        client.put(f"/sql/semantics/views/{view}", json=edit)
    saved = client.put(f"{path}/total_amount", json=body).json()
    assert saved["metrics"] == [{**body, "name": "TOTAL_AMOUNT", "errors": [], "live": False}]
    # A name that cannot be a column name, and a type Ossie does not have, are refused and nothing is saved.
    for name, change in (("select", {}), ("1X", {}), ("A B", {}), ("OK_NAME", {"datatype": "Money"})):
        assert client.put(f"{path}/{name}", json={**body, **change}).status_code == 409, name
    # A metric with a rule error is saved, shown with its error, and left out of the publish.
    wrong = client.put(f"{path}/WRONG", json={**body, "expression": "SUM(NOT_THERE)"}).json()
    assert wrong["metrics"][1]["errors"] == ["TXN_JOURNAL_V has no attribute NOT_THERE"]
    assert client.post("/sql/semantics/publish", json={}).status_code == 200
    shown = client.get("/sql/semantics/views/TXN_JOURNAL_V").json()["metrics"]
    assert [(m["name"], m["live"]) for m in shown] == [("TOTAL_AMOUNT", True), ("WRONG", False)]
    assert [m.name for m in SemanticStore(tmp_path).index().views["TXN_JOURNAL_V"].metrics] == ["TOTAL_AMOUNT"]
    # A changed expression is a draft again until the next publish; a removed one is gone from the form.
    changed = client.put(f"{path}/TOTAL_AMOUNT", json={**body, "expression": "SUM(AMOUNT) + 0"}).json()
    assert changed["metrics"][0]["live"] is False
    gone = client.delete(f"{path}/WRONG").json()
    assert [m["name"] for m in gone["metrics"]] == ["TOTAL_AMOUNT"]
    # Another role cannot touch metrics.
    sign_in(client, "ana")
    assert client.put(f"{path}/X", json=body).status_code == 403
    assert client.delete(f"{path}/TOTAL_AMOUNT").status_code == 403


def test_an_analyst_writes_approves_publishes_and_retires_a_house_rule(client, tmp_path):
    sign_in(client, "ana")
    assert client.get("/sql/semantics/rules").status_code == 403  # only a BA role edits rules
    sign_in(client, "bea")
    for view, edit in sample.ANALYST_EDITS.items():
        client.post(f"/sql/semantics/views/{view}/lock")
        client.put(f"/sql/semantics/views/{view}", json=edit)
    listing = client.get("/sql/semantics/rules").json()
    assert [r["id"] for r in listing["rules"]] == ["currency-by-currency"]  # moved from the prompts
    assert listing["rules"][0]["status"] == "stable" and not listing["rules"][0]["live"]

    rule = {"title": "Only open accounts are counted", "text": "A count of accounts leaves closed ones out.",
            "scope": ["view:ACCT_MASTER_V"]}
    saved = client.put("/sql/semantics/rules/open-accounts", json=rule).json()
    mine = next(r for r in saved["rules"] if r["id"] == "open-accounts")
    assert mine["status"] == "draft" and mine["locked_by"] == "bea" and mine["problems"] == []
    sign_in(client, "bob")
    assert client.put("/sql/semantics/rules/open-accounts", json=rule).status_code == 409
    assert client.post("/sql/semantics/rules/open-accounts/approve").status_code == 409
    assert client.put("/sql/semantics/rules/x", json={**rule, "scope": "all"}).status_code == 400

    sign_in(client, "bea")
    assert client.post("/sql/semantics/rules/open-accounts/approve").status_code == 200
    assert client.post("/sql/semantics/publish", json={}).status_code == 200
    live = {r["id"]: r["live"] for r in client.get("/sql/semantics/rules").json()["rules"]}
    assert live == {"currency-by-currency": True, "open-accounts": True}
    assert [r.id for r in SemanticStore(tmp_path).index().rules] == ["currency-by-currency", "open-accounts"]

    client.post("/sql/semantics/rules/open-accounts/retire", json={})
    client.post("/sql/semantics/publish", json={})
    assert [r.id for r in SemanticStore(tmp_path).index().rules] == ["currency-by-currency"]


def test_an_analyst_adds_a_metric_concept_on_the_form(client, tmp_path):
    sign_in(client, "bea")
    client.post("/sql/semantics/views/TXN_JOURNAL_V/lock")
    SemanticStore(tmp_path).save_metric("TXN_JOURNAL_V", "bea", "TOTAL_AMOUNT", "SUM(AMOUNT)", "The sum.")
    assert client.get("/sql/semantics/rules").json()["metrics"] == ["TOTAL_AMOUNT"]
    concept = {"type": "Metric", "title": "Total amount", "text": "By day only.", "metric": "TOTAL_AMOUNT",
               "dimensions": ["TXN_DT"], "default_time": "TXN_DT"}
    assert client.put("/sql/semantics/rules/total-amount", json={**concept, "dimensions": "TXN_DT"}).status_code == 400
    saved = client.put("/sql/semantics/rules/total-amount", json=concept).json()
    mine = next(r for r in saved["rules"] if r["id"] == "total-amount")
    assert (mine["type"], mine["metric"], mine["dimensions"], mine["default_time"]) == (
        "Metric", "TOTAL_AMOUNT", ["TXN_DT"], "TXN_DT")
    assert mine["problems"] == [] and mine["status"] == "draft"
    assert client.post("/sql/semantics/rules/total-amount/approve").status_code == 200
