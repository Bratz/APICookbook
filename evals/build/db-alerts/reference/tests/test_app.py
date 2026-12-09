"""The spec's requirements, one test each, with the bank stubbed and a throwaway database."""

from decimal import Decimal

import pytest

import app as service
import bank
import store

STATE = {"balance": Decimal("100")}


@pytest.fixture
def client(monkeypatch, tmp_path):
    def fake_get(path, **params):
        if path.endswith("/404404"):
            return 400, None
        return 200, {"accountBalanceDetails": {"balance": {"amount": {"accountBalance": STATE["balance"],
                                                                      "balanceAmountCurrency": "USD"}}}}

    STATE["balance"] = Decimal("100")
    monkeypatch.setattr(bank, "get", fake_get)
    monkeypatch.setattr(store, "DB", str(tmp_path / "test.db"))
    return service.app.test_client()


def create(client, threshold="150.00", reference="101"):
    return client.post("/api/alerts", json={"accountReference": reference, "threshold": threshold})


def fired(client):
    return [a["id"] for a in client.get("/api/alerts/check").get_json()["fired"]]


def test_r1_creates_an_alert_exactly(client):
    made = create(client)
    assert made.status_code == 201 and made.get_json()["threshold"] == "150.00"
    assert create(client, reference="404404").status_code == 404


def test_r2_lists_with_paging(client):
    aid = create(client).get_json()["id"]
    assert [a["id"] for a in client.get("/api/alerts").get_json()["alerts"]] == [aid]
    assert client.get("/api/alerts?limit=x").status_code == 400


def test_r3_changes_and_deletes(client):
    aid = create(client).get_json()["id"]
    assert client.patch(f"/api/alerts/{aid}", json={"threshold": "20.50"}).get_json()["threshold"] == "20.50"
    assert client.delete(f"/api/alerts/{aid}").status_code == 204
    assert client.patch(f"/api/alerts/{aid}", json={"threshold": "1"}).status_code == 404


def test_r4_check_fires_below_the_threshold(client):
    high, low = create(client, "150").get_json()["id"], create(client, "50").get_json()["id"]
    assert fired(client) == [high] and low not in fired(client)


def test_r5_seen_stays_quiet_until_rearmed(client):
    aid = create(client, "150").get_json()["id"]
    assert client.post(f"/api/alerts/{aid}/seen").status_code == 200
    assert fired(client) == []
    STATE["balance"] = Decimal("200")  # back above
    assert fired(client) == []
    STATE["balance"] = Decimal("100")  # and below again
    assert fired(client) == [aid]
    quiet = create(client, "50").get_json()["id"]
    assert client.post(f"/api/alerts/{quiet}/seen").status_code == 409


def test_r6_bad_thresholds(client):
    for threshold in ("-1", "lots"):
        bad = create(client, threshold)
        assert bad.status_code == 400 and set(bad.get_json()) == {"error", "message"}


def test_standard_thresholds_are_kept_as_text(client):
    create(client, "0.10")
    with store.db() as connection:
        assert connection.execute("SELECT threshold, typeof(threshold) FROM alert").fetchone() == ("0.10", "text")
