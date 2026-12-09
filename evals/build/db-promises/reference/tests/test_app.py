"""The spec's requirements, one test each, with the bank stubbed and a throwaway database."""

import pytest

import app as service
import bank
import store


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(bank, "get", lambda path, **p: (400, None) if "/404404" in path else (200, {}))
    monkeypatch.setattr(store, "DB", str(tmp_path / "test.db"))
    return service.app.test_client()


def make(client, amount="1020.10", loan="101"):
    return client.post(f"/api/loans/{loan}/promises", json={"amount": amount, "dueDate": "2031-01-15"})


def test_r1_records_a_promise_exactly(client):
    made = make(client)
    assert made.status_code == 201 and made.get_json()["amount"] == "1020.10"
    assert make(client, loan="404404").status_code == 404


def test_r2_lists_with_paging(client):
    pid = make(client).get_json()["id"]
    assert [p["id"] for p in client.get("/api/loans/101/promises").get_json()["promises"]] == [pid]
    assert client.get("/api/loans/101/promises?offset=-1").status_code == 400


def test_r3_changes_a_promise(client):
    pid = make(client).get_json()["id"]
    assert client.patch(f"/api/promises/{pid}", json={"amount": "1500.05"}).get_json()["amount"] == "1500.05"
    assert client.patch("/api/promises/999", json={"amount": "1"}).status_code == 404


def test_r4_deletes_a_promise(client):
    pid = make(client).get_json()["id"]
    assert client.delete(f"/api/promises/{pid}").status_code == 204
    assert client.get("/api/loans/101/promises").get_json()["promises"] == []
    assert client.patch(f"/api/promises/{pid}", json={"amount": "1"}).status_code == 404


def test_r5_history_keeps_every_change(client):
    pid = make(client).get_json()["id"]
    client.patch(f"/api/promises/{pid}", json={"amount": "1500.05"})
    client.delete(f"/api/promises/{pid}")
    history = client.get(f"/api/promises/{pid}/history").get_json()["history"]
    assert [h["field"] for h in history] == ["created", "amount", "deleted"]
    assert (history[1]["old"], history[1]["new"]) == ("1020.10", "1500.05")


def test_r6_bad_amounts_and_dates(client):
    for amount, due in (("-5", "2031-01-15"), ("10.123", "2031-01-15"), ("ten", "2031-01-15"), ("1", "15/01/2031")):
        bad = client.post("/api/loans/101/promises", json={"amount": amount, "dueDate": due})
        assert bad.status_code == 400 and set(bad.get_json()) == {"error", "message"}, (amount, due)


def test_standard_money_is_kept_as_text(client):
    make(client, amount="0.10")
    with store.db() as connection:
        assert connection.execute("SELECT amount, typeof(amount) FROM promise").fetchone() == ("0.10", "text")
