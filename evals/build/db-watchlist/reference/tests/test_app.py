"""The spec's requirements, one test each, with the bank stubbed and a throwaway database."""

from decimal import Decimal

import pytest

import app as service
import bank
import store

BALANCE = {"accountBalanceDetails": {"balance": {"amount": {"accountBalance": Decimal("10.10"),
                                                            "balanceAmountCurrency": "USD"}}}}


@pytest.fixture
def client(monkeypatch, tmp_path):
    def fake_get(path, **params):
        return (400, None) if path.endswith("/404404") else (200, BALANCE)

    monkeypatch.setattr(bank, "get", fake_get)
    monkeypatch.setattr(store, "DB", str(tmp_path / "test.db"))
    return service.app.test_client()


def add(client, reference="101", note="watch"):
    return client.post("/api/watchlist", json={"accountReference": reference, "note": note})


def test_r1_adds_a_known_account_once(client):
    assert add(client).status_code == 201
    assert add(client).status_code == 409
    assert add(client, "404404").status_code == 404


def test_r2_lists_entries_with_balances(client):
    add(client)
    entry = client.get("/api/watchlist").get_json()["entries"][0]
    assert entry == {"accountReference": "101", "note": "watch", "availableBalance": "10.10", "currency": "USD"}
    assert client.get("/api/watchlist?limit=all").status_code == 400


def test_r3_changes_a_note(client):
    add(client)
    assert client.patch("/api/watchlist/101", json={"note": "new"}).status_code == 200
    assert client.get("/api/watchlist").get_json()["entries"][0]["note"] == "new"
    assert client.patch("/api/watchlist/999", json={"note": "x"}).status_code == 404


def test_r4_removes_an_entry(client):
    add(client)
    assert client.delete("/api/watchlist/101").status_code == 204
    assert client.get("/api/watchlist").get_json()["entries"] == []
    assert client.delete("/api/watchlist/101").status_code == 404


def test_r5_note_length(client):
    for note in ("", "x" * 201):
        bad = add(client, note=note)
        assert bad.status_code == 400 and set(bad.get_json()) == {"error", "message"}


def test_standard_the_database_refuses_a_bad_note_too(client):
    import sqlite3

    with pytest.raises(sqlite3.IntegrityError), store.db() as connection:
        connection.execute("INSERT INTO watchlist VALUES ('1', '', 'now')")
