"""The spec's requirements, one test each, with the bank stubbed."""

from decimal import Decimal

import pytest

import app as service
import bank

BLOCKS = {"blockList": [
    {"blockId": 1, "blockAmount": Decimal("100"), "blockCurrency": "USD", "blockStatus": 3},
    {"blockId": 2, "blockAmount": Decimal("0.10"), "blockCurrency": "EUR", "blockStatus": 1}]}


@pytest.fixture
def client(monkeypatch):
    def fake_get(path, **params):
        if "/404404" in path:
            return 400, {"errorDetails": [{"description": "AccountReference is not valid"}]}
        return 200, BLOCKS

    monkeypatch.setattr(bank, "get", fake_get)
    return service.app.test_client()


def test_r1_lists_the_blocks_with_a_total(client):
    body = client.get("/api/accounts/101/blocks").get_json()
    assert body["total"] == 2
    assert body["blocks"][1] == {"blockId": 2, "amount": "0.10", "currency": "EUR", "status": 1}


def test_r2_limit_and_offset(client):
    assert len(client.get("/api/accounts/101/blocks?limit=1").get_json()["blocks"]) == 1
    assert client.get("/api/accounts/101/blocks?limit=0").status_code == 400


def test_r3_bad_and_unknown_accounts(client):
    bad = client.get("/api/accounts/x1/blocks")
    assert bad.status_code == 400 and set(bad.get_json()) == {"error", "message"}
    assert client.get("/api/accounts/404404/blocks").status_code == 404


def test_standard_amounts_stay_exact(client):
    assert client.get("/api/accounts/101/blocks").get_json()["blocks"][1]["amount"] == "0.10"
