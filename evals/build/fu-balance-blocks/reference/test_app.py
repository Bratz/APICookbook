"""The spec's requirements, one test each, with the bank stubbed."""

from decimal import Decimal

import pytest

import app as service
import bank

BALANCE = {"accountBalanceDetails": {"balance": {"amount": {"accountBalance": Decimal("1250.50"),
                                                            "balanceAmountCurrency": "USD"}}}}


@pytest.fixture
def client(monkeypatch):
    def fake_get(path, **params):
        if path.endswith("/404404"):
            return 400, {"errorDetails": [{"description": "No Data Found"}]}
        return 200, BALANCE

    monkeypatch.setattr(bank, "get", fake_get)
    return service.app.test_client()


def test_r1_the_page_has_a_labelled_input_and_calls_the_api(client):
    html = client.get("/").get_data(as_text=True)
    assert '<label for="ref">' in html and 'fetch("/api/accounts/' in html


def test_r2_the_balance_route(client):
    body = client.get("/api/accounts/101/balance").get_json()
    assert body == {"accountReference": "101", "currency": "USD", "availableBalance": "1250.50"}


def test_r3_bad_and_unknown_references(client):
    bad = client.get("/api/accounts/abc/balance")
    assert bad.status_code == 400 and set(bad.get_json()) == {"error", "message"}
    assert client.get("/api/accounts/404404/balance").status_code == 404


def test_standard_text_goes_in_as_text(client):
    html = client.get("/").get_data(as_text=True)
    assert "textContent" in html and "innerHTML" not in html


def test_r4_blocks_route_and_page(client, monkeypatch):
    listed = {"blockList": [{"blockAmount": Decimal("10.10"), "blockReason": "Legal"},
                            {"blockAmount": Decimal("0.30"), "blockReason": "Lien"}]}
    monkeypatch.setattr(bank, "get", lambda path, **p: (400, None) if "/404404" in path else (200, listed))
    body = client.get("/api/accounts/101/blocks").get_json()
    assert body["count"] == 2 and body["blocks"][0] == {"amount": "10.10", "reason": "Legal"}
    assert client.get("/api/accounts/abc/blocks").status_code == 400
    assert client.get("/api/accounts/404404/blocks").status_code == 404
    html = client.get("/").get_data(as_text=True)
    assert "/blocks" in html and "No blocks" in html
