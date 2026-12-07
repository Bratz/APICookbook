"""The spec's requirements, one test each, with the bank stubbed."""

from decimal import Decimal

import pytest

import app as service
import bank

CASA = {"customerView": [
    {"accountReference": "101", "accountCurrency": "USD", "availableBalance": Decimal("131199.56")},
    {"accountReference": "102", "accountCurrency": "EUR", "availableBalance": Decimal("6.85")}]}
BALANCE = {"accountBalanceDetails": {"balance": {"amount": {"accountBalance": Decimal("0.10"),
                                                            "balanceAmountCurrency": "USD"}}}}


@pytest.fixture
def client(monkeypatch):
    def fake_get(path, **params):
        if "CASABalanceList" in path:
            return 200, CASA
        if path.endswith("/404404"):
            return 400, {"errorDetails": [{"description": "No Data Found"}]}
        return 200, BALANCE

    monkeypatch.setattr(bank, "get", fake_get)
    return service.app.test_client()


def test_r1_lists_a_customers_accounts(client):
    body = client.get("/api/customers/146025/accounts").get_json()
    assert body["accounts"][0] == {"accountReference": "101", "currency": "USD", "availableBalance": "131199.56"}
    assert len(body["accounts"]) == 2


def test_r2_the_list_takes_limit_and_offset(client):
    assert len(client.get("/api/customers/1/accounts?limit=1").get_json()["accounts"]) == 1
    assert client.get("/api/customers/1/accounts?offset=1").get_json()["accounts"][0]["accountReference"] == "102"
    assert client.get("/api/customers/1/accounts?limit=x").status_code == 400


def test_r3_one_balance_with_its_currency(client):
    body = client.get("/api/accounts/101/balance").get_json()
    assert body == {"accountReference": "101", "currency": "USD", "availableBalance": "0.10"}


def test_r4_bad_and_unknown_references(client):
    bad = client.get("/api/accounts/12ab/balance")
    assert bad.status_code == 400 and set(bad.get_json()) == {"error", "message"}
    assert client.get("/api/customers/abc/accounts").status_code == 400
    assert client.get("/api/accounts/404404/balance").status_code == 404


def test_standard_amounts_stay_exact(client):
    assert client.get("/api/accounts/101/balance").get_json()["availableBalance"] == "0.10"  # not 0.1


def test_r5_currency_filter_and_totals(client):
    every = client.get("/api/customers/7/accounts").get_json()
    assert every["totals"] == {"USD": "131199.56", "EUR": "6.85"}
    euro = client.get("/api/customers/7/accounts?currency=EUR").get_json()
    assert [a["accountReference"] for a in euro["accounts"]] == ["102"] and euro["totals"] == {"EUR": "6.85"}
    assert client.get("/api/customers/7/accounts?currency=usd").status_code == 400
