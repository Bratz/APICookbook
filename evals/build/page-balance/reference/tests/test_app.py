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


def page(client) -> str:
    """The page as the browser gets it: the HTML and the script and styles it loads."""
    return "\n".join(client.get(path).get_data(as_text=True) for path in ("/", "/static/app.js", "/static/styles.css"))


def test_r1_the_page_has_a_labelled_input_and_calls_the_api(client):
    html = page(client)
    assert '<label for="ref">' in html and 'fetch("/api/accounts/' in html


def test_r2_the_balance_route(client):
    body = client.get("/api/accounts/101/balance").get_json()
    assert body == {"accountReference": "101", "currency": "USD", "availableBalance": "1250.50"}


def test_r3_bad_and_unknown_references(client):
    bad = client.get("/api/accounts/abc/balance")
    assert bad.status_code == 400 and set(bad.get_json()) == {"error", "message"}
    assert client.get("/api/accounts/404404/balance").status_code == 404


def test_standard_text_goes_in_as_text(client):
    html = page(client)
    assert "textContent" in html and "innerHTML" not in html
