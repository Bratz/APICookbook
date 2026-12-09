"""The spec's requirements, one test each, with the bank stubbed."""

from decimal import Decimal

import pytest

import app as service
import bank


@pytest.fixture
def client(monkeypatch):
    def fake_get(path, **params):
        if params.get("SoldCurrency") == "QQQ":
            return 400, {"errorDetails": [{"description": "Currency does not exist"}]}
        return 200, {"exchangeRate": {"targetAmount": Decimal("0.69")}}

    monkeypatch.setattr(bank, "get", fake_get)
    return service.app.test_client()


def page(client) -> str:
    """The page as the browser gets it: the HTML and the script and styles it loads."""
    return "\n".join(client.get(path).get_data(as_text=True) for path in ("/", "/static/app.js", "/static/styles.css"))


def test_r1_the_page_has_labelled_inputs_and_calls_the_api(client):
    html = page(client)
    assert html.count("<label") == 3 and 'fetch("/api/convert?' in html


def test_r1_the_page_gets_its_currencies_from_the_api(client):
    assert client.get("/api/currencies").get_json() == {"currencies": ["USD", "EUR", "GBP", "INR", "MXN"]}
    assert 'fetch("/api/currencies")' in page(client)


def test_r2_the_conversion_is_the_banks(client):
    body = client.get("/api/convert?from=usd&to=eur&amount=50.25").get_json()
    assert body == {"from": "USD", "to": "EUR", "amount": "50.25", "converted": "0.69"}


def test_r3_bad_amounts_and_unknown_currencies(client):
    for amount in ("lots", "-5", "0", "NaN"):
        bad = client.get(f"/api/convert?from=USD&to=EUR&amount={amount}")
        assert bad.status_code == 400 and set(bad.get_json()) == {"error", "message"}, amount
    assert client.get("/api/convert?from=USD&to=QQQ&amount=10").status_code == 404


def test_standard_text_goes_in_as_text(client):
    html = page(client)
    assert "textContent" in html and "innerHTML" not in html
