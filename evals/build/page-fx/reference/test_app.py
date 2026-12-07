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


def test_r1_the_page_has_labelled_inputs_and_calls_the_api(client):
    html = client.get("/").get_data(as_text=True)
    assert html.count("<label") == 3 and 'fetch("/api/convert?' in html


def test_r2_the_conversion_is_the_banks(client):
    body = client.get("/api/convert?from=usd&to=eur&amount=50.25").get_json()
    assert body == {"from": "USD", "to": "EUR", "amount": "50.25", "converted": "0.69"}


def test_r3_bad_amounts_and_unknown_currencies(client):
    for amount in ("lots", "-5", "0", "NaN"):
        bad = client.get(f"/api/convert?from=USD&to=EUR&amount={amount}")
        assert bad.status_code == 400 and set(bad.get_json()) == {"error", "message"}, amount
    assert client.get("/api/convert?from=USD&to=QQQ&amount=10").status_code == 404


def test_standard_text_goes_in_as_text(client):
    html = client.get("/").get_data(as_text=True)
    assert "textContent" in html and "innerHTML" not in html
