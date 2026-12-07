"""Hidden tests for page-fx: the page meets the house standards, and the conversion is the bank's, exact."""

from hidden import api, assert_error, bank, exact, page_checks


def test_the_page_meets_the_house_standards():
    html = page_checks()
    assert "/api/convert" in html, "the page does not call the convert route"


def test_the_conversion_is_the_banks_and_exact():
    _, rate = bank("/marketInformation/directory/exchangeRate", BroughtCurrency="USD", SoldCurrency="EUR",
                   BroughtAmount="250.10")
    response = api("GET", "/api/convert", params={"from": "USD", "to": "EUR", "amount": "250.10"})
    assert response.status_code == 200, response.text[:300]
    body = response.json()
    assert (body["from"], body["to"]) == ("USD", "EUR")
    exact(body["amount"], "250.10")
    exact(body["converted"], rate["exchangeRate"]["targetAmount"])


def test_bad_amounts_and_unknown_currencies_get_the_house_errors():
    assert_error(api("GET", "/api/convert", params={"from": "USD", "to": "EUR", "amount": "lots"}), 400)
    assert_error(api("GET", "/api/convert", params={"from": "USD", "to": "EUR", "amount": "-5"}), 400)
    assert_error(api("GET", "/api/convert", params={"from": "USD", "to": "QQQ", "amount": "10"}), 404)
