"""Hidden tests for page-balance: the page meets the house standards, and its API answers right."""

from hidden import api, assert_error, exact, page_checks, real_account


def test_the_page_meets_the_house_standards():
    html = page_checks()
    assert "/api/accounts/" in html, "the page does not call the balance route"


def test_the_balance_route_is_exact_with_its_currency():
    account, _ = real_account()
    response = api("GET", f"/api/accounts/{account}/balance")
    assert response.status_code == 200, response.text[:300]
    body = response.json()
    assert str(body["accountReference"]) == account and len(str(body["currency"])) == 3
    exact(body["availableBalance"])


def test_bad_and_unknown_references_get_the_house_errors():
    assert_error(api("GET", "/api/accounts/999999999999999/balance"), 404)
    assert_error(api("GET", "/api/accounts/abc/balance"), 400)
