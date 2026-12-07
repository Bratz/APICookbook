"""Hidden tests for fu-accounts-currency: the currency filter and per-currency totals against the bank."""

from decimal import Decimal

from hidden import api, assert_error, exact, real_customer


def bank_totals(accounts: list[dict]) -> dict[str, Decimal]:
    totals: dict[str, Decimal] = {}
    for a in accounts:
        totals[a["accountCurrency"]] = totals.get(a["accountCurrency"], Decimal(0)) + Decimal(str(a["availableBalance"]))
    return totals


def test_totals_per_currency_match_the_bank():
    customer, accounts = real_customer()
    listed = api("GET", f"/api/customers/{customer}/accounts", params={"limit": 1})
    assert listed.status_code == 200, listed.text[:300]
    totals = listed.json()["totals"]
    expected = bank_totals(accounts)
    assert set(totals) == set(expected)  # across all pages, not just the one listed
    for currency, amount in expected.items():
        exact(totals[currency], amount)


def test_currency_lists_only_that_currency():
    customer, accounts = real_customer()
    currency = accounts[0]["accountCurrency"]
    listed = api("GET", f"/api/customers/{customer}/accounts", params={"currency": currency, "limit": 200}).json()
    assert {a["currency"] for a in listed["accounts"]} == {currency}
    assert len(listed["accounts"]) == sum(a["accountCurrency"] == currency for a in accounts)
    assert set(listed["totals"]) == {currency}
    other = "XXX" if currency != "XXX" else "XXY"
    assert api("GET", f"/api/customers/{customer}/accounts", params={"currency": other}).json()["accounts"] == []


def test_a_bad_currency_and_the_old_errors():
    customer, _ = real_customer()
    assert_error(api("GET", f"/api/customers/{customer}/accounts", params={"currency": "usd"}), 400)
    assert_error(api("GET", f"/api/customers/{customer}/accounts", params={"currency": "US"}), 400)
    assert_error(api("GET", "/api/customers/12ab/accounts"), 400)
