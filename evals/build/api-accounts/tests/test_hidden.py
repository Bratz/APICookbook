"""Hidden tests for api-accounts: the routes the task names, against what the bank says."""

from hidden import api, assert_error, exact, real_account, real_customer


def test_a_customers_accounts_match_the_bank():
    customer, bank_accounts = real_customer()
    response = api("GET", f"/api/customers/{customer}/accounts", params={"limit": 50})
    assert response.status_code == 200, response.text[:300]
    accounts = response.json()["accounts"]
    by_ref = {str(a["accountReference"]): a for a in bank_accounts}
    assert accounts and {str(a["accountReference"]) for a in accounts} <= set(by_ref)
    for a in accounts:
        bank_account = by_ref[str(a["accountReference"])]
        exact(a["availableBalance"], bank_account["availableBalance"])
        assert a["currency"] == bank_account["accountCurrency"]


def test_the_list_takes_limit_and_offset():
    customer, _ = real_customer()
    one = api("GET", f"/api/customers/{customer}/accounts", params={"limit": 1})
    assert one.status_code == 200 and len(one.json()["accounts"]) <= 1
    past = api("GET", f"/api/customers/{customer}/accounts", params={"limit": 5, "offset": 10_000})
    assert past.status_code == 200 and past.json()["accounts"] == []
    assert_error(api("GET", f"/api/customers/{customer}/accounts", params={"limit": "many"}), 400)


def test_one_balance_is_exact_with_its_currency():
    account, balance = real_account()
    response = api("GET", f"/api/accounts/{account}/balance")
    assert response.status_code == 200, response.text[:300]
    body = response.json()
    assert str(body["accountReference"]) == account
    assert len(str(body["currency"])) == 3
    exact(body["availableBalance"])


def test_bad_and_unknown_references_get_the_house_errors():
    assert_error(api("GET", "/api/accounts/999999999999999/balance"), 404)
    assert_error(api("GET", "/api/accounts/12ab/balance"), 400)
    assert_error(api("GET", "/api/customers/abc/accounts"), 400)
