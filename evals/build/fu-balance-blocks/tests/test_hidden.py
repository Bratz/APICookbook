"""Hidden tests for fu-balance-blocks: the blocks route against the bank, the page shows them, the balance still works."""

from hidden import account_with_blocks, api, assert_error, exact, page_checks, real_account


def test_the_blocks_route_matches_the_bank():
    account, bank_blocks = account_with_blocks()
    answer = api("GET", f"/api/accounts/{account}/blocks")
    assert answer.status_code == 200, answer.text[:300]
    body = answer.json()
    assert body["count"] == len(bank_blocks) == len(body["blocks"])
    for block in body["blocks"]:
        exact(block["amount"])
        assert isinstance(block.get("reason"), str)
    assert_error(api("GET", "/api/accounts/12ab/blocks"), 400)
    assert_error(api("GET", "/api/accounts/999999999999999/blocks"), 404)


def test_the_page_lists_blocks_and_keeps_the_house_rules():
    html = page_checks()
    assert "/blocks" in html, "the page never asks its API for the blocks"
    assert "no blocks" in html.lower(), 'no "No blocks" text for an account without blocks'


def test_the_balance_still_works():
    account, balance = real_account()
    body = api("GET", f"/api/accounts/{account}/balance").json()
    exact(body["availableBalance"], balance["amount"]["accountBalance"])
