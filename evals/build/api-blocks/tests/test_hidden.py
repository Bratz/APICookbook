"""Hidden tests for api-blocks: the blocks route against the bank's own block list."""

from hidden import account_with_blocks, all_rows, api, assert_error, exact


def test_the_blocks_match_the_bank():
    account, bank_blocks = account_with_blocks()
    response = api("GET", f"/api/accounts/{account}/blocks", params={"limit": 1})
    assert response.status_code == 200, response.text[:300]
    assert response.json()["total"] == len(bank_blocks)  # every block, not just this page
    blocks = all_rows(f"/api/accounts/{account}/blocks", "blocks")
    by_id = {str(b["blockId"]): b for b in bank_blocks}
    assert {str(b["blockId"]) for b in blocks} == set(by_id)
    for block in blocks:
        exact(block["amount"], by_id[str(block["blockId"])]["blockAmount"])
        assert block["currency"] == by_id[str(block["blockId"])]["blockCurrency"]


def test_limit_and_offset():
    account, _ = account_with_blocks()
    assert len(api("GET", f"/api/accounts/{account}/blocks", params={"limit": 1}).json()["blocks"]) <= 1
    assert api("GET", f"/api/accounts/{account}/blocks", params={"offset": 10_000}).json()["blocks"] == []
    assert_error(api("GET", f"/api/accounts/{account}/blocks", params={"limit": "-1"}), 400)


def test_bad_and_unknown_accounts_get_the_house_errors():
    assert_error(api("GET", "/api/accounts/999999999999999/blocks"), 404)
    assert_error(api("GET", "/api/accounts/x1/blocks"), 400)
