"""Hidden tests for db-watchlist: add, list, change and remove, with the house errors."""

from hidden import api, assert_error, exact, real_account


def entries():
    response = api("GET", "/api/watchlist", params={"limit": 200})
    assert response.status_code == 200, response.text[:300]
    return {str(e["accountReference"]): e for e in response.json()["entries"]}


def test_an_entry_goes_through_add_list_change_and_remove():
    account, _ = real_account()
    api("DELETE", f"/api/watchlist/{account}")  # a clean start
    added = api("POST", "/api/watchlist", json={"accountReference": account, "note": "Watch for big moves"})
    assert added.status_code == 201, added.text[:300]
    assert_error(api("POST", "/api/watchlist", json={"accountReference": account, "note": "again"}), 409)

    entry = entries()[account]
    assert entry["note"] == "Watch for big moves" and len(str(entry["currency"])) == 3
    exact(entry["availableBalance"])

    assert api("PATCH", f"/api/watchlist/{account}", json={"note": "Salary <b>account</b>"}).status_code == 200
    assert entries()[account]["note"] == "Salary <b>account</b>"  # kept as text

    assert api("DELETE", f"/api/watchlist/{account}").status_code in (200, 204)
    assert account not in entries()
    assert_error(api("PATCH", f"/api/watchlist/{account}", json={"note": "gone"}), 404)


def test_bad_notes_and_unknown_accounts_get_the_house_errors():
    account, _ = real_account()
    assert_error(api("POST", "/api/watchlist", json={"accountReference": account, "note": ""}), 400)
    assert_error(api("POST", "/api/watchlist", json={"accountReference": account, "note": "x" * 201}), 400)
    assert_error(api("POST", "/api/watchlist", json={"accountReference": "999999999999999", "note": "n"}), 404)


def test_the_list_takes_limit_and_offset():
    assert api("GET", "/api/watchlist", params={"offset": 10_000}).json()["entries"] == []
    assert_error(api("GET", "/api/watchlist", params={"limit": "all"}), 400)
