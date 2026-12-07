"""Hidden tests for fu-watchlist-search: search by note with a total, and the old routes still work."""

import uuid

from hidden import api, assert_error, real_account


def test_q_finds_entries_by_note_ignoring_case_with_a_total():
    account, _ = real_account()
    api("DELETE", f"/api/watchlist/{account}")
    word = "Zq" + uuid.uuid4().hex[:8]  # matches nothing else on the list
    added = api("POST", "/api/watchlist", json={"accountReference": account, "note": f"Watch {word} closely"})
    assert added.status_code == 201, added.text[:300]

    found = api("GET", "/api/watchlist", params={"q": word.upper()})
    assert found.status_code == 200, found.text[:300]
    assert [str(e["accountReference"]) for e in found.json()["entries"]] == [account]
    assert found.json()["total"] == 1
    assert api("GET", "/api/watchlist", params={"q": "nothing-has-this-" + word}).json()["total"] == 0

    every = api("GET", "/api/watchlist", params={"limit": 1}).json()
    assert every["total"] >= 1 and len(every["entries"]) == 1
    api("DELETE", f"/api/watchlist/{account}")


def test_a_bad_q_gets_the_house_error():
    assert_error(api("GET", "/api/watchlist", params={"q": "x" * 101}), 400)
    assert_error(api("GET", "/api/watchlist", params={"q": ""}), 400)


def test_add_change_and_remove_still_work():
    account, _ = real_account()
    api("DELETE", f"/api/watchlist/{account}")
    assert api("POST", "/api/watchlist", json={"accountReference": account, "note": "n"}).status_code == 201
    assert api("PATCH", f"/api/watchlist/{account}", json={"note": "m"}).status_code == 200
    assert api("DELETE", f"/api/watchlist/{account}").status_code in (200, 204)
    assert_error(api("POST", "/api/watchlist", json={"accountReference": account, "note": ""}), 400)
