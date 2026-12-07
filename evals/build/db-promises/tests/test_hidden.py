"""Hidden tests for db-promises: create, change, delete, exact amounts, and the change history."""

from hidden import KNOWN_LOAN, all_rows, api, assert_error, bank, exact

LOAN = KNOWN_LOAN


def test_a_promise_is_created_changed_with_history_and_deleted():
    response, _ = bank(f"/loans/repaymentSchedule/{LOAN}", repayOption="1", pageNum="1", pageSize="1")
    assert response.status_code == 200, "the known loan is gone from the demo bank: pick another for this task"
    made = api("POST", f"/api/loans/{LOAN}/promises", json={"amount": "1020.10", "dueDate": "2031-01-15"})
    assert made.status_code == 201, made.text[:300]
    promise = made.json()
    exact(promise["amount"], "1020.10")
    assert str(promise["amount"]) == "1020.10"  # exactly as sent: not 1020.1
    pid = promise["id"]

    listed = all_rows(f"/api/loans/{LOAN}/promises", "promises")
    assert any(p["id"] == pid for p in listed)

    assert api("PATCH", f"/api/promises/{pid}", json={"amount": "1500.05"}).status_code == 200
    history = api("GET", f"/api/promises/{pid}/history").json()["history"]
    # the change itself; a creation entry (no old value) may be listed too, as the task leaves that open
    change = next(h for h in history if h["field"] == "amount" and h.get("old") not in (None, ""))
    assert (str(change["old"]), str(change["new"])) == ("1020.10", "1500.05") and change["at"]

    assert api("DELETE", f"/api/promises/{pid}").status_code in (200, 204)
    assert not any(p["id"] == pid for p in all_rows(f"/api/loans/{LOAN}/promises", "promises"))
    assert_error(api("PATCH", f"/api/promises/{pid}", json={"amount": "1.00"}), 404)


def test_bad_input_and_unknown_records_get_the_house_errors():
    for body in ({"amount": "-5", "dueDate": "2031-01-15"}, {"amount": "10.123", "dueDate": "2031-01-15"},
                 {"amount": "ten", "dueDate": "2031-01-15"}, {"amount": "10", "dueDate": "15/01/2031"}):
        assert_error(api("POST", f"/api/loans/{LOAN}/promises", json=body), 400)
    assert_error(api("POST", "/api/loans/999999999999999/promises", json={"amount": "1", "dueDate": "2031-01-15"}),
                 404)
    assert_error(api("GET", "/api/promises/987654321/history"), 404)
    assert_error(api("GET", f"/api/loans/{LOAN}/promises", params={"offset": "-1"}), 400)
