"""Hidden tests for api-loan-notes: the schedule and its total against the bank, and notes on instalments."""

from decimal import Decimal

from hidden import KNOWN_LOAN, api, assert_error, bank, exact

LOAN = KNOWN_LOAN


def bank_schedule() -> list[dict]:
    response, body = bank(f"/loans/repaymentSchedule/{LOAN}", repayOption="1", pageNum="1", pageSize="200")
    assert response.status_code == 200, "the known loan is gone from the demo bank: pick another for this task"
    return body["repaymentEvents"]


def iso(bank_date: str) -> str:
    return f"{bank_date[:4]}-{bank_date[4:6]}-{bank_date[6:]}"


def test_the_instalments_and_the_summary_match_the_bank():
    events = bank_schedule()
    listed = api("GET", f"/api/loans/{LOAN}/instalments", params={"limit": 200})
    assert listed.status_code == 200, listed.text[:300]
    rows = listed.json()["instalments"]
    assert [r["dueDate"] for r in rows] == [iso(e["dueDt"]) for e in events]
    for row, event in zip(rows, events):
        exact(row["amount"], event["installmentAmt"])

    summary = api("GET", f"/api/loans/{LOAN}/summary").json()
    assert summary["instalments"] == len(events)
    exact(summary["totalDue"], sum(Decimal(str(e["installmentAmt"])) for e in events))
    assert summary["nextDueDate"] in {iso(e["dueDt"]) for e in events}


def test_a_note_is_set_changed_and_removed():
    due = iso(bank_schedule()[0]["dueDt"])
    path = f"/api/loans/{LOAN}/instalments/{due}/note"
    assert api("PUT", path, json={"note": "Customer will pay <late>"}).status_code in (200, 201, 204)

    def note_of():
        rows = api("GET", f"/api/loans/{LOAN}/instalments", params={"limit": 200}).json()["instalments"]
        return next(r for r in rows if r["dueDate"] == due)["note"]

    assert note_of() == "Customer will pay <late>"
    assert api("PUT", path, json={"note": "Paid by cheque"}).status_code in (200, 201, 204)
    assert note_of() == "Paid by cheque"
    assert api("DELETE", path).status_code in (200, 204)
    assert note_of() is None


def test_the_house_errors():
    due = iso(bank_schedule()[0]["dueDt"])
    assert_error(api("PUT", f"/api/loans/{LOAN}/instalments/{due}/note", json={"note": ""}), 400)
    assert_error(api("PUT", f"/api/loans/{LOAN}/instalments/{due}/note", json={"note": "x" * 501}), 400)
    assert_error(api("PUT", f"/api/loans/{LOAN}/instalments/1999-01-01/note", json={"note": "n"}), 404)
    assert_error(api("GET", "/api/loans/999999999999999/summary"), 404)
    assert_error(api("GET", f"/api/loans/{LOAN}/instalments", params={"limit": "0"}), 400)
