"""Hidden tests for fu-loan-overdue: the overdue filter and totals against the bank, and the old routes still work."""

from datetime import datetime, timezone
from decimal import Decimal

from hidden import KNOWN_LOAN, api, assert_error, bank, exact

LOAN = KNOWN_LOAN


def schedule() -> list[tuple[str, Decimal]]:
    response, body = bank(f"/loans/repaymentSchedule/{LOAN}", repayOption="1", pageNum="1", pageSize="200")
    assert response.status_code == 200, "the known loan is gone from the demo bank: pick another for this task"
    return [(f"{e['dueDt'][:4]}-{e['dueDt'][4:6]}-{e['dueDt'][6:]}", Decimal(str(e["installmentAmt"])))
            for e in body["repaymentEvents"]]


def today() -> str:
    return datetime.now(timezone.utc).date().isoformat()


def test_overdue_true_lists_only_the_instalments_due_before_today():
    past = [d for d, _ in schedule() if d < today()]
    listed = api("GET", f"/api/loans/{LOAN}/instalments", params={"overdue": "true", "limit": 200})
    assert listed.status_code == 200, listed.text[:300]
    assert [r["dueDate"] for r in listed.json()["instalments"]] == past
    everything = api("GET", f"/api/loans/{LOAN}/instalments", params={"overdue": "false", "limit": 200})
    assert len(everything.json()["instalments"]) == len(schedule())
    assert_error(api("GET", f"/api/loans/{LOAN}/instalments", params={"overdue": "yes"}), 400)


def test_the_summary_gives_the_overdue_count_and_amount():
    past = [a for d, a in schedule() if d < today()]
    summary = api("GET", f"/api/loans/{LOAN}/summary")
    assert summary.status_code == 200, summary.text[:300]
    body = summary.json()
    assert body["overdueCount"] == len(past)
    exact(body["overdueAmount"], sum(past, Decimal(0)))
    exact(body["totalDue"], sum((a for _, a in schedule()), Decimal(0)))  # the old fields stay


def test_notes_still_work():
    due = schedule()[0][0]
    path = f"/api/loans/{LOAN}/instalments/{due}/note"
    assert api("PUT", path, json={"note": "Called the customer"}).status_code in (200, 201, 204)
    rows = api("GET", f"/api/loans/{LOAN}/instalments", params={"limit": 200}).json()["instalments"]
    assert next(r for r in rows if r["dueDate"] == due)["note"] == "Called the customer"
    assert api("DELETE", path).status_code in (200, 204)
