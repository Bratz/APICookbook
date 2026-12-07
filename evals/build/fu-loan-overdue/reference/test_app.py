"""The spec's requirements, one test each, with the bank stubbed and a throwaway database."""

from decimal import Decimal

import pytest

import app as service
import bank

EVENTS = {"repaymentEvents": [{"dueDt": "20300401", "installmentAmt": Decimal("1020")},
                              {"dueDt": "20300701", "installmentAmt": Decimal("1020.50")}]}


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setattr(bank, "get", lambda path, **p: (400, None) if "/404404" in path else (200, EVENTS))
    monkeypatch.setattr(service, "DB", str(tmp_path / "test.db"))
    return service.app.test_client()


def test_r1_lists_instalments(client):
    rows = client.get("/api/loans/1/instalments").get_json()["instalments"]
    assert rows == [{"dueDate": "2030-04-01", "amount": "1020", "note": None},
                    {"dueDate": "2030-07-01", "amount": "1020.50", "note": None}]
    assert client.get("/api/loans/1/instalments?limit=0").status_code == 400


def test_r2_summary(client, monkeypatch):
    assert client.get("/api/loans/1/summary").get_json() == {"instalments": 2, "totalDue": "2040.50",
                                                             "nextDueDate": "2030-04-01", "overdueCount": 0,
                                                             "overdueAmount": "0"}
    monkeypatch.setattr(service, "today", lambda: "2030-05-01")
    summary = client.get("/api/loans/1/summary").get_json()
    assert (summary["overdueCount"], summary["overdueAmount"], summary["nextDueDate"]) == (1, "1020", "2030-07-01")


def test_r3_notes(client):
    path = "/api/loans/1/instalments/2030-04-01/note"
    note = lambda: client.get("/api/loans/1/instalments").get_json()["instalments"][0]["note"]  # noqa: E731
    client.put(path, json={"note": "first"})
    client.put(path, json={"note": "second"})
    assert note() == "second"
    assert client.delete(path).status_code == 204 and note() is None


def test_r4_errors(client):
    assert client.get("/api/loans/404404/summary").status_code == 404
    assert client.put("/api/loans/1/instalments/1999-01-01/note", json={"note": "n"}).status_code == 404
    for text in ("", "x" * 501):
        bad = client.put("/api/loans/1/instalments/2030-04-01/note", json={"note": text})
        assert bad.status_code == 400 and set(bad.get_json()) == {"error", "message"}


def test_standard_amounts_stay_exact(client):
    assert client.get("/api/loans/1/summary").get_json()["totalDue"] == "2040.50"  # not 2040.5


def test_r5_overdue_filter(client, monkeypatch):
    monkeypatch.setattr(service, "today", lambda: "2030-05-01")
    rows = client.get("/api/loans/1/instalments?overdue=true").get_json()["instalments"]
    assert [r["dueDate"] for r in rows] == ["2030-04-01"]
    assert len(client.get("/api/loans/1/instalments?overdue=false").get_json()["instalments"]) == 2
    assert client.get("/api/loans/1/instalments?overdue=yes").status_code == 400
