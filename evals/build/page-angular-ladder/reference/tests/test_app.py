import json
import logging
import os
import re

import pytest

import bank
from app import app
from api.ladder import add_months, bucket

ROOT = os.path.dirname(os.path.dirname(__file__))


def bg(expiry, amount, cur="USD", status=1):
    return {"expiryDate": expiry, "bgAmount": amount, "bgCurrency": cur, "status": status}


@pytest.fixture
def client():
    return app.test_client()


def serve(monkeypatch, items):
    monkeypatch.setattr(bank, "guarantees", lambda customer: items)


def test_r1_default_date_and_five_buckets(client, monkeypatch):
    serve(monkeypatch, [])
    body = client.get("/api/ladder").get_json()
    assert body["asOf"] == "2030-07-01"
    assert [b["name"] for b in body["buckets"]] == [
        "Expired", "0 to 6 months", "6 to 12 months", "12 to 24 months", "24 months or more"]


def test_r2_bucket_edges(client, monkeypatch):
    serve(monkeypatch, [
        bg("30/06/2030", 1), bg("01/07/2030", 1), bg("31/12/2030", 1), bg("01/01/2031", 1),
        bg("30/06/2031", 1), bg("01/07/2031", 1), bg("30/06/2032", 1), bg("01/07/2032", 1)])
    counts = [b["count"] for b in client.get("/api/ladder?asOf=2030-07-01").get_json()["buckets"]]
    assert counts == [1, 2, 2, 2, 1]
    assert add_months(bucket.__globals__["date"](2030, 8, 31), 6).isoformat() == "2031-02-28"


def test_r3_amounts_per_currency_exact(client, monkeypatch):
    serve(monkeypatch, [bg("01/09/2030", 1000.1), bg("01/09/2030", 2000000.2), bg("01/09/2030", 5, "EUR")])
    b = client.get("/api/ladder").get_json()["buckets"][1]
    assert b["count"] == 3
    assert b["amounts"] == [{"currency": "EUR", "amount": "5.00"}, {"currency": "USD", "amount": "2001000.30"}]


def test_r4_closed_left_out(client, monkeypatch):
    serve(monkeypatch, [bg("01/09/2030", 1, status=5), bg("01/09/2030", 1, status=8),
                        bg("01/09/2030", 1, status=17), bg("01/09/2030", 1, status=6)])
    assert client.get("/api/ladder").get_json()["buckets"][1]["count"] == 1


def test_r5_all_pages_read(monkeypatch):
    pages = [
        {"hasNext": "Y", "moOutTfet6011": [bg("01/09/2030", 1)]},
        {"hasNext": "N", "moOutTfet6011": [bg("01/09/2030", 2)]},
    ]
    seen = []

    class R:
        status_code = 200

        def __init__(self, body):
            self.body = body

        def json(self):
            return self.body

    def fake_get(url, headers, params, timeout):
        seen.append(params["pageNum"])
        return R(pages[params["pageNum"] - 1])

    monkeypatch.setattr(bank.requests, "get", fake_get)
    assert len(bank.guarantees("146020")) == 2
    assert seen == [1, 2]


def test_r6_bad_date_400_and_bank_502(client, monkeypatch):
    r = client.get("/api/ladder?asOf=2030-13-45")
    assert r.status_code == 400 and r.get_json()["error"] == "bad_date"

    def boom(customer):
        raise bank.BankError("The bank answered 500.")

    monkeypatch.setattr(bank, "guarantees", boom)
    r = client.get("/api/ladder")
    assert r.status_code == 502 and r.get_json()["error"] == "bank_error"


def test_r7_empty_ladder_and_page_built(client, monkeypatch):
    serve(monkeypatch, [])
    buckets = client.get("/api/ladder").get_json()["buckets"]
    assert len(buckets) == 5 and all(b["count"] == 0 and b["amounts"] == [] for b in buckets)
    assert os.path.exists(os.path.join(ROOT, "web/dist/angular/browser/index.html"))


def test_r8_healthz(client):
    assert client.get("/healthz").get_json() == {"status": "ok"}


def test_standard_page_built(client):
    assert client.get("/").status_code == 200


def test_standard_openapi_matches_routes():
    spec = open(os.path.join(ROOT, "openapi.yaml")).read()
    documented = set(re.findall(r"^  (/[\w/]+):", spec, re.M))
    routes = {r.rule for r in app.url_map.iter_rules() if r.rule.startswith(("/api", "/healthz"))}
    assert documented == routes


def test_standard_json_log_line(client, caplog):
    with caplog.at_level(logging.INFO, logger="ladder"):
        client.get("/healthz", headers={"traceparent": "00-" + "a" * 32 + "-" + "b" * 16 + "-01"})
    line = json.loads(caplog.records[-1].message)
    assert line["trace_id"] == "a" * 32
    assert line["http.response.status_code"] == 200 and line["http.route"] == "/healthz"
