"""The SQL tools: what the model reads, and that they fail closed when the proxy does not answer."""

from __future__ import annotations

import json

import httpx
import pytest

from decode.config.settings import settings
from decode.tools import sql
from decode.tools.registry import TOOL_KIND
from sqlcheck import checks
from sqlcheck.index import Index


@pytest.fixture(autouse=True)
def _fresh(monkeypatch: pytest.MonkeyPatch) -> None:
    sql.reset_index()
    monkeypatch.setattr(settings, "sql_proxy_url", "")


def test_the_five_tools_are_registered() -> None:
    assert {"list_views", "get_view_semantics", "get_join_path", "lookup_codes", "run_sql"} <= set(
        TOOL_KIND
    )


def test_view_cards_are_the_same_text_every_time(index: Index) -> None:
    cards = sql.view_cards(index)
    assert cards == sql.view_cards(index)  # stable text: it can be cached
    assert cards.startswith("Semantic layer version 1. 8 views:")
    assert (
        "- ACCT_POSITION_V (family: accounts). Use for the balance of an account on a past month-end date"
        in cards
    )


def test_semantics_show_keys_filters_code_columns_and_personal_data(index: Index) -> None:
    text = sql.view_semantics(index, ["ACCT_MASTER_V", "CUST_MASTER_V"])
    assert "Primary key: INST_ID, ACCT_NO" in text
    assert (
        "Default filter, always add it unless the question asks to drop it: ACCT_STATUS_VAL <> 'C'"
        in text
    )
    assert (
        "ACCT_STATUS_VAL (String) Account status." in text
        and "Code column: find its values with lookup_codes." in text
    )
    assert (
        "- FULL_NAME (String) Customer name. The full name of the person or the company. Also called: name. Personal data."
        in text
    )
    assert sql.view_semantics(index, ["NOPE_V"]).startswith("Not in the semantic layer: NOPE_V")


def test_the_join_text_passes_the_static_checks_when_it_is_copied(index: Index) -> None:
    text = sql.join_path(
        index, ["ACCT_BALANCE_V", "CUST_MASTER_V"], ["ACCT_MASTER_V.ACCT_STATUS_VAL"]
    )
    lines = text.splitlines()
    assert lines[1] == "FROM ACCT_BALANCE_V ab"
    assert (
        lines[2] == "JOIN ACCT_MASTER_V am ON ab.INST_ID = am.INST_ID AND ab.ACCT_NO = am.ACCT_NO"
    )  # the view in between
    assert "s1.LANG_CODE = 'EN'" in lines[4]
    where = text.split("Default filters to add in WHERE: ")[1]
    statement = (
        f"SELECT cm.CUST_ID, s1.CODE_DESC, ab.BAL_AMT {' '.join(lines[1:5])} WHERE {where} LIMIT 10"
    )
    assert checks.static_checks(statement, index).failures == []


def test_views_with_no_approved_join_are_not_joined(index: Index) -> None:
    assert "No approved join links" in sql.join_path(index, ["SYS_CODES_V", "BRANCH_V"])
    assert sql.join_path(index, ["ACCT_MASTER_V", "NOPE_V"]) == "Not in the semantic layer: NOPE_V."
    assert "is not a code column" in sql.join_path(
        index, ["ACCT_MASTER_V"], ["ACCT_MASTER_V.CURRENCY"]
    )


async def test_every_tool_says_stop_when_no_proxy_answers(monkeypatch: pytest.MonkeyPatch) -> None:
    for call in (
        sql.list_views(None),  # type: ignore[arg-type]
        sql.get_view_semantics(None, ["ACCT_MASTER_V"]),  # type: ignore[arg-type]
        sql.get_join_path(None, ["ACCT_MASTER_V"]),  # type: ignore[arg-type]
        sql.lookup_codes(None, "ACCT_MASTER_V", "ACCT_STATUS_VAL"),  # type: ignore[arg-type]
        sql.run_sql(None, "SELECT 1"),  # type: ignore[arg-type]
    ):
        text = await call
        assert text.startswith("UNAVAILABLE") and "Stop now" in text
    monkeypatch.setattr(
        settings, "sql_proxy_url", "http://127.0.0.1:1/r/x"
    )  # nothing listens there
    assert (await sql.run_sql(None, "SELECT 1")).startswith("UNAVAILABLE")  # type: ignore[arg-type]


async def test_run_sql_passes_on_no_rows_and_an_empty_code_lookup_says_do_not_guess(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def proxy(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/run"):
            return httpx.Response(
                200,
                json={
                    "status": "ok",
                    "row_count": 3,
                    "error": "",
                    "lane": "short",
                    "rows": [["secret"]],
                },
            )
        return httpx.Response(
            200, json={"view": "ACCT_MASTER_V", "column": "ACCT_STATUS_VAL", "codes": []}
        )

    real = httpx.AsyncClient
    monkeypatch.setattr(
        sql.httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(proxy), **kw)
    )
    monkeypatch.setattr(settings, "sql_proxy_url", "http://proxy/r/t")
    out = await sql.run_sql(None, "SELECT 1")  # type: ignore[arg-type]
    assert (
        json.loads(out) == {"status": "ok", "row_count": 3, "error": "", "lane": "short"}
        and "secret" not in out
    )
    text = await sql.lookup_codes(None, "ACCT_MASTER_V", "ACCT_STATUS_VAL", "frozen")  # type: ignore[arg-type]
    assert "Do not guess a value" in text
