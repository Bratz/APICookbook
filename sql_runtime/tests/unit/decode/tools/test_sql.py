"""The SQL tools: what the model reads, and that they fail closed when the proxy does not answer."""

from __future__ import annotations

import json

import httpx
import pytest

from decode.config.settings import settings
from decode.tools import KNOWN_TOOL_NAMES, sql
from sqlcheck import checks
from sqlcheck.index import Index


@pytest.fixture(autouse=True)
def _fresh(monkeypatch: pytest.MonkeyPatch) -> None:
    sql.reset_index()
    monkeypatch.setattr(settings, "sql_proxy_url", "")


def test_the_five_tools_are_registered() -> None:
    assert {
        "list_views",
        "get_view_semantics",
        "get_join_path",
        "lookup_codes",
        "run_sql",
    } <= KNOWN_TOOL_NAMES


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
        # The list has values; the word that is searched for matches none of them.
        codes = [] if request.url.params.get("q") or empty_list else [{"value": "D", "description": "Dormant"}]
        return httpx.Response(
            200, json={"view": "ACCT_MASTER_V", "column": "ACCT_STATUS_VAL", "codes": codes}
        )

    empty_list = False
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
    sql.set_question("")  # a new run: no search has missed yet
    text = await sql.lookup_codes(None, "ACCT_MASTER_V", "ACCT_STATUS_VAL", "frozen")  # type: ignore[arg-type]
    assert "Do not guess a value" in text
    # A code list with no value at all: no word can match. The run goes on, and the writer is told to
    # leave the condition out unless the question asked for it.
    empty_list = True
    text = await sql.lookup_codes(None, "ACCT_MASTER_V", "ACCT_STATUS_VAL", "frozen")  # type: ignore[arg-type]
    assert "holds no list of values" in text and "leave it out" in text
    sql.set_question("")


def _wide_index() -> Index:
    """An invented view with 60 columns, wider than the limit for a full listing."""
    from sqlcheck.index import Field, View

    fields = {
        f"COL_{n:02d}": Field(
            name=f"COL_{n:02d}",
            datatype="String",
            label=f"thing {n}",
            description=f"Meaning of thing {n}.",
        )
        for n in range(57)
    }
    fields["LOAN_ID"] = Field(
        name="LOAN_ID", datatype="Integer", label="loan", description="The loan's number."
    )
    fields["OPEN_DT"] = Field(
        name="OPEN_DT",
        datatype="Date",
        label="opened on",
        description="The opening date of the loan.",
    )
    fields["HOLDER"] = Field(
        name="HOLDER", datatype="String", label="holder", description="Who holds it.", pii=True
    )
    view = View(
        name="LOAN_WIDE_V",
        family="loans",
        source="x.loan_wide_v",
        use_when="Loans.",
        primary_key=("LOAN_ID",),
        fields=fields,
    )
    return Index(version=1, views={view.name: view}, joins=(), code_pairs=())


def test_a_wide_view_lists_every_column_and_explains_the_key_and_the_searched_ones() -> None:
    index = _wide_index()
    text = sql.view_semantics(index, ["LOAN_WIDE_V"], ["opening date"])
    assert "This view has 60 columns." in text
    explained, listed = text.split("Other columns (name, type, business name):")
    assert "- LOAN_ID (Integer) loan. The loan's number." in explained  # the key, always
    assert (
        "- OPEN_DT (Date) opened on. The opening date of the loan." in explained
    )  # it matches "opening"
    assert (
        "COL_07" not in explained
        and "- COL_07 (String) thing 7." in listed
        and "Meaning of thing 7" not in text
    )
    assert "- HOLDER (String) holder. Personal data." in listed  # the marks stay in the short form
    assert all(name in text for name in index.views["LOAN_WIDE_V"].fields)  # no column is hidden
    assert len(text) < len(
        "".join(
            f"- {f.name} ({f.datatype}) {f.label}. {f.description}\n"
            for f in index.views["LOAN_WIDE_V"].fields.values()
        )
    )
    # with no search words only the key is explained
    assert "The opening date of the loan." not in sql.view_semantics(index, ["LOAN_WIDE_V"])


def test_the_evaluator_reads_only_the_columns_of_the_statement() -> None:
    index = _wide_index()
    text = sql.view_semantics(
        index, ["LOAN_WIDE_V"], columns={"LOAN_WIDE_V": {"LOAN_ID", "COL_03"}}
    )
    assert (
        "- COL_03 (String) thing 3. Meaning of thing 3." in text and "- LOAN_ID (Integer)" in text
    )
    assert "COL_04" not in text and "Columns that the statement reads:" in text


def test_a_narrow_view_is_shown_in_full_as_before(index: Index) -> None:
    text = sql.view_semantics(index, ["ACCT_MASTER_V"], ["nothing that matches"])
    assert (
        "This view has" not in text and "The account's currency as a three-letter ISO code." in text
    )


def test_a_search_that_matches_more_columns_than_the_limit_says_so() -> None:
    text = sql.view_semantics(_wide_index(), ["LOAN_WIDE_V"], ["thing"])  # 57 columns are a "thing"
    cut = 57 + 1 - sql.MAX_DETAILED_COLUMNS  # the key column is explained too
    assert f"Your search words match {cut} more columns than the {sql.MAX_DETAILED_COLUMNS}" in text
    narrow = sql.view_semantics(_wide_index(), ["LOAN_WIDE_V"], ["opening date"])
    assert "more columns than" not in narrow  # nothing was cut, so nothing is said


async def test_a_code_list_that_was_cut_tells_the_writer_to_search(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    answer = {"view": "V", "column": "C", "more": True, "codes": [{"value": "1", "description": "One"}]}
    real = httpx.AsyncClient
    monkeypatch.setattr(
        sql.httpx,
        "AsyncClient",
        lambda **kw: real(transport=httpx.MockTransport(lambda r: httpx.Response(200, json=answer)), **kw),
    )
    monkeypatch.setattr(settings, "sql_proxy_url", "http://proxy/r/t")
    text = await sql.lookup_codes(None, "V", "C")  # type: ignore[arg-type]
    assert "The list is cut after 1 values and has more" in text
    answer["more"] = False
    assert "is cut" not in await sql.lookup_codes(None, "V", "C")  # type: ignore[arg-type]
