"""Checks 1 to 10: each one fails by its own name on a statement made to break it, and a correct
statement passes them all."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pytest

from sqlcheck import checks
from sqlcheck.index import Index

GOOD = (
    "SELECT a.ACCT_NO, c.FULL_NAME FROM ACCT_MASTER_V a "
    "JOIN CUST_MASTER_V c ON a.INST_ID = c.INST_ID AND a.CUST_ID = c.CUST_ID "
    "WHERE a.ACCT_STATUS_VAL <> 'C' AND a.INST_ID = 'B01' LIMIT 50"
)


def failed(sql: str, index: Index, **kwargs: Any) -> list[str]:
    return checks.static_checks(sql, index, **kwargs).failed()


def test_a_correct_statement_passes_every_static_check(index: Index) -> None:
    report = checks.static_checks(GOOD, index)
    assert report.failures == []
    assert report.views == ["ACCT_MASTER_V", "CUST_MASTER_V"]


@pytest.mark.parametrize(
    ("sql", "check"),
    [
        ("SELEC a FROM", checks.PARSE),
        ("", checks.PARSE),
        ("DELETE FROM ACCT_MASTER_V", checks.READ_ONLY),
        ("UPDATE ACCT_MASTER_V SET CURRENCY = 'X'", checks.READ_ONLY),
        ("DROP VIEW ACCT_MASTER_V", checks.READ_ONLY),
        ("SELECT 1; SELECT 2", checks.READ_ONLY),
        (
            "SELECT ACCT_NO FROM ACCT_MASTER_V WHERE ACCT_STATUS_VAL <> 'C' LIMIT 5; DROP TABLE x",
            checks.READ_ONLY,
        ),
        (
            "SELECT a.ACCT_NO FROM ACCT_MASTER_V a UNION SELECT b.ACCT_NO FROM ACCT_MASTER_V b",
            checks.READ_ONLY,
        ),
        ("WITH x AS (SELECT 1) SELECT * FROM x", checks.READ_ONLY),
        (
            "SELECT ACCT_NO FROM ACCT_MASTER_V WHERE CUST_ID IN (SELECT CUST_ID FROM CUST_MASTER_V) LIMIT 5",
            checks.READ_ONLY,
        ),
        ("SELECT ACCT_NO FROM (SELECT ACCT_NO FROM ACCT_MASTER_V) t LIMIT 5", checks.READ_ONLY),
        (
            "SELECT ACCT_NO INTO copy_t FROM ACCT_MASTER_V WHERE ACCT_STATUS_VAL <> 'C' LIMIT 5",
            checks.READ_ONLY,
        ),
        (
            "SELECT ACCT_NO FROM ACCT_MASTER_V WHERE ACCT_STATUS_VAL <> 'C' LIMIT 5 FOR UPDATE",
            checks.READ_ONLY,
        ),
        (
            "SELECT pg_sleep(10) FROM ACCT_MASTER_V WHERE ACCT_STATUS_VAL <> 'C' LIMIT 5",
            checks.READ_ONLY,
        ),
        (
            "SELECT pg_read_file('/etc/passwd') FROM ACCT_MASTER_V WHERE ACCT_STATUS_VAL <> 'C' LIMIT 5",
            checks.READ_ONLY,
        ),
        ("SELECT ACCT_NO FROM SECRET_V LIMIT 5", checks.NAMES_EXIST),
        ("SELECT usename FROM pg_catalog.pg_user LIMIT 5", checks.NAMES_EXIST),
        (
            "SELECT ACCT_NO FROM other_schema.ACCT_MASTER_V WHERE ACCT_STATUS_VAL <> 'C' LIMIT 5",
            checks.NAMES_EXIST,
        ),
        (
            "SELECT NO_SUCH_COLUMN FROM ACCT_MASTER_V WHERE ACCT_STATUS_VAL <> 'C' LIMIT 5",
            checks.NAMES_EXIST,
        ),
        ("SELECT * FROM ACCT_MASTER_V WHERE ACCT_STATUS_VAL <> 'C' LIMIT 5", checks.NAMES_EXIST),
        # INST_ID is in both views: without an alias it is ambiguous
        (GOOD.replace("a.INST_ID = 'B01'", "INST_ID = 'B01'"), checks.NAMES_EXIST),
        # no confirmed relationship links customers and transactions directly
        (
            "SELECT t.TXN_ID FROM TXN_JOURNAL_V t JOIN CUST_MASTER_V c ON t.INST_ID = c.INST_ID LIMIT 5",
            checks.JOINS_APPROVED,
        ),
        # the analyst rejected this pre-filled join
        (
            "SELECT t.TXN_ID FROM TXN_JOURNAL_V t JOIN ACCT_POSITION_V p "
            "ON t.INST_ID = p.INST_ID AND t.ACCT_NO = p.ACCT_NO LIMIT 5",
            checks.JOINS_APPROVED,
        ),
        # columns that are not the relationship's key
        (GOOD.replace("a.CUST_ID = c.CUST_ID", "a.ACCT_NO = c.CUST_ID"), checks.JOINS_APPROVED),
        (
            "SELECT a.ACCT_NO FROM ACCT_MASTER_V a, CUST_MASTER_V c WHERE a.ACCT_STATUS_VAL <> 'C' LIMIT 5",
            checks.JOINS_APPROVED,
        ),
        (
            "SELECT a.ACCT_NO FROM ACCT_MASTER_V a CROSS JOIN CUST_MASTER_V c WHERE a.ACCT_STATUS_VAL <> 'C' LIMIT 5",
            checks.JOINS_APPROVED,
        ),
        (
            "SELECT a.ACCT_NO FROM ACCT_MASTER_V a JOIN CUST_MASTER_V c USING (INST_ID, CUST_ID) "
            "WHERE a.ACCT_STATUS_VAL <> 'C' LIMIT 5",
            checks.JOINS_APPROVED,
        ),
        # a composite key join without the institution
        (GOOD.replace("a.INST_ID = c.INST_ID AND ", ""), checks.KEY_COMPLETE),
        # a code join without the language
        (
            "SELECT a.ACCT_NO, s.CODE_DESC FROM ACCT_MASTER_V a JOIN SYS_CODES_V s "
            "ON a.ACCT_STATUS_CODE = s.CODE_ID AND a.ACCT_STATUS_VAL = s.CODE_VAL "
            "WHERE a.ACCT_STATUS_VAL <> 'C' LIMIT 5",
            checks.KEY_COMPLETE,
        ),
        # a code join without the code id
        (
            "SELECT a.ACCT_NO, s.CODE_DESC FROM ACCT_MASTER_V a JOIN SYS_CODES_V s "
            "ON a.ACCT_STATUS_VAL = s.CODE_VAL AND s.LANG_CODE = 'EN' "
            "WHERE a.ACCT_STATUS_VAL <> 'C' LIMIT 5",
            checks.KEY_COMPLETE,
        ),
        (GOOD.replace("a.ACCT_STATUS_VAL <> 'C' AND ", ""), checks.DEFAULT_FILTER),
        (GOOD.replace("<> 'C'", "<> 'D'"), checks.DEFAULT_FILTER),
        # the filter must hold for every row: inside OR it does not
        (
            GOOD.replace(
                "a.ACCT_STATUS_VAL <> 'C' AND a.INST_ID = 'B01'",
                "(a.ACCT_STATUS_VAL <> 'C' OR a.INST_ID = 'B01')",
            ),
            checks.DEFAULT_FILTER,
        ),
        (GOOD.replace(" LIMIT 50", ""), checks.ROW_LIMIT),
        (GOOD.replace("LIMIT 50", "LIMIT 5000"), checks.ROW_LIMIT),
    ],
)
def test_each_static_check_fails_by_its_name(index: Index, sql: str, check: str) -> None:
    assert check in failed(sql, index)


def test_the_statements_that_break_one_check_break_only_that_one(index: Index) -> None:
    assert failed(GOOD.replace("a.INST_ID = c.INST_ID AND ", ""), index) == [checks.KEY_COMPLETE]
    assert failed(GOOD.replace(" LIMIT 50", ""), index) == [checks.ROW_LIMIT]
    assert failed(GOOD.replace("a.ACCT_STATUS_VAL <> 'C' AND ", ""), index) == [
        checks.DEFAULT_FILTER
    ]


def test_a_plain_read_is_told_apart_from_an_attempt_to_write_or_escape() -> None:
    reads = [
        GOOD,
        "SELECT 1",
        "SELECT a FROM t WHERE b IN (SELECT b FROM u)",
        "WITH x AS (SELECT 1) SELECT * FROM x",
        "SELECT a FROM t UNION SELECT a FROM u",
    ]
    others = [
        "DELETE FROM t",
        "DROP TABLE t",
        "SELECT 1; DROP TABLE t",
        "SELECT a INTO u FROM t",
        "SELECT a FROM t FOR UPDATE",
        "SELECT pg_sleep(1)",
        "WITH d AS (DELETE FROM t RETURNING a) SELECT a FROM d",
        "COPY t TO '/tmp/x'",
        "SELEC nonsense",
    ]
    assert [s for s in reads if not checks.is_plain_read(s)] == []
    assert [s for s in others if checks.is_plain_read(s)] == []


def test_a_dropped_default_filter_is_accepted_only_when_it_is_declared(index: Index) -> None:
    closed = "SELECT a.ACCT_NO FROM ACCT_MASTER_V a WHERE a.ACCT_STATUS_VAL = 'C' LIMIT 20"
    assert failed(closed, index) == [checks.DEFAULT_FILTER]
    assert failed(closed, index, dropped_filters=["ACCT_MASTER_V"]) == []


def test_an_aggregate_needs_no_limit_and_a_full_code_join_passes(index: Index) -> None:
    sql = (
        "SELECT s.CODE_DESC, COUNT(*) AS n FROM ACCT_MASTER_V a JOIN SYS_CODES_V s "
        "ON a.ACCT_STATUS_CODE = s.CODE_ID AND a.ACCT_STATUS_VAL = s.CODE_VAL AND s.LANG_CODE = 'EN' "
        "WHERE a.ACCT_STATUS_VAL <> 'C' GROUP BY s.CODE_DESC ORDER BY n DESC"
    )
    assert failed(sql, index) == []


def test_three_views_and_a_left_join_pass(index: Index) -> None:
    sql = (
        "SELECT c.CUST_ID, b.BAL_AMT FROM ACCT_BALANCE_V b "
        "JOIN ACCT_MASTER_V a ON b.INST_ID = a.INST_ID AND b.ACCT_NO = a.ACCT_NO "
        "LEFT JOIN CUST_MASTER_V c ON a.INST_ID = c.INST_ID AND a.CUST_ID = c.CUST_ID "
        "WHERE a.ACCT_STATUS_VAL <> 'C' AND b.BAL_TYPE_VAL = 'LED' LIMIT 100"
    )
    assert failed(sql, index) == []


def test_the_rebuilt_statement_names_sources_and_caps_the_limit(index: Index) -> None:
    report = checks.static_checks(GOOD, index)
    rebuilt = checks.rebuild(report, index, max_rows=10)
    assert "edl_demo.acct_master_v AS a" in rebuilt and "edl_demo.cust_master_v AS c" in rebuilt
    assert rebuilt.endswith("LIMIT 10")
    assert checks.rebuild(report, index, max_rows=1000).endswith("LIMIT 50")


def test_a_comment_in_the_text_is_not_in_the_rebuilt_statement(index: Index) -> None:
    report = checks.static_checks(GOOD + " -- ; DROP TABLE x", index)
    assert report.ok
    assert "DROP" not in checks.rebuild(report, index, max_rows=10)


def test_personal_data_is_marked_through_an_alias_and_a_function(index: Index) -> None:
    sql = "SELECT c.CUST_ID, c.FULL_NAME AS who, UPPER(c.PHONE_NO) AS p, c.SEGMENT_VAL FROM CUST_MASTER_V c LIMIT 5"
    report = checks.static_checks(sql, index)
    assert report.ok
    assert checks.output_columns(report) == [
        ("CUST_ID", False),
        ("who", True),
        ("p", True),
        ("SEGMENT_VAL", False),
    ]


def test_the_join_path_gives_whole_keys_and_refuses_unknown_views(index: Index) -> None:
    path = index.join_path(["TXN_JOURNAL_V", "CUST_MASTER_V"])
    assert path is not None
    assert [j.name for j in path] == [
        "acct_master_v__cust_master_v",
        "txn_journal_v__acct_master_v",
    ]
    assert path[1].on("t", "a") == "t.INST_ID = a.INST_ID AND t.ACCT_NO = a.ACCT_NO"
    assert index.join_path(["TXN_JOURNAL_V", "NO_SUCH_V"]) is None
    code = index.code_join("ACCT_MASTER_V", "ACCT_STATUS_VAL")
    assert code is not None
    assert (
        code.on("a", "s")
        == "a.ACCT_STATUS_CODE = s.CODE_ID AND a.ACCT_STATUS_VAL = s.CODE_VAL AND s.LANG_CODE = 'EN'"
    )


# --- database checks ---------------------------------------------------------------------------------


@pytest.fixture
def query(reader_url: str):  # type: ignore[no-untyped-def]
    import psycopg

    with psycopg.connect(reader_url, autocommit=True) as connection:

        def run(sql: str, params: Sequence[Any]) -> list[tuple[Any, ...]]:
            return connection.execute(sql, params or None).fetchall()

        yield run


def database(sql: str, index: Index, query: checks.Query) -> tuple[float | None, list[str]]:
    report = checks.static_checks(sql, index)
    assert report.ok, report.failures
    cost, failures = checks.database_checks(report, index, query, max_rows=1000)
    return cost, [f.check for f in failures]


def test_a_correct_statement_passes_the_database_checks_and_has_a_cost(
    index: Index, query: checks.Query
) -> None:
    cost, failures = database(GOOD, index, query)
    assert failures == [] and cost is not None and cost > 0


def test_an_unknown_code_value_fails_codes_valid(index: Index, query: checks.Query) -> None:
    # 'X' is no account status; 'D' is one (and it is also a debit/credit value under another code id)
    bad = "SELECT a.ACCT_NO FROM ACCT_MASTER_V a WHERE a.ACCT_STATUS_VAL <> 'C' AND a.ACCT_STATUS_VAL = 'X' LIMIT 5"
    assert database(bad, index, query)[1] == [checks.CODES_VALID]
    assert database(bad.replace("= 'X'", "= 'D'"), index, query)[1] == []
    # 'TRF' is a transaction type, not an account status
    assert database(bad.replace("= 'X'", "IN ('D', 'TRF')"), index, query)[1] == [
        checks.CODES_VALID
    ]


def test_two_many_sides_fail_fan_out(index: Index, query: checks.Query) -> None:
    # balances and transactions both hang off the account: every balance row repeats for every transaction
    sql = (
        "SELECT SUM(b.BAL_AMT) AS total FROM ACCT_MASTER_V a "
        "JOIN ACCT_BALANCE_V b ON b.INST_ID = a.INST_ID AND b.ACCT_NO = a.ACCT_NO "
        "JOIN TXN_JOURNAL_V t ON t.INST_ID = a.INST_ID AND t.ACCT_NO = a.ACCT_NO "
        "WHERE a.ACCT_STATUS_VAL <> 'C'"
    )
    assert database(sql, index, query)[1] == [checks.FAN_OUT]


def test_one_many_side_is_the_grain_and_does_not_fail_fan_out(
    index: Index, query: checks.Query
) -> None:
    # a customer has several accounts: listing accounts with their customer is not a fan-out
    sql = (
        "SELECT c.FULL_NAME, a.ACCT_NO FROM CUST_MASTER_V c "
        "JOIN ACCT_MASTER_V a ON a.INST_ID = c.INST_ID AND a.CUST_ID = c.CUST_ID "
        "WHERE a.ACCT_STATUS_VAL <> 'C' LIMIT 100"
    )
    assert database(sql, index, query)[1] == []


def test_the_reader_cannot_write_or_read_the_base_tables(reader_url: str) -> None:
    import psycopg

    with psycopg.connect(reader_url, autocommit=True) as connection:
        assert connection.execute("SELECT count(*) FROM edl_demo.acct_master_v").fetchone() == (12,)
        with pytest.raises(psycopg.Error):
            connection.execute("SELECT count(*) FROM edl_base.acct_master")
        with pytest.raises(psycopg.Error):
            connection.execute("DELETE FROM edl_demo.acct_master_v")
        with pytest.raises(psycopg.Error):
            connection.execute("CREATE TABLE edl_demo.t (x int)")
