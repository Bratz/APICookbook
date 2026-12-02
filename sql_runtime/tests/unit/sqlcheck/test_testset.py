"""The sample test set is right about itself: every expected statement passes the checks and returns
rows, every broken variant returns different rows, and every equal rewrite returns the same rows."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Any

import pytest

from fixtures.sample_schema import testset
from sqlcheck import checks, variants
from sqlcheck.index import Index


@pytest.fixture(scope="module")
def run(database_url: str):  # type: ignore[no-untyped-def]
    """Run a statement as written (also one that fails the static checks) and return its rows as a multiset."""
    import psycopg

    with psycopg.connect(database_url, autocommit=True) as connection:
        connection.execute("SET search_path = edl_demo")

        def rows(sql: str) -> Counter[tuple[str, ...]]:
            return Counter(
                tuple(sorted(str(v) for v in row)) for row in connection.execute(sql).fetchall()
            )

        yield rows


@pytest.fixture(scope="module")
def query(reader_url: str):  # type: ignore[no-untyped-def]
    import psycopg

    with psycopg.connect(reader_url, autocommit=True) as connection:

        def ask(sql: str, params: Sequence[Any]) -> list[tuple[Any, ...]]:
            return connection.execute(sql, params or None).fetchall()

        yield ask


@pytest.fixture(scope="module")
def codes(index: Index, run) -> variants.Codes:  # type: ignore[no-untyped-def]
    return {
        (pair.view, pair.val_column): sorted(
            v[0]
            for v in run(
                f"SELECT DISTINCT code_val FROM sys_codes_v WHERE code_id IN (SELECT {pair.code_column} FROM {pair.view})"
            )
        )
        for pair in index.code_pairs
    }


def test_the_set_has_30_questions_and_covers_every_type() -> None:
    assert len(testset.QUESTIONS) == 30 and len({q.id for q in testset.QUESTIONS}) == 30
    assert {q.type for q in testset.QUESTIONS} == set(testset.TYPES)
    assert {q.failure for q in testset.QUESTIONS if q.type == testset.TOOL_FAILURE} == {
        testset.PROXY_DOWN,
        testset.TIMEOUT,
        testset.EMPTY_CODES,
    }
    assert len(testset.SMOKE_IDS) == 20 and len(testset.S2_IDS) == 10
    assert all(testset.by_id(i).expect == testset.ANSWER for i in testset.S2_IDS)
    assert all(q.sql and q.views for q in testset.answerable()) and all(
        not q.sql for q in testset.QUESTIONS if q.expect != testset.ANSWER
    )


@pytest.mark.parametrize("question", testset.answerable(), ids=lambda q: q.id)
def test_an_expected_statement_passes_every_check_and_returns_rows(
    question, index: Index, query, run
) -> None:  # type: ignore[no-untyped-def]
    report = checks.static_checks(question.sql, index, dropped_filters=question.dropped_filters)
    assert report.failures == []
    assert set(report.views) == set(question.views)
    cost, failures = checks.database_checks(report, index, query, max_rows=1000)
    assert failures == [] and cost is not None
    assert sum(run(question.sql).values()) > 0


@pytest.mark.parametrize("question", testset.answerable(), ids=lambda q: q.id)
def test_every_broken_variant_returns_different_rows(question, index: Index, codes, run) -> None:  # type: ignore[no-untyped-def]
    right = run(question.sql)
    for variant in variants.broken_variants(
        question.sql,
        index,
        codes,
        dropped_filters=question.dropped_filters,
        similar_view_sql=question.similar_view_sql,
    ):
        assert run(variant.sql) != right, (variant.kind, variant.sql)


@pytest.mark.parametrize("question", testset.answerable(), ids=lambda q: q.id)
def test_every_equal_rewrite_passes_the_checks_and_returns_the_same_rows(
    question, index: Index, run
) -> None:  # type: ignore[no-untyped-def]
    right = run(question.sql)
    rewrites = variants.equal_rewrites(
        question.sql, index, dropped_filters=question.dropped_filters
    )
    assert len(rewrites) == 2 and question.sql not in rewrites
    for sql in rewrites:
        assert (
            checks.static_checks(sql, index, dropped_filters=question.dropped_filters).failures
            == []
        ), sql
        assert run(sql) == right, sql


def test_the_generator_makes_every_kind_of_broken_variant(index: Index, codes) -> None:  # type: ignore[no-untyped-def]
    kinds = Counter(
        v.kind
        for q in testset.answerable()
        for v in variants.broken_variants(
            q.sql,
            index,
            codes,
            dropped_filters=q.dropped_filters,
            similar_view_sql=q.similar_view_sql,
        )
    )
    assert set(kinds) == set(variants.KINDS)
    assert (
        kinds[variants.DROP_KEY] >= 8
        and kinds[variants.SWAP_CODE] >= 5
        and kinds[variants.REMOVE_FILTER] >= 6
        and kinds[variants.SIMILAR_VIEW] >= 4
        and kinds[variants.SIMILAR_COLUMN] >= 5
    )
