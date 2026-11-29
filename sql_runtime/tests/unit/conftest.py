"""Fixtures for the SQL tests: the published sample index, and one PostgreSQL database with the sample schema.

One database for the whole test session: two throwaway clusters cannot share a port.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest


@pytest.fixture(scope="session")
def index(tmp_path_factory: pytest.TempPathFactory):  # type: ignore[no-untyped-def]
    from fixtures.sample_schema import sample

    return sample.build(tmp_path_factory.mktemp("store"))[0]


@pytest.fixture(scope="session")
def database_url(tmp_path_factory: pytest.TempPathFactory) -> Iterator[str]:
    pytest.importorskip("psycopg")
    from fixtures.sample_schema import pg

    if not pg.available():
        pytest.skip("no PostgreSQL: set SQL_TEST_DATABASE_URL or install initdb and pg_ctl")
    with pg.sample_database(tmp_path_factory.mktemp("pg")) as url:
        yield url


@pytest.fixture(scope="session")
def reader_url(database_url: str) -> str:
    from fixtures.sample_schema import pg

    return pg.reader_url(database_url)
