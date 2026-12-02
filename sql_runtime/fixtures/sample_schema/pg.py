"""A PostgreSQL database that holds the sample schema, for tests and local runs.

``SQL_TEST_DATABASE_URL`` (a superuser URL) is used when it is set; CI gives a service container.
Otherwise a throwaway cluster is started with ``initdb`` in ``directory`` and stopped at the end.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import subprocess
from collections.abc import Iterator
from pathlib import Path

import psycopg

from fixtures.sample_schema import sample

PORT = int(os.environ.get("SQL_TEST_PG_PORT", "54329"))
_QUIET = {"stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}


def available() -> bool:
    return bool(os.environ.get("SQL_TEST_DATABASE_URL")) or bool(
        shutil.which("initdb") and shutil.which("pg_ctl")
    )


@contextlib.contextmanager
def sample_database(directory: Path) -> Iterator[str]:
    """Yield a superuser URL of a database with the sample schema, its rows and the read-only role."""
    url = os.environ.get("SQL_TEST_DATABASE_URL", "")
    cluster: Path | None = None
    if not url:
        cluster = directory / "data"
        subprocess.run(
            ["initdb", "-D", str(cluster), "-U", "postgres", "-A", "trust", "-E", "UTF8"],
            check=True,
            **_QUIET,
        )
        subprocess.run(
            [
                "pg_ctl",
                "-D",
                str(cluster),
                "-o",
                f"-p {PORT} -c listen_addresses=127.0.0.1",
                "-w",
                "start",
            ],
            check=True,
            **_QUIET,
        )
        url = f"postgresql://postgres@127.0.0.1:{PORT}/postgres"
    try:
        with psycopg.connect(url, autocommit=True) as connection:
            connection.execute(sample.database_sql())
            connection.execute(sample.READER_SQL)
            connection.execute(sample.RESULTS_SQL)
        yield url
    finally:
        if cluster is not None:
            subprocess.run(
                ["pg_ctl", "-D", str(cluster), "-m", "immediate", "stop"], check=False, **_QUIET
            )


def results_url(url: str) -> str:
    """The URL of the results role, which can write only the schema ``results``."""
    info = psycopg.conninfo.conninfo_to_dict(url)
    info["user"], info["password"] = "sql_results", "results"
    return psycopg.conninfo.make_conninfo(**info)


def reader_url(url: str) -> str:
    """The URL of the read-only role, which can read only the views."""
    info = psycopg.conninfo.conninfo_to_dict(url)
    info["user"], info["password"] = "edl_reader", "reader"
    return psycopg.conninfo.make_conninfo(**info)
