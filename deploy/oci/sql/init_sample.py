"""One-time setup of the made-up sample schema (stage A of docs/edl-sandbox-plan.md, E4).

    python deploy/oci/sql/init_sample.py

It runs as its own short container with the database's admin URL. The app never gets that URL: it
holds only the read-only user's. Safe to run again: it changes nothing that already exists, except
that it sets the read-only user's password to the one in the environment.

  SQL_ADMIN_DATABASE_URL   the superuser of the database container
  SQL_READER_PASSWORD      the password for the read-only user (edl_reader)
  SQL_RESULTS_PASSWORD     the password for the results user (sql_results), which writes only the
                           schema `results`: the long lane's result tables
  SQL_DATA_DIR             where the semantic store goes (the app's data volume)
"""

import os
import sys
from pathlib import Path

import psycopg
from fixtures.sample_schema import sample
from psycopg import sql


def main() -> int:
    admin = os.environ["SQL_ADMIN_DATABASE_URL"]
    password = os.environ["SQL_READER_PASSWORD"]
    root = Path(os.environ["SQL_DATA_DIR"])
    with psycopg.connect(admin, autocommit=True) as connection:
        exists = connection.execute(
            "SELECT 1 FROM information_schema.schemata WHERE schema_name = %s", (sample.SCHEMA,)
        ).fetchone()
        if not exists:
            connection.execute(sample.database_sql())
        connection.execute(sample.READER_SQL)  # creates the role if missing, read-only, select on the schema
        connection.execute(sql.SQL("ALTER ROLE edl_reader PASSWORD {}").format(sql.Literal(password)))
        connection.execute(sample.RESULTS_SQL)  # creates the role and the schema if missing
        connection.execute(sql.SQL("ALTER ROLE sql_results PASSWORD {}").format(
            sql.Literal(os.environ["SQL_RESULTS_PASSWORD"])))
    print("sample schema:", "already there" if exists else "created")
    published = root / "semantics" / "published"
    if published.exists():
        print("semantic store: already there")
    else:
        index, _ = sample.build(root)
        print("semantic store: published,", len(index.views), "views")
    return 0


if __name__ == "__main__":
    sys.exit(main())
