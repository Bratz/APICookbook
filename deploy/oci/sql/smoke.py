"""Smoke test of the running SQL app container. No model and no runner are needed.

    docker exec -i -e SMOKE_PASSWORD=... cookbook-sql-app python - < deploy/oci/sql/smoke.py

It checks, from inside the container: the meanings page is served, a user can sign in, the semantic store is
published, the read-only user reads the sample schema, and the read-only user cannot write.
"""

import json
import os
import sys
import urllib.request

import psycopg

from backend import sql_routes

BASE = "http://127.0.0.1:7810"
NAME, PASSWORD = "smoke-test", os.environ["SMOKE_PASSWORD"]


def call(path: str, body: dict | None = None, cookie: str = "") -> tuple[int, dict, str]:
    request = urllib.request.Request(BASE + path, data=json.dumps(body).encode() if body is not None else None,
                                     headers={"Content-Type": "application/json", "Cookie": cookie})
    with urllib.request.urlopen(request, timeout=10) as response:
        text = response.read().decode()
        data = json.loads(text) if text.startswith(("{", "[")) else {}
        return response.status, data, (response.headers.get("Set-Cookie") or "").split(";")[0]


def main() -> int:
    assert call("/sql/ba")[0] == 200, "the meanings page is not served"
    sql_routes.add_user(NAME, "analyst", PASSWORD)
    status, who, cookie = call("/sql/login", {"name": NAME, "password": PASSWORD})
    assert status == 200 and who["name"] == NAME and cookie, "sign-in failed"
    assert call("/sql/me", cookie=cookie)[1]["role"] == "analyst", "the session cookie is not accepted"
    views = len(sql_routes.SemanticStore(sql_routes.data_dir()).index().views)
    assert views >= 8, f"the published store has {views} views"
    with psycopg.connect(os.environ["SQL_DATABASE_URL"], autocommit=True) as connection:
        rows = connection.execute("SELECT count(*) FROM edl_demo.acct_master_v").fetchone()[0]
        assert rows > 0, "the sample schema has no rows"
        try:
            connection.execute("DELETE FROM edl_demo.acct_master_v")
        except psycopg.Error as exc:
            refused = type(exc).__name__
        else:
            raise AssertionError("the read-only user could delete rows")
    print(f"OK: page, sign-in, {views} views published, {rows} account rows readable, a write is refused ({refused})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
