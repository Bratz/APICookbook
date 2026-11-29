"""S1's "done when": the tools and the proxy, end to end on the sample schema, with no model.

It lists the views, loads semantics, gets a join path, looks up a code, runs a SELECT through the
proxy, and sends a long statement through the queue. Run it from the repository root:

    PYTHONPATH="sql_runtime/src;sql_runtime;." python sql_runtime/scripts/s1_demo.py

It needs PostgreSQL: ``SQL_TEST_DATABASE_URL``, or ``initdb`` and ``pg_ctl`` on the PATH.
"""

from __future__ import annotations

import asyncio
import os
import tempfile
import threading
import time
from pathlib import Path

PORT = 7801


async def main() -> None:
    from backend import sql_proxy

    from fixtures.sample_schema import pg, sample

    with tempfile.TemporaryDirectory() as tmp, pg.sample_database(Path(tmp) / "pg") as url:
        index, _ = sample.build(Path(tmp) / "store")
        sql_proxy.DATABASE_URL, sql_proxy.DATA_DIR = pg.reader_url(url), Path(tmp) / "store"
        server = sql_proxy.server(PORT)
        threading.Thread(target=lambda: asyncio.run(server.serve()), daemon=True).start()
        while not server.started:
            time.sleep(0.05)
        run = sql_proxy.new_run(
            "demo", sql_proxy.Role(views=frozenset({"*"})), index, question="demo"
        )
        os.environ["SQL_PROXY_URL"] = f"http://127.0.0.1:{PORT}/r/{run.token}"

        from decode.config.settings import settings
        from decode.tools import sql as tools

        settings.sql_proxy_url = os.environ["SQL_PROXY_URL"]
        loaded = await tools.load_index()

        def show(title: str, text: str) -> None:
            print(f"\n=== {title}\n{text}")

        show("list_views", tools.view_cards(loaded))
        show("get_view_semantics", tools.view_semantics(loaded, ["ACCT_MASTER_V"]))
        show(
            "get_join_path",
            tools.join_path(
                loaded, ["ACCT_BALANCE_V", "CUST_MASTER_V"], ["ACCT_MASTER_V.ACCT_STATUS_VAL"]
            ),
        )
        show(
            "lookup_codes",
            await tools.lookup_codes(None, "ACCT_MASTER_V", "ACCT_STATUS_VAL", "dormant"),
        )  # type: ignore[arg-type]

        statement = (
            "SELECT c.FULL_NAME, a.ACCT_NO, b.BAL_AMT FROM ACCT_BALANCE_V b "
            "JOIN ACCT_MASTER_V a ON b.INST_ID = a.INST_ID AND b.ACCT_NO = a.ACCT_NO "
            "JOIN CUST_MASTER_V c ON a.INST_ID = c.INST_ID AND a.CUST_ID = c.CUST_ID "
            "WHERE a.ACCT_STATUS_VAL <> 'C' AND a.ACCT_STATUS_VAL = 'D' AND b.BAL_TYPE_VAL = 'LED' LIMIT 100"
        )
        show("run_sql with no verdict", await tools.run_sql(None, statement))  # type: ignore[arg-type]
        await tools.proxy_post("verdict", {"sql": statement, "verdict": "pass", "reason": "demo"})
        show("run_sql, short lane (what the model sees)", await tools.run_sql(None, statement))  # type: ignore[arg-type]
        show(
            "the rows, for the user only",
            str(run.result["rows"]) + f"   masked: {run.result['masked']}",
        )  # type: ignore[index]

        sql_proxy.LIMITS.cost_limit = 0.0  # every statement now counts as long
        show("run_sql, long lane", await tools.run_sql(None, statement))  # type: ignore[arg-type]
        while (status := sql_proxy.job_status(run.job_id, "demo")) and status["status"] in (
            "queued",
            "running",
        ):
            await asyncio.sleep(0.1)
        show("the job", str({k: status[k] for k in ("status", "row_count", "lane")}))  # type: ignore[index]
        show(
            "the job's rows, for the user only", str(sql_proxy.job_rows(run.job_id, "demo")["rows"])
        )  # type: ignore[index]
        server.should_exit = True


if __name__ == "__main__":
    asyncio.run(main())
