"""Local only. Run the eval on the local EDL test store with the real model.

The model key is read from the repository's .env file into this process only. It is never printed.

    python sql_data/edl/run_eval.py smoke 3      # gate, budget in US dollars
"""
import asyncio
import os
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path[:0] = ["sql_runtime/src", "sql_runtime", "."]
from dotenv import dotenv_values  # noqa: E402

key = dotenv_values(".env").get("ANTHROPIC_API_KEY") or ""
if not key:
    sys.exit("ANTHROPIC_API_KEY is not set in .env")
os.environ["ANTHROPIC_API_KEY"] = key
os.environ["LLM_PROVIDER"] = "anthropic"
os.environ["PYDANTIC_AI_NO_BANNER"] = "1"
os.environ["PYTHONPATH"] = os.pathsep.join([str(Path("sql_runtime/src").resolve()), str(Path("sql_runtime").resolve())])

from backend import sql_eval  # noqa: E402

# "api" as the first word: the E3 test set on the rows loaded from the demo bank (database edl_api).
API = sys.argv[1:2] == ["api"]
args = sys.argv[2:] if API else sys.argv[1:]
DB, TESTSET, OUT, DATA = ("edl_api", "testset_api.py", "eval_api", "edl-api-1") if API else ("postgres", "testset.py", "eval", "edl-local-1")
PORT = os.environ.get("EDL_PG_PORT", "54330")  # the port of the local test cluster
gate, budget = (args[:2] + ["smoke", "3"])[:2]
extra = args[2:]  # for example: --only e01,e08
sys.exit(asyncio.run(sql_eval.main([
    "--gate", gate, "--budget", budget, "--real-schema-approved",
    "--data-dir", os.environ.get("EDL_STORE_DIR", str(HERE / "test_store")),  # EDL_STORE_DIR: another store, such as a copy with a test publish
    "--reader-url", "postgresql://edl_reader:reader@127.0.0.1:" + PORT + "/" + DB,
    "--admin-url", "postgresql://postgres@127.0.0.1:" + PORT + "/" + DB,
    "--schemas", "edl", "--testset-file", str(HERE / TESTSET),
    "--out", str(HERE / OUT), "--proxy-port", "7851", "--test-data-version", DATA, *extra,
])))
