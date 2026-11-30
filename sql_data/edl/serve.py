"""Local only. Start one part of the SQL agent for a browser test on the EDL test store.

    python sql_data/edl/serve.py runner     # the SQL runner on 127.0.0.1:7800
    python sql_data/edl/serve.py app        # the SQL app on 127.0.0.1:7810 and its proxy on 7801

The secrets of this local test (the runner token, the session secret, two test passwords) are made
once and kept in ``local_secrets.json`` beside this file, which git ignores. The model key is read
from the repository's .env. Nothing here is printed.
"""
import json
import os
import secrets
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
os.chdir(ROOT)
sys.path[:0] = [str(ROOT / "sql_runtime" / "src"), str(ROOT / "sql_runtime"), str(ROOT)]

SECRETS = HERE / "local_secrets.json"
if not SECRETS.exists():
    SECRETS.write_text(json.dumps({
        "runner_token": secrets.token_urlsafe(40),
        "session_secret": secrets.token_urlsafe(40),
        "users": {"tester": {"role": "analyst", "password": secrets.token_urlsafe(12)},
                  "ba1": {"role": "ba", "password": secrets.token_urlsafe(12)},
                  "officer1": {"role": "officer", "password": secrets.token_urlsafe(12)}},
    }, indent=1), encoding="utf-8")
local = json.loads(SECRETS.read_text(encoding="utf-8"))
os.environ["PYDANTIC_AI_NO_BANNER"] = "1"

if sys.argv[1:] == ["runner"]:
    from dotenv import dotenv_values

    os.environ["ANTHROPIC_API_KEY"] = dotenv_values(ROOT / ".env").get("ANTHROPIC_API_KEY") or ""
    os.environ.update(LLM_PROVIDER="anthropic", RUNNER_TOKEN=local["runner_token"],
                      RUNNER_RUNS_DIR=str(HERE / "runs"), RUNNER_PROXY_PREFIX="http://127.0.0.1:7801/r/")
    import runpy

    sys.argv = ["decode.runner", "--host", "127.0.0.1", "--port", "7800"]
    runpy.run_module("decode.runner", run_name="__main__")
elif sys.argv[1:] == ["app"]:
    os.environ.update(
        SQL_DATA_DIR=str(HERE / "test_store"),
        SQL_DATABASE_URL="postgresql://edl_reader:reader@127.0.0.1:54330/postgres",
        SQL_PROXY_PORT="7801", SQL_COOKIE_SECURE="0", SQL_TEST_DATA_VERSION="edl-local-1",
        SQL_RUNNER_URL="http://127.0.0.1:7800", SQL_RUNNER_TOKEN=local["runner_token"],
        SQL_SESSION_SECRET=local["session_secret"], SQL_PROXY_URL_FOR_RUNS="http://127.0.0.1:7801",
    )
    import uvicorn

    from backend import sql_routes

    for name, user in local["users"].items():
        sql_routes.add_user(name, user["role"], user["password"])
    uvicorn.run(sql_routes.app, host="127.0.0.1", port=7810, log_level="warning")
else:
    sys.exit("give: runner or app")
