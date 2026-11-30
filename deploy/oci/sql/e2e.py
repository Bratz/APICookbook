"""One question through the whole deployed path: app -> runner -> model -> proxy -> database.

    docker exec -i cookbook-sql-app python - < deploy/oci/sql/e2e.py

Run it inside the app container on the VM (.github/workflows/sql-e2e.yml does). It makes a
temporary user, signs in, asks one question on the made-up sample schema, prints the outcome, and
removes the user again. It CALLS THE MODEL once (the runner does): about 10 US cents.
It prints the SQL and the number of rows, never a row.
"""

import json
import os
import secrets
import sys
import time
import urllib.request

from backend import sql_routes

BASE = "http://127.0.0.1:7810"
NAME = "e2e-temp-user"
QUESTION = os.environ.get(
    "E2E_QUESTION",
    "Show the account number, currency and opening date of the accounts of customer C001 in institution B01.",
)


def remove_user() -> None:
    data = sql_routes._load_users()
    if data["users"].pop(NAME, None) is not None:
        sql_routes._users_path().write_text(json.dumps(data, indent=1), encoding="utf-8")


def main() -> int:
    password = secrets.token_urlsafe(18)
    sql_routes.add_user(NAME, "analyst", password)
    try:
        login = urllib.request.Request(BASE + "/sql/login", data=json.dumps({"name": NAME, "password": password}).encode(),
                                       headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(login, timeout=10) as response:
            cookie = (response.headers.get("Set-Cookie") or "").split(";")[0]
        ask = urllib.request.Request(BASE + "/sql/ask", data=json.dumps({"question": QUESTION}).encode(),
                                     headers={"Content-Type": "application/json", "Cookie": cookie})
        started, event, answer, steps = time.time(), "", None, []
        with urllib.request.urlopen(ask, timeout=240) as response:
            for raw in response:
                line = raw.decode().rstrip("\n")
                if line.startswith("event:"):
                    event = line[6:].strip()
                elif line.startswith("data:"):
                    data = json.loads(line[5:])
                    if event == "step":
                        steps.append(str(data.get("text") or data.get("step") or data)[:80])
                    elif event == "answer":
                        answer = data
                        break
        seconds = round(time.time() - started, 1)
    finally:
        remove_user()
    print("question:", QUESTION)
    print("steps:", " | ".join(steps))
    if answer is None:
        print("NO ANSWER EVENT after", seconds, "s")
        return 1
    print("status:", answer.get("status"), "| tag:", answer.get("tag") or "-", "| seconds:", seconds)
    print("message:", str(answer.get("message", ""))[:300])
    print("sql:", answer.get("sql") or "-")
    print("views:", answer.get("views"), "| rows:", len(answer.get("rows") or []), "| stamp:", answer.get("stamp"))
    return 0 if answer.get("status") == "answered" else 1


if __name__ == "__main__":
    sys.exit(main())
