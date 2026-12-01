"""GET calls only. One call for each GET operation of the named API areas, for the known demo
customer, one of its accounts and one of its loans. It shows which operations answer with data.

    python sql_data/edl/probe_ops.py loans financialAccounting
    PROBE_MAX_CALLS=40 python sql_data/edl/probe_ops.py collateral/list riskManagement

A name is the start of a path, with no "/" in front (Git Bash rewrites an argument that starts with
"/"). PROBE_MAX_CALLS stops the script when that many calls were made: the owner agrees a limit for
each round of calls.

An operation is skipped, with no call, when it needs a value this script does not have (a deal id,
a collateral reference). Each answer is saved in api_samples/probe_<path>.json; a rerun reads the
saved answer and makes no call.
"""
import json
import os
import sys
import time
from pathlib import Path

import httpx

HERE = Path(__file__).parent
ROOT = HERE.parent.parent
BASE = "https://demoapps.tcsbancs.com/Core"
HEADERS = {"entity": "GPRDTTSTOU", "userId": "1", "languageCode": "1", "Accept": "application/json"}
CUSTOMER, ACCOUNT = "146020", "101123400113666"
LOAN, LOAN_PRODUCT = "101000000111987", "3373"  # the first loan of the demo customer's loan list


def value_for(name: str) -> str | None:
    low = name.lower()
    if low in ("pagenum",):
        return "1"
    if low in ("pagesize",):
        return "20"
    if "loan" in low and ("ref" in low or low.endswith("id") or "number" in low or "acc" in low):
        return LOAN
    if "instrument" in low or low in ("productid", "productcode"):
        return LOAN_PRODUCT
    if "borrower" in low or "customer" in low or low in ("bpid", "partyid", "cif"):
        return CUSTOMER
    if "account" in low or "acnt" in low:
        return ACCOUNT
    if low in ("fromdate", "startdate"):
        return "20300101"
    if low in ("todate", "enddate"):
        return "20311231"
    return None


def shape(data, depth: int = 0) -> str:
    if isinstance(data, list):
        return f"list[{len(data)}]" + (" of " + shape(data[0], depth + 1) if data and depth < 1 else "")
    if isinstance(data, dict):
        parts = [f"{k}[{len(v)}]" if isinstance(v, list) else k for k, v in list(data.items())[:12]]
        return "{" + ", ".join(parts) + ("…" if len(data) > 12 else "") + f"}} {len(data)} keys"
    return repr(data)[:60]


def main() -> None:
    areas = sys.argv[1:]
    spec = json.loads((ROOT / "api_specs" / "api-docs.json").read_text(encoding="utf-8"))["paths"]
    out = HERE / "api_samples"
    calls = skipped = 0
    limit = int(os.environ.get("PROBE_MAX_CALLS", "0"))
    with httpx.Client(timeout=45.0, headers=HEADERS) as client:
        for path, item in sorted(spec.items()):
            operation = item.get("get")
            if not operation or not any(path.strip("/").startswith(area) for area in areas):
                continue
            query, missing, url = {}, [], path
            for parameter in operation.get("parameters", []):
                name, where = parameter["name"], parameter.get("in")
                if where == "header":
                    continue
                value = value_for(name)
                if where == "path":
                    if value is None:
                        missing.append(name)
                    else:
                        url = url.replace("{" + name + "}", value)
                elif value is not None:
                    query[name] = value
                elif parameter.get("required"):
                    missing.append(name)
            label = f"{path}  [{(operation.get('summary') or '')[:50]}]"
            if "{" in url or any(m for m in missing if "{" + m + "}" in path):
                print(f"SKIPPED, no value for {missing}: {label}")
                skipped += 1
                continue
            saved = out / ("probe_" + "".join(c if c.isalnum() else "_" for c in path.strip("/")) + ".json")
            if saved.exists():
                status, body = "saved", saved.read_text(encoding="utf-8")
            else:
                if limit and calls >= limit:
                    print(f"STOPPED at the limit of {limit} calls, before: {label}")
                    break
                time.sleep(0.2)  # be gentle with a shared demo bank
                response = client.get(BASE + url, params=query)
                calls += 1
                status, body = response.status_code, response.text
                saved.write_text(body, encoding="utf-8")
            try:
                seen = shape(json.loads(body))
            except ValueError:
                seen = body[:90].replace("\n", " ")
            note = f" | required, not sent: {missing}" if missing else ""
            print(f"{status} {len(body)}b {label}\n      sent {sorted(query)}{note}\n      {seen[:210]}")
    print(f"calls made: {calls} | skipped with no call: {skipped}")


if __name__ == "__main__":
    main()
