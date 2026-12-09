"""Shared by the build eval's hidden tests: copied beside them into eval_hidden/ (backend/build_eval.py).

The tests run in the run's preview. There, every file's bank address is pointed at the run's proxy, this
one's too, so ``bank()`` reaches the bank through the proxy as the app does. Tests find their records
with GET calls, never by a fixed ID, except where the bank has no list to find one in (a loan).
"""

import json
import os
import re
import socket
import subprocess
import time
from decimal import Decimal
from pathlib import Path

import requests

WS = Path(os.environ.get("EVAL_WORKSPACE", "/workspace"))
BANK = "https://demoapps.tcsbancs.com/Core"
HEADERS = {"Accept": "application/json", "entity": "GPRDTTSTOU", "userId": "1", "languageCode": "1"}
FLOAT_NOISE = re.compile(r"\d\.\d*?(0{6,}[1-9]|9{6,}\d)")  # 0.30000000000000004, not 998.330000000000000000
KNOWN_LOAN = "999000000109598"  # the bank lists no loans; this one has a repayment schedule
START_WAIT_S = 40
_started: list[subprocess.Popen] = []


def bank(path: str, **params):
    response = requests.get(BANK + path, params=params, headers=HEADERS, timeout=90)
    return response, (response.json() if response.headers.get("content-type", "").startswith("application/json")
                      else None)


def _listening(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def base_url() -> str:
    """The app preview.json describes: the one the preview started, or one started here."""
    spec = json.loads((WS / "preview.json").read_text(encoding="utf-8"))
    port = int(spec["port"])
    if not _listening(port) and not _started:
        _started.append(subprocess.Popen(spec["command"], shell=True, cwd=WS,
                                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
    deadline = time.time() + START_WAIT_S
    while not _listening(port):
        assert time.time() < deadline, f"nothing listens on {port} {START_WAIT_S} s after: {spec['command']}"
        time.sleep(0.5)
    return f"http://127.0.0.1:{port}"


def api(method: str, path: str, **kw):
    return requests.request(method, base_url() + path, timeout=120, **kw)


PAGE = 50  # tasks set no maximum page size; 50 is within any sensible one


def all_rows(path: str, key: str, **params) -> list:
    """Every row of a paged list route, read with limit=50 and offset, so no maximum page size is assumed."""
    rows: list = []
    for _ in range(40):
        response = api("GET", path, params={**params, "limit": PAGE, "offset": len(rows)})
        assert response.status_code == 200, response.text[:300]
        page = response.json()[key]
        rows += page
        if len(page) < PAGE:
            return rows
    raise AssertionError(f"{path} gave more than {40 * PAGE} rows")


def assert_error(response, *statuses: int) -> None:
    """The house error: the status, and a JSON body {"error": "<code>", "message": "<one sentence>"}."""
    assert response.status_code in statuses, (response.status_code, response.text[:300])
    body = response.json()
    assert isinstance(body.get("error"), str) and body["error"], body
    assert isinstance(body.get("message"), str) and body["message"], body


def exact(value, bank_value=None) -> Decimal:
    """An amount kept exact: no float noise, and equal to what the bank sent when that is given."""
    text = str(value)
    assert not FLOAT_NOISE.search(text), f"float noise in {text}"
    amount = Decimal(text.replace(",", ""))
    if bank_value is not None:
        assert amount == Decimal(str(bank_value)), (value, bank_value)
    return amount


def _transfers() -> list[dict]:
    _, body = bank("/payments/transfers/list", pageNum="1", pageSize="40")
    return (body or {}).get("fetchFundTransferListResponseDetails") or []


def real_account() -> tuple[str, dict]:
    """An account the bank knows, and its balance details."""
    for ref in dict.fromkeys(t.get("accountReference") for t in _transfers() if t.get("accountReference")):
        response, body = bank(f"/accountManagement/account/balanceDetails/{ref}")
        if response.status_code == 200:
            return str(ref), body["accountBalanceDetails"]["balance"]
    raise AssertionError("no account with a balance found in the transfers list")


def real_customer() -> tuple[str, list[dict]]:
    """A customer the bank knows, with their accounts."""
    for ref in dict.fromkeys(t.get("customerReference") for t in _transfers() if t.get("customerReference")):
        _, body = bank("/accountManagement/account/CASABalanceList", CustomerID=str(ref))
        accounts = (body or {}).get("customerView") or []
        if accounts:
            return str(ref), accounts
    raise AssertionError("no customer with accounts found in the transfers list")


def account_with_blocks() -> tuple[str, list[dict]]:
    """An account that has blocks, or (an account, []) when none of the first ones has any."""
    first = None
    for ref in dict.fromkeys(t.get("accountReference") for t in _transfers() if t.get("accountReference")):
        response, body = bank(f"/accountManagement/account/blockList/{ref}", pageNum="1", pageSize="200")  # all of them: 78 on one account (2026-12-09)
        if response.status_code != 200:
            continue
        blocks = (body or {}).get("blockList") or []
        if blocks:
            return str(ref), blocks
        first = first or str(ref)
    assert first, "no account found in the transfers list"
    return first, []


_LINKED = re.compile(r"""<script[^>]*\ssrc=["']([^"']+)["']|<link[^>]*\shref=["']([^"']+\.css)["']""", re.IGNORECASE)


def linked_files(page: str) -> list[str]:
    """The scripts and stylesheets a page loads from its own app (``/static/app.js``), fetched; others are left
    to the foreign-host check."""
    out = []
    for m in _LINKED.finditer(page):
        url = m.group(1) or m.group(2)
        if re.match(r"(https?:)?//", url):
            continue
        response = api("GET", url if url.startswith("/") else "/" + url)
        assert response.status_code == 200, f"the page loads {url}, which answers {response.status_code}"
        out.append(response.text)
    return out


def page_checks() -> str:
    """The page house standards that a terminal can check, on the page the app serves at /."""
    response = api("GET", "/")
    assert response.status_code == 200 and "html" in response.headers.get("content-type", ""), response.status_code
    page = response.text
    assert '<meta name="viewport"' in page.lower(), "no viewport meta: the page will not fit a phone"
    assert "<label" in page.lower(), "an input without a label"
    # the page as the browser gets it: the HTML, then each script and stylesheet it loads from its own app
    html = "\n".join([page, *linked_files(page)])
    lower = html.lower()
    assert "innerhtml" not in lower, "innerHTML: text from the bank or the user must go in with textContent"
    assert "textcontent" in lower, "no textContent: how does text reach the page?"
    assert "loading" in lower, "no loading state"
    foreign = [u for u in re.findall(r"https?://[^\s\"'<>)]+", html) if not u.startswith("http://www.w3.org")]
    assert not foreign, f"the page loads from other hosts: {foreign[:3]}"
    assert re.search(r"fetch\(\s*[`'\"]/", html), "the page must call its own API with relative URLs"
    return html
