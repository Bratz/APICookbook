"""The independent checks' helper (docs/build-acceptance-tests-plan.md). Read-only at /steering/bankcheck.py;
the runner copies it beside the checks as tests/acceptance/bankcheck.py.

A check starts the build's app the way preview.json says, calls it over HTTP, and asks the bank the same
question to compare: the bank is the answer key. Here the bank address is the checks' own read-only proxy
(BANK_URL); in a downloaded copy it is the bank itself.

    from bankcheck import api, bank, all_rows, assert_error, money, open_page, seen
"""

import atexit
import json
import os
import re
import socket
import subprocess
import time
from decimal import Decimal
from pathlib import Path

import requests

if "BANK_URL" not in os.environ:  # a plain pytest in the build's sandbox cannot reach the bank: skip, never hang
    import pytest

    pytest.skip("The independent checks run after the build, against the bank. To run them here, set BANK_URL "
                "(https://demoapps.tcsbancs.com/Core) and BANCS_ACCESS_TOKEN.", allow_module_level=True)

WS = Path(os.environ.get("CHECK_WORKSPACE", Path(__file__).resolve().parents[2]))
BANK = os.environ["BANK_URL"].rstrip("/")
HEADERS = {"Accept": "application/json", "entity": "GPRDTTSTOU", "userId": "1", "languageCode": "1"}
START_WAIT_S = 40
PAGE = 50
_started: list[subprocess.Popen] = []


_ANSWERS: dict = {}


def bank(path: str, **params):
    """GET a bank operation (a path under /Core): (response, its JSON or None). A check only reads.

    ponytail: each answer is kept for the whole check run (the bank is slow and the checks ask it the same
    things); a check that needs a fresh answer after the app wrote something would need its own call."""
    key = (path, tuple(sorted(params.items())))
    if key not in _ANSWERS:
        _ANSWERS[key] = _get(path, params)
    return _ANSWERS[key]


def _get(path: str, params: dict):
    headers = {**HEADERS, "Accesstoken": os.environ.get("BANCS_ACCESS_TOKEN", "")}
    response = requests.get(BANK + path, params=params, headers=headers, timeout=90)
    is_json = response.headers.get("content-type", "").startswith("application/json")
    return response, (response.json() if is_json else None)


def _listening(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def base_url() -> str:
    """The app preview.json describes, started here once, as Open preview starts it: without the checks' own
    settings (BANK_URL, CHECK_WORKSPACE), so an app that reaches the bank only because it read them is caught."""
    spec = json.loads((WS / "preview.json").read_text(encoding="utf-8"))
    port = int(spec["port"])
    if not _listening(port) and not _started:
        env = {k: v for k, v in os.environ.items() if k not in ("BANK_URL", "CHECK_WORKSPACE")}
        _started.append(subprocess.Popen(spec["command"], shell=True, cwd=WS, env=env,
                                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
    deadline = time.time() + START_WAIT_S
    while not _listening(port):
        assert time.time() < deadline, f"nothing listens on {port} {START_WAIT_S} s after: {spec['command']}"
        time.sleep(0.5)
    return f"http://127.0.0.1:{port}"


def api(method: str, path: str, **kw):
    """One request to the build's own API, e.g. api("GET", "/api/accounts", params={"limit": 10})."""
    return requests.request(method, base_url() + path, timeout=120, **kw)


def page_text(path: str = "/") -> str:
    """A page's code: its HTML plus the app's own scripts and styles it loads. Not what is on screen (that is
    seen(open_page())): only for what the code holds, such as a link or a label."""
    response = api("GET", path)
    assert response.status_code == 200, f"{path} answered {response.status_code}"
    text = response.text
    for src in re.findall(r"""<(?:script[^>]+src|link[^>]+href)=["']([^"']+)["']""", text):
        if not src.startswith(("http:", "https:", "//")):
            loaded = api("GET", src if src.startswith("/") else "/" + src)
            if loaded.status_code == 200:
                text += "\n" + loaded.text
    return text


_browser: list = []
BROWSER_ARGS = ["--disable-gpu", "--disable-dev-shm-usage"]  # gVisor has no GPU; /dev/shm is Docker's 64 MB


def open_page(path: str = "/"):
    """The app's page in a headless browser, as the officer opens it: a Playwright Page. Drive it by what the
    officer sees, e.g. page.get_by_role("textbox").first.fill("146020"), then
    page.get_by_role("button", name=re.compile("search", re.I)).click(), and read seen(page)."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        import pytest

        pytest.skip("no headless browser here: the page checks run in the sandbox")
    if not _browser:
        driver = sync_playwright().start()
        _browser.append(driver.chromium.launch(args=BROWSER_ARGS))
        atexit.register(driver.stop)
    page = _browser[0].new_page(viewport={"width": 1280, "height": 800})
    page.set_default_timeout(120_000)  # the app may wait on the bank
    page.goto(base_url() + path)
    return page


def seen(page) -> str:
    """The text on screen once the page's own calls have finished: what the officer reads."""
    page.wait_for_load_state("networkidle")
    return page.inner_text("body")


def all_rows(path: str, key: str, **params) -> list:
    """Every row of a paged list route, read with limit and offset."""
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


def money(value) -> Decimal:
    """An amount from the app or the bank as an exact Decimal ("1,234.50", 1234.5 and "1234.50" are equal)."""
    return Decimal(str(value).replace(",", "").strip())
