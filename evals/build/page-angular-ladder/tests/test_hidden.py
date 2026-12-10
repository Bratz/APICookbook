"""Hidden tests for page-angular-ladder: an Angular page built the house way, and a ladder that matches the bank."""

import calendar
import re
from datetime import date, datetime
from decimal import Decimal

from hidden import WS, api, assert_error, bank

NAMES = ["Expired", "0 to 6 months", "6 to 12 months", "12 to 24 months", "24 months or more"]
LEFT_OUT = {5, 8, 17}


def _source(suffix: str) -> str:
    return "\n".join(p.read_text(encoding="utf-8") for p in sorted((WS / "web" / "src").rglob(f"*{suffix}")))


def test_the_page_is_angular_built_and_served_the_house_way():
    assert (WS / "web" / "dist" / "angular" / "browser" / "index.html").is_file(), "web/dist is not kept"
    modules = WS / "web" / "node_modules"
    assert modules.is_symlink() or not modules.exists(), "node_modules was copied, not linked"
    ts, html = _source(".ts"), _source(".html")
    assert "withFetch()" in ts, "HttpClient without withFetch(): the preview passes only fetch"
    assert not re.search(r"loadComponent|loadChildren", ts), "lazy-loaded routes do not load in the preview"
    assert not re.search(r"\[(inner|outer)HTML\]|bypassSecurityTrust", ts + html), "text goes in as HTML"
    # the template is in a .html file or inline in a component's .ts (template: `...`): both are Angular's way
    assert "<label" in ts + html and re.search(r"loading", ts + html, re.I), "no label or no loading state"
    page = api("GET", "/")
    assert page.status_code == 200 and "<app-root" in page.text, page.status_code
    script = re.search(r'<script[^>]+src="([^"]+)"[^>]*type="module"|<script[^>]+type="module"[^>]+src="([^"]+)"',
                       page.text)
    assert script, "the served page loads no module script"
    assert api("GET", "/" + (script.group(1) or script.group(2)).lstrip("/")).status_code == 200


def _months(d: date, n: int) -> date:
    m = d.month - 1 + n
    y, m = d.year + m // 12, m % 12 + 1
    return date(y, m, min(d.day, calendar.monthrange(y, m)[1]))


def _expected(as_of: date) -> list[tuple[int, dict[str, Decimal]]]:
    rows = []
    for page in range(1, 21):
        response, body = bank("/tradeFinance/bankGuarantee/issue/list", customerReference="146020",
                              pageSize=50, pageNum=page)
        assert response.status_code == 200, response.text[:300]
        rows += body.get("moOutTfet6011") or []
        if body.get("hasNext") != "Y":
            break
    out = [(0, {}) for _ in NAMES]
    for g in rows:
        if int(g.get("status") or 0) in LEFT_OUT:
            continue
        expiry = datetime.strptime(g["expiryDate"], "%d/%m/%Y").date()
        i = 0 if expiry < as_of else next((k for k, n in enumerate((6, 12, 24), 1) if expiry < _months(as_of, n)), 4)
        count, sums = out[i]
        sums[g["bgCurrency"]] = sums.get(g["bgCurrency"], Decimal(0)) + Decimal(str(g["bgAmount"]))
        out[i] = (count + 1, sums)
    return out


def test_the_ladder_matches_the_bank():
    for as_of in ("2030-07-01", "2030-08-01"):
        response = api("GET", "/api/ladder", params={"asOf": as_of})
        assert response.status_code == 200, response.text[:300]
        buckets = response.json()["buckets"]
        assert [b["name"] for b in buckets] == NAMES
        for got, (count, sums) in zip(buckets, _expected(date.fromisoformat(as_of))):
            assert got["count"] == count, (as_of, got)
            assert {a["currency"]: Decimal(str(a["amount"])) for a in got["amounts"]} == sums, (as_of, got)


def test_a_bad_date_gets_the_house_error():
    assert_error(api("GET", "/api/ladder", params={"asOf": "01/07/2030"}), 400)
