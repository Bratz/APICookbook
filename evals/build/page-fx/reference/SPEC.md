# Currency converter page

Goal: a page that converts an amount between two currencies at the bank's current rate.

R1. The page at / has labelled inputs for two currencies and an amount, and shows the converted amount it gets from the API.
Check: the page has labels, calls /api/convert with fetch, and puts text in with textContent.

R2. GET /api/convert?from=&to=&amount= returns from, to, amount and converted, with the converted amount the bank gives.
Check: a stubbed bank amount comes back as converted, exactly.

R3. An amount that is not a positive number gets 400, and a currency pair the bank has no rate for gets 404.
Check: "lots" and "-5" get 400 and a pair the stubbed bank refuses gets 404, each with the error body.

Standards: page, API, data.

Out of scope:
- Not built: keep past conversions; nothing is stored.

Files: app.py, bank.py, test_app.py, preview.json.
