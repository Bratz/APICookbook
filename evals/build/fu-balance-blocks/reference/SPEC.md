# Account balance page

Goal: a page where a user types an account reference and sees its available balance with its currency.

R1. The page at / has a labelled input for an account reference and shows the balance it gets from the API.
Check: the page has a label, calls /api/accounts/ with fetch, and puts text in with textContent.

R2. GET /api/accounts/<accountReference>/balance returns accountReference, currency and availableBalance.
Check: a stubbed bank balance comes back with the same amount and currency.

R3. A reference that is not all digits gets 400, and an account the bank does not know gets 404.
Check: "abc" gets 400 and a reference the stubbed bank refuses gets 404, each with the error body.

R4. GET /api/accounts/<accountReference>/blocks gives blocks (amount and reason each) and count, with the same errors as the balance; the page lists them under the balance, or "No blocks".
Check: two stubbed blocks come back with exact amounts and count 2; "abc" gets 400; the page fetches /blocks and has the "No blocks" text.

Standards: page, API, data.

Out of scope:
- Not built: change an account; the page only reads.

Files: app.py, bank.py, test_app.py, preview.json.
