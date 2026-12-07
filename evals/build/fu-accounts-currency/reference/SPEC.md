# Customer accounts API

Goal: a JSON API that lists a customer's accounts and gives one account's balance, from the bank.

R1. GET /api/customers/<customerId>/accounts returns the customer's accounts with accountReference, currency and availableBalance.
Check: a stubbed bank list of two accounts comes back as two accounts with the same values.

R2. The accounts list takes limit and offset.
Check: limit 1 returns one account; a limit that is not a number gets 400.

R3. GET /api/accounts/<accountReference>/balance returns the account's accountReference, currency and availableBalance.
Check: a stubbed bank balance comes back with the same amount and currency.

R4. A customer ID or account reference that is not all digits gets 400, and an account the bank does not know gets 404.
Check: "12ab" gets 400 and a reference the stubbed bank refuses gets 404, each with the error body.

R5. The accounts list takes currency (three capital letters) and lists only the accounts in it; any other value gets 400. The answer gives totals: per currency, the sum of availableBalance over the matching accounts, across all pages.
Check: a stubbed USD and a stubbed EUR account give totals USD 131199.56 and EUR 6.85; currency=EUR lists one account and only the EUR total; currency=usd gets 400.

Standards: API, data.

Out of scope:
- Not built: create, change or delete an account; this API only reads.
- Not built: a page.

Files: app.py, bank.py, test_app.py, preview.json.
