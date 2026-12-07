# Account blocks API

Goal: a JSON API that lists the blocks on an account, from the bank.

R1. GET /api/accounts/<accountReference>/blocks returns the account's blocks with blockId, amount, currency and status, and the count of all of them as total.
Check: a stubbed bank list of two blocks comes back as two blocks with the same values and total 2.

R2. The blocks list takes limit and offset.
Check: limit 1 returns one block; a limit below 1 gets 400.

R3. An account reference that is not all digits gets 400, and an account the bank does not know gets 404.
Check: "x1" gets 400 and a reference the stubbed bank refuses gets 404, each with the error body.

Standards: API, data.

Out of scope:
- Not built: place, change or cancel a block; this API only reads.
- Not built: a page.

Files: app.py, bank.py, test_app.py, preview.json.
