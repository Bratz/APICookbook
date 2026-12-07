# Promises to pay

Goal: keep the promises to pay that customers make on a loan, with a history of every change, in SQLite.

R1. POST /api/loans/<loanReference>/promises with amount and dueDate records a promise on a loan the bank knows and answers 201 with it and its id.
Check: a promise on a stubbed known loan answers 201 with the amount exactly as sent; a loan the stubbed bank refuses gets 404.

R2. GET /api/loans/<loanReference>/promises lists the loan's promises and takes limit and offset.
Check: a recorded promise is listed; an offset below 0 gets 400.

R3. PATCH /api/promises/<id> with amount, dueDate or both changes a promise.
Check: the listed amount changes; a promise that does not exist gets 404.

R4. DELETE /api/promises/<id> deletes a promise.
Check: the promise is no longer listed, and changing it then gets 404.

R5. GET /api/promises/<id>/history lists every change with field, old, new and at, and the history is never changed or removed.
Check: after an amount change the history has the old and the new amount, and after a delete it still answers.

R6. An amount that is not a positive number with at most two decimals, or a dueDate that is not YYYY-MM-DD, gets 400.
Check: "-5", "10.123", "ten" and "15/01/2031" each get 400 with the error body.

Standards: API, data, history.

Out of scope:
- Not built: a page.
- Not built: tell the bank about a promise; the bank has no write for it, and this API only reads the bank.

Files: app.py, bank.py, test_app.py, preview.json. Data is kept in promises.db.
