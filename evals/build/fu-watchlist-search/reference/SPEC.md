# Account watchlist

Goal: a watchlist of bank accounts, each with a note, kept in SQLite, with each account's balance from the bank.

R1. POST /api/watchlist with accountReference and note adds an account the bank knows.
Check: adding a stubbed known account answers 201; adding it again answers 409; an account the stubbed bank refuses answers 404.

R2. GET /api/watchlist lists the entries with accountReference, note, availableBalance and currency, and takes limit and offset.
Check: an added account is listed with the stubbed balance; a limit that is not a number gets 400.

R3. PATCH /api/watchlist/<accountReference> with a note changes the note.
Check: the listed note changes; an account not on the list gets 404.

R4. DELETE /api/watchlist/<accountReference> removes the entry.
Check: the account is no longer listed; removing it again gets 404.

R5. A note is 1 to 200 characters; any other note gets 400.
Check: an empty note and a 201-character note each get 400 with the error body.

R6. GET /api/watchlist takes q and lists only the entries whose note contains it, ignoring case; q is 1 to 100 characters, any other gets 400. The answer gives total, the entries that match across all pages.
Check: with notes "Salary" and "rent", q=SAL lists only the first with total 1; with no q total is 2; a 101-character q gets 400.

Standards: API, data.

Out of scope:
- Not built: a page.
- Not built: change history; a note is not money, a promise or a contact with a customer.

Files: app.py, bank.py, test_app.py, preview.json. Data is kept in watchlist.db.
