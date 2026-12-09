# Account watchlist

- Stack: Python 3, Flask, requests, SQLite (watchlist.db).
- Run: `python app.py` (port 8000); preview.json starts the same.
- Tests: `pytest` from this folder; the bank is stubbed and each test gets its own database.
- Layout: app.py starts the server; routes in api/; every bank call in bank.py; data in store.py; tests in tests/.
- Conventions: balances stay exact, never floats; a note is 1 to 200 characters; errors are {"error", "message"} with 400, 404, 409 or 502.
- Plan: SPEC.md (what), DESIGN.md (how), TASKS.md (done).
