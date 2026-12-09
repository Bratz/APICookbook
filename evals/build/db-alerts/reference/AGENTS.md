# Balance alerts

- Stack: Python 3, Flask, requests, SQLite (alerts.db).
- Run: `python app.py` (port 8000); preview.json starts the same.
- Tests: `pytest` from this folder; the bank is stubbed and each test gets its own database.
- Layout: app.py starts the server; routes in api/; every bank call in bank.py; data in store.py; tests in tests/.
- Conventions: thresholds are text with at most two decimals, never floats; balances stay exact; errors are {"error", "message"} with 400, 404, 409 or 502.
- Plan: SPEC.md (what), DESIGN.md (how), TASKS.md (done).
