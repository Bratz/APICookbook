# Customer accounts API

- Stack: Python 3, Flask, requests.
- Run: `python app.py` (port 8000); preview.json starts the same.
- Tests: `pytest` from this folder; the bank is stubbed.
- Layout: app.py starts the server; routes in api/; every bank call in bank.py; tests in tests/.
- Conventions: amounts are exact text, never floats; errors are {"error", "message"} with 400, 404 or 502; the API only reads.
- Plan: SPEC.md (what), DESIGN.md (how), TASKS.md (done).
