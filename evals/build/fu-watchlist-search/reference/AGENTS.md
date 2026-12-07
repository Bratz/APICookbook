# Account watchlist

- Stack: Flask on port 8000 (python app.py), SQLite in watchlist.db, requests for the bank (bank.py).
- Tests: python -m pytest -q test_app.py. The bank is stubbed with monkeypatch; each test gets its own database.
- Preview: preview.json starts python app.py.
- Layout: app.py holds the routes and the table; bank.py the bank calls, the error body and paging.
- Conventions: amounts stay exact (bank.money); errors use bank.error with {"error", "message"}; SQL takes
  parameters, never formatted values; one test per R line in SPEC.md, named test_rN_...
