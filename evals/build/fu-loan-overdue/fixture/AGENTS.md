# Loan schedule with notes

- Stack: Flask on port 8000 (python app.py), SQLite in notes.db, requests for the bank (bank.py).
- Tests: python -m pytest -q test_app.py. The bank is stubbed with monkeypatch; nothing calls it.
- Preview: preview.json starts python app.py.
- Layout: app.py holds the routes, bank.py the bank calls, the error body and paging.
- Conventions: amounts stay Decimal from the bank to the answer (bank.money); errors use bank.error with
  {"error", "message"}; one test per R line in SPEC.md, named test_rN_...
