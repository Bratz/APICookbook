# Customer accounts API

- Stack: Flask on port 8000 (python app.py), requests for the bank (bank.py). Nothing is stored.
- Tests: python -m pytest -q test_app.py. The bank is stubbed with monkeypatch; nothing calls it.
- Preview: preview.json starts python app.py.
- Layout: app.py holds the routes; bank.py the bank calls, the error body and paging.
- Conventions: amounts stay Decimal and go out as exact text (bank.money); errors use bank.error with
  {"error", "message"}; one test per R line in SPEC.md, named test_rN_...
