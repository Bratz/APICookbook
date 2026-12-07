# Account balance page

- Stack: Flask on port 5000 (python app.py); the page is the PAGE string in app.py, plain HTML and JavaScript.
- Tests: python -m pytest -q test_app.py. The bank is stubbed with monkeypatch; nothing calls it.
- Preview: preview.json starts python app.py.
- Layout: app.py holds the page and the API; bank.py the bank calls, the error body and amounts.
- Conventions: text reaches the page with textContent, never innerHTML; the page calls its own API with
  relative URLs; amounts stay exact (bank.money); one test per R line in SPEC.md, named test_rN_...
