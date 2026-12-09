# Currency converter page

- Stack: Python 3, Flask, requests; a plain HTML page with its own script and styles.
- Run: `python app.py` (port 5000), then open /; preview.json starts the same.
- Tests: `pytest` from this folder; the bank is stubbed.
- Layout: app.py starts the server and serves static/index.html at /; routes in api/; every bank call in bank.py; the page in static/; tests in tests/.
- Conventions: the page calls only its own API with relative URLs and puts text in with textContent; amounts stay exact; errors are {"error", "message"}.
- Plan: SPEC.md (what), DESIGN.md (how), TASKS.md (done).
