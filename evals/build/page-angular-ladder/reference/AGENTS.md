Run: `python app.py` (port 5000). Tests: `python -m pytest -q` (no network, recorded bank answers).
Rebuild the page: `cd web && ./node_modules/.bin/ng build` (app.py serves web/dist/angular/browser/).
app.py: server, /healthz, log. api/ladder.py: route and bucket rules. bank.py: the only bank calls (GET).
web/src/app/app.ts and app.html: the page; web/src/index.html and web/src/styles.css: shell and house style. tests/test_app.py: tests. openapi.yaml: contract.
