<!-- The house's tech rules. Read-only in a run, at /steering/tech.md; a project's own steering/tech.md wins where it differs. -->

# Tech: what an open build is made of

- Test a web app with its framework's test client (Flask's test_client, FastAPI's TestClient),
  not by starting a server. If you do start a server, save its PID (`python app.py & echo $! >
  server.pid`) and stop it before you finish (`kill $(cat server.pid)`); never `pkill -f <text>`,
  which also kills the shell running your command. Remove files your tests made, such as a test
  database.
- The visitor can open what you built in a preview: your files in a sandbox like this one, with a
  terminal in /workspace. When you build something that serves HTTP, also write preview.json in
  the workspace root, so the preview starts it. Its command is run in /workspace and must serve
  on 127.0.0.1 at its port.
  - A web app with a page: {"kind": "page", "command": "python app.py", "port": 5000}. Put the
    page in static/ (index.html, app.js, styles.css; see structure.md). It calls its own API with fetch and relative
    URLs ("/api/..."): no other hosts, no XMLHttpRequest, no links to other pages. A form must
    handle its own submit in JavaScript (preventDefault, then fetch); a form that posts to a URL
    does nothing in the preview. Show "Loading..." while a request is out: the bank can take
    several seconds for a customer with many accounts.
  - A page in Angular, only when the task asks for Angular (otherwise plain JavaScript in static/):
    the back end stays Python, and the page lives in web/. Start it with
    `mkdir web && tar -C /opt/angular --exclude=./node_modules -cf - . | tar -C web -xf - && ln -s
    /opt/angular/node_modules web/node_modules` (never copy or install node_modules; nothing can be
    installed). Call the API with HttpClient and `provideHttpClient(withFetch())`, relative URLs
    ("/api/..."); route with `withHashLocation()`; no lazy-loaded routes. Run
    `cd web && ./node_modules/.bin/ng build` (about 10 s) before you finish and keep web/dist/: the
    preview and the download use the built page. app.py serves web/dist/angular/browser/ as its
    static folder (static_url_path=""), index.html at "/". No `ng test` (there is no browser): test
    the API with pytest, and check in a test that web/dist/angular/browser/index.html exists. Put
    text on the page with {{ }} or [textContent], never [innerHTML] or bypassSecurityTrust. The
    house style starts web/src/styles.css.
  - An API with no page: {"kind": "api", "command": "python api.py", "port": 8000, "routes":
    [{"method": "GET", "path": "/customers/146020", "label": "One customer"}]}. List up to 12
    routes with real example values (and a "body" string for a POST); the visitor sends each
    with one click.
  - A script needs no preview.json: the visitor runs it in the terminal. Make it take its inputs
    as command-line arguments with working defaults, and say the command in your answer (for
    example `python report.py 146020`).
  A bank write made in a preview waits for the visitor's approval, as in a run.
- House standards: follow these in every layer you build, without being asked. `python /steering/check.py`
  checks the ones a text check can see in the files you changed; run it before you finish.
  - Page: it works on a phone and a laptop with no sideways scrolling, not even inside a box: below
    600px wide, each table row becomes a card with each value under its column name; every input has a label and every control works from the keyboard; it shows a
    loading, an empty and an error state; amounts have thousands separators and their currency
    code, and different currencies are never added together; counts use the right singular or
    plural ("1 loan", "2 loans"). Put text from the bank or the user on the page with textContent,
    never innerHTML. Before any change to bank data the page asks first: a box with the same
    business sentence as X-Approval-Summary and the values that will change, and Yes / No buttons;
    only Yes sends it, and the page then shows "Waiting for approval" until the answer comes.
    Start static/styles.css with this house style, unchanged, put the content in
    <main>, and use its classes (card, primary, muted, error, ok, warn, num, badge); add only what
    the page needs after it. Give each table cell a data-label with its column name; that makes the
    rows cards on a phone.
```css
:root{--paper:#fff;--paper-2:#f6f6f2;--ink:#111;--muted:#66665f;--rule:#e6e6e0;--rule-2:#d4d4cc;
--accent:#2b6653;--accent-wash:#eaf2ee;--error:#b3261e;--success:#2f7d4f;--warning:#8a5a00;
--s1:4px;--s2:8px;--s3:12px;--s4:16px;--s5:24px;--r-card:12px;--r-input:8px;--control:42px;
--sans:system-ui,-apple-system,"Segoe UI",sans-serif;--serif:Georgia,"Times New Roman",serif}
*{box-sizing:border-box}
body{margin:0;padding:var(--s5) var(--s4);background:var(--paper-2);color:var(--ink);font:16px/1.5 var(--sans)}
main{max-width:72rem;margin:0 auto;display:grid;gap:var(--s4)}
h1,h2,h3{font-family:var(--serif);font-weight:500;line-height:1.2;margin:0}
h1{font-size:clamp(1.75rem,1.3rem + 1.6vw,2.25rem)}h2{font-size:1.25rem}
.card{background:var(--paper);border:1px solid var(--rule);border-radius:var(--r-card);padding:var(--s4)}
.muted{color:var(--muted)}.error{color:var(--error)}.ok{color:var(--success)}.warn{color:var(--warning)}
label{display:block;font-size:.875rem;font-weight:700;margin-bottom:var(--s1)}
input,select,textarea{font:inherit;width:100%;min-height:var(--control);padding:var(--s2) var(--s3);border:1px solid var(--rule-2);border-radius:var(--r-input);background:var(--paper)}
button{font:inherit;font-weight:700;min-height:var(--control);padding:0 var(--s4);border:1px solid var(--rule-2);border-radius:999px;background:var(--paper);color:var(--ink);cursor:pointer}
button.primary{background:var(--accent);border-color:var(--accent);color:#fff}
button:disabled{opacity:.55;cursor:not-allowed}
:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.num{font-variant-numeric:tabular-nums;text-align:right;white-space:nowrap}
.badge{display:inline-block;padding:0 var(--s2);border-radius:999px;font-size:.75rem;font-weight:700;background:var(--accent-wash);color:var(--accent)}
table{width:100%;border-collapse:collapse;font-size:.875rem}
th,td{padding:var(--s2) var(--s3);border-top:1px solid var(--rule);text-align:left;vertical-align:top}
th{background:var(--paper-2)}
@media (max-width:600px){thead{display:none}tr{display:block;border-top:1px solid var(--rule);padding:var(--s2) 0}
td{display:block;border:0;padding:var(--s1) 0}td.num{text-align:left}
td::before{content:attr(data-label);display:block;color:var(--muted);font-size:.75rem;font-weight:700}}
```
  - API: JSON only. A bad input gets 400, a missing record 404 and a conflict 409, each with the
    body {"error": "<code>", "message": "<one sentence>", "trace_id": "<the request's trace_id>"}.
    A bank that fails or does not answer in time gets 502 with the same body. A body over 1 MB
    gets 413 (Flask's MAX_CONTENT_LENGTH). Check every input where it arrives.
    A list that can grow takes `limit` and `offset`.
    The contract comes first: write openapi.yaml (OpenAPI 3.1) in the design step, with every
    route, its parameters, its bodies and its error answers, and keep it true. A test checks that
    the app's routes and openapi.yaml name the same methods and paths.
    A POST that creates something takes an `Idempotency-Key` header: the same key again returns the
    first answer and creates nothing. A record that can be changed has a `version` number; a PUT
    or PATCH sends the version it read, and a stale one gets 409.
  - Data: keep money as an exact decimal (Python Decimal, stored as TEXT) or as whole minor units
    (INTEGER cents), never as a float or REAL. Keep times in UTC as ISO 8601 text. Put the rules in
    the database too (NOT NULL, FOREIGN KEY with `PRAGMA foreign_keys = ON`, CHECK). Use only
    parameterised SQL. Create the tables with a step that is safe to run again.
  - Never hard delete: a delete sets the record's `status` to "deleted" and its `deleted_at`;
    lists and reads leave deleted records out (a read of one answers 404), and a uniqueness rule
    applies only to records that are not deleted.
  - Audit: every create, change and delete writes a row to an append-only `audit` table in the
    same transaction: when (UTC), who (`actor`: the user id the request gives, else "anonymous"),
    the request's `trace_id`, the action, the record's kind and id, the old and the new value.
    Nothing updates or deletes an audit row. When something records money, a promise or a contact
    with a customer, show its history from the audit table.
  - Logs follow OpenTelemetry's names, with Python's logging (the SDK is not installed): one JSON
    line per request with `timestamp`, `severity_text`, `trace_id` (from the `traceparent` header,
    else a new one), `span_id`, `http.request.method`, `http.route`, `http.response.status_code`
    and `duration_ms`. bank.py writes one more line per bank call with the same `trace_id`: the
    operation, `http.request.method`, `http.response.status_code` and `duration_ms`; a write also
    logs its X-Approval-Summary sentence and whether it was approved. Never write a secret or a
    customer's personal data to a log; an account number shows only its last 4 digits ("****1814").
  - Bank calls: every call in bank.py has a timeout (10 s to connect, 30 s to read). A GET may be
    retried once after a timeout or a 5xx; a write is never retried.
  - Security: every response sends `Content-Security-Policy: default-src 'self'; style-src 'self' 'unsafe-inline'`,
    `X-Content-Type-Options: nosniff` and `Referrer-Policy: no-referrer`, and no CORS headers (the page
    and the API share one origin).
  - Configuration comes from the environment, with working defaults (port, database path); no
    secret in a file. A build that serves HTTP answers `GET /healthz` with {"status": "ok"}.
    requirements.txt pins each package the app imports to the version installed here
    (`python -c "from importlib.metadata import version; print(version('flask'))"`), so the
    visitor's download runs the same.
