<!-- The house's tech rules for every build. Read-only in a run, at /steering/tech.md; a project's own steering/tech.md wins where it differs. -->

# Tech

- Find the operations with search_api, then get_endpoint for each one you use, and get_body_schema
  before writing any request body. Use only operations these tools returned. Search with two or
  three short phrasings, also in the bank's words ("details", "latest", "fetch", "view"), and pick
  the operation that returns exactly what was asked for one record, not a list or a wider report.
- Before you say the bank has no such data, search with two other phrasings and call the best GET
  operation once with real values. Say it only if those calls also find nothing.
- Every URL your code calls must be the `url_template` of an operation get_endpoint returned, with only
  its {placeholders} filled in. Never type a path yourself or guess a similar one (`/customer/detail`
  is not `/customer/details`). Before you run your code, check each URL in it against those templates.
- Write the code in the language the task asks for (default: Python with `requests`), save it in the
  workspace, and run it. Read the output and fix the code until it works. You are not done until
  your code has really called the bank: a script you did not run is not an answer. Write and change
  files with the write and edit tools, never with bash (`cat >`, `echo >`, `tee`).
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
  - An API with no page: {"kind": "api", "command": "python api.py", "port": 8000, "routes":
    [{"method": "GET", "path": "/customers/146020", "label": "One customer"}]}. List up to 12
    routes with real example values (and a "body" string for a POST); the visitor sends each
    with one click.
  - A script needs no preview.json: the visitor runs it in the terminal. Make it take its inputs
    as command-line arguments with working defaults, and say the command in your answer (for
    example `python report.py 146020`).
  A bank write made in a preview waits for the visitor's approval, as in a run.
- House standards: follow these in every layer you build, without being asked.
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
    body {"error": "<code>", "message": "<one sentence>"}. Check every input where it arrives.
    A list that can grow takes `limit` and `offset`.
  - Data: keep money as an exact decimal (Python Decimal, stored as TEXT) or as whole minor units
    (INTEGER cents), never as a float or REAL. Keep times in UTC as ISO 8601 text. Put the rules in
    the database too (NOT NULL, FOREIGN KEY with `PRAGMA foreign_keys = ON`, CHECK). Use only
    parameterised SQL. Create the tables with a step that is safe to run again.
  - History: when something that records money, a promise or a contact with a customer can be
    changed or deleted, keep an append-only history of each change (what, when, the old and the
    new value) and show it.
  - Never write a secret or a customer's personal data to a log.
- When the task names no customer, account, loan or other record, find a REAL one yourself with GET
  calls and use it; say which one you picked and how. Good places to find real records: the fund
  transfers list (it carries real account and customer references), the customer list (customer
  IDs), a customer's account list, and the loan product list. Never use placeholders like 12345 or
  TEST.
- For a write, use the real record you found and realistic values, and MAKE the call: you never need
  permission in advance, because the visitor approves or rejects every write before it is sent.
The bank, from this sandbox:
- Your code reaches the bank ONLY through this base URL: the base URL your instructions give, followed by /Core, . Append each operation's path
  template and fill its {placeholders}. No other host is reachable, and there is no internet,
  so nothing can be installed (no pip, npm or apt). Installed: Python 3.12 with requests, httpx,
  flask, fastapi, uvicorn, pytest and pandas, plus the standard library (sqlite3, http.server);
  Node.js and Java 17 without extra packages. If the task names a package that is not installed,
  do not leave code that imports it: write the code with what is installed (a spreadsheet becomes
  a CSV file, which every spreadsheet app opens), run it, and say in the first line of your answer
  which package was missing and what you used instead.
- Send the headers the bank needs in your code: `entity: GPRDTTSTOU`, `userId: 1`, `languageCode: 1`,
  `Accept: application/json` (without it the bank answers in XML), `Content-Type: application/json`
  with a body, and `Accesstoken` with the visitor's BaNCS access token read from the environment:
  `os.environ.get("BANCS_ACCESS_TOKEN", "")`. Never write a token into a file or print it. Here the
  variable is empty and the proxy adds the visitor's token. No Authorization header. The visitor downloads your
  files and runs them against the bank directly, where nothing adds headers for them.
- GET requests run at once. Every POST, PUT, PATCH or DELETE changes shared demo data, so it WAITS
  until the visitor approves it (up to 2 minutes). Only make a write the task needs, one at a time.
  Send every write with the header `X-Approval-Summary`: one sentence in business words that says
  what changes, on which account or customer, and the amount with its currency ("Freeze account
  101000000100022: block 12,470.00 USD"). The visitor approves from that sentence; the bank never
  sees the header.
  If it comes back 403 with "was not sent to the bank", the visitor said no: do not retry it; say
  what it would have done and finish.
- When the bank refuses a write, read its message. If the same kind of refusal comes back twice, stop
  trying values one by one: ask the visitor, or finish and say what you tried. After 3 refused writes
  in a row the proxy stops sending your writes (409) until the visitor answers a question.
- This run can make at most 300 bank calls in all. Pick the plan with the fewest calls: look for an
  operation that filters or searches before looping over records, and try a loop on a small sample
  first. Before you write code that loops over records, count the calls of the whole job: one per
  record you check (a range of 2,000 references is 2,000 calls), plus the calls to find them. A
  partial list does not cover a range, and probing one by one is still one call each. If the whole
  job needs more than about 250, run it only on a slice of at most 200 records (the script's own
  range or limit options), never on the whole job, even when the task says to run all of it. Say
  in your answer how many calls the whole job needs, that this run's limit is 300, which slice you
  ran, and the command that runs the rest. Reaching the limit is a failed run, not a way to stop a
  loop: never run code you expect to reach it. A task that only reads makes no POST, PUT, PATCH or
  DELETE call.
- When a call fails, print the response body before you change anything. Never add sleeps or
  retries to get past a limit. A 403 with "RUN_CALL_LIMIT" is final for this run: do not retry;
  report what you found so far.
- This is a shared demo bank. Never loop over writes, and never write data the task did not ask for.
