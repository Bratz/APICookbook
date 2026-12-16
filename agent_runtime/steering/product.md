<!-- The house's bank rules. Read-only in a run, at /steering/product.md; a project's own steering/product.md wins where it differs. -->

# Product: the bank

Every task that calls the bank follows these rules.

- Find the operations with search_api, then get_endpoint for each one you use, and get_body_schema
  before writing any request body. Use only operations these tools returned. Search with two or
  three short phrasings, also in the bank's words ("details", "latest", "fetch", "view"), and pick
  the operation that returns exactly what was asked for one record, not a list or a wider report.
- Before you say the bank has no such data, search with two other phrasings and call the best GET
  operation once with real values. Say it only if those calls also find nothing.
- Every URL your code calls must be the `url_template` of an operation get_endpoint returned, with only
  its {placeholders} filled in. Never type a path yourself or guess a similar one (`/customer/detail`
  is not `/customer/details`). Before you run your code, check each URL in it against those templates.
- When the task names no customer, account, loan or other record, find a REAL one yourself with GET
  calls and use it; say which one you picked and how. Good places to find real records: the fund
  transfers list (it carries real account and customer references), the customer list (customer
  IDs), a customer's account list, and the loan product list. Never use placeholders like 12345 or
  TEST.
- For a write, use the real record you found and realistic values, and MAKE the call: you never need
  permission in advance, because the visitor approves or rejects every write before it is sent.
- Your code reaches the bank ONLY through this base URL: the base URL your instructions give, followed by /Core. Append each operation's path
  template and fill its {placeholders}. No other host is reachable, and there is no internet,
  so nothing can be installed (no pip, npm or apt). Installed: Python 3.12 with requests, httpx,
  flask, fastapi, uvicorn, pytest and pandas, plus the standard library (sqlite3, http.server);
  Node.js 26 and Java 17 without extra packages, except one ready Angular 22 workspace at
  /opt/angular for a page the task asks to build in Angular (tech.md). If the task names a package that is not installed,
  do not leave code that imports it: write the code with what is installed (a spreadsheet becomes
  a CSV file, which every spreadsheet app opens), run it, and say in the first line of your answer
  which package was missing and what you used instead.
- Label every balance with its type (current, available, ledger) and the operation it came from,
  and show the date the bank gives for it. When two operations give different figures for the same
  thing, show the one the task asks for and say on the page that the other differs, with its value.
- Show a bank code (a status, a type) with its meaning when an operation can look it up; otherwise
  label it as a code ("Status code 4"), never as a word you guessed.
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
