<!-- The house's structure rules for every build. Read-only in a run, at /steering/structure.md; a project's own steering/structure.md wins where it differs. -->

# Structure

A script is one file and needs none of this. Every open build uses this layout:

```
app.py            starts the server only: creates the Flask app, registers the routes, serves the page
api/              the routes, one file per resource, each a Flask Blueprint
services/         the business rules, one file per resource, when the build has any
bank.py           every bank call goes through here
store.py          the database, when the build stores data
static/           index.html, app.js, styles.css, when there is a page
web/              in place of static/, only for an Angular page (tech.md): web/src/ the source,
                  web/dist/ the built page app.py serves; web/node_modules is a link, not a folder
tests/            test_app.py: test_r1_..., test_standard_...
conftest.py       at the root, so plain `pytest` imports the app from tests/
openapi.yaml      the API's contract, when the build serves routes
requirements.txt  the packages the app imports, pinned to the versions installed here
SPEC.md  DESIGN.md  TASKS.md  AGENTS.md  preview.json
```

Required: app.py, bank.py, tests/, requirements.txt, and static/ (web/ for an Angular page) when there is a page. api/, store.py and openapi.yaml when the build has routes or data. services/ when it has a business rule. Anything else is your choice; say it in DESIGN.md.

Rules that go with it:
- No HTML inside a Python string. app.py serves the page with `app.send_static_file("index.html")`.
- Three tiers, each talking only to the one below: the page (static/), the application (api/, services/),
  the data (store.py, bank.py).
- A route reads and checks its input, calls one service function, and turns its result or error into JSON.
  A business rule (a flag, a limit, a calculation, a status change) lives in services/, which never imports
  Flask and holds the transaction: a change and its audit row commit together. Test the rules with plain
  unit tests, no test client. A build with no rule keeps its routes thin and has no services/.
- No bank URL outside bank.py, and no SQL outside store.py.
- bank.py turns the bank's field names and formats into the build's own (accountBalance becomes
  available_balance, YYYYMMDD an ISO date, an amount a Decimal), so no bank field name reaches services/
  or the page, and a change in the bank's API touches one file.
- The page computes no business result: flags, totals and counts come from the API, and the page shows them.
- The house style goes at the top of static/styles.css (web/src/styles.css for Angular), unchanged (tech.md).
- The page calls its own API with relative fetch URLs ("/api/...") and no other hosts.
- AGENTS.md says, in a few lines, how to run the app and the tests and where each part lives, for the next run.

A project made before this layout keeps its files where they are. A follow-up moves no file the task does not ask about; DESIGN.md describes the layout the project has.
