# Build with APIs: a base kit instead of architecture rules: plan

Status: proposed 2026-12-20, nothing built · Builds on the architecture rules in `agent_runtime/steering/tech.md` (K3), the K4 report (`docs/build-eval-reports/K4.md`) and the acceptance-tests plan (`docs/build-acceptance-tests-plan.md`)

## The problem

`tech.md` tells the agent, in prose, how to write the same plumbing in every open build:

- an append-only `audit` table, written in the same transaction as each create, change and delete;
- soft delete (`status` = "deleted" and `deleted_at`), with deleted records left out of reads;
- an `Idempotency-Key` on a POST that creates, and a `version` number that answers 409 when stale;
- one JSON log line per request with OpenTelemetry names and a `trace_id` from `traceparent`;
- one log line per bank call, the X-Approval-Summary sentence of a write, account numbers masked;
- bank calls with timeouts (10 s connect, 30 s read), a GET retried once, a write never retried;
- three security headers, no CORS, `GET /healthz`, settings from the environment.

So every build reads about 1,300 words of `tech.md`, writes this code again, tests it again, and
fixes its own mistakes in it. K4 measured an open build at 2.8 times the baseline cost (target: at
most 40% more). K4 did not separate the cost of this plumbing from the cost of the cards and design
documents, so how much a kit saves is not known yet; step 5 measures it.

The plumbing is the same in every build, and the agent tests it with tests it wrote itself, which
is the weakness the acceptance-tests plan names.

## The proposal

A small Python kit, written and tested once by us, that every new open build starts with. The agent
writes the routes, the business rules (`services/`) and the page, and calls the kit for the rest.

| File | What it gives the build | Replaces in tech.md |
|---|---|---|
| `kit/web.py` | `create_app()`: a Flask app with the security headers, `/healthz`, the request log with `trace_id` and `span_id`, JSON error answers | Security, the request log, `/healthz` |
| `kit/store.py` | `connect()`, `insert`, `update`, `soft_delete`, `get`, `list_page`: each change writes its audit row in the same transaction; `update` checks `version`; `insert` takes an idempotency key | Audit, soft delete, idempotency, version, parameterised SQL, `PRAGMA foreign_keys` |
| `kit/bank.py` | `call(op, method, path, ...)`: timeouts, one retry for a GET, none for a write, the call log line, the approval-summary log, `mask()` for account numbers | Bank calls, the bank log line |
| `kit/config.py` | settings from the environment with working defaults | Configuration |
| `kit/tests/` | our tests of the kit, run by the build's pytest | the agent's `test_standard_...` tests |

Target size: 300 to 400 lines with its tests. Flask, the standard library and `requests` only: all
installed in the sandbox today.

### Where it lives and how a build gets it

- It lives in `agent_runtime/steering/kit/`. `/steering` is already mounted read-only in every
  worker, so the image and the runner do not change.
- An open build copies it once, at the start of the build step: `cp -r /steering/kit /workspace/kit`.
  The copy is part of the project, so the visitor's download runs on its own (no pip, no network).
- The agent never edits `kit/`. A build that needs something the kit does not do writes it in its
  own module and says so in DESIGN.md.
- Scripts and builds that are not open (one file, no server) do not get the kit: they have no audit,
  no routes and no database.

### What changes in the steering

- `tech.md`: the architecture section (about 450 words) becomes about 80: "use `kit.web.create_app`,
  `kit.store`, `kit.bank`, `kit.config`; read `kit/README.md` for the calls; never change `kit/`".
  The rules that are about the build's own design stay (the contract first, `limit` and `offset`,
  money as Decimal, UTC times, the three tiers).
- `structure.md`: `bank.py` and `store.py` stay as the build's own adapters (field names, the build's
  tables), but they call the kit instead of `requests` and `sqlite3` directly.
- `check.py`: two new rules. `kit_unchanged`: every file under `kit/` matches `/steering/kit/`.
  `kit_used`: app.py builds its app with `create_app`, and no file outside `kit/` opens a database
  connection or calls `requests`.
- The text checks that the kit now makes true by construction (`sql_params`, the audit and log
  checks) stay: they still catch code written beside the kit.

## Left out on purpose

- **A transactional outbox (events).** No build publishes events and nothing reads them. An outbox
  table with no reader is code to maintain for nothing. Add `kit/outbox.py` (an `outbox` table written
  in the same transaction as the change, and a sender loop) the first time a task needs another
  system told about a change.
- **Session management and sign-in.** Builds have no users of their own: the actor comes from the
  request, and sign-in belongs to Build & run. Putting sessions in every generated app adds risk and
  cost for no gain. Add it when a task asks for an app with its own users.
- **Angular, Node and Java builds.** Python and Flask only at first, which is what almost every build
  uses. An Angular page still talks to a Flask API, so it gets the kit through the API.
- **Old projects.** They keep their own code. Only new open builds start with the kit.

## Steps

1. **Write the kit and its tests** in `agent_runtime/steering/kit/`, with a `README.md` of the calls
   (the agent reads this instead of the rules). *Done when:* the kit's tests pass on Linux and Windows
   in `sql-runtime-tests`-style CI, and a hand-written sample build (api-loan-notes) on the kit passes
   the hidden tests (`evals/build/_hidden/hidden.py`).
2. **The check rules** `kit_unchanged` and `kit_used` in `check.py`, with tests. *Done when:* a build
   that edits `kit/` or opens sqlite3 in `api/` gets a miss.
3. **The steering change**: shorten `tech.md`, adjust `structure.md`, add the copy step to the build
   prompt in `tools/bancs.py`. Needs the owner's yes (steering and agent_runtime are owner-only).
4. **The dry gate**: all 46 build eval tasks with the scripted model, no cost. *Done when:* it passes,
   and the routing of the F5 smoke task does not change.
5. **The K5 cost test**: the three K4 tasks (api-loan-notes, db-promises, page-balance), three runs
   each where the limit allows, with a **$10 spend limit**, against K4's numbers. *Go* if the mean cost
   falls by at least 25% and nothing that passed in K4 fails. *No-go* otherwise: then the cards and
   design documents are the main cost, and the next plan looks there.
6. **Deploy** the steering (the sandbox host update, `smoke_task=none`). Needs the owner's yes.

## Decisions for the owner

1. Copy the kit into each project (proposed), or import it read-only from `/steering/kit` (smaller
   projects, but the visitor's download would not run on its own).
2. The go rule of step 5: at least 25% cheaper, or another number.
3. The spend limit of step 5: $10, as K4.
4. Whether `check.py` should fail a build that does not use the kit, or only warn, for the first
   weeks.
