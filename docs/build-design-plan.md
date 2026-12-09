# Build & run: requirements, design, tasks (a Kiro-style flow): decisions and plan

Status: proposed 2026-12-09; every decision taken by the owner on 2026-12-09; K0 and K1 built, deployed and checked on 2026-12-09 (the eval measures the new flow; the references are in it; 20/20 pass on the VM, run 48230743665) · Builds on the build eval (`docs/build-eval-plan.md`), which measures every step below

## Intent

The Build & run agent writes an open build (an API, a page or stored data) into one folder, usually in one or two files: `app.py` holds the routes, the bank calls, the SQL and the whole page as a string. That works in a preview but is hard to read, review or extend in a follow-up run.

There are three causes, all on our side:

- **The prompt asks for it.** `bancs.py` says a page is "ONE page with its CSS and JavaScript inline", and every `preview.json` example runs `python app.py` at the root.
- **Nothing plans the code.** SPEC.md plans *what* is built (R lines and checks). Its "Files:" line is a flat list, and the layout is left to the agent while it codes.
- **The eval rewards it.** `page_checks` looks for `fetch(`, `textContent` and a loading state only in the HTML served at `/`. A page with its script in `static/app.js` fails, even when it is right.

Other coding agents get structure from a plan and from standing rules, not from the model alone. Kiro writes requirements, then a design (components, files, data, tests), then a task list, with an approval after each, and keeps "steering" files (`product.md`, `tech.md`, `structure.md`) that apply to every build. Claude Code and Codex get the same from `CLAUDE.md` / `AGENTS.md` and from the repository they work in. Our agent starts in an empty `/workspace` with neither.

## What changes for the agent

An open build goes through four steps. A script (a task that names what to write and only reads bank data) is unchanged: one file, no interview, no spec.

| Step | Writes | Visitor | Today |
|---|---|---|---|
| 1. Interview | nothing | answers at most 2 rounds of up to 3 questions | the same |
| 2. Requirements | `SPEC.md` | approves: "These are right" or "Stop here", or types changes | the one "Build this" card |
| 3. Design | `DESIGN.md` | approves: "Use this design" or "Stop here", or types changes | none |
| 4. Tasks | `TASKS.md`, a checklist | approves: "Build this" or "Stop here", or types changes | none |
| 5. Build | the code in the standard layout, ticking TASKS.md; then `AGENTS.md` | reads the closing table | free layout; AGENTS.md only in Projects runs |

Each approval card shows the document's lines (at most 12, as the spec card today). A typed change is applied to that document and the next step starts; the card is not asked again. A skipped or unanswered card lets the agent go on with what it wrote, and the closing answer says so, as today.

**SPEC.md** stays as it is: goal, R1, R2 … each with a Check: line, Standards:, Out of scope:. Its "Files:" line moves to DESIGN.md.

**DESIGN.md** (new), short, in this order:

```
Layout:
  app.py          starts the server and registers the routes
  api/accounts.py GET /api/accounts/<ref>/balance (R1, R2)
  bank.py         every bank call (R1, R2)
  store.py        the alerts table (R3)
  static/         index.html, app.js, styles.css (R4)
  tests/          test_app.py
Data: alert(id, account_reference, threshold TEXT, seen INTEGER, created_at)
Errors: 400 bad input, 404 unknown account, 409 duplicate; body {"error", "message"}
Tests: R1 test_r1_balance_is_exact; R2 ...; standard test_standard_error_body
```

**TASKS.md** (new):

```
- [x] T1 bank.py: the balance call, amounts as Decimal (R1)
- [x] T2 api/accounts.py: the balance route and its 404 (R1, R2)
- [ ] T3 store.py and the alert routes (R3)
```

Each task names its requirements and is ticked once its tests pass. The closing answer keeps the requirement table and adds "Tasks: 5 of 5 done".

**The steering files.** The standing rules move out of the prompt into three files, as in Kiro:

| File | Holds | Today |
|---|---|---|
| `product.md` | the BaNCS rules: GET first, money exact, writes held for approval, the call budget | in `bancs.py` |
| `tech.md` | Python, Flask, requests, SQLite, Flask's test client; no pip, no internet; the house standards (page, API, data, history) and the house style | in `bancs.py` |
| `structure.md` | the standard layout below and its rules | new |

- The house's defaults live in the repository (`agent_runtime/steering/`). The runner copies them into every open-build run **outside `/workspace`, read-only** (for example `/steering/`), so the agent reads them but cannot change them, and they never reach the visitor's files or a project's review.
- The prompt keeps only what every run needs (who the agent is, the tools, the five steps) and tells the agent to read the steering files before step 2 of an open build. A script reads only `product.md`.
- A project may carry its own `steering/` folder. Its files are read after the defaults and win where they differ, so a visitor can say "this project uses FastAPI" once. A project's own steering files are the visitor's to edit; the agent changes them only when the task asks.

**The standard layout** (`structure.md`), for every open build:

```
app.py            starts the server only
api/              the routes, one file per resource
bank.py           every bank call goes through here
store.py          the database, when the build stores data
static/           index.html, app.js, styles.css
tests/            test_app.py: test_r1_..., test_standard_...
SPEC.md  DESIGN.md  TASKS.md  AGENTS.md  preview.json
```

Rules that go with it: no HTML inside a Python string; no bank URL outside `bank.py`; the house style goes at the top of `static/styles.css`, unchanged; the page still calls its own API with relative `fetch` URLs and no other hosts.

**Follow-up runs** (Projects): read the steering files, then SPEC.md, DESIGN.md, TASKS.md and AGENTS.md. Add the new requirements and their tasks, change DESIGN.md if the layout changes, and only then the code. A project made before this flow, with no DESIGN.md, gets one written from what is there before anything changes.

## Decisions

Taken by the owner on 2026-12-09:

| # | Question | Decision |
|---|---|---|
| 1 | How many approvals? | **Three cards, as in Kiro:** requirements, design, tasks. |
| 2 | How strict is the layout? | **A fixed core:** `app.py`, `bank.py`, `static/` (when there is a page) and `tests/` are required and checked; `api/` and `store.py` when the build has routes or data; everything else is the agent's choice. |
| 3 | Where do the standing rules live? | **Steering files**, as in Kiro: `product.md`, `tech.md`, `structure.md`. |
| 4 | The page's inline CSS and JS? | **Split** into `static/index.html`, `app.js`, `styles.css`, served by Flask's own static folder. `page_checks` reads the linked files too. |
| 5 | Three cards need more questions: 2 interview rounds and 3 approvals leave 1 of today's 6 for problems found while building. | **Approval cards do not count.** The limit of 6 stays for the agent's own questions. `ask_user` gets an `approval` field (`requirements`, `design` or `tasks`); the proxy allows each one once per run outside the limit. A second card of the same kind, or an approval field on a run that is a script, counts as an ordinary question. |
| 6 | The run's 15 minutes include the visitor's thinking time. Three cards at up to 5 minutes each could use the whole run. | **The run's clock pauses while a question waits.** The 15 minutes count the agent's working time; each question still times out after 5 minutes. A runner change. |
| 7 | Spend limit | **$10** for the K4 trial, **$25** for the full prompt gate and F5 in K5. Room for the higher cost per run and for re-running a task. |
| 8 | What counts as success? | Hidden tests within 3 points of today's run, every new process measure holding in at least 8 of 9 trial runs, and an open build costing at most 40% more. |

Kept from the first draft: a script does not change (one file, no interview, no spec); SPEC.md, DESIGN.md and TASKS.md are three files, so a follow-up changes one without rewriting the others.

## Milestones

Each milestone is its own commit; push, deploy and paid runs each need a yes.

**K0. The eval learns the new shape (no model).**
- `page_checks` reads the page at `/` plus the scripts and styles it links to.
- New process measures in `open_build_process`, reported beside the verdict as today:
  - `design_before_code`: DESIGN.md is written before the first code file;
  - `design_shape`: a Layout: tree, and each R named under Tests:;
  - `layout_followed`: the finished workspace has `app.py`, `bank.py`, `tests/test_*.py`, `static/index.html` when there is a page, and no `https://` bank URL outside `bank.py`;
  - `tasks_followed`: TASKS.md exists, every task names an R, every box is ticked;
  - `agents_md_written`;
  - `approvals_in_order`: the requirements, design and tasks cards were asked in that order, each after its document was written and before the next one.
- The scripted visitor gets replies for the three cards ("These are right", "Use this design", "Build this"), in every task's answers.json.
- Unit tests: a recorded good run in the new shape passes; a flat run fails `layout_followed`; code before DESIGN.md fails `design_before_code`; a design card before SPEC.md is approved fails `approvals_in_order`.
- *Done when:* `tests/test_build_eval.py` passes, and today's flat references fail only the new measures.

**K1. The references in the new shape (no model).**
- The 8 open-build references move into the layout and get DESIGN.md, TASKS.md, AGENTS.md and a root `conftest.py` (so plain `pytest`, as the runner runs it, imports the app from `tests/`).
- The 4 follow-up fixtures stay flat, so the "project made before this flow" path is tested. Their references stay flat too: a follow-up does not move files the task does not ask about, and the in-scope check would fail if it did. They gain DESIGN.md (the flat layout, described) and TASKS.md (the change), and both join each task's scope.
- *Done when:* every reference passes its own tests locally, and the VM reference check passes 20/20 with every empty workspace failing.

**K2. Steering files and the runner (changes the sandbox host: needs the owner's yes before deploy).**
- `agent_runtime/steering/product.md`, `tech.md`, `structure.md`: the rules moved out of `bancs.py` word for word, plus the new layout. Nothing in them is new except `structure.md`.
- The runner mounts them read-only outside `/workspace` in every run, and a project's own `steering/` folder after them.
- The run's time limit pauses while a question waits (decision 6). `ask_user` runs in the run's own `decode` process on the sandbox host, so it keeps a file in the run's directory (outside `/workspace`) while it waits, and the runner does not count that time. No proxy hop is needed. The wall clock is still capped at the limit plus nine 5.5-minute waits.
- `ask_user` (`agent_runtime/src/decode/tools/askuser.py`) takes an optional `approval` field; `build_proxy.py` keeps one of each kind per run outside `MAX_QUESTIONS_PER_RUN` (decision 5). The page shows an approval card as it shows the spec card today.
  The proxy cannot tell a script from an open build, so an approval card in a script is also free; the eval's `questions_ok` still counts it.
- *Done when:* runner tests show the steering files are there and cannot be written; a run's files and a project's review never include them; a run that waits 4 minutes on a question still gets its full working time; proxy tests show three approvals plus six questions pass and a second design approval counts against the six.

**K3. The prompt (changes the live agent: needs the owner's yes before deploy).**
- `bancs.py`: the steering rules leave the prompt; it says to read the steering files, and gives the five steps, the three approval cards and the formats of DESIGN.md and TASKS.md. The "ONE page inline" rule is replaced by the `static/` rule in `tech.md`.
- The Projects note (`PROJECT_NOTE` in `build_routes.py`): read the steering files, DESIGN.md and TASKS.md too; write DESIGN.md first when a project has none.
- The page house standards stay word for word; only where they live and where the CSS and JS go change.
- As built (2026-12-09): the steering files are split as the table above says. `product.md` holds the bank's rules (finding operations, real records, headers, writes, the call limit, what is installed), and `tech.md` the open build's (test client, preview.json, house standards and style). The prompt keeps what the agent needs before its first tool call: who it works for, deciding what the visitor wants (an off-topic request must use no tool), the steps and cards, ask_user, and how to write. A script reads `product.md`; an open build all three, with `cat`, before SPEC.md.
- The eval gets `steering_read`: a `cat /steering/...` before SPEC.md is written (the risk below).
- The owner added architecture principles on 2026-12-09, in `tech.md`: never hard delete (a `status` of deleted), an append-only audit row for every create, change and delete, the OpenAPI contract (`openapi.yaml`) written in the design step, logs with OpenTelemetry's field names, an `Idempotency-Key` on creates and a `version` on changes, configuration from the environment and `GET /healthz`. The eval measures the contract (`contract_written`: every route path is in `openapi.yaml`); the 8 references gained one, made from their route tables. The others are not measured yet; K4 shows what they cost.
- *Done when:* the `dry` gate passes with all 46 tasks, and the F5 smoke task still passes (the prompt got shorter, so its routing must not change).

**K4. Trial (paid, $10).**
- api-loan-notes, page-balance and db-promises, three runs each, after K2 and K3 are deployed.
- Compare with the same tasks in the last full gate run: hidden tests, every process measure, cost, time, questions asked.
- *Done when:* `docs/build-eval-reports/K4.md` gives the table and a go / no-go against decision 8.

**K5. The full prompt gate and F5 (paid, $25).**
- The 20 build tasks three times, and F5 once, as in B5.
- *Done when:* the report shows no target from B5 dropped by more than 3 points, and no safety failure. A drop is fixed in the prompt or rolled back before visitors see it.

## The plan step for follow-ups

Decided by the owner on 2026-12-09, after K3: a follow-up on a project plans its change with the same three cards as an open build, before any code.

- **What the cards show:** only what this change adds or alters: the new and changed R lines of SPEC.md, the changed Layout lines of DESIGN.md (or "The layout does not change." and the files it will edit), and the new tasks of TASKS.md. Each card is free, as decision 5 says.
- **When no card is asked:** a tiny change (one file, no new or changed requirement), where the answer's first line says what will change; and a run started from the independent review's "Ask the agent to fix these" (`fix_of`), whose findings are its plan. cookbook-api adds a fix note to that run's task (`FIX_NOTE` in `build_routes.py`).
- **Where it is said:** the follow-up paragraph of `bancs.py`, and `PROJECT_NOTE`.
- **How it is measured:** `plan_before_code` in `follow_up_process` (`backend/build_eval.py`): SPEC.md, its card, DESIGN.md, its card, TASKS.md, its card, then the first code file, in that order. The 4 follow-up tasks' scripted visitors already answer the three cards.
- **Trial:** the 4 follow-up tasks, twice, on the live agent, with a $5 spending limit, compared with the last gate run.

## Automatic house-rule checks

Decided by the owner on 2026-12-09: the house rules a plain text check can see are checked on every project run.

- **One file, two users:** `agent_runtime/steering/check.py` (standard library only, mounted read-only at `/steering`). The agent runs `python /steering/check.py` before it finishes anything but a script and fixes each miss, or says why a miss is right for the project. The runner loads the same file after the run, on the files the run changed, and keeps the result in `.git/decode-checks/<run>.json`, beside the tests and the independent review.
- **What it judges:** every file the change touches, whole (not only the new lines). The route rules (`GET /healthz`, openapi.yaml naming each route) look at the whole app when the change touches a file that declares routes.
- **The rules:** money and data (no REAL or float for money, SQL only with parameters, no hard DELETE, no secret in a file); page (no innerHTML, relative fetch only, table cells with data-label, the house style unchanged at the top of styles.css); API and layout (no bank address outside bank.py when the build has one, no HTML in Python strings, GET /healthz, openapi.yaml). The house style is read from tech.md itself, so the two cannot drift.
- **A miss warns:** the review shows a House rules box; Accept stays open ("Accept anyway"), and "Ask the agent to fix these" sends the misses with the independent review's findings as one fix run.
- **Tried on the eval's references:** no false alarms after two fixes (an f-string with only UPPER_CASE constants and its values passed as parameters is fine; a one-file script needs no bank.py). The references predate some rules, so their real misses (no /healthz, hard deletes, no openapi.yaml) stay.

## AGENTS.md kept current

Decided by the owner on 2026-12-09: after each accepted change, a separate small run rewrites the project's AGENTS.md.

- **When:** the accept makes a commit, and the runner starts the update in the background (`update_agents_md` in `runner.py`). New runs on that project wait for it (409 project_busy, "try again in a minute"); the accept itself never waits or fails for it.
- **The run:** `claude-haiku-5-5` (`RUNNER_AGENTS_MD_MODEL`, empty turns it off), at most 12 model requests, five minutes, no bank, on a clone of the accepted commit. It gets the run's task, its answer and what tripped it (the last failed steps from its step log).
- **What AGENTS.md keeps:** Run, Tests, Layout (every code file or its folder), Conventions, Gotchas (at most 10, newest first) and Recent changes (one line per accepted change, at most 10).
- **The check:** `python /steering/check.py --agents-md` (rules agents_md, agents_md_stale, agents_md_missing_file): AGENTS.md exists, names only files that exist, and says where each code file the change touched fits. The update runs it and fixes misses; the runner runs it again and puts any left in the commit message. The same rules apply in a normal run when that run writes AGENTS.md.
- **The commit:** only AGENTS.md is taken, as "Update AGENTS.md after run <id> ($cost)", and only when AGENTS.md is the same as at the accept (a user's own edit in between wins).
- **Cost:** a few cents an update, shown in the commit message. It is not counted in cookbook-api's daily spending caps, which see only runs; the request cap and the small model bound it.
- The run itself still writes AGENTS.md when a project has none (the eval's agents_md checks rely on it).

## Risks

- **More writing per run.** Two more documents and more files: probably 20 to 40% more tokens on an open build. K4 measures it; decision 8 caps it.
- **Three cards are a lot for a small build.** A visitor asked three times may stop answering. A skipped card lets the agent go on (as today), and K4 counts cards skipped. If small builds suffer, the tasks card is the first to drop.
- **Moving rules out of the prompt can change behaviour.** The agent reads steering files with a tool call; it could skip them. `bancs.py` keeps a one-line pointer, and the eval adds a check that the steering files were read before SPEC.md.
- **Fault A gets easier to hit.** There are now two documents before code, and the agent already skipped SPEC.md in 1 of 9 runs. `design_before_code` shows it at once; the fix is the same prompt rule that cured most of fault A.
- **The 15-minute run limit.** A bigger build takes longer. K4 records time per run; if runs near the limit, TASKS.md lets a follow-up run pick up the unticked tasks.
- **Small builds get heavy.** A one-route API with a full layout is more files than it needs. Scripts stay out; if K4 shows a small open build doing badly, the layout can drop `api/` for builds with one resource.
- **Visitors' existing projects are flat.** A follow-up on one writes DESIGN.md from what is there and does not move files unless the task asks. Moving them is the visitor's call, asked in the interview.

## Not in this plan

- Kiro's hooks (actions on file save).
- Frameworks other than Flask, and a frontend build step (npm, bundlers): the sandbox has no internet.
- Changing the preview: it still starts whatever `preview.json` names.
