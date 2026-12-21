# Build & run: independent acceptance tests: plan

Status: proposed 2026-12-16; the test writer, its place among the SDLC agents and part D added 2026-12-20. **A1, A2, C1 and D1 built 2026-12-20 and live; tested on live builds 2026-12-21** (see "As built", "Live results" and "Known gaps" at the end); B1 and E1 not built · Builds on the three cards (`docs/build-design-plan.md`), the independent reviewer (`runner.py` `_review`) and the build eval's hidden tests (`evals/build/_hidden/hidden.py`)

## The problem

Today a build grades its own work. One agent writes SPEC.md, the code, the saved bank answers (`tests/fixtures/`) and the tests. So:

- **Self-grading.** The tests check what the agent believed, against data it wrote itself. A shared mistake passes: wrong code and a wrong test agree.
- **Wrong understanding.** When the spec itself is wrong for a banker, every test written from it passes. The customer review (run of 2026-12-16) flagged five fixed-rate loans as "zero or negative" because the task said "any account"; for a loan a negative balance is the amount owed.
- **Plain runs get no outside check at all.** The runner's test run and the reviewer run only for project runs (`if run.project:` in `_watch`). A run from Build with APIs is judged only by its own answer ("15 tests pass").

The build eval already does this right for its 20 tasks: hidden tests the agent never sees, run after the build against the running app and compared with the live bank. This plan brings that to every open build.

## What changes

Three parts. A and B fix self-grading; C is the only part that catches a wrong understanding (with the visitor reading the requirements card).

### A. A second agent writes the acceptance tests

After the build agent finishes an open build (SPEC.md is in the workspace), the runner starts a **test writer**, like the reviewer today:

- It gets a fresh copy holding only `SPEC.md`, `openapi.yaml`, the task text and the house steering. **No code, no tests, no fixtures**, so it cannot copy the build's mistakes.
- It writes `tests/acceptance/test_acceptance.py`: one test per R line, calling the build's API by the routes in openapi.yaml (Flask test client, as the house tests do), and comparing against the bank (part B).
- Read-only checks only. A route that changes bank data is checked for the request it sends (method, path, `X-Approval-Summary`) through the proxy's held writes, never by approving it.

The runner then copies `tests/acceptance/` into the build's workspace and runs it next to the build's own tests (`_run_tests`, in a worker that can still reach the run's proxy).

**The build agent cannot change these tests.** The runner keeps its own copy and puts it back before every test run; `check.py` reports any edit to `tests/acceptance/` as a miss (`acceptance_edited`).

#### The test writer as its own agent

It is a third agent definition beside `build.md` and `explore.md`: `agents/builtin/test-writer.md`.

| | Build agent | Test writer | Reviewer |
|---|---|---|---|
| Reads | everything in the workspace | the task, the approved requirements card, SPEC.md, openapi.yaml, `/steering` | the change and its tests |
| Never sees | | the code, the build's tests, its fixtures, its answer | |
| Writes | the workspace | `tests/acceptance/` only (the runner copies nothing else back) | nothing: a verdict |
| Bank | GET, and writes held for approval | GET only, through the run's proxy | none |
| Model and limit | the visitor's run | `runner_test_writer_model` (decision 2) and `runner_test_writer_max_requests`, 25 | as today |
| Runs | first | after the build, before the review | last, and sees the acceptance results |

- It starts like the reviewer (`runner.py` `_review`): its own throwaway sandbox, its own summary file, its cost added to the run's, and the reviewers' slots shared, so the 1-CPU sandbox host does not run more workers at once.
- Its prompt says: one test per R line; name the R line in each test's name and message; when a line is unclear, write the test for the banker's reading and say so in the test, never skip it; a check you cannot make is reported as "could not check".
- The reviewer then reads the acceptance results as well as the change, so a failure the build agent explained away still reaches the visitor.

#### Where it sits among the SDLC agents

Today one build agent does requirements, design, tasks, code and its own tests, each card approved by the visitor; the reviewer and the AGENTS.md keeper are the only other agents. This plan adds a second agent only where independence is the point:

- **Tests:** the test writer (this part).
- **Security:** checks in the existing reviewer, not a new agent (part D).
- **Requirements and operations:** no new agent. The visitor approves the requirements card; part C's bank checks challenge it. Operations waits until a build runs somewhere other than Preview.

Each added agent costs model requests (K4: an open build already costs 2.8 times the baseline), so a new one needs the same case: it must see something the build agent cannot.

#### With the base kit

If the base kit (`docs/build-base-kit-plan.md`) is built, the kit's own tests cover the plumbing (audit rows, version checks, headers, bank-call timeouts), so the test writer leaves those out and spends its requests on the R lines and the bank checks.

### B. The live bank is the answer key

- **Acceptance tests ask the bank directly** through the run's proxy (GET only) and compare: the same accounts, the same amounts to the cent, the flagged rows exactly those that meet the rule. That is what `hidden.py` does with `bank()`.
- **Saved bank answers come from the proxy, not the agent.** The proxy already logs every call (`run.calls`); it would also keep each GET's body (up to 200 KB a call). At the end of the run the runner writes them to `tests/fixtures/bank/`, one file per call, and the build's own unit tests read from there. An agent edit to those files is overwritten. tech.md and structure.md say so.

### C. House banking checks, written by a banker

A new steering file, `steering/bank-checks.md`: plain-English checks that hold for any build that shows or changes bank data, owned by the house (the owner), not by the model. The test writer turns each check that applies into a test. A first set:

1. A low-balance or overdraft flag applies to deposit accounts (current, savings), not to loans, unless the task says otherwise.
2. Amounts in different currencies are never added into one total.
3. Every amount shown equals the bank's to the cent, with its currency.
4. When two operations give different figures for the same balance, the page says so.
5. A count on the page ("7 flagged") equals the rows it describes.

The list grows one line at a time, each time a review or a banker finds a gap.

### D. Security checks in the reviewer

The reviewer already reads each change in its own sandbox. Its task (`projects.review_task`) gets a short security list, and each finding is labelled `security`:

1. Every SQL statement is parameterised; no text joined into SQL.
2. No secret, token or full account number in code, logs or answers; account numbers show the last 4 digits.
3. A route that changes data checks who may do it when the task names roles.
4. No HTML built from bank or user text without escaping.
5. No call to any host but the bank proxy.

`check.py` already catches some of these as text (`sql_params`); the reviewer covers what a text check cannot see.

## What the visitor sees

Under the run's closing table, one more block:

```
Independent checks (written without seeing the code): 9 of 11 passed
  ✗ R4 flag: account 101000000111540 (A_Fixed_Rate_Loans, -12,111.00 USD) is flagged; loans are not overdrafts (bank check 1)
  ✗ R6 balance note: the last transaction says 893.82 USD, the page shows 1,000.00 USD with no note (bank check 4)
  [Fix what the checks found]
```

The button starts a follow-up run whose plan is the failed checks, as "Fix what the review found" does in Projects today. A green result is shown as it is; a red one does not block the download or saving, it is a finding.

## Decisions for the owner

1. **Which runs:** every open build (recommended: plain runs are where nothing checks today), or project runs only.
2. **Writer model:** Sonnet 5.5 (cheaper, recommended to start) or Opus 5.5 (as the reviewer).
3. **Red result:** a finding with a fix button (recommended), or the run ends as "needs fixing" and the files cannot be saved until fixed.
4. **Who writes `bank-checks.md`:** the owner (recommended), with the five checks above as a draft.
5. **The test writer reads the requirements card and SPEC.md** (recommended: SPEC.md holds the R lines the tests name), or the requirements card alone (a more independent reading, but tests that cannot name the R lines).
6. **Part D:** add the security list to the reviewer now (recommended: a prompt change, no new agent), or later.

## Milestones

| | What | Done when |
|---|---|---|
| A1 | `agents/builtin/test-writer.md`; the test writer step in `runner.py` (after the build, before the review), its settings, its prompt in `projects.py`, the copy-back and `acceptance_edited` in `check.py`; plain runs get `_run_tests` too | a run's answer shows the independent checks; unit tests cover the copy-back |
| A2 | The page block and the fix button (`frontend/index.html`, Build with APIs and Projects) | checked at 1280x800 on the live site |
| B1 | Proxy keeps GET bodies; the runner writes `tests/fixtures/bank/`; tech.md and structure.md updated | a build's fixtures equal the proxy's record |
| C1 | `steering/bank-checks.md` with the owner's first checks; the writer's prompt reads it | the customer review's loan flag fails check 1 |
| D1 | The security list in `projects.review_task`; findings labelled `security` | a seeded unescaped-HTML bug in a build is reported |
| E1 | Build eval: each task gets a seeded bug in its reference; the independent checks must catch it | the eval reports catches per task |

A1, B1 and C1 touch different files and can be built in that order in one change; A2 is the visible part.

## Cost and time

- One more agent per open build, with no bank calls of its own: about 15–25 model requests. On Sonnet roughly $0.20–0.50 and 1–2 minutes per run; to be measured on the first runs and reported in the build ledger as `acceptance_cost_usd`.
- The daily caps ($10 a user, $30 in all) count it, as they count the reviewer.

## Risks

- **The writer can misread SPEC.md too.** It is a second reading, not the truth. Part C and the requirements card are the guards; a failed check names the R line so the visitor can judge it.
- **The demo bank's data changes** (other visitors write to it), so a live comparison can differ between the build's run and the check. Checks compare within one test (the bank and the app asked in the same minute), never against saved numbers.
- **Flaky bank:** a bank timeout in a check is reported as "could not check", not as a failure.

## Not in this plan

- Running acceptance tests in the project's pipeline (no network there). The pipeline keeps running the build's own tests on the proxy-recorded fixtures.
- Writes approved by the checks: never.
- Checks for languages other than Python.

## As built (2026-12-20)

Built with the recommended answer to each decision: every open build (1), Sonnet 5.5 (2), a finding with a fix button (3), the five checks as a draft for the owner (4), SPEC.md and openapi.yaml (5), part D now (6).

- **The checks' own proxy address.** cookbook-api opens a second, read-only token for each run (`build_proxy.new_run(read_only=True)`, 45 minutes): GETs pass, every write gets 403 at once and is never held or shown. The runner gets it as `check_proxy_url`; the test writer and the acceptance tests use only it, so a check can never put an approval card in front of the visitor. Both tokens end together.
- **The test writer** is a `decode run` like the reviewer: its brief is `projects.acceptance_task`. It runs with `BANCS_ROLE=checks`, which gives it short read-only bank instructions in place of the build agent's and, since 2026-12-21, its own persona (`agents/builtin/checks.md`, no `ask_user`, no subagents) in place of `build.md`.
- **When it runs:** after the build's own tests, for an open build (SPEC.md in the workspace), when there are no checks yet, or when the run changed SPEC.md, openapi.yaml or tests/acceptance/. Otherwise the existing checks run again, for free.
- **The tests** start the app from preview.json and call it over HTTP, as the build eval's hidden tests do, through `steering/bankcheck.py` (copied beside them). The build's own tests run with `--ignore=tests/acceptance`.
- **Protection:** a project run's tests/acceptance/ is put back from its first commit before the tests; check.py's `acceptance_edited` tells the agent while it works.
- **Results:** a plain run's status carries `acceptance`; a project's review carries `acceptance`. Its cost is `acceptance_cost_usd`, included in `cost_usd` and so in the caps.
- **The app is started as Open preview starts it:** from preview.json, without the checks' own settings (BANK_URL, CHECK_WORKSPACE), so an app cannot pass by reading a variable only the checks have. In a live test (2026-12-20) a fix run made an app read BANK_URL; that was harmless there (it pointed at the same checks' proxy) but would hide a real address bug.
- **A headless browser (2026-12-20):** the sandbox image carries Playwright's Chromium headless shell. `bankcheck.open_page()` opens the app's page as the officer does and `seen(page)` returns the text on screen, so a check reads the figures the page really shows. The writer is told a check passes on a bank value on screen or in the app's answer, never on a word alone: a live fix had passed bank check 4 with a fixed sentence the page always showed. `page_text()` stays for what the page's code holds. verify-host.sh proves the browser starts under gVisor with a run's limits.
- **Reading a run's files:** the files API shows them with the run's proxy address swapped for the bank's own (the download copy). In the sandbox the code points at the proxy; do not judge a build's bank address from the shown files.
- **Slow bank:** the deposit build's 11 failures (2026-12-20) were the app's own 30-second, no-wait bank calls timing out under the checks, not a wrong address; the fix run's retries with a wait made 12 of 15 pass.
- **Part D:** the reviewer's brief has the five security checks; a finding can carry `"security": true`, shown as "Must fix, security".
- **The page:** "Independent checks (written without seeing the code): N of M passed", the failed and could-not-check lines, and "Fix what the checks found" (a follow-up run) after a plain run; the same block in a project's review, with its failures in "Ask the agent to fix these".

Not built:
- **B1** (fixtures from the proxy): the build's own tests would need a fixed way to name and find the recorded answers while the run is still going; that needs a decision before code.
- **E1** (seeded bugs in the build eval): a paid eval run; it measures A, C and D once they are deployed.
- **The requirements card** is not given to the writer separately: SPEC.md holds the R lines it names.

## Live results and fixes (2026-12-21)

The fix button worked on every build where a check failed (four): a database lock in a watchlist, customers with no accounts in a teller lookup, CASA accounts dropped by a type-code filter in an exposure page, and an unknown customer answered as "the bank refused" (502) instead of "not found" (404) in an overdue-loans page. Each was a real bug in the app. Builds where every check passed (term deposits, loan collections, account statement) showed no button, as designed.

Fixed along the way:
- **A long run's result** reached the page only through the live stream, which a proxy closed at about 15 minutes. The page now asks the run itself when the stream ends without a result.
- **The checksum file** is `tests/acceptance/checks.sha256`, not a hidden name: the file list skips hidden names, so follow-ups and saved projects lost it. A follow-up also no longer swaps the bank's address inside `tests/acceptance/`, which changed `bankcheck.py` and broke its checksum.
- **The writer's brief:** its curl calls and the test run share the checks' 300 bank calls; start from known records, never loop over the bank's whole list. It also names its 25 turns and 7 minutes, and which parts of product.md apply to tests.
- **What the writer sees:** in a follow-up only "SPEC.md holds the requirements", never the backend's note with the builder's earlier report; and the project's own `steering/*.md`, never its code.

## Known gaps (2026-12-21)

Left on purpose; each waits for a reason to fix it, not another paid test build.
- **Not yet seen live:** the page's recovery after a stream cut (needs a run over 15 minutes), and the checksum in a follow-up that changes no check (should show no "edited" notice). Both are covered by unit tests.
- **Page checks that read the page's code.** The writer still checks some page behaviour with `page_text()` (a label, "Loading", a CSS width) rather than what the officer sees. The brief allows it for what the code holds; it is weaker than `seen(page)`.
- **Amounts with two decimals.** Written checks and `money()` assume two decimal places; a KWD (three) or JPY (none) account would be compared wrongly.
- **Fixes can map errors broadly.** The overdue-loans fix turned every 400 or 404 from the bank's loan list into "not found". Right for that call, which takes only a customer ID, but a check cannot tell a broad mapping from an exact one.
- **A failure the checks cannot cause.** A check can only read, so "the bank failed" (502) cannot be provoked; the writer skips that part. The build's own tests on recorded answers are the only cover.
- **Bank checks the bank's data rarely meets.** Bank check 4 (two operations disagree) and status codes such as dormant or frozen often find no example in the demo bank, so they show as "could not check".
- **Cost.** A build with checks now costs about $2–4.50 (the writer about $0.33 of it; a fix run $0.16–0.32), more than the $0.20–0.50 for the writer this plan expected, because builds themselves grew. The caps count it all.
- **Still not built:** B1 (fixtures from the proxy) and E1 (seeded bugs in the build eval). E1 is the way to measure the checks further without live builds.
