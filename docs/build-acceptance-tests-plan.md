# Build & run: independent acceptance tests: plan

Status: proposed 2026-12-16, nothing built · Builds on the three cards (`docs/build-design-plan.md`), the independent reviewer (`runner.py` `_review`) and the build eval's hidden tests (`evals/build/_hidden/hidden.py`)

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

## Milestones

| | What | Done when |
|---|---|---|
| A1 | Test writer step in `runner.py` (after the build, before the review), its prompt in `projects.py`, the copy-back and `acceptance_edited` in `check.py`; plain runs get `_run_tests` too | a run's answer shows the independent checks; unit tests cover the copy-back |
| A2 | The page block and the fix button (`frontend/index.html`, Build with APIs and Projects) | checked at 1280x800 on the live site |
| B1 | Proxy keeps GET bodies; the runner writes `tests/fixtures/bank/`; tech.md and structure.md updated | a build's fixtures equal the proxy's record |
| C1 | `steering/bank-checks.md` with the owner's first checks; the writer's prompt reads it | the customer review's loan flag fails check 1 |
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
