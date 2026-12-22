# Check tickets: a record for each failed check, kept in the project's git

Status: proposed, 2026-12-22. Nothing built. Follows `docs/build-acceptance-tests-plan.md`.

## The problem

When the independent checks fail, **Fix what the checks found** (`frontend/index.html`, about line 6067)
starts one follow-up run whose task lists every failure. The builder adds them to TASKS.md and fixes them
in that run (`tools/bancs.py`, the follow-up rules). This works: on 8 live builds the button was used 5
times and fixed a real app bug in 4.

What it does not leave is a record:

- No failed check has an id or a status that lasts after the run. The next run's result replaces the last.
- Nothing links a failed check to the commit that fixed it, or to the rerun that confirmed the fix.
- The review is per file, not per failure: you cannot keep the fix for one failure and refuse another.
- A check the builder thinks is wrong ("this check misreads SPEC.md") is said in its answer and then lost.

A bank asks those questions: what failed, who fixed it, which check confirmed it, and who decided a check
was wrong.

## The proposal

Use the git repository every project already has, and write the tickets in the file format of
[Backlog.md](https://github.com/MrLesk/Backlog.md) (MIT; 7.8k stars; v2.0.5 of 21 Dec 2026): one Markdown
file per ticket, with its fields in a front-matter block. We write and read the files ourselves, so we add
no tracker, no service and no dependency. Because the format is Backlog.md's, a person can later run its
board, or an agent its CLI (`backlog task list --json`), on the same files without a conversion.

1. **One ticket file per failed check** under `backlog/tasks/`, written by the runner and committed with the
   run. The files are plain text in the project, so they come with a plain clone, the review copy, the
   visitor's zip and a release, and `git log -p backlog/` is the ticket history.
2. **Commit trailers** link a fix to its tickets. The accepted commit carries one line per ticket it closes,
   written with `git interpret-trailers`:
   ```
   Accept run 3f2a…: services/exposure.py, api/routes.py

   Fixes: CHK-3 test_r3_casa_accounts_listed
   Fixes: CHK-5 test_r5_unknown_customer_404
   Checked-by: acceptance 15/15, run 3f2a…
   ```
   `git log --grep "Fixes: CHK-5"` answers which commit fixed it and when.
3. **Fixed in batches, not one run per ticket.** One fix run takes every open ticket, as today. Failures
   often share a cause (the exposure build's three failures were one type-code filter), and each run costs
   $0.16 to $0.37 to read the project again. The builder's answer gives each ticket an outcome.
4. **The rerun decides,** not the builder. After the fix run the checks run again (they already do); a
   ticket whose check passes becomes Fixed, one that still fails is Open again.

### The files

`backlog/config.yml`, written once by the runner when the first ticket is opened (we never run
`backlog init`, which also writes agent instructions and would clash with our AGENTS.md):

```yaml
project_name: "<project name>"
task_prefix: "chk"
default_status: "Open"
statuses: ["Open", "Fixing", "Fixed", "Won't fix", "Check wrong", "Gone"]
labels: ["acceptance"]
auto_commit: false
```

`backlog/tasks/chk-5 - Unknown-customer-gets-404.md`, one per ticket:

```markdown
---
id: CHK-5
title: Unknown customer gets 404
status: Fixed
created_date: '2026-12-21T10:42:00Z'
updated_date: '2026-12-21T11:03:10Z'
labels: [acceptance, R5]
references:
  - tests/acceptance/test_acceptance.py::test_r5_unknown_customer_404
  - SPEC.md#R5
modified_files:
  - api/routes.py
  - services/customers.py
---

## Description

The independent check test_r5_unknown_customer_404 failed in run 8c1d…:
an unknown customer got 502, not 404.

## Acceptance Criteria

- [x] test_r5_unknown_customer_404 passes against the live bank

## Notes

- 2026-12-21 10:42 · Open · run 8c1d… · checks 13 of 14
- 2026-12-21 10:51 · Fixing · run 9e7a… · builder: "fixed in api/routes.py, services/customers.py"
- 2026-12-21 11:03 · Fixed · run 9e7a… · acceptance rerun 13 of 13
```

- **The key is the check's test name,** in `references`. It is stable across reruns, so the same failure
  finds its ticket again; the `CHK-n` id is only for people and trailers. A check the writer later renames
  opens a new ticket, and the old one goes to Gone.
- **Statuses:**
  - Fixed is set only by a passing rerun.
  - Won't fix and Check wrong are set only by the user on the review screen, with a note and their name.
    Check wrong is where the builder's "this check misreads SPEC.md" goes: it proposes, you decide.
  - A could-not-check result opens no ticket; it is listed as today.
- **`modified_files`** holds the files the builder says the fix touched. It drives the accept rule below.
- **Notes** is the ticket's history, one line per change, newest last. It also keeps the user's note on
  Won't fix and Check wrong.

### Where each step happens

| Step | Where | Change |
|---|---|---|
| Open and close tickets after the checks | `runner.py` `_acceptance`, after `_run_tests` | new `projects.update_tickets(workspace, result, run_id)`: open or reopen a ticket for each failed test, mark Fixed for each that now passes, Gone for one no longer there; write `config.yml` if missing |
| Keep them with the run | `projects.finish_run` | nothing new: the files ride in the run's squashed commit |
| Keep the builder off them | `projects.restore_acceptance`, `steering/check.py` | put `backlog/tasks/chk-*` back as they were before the tests, as for `tests/acceptance/`, and add them to `checks.sha256` so an edit is flagged |
| Fix button | `frontend/index.html` | the task names each open ticket (`CHK-5 test_r5_…: what it found`); "Fix this one" on a single ticket sends only that one |
| The builder's answer | `tools/bancs.py`, follow-up rules | one line per ticket: `CHK-5: fixed in <files>` or `CHK-5: check is wrong, because …`; the runner copies it into the ticket's Notes and `modified_files` |
| Trailers on accept | `projects.py` accept (about line 1254) | for each ticket that went to Fixed in this run and whose files were all accepted, add `Fixes:`; add one `Checked-by:` |
| Review screen | `frontend/index.html`, `projects.review` | tickets beside the diff: id, title, outcome; buttons Won't fix and Check wrong, each asking for a note |
| A run outside a project | the run's files | the ticket files come back in the zip; no history until it is saved as a project |

### Accepting part of a fix

You accept files, as today. A ticket closes on accept only if every file in its `modified_files` was
accepted. Otherwise it stays Fixing and goes back to Open at the next run.

### Limits to keep in mind

- A run returns at most 50 files to the page. Ticket files count. When a project has more than 20 tickets,
  the runner moves Fixed, Won't fix and Gone tickets to `backlog/completed/` (Backlog.md's own folder for
  them) and returns only open ones to the page; all stay in git.
- The runner writes front matter with a small YAML writer for these fields only. If Backlog.md is installed
  later and rewrites a file, the runner must still find the check's test name in `references`; a test
  covers reading a file written by Backlog.md itself.

## Left out on purpose

- **Installing Backlog.md now.** It is a Node tool (`npm i -g backlog.md`); the runner needs only to write
  and read a few Markdown files. Install it when someone wants its board or its CLI; the files are ready.
- **A tracker service** (Gitea, a database table, a ticket page across projects). The repo files and the
  trailers answer every question above. Add one when tickets must be assigned to people across projects.
- **The other git-based trackers**, compared on 2026-12-22 from GitHub's own data:
  - **git-bug** (GPL v3 or later; 10.9k stars; v0.12.0 of 7 Nov 2026). Issues, comments, labels and status
    as git objects, with a CLI, a terminal UI, a web UI over GraphQL, and bridges to GitHub, GitLab, Jira
    and Launchpad. Left out because its licence is outside our MIT/Apache rule (decision 5), its issues do
    not travel with a plain clone or a zip (they need `git bug push` and `pull`), its CLI has no JSON
    output, and its users are its own identities. Worth another look only if a bank wants check failures
    in its Jira or GitLab: the bridge is the one thing the repo files cannot do.
  - **Beads** (MIT; 29.8k stars; v1.4.2 of 21 Dec 2026). Its issues live in a Dolt database synced with
    its own push and pull, not in the repo's files, and `bd init` edits AGENTS.md and installs agent hooks.
  - **Epiq** (MIT; 597 stars; v1.19.4 of 20 Dec 2026). An event log synced through git, built for team
    boards. Not checked in depth.
  - dspinellis/git-issue, git-work and git-ticket (GPL v3), git-native-issue (GPL v2), gitniblet (AGPL):
    licence. grite and hdweiss/git-issue (MIT): no users yet.
- **git notes.** They do not travel with a plain clone or a zip, and the review copy is a plain clone.
- **One run per ticket.** Costs a run each and splits shared causes; "Fix this one" covers the case where
  you want it.
- **Tickets from the reviewer, house check and the build's own tests.** Same files, later: start with the
  independent checks, whose test names are stable.

## Steps

1. **`update_tickets` and its tests** in `projects.py`: write and read the front matter and Notes.
   *Done when:* unit tests cover open, reopen, Fixed by rerun, Gone on rename, could-not-check opening
   nothing, a user's Won't fix surviving a rerun, the move to `backlog/completed/` past 20 tickets, and
   reading a task file written by Backlog.md itself (a fixture taken from its repo).
2. **The runner and the checksum.** `_acceptance` calls it; the ticket files are restored before the tests
   and go into `checks.sha256`. *Done when:* test_runner shows a failing then passing check moving a ticket
   from Open to Fixed, and test_house_check flags an edited ticket.
3. **Trailers on accept.** *Done when:* a test accepts a run with two Fixed tickets and one file refused,
   and `git log` shows exactly the one `Fixes:` line it should.
4. **The builder's answer.** One rule in `tools/bancs.py`. Needs the owner's yes (agent_runtime).
5. **The page:** the fix button's task, "Fix this one", tickets on the review screen. *Done when:* checked
   on the live site at 1280 x 800 against a saved review, with no paid run.
6. **One live trial**, only with a yes and a spend limit of $5: a project build with a known failing check,
   the fix button, accept, then `git log --grep Fixes:` on the project, and `backlog task list --json` run
   once by hand on a copy to show Backlog.md reads our files.

About a day for steps 1 to 5. Steps 1 to 3 change nothing a visitor sees.

## Decisions for the owner

1. The folder: `backlog/` at the project's root (proposed, Backlog.md's default, so its tools find it), or
   under `tests/acceptance/backlog/` so it sits with the checks.
2. Whether Check wrong should also send the check back to the test writer to rewrite, or only record the
   decision.
3. Whether the trailers go on the accepted commit only (proposed) or also on the run's parked commit.
4. Whether a run outside a project should show its tickets on the page, or only in the zip.
5. Whether the MIT/Apache rule also covers tools run on our hosts but never shipped, such as git-bug
   (GPL v3). It matters only if a Jira or GitLab bridge is wanted later.
