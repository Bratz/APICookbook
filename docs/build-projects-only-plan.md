# Open builds only in projects

Status: decided, 2026-12-22 (the owner's answers are under Decisions). Nothing built. Builds on
`docs/build-check-tickets-plan.md` (steps 1 to 3 built, not yet deployed).

## The problem

An open build (stored data, a page or an API, planned on the three cards) can run in two ways today, and
the plain way gets less protection than the project way. From `_watch` in `agent_runtime/src/decode/runner.py`,
only a project run gets:

- its `tests/acceptance/` put back before the tests: in a plain run the builder's edits there are only flagged;
- the house check by the runner on the files it changed: in a plain run only the agent runs it, on itself;
- the independent review by Opus 5.5: a plain open build gets none;
- git history, so the check tickets have a history and the accepted commit its trailers;
- review file by file, AGENTS.md updates, pipelines and releases.

So the builds that most need these checks can skip all of them. There are also two fix paths (the plain
"Fix what the checks found", and the project's "Ask the agent to fix these") and two follow-up paths (the
chat follow-up in `backend/build_routes.py` `_follow_up`, and a project run). Each pair is code, prompt text
and tests kept twice.

## The proposal

**Every open build runs in a project.** Questions about the API and scripts keep today's quick path, with no
project.

1. **The agent still decides the kind of task** (`tools/bancs.py`, the rules on a script and an open build).
   When it decides a task is an open build and the run is not on a project, it asks one card before the
   requirements card: **Build this in a project**, with two choices:
   - a new project, with a name drawn from the task (for example `overdue-loans`) that you can change;
   - one of your projects, picked from a list.

   Questions and scripts never see this card.
2. **The run restarts in the project.** The short first run ends at the card, and the page at once starts the
   same task as a project run: an empty new project, or an existing one from its main. The first run cost a
   few cents; it planned nothing.
3. **A new project's first build is reviewed like any run:** parked with its tests, independent checks, house
   check and Opus review; you accept all, some or none, file by file.
4. **The Opus review runs on every project run,** first builds included. It is the main check on security and
   the house rules, and costs about $0.30 to $0.60 a run (to be measured in step 8).
5. **One fix path.** On the review screen, one button sends everything found in one fix run: the open check
   tickets, the build's failing tests, the house-check misses and the review's findings. Each check ticket
   also has "Fix this one". The fix run's result is a new review; the checks' rerun closes tickets; accepting
   writes the trailers (`docs/build-check-tickets-plan.md`).
6. **A script that grows up:** when a script's follow-up turns into an open build ("now keep these in a table
   and show a page"), the same card appears, and the script's files become the new project's first commit
   before the build plans its change.
7. **Archive, and the limit stays 25.** An archived project keeps its git history, leaves the list and the
   count of 25, and can be restored at any time. Storage stays 1 GB a user, archived projects included.

### What goes, what stays

| Goes | Stays |
|---|---|
| Plain open builds and their chat follow-ups | Questions about the API, and scripts, as plain runs with their zip |
| The plain "Fix what the checks found" button | The project's fix run, now taking every finding |
| `_follow_up`'s file carry-over, bank-address swap and `tests/acceptance/` exception, for open builds | The same for a script's follow-up |
| The test writer's special case for the follow-up note (`projects.acceptance_task`) | The test writer's brief, which then always sees the project's SPEC.md |
| `docs/build-check-tickets-plan.md` decision 4 (tickets of a run outside a project) | Tickets, always with git history |
| "Save as project" for new open builds | "Save as project" for plain open builds made before the switch |

### Old runs

Plain open builds made before the switch keep their files and zip, and keep "Save as project". A follow-up on
one asks you to save it as a project first; the follow-up then runs in that project.

### The build eval

Each eval task that is an open build runs in a throwaway project under an eval user, deleted after grading, so
the eval measures the path visitors use. The Opus review then runs in the eval too, so a full gate costs more;
step 8 measures by how much. Follow-up tasks already run in fixture projects (`backend/build_eval.py`
`run_task`); questions and scripts stay plain runs.

### Where each change happens

| Change | Where |
|---|---|
| The project card: a new card kind, its choices and its answer | `tools/askuser.py` (a new `approval="project"`), `tools/bancs.py` (when to ask it), the page |
| Ending the first run at the card and starting the project run | `runner.py` (end the run when the card is answered), `backend/build_routes.py` (start a project run with the same task), the page |
| An empty new project | `projects.py` (`create_empty`, beside `create_from` and `create_from_files`), `backend/project_routes.py` |
| A script's files as a new project's first commit | the same route, from the script run's files |
| Archive | `projects.py` (an archived flag kept in the project's `.git`, left out of the list and the count), routes, the page |
| One fix path | the page (one button, "Fix this one" per ticket), `projects.py` (the fix run's task lists the tickets with their ids) |
| No plain open builds | `backend/build_routes.py` (a plain run whose agent asks the project card cannot go on), `tools/bancs.py` |
| Prompts | `tools/bancs.py`: the first-run case becomes "a new project", the follow-up case "a change to a project"; `projects.acceptance_task`: drop the follow-up-note case |
| The eval | `backend/build_eval.py` (open builds in throwaway projects under an eval user) |

## Left out on purpose

- **Asking up front** ("quick script" or "build in a project") before the task is typed. The agent already
  decides the kind of task well, and a wrong choice up front means starting again.
- **Carrying the first run on into a new project.** One code path (restart) for new and existing projects is
  simpler, for a few cents.
- **Deleting idle projects on our own.** Archive keeps the history; nothing is lost without your click.
- **Projects for scripts.** A one-file script that reads the bank needs no review, pipeline or tickets.

## Steps

1. **Empty projects and archive** in `projects.py` and the routes, with tests. *Done when:* tests cover an
   empty project's first run being parked for review, archive and restore, archived projects left out of
   the count of 25 but kept in the 1 GB.
2. **The project card and the restart.** `askuser.py`, the runner and `build_routes.py`, with tests: a plain
   run that asks the card ends; the answer starts a project run with the same task; a script's follow-up
   that asks it brings the script's files as the first commit. *Done when:* the runner and backend tests
   pass with a fake builder.
3. **The prompts** in `tools/bancs.py` and `projects.acceptance_task`. Needs the owner's yes (agent_runtime).
   *Done when:* the dry eval (scripted model, no cost) passes and routes questions and scripts as before.
4. **One fix path** on the page and in the fix run's task, with the check tickets' ids.
5. **No plain open builds**, and the old runs' "Save as project" rule. *Done when:* a plain open build cannot
   reach the build cards without a project, in a test.
6. **The page:** the card, the restart, archive, the one fix button, checked on the live site at 1280 x 800.
7. **The eval** in throwaway projects. *Done when:* the dry eval passes with it.
8. **One live trial**, only with a yes and a spend limit of $5: a new open build through the card, the
   restart, the review, one fix, accept. It measures what the Opus review adds to a first build.

About three days for steps 1 to 7. Deploying the runner and the prompts needs the owner's yes, as always.

## Decisions (the owner, 2026-12-22)

1. **Who decides a project is needed:** the agent, as today; a card then asks for a new or existing project.
2. **Naming:** a name drawn from the task, shown on the card for you to accept or change.
3. **The Opus review:** on every project run, first builds included.
4. **A new project's first build:** reviewed like any run, not put straight onto main.
5. **The fix path:** one fix run for every finding, plus "Fix this one" per check ticket.
6. **The 25-project limit:** stays, with Archive.
7. **A script that grows into an open build:** the same card, and its files become the project's first commit.
8. **The hand-over from the card:** the first run ends and the page restarts the task in the project.
9. **The build eval:** open builds in throwaway projects under an eval user.
10. **Old plain open builds:** keep their files and "Save as project"; a follow-up needs saving first.
