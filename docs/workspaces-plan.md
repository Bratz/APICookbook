# Build & run workspaces: a lasting filesystem per user

Status: plan, not started. Written 2026-12-06.

## Goal

A signed-in BA user has named projects. Each project is a folder that lasts between runs. The
coding agent works inside one project at a time and gathers context from its folders the way
Claude Code does: it globs, greps, reads, and reads the project's `AGENTS.md`. The page shows the
project like Zed: a file tree on the left, Monaco editor tabs in the middle, and the agent on the
right.

## What the owner decided (interview, 2026-12-06)

| Question | Answer |
|---|---|
| Editor | Monaco, the editor inside VS Code, next to a Zed-style file tree. |
| Who gets a lasting filesystem | Signed-in BA users only. Anonymous visitors keep today's one-run workspace. |
| Layout | Several named projects per user. A run sees one project only. |
| What users can do | Edit, upload, rename and delete. Every change is committed, so it can be undone. |
| Sharing | Private: only the owner sees and runs a project. |
| Size | 25 projects and 1 GB per user, 20 MB per file, 20 runs an hour per user. |
| First release | Phases 1 to 4 together: sign-in, projects, runs on a project and the full page. |
| Backup | None for now. The page says so plainly. |
| The agent's changes | Wait for review. The user accepts all, some files, or none. |
| The agent and git | `.git` is visible to the agent read-only, so it can use `git log`, `diff` and `blame`. |
| Terminal | Yes, in a sandbox on a copy of the project. Its changes are not saved back. |
| Editing during a run | Allowed, except files the agent has changed in that run. |
| Spend | $10 a day per user. |
| New project | Only from a finished run: "Save as project" on a run's files. |
| AGENTS.md | The agent drafts it after a project's first run; it reaches `main` only through review. |
| Editor help | Find across the project, "Ask the agent" about a selection, and Python errors as you type. |

## What exists today

- The agent already has Claude Code's way of working: `read`, `glob`, `grep`, `edit`, `write`,
  `bash`, `lsp`, and the `agent` tool that sends read-only Explore helpers through the folders.
- Every run gets a new, empty folder: `/var/lib/decode/runs/<run id>/workspace`
  (`agent_runtime/src/decode/runner.py`, `start`). Folders are deleted after 24 hours.
- A follow-up works only because the backend reads the last run's files and sends them back with
  the new run (`backend/build_routes.py`, `_follow_up`). At most 50 files and 1 MB come back.
- Memory files (`AGENTS.md`, `MEMORY.md`) are read from the run folder, not from `/workspace`,
  so an `AGENTS.md` inside the user's code is never read (`agent/factory.py`, `assemble_memory`).
- Files hold the run's private proxy address while a run is alive. The backend swaps it for the
  real bank address when files are shown or downloaded, and back again for a follow-up.
- The Build with Data sign-in is a signed cookie, `sqlsession`, set by the SQL app with
  `path=/sql` and `SameSite=Strict` (`backend/sql_routes.py`). Build & run lives in cookbook-api
  under `/api/build`, so it never sees that cookie.

## Design

### 1. Who the user is: a build pass

The SQL app gets one new route, `POST /sql/build-pass`. It needs the `sqlsession` cookie and
returns a pass: the user name and an expiry 10 minutes away, signed with HMAC-SHA256 under a new
secret, `BUILD_PASS_SECRET`, that only the SQL app and cookbook-api hold. The page sends the pass
in an `X-Build-Pass` header on every workspace call and gets a new one before it runs out.

- The cookie keeps its narrow path and `SameSite=Strict`. Nothing else learns the session.
- cookbook-api checks the signature and expiry with `hmac.compare_digest`, and takes the user
  name only from the pass, never from a path, body or query.
- No pass, a bad pass or an expired pass gets 401. Anonymous Build & run is unchanged.
- The runner trusts only cookbook-api (it already needs `RUNNER_TOKEN`). The backend passes it the
  user and project as fields; the runner checks both names again.

### 2. Where the files live

On the sandbox host: `/var/lib/decode/workspaces/<user>/<project>/`.

- A user name or project name is `[a-z0-9][a-z0-9-]{0,39}`. Anything else is 400. The runner
  builds the folder from the two names and checks that the result is under the workspaces root.
- A file path from the page is relative. It is resolved with the same rules as the file tools
  (`tools/files.py`, `_resolve_logical`): no `..` out of the project, no absolute paths, no
  symlinks followed out, no names starting with `.git`.
- Limits: 25 projects per user, 1 GB per user, 20 MB per file, 2,000 files per project. A write
  past a limit gets 413 with the error shape below. Before phase 2 ships, check the sandbox host's
  free disk; at 1 GB a user, it bounds how many users can sign up. A run that leaves the user over
  the limit is still kept for review, but accepting it is refused until there is room.
- There is no backup. The project page says "Files are not backed up yet. Download a zip to keep
  a copy." Deleting a project asks for its name to be typed.
- Each project is a git repository. git runs on the host, not in the sandbox.

### 2a. Starting a project

A project starts only from a finished run. A signed-in BA user runs a task as today; when it
finishes, the run's file panel shows "Save as project". The user names the project, and the
runner copies the run's files into a new project folder (bank address restored, `.gitignore`
added) as its first commit, `Saved from run <run id>`. The run's task and `SPEC.md` come with it.
There is no empty project, zip upload or git clone at creation; files can still be uploaded into
a project afterwards.

### 2b. AGENTS.md

- A new project has no `AGENTS.md`. Its first run on the project ends by drafting one: the
  stack, how to run the tests and the preview, the folder layout, and the conventions the code
  follows. It is part of that run's review, so it reaches `main` only if the user accepts it.
- After that the agent reads it at the start of every run and does not change it unless the task
  asks. The user can edit it like any file.

### 3. History: git, host-side

- The project's `main` branch is what the user sees and edits. Every save, upload, rename or
  delete from the page is its own commit on `main`, authored by the user.
- The agent never commits to `main`. A run's changes land on their own ref,
  `refs/runs/<run id>`, and wait for review (section 4).
- The page shows the history. The user can view any commit's diff, restore one file to an earlier
  commit, or undo an accepted run (`git revert`). Nothing rewrites history.
- `.gitignore` in a new project leaves out `__pycache__`, `.venv`, `node_modules` and `*.db`.

### 4. A run on a project

- **A copy per run.** The backend sends the runner `user`, `project` and the task. The runner
  makes a local clone of the project's `main` (`git clone --local`, which shares the objects and
  costs little disk) in the run folder, and mounts it as `/workspace`. The project itself is never
  mounted, so the user can go on editing it. The sandbox sees that one clone and nothing else.
  The Docker hardening (gVisor, no capabilities, read-only root, network to the proxy only) does
  not change.
- **Git for context.** The clone's `.git` is mounted read-only over `/workspace/.git`. The agent
  can run `git log`, `git diff` and `git blame` like Claude Code, but cannot commit, change a ref
  or touch the project's history. (git skips its index refresh when it cannot write; `status` and
  `diff` still work.)
- **One run at a time per project**, and none while a run waits for review: a second start gets
  409 `project_busy` or `review_pending`.
- **Bank address.** At rest, files hold the real bank address, as the page shows them. In the
  clone, the runner swaps it for the run's proxy address before the run and back after it. The
  project's own files are never rewritten.
- **After the run.** The runner, on the host, commits the clone's changes as `Run <run id>: <first
  line of the task>`, author `Build & run agent`, and fetches that commit into the project as
  `refs/runs/<run id>`. Then the clone is deleted.
- **Review.** The page shows the run's diff against the `main` it started from, file by file. The
  user accepts all files, some files, or none:
  - Accepted files are copied from the run's commit onto `main` as one commit by the user:
    `Accept run <run id>: <files>`. A deleted file is deleted.
  - If the user also changed an accepted file on `main` during the run, that file shows both
    versions and the user picks one, or edits the result, before it is accepted.
  - Rejected files are dropped. The ref is kept 7 days, so a rejected run can still be opened,
    then deleted.
- **Editing during a run.** The runner reports each file the agent writes or edits (it already
  sends these events). The backend refuses a save, rename or delete of those paths with 409
  `agent_editing` until the review ends. Every other file can be edited.
- **Context.** The run's harness home stays the run folder (sessions, logs), but memory is read
  from `/workspace/AGENTS.md`, plus an `AGENTS.md` in a sub-folder the agent works in. The first
  message names the project and says the git history is there to read. `_follow_up` and its file
  round trip are not used for projects.
- The prompt adds one line: in a project, start with `glob` and `grep` to find what exists,
  read `AGENTS.md`, and change the code that is there rather than writing it again.
- The interview and spec still apply. `SPEC.md` stays in the project, so the next run reads it.

### 5. The preview and the terminal

- The preview copies the project (or a run waiting for review) into a preview folder, as it does
  today, so an app that writes its own SQLite file does not change the project.
- The terminal is today's preview terminal, opened on such a copy: the user can run tests and
  scripts in the same sandbox. Its changes are not saved back, and the page says so. It ends with
  the preview, after 10 minutes.

### 6. The page: Zed-style

A new "Projects" view in Build & run, shown only to a signed-in BA user.

- **Left: file tree.** Folders open and close, with file icons and a filter box. A right-click menu
  and buttons give new file, new folder, rename and delete (delete asks first). Files can be
  dropped onto the tree to upload them. Files the agent is changing, or that wait for review,
  carry a mark and a lock.
- **Middle: Monaco tabs.** Syntax colours, find, and a dot on unsaved tabs. Ctrl+S saves (one
  commit). Large or binary files show their size and a download button, not their contents. A
  locked file opens read-only with a line saying the agent is changing it.
- **Review.** When a run ends, a "Review changes" bar lists its files with added and removed
  line counts. Each file opens in Monaco's side-by-side diff, with Accept and Reject per file and
  Accept all / Reject all for the run. A file the user also changed shows both versions to choose
  from.
- **Right: the agent.** Today's run panel: task box, questions, spec card, approvals, cost. While
  a run is going, the agent's changed files appear in the tree as they are written.
- **Bottom: terminal.** Opens on a copy of the project; a line says its changes are not saved.
- **Find across the project** (Ctrl+Shift+F), like Zed's project search: plain text or a regular
  expression, matching lines grouped by file; a click opens the file at the line. The runner
  runs it with grep over the project, at most 500 matches.
- **Ask the agent about a selection.** Select code, then right-click "Ask about this" or "Change
  this". It fills the agent's task box with the file, the line range and the selected code, and
  the user adds a sentence. "Ask" is a question run (no code changes); "Change" is a normal run,
  ending in review.
- **Python errors as you type.** About a second after the user stops typing in a `.py` file, the
  page sends that file's text to the runner, which runs `ty check` on a copy of the project with
  that file swapped in, in a sandbox with no network, and returns the errors. Monaco shows them as
  squiggles and in a problems list. (Ceiling: one short sandbox per check, about 1 to 2 seconds.
  If that feels slow, keep one `ty server` per open project instead, the same language server the
  agent's `lsp` tool uses.)
- **Top: project picker** (new, rename, delete with a typed confirmation), history, download zip,
  and the line "Files are not backed up yet."
- Monaco loads from jsDelivr, version pinned with a Subresource Integrity hash. File content goes
  into Monaco models, and names go in with `textContent`, never `innerHTML`.
- On a phone the three panels become tabs: Files, Editor, Agent.

### 7. API

All under `/api/build/projects`, all need `X-Build-Pass`, JSON only, errors as
`{"error": "<code>", "message": "<one sentence>"}` with 400, 401, 404, 409, 413 and 429.
The pass comes from `POST /sql/build-pass` on the SQL app, which needs the BA sign-in.

| Method and path | What it does |
|---|---|
| `GET /whoami` | The signed-in BA user the pass names |
| `GET /` · `PATCH /{p}` · `DELETE /{p}` | List, rename and delete projects |
| `POST /` | Save a finished run as a new project: `{"name": "...", "run": "<run id>"}`, with the run's `X-Run-Key` |
| `GET /{p}/tree` | The files, which ones the agent holds (`locked`) and any run waiting for review |
| `GET /{p}/file?path=` · `PUT /{p}/file?path=` · `DELETE /{p}/file?path=` | Read, save and delete one file |
| `POST /{p}/folder` | Make a folder |
| `POST /{p}/move` | Rename or move a file or folder |
| `POST /{p}/upload` | Upload files as JSON: `{"files": [{"path", "content_b64"}]}`, limits above |
| `GET /{p}/search?q=&regex=` | Find across the project, at most 500 matches |
| `POST /{p}/check` | Python errors for one file: `{"path": "...", "content": "..."}` |
| `GET /{p}/history?limit=&offset=` · `GET /{p}/diff?commit=` | History and one commit's diff |
| `POST /{p}/restore` | Restore one file, or undo an accepted run |
| `GET /{p}/zip` | Download the project |
| `POST /{p}/runs` | Start a run on the project (then today's run routes) |
| `GET /{p}/review?run=` | The run's changed files, line counts, and any clash with `main` |
| `GET /{p}/review-diff?run=&path=` | One file: the version before and the agent's |
| `POST /{p}/review` | Accept or reject: `{"run", "accept": [paths], "resolved": {path: content}}`; the rest is rejected |
| `POST /{p}/preview` | A preview and terminal on a copy of `main`, or of a run with `{"run": "<id>"}` |

cookbook-api checks the pass and forwards to new runner routes. The runner does the file work, as
it is the only machine that holds the folders.

### 8. Limits for BA users

AgentGuard counts runs per IP today (3 an hour, $5 a day, $50 a month). Signed-in users are
counted per user instead: 20 runs an hour and $10 a day each. The monthly total for everyone,
$50 today, has to rise to match, or one busy user can use it up in five days. `POST /check`
and `/search` cost no model tokens and are limited per user to 60 a minute.

## Phases

Each phase ends with its tests passing. Anything that deploys, adds a secret or touches the
sandbox host waits for the owner's yes.

1. **Build pass.** The SQL app route, the check in cookbook-api, tests for good, bad, expired and
   missing passes. Needs `BUILD_PASS_SECRET` set on both apps.
2. **Project folders and file routes on the runner and backend.** Save a run as a project,
   names, paths, limits, git commits, history, restore, find across the project, Python checks. Tests include `..`, absolute paths, symlinks, another user's
   project, the limits, and a commit per change.
3. **Runs on a project, and review.** The clone, the read-only `.git`, the busy and review locks,
   the bank address swap in the clone, the run commit and its ref, the per-file locks during a
   run, accept all, some or none, the clash with a user's edit, memory from `/workspace`, the
   first run's AGENTS.md draft. Tests
   use a fake model; one live run on a test project checks it end to end, including a review.
4. **The page.** Save as project, project picker, tree, Monaco tabs, review diffs, upload, locks,
   terminal, project search, "Ask the agent" on a selection, Python squiggles, phone layout. Checked in the browser on the live address.

Phases 1 to 4 ship together as the first release; they are built and tested in this order.

5. **Later, if wanted: Gitea (MIT).** Push each project to Gitea with a bot token from the host,
   for a richer browser, pull requests, sharing between users and an off-host copy.

## Open points for the owner

- The sandbox host's free disk, checked before phase 2 ships: at 1 GB a user it sets how many
  BA users can have projects.
- The new monthly total for all users, now that each user may spend $10 a day.
- No backup: if the sandbox host's disk is lost, every project is lost. Gitea (phase 5) or a
  nightly copy can be added later without changing anything above.
