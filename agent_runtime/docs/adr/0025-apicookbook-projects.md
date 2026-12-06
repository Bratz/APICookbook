# 0025. APICookbook projects: a lasting Workspace per user, with review

**Status:** Accepted (APICookbook `docs/workspaces-plan.md`). Amends ADR-0012 §6 for project runs.
**Date:** 2026-12-06

## Context

Build & run runs used to start from an empty Workspace, or from the files the run before left. Signed-in
Build with Data users want lasting folders that the agent can read for context, as a coding agent reads a
repository. The owner's decisions (interviews of 2026-12) are in APICookbook's `docs/workspaces-plan.md`.

## Decision

1. **A Project is a git repository on the sandbox host**, at
   `RUNNER_WORKSPACES_DIR/<user>/<project>/`. Its `main` is what the user sees. Every change from the page
   is one commit authored by the user. `decode/projects.py` holds the store; the runner serves it at
   `/projects/...`. git runs host-side only, with hooks off, no symlinks and no quoted paths.
2. **A run on a project works on a clone** (`git clone --local --no-hardlinks`) in the run's own
   Workspace. In hardened Docker mode the clone's `.git` is mounted read-only, so the agent can use
   `git log`, `diff` and `blame` but cannot commit.
3. **Hand-back becomes review.** When the run ends, the runner commits the Workspace host-side as
   "Build & run agent" and fetches it into the project as `refs/review/<run>`. Nothing reaches `main`
   until the user accepts files one by one. Accepted runs move to `refs/runs/<run>`, kept 7 days. At most
   one review waits per project, and one run works on a project at a time.
4. **Locked files.** While a run works, the files its `write` and `edit` calls name are locked against
   the user's edits. The step log records each such `path` in its own field so a long argument never
   hides it. Files waiting for review are locked too. Changes the agent makes through `bash` are caught at
   review instead, as a clash with the user's own commits.
5. **Amends ADR-0012 §6: the Workspace's own `AGENTS.md` is injected** after Harness Home memory, under
   the header `# From /workspace/AGENTS.md (this project's notes)`, capped at 20,000 characters and read
   without following a link. Harness memory still comes from Harness Home only. In `none` mode, where the
   Workspace is Harness Home, nothing is added twice.

## Consequences

- Users can lose work only by their own choice (reject, delete); there is no backup yet.
- The runner host's disk now holds user data: 1 GB per user, 25 projects, 2,000 files, 20 MB a file.
- A run that is stopped or times out still leaves its changes for review.
- Renaming or deleting a project is refused while a run works on it, since the run hands back by name.
