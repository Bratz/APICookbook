# Project pipelines (CI) and releases

Decided by the owner, 2026-12-08: no GitHub for project files. Pipelines run with **act**
(nektos/act, MIT) on the sandbox host; a green pipeline gives a **release to download**.
Nothing stays running on the VM.

## Why act

| Tool | Licence | Why not |
|---|---|---|
| act (chosen) | MIT | One 8 MB program, no server. Takes our exact worker settings through `--container-options` and `--network`. |
| Woodpecker CLI | Apache-2.0 | Its Docker settings can't ask for gVisor or drop capabilities. |
| Gitea + act_runner | MIT | A whole git server, database and logins beside the portal; repeats the Projects page. |
| Jenkins | MIT | Java, about 1 GB of memory. |
| Concourse, Drone/Harness | Apache-2.0 | Servers with databases; more than one person's projects need. |
| Forgejo | GPL | Not MIT or Apache. |

## How it works

1. **Pipeline file.** Each project keeps `.ci/pipeline.yml` in the GitHub Actions format. Only
   `run:` steps: a file with `uses:` is refused, so nothing is downloaded. The agent writes it as
   part of a build (a house standard), next to the tests: `python -m compileall -q .` first, so a
   file that does not compile fails the run, then `python -m pytest -q`.
2. **When it runs.** After every accepted review and every save in the Projects editor (each a new
   commit on main), and from a "Run pipeline" button in Projects. One at a time per project (the
   newest commit asked for meanwhile waits and runs next), two at a time on the host, five minutes
   at most.
3. **Where it runs.** The runner starts a pinned act, checked against its checksum, on a copy of
   the commit. act stays on the host; the agent never reaches it or the Docker socket. Every job
   runs in the sandbox image with our worker settings: gVisor, no capabilities, no new privileges,
   and the same memory, CPU and process limits. act binds the copy in (`--bind`): with no
   `actions/checkout` it copies nothing, and until 2026-12-09 every step ran on an empty folder. The
   runner makes the copy readable and writable for the job's user first, and Python's compiled files
   and pytest's cache go to /tmp. **No network**: a pipeline runs after the run that made the change has ended, so there
   is no bank proxy for it; tests use recorded bank answers. No Docker socket
   (`--container-daemon-socket -`), no container settings from the file
   (`--container-options-policy restrict`), `--pull=false` and `--action-offline-mode`. A project
   with an `.actrc` is refused, because act would read its own settings from it.
   The host setup's verify step runs a real pipeline and checks all of this.
4. **Results.** Kept with the commit in the project's `.git`, never as a project file. Projects →
   History shows green or red per commit, each step's outcome, and its log.
5. **Release.** A green pipeline on main packs the project at that commit as
   `<project>-<short commit>.zip` with a `RELEASE.md` (commit, date, test counts). History offers
   it to download. The last three releases are kept. The bank address in a release is the real
   one, as on main.

## Changes this needs (each asked for before it is made)

- agent_runtime: the pipeline runner, results and release storage, and its tests.
- The agent prompt: write `.ci/pipeline.yml` with the build.
- The sandbox host setup workflow: install the pinned act. Deploying it uses `smoke_task=none`.
- frontend/index.html: pipeline status and release downloads in History, the "Run pipeline" button.
