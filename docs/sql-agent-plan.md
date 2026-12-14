# The zero-shot text-to-SQL agent: decisions and plan

Status: plan approved 2026-11-29; S0 to S4 built on 2026-11-29 (reports in `docs/sql-agent-reports/`); S5 run twice on 2026-11-29: every target met but one, the evaluator's rejection of broken variants (see `docs/sql-agent-reports/S5.md`) · Decided with the owner in an interview on 2026-11-29 · Source: `agent_runtime/` at commit `3faaf65` (the APICookbook fork of decode, Apache-2.0)

## Intent

Add a **SQL agent** to this repository. A signed-in user asks a business question in plain words. The agent returns one verified PostgreSQL SELECT against the EDL views, runs it, and shows the rows.

- No example question-and-SQL pairs and no fine-tuning. The model learns the data model only from a semantic layer that it gets at question time.
- The agent is a second fork: `agent_runtime/` is copied to `sql_runtime/` and trimmed. Build & run does not change.
- Everything is built and tested on a **made-up sample schema**. No real EDL name goes into this repository or to a model.

## Decisions

| Topic | Decision |
|---|---|
| Stops | One stop: the owner approves this plan. After that S0 to S5 run without a stop. Each milestone's report goes to `docs/sql-agent-reports/S<n>.md`. |
| Commits and push | Commits on `main` after each milestone. **One push, at the end.** |
| Real model runs | Claude, in a manual GitHub Actions workflow with the `ANTHROPIC_API_KEY` secret. Because there is one push, all real model runs happen **after** the push. Before it, every model step is tested with `TestModel` and `FunctionModel`. |
| Spend limit | **$10 in total** for all real model runs. The eval stops and reports when the total reaches it. |
| New packages | `sqlglot` (parse and rebuild PostgreSQL), `psycopg[binary]` (driver), `openpyxl` (read the workbook). Approved 2026-11-29. `jsonschema`, `pyyaml` and the OpenTelemetry API are in the repository already. |
| Sign-in | A users file outside git: name, role, scrypt password hash. A signed session cookie. A small command adds a user. No new package. |
| Model | A setting (`SQL_MODEL`). The writer and the evaluator use the same model with different prompts. |
| Semantic format | Apache Ossie YAML, schema version `0.3.0.dev0` (was `0.2.0.dev0` until 2026-12-14). |
| Database | PostgreSQL. Tests use a throwaway local cluster (`initdb` into a temporary directory); CI uses a `postgres` service container. |
| Deployment | **None in this plan.** The SQL agent runs on a developer machine and in GitHub Actions only. A deployment is a later decision of the owner. |
| Sandbox | Not used. The SQL agents have no file or shell tools. The sandbox code stays in `sql_runtime/`, unused. |

### Decisions that the prompt did not cover

The owner can change each of these at approval.

1. **The Python package in `sql_runtime/` keeps the name `decode`.** A rename changes every import and every kept test for no gain. The two forks never share an environment: each has its own `pyproject.toml`, lock file and CI job.
2. **The checks are a second small package, `sqlcheck`, inside `sql_runtime/src/`.** The validator, the proxy, the evaluator and the evals must import one module. The proxy is in `backend/`, so the module cannot be inside `decode`. `sqlcheck` imports only `sqlglot`. The backend files need `sql_runtime` installed (`pip install -e sql_runtime`).
3. **One process per question.** The prompt says to run the agents in the runner process. decode keeps state per process (ADR 0024, amendment F1), so two questions cannot share a process. The runner starts one `decode run` process per question with `SANDBOX_MODE=none`, and no container. If the start time breaks the 30-second target in S5, this decision is changed then.
4. **The Ossie schema is pinned by commit.** The schema file on Ossie's `main` is `0.3.0.dev0` today. The last commit with `0.2.0.dev0` is `21e849d` of `open-semantic-interchange/OSI`. That file was copied to `sql_runtime/src/sqlcheck/ossie-schema-0.2.0.dev0.json`. On 2026-12-14 it was replaced by `ossie-schema-0.3.0.dev0.json`, from `apache/ossie` at commit `55e6f90`, credited in `sql_runtime/NOTICE`: Ossie said no `0.2.0` release is planned. A store moves an old draft to 0.3 the first time it reads it.
5. **Long-lane results go to a SQLite file per job** under the storage root, with one table. The database user can only read, so it cannot hold result tables. A job's file is deleted after 24 hours.
6. **The SQL proxy and the SQL routes are their own servers.** `backend/main.py` is not edited, so nothing in the public app imports them. Start: `python -m backend.sql_proxy` and `python -m backend.sql_routes`.
7. **The chat page and the BA form are in `backend/sql_static/`**, served only by `backend/sql_routes.py`. `frontend/` goes to Vercel, which is public.
8. **The weekly run of 50 questions is built with its schedule turned off.** A schedule spends money each week outside the $10 limit. The owner turns it on by removing one comment mark.
9. **Masking uses the parsed statement.** The proxy masks each result column whose expression reads a personal data field, also through an alias or a function.
10. **The uncommitted Caddy change stays out.** `deploy/oci/Caddyfile.cookbook` and `setup-oci.yml` have an open edit from before this work. The SQL agent's commits do not include them.

## What stays and what goes

Sizes are `agent_runtime/src/decode` at `3faaf65` (about 660 KB).

| Part | Size | Fate in `sql_runtime/` |
|---|---|---|
| `agent/` (loop, factory, deps, context window) | 65 KB | **Keep.** The factory gets structured output for the writer and the evaluator. |
| `agents/` (catalog) | 37 KB | **Keep the loader.** Remove `build.md`, `plan.md`, `explore.md`, `code-reviewer.md`. Add `sql.md` (the main agent), `sql-writer.md`, `sql-evaluator.md`. |
| `harness/`, `context/`, `runtime/`, `config/`, `entities/`, `memory/` | 173 KB | **Keep.** New settings for the SQL proxy URL, the model, and the version stamp. |
| `tools/agent.py`, `tools/orchestration.py` (subagents) | 36 KB | **Keep.** The evaluator is called as a subagent. The Explore fan-out guards are replaced by one rule: only `sql-writer` and `sql-evaluator` can be called. |
| `tools/askuser.py` | 8 KB | **Keep.** Used for the clarifying question. |
| `tools/registry.py` | 12 KB | **Keep, with a new list**: the five SQL tools, `ask_user`, `agent`. |
| `tools/files.py`, `bash.py`, `exec.py`, `lsp.py`, `sleep.py`, `tasks.py`, `truncate.py` | 80 KB | **Out of the registry.** The files stay only where kept code imports them; a file with no importer left is deleted. |
| `tools/bancs.py`, `tools/approval.py` | 24 KB | **Remove**, with the bank-write approvals. |
| `services/lsp/` | 33 KB | **Remove.** |
| `permissions/` | 21 KB | **Keep, slimmed.** Every SQL tool is read-only; nothing asks. |
| `sandbox/` | 76 KB | **Keep in place, unused** (hard rule of the prompt). |
| `runner.py` | 36 KB | **Keep, trimmed.** Start, events, stop. The preview, terminal and file routes go. |
| `cli.py`, `render.py`, `observability/cost.py` | 36 KB | **Keep.** |
| `tests/` | 1.3 MB | **Keep** the tests of kept modules; delete the rest. |
| `docs/adr/` | — | **Keep** as history; add ADR 0025. |
| `sandbox/` (Dockerfile, host scripts, at the top of the fork) | 28 KB | **Remove.** No sandbox host for the SQL agent. |
| `LICENSE`, `NOTICE` | — | **Keep.** `NOTICE` lists every change. |

## What is new

| Path | Content |
|---|---|
| `sql_runtime/src/sqlcheck/` | Checks 1 to 10 with stable names, the semantic index reader, the Ossie schema file. |
| `sql_runtime/src/decode/semantics/` | The workbook loader, the Ossie writer and validator, the index compiler, the publish rules. |
| `sql_runtime/src/decode/tools/sql.py` | `list_views`, `get_view_semantics`, `get_join_path`, `lookup_codes`, `run_sql`. |
| `sql_runtime/src/decode/agents/builtin/` | `sql.md`, `sql-writer.md`, `sql-evaluator.md`. |
| `sql_runtime/fixtures/sample_schema/` | The made-up schema (DDL, test rows), its workbook and its semantic file. |
| `backend/sql_proxy.py` | The database proxy: per-run token, checks 1 to 7 again, statement rebuilt from the parsed form, scope, masking, both lanes, the daily row cap. |
| `backend/sql_routes.py` | Sign-in, the chat stream, the BA form API, feedback, the long-lane job routes. |
| `backend/sql_eval.py` | The test set runner, the four measure groups, the checks on the evaluation, the report. |
| `backend/sql_static/` | The chat page and the BA form. |
| `tests/test_sql_*.py` | Tests of the three backend files. |
| `.github/workflows/sql-runtime-tests.yml` | Linux unit tests for `sql_runtime/` and the SQL backend tests, with a `postgres` service. |
| `.github/workflows/sql-eval.yml` | The manual eval run (smoke, family, full), and the weekly run with its schedule off. |
| `.gitignore` | `data/`, `semantics/`, `eval/` and `logs/` under the SQL storage root (`sql_data/`). |

## Architecture

```
Browser (signed in) ── POST /sql/ask (SSE) ──▶ sql_routes ──▶ sql runner ── one `decode run` process per question
                                                  │                             │  agent sql  ──▶ subagents sql-writer, sql-evaluator
                                                  │                             │  tools read the compiled index (files, no model)
                                                  │                             ▼
                                                  └── rows to the user ◀── sql_proxy ◀── /r/<token>/codes | /plan | /check | /run
                                                                               │   checks 1-7 again, rebuilt statement, scope, masking, lanes
                                                                               ▼
                                                                          PostgreSQL (one read-only user per bank project)
```

The semantic layer the tools and the proxy read has two parts since 14 December: Ossie for structure and an OKF bundle for house rules and metric concepts, published together. See `sql-rules-layer-plan.md`.

![Two layers, one publish: OKF says what things mean, Ossie says how to compute them](sql-diagrams/okf-ossie-layers.png)

Design points:

1. **The proxy is the boundary.** The agent sends SQL text. The proxy parses it, runs checks 1 to 7, and runs the statement that it rebuilds from the parsed form, never the text it got. The database user can only read, and only the in-scope views.
2. **Rows do not go to the model.** `run_sql` returns status, row count and error text to the model. The proxy keeps the rows under the run's token, and `sql_routes` gives them to the user's browser.
3. **Fail closed.** A proxy error, a timeout, a model error or an empty code lookup ends the question with a message and a failure tag. `run_sql` runs only a statement that has a `pass` verdict for the same text in the same run; the proxy keeps that record, so a prompt cannot skip the evaluator.
4. **Back-translation is two calls.** Call one gets the SQL and the semantics, and states what the SQL returns. Call two gets that statement and the question. The code builds the two prompts; call one's prompt is built from a function that has no question argument.
5. **Tools read the index.** A publish compiles the YAML into view cards, the join graph and the code pairs. The view cards are the same for every question and are marked for prompt caching.
6. **The version stamp** (semantic version, prompt version, model, checker version, test data version) is on every log line and every answer, and is the key of the verified statement cache.

## Milestones

**Plan.** This file and `sql_runtime/docs/adr/0025-sql-agent-fork.md`. *Done when:* the owner approves.

**S0. Fork and trim.** Copy `agent_runtime/` at `3faaf65` to `sql_runtime/`, then apply the table above. Add `sql-runtime-tests.yml`. *Done when:* the kept unit tests pass, and `git diff 3faaf65 -- agent_runtime backend/build_*.py backend/agent_eval.py` is empty. The CI proof comes with the push.

**S1. Semantics and tools.**
- The sample schema: 8 views with code pairs, a system codes view keyed by code id, code value and language, composite keys, three overlapping account views, a default filter, personal data columns, and test rows that separate right from wrong.
- The loader with its four input error reports, the Ossie files, the validator, the index compiler, versions.
- The BA form with its rules: one analyst per view, only confirmed joins published, zero rule errors to publish.
- The five tools, `sqlcheck` with checks 1 to 10, and the proxy with both lanes.
- *Done when:* one script lists views, loads semantics, looks up a code, runs a SELECT through the proxy, and sends a long statement through the queue.

**S2. Writer and static check.** `sql-writer.md`, structured output (the SQL and the views used), the output validator with checks 1 to 7 and retry. *Done when (before the push):* unit tests with `FunctionModel` show a failing statement going back as a retry and a passing one coming out. *Done when (after the push):* ten questions on the sample schema return SQL that passes every static check.

**S3. Evaluator and chat.** `sql-evaluator.md` as a subagent, checks 8 to 12, structured verdicts, one repair then refuse, the clarifying question, sign-in, the chat page with follow-ups, the version stamp, failure tags, the feedback queue, the verified statement cache, OpenTelemetry spans. *Done when (before the push):* unit tests cover pass, fail then repair, second fail, unsure, and each tool failure. *Done when (after the push):* broken SQL is rejected and correct SQL passes on the ten questions, end to end.

**S4. Evals.** The test set of 30 questions and the gold set of 40 pairs on the sample schema; the generator of broken variants and equal rewrites; three runs per question; the four measure groups computed from the event log; the checks on the evaluation; the three gates; the weekly run; the report. *Done when:* one command runs the whole benchmark; before the push it runs with a scripted model.

**Push.** One push of `main`. The cookbook redeploys with the new `backend/sql_*.py` files in its image; no route of the public app uses them. CI runs both forks' tests.

**S5. Go-live gate.** Run the benchmark with the real model in *SQL eval*, inside the $10 limit. *Done when:* `docs/sql-agent-reports/S5.md` gives every measure against its target and lists what still fails and why. Fixes found in S5 need a second push; the owner is asked first.

## Risks

- **The real model is first used after everything is built.** One push means S2 and S3 are proved with scripted models first. The prompts will probably need changes in S5, and those need another push.
- **$10 may not reach the targets.** One full benchmark is 30 questions × 3 runs, each with a writer and three evaluator calls. The eval prints the running total and stops at the limit.
- **A push to `main` redeploys the live cookbook.** The image gets files that it does not use. A failing cookbook test would block the deploy, so the cookbook's tests are run before the push.
- **Two forks drift.** A fix in `agent_runtime/` does not reach `sql_runtime/`. ADR 0025 records the source commit.
- **The sample schema is not the real model.** The targets are met on invented views. The numbers say nothing about a real family until that family has a semantic file and a test set, and a model is approved for it.
