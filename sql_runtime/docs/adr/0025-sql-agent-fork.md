# 0025. SQL agent fork: the coding agent becomes a text-to-SQL agent

**Status:** Accepted (approved by the owner on 2026-11-29; the Plan step of `docs/sql-agent-plan.md` in the APICookbook repo)
**Date:** 2026-11-29

## Context

APICookbook adds a zero-shot text-to-SQL agent. A signed-in user asks a business question; the agent
returns one verified PostgreSQL SELECT against the EDL views, runs it and shows the rows. The owner's
decisions (prompt and interview of 2026-11-29) are in `docs/sql-agent-plan.md`. The agent reuses the
loop, the agents catalog, subagents, `ask_user`, the session log and the runner of the Build & run
fork. It does not need that fork's file, shell and LSP tools, its sandbox, or its bank-write approvals.
Build & run must keep working as it does today.

## Decision

1. **Copy, don't share.** `agent_runtime/` is copied into `sql_runtime/` at APICookbook commit
   `3faaf65be1c5644278e83cbee541e6683f4af124` and trimmed. `agent_runtime/` is not changed. `LICENSE`
   is kept and `NOTICE` lists every change.
2. **The package name stays `decode`.** The two forks have separate environments, lock files and CI
   jobs.
3. **Removed:** the agents `build.md`, `plan.md`, `explore.md` and `code-reviewer.md`; the BaNCS tools
   and the bank-write approvals; the LSP service; the worker image and the sandbox host scripts; the
   runner's preview, terminal and file routes.
4. **Out of the registry, code kept only where imported:** the file, shell, sleep and todo tools.
5. **Kept, unused:** `sandbox/`. The SQL agents run with `SANDBOX_MODE=none`, one `decode run`
   process per question, started by the runner with no container.
6. **Added:** the agents `sql.md`, `sql-writer.md` and `sql-evaluator.md`; the tools `list_views`,
   `get_view_semantics`, `get_join_path`, `lookup_codes` and `run_sql`; structured output for the
   writer and the evaluator; the semantic loader and index compiler (`decode/semantics/`); and a
   second package, `sqlcheck`, with checks 1 to 10, which the output validator, the database proxy,
   the evaluator and the evals all import.
7. **New packages:** `sqlglot`, `psycopg[binary]`, `openpyxl`, `jsonschema`.
8. **The Ossie schema is pinned** at version `0.2.0.dev0`: `core-spec/ossie-schema.json` of
   `open-semantic-interchange/OSI` at commit `21e849da3bc207c03e79efa2a0f21b325fe3bf86`.
   Amended 2026-12-14: pinned at `0.3.0.dev0`, `apache/ossie` commit
   `55e6f902c86d84d2a1f01a67b7254a7e0a40ab4c`, because Ossie plans no `0.2.0` release. 0.3 renames
   `custom_extensions` to `nonportable_extensions` with object data; `ossie.upgrade` moves old files.

## Consequences

- A fix in `agent_runtime/` does not reach `sql_runtime/`, and the reverse. Record the source commit
  on every sync.
- The database proxy (`backend/sql_proxy.py`), not a prompt and not this package, is the security
  boundary. This package can be wrong and no statement other than one checked SELECT runs.
- No real EDL name is in this package. The fixtures in `fixtures/sample_schema/` are invented.
- Each milestone that changes this package adds an amendment below.

## Amendment, 2026-11-29 (S0 and S1)

1. `tools/orchestration.py` is deleted too: plan mode has no agent left. `tools/approval.py` is kept,
   because it is the tool approval helper that the kept `bash.py` imports.
2. The `agent` tool is replaced by the helper `run_subagent`. A model cannot start a subagent; the
   pipeline code calls the writer and the evaluator by name.
3. The registry holds the five SQL tools and `ask_user`. `run_sql` returns a status, a row count and
   error text.
4. `fastapi` and `uvicorn` are in the dev group, so this fork's CI tests `backend/sql_*.py`.
5. The proxy and the routes run in one process on two ports, like the Build & run proxy.

## Amendment, 2026-11-29 (S2 and S3)

1. The agents are `sql-writer` (the default), `sql-evaluator` and `sql-question`. The placeholder
   `sql.md` is gone. There is no orchestrating model: `decode/sql_pipeline.py` is the order of the steps.
2. `runtime/headless.py` sends a run that has `SQL_PROXY_URL` through the pipeline. The run's answer
   text is one JSON object with no rows.
3. `run_sql` stays in the registry, and no agent lists it. Only the pipeline asks the proxy to run a
   statement, and only after a pass verdict.
4. The static checks run in an output function on the writer's structured answer. pydantic-ai 2.66
   does not allow a per-run output type together with an agent-level output validator.
5. The factory adds the view cards at the end of the writer's instructions, so they are in the
   cached prefix. `SQL_OTEL=true` turns on pydantic-ai's OpenTelemetry spans.
6. New settings: `SQL_MAX_ROWS`, `SQL_WRITER_MAX_REQUESTS`, `SQL_OTEL`.

## Amendment, 2026-11-29 (three more agents; prompt version 4)

1. `sql-enhancer` replaces `sql-question`: it rewrites every question as one complete question and
   restates a follow-up. It may not add meaning or choose between two readings.
2. `sql-intent` picks the families whose view cards the writer and the evaluator see, when the
   user's scope has more than `SQL_INTENT_MIN_VIEWS` views. The checks still use the whole index.
3. `sql-column-pruner` picks the columns of a wide view that `get_view_semantics` shows. Key, join
   and default filter columns and the partner of a code column are always kept.
4. The compiled index holds what each family is about. Each agent has a setting that turns it off,
   and each falls back to the behaviour before it when its answer cannot be used.

## Amendment, 2026-12-01 (metrics, stage 1; prompt version 6)

1. A view can have **metrics**: an Ossie metric of its dataset, with a name, a description and one
   aggregate expression over the view's own columns (`SUM(TOTAL_BALANCE)`). A metric of two views
   is not possible yet.
2. An analyst's metric is a draft until a publish. A metric with a rule error (not one expression,
   no aggregate, a column the view does not have, a name used twice, no description) is left out
   of the publish. It never holds back its view.
3. The index keeps metrics on their view, so the proxy's role scope applies to them with no change.
4. The writer sees a view's metrics in the view cards and in `get_view_semantics`, names the ones
   it uses in `metrics_used`, and `check_metrics` refuses a statement that names a metric but does
   not hold its expression. The check cannot see a metric that the writer uses and does not name.
5. Both parts that were open here were done later the same day. Analysts add, change and remove
   metrics on the BA form (`PUT` and `DELETE /sql/semantics/views/{view}/metrics/{name}`, with the
   BA role and the lock of the view). A metric's name must be a plain SQL name that is not a
   reserved word, because it becomes a column name of the answer. Answers built from a metric by
   code with no writer are stage 2, in the next amendment.

## Amendment, 2026-12-01 (metrics, stage 2; prompt version 7)

1. When the store has a published metric, one model call (`sql-metric`, no tools) says whether
   metrics of ONE view answer the whole question, with which grouping columns and which filters.
   Code then builds the statement (`checks.metric_statement`): the model writes no SQL on this path.
2. The built statement goes through the static checks, the database checks, the judge and the
   proxy, like a statement of the writer. Nothing is trusted because code built it.
3. The writer answers, from the question, whenever this path does not hold: the agent says no or
   fails, a column does not exist, a filter is on a code column, a value is not a plain number,
   date or text, a check fails, or the judge does not pass the statement. That fallback is not
   counted as a repair.
4. Not built here: a join, a sort, a top-N. A filter on a code column was added on the same day
   (prompt version 8): the agent gives the words of the question, and code takes the code value
   from the code list only when exactly one description, or one code value, equals those words.
   With no such single value the writer answers.
5. `SQL_METRIC_ANSWERS=false` turns the path off. With no published metric it makes no model call.

## Amendment, 2026-12-02 (the metric agent in two calls; prompt version 10)

1. The metric agent's one prompt held every view that has a metric, with all its columns. Every
   question paid for it. With metrics on eleven views it was 77,000 characters against 17,000 with
   two, and the first question after that publish cost 36 cents. The nine new metrics were taken
   off again the same evening.
2. The agent now answers two tasks. PICK sees every view that has metrics with its metrics and no
   column, and names one view or says no. PLAN sees that one view with its columns and answers as
   before. Code builds the statement, as before.
3. A question that no metric fits costs the PICK call only: 1,400 characters on the store in use,
   6,600 with metrics on eleven views. A metric question costs both calls; the PLAN prompt of the
   widest view is 16,600 characters.
4. A PICK that names no view, an unknown view or a view with no metric sends the question to the
   writer, like every other doubt on this path.
5. Measured the same day with the model, locally, each question once: 12 of 12 answers right on two
   stores (three metrics on two views, twelve on eleven). PICK named the right view among eleven,
   and said no on the questions that no metric fits. PICK is 1,700 tokens with two views and 3,900
   with eleven; read from the cache it costs 0.05 cents. Once PICK said yes and PLAN said no, and
   the writer answered.
6. The same run showed where the cost of a first question is: the judge's second call holds the
   cards of all 329 views, 63,000 tokens, and storing them costs 16 cents. The metric prompt with
   eleven views was about 10 cents of the 36-cent question, not all of it.

## Amendment, 2026-12-02 (the evaluator's view cards; prompt version 11)

1. The evaluator's second call held the full card of EVERY view of the user's role. That was a
   decision, not an oversight: the evaluator must be able to say that a view in a family the
   writer never saw fits the question better. At 55 views it cost 3 cents to store. At 329 views
   it is 63,000 tokens and 16 cents, the largest part of a first question's cost.
2. On a store with more views than `SQL_INTENT_MIN_VIEWS`, the evaluator now gets two parts. One
   line for EVERY view, under its family: its name and the start of its "use when" note, cut at
   110 characters. Then the full cards of the families in play: the families of the statement's
   views and the families the intent agent chose. On a smaller store nothing changes.
3. Measured with no model on the store of 329 views: 46,000 characters for the lines against
   164,000 for all full cards, and 1,500 to 18,600 characters for the full cards of one family.
4. What is given up: for a view outside the families in play, the evaluator reads one line of at
   most 110 characters and not the whole note, its other names and its metrics. A better view in
   another family is still visible; the evidence for it is thinner.
5. Measured the same day with the model, locally, on five pairs made for this
   (`sql_data/edl/testset_judge.py`; in four the right view is in another family than the wrong
   one, so the evaluator has it as a line only): 5 of 5 wrong statements stopped, 10 of 10 equal
   rewrites accepted, the same verdict five times out of five. Five pairs cannot show a rare miss.
6. Cost of the second call, measured on three questions: the lines are 20,600 tokens and the full
   cards of the families in play 4,500 to 11,000. With everything in the cache the call costs 0.5
   cents (1.3 before). With the lines in the cache and a set of families not seen in the last
   minutes it costs about 3 cents, which is MORE than before. With nothing in the cache it costs
   about 8 cents by the token counts (16 before). So the change helps questions that come far
   apart, and can cost a little when many different questions come close together.

## Amendment, 2026-12-02 (a tool can end a run; prompt version 12)

1. The first question a person asked on the newly published views ended at the step limit: 44 model
   requests, 69 seconds, 30.5 cents, no answer. The steps, read from the runner's run directory:
   the writer asked "all limits or only active ones", the user answered "Active limits only", and
   the code list of the limit status has no value in the data. The writer searched that list 25
   times with other words and called the question tool twice more. Each tool answered with words
   that said stop, and the writer went on.
2. A tool can now END the run: it raises `tools.Stop` with a message for the user, and the pipeline
   refuses with that message. Two cases raise it:
   - `lookup_codes` when the whole code list of the column is empty, at the first search; and when
     three searches of one column in a run found nothing.
   - `ask_user` when it is called a second time in a run. The proxy counts the calls and answers
     with `stop`; the message tells the user what the agent still wanted to know.
3. The cause under it is in the data and the layer, not in the agent: the layer marks a column as
   coded when the workbook gives it a code pair, and the publish confirmed those joins in bulk. In
   the loaded rows, 59 code pairs on views with rows find their code list, and 111 hold values with
   no code list behind them (the API gives the value and no code id, or the value is in no list).
   A condition by a word on one of the 111 cannot be built. Now it is refused at once with the
   reason; before, it could run to the step limit.
4. Not changed: the page shows the step "Asking you a question" for a call that is refused.

## Amendment, 2026-12-02 (the user's answer reaches the judge; prompt version 13)

1. A user answered the clarifying question with "active". The writer dropped the answer and wrote a
   statement with no status condition, and the judge passed it: the judge compared the statement
   with the first question only, and never saw the answer.
2. The pipeline now keeps the user's answers to the clarifying question of a run
   (`askuser.ANSWERED`) and adds them to the question that the judge compares the statement with:
   "The agent asked the user: ... The user answered: ...". The judge's rules say that a statement
   that does not follow the answer fails, also when it fits the first question.
3. The cache of verified statements keys on the same text. A statement that follows an answer is no
   longer kept for the bare question, where the next user may answer differently.
4. The writer's rule now says to follow the answer, and to stop with the reason when the answer asks
   for a condition it cannot build. Never to leave it out quietly.
5. Not measured with a model when this was written.

## Amendment, 2026-12-02 (amounts by currency; prompt version 14)

1. The owner's rule: amounts in different currencies are never added together. The writer shows and
   groups by the currency column of the amounts, even when the question names no currency; the judge
   fails a statement that adds amounts across currencies; the metric step gives a sum metric the
   currency column, or says no. A count is not an amount.
2. Where the rule lives: in the agents' instructions, because it holds for every view. What is true of
   ONE view is in that view's text, edited as an analyst would (`sql_data/edl/ba_edits.py`, published
   alone by `deploy/oci/sql/publish_edits.py`, mode `edits` of the data model workflow).
3. The first such edit: LIMIT_DETAILS_VIEW. Its available amount is empty in the data; the workbook's
   rule (L.LMT_AMT - L.UTLSD_AMT) is now in the column's meaning, to be used when the column is empty.
   The view has no column for the currency of a limit, so its note says that its amounts must not be
   totalled over limits, and points to LIMIT_AMOUNT_IN_BASE_CURRENCY for a total.
4. Three expected statements of the test sets added amounts with no currency (a12, b16, b18). They now
   group by the currency column too; each still returns rows.

## Amendment, 2026-12-02 (the long lane's results database)

1. The long lane follows Zerodha's DungBeetle pattern: a slow statement becomes a job, its rows go
   into a result table of their own, and the page polls by job id. Until now each result table was a
   SQLite file on the app's disk, and the jobs lived in memory, so a restart lost them.
2. The results database is now the schema `results` of the SQL agent's PostgreSQL, owned by its own
   user `sql_results` (SQL_RESULTS_URL; its password is made on the VM like the others). It holds
   `results.jobs`, one row for each job, and `results.job_<id>`, one table for each finished job:
   `row_no`, then one typed column for each output column; a masked column is text.
3. Security: `sql_results` can write only that schema. The read-only user `edl_reader` gets no right
   on it, and a statement of the agent cannot name it, since every statement is checked against the
   semantic layer.
4. A start of the app reads `results.jobs` back: queued jobs, and jobs that were running, run again;
   finished jobs stay readable until their results expire (24 hours), when the row and the table go.
5. With no SQL_RESULTS_URL the long lane fails closed: the job fails, and nothing is stored elsewhere.
6. Not changed: one process, no broker and no separate worker.
