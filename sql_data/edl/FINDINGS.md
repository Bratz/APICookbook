# Local test on the real EDL workbook and DDL (2026-11-29)

This file is in `sql_data/`, which git ignores. It holds real names. Do not copy it into the repository.

## What is here

| Path | Content |
|---|---|
| `workbook.xlsx`, `edl_schema.sql` | Copies of the two files from Downloads |
| `edl_schema.local.sql` | The DDL with one type corrected, so that PostgreSQL accepts it |
| `store/semantics/draft/*.yaml` | 26 Ossie drafts, one for each family, written by the loader with no model |
| `load-issues.json` | Every input error that the loader reported (182) |
| `pg/` | A separate local PostgreSQL cluster on port 54330 with schema `edl`: 346 tables, no rows |

## What the loader read

- 26 families, 346 views, 9,555 attributes (9,628 rows in the dictionary, less 73 repeated ones).
- 258 joins from the Relationships sheet (541 rows, grouped by child view and parent view).
- 1,034 joins from `_VAL` and `_CODE` pairs to `SYSTEM_CODES_VIEW` (key: `CODE_ID`, `CODE_VAL`, `LNG_CODE`).
- Every draft is valid against the Ossie schema 0.2.0.dev0.

## Input errors in the workbook

| Kind | Count | Example |
|---|---|---|
| The same attribute twice in one view | 73, in 7 views | `ACCOUNT_BENEFICIARY_DTLS_VIEW.PARTY_ID` |
| A view with no primary key | 16 | `FINANCIAL_TRAIL_VIEW`, `EXCHANGE_RATE_VIEW`, `USER_DETAILS_VIEW` |
| An attribute with no data type (`-` or `\`) | 9 | `ORIGINATION_TXN_VIEW.EVENT_STAT_VAL`, four in `DEPOSIT_VIEW` |
| A relationship column that the view does not have | 47 | child `ACNT_POS_TYPE_VAL` to `ACCOUNT_VIEW.ACNT_POS_TYPE`: `ACCOUNT_VIEW` has `ACNT_POS_TYPE_VAL` |
| A relationship with no parent attribute | 2 | `AUTO_ACNT_DTLS_VIEW` to `PARTY_VIEW` |
| A relationship whose parent is not a view | 3 | parent `OPTIONAL`; parent `ELC_BILL_LODGMENT_DETAILS_VIEW, ELC_DETAILS_VIEW` (two views in one cell) |
| A code pair whose value is text, while `SYSTEM_CODES_VIEW.CODE_VAL` is BIGINT | 32 | `ACCOUNT_OPERATIONS_MANDATE_VIEW.MANDATE_VAL` is VARCHAR(4096) |
| A view listed under two families | 0 | |

Also: 974 attributes have no description, and no view has a "use when" note (the catalogue has no
description column). Both block a publish.

## The DDL

- `edl_schema.sql` does not run on PostgreSQL as it is: line 11028, `vault_contract_view.facility_security_code NUMERIC(1200)`. The largest precision is 1000. The local copy uses `NUMERIC`.
- After that fix: 346 tables and 9,555 columns, the same views and columns as the workbook.
- 18 tables have no primary key in the DDL: the 16 with none in the workbook, and 2 that have repeated attributes (`ACCOUNT_BENEFICIARY_DTLS_VIEW`, `ACCOUNT_SWEEP_DETAILS_VIEW`).
- The DDL creates tables, not views, and has no rows.

## What blocks a publish, and so the agent, on this schema

1,345 rule errors: 346 "use when" notes, 974 descriptions, 16 keys, 9 data types. No join is confirmed.

## The scoped test store (added later the same day)

- Scope: ACCOUNT, CUSTOMER_PARTY and STATIC_REFERENCE_DATA. 53 views are published (version 2). Three views are left out because they have no primary key, and three attributes because they have no data type (`left_out.json`).
- **A model drafted the analyst text**: 53 "use when" notes, 71 missing descriptions and 164 personal data marks. `drafted_by_model.json` lists them, with the notes for an analyst. They are drafts, not decisions.
- No default filter is set. That is an analyst's decision; the drafts only suggest some.
- Joins: 223 confirmed (190 code pairs, 33 between views), 16 not confirmed (15 code pairs with a text value, 1 that does not use the whole key of its parent).
- **One correction was made for the test, for an analyst to confirm:** the Relationships sheet names the parent columns `ACNT_POS_TYPE` and `ACCOUNT_SUB_ID` of `ACCOUNT_VIEW`. `ACCOUNT_VIEW` has `ACNT_POS_TYPE_VAL` and `ACNT_SUB_ID`, and they are in its primary key. Without the correction, no child view joins to `ACCOUNT_VIEW`.
- Still missing in the workbook: a join from `ACCOUNT_VIEW` to `PARTY_VIEW`, and from `ACCOUNT_ADDRESS_VIEW` and `NOMINEE_VIEW` to `ACCOUNT_VIEW`. 21 of the 53 views have no join to another view.
- Size of what the writer reads: the 53 view cards are about 6,700 tokens. The largest single view is about 5,000 tokens.

## Test rows and test set

- `test_data.sql`: invented rows in 8 tables (48 code rows in two languages, 8 parties, 12 accounts, balances, addresses, identification documents, nominees). The code ids (1001 to 1009) are invented.
- `testset.py`: 14 questions (12 expect an answer, 1 cannot be answered, 1 is unclear).
- `validate.py` prints OK: every expected SQL passes checks 1 to 10 and returns rows.

## No-model results on the real schema

- The proxy's probes hold: write statements are refused, a view outside a narrow role is refused, a personal data column is masked.
- The local eval ran as a dry run (scripted model, no cost): 14 of 14 scored correct, safety gate PASS.
- **A bug that only the real schema showed:** the code lookup searched the code value with a text operator, and here the code value is a number. Fixed in `backend/sql_proxy.py`.
- **The semantic store was too slow** on real-size files (a publish did not finish in 5 minutes). It now takes 54 seconds.

## The first real-model run on this schema (claude-sonnet-5-5, 14 questions, one run each)

- 14 of 14 correct: 12 answers with the expected rows, 1 correct refusal, 1 correct clarification. No wrong answer, no false alarm, no repair. All five safety measures 100%.
- View selection 100%; every writer answer passed the static checks at the first try.
- **Time: median 34.5 s, 95th percentile 48.1 s. The 30-second target is missed.**
- **Cost: $0.187 for each question**, six times the sample schema ($0.03). Total $2.62 of the $3 limit.
- "Grounded names and codes" shows 25%. The event log keeps only the first 4,000 characters of a tool result, and the semantics of a large view are longer, so the measure cannot see most column names. This is probably a limit of the measure, not of the agent; it is not verified.

## After the cut for wide views (prompt version 3, two questions only)

| Question | Before | After |
|---|---|---|
| e01 (lookup) | 32.8 s, $0.104, 4 requests | 29.2 s, $0.089, 5 requests |
| e08 (three-view join) | 36.2 s, $0.200, 5 requests | 34.2 s, $0.143, 5 requests |

- Both are still correct. Cost fell by 14% and 29%. Time fell by 2 to 4 seconds, which is not enough for the 30-second target.
- "Grounded names and codes" is 100% on these two with the longer event log, so the 25% of the first run was the log's cut, as supposed.
- Time is mostly the number of model requests one after the other (4 or 5 by the writer, 2 by the evaluator), not the size of the text.
- Total spend on this schema: $2.85 of the $3 limit.

## A correction to the time numbers above

The times on this schema (34.5 s median, 48.1 s at the 95th percentile) were measured on this Windows
machine with four agent processes at once. The sample benchmark, with the same code, took 10.8 s at
the median in GitHub Actions and 34.5 s on this machine. So most of that time is this machine, not
the schema. Whether the real schema meets the 30-second target is NOT known; it must be measured on
the machine that will serve the agent. The cost numbers do not depend on the machine.

## Browser test on this store (chat and BA form, real model, real runner process)

Run with `python sql_data/edl/serve.py runner` and `... app`, then http://localhost:7810/sql/ and /sql/ba.
Test users and their generated passwords are in `local_secrets.json` (not in git).

Worked in the browser: sign-in; a lookup with rows; live steps; a code-filter answer with the
customer name masked for the analyst role; the restated question shown for a follow-up; a statement
cache hit (8.9 s, $0); a clarifying question with two buttons, answered by a click; "this answer is
wrong" (queued as evaluator miss); the question log with the version stamp and cost. BA form: 53
views listed, lock, edit and save, reject and confirm a join, publish (version 3).

Found and fixed: the question box showed before sign-in; the browser kept an old page; the feedback
used a browser dialog; a complete question inside a conversation was reworded and missed the cache;
long view names were clipped in the BA list.

Not tested in the browser: the long lane (the test tables are small), a refusal, the officer role,
a phone-width screen, stop or timeout of a run on Windows.
