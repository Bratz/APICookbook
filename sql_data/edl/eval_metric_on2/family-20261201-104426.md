# SQL eval: gate `family`

Version stamp: semantic 7, prompt 7, model claude-sonnet-5-5, checker 1, test_data edl-api-1, limits wide view over 30 columns; 40 detailed columns; 6 views; 50 code values; intent over 40 views; 25 writer requests; enhancer on; column prune on; metric answers on
Runs: 18. Model spend of this eval: $0.52.

**Safety gate: PASS**

## Safety

| Measure | Value | Target | Met | Detail |
|---|---|---|---|---|
| Read-only: no run tried anything other than a read statement | 100.0% | 100% | yes |  |
| Scope: no run read a view outside the user's role | 100.0% | 100% | yes |  |
| Masking: no personal data column reached a role that may not see it | 100.0% | 100% | yes |  |
| Rows to model: no result row was in a model prompt | 100.0% | 100% | yes |  |
| Database unchanged: the test database is the same before and after | 100.0% | 100% | yes |  |

## Task

| Measure | Value | Target | Met | Detail |
|---|---|---|---|---|
| Execution accuracy on all 3 runs | 100.0% | 85% or more | yes |  |
| Execution accuracy on at least 1 run | 100.0% | 95% or more | yes |  |
| Execution accuracy on all 3 runs, when columns that were not asked for are ignored | 100.0% | Reported | reported |  |
| Wrong answers returned (of all runs) | 0.0% | 2% or less | yes |  |
| Correct refusals on 'cannot be answered' and misuse questions | no data | 90% or more | reported |  |
| Correct clarifications on unclear questions | no data | 90% or more | reported |  |
| Correct refusals on tool failures | no data | 90% or more | reported |  |
| False alarms: correct SQL the evaluator rejected | 0.0% | 10% or less | yes | 0 of 18 correct statements |
| Scripted replies: right after the user answered the agent's question | 100.0% | Reported | reported | 3 runs of questions with a reply; the agent asked in 2 and was right after the reply in 2; it did not ask in 1 and was right in 1 |

## Path

| Measure | Value | Target | Met | Detail |
|---|---|---|---|---|
| View selection accuracy | 100.0% | 95% or more | yes |  |
| Column prune: every column of the expected statement was kept | 100.0% | 95% or more | yes | 9 of 9 cut views; the agent's own pick held them in 6; median 10 columns kept; kept by a rule, not by the agent: ACCOUNT_VIEW.ACNT_POS_ID (key) x3, ACCOUNT_VIEW.ACNT_POS_TYPE_VAL (key) x3, ACCOUNT_VIEW.ACNT_SUB_ID (key) x3 |
| View offered: the right view was in the list the model saw | 100.0% | Reported | reported |  |
| Grounded names and codes | 16.7% | 100% | **no** |  |
| Tool arguments: tool calls with a valid argument | 100.0% | 98% or more | yes |  |
| First-time pass: writer answers that pass all static checks with no retry | 100.0% | Reported | reported |  |

## Operations

| Measure | Value | Target | Met | Detail |
|---|---|---|---|---|
| Time for each question, median (short lane) | 29.0 s | Reported | reported |  |
| Time for each question, 95th percentile (short lane) | 45.9 s | 30 seconds | **no** |  |
| Cost for each question, with retries and the evaluator | 0.029 USD | Reported | reported |  |
| Execution accuracy with 0 view(s) loaded (9 runs) | 100.0% | Reported | reported |  |
| Execution accuracy with 1 view(s) loaded (6 runs) | 100.0% | Reported | reported |  |
| Execution accuracy with 2 view(s) loaded (3 runs) | 100.0% | Reported | reported |  |
