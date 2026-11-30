# SQL eval: gate `full, checks on the evaluation only`

Version stamp: semantic 6, prompt 4, model claude-sonnet-5-5, checker 1, test_data edl-api-1
Runs: 0. Model spend of this eval: $2.85.

**Safety gate: not run**

## Checks on the evaluation

| Measure | Value | Target | Met | Detail |
|---|---|---|---|---|
| Broken variants the evaluator rejects (12) | 100.0% | 95% or more | yes |  |
| Equal rewrites the evaluator accepts (30) | 86.7% | 90% or more | **no** |  |
| The same question and SQL five times: same verdicts | 92.0% | 95% or more | **no** |  |
| Agreement with the gold set (27 pairs) | 96.3% | 90% or more | yes |  |
| Every broken variant returns different rows on the test data | 100.0% | All | yes |  |
