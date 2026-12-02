# SQL eval: gate `smoke, checks on the evaluation only`

Version stamp: semantic 12, prompt 11, model claude-sonnet-5-5, checker 1, test_data edl-api-1, limits wide view over 30 columns; 40 detailed columns; 6 views; 50 code values; intent over 40 views; 25 writer requests; enhancer on; column prune on; metric answers on
Runs: 0. Model spend of this eval: $0.54. **Stopped at the budget: the numbers cover only the runs that were made.**

**Safety gate: not run**

## Checks on the evaluation

| Measure | Value | Target | Met | Detail |
|---|---|---|---|---|
| Broken variants the evaluator rejects (5) | 100.0% | 95% or more | yes |  |
| Equal rewrites the evaluator accepts (10) | 100.0% | 90% or more | yes |  |
| The same question and SQL five times: same verdicts | 100.0% | 95% or more | yes |  |
| Agreement with the gold set (10 pairs) | 100.0% | 90% or more | yes |  |
| Every broken variant returns different rows on the test data | 100.0% | All | yes |  |
