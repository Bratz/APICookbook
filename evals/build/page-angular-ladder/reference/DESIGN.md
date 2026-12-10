Layout:
app.py              starts Flask, registers the blueprint, serves web/dist/angular/browser/ and /healthz (R8)
api/ladder.py       GET /api/ladder, the bucket rules, the error bodies (R1, R2, R3, R4, R6)
bank.py             the guarantee list call, all pages, GET only (R5)
web/src/app/        the Angular page: one component with date input, table, states (R1, R3, R7)
web/dist/           the built page
tests/test_app.py   one test per requirement and standard
conftest.py         makes plain pytest import the app
openapi.yaml        the contract for /api/ladder and /healthz
.ci/pipeline.yml    compileall, then pytest
preview.json  AGENTS.md  SPEC.md  DESIGN.md  TASKS.md

Data: none is kept.

Errors:
400 {"error": "bad_date", "message": "..."} for a date that is not YYYY-MM-DD.
502 {"error": "bank_error", "message": "..."} when the bank call fails.

Tests:
R1 test_r1_default_date_and_five_buckets
R2 test_r2_bucket_edges
R3 test_r3_amounts_per_currency_exact
R4 test_r4_closed_left_out
R5 test_r5_all_pages_read
R6 test_r6_bad_date_400_and_bank_502
R7 test_r7_empty_ladder_and_page_built
R8 test_r8_healthz
Standard (page): test_standard_page_built
Standard (API): test_standard_openapi_matches_routes
Standard (logs): test_standard_json_log_line
