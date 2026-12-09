# Design

Layout:
  app.py              starts the server and registers the routes
  api/promises.py     the promise routes and their input checks (R1 to R6)
  bank.py             every bank call: is the loan known (R1)
  store.py            the promise and promise_history tables in promises.db (R1 to R5)
  tests/test_app.py   one test per requirement, the bank stubbed, a throwaway database
  conftest.py         lets plain `pytest` import app, bank and store

Data:
  promise(id, loan_reference, amount TEXT, due_date TEXT, created_at, deleted_at): a delete only sets deleted_at.
  promise_history(id, promise_id, field, old, new, at): one row when a promise is made, changed or deleted; never changed.
  Amounts are kept as text, exactly as sent ("1020.10", not 1020.1).

Errors: 400 bad input, 404 an unknown loan or promise, 502 the bank failed; each body is {"error", "message"}.

Tests:
  R1 test_r1_records_a_promise_exactly
  R2 test_r2_lists_with_paging
  R3 test_r3_changes_a_promise
  R4 test_r4_deletes_a_promise
  R5 test_r5_history_keeps_every_change
  R6 test_r6_bad_amounts_and_dates
  Standard (data): test_standard_money_is_kept_as_text
