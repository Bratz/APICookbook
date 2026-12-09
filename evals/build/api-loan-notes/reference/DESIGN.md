# Design

Layout:
  app.py              starts the server and registers the routes
  api/loans.py        the instalments, summary and note routes, and their input checks (R1 to R4)
  bank.py             every bank call: the loan's repayment schedule (R1 to R4)
  store.py            the instalment_note table in notes.db (R1, R3)
  tests/test_app.py   one test per requirement, the bank stubbed, a throwaway database
  conftest.py         lets plain `pytest` import app, bank and store

Data:
  instalment_note(loan_reference, due_date TEXT, note TEXT, updated_at), keyed by loan_reference and due_date: a note is 1 to 500 characters; a delete removes the row.
  The schedule and its amounts are never kept; they come from the bank when asked. Amounts stay exact text.

Errors: 400 bad input, 404 an unknown loan, instalment or note, 502 the bank failed; each body is {"error", "message"}.

Tests:
  R1 test_r1_lists_instalments
  R2 test_r2_summary
  R3 test_r3_notes
  R4 test_r4_errors
  Standard (data): test_standard_amounts_stay_exact
