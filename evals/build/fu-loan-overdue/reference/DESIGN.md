# Design

This project was made before the standard layout, so its files stay where they are; this document describes them.

Layout:
  app.py         the routes: instalments with the overdue filter (R1, R5), the summary with overdue figures (R2), notes (R3), errors (R4); the notes table
  bank.py        every bank call: the loan's repayment schedule (R1, R2, R4, R5)
  test_app.py    one test per requirement, the bank stubbed, a throwaway database
  preview.json   starts python app.py on port 8000

Data: instalment_note(loan_reference, due_date, note, updated_at) in notes.db. The schedule itself is always read from the bank. "Overdue" is due before today in UTC.

Errors: 400 bad input (a note that is not 1 to 500 characters, an overdue value other than true or false, bad paging), 404 an unknown loan or due date, 502 the bank failed; each body is {"error", "message"}.

Tests:
  R1 test_r1_lists_instalments
  R2 test_r2_summary
  R3 test_r3_notes
  R4 test_r4_errors
  R5 test_r5_overdue_filter
  Standard (data): test_standard_amounts_stay_exact
