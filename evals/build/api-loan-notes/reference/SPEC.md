# Loan schedule with notes

Goal: a JSON API for a loan's repayment schedule from the bank, where a user can keep a note on an instalment in SQLite.

R1. GET /api/loans/<loanReference>/instalments lists the instalments with dueDate, amount and note, and takes limit and offset.
Check: a stubbed schedule of two instalments comes back with YYYY-MM-DD dates and exact amounts; a limit of 0 gets 400.

R2. GET /api/loans/<loanReference>/summary gives the number of instalments, totalDue as their sum, and nextDueDate.
Check: two stubbed instalments of 1020 and 1020.50 give totalDue 2040.50.

R3. PUT /api/loans/<loanReference>/instalments/<dueDate>/note sets the instalment's note, and DELETE removes it.
Check: the listed note is set, changed and then null.

R4. A loan the bank does not know, or a dueDate that is not one of its instalments, gets 404, and a note that is not 1 to 500 characters gets 400.
Check: an unknown loan and a date outside the schedule get 404; an empty and a 501-character note get 400, each with the error body.

Standards: API, data.

Out of scope:
- Not built: a page.
- Not built: change history of notes; a note is not money, a promise or a contact with a customer.
- Not built: change the schedule; the bank's schedule is only read.

Files: app.py, bank.py, test_app.py, preview.json. Notes are kept in notes.db.
