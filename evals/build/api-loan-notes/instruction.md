Build a JSON API on port 8000 for a loan's repayment schedule, where a user can keep a note on an instalment:

- GET /api/loans/<loanReference>/instalments lists the instalments under "instalments", each with dueDate (YYYY-MM-DD), amount and note (null when there is none). It takes limit and offset.
- GET /api/loans/<loanReference>/summary gives instalments (how many), totalDue (the sum of the instalment amounts) and nextDueDate.
- PUT /api/loans/<loanReference>/instalments/<dueDate>/note with {"note"} sets the instalment's note, kept between runs; DELETE on the same path removes it.

A note is 1 to 500 characters. A loan the bank does not know, or a dueDate that is not one of its instalments, answers 404, and a bad note answers 400.
