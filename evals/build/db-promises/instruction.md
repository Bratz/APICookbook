Keep the promises to pay that customers make on a loan, kept between runs, as a JSON API on port 8000:

- POST /api/loans/<loanReference>/promises with {"amount", "dueDate"} records a promise and answers 201 with it and its id. The bank must know the loan.
- GET /api/loans/<loanReference>/promises lists the loan's promises under "promises". It takes limit and offset.
- PATCH /api/promises/<id> with "amount", "dueDate" or both changes a promise.
- DELETE /api/promises/<id> deletes it.
- GET /api/promises/<id>/history lists every change made to it under "history", each with field, old, new and at.

An amount is a positive number with at most two decimals, sent as a string such as "1020.10", and comes back exactly as sent. A dueDate is YYYY-MM-DD. A bad amount or date answers 400, and a loan or promise that does not exist answers 404.
