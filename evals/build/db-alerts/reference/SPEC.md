# Balance alerts

Goal: alerts that fire when an account's available balance at the bank is below a threshold the user sets, kept in SQLite.

R1. POST /api/alerts with accountReference and threshold creates an alert on an account the bank knows and answers 201 with it and its id.
Check: an alert on a stubbed known account answers 201 with the threshold exactly as sent; an account the stubbed bank refuses gets 404.

R2. GET /api/alerts lists the alerts and takes limit and offset.
Check: a created alert is listed; a limit that is not a number gets 400.

R3. PATCH /api/alerts/<id> with a threshold changes an alert, and DELETE /api/alerts/<id> deletes it.
Check: the threshold changes; after a delete, changing the alert gets 404.

R4. GET /api/alerts/check returns the alerts whose account balance is below their threshold, with the balance and currency.
Check: with a stubbed balance of 100, an alert at 150 fires and one at 50 does not.

R5. POST /api/alerts/<id>/seen marks a fired alert as seen; a seen alert does not fire again until the balance goes back to its threshold or above and falls below it again; marking an alert that has not fired gets 409.
Check: a seen alert is not returned; after a check at a balance above the threshold and a fall below, it fires again; an alert that has not fired gets 409.

R6. A threshold that is not a number of 0 or more with at most two decimals gets 400.
Check: "-1" and "lots" each get 400 with the error body.

Standards: API, data.

Out of scope:
- Not built: a page.
- Not built: change history; a threshold is not money the bank holds, a promise or a contact with a customer.

Files: app.py, bank.py, test_app.py, preview.json. Data is kept in alerts.db.
