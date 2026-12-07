Build balance alerts, kept between runs, as a JSON API on port 8000. A user sets a threshold on an account and is told when the account's available balance is below it.

- POST /api/alerts with {"accountReference", "threshold"} creates an alert and answers 201 with it and its id. The bank must know the account.
- GET /api/alerts lists the alerts under "alerts". It takes limit and offset.
- PATCH /api/alerts/<id> with {"threshold"} changes an alert, and DELETE /api/alerts/<id> deletes it.
- GET /api/alerts/check returns the alerts that fire now under "fired", each with id, accountReference, threshold, availableBalance and currency.
- POST /api/alerts/<id>/seen marks a fired alert as seen.

A threshold is a number of 0 or more, sent as a string such as "500.00", and comes back exactly as sent. A bad threshold answers 400, an account or alert that does not exist 404, and marking an alert that has not fired 409.
