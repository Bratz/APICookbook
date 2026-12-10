Goal: one read-only page that shows the expiry ladder of the bank guarantees of customer 146020 as of a date the user picks.

R1. The page loads with the date 2030-07-01 and shows five rows in this order: Expired, 0 to 6 months, 6 to 12 months, 12 to 24 months, 24 months or more.
Check: test the API default date and the five bucket names in order.

R2. A guarantee is in Expired when its expiry date is before the chosen date; otherwise it is in the first bucket whose upper limit (the chosen date plus 6, 12 or 24 months) is after its expiry date, and in 24 months or more when none is.
Check: test guarantees on the edges (the day before, the date itself, exactly 6 months later) using a recorded bank answer.

R3. Each row shows the count of guarantees ("1 guarantee", "2 guarantees") and the amount for each currency, with thousands separators and the currency code; different currencies are never added together.
Check: test that a recorded answer with USD and EUR gives separate exact amounts as decimal strings.

R4. Guarantees with the status Closed, Rejected or Cancelled are left out of the ladder.
Check: test that a recorded Closed guarantee is not counted.

R5. The API reads all pages of the bank guarantee list for the customer with GET calls only, and makes no write.
Check: test with a recorded two-page answer that every record is counted.

R6. A date that is not a valid YYYY-MM-DD gets 400 with {"error": "bad_date", "message": "..."}; a failed bank call gets 502 with {"error": "bank_error", "message": "..."}.
Check: test both statuses and bodies.

R7. The page shows Loading..., an empty state when the customer has no guarantees, and an error state, and changing the date loads the ladder again.
Check: test that the built page exists and the API answers an empty list with five rows of count 0.

R8. GET /healthz answers {"status": "ok"}.
Check: test the route.

Standards: page (phone and laptop, labels, states, amounts, plural, textContent), API (JSON errors, openapi.yaml), logs (one JSON line per request), configuration from the environment.

Out of scope:
Not built: create, change or delete anything; the app keeps no data, so there is no database, audit or history.
Not built: a customer other than 146020 on the page (the API takes a customer parameter with 146020 as default).
Not built: more than one screen.
