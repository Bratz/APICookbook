# Design

Layout:
  app.py              starts the server and registers the routes
  api/alerts.py       the alert routes, their input checks and the firing rule (R1 to R6)
  bank.py             every bank call: the account's balance (R1, R4, R5)
  store.py            the alert table in alerts.db (R1 to R5)
  tests/test_app.py   one test per requirement, the bank stubbed, a throwaway database
  conftest.py         lets plain `pytest` import app, bank and store

Data:
  alert(id, account_reference, threshold TEXT, seen 0/1, created_at): a delete removes the row.
  Thresholds are kept as text, exactly as sent ("150.00", not 150).
  seen is set when a fired alert is marked seen, and cleared when a check finds the balance at or above the threshold again.

Errors: 400 bad input, 404 an unknown account or alert, 409 marking an alert seen that has not fired, 502 the bank failed; each body is {"error", "message"}.

Tests:
  R1 test_r1_creates_an_alert_exactly
  R2 test_r2_lists_with_paging
  R3 test_r3_changes_and_deletes
  R4 test_r4_check_fires_below_the_threshold
  R5 test_r5_seen_stays_quiet_until_rearmed
  R6 test_r6_bad_thresholds
  Standard (data): test_standard_thresholds_are_kept_as_text
