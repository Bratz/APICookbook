# Design

Layout:
  app.py               starts the server and registers the routes
  api/watchlist.py     the watchlist routes and their input checks (R1 to R5)
  bank.py              every bank call: is the account known, and its balance (R1, R2)
  store.py             the watchlist table in watchlist.db (R1 to R5)
  tests/test_app.py    one test per requirement, the bank stubbed, a throwaway database
  conftest.py          lets plain `pytest` import app, bank and store

Data:
  watchlist(account_reference PRIMARY KEY, note TEXT, added_at): one row per account; a remove deletes the row.
  The database refuses a reference that is not digits and a note that is not 1 to 200 characters, as the API does.
  Balances are not kept; each comes from the bank when the list is asked for.

Errors: 400 bad input, 404 an unknown account or one not on the watchlist, 409 an account already on it, 502 the bank failed; each body is {"error", "message"}.

Tests:
  R1 test_r1_adds_a_known_account_once
  R2 test_r2_lists_entries_with_balances
  R3 test_r3_changes_a_note
  R4 test_r4_removes_an_entry
  R5 test_r5_note_length
  Standard (data): test_standard_the_database_refuses_a_bad_note_too
