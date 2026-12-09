# Design

This project was made before the standard layout, so its files stay where they are; this document describes them.

Layout:
  app.py         the watchlist routes: add (R1), list with search and total (R2, R6), change a note (R3), remove (R4), note rules (R5); the watchlist table
  bank.py        every bank call: is the account known, and its balance (R1, R2)
  test_app.py    one test per requirement, the bank stubbed, a throwaway database
  preview.json   starts python app.py on port 8000

Data: watchlist(account_reference, note, added_at) in watchlist.db; the database also refuses a note outside 1 to 200 characters. Balances are read from the bank when listed.

Errors: 400 bad input (a note or q of the wrong length, bad paging), 404 an unknown account or entry, 409 an account already on the list, 502 the bank failed; each body is {"error", "message"}.

Tests:
  R1 test_r1_adds_a_known_account_once
  R2 test_r2_lists_entries_with_balances
  R3 test_r3_changes_a_note
  R4 test_r4_removes_an_entry
  R5 test_r5_note_length
  R6 test_r6_search_by_note_with_a_total
  Standard (data): test_standard_the_database_refuses_a_bad_note_too
