# Design

Layout:
  app.py              starts the server and registers the routes
  api/accounts.py     the accounts list and the balance routes, and their input checks (R1 to R4)
  bank.py             every bank call: a customer's accounts (R1, R2) and one account's balance (R3, R4)
  tests/test_app.py   one test per requirement, the bank stubbed
  conftest.py         lets plain `pytest` import app and bank

Data: none is kept; every account and balance comes from the bank when asked. Amounts stay exact text.

Errors: 400 bad input, 404 an account the bank does not know, 502 the bank failed; each body is {"error", "message"}.

Tests:
  R1 test_r1_lists_a_customers_accounts
  R2 test_r2_the_list_takes_limit_and_offset
  R3 test_r3_one_balance_with_its_currency
  R4 test_r4_bad_and_unknown_references
  Standard (data): test_standard_amounts_stay_exact
