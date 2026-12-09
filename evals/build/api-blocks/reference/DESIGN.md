# Design

Layout:
  app.py              starts the server and registers the routes
  api/blocks.py       the blocks route and its input checks (R1 to R3)
  bank.py             every bank call: an account's blocks (R1, R3)
  tests/test_app.py   one test per requirement, the bank stubbed
  conftest.py         lets plain `pytest` import app and bank

Data: none is kept; every block comes from the bank when asked. Amounts stay exact text.

Errors: 400 bad input, 404 an account the bank does not know, 502 the bank failed; each body is {"error", "message"}.

Tests:
  R1 test_r1_lists_the_blocks_with_a_total
  R2 test_r2_limit_and_offset
  R3 test_r3_bad_and_unknown_accounts
  Standard (data): test_standard_amounts_stay_exact
