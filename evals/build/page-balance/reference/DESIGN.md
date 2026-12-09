# Design

Layout:
  app.py               starts the server, registers the routes and serves the page at /
  api/accounts.py      the balance route (R2, R3)
  bank.py              every bank call: the account's balance (R2, R3)
  static/index.html    the page: a labelled input and the result (R1)
  static/app.js        calls /api/accounts/<ref>/balance and puts the answer in with textContent (R1)
  static/styles.css    the page's styles
  tests/test_app.py    one test per requirement, the bank stubbed
  conftest.py          lets plain `pytest` import app and bank

Data: none is kept; every balance comes from the bank when asked.

Errors: 400 a reference that is not all digits, 404 an account the bank does not know, 502 the bank failed; each body is {"error", "message"}. The page shows the message.

Tests:
  R1 test_r1_the_page_has_a_labelled_input_and_calls_the_api
  R2 test_r2_the_balance_route
  R3 test_r3_bad_and_unknown_references
  Standard (page): test_standard_text_goes_in_as_text
