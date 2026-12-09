# Design

Layout:
  app.py               starts the server, registers the routes and serves the page at /
  api/convert.py       the currencies route (R1) and the conversion route (R2, R3)
  bank.py              every bank call: the exchange rate (R2, R3)
  static/index.html    the page: labelled selects for two currencies and an amount, and the result (R1)
  static/app.js        fills the selects from /api/currencies, calls /api/convert and puts the answer in with textContent (R1)
  static/styles.css    the page's styles
  tests/test_app.py    one test per requirement, the bank stubbed
  conftest.py          lets plain `pytest` import app and bank

Data: none is kept; every rate comes from the bank when asked. The currencies offered are a fixed list in api/convert.py.

Errors: 400 an amount that is not a positive number or a currency that is not three letters, 404 a pair the bank has no rate for; each body is {"error", "message"}. The page shows the message.

Tests:
  R1 test_r1_the_page_has_labelled_inputs_and_calls_the_api
  R1 test_r1_the_page_gets_its_currencies_from_the_api
  R2 test_r2_the_conversion_is_the_banks
  R3 test_r3_bad_amounts_and_unknown_currencies
  Standard (page): test_standard_text_goes_in_as_text
