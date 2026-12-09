# Design

This project was made before the standard layout, so its files stay where they are; this document describes them.

Layout:
  app.py         the page at / (R1, R4), the balance route (R2, R3) and the blocks route (R4)
  bank.py        every bank call: an account's balance and its blocks (R2, R4)
  test_app.py    one test per requirement, the bank stubbed
  preview.json   starts python app.py on port 5000

Data: none is kept; the balance and the blocks come from the bank when asked.

Errors: 400 a reference that is not all digits, 404 an account the bank does not know, 502 the bank failed; each body is {"error", "message"}. The page shows the message.

Tests:
  R1 test_r1_the_page_has_a_labelled_input_and_calls_the_api
  R2 test_r2_the_balance_route
  R3 test_r3_bad_and_unknown_references
  R4 test_r4_blocks_route_and_page
  Standard (page): test_standard_text_goes_in_as_text
