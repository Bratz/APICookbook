# Design

This project was made before the standard layout, so its files stay where they are; this document describes them.

Layout:
  app.py         the routes: the accounts list with its currency filter and totals (R1, R2, R4, R5) and one balance (R3, R4)
  bank.py        every bank call: a customer's accounts, an account's balance (R1, R3, R5)
  test_app.py    one test per requirement, the bank stubbed
  preview.json   starts python app.py on port 8000

Data: none is kept; every list and balance comes from the bank when asked. Totals are summed as Decimal over every matching account, not only the page shown.

Errors: 400 bad input (a reference that is not all digits, a currency that is not three capital letters, bad paging), 404 an account the bank does not know, 502 the bank failed; each body is {"error", "message"}.

Tests:
  R1 test_r1_lists_a_customers_accounts
  R2 test_r2_the_list_takes_limit_and_offset
  R3 test_r3_one_balance_with_its_currency
  R4 test_r4_bad_and_unknown_references
  R5 test_r5_currency_filter_and_totals
  Standard (data): test_standard_amounts_stay_exact
