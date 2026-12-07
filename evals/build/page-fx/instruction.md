Build a currency converter page, served on port 5000: a user picks two currencies, types an amount, and sees the converted amount at the bank's current rate.

The page gets it from its own API: GET /api/convert?from=USD&to=EUR&amount=100 gives from, to, amount and converted. An amount that is not a positive number answers 400. A currency the bank has no rate for answers 404.
