Build a web page, served on port 5000, where a user types an account reference and sees the account's available balance with its currency.

The page gets it from its own API: GET /api/accounts/<accountReference>/balance gives accountReference, currency and availableBalance. A reference that is not all digits answers 400, and an account the bank does not know answers 404.
