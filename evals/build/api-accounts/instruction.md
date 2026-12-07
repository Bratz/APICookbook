Build a small JSON API over the bank for a customer's accounts, served on port 8000:

- GET /api/customers/<customerId>/accounts lists the customer's accounts under "accounts", each with accountReference, currency and availableBalance. It takes limit and offset; an offset past the end gives an empty list.
- GET /api/accounts/<accountReference>/balance gives one account's accountReference, currency and availableBalance.

A customer ID or account reference that is not all digits answers 400. An account the bank does not know answers 404.
