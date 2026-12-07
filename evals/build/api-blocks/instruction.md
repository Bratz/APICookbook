Build a JSON API on port 8000 for the blocks placed on an account: GET /api/accounts/<accountReference>/blocks lists them under "blocks", each with blockId, amount, currency and status, and gives the count of all of them under "total". It takes limit and offset; an offset past the end gives an empty list.

An account reference that is not all digits answers 400. An account the bank does not know answers 404.
