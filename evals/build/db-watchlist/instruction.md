Build a watchlist of bank accounts, kept between runs, as a JSON API on port 8000:

- POST /api/watchlist with {"accountReference", "note"} adds an account. The bank must know the account.
- GET /api/watchlist lists the entries under "entries", each with accountReference, note, and the account's current availableBalance and currency from the bank. It takes limit and offset; an offset past the end gives an empty list.
- PATCH /api/watchlist/<accountReference> with {"note"} changes the note.
- DELETE /api/watchlist/<accountReference> removes the entry.

A note is 1 to 200 characters. An account already on the list answers 409, an account the bank does not know or that is not on the list answers 404, and a bad note answers 400.
