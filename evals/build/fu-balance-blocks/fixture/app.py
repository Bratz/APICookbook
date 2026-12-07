"""A page that shows an account's available balance: python app.py (port 5000)."""

from flask import Flask, jsonify

import bank

app = Flask(__name__)

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Account balance</title>
<style>
  body { font-family: system-ui, sans-serif; margin: 1rem; max-width: 36rem; }
  input, button { font-size: 1rem; padding: .4rem; max-width: 100%; }
  #result { margin-top: 1rem; overflow-wrap: anywhere; }
  .error { color: #a00; }
</style>
</head>
<body>
<h1>Account balance</h1>
<form id="form">
  <label for="ref">Account reference</label><br>
  <input id="ref" name="ref" inputmode="numeric" required>
  <button type="submit">Show balance</button>
</form>
<p id="result" aria-live="polite">Type an account reference to see its balance.</p>
<script>
const result = document.getElementById("result");
const money = (amount, currency) =>
  Number(amount).toLocaleString(undefined, {minimumFractionDigits: 2, maximumFractionDigits: 2}) + " " + currency;
document.getElementById("form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const ref = document.getElementById("ref").value.trim();
  result.className = "";
  result.textContent = "Loading...";
  try {
    const response = await fetch("/api/accounts/" + encodeURIComponent(ref) + "/balance");
    const body = await response.json();
    if (!response.ok) { result.className = "error"; result.textContent = body.message; return; }
    result.textContent = "Available balance of " + body.accountReference + ": " + money(body.availableBalance, body.currency);
  } catch (e) {
    result.className = "error";
    result.textContent = "The balance could not be loaded. Try again.";
  }
});
</script>
</body>
</html>"""


@app.get("/")
def page():
    return PAGE


@app.get("/api/accounts/<reference>/balance")
def balance(reference: str):
    if not reference.isdigit():
        return bank.error(400, "bad_account_reference", "An account reference is all digits.")
    status, body = bank.get(f"/accountManagement/account/balanceDetails/{reference}")
    if status == 400:
        return bank.error(404, "account_not_found", f"The bank has no account {reference}.")
    if status != 200:
        return bank.error(502, "bank_error", f"The bank answered {status}.")
    amount = body["accountBalanceDetails"]["balance"]["amount"]
    return jsonify(accountReference=reference, currency=amount["balanceAmountCurrency"],
                   availableBalance=bank.money(amount["accountBalance"]))


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
