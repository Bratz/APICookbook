"""A currency converter page at the bank's rate: python app.py (port 5000)."""

import json
from decimal import Decimal, InvalidOperation

from flask import Flask, jsonify, request

import bank

app = Flask(__name__)
CURRENCIES = ["USD", "EUR", "GBP", "INR", "MXN"]

PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Currency converter</title>
<style>
  body { font-family: system-ui, sans-serif; margin: 1rem; max-width: 36rem; }
  label { display: block; margin-top: .6rem; }
  input, select, button { font-size: 1rem; padding: .4rem; max-width: 100%; }
  #result { margin-top: 1rem; overflow-wrap: anywhere; }
  .error { color: #a00; }
</style>
</head>
<body>
<h1>Currency converter</h1>
<form id="form">
  <label for="from">From</label><select id="from"></select>
  <label for="to">To</label><select id="to"></select>
  <label for="amount">Amount</label><input id="amount" inputmode="decimal" required>
  <button type="submit">Convert</button>
</form>
<p id="result" aria-live="polite">Pick two currencies and an amount.</p>
<script>
const CURRENCIES = __CURRENCIES__;
for (const id of ["from", "to"]) {
  const select = document.getElementById(id);
  for (const code of CURRENCIES) { const o = document.createElement("option"); o.value = code; o.textContent = code; select.append(o); }
}
document.getElementById("to").value = "EUR";
const result = document.getElementById("result");
const money = (amount, currency) =>
  Number(amount).toLocaleString(undefined, {minimumFractionDigits: 2, maximumFractionDigits: 2}) + " " + currency;
document.getElementById("form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const q = new URLSearchParams({from: from.value, to: to.value, amount: amount.value.trim()});
  result.className = "";
  result.textContent = "Loading...";
  try {
    const response = await fetch("/api/convert?" + q);
    const body = await response.json();
    if (!response.ok) { result.className = "error"; result.textContent = body.message; return; }
    result.textContent = money(body.amount, body.from) + " = " + money(body.converted, body.to);
  } catch (e) {
    result.className = "error";
    result.textContent = "The rate could not be loaded. Try again.";
  }
});
</script>
</body>
</html>""".replace("__CURRENCIES__", json.dumps(CURRENCIES))


@app.get("/")
def page():
    return PAGE


@app.get("/api/convert")
def convert():
    source, target = request.args.get("from", "").upper(), request.args.get("to", "").upper()
    try:
        amount = Decimal(request.args.get("amount", ""))
    except InvalidOperation:
        amount = Decimal(0)
    if not amount.is_finite() or amount <= 0:
        return bank.error(400, "bad_amount", "The amount must be a positive number.")
    if not (len(source) == 3 and source.isalpha() and len(target) == 3 and target.isalpha()):
        return bank.error(400, "bad_currency", "A currency is a three-letter code such as USD.")
    status, body = bank.get("/marketInformation/directory/exchangeRate", BroughtCurrency=source,
                            SoldCurrency=target, BroughtAmount=str(amount))
    converted = ((body or {}).get("exchangeRate") or {}).get("targetAmount")
    if status != 200 or converted is None:
        return bank.error(404, "no_rate", f"The bank has no rate from {source} to {target}.")
    return jsonify(**{"from": source, "to": target, "amount": str(amount), "converted": bank.money(converted)})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
