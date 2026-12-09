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
<h2 id="blocks-title" hidden>Blocks</h2>
<ul id="blocks" aria-live="polite"></ul>
<script>
const result = document.getElementById("result");
const blocks = document.getElementById("blocks");
const blocksTitle = document.getElementById("blocks-title");
function showBlocks(items) {
  blocks.replaceChildren();
  blocksTitle.hidden = false;
  if (!items.length) {
    const li = document.createElement("li");
    li.textContent = "No blocks";
    blocks.append(li);
    return;
  }
  for (const b of items) {
    const li = document.createElement("li");
    li.textContent = b.amount + " - " + (b.reason || "no reason given");
    blocks.append(li);
  }
}
const money = (amount, currency) =>
  Number(amount).toLocaleString(undefined, {minimumFractionDigits: 2, maximumFractionDigits: 2}) + " " + currency;
document.getElementById("form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const ref = document.getElementById("ref").value.trim();
  result.className = "";
  result.textContent = "Loading...";
  blocks.replaceChildren();
  blocksTitle.hidden = true;
  try {
    const response = await fetch("/api/accounts/" + encodeURIComponent(ref) + "/balance");
    const body = await response.json();
    if (!response.ok) { result.className = "error"; result.textContent = body.message; return; }
    result.textContent = "Available balance of " + body.accountReference + ": " + money(body.availableBalance, body.currency);
    const listed = await fetch("/api/accounts/" + encodeURIComponent(ref) + "/blocks");
    const found = await listed.json();
    if (!listed.ok) { blocksTitle.hidden = false; blocks.textContent = found.message; return; }
    showBlocks(found.blocks);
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


def _rows(data):
    """The longest list of objects in the bank's answer: its blocks, whatever the key is called."""
    found = []

    def walk(node):
        if isinstance(node, list) and node and all(isinstance(x, dict) for x in node):
            found.append(node)
        for child in (node.values() if isinstance(node, dict) else node if isinstance(node, list) else []):
            walk(child)

    walk(data)
    return max(found, key=len) if found else []


def _pick(row, *words):
    return next((v for k, v in row.items() if any(w in k.lower() for w in words) and v not in (None, "")), None)


@app.get("/api/accounts/<reference>/blocks")
def account_blocks(reference: str):
    if not reference.isdigit():
        return bank.error(400, "bad_account_reference", "An account reference is all digits.")
    status, body = bank.get(f"/accountManagement/account/blockList/{reference}", pageNum="1", pageSize="200")
    if status == 400:
        return bank.error(404, "account_not_found", f"The bank has no account {reference}.")
    if status != 200:
        return bank.error(502, "bank_error", f"The bank answered {status}.")
    rows = [{"amount": bank.money(_pick(r, "amount", "amt") or 0), "reason": str(_pick(r, "reason", "remark") or "")}
            for r in _rows(body)]
    return jsonify(accountReference=reference, blocks=rows, count=len(rows))


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
