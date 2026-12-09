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
