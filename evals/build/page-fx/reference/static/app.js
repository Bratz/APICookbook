const result = document.getElementById("result");

async function loadCurrencies() {
  const selects = ["from", "to"].map((id) => document.getElementById(id));
  for (const select of selects) {
    const o = document.createElement("option"); o.value = ""; o.textContent = "Loading..."; select.append(o);
  }
  try {
    const response = await fetch("/api/currencies");
    const body = await response.json();
    for (const select of selects) {
      select.replaceChildren();
      for (const code of body.currencies) { const o = document.createElement("option"); o.value = code; o.textContent = code; select.append(o); }
    }
    document.getElementById("to").value = "EUR";
  } catch (e) {
    result.className = "error";
    result.textContent = "The currencies could not be loaded. Try again.";
  }
}
loadCurrencies();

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
