# Trade Desk 360: a trade-finance cockpit for TCS BaNCS

Status: brief, agreed with the owner on 2026-12-09 after the probe (`docs/trade-desk-probe.md`). Not built.

One page per corporate customer: the trade exposure the bank carries for it, whether that exposure
sits inside its limits and is covered by margin and collateral, and what needs action. For a
relationship manager, and for the credit-risk reviewer who signs off. It only reads from the bank:
version 1 makes no write of any kind.

## Screens

1. **Customer picker:** the customers that have guarantees or export bills, by customer number and
   name ("146020 · SAI KRISH"). Always the number with the name: the bank gives customer 100202 two
   names, so records are matched on the number, never on the name.
2. **Cockpit**, in this order:
   1. **Headline:** open guarantees and unpaid export bills, **totalled by currency** (never mixed),
      and the counts that need action (expired guarantees, under-margined guarantees, limits over 80 %).
   2. **Expiry ladder:** guarantees past their expiry date first, then 0–6, 6–12, 12–24 and 24+ months.
   3. **Guarantees:** one row each: reference, beneficiary, type, currency, amount, start, expiry,
      status, margin held and margin cover.
   4. **Export bills:** one row each: reference, beneficiary, currency, amount, sent on, age, status,
      paid (from the payments list) or unpaid.
   5. **Limits:** limit, used, use %, expiry, next review, status; plus the bank's limit alerts.
   6. **Collateral and lines of credit:** collateral items with market value; lines of credit with
      limit, available and expiry; collateral cover.
   7. **Group:** one line, only when the bank has a group for the customer ("Member of GALL Petro Group").
3. **Credit note:** a one-page summary of the cockpit's figures, to download. Written from the
   figures by our own code: no model call.

## Rules

Every flag says which rule fired and with which numbers ("Margin 5 % of USD 10,000: below 25 %").

| Rule | How | Flag |
|---|---|---|
| Expired guarantee | expiry date before today | red, top of the ladder |
| Margin cover | margin amount ÷ guarantee amount, same currency | none recorded: red · below 25 %: amber · 25 % or more: green |
| Limit use | used ÷ limit | over 100 %: red · 80–100 %: amber |
| Bill age | days since the bill's transaction date, while no payment is recorded for it | 60–89 days: amber · 90 or more: red |
| Collateral cover | collateral market value ÷ (open guarantees + unpaid bills), per currency | below 50 %: red · 50–99 %: amber · 100 % or more: green · no exposure in that currency: not shown |

The thresholds (25 %, 80 %, 60/90 days, 50/100 %) sit in one settings block, so they can change
without touching the rules.

## Decisions from the probe

1. **Expiry:** no guarantee expires in the next 90 days, so the ladder leads with expired guarantees
   and uses month buckets (above).
2. **Bill age:** bills have no maturity date, so a bill is aged from its transaction date while unpaid.
   A bill is paid when the payments list has a payment whose `edcReferenceExtrnl` is the bill's `edcRefExternal`.
3. **Currency:** each amount in its own currency; totals per currency only. The bank's USD local
   amounts are not used (EUR 1,000 shows as USD 72,050).
4. **Status codes:** shown as the bank sends them ("status 12"). A table of meanings can be added
   later in one place; nothing hides or reorders rows by status until it exists.
5. **AML:** the bank has no name-check records. The cockpit shows "No name checks recorded" and no panel.
6. **Group:** one optional line, not a panel.

## BaNCS operations (all GET)

| Part | Operation |
|---|---|
| Guarantees | `GET /tradeFinance/bankGuarantee/issue/list?customerReference=` (paged) |
| Margin | `GET /tradeFinance/bankGuarantee/issue/{bgExternalReference}/marginDetails` |
| Events | `GET /tradeFinance/bankGuarantee/{bgExternalReference}/bgEventsList` (on a guarantee's row, when opened) |
| Export bills | `GET /tradeFinance/exportCollectionBills/list?CustId=` |
| Bill payments | `GET /tradeFinance/exportCollectionBills/payments/list?CIFId=` |
| Limits | `GET /riskManagement/limit/details` (paged; `limitonno` is "customer" or "customer:name") |
| Limit alerts | `GET /riskManagement/limitAlert/{customer}` |
| Collateral | `GET /collateral/list?BusinessStatus=1&CustomerReference=` (an error "no data found" means none) |
| Lines of credit | `GET /loc/lineOfCreditList/{customer}` |
| Group | `GET /riskManagement/fetchGroupStructureDetails?customerReference=` (an error "no data found" means none) |

Headers: `entity: GPRDTTSTOU`, `userId: 1`, `languageCode: 1`. No access token is needed on the demo
bank; when one is set, it goes in the `Accesstoken` header and is never logged. Dates come in two
forms: `DD/MM/YYYY` (guarantee start and expiry, next review) and `YYYYMMDD` (limits, bills,
lines of credit). One parser takes both.

The customer filters above were checked on 2026-12-09: 14 guarantees and 14 bills for 146020, and
4 payments for 100202. All 8 payments in the bank link to a listed bill.

Our side: Flask and one page, run in Build & run's preview. No database: every page view reads the
bank, with a short in-memory cache (5 minutes) so one customer is not fetched twice in a row.

## Tests

Unit tests on the rules with fixed answers (no bank): margin cover at 0, 24 and 25 %; limit use at 79,
80, 100 and 101 %; a bill at 59, 60, 89 and 90 days, and one that is paid; collateral cover per currency
with a currency that has no exposure; the expiry buckets on their edges; customer 100202's two names
staying one customer; and totals that never mix currencies. The pipeline runs `compileall` then `pytest`.

## Demo customers

| Customer | Why |
|---|---|
| 100202 SREELATHA MANDA | every panel has data: 6 guarantees, 6 bills, 25 limits, 26 collateral items, 15 lines of credit |
| 146020 SAI KRISH | the most trade activity: 14 guarantees, 14 bills |
| 124611 ABC ELECTRIC WORKS | 23 guarantees, and the only group (GALL Petro Group) |
| 146025 MANASA H | no collateral: shows cover as red |

The demo bank's export bills were sent between 2014 and 2023, so every unpaid one is 90 days or
older and shows red. That is the data, not a bug.

## Later (not in version 1)

Bank writes, for example raising a guarantee's margin, each held until a person approves it, as in
the fraud radar.
