# Trade Desk 360: a trade-finance cockpit for TCS BaNCS

Status: brief, agreed with the owner on 2026-12-09 after the probe (`docs/trade-desk-probe.md`). Built as
the Build & run project `trade-desk-360`. The page design below (added 2026-12-10) is not applied to it yet.

One page per corporate customer: the trade exposure the bank carries for it, whether that exposure
sits inside its limits and is covered by margin and collateral, and what needs action. For a
relationship manager, and for the credit-risk reviewer who signs off. It only reads from the bank:
version 1 makes no write of any kind.

## Screens

1. **Customer picker:** the customers that have guarantees or export bills, by customer number and
   name ("146020 SAI KRISH"). Always the number with the name: the bank gives customer 100202 two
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

## Page design

The page follows **Hallmark's app-screen rules** (a screen someone works in, not a marketing page)
in the **"Ledger" theme**. The reference mockup is `docs/trade-desk-theme.html`: real figures for
customer 146020 as of 30 June 2030, and Hallmark's linter reports it clean (0 FAIL, 0 REFLEX, 0 WARN).
No glassmorphism: no see-through panels, background glow, blur or gradients.

**Theme: Ledger.** The Cookbook's own brand, so the cockpit matches the site that hosts it.

| Token | Light (default) | Dark |
|---|---|---|
| Page / panel | `#f6f6f2` / `#ffffff` | `#141714` / `#1b1f1c` |
| Ink / muted | `#111111` / `#5c5c55` | `#ecebe6` / `#a4a39b` |
| Hairline | `#e6e6e0` | `#2c322e` |
| Accent (primary button, focus, selection only) | `#2b6653` | `#7db8a3` |
| Red / amber / green status text | `#b3261e` / `#7a4f00` / `#2f7d4f` | `#f2a59f` / `#e8c37a` / `#8fd3a8` |

Fonts: Mulish for everything, Newsreader for the customer's name only, JetBrains Mono for references.

**Hallmark rules the page must meet** (Floor rules allow no exceptions):

1. **Tokens only:** every colour and font comes from a token in `:root` or a theme block; no literal
   colour or `font-family` below the token block.
2. **One fixed scale:** spacing on the 4px scale (4, 8, 12, 16, 24, 40); type at a 1.2 ratio
   (12, 14, 16, 19.2, 23px); body text 16px; tables 14px.
3. **Labels are plain:** table heads, field labels and figure labels are the body face, one step
   smaller, in sentence case, with no capitals and no letter-spacing.
4. **No joined strings:** no "·" between values, no dashes in copy ("0 to 6 months", not "0–6"), no
   decorative status dots. Separate values with line breaks, columns or hairlines.
5. **One surface level:** panels with a hairline border and no shadow. Nothing inside a panel has
   its own border or box: figures sit in one row divided by hairlines, tables sit directly on the panel.
6. **Status is words:** every flag is its words on a tint ("No margin recorded", "Unpaid, 60 to 89
   days"), never colour alone.
7. **Accent is restrained:** only the primary button, focus and selection. Data marks (ladder bars)
   are neutral grey, or red for expired.
8. **Controls:** 40px tall with a 44px hit area, and styled states for hover, focus-visible (instant),
   active and disabled. One primary button style on the page.
9. **Tables before cards:** dense tables with tabular numbers. Cells stay on one line (beneficiary
   names may wrap), and a wide table scrolls sideways inside its panel. Below 40rem each row becomes
   a stack of label and value.
10. **Four states per data region:** loading (a skeleton in the shape of the rows), empty (what belongs
    there and how it gets filled), error (what broke and what to do) and full.
11. **Real figures only:** never an invented number, name or sample row. Bank values are shown as the
    bank sends them, including odd ones (a negative "used" on limit 20001, limits with no currency).
12. **Layout:** one top bar (brand, customer picker, as-of date, mode switch, credit note), then one
    container capped at 1440px. Figures, then the ladder beside the guarantees, then bills beside limits,
    then collateral and lines of credit.
13. **Page basics:** `lang`, a title and a meta description; `overflow-x: clip` on `html` and `body`;
    `::selection`, caret and scrollbar colours themed; no motion except 120ms colour changes on controls.
14. **Light first:** light mode by default, dark as an option.
15. **Signature:** the expiry ladder read against the as-of date, with expired-but-open guarantees on top.

**Check:** run Hallmark's linter on the page (`sloplint.mjs <page> --scope app`) and fix every FAIL
and REFLEX before the page is accepted.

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
