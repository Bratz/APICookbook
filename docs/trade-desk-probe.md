# Trade Desk 360: the probe (2026-12-09)

Trade Desk 360 is a proposed cockpit for a corporate customer's trade finance: guarantees, export
bills, limits, collateral and lines of credit on one page. Before any design, a probe checked which
of the demo bank's calls return real data.

The probe made **43 GET calls and no other kind of call** (3 of them checked the customer filters for the brief), with no access token (the demo bank does not
need one). Every answer is kept on disk, so a rerun does not call the bank again.

## What has data

| Area | Call | Answer |
|---|---|---|
| Bank guarantees | `tradeFinance/bankGuarantee/issue/list` | 87 guarantees, 16 customers, 5 currencies |
| Guarantee margin | `…/issue/{ref}/marginDetails` | yes for all 5 tried (for example 50 % margin, USD 500 on USD 1,000) |
| Guarantee events | `…/{ref}/bgEventsList` | yes for all 5 tried (1 or 2 events each) |
| Export collection bills | `tradeFinance/exportCollectionBills/list` | 39 bills, 11 customers, 5 entities |
| Export bill payments | `…/exportCollectionBills/payments/list` | 8 payments |
| Limits | `riskManagement/limit/details` | 181 limits; 80 in use, 7 over their limit |
| Limit alerts | `riskManagement/limitAlert/{customer}` | yes for all 5 tried (4 to 28 alerts) |
| Collateral | `collateral/list` (BusinessStatus 1) | 4 of 5 customers (1 to 26 items each) |
| Lines of credit | `loc/lineOfCreditList/{customer}` | 4 of 5 customers (1 to 15 each) |
| Group structure | `riskManagement/fetchGroupStructureDetails` | 1 of 5 customers (124611, in "GALL Petro Group") |
| AML name check | `tradeFinance/amkNameCheckList` | **empty** (0 records) |

## The customers to build on

Five customers appear in three or four areas, so the cockpit has something to show for each:

| Customer | Name in the bank | Guarantees | Export bills | Bill payments | Limits | Limit alerts | Collateral | Lines of credit |
|---|---|---|---|---|---|---|---|---|
| 100202 | SREELATHA MANDA (and AMAL FARAJ*) | 6 | 6 | 4 | 25 | 28 | 26 | 15 |
| 146020 | SAI KRISH | 14 | 14 | 3 | 9 | 4 | 1 | 1 |
| 146048 | RASHID KHAN | 3 | 1 | 1 | 5 | 4 | 1 | 1 |
| 124611 | ABC ELECTRIC WORKS | 23 | 1 | 0 | 6 | 4 | 1 | 0 |
| 146025 | MANASA H | 5 | 5 | 0 | 3 | 7 | 0 | 1 |

\* The bank gives customer 100202 two names in different records. The cockpit should show the
customer number with the name, and not merge on names.

## What the data does not support, and what to decide

1. **The 0–90 day expiry ladder would always be empty.** No guarantee expires in the next 90 days:
   82 run past 2027, and 5 (all customer 100206) have already expired. Proposal: show "expired but
   still open" first, then buckets of 0–6, 6–12, 12–24 and 24+ months.
2. **Export bills have no maturity date** (`tenorMaturityDate` is empty on all 39). "Overdue by age"
   cannot be worked out from maturity. Proposal: age a bill from its transaction date while it has no payment.
3. **Amounts in one currency are unreliable.** Each guarantee has a USD amount, but some look wrong:
   EUR 1,000 shows as USD 72,050, and NOK 1,000,000 as USD 100,000. Proposal: show each guarantee in
   its own currency, and total only by currency.
4. **Status codes are numbers with no meaning in the API spec:** guarantee status 1, 2, 6, 10, 12, 17,
   19, 21; bill status 1, 2, 6, 7, 10, 11; limit status 1, 3, 5, 7. The cockpit needs a table of
   meanings, or it shows the codes as they are.
5. **No AML name-check data.** Drop that panel, or show "no name checks recorded".
6. **Group structure exists for one customer only.** Keep it as an optional line, not a panel.

## Next

Agree the six decisions above and the thresholds (margin %, collateral-cover bands), write them into
the brief, then build it with the agent as a project with tests.
