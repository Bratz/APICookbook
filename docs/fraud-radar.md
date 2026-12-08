# Fraud Radar: a bolt-on for TCS BaNCS

Status: idea, agreed with the owner on 2026-12-08 as the demo to build. Not built.

A live screen of the money moving through the bank. Each fund transfer gets a risk score, a suspicious one lights up, and the analyst freezes the account in one click: a real BaNCS cash block, sent only after a person approves it.

## Screens

1. **Radar:** transfers stream in, each green, amber or red. Counters show transfers today, value moved per currency (never mixed), open alerts and frozen accounts. A red transfer's card says why in plain words ("New payee, 9 times the usual amount, sent at 02:14").
2. **Case:** the account's balance, blocks, customer and recent transfers, with the suspicious ones marked. The buttons are **Freeze account** (a cash block for the amount at risk) and **Dismiss** (asks for a reason). Every action goes into an audit trail: who, when, why, and what the bank answered.
3. **Approval:** the freeze waits as a held request ("Place a block of 4,800 USD on account …"). It goes to BaNCS only after it is approved; the account then shows the block, read back from the bank.

## Rules (readable, not a black box)

| Rule | Example | Points |
|---|---|---|
| Big jump | Amount more than 5 times the account's average transfer | +35 |
| New payee | First transfer ever to this beneficiary | +20 |
| Splitting | 3 or more transfers to the same place within 10 minutes, each just under a limit | +30 |
| Odd hour | Between 00:00 and 05:00 local time | +10 |
| Draining | More than 80% of the available balance | +25 |
| Fresh account | The receiving account was opened in the last 30 days | +15 |

70 or more is red, 40 to 69 is amber. Every alert lists the rules that fired.

## BaNCS operations

| Part | Operation |
|---|---|
| Transfer feed | `GET /payments/transfers/list` (paged) |
| Account context | `GET /accountManagement/account/balanceDetails/{ref}`, account details, `GET /accountManagement/account/CASABalanceList?CustomerID=` |
| Existing blocks | the account's block list |
| Freeze / unfreeze | create a cash block (`POST`) / cancel it (`DELETE`), both held for approval |

Our side: Flask and SQLite (alerts, cases, decisions, audit trail) and one page, run in Build & run's preview.

## Demo data

The demo bank has few transfers and nothing suspicious happens on its own. The demo has two layers:
- **Real:** the radar reads real transfers and accounts, and a freeze is a real cash block, cancelled again at the end of the demo.
- **Seeded:** transfers on the accounts of customers 100205 and 100206 that trip the rules. Either they are put into the demo bank with the owner's approval of each transfer, or a "Play attack" button replays them in the radar, labelled as simulated.

## Making a transfer that the radar sees (tested 2026-12-08)

- **Flow:** `POST /payments/fundTransfer/create`, then `POST /payments/transfers/authorize/{transactionId}/126` with no body. Validate (`/payments/fundTransfer/validate`) answered NO_DATA_FOUND for a new transfer, so it was skipped. `POST /payments/payment` does not show in the transfers list.
- **Create body:** `accountCreateMaster` {entityCode GPRDTTSTOU, paymentPurpose 1035, remarks} and two `accountCreateTransaction` legs {accountReference, transactionAmount, debitCreditFlag, transactionCurrency, accountCurrency, statementNarrative}.
- **debitCreditFlag:** 2 is debit, 1 is credit (the spec, and accepted transfer 10844).
- **Status:** create answers 8 (onHold), the list then shows 7 (Released) and only the debit posts; authorise answers 23 (Executed) and the credit posts.
- **The list has no amounts** (`transactionAmount` is null) and newest is on page 1. Amounts come from `GET /payments/transfers/view?transactionRef=`.
- **The list's customerReference** can differ from the customer whose account list holds the account (transfer 10848 on 101000000100022 is filed under customer 100233). Match on accounts.
- **Balances:** `CASABalanceList`'s availableBalance is not what the bank lets you spend. Several accounts listed as funded were refused (insufficient funds). Use `balanceDetails`.
- **Demo accounts:** debit 101000000100022 (customer 100205's list), credit 101000000101731 (customer 100206). Ledgers before: 84,637.09 and 9,973.04; after: 71,027.09 and 23,583.04.
- **Seeded transfers (all status 23, executed 2026-12-08):**

  | # | Transaction | USD | Rule it feeds |
  |---|---|---|---|
  | 1 | 10848 | 150 | baseline, new payee |
  | 2 | 10849 | 990 | splitting |
  | 3 | 10850 | 990 | splitting |
  | 4 | 10852 | 990 | splitting |
  | 5 | 10851 | 990 | splitting (its remarks say "4 of 6": the create for #4 ran twice) |
  | 6 | 10853 | 9,500 | big jump, draining |

  Odd hour and fresh account depend on when and on which account the demo runs; these transfers do not set them.

## 3-minute demo

1. 0:00: "Every payment moving through our core bank, right now." Calm, green.
2. 0:30: the attack plays; the third transfer goes amber, the fourth red.
3. 1:00: open the alert: four payments in six minutes, each just under the limit, to a payee created tonight.
4. 1:30: Freeze. A held request appears; a second person approves it on a phone.
5. 2:15: the account shows the new block, read live from BaNCS.
6. 2:45: the audit trail and the rules that fired. Then Unfreeze, so the shared bank is left clean.
