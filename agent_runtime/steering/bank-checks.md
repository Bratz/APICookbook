<!-- The house's banking checks, owned by the owner, not by the model. Read-only in a run, at /steering/bank-checks.md. The independent test writer turns each check that applies to a build into a test (docs/build-acceptance-tests-plan.md, part C). Add one line each time a review or a banker finds a gap. -->

# Bank checks

These hold for any build that shows or changes bank data, unless the task says otherwise. Each is one
test, named `test_bank_<number>_...`.

1. A low-balance or overdraft flag applies to deposit accounts (current, savings), not to loans. For a
   loan a negative balance is the amount owed, not an overdraft.
2. Amounts in different currencies are never added into one total, and a ranking never compares them.
3. Every amount shown equals the bank's to the cent, with its currency.
4. When two operations give different figures for the same balance, the app says so for that account
   and shows the other figure too, rather than showing one of them as the balance. The test finds an
   account where the bank's two operations differ and looks for both figures on screen for that account;
   when none differ, it cannot check.
5. A count the app shows ("7 flagged") equals the number of rows it describes.
