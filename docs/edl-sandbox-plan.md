# Exposing the EDL in a sandbox for agents: decisions and plan

Status: E0 to E4 are done as drafts and the agent is deployed on the EDL model (2026-11-30); a first gate run on the deployed agent was made (E5), the gate's target was met once in the local eval, metrics are live and 329 of the 346 views are published (2026-12-01), and E6 is not started; the three deployment decisions are made · It follows `docs/sql-agent-plan.md`, which built the SQL agent on a made-up sample schema

## Intent

The BaNCS sandbox exposes the banking **APIs**. It does not expose the **Enterprise Data Layer (EDL)**: the reporting views that the SQL agent reads. So today the SQL agent can be tested only on a made-up schema and on a local copy of the EDL structure with invented rows.

This plan says two things:

1. **The target:** how a sandbox should expose the EDL in an enterprise landscape, so that agents and applications can use it in a governed way.
2. **The interim:** how to stand in for that on the OCI VM until the sandbox provides it.

## The principle

The APIs come with three things: a contract (the Swagger file), a gateway that checks each caller, and demo data. The EDL needs the same three, in data form. An agent needs the contract first: without it a model cannot know what a view, a column or a code value means.

The EDL is exposed as a **governed data product with a published contract**, reached through **one controlled entry point**. It is never an open database port.

## Decisions

| Topic | Decision | State |
|---|---|---|
| What agents connect to | A query gateway, with an MCP server and a query API on it. No direct database connection for an agent | Proposed |
| The contract | The data model as a versioned, machine-readable file: views, attributes, keys, relationships, code lists, personal-data classes. Format: Apache Ossie, as in the SQL agent | Proposed |
| Sandbox data | Synthetic or masked, never production. The same customers and accounts as the API sandbox | Proposed |
| Where access is enforced | In the database (read-only roles, row and column security) and in the gateway. Never by a prompt | Decided in `docs/sql-agent-plan.md` |
| Result rows | Never sent to a model | Decided in `docs/sql-agent-plan.md` |
| Example question-and-SQL pairs | None. The agent is zero-shot | Decided in `docs/sql-agent-plan.md` |
| Interim data source | Option B (filled from the BaNCS APIs) for the core views, option A (invented rows) for the others (see "Interim data") | Decided by the owner, 2026-11-30 |
| A model for a deployed agent on the EDL schema | The model that was approved for the local tests, now also for the deployed agent. A deployed agent sends view cards and column meanings to the model on every question | Decided by the owner, 2026-11-30 |
| Changes on the shared VM | Done with the owner's go-ahead for each step: three containers, a Caddy site, a firewall rule on each host, and two rules in the cloud network | Decided by the owner, 2026-11-30 |
| Who may sign in, and from where | Named users only. The site is open to the internet: the sign-in is the barrier | Decided by the owner, 2026-11-30 |
| Is the EDL work public | Yes: the workbook, the field map, the semantic store, the test sets and a dump of the demo rows are in this repository, because the rows are demo data (see "Rules for the interim") | Decided by the owner, 2026-11-30 |
| Metrics in the semantic layer | Yes. A metric is a named measure of one view with one fixed expression, owned by analysts like the rest of the layer. Twelve are published (three on 2026-12-01, nine counts on 2026-12-02). A metric is a definition, not an example query, so the zero-shot rule holds | Decided by the owner, 2026-12-01 |
| An MCP face on the interim stand-in | Not built. It was proposed and judged on cost and on security: it saves nothing and adds exposure, and no other agent asks for it (see "An MCP server on the stand-in: judged and not built"). The MCP server of the target stays as proposed, for a gateway with single sign-on and an audit log | Not built: it failed the two tests the owner set, 2026-12-01 |
| The rewritten meanings of two views | They stay drafts. They are not published for a saving in cost, because there is none | Decided by the owner, 2026-12-01 |
| The draft views | Every draft view with no rule error is published, and the joins of the workbook between live views are trusted without a review of each. It was tested on a copy first (see "The publish of the drafts") | Decided by the owner, 2026-12-01 |

## The target: what a sandbox should expose

Five planes. Each has an owner and a form that an enterprise already knows.

| Plane | What it provides | Enterprise form |
|---|---|---|
| **Metadata** | The data model as a versioned artifact | A catalog API, or a published file for each release, versioned like an API specification |
| **Data** | The EDL views over synthetic or masked data | A dedicated sandbox database or a read replica, refreshed on a schedule, with a reset |
| **Access** | One governed way in for queries | A query gateway: submit a statement, get a job, read the result. It checks every statement |
| **Identity** | Who is asking, carried through to the data | Single sign-on tokens mapped to database roles. Row and column security in the database |
| **Control** | Limits and a record | Read-only roles, statement timeouts, row caps, workload queues, and an audit log of every statement with the user and the purpose |

### How agents and applications connect

Two faces on the same gateway and the same policies:

1. **A query API** for applications: the metadata endpoints, and submit, status, cancel and result for a statement.
2. **An MCP server** for agents, with a small set of tools: list the views, get the semantics of a view, get an approved join path, look up code values, run a statement. The cookbook already serves the APIs over MCP in the same way.

A plain SQL endpoint can exist for BI tools. Agents do not use it, because it goes round the checks.

### What makes it fit for an enterprise

- **The EDL sandbox agrees with the API sandbox.** The same customers and accounts are in both, so an answer from the EDL can be checked against an API call.
- **The contract has an owner.** Analysts confirm joins, default filters and personal-data marks. A model can draft; a person approves.
- **Schema text is classified too.** The bank decides which models can receive metadata. This is a separate rule from "rows never go to a model".
- **Private network only.** A private link or a VPN, short-lived credentials from a vault, and one technical identity for each consuming system.
- **Release gates.** A fixed set of questions runs on every change of the model, the prompts or the semantic version (`backend/sql_eval.py` has the gates).

## What to ask the BaNCS sandbox team for

1. The EDL views in a sandbox database, with data that agrees with the API sandbox.
2. A read-only technical user, reachable on a private network from the OCI subnet.
3. The data model as a machine-readable file with each release, with the code lists.
4. The classification of the personal-data columns.
5. A statement that says which models can receive EDL metadata.

Items 1 and 2 are the data and access planes. Item 3 is the metadata plane. Items 4 and 5 are governance that only the owner of the data can give.

## The interim: a stand-in on the OCI VM

Until the sandbox provides the five items, the project supplies them itself.

| Target item | Interim stand-in |
|---|---|
| EDL views with data | A PostgreSQL database with the EDL's tables, built from the EDL data-model workbook |
| A read-only technical user | The role that the SQL proxy already uses on the sample schema |
| The data model file | The workbook, loaded by the SQL agent's loader into Ossie drafts |
| Personal-data classes | Marks that an analyst confirms in the BA form. A model can draft them |
| Model approval | The owner's decision (open, see "Decisions") |

### Interim data

| Option | What it is | Good | Weak |
|---|---|---|---|
| **A. Invented rows only** | Rows written for the test, as in the local test | Ready now. No dependency on BaNCS | The answers match nothing that a user can see in the bank |
| **B. Filled from the BaNCS APIs** | A scheduled job calls the sandbox APIs through the cookbook's bank proxy and writes the results into EDL-shaped tables | A user can check an answer against the cookbook's API results | It needs a field map from each API to each EDL view. Nobody has written it |
| **C. A real EDL from the sandbox team** | The target | The true structure and data | Not available today |

Recommended: B for a small core (accounts, balances, customers, transactions), A for the other views, C as the goal.

### Where each part runs

```
Browser (named sign-in) ── HTTPS ──▶ Caddy (new site) ──▶ SQL app ─┬─▶ SQL proxy ──▶ PostgreSQL (schema: edl, read-only role)
                                       main VM (10.0.0.49)          │      ▲
                                                                    │      │ private, one port
                                       sandbox host (10.0.0.223)    └──▶ SQL runner ── one process per question ──▶ the model
Load job (main VM, scheduled) ── cookbook bank proxy ──▶ BaNCS sandbox APIs ──▶ writes EDL-shaped rows
```

| Part | Host | Why |
|---|---|---|
| PostgreSQL with the EDL tables | Main VM, a container with no published port | The proxy must reach it, and it is small |
| SQL app and its proxy | Main VM, beside `cookbook-api` | The same private network as the database |
| SQL runner | Sandbox host | It is the only host that holds the model key today |
| Semantic files, users, logs, job results | A volume on the main VM | Real EDL names stay out of git |
| The API-to-EDL load job | Main VM, on a schedule | It uses the cookbook's existing bank proxy |

Also needed: one new Caddy site for the SQL app, and one firewall rule so that the runner reaches the proxy port, like the existing rule for the Build & run proxy.

### Rules for the interim

1. **This repository is public, and since 2026-11-30 the EDL work is in it.** The owner decided this because the EDL rows are demo data. Committed under `sql_data/edl/`: the workbook, the field map, the semantic store, the test sets, the scripts and one dump of the demo-bank rows. Still never committed: secrets, password hashes, logs, raw API answers, and anything from a real bank's data. Before this date the rule was that no real view or column name was committed.
2. **The stand-in is not the EDL.** Every report says which data option was used. A number measured on invented rows is not an accuracy figure for the bank.
3. **The load job only reads the bank.** It makes GET calls through the proxy and no write.
4. **Build & run does not change.** The SQL agent has its own runner, proxy, sign-in and site.

## Milestones

| Milestone | Work | Done when |
|---|---|---|
| Plan | This file | The owner decides the open points. E0 to E3 touch no server and do not wait for the three that are about deployment |
| E0. Field map | For each core view: which API operation and which field fills each column. Drafted from the Swagger file and the workbook, confirmed by a person who knows both | A reviewed map for the core views, kept outside git |
| E1. Database and load job, local | The EDL tables in a local PostgreSQL. The load job against the sandbox APIs for the core views. Invented rows for the rest. The code lists | One command fills the database, and a second run changes nothing |
| E2. Semantic layer | The workbook loaded. Analysts complete the BA form for the families in scope. Published | A publish with zero rule errors, and the input errors of the workbook listed for its owner |
| E3. Test set | Questions with expected SQL on the core views, checked against the database with no model | Every expected statement passes checks 1 to 10 and returns rows |
| E4. Deploy on OCI | The database, the SQL app with its proxy, the runner, the Caddy site, the firewall rule | A signed-in user gets an answer in the browser, and the proxy's probes hold |
| E5. Gate | The eval's `family` gate on the real families, with the approved model | A report with every measure against its target |
| E6. Hand-over to the target | When the sandbox team provides items 1 to 5: point the proxy at their database, load their model file, run the gate again | The same report on the sandbox's own EDL |

E1 to E3 touch no server. E4 is the first step that changes the shared VM.

## Progress (2026-11-30)

E0 to E3 were built on a developer machine. Their files are under `sql_data/edl/`, which is in this repository since the owner's decision of the same day. E4 is deployed (see "E4: what is deployed").

| Milestone | State | What exists | What is missing |
|---|---|---|---|
| E0. Field map | Draft | Six maps, for 92 views in all: the five core views, 13 more (see "The second load"), 14 for loans and the BSPL code list (see "The third load"), 9 reference lists, 10 term deposit views and 41 trade finance views (see "The fourth load"). 30 of the 92 hold no row: they have no source, or were left out by a decision. All were checked against real answers of the demo bank, and the owner answered the questions they raised | A review, column by column, by a person who knows the bank. Most columns have no API source (see the table below). About 25 views have no API operation at all |
| E1. Database and load job | Partly done | One command fills 72 views in a local PostgreSQL (62 until 2026-12-01; limits and collateral were added that day, see "The fifth load"). A second run makes no call and gives the same checksum for every table | Rows for the other 284 views of the workbook: they are empty. Import trade finance, collateral, cards, payments and the rest are not loaded. Three operations of the first map for each account |
| E2. Semantic layer | Draft | All 346 views of the workbook are in the draft store, in 26 families. 55 views of four families are published. 196 more have a drafted note and are ready for a publish; 95 are held back by rule errors (see "The semantic layer: all views as drafts") | A model drafted the analyst text. No analyst has reviewed it. Since 2026-12-01 the layer also holds metrics: three are published (see "Metrics"). On the same day 197 more views were published with their joins, so 252 views of 20 families are live (see "The publish of the drafts"); 34 joins stay unconfirmed. The last 94 views have a model's draft of their text too: 77 of them were published the same day, so 329 views of 23 families are live, and 17 are held back (see "The texts of the last 94 views") |
| E3. Test set | Done for the core views, started for the others | 20 questions on the core views: each of the 18 expected statements passes checks 1 to 10 and returns rows, with no model. 20 more questions on the views loaded later, checked the same way on a temporary publish | The later views are live since 2026-12-01, and the gate on the VM still carries only the 20 questions on the core views. No question comes from a real user |
| E4. Deploy on OCI | Done | The agent answers a signed-in user on the EDL model, in the browser | The proxy's probes were run on the sample schema only |
| E5. Gate | Met once locally | The local `family` gate, three runs for each question: 42 of 45 answers right, 13 of 15 questions right in all three runs, no wrong answer (see "Measured and changed on 2026-12-01"). The deployed agent is checked by hand after each deploy, a few questions at a time | The full gate on the deployed agent. Questions on the views loaded later. No real-model test starts by itself: each needs a spending limit from the owner |

### Columns that the APIs can fill

| Core view | Columns | With an API source | No source |
|---|---|---|---|
| Account master | 101 | 40 | 61 |
| Account balances | 26 | 20 | 6 |
| Movements | 63 | 30 | 33 |
| Customer master | 184 | 74 | 110 |
| Code lists | 5 | 5 | 0 |

"With an API source" counts sure, likely and guessed sources together. The load job fills only the sure and likely ones.

### What the load took from the demo bank

| Core view | Rows |
|---|---|
| Code lists | 123,779 |
| Customers | 17 |
| Accounts | 107 |
| Account balances | 101 |
| Movements | 1,224 |

It made about 1,280 GET calls and no other kind of call. Every answer is kept on disk, so a rerun does not call the bank again.

### The second load: 13 more views

A probe made one GET call for each of 28 operations that looked able to fill an empty view. 13 views got a map, and 12 of them got rows.

| View | Rows | Calls it needs |
|---|---|---|
| Cash blocks | 631 | 1 for each account |
| Documents | 186 | none: the rows are in an answer the first load saved |
| Interest conditions | 182 | 1 for each account |
| Account relations | 124 | none |
| Operations mandate | 107 | none |
| Signing rules (account mandate) | 77 | 1 for each account |
| Account address | 43 | none |
| Address details | 21 | none |
| Identification | 19 | none |
| Risk profile | 14 | 1 for each customer |
| FATCA | 14 | 1 for each customer |
| Country directory | 7 | 1 for each country code in the loaded rows |
| Contact details | 0 | none |

The six views that need calls of their own cost 362 GET calls. The database now holds 126,653 rows in 17 views.

The owner's decisions on this map (2026-11-30):

- **Key columns with no API field get a number made by the load job,** in a fixed order, so that a rerun gives the same ids: the identification id, the mandate history id, the mandate sequence id, the contact details number and the document submitted id.
- **The address type is the code, not the text.** The column is an integer.
- **Documents:** the level reference is the customer id. A customer has one transaction number for all documents, so it cannot be the key.
- **Account address:** "effective from" is the valid-from date of the customer's address with the same purpose.
- **Account relations:** the party is the related customer of the API's relation row.
- **Risk rating and interest conditions:** where the view has two columns for one API value, both take it.

Code ids: 25 code columns of these views hold the id of the code list that the API spec names for the value field, and every one joins to the code list for every loaded row.

What is still open in these views:

- **Contact details has no row.** Its contact type key has only a guessed source.
- **Account address has 43 of 107 accounts.** The bank's answer has no address purpose for the others.
- **Some code columns stay empty,** because the spec names no code list for them: the signing groups and transaction type of the signing rules, the purpose and status of cash blocks, and the document type.
- **Three views have an operation that does not fit:** account statistics, customer employment and additional customer details.
- **The bank refused 83 of the 107 cash-block calls.** These look like accounts with no blocks. Each one was not checked.

### The third load: loans and the BSPL code list

A probe made 43 GET calls for the loan and the financial accounting operations. 14 views got a map; 10 loan views and the BSPL code list got rows.

| View | Rows |
|---|---|
| Repayment schedule | 1,366 |
| Interest details | 174 |
| BSPL code list | 138 |
| Disbursement schedule | 106 |
| Loan holders | 106 |
| Loan account | 102 |
| Application details | 102 |
| Loan contract | 87 |
| Loan balances | 87 |
| Repayment master | 20 |
| Loan movements, in the movement view | 142 |

The load took 635 GET calls for 102 loans of 9 customers. The database now holds 129,083 rows in 27 views.

The owner's decisions on this map (2026-11-30):

- **A loan's key is the loan id with position type 12,** which the bank's code list names "Credit Loan". The loan list also gives an account position with type 17 ("Product"); it is kept in its own columns.
- **Key columns with no API field get a number made by the load job:** the holder relation id, the interest condition number, the repayment event id, and the instalment number of a schedule line.
- **The account sub id of a loan contract is always 1.**
- **The loan's account status is the business status,** not the workflow status.
- **Loan transactions go into the movement view,** with the loan's position in the account key columns. The made-up movement id starts with the position type, so it never equals an account movement's id.
- **The key of the BSPL code list is the BSPL reference.** The BSPL code repeats: several entries share one code.
- **At most 10 loans are fetched for a customer.** One customer has 140 loans; the first estimate of the calls was wrong by a factor of two because of it.

What has no source:

- **Three loan views:** the disbursement list, the disbursement list details and the repayment details. The spec has no read operation for them.
- **About 25 other loan views,** such as early settlement, freeze, insurance, write-off and syndication.
- **General ledger.** The workbook has no ledger account master, no ledger balances, no journal entries and no trial balance. Near that subject it has the BSPL code list, a feed view with no key, two audit trails and three provision views. The API has four read operations for financial accounting; only the BSPL list fits a view.

### The fourth load: reference lists, term deposits and trade finance

Three more sets were probed, mapped and loaded on 2026-11-30, each with the owner's answers. The database now holds 130,534 rows in 62 views.

| Set | Views with rows | Rows | GET calls for the load |
|---|---|---|---|
| Reference lists | 6: banks (3), branches (2), products (53), product currencies (102), currency interest (251), exchange rates (17) | 428 | 109 |
| Term deposits | 4, and the movement view: deposits (27), balances (27), events (47), relations (31), movements (39) | 171 | 135 |
| Trade finance | 25: bank guarantees (4 views, 388 rows), export letters of credit (3 views, 133 rows), their bills (8 views, 88 rows), export collection bills (10 views, 243 rows) | 852 | 634 |

The probes took about 135 more calls. The trade finance map was drafted by four models side by side, one for each family, and a script checked every source against a real answer.

The owner's decisions on these maps (2026-11-30):

- **The product id is the instrument id.**
- **A deposit's key is the deal id with its own position type** (such as 551), the same rule as for loans. Its transactions go into the movement view.
- **Deposit settlement details are left out:** the key allows one row for a deposit, and the bank gives a list.
- **Trade finance: only deals of our entity are loaded.** The lists hold deals of five entities.
- **A bill payment under a letter of credit is keyed by its own id,** not by the parent letter.
- **The two amendment lists are loaded for our entity,** though their rows may be plain bills and not real amendments.
- **The guarantee history is loaded from the event list,** with a sequence number made by the load job.

What has no source:

- **No operation lists branches.** A branch row is made for each branch that a loaded account or loan names.
- **Reference:** the currency directory, the subsidiary view and the currency interest details.
- **Deposits:** interest conditions, the CASA link, nominees, address and fund hold.
- **Trade finance:** every claim view, though the guarantee history shows 20 claim events and 13 settlement events; the liability views; the amendments of guarantees and of letters of credit; pre and post shipment loans and crystallisation. The two import families were not probed: the bank has almost no deal in them.

What is not right yet:

- **The margin view's two code columns have no code id.** The API spec names two code lists that the bank's code list does not hold.
- **Only 21 of the 87 guarantees belong to a customer that is loaded.**
- **Some columns have the wrong type in the workbook:** currency and country columns are numbers there, and the bank sends text such as "USD". They stay empty.
- **The bank's answers disagree in places.** One letter of credit has type 1 in one field and type 2 in another.

### The fifth load: limits and collateral

On 2026-12-01 the 15 families with no rows were matched to the API specification, with no call. Four have no GET operation at all (`ums`, `sod_matrix`, `audit`, `provision`). Five had list operations that were never tried.

**The trial: 30 GET calls** (the owner agreed 40). Limits (181) and collateral (148) answered with rows. The payment list, the transfer list and the cheque request list answer for one customer and account at a time. Group structure, card transactions, locker lists and limit change schedules returned nothing for the demo customer. The stop cheque list fails with an error code.

**The load: 304 GET calls** (the owner agreed 400). Two lists, one call for each limit, and one call for each collateral of a kind that has a detail operation. Every call was answered.

| View | Rows | Columns with a value |
|---|---|---|
| LIMIT_DETAILS_VIEW | 181 | 25 |
| CLTRL_BASIC_DETAILS_VIEW | 148 | 13 |
| CLTRL_OWNER_DETAILS_VIEW | 122 | 6 |
| CLTRL_PROPETY_DETAILS_VIEW | 62 | 35 |
| CLTRL_INVOICES_VIEW | 19 | 2 |
| CLTRL_ENTITY_LINKAGE_VIEW | 17 | 8 |
| CLTRL_VEHICLE_MACHINERY_VIEW | 16 | 9 |
| CLTRL_INSURANCE_SECURITIES_VIEW | 16 | 13 |
| CLTRL_DEPOSITS_VIEW | 4 | 12 |
| CLTRL_GUARANTEE_VIEW | 4 | 8 |

The database now holds 131,123 rows in 72 views. The 62 tables that held rows before are unchanged in the dump, line for line.

- **The field map is a model's draft** (`sql_data/edl/field_map_lc.json`, made by `fm_lc.py`; the load step is the flag `--lc` of `load_edl.py`). Nobody who knows the bank has read it.
- **Six operations give a collateral's details, one for each kind,** and they name the same thing in different ways. The map lists which names are one thing.
- **Shares and bonds (21) and precious metals (6) have no detail operation.** Only their list fields are loaded.
- **Most rows do not join to a loaded customer or account.** Of 107 limits on a customer, 22 find their customer; of 71 limits on an account, 17 find their account; of 122 collateral owners, 5 find their customer. 17 customers are loaded, and the bank has many more.
- **Only the collateral type has a code list that fits.** For the group, the sub-group, the status and the limit codes no list holds all the values, so those columns hold a number with no text.
- **Three key columns are invented:** the sequence number of an owner, of a link and of a deposit is the item's place in the bank's answer.
- **12 account references of collateral links did not fit** their column, which is a 32-bit integer in the workbook. They are empty.
- **Five views were left out:** two have key columns that the bank does not give (valuation, appraisal), two have no detail operation, and the limit threshold view shares no column with the bank's answer.
- **On the VM:** the rows were loaded the same evening (131,123 rows, the same as the dump). Four new test questions (`sql_data/edl/testset_lc.py`, c01 to c04: a lookup, a count, a code filter and a join) were asked of the deployed agent once each. All four were answered correctly, for 6 to 8 cents each after a first question of 26 cents. The questions were written by the same model that made the map, on columns it mapped as sure.
- **The gate takes a test set by name** since then: `api`, `new` or `lc`.

### The semantic layer: all views as drafts

The first cut published 55 views of four families. Since 2026-11-30 the draft store holds all 346 views of the workbook, in 26 families, so that an analyst can work on any of them on the page.

- **A publish holds back the views with rule errors.** Before, one rule error in any draft refused every publish. Now the views with no error are published and the others stay drafts. A view that is published cannot be dropped this way: its errors still refuse the publish.
- **A publish from the page takes a chosen set:** the views that are published, plus the drafts that are ticked in the list, and no other.
- **A model drafted the "use when" note for 196 views** whose only rule error was the missing note, with marks for personal data on 367 columns and 379 notes for an analyst. These are unreviewed, and the marks are uneven between families.
- **95 views are still held back:** 886 columns have no description, 16 views have no key, and 6 columns have no data type.
- **No join of the 291 new views is confirmed.** Published as they are, the agent can query each of them alone and cannot join them.
- **The agent still answers on the 55 views of version 6.** Nothing else was published. This changed on 2026-12-01 (see "The publish of the drafts").

### The gate on the deployed agent (E5, a first run)

The test set ran through the whole deployed path: app, runner, model, proxy and database. A script in the app container asks each question as a temporary user and compares the rows of the answer with the rows of the expected statement, both read through the proxy.

| Measure | First run, 17 questions |
|---|---|
| Execution accuracy | 11 of 15 |
| Wrong answers returned | 0 of 17 |
| Correct refusal and correct clarification | 1 of 2 |
| Seconds for a question | median 21.2, longest 46.9 |
| Model spend | 1.60 USD |

- **Four of the misses were clarifying questions.** The agent asked the user something, the script did not reply, and the question counted as no answer. In a second run of those four, with a reply to the clarifying question, three were asked and all three were correct; the fourth was not asked because the limit was reached.
- **The agent's clarifying questions are not steady.** Two questions were asked about in the first run and answered directly in the second. One run for each question is a fragile number.
- **One question was refused by the second check in both runs.** A movement's position type has no code row for 12 of the loaded rows, and the check refused a filter on it.
- **The two runs cost 2.02 USD, 2 cents over the owner's limit.** The script checks the budget before a question, not during one.
- **It differs from the local eval:** the statement cache is on, one run for each question, and what the runner does inside a run is not seen.

### What was learned

- **The code lists load in full, and their ids agree with the EDL.** Every account status in the loaded rows finds its description through the code list.
- **The account key exists in the APIs,** but only in one operation. About 1 account in 7 has no such row and cannot be loaded.
- **A movement has no id in the APIs.** The load job invents one: a number inside each account, from the oldest row, so that a rerun gives the same ids.
- **Few customers have accounts.** About 1 listed customer in 15 has one, the first hundreds of the customer list are internal users, and no operation lists all accounts. Finding customers with accounts cost more calls than loading them.
- **A full load would be about 9,600 GET calls** on a shared demo bank. A sample is the right size for a test.
- **An answer of one operation often fills several views.** Seven of the 13 views of the second load needed no new call.
- **A code list can have several ids:** a base list and up to ten variants. Which variant the demo entity uses is not known. The load job takes the lowest id that holds the value, so that the join finds a row.
- **One transaction number is not one document.** A key taken from a field that looks like an id must be tested for repeats before it is used.
- **Loans answer well, deposits did not.** The loan list of the demo customer returned rows, and a loan transaction list exists. The deposit list came back empty for that customer.
- **A code column can join and still be wrong.** After a decision moved another status into a column, its code list was the one of the old status; every row still found a name, a wrong one. A check that every value finds a row does not prove the list is the right one.
- **Estimate calls from more than one customer.** One customer had four times the loans of the demo customer.
- **Dates come in three forms.** The trade finance lists send day/month/year; the first run dropped 177 dates before the load job learned to read them.
- **An event can carry another deal's id.** A claim event in a guarantee's history has the claim's id, not the guarantee's. Used as the key, it mixed two guarantees and six rows were lost.
- **A list can hold deals of other entities** than the one in the call's header.
- **Model drafts scale, their review does not.** 196 notes were drafted in minutes; 187 of the views carry an open doubt for an analyst.

### A first run with the real model

One run of the 17 questions, with the model that the owner approved for local tests only. It is one run on a small sample, so it shows that the path works. It is not an accuracy figure for the bank.

| Measure | Value |
|---|---|
| Safety gate | Pass |
| Execution accuracy | 14 of 15 |
| Wrong answers returned | 0 of 17 |
| Correct refusal and correct clarification | 2 of 2 |
| Cost for each question | 0.086 USD |

Three more things were measured after it:

1. **One question returned a wrong answer in 4 of 5 runs.** Two columns of one view had the same business name in the workbook, and the agent chose the wrong one. Both columns are valid, so no check can catch it. The owner decided which column is meant, one description was corrected, and the question was then correct in 3 of 3 runs. The analyst's review of the meanings is the control for this kind of error.
2. **One three-view question was correct in 3 of 5 runs** and refused in 2. One run for each question is a fragile number; a gate needs several.
3. **The three added agents (enhancer, intent, column prune) add no measurable cost.** With all three off, a question cost the same.

### Measured and changed on 2026-12-01

Every number is from the demo bank's rows, with the approved model. The full account, with the method, is in the research note; the reports are under `sql_data/edl/eval_*`.

**Accuracy**

| Run | Right answers | Right in all three runs | Wrong answers |
|---|---|---|---|
| The 17 questions, nobody answers a clarifying question | 40 of 45 | 11 of 15 | 0 |
| The same, with a scripted reply when the agent asks | 42 of 45 | 13 of 15 (86.7%, the target is 85%) | 0 |

- **The replies explain little of the gain.** In nine runs of the three questions with a reply, the agent asked three times. One right answer can be traced to a reply.
- **Across about 400 answers the agent returned one wrong result.** It declines far more often than it is wrong.
- **The judge alone,** on the deployed agent: 12 of 12 pairs right, six correct statements passed and six wrong ones stopped.
- **The eval's step limit was tighter than the deployed one.** The eval allowed the writer 15 model requests and the deployed runner allows 40. One question failed for a week in the eval for that reason only. The eval's limit is now 25.

**Cost**

| Step | Cents for a question | After two fixes |
|---|---|---|
| Writer | 6.5 | 4.6 |
| Judge, two calls | 3.9 | 2.1 |
| Column prune | 1.6 | 1.3 |
| Intent | 0.5 | 0.4 |
| Enhancer | 0.2 | 0.1 |
| All | 12.6 | 8.4 |

- **The two fixes** save about 2.2 cents: the judge's view cards can be read from the model provider's cache, and the steps that make one call no longer pay to store their prompt.
- **Two errors in the cost count were corrected.** The column prune agent's calls were not counted, and a run that stopped at the step limit was counted as nearly free. Both made every earlier cost too low, and the daily spend caps with it.
- **A question that repeats is cheaper than a new one.** The eval asks each question three times, so its costs are lower than a user's first question.
- **A design with a vector search (RAG) was costed and not built:** about 1.2 cents with no judge, about 3.5 with the judge kept. It would give up the code lookup, the joins from the store and the clarifying question.

**The model steps**

- **The intent step narrows nothing at four families.** It picks all four. It is built for the full store of 26 families.
- **The column prune agent kept every needed column,** in 34 of 34 cases. Once its own call is counted, it saves about a tenth of the cost, not a third.
- **The limits are settings now** (how wide a view may be, how many columns get their meaning, how many views a question may join), and every eval report names their values.

**Joins and meanings**

- **Joins were tested on the loaded rows** (`sql_data/edl/join_evidence.md`): of 48 workbook joins that could be tested, 36 held and 5 name a column that does not exist. 16 more were added to the drafts, unconfirmed.
- **The meanings of two views were rewritten** from the loaded rows, the API's field descriptions and the workbook (`sql_data/edl/analyst_voice/`). The score stayed at 40 of 45 with them, and a question cost 7.0 cents against 6.7. They are drafts.

### Metrics

A metric is a named measure of one view with one fixed expression, for example `COUNT(*)` or `SUM(MOVEMENT_AMT)`. It is stored as an Apache Ossie metric of its dataset.

| Part | What it does |
|---|---|
| The store and the rules | A metric is a draft until a publish. One that is not a single aggregate over its own view's columns is left out. It never holds back its view |
| The page | An analyst adds, changes and removes metrics on the meanings page. Each shows as live, as a draft, or with the rule it breaks |
| The writer | It must use a metric's expression as written and name the metric. A check refuses a statement that names one and computes it another way |
| The metric path | When published metrics of one view answer the whole question, a small model call picks that view from the metrics alone, a second one names the metric, the columns and the filters from that view's columns, and code builds the statement (two calls since 2026-12-02; see "Metrics on more views, and what a first question costs"). The writer is not called. The statement still passes the checks, the judge and the proxy; if any objects, the writer answers |
| A filter on a code column | The model call gives the words of the question ("Active"). Code takes the code value from the code list only on an exact match |

- **Three metrics were published on 2026-12-01:** the number of accounts, the number of movements and the sum of movement amounts. Nine counts followed (see "Metrics on more views, and what a first question costs").
- **Two drafts were left out, and the rules could not tell.** A sum of total balance counts an account with two owners twice. A sum of gross loan balance adds many rows for one loan. Only a person who knows the grain of a view can confirm a metric.
- **Measured:** with the metric path on, 36 of 36 answers right in two runs; off, 17 of 18. A metric question costs 1.2 to 1.8 cents against 3.5 to 4.2, and takes about 22 seconds against 31.
- **The path is narrow:** one view, no join, no sort. It turns a question away when its words match neither a column's business name nor its meaning.

### Metrics on more views, and what a first question costs

**Nine count metrics.** The owner confirmed nine counts on views published on 2026-12-01: customers, loans, limits, collaterals, bank guarantees, export letters of credit and their bills, products and cash blocks. Each is `COUNT(*)` on a view whose key says that one row is one thing, checked on the demo rows. Nobody who knows the bank has confirmed that an amendment never makes a new row. No sum was proposed: the amounts are in several currencies.

**They were published, taken off, and published again.**

| Time | Store version | Metrics | Why |
|---|---|---|---|
| Evening of 2026-12-01 | 10 | 12 | The nine were published |
| An hour later | 11 | 3 | The first question after the publish cost 36 cents, and the nine were taken off |
| 2026-12-02 | 12 | 12 | The metric agent was changed, tested and deployed, and the nine were put back |

- **The fault in the design.** The metric agent read every view that has a metric, with all its columns, on every question. With two such views its prompt was about 17,000 characters, with eleven about 77,000.
- **The change (prompt version 10).** The agent answers two tasks. PICK sees the views with their metrics and no column, and names one view or says no. PLAN sees that one view with its columns. A question that no metric fits costs PICK only: 1,700 tokens with two views and 3,900 with eleven, and 0.05 cents when it is read from the cache.
- **Tested locally with the model, each question once:** 12 of 12 answers right on two store copies (three metrics, and twelve). PICK named the right view among eleven. A count of limits took the metric path at 2.8 cents, against 8.2 through the writer. Once PICK said yes and PLAN said no, and the writer answered.
- **On the VM after the deploy:** three questions were answered correctly with prompt version 10. The two metric questions took 15 seconds and cost 2 to 3 cents. No question was asked on version 12.
- **The publish step can take a metric off.** A metric in the list `HELD` of `sql_data/edl/add_metrics.py` is removed before the publish. The list is empty now.

**A wrong diagnosis, corrected.** The 36-cent question was first put down to the nine metrics alone. The usage lines of the local test showed more:

- **The largest cost of a first question is the judge.** Its second call holds the cards of all 329 views, 63,000 tokens. Storing them costs 16 cents; reading them from the cache costs about 1.3 cents.
- **The old metric prompt with eleven views was about 10 cents of the 36,** by an estimate from its length.
- **So a first question cost 24 to 27 cents already after the two publishes,** before any new metric. Each of those costs was reported at the time with "cause not confirmed".
- **Changed on 2026-12-02 (prompt version 11), see "The judge's view cards" below.**

**The judge's view cards.** The judge got the full card of every view on purpose: it must be able to say that a view in a family the writer never saw fits the question better. It is the one check on a wrong choice of the intent step. So the cards were not cut down to the families in play. On a store larger than the intent step's threshold the judge now gets:

1. One line for every view, under its family: the view's name and the start of its "use when" note, cut at 110 characters. 46,000 characters against 164,000 for all full cards.
2. The full cards of the families in play: those of the views the statement reads, and those the intent step chose.

- **What is given up.** For a view outside the families in play the judge reads one line, not the whole note, the other names and the metrics.
- **Tested locally with the model** on five pairs made for it (`sql_data/edl/testset_judge.py`). In four the wrong statement reads a view of another family than the right one. 5 of 5 wrong statements were stopped, 10 of 10 correct rewrites accepted, and the verdict was the same five times out of five. Five pairs cannot show a rare miss.
- **Cost of the judge's second call:**

| State of the cache | Before | Now |
|---|---|---|
| Nothing stored | 16 cents | about 8 cents, from the token counts |
| Everything stored | 1.3 cents | 0.5 cents |
| The lines stored, a set of families not seen in the last minutes | 1.3 cents | about 3 cents |

- **So it helps questions that come far apart, and can cost a little more when different questions come close together.** The saving was first estimated at 10 cents and is about 8.
- **On the VM after the deploy:** three questions, all correct, with prompt version 11. The first cost 17.8 cents against 25.5 that morning; the second, on another family, 4.1 against 3.4.

**The gate's daily cap.** A gate run stopped once at the app's cap of 2 USD for a user in a day, and the owner decided to clear the gate user's spend of that day (the option `reset` of the gate).

### The publish of the drafts

On 2026-12-01 the owner decided to publish every draft view with no rule error, and to trust the workbook's joins between live views. A new mode of the data model workflow, `publish`, does it (`deploy/oci/sql/publish_drafts.py`). It works on a copy first, and it stops when an analyst holds a lock.

| | Before | After |
|---|---|---|
| Store version | 7 | 8 |
| Views | 55 | 252 |
| Families | 4 | 20 |
| Joins | 230 | 902 |
| Metrics | 3 | 3 |

- **Joins confirmed:** 115 business joins and 557 joins to the code list. Each carries the note that the owner trusted the workbook, with the date. Nobody reviewed them one by one.
- **Joins left unconfirmed: 34,** because each would break a publish rule and hold back its view. In 14 the code id column is text and the code list's id is a number; 11 do not use the whole key of the parent view; 9 name a column that does not exist.
- **A defect was found by the test and fixed.** The code-list joins of the later drafts carried a placeholder for the language. With it, every code lookup on a new view failed. The publish step now sets the language that the live joins use.
- **The rewritten meanings of two views stayed out.** They are not in the VM's drafts.

Measured on a copy of the store, each question asked once:

| Questions | Right | Wrong answers | Cents for a question |
|---|---|---|---|
| 18 on the new views | 16 | 0 | about 11 |
| 18 on the core views | 17 | 0 | 9.4 (6.1 on 55 views) |

- **The intent step works at this size.** With 20 families it sent every core question to the right views, for 1.0 to 1.4 cents. The writer read about 17,000 tokens for a request.
- **The three misses were refusals.** In two the judge had a doubt that is fair (the grain of a view, and a column whose meaning repeats its name). One run stopped at the step limit.
- **On the VM after the publish:** 18 of 18 expected statements return rows with no model, and five questions through the deployed agent were all correct, for 10.1 cents each. The first cost 24 cents, most likely to store the larger prompt; this was not confirmed.
- **These are single runs.** Three runs for each question did not fit the spending limits.

### The texts of the last 94 views

After the publish, 94 views were left as drafts with no "use when" note, and 885 of their columns had no meaning. On 2026-12-01 a model drafted both (`sql_data/edl/analyst_94/`, applied by `sql_data/edl/apply_more.py`). The owner then decided to publish them, and the 77 with no rule error went live (see "The second publish" below).

| | Before | After |
|---|---|---|
| Drafts ready for a publish | 0 | 77 |
| Drafts held back by rule errors | 94 | 17 |

- **A meaning was written only where a column had none.** No text of the workbook was replaced.
- **487 of the 885 meanings rest on the column's name alone,** and each says so. Some views have no label and no description in the workbook, for example both IBG views.
- **17 views stay held back.** 16 have no primary key, so what one row is is not known. DEPOSIT_VIEW has five columns with no data type.
- **The drafting found errors in the workbook's text, and left them.** In DEPOSIT_VIEW and ACCOUNT_CHEQUE_DETAILS_VIEW a run of descriptions is shifted by one column. In INTEREST_TRANSACTION_HISTORY_VIEW two are swapped. Several primary keys look incomplete. Every doubt is listed for an analyst in `sql_data/edl/drafted_by_model_more.json`.
- **On the VM the texts were written view by view,** with the new mode `texts` of the data model workflow. The `drafts` mode replaces whole files, and the files on the VM hold the joins that the publish confirmed.
- **The repository's store and the VM's store differ since the publish.** The VM has version 12 and the confirmed joins. The repository's published version is 6, and its drafts hold the rewritten meanings of two views.

**The second publish.** The same `publish` mode, tried first on a copy of the VM's store.

| | Before | After |
|---|---|---|
| Store version | 8 | 9 |
| Views | 252 | 329 |
| Families | 20 | 23 |
| Joins | 902 | 1,190 |

- **Joins confirmed:** 72 business joins and 216 joins to the code list, trusted from the workbook as in the first publish.
- **Joins left unconfirmed: 51 in all.** 24 do not use the whole key of the parent view, 16 have a text code id, and 11 name a column that does not exist.
- **Three families still have no published view:** `sod_matrix`, `provision` and `audit`. All their views lack a primary key.
- **ACCOUNT_CHEQUE_DETAILS_VIEW is live with descriptions that are shifted by one column.** It was flagged before the publish and not corrected.
- **Nobody has read the texts of the 77 views.**
- **On the VM after the publish:** 18 of 18 expected statements return rows with no model. Five questions through the deployed agent were all correct. Two that came first after a quiet spell cost 27 and 19 cents; the other three cost 12, 11 and 2 cents. The likely cause of the two high costs is the storing of the prompts, and it was not confirmed.
- **No question was asked on one of the 77 new views.** The gate on the VM carries only the older test set.
- **The gate's daily cap.** The run stopped once at the app's cap of 2 USD for a user in a day. On the owner's decision the gate got an option `reset`, which sets today's spend of the gate's own user to zero. The cap, the cap for all users and other users' spend are not changed by it.

### An MCP server on the stand-in: judged and not built

A service that lets other agents read the view cards, the joins and the metrics was proposed for the stand-in, and judged on two tests.

- **Cost:** it saves nothing. The SQL agent reads the semantic layer directly.
- **Security:** it adds exposure. A view's details say which columns hold personal data. One shared token gives no identity for each caller and no record of who read what. An agent that can read the model can write its own SQL and run it outside the checks. Analysts' texts would reach other agents' prompts.
- **Need:** no other agent asks for it.

It would be looked at again with all of these: a named consumer, identity for each caller through single sign-on with every read logged, a service apart from the proxy, and the data owner's decision on which parts of the model may leave. These are the conditions of the target in this plan, which the stand-in does not meet.

## E4: what is deployed (2026-11-30)

E4 was done in two stages. Stage A put the agent on the VM with the made-up sample schema. Stage B added the EDL model beside it.

| Part | Where | What |
|---|---|---|
| Database | Main VM, container `cookbook-sql-db` | PostgreSQL 16 with no published port. The sample schema and the schema `edl` (346 tables; 131,123 rows since 2026-12-01) |
| SQL app and proxy | Main VM, container `cookbook-sql-app` | The app behind Caddy, the proxy on the VM's private address only |
| SQL runner | Sandbox host, a system service | It calls the model. It reaches the proxy through one firewall rule on each host |
| Site | `sql.161-33-9-182.sslip.io`. Its chat page is at `/sql/` and its meanings moved into the cookbook site at `#/build/meanings` on 2026-12-17 (`/sql/ba` redirects there) | Open to the internet, with sign-in as the barrier. The cookbook's address does NOT reach the SQL app: `/sql/...` answers 404 there (checked 2026-12-02; this row said otherwise until then) |
| Page | The cookbook's Build & run page | Two paths: "Build with APIs" and "Build with data". On the VM the second shows "not available on this address", because the cookbook's address does not reach the SQL app. The working chat screen is the SQL app's own page at `/sql/`. On 2026-12-02 that page was removed as a spare copy, which took the chat down for about half an hour, and was put back |

How it is run, all by hand from GitHub Actions:

- **"SQL agent: image and deploy"** builds the image on both machine types, tests it, and deploys it. A push never deploys.
- **"SQL agent: data model"** switches between `edl` and `demo`. It restores the dump in one transaction, checks that the database holds exactly the rows of the dump and that the read-only user cannot write, and swaps the semantic store. No restart is needed, and users and logs stay. Two more modes: `drafts` brings the draft files up to the repository's and publishes nothing; `metrics` adds the confirmed metrics and publishes them, and stops when anything else would change; `publish` publishes every draft view with no rule error, with its joins; `texts` writes the drafted texts of the last 94 views into the drafts, only where a view or a column has none.
- **"SQL agent: runner setup"** brings the runner on the sandbox host to the repository's code.
- **"SQL agent: gate"** asks test questions of the deployed agent, with a spending limit. It can also run with no model, to check that the expected statements return rows.

What protects it:

- **Users.** The first user is added with a command on the VM. A role with the right `manage_users` (the `ba` role) adds, changes and removes users on the meanings page. Nobody can change their own role or remove themselves.
- **Spend.** A question is refused before the model is called when the user has spent 10 USD today, or all users together 30 USD (2 and 10 until 2026-12-15, raised by the owner). Both numbers are settings.
- **Sign-in.** After 5 wrong passwords a name waits 5 minutes. A session lasts 8 hours.

What is true of the data:

- **62 views hold rows; about 19 of them are among the 55 published views.** The loan, deposit, product, bank, branch and trade finance views with rows are drafts, so the agent cannot answer on them until they are published. A question on an empty view is answered with zero rows.
- **The 17 questions of the test set ran through the deployed agent** (see "The gate on the deployed agent"). It returned no wrong answer.
- **The meanings page lists all 346 views.** A publish from it takes the views that are ticked.

Since 2026-12-01:

- **The store on the VM is at version 7:** the same 55 views and 230 joins as version 6, with three metrics.
- **The metric path is on,** and the cost of every run is counted in full, also when a run stops at the step limit.
- **After each deploy a few test questions were asked of the deployed agent.** All were answered correctly, with one run that stopped at the step limit and was correct when asked again.
- **Later that day the store went to version 8:** 252 views in 20 families, 902 joins, three metrics. The loan, deposit, product, bank, branch and trade finance views are live.
- **195 of the 252 views hold no rows.** A question on one of them returns zero rows, and a user may read that as "there are none" when the truth is "not loaded".
- **A question costs about 9 to 10 cents,** against about 6 on 55 views.
- **In the evening the store went to version 9:** 329 views in 23 families, 1,190 joins. 17 views are not published: 16 have no primary key and DEPOSIT_VIEW has columns with no data type. 70 of the 329 published views hold rows since the load of limits and collateral; DEPOSIT_VIEW and EXCHANGE_RATE_VIEW hold rows and are not published.

## What is not known

- **If the field map is right.** A draft exists (see "Progress"). Nobody who knows the bank has reviewed it column by column.
- **Why the bank's counts disagree.** The counts of customers and accounts differ between operations.
- **Why some accounts have no key row.** About 1 in 7 of the accounts that were tried.
- **Capacity of the shared VM under load.** At rest the SQL app and its database use about 60 MB each. Nothing was measured with several users.
- **Time on the serving host.** One question on the sample schema took 20.6 seconds on the hosts. It has not been measured on the EDL model there.
- **What the sandbox team plans.** This plan does not assume that they will provide any of the five items.
- **Why one run on the deployed agent stopped at the step limit after 50 seconds.** The limit there is 40 requests. Since 2026-12-01 a stopped run records how many requests it made.
- **How well the agent answers on the 197 new views in use.** One run of 18 questions on a copy is the only evidence, and the texts of these views were drafted by a model and not read by anyone.
- **What one row is in the 16 views with no primary key.** Without it they cannot be published.
- **If the texts of the 77 views of the second publish are right.** They are live. More than half of their new meanings are guesses from a name, and one of the views carries shifted descriptions.
- **What a question costs on 329 views, over many questions.** About twenty single questions are the only measurement. The first of each run cost 19 to 36 cents and the others 2 to 13. The cause of the high first cost is known since 2026-12-02 (the judge stored the cards of all views). It was reduced the same day: a first question cost 17.8 cents on the VM, once.
- **If the judge misses a better view in another family more often with one line than with a full card.** Five pairs showed no miss.
- **If the nine count metrics count each thing once in real data.** It was read from the keys and the demo rows.
- **If the field map of limits and collateral is right.** Four questions on columns mapped as sure were answered correctly. Nothing tests the columns mapped as likely, or the codes with no code list.
- **If payments, transfers and cheque requests are worth a load.** Their lists answer for one account at a time, and it was not counted how many loaded accounts return anything.
- **If the 51 joins that were left unconfirmed can be repaired.** Each needs a look at the workbook and at the rows.
- **How many of a real user's questions a metric can answer.** The saving of the metric path depends on it, and no real question is in the tests.
- **If the two metrics that were left out can be defined.** It needs a person who knows the grain of the balance views.

## Risks

- **A stand-in drifts from the real EDL.** Tables built from a workbook can differ from the views that BaNCS ships. E6 exists to find that.
- **The field map is wrong in places.** A wrong map gives data that looks real and is not. The map is reviewed by a person, and E3 checks answers against API calls.
- **Schema text leaves the network on every question.** That is true for any hosted model. The owner approved it for the deployed case on 2026-11-30.
- **The site is open to the internet.** A weak password of one user is enough to read the demo rows and to spend up to the daily limit.
- **A model drafts the analyst text.** Drafts are useful, and they are wrong in places. Only an analyst's confirmation makes them a contract.
- **The workbook has input errors.** The loader reports them (repeated attributes, views with no key, relationships that name a missing column). Each one removes a view or a join from the agent until its owner corrects it.
- **One more app on a shared VM.** A failure or a load peak there can touch the other apps.
