# Exposing the EDL in a sandbox for agents: decisions and plan

Status: E0 to E3 are built on a developer machine, as drafts (2026-11-30); E4 onwards is not started; three decisions are open · It follows `docs/sql-agent-plan.md`, which built the SQL agent on a made-up sample schema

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
| A model for a deployed agent on the EDL schema | **Open.** The owner approved one model for local tests only. A deployed agent sends view cards and column meanings to the model on every question | Owner to decide |
| Changes on the shared VM | **Open.** A new container, a Caddy site and a firewall rule need the owner's go-ahead | Owner to decide |
| Who may sign in, and from where | **Open.** Named users only. Open to the internet, or limited to known addresses | Owner to decide |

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

E0 to E3 are built on a developer machine. Everything that holds a real name (the map, the rows, the semantic files, the test set) is under `sql_data/`, which git ignores. Nothing is deployed.

| Milestone | State | What exists | What is missing |
|---|---|---|---|
| E0. Field map | Draft | A map for five core views: accounts, balances, movements, customers and the code lists. It was checked against real answers of the demo bank, and the owner answered six questions on it | A review, column by column, by a person who knows the bank. Most columns have no API source (see the table below) |
| E1. Database and load job | Partly done | One command fills the five core views in a local PostgreSQL. A second run makes no call and gives the same checksum for every table | Invented rows for the other views. Movements of deposit and loan accounts. Three operations of the map for each account |
| E2. Semantic layer | Draft | Four families published locally (55 views) with zero rule errors. The input errors of the workbook are listed | A model drafted the analyst text. No analyst has reviewed it |
| E3. Test set | Done for the core views | 17 questions. Each of the 15 expected statements passes checks 1 to 10 and returns rows, with no model | Questions on the other views |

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

### What was learned

- **The code lists load in full, and their ids agree with the EDL.** Every account status in the loaded rows finds its description through the code list.
- **The account key exists in the APIs,** but only in one operation. About 1 account in 7 has no such row and cannot be loaded.
- **A movement has no id in the APIs.** The load job invents one: a number inside each account, from the oldest row, so that a rerun gives the same ids.
- **Few customers have accounts.** About 1 listed customer in 15 has one, the first hundreds of the customer list are internal users, and no operation lists all accounts. Finding customers with accounts cost more calls than loading them.
- **A full load would be about 9,600 GET calls** on a shared demo bank. A sample is the right size for a test.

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

## What is not known

- **If the field map is right.** A draft exists (see "Progress"). Nobody who knows the bank has reviewed it column by column.
- **Why the bank's counts disagree.** The counts of customers and accounts differ between operations.
- **Why some accounts have no key row.** About 1 in 7 of the accounts that were tried.
- **Capacity of the shared VM.** What PostgreSQL and the SQL app add has not been measured.
- **Time on the serving host.** The 30-second target was met in GitHub Actions on the sample schema. It has not been measured on the sandbox host or on the real schema there.
- **What the sandbox team plans.** This plan does not assume that they will provide any of the five items.

## Risks

- **A stand-in drifts from the real EDL.** Tables built from a workbook can differ from the views that BaNCS ships. E6 exists to find that.
- **The field map is wrong in places.** A wrong map gives data that looks real and is not. The map is reviewed by a person, and E3 checks answers against API calls.
- **Schema text leaves the network on every question.** That is true for any hosted model. It needs the owner's approval for the deployed case, not only for local tests.
- **A model drafts the analyst text.** Drafts are useful, and they are wrong in places. Only an analyst's confirmation makes them a contract.
- **The workbook has input errors.** The loader reports them (repeated attributes, views with no key, relationships that name a missing column). Each one removes a view or a join from the agent until its owner corrects it.
- **One more app on a shared VM.** A failure or a load peak there can touch the other apps.
