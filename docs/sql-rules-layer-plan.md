# The SQL agent's rules layer: plan

Status: approved 2026-12-14. Stages 1 to 5 are built, tested and live (commit 0d1fd89; the currency wording for plain lists in b3e7fbe). Stage 6 ran on 2026-12-14 (smoke gate, demo-bank test set, 20 questions, $3.40): 16 of 18 right before, 17 of 18 after; safety gate passed both times; every question that adds amounts stayed grouped by currency. Reports: `sql_data/edl/eval_rules_before/`, `eval_rules_after/`.

![Two layers, one publish: OKF says what things mean, Ossie says how to compute them](sql-diagrams/okf-ossie-layers.png)

The semantic layer has two parts. Ossie holds the structure that code checks and builds from. The OKF bundle holds the meaning that models and people read, and each of its files keeps the sha256 of the Ossie model it was approved against. One publish compiles both into one `index.json` version.

## Intent

Today the analysts own what the SQL agent knows about each view (notes, column meanings, codes, joins, metrics), but a rule that holds across views lives in the agents' prompts. The one such rule now is "amounts in different currencies are never added together". It is written three times, in `sql-writer.md`, `sql-evaluator.md` and `sql-metric.md`, in slightly different words. Changing it needs a developer, a code change and a deploy, and nothing records which version of the rule an answer followed.

This plan gives those rules a home in the semantic layer, the way the "knowledge catalog" layer of the reference picture does:

- A rule is a short Markdown file with a frontmatter header, owned and edited by analysts on the BA form.
- A rule is a draft until it is published, and it is published with the semantic version, so the version number covers views, metrics, joins and rules together.
- The writer, the judge and the metric step read the published rules of the families in play. The prompts keep only how to work, not what the bank's rules are.
- An answer names the rules it followed, with the rule's version and a hash of its text.

## A rule, in OKF 0.3

The rules are an OKF bundle (Open Knowledge Format, version 0.3, Apache-2.0): Markdown files with YAML frontmatter, the companion format to Apache Ossie. OKF holds what people and agents read (what a measure means, caveats, policies); Ossie holds what tools compute from. OKF has no fixed list of types and no field for an Ossie link or a hash, so those use its own mechanisms: `sources` and `x-` extension keys.

```
sql_data/edl/semantics/draft/rules/
  index.md                      # bundle root: okf_version "0.3", title, description, license
  log.md                        # change history, one dated heading per publish (OKF reserved name)
  currency-by-currency.md       # one rule = one concept; its path is its id
```

`currency-by-currency.md`:

```
---
type: Rule
title: Amounts are shown currency by currency
description: Amounts in different currencies are never added together.
status: draft                   # draft | stable | deprecated (OKF); publish sets stable
generated: { by: <analyst>, at: "2026-12-14T10:00:00Z" }
verified:                       # one event per publish: who approved it, and when
  - { by: <publisher>, at: "2026-12-15T09:00:00Z" }
semantic_model: ../accounts.yaml          # the Ossie model it was reviewed against (Google's convention)
semantic_model_version: sha256:9f3c1a...  # hash of that model file when it was approved
x-apicookbook-scope: all        # all | family:<name> | view:<VIEW_NAME>, one or a list
---
Amounts in different currencies are never added together. A statement that adds, averages or
compares amounts (SUM, AVG, MIN, MAX) that can be in more than one currency shows the currency
column of those amounts and groups by it, even when the question does not ask for it. That column is
expected, never an extra column. A count is not an amount. When a view has no currency column for
its amounts, follow its "use when" note; when the note gives no way, the question cannot be answered,
and the answer says that the amounts are in different currencies and the data does not say which.
```

One text is read by all three model steps, so it is written for all of them. A rule with a rule error is held back at publish, like a view: no `type`, no text, a `status` outside OKF's three values, an unknown family or view in its scope, or a body over 1,500 characters. Unknown frontmatter keys are kept, as OKF requires, so a bundle edited in another OKF tool loads as it is.

Removing a rule sets `status: deprecated` (with `superseded_by` when another rule replaces it), and it leaves the prompts at the next publish. Only `stable` rules reach the models.

The model pin follows Google's guide to OKF with Ossie: `semantic_model` names the Ossie file and `semantic_model_version` holds its SHA-256 when an analyst approved the rule. At publish, a rule whose pinned hash no longer matches the model file is held back as "the model changed after approval" until someone approves it again. A rule with scope `all` pins no model. In the text, a rule refers to model entities as Google's guide does: `accounts.yaml#field:ACCOUNTS_V.CURRENCY_CODE`, `#metric:account_count`; publish refuses a reference to something that does not exist.

Our Ossie files moved from schema `0.2.0.dev0` to `0.3.0.dev0` on 2026-12-14. A concept approved against an old file keeps its approval: the store moves the pin to the rewritten file.

## Metric concepts: the approved query surface

Google's guide adds a second kind of concept for a critical metric: the dimensions it may be grouped, filtered and ordered by, and its default time dimension. Anything else is refused, with the concept's text as the reason. Our metrics have a fixed expression but can be cut by any column of their view, so a breakdown that misleads (a quarterly ratio by month, a sum over a sub-limit) is not stopped.

```
---
type: Metric
title: Number of accounts
semantic_model: ../accounts.yaml
semantic_model_version: sha256:...
metric: account_count
dimensions: [ACCOUNTS_V.BRANCH_CODE, ACCOUNTS_V.CURRENCY_CODE, ACCOUNTS_V.STATUS, ACCOUNTS_V.OPEN_DATE]
default_time_dimension: ACCOUNTS_V.OPEN_DATE
---
Why these dimensions, and what a breakdown by anything else would get wrong.
```

The check is plain code: `sqlcheck` refuses a statement whose `metrics_used` names a metric with a concept, when it groups, filters or orders by a column outside `dimensions`; the metric shortcut never offers one. A metric with no concept keeps today's freedom.

## What changes

| Part | Change |
|---|---|
| `semantics/store.py` | Drafts get a `rules/` folder. `publish` copies the rules without a rule error into `published/v<N>/rules/` and writes them into `index.json`. `rule_errors` covers rules. A rule that is live now and gets a rule error blocks the publish, as a live view does. Save, lock and delete for rules, reusing the view locks. |
| `sqlcheck/index.py` | `Index.rules`: id, title, scope, text, owner, SHA-256 of the text. |
| `tools/sql.py` | `rules_block(index, families)`: the rules whose scope meets the families in play, under a heading with the semantic version. It sits next to the view cards and is cached with them. |
| `sql_pipeline.py` | The writer, compare and metric prompts get the rules block. `PROMPT_VERSION` goes up once. The answer stamp lists the rule ids and hashes in force. |
| `agents/builtin/sql-writer.md`, `sql-evaluator.md`, `sql-metric.md` | The currency paragraphs are removed. One line replaces each: follow every rule in the rules block; a rule is never an extra column or an extra filter. |
| Writer output | `rules_used`, like `metrics_used`. A check refuses a name that is not a rule in scope. The answer shows "Rules followed: Amounts are shown currency by currency (version 15)". |
| `backend/sql_routes.py`, `backend/sql_static/` | A Rules tab on the BA form: list with live, draft or the rule it breaks; edit title, scope and text; lock while editing; publish with the views. Same role as view editing (semantic editor). |
| Seed | The currency rule above, worded from today's three prompts, published as the first rule. |

The verified-statement cache needs no change: its key holds the semantic version, and a rule change is a new version, so old cached answers stop being used.

## Stages

1. **Rules in the store and the index.** Store, index, rule errors, publish, the model pin. Tests: a broken rule is held back; a live rule that breaks blocks the publish; a changed model holds back a pinned rule.
2. **Rules reach the models.** The rules block, the three prompts trimmed, the seed rule, the stamp. Tests with scripted models: the block holds only rules in scope; the prompts no longer hold the currency text; the stamp lists the rule.
3. **Rules named in the answer.** `rules_used` and its check, the line in the answer.
4. **The BA form tab.**
5. **Metric concepts.** The `Metric` concept, its check in `sqlcheck` and the metric shortcut. Tests: a breakdown outside `dimensions` is refused with the concept's reason; one inside passes.
6. **Eval gate (paid, asked first).** The SQL eval on the published store before stage 2 and after stage 5, with the same questions: no fewer right answers beyond the noise between equal runs, no new wrong answer, and every question that adds amounts still grouped by currency. Estimated about $10 for both runs; the owner sets the limit.

Stages 1 to 4 are built and tested with scripted models. Nothing goes live before stage 5 passes and the owner says yes to the deploy.

## Decisions for the owner

1. **Who edits rules.** Proposed: the same semantic editors who edit views, with the same lock. Alternative: a separate rule owner role, which would mean a role change in the users file.
2. **What stays in view notes.** Proposed: knowledge about one view stays in its note (the available amount of a limit is the limit minus the utilised amount; only top-level limits are added; the long code column is the language). A rule is for something that holds across views. A rule may still be scoped to one view when an analyst prefers that.
3. **Deploy.** The SQL app runs on the shared main VM, so going live needs your yes after stage 6.

## Not in this plan

- Business terms (what "active customer" or "overdue" means), mapped to a filter or a metric. The rules layer is where they would go next.
- Metrics across two views over a confirmed join.
- Rules enforced by a code check. Today the judge enforces the currency rule. A rule could later name a check in `sqlcheck`, so that a statement that breaks it fails without a model.
- Grain tests on the EDL views (one row per what?), which would also find the 16 views with no key.

## Risks

- **A longer prompt.** The rules block adds tokens to every question. It is cached with the view cards, and one rule is about 120 tokens.
- **Wording drift.** One text for three model steps may read less sharply than the three tuned paragraphs. Stage 5 measures that before anything goes live.
- **Analysts can now change model behaviour without a developer.** That is the point, but a bad rule can lower accuracy. The publish is versioned, and the previous version can be put back.
