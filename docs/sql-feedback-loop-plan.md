# The semantic layer's feedback loop: plan

Status: plan, 2026-12-15. Stages 1 to 3 are built (the logging, the agent's term and the inbox); the rest is not.

## Intent

Today the semantic layer changes only when an analyst edits it by hand. What users run into is
written down, but nobody sees it in one place, and nothing links it to a fix:

- A refusal, and an answer a user marks as wrong ("This answer is wrong"), go to `queue.jsonl` on the
  VM. The workflow "SQL agent: feedback queue" prints those lines, and `sql_data/edl/from_queue.py`
  turns them into draft test questions. That is the only loop today, and it ends in the test set, not
  in the semantic layer.
- The agent's clarifying questions and the users' answers are not logged by the app at all. They live
  only in the runner's run folders on the sandbox host, for one day.
- A code lookup that finds nothing ("No code value of ACCOUNT_VIEW.PRODUCT_TYPE_VAL matches 'casa'")
  is logged nowhere outside the run.

This plan gives the analysts an inbox on the BA form, built from those signals and grouped by the
term the agent did not know. Each entry leads to the edit that fixes it (a house rule, a column's
meaning, a synonym), and the inbox shows whether the fix worked. A person approves every change: the
loop never edits the semantic layer by itself.

## What 2026-12-15 showed

The CASA questions of that day are the case this plan is for.

| Time (UTC) | What happened | What the loop would have shown |
|---|---|---|
| 06:00–06:08 | "TOTAL CASA BALANCES", asked 5 times. The agent asked what CASA means 4 times; nobody answered in time. | "CASA": 4 clarifying questions, 0 answers, 4 refusals. |
| 07:10, 07:12 | The user answered "Savings + Current" and "Cash Accounts (type 34)". 0 rows, then a refusal. | "CASA": two different answers for one term. |
| 07:17 | Answered "Current + SavingsAcnt" (usage 48 and 40): 1 row. | A third reading of the same term. |
| 08:00 | By hand: ACCOUNT_TYPE_VAL holds 40 and 48, its code id column ACCOUNT_TYPE_CODE is empty in every row, so the agent could never look the values up. | "Broken code link: ACCOUNT_VIEW.ACCOUNT_TYPE_VAL, 0 of 107 rows have a code id." |
| 08:25–08:50 | The owner set CASA = type 40 or 48 (house rule `casa`, semantic version 20). The question was answered with no question asked: 4 currency totals. | The "CASA" entry closes with "fixed by rule casa, version 20", and reopens if the term comes back. |

It took a person reading the encrypted logs and the data by hand to find this. The users' answers also disagreed
three ways, which is why the loop drafts and never publishes.

## The signals

Each signal is one JSON line in the app's log folder (`/data/logs` in `cookbook-sql-app`), written
by plain code. No model is called to collect or group them.

| Signal | Where it is written | New? |
|---|---|---|
| Refusal with its tag (`meaning missing`, `view not found`, `data`, `writer error`) | `queue.jsonl`, source `refusal` | exists |
| "This answer is wrong", with the user's note | `queue.jsonl`, source `user` | exists |
| A clarifying question: its text, options, the term it is about, and the answer or "no answer" | `questions.jsonl`, a new field `asked` on the run's line | new |
| A code lookup that found nothing: view, column, search text (empty when the column has no values at all) | `questions.jsonl`, a new field `misses` on the run's line | new |
| A code link whose code id column is empty in the data | the BA form's checks, at each publish | new |

The term of a clarifying question comes from the agent: `ask_user` gets one optional argument, `term`
("the word of the user's question that is unclear", such as "CASA"). The app falls back to the code
lookup's search text, and then to the restated question. This is the only change on the runner.

## The inbox

A new tab on the BA form, "From the chat", for the role `ba` only. One row per term:

The layout (the counts are an example):

```
CASA                       open   9 questions · 6 clarifying questions (2 answered) · 5 refusals
  Answers given:           "Savings + Current" (1) · "Cash Accounts (type 34)" (1) · "Current + SavingsAcnt" (1)
  Lookups that found nothing: ACCOUNT_VIEW.PRODUCT_TYPE_VAL "casa" (3)
  Questions:               "I WANT TOTAL CASA BALANCES" (4) · "tell total casa balance latest data" (5)
  [Draft a house rule]  [Edit a column's meaning]  [Add a synonym]  [Make a test question]  [Dismiss]
```

- **Grouping** is by the term in lower case, words only (the rule the verified-statement cache already
  uses for questions). A run's terms are the words the agent named when it asked; else the words it
  searched the code lists for and found nothing; a run with none groups by its restated question. Lines logged
  before stage 1 have neither, so they group by question. An analyst can merge two rows ("casa",
  "current and savings") into one, and split them again.
- **Draft a house rule** opens the rule editor with the term as the title and, as a comment, the
  answers users gave. The analyst writes the rule; approving and publishing work as they do today.
- **Edit a column's meaning** and **Add a synonym** open the view editor at the column the lookups
  and the agent's question name.
- **Make a test question** adds the question, with the agent's reading, to a download the existing
  `from_queue.py` reads, so the test set keeps one way in.
- **Dismiss** needs a reason ("not our data", "test question").
- **After a fix**, the row shows what fixed it (rule id, or view and column) and the semantic version
  it went live in. If the same term comes up again after that version, the row opens again, marked
  "came back after version N".

## Broken code links

At each publish, and on the inbox tab, the app counts for every code link how many rows of the view
have a code id. A link with no code id in any row is listed: the agent can never look its values up,
and the checker refuses every value of it. On 2026-12-15 this was ACCOUNT_VIEW.ACCOUNT_TYPE_VAL; it was
removed through `ba_edits.py` and `publish_edits.py`, because the BA form cannot remove a code link.
The plan adds "Remove this code link" to the BA form for links in this list only.

## Numbers

The inbox tab shows, for the last 7 and 30 days: questions, clarifying questions per 100 questions,
clarifying questions left unanswered, refusals by tag, answers marked wrong, and for each fixed term
its counts before and after its fix. These are counts from the log files, with no model.

## Stages

| Stage | What | Where | Check |
|---|---|---|---|
| 1 | Log the clarifying questions and answers (`asked`) and the empty code lookups (`misses`) on the run's line. **Built.** | app (`sql_routes.py`, `sql_proxy.py`) | chat test: a run with a question logs its text, options and answer; an empty lookup is logged once |
| 2 | `term` argument of `ask_user`, one line in the writer's prompt (prompt version 21). **Built.** | runner (`askuser.py`, `sql-writer.md`), runner setup | pipeline test; the prompt version goes up |
| 3 | Inbox endpoint and tab: grouping, merge, set aside, evidence. **Built:** `GET /sql/semantics/inbox`, `POST …/inbox/merge` and `…/inbox/dismiss`, the BA form's "From the chat". "Draft a house rule" opens the new-rule form with the name and title filled in. | app (`sql_routes.py`), BA form (`ba.html`) | chat test: two CASA runs make one row; a row set aside comes back when the term turns up again; a merge moves it |
| 4 | Actions: draft a rule, edit a meaning, add a synonym, make a test question; link a row to its fix; reopen after a publish. | app, BA form | a fixed term that comes back reopens its row |
| 5 | Broken code links: the count at publish, the list, "Remove this code link". | store, BA form | the sample store with one empty code id column |
| 6 | Numbers on the tab. | app, BA form | counts against a fixed log |
| 7 | Retire the public workflow "SQL agent: feedback queue" (it prints users' questions in a public log); `from_queue.py` reads the inbox download instead. | workflows | the workflow file is gone; `from_queue.py` reads the download |

Stages 1 and 3 give the most for the least: the CASA row would have been on the form by 06:10.

## Decisions for the owner

1. **Who sees whose questions.** The inbox shows questions, and questions can hold customer numbers.
   Proposed: role `ba` only, with no user names in the inbox (counts only).
2. **How long the logs stay.** `questions.jsonl` and `queue.jsonl` grow without end today. Proposed:
   90 days, then only the counts.
3. **Users' answers as evidence.** Proposed: shown as counts beside the draft, never put into a rule's
   text by the app.
4. **The public feedback-queue workflow.** Proposed: remove it in stage 7, or now.

## Not in this plan

- Any change to the semantic layer without a person approving it.
- A model that groups the signals or writes the rules. Plain grouping by term comes first; a model can
  be tried when the inbox has more rows than an analyst reads.
- Learning for one user (a user's own meaning of a term).
- The verified-statement cache: it already empties at each new semantic version, so a fix reaches
  every question at once.

## Risks

- **A wrong rule from a wrong answer.** Users answered CASA three ways in one day. The loop shows the
  disagreement and leaves the decision to an analyst.
- **Personal data.** Questions can name customers. The inbox stays behind the `ba` sign-in, and no
  workflow prints it in a public log (the repository is public).
- **Noise.** A test question or a typo makes a row. Dismiss with a reason, and the numbers leave
  dismissed rows out.
- **The term is only as good as the agent's.** When the agent names no term, the row groups by the
  restated question, and an analyst merges rows by hand.
