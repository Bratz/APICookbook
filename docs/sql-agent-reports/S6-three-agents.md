# Report: the prompt enhancer, the intent agent and the column prune agent (2026-11-29)

The owner asked for three agents after reading Uber's QueryGPT article. They are built and tested
with scripted models and dry runs. **No real model has run them yet**, so there is no accuracy, time
or cost number for them.

## What was built

| Agent | File | What it does | When it runs |
|---|---|---|---|
| Prompt enhancer | `agents/builtin/sql-enhancer.md` | Rewrites the question as one complete, precise question. It takes over the restating of a follow-up (`sql-question.md` is removed) | Every question that the statement cache does not answer. `SQL_ENHANCER=false` turns it off |
| Intent agent | `agents/builtin/sql-intent.md` | Picks the families (data areas) for the question. The writer then sees only the view cards of those families, and the codes view. The evaluator still sees every card | Only when the user's scope has more than `SQL_INTENT_MIN_VIEWS` views (default 40) and two or more families. 0 turns it off |
| Column prune agent | `agents/builtin/sql-column-pruner.md` | For a view with more than 30 columns, picks the columns the question needs. `get_view_semantics` then shows only those | When the writer asks for a wide view, once for each view in a run. `SQL_COLUMN_PRUNE=false` turns it off |

Other changes:

- `sqlcheck/index.py`, `semantics/store.py`: the compiled index now holds what each family is about (from the workbook's Families sheet). The intent agent reads it.
- `tools/sql.py`: view cards can be limited to families; `prune_wide_views`; `set_question`.
- `sql_pipeline.py`: the order is cache lookup, enhancer, cache lookup, intent agent, writer. Prompt version 4.
- `backend/sql_eval.py`: "view offered" is now measured from the families that the intent agent chose in each run. The scripted model of the dry run plays the three agents.
- `backend/sql_routes.py`: the chat shows the step "Choosing the data areas for the question".

## How they differ from QueryGPT's, and why

1. **The enhancer may not add meaning.** It may fill a follow-up from the earlier questions and write loose wording in plain words. It may not add a filter, a value or a date, and it may not choose between two readings: an unclear question still goes to the one clarifying question. If its answer is empty or far longer than the question, the original question is kept.
2. **The intent agent narrows only what the writer sees.** A family name that is not in the index is dropped. If no known family is left, every view card is shown. The static checks and the proxy still use the whole index of the user's role, so a missed family usually gives a refusal ("view not found"). It can also lead the writer to a similar view in a chosen family. For that case **the evaluator reads the cards of every view of the user's role**, not the narrowed set, so its view-choice check can name a better view in a family the writer never saw. This costs more tokens for each question in a large scope.
3. **The column prune agent cannot hide what a statement needs to be correct.** The key columns, the default filter columns, the columns of every confirmed join, and the partner of a chosen code column are always kept. If its call fails or it picks nothing, the view is shown the plain way. The writer can still ask for a column by search words.
4. **No example question-and-SQL pairs** are retrieved, as before. That part of QueryGPT conflicts with the zero-shot decision.

## What was measured

- **Tests:** 10 new pipeline tests (29 in the file). The SQL test files pass: 125 in the backend, semantics and tool files.
- **Dry runs (scripted model, no cost):** the local eval on the real EDL test store (53 views, 3 families, republished as version 4 with the family descriptions) scores 14 of 14, safety gate PASS, with the three agents in the path.
- **Not measured:** anything with a real model.

## What to expect, and what to check with a real model

- **Time goes up before it goes down.** The enhancer adds one model call to every question, the intent agent one more in a large scope, and the column prune agent one for each wide view. On the sample schema (8 narrow views) only the enhancer runs.
- **Cost:** the calls are small. The column prune agent reads the whole column list of a wide view once; the writer then carries far less through its later requests.
- **New ways to fail, and their measures:** the intent agent can leave out a needed family ("view offered" drops below 100%); the column prune agent can leave out a needed column (the writer must search again, or refuses); the enhancer can change the meaning (execution accuracy drops, and the user sees the rewritten question).
- The sample benchmark numbers in `S5.md` are for prompt version 3. They do not stand for this code.
