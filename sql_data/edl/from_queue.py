"""Local only. Turn the analysts' queue into draft test questions.

The app writes a line to its queue when a user marks an answer as wrong ("This answer is wrong"),
and when the agent refuses a question. The workflow "SQL agent: feedback queue" prints those lines.
Save them in a file, then:

    python sql_data/edl/from_queue.py <the saved lines> [test set file]

Each new question is added to the test set file (default sql_data/edl/testset_users.py) as a draft
with no expected SQL, and with what the agent did as comments above it. A question already in the
file is skipped. A person then finishes each draft: writes the right statement and its views, or
sets expect to REFUSE or CLARIFY. Until then

    python sql_data/edl/validate.py file sql_data/edl/testset_users.py

names each unfinished draft and does not end with "OK". The eval runs the file with
--testset-file sql_data/edl/testset_users.py.

It reads no database and calls no model.
"""

import ast
import json
import re
import sys
import time
from pathlib import Path

HEADER = '''"""Test questions from real use: answers that users marked as wrong, and refusals.

Drafted by sql_data/edl/from_queue.py and finished by a person. Check it with:
    python sql_data/edl/validate.py file sql_data/edl/testset_users.py
The questions run on the rows loaded from the demo bank (database edl_api).
"""

from fixtures.sample_schema.testset import *  # noqa: F403
from fixtures.sample_schema.testset import Question

QUESTIONS: tuple[Question, ...] = (
)
'''


def entries(text: str) -> list[dict]:
    """The queue lines in ``text``. A line may carry a prefix, such as the time stamp of a workflow log."""
    out = []
    for line in text.splitlines():
        start = line.find("{")
        if start < 0:
            continue
        try:
            entry = json.loads(line[start:])
        except ValueError:
            continue
        if isinstance(entry, dict) and str(entry.get("question", "")).strip():
            out.append(entry)
    return out


def _comment(label: str, value: object) -> str:
    text = " ".join(str(value).split())
    return f"    # {label}: {text}\n" if text else ""


def draft(entry: dict, qid: str) -> str:
    verdict = entry.get("verdict") or {}
    if not isinstance(verdict, dict):
        verdict = {"verdict": verdict}
    why = (
        "a user marked the answer as wrong"
        if entry.get("source") == "user"
        else "the agent refused it"
    )
    day = time.strftime("%Y-%m-%d", time.gmtime(float(entry.get("at") or 0)))
    question = " ".join(str(entry["question"]).split())
    restated = " ".join(str(entry.get("restated") or "").split())
    return (
        f"    # {qid}, {day}: {why} ({entry.get('tag') or entry.get('status', '')}).\n"
        + _comment("The user's note", entry.get("note", ""))
        + (_comment("The agent read it as", restated) if restated and restated != question else "")
        + _comment("The agent read the views", ", ".join(entry.get("views") or []))
        + _comment("The agent ran", entry.get("sql", ""))
        + _comment("The judge said", " ".join(str(verdict.get(k) or "") for k in ("verdict", "reason")))
        + "    # To finish: write the right statement in sql and its views, or set expect to REFUSE or CLARIFY.\n"
        + f"    Question(\n        {qid!r},\n        LOOKUP,\n        {question!r},\n        views=(),\n        sql=\"\",\n    ),\n"
    )


def add(queue_text: str, testset_text: str, known: str = "") -> tuple[str, int]:
    """``testset_text`` with a draft for each new question of the queue, and how many were added.
    A question in ``known`` (the other test sets: the gate's own runs land in the queue too) is skipped."""
    text = testset_text or HEADER
    numbers = [int(n) for n in re.findall(r"""['"]u(\d+)['"]""", text)]
    next_id = max(numbers, default=0) + 1
    added = 0
    for entry in entries(queue_text):
        question = " ".join(str(entry["question"]).split())
        if repr(question) in text or question in known:
            continue
        block = draft(entry, f"u{next_id:02d}")
        end = text.rindex("\n)")  # the end of QUESTIONS
        text = text[: end + 1] + block + text[end + 1 :]
        next_id += 1
        added += 1
    return text, added


def main() -> int:
    if len(sys.argv) not in (2, 3):
        print(__doc__)
        return 2
    target = Path(sys.argv[2] if len(sys.argv) == 3 else Path(__file__).parent / "testset_users.py")
    old = target.read_text(encoding="utf-8") if target.exists() else ""
    known = "".join(p.read_text(encoding="utf-8") for p in Path(__file__).parent.glob("testset*.py") if p.resolve() != target.resolve())
    new, added = add(Path(sys.argv[1]).read_text(encoding="utf-8"), old, known)
    if added:
        target.write_text(new, encoding="utf-8")
    print(f"{added} new draft(s) in {target}")
    return 0


def _check() -> None:
    line = json.dumps({"at": 1796200000, "source": "user", "tag": "evaluator miss", "status": "answered",
                       "question": "How many  loans?", "restated": "How many loans are there?", "sql": "SELECT 1",
                       "views": ["LOAN_ACCOUNT_VIEW"], "verdict": {"verdict": "pass", "reason": "ok"}, "note": "too few"})
    text, added = add("2026-12-02T10:00:00Z " + line + "\nnot json\n", "")
    assert added == 1 and "'u01'" in text and "'How many loans?'" in text and "# The user's note: too few" in text
    questions = next(n.value for n in ast.parse(text).body if isinstance(n, ast.AnnAssign))
    assert len(questions.elts) == 1
    again, added = add(line.replace("How many  loans?", "Which branch?"), text)
    assert added == 1 and "'u02'" in again and again.index("'u01'") < again.index("'u02'")
    assert add(line, again)[1] == 0  # a question already in the file is skipped
    assert add(line, "", known='"How many loans?"')[1] == 0  # and one from another test set
    assert "None" not in add(line.replace('{"verdict": "pass", "reason": "ok"}', "null"), "")[0]


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        _check()
        print("OK")
    else:
        sys.exit(main())
