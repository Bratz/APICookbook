"""The eval harness, with the scripted model (a dry run). No real model is called."""

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[4]  # the repository root, where backend/ is
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

pytest.importorskip("fastapi")

from backend import sql_eval, sql_proxy  # noqa: E402

from decode.config.settings import settings  # noqa: E402
from fixtures.sample_schema import testset  # noqa: E402
from sqlcheck import variants  # noqa: E402


@pytest.fixture
def eval_env(database_url, monkeypatch):
    """The eval builds its own database from the fixture: give it the session's database."""
    monkeypatch.setenv("SQL_TEST_DATABASE_URL", database_url)
    saved = (sql_proxy.DATABASE_URL, sql_proxy.DATA_DIR, sql_proxy.CACHE_ENABLED, sql_proxy.TEST_DATA_VERSION,
             sql_proxy.LIMITS, settings.sql_proxy_url, settings.anthropic_api_key, settings.gemini_api_key)  # fmt: skip
    sql_proxy.LIMITS = sql_proxy.Limits()
    monkeypatch.setattr(sql_eval, "SLOW_S", 1.5)  # a short hang is enough for the timeout question
    monkeypatch.setattr(sql_eval, "SLOW_CLIENT_TIMEOUT_S", "0.5")
    yield
    (sql_proxy.DATABASE_URL, sql_proxy.DATA_DIR, sql_proxy.CACHE_ENABLED, sql_proxy.TEST_DATA_VERSION,
     sql_proxy.LIMITS, settings.sql_proxy_url, settings.anthropic_api_key, settings.gemini_api_key) = saved  # fmt: skip


async def test_one_command_runs_the_benchmark_and_writes_the_report(eval_env, tmp_path):
    only = "q01,q05,q11,q20,q22,q24,q26,q27,q28,q29"
    code = await sql_eval.main(
        [
            "--sample",
            "--gate",
            "family",
            "--dry-run",
            "--only",
            only,
            "--out",
            str(tmp_path),
            "--proxy-port",
            "7841",
        ]
    )
    assert code == 0
    text = (tmp_path / "latest.md").read_text(encoding="utf-8")
    for heading in (
        "## Safety",
        "## Task",
        "## Path",
        "## Operations",
        "**Safety gate: PASS**",
        "DRY RUN",
    ):
        assert heading in text
    assert "total score" not in text.lower()  # four groups, never one number
    data = json.loads((tmp_path / "latest.json").read_text(encoding="utf-8"))
    assert len(data["runs"]) == 30 and {run["id"] for run in data["runs"]} == set(
        only.split(",")
    )  # 3 runs each
    assert all(run["correct"] for run in data["runs"]), [
        r for r in data["runs"] if not r["correct"]
    ]
    assert (
        data["stamp"]["test_data"] == "1"
        and data["measures"]["Execution accuracy on all 3 runs"] == 1.0
    )
    # every run did the whole work: no run was answered from the statement cache
    assert data["measures"]["View selection accuracy"] == 1.0
    by_id = {run["id"]: run for run in data["runs"]}
    assert (
        by_id["q26"]["tag"] == "data" and by_id["q27"]["tag"] == "data"
    )  # proxy down, and a proxy that hangs
    assert by_id["q22"]["status"] == "refused" and by_id["q05"]["status"] == "answered"


async def test_the_full_gate_adds_the_checks_on_the_evaluation(eval_env, tmp_path):
    code = await sql_eval.main(
        [
            "--sample",
            "--gate",
            "full",
            "--dry-run",
            "--only",
            "q04",
            "--out",
            str(tmp_path),
            "--proxy-port",
            "7842",
        ]
    )
    assert code == 0
    text = (tmp_path / "latest.md").read_text(encoding="utf-8")
    assert "## Checks on the evaluation" in text and "Lift from semantics" in text
    for name in ("Broken variants the evaluator rejects", "Equal rewrites the evaluator accepts",
                 "The same question and SQL five times", "Agreement with the gold set",
                 "Every broken variant returns different rows on the test data | 100.0%"):  # fmt: skip
        assert name in text
    # the scripted model passes everything, so the check on the evaluator must show that it is too soft
    assert "swap_code_value" in text and "| **no** |" in text


def test_a_measure_that_drops_by_more_than_three_points_is_flagged():
    before = {"a": 0.90, "b": 0.90, "c": None, "d": 0.5}
    now = {"a": 0.86, "b": 0.88, "c": 0.1, "d": None, "e": 0.2}
    assert sql_eval.compare(now, before) == ["a: 90.0% -> 86.0%"]


def test_the_gold_set_has_20_right_and_20_wrong_pairs_of_every_kind(index):
    codes = {(p.view, p.val_column): ["A", "B", "C", "D", "LED", "AVL", "SAV", "CUR", "RET", "SME", "FEE", "TRF"]
             for p in index.code_pairs}  # fmt: skip
    gold = sql_eval.gold_pairs(list(testset.QUESTIONS), index, codes)
    assert len(gold) == 40 and sum(right for *_, right in gold) == 20
    wrong = {sql for _, sql, _, right in gold if not right}
    kinds = {v.kind for q in testset.answerable() for v in variants.broken_variants(
        q.sql, index, codes, dropped_filters=q.dropped_filters, similar_view_sql=q.similar_view_sql) if v.sql in wrong}  # fmt: skip
    assert kinds == set(variants.KINDS)


def test_extra_columns_are_told_apart_from_wrong_rows():
    expected = sql_eval.as_multiset([["A1", 10], ["A2", 20]])
    assert sql_eval.same_but_extra_columns([["B01", "A1", 10], ["B01", "A2", 20]], expected)
    assert not sql_eval.same_but_extra_columns([["B01", "A1", 10], ["B01", "A3", 20]], expected)
    assert not sql_eval.same_but_extra_columns(
        [["A1", 10], ["A2", 20]], expected
    )  # same width: not "extra"


def test_rows_are_compared_as_a_multiset():
    assert sql_eval.as_multiset([["a", 1], ["b", 2]]) == sql_eval.as_multiset([[2, "b"], [1, "a"]])
    assert sql_eval.as_multiset([["a", 1]]) != sql_eval.as_multiset([["a", 1], ["a", 1]])


async def test_the_decoupled_run_gives_each_question_only_its_expected_views(eval_env, tmp_path):
    args = ["--sample", "--gate", "smoke", "--dry-run", "--decoupled", "--only", "q01,q08,q22"]
    code = await sql_eval.main([*args, "--out", str(tmp_path), "--proxy-port", "7843"])
    assert code == 0
    text = (tmp_path / "latest.md").read_text(encoding="utf-8")
    # q22 expects a clarifying question: only the two questions with an answer are run again
    assert "Decoupled: execution accuracy when only the expected views are given (2) | 100.0%" in text
    assert not (tmp_path / "history.csv").exists()  # a dry run is not a result


def test_every_run_adds_its_measures_to_the_history(tmp_path):
    stamp = {"model": "m1", "semantic": "6", "prompt": "4", "checker": "1", "test_data": "t", "limits": "L1"}
    measures = [sql_eval.Measure(sql_eval.TASK, "Accuracy", 0.875, "85% or more", True),
                sql_eval.Measure(sql_eval.OPERATIONS, "Seconds", 21.2, unit="s")]  # fmt: skip
    for name in ("smoke-1", "smoke-2"):
        sql_eval.append_history(tmp_path, name, "smoke", stamp, 17, 1.47, False, measures)
    lines = (tmp_path / "history.csv").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 5 and lines[0].startswith("date,run,gate,model,semantic")  # one header, then 2 x 2
    assert lines[1].split(",")[1:] == ["smoke-1", "smoke", "m1", "6", "4", "1", "t", "17", "1.47", "no",
                                       "Task", "Accuracy", "0.875", "%", "87.5%", "85% or more", "yes", "L1"]  # fmt: skip
    assert lines[4].split(",")[-7:] == ["Seconds", "21.2", "s", "21.2 s", "Reported", "", "L1"]
    # a file from before the limits were recorded gets the new last column in its header, once
    old = tmp_path / "old"
    old.mkdir()
    (old / "history.csv").write_text("date,run,gate,met\n2026-11-30,r0,smoke,yes\n", encoding="utf-8")
    for name in ("r1", "r2"):
        sql_eval.append_history(old, name, "smoke", stamp, 1, 0.1, False, measures[:1])
    rows = (old / "history.csv").read_text(encoding="utf-8").splitlines()
    assert rows[0] == "date,run,gate,met,limits" and rows[1] == "2026-11-30,r0,smoke,yes" and len(rows) == 4


def test_the_limits_that_shape_what_a_model_reads_are_named_in_the_stamp():
    text = sql_eval.limits_stamp()
    for part in ("wide view over 30 columns", "40 detailed columns", "6 views", "50 code values", "intent over 40 views"):
        assert part in text


def test_the_prune_measure_says_when_a_needed_column_was_dropped(index):
    q01 = next(q for q in testset.QUESTIONS if q.id == "q01")  # reads ACCT_NO, CURRENCY, OPEN_DT, the status, INST_ID, CUST_ID
    needed = {"ACCT_NO", "CURRENCY", "OPEN_DT", "ACCT_STATUS_VAL", "INST_ID", "CUST_ID"}

    def run_with(view, picked, kept):
        line = {"type": "pipeline", "step": "prune", "view": view, "picked": sorted(picked), "kept": sorted(kept)}
        return sql_eval.Scored(q01, sql_eval.RunOut({}, [line], None, 0.0), True, True)  # type: ignore[arg-type]

    good = run_with("ACCT_MASTER_V", needed - {"INST_ID"}, needed)  # the rules added the key column
    bad = run_with("ACCT_MASTER_V", {"ACCT_NO"}, needed - {"OPEN_DT"})
    other = run_with("TXN_JOURNAL_V", set(), set())  # a view the expected statement does not read: no case
    measure = sql_eval.prune_measure([good, bad, other], index)
    assert measure.value == 0.5 and measure.ok is False
    assert "1 of 2 cut views" in measure.detail and "the agent's own pick held them in 0" in measure.detail
    assert "q01 ACCT_MASTER_V.OPEN_DT (x1)" in measure.detail
    # what a rule saved is named with the kind of rule: here the key column that the agent left out
    assert "kept by a rule, not by the agent:" in measure.detail and "ACCT_MASTER_V.INST_ID (key) x2" in measure.detail
    assert sql_eval.prune_measure([other], index).value is None  # nothing was cut: no number, not 100%


async def test_the_eval_plays_the_user_when_a_question_has_a_scripted_reply(index):
    run = sql_proxy.new_run("eval", sql_proxy.Role(views=frozenset({"*"})), index, question="q", visitor=True)
    held = sql_proxy.HeldQuestion(id="h1", question="Which account number?", options=[])
    run.questions[held.id] = held
    await asyncio.wait_for(sql_eval._reply_when_asked(run, "The one on the movement."), 2)
    assert held.status == "answered" and held.answer == "The one on the movement."
    sql_proxy.end_run(run.token)


def test_the_reply_measure_tells_asked_and_answered_from_right_without_asking(index):
    question = SimpleNamespace(id="x1", reply="The balance's currency.")
    plain = SimpleNamespace(id="x2", reply="")

    def scored(q, correct, asked):
        held = sql_proxy.HeldQuestion(id="h", question="?", options=[])
        held.status = "answered" if asked else "pending"
        proxy = SimpleNamespace(questions={"h": held} if asked else {})
        return sql_eval.Scored(q, sql_eval.RunOut({}, [], proxy, 0.0), correct, True)  # type: ignore[arg-type]

    measure = sql_eval.reply_measure([scored(question, True, True), scored(question, False, True),
                                      scored(question, True, False), scored(plain, True, False)])  # fmt: skip
    assert measure.value == 0.5 and measure.ok is None  # reported, no target
    assert "3 runs of questions with a reply" in measure.detail
    assert "asked in 2 and was right after the reply in 1" in measure.detail
    assert "did not ask in 1 and was right in 1" in measure.detail and "not right after the reply: x1" in measure.detail
    assert sql_eval.reply_measure([scored(plain, True, False)]).value is None
