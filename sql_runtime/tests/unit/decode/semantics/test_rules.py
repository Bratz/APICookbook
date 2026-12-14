"""House rules: an OKF bundle in the store, approved by analysts, published with the semantic version."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from decode.semantics import loader, ossie
from decode.semantics import rules as okf
from decode.semantics.store import SemanticStore, StoreError
from fixtures.sample_schema import sample
from sqlcheck.index import Index, text_hash


@pytest.fixture
def store(tmp_path: Path) -> SemanticStore:
    sample.write_workbook(tmp_path / "w.xlsx")
    store = SemanticStore(tmp_path)
    store.write_drafts(
        loader.load_workbook(tmp_path / "w.xlsx", default_schema=sample.SCHEMA).models
    )
    for view, edit in sample.ANALYST_EDITS.items():
        store.lock(view, "ana")
        store.save_view(view, "ana", edit)
    return store


def family_of(store: SemanticStore, view: str) -> str:
    return next(
        m["name"] for m in store.models().values() for d in m["datasets"] if d["name"] == view
    )


def test_a_new_store_gets_the_currency_rule_as_an_okf_bundle(store: SemanticStore) -> None:
    rules = store.rules()
    assert list(rules) == ["currency-by-currency"]
    meta, body = rules["currency-by-currency"]
    assert meta["type"] == "Rule" and meta["status"] == "stable" and meta["verified"]
    assert "never added together" in body
    assert (
        (store.rules_dir / "index.md")
        .read_text(encoding="utf-8")
        .startswith('---\nokf_version: "0.3"')
    )
    assert "currency-by-currency moved from the agent prompts" in (
        store.rules_dir / "log.md"
    ).read_text(encoding="utf-8")
    store.publish(codes_view="SYS_CODES_V")
    index = store.index()
    assert [r.id for r in index.rules] == ["currency-by-currency"]
    assert index.rules[0].sha256.startswith("sha256:")
    assert (store.published / "v1" / "rules" / "currency-by-currency.md").exists()
    assert Index.from_json(index.to_json()).rules == index.rules


def test_a_rule_is_a_draft_until_approved_and_only_approved_rules_are_published(
    store: SemanticStore,
) -> None:
    with pytest.raises(StoreError, match="lower-case"):
        store.save_rule("Top Level", "ana", {"title": "x", "text": "y"})
    store.save_rule(
        "top-level-limits",
        "ana",
        {
            "title": "Only top-level limits are added",
            "text": "A total of limits adds only limits with no parent, or a sub-limit counts twice.",
            "scope": ["view:ACCT_MASTER_V"],
        },
    )
    with pytest.raises(StoreError, match="take the lock"):
        store.save_rule("top-level-limits", "ben", {"title": "x", "text": "y"})
    assert store.rules()["top-level-limits"][0]["status"] == "draft"
    store.publish(codes_view="SYS_CODES_V")
    assert [r.id for r in store.index().rules] == ["currency-by-currency"]  # the draft stays out

    store.approve_rule("top-level-limits", "ana")
    meta = store.rules()["top-level-limits"][0]
    assert meta["status"] == "stable" and meta["verified"][-1]["by"] == "ana"
    store.publish()
    assert [r.id for r in store.index().rules] == ["currency-by-currency", "top-level-limits"]


def test_a_rule_with_a_problem_cannot_be_approved(store: SemanticStore) -> None:
    store.save_rule(
        "bad-scope", "ana", {"title": "x", "text": "Some text.", "scope": ["family:nothing"]}
    )
    assert store.rule_problems()["bad-scope"] == [
        "the scope 'family:nothing' names no family or view"
    ]
    with pytest.raises(StoreError, match="cannot be approved"):
        store.approve_rule("bad-scope", "ana")
    store.save_rule("bad-ref", "ana", {"title": "x", "text": "Use #field:BRANCH_V.NOT_THERE."})
    assert store.rule_problems()["bad-ref"] == [
        "#field:BRANCH_V.NOT_THERE names no column of a view"
    ]


def test_a_rule_pinned_to_a_model_is_held_when_the_model_changes(store: SemanticStore) -> None:
    family = family_of(store, "BRANCH_V")
    store.save_rule(
        "branch-rule",
        "ana",
        {"title": "Branches", "text": "About branches.", "semantic_model": f"{family}.yaml"},
    )
    store.approve_rule("branch-rule", "ana")
    meta = store.rules()["branch-rule"][0]
    assert meta["semantic_model"] == f"../{family}.yaml" and meta[
        "semantic_model_version"
    ].startswith("sha256:")
    store.publish(codes_view="SYS_CODES_V")
    assert "branch-rule" in [r.id for r in store.index().rules]

    store.lock("BRANCH_V", "ana")
    store.save_view("BRANCH_V", "ana", {"use_when": "Use for branches and their cities."})
    assert store.rule_problems()["branch-rule"] == [
        f"the model {family} changed after the rule was approved: approve it again"
    ]
    with pytest.raises(
        StoreError, match="live rule branch-rule"
    ):  # live: it may not drop out in silence
        store.publish()
    store.approve_rule("branch-rule", "ana")
    store.publish()
    assert "branch-rule" in [r.id for r in store.index().rules]


def test_a_live_rule_leaves_only_when_it_is_retired(store: SemanticStore) -> None:
    store.publish(codes_view="SYS_CODES_V")
    store.lock_rule("currency-by-currency", "ana")
    store.save_rule(
        "currency-by-currency", "ana", {"title": "Amounts by currency", "text": "Changed wording."}
    )
    with pytest.raises(StoreError, match="it is a draft"):
        store.publish()
    store.deprecate_rule("currency-by-currency", "ana")
    store.publish()
    assert store.index().rules == ()
    assert store.rules()["currency-by-currency"][0]["status"] == "deprecated"  # the file stays


def test_an_index_from_before_rules_keeps_the_currency_rule() -> None:
    old = Index.from_json({"version": 3, "views": {}})
    assert [r.id for r in old.rules] == ["currency-by-currency"]
    assert Index.from_json({"version": 3, "views": {}, "rules": []}).rules == ()


def test_a_file_that_is_not_a_rule_is_left_alone(store: SemanticStore) -> None:
    store.rules()
    (store.rules_dir / "README.md").write_text("no header", encoding="utf-8")
    (store.rules_dir / "glossary.md").write_text(
        okf.dump({"type": "Glossary"}, "terms"), encoding="utf-8"
    )
    assert list(store.rules()) == ["currency-by-currency"]


# --- Metric concepts: the approved query surface of a metric ---------------------------------------


def with_a_metric(store: SemanticStore) -> None:
    store.lock("TXN_JOURNAL_V", "ana")
    store.save_metric(
        "TXN_JOURNAL_V", "ana", "TOTAL_AMOUNT", "SUM(AMOUNT)", "The sum of the amounts."
    )


CONCEPT = {
    "type": "Metric",
    "title": "Total amount",
    "text": "Amounts are summed by day and institution only; an account total belongs to the balance views.",
    "metric": "total_amount",
    "dimensions": ["TXN_JOURNAL_V.INST_ID", "TXN_DT"],
    "default_time_dimension": "TXN_DT",
}


def test_a_metric_concept_limits_how_the_published_metric_may_be_cut(store: SemanticStore) -> None:
    from sqlcheck import checks

    with_a_metric(store)
    store.save_rule("total-amount", "ana", CONCEPT)
    meta = store.rules()["total-amount"][0]
    assert meta["type"] == "Metric" and meta["metric"] == "TOTAL_AMOUNT"
    assert meta["dimensions"] == ["TXN_JOURNAL_V.INST_ID", "TXN_JOURNAL_V.TXN_DT"]
    assert (
        meta["semantic_model"] == f"../{family_of(store, 'TXN_JOURNAL_V')}.yaml"
    )  # its metric's model
    store.approve_rule("total-amount", "ana")
    store.publish(codes_view="SYS_CODES_V")
    index = store.index()
    metric = index.views["TXN_JOURNAL_V"].metrics[0]
    assert metric.dimensions == ("INST_ID", "TXN_DT") and metric.default_time == "TXN_DT"
    assert metric.concept == CONCEPT["text"] and index.rules_for()[0].id == "currency-by-currency"
    assert Index.from_json(index.to_json()) == index
    assert (store.published / "v1" / "rules" / "total-amount.md").exists()

    inside = "SELECT m.TXN_DT, SUM(m.AMOUNT) AS t FROM TXN_JOURNAL_V m WHERE m.INST_ID = '1' GROUP BY m.TXN_DT"
    outside = "SELECT m.ACCT_NO, SUM(m.AMOUNT) AS t FROM TXN_JOURNAL_V m GROUP BY m.ACCT_NO ORDER BY m.ACCT_NO"
    assert checks.static_checks(inside, index).ok
    report = checks.static_checks(outside, index)
    assert report.failed() == ["metric_dimensions"]
    assert "not by ACCT_NO. Amounts are summed by day" in report.failures[0].message
    # Without the metric, the same breakdown is free: the concept limits the metric, not the view.
    assert checks.static_checks(outside.replace("SUM(m.AMOUNT)", "COUNT(*)"), index).ok


def test_a_metric_concept_with_a_problem_cannot_be_approved(store: SemanticStore) -> None:
    with_a_metric(store)
    store.save_rule(
        "bad",
        "ana",
        {**CONCEPT, "dimensions": ["NOT_A_COLUMN"], "default_time_dimension": "AMOUNT"},
    )
    assert store.rule_problems()["bad"] == [
        "TXN_JOURNAL_V has no column NOT_A_COLUMN",
        "the default time dimension AMOUNT must be one of the dimensions",
    ]
    store.save_rule("none", "ana", {**CONCEPT, "metric": "NO_SUCH"})
    assert store.rule_problems()["none"] == ["metric names no metric of the model: NO_SUCH"]
    with pytest.raises(StoreError, match="cannot be approved"):
        store.approve_rule("none", "ana")


def test_a_live_metric_concept_is_held_when_its_model_changes_and_leaves_only_when_retired(
    store: SemanticStore,
) -> None:
    with_a_metric(store)
    store.save_rule("total-amount", "ana", CONCEPT)
    store.approve_rule("total-amount", "ana")
    store.publish(codes_view="SYS_CODES_V")
    store.save_view("TXN_JOURNAL_V", "ana", {"use_when": "Use for money movements."})
    assert "changed after the rule was approved" in store.rule_problems()["total-amount"][0]
    with pytest.raises(StoreError, match="live concept of the metric TOTAL_AMOUNT"):
        store.publish()
    store.deprecate_rule("total-amount", "ana")
    store.publish()
    assert (
        store.index().views["TXN_JOURNAL_V"].metrics[0].dimensions == ()
    )  # the metric stays, unlimited


def test_a_draft_from_ossie_0_2_is_moved_to_0_3_and_its_approved_concept_stays_approved(
    store: SemanticStore,
) -> None:
    with_a_metric(store)
    store.save_rule("total-amount", "ana", CONCEPT)
    store.approve_rule("total-amount", "ana")
    family = family_of(store, "TXN_JOURNAL_V")
    path = store.draft / f"{family}.yaml"
    # Write the family the way 0.2.0.dev0 did, and pin the concept to that text, as an approval then did.
    old = ossie.load(path.read_text(encoding="utf-8"))
    old["version"] = ossie.OLD_VERSION
    entities = [*old.get("relationships", [])]
    for dataset in old["datasets"]:
        entities += [dataset, *dataset["fields"]]
    for entity in entities:
        for ext in entity.pop(ossie.EXTENSIONS, []):
            entity.setdefault("custom_extensions", []).append(
                {"vendor_name": ext["vendor_name"], "data": json.dumps(ext["data"])}
            )
    old_text = ossie.dump(old)
    assert "custom_extensions" in old_text
    path.write_text(old_text, encoding="utf-8")
    rule = store.rules_dir / "total-amount.md"
    meta, body = okf.parse(rule.read_text(encoding="utf-8"))
    rule.write_text(
        okf.dump({**meta, "semantic_model_version": text_hash(old_text)}, body), encoding="utf-8"
    )

    fresh = SemanticStore(store.root.parent)
    model = fresh.models()[family]
    assert model["version"] == ossie.OSSIE_VERSION and ossie.schema_errors(model) == []
    assert "custom_extensions" not in path.read_text(encoding="utf-8")
    assert any(ossie.get_ext(r) for r in model["relationships"])  # the extension data came through
    assert fresh.rule_problems()["total-amount"] == []
    assert f"{family} moved from Ossie 0.2.0.dev0 to 0.3.0.dev0" in (
        fresh.rules_dir / "log.md"
    ).read_text(encoding="utf-8")
