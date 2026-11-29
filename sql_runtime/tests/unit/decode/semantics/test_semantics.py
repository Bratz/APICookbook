"""The workbook loader, the BA form's rules, publishing and the compiled index."""

from __future__ import annotations

from pathlib import Path

import openpyxl
import pytest

from decode.semantics import loader, ossie
from decode.semantics.store import SemanticStore, StoreError
from fixtures.sample_schema import sample


def workbook(
    path: Path,
    *,
    views: list[list[str]],
    attributes: list[list[str]],
    relationships: list[list[str]] = (),
) -> Path:  # type: ignore[assignment]
    book = openpyxl.Workbook()
    book.active.title = "Families"
    book["Families"].append(["Family", "Description"])
    for family in sorted({v[0] for v in views}):
        book["Families"].append([family, f"About {family}"])
    sheets = {
        "View Catalogue": (["Family", "View Name", "Description", "Primary Key", "Source"], views),
        "Attribute Dictionary": (
            ["View Name", "Attribute Name", "Data Type", "Business Name", "Description"],
            attributes,
        ),
        "Relationships": (["From View", "From Columns", "To View", "To Columns"], relationships),
    }
    for name, (header, rows) in sheets.items():
        sheet = book.create_sheet(name)
        sheet.append(header)
        for row in rows:
            sheet.append(row)
    book.save(path)
    return path


def test_the_loader_reports_each_input_error_and_still_loads(tmp_path: Path) -> None:
    path = workbook(
        tmp_path / "w.xlsx",
        views=[
            ["Loans", "LOAN_V", "", "LOAN_ID", ""],
            ["Risk", "LOAN_V", "", "LOAN_ID", ""],  # the same view under a second family
            ["Loans", "NOKEY_V", "", "", ""],  # no primary key
        ],
        attributes=[
            ["LOAN_V", "LOAN_ID", "varchar(8)", "Loan", "The loan."],
            ["LOAN_V", "LOAN_ID", "varchar(8)", "Loan again", "Listed twice."],
            ["LOAN_V", "RATE", "", "Rate", "No data type."],
            ["NOKEY_V", "X", "integer", "X", "A number."],
        ],
    )
    result = loader.load_workbook(path)
    assert sorted(i.kind for i in result.issues) == [
        loader.DUPLICATE_ATTRIBUTE,
        loader.MISSING_DATATYPE,
        loader.MISSING_PRIMARY_KEY,
        loader.VIEW_IN_TWO_FAMILIES,
    ]
    assert list(result.models) == ["Loans"]  # loaded once, in the first family
    loan = result.models["Loans"]["datasets"][0]
    assert ossie.get_ext(loan) == {"families": ["Loans", "Risk"]}  # both are recorded
    assert [f["name"] for f in loan["fields"]] == ["LOAN_ID", "RATE"]
    assert loan["fields"][0]["label"] == "Loan" and "datatype" not in loan["fields"][1]
    assert "primary_key" not in result.models["Loans"]["datasets"][1]
    assert ossie.schema_errors(result.models["Loans"]) == []


def test_database_types_map_to_ossie_types() -> None:
    cases = {
        "varchar(10)": "String", "character varying": "String", "text": "String", "integer": "Integer",
        "bigint": "Integer", "numeric(18,2)": "Decimal", "double precision": "Float", "boolean": "Boolean",
        "date": "Date", "timestamp": "DateTime", "timestamp with time zone": "DateTimeTz", "time": "Time",
        "bytea": "Opaque",
    }  # fmt: skip
    assert {raw: loader.ossie_type(raw) for raw in cases} == cases


def test_a_code_pair_becomes_a_join_to_the_codes_view_with_the_language_fixed(
    tmp_path: Path,
) -> None:
    sample.write_workbook(tmp_path / "w.xlsx")
    result = loader.load_workbook(tmp_path / "w.xlsx", default_schema=sample.SCHEMA)
    assert result.issues == []
    relations = {r["name"]: r for r in result.models["Accounts"]["relationships"]}
    pair = relations["acct_master_v__acct_status__codes"]
    assert (pair["from_columns"], pair["to"], pair["to_columns"]) == (
        ["ACCT_STATUS_CODE", "ACCT_STATUS_VAL"], "SYS_CODES_V", ["CODE_ID", "CODE_VAL"],
    )  # fmt: skip
    assert ossie.get_ext(pair) == {
        "confirmed": False,
        "fixed": {"LANG_CODE": "EN"},
        "kind": "code_pair",
    }
    assert all(ossie.schema_errors(m) == [] for m in result.models.values())


@pytest.fixture
def store(tmp_path: Path) -> SemanticStore:
    sample.write_workbook(tmp_path / "w.xlsx")
    store = SemanticStore(tmp_path)
    store.write_drafts(
        loader.load_workbook(tmp_path / "w.xlsx", default_schema=sample.SCHEMA).models
    )
    return store


def test_one_analyst_edits_a_view_at_a_time(store: SemanticStore) -> None:
    with pytest.raises(StoreError, match="take the lock"):
        store.save_view("BRANCH_V", "ana", {"use_when": "x"})
    store.lock("BRANCH_V", "ana")
    with pytest.raises(StoreError, match="ana is editing BRANCH_V"):
        store.lock("BRANCH_V", "ben")
    with pytest.raises(StoreError, match="take the lock"):
        store.save_view("BRANCH_V", "ben", {"use_when": "x"})
    store.save_view("BRANCH_V", "ana", {"use_when": "Use for branches."})
    store.unlock("BRANCH_V", "ana")
    store.lock("BRANCH_V", "ben")  # free again


def test_publishing_needs_zero_rule_errors(store: SemanticStore) -> None:
    errors = store.rule_errors()
    assert "BRANCH_V: the 'use when' note is empty" in errors
    with pytest.raises(StoreError, match="rule error"):
        store.publish()
    assert store.current_version() == 0


def test_a_bad_default_filter_and_a_confirmed_partial_key_are_rule_errors(
    store: SemanticStore,
) -> None:
    for view, edit in sample.ANALYST_EDITS.items():
        store.lock(view, "ana")
        store.save_view(view, "ana", edit)
    assert store.rule_errors() == []
    store.save_view(
        "BRANCH_V", "ana", {"default_filters": [{"column": "NOPE", "op": "LIKE", "value": "x"}]}
    )
    errors = store.rule_errors()
    assert "BRANCH_V: the default filter column NOPE is not an attribute" in errors
    assert any("operator 'LIKE'" in e for e in errors)
    store.save_view("BRANCH_V", "ana", {"default_filters": []})
    # a join that uses half of the target's key cannot be published as confirmed
    model = store.models()["accounts"]
    relation = next(
        r for r in model["relationships"] if r["name"] == "acct_master_v__cust_master_v"
    )
    relation["from_columns"], relation["to_columns"] = ["CUST_ID"], ["CUST_ID"]
    ossie.set_ext(relation, {"confirmed": True})
    store._write_model(model)
    assert store.rule_errors() == [
        "join acct_master_v__cust_master_v: it does not use the whole key of CUST_MASTER_V (missing INST_ID)"
    ]


def test_only_confirmed_joins_are_published_and_versions_count_up(tmp_path: Path) -> None:
    index, loaded = sample.build(tmp_path)
    assert loaded.issues == []
    assert index.version == 1
    names = {j.name for j in index.joins}
    assert "txn_journal_v__acct_position_v" not in names  # the analyst rejected it
    assert "txn_journal_v__acct_master_v" in names
    assert len(index.code_pairs) == 8
    account = index.views["ACCT_MASTER_V"]
    assert [(f.column, f.op, f.value) for f in account.default_filters] == [
        ("ACCT_STATUS_VAL", "<>", "C")
    ]
    assert account.family == "accounts" and account.source == "edl_demo.acct_master_v"
    assert [n for n, f in index.views["CUST_MASTER_V"].fields.items() if f.pii] == [
        "FULL_NAME",
        "ADDR_LINE",
        "PHONE_NO",
    ]
    store = SemanticStore(tmp_path)
    assert store.publish() == 2 and store.index().version == 2
    published = ossie.load(
        (tmp_path / "semantics/published/v2/accounts.yaml").read_text(encoding="utf-8")
    )
    assert ossie.schema_errors(published) == []
    assert (
        "Default filter: ACCT_STATUS_VAL <> 'C'"
        in published["datasets"][0]["ai_context"]["instructions"]
    )


def test_the_committed_semantic_files_are_what_the_sample_builds(tmp_path: Path) -> None:
    sample.build(tmp_path)
    built = tmp_path / "semantics/published/v1"
    committed = sample.HERE / "semantics"
    names = sorted(p.name for p in built.iterdir())
    assert names == sorted(p.name for p in committed.iterdir())
    for name in names:
        assert (built / name).read_text(encoding="utf-8") == (committed / name).read_text(
            encoding="utf-8"
        ), name


def test_without_analyst_text_the_safety_parts_stay(tmp_path: Path) -> None:
    index, _ = sample.build(tmp_path, analyst_text=False)
    assert index.views["ACCT_MASTER_V"].use_when == "The view ACCT_MASTER_V."
    assert index.views["ACCT_MASTER_V"].synonyms == ()
    assert (
        index.views["ACCT_MASTER_V"].default_filters
        and index.views["CUST_MASTER_V"].fields["FULL_NAME"].pii
    )
