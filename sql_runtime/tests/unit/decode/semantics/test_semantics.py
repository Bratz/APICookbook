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
    # rules/ is the OKF bundle of house rules: its headers carry the time of the build.
    names = sorted(p.name for p in built.iterdir() if p.name != "rules")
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


def titled_workbook(path: Path) -> Path:
    """A workbook in the second layout: a title row on each sheet, other header names, and one
    relationship row for each column pair. Every name is invented."""
    book = openpyxl.Workbook()
    book.active.title = "Families"
    sheets = {
        "Families": [
            ["Data model families"],
            ["Family", "Content", "Views"],
            ["LOANS", "Loans and their schedules", "3"],
        ],
        "View Catalogue": [
            ["View catalogue"],
            ["Family", "View", "Attributes", "Primary key"],
            ["LOANS", "LOAN_VIEW", "4", "LOAN_ID, ENTITY_ID"],
            ["LOANS", "SCHEDULE_VIEW", "5", "-"],
            ["LOANS", "CODES_VIEW", "3", "CODE_ID, CODE_VAL, LNG"],
        ],
        "Attribute Dictionary": [
            ["Attribute dictionary"],
            [
                "Family",
                "View",
                "Attribute (technical)",
                "Business name",
                "Description",
                "Logical type",
                "PostgreSQL type (X)",
                "PK",
            ],
            ["LOANS", "LOAN_VIEW", "LOAN_ID", "loan", "The loan.", "Number", "INTEGER", "Y"],
            [
                "LOANS",
                "LOAN_VIEW",
                "ENTITY_ID",
                "entity",
                "The entity.",
                "String",
                "VARCHAR(8)",
                "Y",
            ],
            ["LOANS", "LOAN_VIEW", "STATE_VAL", "state", "The state.", "Number", "INTEGER", None],
            [
                "LOANS",
                "LOAN_VIEW",
                "STATE_CODE",
                "state code id",
                "The code id.",
                "Number",
                "BIGINT",
                None,
            ],
            ["LOANS", "LOAN_VIEW", "KIND_VAL", "kind", "The kind.", "String", "VARCHAR(4)", None],
            [
                "LOANS",
                "LOAN_VIEW",
                "KIND_CODE",
                "kind code id",
                "The code id.",
                "Number",
                "BIGINT",
                None,
            ],
            ["LOANS", "SCHEDULE_VIEW", "LOAN_ID", "loan", "The loan.", "Number", "INTEGER", "Y"],
            [
                "LOANS",
                "SCHEDULE_VIEW",
                "ENTITY_ID",
                "entity",
                "The entity.",
                "String",
                "VARCHAR(8)",
                "Y",
            ],
            [
                "LOANS",
                "SCHEDULE_VIEW",
                "DUE_NO",
                "instalment",
                "The instalment.",
                "Number",
                "INTEGER",
                "Y",
            ],
            [
                "LOANS",
                "SCHEDULE_VIEW",
                "GUARANTOR_LOAN_ID",
                "other loan",
                "Another loan.",
                "Number",
                "INTEGER",
                None,
            ],
            ["LOANS", "SCHEDULE_VIEW", "AMOUNT", "amount", "The amount.", "-", "-", None],
            ["LOANS", "CODES_VIEW", "CODE_ID", "code id", "The list.", "Number", "BIGINT", "Y"],
            ["LOANS", "CODES_VIEW", "CODE_VAL", "value", "The value.", "Number", "BIGINT", "Y"],
            ["LOANS", "CODES_VIEW", "LNG", "language", "The language.", "Number", "INTEGER", "Y"],
        ],
        "Relationships": [
            ["Relationships"],
            ["Child family", "Child view", "Child attribute", "Parent view", "Parent attribute"],
            ["LOANS", "SCHEDULE_VIEW", "LOAN_ID", "LOAN_VIEW", "LOAN_ID"],
            ["LOANS", "SCHEDULE_VIEW", "ENTITY_ID", "LOAN_VIEW", "ENTITY_ID"],
            [
                "LOANS",
                "SCHEDULE_VIEW",
                "GUARANTOR_LOAN_ID",
                "LOAN_VIEW",
                "LOAN_ID",
            ],  # a second join, not a wider key
            ["LOANS", "SCHEDULE_VIEW", "NOPE", "CODES_VIEW", "CODE_ID"],
            ["LOANS", "SCHEDULE_VIEW", "LOAN_ID", "MISSING_VIEW", "LOAN_ID"],
            ["LOANS", "LOAN_VIEW", "LOAN_ID", "CODES_VIEW", None],
        ],
    }
    for name, rows in sheets.items():
        sheet = book[name] if name == "Families" else book.create_sheet(name)
        for row in rows:
            sheet.append(row)
    book.save(path)
    return path


def test_the_second_workbook_layout_loads_with_title_rows_and_one_row_for_each_column_pair(
    tmp_path: Path,
) -> None:
    codes = loader.CodesView(name="CODES_VIEW", language_column="LNG", language="1")
    result = loader.load_workbook(titled_workbook(tmp_path / "w.xlsx"), codes=codes)
    model = result.models["LOANS"]
    assert model["description"] == "Loans and their schedules" and ossie.schema_errors(model) == []
    views = {d["name"]: d for d in model["datasets"]}
    assert (
        views["LOAN_VIEW"]["primary_key"] == ["LOAN_ID", "ENTITY_ID"]
        and views["LOAN_VIEW"]["source"] == "edl.loan_view"
    )
    # the catalogue gives no key for SCHEDULE_VIEW ("-"): the dictionary's PK marks are used
    assert views["SCHEDULE_VIEW"]["primary_key"] == ["LOAN_ID", "ENTITY_ID", "DUE_NO"]
    assert [f["datatype"] for f in views["LOAN_VIEW"]["fields"][:2]] == [
        "Integer",
        "String",
    ]  # the physical type
    joins = {r["name"]: r for r in model["relationships"]}
    first, second = joins["schedule_view__loan_view"], joins["schedule_view__loan_view_2"]
    assert (first["from_columns"], first["to_columns"]) == (
        ["LOAN_ID", "ENTITY_ID"],
        ["LOAN_ID", "ENTITY_ID"],
    )
    assert (second["from_columns"], second["to_columns"]) == (["GUARANTOR_LOAN_ID"], ["LOAN_ID"])
    pair = joins["loan_view__state__codes"]
    assert ossie.get_ext(pair)["fixed"] == {"LNG": "1"} and pair["to_columns"] == [
        "CODE_ID",
        "CODE_VAL",
    ]
    kinds = sorted((i.kind, i.view) for i in result.issues)
    assert kinds == [
        (
            loader.CODE_PAIR_TYPE_DIFFERS,
            "LOAN_VIEW",
        ),  # KIND_VAL is a string, the codes value is a number
        (loader.INCOMPLETE_RELATIONSHIP, "LOAN_VIEW"),  # no parent attribute
        (loader.MISSING_DATATYPE, "SCHEDULE_VIEW"),  # "-" is not a type
        (loader.UNKNOWN_COLUMN_IN_RELATIONSHIP, "SCHEDULE_VIEW"),
        (loader.UNKNOWN_VIEW_IN_RELATIONSHIP, "SCHEDULE_VIEW"),
    ]


def test_a_sheet_with_no_header_row_is_an_error(tmp_path: Path) -> None:
    book = openpyxl.Workbook()
    book.active.title = "Families"
    book["Families"].append(["Something else"])
    for name in ("View Catalogue", "Attribute Dictionary", "Relationships"):
        book.create_sheet(name)
    book.save(tmp_path / "w.xlsx")
    with pytest.raises(ValueError, match="no header row"):
        loader.load_workbook(tmp_path / "w.xlsx")


def test_a_view_with_a_rule_error_is_held_back_and_the_others_are_published(
    store: SemanticStore,
) -> None:
    for view, edit in sample.ANALYST_EDITS.items():
        if view == "BRANCH_V":
            continue  # no "use when" note: this view stays a draft
        store.lock(view, "ana")
        store.save_view(view, "ana", edit)
    for model in store.models().values():  # confirm every join, also those that touch BRANCH_V
        for relation in model.get("relationships", []):
            if relation["name"] not in sample.REJECTED_JOINS:
                store.lock(relation["from"], "ana")
                store.confirm_join(relation["name"], "ana", True)
    assert store.held_back() == {"BRANCH_V"} and store.rule_errors()
    assert store.publish(codes_view="SYS_CODES_V") == 1
    index = store.index()
    assert "BRANCH_V" not in index.views and len(index.views) == len(sample.ANALYST_EDITS) - 1
    assert all("BRANCH_V" not in (j.from_view, j.to_view) for j in index.joins) and index.joins
    # The draft is still there for the analyst, and a later publish adds the view.
    assert any(d["name"] == "BRANCH_V" for m in store.models().values() for d in m["datasets"])
    store.lock("BRANCH_V", "ana")
    store.save_view("BRANCH_V", "ana", sample.ANALYST_EDITS["BRANCH_V"])
    assert store.publish() == 2 and "BRANCH_V" in store.index().views


def test_a_published_view_cannot_be_dropped_by_a_publish_and_the_codes_view_is_kept(
    tmp_path: Path,
) -> None:
    sample.build(tmp_path)
    store = SemanticStore(tmp_path)
    assert store.publish(codes_view="MY_CODES_V") == 2
    assert store.publish() == 3 and store.index().codes_view == "MY_CODES_V"
    store.lock("BRANCH_V", "ana")
    store.save_view("BRANCH_V", "ana", {"use_when": ""})
    with pytest.raises(
        StoreError, match=r"1 published view.*BRANCH_V: the 'use when' note is empty"
    ):
        store.publish()
    assert store.current_version() == 3


def test_a_publish_with_chosen_views_adds_only_those_to_what_is_published(
    store: SemanticStore,
) -> None:
    for view, edit in sample.ANALYST_EDITS.items():
        store.lock(view, "ana")
        store.save_view(view, "ana", edit)
    assert store.rule_errors() == []
    with pytest.raises(StoreError, match="no view is chosen"):
        store.publish(add=set())  # nothing is published yet and nothing is chosen
    assert store.publish(add={"CUST_MASTER_V", "BRANCH_V"}) == 1
    assert set(store.index().views) == {"CUST_MASTER_V", "BRANCH_V"}
    # The next publish keeps what is published and adds only the chosen view; the other ready drafts wait.
    assert store.publish(add={"ACCT_MASTER_V"}) == 2
    assert set(store.index().views) == {"CUST_MASTER_V", "BRANCH_V", "ACCT_MASTER_V"}
    assert store.publish(add=set()) == 3 and len(store.index().views) == 3
    # Refused: a name that is no view, and a chosen view with a rule error.
    with pytest.raises(StoreError, match="no view named NOPE_V"):
        store.publish(add={"NOPE_V"})
    other = next(v for v in sample.ANALYST_EDITS if v not in store.index().views)
    store.save_view(other, "ana", {"use_when": ""})
    with pytest.raises(StoreError, match="1 chosen view"):
        store.publish(add={other})
    assert store.current_version() == 3
    # With no choice given, every view with no rule error is published, as before.
    assert store.publish() == 4 and len(store.index().views) == len(sample.ANALYST_EDITS) - 1


def test_a_metric_is_a_draft_until_published_and_a_bad_one_is_left_out(store: SemanticStore) -> None:
    from decode.tools import sql as tools

    for view, edit in sample.ANALYST_EDITS.items():
        store.lock(view, "ana")
        store.save_view(view, "ana", edit)
    with pytest.raises(StoreError, match="take the lock"):
        store.save_metric("TXN_JOURNAL_V", "ben", "TOTAL_AMOUNT", "SUM(AMOUNT)", "x")
    store.save_metric("TXN_JOURNAL_V", "ana", "total_amount", "SUM(AMOUNT)", "The sum of the amounts.")
    store.save_metric("TXN_JOURNAL_V", "ana", "BAD_ONE", "SUM(NOT_THERE)", "A column that is not there.")
    store.save_metric("TXN_JOURNAL_V", "ana", "NO_TEXT", "COUNT(*)")
    with pytest.raises(StoreError, match="not valid"):  # Ossie has no such data type
        store.save_metric("TXN_JOURNAL_V", "ana", "X", "COUNT(*)", "x", datatype="Money")

    errors = [e for e in store.rule_errors() if e.startswith("metric ")]
    assert errors == [
        "metric BAD_ONE of TXN_JOURNAL_V: TXN_JOURNAL_V has no attribute NOT_THERE",
        "metric NO_TEXT of TXN_JOURNAL_V: no description",
    ]
    assert "TXN_JOURNAL_V" not in store.held_back()  # a metric error never holds back its view

    store.publish(codes_view="SYS_CODES_V")
    index = store.index()
    assert [m.name for m in index.views["TXN_JOURNAL_V"].metrics] == ["TOTAL_AMOUNT"]
    assert "Metrics: TOTAL_AMOUNT (The sum of the amounts.)" in tools.view_cards(index)
    assert "It is always computed as SUM(AMOUNT)" in tools.view_semantics(index, ["TXN_JOURNAL_V"])

    store.save_metric("TXN_JOURNAL_V", "ana", "TOTAL_AMOUNT")  # an empty expression removes it
    store.save_metric("TXN_JOURNAL_V", "ana", "BAD_ONE")
    store.save_metric("TXN_JOURNAL_V", "ana", "NO_TEXT")
    assert not [e for e in store.rule_errors() if e.startswith("metric ")]
    store.publish()
    assert store.index().views["TXN_JOURNAL_V"].metrics == ()
