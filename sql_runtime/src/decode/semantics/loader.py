"""Turn the data-model workbook into the first Ossie files. No model is used.

The workbook has four sheets: ``Families``, ``View Catalogue``, ``Attribute Dictionary`` and
``Relationships``. A sheet may start with title rows; the header row is the first row that has the
sheet's key column. Headers are matched without case, spaces and punctuation, and each column has a
few accepted names:

* ``Families``: Family; Description or Content.
* ``View Catalogue``: Family; View Name or View; Primary Key (comma-separated); Description and
  Source are optional.
* ``Attribute Dictionary``: View Name or View; Attribute Name or Attribute (technical); a type
  (the first of: PostgreSQL type, Data Type, Logical type, Source type); Business Name;
  Description; PK (``Y``) is optional.
* ``Relationships``: one row for each join with comma-separated lists (From View, From Columns,
  To View, To Columns), or one row for each column pair (Child view, Child attribute, Parent view,
  Parent attribute). Pairs between the same two views are one join.

Input errors are reported, never hidden: a view listed under two families, the same attribute twice
in one view, an attribute with no data type, a view with no primary key, and a relationship that
names a view or a column that the workbook does not have.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import openpyxl

from decode.semantics import ossie

VIEW_IN_TWO_FAMILIES = "view_in_two_families"
DUPLICATE_ATTRIBUTE = "duplicate_attribute"
MISSING_DATATYPE = "missing_datatype"
MISSING_PRIMARY_KEY = "missing_primary_key"
UNKNOWN_VIEW_IN_RELATIONSHIP = "unknown_view_in_relationship"
UNKNOWN_COLUMN_IN_RELATIONSHIP = "unknown_column_in_relationship"
INCOMPLETE_RELATIONSHIP = "incomplete_relationship"
PRIMARY_KEY_NOT_AN_ATTRIBUTE = "primary_key_not_an_attribute"
CODE_PAIR_TYPE_DIFFERS = "code_pair_type_differs"

_SHEETS = ("Families", "View Catalogue", "Attribute Dictionary", "Relationships")
_KEY_COLUMN = {  # the header row is the first row that has one of these
    "Families": ("family",),
    "View Catalogue": ("viewname", "view"),
    "Attribute Dictionary": ("attributename", "attributetechnical", "attribute"),
    "Relationships": ("fromview", "childview"),
}
_EMPTY = {"", "-", "\\", "n/a", "none"}  # what a workbook writes in a cell that has no value

_TYPES = {
    "String": ("char", "text", "string", "clob"),
    "Integer": ("int", "serial"),
    "Decimal": ("numeric", "decimal", "number", "money"),
    "Float": ("float", "double", "real"),
    "Boolean": ("bool",),
    "DateTimeTz": ("timestamptz", "with time zone"),
    "DateTime": ("timestamp", "datetime", "date-time"),
    "Date": ("date",),
    "Time": ("time",),
}


def ossie_type(raw: str) -> str:
    """The Ossie data type for a database type name; ``Opaque`` when it is not a portable type."""
    text = raw.strip().lower()
    for name in (
        "DateTimeTz",
        "DateTime",
        "Date",
        "Time",
        "String",
        "Integer",
        "Decimal",
        "Float",
        "Boolean",
    ):
        if any(text.startswith(hint) or hint in text for hint in _TYPES[name]):
            return name
    return "Opaque"


@dataclass(frozen=True)
class Issue:
    kind: str
    view: str
    detail: str


@dataclass(frozen=True)
class CodesView:
    """How a code pair joins to the system codes view."""

    name: str = "SYS_CODES_V"
    id_column: str = "CODE_ID"
    value_column: str = "CODE_VAL"
    language_column: str = "LANG_CODE"
    language: str = "EN"


@dataclass
class LoadResult:
    models: dict[str, dict[str, Any]] = field(default_factory=dict)  # family -> Ossie model
    issues: list[Issue] = field(default_factory=list)


def _norm(header: object) -> str:
    return "".join(c for c in str(header or "").lower() if c.isalnum())


def _rows(book: openpyxl.Workbook, sheet: str) -> list[dict[str, str]]:
    """The rows of ``sheet`` as records keyed by the normalised header. Title rows above the header
    row are skipped."""
    if sheet not in book.sheetnames:
        raise ValueError(f"the workbook has no sheet named {sheet!r}")
    rows = list(book[sheet].iter_rows(values_only=True))
    start = next(
        (n for n, row in enumerate(rows[:10]) if {_norm(c) for c in row} & set(_KEY_COLUMN[sheet])),
        None,
    )
    if start is None:
        raise ValueError(
            f"the sheet {sheet!r} has no header row with one of: {', '.join(_KEY_COLUMN[sheet])}"
        )
    headers = [_norm(h) for h in rows[start]]
    out = []
    for row in rows[start + 1 :]:
        record = {
            h: str(v).strip() if v is not None else ""
            for h, v in zip(headers, row, strict=False)
            if h
        }
        if any(record.values()):
            out.append(record)
    return out


def _get(record: dict[str, str], *names: str, prefix: str = "") -> str:
    """The first value that is not empty among the columns ``names`` (and columns that start with
    ``prefix``). A cell that only says "-" counts as empty."""
    keys = list(names) + ([k for k in record if k.startswith(prefix)] if prefix else [])
    for key in keys:
        value = record.get(key, "")
        if value.lower() not in _EMPTY:
            return value
    return ""


def _list(text: str) -> list[str]:
    return [part.strip().upper() for part in text.split(",") if part.strip().lower() not in _EMPTY]


def slug(family: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in family.strip().lower()).strip("_")


def _joins(rows: list[dict[str, str]]) -> list[tuple[str, list[str], str, list[str]]]:
    """Each relationship as (from view, from columns, to view, to columns), from either layout."""
    out: list[tuple[str, list[str], str, list[str]]] = []
    open_joins: dict[tuple[str, str], int] = {}  # (child, parent) -> its place in ``out``
    for row in rows:
        if "fromview" in row:
            out.append(
                (
                    row["fromview"].upper(),
                    _list(row.get("fromcolumns", "")),
                    row.get("toview", "").upper(),
                    _list(row.get("tocolumns", "")),
                )
            )
            continue
        child, parent = row.get("childview", "").upper(), row.get("parentview", "").upper()
        child_column = _get(row, "childattribute").upper()
        parent_column = _get(row, "parentattribute").upper()
        place = open_joins.get((child, parent))
        # The same parent column twice means a second join between the two views, not a wider key.
        if place is None or (parent_column and parent_column in out[place][3]):
            open_joins[(child, parent)] = place = len(out)
            out.append((child, [], parent, []))
        if child_column:
            out[place][1].append(child_column)
        if parent_column:
            out[place][3].append(parent_column)
    return out


def load_workbook(
    path: Path, *, codes: CodesView | None = None, default_schema: str = "edl"
) -> LoadResult:
    """Read the workbook at ``path`` and build one Ossie model per family."""
    codes = codes or CodesView()
    book = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:  # read every sheet, then close the file: a read-only workbook keeps it open
        sheets = {name: _rows(book, name) for name in _SHEETS}
    finally:
        book.close()
    result = LoadResult()

    def report(kind: str, view: str, detail: str) -> None:
        result.issues.append(Issue(kind, view, detail))

    family_notes = {r["family"]: _get(r, "description", "content") for r in sheets["Families"]}

    home: dict[str, str] = {}  # view -> the family it is loaded in
    listed: dict[str, list[str]] = {}  # view -> every family that lists it
    datasets: dict[str, dict[str, Any]] = {}
    for row in sheets["View Catalogue"]:
        view, family = _get(row, "viewname", "view").upper(), row.get("family", "")
        if not view:
            continue
        listed.setdefault(view, []).append(family)
        if view in home:
            continue  # load once; the second listing is recorded below
        home[view] = family
        dataset: dict[str, Any] = {
            "name": view,
            "source": _get(row, "source") or f"{default_schema}.{view.lower()}",
        }
        key = _list(_get(row, "primarykey"))
        if key:
            dataset["primary_key"] = key
        if _get(row, "description"):
            dataset["description"] = _get(row, "description")
        dataset["fields"] = []
        datasets[view] = dataset
    for view, families in listed.items():
        if len(families) > 1:
            report(
                VIEW_IN_TWO_FAMILIES,
                view,
                f"listed under {', '.join(families)}; loaded once, in {home[view]}",
            )
            ossie.set_ext(datasets[view], {"families": families})

    types: dict[tuple[str, str], str] = {}  # (view, attribute) -> the type text of the workbook
    flagged: dict[str, list[str]] = {}  # view -> attributes marked as primary key in the dictionary
    for row in sheets["Attribute Dictionary"]:
        view = _get(row, "viewname", "view").upper()
        name = _get(row, "attributename", "attributetechnical", "attribute").upper()
        if view not in datasets or not name:
            continue
        fields = datasets[view]["fields"]
        if any(f["name"] == name for f in fields):
            report(DUPLICATE_ATTRIBUTE, view, f"{name} is listed twice; the first is kept")
            continue
        entry: dict[str, Any] = {"name": name, "expression": {"sql": name}}
        if _get(row, "businessname"):
            entry["label"] = _get(row, "businessname")
        if _get(row, "description"):
            entry["description"] = _get(row, "description")
        raw_type = _get(row, "datatype", "logicaltype", "sourcetype", prefix="postgresqltype")
        raw_type = (
            _get(row, prefix="postgresqltype") or raw_type
        )  # the physical type, when it is there
        if raw_type:
            entry["datatype"] = ossie_type(raw_type)
            types[(view, name)] = raw_type
        else:
            report(MISSING_DATATYPE, view, f"{name} has no data type")
        if row.get("pk", "").upper() == "Y":
            flagged.setdefault(view, []).append(name)
        fields.append(entry)

    for view, dataset in datasets.items():
        names = {f["name"] for f in dataset["fields"]}
        if "primary_key" not in dataset and flagged.get(view):
            dataset["primary_key"] = flagged[
                view
            ]  # the catalogue has none: use the dictionary's marks
        if "primary_key" not in dataset:
            report(MISSING_PRIMARY_KEY, view, "the view has no primary key")
            continue
        for column in dataset["primary_key"]:
            if column not in names:
                report(
                    PRIMARY_KEY_NOT_AN_ATTRIBUTE,
                    view,
                    f"the key column {column} is not an attribute",
                )

    relationships: dict[str, list[dict[str, Any]]] = {}
    used_names: dict[str, int] = {}
    for source, from_columns, target, to_columns in _joins(sheets["Relationships"]):
        if source not in datasets or target not in datasets:
            missing = target if source in datasets else source
            report(
                UNKNOWN_VIEW_IN_RELATIONSHIP,
                source,
                f"the relationship names {missing!r}, which is not a view",
            )
            continue
        if not from_columns or len(from_columns) != len(to_columns):
            report(
                INCOMPLETE_RELATIONSHIP,
                source,
                f"to {target}: {len(from_columns)} column(s) on one side and {len(to_columns)} on the other",
            )
            continue
        for view, columns in ((source, from_columns), (target, to_columns)):
            names = {f["name"] for f in datasets[view]["fields"]}
            for column in columns:
                if column not in names:
                    report(
                        UNKNOWN_COLUMN_IN_RELATIONSHIP,
                        source,
                        f"to {target}: {view} has no attribute {column}",
                    )
        base = f"{source}__{target}".lower()
        used_names[base] = used_names.get(base, 0) + 1
        relation = {
            "name": base if used_names[base] == 1 else f"{base}_{used_names[base]}",
            "from": source,
            "to": target,
            "from_columns": from_columns,
            "to_columns": to_columns,
        }
        ossie.set_ext(relation, {"confirmed": False})
        relationships.setdefault(home[source], []).append(relation)

    # Each X_VAL and X_CODE pair joins to the codes view, with the language fixed.
    if codes.name in datasets:
        value_type = types.get((codes.name, codes.value_column), "")
        for view, dataset in datasets.items():
            if view == codes.name:
                continue
            names = {f["name"] for f in dataset["fields"]}
            for name in sorted(names):
                stem = name.removesuffix("_VAL")
                if name.endswith("_VAL") and f"{stem}_CODE" in names:
                    relation = {
                        "name": f"{view}__{stem}__codes".lower(),
                        "from": view,
                        "to": codes.name,
                        "from_columns": [f"{stem}_CODE", name],
                        "to_columns": [codes.id_column, codes.value_column],
                    }
                    ossie.set_ext(
                        relation,
                        {
                            "confirmed": False,
                            "kind": "code_pair",
                            "fixed": {codes.language_column: codes.language},
                        },
                    )
                    relationships.setdefault(home[view], []).append(relation)
                    mine = types.get((view, name), "")
                    # A number and a string cannot be joined; two kinds of number can.
                    if (
                        value_type
                        and mine
                        and (ossie_type(mine) == "String") != (ossie_type(value_type) == "String")
                    ):
                        report(
                            CODE_PAIR_TYPE_DIFFERS,
                            view,
                            f"{name} is {mine}, and {codes.name}.{codes.value_column} is {value_type}",
                        )

    for view, family in home.items():
        model = result.models.setdefault(
            family,
            {"version": ossie.OSSIE_VERSION, "name": slug(family), "datasets": []},
        )
        if family_notes.get(family) and "description" not in model:
            model["description"] = family_notes[family]
        model["datasets"].append(datasets[view])
    for family, items in relationships.items():
        result.models[family]["relationships"] = items
    return result
