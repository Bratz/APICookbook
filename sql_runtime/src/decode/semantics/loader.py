"""Turn the data-model workbook into the first Ossie files. No model is used.

The workbook has four sheets. Column headers are matched without case and spaces:

* ``Families``: Family, Description
* ``View Catalogue``: Family, View Name, Description, Primary Key (comma-separated), Source
* ``Attribute Dictionary``: View Name, Attribute Name, Data Type, Business Name, Description
* ``Relationships``: From View, From Columns, To View, To Columns (comma-separated lists)

Input errors are reported, never hidden: a view listed under two families, the same attribute twice
in one view, an attribute with no data type, and a view with no primary key.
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

_TYPES = {
    "String": ("char", "text", "string", "clob"),
    "Integer": ("int", "serial"),
    "Decimal": ("numeric", "decimal", "number", "money"),
    "Float": ("float", "double", "real"),
    "Boolean": ("bool",),
    "DateTimeTz": ("timestamptz", "with time zone"),
    "DateTime": ("timestamp", "datetime"),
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


def _rows(book: openpyxl.Workbook, sheet: str) -> list[dict[str, str]]:
    if sheet not in book.sheetnames:
        raise ValueError(f"the workbook has no sheet named {sheet!r}")
    rows = list(book[sheet].iter_rows(values_only=True))
    if not rows:
        return []
    headers = [str(h or "").strip().lower().replace(" ", "") for h in rows[0]]
    out = []
    for row in rows[1:]:
        record = {
            h: str(v).strip() if v is not None else "" for h, v in zip(headers, row, strict=False)
        }
        if any(record.values()):
            out.append(record)
    return out


def _list(text: str) -> list[str]:
    return [part.strip().upper() for part in text.split(",") if part.strip()]


def slug(family: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in family.strip().lower()).strip("_")


def load_workbook(
    path: Path, *, codes: CodesView | None = None, default_schema: str = "edl"
) -> LoadResult:
    """Read the workbook at ``path`` and build one Ossie model per family."""
    codes = codes or CodesView()
    book = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:  # read every sheet, then close the file: a read-only workbook keeps it open
        sheets = {
            name: _rows(book, name)
            for name in ("Families", "View Catalogue", "Attribute Dictionary", "Relationships")
        }
    finally:
        book.close()
    result = LoadResult()
    family_notes = {r["family"]: r.get("description", "") for r in sheets["Families"]}

    home: dict[str, str] = {}  # view -> the family it is loaded in
    listed: dict[str, list[str]] = {}  # view -> every family that lists it
    datasets: dict[str, dict[str, Any]] = {}
    for row in sheets["View Catalogue"]:
        view, family = row["viewname"].upper(), row["family"]
        listed.setdefault(view, []).append(family)
        if view in home:
            continue  # load once; the second listing is recorded below
        home[view] = family
        dataset: dict[str, Any] = {
            "name": view,
            "source": row.get("source") or f"{default_schema}.{view.lower()}",
        }
        key = _list(row.get("primarykey", ""))
        if key:
            dataset["primary_key"] = key
        else:
            result.issues.append(Issue(MISSING_PRIMARY_KEY, view, "the view has no primary key"))
        if row.get("description"):
            dataset["description"] = row["description"]
        dataset["fields"] = []
        datasets[view] = dataset
    for view, families in listed.items():
        if len(families) > 1:
            result.issues.append(
                Issue(
                    VIEW_IN_TWO_FAMILIES,
                    view,
                    f"listed under {', '.join(families)}; loaded once, in {home[view]}",
                )
            )
            ossie.set_ext(datasets[view], {"families": families})

    for row in sheets["Attribute Dictionary"]:
        view, name = row["viewname"].upper(), row["attributename"].upper()
        if view not in datasets:
            continue
        fields = datasets[view]["fields"]
        if any(f["name"] == name for f in fields):
            result.issues.append(
                Issue(DUPLICATE_ATTRIBUTE, view, f"{name} is listed twice; the first is kept")
            )
            continue
        entry: dict[str, Any] = {"name": name, "expression": {"sql": name}}
        if row.get("businessname"):
            entry["label"] = row["businessname"]
        if row.get("description"):
            entry["description"] = row["description"]
        if row.get("datatype"):
            entry["datatype"] = ossie_type(row["datatype"])
        else:
            result.issues.append(Issue(MISSING_DATATYPE, view, f"{name} has no data type"))
        fields.append(entry)

    relationships: dict[str, list[dict[str, Any]]] = {}
    for row in sheets["Relationships"]:
        source, target = row["fromview"].upper(), row["toview"].upper()
        if source not in datasets or target not in datasets:
            continue
        relation = {
            "name": f"{source}__{target}".lower(),
            "from": source,
            "to": target,
            "from_columns": _list(row["fromcolumns"]),
            "to_columns": _list(row["tocolumns"]),
        }
        ossie.set_ext(relation, {"confirmed": False})
        relationships.setdefault(home[source], []).append(relation)

    # Each X_VAL and X_CODE pair joins to the codes view, with the language fixed.
    if codes.name in datasets:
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
