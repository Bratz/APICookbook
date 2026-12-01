"""The compiled semantic index: what the tools and the checks read.

A publish compiles the Ossie YAML files into one ``index.json``: a card per view, the confirmed
joins and the code pairs. Nothing here calls a model or a database.
"""

from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Field:
    name: str
    datatype: str = ""
    label: str = ""
    description: str = ""
    pii: bool = False
    synonyms: tuple[str, ...] = ()


@dataclass(frozen=True)
class Filter:
    """A default filter: ``column op value``, for example ``ACCT_STATUS_VAL <> 'C'``."""

    column: str
    op: str
    value: str
    note: str = ""

    def sql(self, alias: str) -> str:
        return f"{alias}.{self.column} {self.op} '{self.value}'"


@dataclass(frozen=True)
class Metric:
    """A named measure of ONE view, with the expression an analyst fixed for it, for example
    ``SUM(TOTAL_BALANCE)``. It lives on its view, so a role that cannot read the view does not see it."""

    name: str
    expression: str
    description: str = ""
    datatype: str = ""


@dataclass(frozen=True)
class View:
    name: str
    family: str
    source: str  # schema.view in the database
    use_when: str
    primary_key: tuple[str, ...]
    fields: dict[str, Field]
    synonyms: tuple[str, ...] = ()
    default_filters: tuple[Filter, ...] = ()
    metrics: tuple[Metric, ...] = ()


@dataclass(frozen=True)
class Join:
    """A confirmed relationship. ``from_view`` is the many side, ``to_view`` the one side.

    ``fixed`` holds columns of ``to_view`` that the join must set to one value, for example the
    language of the system codes view.
    """

    name: str
    from_view: str
    to_view: str
    from_columns: tuple[str, ...]
    to_columns: tuple[str, ...]
    fixed: dict[str, str] = field(default_factory=dict)

    def pairs(self) -> frozenset[tuple[str, str]]:
        """The key as (from column, to column) pairs."""
        return frozenset(zip(self.from_columns, self.to_columns, strict=True))

    def on(self, from_alias: str, to_alias: str) -> str:
        parts = [
            f"{from_alias}.{a} = {to_alias}.{b}"
            for a, b in zip(self.from_columns, self.to_columns, strict=True)
        ]
        parts += [f"{to_alias}.{column} = '{value}'" for column, value in self.fixed.items()]
        return " AND ".join(parts)


@dataclass(frozen=True)
class CodePair:
    view: str
    val_column: str
    code_column: str


@dataclass(frozen=True)
class Index:
    version: int
    views: dict[str, View]
    joins: tuple[Join, ...]
    code_pairs: tuple[CodePair, ...]
    codes_view: str = ""
    families: dict[str, str] = field(default_factory=dict)  # family name -> what it is about

    def view(self, name: str) -> View | None:
        return self.views.get(name.upper())

    def metric(self, name: str) -> tuple[View, Metric] | None:
        """The metric called ``name`` and the view it belongs to."""
        for view in self.views.values():
            for metric in view.metrics:
                if metric.name == name.upper():
                    return view, metric
        return None

    def joins_between(self, a: str, b: str) -> list[Join]:
        """Every confirmed join that links views ``a`` and ``b``, in either direction."""
        return [j for j in self.joins if {j.from_view, j.to_view} == {a, b}]

    def code_pair(self, view: str, val_column: str) -> CodePair | None:
        for pair in self.code_pairs:
            if pair.view == view and pair.val_column == val_column:
                return pair
        return None

    def join_path(self, views: list[str]) -> list[Join] | None:
        """The confirmed joins that link ``views``, or ``None`` if they cannot be linked.

        A breadth-first search from the first view over the confirmed joins. Joins to the codes
        view are left out: a code join is asked for by its column, see :meth:`code_join`.
        """
        names = [v.upper() for v in views]
        if not names or any(n not in self.views for n in names):
            return None
        edges = [j for j in self.joins if not j.fixed]
        parent: dict[str, tuple[str, Join] | None] = {names[0]: None}
        queue = deque([names[0]])
        while queue:
            here = queue.popleft()
            for join in edges:
                if here not in (join.from_view, join.to_view):
                    continue
                there = join.to_view if here == join.from_view else join.from_view
                if there not in parent:
                    parent[there] = (here, join)
                    queue.append(there)
        if any(n not in parent for n in names):
            return None
        path: list[Join] = []
        for name in names[1:]:
            step = parent[name]
            while step is not None:
                here, join = step
                if join not in path:
                    path.append(join)
                step = parent[here]
        return path

    def code_join(self, view: str, val_column: str) -> Join | None:
        """The join from a code pair of ``view`` to the codes view."""
        for join in self.joins:
            if (
                join.fixed
                and join.from_view == view.upper()
                and val_column.upper() in join.from_columns
            ):
                return join
        return None

    def to_json(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "codes_view": self.codes_view,
            "families": dict(self.families),
            "views": {
                v.name: {
                    "family": v.family,
                    "source": v.source,
                    "use_when": v.use_when,
                    "primary_key": list(v.primary_key),
                    "synonyms": list(v.synonyms),
                    "default_filters": [
                        {"column": f.column, "op": f.op, "value": f.value, "note": f.note}
                        for f in v.default_filters
                    ],
                    "fields": {
                        f.name: {
                            "datatype": f.datatype,
                            "label": f.label,
                            "description": f.description,
                            "pii": f.pii,
                            "synonyms": list(f.synonyms),
                        }
                        for f in v.fields.values()
                    },
                    # Only when there is one: an index without metrics stays as it was before them.
                    **(
                        {
                            "metrics": [
                                {
                                    "name": m.name,
                                    "expression": m.expression,
                                    "description": m.description,
                                    "datatype": m.datatype,
                                }
                                for m in v.metrics
                            ]
                        }
                        if v.metrics
                        else {}
                    ),
                }
                for v in self.views.values()
            },
            "joins": [
                {
                    "name": j.name,
                    "from": j.from_view,
                    "to": j.to_view,
                    "from_columns": list(j.from_columns),
                    "to_columns": list(j.to_columns),
                    "fixed": dict(j.fixed),
                }
                for j in self.joins
            ],
            "code_pairs": [
                {"view": p.view, "val": p.val_column, "code": p.code_column}
                for p in self.code_pairs
            ],
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> Index:
        views = {
            name: View(
                name=name,
                family=v.get("family", ""),
                source=v["source"],
                use_when=v.get("use_when", ""),
                primary_key=tuple(v.get("primary_key", [])),
                synonyms=tuple(v.get("synonyms", [])),
                default_filters=tuple(Filter(**f) for f in v.get("default_filters", [])),
                metrics=tuple(Metric(**m) for m in v.get("metrics", [])),
                fields={
                    fname: Field(
                        name=fname,
                        datatype=f.get("datatype", ""),
                        label=f.get("label", ""),
                        description=f.get("description", ""),
                        pii=bool(f.get("pii")),
                        synonyms=tuple(f.get("synonyms", [])),
                    )
                    for fname, f in v["fields"].items()
                },
            )
            for name, v in data["views"].items()
        }
        joins = tuple(
            Join(
                name=j["name"],
                from_view=j["from"],
                to_view=j["to"],
                from_columns=tuple(j["from_columns"]),
                to_columns=tuple(j["to_columns"]),
                fixed=dict(j.get("fixed", {})),
            )
            for j in data.get("joins", [])
        )
        pairs = tuple(
            CodePair(view=p["view"], val_column=p["val"], code_column=p["code"])
            for p in data.get("code_pairs", [])
        )
        return cls(
            version=int(data["version"]),
            views=views,
            joins=joins,
            code_pairs=pairs,
            codes_view=data.get("codes_view", ""),
            families=dict(data.get("families", {})),
        )

    @classmethod
    def load(cls, path: Path) -> Index:
        return cls.from_json(json.loads(path.read_text(encoding="utf-8")))
