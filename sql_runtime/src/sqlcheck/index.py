"""The compiled semantic index: what the tools and the checks read.

A publish compiles the Ossie YAML files into one ``index.json``: a card per view, the confirmed
joins and the code pairs. Nothing here calls a model or a database.
"""

from __future__ import annotations

import hashlib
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
    # From its Metric concept (OKF ``type: Metric``), when analysts approved one: the only columns of
    # the view it may be grouped, filtered or sorted by, the column a time period filters on, and why.
    dimensions: tuple[str, ...] = ()
    default_time: str = ""
    concept: str = ""


@dataclass(frozen=True)
class Rule:
    """A house rule that analysts own: an OKF concept (``type: Rule``) published with the semantic
    version. ``scope`` holds ``all``, ``family:<name>`` or ``view:<VIEW>`` entries; ``sha256`` is the
    hash of ``text``, so an answer can say exactly which wording it followed."""

    id: str
    title: str
    text: str
    scope: tuple[str, ...] = ("all",)
    sha256: str = ""

    def applies(self, views: dict[str, View], families: frozenset[str] | None = None) -> bool:
        """True when the rule is about the views in ``views``, cut to ``families`` when given."""
        for entry in self.scope:
            kind, _, name = entry.partition(":")
            if kind == "all":
                return True
            if (
                kind == "family"
                and (families is None or name in families)
                and any(v.family == name for v in views.values())
            ):
                return True
            if (
                kind == "view"
                and name.upper() in views
                and (families is None or views[name.upper()].family in families)
            ):
                return True
        return False


CURRENCY_TEXT = (
    "Amounts in different currencies are never added together. A statement that adds, averages or "
    "compares amounts (SUM, AVG, MIN, MAX) that can be in more than one currency shows the currency "
    "column of those amounts and groups by it, even when the question does not ask for it. That column "
    "is expected, never an extra column. The rule is only for such totals: a statement that lists rows "
    "one by one, with no SUM, AVG, MIN or MAX, shows the amount as it is and adds no currency column "
    "the question did not ask for. A count is not an amount. When a view has no currency column "
    'for its amounts, follow its "use when" note; when the note gives no way, the question cannot be '
    "answered, and the answer says that the amounts are in different currencies and the data does not "
    "say which."
)
# An index published before rules existed has no "rules" key: it gets this rule, which until then
# was written into the prompts. An index that has the key, even empty, gets what it holds.
LEGACY_RULES: tuple[Rule, ...] = (
    Rule(
        id="currency-by-currency",
        title="Amounts are shown currency by currency",
        text=CURRENCY_TEXT,
    ),
)


def text_hash(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.strip().encode("utf-8")).hexdigest()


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
    rules: tuple[Rule, ...] = ()

    def rules_for(self, families: frozenset[str] | None = None) -> list[Rule]:
        """The rules about this index's views, cut to ``families`` when given."""
        return [r for r in self.rules if r.applies(self.views, families)]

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
                                    **(
                                        {
                                            "dimensions": list(m.dimensions),
                                            "default_time": m.default_time,
                                            "concept": m.concept,
                                        }
                                        if m.dimensions
                                        else {}
                                    ),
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
            "rules": [
                {
                    "id": r.id,
                    "title": r.title,
                    "text": r.text,
                    "scope": list(r.scope),
                    "sha256": r.sha256,
                }
                for r in self.rules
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
                metrics=tuple(
                    Metric(**{**m, "dimensions": tuple(m.get("dimensions", ()))})
                    for m in v.get("metrics", [])
                ),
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
            rules=tuple(
                Rule(
                    id=r["id"],
                    title=r.get("title", ""),
                    text=r["text"],
                    scope=tuple(r.get("scope") or ("all",)),
                    sha256=r.get("sha256", ""),
                )
                for r in data["rules"]
            )
            if "rules" in data
            else tuple(Rule(**{**r.__dict__, "sha256": text_hash(r.text)}) for r in LEGACY_RULES),
        )

    @classmethod
    def load(cls, path: Path) -> Index:
        return cls.from_json(json.loads(path.read_text(encoding="utf-8")))
