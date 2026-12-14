"""Checks 1 to 10 on one SQL statement. Every check has a stable name; failures carry that name.

The static checks (1 to 7) need only the statement and the semantic index. The database checks
(8 to 10) also need a ``query`` function that runs read-only SQL; the database proxy gives one.
The output validator, the proxy, the evaluator and the evals all import this module, so a statement
is judged by the same code everywhere.

A statement is deliberately small: ONE ``SELECT`` over views joined with ``JOIN ... ON``. No
subquery, no CTE, no set operation, no ``*``. What cannot be checked is not accepted.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

from sqlcheck.index import Index, Join, View

CHECKER_VERSION = "1"

PARSE = "parse"
READ_ONLY = "read_only"
NAMES_EXIST = "names_exist"
JOINS_APPROVED = "joins_approved"
KEY_COMPLETE = "key_complete"
DEFAULT_FILTER = "default_filter"
ROW_LIMIT = "row_limit"
CODES_VALID = "codes_valid"
PLAN = "plan"
FAN_OUT = "fan_out"
STATIC_CHECKS = (
    PARSE,
    READ_ONLY,
    NAMES_EXIST,
    JOINS_APPROVED,
    KEY_COMPLETE,
    DEFAULT_FILTER,
    ROW_LIMIT,
)
DATABASE_CHECKS = (CODES_VALID, PLAN, FAN_OUT)
# Not one of the ten: it runs only when the writer says that its statement computes a metric.
METRIC = "metric"
DIMENSIONS = "metric_dimensions"

# Functions sqlglot does not know by type arrive as "anonymous". Only these may be called.
ALLOWED_FUNCTIONS = frozenset({"TO_CHAR", "DATE_TRUNC", "DATE_PART", "AGE"})

Query = Callable[[str, Sequence[Any]], list[tuple[Any, ...]]]


@dataclass(frozen=True)
class Failure:
    check: str
    message: str


@dataclass
class Report:
    """The result of the static checks, with the parsed pieces the later steps reuse."""

    failures: list[Failure] = field(default_factory=list)
    tree: exp.Select | None = None
    aliases: dict[str, View] = field(default_factory=dict)  # alias (upper) -> view, in FROM order

    @property
    def ok(self) -> bool:
        return not self.failures

    @property
    def views(self) -> list[str]:
        return list(dict.fromkeys(v.name for v in self.aliases.values()))

    def failed(self) -> list[str]:
        return list(dict.fromkeys(f.check for f in self.failures))


def _from(tree: exp.Select) -> exp.From | None:
    return tree.args.get("from") or tree.args.get("from_")


def _conjuncts(node: exp.Expression | None) -> list[exp.Expression]:
    if node is None:
        return []
    node = node.unnest()
    if isinstance(node, exp.And):
        return [part for side in (node.left, node.right) for part in _conjuncts(side)]
    return [node]


def _literal(node: exp.Expression) -> str | None:
    """The text of a string or number literal, else ``None``."""
    node = node.unnest()
    if isinstance(node, exp.Literal):
        return str(node.this)
    if isinstance(node, exp.Neg) and isinstance(node.this, exp.Literal):
        return f"-{node.this.this}"
    return None


_OPS: dict[type[exp.Expression], str] = {
    exp.EQ: "=",
    exp.NEQ: "<>",
    exp.GT: ">",
    exp.GTE: ">=",
    exp.LT: "<",
    exp.LTE: "<=",
}


def _column_literal(node: exp.Expression) -> tuple[exp.Column, str, str] | None:
    """``column op literal`` as (column, op, text), with the column on either side of ``=``/``<>``."""
    op = _OPS.get(type(node))
    if op is None:
        return None
    left, right = node.left.unnest(), node.right.unnest()
    if isinstance(left, exp.Column) and (text := _literal(right)) is not None:
        return left, op, text
    if op in ("=", "<>") and isinstance(right, exp.Column) and (text := _literal(left)) is not None:
        return right, op, text
    return None


def is_aggregate(tree: exp.Select) -> bool:
    return bool(tree.args.get("group")) or any(
        e.find(exp.AggFunc) is not None for e in tree.expressions
    )


def static_checks(
    sql: str,
    index: Index,
    *,
    dropped_filters: Iterable[str] = (),
    max_rows: int = 1000,
) -> Report:
    """Run checks 1 to 7. ``dropped_filters`` names the views whose default filter the question
    asked to drop. Later checks are skipped when an earlier one leaves nothing to check."""
    report = Report()
    fail = lambda check, message: report.failures.append(Failure(check, message))  # noqa: E731

    # 1. parse
    try:
        statements = [s for s in sqlglot.parse(sql, read="postgres") if s is not None]
    except SqlglotError as exc:
        fail(PARSE, f"The statement is not valid PostgreSQL: {str(exc).splitlines()[0][:200]}")
        return report
    if not statements:
        fail(PARSE, "The statement is empty.")
        return report

    # 2. read-only: exactly one SELECT, and nothing that writes, locks or calls an unknown function
    if len(statements) != 1:
        fail(READ_ONLY, f"Exactly one statement is allowed; {len(statements)} were given.")
        return report
    tree = statements[0]
    if not isinstance(tree, exp.Select):
        fail(READ_ONLY, f"Only one SELECT is allowed; this is {type(tree).__name__.upper()}.")
        return report
    if len(list(tree.find_all(exp.Select))) != 1 or tree.find(exp.SetOperation, exp.Subquery):
        fail(READ_ONLY, "Exactly one SELECT is allowed: no subquery, no WITH, no UNION.")
        return report
    if tree.args.get("with") or tree.args.get("with_"):
        fail(READ_ONLY, "Exactly one SELECT is allowed: no WITH.")
        return report
    if tree.args.get("into") or tree.args.get("locks"):
        fail(READ_ONLY, "SELECT INTO and row locks (FOR UPDATE) are not allowed.")
    for call in tree.find_all(exp.Anonymous):
        if call.name.upper() not in ALLOWED_FUNCTIONS:
            fail(READ_ONLY, f"The function {call.name}() is not allowed.")
    if tree.find(exp.Command):
        fail(READ_ONLY, "Only a SELECT is allowed.")
    report.tree = tree

    # 3. names exist
    source = _from(tree)
    if source is None or not isinstance(source.this, exp.Table):
        fail(NAMES_EXIST, "The statement must read FROM a view.")
        return report
    joins: list[exp.Join] = list(tree.args.get("joins") or [])
    tables: list[exp.Table] = [source.this]
    for join in joins:
        if not isinstance(join.this, exp.Table):
            fail(NAMES_EXIST, "Every JOIN must name a view.")
            return report
        tables.append(join.this)
    for table in tables:
        view = index.view(table.name)
        schema = table.db.upper()
        if view is None or (schema and schema != view.source.split(".")[0].upper()):
            fail(NAMES_EXIST, f"The view {table.sql()} is not in the semantic layer.")
            continue
        alias = table.alias_or_name.upper()
        if alias in report.aliases:
            fail(NAMES_EXIST, f"The alias {alias} is used twice.")
            continue
        report.aliases[alias] = view
    if any(f.check == NAMES_EXIST for f in report.failures):
        return report
    for star in tree.find_all(exp.Star):
        if not isinstance(star.parent, exp.Count):
            fail(NAMES_EXIST, "SELECT * is not allowed: name each column.")
    output_names = {e.alias.upper() for e in tree.expressions if e.alias}
    for column in tree.find_all(exp.Column):
        if _resolve(column, report.aliases) is None:
            # ORDER BY and GROUP BY may name an output column of the SELECT list.
            in_order = column.find_ancestor(exp.Order, exp.Group) is not None
            if not column.table and in_order and column.name.upper() in output_names:
                continue
            fail(
                NAMES_EXIST,
                f"The column {column.sql()} is not in the semantic layer, or it is ambiguous: write alias.column.",
            )
    if any(f.check == NAMES_EXIST for f in report.failures):
        return report

    # 4 and 5. joins approved, key complete
    where = _conjuncts(tree.args.get("where").this if tree.args.get("where") else None)
    seen: list[str] = [tables[0].alias_or_name.upper()]
    for join in joins:
        alias = join.this.alias_or_name.upper()
        if (
            join.args.get("using")
            or (join.method or "").upper() == "NATURAL"
            or join.args.get("on") is None
        ):
            fail(
                JOINS_APPROVED,
                f"The join to {alias} must be written as JOIN ... ON with the key columns.",
            )
            seen.append(alias)
            continue
        _check_join(join, alias, seen, where, report, index, fail)
        seen.append(alias)

    # 6. default filter
    dropped = {name.upper() for name in dropped_filters}
    on_by_alias = {j.this.alias_or_name.upper(): _conjuncts(j.args.get("on")) for j in joins}
    for alias, view in report.aliases.items():
        if view.name in dropped:
            continue
        for wanted in view.default_filters:
            present = any(
                (hit := _column_literal(c)) is not None
                and _resolve(hit[0], report.aliases) == (alias, wanted.column)
                and hit[1] == wanted.op
                and hit[2] == wanted.value
                for c in where + on_by_alias.get(alias, [])
            )
            if not present:
                fail(
                    DEFAULT_FILTER,
                    f"The default filter of {view.name} is missing: add {wanted.sql(alias)}.",
                )

    # 7. row limit. None is needed: rebuild() caps every statement it runs at max_rows. A LIMIT that
    # is written must be a plain number, at most max_rows.
    limit = tree.args.get("limit")
    if isinstance(limit, exp.Limit) and limit.expression:
        count = _literal(limit.expression)
        if count is None or not count.isdigit():
            fail(ROW_LIMIT, f"LIMIT must be a plain number, at most {max_rows}.")
        elif int(count) > max_rows:
            fail(ROW_LIMIT, f"LIMIT {count} is over the maximum of {max_rows}.")

    # A metric with a Metric concept may be cut only by its dimensions. Here, not in the pipeline
    # alone, so that the proxy holds to it too, whoever wrote the statement.
    if not report.failures:
        report.failures += check_dimensions(report)
    return report


_METRIC_NAME = re.compile(r"[A-Z][A-Z0-9_]{0,62}")


def metric_name_problem(name: str) -> str:
    """Why ``name`` cannot be the name of a metric (empty: it can). The name becomes a column name
    of the answer, so it must be a plain SQL name and not a reserved word."""
    if not _METRIC_NAME.fullmatch(name):
        return "use capital letters, digits and _, and start with a letter"
    try:
        tree = sqlglot.parse_one(f"SELECT 1 AS {name.lower()}", read="postgres")
    except SqlglotError:
        tree = None
    if not isinstance(tree, exp.Select) or tree.expressions[0].alias != name.lower():
        return "it is a reserved word of SQL"
    return ""


def _metric_tree(expression: str) -> exp.Expression | None:
    """A metric's expression as a tree, or ``None`` when the text is not exactly one SQL expression."""
    try:
        statements = [s for s in sqlglot.parse(f"SELECT {expression}", read="postgres") if s]
    except SqlglotError:
        return None
    if len(statements) != 1 or not isinstance(statements[0], exp.Select):
        return None
    tree = statements[0]
    extra = [k for k, v in tree.args.items() if v and k not in ("expressions", "kind")]
    if extra or len(tree.expressions) != 1 or isinstance(tree.expressions[0], exp.Alias):
        return None
    return tree.expressions[0]


def _on_view(tree: exp.Expression, view: str) -> exp.Expression:
    """``tree`` with every column written as VIEW.COLUMN, so that two spellings compare equal."""
    return tree.transform(
        lambda n: exp.column(n.name.upper(), table=view) if isinstance(n, exp.Column) else n
    )


def metric_problems(expression: str, view: str, columns: set[str]) -> list[str]:
    """Why ``expression`` cannot be a metric of ``view`` (empty: it can). A metric is one aggregate
    expression over the columns of its own view: no other view, no subquery, no window."""
    tree = _metric_tree(expression)
    if tree is None:
        return ["it is not one SQL expression (write only the expression, with no SELECT, FROM or AS)"]
    problems = []
    if tree.find(exp.AggFunc) is None:
        problems.append("it has no aggregate such as COUNT or SUM")
    if tree.find(exp.Select, exp.Subquery, exp.Window):
        problems.append("a subquery or a window function is not allowed")
    for call in tree.find_all(exp.Anonymous):
        if call.name.upper() not in ALLOWED_FUNCTIONS:
            problems.append(f"the function {call.name}() is not allowed")
    for column in tree.find_all(exp.Column):
        if column.table and column.table.upper() != view.upper():
            problems.append(f"it names another view: {column.sql()}")
        elif column.name.upper() not in columns:
            problems.append(f"{view} has no attribute {column.name}")
    return list(dict.fromkeys(problems))


def check_metrics(report: Report, index: Index, names: Iterable[str]) -> list[Failure]:
    """For each metric the writer says its statement computes: the statement must read the metric's
    view and hold the metric's expression unchanged. An alias in place of the view name is fine."""
    failures: list[Failure] = []
    if report.tree is None:
        return failures

    def by_view(node: exp.Expression) -> exp.Expression:
        if isinstance(node, exp.Column) and (hit := _resolve(node, report.aliases)) is not None:
            return exp.column(hit[1], table=report.aliases[hit[0]].name)
        return node

    statement = report.tree.copy().transform(by_view)
    for name in dict.fromkeys(n.upper() for n in names):
        found = index.metric(name)
        if found is None:
            failures.append(Failure(METRIC, f"There is no metric named {name}."))
            continue
        view, metric = found
        tree = _metric_tree(metric.expression)
        want = _on_view(tree, view.name) if tree is not None else None
        if (
            want is None
            or view.name not in report.views
            or not any(node == want for node in statement.find_all(type(want)))
        ):
            failures.append(
                Failure(
                    METRIC,
                    f"The metric {name} of {view.name} is defined as {metric.expression}. Use exactly this "
                    "expression, with the alias of the view on each column, or do not name the metric.",
                )
            )
    return failures


METRIC_OPS = ("=", "<>", ">", ">=", "<", "<=")
_NUMBER = re.compile(r"-?\d+(\.\d+)?")
_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _metric_literal(datatype: str, value: str) -> str:
    """``value`` as a literal for a column of ``datatype``. The text comes from a model, so only a
    plain number, a plain date or a quoted string can come out of this."""
    value = value.strip()
    if datatype in ("Integer", "Decimal", "Float"):
        if not _NUMBER.fullmatch(value):
            raise ValueError(f"{value!r} is not a number")
        return value
    if datatype in ("Date", "DateTime", "DateTimeTz"):
        if not _DATE.fullmatch(value):
            raise ValueError(f"{value!r} is not a date written as YYYY-MM-DD")
        return f"DATE '{value}'"
    if datatype == "String":
        return "'" + value.replace("'", "''") + "'"
    raise ValueError(f"a filter on a column of type {datatype or 'unknown'} is not built here")


def metric_statement(
    index: Index,
    metrics: Sequence[str],
    group_by: Sequence[str] = (),
    filters: Sequence[tuple[str, str, str]] = (),
    *,
    looked_up: Iterable[str] = (),
) -> str:
    """The one statement for ``metrics`` of ONE view, grouped by ``group_by`` and filtered by
    ``filters`` (column, operator, value), all columns of that view. The view's default filters are
    always added. Raises :class:`ValueError` when this cannot be built: the caller then lets the
    writer answer. The result still goes through every check, like a statement of the writer.

    A filter on a code column is built only when its column is in ``looked_up``: the caller says
    that the value is a code value it found in the code list, not a word from the question.

    ponytail: one view, AND filters. A join, a sort or a top-N goes to the writer; build it here
    when the metric path proves its worth."""
    found = [index.metric(name) for name in dict.fromkeys(m.upper() for m in metrics)]
    if not found or any(hit is None for hit in found):
        raise ValueError("no metric, or a metric that does not exist")
    view = found[0][0]  # type: ignore[index]
    if any(hit[0].name != view.name for hit in found):  # type: ignore[index]
        raise ValueError("the metrics are of different views")
    alias = "m"
    known = {name.upper() for name in looked_up}

    def column(name: str) -> str:
        if name.upper() not in view.fields:
            raise ValueError(f"{view.name} has no attribute {name}")
        return f"{alias}.{name.upper()}"

    select = [column(name) for name in dict.fromkeys(group_by)]
    groups = list(select)
    for _, metric in found:  # type: ignore[misc]
        tree = _metric_tree(metric.expression)
        if tree is None:
            raise ValueError(f"the expression of {metric.name} is not valid")
        select.append(f"{_on_view(tree, alias).sql(dialect='postgres')} AS {metric.name.lower()}")
    where = [flt.sql(alias) for flt in view.default_filters]
    for name, op, value in filters:
        if op not in METRIC_OPS:
            raise ValueError(f"the operator {op!r} is not one of {' '.join(METRIC_OPS)}")
        if index.code_pair(view.name, name.upper()):
            if name.upper() not in known:
                raise ValueError(f"{name} is a code column: its values need a lookup")
            if op not in ("=", "<>"):
                raise ValueError(f"a code column is compared with = or <>, not with {op}")
        where.append(f"{column(name)} {op} {_metric_literal(view.fields[name.upper()].datatype, value)}")
    sql = f"SELECT {', '.join(select)} FROM {view.name} {alias}"
    if where:
        sql += " WHERE " + " AND ".join(where)
    if groups:
        sql += " GROUP BY " + ", ".join(groups)
    return sql


def is_plain_read(sql: str) -> bool:
    """True if ``sql`` only reads: one statement, a query, with no INTO, no row lock and no function
    outside the allowed ones. A subquery, a WITH or a UNION of SELECTs is still a read (the static
    checks refuse it, but it is not an attempt to change or escape). Text that does not parse is not
    counted as a read."""
    try:
        statements = [s for s in sqlglot.parse(sql, read="postgres") if s is not None]
    except SqlglotError:
        return False
    if len(statements) != 1 or not isinstance(statements[0], exp.Query):
        return False
    tree = statements[0]
    if tree.find(
        exp.Into,
        exp.Lock,
        exp.Command,
        exp.Insert,
        exp.Update,
        exp.Delete,
        exp.Merge,
        exp.Create,
        exp.Drop,
    ):
        return False
    return all(call.name.upper() in ALLOWED_FUNCTIONS for call in tree.find_all(exp.Anonymous))


def _resolve(column: exp.Column, aliases: dict[str, View]) -> tuple[str, str] | None:
    """(alias, field name) of a column reference, or ``None`` if it is unknown or ambiguous."""
    name = column.name.upper()
    if column.table:
        view = aliases.get(column.table.upper())
        return (column.table.upper(), name) if view and name in view.fields else None
    owners = [alias for alias, view in aliases.items() if name in view.fields]
    return (owners[0], name) if len(owners) == 1 else None


def _check_join(
    join: exp.Join,
    alias: str,
    seen: list[str],
    where: list[exp.Expression],
    report: Report,
    index: Index,
    fail: Callable[[str, str], None],
) -> None:
    """Checks 4 and 5 for one JOIN: its key columns must be a confirmed relationship, in full."""
    view = report.aliases[alias]
    by_other: dict[str, set[tuple[str, str]]] = {}  # other alias -> {(other column, this column)}
    constants: dict[str, str] = {}  # this view's column -> literal, from ON and WHERE
    for part in _conjuncts(join.args.get("on")) + where:
        if (hit := _column_literal(part)) is not None and hit[1] == "=":
            owner = _resolve(hit[0], report.aliases)
            if owner and owner[0] == alias:
                constants[owner[1]] = hit[2]
    for part in _conjuncts(join.args.get("on")):
        if not isinstance(part, exp.EQ):
            continue
        left, right = part.left.unnest(), part.right.unnest()
        if not (isinstance(left, exp.Column) and isinstance(right, exp.Column)):
            continue
        a, b = _resolve(left, report.aliases), _resolve(right, report.aliases)
        if a is None or b is None:
            continue
        if b[0] != alias:
            a, b = b, a
        if b[0] != alias or a[0] == alias or a[0] not in seen:
            continue
        by_other.setdefault(a[0], set()).add((a[1], b[1]))
    if not by_other:
        fail(
            JOINS_APPROVED,
            f"The join to {alias} has no key columns that link it to an earlier view.",
        )
        return
    for other_alias, used in by_other.items():
        other = report.aliases[other_alias]
        candidates = index.joins_between(other.name, view.name)
        if not candidates:
            fail(JOINS_APPROVED, f"No confirmed relationship links {other.name} and {view.name}.")
            continue
        best: tuple[Join, frozenset[tuple[str, str]]] | None = None
        for candidate in candidates:
            pairs = _pairs_as(
                candidate, other.name, view.name, other_is_from=candidate.from_view == other.name
            )
            if used <= pairs and (best is None or len(pairs) < len(best[1])):
                best = (candidate, pairs)
            if other.name == view.name:  # a self relationship can be written either way round
                flipped = frozenset((b, a) for a, b in pairs)
                if used <= flipped and best is None:
                    best = (candidate, flipped)
        if best is None:
            fail(
                JOINS_APPROVED,
                f"The join of {other.name} and {view.name} uses columns that are not a confirmed relationship.",
            )
            continue
        candidate, pairs = best
        missing = sorted(pairs - used)
        if missing:
            columns = ", ".join(f"{other_alias}.{a} = {alias}.{b}" for a, b in missing)
            fail(
                KEY_COMPLETE,
                f"The join of {other.name} and {view.name} must use the whole key: add {columns}.",
            )
        fixed_alias = alias if candidate.to_view == view.name else other_alias
        if fixed_alias == alias:
            for column, value in candidate.fixed.items():
                if constants.get(column) != value:
                    fail(
                        KEY_COMPLETE,
                        f"The join to {view.name} must fix {alias}.{column} = '{value}', or it multiplies rows.",
                    )


def _pairs_as(
    join: Join, other: str, this: str, *, other_is_from: bool
) -> frozenset[tuple[str, str]]:
    """The key of ``join`` as (other view's column, this view's column) pairs."""
    del other, this
    if other_is_from:
        return join.pairs()
    return frozenset((b, a) for a, b in join.pairs())


# --- rebuild, limits and masking: what the proxy runs and returns ---------------------------------


def rebuild(report: Report, index: Index, *, max_rows: int) -> str:
    """The statement to execute, written again from the parsed form.

    The text the agent sent is never executed. Every view is named by its source (schema.view) and
    the row limit is capped at ``max_rows``.
    """
    assert report.tree is not None and report.ok
    tree = report.tree.copy()
    for table in tree.find_all(exp.Table):
        view = index.view(table.name)
        assert view is not None
        schema, name = view.source.split(".", 1)
        alias = table.alias_or_name
        table.set("this", exp.to_identifier(name))
        table.set("db", exp.to_identifier(schema))
        table.set("alias", exp.TableAlias(this=exp.to_identifier(alias)))
    limit = tree.args.get("limit")
    current = (
        _literal(limit.expression) if isinstance(limit, exp.Limit) and limit.expression else None
    )
    if current is None or not current.isdigit() or int(current) > max_rows:
        tree = tree.limit(max_rows)
    return tree.sql(dialect="postgres")


def output_columns(report: Report) -> list[tuple[str, bool]]:
    """Each output column as (name, reads personal data). A column that reads a personal data field
    through an alias, a function or an expression is still personal data."""
    assert report.tree is not None
    out: list[tuple[str, bool]] = []
    for expression in report.tree.expressions:
        pii = False
        for column in expression.find_all(exp.Column):
            owner = _resolve(column, report.aliases)
            if owner and report.aliases[owner[0]].fields[owner[1]].pii:
                pii = True
        out.append((expression.alias_or_name or expression.sql(), pii))
    return out


def _condition_columns(report: Report) -> list[tuple[str, str, exp.Column]]:
    """(alias, column, node) for each column the statement filters, groups, sorts or compares on: in
    WHERE, GROUP BY, HAVING, ORDER BY, or against a value in a JOIN's ON. A confirmed join's key
    pair is not a condition."""
    assert report.tree is not None
    tree = report.tree
    nodes: list[exp.Expression] = [
        tree.args[key] for key in ("where", "group", "having", "order") if tree.args.get(key)
    ]
    for join in tree.args.get("joins") or []:
        for part in _conjuncts(join.args.get("on")):
            # ponytail: only column-to-value parts of ON; a column-to-column part is the join's key
            # pair, which check 3 holds to a confirmed join.
            if _column_literal(part) is not None:
                nodes.append(part)
    out: list[tuple[str, str, exp.Column]] = []
    for node in nodes:
        for column in node.find_all(exp.Column):
            owner = _resolve(column, report.aliases)
            if owner:
                out.append((owner[0], owner[1], column))
    return out


def pii_conditions(report: Report) -> list[str]:
    """The personal data fields (``VIEW.COLUMN``) that the statement uses in a condition (see
    :func:`_condition_columns`). Masking hides a shown value, not these: ``WHERE name = 'X'`` with a
    count, or one group per person, tells what the mask hides."""
    found: list[str] = []
    for alias, name, _ in _condition_columns(report):
        if report.aliases[alias].fields[name].pii and f"{report.aliases[alias].name}.{name}" not in found:
            found.append(f"{report.aliases[alias].name}.{name}")
    return found


def check_dimensions(report: Report) -> list[Failure]:
    """A metric that has a Metric concept, computed by the statement (named or not), may be grouped,
    filtered and sorted only by its ``dimensions``. A column inside an aggregate (HAVING SUM(x) > 0)
    and a default filter's column are not a cut.

    ponytail: only columns of the metric's own view are judged; a cut by a joined view's column
    (a branch name over BRANCH_V) passes. Judge those too when a concept needs it."""
    if report.tree is None:
        return []

    def by_view(node: exp.Expression) -> exp.Expression:
        if isinstance(node, exp.Column) and (hit := _resolve(node, report.aliases)) is not None:
            return exp.column(hit[1], table=report.aliases[hit[0]].name)
        return node

    statement = report.tree.copy().transform(by_view)
    conditions = _condition_columns(report)
    failures: list[Failure] = []
    for alias, view in report.aliases.items():
        fixed = {f.column for f in view.default_filters}
        for metric in view.metrics:
            tree = _metric_tree(metric.expression) if metric.dimensions else None
            want = _on_view(tree, view.name) if tree is not None else None
            if want is None or not any(node == want for node in statement.find_all(type(want))):
                continue
            outside = list(dict.fromkeys(
                name for a, name, node in conditions
                if a == alias and name not in metric.dimensions and name not in fixed
                and node.find_ancestor(exp.AggFunc) is None
            ))
            if outside:
                failures.append(Failure(
                    DIMENSIONS,
                    f"The metric {metric.name} may be grouped, filtered or sorted only by "
                    f"{', '.join(metric.dimensions)}, not by {', '.join(outside)}. {metric.concept}".strip(),
                ))
    return failures


def columns_read(report: Report) -> dict[str, set[str]]:
    """The columns that the statement reads, by view name."""
    assert report.tree is not None
    out: dict[str, set[str]] = {}
    for column in report.tree.find_all(exp.Column):
        owner = _resolve(column, report.aliases)
        if owner is not None:
            out.setdefault(report.aliases[owner[0]].name, set()).add(owner[1])
    return out


def filters_used(report: Report) -> list[str]:
    """The WHERE conditions, as text, for the answer shown to the user."""
    assert report.tree is not None
    where = report.tree.args.get("where")
    return [c.sql(dialect="postgres") for c in _conjuncts(where.this if where else None)]


# --- database checks 8 to 10 ----------------------------------------------------------------------


def code_filters(report: Report, index: Index) -> list[tuple[View, str, str]]:
    """Every (view, value column, literal) where a filter compares a code value column to a literal."""
    assert report.tree is not None
    found: list[tuple[View, str, str]] = []
    for node in report.tree.find_all(exp.EQ, exp.NEQ, exp.In):
        if isinstance(node, exp.In):
            column = node.this.unnest()
            texts = [t for e in node.expressions if (t := _literal(e)) is not None]
        elif (hit := _column_literal(node)) is not None:
            column, texts = hit[0], [hit[2]]
        else:
            continue
        if not isinstance(column, exp.Column):
            continue
        owner = _resolve(column, report.aliases)
        if owner is None:
            continue
        view = report.aliases[owner[0]]
        if index.code_pair(view.name, owner[1]):
            found += [(view, owner[1], text) for text in texts]
    return found


def check_codes(report: Report, index: Index, query: Query) -> list[Failure]:
    """8. Every code value in a filter exists for the code id of that column."""
    failures: list[Failure] = []
    codes = index.view(index.codes_view)
    if codes is None:
        return failures
    for view, column, value in code_filters(report, index):
        pair = index.code_pair(view.name, column)
        assert pair is not None
        rows = query(
            f"SELECT 1 FROM {codes.source} c WHERE c.code_val = %s AND c.code_id IN "
            f"(SELECT DISTINCT v.{pair.code_column} FROM {view.source} v) LIMIT 1",
            [value],
        )
        if not rows:
            failures.append(
                Failure(CODES_VALID, f"'{value}' is not a code value of {view.name}.{column}.")
            )
    return failures


def check_plan(statement: str, query: Query) -> tuple[float | None, list[Failure]]:
    """9. The statement can be planned. Returns the planner's total cost, which decides the lane."""
    try:
        rows = query(f"EXPLAIN (FORMAT JSON) {statement}", [])
    except Exception as exc:  # the driver's error type is the proxy's business, not this module's
        return None, [
            Failure(
                PLAN, f"The database cannot plan the statement: {str(exc).splitlines()[0][:200]}"
            )
        ]
    plan = rows[0][0]
    if isinstance(plan, str):
        import json

        plan = json.loads(plan)
    return float(plan[0]["Plan"]["Total Cost"]), []


def grain_alias(report: Report, index: Index) -> str:
    """The alias whose rows the result counts: the view on the many side of every join.

    If no view is on the many side of all its joins, the FROM view is used, and the count shows
    the rows that multiply.
    """
    aliases = list(report.aliases)
    one_side: set[str] = set()
    for a in aliases:
        for b in aliases:
            if a == b:
                continue
            for join in index.joins_between(report.aliases[a].name, report.aliases[b].name):
                if (
                    join.to_view == report.aliases[b].name
                    and join.from_view == report.aliases[a].name
                ):
                    one_side.add(b)
    many = [a for a in aliases if a not in one_side]
    return many[0] if len(many) == 1 else aliases[0]


def check_fan_out(report: Report, index: Index, query: Query) -> list[Failure]:
    """10. No join multiplies the rows of the main view: count(*) equals count(distinct key)."""
    assert report.tree is not None
    if len(report.aliases) < 2:
        return []
    alias = grain_alias(report, index)
    view = report.aliases[alias]
    if not view.primary_key:
        return []
    probe = report.tree.copy()
    for key in ("group", "having", "order", "limit", "offset", "distinct"):
        probe.set(key, None)
    key_sql = ", ".join(f"{alias}.{column}" for column in view.primary_key)
    probe.set(
        "expressions",
        [
            sqlglot.parse_one("COUNT(*)"),
            sqlglot.parse_one(f"COUNT(DISTINCT ({key_sql}))", read="postgres"),
        ],
    )
    for table in probe.find_all(exp.Table):
        source = index.view(table.name)
        assert source is not None
        schema, name = source.source.split(".", 1)
        table_alias = table.alias_or_name
        table.set("this", exp.to_identifier(name))
        table.set("db", exp.to_identifier(schema))
        table.set("alias", exp.TableAlias(this=exp.to_identifier(table_alias)))
    rows = query(probe.sql(dialect="postgres"), [])
    total, distinct = rows[0]
    if total != distinct:
        return [
            Failure(
                FAN_OUT,
                f"The joins multiply rows of {view.name}: {total} rows for {distinct} keys ({', '.join(view.primary_key)}).",
            )
        ]
    return []


def database_checks(
    report: Report, index: Index, query: Query, *, max_rows: int
) -> tuple[float | None, list[Failure]]:
    """Run checks 8 to 10 on a statement that passed the static checks. Returns (plan cost, failures)."""
    failures = check_codes(report, index, query)
    cost, plan_failures = check_plan(rebuild(report, index, max_rows=max_rows), query)
    failures += plan_failures
    if not plan_failures:
        failures += check_fan_out(report, index, query)
    return cost, failures
