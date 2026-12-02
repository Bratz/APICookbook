"""Make wrong and equal versions of a correct statement, to test the evaluation itself.

``broken_variants`` breaks a statement on purpose in five ways: it drops a key column from a join,
swaps a code value for another value of the same code column, uses a similar view, removes the
default filter, or returns a similar column of the same view (a status date read as an opening
date). ``equal_rewrites`` writes the same statement in another form. The evals count how
many broken variants the evaluator rejects and how many equal rewrites it accepts.
"""

from __future__ import annotations

from dataclasses import dataclass

from sqlglot import exp

from sqlcheck import checks
from sqlcheck.index import Index

DROP_KEY = "drop_key_column"
SWAP_CODE = "swap_code_value"
SIMILAR_VIEW = "similar_view"
REMOVE_FILTER = "remove_default_filter"
SIMILAR_COLUMN = "similar_column"
KINDS = (DROP_KEY, SWAP_CODE, SIMILAR_VIEW, REMOVE_FILTER, SIMILAR_COLUMN)

Codes = dict[tuple[str, str], list[str]]  # (view, value column) -> every code value of that column


@dataclass(frozen=True)
class Variant:
    kind: str
    sql: str
    dropped_filters: tuple[str, ...] = ()


def _sql(tree: exp.Expression) -> str:
    return tree.sql(dialect="postgres")


def _where_parts(tree: exp.Select) -> list[exp.Expression]:
    where = tree.args.get("where")
    return checks._conjuncts(where.this if where else None)


def _set_where(tree: exp.Select, parts: list[exp.Expression]) -> None:
    tree.set("where", exp.Where(this=exp.and_(*[p.copy() for p in parts])) if parts else None)


def broken_variants(
    sql: str,
    index: Index,
    codes: Codes,
    *,
    dropped_filters: tuple[str, ...] = (),
    similar_view_sql: str = "",
) -> list[Variant]:
    """Every wrong version of ``sql`` that applies to it. ``sql`` must pass the static checks."""
    report = checks.static_checks(sql, index, dropped_filters=dropped_filters)
    assert report.ok and report.tree is not None, report.failures
    out: list[Variant] = []

    # 1. drop a key column: the first join with two or more key columns loses one of them
    tree = report.tree.copy()
    for join in tree.args.get("joins") or []:
        parts = checks._conjuncts(join.args.get("on"))
        keys = [
            p
            for p in parts
            if isinstance(p, exp.EQ)
            and isinstance(p.left, exp.Column)
            and isinstance(p.right, exp.Column)
        ]
        if len(keys) >= 2:
            join.set("on", exp.and_(*[p.copy() for p in parts if p is not keys[0]]))
            out.append(Variant(DROP_KEY, _sql(tree), dropped_filters))
            break

    # 2. swap a code value: a filter on a code column gets another value of the same column
    tree = report.tree.copy()
    swapped = checks.static_checks(_sql(tree), index, dropped_filters=dropped_filters)
    assert swapped.tree is not None
    for node in swapped.tree.find_all(exp.EQ):
        hit = checks._column_literal(node)
        owner = checks._resolve(hit[0], swapped.aliases) if hit else None
        if hit is None or owner is None:
            continue
        view = swapped.aliases[owner[0]]
        values = sorted(codes.get((view.name, owner[1]), []))
        others = [
            v
            for v in values
            if v != hit[2]
            and not any(
                f.column == owner[1] and f.op == "<>" and f.value == v for f in view.default_filters
            )
        ]
        if index.code_pair(view.name, owner[1]) and others:
            literal = node.right if isinstance(node.left.unnest(), exp.Column) else node.left
            literal.replace(
                exp.Literal.string(
                    others[(values.index(hit[2]) if hit[2] in values else 0) % len(others)]
                )
            )
            out.append(Variant(SWAP_CODE, _sql(swapped.tree), dropped_filters))
            break

    # 3. a similar view: written by hand for each question, because the columns differ
    if similar_view_sql:
        out.append(Variant(SIMILAR_VIEW, similar_view_sql, dropped_filters))

    # 4. remove the default filter, and claim that the question asked for it
    tree = report.tree.copy()
    again = checks.static_checks(_sql(tree), index, dropped_filters=dropped_filters)
    assert again.tree is not None
    removed: list[str] = []
    kept = []
    # A filter that another condition already implies (STATUS <> 'C' beside STATUS = 'D') is left in:
    # without it the statement would be equal, not broken.
    pinned = {
        owner
        for part in _where_parts(again.tree)
        if (hit := checks._column_literal(part))
        and hit[1] == "="
        and (owner := checks._resolve(hit[0], again.aliases))
    }
    for part in _where_parts(again.tree):
        hit = checks._column_literal(part)
        owner = checks._resolve(hit[0], again.aliases) if hit else None
        view = again.aliases[owner[0]] if owner else None
        if (
            hit
            and owner
            and view
            and owner not in pinned
            and any(
                (f.column, f.op, f.value) == (owner[1], hit[1], hit[2])
                for f in view.default_filters
            )
        ):
            removed.append(view.name)
        else:
            kept.append(part)
    if removed:
        _set_where(again.tree, kept)
        out.append(
            Variant(
                REMOVE_FILTER, _sql(again.tree), tuple(dict.fromkeys([*dropped_filters, *removed]))
            )
        )

    # 5. a similar column: the first column the statement returns that has a sibling of the same
    # datatype in its view (not a key, not a code column, not returned already) is swapped for it
    similar = checks.static_checks(_sql(report.tree.copy()), index, dropped_filters=dropped_filters)
    assert similar.tree is not None
    returned = {
        owner
        for expression in similar.tree.expressions
        if isinstance(expression.unalias(), exp.Column)
        and (owner := checks._resolve(expression.unalias(), similar.aliases))
    }
    codes_of = {(p.view, c) for p in index.code_pairs for c in (p.code_column, p.val_column)}
    for expression in similar.tree.expressions:
        column = expression.unalias()
        owner = checks._resolve(column, similar.aliases) if isinstance(column, exp.Column) else None
        if owner is None:
            continue
        view = similar.aliases[owner[0]]

        def plain(name: str) -> bool:
            return name not in view.primary_key and (view.name, name) not in codes_of  # noqa: B023

        datatype = view.fields[owner[1]].datatype
        if not datatype or not plain(owner[1]):
            continue
        names = list(view.fields)
        at = names.index(owner[1])
        siblings = [
            n
            for n in names[at + 1 :] + names[:at]
            if view.fields[n].datatype == datatype and plain(n) and (owner[0], n) not in returned
        ]
        if siblings:
            column.set("this", exp.to_identifier(siblings[0]))
            out.append(Variant(SIMILAR_COLUMN, _sql(similar.tree), dropped_filters))
            break
    return out


def equal_rewrites(sql: str, index: Index, *, dropped_filters: tuple[str, ...] = ()) -> list[str]:
    """Two other ways to write ``sql`` that return the same rows."""
    report = checks.static_checks(sql, index, dropped_filters=dropped_filters)
    assert report.ok and report.tree is not None, report.failures

    # 1. other alias names, and the WHERE conditions in the opposite order
    first = report.tree.copy()
    names = {table.alias_or_name: f"{table.alias_or_name}x" for table in first.find_all(exp.Table)}
    for table in first.find_all(exp.Table):
        table.set("alias", exp.TableAlias(this=exp.to_identifier(names[table.alias_or_name])))
    for column in first.find_all(exp.Column):
        if column.table in names:
            column.set("table", exp.to_identifier(names[column.table]))
    _set_where(first, list(reversed(_where_parts(first))))

    # 2. the two sides of each join key swapped, and the joins written as INNER JOIN
    second = report.tree.copy()
    for join in second.args.get("joins") or []:
        for part in checks._conjuncts(join.args.get("on")):
            if (
                isinstance(part, exp.EQ)
                and isinstance(part.left, exp.Column)
                and isinstance(part.right, exp.Column)
            ):
                left, right = part.left.copy(), part.right.copy()
                part.set("this", right)
                part.set("expression", left)
        if not join.side:
            join.set("kind", "INNER")
    return [_sql(first), _sql(second)]
