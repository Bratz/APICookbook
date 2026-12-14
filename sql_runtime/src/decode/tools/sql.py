"""The SQL agent's five tools. They read the compiled semantic index and talk to the database proxy.

``list_views``, ``get_view_semantics`` and ``get_join_path`` read the index, which the run's proxy
serves cut to the user's role. ``lookup_codes`` and ``run_sql`` call the proxy. No tool here calls a
model, and no tool returns a result row to the model: ``run_sql`` gives a status, a row count and
error text. When the proxy does not answer, every tool says so and tells the model to stop: the
agent fails closed.
"""

from __future__ import annotations

import contextlib
import json
import logging
from typing import Any

import httpx
from pydantic import BaseModel
from pydantic_ai import RunContext

from decode.agent.deps import AgentDeps
from decode.config.settings import settings
from sqlcheck.index import Index, Join

logger = logging.getLogger(__name__)

LIST_VIEWS_TOOL_NAME = "list_views"
VIEW_SEMANTICS_TOOL_NAME = "get_view_semantics"
JOIN_PATH_TOOL_NAME = "get_join_path"
LOOKUP_CODES_TOOL_NAME = "lookup_codes"
RUN_SQL_TOOL_NAME = "run_sql"

UNAVAILABLE = (
    "UNAVAILABLE: the data service did not answer ({why}). Stop now. Do not write or run SQL. "
    "Tell the user that the question cannot be answered at the moment."
)
# Read once, when the process starts: a run cannot change them halfway. See the settings for what they do.
MAX_VIEWS = settings.sql_max_views  # more views than this in one question is a sign of a wrong plan
WIDE_VIEW_COLUMNS = settings.sql_wide_view_columns  # a wider view shows the meaning of the key and the searched columns only
MAX_DETAILED_COLUMNS = settings.sql_max_detailed_columns

_INDEX: Index | None = None
_QUESTION = ""  # the question of this run, for the column prune agent
_FAMILIES: frozenset[str] | None = None  # the families the intent agent chose; None = all
_PRUNED: dict[
    str, set[str]
] = {}  # view -> the columns the prune agent kept, for this run's question


_PICKED: dict[str, set[str]] = {}  # view -> the prune agent's own answer, before the rules added columns
_PRUNE_MESSAGES: list[Any] = []  # the prune agent's model messages, until the pipeline takes them


class Stop(Exception):
    """A tool found that the run cannot go on. The pipeline ends the run and gives ``message`` to
    the user. Telling the writer in words to stop was not enough: on 2026-12-02 a run searched one
    empty code list 25 times and asked the user three times. It used all 40 model requests, cost
    30 cents and gave no answer."""

    def __init__(self, message: str, tag: str = "meaning missing") -> None:
        super().__init__(message)
        self.tag = tag


MAX_CODE_MISSES = 3  # searches of one code column with no match, in one run, before the run ends
_CODE_MISSES: dict[tuple[str, str], list[str]] = {}  # (view, column) -> the words that found nothing


def set_question(question: str, families: frozenset[str] | None = None) -> None:
    """Tell the tools which question this run answers, and which families its view cards show."""
    global _QUESTION, _FAMILIES
    _QUESTION, _FAMILIES = question, families
    _CODE_MISSES.clear()
    _PRUNED.clear()
    _PICKED.clear()
    _PRUNE_MESSAGES.clear()


def take_prune_messages() -> list[Any]:
    """The column prune agent's model messages since the last call. The pipeline adds them to the
    run's messages, so that the cost of the run counts them."""
    taken = list(_PRUNE_MESSAGES)
    _PRUNE_MESSAGES.clear()
    return taken


def pruned_views() -> dict[str, tuple[set[str], set[str]]]:
    """For each view the column prune agent was asked about in this run: (the columns it picked, the
    columns kept after the rules added the key, join, default filter and code partner columns)."""
    return {view: (set(_PICKED.get(view, ())), set(kept)) for view, kept in _PRUNED.items()}


def chosen_families() -> frozenset[str] | None:
    return _FAMILIES


class ProxyError(Exception):
    """The proxy is not configured, did not answer, or answered with an error."""


def reset_index() -> None:
    """Forget the cached index (tests)."""
    global _INDEX
    _INDEX = None
    set_question("")


async def proxy_get(path: str, params: dict[str, str] | None = None) -> Any:
    return await _call("GET", path, params=params)


async def proxy_post(path: str, body: dict[str, Any], *, timeout: float | None = None) -> Any:
    return await _call("POST", path, body=body, timeout=timeout)


async def _call(
    method: str,
    path: str,
    *,
    params: dict[str, str] | None = None,
    body: dict[str, Any] | None = None,
    timeout: float | None = None,
) -> Any:
    base = settings.sql_proxy_url.rstrip("/")
    if not base:
        raise ProxyError("no proxy is configured for this run")
    try:
        async with httpx.AsyncClient(timeout=timeout or settings.sql_proxy_timeout_s) as client:
            response = await client.request(method, f"{base}/{path}", params=params, json=body)
    except httpx.HTTPError as exc:
        raise ProxyError(type(exc).__name__) from exc
    if response.status_code != 200:
        detail = ""
        with contextlib.suppress(ValueError):
            detail = str(response.json().get("detail", ""))
        raise ProxyError(f"{response.status_code} {detail}".strip())
    return response.json()


async def load_index() -> Index:
    """The semantic index of this run, read once from the proxy."""
    global _INDEX
    if _INDEX is None:
        _INDEX = Index.from_json(await proxy_get("index"))
    return _INDEX


# --- plain functions: the text each tool returns ---------------------------------------------------


def view_cards(index: Index, families: frozenset[str] | None = None) -> str:
    """One short card for each view. The text is the same for every question of a role and a set
    of families. With ``families`` only their views are shown, and the codes view, which every
    family can join to."""
    shown = [
        v
        for v in index.views.values()
        if families is None or v.family in families or v.name == index.codes_view
    ]
    head = f"Semantic layer version {index.version}. {len(shown)} views"
    if families is not None and len(shown) < len(index.views):
        head += f" of {len(index.views)} (the families chosen for this question: {', '.join(sorted(families))})"
    lines = [head + ":"]
    for view in sorted(shown, key=lambda v: (v.family, v.name)):
        also = f" Also called: {', '.join(view.synonyms)}." if view.synonyms else ""
        if view.metrics:
            also += f" Metrics: {'; '.join(f'{m.name} ({m.description})' for m in view.metrics)}."
        lines.append(f"- {view.name} (family: {view.family}). {view.use_when}{also}")
    rules = rules_text(index.version, index.rules_for(families))
    return "\n".join(lines) + (f"\n\n{rules}" if rules else "")


def metric_limits(metric: Any) -> str:
    """What a metric's Metric concept allows, for a prompt; empty when it has none."""
    if not metric.dimensions:
        return ""
    time = f" A time period filters on {metric.default_time}." if metric.default_time else ""
    return (f" Group, filter and sort it only by {', '.join(metric.dimensions)}.{time}"
            + (f" Why: {metric.concept}" if metric.concept else ""))


def rules_text(version: int, rules: list[Any]) -> str:
    """The house rules for a prompt: what analysts published with this semantic version. The writer
    names the ones it follows by id."""
    if not rules:
        return ""
    lines = [f"House rules (semantic layer version {version}; the analysts own them):"]
    lines += [f"- {r.id} ({r.title}): {r.text}" for r in rules]
    return "\n".join(lines)


def view_lines(index: Index) -> str:
    """One line for each view, under its family: its name and the start of its "use when" note.
    The same text for every question of a role. The evaluator gets it for EVERY view when the full
    cards of every view would be too much (63,000 tokens at 329 views, measured 2026-12-02)."""
    lines, family = [], None
    for view in sorted(index.views.values(), key=lambda v: (v.family, v.name)):
        if view.family != family:
            family = view.family
            lines.append(f"Family {family}:")
        # ponytail: the first sentence, cut at 110 characters. Lengthen it if the evaluator starts to
        # miss a better view in another family; each character here is paid for 329 times.
        note = view.use_when.strip().removeprefix("Use this view for ").removeprefix("Use for ")
        first = note.split(". ")[0].rstrip(".")[:110]
        lines.append(f"- {view.name}: {first}.")
    return "\n".join(lines)


def _column_line(index: Index, view_name: str, field: Any, *, full: bool) -> str:
    """One column: its name, type and business name, and with ``full`` its description and synonyms."""
    parts = [f"- {field.name} ({field.datatype})"]
    if field.label:
        parts.append(f"{field.label}.")
    if full and field.description:
        parts.append(field.description)
    if full and field.synonyms:
        parts.append(f"Also called: {', '.join(field.synonyms)}.")
    if index.code_pair(view_name, field.name):
        parts.append("Code column: find its values with lookup_codes.")
    if field.pii:
        parts.append("Personal data.")
    return " ".join(parts)


def _matches(field: Any, words: list[str]) -> bool:
    text = (
        " ".join([field.name, field.label, field.description, *field.synonyms])
        .lower()
        .replace("_", " ")
    )
    return any(word in text for word in words)


def view_semantics(
    index: Index,
    names: list[str],
    search: list[str] | None = None,
    *,
    columns: dict[str, set[str]] | None = None,
    keep: dict[str, set[str]] | None = None,
) -> str:
    """The key, the default filters and the columns of ``names``.

    A view with at most :data:`WIDE_VIEW_COLUMNS` columns is shown in full. A wider view shows every
    column by name, type and business name, and gives the full description only for its key columns
    and for the columns that match a ``search`` word: a wide view has up to 200 columns, and their
    descriptions are most of what a question costs. ``columns`` (view name -> column names) shows
    only those columns, in full: the evaluator uses it for the columns a statement reads. ``keep``
    (view name -> column names) is what the column prune agent chose for a wide view: those columns,
    the key columns and the searched ones are shown in full, and the others are not listed.
    """
    unknown = [n for n in names if index.view(n) is None]
    if unknown:
        return f"Not in the semantic layer: {', '.join(unknown)}. Use only names from list_views."
    words = [
        w for text in search or [] for w in text.lower().replace("_", " ").split() if len(w) >= 3
    ]
    blocks = []
    for name in names:
        view = index.view(name)
        assert view is not None
        lines = [
            f"## {view.name}",
            f"Use when: {view.use_when}",
            f"Primary key: {', '.join(view.primary_key)}",
        ]
        for flt in view.default_filters:
            note = f" ({flt.note})" if flt.note else ""
            lines.append(
                f"Default filter, always add it unless the question asks to drop it: {flt.column} {flt.op} '{flt.value}'{note}"
            )
        for metric in view.metrics:
            lines.append(
                f"Metric {metric.name}: {metric.description} It is always computed as {metric.expression} "
                "(write the alias of this view on each column)." + metric_limits(metric)
            )
        fields = list(view.fields.values())
        if columns is not None:
            wanted = columns.get(view.name, set())
            lines.append("Columns that the statement reads:")
            lines += [
                _column_line(index, view.name, f, full=True) for f in fields if f.name in wanted
            ]
        elif len(fields) <= WIDE_VIEW_COLUMNS:
            lines.append("Columns:")
            lines += [_column_line(index, view.name, f, full=True) for f in fields]
        elif keep is not None and view.name in keep:
            chosen = [
                f
                for f in fields
                if f.name in keep[view.name]
                or f.name in view.primary_key
                or (words and _matches(f, words))
            ]
            lines.append(
                f"This view has {len(fields)} columns. The {len(chosen)} that fit the question are below. "
                "If you need a column that is not here, call get_view_semantics again for this view "
                "with the search words for it; do not guess a column name."
            )
            lines.append("Columns:")
            lines += [_column_line(index, view.name, f, full=True) for f in chosen]
        else:
            detailed = [
                f for f in fields if f.name in view.primary_key or (words and _matches(f, words))
            ]
            cut = len(detailed) - MAX_DETAILED_COLUMNS
            detailed = detailed[:MAX_DETAILED_COLUMNS]
            shown = {f.name for f in detailed}
            lines.append(
                f"This view has {len(fields)} columns. Every column is listed below by name. The meaning is "
                "given for the key columns and for the columns that match your search words. For the meaning "
                "of another column, call get_view_semantics again for this view with other search words."
            )
            if cut > 0:  # never cut in silence: the writer must know that a match has no meaning here
                lines.append(
                    f"Your search words match {cut} more columns than the {MAX_DETAILED_COLUMNS} whose meaning "
                    "is given. Those are listed by name only: search again with narrower words for their meaning."
                )
            lines.append("Columns with their meaning:")
            lines += [_column_line(index, view.name, f, full=True) for f in detailed]
            lines.append("Other columns (name, type, business name):")
            lines += [
                _column_line(index, view.name, f, full=False) for f in fields if f.name not in shown
            ]
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


_RESERVED = {"as", "at", "by", "do", "if", "in", "is", "no", "of", "on", "or", "to"}


def _aliases(names: list[str]) -> dict[str, str]:
    """A short alias for each view, from the first letters of its name parts (ACCT_MASTER_V -> am)."""
    out: dict[str, str] = {}
    for name in names:
        parts = [part for part in name.lower().split("_") if part and part != "v"]
        base = "".join(part[0] for part in parts) or "t"
        alias, n = base, 1
        while alias in out.values() or alias in _RESERVED:
            n += 1
            alias = f"{base}{n}"
        out[name] = alias
    return out


def join_path(index: Index, names: list[str], code_columns: list[str] | None = None) -> str:
    """The approved FROM and JOIN text for ``names``, with whole keys, found in the join graph."""
    names = list(dict.fromkeys(n.upper() for n in names))
    if not names:
        return "Give at least one view."
    if len(names) > MAX_VIEWS:
        return f"At most {MAX_VIEWS} views in one statement."
    unknown = [n for n in names if index.view(n) is None]
    if unknown:
        return f"Not in the semantic layer: {', '.join(unknown)}."
    path = index.join_path(names)
    if path is None:
        return f"No approved join links {', '.join(names)}. Do not join them. Choose other views, or say that the question cannot be answered."
    used = list(names)
    for join in path:  # a path can pass through a view that was not asked for
        for name in (join.from_view, join.to_view):
            if name not in used:
                used.append(name)
    alias = _aliases(used)
    lines = [f"FROM {used[0]} {alias[used[0]]}"]
    placed, todo = {used[0]}, list(path)
    while todo:
        for join in todo:
            if join.from_view in placed or join.to_view in placed:
                new = join.to_view if join.from_view in placed else join.from_view
                lines.append(
                    f"JOIN {new} {alias[new]} ON {join.on(alias[join.from_view], alias[join.to_view])}"
                )
                placed.add(new)
                todo.remove(join)
                break
        else:  # cannot happen for a path from the graph search
            return "No approved join order was found."
    problems = []
    for n, item in enumerate(code_columns or [], start=1):
        view_name, _, column = item.upper().partition(".")
        code: Join | None = index.code_join(view_name, column) if view_name in alias else None
        if code is None:
            problems.append(f"{item} is not a code column of a view in this statement.")
            continue
        lines.append(f"JOIN {code.to_view} s{n} ON {code.on(alias[view_name], f's{n}')}")
    filters = [f.sql(alias[name]) for name in used for f in index.views[name].default_filters]
    text = "Copy these joins exactly. Use every key column.\n" + "\n".join(lines)
    if filters:
        text += "\nDefault filters to add in WHERE: " + " AND ".join(filters)
    if problems:
        text += "\n" + "\n".join(problems)
    return text


# --- the column prune agent ----------------------------------------------------------------------------


class PrunedColumns(BaseModel):
    """The column prune agent's answer for one view."""

    columns: list[str]


def protected_columns(index: Index, view_name: str) -> set[str]:
    """Columns that are never pruned: the key, the default filter columns, and the join columns."""
    view = index.views[view_name]
    kept = set(view.primary_key) | {f.column for f in view.default_filters}
    for join in index.joins:
        if join.fixed:
            continue
        if join.from_view == view_name:
            kept |= set(join.from_columns)
        if join.to_view == view_name:
            kept |= set(join.to_columns)
    return kept


def prune_prompt(question: str, index: Index, view_name: str) -> str:
    view = index.views[view_name]
    lines = [
        f"- {f.name} | {f.label} | {f.description[:160]}"
        + (" | code column" if index.code_pair(view_name, f.name) else "")
        for f in view.fields.values()
    ]
    return (
        f"Question:\n{question}\n\nView {view.name}: {view.use_when}\n\nColumns (name | business name | meaning):\n"
        + "\n".join(lines)
    )


async def prune_wide_views(
    ctx: RunContext[AgentDeps], index: Index, names: list[str]
) -> dict[str, set[str]] | None:
    """For each wide view in ``names``, the columns the column prune agent keeps for this run's
    question. ``None`` or a missing view means: not pruned (the agent is off, there is no question,
    or its call failed), and the caller shows the view the plain way."""
    if not settings.sql_column_prune or not _QUESTION or ctx is None:
        return None
    from decode.tools.agent import run_subagent  # lazy: tools.agent imports the loader

    keep: dict[str, set[str]] = {}
    for name in names:
        view = index.view(name)
        if view is None or len(view.fields) <= WIDE_VIEW_COLUMNS:
            continue
        if view.name in _PRUNED:  # one call for each view in a run
            keep[view.name] = _PRUNED[view.name]
            continue
        try:
            result = await run_subagent(
                ctx,
                "sql-column-pruner",
                prune_prompt(_QUESTION, index, view.name),
                output_type=PrunedColumns,
            )
            _PRUNE_MESSAGES.extend(result.new_messages())
            chosen = {c.upper() for c in result.output.columns} & set(view.fields)
        except Exception:
            logger.warning(
                "the column prune agent failed for %s; showing the view unpruned",
                name,
                exc_info=True,
            )
            continue
        if not chosen:
            continue
        _PICKED[view.name] = set(chosen)
        # A code value and its code id go together, and so do the columns a join needs.
        for pair in index.code_pairs:
            if pair.view == view.name and {pair.val_column, pair.code_column} & chosen:
                chosen |= {pair.val_column, pair.code_column}
        keep[view.name] = _PRUNED[view.name] = chosen | protected_columns(index, view.name)
    return keep or None


# --- the tools ---------------------------------------------------------------------------------------


async def list_views(ctx: RunContext[AgentDeps]) -> str:
    """List every view you can use, with its family and its "use when" note. Call this first."""
    del ctx
    try:
        return view_cards(await load_index(), _FAMILIES)
    except ProxyError as exc:
        return UNAVAILABLE.format(why=exc)


async def get_view_semantics(
    ctx: RunContext[AgentDeps], views: list[str], search: list[str] | None = None
) -> str:
    """Get the columns, the primary key and the default filters of the views you chose.

    Give only the few views the question needs. ``search``: the business words of the question that
    name what to show or to filter on (for example ["status", "opening date", "currency"]). A wide
    view lists every column by name and gives the full meaning only for its key columns and for the
    columns that match these words, so always give them. A column that is not in the result does
    not exist.
    """
    try:
        index = await load_index()
        keep = await prune_wide_views(ctx, index, views)
        return view_semantics(index, views, search, keep=keep)
    except ProxyError as exc:
        return UNAVAILABLE.format(why=exc)


async def get_join_path(
    ctx: RunContext[AgentDeps], views: list[str], code_columns: list[str] | None = None
) -> str:
    """Get the approved FROM and JOIN text for the chosen views, with every key column.

    ``views``: the views of the statement; the first one is the FROM view. ``code_columns``: code
    value columns whose readable description you need, as "VIEW.COLUMN" (for example
    "ACCT_MASTER_V.ACCT_STATUS_VAL"); each adds the join to the code descriptions. Never write a join
    that this tool did not return.
    """
    del ctx
    try:
        return join_path(await load_index(), views, code_columns)
    except ProxyError as exc:
        return UNAVAILABLE.format(why=exc)


async def lookup_codes(ctx: RunContext[AgentDeps], view: str, column: str, search: str = "") -> str:
    """Find the code values of one code column, with their descriptions.

    Use it before you filter on a code column: the value in the question ("dormant") is a
    description, and the filter needs the code value ("D"). ``search`` narrows the list.
    """
    del ctx
    try:
        data = await proxy_get("codes", {"view": view, "column": column, "q": search})
    except ProxyError as exc:
        if str(exc).startswith("404"):
            return f"{view}.{column} is not a code column. Check the column name with get_view_semantics."
        return UNAVAILABLE.format(why=exc)
    if not data["codes"]:
        where = f"{data['view']}.{data['column']}"
        field = _INDEX.views[data["view"]].fields.get(data["column"]) if _INDEX and data["view"] in _INDEX.views else None
        name = f'"{field.label}" ({where})' if field and field.label else where
        # Is the whole list empty? Then no word can match, and no condition on this column can be built.
        # The run goes on: the writer may have looked it up for a filter the question never asked for
        # (2026-12-05: "top 10 customers ... available limits" was refused on a limit status filter).
        everything = data if not search.strip() else None
        if everything is None:
            with contextlib.suppress(ProxyError):
                everything = await proxy_get("codes", {"view": view, "column": column, "q": ""})
        if everything is not None and not everything["codes"]:
            return (
                f"The data holds no list of values for {name}, so no condition on it can be built. "
                "If the question did not ask for a condition on this column, leave it out of the statement "
                "and do not filter on it. If the question asked for one, answer with answerable false and "
                f"say that the data holds no list of values for {name}."
            )
        tried = _CODE_MISSES.setdefault((data["view"], data["column"]), [])
        tried.append(search)
        if len(tried) >= MAX_CODE_MISSES:
            words = ", ".join(repr(w) for w in dict.fromkeys(tried))
            raise Stop(f"No value of {name} matches {words}. Ask again with the value as the data names it.")
        return (
            f"No code value of {where} matches {search!r}. Do not guess a value. "
            "Search once more with another word or with no search text; if nothing fits, answer with "
            "answerable false and say which word has no code value."
        )
    text = json.dumps(data, ensure_ascii=False)
    if data.get("more"):  # the proxy cut the list: a value that is not shown may still exist
        text += (
            f"\nThe list is cut after {len(data['codes'])} values and has more. A value that is not shown "
            "may exist: search again with a word of the description you look for."
        )
    return text


async def run_sql(
    ctx: RunContext[AgentDeps], sql: str, dropped_filters: list[str] | None = None
) -> str:
    """Run the verified statement. You get the status and the row count; the rows go to the user.

    Only a statement that the evaluation agent passed can run. ``dropped_filters``: the same list
    you gave the evaluation agent.
    """
    del ctx
    try:
        data = await proxy_post(
            "run",
            {"sql": sql, "dropped_filters": dropped_filters or []},
            timeout=2 * settings.sql_proxy_timeout_s,
        )
    except ProxyError as exc:
        return UNAVAILABLE.format(why=exc)
    return json.dumps(
        {
            k: data.get(k)
            for k in ("status", "row_count", "error", "lane", "job_id")
            if data.get(k) is not None
        }
    )
