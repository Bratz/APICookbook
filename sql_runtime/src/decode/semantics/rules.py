"""House rules as an OKF 0.3 bundle: Markdown concepts with a YAML header, owned by analysts.

A rule is ``semantics/draft/rules/<id>.md`` with ``type: Rule``. OKF fields: ``title``,
``description``, ``status`` (draft | stable | deprecated), ``superseded_by``, ``generated`` {by, at}
and ``verified`` [{by, at}]. The model pin follows Google's guide to OKF with Apache Ossie:
``semantic_model`` names the Ossie file and ``semantic_model_version`` holds its hash when an analyst
approved the rule. Our own keys carry the ``x-apicookbook-`` prefix, as OKF asks. ``index.md`` and
``log.md`` are OKF's reserved names: the bundle's header and its change history.

The text of a rule can point at the model as the guide does: ``#field:VIEW.COLUMN``, ``#metric:NAME``.

The bundle also holds Metric concepts (``type: Metric``, the guide's approved query surface): ``metric``
names a metric of the model, ``dimensions`` lists the ``VIEW.COLUMN``s it may be grouped, filtered and
sorted by, and ``default_time_dimension`` the one a time period filters on. The body says why. A
Metric concept always pins the model of its metric.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from decode.frontmatter import split_frontmatter
from sqlcheck.index import CURRENCY_TEXT, text_hash

TYPE = "Rule"
METRIC = "Metric"
TYPES = (TYPE, METRIC)
STATUSES = ("draft", "stable", "deprecated")
SCOPE = "x-apicookbook-scope"
RESERVED = ("index.md", "log.md")
ID = re.compile(r"^[a-z0-9][a-z0-9-]{0,62}$")
REF = re.compile(r"#(field|metric):([A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)?)")
MAX_TEXT = 1500

BUNDLE_HEADER = (
    '---\nokf_version: "0.3"\ntitle: House rules of the semantic layer\n'
    "description: Rules that hold across views. The SQL agent's writer, judge and metric step read "
    "the published ones.\n---\n"
)


def now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse(text: str) -> tuple[dict[str, Any], str]:
    """A concept's header and body. A file with no header is not a concept: an empty header."""
    try:
        head, body = split_frontmatter(text)
    except ValueError:
        return {}, text
    meta = yaml.safe_load(head) or {}
    return (meta if isinstance(meta, dict) else {}), body.strip()


def dump(meta: dict[str, Any], body: str) -> str:
    head = yaml.safe_dump(meta, sort_keys=False, allow_unicode=True, default_flow_style=False)
    return f"---\n{head}---\n{body.strip()}\n"


def scope_of(meta: dict[str, Any]) -> tuple[str, ...]:
    raw = meta.get(SCOPE, "all")
    items = [raw] if isinstance(raw, str) else list(raw or [])
    return tuple(str(i).strip() for i in items if str(i).strip()) or ("all",)


def model_stem(meta: dict[str, Any]) -> str:
    return Path(str(meta.get("semantic_model") or "")).stem


def seed() -> str:
    """The first rule: until rules existed it was written into the writer, judge and metric prompts."""
    return dump(
        {
            "type": TYPE,
            "title": "Amounts are shown currency by currency",
            "description": "Amounts in different currencies are never added together.",
            "status": "stable",
            "generated": {"by": "apicookbook (moved from the agent prompts)", "at": now()},
            "verified": [{"by": "apicookbook (moved from the agent prompts)", "at": now()}],
            SCOPE: ["all"],
        },
        CURRENCY_TEXT,
    )


def problems(
    meta: dict[str, Any],
    body: str,
    models: dict[str, dict[str, Any]],
    model_hashes: dict[str, str],
) -> list[str]:
    """What keeps a rule out of a publish. ``models`` are the drafts by file stem."""
    out: list[str] = []
    if meta.get("status", "stable") not in STATUSES:
        out.append(f"status must be one of {', '.join(STATUSES)}")
    if not body:
        out.append("the rule has no text")
    elif len(body) > MAX_TEXT:
        out.append(f"the text is {len(body)} characters; keep it under {MAX_TEXT}")
    views = {d["name"]: d for m in models.values() for d in m.get("datasets", [])}
    families = {m.get("name", stem) for stem, m in models.items()}
    if meta.get("type") == METRIC:
        out += metric_problems(meta, models)
    for entry in scope_of(meta) if meta.get("type") != METRIC else ():
        kind, _, name = entry.partition(":")
        if kind == "all" and not name:
            continue
        if kind == "family" and name in families:
            continue
        if kind == "view" and name.upper() in views:
            continue
        out.append(f"the scope {entry!r} names no family or view")
    stem = model_stem(meta)
    if meta.get("semantic_model"):
        if stem not in models:
            out.append(f"semantic_model names no model: {meta['semantic_model']}")
        elif meta.get("status") == "stable" and meta.get(
            "semantic_model_version"
        ) != model_hashes.get(stem):
            out.append(f"the model {stem} changed after the rule was approved: approve it again")
    for kind, name in REF.findall(body):
        if kind == "field":
            view, _, column = name.upper().partition(".")
            fields = {f["name"] for f in views.get(view, {}).get("fields", [])}
            if column not in fields:
                out.append(f"#field:{name} names no column of a view")
        elif not any(
            m["name"] == name.upper() for d in views.values() for m in d.get("metrics", [])
        ):
            out.append(f"#metric:{name} names no metric")
    if meta.get("status") == "stable" and not meta.get("verified"):
        out.append("a stable rule needs an approval (verified)")
    return out


def metric_home(name: str, models: dict[str, dict[str, Any]]) -> tuple[str, dict[str, Any]] | None:
    """The model stem and the dataset that hold the metric ``name``."""
    for stem, model in models.items():
        for dataset in model.get("datasets", []):
            if any(m.get("name") == name.upper() for m in dataset.get("metrics", [])):
                return stem, dataset
    return None


def dimensions_of(meta: dict[str, Any]) -> tuple[str, ...]:
    """The columns of a Metric concept's ``dimensions``, ``VIEW.COLUMN`` or ``COLUMN``, upper case."""
    raw = meta.get("dimensions") or []
    items = [raw] if isinstance(raw, str) else list(raw)
    return tuple(
        dict.fromkeys(str(i).strip().upper().rpartition(".")[2] for i in items if str(i).strip())
    )


def metric_problems(meta: dict[str, Any], models: dict[str, dict[str, Any]]) -> list[str]:
    name = str(meta.get("metric") or "").upper()
    home = metric_home(name, models) if name else None
    if home is None:
        return [f"metric names no metric of the model: {name or 'none given'}"]
    stem, dataset = home
    out: list[str] = []
    if model_stem(meta) != stem:
        out.append(f"semantic_model must be the model of {name}: ../{stem}.yaml")
    columns = {f["name"] for f in dataset.get("fields", [])}
    dims = dimensions_of(meta)
    for raw in (
        [meta.get("dimensions")]
        if isinstance(meta.get("dimensions"), str)
        else meta.get("dimensions") or []
    ):
        view, dot, _ = str(raw).upper().rpartition(".")
        if dot and view != dataset["name"]:
            out.append(f"the dimension {raw} is not of {dataset['name']}, the view of {name}")
    if not dims:
        out.append("list the dimensions the metric may be grouped, filtered or sorted by")
    out += [f"{dataset['name']} has no column {d}" for d in dims if d not in columns]
    time = str(meta.get("default_time_dimension") or "").upper().rpartition(".")[2]
    if time and time not in dims:
        out.append(f"the default time dimension {time} must be one of the dimensions")
    return out


def model_hashes(draft: Path) -> dict[str, str]:
    """The hash of each draft model file, as an approval pins it."""
    return {p.stem: text_hash(p.read_text(encoding="utf-8")) for p in sorted(draft.glob("*.yaml"))}
