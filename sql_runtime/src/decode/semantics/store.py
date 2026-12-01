"""The semantic store: drafts that analysts edit, the publish rules, and the published versions.

Layout under the storage root (never committed)::

    semantics/draft/<family>.yaml        what the loader wrote and the analysts edit
    semantics/locks.json                 view -> analyst who is editing it
    semantics/published/v<N>/<family>.yaml and index.json
    semantics/published/current          the number of the version in use

A publish writes the views that break no rule, with the confirmed relationships between them, and
compiles the index that the tools and the checks read. A view with a rule error is held back: it
stays a draft. A view that is published now cannot be held back: its errors refuse the publish.
"""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from typing import Any

from decode.semantics import ossie
from sqlcheck import checks
from sqlcheck.index import CodePair, Field, Filter, Index, Join, Metric, View

LOCK_SECONDS = 30 * 60  # a lock that its owner does not renew frees itself
FILTER_OPS = ("=", "<>", ">", ">=", "<", "<=")


class StoreError(Exception):
    """An edit that the store refuses: no lock, an unknown view, a bad value."""


class SemanticStore:
    def __init__(self, root: Path) -> None:
        self.root = root / "semantics"
        self.draft = self.root / "draft"
        self.published = self.root / "published"
        self._parsed: dict[str, tuple[int, dict[str, Any]]] = {}  # file name -> (changed at, model)

    # --- drafts -----------------------------------------------------------------------------------

    def write_drafts(self, models: dict[str, dict[str, Any]]) -> None:
        """Replace the drafts with what the loader produced."""
        self.draft.mkdir(parents=True, exist_ok=True)
        for old in self.draft.glob("*.yaml"):
            old.unlink()
        for model in models.values():
            self._write_model(model)

    def models(self) -> dict[str, dict[str, Any]]:
        """Every draft model, keyed by its file name without the suffix."""
        out: dict[str, dict[str, Any]] = {}
        for path in sorted(self.draft.glob("*.yaml")):
            # A real family file has hundreds of attributes: parse it again only when it changed.
            stamp = path.stat().st_mtime_ns
            cached = self._parsed.get(path.name)
            if cached is None or cached[0] != stamp:
                cached = self._parsed[path.name] = (
                    stamp,
                    ossie.load(path.read_text(encoding="utf-8")),
                )
            out[path.stem] = copy.deepcopy(cached[1])
        return out

    def _write_model(self, model: dict[str, Any]) -> None:
        (self.draft / f"{model['name']}.yaml").write_text(ossie.dump(model), encoding="utf-8")

    def _find(self, view: str) -> tuple[dict[str, Any], dict[str, Any]]:
        for model in self.models().values():
            for dataset in model["datasets"]:
                if dataset["name"] == view.upper():
                    return model, dataset
        raise StoreError(f"no view named {view}")

    # --- locks: one analyst edits a view at a time ---------------------------------------------------

    def _locks(self) -> dict[str, dict[str, Any]]:
        path = self.root / "locks.json"
        locks = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        now = time.time()
        return {view: lock for view, lock in locks.items() if now - lock["at"] < LOCK_SECONDS}

    def _save_locks(self, locks: dict[str, dict[str, Any]]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "locks.json").write_text(json.dumps(locks), encoding="utf-8")

    def lock_owner(self, view: str) -> str | None:
        lock = self._locks().get(view.upper())
        return lock["user"] if lock else None

    def lock(self, view: str, user: str) -> None:
        """Take or renew the lock on ``view``. Refused while another analyst holds it."""
        self._find(view)
        locks = self._locks()
        owner = locks.get(view.upper(), {}).get("user")
        if owner not in (None, user):
            raise StoreError(f"{owner} is editing {view.upper()}")
        locks[view.upper()] = {"user": user, "at": time.time()}
        self._save_locks(locks)

    def unlock(self, view: str, user: str) -> None:
        locks = self._locks()
        if locks.get(view.upper(), {}).get("user") == user:
            del locks[view.upper()]
            self._save_locks(locks)

    def _need_lock(self, view: str, user: str) -> None:
        if self.lock_owner(view) != user:
            raise StoreError(f"take the lock on {view.upper()} before you edit it")

    # --- edits from the BA form -----------------------------------------------------------------------

    def save_view(self, view: str, user: str, edit: dict[str, Any]) -> None:
        """Apply an analyst's edit to one view. ``edit`` may hold: ``use_when``, ``synonyms``,
        ``default_filters`` (list of column/op/value/note) and ``fields`` (name -> label,
        description, synonyms, pii)."""
        self._need_lock(view, user)
        model, dataset = self._find(view)
        if "use_when" in edit:
            dataset["description"] = str(edit["use_when"]).strip()
        context = dataset.get("ai_context") if isinstance(dataset.get("ai_context"), dict) else {}
        if "synonyms" in edit:
            context["synonyms"] = [str(s).strip() for s in edit["synonyms"] if str(s).strip()]
        if "default_filters" in edit:
            filters = [
                {
                    "column": str(f["column"]).strip().upper(),
                    "op": str(f["op"]).strip(),
                    "value": str(f["value"]),
                    "note": str(f.get("note", "")).strip(),
                }
                for f in edit["default_filters"]
            ]
            ext = ossie.get_ext(dataset)
            ext["default_filters"] = filters
            if not filters:
                del ext["default_filters"]
            ossie.set_ext(dataset, ext)
            # The text copy is what a reader of the YAML sees; the structured copy is what the checks use.
            text = " ".join(
                f"Default filter: {f['column']} {f['op']} '{f['value']}'"
                + (f" ({f['note']})" if f["note"] else "")
                + ". Apply it unless the question asks to drop it."
                for f in filters
            )
            if text:
                context["instructions"] = text
            else:
                context.pop("instructions", None)
        context = {k: v for k, v in context.items() if v}
        if context:
            dataset["ai_context"] = context
        else:
            dataset.pop("ai_context", None)
        by_name = {f["name"]: f for f in dataset.get("fields", [])}
        for name, change in (edit.get("fields") or {}).items():
            target = by_name.get(name.upper())
            if target is None:
                raise StoreError(f"{view.upper()} has no attribute {name}")
            for key in ("label", "description"):
                if key in change:
                    text = str(change[key]).strip()
                    if text:
                        target[key] = text
                    else:
                        target.pop(key, None)
            if "synonyms" in change:
                names = [str(s).strip() for s in change["synonyms"] if str(s).strip()]
                if names:
                    target["ai_context"] = {"synonyms": names}
                else:
                    target.pop("ai_context", None)
            if "pii" in change:
                ext = ossie.get_ext(target)
                ext["pii"] = bool(change["pii"])
                if not ext["pii"]:
                    del ext["pii"]
                ossie.set_ext(target, ext)
        self._write_model(model)

    def save_metric(
        self,
        view: str,
        user: str,
        name: str,
        expression: str = "",
        description: str = "",
        datatype: str = "",
    ) -> None:
        """Add or replace one metric of a view; an empty ``expression`` removes it. A metric is an
        Ossie metric of its dataset: a name, one aggregate expression over the view's own columns
        and a description. It is a draft until a publish, and a publish leaves it out while it has
        a rule error."""
        self._need_lock(view, user)
        model, dataset = self._find(view)
        name = name.strip().upper()
        if not name:
            raise StoreError("a metric needs a name")
        metrics = [m for m in dataset.get("metrics", []) if m.get("name") != name]
        if expression.strip():
            problem = checks.metric_name_problem(name)
            if problem:
                raise StoreError(f"{name} cannot be the name of a metric: {problem}")
            metric: dict[str, Any] = {"name": name, "expression": {"sql": expression.strip()}}
            if description.strip():
                metric["description"] = description.strip()
            if datatype:
                metric["datatype"] = datatype
            metrics.append(metric)
        if metrics:
            dataset["metrics"] = metrics
        else:
            dataset.pop("metrics", None)
        errors = ossie.schema_errors(model)
        if errors:  # for example a data type that Ossie does not have: do not write a broken file
            raise StoreError(f"the metric {name} is not valid: {errors[0]}")
        self._write_model(model)

    def _metric_rules(self, models: dict[str, dict[str, Any]]) -> tuple[list[str], set[str]]:
        """The rule errors of the metrics, and the names of the metrics a publish leaves out. A
        metric error never holds back its view."""
        errors: list[str] = []
        held: set[str] = set()
        seen: set[str] = set()
        for model in models.values():
            for dataset in model.get("datasets", []):
                view = dataset.get("name", "?")
                columns = {f.get("name", "") for f in dataset.get("fields", [])}
                for metric in dataset.get("metrics", []):
                    name = metric.get("name", "?")
                    problems = checks.metric_problems(
                        (metric.get("expression") or {}).get("sql", ""), view, columns
                    )
                    if name in seen:
                        problems.append("the name is used by another metric")
                    if not metric.get("description", "").strip():
                        problems.append("no description")
                    seen.add(name)
                    if problems:
                        held.add(name)
                        errors += [f"metric {name} of {view}: {p}" for p in problems]
        return errors, held

    def confirm_join(self, name: str, user: str, confirmed: bool) -> None:
        """Confirm or reject one pre-filled join. The analyst must hold the lock on its ``from`` view."""
        for model in self.models().values():
            for relation in model.get("relationships", []):
                if relation["name"] == name:
                    self._need_lock(relation["from"], user)
                    ext = ossie.get_ext(relation)
                    ext["confirmed"] = bool(confirmed)
                    ossie.set_ext(relation, ext)
                    self._write_model(model)
                    return
        raise StoreError(f"no join named {name}")

    # --- rules and publish -------------------------------------------------------------------------------

    def rule_errors(self) -> list[str]:
        """Every rule that the drafts break. Each one holds back the view it is about."""
        models = self.models()
        return self._rules(models)[0] + self._metric_rules(models)[0]

    def held_back(self) -> set[str]:
        """The views that a publish leaves out, because a rule error is about them."""
        return self._rules(self.models())[1]

    def _rules(self, models: dict[str, dict[str, Any]]) -> tuple[list[str], set[str]]:
        errors: list[str] = []
        held: set[str] = set()

        def bad(view: str, text: str) -> None:
            errors.append(text)
            held.add(view)

        fields: dict[str, set[str]] = {}
        keys: dict[str, list[str]] = {}
        for stem, model in models.items():
            for error in ossie.schema_errors(
                model
            ):  # the file is not valid: all its views are held back
                errors.append(f"{stem}.yaml: {error}")
                held.update(d.get("name", "?") for d in model.get("datasets", []))
            for dataset in model.get("datasets", []):
                name = dataset.get("name", "?")
                if name in fields:
                    bad(name, f"{name}: the view is in two files")
                names = [f.get("name", "") for f in dataset.get("fields", [])]
                fields[name] = set(names)
                keys[name] = list(dataset.get("primary_key", []))
                if len(names) != len(set(names)):
                    bad(name, f"{name}: an attribute name is used twice")
                if not dataset.get("description", "").strip():
                    bad(name, f"{name}: the 'use when' note is empty")
                if not keys[name]:
                    bad(name, f"{name}: no primary key")
                for column in keys[name]:
                    if column not in fields[name]:
                        bad(name, f"{name}: the primary key column {column} is not an attribute")
                for item in dataset.get("fields", []):
                    if not item.get("datatype"):
                        bad(name, f"{name}.{item.get('name')}: no data type")
                    if not item.get("description", "").strip():
                        bad(name, f"{name}.{item.get('name')}: no description")
                for flt in ossie.get_ext(dataset).get("default_filters", []):
                    if flt["column"] not in fields[name]:
                        bad(
                            name,
                            f"{name}: the default filter column {flt['column']} is not an attribute",
                        )
                    if flt["op"] not in FILTER_OPS:
                        bad(
                            name,
                            f"{name}: the default filter operator {flt['op']!r} is not one of {' '.join(FILTER_OPS)}",
                        )
        for model in models.values():
            for relation in model.get("relationships", []):
                ext = ossie.get_ext(relation)
                if not ext.get("confirmed"):
                    continue  # an unconfirmed join is not published, so it cannot break a rule
                name, source, target = relation["name"], relation["from"], relation["to"]
                if source not in fields or target not in fields:
                    bad(source, f"join {name}: {source} or {target} is not a view")
                    continue
                if len(relation["from_columns"]) != len(relation["to_columns"]):
                    bad(source, f"join {name}: the two column lists have different lengths")
                for column in relation["from_columns"]:
                    if column not in fields[source]:
                        bad(source, f"join {name}: {source} has no attribute {column}")
                for column in list(relation["to_columns"]) + list(ext.get("fixed", {})):
                    if column not in fields[target]:
                        bad(source, f"join {name}: {target} has no attribute {column}")
                covered = set(relation["to_columns"]) | set(ext.get("fixed", {}))
                if keys[target] and not set(keys[target]) <= covered:
                    missing = ", ".join(sorted(set(keys[target]) - covered))
                    bad(
                        source,
                        f"join {name}: it does not use the whole key of {target} (missing {missing})",
                    )
        return errors, held

    def current_version(self) -> int:
        path = self.published / "current"
        return int(path.read_text(encoding="utf-8").strip()) if path.exists() else 0

    def publish(self, *, codes_view: str | None = None, add: set[str] | None = None) -> int:
        """Publish the views that break no rule as the next version and compile its index. Returns the
        new version. A view with a rule error is held back. Refused when that would take away a view
        that is published now, or when no view is left. ``codes_view`` is kept from the version in use.

        ``add`` chooses what goes live: the new version holds the views that are published now, plus the
        views named in ``add``, and no other. Refused when a named view does not exist or has a rule
        error. ``None`` publishes every view that breaks no rule."""
        models = self.models()
        errors, held = self._rules(models)
        current = self.index() if self.current_version() else None
        lost = sorted(held & set(current.views)) if current else []
        if lost:
            first = next(
                (e for e in errors if e.startswith((f"{lost[0]}:", f"{lost[0]}."))), errors[0]
            )
            raise StoreError(
                f"{len(lost)} published view(s) have a rule error; the first is: {first}"
            )
        drafts = {d["name"] for m in models.values() for d in m.get("datasets", [])}
        keep = drafts - held
        if add is not None:
            unknown, broken = sorted(add - drafts), sorted(add & held)
            if unknown:
                raise StoreError(f"no view named {unknown[0]}")
            if broken:
                raise StoreError(
                    f"{len(broken)} chosen view(s) have a rule error; the first is {broken[0]}"
                )
            keep &= add | (set(current.views) if current else set())
        if not keep and add is not None:
            raise StoreError("no view is chosen and none is published")
        if not keep:
            raise StoreError(
                f"{len(errors)} rule error(s) and no view without one; the first is: {errors[0]}"
            )
        held_metrics = self._metric_rules(models)[1]
        codes_view = codes_view or (current.codes_view if current else "") or "SYS_CODES_V"
        version = self.current_version() + 1
        target = self.published / f"v{version}"
        target.mkdir(parents=True)
        for stem, model in models.items():
            out = json.loads(json.dumps(model))  # a deep copy
            out["datasets"] = [d for d in out.get("datasets", []) if d["name"] in keep]
            if not out["datasets"]:
                continue  # every view of this family is held back
            for dataset in out["datasets"]:
                good = [m for m in dataset.get("metrics", []) if m["name"] not in held_metrics]
                if good:
                    dataset["metrics"] = good
                else:
                    dataset.pop("metrics", None)
            confirmed = [
                r
                for r in out.get("relationships", [])
                if ossie.get_ext(r).get("confirmed") and r["from"] in keep and r["to"] in keep
            ]
            if confirmed:
                out["relationships"] = confirmed
            else:
                out.pop("relationships", None)
            (target / f"{stem}.yaml").write_text(ossie.dump(out), encoding="utf-8")
        index = compile_index(
            {
                p.stem: ossie.load(p.read_text(encoding="utf-8"))
                for p in sorted(target.glob("*.yaml"))
            },
            version=version,
            codes_view=codes_view,
        )
        (target / "index.json").write_text(json.dumps(index.to_json(), indent=1), encoding="utf-8")
        (self.published / "current").write_text(str(version), encoding="utf-8")
        return version

    def index(self) -> Index:
        """The index of the version in use."""
        version = self.current_version()
        if not version:
            raise StoreError("no semantic version is published")
        return Index.load(self.published / f"v{version}" / "index.json")


def compile_index(
    models: dict[str, dict[str, Any]], *, version: int, codes_view: str = "SYS_CODES_V"
) -> Index:
    """Compile published Ossie models into the index: view cards, the join graph and the code pairs."""
    views: dict[str, View] = {}
    joins: list[Join] = []
    pairs: list[CodePair] = []
    for model in models.values():
        for dataset in model["datasets"]:
            ext = ossie.get_ext(dataset)
            context = (
                dataset.get("ai_context") if isinstance(dataset.get("ai_context"), dict) else {}
            )
            views[dataset["name"]] = View(
                name=dataset["name"],
                family=model["name"],
                source=dataset["source"],
                use_when=dataset.get("description", ""),
                primary_key=tuple(dataset.get("primary_key", [])),
                synonyms=tuple(context.get("synonyms", [])),
                default_filters=tuple(Filter(**f) for f in ext.get("default_filters", [])),
                metrics=tuple(
                    Metric(
                        name=m["name"],
                        expression=m["expression"].get("sql", ""),
                        description=m.get("description", ""),
                        datatype=m.get("datatype", ""),
                    )
                    for m in dataset.get("metrics", [])
                ),
                fields={
                    f["name"]: Field(
                        name=f["name"],
                        datatype=f.get("datatype", ""),
                        label=f.get("label", ""),
                        description=f.get("description", ""),
                        pii=bool(ossie.get_ext(f).get("pii")),
                        synonyms=tuple(
                            (f.get("ai_context") or {}).get("synonyms", [])
                            if isinstance(f.get("ai_context"), dict)
                            else []
                        ),
                    )
                    for f in dataset.get("fields", [])
                },
            )
        for relation in model.get("relationships", []):
            ext = ossie.get_ext(relation)
            joins.append(
                Join(
                    name=relation["name"],
                    from_view=relation["from"],
                    to_view=relation["to"],
                    from_columns=tuple(relation["from_columns"]),
                    to_columns=tuple(relation["to_columns"]),
                    fixed=dict(ext.get("fixed", {})),
                )
            )
            if ext.get("kind") == "code_pair":
                code_column, val_column = relation["from_columns"]
                pairs.append(
                    CodePair(view=relation["from"], val_column=val_column, code_column=code_column)
                )
    return Index(
        version=version,
        views=views,
        joins=tuple(joins),
        code_pairs=tuple(pairs),
        codes_view=codes_view,
        families={model["name"]: model.get("description", "") for model in models.values()},
    )
