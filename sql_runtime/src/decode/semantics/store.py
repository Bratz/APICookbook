"""The semantic store: drafts that analysts edit, the publish rules, and the published versions.

Layout under the storage root (never committed)::

    semantics/draft/<family>.yaml        what the loader wrote and the analysts edit
    semantics/draft/rules/<id>.md        house rules, an OKF 0.3 bundle (see rules.py)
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
from decode.semantics import rules as okf
from sqlcheck import checks
from sqlcheck.index import CodePair, Field, Filter, Index, Join, Metric, Rule, View, text_hash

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
                text = path.read_text(encoding="utf-8")
                model = ossie.load(text)
                if ossie.upgrade(model):
                    self._write_upgraded(path, text, model)
                    stamp = path.stat().st_mtime_ns
                cached = self._parsed[path.name] = (stamp, model)
            out[path.stem] = copy.deepcopy(cached[1])
        return out

    def _write_upgraded(self, path: Path, old_text: str, model: dict[str, Any]) -> None:
        """Write a draft moved from Ossie 0.2.0.dev0 to 0.3.0.dev0, and move the pin of every concept
        approved against the old text to the new one: the model's meaning did not change."""
        new_text = ossie.dump(model)
        path.write_text(new_text, encoding="utf-8")
        old_hash, new_hash = text_hash(old_text), text_hash(new_text)
        for rule in sorted(self.rules_dir.glob("*.md")) if self.rules_dir.exists() else []:
            meta, body = okf.parse(rule.read_text(encoding="utf-8"))
            if okf.model_stem(meta) == path.stem and meta.get("semantic_model_version") == old_hash:
                meta["semantic_model_version"] = new_hash
                rule.write_text(okf.dump(meta, body), encoding="utf-8")
        if self.rules_dir.exists():
            self._log(f"{path.stem} moved from Ossie {ossie.OLD_VERSION} to {ossie.OSSIE_VERSION}")

    def _model_hashes(self) -> dict[str, str]:
        """The hash of each draft file, read after ``models`` has moved any old file to 0.3.0.dev0, so a
        pin never holds the hash of a text that is about to be rewritten."""
        self.models()
        return okf.model_hashes(self.draft)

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
        self._take(view.upper(), user)

    def _take(self, key: str, user: str) -> None:
        locks = self._locks()
        owner = locks.get(key, {}).get("user")
        if owner not in (None, user):
            raise StoreError(f"{owner} is editing {key}")
        locks[key] = {"user": user, "at": time.time()}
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

    # --- house rules: an OKF bundle beside the models --------------------------------------------------

    @property
    def rules_dir(self) -> Path:
        return self.draft / "rules"

    def rules(self) -> dict[str, tuple[dict[str, Any], str]]:
        """Every rule concept of the drafts: id -> (header, text). A store with no rules folder gets
        one, holding the rule that was in the prompts until rules existed."""
        if not self.rules_dir.exists() and self.draft.exists():
            self.rules_dir.mkdir()
            (self.rules_dir / "index.md").write_text(okf.BUNDLE_HEADER, encoding="utf-8")
            (self.rules_dir / "currency-by-currency.md").write_text(okf.seed(), encoding="utf-8")
            self._log("currency-by-currency moved from the agent prompts into a rule")
        out: dict[str, tuple[dict[str, Any], str]] = {}
        for path in sorted(self.rules_dir.glob("*.md")) if self.rules_dir.exists() else []:
            if path.name in okf.RESERVED:
                continue
            meta, body = okf.parse(path.read_text(encoding="utf-8"))
            if meta.get("type") in okf.TYPES:  # OKF: another type is another kind of concept; leave it be
                out[path.stem] = (meta, body)
        return out

    def rule_problems(self) -> dict[str, list[str]]:
        models, hashes = self.models(), self._model_hashes()
        return {rid: okf.problems(meta, body, models, hashes) for rid, (meta, body) in self.rules().items()}

    def _log(self, line: str) -> None:
        """OKF's log.md: the change history, one heading per day."""
        path = self.rules_dir / "log.md"
        day = time.strftime("%Y-%m-%d", time.gmtime())
        text = path.read_text(encoding="utf-8") if path.exists() else ""
        if f"## {day}" not in text:
            text += f"\n## {day}\n\n"
        path.write_text(text + f"- {line}\n", encoding="utf-8")

    def _rule(self, rid: str) -> tuple[dict[str, Any], str]:
        found = self.rules().get(rid)
        if found is None:
            raise StoreError(f"no rule named {rid}")
        return found

    def lock_rule(self, rid: str, user: str) -> None:
        self._rule(rid)
        self._take(f"RULE:{rid.upper()}", user)

    def unlock_rule(self, rid: str, user: str) -> None:
        self.unlock(f"RULE:{rid}", user)

    def save_rule(self, rid: str, user: str, edit: dict[str, Any]) -> None:
        """Add or change a rule. ``edit`` holds ``title``, ``text``, ``scope`` (a list) and
        ``semantic_model`` (a model file name, or empty). With ``type`` ``Metric`` it is a Metric
        concept instead: ``metric``, ``dimensions`` (a list) and ``default_time_dimension``; its model
        is its metric's. A saved rule is a draft until approved; a new one takes its lock."""
        if not okf.ID.match(rid):
            raise StoreError("a rule name is lower-case letters, digits and dashes, such as amounts-by-currency")
        known = self.rules()
        if rid in known:
            if self.lock_owner(f"RULE:{rid}") != user:
                raise StoreError(f"take the lock on the rule {rid} before you edit it")
            meta = known[rid][0]
        else:
            if (self.rules_dir / f"{rid}.md").exists():
                raise StoreError(f"{rid}.md exists and is not a rule")
            meta = {"type": okf.METRIC if edit.get("type") == okf.METRIC else okf.TYPE}
        text = str(edit.get("text", "")).strip()
        title = str(edit.get("title", "")).strip()
        if not title:
            raise StoreError("give the rule a title")
        meta.update(title=title, description=text.split(". ")[0].rstrip(".")[:200] + "." if text else "",
                    status="draft", generated={"by": user, "at": okf.now()})
        if meta["type"] == okf.METRIC:
            name = str(edit.get("metric") or "").strip().upper()
            home = okf.metric_home(name, self.models())
            view = home[1]["name"] if home else ""
            meta["metric"] = name
            meta["dimensions"] = [f"{view}.{d}" for d in okf.dimensions_of({"dimensions": edit.get("dimensions")})]
            time = okf.dimensions_of({"dimensions": edit.get("default_time_dimension") or ""})
            if time:
                meta["default_time_dimension"] = f"{view}.{time[0]}"
            else:
                meta.pop("default_time_dimension", None)
            edit = {**edit, "semantic_model": home[0] if home else ""}
        else:
            meta[okf.SCOPE] = [str(s).strip() for s in edit.get("scope") or ["all"] if str(s).strip()] or ["all"]
        model = str(edit.get("semantic_model") or "").strip()
        if model:
            meta["semantic_model"] = f"../{Path(model).stem}.yaml"
        else:
            meta.pop("semantic_model", None)
            meta.pop("semantic_model_version", None)
        self.rules_dir.mkdir(parents=True, exist_ok=True)
        (self.rules_dir / f"{rid}.md").write_text(okf.dump(meta, text), encoding="utf-8")
        if rid not in known:
            self._take(f"RULE:{rid.upper()}", user)
        self._log(f"{rid} saved by {user} (draft)")

    def approve_rule(self, rid: str, user: str) -> None:
        """An analyst approves a rule as it stands: it becomes stable, the approval is recorded in
        ``verified``, and its model is pinned by hash. Refused while the rule has a problem."""
        if self.lock_owner(f"RULE:{rid}") != user:
            raise StoreError(f"take the lock on the rule {rid} before you approve it")
        meta, body = self._rule(rid)
        hashes = self._model_hashes()
        meta = {**meta, "status": "stable"}
        meta.pop("superseded_by", None)
        if meta.get("semantic_model"):
            meta["semantic_model_version"] = hashes.get(okf.model_stem(meta), "")
        verified = meta.get("verified") or []
        meta["verified"] = [*(verified if isinstance(verified, list) else [verified]), {"by": user, "at": okf.now()}]
        found = okf.problems(meta, body, self.models(), hashes)
        if found:
            raise StoreError(f"the rule {rid} cannot be approved: {found[0]}")
        (self.rules_dir / f"{rid}.md").write_text(okf.dump(meta, body), encoding="utf-8")
        self._log(f"{rid} approved by {user}")

    def deprecate_rule(self, rid: str, user: str, superseded_by: str = "") -> None:
        """Retire a rule: it leaves the agent at the next publish. The file stays, as OKF keeps history."""
        if self.lock_owner(f"RULE:{rid}") != user:
            raise StoreError(f"take the lock on the rule {rid} before you retire it")
        meta, body = self._rule(rid)
        meta = {**meta, "status": "deprecated"}
        if superseded_by:
            self._rule(superseded_by)
            meta["superseded_by"] = f"{superseded_by}.md"
        (self.rules_dir / f"{rid}.md").write_text(okf.dump(meta, body), encoding="utf-8")
        self._log(f"{rid} retired by {user}")

    def _publishable_rules(
        self, current: Index | None
    ) -> tuple[tuple[Rule, ...], dict[str, dict[str, Any]], list[str]]:
        """The stable rules with no problem, and the stable Metric concepts with no problem by metric
        name, and the ids of those concepts. A live rule or concept that would drop out without being retired refuses the publish,
        as a live view with an error does: a metric must not lose its limits in silence."""
        found, known = self.rule_problems(), self.rules()
        out: list[Rule] = []
        concepts: dict[str, dict[str, Any]] = {}
        files: dict[str, str] = {}  # metric -> concept id
        for rid, (meta, body) in known.items():
            if meta.get("status", "stable") != "stable" or found[rid]:
                continue
            if meta.get("type") == okf.METRIC:
                name = str(meta["metric"]).upper()
                if name in concepts:
                    raise StoreError(f"{files[name]} and {rid} are both live concepts of {name}: retire one")
                files[name] = rid
                time = okf.dimensions_of({"dimensions": meta.get("default_time_dimension") or ""})
                concepts[name] = {"dimensions": okf.dimensions_of(meta), "default_time": time[0] if time else "",
                                  "concept": body}
            else:
                out.append(Rule(id=rid, title=str(meta.get("title") or rid), text=body,
                                scope=okf.scope_of(meta), sha256=text_hash(body)))
        keep = {r.id for r in out}
        for rule in current.rules if current else ():
            meta = known.get(rule.id, ({"status": "deprecated"}, ""))[0]
            if rule.id not in keep and meta.get("status") != "deprecated":
                why = found.get(rule.id) or ["it is a draft: approve it, or retire it"]
                raise StoreError(f"the live rule {rule.id} cannot be published: {why[0]}")
        retired = {str(m.get("metric", "")).upper() for m, _ in known.values()
                   if m.get("type") == okf.METRIC and m.get("status") == "deprecated"}
        for view in current.views.values() if current else ():
            for metric in view.metrics:
                if metric.dimensions and metric.name not in concepts and metric.name not in retired:
                    why = next((found[r] for r, (m, _) in known.items()
                                if m.get("type") == okf.METRIC and str(m.get("metric", "")).upper() == metric.name
                                and found[r]), ["it is a draft: approve it, or retire it"])
                    raise StoreError(f"the live concept of the metric {metric.name} cannot be published: {why[0]}")
        return tuple(out), concepts, sorted(files.values())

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
        house_rules, concepts, concept_ids = self._publishable_rules(current)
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
            rules=house_rules,
            concepts=concepts,
        )
        # The OKF bundle as published, for any OKF reader; the agent reads the rules from index.json.
        if self.rules_dir.exists():
            (target / "rules").mkdir()
            for name in (*okf.RESERVED, *(f"{r}.md" for r in [*(r.id for r in house_rules), *concept_ids])):
                if (self.rules_dir / name).exists():
                    (target / "rules" / name).write_bytes((self.rules_dir / name).read_bytes())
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
    models: dict[str, dict[str, Any]],
    *,
    version: int,
    codes_view: str = "SYS_CODES_V",
    rules: tuple[Rule, ...] = (),
    concepts: dict[str, dict[str, Any]] | None = None,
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
                        **(concepts or {}).get(m["name"], {}),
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
        rules=rules,
    )
