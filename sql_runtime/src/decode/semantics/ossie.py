"""Read, write and validate Apache Ossie semantic files (schema version 0.3.0.dev0).

One YAML file per family. What Ossie has no field for goes into ``nonportable_extensions`` under our
vendor name, as an object: the structured default filters and the listed families of a dataset,
the personal data mark of a field, and the confirmed mark and fixed columns of a relationship.
``upgrade`` moves a file written for 0.2.0.dev0, which named that list ``custom_extensions`` and held
its data as a JSON string.
"""

from __future__ import annotations

import importlib.resources
import json
from functools import cache
from typing import Any

import jsonschema
import yaml

OSSIE_VERSION = "0.3.0.dev0"
OLD_VERSION = "0.2.0.dev0"
EXTENSIONS = "nonportable_extensions"
VENDOR = "APICOOKBOOK_SQL"
# The C versions of the SAFE loader and dumper, when PyYAML has them: a real family file is large.
_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
_DUMPER = getattr(yaml, "CSafeDumper", yaml.SafeDumper)


@cache
def _validator() -> jsonschema.Draft202012Validator:
    text = (
        importlib.resources.files("sqlcheck")
        .joinpath(f"ossie-schema-{OSSIE_VERSION}.json")
        .read_text(encoding="utf-8")
    )
    return jsonschema.Draft202012Validator(json.loads(text))


_CHECKED: dict[str, list[str]] = {}  # the model's JSON text -> its schema errors


def schema_errors(model: dict[str, Any]) -> list[str]:
    """Every way ``model`` breaks the Ossie schema, as ``path: message`` lines.

    Remembered by the model's content: a real family file takes about a second to check, and the BA
    form asked for every file twice a request (on 2026-12-17 the list of views took 4.6 s).
    ponytail: the cache is cleared past 256 models; a model is a few hundred KB of JSON."""
    key = json.dumps(model, sort_keys=True, default=str)
    if key not in _CHECKED:
        if len(_CHECKED) >= 256:
            _CHECKED.clear()
        _CHECKED[key] = [
            f"{'/'.join(str(p) for p in error.absolute_path) or '(root)'}: {error.message}"
            for error in sorted(_validator().iter_errors(model), key=lambda e: list(e.absolute_path))
        ]
    return list(_CHECKED[key])


def get_ext(entity: dict[str, Any]) -> dict[str, Any]:
    """Our extension data on a dataset, field or relationship (empty if there is none)."""
    for extension in entity.get(EXTENSIONS, []):
        if extension.get("vendor_name") == VENDOR:
            return dict(extension["data"])
    return {}


def set_ext(entity: dict[str, Any], data: dict[str, Any]) -> None:
    """Replace our extension data on ``entity``; empty ``data`` removes it."""
    others = [e for e in entity.get(EXTENSIONS, []) if e.get("vendor_name") != VENDOR]
    if data:
        others.append({"vendor_name": VENDOR, "data": dict(sorted(data.items()))})
    if others:
        entity[EXTENSIONS] = others
    else:
        entity.pop(EXTENSIONS, None)


def upgrade(model: dict[str, Any]) -> bool:
    """Move a 0.2.0.dev0 model to 0.3.0.dev0 in place. True if it was one. Only the version and the
    extension list changed between the two for what we write."""
    if model.get("version") != OLD_VERSION:
        return False
    model["version"] = OSSIE_VERSION
    entities = [model, *model.get("relationships", []), *model.get("metrics", [])]
    for dataset in model.get("datasets", []):
        entities += [dataset, *dataset.get("fields", []), *dataset.get("metrics", [])]
    for entity in entities:
        old = entity.pop("custom_extensions", None)
        if old:
            entity[EXTENSIONS] = [_object_data(e) for e in old]
    return True


def _object_data(extension: dict[str, Any]) -> dict[str, Any]:
    data = extension.get("data")
    if isinstance(data, str):
        try:
            data = json.loads(data)
        except ValueError:
            data = None
        if not isinstance(data, dict):
            # ponytail: another vendor's non-JSON string is kept, wrapped, rather than dropped.
            data = {"value": extension.get("data")}
    return {"vendor_name": extension.get("vendor_name", ""), "data": data or {}}


def dump(model: dict[str, Any]) -> str:
    return yaml.dump(model, Dumper=_DUMPER, sort_keys=False, allow_unicode=True, width=100)


def load(text: str) -> dict[str, Any]:
    data = yaml.load(text, Loader=_LOADER)
    if not isinstance(data, dict):
        raise ValueError("a semantic file must be a YAML mapping")
    return data
