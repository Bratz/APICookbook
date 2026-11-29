"""Read, write and validate Apache Ossie semantic files (schema version 0.2.0.dev0).

One YAML file per family. What Ossie has no field for goes into ``custom_extensions`` under our
vendor name, as a JSON string: the structured default filters and the listed families of a dataset,
the personal data mark of a field, and the confirmed mark and fixed columns of a relationship.
"""

from __future__ import annotations

import importlib.resources
import json
from functools import cache
from typing import Any

import jsonschema
import yaml

OSSIE_VERSION = "0.2.0.dev0"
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


def schema_errors(model: dict[str, Any]) -> list[str]:
    """Every way ``model`` breaks the Ossie schema, as ``path: message`` lines."""
    return [
        f"{'/'.join(str(p) for p in error.absolute_path) or '(root)'}: {error.message}"
        for error in sorted(_validator().iter_errors(model), key=lambda e: list(e.absolute_path))
    ]


def get_ext(entity: dict[str, Any]) -> dict[str, Any]:
    """Our extension data on a dataset, field or relationship (empty if there is none)."""
    for extension in entity.get("custom_extensions", []):
        if extension.get("vendor_name") == VENDOR:
            return dict(json.loads(extension["data"]))
    return {}


def set_ext(entity: dict[str, Any], data: dict[str, Any]) -> None:
    """Replace our extension data on ``entity``; empty ``data`` removes it."""
    others = [e for e in entity.get("custom_extensions", []) if e.get("vendor_name") != VENDOR]
    if data:
        others.append({"vendor_name": VENDOR, "data": json.dumps(data, sort_keys=True)})
    if others:
        entity["custom_extensions"] = others
    else:
        entity.pop("custom_extensions", None)


def dump(model: dict[str, Any]) -> str:
    return yaml.dump(model, Dumper=_DUMPER, sort_keys=False, allow_unicode=True, width=100)


def load(text: str) -> dict[str, Any]:
    data = yaml.load(text, Loader=_LOADER)
    if not isinstance(data, dict):
        raise ValueError("a semantic file must be a YAML mapping")
    return data
