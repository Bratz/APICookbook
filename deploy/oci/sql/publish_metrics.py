"""Put the confirmed metrics into a semantic store and publish them, and nothing else.

    python publish_metrics.py <data dir> <path of add_metrics.py>

load_edl.sh runs it inside the app container (mode "metrics"). A publish makes every draft change
of the published views go live, not only the metrics. So this script first does the whole thing on
a copy of the store. If the copy's new index differs from the index in use in anything but the
metrics, it stops and changes nothing: somebody has draft edits that were not meant to go out with
this. Only then does it add the metrics to the real store and publish.
It adds no view: the new version holds the views that are published now. It prints counts only.
A metric in the list HELD of add_metrics.py is taken out of the store before the publish: it was
confirmed and is not to be live (add_metrics.py says why).
"""
import importlib.util
import shutil
import sys
import tempfile
from pathlib import Path

from decode.semantics.store import SemanticStore


def plain(store: SemanticStore) -> dict:
    """The index in use without its version and its metrics: what must stay the same."""
    data = store.index().to_json()
    data.pop("version")
    for view in data["views"].values():
        view.pop("metrics", None)
    return data


def add_and_publish(store: SemanticStore, module) -> int:
    for view, name, expression, datatype, description in module.METRICS:
        store.lock(view, module.USER)
        store.save_metric(view, module.USER, name, expression, description, datatype)
        store.unlock(view, module.USER)
    for view, name, *_ in getattr(module, "HELD", []):
        store.lock(view, module.USER)
        store.save_metric(view, module.USER, name)  # no expression: the metric is removed
        store.unlock(view, module.USER)
    return store.publish(add=set())


def main() -> None:
    data_dir, metrics_file = Path(sys.argv[1]), sys.argv[2]
    spec = importlib.util.spec_from_file_location("add_metrics", metrics_file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    live = SemanticStore(data_dir)
    before = plain(live)
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copytree(live.root, Path(tmp) / "semantics")
        trial = SemanticStore(Path(tmp))
        add_and_publish(trial, module)
        after = plain(trial)
    if after != before:
        changed = sorted(n for n in before["views"] if before["views"][n] != after["views"].get(n))
        other = "the joins or the code pairs" if not changed else ", ".join(changed[:5])
        sys.exit(
            f"stopped, nothing was changed: a publish would also change {len(changed)} view(s) "
            f"beyond the metrics ({other}). Publish those on the page first, or leave them out."
        )
    version = add_and_publish(live, module)
    index = live.index()
    metrics = sorted(f"{v.name}.{m.name}" for v in index.views.values() for m in v.metrics)
    print(f"published version {version}: {len(index.views)} views, {len(index.joins)} joins, {len(metrics)} metrics")
    print("metrics:", ", ".join(metrics))


if __name__ == "__main__":
    main()
