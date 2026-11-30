"""Prints the flattened shape (json path = first value) of saved samples: fm_shape.py name [name ...]"""
import json, sys
from pathlib import Path

def shape(o, path, out):
    if isinstance(o, dict):
        for k, v in o.items():
            shape(v, path + "." + k if path else k, out)
    elif isinstance(o, list):
        out[path + "[]#"] = len(o)
        for v in o:
            shape(v, path + "[]", out)
    elif path not in out or out[path] in (None, ""):
        out[path] = o  # keep the first non-empty value
    return out

for name in sys.argv[1:]:
    print("==", name)
    try:
        data = json.loads((Path(__file__).parent / "api_samples" / (name + ".json")).read_text(encoding="utf-8"))
    except ValueError as e:
        print("  not JSON:", (Path(__file__).parent / "api_samples" / (name + ".json")).read_text(encoding="utf-8")[:300]); continue
    for k, v in shape(data, "", {}).items():
        print("  ", k, "=", repr(v)[:70])
