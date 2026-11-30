"""Exploration helper for the field map. Usage: fm_explore.py cat [regex] | cols <view> | spec <regex> | op <operationId> | base"""
import json, re, sys
import openpyxl

WB = "sql_data/edl/workbook.xlsx"
SPEC = "api_specs/api-docs.json"


def rows(sheet):
    ws = openpyxl.load_workbook(WB, read_only=True)[sheet]
    it = ws.iter_rows(min_row=2, values_only=True)
    head = [str(h).strip() if h else "" for h in next(it)]
    for r in it:
        if any(r):
            yield dict(zip(head, r))


def deref(spec, node, depth=0, seen=()):
    """Flatten a schema into {json.path: type/description}."""
    out = {}
    def walk(n, path, seen):
        if not isinstance(n, dict):
            return
        if "$ref" in n:
            name = n["$ref"].split("/")[-1]
            if name in seen:
                return
            tgt = spec
            for p in n["$ref"].lstrip("#/").split("/"):
                tgt = tgt[p]
            return walk(tgt, path, seen + (name,))
        if n.get("type") == "array" or "items" in n:
            return walk(n.get("items", {}), path + "[]", seen)
        props = n.get("properties")
        if props:
            for k, v in props.items():
                walk(v, f"{path}.{k}" if path else k, seen)
            return
        for k in ("allOf", "oneOf", "anyOf"):
            for s in n.get(k, []):
                walk(s, path, seen)
        if not props:
            out[path] = (n.get("type", "?") + " " + (n.get("description") or "")[:70]).strip()
    walk(node, "", ())
    return out


def main():
    cmd = sys.argv[1]
    if cmd == "cat":
        pat = re.compile(sys.argv[2], re.I) if len(sys.argv) > 2 else None
        for r in rows("View Catalogue"):
            line = " | ".join(str(r.get(k)) for k in ("Family", "View", "Attributes", "Primary key", "Main GBP source tables"))
            if not pat or pat.search(line):
                print(line[:400])
    elif cmd == "cols":
        for r in rows("Attribute Dictionary"):
            if r["View"] == sys.argv[2]:
                print(" | ".join(str(r.get(k)) for k in ("Attribute (technical)", "Business name", "Description", "PostgreSQL type", "Mandatory/optional", "PK"))[:260])
    else:
        spec = json.load(open(SPEC, encoding="utf-8"))
        if cmd == "base":
            print({k: (v if not isinstance(v, (dict, list)) else type(v).__name__ + str(len(v))) for k, v in spec.items()})
            print(spec.get("servers"), spec.get("host"), spec.get("basePath"))
        elif cmd == "spec":
            pat = re.compile(sys.argv[2], re.I)
            methods = sys.argv[3].split(",") if len(sys.argv) > 3 else ["get"]
            for path, item in spec["paths"].items():
                for m, op in item.items():
                    if m in methods and isinstance(op, dict):
                        line = f"{m.upper()} {path} | {op.get('operationId')} | {op.get('summary')} | {(op.get('tags') or [''])[0]}"
                        if pat.search(line):
                            print(line[:300])
        elif cmd == "op":
            for path, item in spec["paths"].items():
                for m, op in item.items():
                    if isinstance(op, dict) and op.get("operationId") == sys.argv[2]:
                        print(m.upper(), path, "|", op.get("summary"), "|", (op.get("description") or "")[:300])
                        for p in op.get("parameters", []) + item.get("parameters", []):
                            if "$ref" in p:
                                t = spec
                                for x in p["$ref"].lstrip("#/").split("/"):
                                    t = t[x]
                                p = t
                            print("  param", p.get("in"), p.get("name"), "REQ" if p.get("required") else "opt", (p.get("description") or "")[:80], (p.get("schema") or {}).get("example", ""))
                        for code, resp in op.get("responses", {}).items():
                            if code.startswith("2"):
                                sch = resp.get("schema") or next(iter(resp.get("content", {}).values()), {}).get("schema")
                                for k, v in deref(spec, sch or {}).items():
                                    print("  ", k, ":", v)


main()
