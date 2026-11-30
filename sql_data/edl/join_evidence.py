"""Local only. Tests every join of the draft store that is not confirmed against the loaded rows, with no model.

    python sql_data/edl/join_evidence.py        (writes join_evidence.md and prints a summary)

For each join whose two views both hold rows it counts: the rows of the "from" view that have a
value in every join column, how many of them find a row in the "to" view, and whether the join
columns are unique in the "to" view (if not, a join repeats rows). It also tests the code column
pairs of the views with rows against the codes view. It confirms nothing: a person decides.
EDL_PG_PORT names the port of the local test cluster (default 54330).
"""
import os
import sys
from pathlib import Path

import psycopg

HERE = Path(__file__).parent
sys.path[:0] = ["sql_runtime/src"]
from decode.semantics import ossie  # noqa: E402
from decode.semantics.store import SemanticStore  # noqa: E402

# Joins that the workbook does not have, or has with column names that do not exist. Suggested by
# hand from the field maps and the owner's decisions on keys; tested like the others.
SUGGESTED = [
    ("DEPOSIT_ACTIVITY_VIEW", ["DEPOSIT_POS_ID", "DEPOSIT_POS_TYPE_VAL"], "DEPOSIT_VIEW", ["DEPOSIT_POS_ID", "DEPOSIT_POS_TYPE_VAL"]),
    ("DEP_ACC_RELATION_DETAILS_VIEW", ["DEPOSIT_POS_ID", "DEPOSIT_POS_TYPE_VAL"], "DEPOSIT_VIEW", ["DEPOSIT_POS_ID", "DEPOSIT_POS_TYPE_VAL"]),
    ("DEPOSIT_ACTIVITY_VIEW", ["DEPOSIT_POS_ID", "DEPOSIT_POS_TYPE_VAL"], "DEPOSIT_BALANCES_VIEW", ["DEPOSIT_POS_ID", "DEPOSIT_POS_TYPE_VAL"]),
    ("DEP_ACC_RELATION_DETAILS_VIEW", ["DEPOSIT_POS_ID", "DEPOSIT_POS_TYPE_VAL"], "DEPOSIT_BALANCES_VIEW", ["DEPOSIT_POS_ID", "DEPOSIT_POS_TYPE_VAL"]),
    ("DEPOSIT_VIEW", ["PARTY_ID"], "PARTY_VIEW", ["PARTY_ID"]),
    ("DEPOSIT_ACTIVITY_VIEW", ["PARTY_ID"], "PARTY_VIEW", ["PARTY_ID"]),
    ("DEPOSIT_VIEW", ["BRANCH_CODE"], "BRANCH_MASTER_VIEW", ["BRANCH_CODE"]),
    ("LOAN_ACCOUNT_VIEW", ["BRANCH_CODE"], "BRANCH_MASTER_VIEW", ["BRANCH_CODE"]),
    ("LOAN_ACCOUNT_VIEW", ["PRODUCT_ID"], "PRODUCT_VIEW", ["PRODUCT_ID"]),
    ("LOAN_CONTRACT_VIEW", ["ACNT_POS_ID", "ACNT_POS_TYPE", "ACCOUNT_SUB_ID"], "ACCOUNT_VIEW", ["ACNT_POS_ID", "ACNT_POS_TYPE_VAL", "ACNT_SUB_ID"]),
    ("MOVEMENT_VIEW", ["ACNT_POS_ID", "ACNT_POS_TYPE_VAL"], "LOAN_ACCOUNT_VIEW", ["LOAN_POS_ID", "LOAN_POS_TYP_VAL"]),
    ("MOVEMENT_VIEW", ["ACNT_POS_ID", "ACNT_POS_TYPE_VAL"], "DEPOSIT_BALANCES_VIEW", ["DEPOSIT_POS_ID", "DEPOSIT_POS_TYPE_VAL"]),
    ("EDC_BILL_PAYMENT_DETAILS_VIEW", ["EDC_TRANSACTION_ID", "EDC_TRANSACTION_TYPE_VAL", "ENTITY_ID"], "EDC_BILL_LODGEMENT_DETAILS_VIEW", ["EDC_TRANSACTION_ID", "EDC_TRANSACTION_TYPE_VAL", "ENTITY_ID"]),
    ("EDC_BILL_AMENDMENT_DETAILS_VIEW", ["EDC_TRANSACTION_ID", "EDC_TRANSACTION_TYPE_VAL", "ENTITY_ID"], "EDC_BILL_LODGEMENT_DETAILS_VIEW", ["EDC_TRANSACTION_ID", "EDC_TRANSACTION_TYPE_VAL", "ENTITY_ID"]),
    ("EDC_BILL_LODGEMENT_DETAILS_VIEW", ["CUSTOMER_REFERENCE"], "PARTY_VIEW", ["PARTY_ID"]),
    ("ELC_DETAILS_VIEW", ["BENEFECIARY_ID"], "PARTY_VIEW", ["PARTY_ID"]),
    ("TF_BG_HISOTRY_VIEW", ["APLCNT_BP_ID"], "PARTY_VIEW", ["PARTY_ID"]),
    ("TF_BG_APPLICANT_DETAILS_VIEW", ["APLCNT_BP_ID"], "PARTY_VIEW", ["PARTY_ID"]),
]

URL = f"postgresql://postgres@127.0.0.1:{os.environ.get('EDL_PG_PORT', '54330')}/edl_api"


def main() -> None:
    store = SemanticStore(HERE / "test_store")
    published, held = set(store.index().views), set(store.held_back())
    connection = psycopg.connect(URL, autocommit=True)

    def one(sql: str):
        return connection.execute(sql).fetchone()

    columns = {}
    for table, column in connection.execute("select upper(table_name), upper(column_name) from information_schema.columns where table_schema='edl'"):
        columns.setdefault(table, set()).add(column)
    rows = {view: one(f"select count(*) from edl.{view}")[0] for view in columns}
    codes_view = store.index().codes_view
    joins, pairs = [], []
    for family, model in store.models().items():
        for relation in model.get("relationships", []):
            ext = ossie.get_ext(relation)
            a, b = relation["from"], relation["to"]
            if ext.get("confirmed") or not rows.get(a) or not rows.get(b):
                continue
            if ext.get("kind") == "code_pair":
                code, value = relation["from_columns"]
                has = one(f"select count({value}), count({code}) from edl.{a}")
                found = one(f"select count(*) from edl.{a} v where exists (select 1 from edl.{codes_view} c where c.code_id::text = v.{code}::text"
                            f" and c.code_val::text = v.{value}::text and c.lng_code = 1)")[0]
                pairs.append((a, value, code, has[0], has[1], found))
                continue
            fc, tc = relation["from_columns"], relation["to_columns"]
            missing = [f"{a}.{c}" for c in fc if c not in columns[a]] + [f"{b}.{c}" for c in tc if c not in columns[b]]
            if missing:
                joins.append((family, a, fc, b, tc, None, None, None, "a join column does not exist: " + ", ".join(missing)))
                continue
            filled = one(f"select count(*) from edl.{a} where " + " and ".join(f"{c} is not null" for c in fc))[0]
            on = " and ".join(f"p.{t}::text = f.{c}::text" for c, t in zip(fc, tc))
            found = one(f"select count(*) from edl.{a} f where exists (select 1 from edl.{b} p where {on})")[0]
            keys = ", ".join(tc)
            repeated = one(f"select count(*) from (select 1 from edl.{b} where " + " and ".join(f"{t} is not null" for t in tc)
                           + f" group by {keys} having count(*) > 1) x")[0]
            joins.append((family, a, fc, b, tc, filled, found, repeated, ""))

    listed = len(joins)
    for a, fc, b, tc in SUGGESTED:
        missing = [f"{a}.{c}" for c in fc if c not in columns[a]] + [f"{b}.{c}" for c in tc if c not in columns[b]]
        if missing:
            joins.append(("suggested", a, fc, b, tc, None, None, None, "a join column does not exist: " + ", ".join(missing)))
            continue
        filled = one(f"select count(*) from edl.{a} where " + " and ".join(f"{c} is not null" for c in fc))[0]
        on = " and ".join(f"p.{t}::text = f.{c}::text" for c, t in zip(fc, tc))
        found = one(f"select count(*) from edl.{a} f where exists (select 1 from edl.{b} p where {on})")[0]
        repeated = one(f"select count(*) from (select 1 from edl.{b} where " + " and ".join(f"{t} is not null" for t in tc)
                       + f" group by {', '.join(tc)} having count(*) > 1) x")[0]
        joins.append(("suggested", a, fc, b, tc, filled, found, repeated, ""))

    def verdict(filled, found, repeated, problem) -> str:
        if problem:
            return "wrong"
        if not filled:
            return "no evidence"
        if repeated:
            return "repeats rows"
        return "good" if found == filled else "partly" if found else "no match"

    def state(view: str) -> str:
        return "published" if view in published else "held back" if view in held else "draft"

    lines = ["# Evidence for the joins that are not confirmed (2026-11-30)", "",
             "`join_evidence.py` writes this file from the loaded rows of the demo bank. No model is used and nothing is confirmed.",
             "A join is listed only when both of its views hold rows.", "",
             "- **good:** every row with a value in the join columns finds a row, and the join columns are unique in the other view.",
             "- **partly:** some rows find none. The join is safe; rows of the first view can be missing from an inner join.",
             "- **repeats rows:** the join columns are not unique in the other view, so a join repeats rows.",
             "- **no match, no evidence, wrong:** do not confirm from this data.", "",
             "| Verdict | From | To | Columns | Rows with a value | Find a row | Repeated keys in To |", "|---|---|---|---|---|---|---|"]
    order = {"good": 0, "partly": 1, "repeats rows": 2, "no match": 3, "no evidence": 4, "wrong": 5}
    done = sorted(((verdict(*j[5:]), j) for j in joins[:listed]), key=lambda x: (order[x[0]], x[1][1], x[1][3]))
    extra = sorted(((verdict(*j[5:]), j) for j in joins[listed:]), key=lambda x: (order[x[0]], x[1][1], x[1][3]))
    head = ["", "## Joins that the workbook does not have, or has with wrong column names", "",
            "Suggested by hand from the field maps. They are not in the store: a person adds and confirms them.", "",
            "| Verdict | From | To | Columns | Rows with a value | Find a row | Repeated keys in To |", "|---|---|---|---|---|---|---|"]
    for number, (v, (family, a, fc, b, tc, filled, found, repeated, problem)) in enumerate([*done, *extra]):
        if number == len(done):
            lines += head
        cols = ", ".join(fc) if fc == tc else ", ".join(f"{c} = {t}" for c, t in zip(fc, tc))
        lines.append(f"| {v} | `{a}` ({state(a)}, {rows[a]} rows) | `{b}` ({state(b)}, {rows[b]} rows) | {problem or cols} | "
                     f"{'' if filled is None else filled} | {'' if found is None else found} | {'' if repeated is None else repeated} |")
    lines += ["", "## Code column pairs to the codes view", "",
              "| Verdict | View | Value column | Code column | Rows with a value | With a code id | Find a name |", "|---|---|---|---|---|---|---|"]
    for a, value, code, has_value, has_code, found in sorted(pairs, key=lambda p: (not (p[3] and p[5] == p[3]), p[0], p[1])):
        v = "no evidence" if not has_value else "good" if found == has_value else "partly" if found else "no code id" if not has_code else "no match"
        lines.append(f"| {v} | `{a}` ({state(a)}) | {value} | {code} | {has_value} | {has_code} | {found} |")
    (HERE / "join_evidence.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    from collections import Counter
    print("joins of the store tested:", len(done), dict(Counter(v for v, _ in done)))
    print("suggested joins tested:", len(extra), dict(Counter(v for v, _ in extra)))
    print("code pairs tested:", len(pairs), "| all values find a name:", sum(1 for p in pairs if p[3] and p[5] == p[3]),
          "| no value in the data:", sum(1 for p in pairs if not p[3]))


if __name__ == "__main__":
    main()
