"""The made-up sample schema as data: its workbook, the analyst's answers, and how to publish it.

Every name here is invented. ``build(root)`` does what a bank project does by hand: write the
workbook, load it, fill the BA form, confirm the joins and publish. ``semantics/`` beside this file
holds the published result, and a test checks that it is what ``build`` produces.
"""

from __future__ import annotations

from pathlib import Path

import openpyxl

from decode.semantics.loader import LoadResult, load_workbook
from decode.semantics.store import SemanticStore
from sqlcheck.index import Index

HERE = Path(__file__).parent
TEST_DATA_VERSION = "1"
SCHEMA = "edl_demo"
ANALYST = "sample-analyst"

FAMILIES = [
    ("Customers", "Who the bank's customers are."),
    ("Accounts", "Accounts, their balances today and their balances on past dates."),
    ("Transactions", "Money movements on accounts."),
    ("Reference", "Code descriptions, products and branches."),
]

# family, view, primary key
VIEWS = [
    ("Customers", "CUST_MASTER_V", "INST_ID, CUST_ID"),
    ("Accounts", "ACCT_MASTER_V", "INST_ID, ACCT_NO"),
    ("Accounts", "ACCT_BALANCE_V", "INST_ID, ACCT_NO, BAL_TYPE_VAL"),
    ("Accounts", "ACCT_POSITION_V", "INST_ID, ACCT_NO, POS_DT"),
    ("Transactions", "TXN_JOURNAL_V", "INST_ID, TXN_ID"),
    ("Reference", "SYS_CODES_V", "CODE_ID, CODE_VAL, LANG_CODE"),
    ("Reference", "PRODUCT_V", "INST_ID, PRODUCT_ID"),
    ("Reference", "BRANCH_V", "INST_ID, BRANCH_ID"),
]

INST = (
    "INST_ID",
    "varchar(4)",
    "Institution",
    "The bank entity that owns the row. Part of every key.",
)

# view -> (attribute, data type, business name, description)
ATTRIBUTES = {
    "CUST_MASTER_V": [
        INST,
        (
            "CUST_ID",
            "varchar(8)",
            "Customer number",
            "The customer's number. It is unique only inside one institution.",
        ),
        (
            "FULL_NAME",
            "varchar(80)",
            "Customer name",
            "The full name of the person or the company.",
        ),
        ("ADDR_LINE", "varchar(120)", "Address", "The customer's postal address in one line."),
        ("PHONE_NO", "varchar(20)", "Phone number", "The customer's contact phone number."),
        (
            "SEGMENT_VAL",
            "varchar(8)",
            "Segment",
            "The customer segment as a code value, for example retail.",
        ),
        ("SEGMENT_CODE", "integer", "Segment code id", "The code id that SEGMENT_VAL belongs to."),
        (
            "CUST_STATUS_VAL",
            "varchar(8)",
            "Customer status",
            "Whether the customer is active, as a code value.",
        ),
        (
            "CUST_STATUS_CODE",
            "integer",
            "Customer status code id",
            "The code id that CUST_STATUS_VAL belongs to.",
        ),
        ("OPEN_DT", "date", "Customer since", "The date the customer joined the bank."),
    ],
    "ACCT_MASTER_V": [
        INST,
        (
            "ACCT_NO",
            "varchar(10)",
            "Account number",
            "The account number. It is unique only inside one institution.",
        ),
        ("CUST_ID", "varchar(8)", "Customer number", "The customer who owns the account."),
        ("PRODUCT_ID", "varchar(6)", "Product", "The product the account was opened under."),
        ("BRANCH_ID", "varchar(6)", "Branch", "The branch that holds the account."),
        (
            "ACCT_STATUS_VAL",
            "varchar(8)",
            "Account status",
            "The account's status as a code value: active, dormant or closed.",
        ),
        (
            "ACCT_STATUS_CODE",
            "integer",
            "Account status code id",
            "The code id that ACCT_STATUS_VAL belongs to.",
        ),
        (
            "CURRENCY",
            "varchar(3)",
            "Currency",
            "The account's currency as a three-letter ISO code.",
        ),
        ("OPEN_DT", "date", "Opened on", "The date the account was opened."),
        (
            "CLOSE_DT",
            "date",
            "Closed on",
            "The date the account was closed. Empty while the account is not closed.",
        ),
    ],
    "ACCT_BALANCE_V": [
        INST,
        ("ACCT_NO", "varchar(10)", "Account number", "The account the balance belongs to."),
        (
            "BAL_TYPE_VAL",
            "varchar(8)",
            "Balance type",
            "Which balance the row holds, as a code value: ledger, available or held.",
        ),
        (
            "BAL_TYPE_CODE",
            "integer",
            "Balance type code id",
            "The code id that BAL_TYPE_VAL belongs to.",
        ),
        (
            "BAL_AMT",
            "numeric(18,2)",
            "Balance amount",
            "The amount of this balance type, in the account's currency.",
        ),
        ("AS_OF_DT", "date", "As of", "The business date of the balance."),
    ],
    "ACCT_POSITION_V": [
        INST,
        ("ACCT_NO", "varchar(10)", "Account number", "The account the position belongs to."),
        ("POS_DT", "date", "Position date", "The month-end business date of the row."),
        (
            "LEDGER_BAL",
            "numeric(18,2)",
            "Ledger balance",
            "The ledger balance at the end of POS_DT.",
        ),
        (
            "AVAIL_BAL",
            "numeric(18,2)",
            "Available balance",
            "The available balance at the end of POS_DT.",
        ),
    ],
    "TXN_JOURNAL_V": [
        INST,
        (
            "TXN_ID",
            "varchar(12)",
            "Transaction number",
            "The transaction's number. It is unique only inside one institution.",
        ),
        ("ACCT_NO", "varchar(10)", "Account number", "The account the transaction was posted to."),
        ("TXN_DT", "date", "Transaction date", "The date the transaction was posted."),
        (
            "AMOUNT",
            "numeric(18,2)",
            "Amount",
            "The amount, always positive. DRCR_VAL gives the direction.",
        ),
        (
            "DRCR_VAL",
            "varchar(8)",
            "Debit or credit",
            "The direction as a code value: debit takes money out, credit puts money in.",
        ),
        (
            "DRCR_CODE",
            "integer",
            "Debit or credit code id",
            "The code id that DRCR_VAL belongs to.",
        ),
        (
            "TXN_TYPE_VAL",
            "varchar(8)",
            "Transaction type",
            "The kind of transaction as a code value, for example cash or fee.",
        ),
        (
            "TXN_TYPE_CODE",
            "integer",
            "Transaction type code id",
            "The code id that TXN_TYPE_VAL belongs to.",
        ),
        ("NARRATIVE", "varchar(120)", "Narrative", "The free text printed on the statement."),
    ],
    "SYS_CODES_V": [
        (
            "CODE_ID",
            "integer",
            "Code id",
            "The code list a value belongs to, for example the list of account statuses.",
        ),
        ("CODE_VAL", "varchar(8)", "Code value", "The value stored in a _VAL column."),
        (
            "LANG_CODE",
            "varchar(2)",
            "Language",
            "The language of the description. Every value has one row for each language.",
        ),
        (
            "CODE_DESC",
            "varchar(60)",
            "Description",
            "The readable meaning of the value in that language.",
        ),
    ],
    "PRODUCT_V": [
        INST,
        (
            "PRODUCT_ID",
            "varchar(6)",
            "Product",
            "The product's id. It is unique only inside one institution.",
        ),
        (
            "PRODUCT_NAME",
            "varchar(60)",
            "Product name",
            "The name the bank sells the product under.",
        ),
        (
            "PRODUCT_CLASS_VAL",
            "varchar(8)",
            "Product class",
            "The class of product as a code value: savings, current or loan.",
        ),
        (
            "PRODUCT_CLASS_CODE",
            "integer",
            "Product class code id",
            "The code id that PRODUCT_CLASS_VAL belongs to.",
        ),
    ],
    "BRANCH_V": [
        INST,
        (
            "BRANCH_ID",
            "varchar(6)",
            "Branch",
            "The branch's id. It is unique only inside one institution.",
        ),
        ("BRANCH_NAME", "varchar(60)", "Branch name", "The name of the branch."),
        ("REGION_VAL", "varchar(8)", "Region", "The branch's region as a code value."),
        ("REGION_CODE", "integer", "Region code id", "The code id that REGION_VAL belongs to."),
    ],
}

# from view, from columns, to view, to columns
RELATIONSHIPS = [
    ("ACCT_MASTER_V", "INST_ID, CUST_ID", "CUST_MASTER_V", "INST_ID, CUST_ID"),
    ("ACCT_MASTER_V", "INST_ID, PRODUCT_ID", "PRODUCT_V", "INST_ID, PRODUCT_ID"),
    ("ACCT_MASTER_V", "INST_ID, BRANCH_ID", "BRANCH_V", "INST_ID, BRANCH_ID"),
    ("ACCT_BALANCE_V", "INST_ID, ACCT_NO", "ACCT_MASTER_V", "INST_ID, ACCT_NO"),
    ("ACCT_POSITION_V", "INST_ID, ACCT_NO", "ACCT_MASTER_V", "INST_ID, ACCT_NO"),
    ("TXN_JOURNAL_V", "INST_ID, ACCT_NO", "ACCT_MASTER_V", "INST_ID, ACCT_NO"),
    # A pre-filled join that the analyst rejects: two "many" views joined to each other.
    ("TXN_JOURNAL_V", "INST_ID, ACCT_NO", "ACCT_POSITION_V", "INST_ID, ACCT_NO"),
]
REJECTED_JOINS = {"txn_journal_v__acct_position_v"}

# What the analyst types into the BA form.
ANALYST_EDITS = {
    "CUST_MASTER_V": {
        "use_when": "Use for who a customer is: name, contact details, segment and status. One row for each customer. Not for accounts or balances.",
        "synonyms": ["customer", "client", "party"],
        "fields": {
            "FULL_NAME": {"pii": True, "synonyms": ["name"]},
            "ADDR_LINE": {"pii": True, "synonyms": ["address"]},
            "PHONE_NO": {"pii": True, "synonyms": ["phone", "telephone", "mobile"]},
            "SEGMENT_VAL": {"synonyms": ["customer type"]},
        },
    },
    "ACCT_MASTER_V": {
        "use_when": "Use for the facts of an account: its owner, product, branch, currency, status and its open and close dates. One row for each account. It holds no amounts: use ACCT_BALANCE_V for the balance today and ACCT_POSITION_V for a balance on a past date.",
        "synonyms": ["account", "accounts"],
        "default_filters": [
            {
                "column": "ACCT_STATUS_VAL",
                "op": "<>",
                "value": "C",
                "note": "closed accounts are left out",
            }
        ],
        "fields": {
            "ACCT_STATUS_VAL": {"synonyms": ["status", "state"]},
            "OPEN_DT": {"synonyms": ["opening date"]},
        },
    },
    "ACCT_BALANCE_V": {
        "use_when": "Use for the balance of an account today. One row for each account and balance type (ledger, available, held), so filter BAL_TYPE_VAL or the amounts of one account add up wrongly. Not for a past date: use ACCT_POSITION_V.",
        "synonyms": ["current balance", "balance today"],
        "fields": {"BAL_AMT": {"synonyms": ["balance", "amount"]}},
    },
    "ACCT_POSITION_V": {
        "use_when": "Use for the balance of an account on a past month-end date, or for how a balance changed over time. One row for each account and month-end date. Not for the balance today: use ACCT_BALANCE_V.",
        "synonyms": ["balance history", "month-end balance", "position"],
    },
    "TXN_JOURNAL_V": {
        "use_when": "Use for single money movements on an account: date, amount, direction and type. One row for each transaction. Not for balances.",
        "synonyms": ["transaction", "transactions", "payment", "movement", "posting"],
        "fields": {"DRCR_VAL": {"synonyms": ["direction"]}},
    },
    "SYS_CODES_V": {
        "use_when": "Use only to show the readable description of a code value, joined through a _VAL and _CODE pair with one language. Never use it alone to answer a business question.",
        "synonyms": ["code description", "lookup"],
    },
    "PRODUCT_V": {
        "use_when": "Use for the name or the class (savings, current, loan) of the product an account was opened under. One row for each product.",
        "synonyms": ["product", "account type"],
    },
    "BRANCH_V": {
        "use_when": "Use for the name or the region of the branch that holds an account. One row for each branch.",
        "synonyms": ["branch", "office"],
    },
}


# The agent's database user: it can read the views and nothing else. The password is a test value.
READER_SQL = f"""
DO $$ BEGIN
  IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'edl_reader') THEN
    CREATE ROLE edl_reader LOGIN PASSWORD 'reader';
  END IF;
END $$;
ALTER ROLE edl_reader SET default_transaction_read_only = on;
GRANT USAGE ON SCHEMA {SCHEMA} TO edl_reader;
GRANT SELECT ON ALL TABLES IN SCHEMA {SCHEMA} TO edl_reader;
"""


# The results database of the long lane: a schema of its own, owned by a user of its own that can
# write there and nowhere else. The read-only user gets nothing on it.
RESULTS_SQL = """
DO $$ BEGIN
  IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'sql_results') THEN
    CREATE ROLE sql_results LOGIN PASSWORD 'results';
  END IF;
END $$;
CREATE SCHEMA IF NOT EXISTS results AUTHORIZATION sql_results;
REVOKE ALL ON SCHEMA results FROM PUBLIC;
"""


def write_workbook(path: Path) -> None:
    """Write the sample data-model workbook, in the layout the loader reads."""
    book = openpyxl.Workbook()
    sheet = book.active
    sheet.title = "Families"
    sheet.append(["Family", "Description"])
    for row in FAMILIES:
        sheet.append(list(row))
    sheet = book.create_sheet("View Catalogue")
    sheet.append(["Family", "View Name", "Description", "Primary Key", "Source"])
    for family, view, key in VIEWS:
        sheet.append([family, view, "", key, f"{SCHEMA}.{view.lower()}"])
    sheet = book.create_sheet("Attribute Dictionary")
    sheet.append(["View Name", "Attribute Name", "Data Type", "Business Name", "Description"])
    for view, attributes in ATTRIBUTES.items():
        for attribute in attributes:
            sheet.append([view, *attribute])
    sheet = book.create_sheet("Relationships")
    sheet.append(["From View", "From Columns", "To View", "To Columns"])
    for row in RELATIONSHIPS:
        sheet.append(list(row))
    book.save(path)


def build(root: Path, *, analyst_text: bool = True) -> tuple[Index, LoadResult]:
    """Load the sample workbook into the store under ``root``, fill the form and publish.

    ``analyst_text=False`` publishes without the analyst's notes and synonyms (the default filter,
    the personal data marks and the confirmed joins stay): the evals use it to measure what the
    analyst's text adds.
    """
    root.mkdir(parents=True, exist_ok=True)
    workbook = root / "sample-workbook.xlsx"
    write_workbook(workbook)
    loaded = load_workbook(workbook, default_schema=SCHEMA)
    store = SemanticStore(root)
    store.write_drafts(loaded.models)
    for view, edit in ANALYST_EDITS.items():
        store.lock(view, ANALYST)
        if not analyst_text:
            edit = {
                "use_when": f"The view {view}.",
                "default_filters": edit.get("default_filters", []),
                "fields": {
                    name: {"pii": True}
                    for name, change in edit.get("fields", {}).items()
                    if change.get("pii")
                },
            }
        store.save_view(view, ANALYST, edit)
    for model in store.models().values():
        for relation in model.get("relationships", []):
            store.confirm_join(relation["name"], ANALYST, relation["name"] not in REJECTED_JOINS)
    for view in ANALYST_EDITS:
        store.unlock(view, ANALYST)
    store.publish()
    return store.index(), loaded


def database_sql() -> str:
    """The statements that create the sample schema and its rows."""
    return (HERE / "schema.sql").read_text(encoding="utf-8") + (HERE / "data.sql").read_text(
        encoding="utf-8"
    )
