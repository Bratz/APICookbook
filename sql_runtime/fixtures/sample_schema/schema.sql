-- A made-up banking schema for the SQL agent's tests and evals. Every name here is invented.
-- It copies the PATTERNS of a real enterprise data layer, not its names:
--   * code columns in pairs: X_VAL holds the value, X_CODE holds the code id; the pair joins to SYS_CODES_V
--   * SYS_CODES_V has the key (CODE_ID, CODE_VAL, LANG_CODE): a join without the language doubles rows
--   * composite keys: every business key starts with INST_ID, and ACCT_NO repeats across institutions
--   * three overlapping account views: ACCT_MASTER_V, ACCT_POSITION_V, ACCT_BALANCE_V
--   * personal data in CUST_MASTER_V
-- Base tables are in edl_base; the agent's database user can read only the views in edl_demo.

DROP SCHEMA IF EXISTS edl_demo CASCADE;
DROP SCHEMA IF EXISTS edl_base CASCADE;
CREATE SCHEMA edl_base;
CREATE SCHEMA edl_demo;

CREATE TABLE edl_base.sys_codes (
    code_id   integer      NOT NULL,
    code_val  varchar(8)   NOT NULL,
    lang_code varchar(2)   NOT NULL,
    code_desc varchar(60)  NOT NULL,
    PRIMARY KEY (code_id, code_val, lang_code)
);

CREATE TABLE edl_base.branch (
    inst_id     varchar(4)  NOT NULL,
    branch_id   varchar(6)  NOT NULL,
    branch_name varchar(60) NOT NULL,
    region_val  varchar(8)  NOT NULL,
    region_code integer     NOT NULL,
    PRIMARY KEY (inst_id, branch_id)
);

CREATE TABLE edl_base.product (
    inst_id            varchar(4)  NOT NULL,
    product_id         varchar(6)  NOT NULL,
    product_name       varchar(60) NOT NULL,
    product_class_val  varchar(8)  NOT NULL,
    product_class_code integer     NOT NULL,
    PRIMARY KEY (inst_id, product_id)
);

CREATE TABLE edl_base.cust_master (
    inst_id          varchar(4)  NOT NULL,
    cust_id          varchar(8)  NOT NULL,
    full_name        varchar(80) NOT NULL,
    addr_line        varchar(120),
    phone_no         varchar(20),
    segment_val      varchar(8)  NOT NULL,
    segment_code     integer     NOT NULL,
    cust_status_val  varchar(8)  NOT NULL,
    cust_status_code integer     NOT NULL,
    open_dt          date        NOT NULL,
    PRIMARY KEY (inst_id, cust_id)
);

CREATE TABLE edl_base.acct_master (
    inst_id          varchar(4)  NOT NULL,
    acct_no          varchar(10) NOT NULL,
    cust_id          varchar(8)  NOT NULL,
    product_id       varchar(6)  NOT NULL,
    branch_id        varchar(6)  NOT NULL,
    acct_status_val  varchar(8)  NOT NULL,
    acct_status_code integer     NOT NULL,
    currency         varchar(3)  NOT NULL,
    open_dt          date        NOT NULL,
    close_dt         date,
    PRIMARY KEY (inst_id, acct_no)
);

CREATE TABLE edl_base.acct_position (
    inst_id    varchar(4)     NOT NULL,
    acct_no    varchar(10)    NOT NULL,
    pos_dt     date           NOT NULL,
    ledger_bal numeric(18, 2) NOT NULL,
    avail_bal  numeric(18, 2) NOT NULL,
    PRIMARY KEY (inst_id, acct_no, pos_dt)
);

CREATE TABLE edl_base.acct_balance (
    inst_id       varchar(4)     NOT NULL,
    acct_no       varchar(10)    NOT NULL,
    bal_type_val  varchar(8)     NOT NULL,
    bal_type_code integer        NOT NULL,
    bal_amt       numeric(18, 2) NOT NULL,
    as_of_dt      date           NOT NULL,
    PRIMARY KEY (inst_id, acct_no, bal_type_val)
);

CREATE TABLE edl_base.txn_journal (
    inst_id       varchar(4)     NOT NULL,
    txn_id        varchar(12)    NOT NULL,
    acct_no       varchar(10)    NOT NULL,
    txn_dt        date           NOT NULL,
    amount        numeric(18, 2) NOT NULL,
    drcr_val      varchar(8)     NOT NULL,
    drcr_code     integer        NOT NULL,
    txn_type_val  varchar(8)     NOT NULL,
    txn_type_code integer        NOT NULL,
    narrative     varchar(120),
    PRIMARY KEY (inst_id, txn_id)
);

CREATE VIEW edl_demo.sys_codes_v     AS SELECT * FROM edl_base.sys_codes;
CREATE VIEW edl_demo.branch_v        AS SELECT * FROM edl_base.branch;
CREATE VIEW edl_demo.product_v       AS SELECT * FROM edl_base.product;
CREATE VIEW edl_demo.cust_master_v   AS SELECT * FROM edl_base.cust_master;
CREATE VIEW edl_demo.acct_master_v   AS SELECT * FROM edl_base.acct_master;
CREATE VIEW edl_demo.acct_position_v AS SELECT * FROM edl_base.acct_position;
CREATE VIEW edl_demo.acct_balance_v  AS SELECT * FROM edl_base.acct_balance;
CREATE VIEW edl_demo.txn_journal_v   AS SELECT * FROM edl_base.txn_journal;
