-- Test rows for the made-up schema. TEST_DATA_VERSION = 1 (change it in sample.py when rows change).
-- The rows are chosen so that a wrong statement returns different rows from a right one:
--   * the same ACCT_NO and CUST_ID exist in B01 and B02: a join without INST_ID doubles rows
--   * code values repeat across code ids ('C' is Closed and Credit, 'D' is Dormant and Debit)
--   * every code has an EN and an FR row: a join without LANG_CODE doubles rows
--   * closed and dormant accounts, a customer with three accounts, a customer with none
--   * a closed account with a balance, and branch BR02 in both institutions with different names

INSERT INTO edl_base.sys_codes (code_id, code_val, lang_code, code_desc) VALUES
 (1001, 'A', 'EN', 'Active'),      (1001, 'A', 'FR', 'Actif'),
 (1001, 'D', 'EN', 'Dormant'),     (1001, 'D', 'FR', 'Inactif'),
 (1001, 'C', 'EN', 'Closed'),      (1001, 'C', 'FR', 'Ferme'),
 (1002, 'RET', 'EN', 'Retail'),    (1002, 'RET', 'FR', 'Particulier'),
 (1002, 'SME', 'EN', 'Small business'), (1002, 'SME', 'FR', 'Petite entreprise'),
 (1002, 'PRV', 'EN', 'Private banking'), (1002, 'PRV', 'FR', 'Banque privee'),
 (1003, 'ACT', 'EN', 'Active customer'),   (1003, 'ACT', 'FR', 'Client actif'),
 (1003, 'INA', 'EN', 'Inactive customer'), (1003, 'INA', 'FR', 'Client inactif'),
 (1004, 'LED', 'EN', 'Ledger balance'),    (1004, 'LED', 'FR', 'Solde comptable'),
 (1004, 'AVL', 'EN', 'Available balance'), (1004, 'AVL', 'FR', 'Solde disponible'),
 (1004, 'HLD', 'EN', 'Held amount'),       (1004, 'HLD', 'FR', 'Montant bloque'),
 (1005, 'D', 'EN', 'Debit'),       (1005, 'D', 'FR', 'Debit'),
 (1005, 'C', 'EN', 'Credit'),      (1005, 'C', 'FR', 'Credit'),
 (1006, 'CSH', 'EN', 'Cash'),      (1006, 'CSH', 'FR', 'Especes'),
 (1006, 'TRF', 'EN', 'Transfer'),  (1006, 'TRF', 'FR', 'Virement'),
 (1006, 'FEE', 'EN', 'Fee'),       (1006, 'FEE', 'FR', 'Frais'),
 (1006, 'INT', 'EN', 'Interest'),  (1006, 'INT', 'FR', 'Interets'),
 (1007, 'SAV', 'EN', 'Savings'),   (1007, 'SAV', 'FR', 'Epargne'),
 (1007, 'CUR', 'EN', 'Current'),   (1007, 'CUR', 'FR', 'Courant'),
 (1007, 'LON', 'EN', 'Loan'),      (1007, 'LON', 'FR', 'Pret'),
 (1008, 'N', 'EN', 'North'),       (1008, 'N', 'FR', 'Nord'),
 (1008, 'S', 'EN', 'South'),       (1008, 'S', 'FR', 'Sud');

INSERT INTO edl_base.branch (inst_id, branch_id, branch_name, region_val, region_code) VALUES
 ('B01', 'BR01', 'Harbour Street', 'N', 1008),
 ('B01', 'BR02', 'Mill Lane',      'S', 1008),
 ('B02', 'BR01', 'Station Road',   'S', 1008),
 ('B02', 'BR02', 'Castle Square',  'N', 1008);

INSERT INTO edl_base.product (inst_id, product_id, product_name, product_class_val, product_class_code) VALUES
 ('B01', 'P10', 'Everyday Saver',   'SAV', 1007),
 ('B01', 'P20', 'Classic Current',  'CUR', 1007),
 ('B01', 'P30', 'Home Loan',        'LON', 1007),
 ('B02', 'P10', 'Bonus Saver',      'SAV', 1007),
 ('B02', 'P20', 'Business Current', 'CUR', 1007);

INSERT INTO edl_base.cust_master
 (inst_id, cust_id, full_name, addr_line, phone_no, segment_val, segment_code, cust_status_val, cust_status_code, open_dt) VALUES
 ('B01', 'C001', 'Mara Ellison',   '4 Quay Road, Northport',  '+00 100 0001', 'RET', 1002, 'ACT', 1003, DATE '2019-03-14'),
 ('B01', 'C002', 'Tobias Venn',    '18 Mill Lane, Southby',   '+00 100 0002', 'RET', 1002, 'ACT', 1003, DATE '2021-07-02'),
 ('B01', 'C003', 'Orla Finch Ltd', '2 Canal Yard, Northport', '+00 100 0003', 'SME', 1002, 'ACT', 1003, DATE '2020-11-20'),
 ('B01', 'C004', 'Ines Halvor',    '77 Hill Rise, Southby',   '+00 100 0004', 'PRV', 1002, 'INA', 1003, DATE '2017-01-09'),
 ('B01', 'C005', 'Rafe Dunmore',   '9 Low Street, Northport', '+00 100 0005', 'RET', 1002, 'ACT', 1003, DATE '2026-02-11'),
 ('B02', 'C001', 'Petra Solberg',  '1 Station Road, Eastham', '+00 200 0001', 'SME', 1002, 'ACT', 1003, DATE '2022-05-30'),
 ('B02', 'C006', 'Ansel Brook',    '5 Park View, Eastham',    '+00 200 0006', 'RET', 1002, 'ACT', 1003, DATE '2023-09-18');

INSERT INTO edl_base.acct_master
 (inst_id, acct_no, cust_id, product_id, branch_id, acct_status_val, acct_status_code, currency, open_dt, close_dt) VALUES
 ('B01', 'A1001', 'C001', 'P10', 'BR01', 'A', 1001, 'EUR', DATE '2019-03-14', NULL),
 ('B01', 'A1002', 'C001', 'P20', 'BR01', 'A', 1001, 'EUR', DATE '2019-04-01', NULL),
 ('B01', 'A1003', 'C001', 'P30', 'BR02', 'A', 1001, 'EUR', DATE '2022-06-15', NULL),
 ('B01', 'A1004', 'C002', 'P20', 'BR02', 'A', 1001, 'EUR', DATE '2021-07-02', NULL),
 ('B01', 'A1005', 'C003', 'P20', 'BR01', 'A', 1001, 'USD', DATE '2020-11-20', NULL),
 ('B01', 'A1006', 'C003', 'P10', 'BR01', 'C', 1001, 'USD', DATE '2020-12-01', DATE '2025-08-31'),
 ('B01', 'A1007', 'C004', 'P10', 'BR02', 'D', 1001, 'EUR', DATE '2017-01-09', NULL),
 ('B02', 'A1001', 'C001', 'P20', 'BR01', 'A', 1001, 'EUR', DATE '2022-05-30', NULL),
 ('B01', 'A1008', 'C001', 'P10', 'BR02', 'C', 1001, 'EUR', DATE '2018-02-01', DATE '2024-03-31'),
 ('B02', 'A1002', 'C006', 'P10', 'BR02', 'A', 1001, 'EUR', DATE '2023-09-18', NULL),
 ('B02', 'A1005', 'C001', 'P20', 'BR01', 'A', 1001, 'EUR', DATE '2024-02-01', NULL),
 ('B02', 'A1003', 'C006', 'P10', 'BR01', 'C', 1001, 'EUR', DATE '2023-10-01', DATE '2026-01-15');

INSERT INTO edl_base.acct_balance (inst_id, acct_no, bal_type_val, bal_type_code, bal_amt, as_of_dt) VALUES
 ('B01', 'A1001', 'LED', 1004,  12500.00, DATE '2026-06-30'), ('B01', 'A1001', 'AVL', 1004,  12300.00, DATE '2026-06-30'),
 ('B01', 'A1001', 'HLD', 1004,    200.00, DATE '2026-06-30'),
 ('B01', 'A1002', 'LED', 1004,   3400.50, DATE '2026-06-30'), ('B01', 'A1002', 'AVL', 1004,   3400.50, DATE '2026-06-30'),
 ('B01', 'A1003', 'LED', 1004, -180000.00, DATE '2026-06-30'), ('B01', 'A1003', 'AVL', 1004,      0.00, DATE '2026-06-30'),
 ('B01', 'A1004', 'LED', 1004,    820.75, DATE '2026-06-30'), ('B01', 'A1004', 'AVL', 1004,    790.75, DATE '2026-06-30'),
 ('B01', 'A1004', 'HLD', 1004,     30.00, DATE '2026-06-30'),
 ('B01', 'A1005', 'LED', 1004,  56000.00, DATE '2026-06-30'), ('B01', 'A1005', 'AVL', 1004,  55000.00, DATE '2026-06-30'),
 ('B01', 'A1006', 'LED', 1004,      0.00, DATE '2025-08-31'), ('B01', 'A1006', 'AVL', 1004,      0.00, DATE '2025-08-31'),
 ('B01', 'A1007', 'LED', 1004,     45.10, DATE '2026-06-30'), ('B01', 'A1007', 'AVL', 1004,     45.10, DATE '2026-06-30'),
 ('B02', 'A1001', 'LED', 1004,  91000.00, DATE '2026-06-30'), ('B02', 'A1001', 'AVL', 1004,  90000.00, DATE '2026-06-30'),
 ('B02', 'A1001', 'HLD', 1004,   1000.00, DATE '2026-06-30'),
 ('B02', 'A1002', 'LED', 1004,   7600.00, DATE '2026-06-30'), ('B02', 'A1002', 'AVL', 1004,   7600.00, DATE '2026-06-30'),
 ('B02', 'A1003', 'LED', 1004,      0.00, DATE '2026-01-15'), ('B02', 'A1003', 'AVL', 1004,      0.00, DATE '2026-01-15'),
 ('B01', 'A1008', 'LED', 1004,     25.00, DATE '2024-03-31'), ('B01', 'A1008', 'AVL', 1004,     25.00, DATE '2024-03-31'),
 ('B02', 'A1005', 'LED', 1004,   4100.00, DATE '2026-06-30'), ('B02', 'A1005', 'AVL', 1004,   4100.00, DATE '2026-06-30');

INSERT INTO edl_base.acct_position (inst_id, acct_no, pos_dt, ledger_bal, avail_bal) VALUES
 ('B01', 'A1001', DATE '2026-04-30', 11800.00, 11800.00), ('B01', 'A1001', DATE '2026-05-31', 12100.00, 11900.00),
 ('B01', 'A1001', DATE '2026-06-30', 12500.00, 12300.00),
 ('B01', 'A1002', DATE '2026-04-30',  2900.00,  2900.00), ('B01', 'A1002', DATE '2026-05-31',  3150.25,  3150.25),
 ('B01', 'A1002', DATE '2026-06-30',  3400.50,  3400.50),
 ('B01', 'A1003', DATE '2026-05-31', -181500.00, 0.00),   ('B01', 'A1003', DATE '2026-06-30', -180000.00, 0.00),
 ('B01', 'A1004', DATE '2026-05-31',   640.00,   640.00), ('B01', 'A1004', DATE '2026-06-30',   820.75,   790.75),
 ('B01', 'A1005', DATE '2026-05-31', 61000.00, 61000.00), ('B01', 'A1005', DATE '2026-06-30', 56000.00, 55000.00),
 ('B01', 'A1007', DATE '2026-05-31',    45.10,    45.10), ('B01', 'A1007', DATE '2026-06-30',    45.10,    45.10),
 ('B02', 'A1001', DATE '2026-05-31', 88000.00, 88000.00), ('B02', 'A1001', DATE '2026-06-30', 91000.00, 90000.00),
 ('B02', 'A1002', DATE '2026-05-31',  7400.00,  7400.00), ('B02', 'A1002', DATE '2026-06-30',  7600.00,  7600.00);

INSERT INTO edl_base.txn_journal
 (inst_id, txn_id, acct_no, txn_dt, amount, drcr_val, drcr_code, txn_type_val, txn_type_code, narrative) VALUES
 ('B01', 'T0001', 'A1001', DATE '2026-06-02',  500.00, 'C', 1005, 'TRF', 1006, 'Salary part'),
 ('B01', 'T0002', 'A1001', DATE '2026-06-10',  100.00, 'D', 1005, 'CSH', 1006, 'Cash withdrawal'),
 ('B01', 'T0003', 'A1002', DATE '2026-06-03', 1200.00, 'C', 1005, 'TRF', 1006, 'Salary'),
 ('B01', 'T0004', 'A1002', DATE '2026-06-15',  949.75, 'D', 1005, 'TRF', 1006, 'Rent'),
 ('B01', 'T0005', 'A1002', DATE '2026-06-30',    5.00, 'D', 1005, 'FEE', 1006, 'Account fee'),
 ('B01', 'T0006', 'A1003', DATE '2026-06-28', 1500.00, 'C', 1005, 'TRF', 1006, 'Loan repayment'),
 ('B01', 'T0007', 'A1004', DATE '2026-06-05',  300.00, 'C', 1005, 'CSH', 1006, 'Cash deposit'),
 ('B01', 'T0008', 'A1004', DATE '2026-06-20',  119.25, 'D', 1005, 'TRF', 1006, 'Utilities'),
 ('B01', 'T0009', 'A1005', DATE '2026-06-12', 5000.00, 'D', 1005, 'TRF', 1006, 'Supplier payment'),
 ('B01', 'T0010', 'A1005', DATE '2026-05-12', 8000.00, 'C', 1005, 'TRF', 1006, 'Customer receipt'),
 ('B01', 'T0011', 'A1001', DATE '2026-05-31',   12.40, 'C', 1005, 'INT', 1006, 'Interest'),
 ('B01', 'T0012', 'A1006', DATE '2025-08-31',   64.00, 'D', 1005, 'TRF', 1006, 'Closing transfer'),
 ('B02', 'T0001', 'A1001', DATE '2026-06-04', 3000.00, 'C', 1005, 'TRF', 1006, 'Invoice 114'),
 ('B02', 'T0002', 'A1001', DATE '2026-06-18',  250.00, 'D', 1005, 'FEE', 1006, 'Service fee'),
 ('B02', 'T0003', 'A1002', DATE '2026-06-09',  200.00, 'C', 1005, 'CSH', 1006, 'Cash deposit'),
 ('B02', 'T0004', 'A1002', DATE '2026-05-20',   75.00, 'D', 1005, 'CSH', 1006, 'Cash withdrawal');
