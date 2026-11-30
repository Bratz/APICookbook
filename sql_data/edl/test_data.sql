-- Local test rows for the text-to-SQL agent. Every person, company, account number and amount is INVENTED.
-- Re-runnable: it empties every table it fills first.
--
-- Invented code ids (the paired _CODE column of a code column carries the id):
--   1001 ACCOUNT_VIEW.ACCOUNT_STATUS_VAL            1 Onhold, 2 Active, 7 Inactive            (from the description)
--   1002 ACCOUNT_VIEW.BUSINESS_STATUS_VAL           11 Active, 8 Inactive, 6 Dormant          (from the description)
--   1003 ACCOUNT_VIEW.PRODUCT_TYPE_VAL              34 Cash accounts, 37 Internal Accounts, 221 Term deposit account (from the description)
--   1005 PARTY_VIEW.PARTY_CTGRY_VAL                 1 Individual, 2 Corporate                 (invented; the description gives no numbers)
--   1006 ACCOUNT_ADDRESS_VIEW.ADDRESS_TYPE_VAL      1 Office, 2 Permanent, 7 Mailing Address, 101 Residence (from the description)
--   1007 ADDRESS_DETAILS_VIEW.ADRS_TYPE_VAL         the same four values and meanings as 1006 (invented; no description)
--   1008 IDENTIFICATION_DETAILS_VIEW.IDENTIFIER_TYP_VAL  75 Commercial Registration ID, 21 Passport Number (from the description)
--   1009 NOMINEE_VIEW.NOMINEE_RELATIONSHIP_TYPE_VAL 1 Spouse, 2 Child, 3 Parent               (invented; no description)
-- Every code row exists with LNG_CODE = 1 (English) and again with LNG_CODE = 2 (French), so a join
-- without the language doubles rows. Code values 1, 2 and 7 exist under several code ids, so a join
-- without the code id multiplies rows too.

TRUNCATE edl.system_codes_view, edl.party_view, edl.account_view, edl.account_balances_view,
         edl.account_address_view, edl.address_details_view, edl.identification_details_view, edl.nominee_view;

INSERT INTO edl.system_codes_view (code_id, code_val, lng_code, dscrptn, mnmnc) VALUES
  (1001,   1, 1, 'Onhold',                     'ONHOLD'),
  (1001,   2, 1, 'Active',                     'ACTIVE'),
  (1001,   7, 1, 'Inactive',                   'INACTIVE'),
  (1001,   1, 2, 'En attente',                 'ONHOLD'),
  (1001,   2, 2, 'Actif',                      'ACTIVE'),
  (1001,   7, 2, 'Inactif',                    'INACTIVE'),
  (1002,  11, 1, 'Active',                     'BS_ACTIVE'),
  (1002,   8, 1, 'Inactive',                   'BS_INACTIVE'),
  (1002,   6, 1, 'Dormant',                    'BS_DORMANT'),
  (1002,  11, 2, 'Actif',                      'BS_ACTIVE'),
  (1002,   8, 2, 'Inactif',                    'BS_INACTIVE'),
  (1002,   6, 2, 'Dormant (sans mouvement)',   'BS_DORMANT'),
  (1003,  34, 1, 'Cash accounts',              'CASH'),
  (1003,  37, 1, 'Internal Accounts',          'INTERNAL'),
  (1003, 221, 1, 'Term deposit account',       'TD'),
  (1003,  34, 2, 'Comptes de caisse',          'CASH'),
  (1003,  37, 2, 'Comptes internes',           'INTERNAL'),
  (1003, 221, 2, 'Compte de depot a terme',    'TD'),
  (1005,   1, 1, 'Individual',                 'IND'),
  (1005,   2, 1, 'Corporate',                  'CORP'),
  (1005,   1, 2, 'Particulier',                'IND'),
  (1005,   2, 2, 'Entreprise',                 'CORP'),
  (1006,   1, 1, 'Office',                     'OFFICE'),
  (1006,   2, 1, 'Permanent',                  'PERMANENT'),
  (1006,   7, 1, 'Mailing Address',            'MAILING'),
  (1006, 101, 1, 'Residence',                  'RESIDENCE'),
  (1006,   1, 2, 'Bureau',                     'OFFICE'),
  (1006,   2, 2, 'Permanente',                 'PERMANENT'),
  (1006,   7, 2, 'Adresse postale',            'MAILING'),
  (1006, 101, 2, 'Domicile',                   'RESIDENCE'),
  (1007,   1, 1, 'Office',                     'OFFICE'),
  (1007,   2, 1, 'Permanent',                  'PERMANENT'),
  (1007,   7, 1, 'Mailing Address',            'MAILING'),
  (1007, 101, 1, 'Residence',                  'RESIDENCE'),
  (1007,   1, 2, 'Bureau',                     'OFFICE'),
  (1007,   2, 2, 'Permanente',                 'PERMANENT'),
  (1007,   7, 2, 'Adresse postale',            'MAILING'),
  (1007, 101, 2, 'Domicile',                   'RESIDENCE'),
  (1008,  75, 1, 'Commercial Registration ID', 'CR'),
  (1008,  21, 1, 'Passport Number',            'PASSPORT'),
  (1008,  75, 2, 'Numero de registre du commerce', 'CR'),
  (1008,  21, 2, 'Numero de passeport',        'PASSPORT'),
  (1009,   1, 1, 'Spouse',                     'SPOUSE'),
  (1009,   2, 1, 'Child',                      'CHILD'),
  (1009,   3, 1, 'Parent',                     'PARENT'),
  (1009,   1, 2, 'Conjoint',                   'SPOUSE'),
  (1009,   2, 2, 'Enfant',                     'CHILD'),
  (1009,   3, 2, 'Parent (ascendant)',         'PARENT');

-- 8 parties: 5 individuals and 3 companies. 100101 has three accounts; 100105 has none.
INSERT INTO edl.party_view
  (party_id, party_name, frst_name, family_name, party_ctgry_val, party_ctgry_code, dt_of_birth, date_of_dobordoi,
   ntnlty1, cust_home_branch_id, cust_home_branch_name, opening_date) VALUES
  (100101, 'Amira Zalvane',               'Amira',  'Zalvane',   1, 1005, '1984-02-11', NULL,         'KW', '101', 'Harbour Road', '2019-06-18'),
  (100102, 'Tobias Wrenfeld',             'Tobias', 'Wrenfeld',  1, 1005, '1990-10-03', NULL,         'GB', '101', 'Harbour Road', '2023-01-09'),
  (100103, 'Noor Kestrel',                'Noor',   'Kestrel',   1, 1005, '1975-07-27', NULL,         'KW', '102', 'Palm Square',  '2018-11-02'),
  (100104, 'Dalia Marrowick',             'Dalia',  'Marrowick', 1, 1005, '1996-12-30', NULL,         'JO', '102', 'Palm Square',  '2026-05-15'),
  (100105, 'Hugo Pennarth',               'Hugo',   'Pennarth',  1, 1005, '1968-04-19', NULL,         'FR', '101', 'Harbour Road', '2025-08-21'),
  (100106, 'Bluefin Harbour Trading WLL', NULL,     NULL,        2, 1005, NULL,         '2011-03-01', 'KW', '101', 'Harbour Road', '2020-07-06'),
  (100107, 'Saffron Gate Logistics Co',   NULL,     NULL,        2, 1005, NULL,         '2015-09-14', 'KW', '102', 'Palm Square',  '2026-03-05'),
  (100108, 'Quartz Meadow Foods LLC',     NULL,     NULL,        2, 1005, NULL,         '2022-01-20', 'AE', '102', 'Palm Square',  '2026-06-24');

-- 12 accounts. Position id 500008 exists under position types 1 and 2; position id 500010 under sub ids 0 and 1.
-- Account status: 8 Active (2), 2 Inactive (7), 2 Onhold (1). Business status: 9 Active (11), 2 Inactive (8), 1 Dormant (6).
INSERT INTO edl.account_view
  (acnt_pos_type_val, acnt_pos_id, acnt_sub_id, account_ref, account_name, party_id, party_name, account_currency,
   account_status_val, account_status_code, business_status_val, business_status_code, product_type_val, product_type_code,
   account_product, branch_code, branch_name, account_open_date) VALUES
  (1, 500001, 0, '0011000101', 'Amira Zalvane',               100101, 'Amira Zalvane',               'KWD', 2, 1001, 11, 1002,  34, 1003, 'Savings Account IND',       '101', 'Harbour Road', '2021-03-14'),
  (1, 500002, 0, '0011000102', 'Amira Zalvane',               100101, 'Amira Zalvane',               'USD', 2, 1001, 11, 1002,  34, 1003, 'Savings Account IND',       '101', 'Harbour Road', '2022-09-01'),
  (1, 500003, 0, '0011000103', 'Amira Zalvane',               100101, 'Amira Zalvane',               'KWD', 7, 1001,  8, 1002, 221, 1003, 'Term Deposit 12 Months',    '101', 'Harbour Road', '2019-06-20'),
  (1, 500004, 0, '0011000201', 'Tobias Wrenfeld',             100102, 'Tobias Wrenfeld',             'KWD', 2, 1001, 11, 1002,  34, 1003, 'Savings Account IND',       '101', 'Harbour Road', '2023-01-10'),
  (1, 500005, 0, '0011000202', 'Tobias Wrenfeld',             100102, 'Tobias Wrenfeld',             'KWD', 1, 1001, 11, 1002,  34, 1003, 'Savings Account IND',       '101', 'Harbour Road', '2026-02-03'),
  (1, 500006, 0, '0011000301', 'Noor Kestrel',                100103, 'Noor Kestrel',                'KWD', 2, 1001,  6, 1002,  34, 1003, 'Savings Account IND',       '102', 'Palm Square',  '2018-11-05'),
  (1, 500007, 0, '0011000401', 'Dalia Marrowick',             100104, 'Dalia Marrowick',             'USD', 2, 1001, 11, 1002, 221, 1003, 'Term Deposit 12 Months',    '102', 'Palm Square',  '2026-05-18'),
  (1, 500008, 0, '0012000601', 'Bluefin Harbour Trading WLL', 100106, 'Bluefin Harbour Trading WLL', 'KWD', 2, 1001, 11, 1002,  34, 1003, 'Current Account Corporate', '101', 'Harbour Road', '2020-07-07'),
  (2, 500008, 0, '0012000602', 'Bluefin Harbour Trading WLL', 100106, 'Bluefin Harbour Trading WLL', 'USD', 2, 1001, 11, 1002,  34, 1003, 'Current Account Corporate', '101', 'Harbour Road', '2024-04-22'),
  (1, 500010, 0, '0012000701', 'Saffron Gate Logistics Co',   100107, 'Saffron Gate Logistics Co',   'KWD', 2, 1001, 11, 1002,  34, 1003, 'Current Account Corporate', '102', 'Palm Square',  '2026-03-09'),
  (1, 500010, 1, '0012000702', 'Saffron Gate Logistics Co',   100107, 'Saffron Gate Logistics Co',   'USD', 7, 1001,  8, 1002,  34, 1003, 'Current Account Corporate', '102', 'Palm Square',  '2026-03-09'),
  (1, 500012, 0, '0012000801', 'Quartz Meadow Foods LLC',     100108, 'Quartz Meadow Foods LLC',     'KWD', 1, 1001, 11, 1002,  34, 1003, 'Current Account Corporate', '102', 'Palm Square',  '2026-06-25');

-- One balance row for each account.
INSERT INTO edl.account_balances_view
  (acnt_pos_type_val, acnt_pos_id, account_sub_id, party_id, account_ref, party_name, currency, total_balance,
   blocked_amount, available_balance, balance_date, branch_code) VALUES
  (1, 500001, 0, 100101, '0011000101', 'Amira Zalvane', 'KWD',                4250.750,    0.000,   4250.750, '2026-11-27', '101'),
  (1, 500002, 0, 100101, '0011000102', 'Amira Zalvane', 'USD',               18300.00,   300.00,  18000.00,  '2026-11-27', '101'),
  (1, 500003, 0, 100101, '0011000103', 'Amira Zalvane', 'KWD',               25000.000,    0.000,  25000.000, '2026-11-27', '101'),
  (1, 500004, 0, 100102, '0011000201', 'Tobias Wrenfeld', 'KWD',               915.200,    0.000,    915.200, '2026-11-27', '101'),
  (1, 500005, 0, 100102, '0011000202', 'Tobias Wrenfeld', 'KWD',                50.000,   50.000,      0.000, '2026-11-27', '101'),
  (1, 500006, 0, 100103, '0011000301', 'Noor Kestrel', 'KWD',                  132.455,    0.000,    132.455, '2026-11-27', '102'),
  (1, 500007, 0, 100104, '0011000401', 'Dalia Marrowick', 'USD',             40000.00,     0.00,  40000.00,  '2026-11-27', '102'),
  (1, 500008, 0, 100106, '0012000601', 'Bluefin Harbour Trading WLL', 'KWD', 76120.300, 1500.000,  74620.300, '2026-11-27', '101'),
  (2, 500008, 0, 100106, '0012000602', 'Bluefin Harbour Trading WLL', 'USD',  9875.40,     0.00,   9875.40,  '2026-11-27', '101'),
  (1, 500010, 0, 100107, '0012000701', 'Saffron Gate Logistics Co', 'KWD',   12040.000,    0.000,  12040.000, '2026-11-27', '102'),
  (1, 500010, 1, 100107, '0012000702', 'Saffron Gate Logistics Co', 'USD',     610.00,     0.00,    610.00,  '2026-11-27', '102'),
  (1, 500012, 0, 100108, '0012000801', 'Quartz Meadow Foods LLC', 'KWD',      3000.000, 3000.000,      0.000, '2026-11-27', '102');

-- Account addresses, including both accounts of position id 500008 and both of position id 500010.
INSERT INTO edl.account_address_view
  (acnt_pos_type_val, acnt_pos_id, acnt_sub_id, party_id, account_ref, address_type_val, address_type_code, effective_from,
   address_line_1, city, country, pin_code, mobile, email_primary, correspondence_address) VALUES
  (1, 500001, 0, 100101, '0011000101',   7, 1006, '2021-03-14', 'PO Box 4410',                   'Salmiya',     'KW', '22044', '+965 5550 0101', 'amira.zalvane@example.test',  'yes'),
  (1, 500001, 0, 100101, '0011000101', 101, 1006, '2021-03-14', 'Villa 12, Tern Street',         'Salmiya',     'KW', '22044', '+965 5550 0101', 'amira.zalvane@example.test',  'no'),
  (1, 500004, 0, 100102, '0011000201', 101, 1006, '2023-01-10', 'Flat 8, Lantern Court',         'Hawalli',     'KW', '32008', '+965 5550 0102', 'tobias.wrenfeld@example.test', 'yes'),
  (1, 500008, 0, 100106, '0012000601',   1, 1006, '2020-07-07', 'Unit 3, Quay 9 Warehouses',     'Kuwait City', 'KW', '13009', '+965 5550 0106', 'accounts@bluefin-harbour.example.test', 'yes'),
  (2, 500008, 0, 100106, '0012000602',   7, 1006, '2024-04-22', 'PO Box 9006',                   'Kuwait City', 'KW', '13009', '+965 5550 0106', 'treasury@bluefin-harbour.example.test', 'yes'),
  (1, 500010, 0, 100107, '0012000701',   1, 1006, '2026-03-09', 'Depot 21, Saffron Gate Road',   'Hawalli',     'KW', '32021', '+965 5550 0107', 'finance@saffron-gate.example.test', 'yes'),
  (1, 500010, 1, 100107, '0012000702',   1, 1006, '2026-03-09', 'Depot 21, Saffron Gate Road',   'Hawalli',     'KW', '32021', '+965 5550 0107', 'finance@saffron-gate.example.test', 'yes');

-- Customer addresses: every party has one, 100101 has two (a join to PARTY_VIEW repeats that party).
INSERT INTO edl.address_details_view
  (party_id, vld_frm, adrs_type_val, adrs_type_code, frst_ln_of_adrs, city, country, pin_code, email_id, correspondance) VALUES
  (100101, '2019-06-18', 101, 1007, 'Villa 12, Tern Street',       'Salmiya',     'KW', '22044', 'amira.zalvane@example.test',   'yes'),
  (100101, '2021-03-14',   7, 1007, 'PO Box 4410',                 'Salmiya',     'KW', '22044', 'amira.zalvane@example.test',   'no'),
  (100102, '2023-01-09', 101, 1007, 'Flat 8, Lantern Court',       'Hawalli',     'KW', '32008', 'tobias.wrenfeld@example.test', 'yes'),
  (100103, '2018-11-02',   2, 1007, 'House 5, Kestrel Lane',       'Jahra',       'KW', '01005', 'noor.kestrel@example.test',    'yes'),
  (100104, '2026-05-15', 101, 1007, 'Flat 2, Marrow Building',     'Salmiya',     'KW', '22017', 'dalia.marrowick@example.test', 'yes'),
  (100105, '2025-08-21', 101, 1007, 'Flat 31, Pennant Tower',      'Kuwait City', 'KW', '13031', 'hugo.pennarth@example.test',   'yes'),
  (100106, '2020-07-06',   1, 1007, 'Unit 3, Quay 9 Warehouses',   'Kuwait City', 'KW', '13009', 'accounts@bluefin-harbour.example.test', 'yes'),
  (100107, '2026-03-05',   1, 1007, 'Depot 21, Saffron Gate Road', 'Hawalli',     'KW', '32021', 'finance@saffron-gate.example.test',     'yes'),
  (100108, '2026-06-24',   1, 1007, 'Plot 77, Meadow Estate',      'Jahra',       'KW', '01077', 'office@quartz-meadow.example.test',     'yes');

-- Identification documents: a passport for each individual, a commercial registration for each company.
INSERT INTO edl.identification_details_view
  (party_id, party_iden_id, identifier_typ_val, identifier_typ_code, identifier_value, issue_date, valid_till, issue_cntry, primary_flag) VALUES
  (100101, 1, 21, 1008, 'PX0010101', '2022-01-15', '2032-01-14', 'KW', 'Yes'),
  (100102, 1, 21, 1008, 'PX0010202', '2020-05-02', '2030-05-01', 'GB', 'Yes'),
  (100103, 1, 21, 1008, 'PX0010303', '2017-09-20', '2027-09-19', 'KW', 'Yes'),
  (100104, 1, 21, 1008, 'PX0010404', '2024-03-11', '2034-03-10', 'JO', 'Yes'),
  (100105, 1, 21, 1008, 'PX0010505', '2021-11-30', '2031-11-29', 'FR', 'Yes'),
  (100106, 1, 75, 1008, 'CR-600106', '2011-03-01', '2027-02-28', 'KW', 'Yes'),
  (100107, 1, 75, 1008, 'CR-600107', '2015-09-14', '2027-09-13', 'KW', 'Yes'),
  (100108, 1, 75, 1008, 'CR-600108', '2022-01-20', '2028-01-19', 'AE', 'Yes');

-- Nominees: account 0011000101 has two, accounts 0011000201 and 0011000301 one each.
INSERT INTO edl.nominee_view
  (rltn_id, acnt_pos_id, acnt_sub_id, nmn_grdn_id, account_type_val, acnt_pos_type_val, account_ref, party_id, customer_name,
   nominee_name, percent, nominee_relationship_type_val, nominee_relationship_type_code, date_of_birth, nominee_country) VALUES
  (9001, 500001, 0, 1, 1, 1, '0011000101', 100101, 'Amira Zalvane',   'Idris Zalvane',  60, 1, 1009, '1982-08-05', 'KW'),
  (9002, 500001, 0, 2, 1, 1, '0011000101', 100101, 'Amira Zalvane',   'Selma Zalvane',  40, 2, 1009, '2012-04-23', 'KW'),
  (9003, 500004, 0, 1, 1, 1, '0011000201', 100102, 'Tobias Wrenfeld', 'Edith Wrenfeld', 100, 3, 1009, '1961-01-17', 'GB'),
  (9004, 500006, 0, 1, 1, 1, '0011000301', 100103, 'Noor Kestrel',    'Basil Kestrel',  100, 1, 1009, '1973-03-09', 'KW');
