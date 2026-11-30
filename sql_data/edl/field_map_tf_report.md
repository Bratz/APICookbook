# Field map for the trade finance views: bank guarantees, export letters of credit and export collection bills (draft, 2026-11-30)

The full map is `field_map_tf.json`; `fm_loans.py` writes both files from the drafts in `map_tf/`. No row is loaded from this map yet.

A model drafted it from one real answer of each operation, for one demo customer and one loan that was paid out. Nobody who knows the bank has reviewed it.

| View | One row is | Columns | sure | likely | guess | none | Seen with a value | Can it load |
|---|---|---|---|---|---|---|---|---|
| `AMENDED_BG_MARGIN_DETAILS_VIEW` | One margin line of a bank guarantee as changed by one amendment event. | 22 | 9 | 8 | 0 | 5 | 15 | no: The key column EVENT_LEG_ID has no source. The other columns are mapped from the modify margin answer and can load once an event leg id is found. |
| `BG_AMEND_DETAILS_VIEW` | One amendment of a bank guarantee. | 174 | 27 | 29 | 4 | 114 | 36 | no: The key column EVENT_LEG_ID has no source. No answer shows amendments or revised values, so only the current side of the guarantee could be mapped. |
| `BG_CLAIM_DETAILS_VIEW` | One claim on a bank guarantee. | 63 | 0 | 0 | 0 | 63 | 0 | no: No answer holds claims. The six answers give the guarantee, its margins and its events only. |
| `BG_CLAIM_INVOICE_DETAILS_VIEW` | One invoice of a claim on a bank guarantee. | 10 | 0 | 0 | 0 | 10 | 0 | no: No answer holds claim invoices. There is no invoice number, date or amount in any answer. |
| `BG_CLAIM_SETTLEMENT_DETAILS_VIEW` | One settlement of a claim on a bank guarantee. | 70 | 0 | 0 | 0 | 70 | 0 | no: No answer holds claim settlements. The key columns SETTLEMENT_POS_ID and SETTLEMENT_POS_TYP_VAL have no source. |
| `BG_DETAILS_VIEW` | One bank guarantee. | 169 | 41 | 39 | 9 | 80 | 52 | yes |
| `BG_DOCUMENT_DETAILS_VIEW` | One document of a bank guarantee. | 10 | 0 | 0 | 0 | 10 | 0 | no: No answer holds documents. The key column DOCUMENT_ID has no source. |
| `EDC_BILL_AMENDMENT_DETAILS_VIEW` | One amendment of an export collection bill. | 45 | 7 | 20 | 2 | 16 | 11 | yes |
| `EDC_BILL_DOCUMENT_DETAILS_VIEW` | One document sent with an export collection bill. | 11 | 8 | 1 | 1 | 1 | 9 | yes |
| `EDC_BILL_DRAFT_DETAILS_VIEW` | One draft of an export collection bill. | 26 | 11 | 6 | 3 | 6 | 14 | yes |
| `EDC_BILL_INVOICE_DETAILS_VIEW` | One invoice of an export collection bill. | 10 | 8 | 1 | 0 | 1 | 9 | yes |
| `EDC_BILL_LODGEMENT_DETAILS_VIEW` | One export collection bill as lodged, for one event leg. | 56 | 23 | 19 | 3 | 11 | 31 | yes |
| `EDC_BILL_PARTY_DETAILS_VIEW` | One set of banks (drawee bank, our correspondent, intermediary) of an export collection bill. | 25 | 10 | 8 | 0 | 7 | 10 | yes |
| `EDC_BILL_PAYMENT_CREDIT_DETAILS_VIEW` | One credit line (settlement account) of a payment on an export collection bill. | 23 | 4 | 10 | 5 | 4 | 15 | yes |
| `EDC_BILL_PAYMENT_DETAILS_VIEW` | One payment registered on an export collection bill. | 56 | 18 | 21 | 2 | 15 | 26 | yes |
| `EDC_BILL_SHIPMENT_DETAILS_VIEW` | One shipment record (goods, ports, insurance) of an export collection bill. | 41 | 8 | 24 | 4 | 5 | 9 | yes |
| `EDC_BILL_SHIPMENT_DOC_VIEW` | One shipping document of an export collection bill. | 12 | 8 | 2 | 0 | 2 | 10 | yes |
| `EDC_LIABILITY_INFO_VIEW` | One liability movement of an export collection bill. | 19 | 0 | 0 | 0 | 19 | 0 | no: No probed answer lists liability movements. The events answer has the bill and its amount, but no sequence number, no credit or debit flag and no movement amount. |
| `ELC_AMED_DETAILS_VIEW` | One amendment of an export letter of credit. | 104 | 0 | 0 | 0 | 104 | 0 | no: The bank has no amendment. The one item of ELCA is the letter itself: its amendment number, amendment date, event leg id and amendment references are all empty. The elcAmend block of ELCR is empty too. |
| `ELC_AMED_DOCUMENT_DETAILS_VIEW` | One document of an amendment of an export letter of credit. | 9 | 0 | 0 | 0 | 9 | 0 | no: The bank has no amendment and no answer has a document list of an amendment. The ELCD documents belong to the letter and have no event leg id. |
| `ELC_AMED_DRAFT_DETAILS_VIEW` | One draft block of an amendment of an export letter of credit. | 21 | 0 | 0 | 0 | 21 | 0 | no: The bank has no amendment. The elcDraftDetailsAmend block of ELCF has only the keys of the letter, typOfLc and modeOfTrans. Its event leg id and all draft fields are empty, so a load would make 49 empty rows. |
| `ELC_AMED_SHIPMENT_DETAILS_VIEW` | One shipment block of an amendment of an export letter of credit. | 26 | 0 | 0 | 0 | 26 | 0 | no: The bank has no amendment. The elcShipmentDetailsAmend block of ELCS has real values and event leg id 1, but they are a copy of the shipment of the letter itself, so a load would make 49 false amendment rows. |
| `ELC_BILL_AMEND_DETAILS_VIEW` | One amendment of one bill. | 36 | 4 | 7 | 1 | 24 | 7 | yes |
| `ELC_BILL_AMEND_DOC_DETAILS_VIEW` | One document of one bill amendment. | 12 | 0 | 0 | 0 | 12 | 0 | no: No answer was fetched for the documents of a bill amendment. No field in answers.json can fill this view. |
| `ELC_BILL_DOCUMENT_DETAILS_VIEW` | One document presented with one bill. | 12 | 7 | 4 | 0 | 1 | 11 | yes |
| `ELC_BILL_DRAFT_DETAILS_VIEW` | One draft of one bill. | 24 | 11 | 9 | 2 | 2 | 16 | yes |
| `ELC_BILL_INVOICE_DETAILS_VIEW` | One invoice of one bill. | 11 | 7 | 3 | 0 | 1 | 10 | yes |
| `ELC_BILL_LODGMENT_DETAILS_VIEW` | One bill drawn under an export letter of credit. | 67 | 24 | 14 | 8 | 21 | 41 | yes |
| `ELC_BILL_PARTY_DETAILS_VIEW` | One set of parties (banks) of one bill. | 21 | 5 | 10 | 3 | 3 | 10 | yes |
| `ELC_BILL_PAYMENT_CREDIT_DETAILS_VIEW` | One credit line (settlement leg) of one bill payment. | 27 | 0 | 0 | 0 | 27 | 0 | no: The credit lines are part of the details of one payment, and that call was refused. The payment list has one row for each payment and no credit lines, so PAY_SEQUENCY_ID and the settlement columns have no source. |
| `ELC_BILL_PAYMENT_DETAILS_VIEW` | One payment of one bill. | 45 | 9 | 6 | 1 | 29 | 14 | yes |
| `ELC_BILL_SHIPMENT_DETAILS_VIEW` | One shipment of one bill, with its shipping document. | 44 | 6 | 24 | 10 | 4 | 16 | yes |
| `ELC_DETAILS_VIEW` | One export letter of credit. | 111 | 37 | 49 | 6 | 19 | 49 | yes |
| `ELC_DOCUMENT_DETAILS_VIEW` | One document asked for by an export letter of credit. | 10 | 7 | 3 | 0 | 0 | 10 | yes |
| `ELC_LIABILITY_INFO_VIEW` | One liability movement of an export letter of credit. | 20 | 0 | 0 | 0 | 20 | 0 | no: No answer holds liability movements. The events list ELCE is the nearest, but it has no debit or credit flag, no movement amount, no bill position and no sequence number. |
| `ELC_SHIPMENT_DETAILS_VIEW` | One shipment block of an export letter of credit. | 29 | 8 | 15 | 5 | 1 | 10 | yes |
| `TF_BG_APPLICANT_DETAILS_VIEW` | One applicant of a bank guarantee. | 12 | 6 | 3 | 0 | 3 | 9 | yes |
| `TF_BG_HISOTRY_VIEW` | One event in the history of a bank guarantee. | 16 | 2 | 9 | 1 | 4 | 11 | yes |
| `TF_BG_LIABILITY_INFO_VIEW` | One liability movement of a bank guarantee. | 21 | 0 | 0 | 0 | 21 | 0 | no: No answer holds liability movements. There is no sequence number, event leg id or credit and debit flag in any answer. |
| `TF_MARGIN_DETAILS_VIEW` | One margin line of a bank guarantee. | 17 | 9 | 8 | 0 | 0 | 14 | yes |
| `TF_NOTES_MEMO_VIEW` | One note or memo on a bank guarantee. | 15 | 0 | 0 | 0 | 15 | 0 | no: No answer holds notes and memos. BGB has one free text field called notes, empty in the sample, with no id, title or dates. |

## Calls

- `TFET6015FetchBGList_POSTUsingGET` (`/tradeFinance/bankGuarantee/issue/list`): 5 in all (87 guarantees)
- `TFET5472GetModifiedBGBasicDtls_POSTUsingGET` (`/tradeFinance/bankGuarantee/modify/{bgReferenceExternal}/bgBasicDetails`): 1 for each guarantee
- `TFET6043FetchBGMrgnDtls_POSTUsingGET` (`/tradeFinance/bankGuarantee/issue/{bgReferenceExternal}/marginDetails`): 1 for each guarantee
- `TFET5472GetModifiedBGMarginDtls_POSTUsingGET` (`/tradeFinance/bankGuarantee/modify/{bgReferenceExternal}/bgMarginDetails`): 1 for each guarantee
- `TFET4874FetchAllBGEvents_POSTUsingGET` (`/tradeFinance/bankGuarantee/{bgReferenceExternal}/bgEventsList`): 1 for each guarantee
- `TFET5472FetchMarginHistory_POSTUsingGET` (`/tradeFinance/bankGuarantee/{bgReferenceExternal}/marginHistory`): 1 for each guarantee
- `ELCET7017FetchELCList_POSTUsingGET` (`/tradeFinance/exportLetterOfCredit/registration/list`): 3 in all (49 letters of credit)
- `ELCET7013GetELCDtls_POSTUsingGET` (`/tradeFinance/exportLetterOfCredit/registration/{elcAdvisingReference}`): 1 for each letter of credit
- `ELCET7202FetchDocDtls_POSTUsingGET` (`/tradeFinance/exportLetterOfCredit/documentDetails/{elcAdvisingReference}`): 1 for each letter of credit
- `ELCET7402GetShpmntDtls_POSTUsingGET` (`/tradeFinance/exportLetterOfCredit/shipmentDetails/{elcAdvisingReference}`): 1 for each letter of credit
- `ELCET7502GetDraftDtls_POSTUsingGET` (`/tradeFinance/exportLetterOfCredit/draftDetails/{elcAdvisingreference}`): 1 for each letter of credit
- `ELCET7026GetELCClsDtls_POSTUsingGET` (`/tradeFinance/exportLetterOfCredit/closure/{elcAdvisingReference}`): 1 for each letter of credit
- `ELCET7014FetchELCDtls_POSTUsingGET` (`/tradeFinance/exportLetterOfCredit/amendment/detailedList`): 1 for each letter of credit
- `TFCETFetchTFEventsList_POSTUsingGET` (`/tradeFinance/{externalReference}/events`): 1 for each letter of credit
- `ELCET2021FetchBillList_POSTUsingGET` (`/tradeFinance/exportLetterOfCredit/bills/list`): 1 in all (12 bills)
- `ELCET2011GetBLDtls_POSTUsingGET` (`/tradeFinance/exportLetterOfCredit/bills/view`): 1 for each bill
- `ELCET2302FetchBLDocDtls_POSTUsingGET` (`/tradeFinance/exportLetterOfCredit/bills/documentList`): 1 for each bill
- `ELCET2202GetBLDraftDtls_POSTUsingGET` (`/tradeFinance/exportLetterOfCredit/bills/draftView`): 1 for each bill
- `ELCET2102GetBLPrtyDtls_POSTUsingGET` (`/tradeFinance/exportLetterOfCredit/bills/partyView`): 1 for each bill
- `ELCET2402GetBLShpmntDtls_POSTUsingGET` (`/tradeFinance/exportLetterOfCredit/bills/shipmentView`): 1 for each bill
- `ELCET2016FtchBLDscrpncy_POSTUsingGET` (`/tradeFinance/exportLetterOfCredit/bills/discrepancyList`): 1 for each bill
- `ELCET2012FetchBLDtls_POSTUsingGET` (`/tradeFinance/exportLetterOfCredit/bills/search`): 1 for each bill
- `ELCET4002FetchAmndList_POSTUsingGET` (`/tradeFinance/exportLetterOfCredit/bills/amendment/list`): 1 in all (8 amendments)
- `ELCET3028FetchBLPayList_POSTUsingGET` (`/tradeFinance/exportLetterOfCredit/billPayment/list`): 1 in all (8 payments)
- `EDCET1021FetchDCList_POSTUsingGET` (`/tradeFinance/exportCollectionBills/list`): 2 in all (39 bills)
- `EDCET1012FetchDCDtls_POSTUsingGET` (`/tradeFinance/exportCollectionBills/search`): 1 for each bill
- `EDCET1011GetDCDtls_POSTUsingGET` (`/tradeFinance/exportCollectionBills/view`): 1 for each bill
- `EDCET1011GetEDCDtls_POSTUsingGET` (`/tradeFinance/exportCollectionBills/{billTransactionId}/{eventLegId}`): 1 for each bill
- `EDCET1302FetchDCDocDtls_POSTUsingGET` (`/tradeFinance/exportCollectionBills/documentList`): 1 for each bill
- `EDCET1202GetDCDraftDtls_POSTUsingGET` (`/tradeFinance/exportCollectionBills/draftView`): 1 for each bill
- `EDCET1102GetDCPrtyDtls_POSTUsingGET` (`/tradeFinance/exportCollectionBills/partyView`): 1 for each bill
- `EDCET1402GetDCShpmntDtls_POSTUsingGET` (`/tradeFinance/exportCollectionBills/shipmentView`): 1 for each bill
- `EDCET4002FetchAmndList_POSTUsingGET` (`/tradeFinance/exportCollectionBills/amendment/list`): 2 in all (24 amendments)
- `TFCETFetchTFEventsList_POSTUsingGET` (`/tradeFinance/{externalReference}/events`): 1 for each bill
- `EDCET3028FetchBLPayList_POSTUsingGET` (`/tradeFinance/exportCollectionBills/payments/list`): 1 in all (8 payments)
- `EDCET3011GetBLPayDtls_POSTUsingGET` (`/tradeFinance/exportCollectionBills/payments/view`): 1 for each payment

## The owner's answers (2026-11-30)

- Key columns with no API field get a number made by the load job: the sequence id of the guarantee history and of the payment credit lines.
- A bill payment under a letter of credit: the key is the payment's own id with its type (1115), not the parent letter.
- The two amendment lists (bills of letters of credit, collection bills): only the rows of our entity are loaded. They may be plain bills and not real amendments.
- Only deals of our entity (GPRDTTSTOU) are loaded. The lists hold deals of other entities too.
- The guarantee history is loaded from the event list of a guarantee.

## Questions still open (most ask if a column with no source may stay empty)

### `AMENDED_BG_MARGIN_DETAILS_VIEW`

- No margin answer gives an event leg id. Which call gives the margin lines of one amendment event?
- BGMM is the modify screen and shows the same lines as BGM. Does it hold amended margins, or only the current ones?
- The margin history (BGH) has a version number (12) and a date of modification. Would the history be the better source for this view?
- What fills CLIENT_RATE and DEBIT_ACCOUNT_REFERENCE?

### `BG_AMEND_DETAILS_VIEW`

- No answer gives an event leg id, an amendment number or an amendment date. Which call lists the amendments of a guarantee?
- BGB is the modify screen of the guarantee. It shows the guarantee as it is now, with no revised values. Is that the right answer for this view at all?
- BGB has subTransactionId 10027 and subTransactionType 1312. Is that the event leg id? The liability view has both an event leg and a sub transaction, so it was not used.
- Were any of the 87 demo guarantees amended?

### `BG_CLAIM_DETAILS_VIEW`

- Which call lists the claims of a guarantee?
- Does the demo bank have any claim on its 87 guarantees?

### `BG_CLAIM_INVOICE_DETAILS_VIEW`

- Which call gives the invoices of a claim?

### `BG_CLAIM_SETTLEMENT_DETAILS_VIEW`

- Which call lists the claim settlements of a guarantee?
- SETTLEMENT_CURRENCY is a Decimal column. Should it be text?

### `BG_DETAILS_VIEW`

- BG_CURRENCY is a Decimal column but the bank sends text (USD). CONTRACT_ID is Decimal too and the bank sends the text bank guarantee. Both are left out. Should the column types change?
- Is the guarantee reference the external reference (0000000270010007) or the internal one (00000000000270010007)?
- The view has two sets of closure columns (CNCL_CLS_RVL_FLG and CANCEL_CANCEL_CLOSURE, and the dates). Only the first set is filled. Should both get the same value?
- No field gives the claim expiry date, the outstanding amount or the original amount. Is there another call for them?

### `BG_DOCUMENT_DETAILS_VIEW`

- Which call lists the documents of a guarantee?

### `EDC_BILL_AMENDMENT_DETAILS_VIEW`

- The first row has amendment number 0 and every amendment field is empty. Are the 24 rows real amendments or bills that can be amended?
- The answer has one event leg id. Does it fill AMD_EVENT_LEG_ID (the key) or EVENT_LEG_ID?
- The list holds rows of other entities (GBANKMODEL). Load all entities or only GPRDTTSTOU?
- Amounts, exchange rate, remarks and the SWIFT texts (72, 74) are not in the list. Is there an amendment view call that we should probe?

### `EDC_BILL_DOCUMENT_DETAILS_VIEW`

- DOCUMENT_NAME gets a code (2) and the text is in DOCUMENT_DESCRIPTION (Bill of Lading). Is that what you want?
- Is Document Submitted the same as the field Document Received?

### `EDC_BILL_DRAFT_DETAILS_VIEW`

- DRAFT_DRAWN_ON is a DateTime column but the field draftOn holds a code (1). Should it stay empty?
- Is TENOR_TYPE_OR_DRAFT_AT42C_VAL the tenor type (1) or the field draftAt (no value)?
- Are the mixed payment dates the due dates (dueDateSight, dueDateUsance) or the fields mxdPaySight and mxdPayUsnce?
- BANK_ID has no field in the draft answer. Should it come from the party answer?

### `EDC_BILL_INVOICE_DETAILS_VIEW`

- Is the proforma invoice number the same as the invoice number (112345)?

### `EDC_BILL_LODGEMENT_DETAILS_VIEW`

- CSTMR_DRAWEE_COUNTRY has the label Drawee Country. Is it the drawer country (US) or the drawee country (KW)?
- BL_CURRENCY is a Decimal column but the bank sends text (USD). Should it stay empty?
- START_DATE and END_DATE have no field in the view answer. What do they mean for a bill?
- Two fields exist for accepted amount (acptdAmount, amountAccepted) and for maturity date (maturtyDate, maturityDate). Which ones does the bank fill?

### `EDC_BILL_PARTY_DETAILS_VIEW`

- The answer has six communication mode fields (commMode, commMode1 to commMode5), all empty. Which one belongs to the drawee bank, the correspondent bank and the intermediary bank?
- INTERMEDIARY_BANK_ADDRESS is one column but the answer has three lines. Take line 1 only or join the three?

### `EDC_BILL_PAYMENT_CREDIT_DETAILS_VIEW`

- A credit line has no sequence id. Is a row number made by the load job fine for PAY_SEQUENCE_ID? It can change if the bank changes the order.
- PAY_CURRENCY is a Decimal column but the bank sends text (USD). Should it stay empty?
- Is the account type the field typeOfAccount or settelmentAccountType?
- Which field is the amount to be adjusted: appropriateAmount or amountPaid?

### `EDC_BILL_PAYMENT_DETAILS_VIEW`

- The payment view answer has no entity and no event leg id. Is it right to take the entity from the payment list, and to leave EVENT_LEG_ID empty?
- The view has STATUS and PAYMENT_STATUS_VAL but each answer has one status field. Which is which?
- PAYMENT_AMOUNT and AMOUNT32B have no clear field. Are they the net amount payable (1002.0) or the total amount captured (1002.0)?
- DEAL_TYPE and DEAL_REFERENCE_NUMBER exist only on the credit lines of a payment. Should the payment row take them from the first credit line?

### `EDC_BILL_SHIPMENT_DETAILS_VIEW`

- Only goods fields have values in the probed bill. Can you name a bill with ports and insurance filled, to check the other columns?
- The view has EXPIRY_DATE, INSURANCE_EXPIRY_DATE and LICENSE_EXPIRY_DATE. The answer has only an insurance expiry date and a license date. What is EXPIRY_DATE?
- Is INSURANCE_START_DATE or EFFECTIVE_DATE_OF_COMMENCEMENT_OF_COVER the field Insurance Date?
- Is the field intercoms the incoterm code?

### `EDC_BILL_SHIPMENT_DOC_VIEW`

- The key column is named EDC_PAY_TRANSACTION_TYPE_VAL but the answer gives the bill type (1117), not the payment type (1118). Is 1117 right here?
- Is the shipping document mode the same as the shipment document type (2)?

### `EDC_LIABILITY_INFO_VIEW`

- Which API call gives the liability movements of a bill (sequence number, credit or debit flag, movement amount)?
- Is the events answer (EDCE) meant to be the source? It has no sequence number and no movement fields.

### `ELC_AMED_DETAILS_VIEW`

- The demo bank has no amendment of a letter of credit. Can one be made in the demo bank so that we see a real answer?
- ELCA is named amendment detailed list, but it answers with the letter and no amendment data. Is that the right API for this view?

### `ELC_AMED_DOCUMENT_DETAILS_VIEW`

- The demo bank has no amendment of a letter of credit. Can one be made in the demo bank so that we see a real answer?
- Which API gives the documents of an amendment? None of the eight answers has them.

### `ELC_AMED_DRAFT_DETAILS_VIEW`

- The demo bank has no amendment of a letter of credit. Can one be made in the demo bank so that we see a real answer?
- The elcDraftDetailsAmend block comes back with the keys of the letter even with no amendment. Should such a row be loaded or skipped?

### `ELC_AMED_SHIPMENT_DETAILS_VIEW`

- The demo bank has no amendment of a letter of credit. Can one be made in the demo bank so that we see a real answer?
- The elcShipmentDetailsAmend block has event leg id 1 and the same values as the letter. Is leg 1 the first registration, and should it be skipped?
- If you do want these rows, all four key columns have a real source in that block. Say so and the map can be filled.

### `ELC_BILL_AMEND_DETAILS_VIEW`

- The amendment list says entity GBANKINDOU and a bill from 2023 (id 11). The 12 bills are in entity GPRDTTSTOU. Do these amendments belong to the loaded bills at all?
- Only the list exists, so the new values of an amendment (new amount, new dates, new ports) have no source. Is there a call for the details of one amendment?
- The list gives no id of the parent letter of credit. Should TRANSACTION_ID be looked up from the bill?

### `ELC_BILL_AMEND_DOC_DETAILS_VIEW`

- No answer was fetched for the documents of a bill amendment. Which call gives them?

### `ELC_BILL_DOCUMENT_DETAILS_VIEW`

- DOCUMENT_NAME: should it take the text (Airway Bill) or the code in docName (1)?
- The parent letter of credit id is empty in the document answer. Is it fine to take it from the bill view?

### `ELC_BILL_DRAFT_DETAILS_VIEW`

- The license fields are empty in the draft answer but filled in the bill view (number 1, date 20300607). Which answer should fill the license columns?
- TENOR_DAYS: is it the field tenor or the sight period? Both hold 1.
- Is BANK_NAME the name the draft is drawn on? No field gives BANK_ID.

### `ELC_BILL_INVOICE_DETAILS_VIEW`

- Is transactionSeqId (22) the invoice sequence id? It is the only id of an invoice in the answer.

### `ELC_BILL_LODGMENT_DETAILS_VIEW`

- BILL_STATUS_CODE has no value column in this view. Should the status number (13) go into it as it is?
- Two columns mean the presentation date (DATE_OF_PRESENTATION and PRESENTATION_DATE). Is it the bill date (20300406) or the negotiation date (20300607)?
- BILL_AMOUNT and EBL_AMOUNT have the same label. Do both take the bill amount, or is one the accepted amount?
- The bill has no branch field. Is the branch of the letter of credit (101) right for BRANCH_CODE in all bill views?

### `ELC_BILL_PARTY_DETAILS_VIEW`

- The party answer has no issuing bank. Is the applicant bank of the letter of credit (field 51a) the issuing bank, or should the three issuing bank columns stay empty?
- Address columns take line 1 only. Should lines 1 to 3 be joined?
- The fields named benBank hold the beneficiary (146020 SAI KRISH), not a bank. No column uses them. Is that right?

### `ELC_BILL_PAYMENT_CREDIT_DETAILS_VIEW`

- The credit lines of a payment come from the call for the details of one payment, which the bank refused. Can the bank open that call?

### `ELC_BILL_PAYMENT_DETAILS_VIEW`

- The key is TRANSACTION_ID and its type. Is that the payment (4, type 1115) or the parent letter of credit? The list gives no id of the letter of credit, only its reference (2030ILC0000046).
- The call for the details of one payment was refused. About 30 columns (banks, remitter, charges, shortfall) have no source. Can the bank open that call?
- Is the status in the payment list (1) the bill status or the payment status?

### `ELC_BILL_SHIPMENT_DETAILS_VIEW`

- The key is one row for each bill, but shipping documents come as a list. If a bill has two shipping documents, should the load take the first one only?
- LATEST_SHIPMENT_DATE: is it the field startDate (20300607)?
- The incoterm is 2 in the shipment answer and 1 in the bill view for the same bill. Which one is right?
- Port columns: should they take the port name or the port code?

### `ELC_DETAILS_VIEW`

- TYPE_OF_LC_VAL: the answer has typeOfLc with value 1 and typOfLc with value 2 for the same letter. Which one is the type of the letter?
- BENEFICIARY_COUNTRY is Integer and ELC_CRNCY_32B is Decimal in the view, but the bank sends the text US and USD. Are the view types wrong? Both columns are left out for now.
- LC_BALANCE: the details answer says 0.0 and the closure answer says 1200.0 for the same letter. Which one is the balance?
- The view has one tolerance column, the bank has a plus field and a minus field. Which one should fill it?

### `ELC_DOCUMENT_DETAILS_VIEW`

- DOCUMENT_SUBMITTED gets the value 1, a code. Do you want the code here, or the text such as Airway Bill?
- Is DOCUMENT_ID 43 unique in the whole entity, or only inside one letter?

### `ELC_LIABILITY_INFO_VIEW`

- Is there an API for the liability movements of a letter of credit? None of the eight answers has them.
- The view key is the letter only (entity, ELC pos type, ELC pos id). Is it really one row for each letter, or one row for each movement?
- If the events list ELCE is good enough, we can fill entity, reference, pos type 1113, pos id 24, currency and amount from it. Do you want that?

### `ELC_SHIPMENT_DETAILS_VIEW`

- The four place columns: do you want the port code field or the port name field? The demo bank sent no value for either.
- The answer has a field str1 with value 10008 and no description. Do you know what it is?
- LICENCE_EXPIRY_DATE: the bank has only a license date. Is that the expiry date?

### `TF_BG_APPLICANT_DETAILS_VIEW`

- The answer gives one applicant for each guarantee. Should the other applicant (otherApplicantId, empty in the sample) become a second row?
- No field gives the relation type. bankingRelation is empty and its meaning is not clear. What fills RELATION_TYP_VAL?
- Which code list explains identifier type 2148?

### `TF_BG_HISOTRY_VIEW`

- Is the event list (BGE) the right source for the history view? No other answer looks like a guarantee history.
- The view wants the old and the new approximate expiry date. No answer gives them. Is there a history call for them?
- The event has no id. Is a row number inside the guarantee good enough as SEQUENCE_ID? It can change when events are added.
- Should STATUS_VAL be the event status (6) or the guarantee status (12)?

### `TF_BG_LIABILITY_INFO_VIEW`

- Which call gives the liability movements of a guarantee?

### `TF_MARGIN_DETAILS_VIEW`

- BGM and BGMM give the same margin lines (same sequence 10036). BGM is used here and BGMM for the amended view. Is that the right way round?
- The view says margin type is from d_MarginTyp (AddsOnPrd, AddsOnCcy, FixedMargin). The API says d_TFBGMrgnTyp (Primary, Collateral). Which list is right?
- Is margin account type the same as the API margin security type (cash account or term deposit)?
- The view has no column for the margin amount in margin currency (2500.0). Is that meant?

### `TF_NOTES_MEMO_VIEW`

- Which call lists the notes and memos of a guarantee?

