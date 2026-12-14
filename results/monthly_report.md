# Monthly report

Written by `fraud_drift.report` from the queries in `sql/`.

## Applications, frauds and fraud rate in each month

| month | applications | frauds | fraud_pct |
| --- | --- | --- | --- |
| 0 | 132440 | 1500 | 1.13 |
| 1 | 127620 | 1198 | 0.94 |
| 2 | 136979 | 1198 | 0.87 |
| 3 | 150936 | 1392 | 0.92 |
| 4 | 127691 | 1452 | 1.14 |
| 5 | 119323 | 1411 | 1.18 |
| 6 | 108168 | 1450 | 1.34 |
| 7 | 96843 | 1428 | 1.47 |

Query: `01_volume`

## Share of applications without bank_months_count (coded -1)

| month | missing_pct |
| --- | --- |
| 0 | 13.39 |
| 1 | 28.34 |
| 2 | 31.98 |
| 3 | 25.96 |
| 4 | 27.72 |
| 5 | 22.85 |
| 6 | 24.45 |
| 7 | 28.54 |

Query: `02_missing_bank_history`

## Alerts raised and frauds missed, months 5 to 7

| month | alerts | missed_frauds |
| --- | --- | --- |
| 5 | 6653 | 653 |
| 6 | 7862 | 613 |
| 7 | 5768 | 605 |

Query: `03_alerts`

## Share of frauds caught and share of honest customers blocked

| month | recall_pct | fpr_pct |
| --- | --- | --- |
| 5 | 53.72 | 5.00 |
| 6 | 57.72 | 6.58 |
| 7 | 57.63 | 5.18 |

Query: `04_recall_and_fpr`

## Fraud rate and its change from the month before, in percentage points

| month | fraud_pct | change |
| --- | --- | --- |
| 0 | 1.13 |  |
| 1 | 0.94 | -0.19 |
| 2 | 0.87 | -0.06 |
| 3 | 0.92 | 0.05 |
| 4 | 1.14 | 0.21 |
| 5 | 1.18 | 0.05 |
| 6 | 1.34 | 0.16 |
| 7 | 1.47 | 0.13 |

Query: `05_fraud_rate_change`

## Payment type with the highest fraud rate, among those with at least 1000 applications

| month | payment_type | fraud_pct |
| --- | --- | --- |
| 0 | AC | 1.92 |
| 1 | AC | 1.50 |
| 2 | AC | 1.13 |
| 3 | AC | 1.54 |
| 4 | AC | 1.79 |
| 5 | AC | 1.95 |
| 6 | AC | 2.13 |
| 7 | AC | 1.90 |

Query: `06_riskiest_payment_type`
