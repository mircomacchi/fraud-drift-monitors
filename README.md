# fraud-drift-monitors

**In this simulation, a bank fraud model loses more than half of its detection rate, and four common
drift monitors raise no new alarm.**

A bank often learns that an application was a fraud only after some time. Until then, it can only
watch the data: do the inputs, the scores or the number of alerts look different from before? This
project measures what those monitors miss.

![Frauds caught and monitor readings](results/monitors.png)

*Mean over 3 models and 5 simulations per model. When every fraud imitates an honest customer, recall
(the share of frauds caught) falls from 57% to 26% in month 6 and from 58% to 24% in month 7.*

## The experiment

I trained a model on months 0-4 and fixed its threshold on month 5, so that it blocks 5% of honest
customers. In months 6 and 7, I let a share of the frauds (25, 50, 75 or 100%) copy the model's five
most important features from a real honest application. I then checked which monitors raised an alarm.
The alarm limit of each monitor is the largest change seen between past months.

| Monitor | What it looks at | Needs fraud labels | Failures missed |
|---|---|---|---|
| Feature PSI | change in the distribution of each input | no | 120 of 120 |
| Score PSI | change in the distribution of the model score | no | 120 of 120 |
| Alert rate | share of applications flagged | no | 120 of 120 |
| Domain classifier | can a model tell the two months apart? | no | 120 of 120 |
| Recall | share of frauds caught | yes, all frauds | 48 of 120 |
| Alert precision | share of alerts that are frauds | yes, alerts only | 20 of 120 |

A failure is a test month in which recall falls by more than 5 points. A monitor misses it if it
raises no alarm, or if it was already in alarm before the failure. The 120 cases are 3 models, 5
simulations, 4 shares and 2 months. They use the same two months of data, so they are not 120
independent tests.

## What I learned

- **Tighter limits would not help these monitors.** Without any failure, the score distribution and
  the alert rate already differ from month 5. The simulated frauds get lower scores, which moves both
  readings back towards normal. The inputs barely change, because frauds are about 1.4% of the
  applications.
- **The monitors do work on another problem.** When one field stops arriving, feature PSI raises a new
  alarm in both months. Recall does not fall in that case, but the model blocks 8-9% of honest
  customers instead of 5-7%.
- **Labels help, but not at once.** If the normal recall were known, about 270 labelled frauds would
  show a fall of 7 to 8 points in month 6. In practice, recall already moved by up to 12 points between
  past months with no simulated failure. This is why the recall monitor misses every case with a 25%
  share.
- **Alert precision has a blind spot.** It also depends on the fraud rate, which is higher in month 7.
  There, it misses every case with a 25% share.

## Follow-up checks

I added these after a review of the first results, so they are exploratory.

- With a separate PSI limit for each feature, there is still no new alarm (40 months checked, one model).
- I tried two monitors that look only at high scores: the mean score of the alerts, and the number of
  scores above the 99% quantile of the reference month. Compared with month 5, both miss 120 of 120.
- If the failure starts in month 7 and the reference is a normal month 6, the mean alert score catches
  34 of 60 failures. With a stricter way to score the past months (leaving out one whole month at a
  time), it catches only 7 of 60. The signal exists, but the result depends on how the limit is set.

**What I would do:** follow alert precision as investigations close, and compare the mean alert score
with the month before. I would also follow a random sample of applications that were not flagged until
their outcome is known. This is slow and costly, but it is the only check here that can see the frauds
the model misses.

## Monthly report in SQL

Six DuckDB queries in [sql/](sql) produce the [monthly report](results/monthly_report.md): volumes,
missing data, alerts, recall, false positives, change in the fraud rate and riskiest payment type. The
tests compare each query with the same figures computed in pandas.

```text
Base.csv -> DuckDB -> model scores -> SQL queries -> monthly report
```

## Limits

- The data are synthetic, built from a real bank dataset. The failure is simulated too, and it assumes
  fraudsters who know which features matter. I do not know how often this happens.
- I chose a failure that changes only frauds. Monitors that watch all applications are weak against it
  by design. The experiment measures how weak.
- The alarm limits come from six past months. With another history, they would change.
- The alert rate monitor reacts to changes in both directions. Recall and precision react only to falls.

## Run it

```bash
uv sync
# download Base.csv from Kaggle into data/raw/ (see Data)
uv run python -m fraud_drift.baseline     # model and threshold
uv run python -m fraud_drift.experiment   # about 6 minutes on an Apple M4
uv run python -m fraud_drift.summary      # alarm table
uv run python -m fraud_drift.figure       # figure
uv run python -m fraud_drift.followup     # follow-up checks
uv run python -m fraud_drift.report       # monthly report from the SQL queries
uv run pytest
```

The rules in [PROTOCOL.md](PROTOCOL.md) were written before the experiment was run. Later changes are
listed at the end of that file.

## Data

[Bank Account Fraud](https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022),
Base table: one million synthetic bank account applications over eight months (Jesus et al., NeurIPS
2022). The licence does not allow commercial use, so the data are not in this repository.
