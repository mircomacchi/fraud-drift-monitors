# Protocol

Written on 14 December 2026, before the experiment was run. Changes made later are listed at the end.

**Question.** Which failures of a fraud model do label-free monitors miss, and how many confirmed
frauds are needed to see them?

**Model.** Gradient boosting trained on months 0-4. The threshold gives a 5% false positive rate on
month 5. Both are then frozen. Months 6 and 7 are the test months. Three model seeds.

**Scenarios, applied to months 6 and 7 only.**

1. *Mimicry.* A share of the frauds (0, 25, 50, 75 or 100%) copies five features from a random honest
   application of the same month. All five values come from the same honest application. The five
   features are the most important ones for the model, ranked by permutation importance on month 5.
   Honest rows never change. Share 0 is the control. Five injection seeds.
2. *Broken field.* The most important numeric feature is missing in every row. This is the positive
   control: monitors should see it.

**Monitors.** Each compares a test month with month 5.

| Monitor | Needs labels | Reading |
|---|---|---|
| Feature PSI | no | largest PSI over all features |
| Score PSI | no | PSI of the model score |
| Alert rate | no | absolute change in the share of applications flagged |
| Domain classifier | no | cross-validated AUC for telling the two months apart |
| Alert precision | only for alerts | drop in the share of alerts that are frauds |
| Recall | yes | drop in the share of frauds flagged |

PSI uses ten quantile bins of the reference month plus one bin for missing values.

**Two alarm rules.**

- *Historical limit.* The largest reading between any two months of months 0-5 that are one or two
  months apart (nine pairs). Scores for months 0-4 come from five-fold cross-validation, so no row is
  scored by a model that saw it.
- *Conventional limit*, for PSI only: 0.25.

**What counts as missed.** Recall falls by more than 5 points against the control, and the monitor
does not raise an alarm, or it already raised the same alarm in the control.

**Confirmed frauds needed.** The number of labelled frauds for a one-sided test at 5% to detect the
recall drop with 80% power, taking the recall on the control as known.

## Changes after the run

The design, the scenarios and the alarm rules did not change. Two things were added after a review
of the first results:

- *PSI fix.* Features with few distinct values now get one bin per value. Before the fix, a rare value
  could share a bin with the next one. The experiment was run again and its results are identical.
- *Follow-up checks* (`followup.py`): one PSI limit per feature, and two monitors on high scores.
  I chose them when the results were already known, so they are exploratory.
