import numpy as np
import pandas as pd
import pytest

from fraud_drift import data, metrics


@pytest.fixture
def table():
    rng = np.random.default_rng(0)
    n = 800
    df = pd.DataFrame({c: rng.integers(-1, 5, n) for c in data.NEGATIVE_IS_MISSING})
    for c in data.CATEGORICAL:
        df[c] = rng.choice(["a", "b"], n)
    df["credit_risk_score"] = -50
    df["month"] = np.repeat(np.arange(8), n // 8)
    df["fraud_bool"] = rng.integers(0, 2, n)
    df["application_id"] = np.arange(n)
    return df


def test_clean_marks_missing_but_keeps_real_negatives(table):
    cleaned = data.clean(table)
    for col in data.NEGATIVE_IS_MISSING:
        assert cleaned[col].isna().sum() == (table[col] < 0).sum() > 0
    assert (cleaned["credit_risk_score"] == -50).all()


def test_split_is_ordered_in_time_and_complete(table):
    train, calib, test = data.split(table)
    assert train["month"].max() < calib["month"].min() <= calib["month"].max()
    assert calib["month"].max() < test["month"].min()
    assert len(train) + len(calib) + len(test) == len(table)


def test_model_never_sees_target_month_or_id(table):
    assert not set(data.NOT_FEATURES) & set(data.features(table).columns)


def test_threshold_respects_budget():
    rng = np.random.default_rng(1)
    y, score = rng.integers(0, 2, 20_000), rng.random(20_000)
    t = metrics.threshold_at_fpr(y, score)
    _, fpr = metrics.recall_fpr(y, score > t)
    assert 0.048 < fpr <= 0.05


def test_threshold_respects_budget_with_ties():
    y, score = np.zeros(100, dtype=int), np.repeat([0.1, 0.9], 50)
    assert (score > metrics.threshold_at_fpr(y, score)).mean() <= 0.05


def test_bootstrap_interval_contains_estimate():
    flagged = np.r_[np.ones(550), np.zeros(450)]
    low, high = metrics.bootstrap_ci(flagged)
    assert low < 0.55 < high
    assert 0.05 < high - low < 0.07
