import numpy as np
import pandas as pd
import pytest

from fraud_drift import monitors, scenarios, summary


@pytest.fixture
def test_months():
    rng = np.random.default_rng(0)
    n = 4000
    fraud = (rng.random(n) < 0.1).astype(int)
    return pd.DataFrame(
        {
            "month": np.repeat([6, 7], n // 2),
            "fraud_bool": fraud,
            "a": np.arange(n, dtype=float) + 1e6 * fraud,
            "b": np.arange(n, dtype=float) + 1e6 * fraud,
            "c": pd.Categorical(np.where(fraud, "f", "h")),
        },
        index=np.arange(n) + 500,
    )


def changed(before, after, col):
    return (before[col].astype(str) != after[col].astype(str)).to_numpy()


def test_zero_share_changes_nothing(test_months):
    pd.testing.assert_frame_equal(scenarios.mimicry(test_months, ["a", "c"], 0.0, 1), test_months)


def test_mimicry_changes_only_the_right_frauds_and_columns(test_months):
    out = scenarios.mimicry(test_months, ["a", "c"], 0.5, 1)
    fraud = (test_months["fraud_bool"] == 1).to_numpy()
    moved = changed(test_months, out, "a")
    assert not moved[~fraud].any()
    assert moved[fraud].mean() == pytest.approx(0.5, abs=0.01)
    assert not changed(test_months, out, "b").any()
    assert (changed(test_months, out, "c") == moved).all()


def test_mimicry_copies_whole_honest_rows_of_the_same_month(test_months):
    out = scenarios.mimicry(test_months, ["a", "b"], 1.0, 1)
    fraud = out["fraud_bool"] == 1
    assert (out.loc[fraud, "a"] == out.loc[fraud, "b"]).all()
    assert (out.loc[fraud, "a"] < 1e6).all()
    for month, low, high in [(6, 0, 2000), (7, 2000, 4000)]:
        values = out.loc[fraud & (out["month"] == month), "a"]
        assert values.between(low, high - 1).all()


def test_shares_are_nested(test_months):
    small = changed(test_months, scenarios.mimicry(test_months, ["a"], 0.25, 3), "a")
    large = changed(test_months, scenarios.mimicry(test_months, ["a"], 0.75, 3), "a")
    assert (large | ~small).all()


def test_psi_is_zero_for_same_data_and_large_for_missing_field():
    x = pd.Series(np.random.default_rng(0).normal(size=5000))
    assert monitors.psi(x, x) == pytest.approx(0)
    assert monitors.psi(x, x * np.nan) > 5


def test_psi_matches_hand_calculation():
    ref = pd.Series(pd.Categorical(["x"] * 50 + ["y"] * 50))
    new = pd.Series(pd.Categorical(["x"] * 80 + ["y"] * 20))
    want = 0.3 * np.log(0.8 / 0.5) + (-0.3) * np.log(0.2 / 0.5)
    assert monitors.psi(ref, new) == pytest.approx(want)


def test_psi_sees_a_shift_in_a_rare_binary_value():
    ref = pd.Series([0.0] * 5 + [1.0] * 95)
    new = pd.Series([0.0] * 50 + [1.0] * 50)
    want = 0.45 * np.log(0.5 / 0.05) - 0.45 * np.log(0.5 / 0.95)
    assert monitors.psi(ref, new) == pytest.approx(want)


def test_domain_auc_separates_shift_from_no_shift():
    rng = np.random.default_rng(0)
    a, b = (pd.DataFrame({"x": rng.normal(size=3000)}) for _ in range(2))
    assert monitors.domain_auc(a, b) == pytest.approx(0.5, abs=0.04)
    assert monitors.domain_auc(a, b + 3) > 0.95


def test_frauds_needed_gives_about_80_percent_power():
    n = monitors.frauds_needed(0.58, 0.48)
    rng = np.random.default_rng(0)
    limit = 0.58 - 1.6449 * np.sqrt(0.58 * 0.42 / n)
    power = (rng.binomial(n, 0.48, 20_000) / n < limit).mean()
    assert power == pytest.approx(0.8, abs=0.04)
    assert monitors.frauds_needed(0.5, 0.5) is None


def test_alarm_already_raised_in_control_counts_as_missed():
    names = summary.LABEL_FREE + summary.WITH_LABELS
    quiet, loud = dict.fromkeys(names, 0.5), dict.fromkeys(names, 2.0)
    base = {"share": 0.0, "seed": 0, "fpr": 0.05}
    run = {
        "model_seed": 0,
        "history": [dict.fromkeys(names, 1.0)],
        "rows": [
            {**base, "scenario": "control", "month": 6, "recall": 0.6, **quiet},
            {**base, "scenario": "control", "month": 7, "recall": 0.6, **loud},
            {**base, "scenario": "mimicry", "month": 6, "recall": 0.3, **loud},
            {**base, "scenario": "mimicry", "month": 7, "recall": 0.3, **loud},
            {**base, "scenario": "mimicry", "month": 6, "recall": 0.3, **quiet},
        ],
    }
    missed = summary.alarms(run)["score_psi_missed"].tolist()
    assert missed == [False, False, False, True, True]
