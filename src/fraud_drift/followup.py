"""Checks added after the main results were known. Exploratory, see PROTOCOL.md.

1. One PSI limit per feature, instead of one limit for the largest PSI.
2. Two monitors that look only at high scores, with two reference months and two kinds of
   past scores.
"""

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold, cross_val_predict

from fraud_drift import data, metrics, monitors, scenarios
from fraud_drift.baseline import boosting
from fraud_drift.experiment import SHARES

PAST = (*data.TRAIN_MONTHS, data.THRESHOLD_MONTH)
PAIRS = [(i, j) for i, j in itertools.combinations(PAST, 2) if j - i <= 2]


def mean_alert_score_fall(ref: np.ndarray, new: np.ndarray, threshold: float) -> float:
    return float(ref[ref > threshold].mean() - new[new > threshold].mean())


def high_score_fall(ref: np.ndarray, new: np.ndarray, threshold: float) -> float:
    """Relative fall in the share of applications above the 99% quantile of the reference."""
    cut = np.quantile(ref, 0.99)
    return float(1 - (new > cut).mean() / (ref > cut).mean())


def alert_rate_fall(ref: np.ndarray, new: np.ndarray, threshold: float) -> float:
    return float((ref > threshold).mean() - (new > threshold).mean())


HIGH_SCORE_MONITORS = {
    "mean_alert_score": mean_alert_score_fall,
    "high_score_count": high_score_fall,
    "alert_rate_fall": alert_rate_fall,
}


def past_scores(train: pd.DataFrame, seed: int, method: str) -> np.ndarray:
    folds = {
        "random_folds": StratifiedKFold(5, shuffle=True, random_state=seed),
        "leave_month_out": LeaveOneGroupOut(),
    }[method]
    return cross_val_predict(
        boosting(seed),
        data.features(train),
        train[data.TARGET],
        groups=train["month"] if method == "leave_month_out" else None,
        cv=folds,
        method="predict_proba",
    )[:, 1]


def per_feature_limits(df: pd.DataFrame, copied: list[str], seeds: int = 5) -> list[dict]:
    """New PSI alarms when every feature has its own limit."""
    months = {m: data.features(g) for m, g in df.groupby("month")}
    history = pd.DataFrame([monitors.feature_psi(months[i], months[j]) for i, j in PAIRS])
    limits = history.max()
    test = data.split(df)[2]
    control = {
        m: pd.Series(monitors.feature_psi(months[5], months[m])) > limits for m in data.TEST_MONTHS
    }
    rows = []
    for seed, share in itertools.product(range(seeds), SHARES[1:]):
        changed = scenarios.mimicry(test, copied, share, seed)
        for m in data.TEST_MONTHS:
            psi = monitors.feature_psi(months[5], data.features(changed[changed["month"] == m]))
            alarm = pd.Series(psi) > limits
            new = [str(c) for c in alarm.index[alarm & ~control[m]]]
            rows.append({"seed": seed, "share": share, "month": m, "new_alarms": new})
    return rows


def high_scores(df: pd.DataFrame, run: dict, seeds: int = 5) -> list[dict]:
    seed = run["model_seed"]
    train, calib, test = data.split(df)
    model = boosting(seed).fit(data.features(train), train[data.TARGET])

    def score(frame):
        return model.predict_proba(data.features(frame))[:, 1]

    calib_score = score(calib)
    threshold = metrics.threshold_at_fpr(calib[data.TARGET].to_numpy(), calib_score)
    clean = {m: score(test[test["month"] == m]) for m in data.TEST_MONTHS}

    limits = {}
    for method in ("random_folds", "leave_month_out"):
        oof = past_scores(train, seed, method)
        past = {m: oof[(train["month"] == m).to_numpy()] for m in data.TRAIN_MONTHS}
        past[data.THRESHOLD_MONTH] = calib_score
        for name, fall in HIGH_SCORE_MONITORS.items():
            limits[method, name] = max(fall(past[i], past[j], threshold) for i, j in PAIRS)

    # The attack is compared with month 5, or, if it starts in month 7, with a clean month 6.
    comparisons = {
        "month 6 vs 5": (calib_score, 6),
        "month 7 vs 5": (calib_score, 7),
        "month 7 vs 6": (clean[6], 7),
    }
    rows = []
    for inj, share in [(0, 0.0), *itertools.product(range(seeds), SHARES[1:])]:
        changed = scenarios.mimicry(test, run["copied_features"], share, inj)
        scores = {m: score(changed[changed["month"] == m]) for m in data.TEST_MONTHS}
        for label, (ref, month) in comparisons.items():
            for name, fall in HIGH_SCORE_MONITORS.items():
                value = fall(ref, scores[month], threshold)
                base = fall(ref, clean[month], threshold)
                for method in ("random_folds", "leave_month_out"):
                    limit = limits[method, name]
                    rows.append(
                        {
                            "model_seed": seed,
                            "seed": inj,
                            "share": share,
                            "comparison": label,
                            "monitor": name,
                            "history": method,
                            "value": value,
                            "limit": limit,
                            "control_alarm": bool(base > limit),
                            "caught": bool(value > limit and not base > limit),
                        }
                    )
    return rows


def main() -> None:
    runs = json.loads(Path("results/experiment.json").read_text())
    df = data.load()
    features = per_feature_limits(df, runs[0]["copied_features"])
    print("months with a new per-feature PSI alarm:", sum(bool(r["new_alarms"]) for r in features))
    rows = [row for run in runs for row in high_scores(df, run)]
    Path("results/followup.json").write_text(
        json.dumps({"per_feature_psi": features, "high_scores": rows}, indent=1) + "\n"
    )
    table = pd.DataFrame(rows)
    keys = ["history", "comparison", "monitor"]
    print(table[table["share"] == 0].groupby(keys)["control_alarm"].sum().to_string())
    attack = table[table["share"] > 0]
    print(attack.groupby([*keys, "share"])["caught"].sum().unstack().to_string())


if __name__ == "__main__":
    main()
