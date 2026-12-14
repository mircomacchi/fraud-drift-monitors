"""Run the protocol in PROTOCOL.md and write results/experiment.json."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from fraud_drift import data, metrics, monitors, scenarios
from fraud_drift.baseline import boosting

SHARES = (0.0, 0.25, 0.5, 0.75, 1.0)
N_COPIED = 5


def rank_features(model, calib: pd.DataFrame) -> list[str]:
    x, y = data.features(calib), calib[data.TARGET]
    result = permutation_importance(
        model, x, y, scoring="average_precision", n_repeats=3, random_state=0
    )
    return [x.columns[i] for i in np.argsort(-result.importances_mean)]


def readings(
    ref: pd.DataFrame,
    ref_score: np.ndarray,
    new: pd.DataFrame,
    new_score: np.ndarray,
    threshold: float,
) -> dict:
    """All monitor readings for one pair of months."""
    per_feature = monitors.feature_psi(data.features(ref), data.features(new))
    worst = max(per_feature, key=per_feature.get)
    ref_flag, new_flag = ref_score > threshold, new_score > threshold
    ref_y, new_y = ref[data.TARGET].to_numpy(), new[data.TARGET].to_numpy()
    return {
        "feature_psi": per_feature[worst],
        "worst_feature": worst,
        "score_psi": monitors.psi(pd.Series(ref_score), pd.Series(new_score)),
        "alert_rate": abs(float(new_flag.mean() - ref_flag.mean())),
        "domain_auc": monitors.domain_auc(data.features(ref), data.features(new)),
        "precision_drop": float(ref_y[ref_flag].mean() - new_y[new_flag].mean()),
        "recall_drop": float(ref_flag[ref_y == 1].mean() - new_flag[new_y == 1].mean()),
        "recall": float(new_flag[new_y == 1].mean()),
        "fpr": float(new_flag[new_y == 0].mean()),
    }


def history(df: pd.DataFrame, seed: int, calib_score: np.ndarray, threshold: float) -> list[dict]:
    """Readings between past months, to learn how much they move when nothing is broken."""
    train, calib, _ = data.split(df)
    folds = StratifiedKFold(5, shuffle=True, random_state=seed)
    oof = cross_val_predict(
        boosting(seed),
        data.features(train),
        train[data.TARGET],
        cv=folds,
        method="predict_proba",
    )[:, 1]
    by_month = {
        m: (train[train["month"] == m], oof[(train["month"] == m).to_numpy()])
        for m in data.TRAIN_MONTHS
    }
    by_month[data.THRESHOLD_MONTH] = (calib, calib_score)
    pairs = [(i, j) for i, j in itertools.combinations(sorted(by_month), 2) if j - i <= 2]
    return [
        {"from": i, "to": j, **readings(*by_month[i], *by_month[j], threshold)} for i, j in pairs
    ]


def run(df: pd.DataFrame, model_seed: int, injection_seeds: int) -> dict:
    train, calib, test = data.split(df)
    model = boosting(model_seed).fit(data.features(train), train[data.TARGET])

    def score(frame):
        return model.predict_proba(data.features(frame))[:, 1]

    calib_score = score(calib)
    threshold = metrics.threshold_at_fpr(calib[data.TARGET].to_numpy(), calib_score)
    ranking = rank_features(model, calib)
    copied = ranking[:N_COPIED]
    broken = next(c for c in ranking if c not in data.CATEGORICAL)

    rows = []

    def record(scenario, share, seed, frame):
        for month in data.TEST_MONTHS:
            new = frame[frame["month"] == month]
            values = readings(calib, calib_score, new, score(new), threshold)
            rows.append(
                {"scenario": scenario, "share": share, "seed": seed, "month": month, **values}
            )

    record("control", 0.0, 0, test)
    for seed, share in itertools.product(range(injection_seeds), SHARES[1:]):
        record("mimicry", share, seed, scenarios.mimicry(test, copied, share, seed))
    record("broken_field", 1.0, 0, scenarios.broken_field(test, broken))

    return {
        "model_seed": model_seed,
        "threshold": threshold,
        "recall_month5": metrics.recall_fpr(calib[data.TARGET].to_numpy(), calib_score > threshold)[
            0
        ],
        "copied_features": copied,
        "broken_feature": broken,
        "history": history(df, model_seed, calib_score, threshold),
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-seeds", type=int, default=3)
    parser.add_argument("--injection-seeds", type=int, default=5)
    args = parser.parse_args()
    if not data.DB.exists():
        data.build_database()
    df = data.load()
    runs = []
    for seed in range(args.model_seeds):
        runs.append(run(df, seed, args.injection_seeds))
        print(f"model seed {seed} done: copied {runs[-1]['copied_features']}", flush=True)
    Path("results").mkdir(exist_ok=True)
    Path("results/experiment.json").write_text(json.dumps(runs, indent=1) + "\n")


if __name__ == "__main__":
    main()
