"""Train on past months, freeze model and threshold, then score the later months."""

import argparse
import json
from pathlib import Path

import duckdb
import numpy as np
from sklearn.compose import make_column_selector, make_column_transformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from fraud_drift import data, metrics


def boosting(seed: int) -> HistGradientBoostingClassifier:
    # Early stopping uses a slice of the training months, never month 5 or later.
    return HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_iter=500,
        max_leaf_nodes=31,
        min_samples_leaf=200,
        l2_regularization=1.0,
        categorical_features="from_dtype",
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=20,
        random_state=seed,
    )


def logistic():
    numeric = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler())
    return make_pipeline(
        make_column_transformer(
            (numeric, make_column_selector(dtype_include="number")),
            (OneHotEncoder(handle_unknown="ignore"), data.CATEGORICAL),
        ),
        LogisticRegression(max_iter=1000),
    )


def evaluate(model, df) -> tuple[dict, np.ndarray]:
    train, calib, _ = data.split(df)
    model.fit(data.features(train), train[data.TARGET])
    score = model.predict_proba(data.features(df))[:, 1]
    is_calib = (df["month"] == data.THRESHOLD_MONTH).to_numpy()
    threshold = metrics.threshold_at_fpr(calib[data.TARGET].to_numpy(), score[is_calib])

    months = []
    for month in (data.THRESHOLD_MONTH, *data.TEST_MONTHS):
        rows = (df["month"] == month).to_numpy()
        y, flagged = df.loc[rows, data.TARGET].to_numpy(), score[rows] > threshold
        recall, fpr = metrics.recall_fpr(y, flagged)
        months.append(
            {
                "month": month,
                "recall": recall,
                "recall_ci": metrics.bootstrap_ci(flagged[y == 1]),
                "fpr": fpr,
                "fpr_ci": metrics.bootstrap_ci(flagged[y == 0]),
                "alerts": int(flagged.sum()),
            }
        )
    return {"threshold": threshold, "months": months}, score


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=3)
    args = parser.parse_args()

    if not data.DB.exists():
        data.build_database()
    df = data.load()

    report = {}
    report["logistic"], _ = evaluate(logistic(), df)
    for seed in range(args.seeds):
        report[f"boosting_seed{seed}"], score = evaluate(boosting(seed), df)
        if seed == 0:
            save_scores(df, score, report["boosting_seed0"]["threshold"])

    Path("results").mkdir(exist_ok=True)
    Path("results/baseline.json").write_text(json.dumps(report, indent=2) + "\n")
    for name, res in report.items():
        for m in res["months"]:
            print(
                f"{name:16s} month {m['month']}  recall {m['recall']:.3f} "
                f"[{m['recall_ci'][0]:.3f}, {m['recall_ci'][1]:.3f}]  "
                f"FPR {m['fpr']:.3f}  alerts {m['alerts']}"
            )


def save_scores(df, score: np.ndarray, threshold: float) -> None:
    """Store scores for months 5-7 only: the model has seen the earlier ones."""
    keep = (df["month"] >= data.THRESHOLD_MONTH).to_numpy()
    scores = df.loc[keep, ["application_id"]].assign(  # noqa: F841 (read by DuckDB)
        score=score[keep], flagged=score[keep] > threshold
    )
    with duckdb.connect(str(data.DB)) as con:
        con.execute("CREATE OR REPLACE TABLE scores AS SELECT * FROM scores")


if __name__ == "__main__":
    main()
