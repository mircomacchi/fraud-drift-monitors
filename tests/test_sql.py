"""Compare every query with the same numbers computed in pandas, on made-up data."""

import duckdb
import numpy as np
import pandas as pd
import pytest

from fraud_drift.report import queries


@pytest.fixture(scope="module")
def tables():
    rng = np.random.default_rng(0)
    n = 40_000
    apps = pd.DataFrame(
        {
            "application_id": np.arange(n),
            "month": rng.integers(0, 8, n),
            "payment_type": rng.choice(["AA", "AB", "AC", "AE"], n, p=[0.5, 0.3, 0.195, 0.005]),
            "bank_months_count": rng.integers(-1, 4, n),
        }
    )
    # AE has the highest fraud rate but too few rows, so query 6 must leave it out.
    rate = apps["payment_type"].map({"AA": 0.02, "AB": 0.05, "AC": 0.1, "AE": 0.6})
    apps["fraud_bool"] = (rng.random(n) < rate).astype(int)
    scores = apps.loc[apps["month"] >= 5, ["application_id"]].copy()
    scores["flagged"] = rng.random(len(scores)) < 0.1
    return apps, scores


def expected(apps: pd.DataFrame, scores: pd.DataFrame) -> dict[str, pd.DataFrame]:
    month = apps.groupby("month")["fraud_bool"]
    pct = month.mean() * 100
    scored = apps.merge(scores, on="application_id")
    fraud, honest = scored[scored["fraud_bool"] == 1], scored[scored["fraud_bool"] == 0]
    by_type = apps.groupby(["month", "payment_type"])["fraud_bool"].agg(["size", "mean"])
    by_type = by_type[by_type["size"] >= 1000]["mean"].mul(100).rename("fraud_pct").reset_index()
    return {
        "01_volume": pd.DataFrame(
            {"applications": month.size(), "frauds": month.sum(), "fraud_pct": pct}
        ).reset_index(),
        "02_missing_bank_history": (apps["bank_months_count"] == -1)
        .groupby(apps["month"])
        .mean()
        .mul(100)
        .rename("missing_pct")
        .reset_index(),
        "03_alerts": pd.DataFrame(
            {
                "alerts": scored.groupby("month")["flagged"].sum(),
                "missed_frauds": (~fraud["flagged"]).groupby(fraud["month"]).sum(),
            }
        ).reset_index(),
        "04_recall_and_fpr": pd.DataFrame(
            {
                "recall_pct": fraud.groupby("month")["flagged"].mean() * 100,
                "fpr_pct": honest.groupby("month")["flagged"].mean() * 100,
            }
        ).reset_index(),
        "05_fraud_rate_change": pd.DataFrame(
            {"fraud_pct": pct, "change": pct.diff()}
        ).reset_index(),
        "06_riskiest_payment_type": by_type.loc[
            by_type.groupby("month")["fraud_pct"].idxmax()
        ].reset_index(drop=True),
    }


@pytest.mark.parametrize("name", sorted(queries()))
def test_query_matches_pandas(tables, name):
    applications, scores = tables
    con = duckdb.connect()
    con.register("applications", applications)
    con.register("scores", scores)
    got = con.sql(queries()[name]).df()
    pd.testing.assert_frame_equal(got, expected(applications, scores)[name], check_dtype=False)
