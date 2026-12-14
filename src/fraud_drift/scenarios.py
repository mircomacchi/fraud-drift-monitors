"""Controlled failures applied to the test months."""

import numpy as np
import pandas as pd

from fraud_drift.data import TARGET


def mimicry(df: pd.DataFrame, columns: list[str], share: float, seed: int) -> pd.DataFrame:
    """Let a share of the frauds copy `columns` from honest applications of the same month.

    The donors and the order of the frauds depend only on the seed, so a larger share changes
    the same frauds as a smaller one, plus new ones.
    """
    out = df.copy()
    for month, rows in df.groupby("month"):
        rng = np.random.default_rng([seed, int(month)])
        frauds = rng.permutation(rows.index[rows[TARGET] == 1])
        donors = rng.choice(rows.index[rows[TARGET] == 0], size=len(frauds), replace=False)
        n = round(share * len(frauds))
        for col in columns:
            out.loc[frauds[:n], col] = df.loc[donors[:n], col].array
    return out


def broken_field(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """The field stops arriving: every value is missing."""
    return df.assign(**{column: np.nan})
