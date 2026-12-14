"""Monitors that compare a new month with a reference month."""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

EPS = 1e-4


def psi(reference: pd.Series, new: pd.Series, bins: int = 10) -> float:
    """Population stability index, with one extra bin for missing values."""
    if isinstance(reference.dtype, pd.CategoricalDtype):
        levels = reference.cat.categories
        ref = reference.value_counts().reindex(levels, fill_value=0).to_numpy()
        cur = new.value_counts().reindex(levels, fill_value=0).to_numpy()
    else:
        edges = _edges(reference.dropna().to_numpy(float), bins)
        ref = _counts(reference.to_numpy(float), edges)
        cur = _counts(new.to_numpy(float), edges)
    p = np.clip(ref / ref.sum(), EPS, None)
    q = np.clip(cur / cur.sum(), EPS, None)
    return float(((q - p) * np.log(q / p)).sum())


def _edges(x: np.ndarray, bins: int) -> np.ndarray:
    """Upper bounds of the bins. With few distinct values, each value gets its own bin."""
    values = np.unique(x)
    if len(values) <= bins:
        return values[:-1]
    return np.unique(np.quantile(x, np.linspace(0, 1, bins + 1)[1:-1]))


def _counts(x: np.ndarray, edges: np.ndarray) -> np.ndarray:
    missing = np.isnan(x)
    inside = np.bincount(np.searchsorted(edges, x[~missing], side="left"), minlength=len(edges) + 1)
    return np.append(inside, missing.sum())


def feature_psi(reference: pd.DataFrame, new: pd.DataFrame) -> dict[str, float]:
    return {col: psi(reference[col], new[col]) for col in reference.columns}


def domain_auc(reference: pd.DataFrame, new: pd.DataFrame, n: int = 30_000, seed: int = 0) -> float:
    """Cross-validated AUC of a classifier that tells the two months apart."""
    a = reference.sample(min(n, len(reference)), random_state=seed)
    b = new.sample(min(n, len(new)), random_state=seed)
    x = pd.concat([a, b], ignore_index=True)
    y = np.r_[np.zeros(len(a)), np.ones(len(b))]
    model = HistGradientBoostingClassifier(
        max_iter=60, categorical_features="from_dtype", random_state=seed
    )
    folds = StratifiedKFold(3, shuffle=True, random_state=seed)
    return float(cross_val_score(model, x, y, cv=folds, scoring="roc_auc").mean())


def frauds_needed(recall_before: float, recall_after: float) -> int | None:
    """Labelled frauds needed to detect the drop: one-sided 5% test, 80% power."""
    drop = recall_before - recall_after
    if drop <= 0:
        return None
    z_alpha, z_power = 1.6449, 0.8416
    spread = z_alpha * np.sqrt(recall_before * (1 - recall_before)) + z_power * np.sqrt(
        recall_after * (1 - recall_after)
    )
    return int(np.ceil((spread / drop) ** 2))
