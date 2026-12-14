"""Threshold, recall and false positive rate, with bootstrap intervals."""

import numpy as np

FPR_BUDGET = 0.05


def threshold_at_fpr(y: np.ndarray, score: np.ndarray, budget: float = FPR_BUDGET) -> float:
    """Smallest threshold whose false positive rate stays within the budget.

    An application is flagged when score > threshold.
    """
    return float(np.quantile(score[y == 0], 1 - budget, method="higher"))


def recall_fpr(y: np.ndarray, flagged: np.ndarray) -> tuple[float, float]:
    return float(flagged[y == 1].mean()), float(flagged[y == 0].mean())


def bootstrap_ci(
    flagged_in_class: np.ndarray, n_boot: int = 2000, seed: int = 0
) -> tuple[float, float]:
    """95% percentile interval for the share flagged within one class.

    The resampled count of a 0/1 variable is binomial, so it is drawn directly.
    """
    n = len(flagged_in_class)
    draws = np.random.default_rng(seed).binomial(n, flagged_in_class.mean(), n_boot) / n
    low, high = np.quantile(draws, [0.025, 0.975])
    return float(low), float(high)
