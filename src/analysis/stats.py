"""The tests 002's analysis plan names: exact permutation tests between arms, Holm's correction, bootstrap intervals."""

from itertools import combinations

import numpy as np


def permutation_test(a, b) -> tuple[float, float]:
    """The difference in means, mean(a) - mean(b), and its exact two-sided p-value over every relabelling of the
    pooled values into groups of the original sizes (252 for 5 against 5). The observed labelling counts as one."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    pooled, n = np.concatenate([a, b]), len(a)
    observed = a.mean() - b.mean()
    total = pooled.sum()
    diffs = []
    for chosen in combinations(range(len(pooled)), n):
        s = pooled[list(chosen)].sum()
        diffs.append(s / n - (total - s) / (len(pooled) - n))
    diffs = np.array(diffs)
    return float(observed), float(np.mean(np.abs(diffs) >= abs(observed) - 1e-12))


def holm(p_values: dict) -> dict:
    """Holm-adjusted p-values, by name: the k-th smallest is multiplied by (m - k + 1), kept monotone, capped at 1."""
    ordered = sorted(p_values.items(), key=lambda item: item[1])
    adjusted, running = {}, 0.0
    for k, (name, p) in enumerate(ordered):
        running = max(running, min(1.0, (len(ordered) - k) * p))
        adjusted[name] = running
    return adjusted


def bootstrap_difference(a, b, draws: int = 10_000, level: float = 0.95, seed: int = 0) -> tuple[float, float]:
    """A percentile interval for mean(a) - mean(b), resampling each arm's values (seeds) with replacement."""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    stats = (rng.choice(a, (draws, len(a))).mean(axis=1) - rng.choice(b, (draws, len(b))).mean(axis=1))
    tail = (1 - level) / 2
    return float(np.quantile(stats, tail)), float(np.quantile(stats, 1 - tail))


def slope(x, y) -> float:
    """The least-squares slope of y on x, over the pairs where y isn't missing; 0 with fewer than two."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    keep = ~np.isnan(y)
    if keep.sum() < 2:
        return 0.0
    return float(np.polyfit(x[keep], y[keep], 1)[0])
