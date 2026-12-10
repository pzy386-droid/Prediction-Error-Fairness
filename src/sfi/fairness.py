"""Signed group-fairness functionals S(z) on group mean adverse outcomes z (larger S is fairer).

`gini` follows utils.gini of the GIFF code (pairwise absolute differences over n^2 times the mean). The l1-Lipschitz
constants are those used by the SFI-C certificate (supplement, "Gini Lipschitz radius" and "Variance and maximin").
"""
from __future__ import annotations

from typing import Callable, Dict

import numpy as np

FairnessFn = Callable[[np.ndarray], float]


def gini(x) -> float:
    """Group Gini index of a vector of nonnegative group means."""
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return 0.0
    avg = x.mean()
    if avg == 0:
        return 0.0
    diff = np.abs(x[:, None] - x[None, :]).sum() / 2.0
    return float(diff / (x.size ** 2 * avg))


def neg_gini(z) -> float:
    """S(z) = -G(z), the paper's main fairness score."""
    return -gini(z)


def neg_variance(z) -> float:
    """S_var(z) = -K^{-1} sum_k (z_k - mean(z))^2."""
    z = np.asarray(z, dtype=float)
    return float(-np.mean((z - z.mean()) ** 2)) if z.size else 0.0


def neg_max(z) -> float:
    """Adverse-risk maximin, S_max(z) = -max_k z_k."""
    z = np.asarray(z, dtype=float)
    return float(-z.max()) if z.size else 0.0


def proportional(z) -> float:
    """Proportional fairness (Lan et al. 2010, alpha = 1) of group success rates 1 - z_k."""
    z = np.asarray(z, dtype=float)
    return float(np.sum(np.log(np.clip(1.0 - z, 1e-12, None))))


FAIRNESS: Dict[str, FairnessFn] = {
    "gini": neg_gini,
    "variance": neg_variance,
    "maximin": neg_max,
    "proportional": proportional,
}


def lipschitz_l1(metric: str, n_groups: int, mu: float) -> float:
    """l1-Lipschitz constant of S over states whose group means are all at least `mu` (only Gini needs mu)."""
    if metric == "gini":
        return np.inf if mu <= 0 else 2.0 / (n_groups * mu)
    if metric == "variance":
        return 2.0 / n_groups
    if metric == "maximin":
        return 1.0
    raise ValueError(f"no certified Lipschitz constant for metric {metric!r}")
