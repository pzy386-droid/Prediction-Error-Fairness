"""Selective Fairness Intervention gates (Eqs. 13-20) and the adapted HCPI-style comparison gate.

Every gate compares two complete allocations of the same window built from the same noisy table: the baseline x^B and
a fairness candidate x^I. The estimated advantage is D_hat = S_t(x^I) - S_t(x^B) at the decision-time state (Eq. 12);
SFI executes x^I iff D_hat >= r_t (Eq. 13) and otherwise falls back to x^B.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from .fairness import lipschitz_l1


def conformal_threshold(errors: Sequence[float], delta: float) -> float:
    """SFI-X margin (Eq. 19): the ceil((1 - delta)(n + 1))-th smallest calibration error E = D_hat - D_ref."""
    errs = np.asarray(errors, dtype=float)
    n = len(errs)
    if n == 0 or delta <= 0:
        return np.inf
    if delta >= 1:
        return -np.inf
    k = math.ceil((1 - delta) * (n + 1))
    return float(np.sort(errs)[k - 1]) if k <= n else np.inf


def envelope_radius(sigma: float, n_edges: int, delta: float) -> float:
    """b_t(delta) = sigma * sqrt(2 log(2 M_t / delta)) for M_t feasible edges with sub-Gaussian scale sigma (Eq. 14)."""
    return sigma * math.sqrt(2 * math.log(2 * n_edges / delta))


def lambda_t(zs: np.ndarray, ng: np.ndarray, gidx: np.ndarray, n_groups: int) -> float:
    """Lambda_t = sum_k n_k / (N_k + n_k) over groups present after the window (Eq. 15; capacity-free upper bound)."""
    cnt = np.bincount(gidx, minlength=n_groups).astype(float)
    present = (ng + cnt) > 0
    return float(np.sum(cnt[present] / (ng[present] + cnt[present])))


def state_lower_bound(zs: np.ndarray, ng: np.ndarray, gidx: np.ndarray, R_hat: np.ndarray, b: float,
                      n_groups: int) -> float:
    """mu_t: lower bound on every reachable post-window group mean on the envelope event."""
    cnt = np.bincount(gidx, minlength=n_groups).astype(float)
    present = (ng + cnt) > 0
    lo = np.array([max(0.0, R_hat[gidx == k].min() - b) if cnt[k] > 0 else 0.0 for k in range(n_groups)])
    mu_k = np.where(cnt > 0, (ng * zs + cnt * lo) / np.maximum(ng + cnt, 1), zs)
    return float(mu_k[present].min())


def sfic_radius(zs: np.ndarray, ng: np.ndarray, gidx: np.ndarray, R_hat: np.ndarray, sigma: float, n_groups: int,
                delta: float, metric: str = "gini", b: float | None = None) -> float:
    """Uniform radius rho_t = L_t Lambda_t b_t of Eq. (16); SFI-C accepts iff D_hat >= 2 rho_t (Theorem 1).

    `b` overrides the Gaussian envelope (used by the edge-calibrated variant, extended-version App. C.5).
    """
    if b is None:
        b = envelope_radius(sigma, R_hat.size, delta)
    cnt = np.bincount(gidx, minlength=n_groups).astype(float)
    K = int(((ng + cnt) > 0).sum())
    mu = state_lower_bound(zs, ng, gidx, R_hat, b, n_groups) if metric == "gini" else 1.0
    if metric == "gini" and mu <= 0:
        return np.inf
    return lipschitz_l1(metric, K, mu) * lambda_t(zs, ng, gidx, n_groups) * b


def sfih_margin(sigma: float, delta: float, s_base: float, c: float = 1.0) -> float:
    """SFI-H heuristic margin c sigma sqrt(2 log(1/delta)) |S_t(x^B)| (extended-version App. C.8); no certificate."""
    return c * sigma * math.sqrt(2 * math.log(1 / delta)) * abs(s_base)


def bootstrap_advantage(zs: np.ndarray, ng: np.ndarray, gidx: np.ndarray, R_hat: np.ndarray, SD: np.ndarray,
                        x_cand: np.ndarray, x_base: np.ndarray, rng: np.random.Generator, n_groups: int,
                        draws: int = 200) -> np.ndarray:
    """Parametric bootstrap of the Gini advantage under R_hat + N(0, SD^2) (adapted HCPI-style lower bound)."""
    n = len(gidx)
    Rs = np.clip(R_hat[None] + rng.normal(size=(draws,) + R_hat.shape) * SD[None], 0, 1)
    ar = np.arange(n)
    onehot = np.zeros((n, n_groups))
    onehot[ar, gidx] = 1
    cnt = onehot.sum(0)

    def fair(vals: np.ndarray) -> np.ndarray:
        z = (ng * zs + vals @ onehot) / np.maximum(ng + cnt, 1e-12)
        z = np.where((ng + cnt) > 0, z, 0.0)
        mean = z.mean(1)
        diff = np.abs(z[:, :, None] - z[:, None, :]).sum((1, 2)) / 2
        return -np.where(mean > 0, diff / (n_groups ** 2 * np.maximum(mean, 1e-12)), 0)

    return fair(Rs[:, ar, x_cand]) - fair(Rs[:, ar, x_base])


def aci_update(alpha: float, miss: float, delta: float, gamma: float) -> float:
    """Adaptive conformal inference step (Gibbs and Candes 2021): alpha <- alpha + gamma (delta - miss)."""
    return alpha + gamma * (delta - miss)
