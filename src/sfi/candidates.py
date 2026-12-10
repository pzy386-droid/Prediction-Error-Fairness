"""Fairness candidates x^I. GIFF is the paper's candidate; the others are ADAPTED external methods (extended version).

  giff       GIFF (beta = .3), Kumar and Yeoh (2026)
  robust     adapted from Lobo et al. (2024): robust egalitarian allocation,
             min (1 - lam) * mean risk + lam * max_k group mean, evaluated on pessimistic predictions R_hat + SD
             (box uncertainty set, kappa = 1); lam is calibrated per partition so that the clean risk cost matches
             GIFF's (experiments/robust_lambda.py), i.e. comparisons are made at equal utility cost
  ua_sample  adapted from Singh et al. (2021) / Devic et al. (2024): GIFF on one draw from R_hat + N(0, SD^2)
  ua_saa     adapted stochastic form of Lobo et al. (2024): GIFF with the fairness gain averaged over 16 draws
These are reconstructions for a matched comparison, not the original algorithms.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
from ortools.linear_solver import pywraplp

from .data import TREATMENTS
from .pipeline import BETA, giff_costs, solve_window

SAA_DRAWS = 16


def robust_alloc(R: np.ndarray, gidx: np.ndarray, zs: np.ndarray, ng: np.ndarray, caps: Dict[str, int],
                 lam: float, n_groups: int, time_limit_ms: int = 20000) -> np.ndarray:
    """Mixed-integer robust egalitarian window allocation solved with SCIP."""
    n = R.shape[0]
    s = pywraplp.Solver.CreateSolver("SCIP")
    x = [[s.BoolVar("") for _ in range(4)] for _ in range(n)]
    tvar = s.NumVar(0, 1, "t")
    for h in range(n):
        s.Add(sum(x[h]) == 1)
    for k, tr in enumerate(TREATMENTS):
        s.Add(sum(x[h][k] for h in range(n)) <= int(caps[tr]))
    cnt = np.bincount(gidx, minlength=n_groups)
    for g in range(n_groups):
        if cnt[g] == 0 and ng[g] == 0:
            continue
        idx = np.where(gidx == g)[0]
        expr = (ng[g] * zs[g] + sum(R[h, k] * x[h][k] for h in idx for k in range(4))) / (ng[g] + cnt[g])
        s.Add(tvar >= expr)
    s.Minimize((1 - lam) * sum(R[h, k] * x[h][k] for h in range(n) for k in range(4)) / n + lam * tvar)
    s.SetTimeLimit(time_limit_ms)
    st = s.Solve()
    if st not in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
        return solve_window(R, caps)
    return np.array([int(np.argmax([x[h][k].solution_value() for k in range(4)])) for h in range(n)])


def build_candidate(kind: str, R_hat: np.ndarray, SD: np.ndarray, gidx: np.ndarray, zs: np.ndarray, ng: np.ndarray,
                    caps: Dict[str, int], rng: np.random.Generator, n_groups: int, lam: float = 0.5) -> np.ndarray:
    """Fairness candidate allocation for one window from the shared noisy observation."""
    if kind == "giff":
        return solve_window(giff_costs(R_hat, gidx, zs, ng, BETA), caps)
    if kind == "robust":
        return robust_alloc(np.clip(R_hat + SD, 0, 1), gidx, zs, ng, caps, lam, n_groups)
    if kind == "ua_sample":
        Rs = np.clip(R_hat + rng.normal(size=R_hat.shape) * SD, 0, 1)
        return solve_window(giff_costs(Rs, gidx, zs, ng, BETA), caps)
    if kind == "ua_saa":
        acc = np.zeros_like(R_hat)
        for _ in range(SAA_DRAWS):
            Rs = np.clip(R_hat + rng.normal(size=R_hat.shape) * SD, 0, 1)
            acc += giff_costs(Rs, gidx, zs, ng, BETA) - (1 - BETA) * Rs
        return solve_window((1 - BETA) * R_hat + acc / SAA_DRAWS, caps)
    raise ValueError(kind)
