"""Non-GIFF synthetic constrained-allocation benchmark (extended-version App. C.9; static two-group margin of App. A.8).

RECONSTRUCTION: the original generator was lost with the original code. This module follows every specification the
paper states (two groups, two treatments, 160 individuals, exact treated capacities of 35/50/65%, a risk-minimizing
baseline, a fairness candidate with weight 4 on the group gap and no GIFF or temporal incentive, i.i.d. /
heteroskedastic / 0.6-correlated errors, the 4b margin of the static two-group bound, 500 paired seeds) and fixes the
unstated details below; its numbers are therefore not the submitted ones.

  reference risk     R[i, 0] ~ Beta with mean .25 (group A) or .55 (group B), concentration 20;
                     R[i, 1] = clip(R[i, 0] - tau_i), tau_i ~ U(0, .7); these constants give a clean risk cost of
                     about .02, as in the paper, but a smaller clean fairness gain (about .1 instead of .23), so the
                     sigma at which SFI-C stops accepting is lower than in the paper
  fairness           S(x, R) = -|mu_A(x, R) - mu_B(x, R)| over the outcomes R[i, x_i]
  candidates         baseline: min mean risk; fairness: min mean risk + 4 |mu_A - mu_B| (SCIP, OPTIMAL only)
  noise              iid N(0, s^2); heteroskedastic: SD .5 s (group A) and 1.5 s (group B), RMS s;
                     correlated: the two entries of an individual share a component, corr .6
"""
from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np
from ortools.linear_solver import pywraplp

N_INDIVIDUALS = 160
FAIR_WEIGHT = 4.0
CAPACITIES = (0.35, 0.50, 0.65)
NOISE_MODELS = ("iid", "het", "corr")
SIGMAS = (0.0, 0.005, 0.01, 0.02, 0.04, 0.08, 0.12, 0.16, 0.20, 0.24)
DELTAS = (0.05, 0.1, 0.2)
RHO = 0.6


def population(seed: int, n: int = N_INDIVIDUALS) -> Tuple[np.ndarray, np.ndarray]:
    """Reference risks (n x 2; column 1 is treated) and group labels (0 = A, 1 = B)."""
    rng = np.random.default_rng(seed)
    grp = rng.integers(0, 2, n)
    mean = np.where(grp == 0, 0.25, 0.55)
    conc = 20.0
    r0 = rng.beta(mean * conc, (1 - mean) * conc)
    tau = rng.uniform(0.0, 0.7, n)
    return np.c_[r0, np.clip(r0 - tau, 0.0, 1.0)], grp


def noisy(R: np.ndarray, grp: np.ndarray, model: str, sigma: float, seed: int) -> Tuple[np.ndarray, float]:
    """Noisy observation and the envelope scale (max per-entry SD) that SFI-C assumes."""
    if sigma == 0:
        return R.copy(), 0.0
    rng = np.random.default_rng(10 ** 6 + seed)
    n = len(grp)
    if model == "iid":
        e, s_max = sigma * rng.standard_normal((n, 2)), sigma
    elif model == "het":
        sd = np.where(grp == 0, 0.5, 1.5)
        sd = sd * sigma / np.sqrt(np.mean(sd ** 2))
        e, s_max = sd[:, None] * rng.standard_normal((n, 2)), float(sd.max())
    elif model == "corr":
        e = sigma * (math.sqrt(RHO) * rng.standard_normal((n, 1)) + math.sqrt(1 - RHO) * rng.standard_normal((n, 2)))
        s_max = sigma
    else:
        raise ValueError(model)
    return np.clip(R + e, 0.0, 1.0), s_max


def fairness(x: np.ndarray, R: np.ndarray, grp: np.ndarray) -> float:
    """S(x, R) = -|mu_A - mu_B| of the outcomes under allocation x (x_i = 1 means treated)."""
    v = R[np.arange(len(x)), x]
    return -abs(float(v[grp == 0].mean() - v[grp == 1].mean()))


def baseline(R_hat: np.ndarray, k: int) -> np.ndarray:
    """Exact risk minimizer with exactly k treated: treat the k largest predicted reductions."""
    x = np.zeros(len(R_hat), dtype=int)
    x[np.argsort(-(R_hat[:, 0] - R_hat[:, 1]), kind="stable")[:k]] = 1
    return x


def fair_candidate(R_hat: np.ndarray, grp: np.ndarray, k: int) -> np.ndarray:
    """min (1/n) sum R_hat[i, x_i] + 4 |mu_A - mu_B| with exactly k treated; mixed-integer program solved by SCIP.

    Only an OPTIMAL status is accepted (the paper's CP-SAT model with integer-scaled costs could not prove optimality
    within a minute on this formulation, so the reconstruction uses SCIP on the continuous objective).
    """
    n = len(grp)
    nA, nB = int((grp == 0).sum()), int((grp == 1).sum())
    s = pywraplp.Solver.CreateSolver("SCIP")
    s.SetNumThreads(1)
    x = [s.BoolVar("") for _ in range(n)]
    s.Add(sum(x) == k)
    out = [R_hat[i, 0] + (R_hat[i, 1] - R_hat[i, 0]) * x[i] for i in range(n)]
    gap = sum(out[i] / nA for i in range(n) if grp[i] == 0) - sum(out[i] / nB for i in range(n) if grp[i] == 1)
    t = s.NumVar(0, 1, "t")
    s.Add(t >= gap)
    s.Add(t >= -gap)
    s.Minimize(sum(out) / n + FAIR_WEIGHT * t)
    if s.Solve() != pywraplp.Solver.OPTIMAL:
        raise RuntimeError("SCIP did not prove optimality")
    return np.array([int(round(v.solution_value())) for v in x])


def instance(cap: float, model: str, sigma: float, seed: int) -> Dict[str, float]:
    """One paired instance: both candidates on the same noisy table, scored on the reference table."""
    R, grp = population(seed)
    R_hat, s_max = noisy(R, grp, model, sigma, seed)
    k = int(round(cap * len(grp)))
    xB, xI = baseline(R_hat, k), fair_candidate(R_hat, grp, k)
    risk = lambda x: float(R[np.arange(len(x)), x].mean())  # noqa: E731
    return dict(cap=cap, model=model, sigma=sigma, seed=seed, s_max=s_max,
                max_resid=float(np.abs(R_hat - R).max()), trivial=bool((xI == xB).all()),
                D_hat=fairness(xI, R_hat, grp) - fairness(xB, R_hat, grp),
                D_ref=fairness(xI, R, grp) - fairness(xB, R, grp), S_base_ref=fairness(xB, R, grp),
                risk_cost=risk(xI) - risk(xB))


def certified_margin(s_max: float, n: int, delta: float) -> float:
    """Two-group margin (App. A.8): accept iff D_hat >= 4 b, b = s sqrt(2 log(2 M / delta)) over M = 2n edges."""
    return 4 * s_max * math.sqrt(2 * math.log(2 * 2 * n / delta)) if s_max > 0 else 0.0
