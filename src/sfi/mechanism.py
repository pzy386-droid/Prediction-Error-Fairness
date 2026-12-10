"""Mechanism diagnostics: order separation (Prop. 1), action misranking (Eq. 8), allocation margin, local repairs.

Frozen audit (paper: "freezing the clean pre-window state"): each window keeps the clean GIFF pre-window state and only
its predictions are perturbed. Per household we record
  C_Q  argmin of noisy raw risk == clean argmin                          (Eq. 9)
  C_F  argmax of noisy fairness gain == clean argmax                     (Eq. 10)
  C_A  assigned treatment == clean GIFF assignment                       (Eq. 11)
  any  the window allocation differs anywhere (the 96.9% statistic)
and top-2 order flips with the first-order Gaussian prediction Phi(-m / (sigma sqrt(g_c^2 + g_d^2))) of Eq. (8).
The allocation-margin ratio M_t / (2 B_t ||c_tilde - c||_inf) uses the clean gap M_t between the optimal and the
second-best feasible allocation, obtained from the cheapest exchange cycle among treatments (all capacities are tight).
"""
from __future__ import annotations

import itertools
import math
from typing import Dict, Tuple

import numpy as np

from .data import TREATMENTS
from .pipeline import (
    BETA,
    FAIRNESS_SCALE,
    Pipeline,
    eval_assignment,
    fairness_gain_row,
    fairness_gains,
    proportional_counts,
    solve_window,
    update_state,
)

FLIP_BINS = np.linspace(0.0, 0.5, 11)


def giff_cost(R: np.ndarray, phi: np.ndarray) -> np.ndarray:
    return (1 - BETA) * R - BETA * FAIRNESS_SCALE * phi


def fairness_gain_slope(R: np.ndarray, gidx: np.ndarray, zs: np.ndarray, ng: np.ndarray, h: float = 1e-3) -> np.ndarray:
    """Central difference of phi_k with respect to r_k (as in the original lcb_giff.py)."""
    wc = np.bincount(gidx, minlength=len(zs))
    D = np.empty_like(R)
    for i in range(len(gidx)):
        for k in range(R.shape[1]):
            rp, rm = R[i].copy(), R[i].copy()
            rp[k] += h
            rm[k] -= h
            g = gidx[i]
            up, down = fairness_gain_row(rp, g, zs, ng, wc[g])[k], fairness_gain_row(rm, g, zs, ng, wc[g])[k]
            D[i, k] = (up - down) / (2 * h)
    return D


def top2_flips(score_clean: np.ndarray, score_noisy: np.ndarray, sens: np.ndarray,
               sigma: float) -> Tuple[np.ndarray, np.ndarray]:
    """Per household: observed swap of the clean top-2 actions and its Gaussian prediction (larger score preferred)."""
    order = np.argsort(-score_clean, axis=1)
    c, d = order[:, 0], order[:, 1]
    ar = np.arange(len(c))
    m = score_clean[ar, c] - score_clean[ar, d]
    obs = (score_noisy[ar, d] > score_noisy[ar, c]).astype(float)
    den = sigma * np.sqrt(sens[ar, c] ** 2 + sens[ar, d] ** 2)
    z = np.where(den > 0, m / np.maximum(den, 1e-300), np.inf)
    pred = np.array([0.5 * math.erfc(v / math.sqrt(2)) for v in z])
    return obs, pred


def allocation_gap(cost: np.ndarray, assign: np.ndarray) -> float:
    """Clean gap M_t between the optimal allocation and the best different feasible one (exchange cycles)."""
    T = cost.shape[1]
    w = np.full((T, T), np.inf)
    cur = cost[np.arange(len(assign)), assign]
    for a in range(T):
        rows = assign == a
        if rows.any():
            for b in range(T):
                if b != a:
                    w[a, b] = float((cost[rows, b] - cur[rows]).min())
    best = np.inf
    for L in range(2, T + 1):
        for cyc in itertools.permutations(range(T), L):
            if cyc[0] != min(cyc):
                continue
            best = min(best, sum(w[cyc[i], cyc[(i + 1) % L]] for i in range(L)))
    return max(best, 0.0)


def frozen_window(R0: np.ndarray, R1: np.ndarray, gidx: np.ndarray, zs: np.ndarray, ng: np.ndarray,
                  caps: Dict[str, int], x0: np.ndarray, sigma: float) -> dict:
    """All frozen-state statistics of one window; per-household quantities are returned as sums for weighting."""
    P0, P1 = fairness_gains(R0, gidx, zs, ng), fairness_gains(R1, gidx, zs, ng)
    c0, c1 = giff_cost(R0, P0), giff_cost(R1, P1)
    x1 = solve_window(c1, caps)
    dP = fairness_gain_slope(R0, gidx, zs, ng)
    sens_comb = -((1 - BETA) - BETA * FAIRNESS_SCALE * dP)
    o_c, p_c = top2_flips(-c0, -c1, sens_comb, sigma)
    o_f, p_f = top2_flips(P0, P1, dP, sigma)
    o_r, p_r = top2_flips(-R0, -R1, np.ones_like(R0), sigma)
    bins = np.clip(np.digitize(p_f, FLIP_BINS) - 1, 0, len(FLIP_BINS) - 2)
    n = len(gidx)
    pert = float(np.abs(c1 - c0).max())
    out = dict(n=n, C_Q=float((R1.argmin(1) == R0.argmin(1)).sum()), C_F=float((P1.argmax(1) == P0.argmax(1)).sum()),
               C_A=float((x1 == x0).sum()), any_change=float((x1 != x0).any()),
               flip_comb=o_c.sum(), pred_comb=p_c.sum(), flip_fair=o_f.sum(), pred_fair=p_f.sum(),
               flip_raw=o_r.sum(), pred_raw=p_r.sum(),
               margin_ratio=allocation_gap(c0, x0) / (2 * n * pert) if pert > 0 else np.inf)
    for b in range(len(FLIP_BINS) - 1):
        m = bins == b
        out[f"bin{b}_n"], out[f"bin{b}_obs"], out[f"bin{b}_pred"] = int(m.sum()), o_f[m].sum(), p_f[m].sum()
    return out


def repair_trajectory(pipe: Pipeline, table, sigma: float, method: str,
                      kappa: float = 0.1, eta0: float = 0.1, inv_r0: float = math.sqrt(3.0), clean=None):
    """Children local-repair ablation: baseline, GIFF, action-level LCB, soft gating (origin lcb_soft_gating code).

    LCB:  phi <- sign(phi) max(|phi| - kappa sqrt(2 log(1/eta0)) sd, 0) with sd = |dphi/dr| sigma
    soft: phi <- phi / (1 + (sd / (|phi| r0))^2) with r0 = 1/sqrt(3) (passed as inv_r0 = 1/r0)
    """
    G = pipe.G
    counts_running = dict(pipe.counts_total)
    zs, ng = np.zeros(G), np.zeros(G)
    assign, raw_best, fair_best = {}, {}, {}
    zfac = math.sqrt(2 * math.log(1 / eta0))
    for tw in range(pipe.nw):
        hids = pipe.windows[tw]
        if len(hids) == 0:
            continue
        R = pipe.window_matrix(tw, table)
        gidx = pipe.window_groups(tw)
        caps = proportional_counts(counts_running, len(hids))
        if method == "baseline":
            phi = np.zeros_like(R)
            x = solve_window(R, caps)
        else:
            phi = fairness_gains(R, gidx, zs, ng)
            if sigma > 0 and method in ("lcb", "soft"):
                sd = np.abs(fairness_gain_slope(R, gidx, zs, ng)) * sigma
                if method == "lcb":
                    phi = np.sign(phi) * np.maximum(np.abs(phi) - kappa * zfac * sd, 0.0)
                else:
                    phi = phi / (1.0 + (sd / (np.abs(phi) + 1e-9) * inv_r0) ** 2)
            x = solve_window(giff_cost(R, phi), caps)
        for k in caps:
            counts_running[k] = max(0, counts_running[k] - caps[k])
        zs, ng = update_state(zs, ng, gidx, R[np.arange(len(x)), x])
        for i, h in enumerate(hids):
            assign[h] = TREATMENTS[x[i]]
            raw_best[h] = int(R[i].argmin())
            fair_best[h] = int(phi[i].argmax())
    g, risk = eval_assignment(pipe, assign)
    out = dict(gini=g, risk=risk)
    if clean is not None:
        ca, cr, cf = clean
        out.update(C_Q=np.mean([raw_best[h] == cr[h] for h in cr]), C_F=np.mean([fair_best[h] == cf[h] for h in cf]),
                   C_A=np.mean([assign[h] == ca[h] for h in ca]))
    return out, (assign, raw_best, fair_best)


def order_separation(sigmas, draws: int = 100_000, seed: int = 0, n_groups: int = 12,
                     deviation: float = 0.0725) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Smooth negative-variance map phi(r) = S(U(z, r)) - S(z) with S(z) = -sum_k (z_k - mean z)^2.

    One group mean moves one-for-one with the outcome (a = 1); the others sit at fixed values so that the moved group
    deviates from the mean by d = `deviation`. Then phi(r + e) - phi(r) = -2 d e - (1 - 1/K) e^2 exactly, so the bias is
    -(1 - 1/K) sigma^2 and the realization SD is 2 d sigma to first order. The original constants were lost; K = 12 and
    d = .0725 reproduce the theoretical-bias column of the submitted figure source exactly (-(11/12) sigma^2) and its
    realization SD to first order. Returns per-sigma mean bias, realization SD, theoretical bias, and the fitted
    log-log orders of |bias| and SD.
    """
    K = n_groups
    rng = np.random.default_rng(seed)
    base = np.full(K, 0.25)
    base[0] = 0.25 + deviation * K / (K - 1)  # so that z_0 - mean(z) = deviation

    def S(z: np.ndarray) -> np.ndarray:
        return -((z - z.mean(axis=-1, keepdims=True)) ** 2).sum(axis=-1)

    f0 = S(base)
    bias, sd = [], []
    for s in sigmas:
        z = np.tile(base, (draws, 1))
        z[:, 0] += s * rng.standard_normal(draws)
        d = S(z) - f0
        bias.append(d.mean())
        sd.append(d.std())
    bias, sd = np.array(bias), np.array(sd)
    theo = -(1 - 1 / K) * np.asarray(sigmas) ** 2
    order_bias = np.polyfit(np.log(sigmas), np.log(np.abs(bias)), 1)[0]
    order_sd = np.polyfit(np.log(sigmas), np.log(sd), 1)[0]
    return bias, sd, theo, float(order_bias), float(order_sd)
