"""Matched protocol for direct certificate evaluation (Experiments, "Direct certificate evaluation"; Setting 1).

Prior group states are reference-evaluated: every window starts from the state of the clean BASELINE trajectory (this
choice reproduces the paper's oracle coverage .841 at sigma = .01), and only the current window's predictions are
perturbed. Baseline and fairness candidates receive the same noisy window, so for one (partition, noise, sigma, window)
cell the advantage errors E = D_hat - D_ref of different seeds share one state and one noise mechanism: they are
exchangeable by construction and Theorem 2 applies per window. Seed i is calibrated on the other four folds (i mod 5).
"""
from __future__ import annotations

import math
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd

from .fairness import FAIRNESS
from .gates import envelope_radius, lambda_t, sfic_radius, sfih_margin, state_lower_bound
from .noise import NoiseFactory, make_table, paper_table, sd_for
from .pipeline import BETA, Pipeline, giff_costs, solve_window
from .pipeline import window_fairness as wf

DELTA = 0.1
FOLDS = 5
CELL = ["noise", "metric", "partition", "sigma", "window"]


def noisy_table(pipe: Pipeline, noise: str, sigma: float, seed: int, factory: NoiseFactory | None) -> pd.DataFrame:
    """'additive' / 'logit' are the paper's grids; 'nf:<spec>' is a data-grounded model (Setting 1)."""
    if noise.startswith("nf:"):
        return make_table(factory, noise[3:], pipe.partition, sigma, seed)
    return paper_table(pipe.ref, noise, sigma, seed)


def envelope_scale(noise: str, sigma: float, factory: NoiseFactory | None, partition: str) -> float:
    """Sub-Gaussian scale of the prediction error that the SFI-C envelope assumes."""
    if noise == "logit":
        return sigma / 4.0  # the sigmoid is 1/4-Lipschitz
    if noise.startswith("nf:"):
        return float(sd_for(factory, noise[3:], partition, sigma).max()) if sigma > 0 else 0.0
    return sigma


def window_rows(pipe: Pipeline, states: List, noise: str, sigma: float, seed: int, metric: str = "gini",
                factory: NoiseFactory | None = None) -> List[dict]:
    """Log every window of one (partition, noise, sigma, seed, metric) draw at reference-evaluated prior states."""
    fair = FAIRNESS[metric]
    table = noisy_table(pipe, noise, sigma, seed, factory)
    s_env = envelope_scale(noise, sigma, factory, pipe.partition)
    rows = []
    for tw in range(pipe.nw):
        st = states[tw]
        if st is None:
            continue
        zs, ng, caps = st
        gidx = pipe.window_groups(tw)
        R_ref, R_hat = pipe.window_matrix(tw, pipe.ref), pipe.window_matrix(tw, table)
        xI = solve_window(giff_costs(R_hat, gidx, zs, ng, BETA, fair), caps)
        xB = solve_window(R_hat, caps)
        D_hat = wf(zs, ng, gidx, R_hat, xI, fair) - wf(zs, ng, gidx, R_hat, xB, fair)
        D_ref = wf(zs, ng, gidx, R_ref, xI, fair) - wf(zs, ng, gidx, R_ref, xB, fair)
        b = envelope_radius(s_env, R_hat.size, DELTA) if s_env > 0 else 0.0
        rho = sfic_radius(zs, ng, gidx, R_hat, s_env, pipe.G, DELTA, metric) if s_env > 0 else 0.0
        mu = state_lower_bound(zs, ng, gidx, R_hat, b, pipe.G)
        max_resid = float(np.abs(R_hat - R_ref).max())
        rows.append(dict(noise=noise, metric=metric, partition=pipe.partition, sigma=sigma, seed=seed, window=tw,
                         n=len(gidx), trivial=bool((xI == xB).all()), D_hat=D_hat, D_ref=D_ref, b=b, mu=mu,
                         Lambda=lambda_t(zs, ng, gidx, pipe.G), rho=rho, max_resid=max_resid,
                         on_envelope=max_resid <= b, h_margin=sfih_margin(sigma, DELTA, wf(zs, ng, gidx, R_hat, xB,
                                                                                            fair))))
    return rows


def _fold_quantile(values: np.ndarray, delta: float) -> float:
    cal = np.sort(values)
    k = math.ceil((1 - delta) * (len(cal) + 1))
    return float(cal[k - 1]) if k <= len(cal) else np.inf


def calibrate(df: pd.DataFrame, delta: float = DELTA, multipliers: Iterable[float] = (0.5, 1.0, 2.0)) -> pd.DataFrame:
    """Add five-fold held-out gates: SFI-X (per cell), SFI-X held-out maximum, edge-calibrated SFI-C, SFI-C, oracle.

    SFI-X        threshold = conformal quantile of E over the other folds of the same cell (Eq. 19)
    SFI-X max    threshold = held-out maximum of E across partitions and windows at each (noise, metric, sigma)
    SFI-C edge   envelope b = held-out (1 - delta) quantile of the window's maximum prediction residual in the same
                 cell, with the original Lipschitz multiplier (extended-version App. C.5)
    """
    df = df.reset_index(drop=True).copy()
    df["E"] = df.D_hat - df.D_ref
    df["fold"] = df.seed % FOLDS
    thr = np.full(len(df), np.inf)
    b_edge = np.full(len(df), np.inf)
    for _, cell in df.groupby(CELL):
        for f in range(FOLDS):
            test, cal = cell.index[cell.fold == f], cell.fold != f
            thr[test] = _fold_quantile(cell.loc[cal, "E"].to_numpy(), delta)
            b_edge[test] = _fold_quantile(cell.loc[cal, "max_resid"].to_numpy(), delta)
    thr_max = np.full(len(df), np.inf)
    for _, block in df.groupby(["noise", "metric", "sigma"]):
        for f in range(FOLDS):
            test = block.index[block.fold == f]
            cal = block.loc[block.fold != f, "E"]
            thr_max[test] = cal.max() if len(cal) else np.inf
    nt = ~df.trivial
    df["rX"], df["rX_max"] = thr, thr_max
    df["X_acc"] = (df.D_hat >= df.rX) & nt
    # gate decision on every window; trivial windows count when the threshold is <= 0, as in the oracle column
    df["X_dec"] = df.D_hat >= df.rX
    df["Xmax_acc"] = (df.D_hat >= df.rX_max) & nt
    with np.errstate(invalid="ignore", divide="ignore"):
        rho_edge = np.where(df.b > 0, df.rho * b_edge / df.b, np.inf)
    df["Cedge_acc"] = (df.D_hat >= 2 * rho_edge) & nt
    for m in multipliers:
        df[f"Cm{m:g}_acc"] = (df.D_hat >= 2 * m * df.rho) & nt
    df["C_acc"] = df["Cm1_acc"]
    df["H_acc"] = (df.D_hat >= df.h_margin) & nt
    df["O_acc"] = (df.D_ref >= 0) & nt
    df["oracle_all"] = df.D_ref >= 0
    for g in ["X", "Xmax", "Cedge", "C", "H", "O"] + [f"Cm{m:g}" for m in multipliers]:
        df[f"{g}_harm"] = df[f"{g}_acc"] & (df.D_ref < 0)
    df["C_violation"] = df.C_acc & df.on_envelope & (df.D_ref < 0)
    return df


def summarize(df: pd.DataFrame, by: Tuple[str, ...] = ("noise", "metric", "sigma")) -> pd.DataFrame:
    """Pooled window rates (descriptive) with two coverage denominators: all windows and non-trivial windows."""
    g = df.groupby(list(by))
    nt = g.trivial.apply(lambda v: max(int((~v).sum()), 1))
    out: Dict[str, pd.Series] = {"windows": g.size(), "trivial": g.trivial.mean()}
    accs = ["X", "Xmax", "Cedge", "C", "H", "O"]
    accs += [c[:-4] for c in df.columns if c.startswith("Cm") and c.endswith("_acc")]
    for a in dict.fromkeys(accs):
        col = f"{a}_acc"
        out[f"{a}_cov_all"] = g[col].mean()
        out[f"{a}_cov_nontriv"] = g[col].sum() / nt
        if f"{a}_harm" in df:
            out[f"{a}_harm_all"] = g[f"{a}_harm"].mean()
    out["oracle_all"] = g.oracle_all.mean()
    if "X_dec" in df:
        out["X_dec_all"] = g.X_dec.mean()
    out["envelope_coverage"] = g.on_envelope.mean()
    out["C_violations"] = g.C_violation.sum()
    return pd.DataFrame(out).reset_index()


def seed_level(df: pd.DataFrame, by: Tuple[str, ...] = ("noise", "metric", "sigma")) -> pd.DataFrame:
    """Seed-level SFI-X harm and coverage (the inferential unit), with the worst partition."""
    s = df.groupby(list(by) + ["partition", "seed"]).agg(cov=("X_acc", "mean"), harm=("X_harm", "mean"),
                                                         oracle=("oracle_all", "mean")).reset_index()
    agg = s.groupby(list(by)).agg(cov=("cov", "mean"), cov_sd=("cov", "std"), harm=("harm", "mean"),
                                  oracle=("oracle", "mean")).reset_index()
    worst = s.groupby(list(by) + ["partition"]).harm.mean().groupby(list(by)).max().rename("harm_worst_partition")
    return agg.merge(worst.reset_index(), on=list(by))


def threshold_table(df: pd.DataFrame) -> Dict[Tuple, float]:
    """SFI-X thresholds keyed by (noise spec, partition, sigma, window, fold) for transfer to trajectories."""
    out = {}
    for (noise, part, sigma, tw, fold), v in df.groupby(["noise", "partition", "sigma", "window", "fold"]).rX:
        out[(noise[3:] if noise.startswith("nf:") else noise, part, sigma, tw, fold)] = float(v.iloc[0])
    return out
