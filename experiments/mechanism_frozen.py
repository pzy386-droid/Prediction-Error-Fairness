"""Frozen clean-state mechanism audit: .0579 predicted vs .0577 observed top-two fairness-ranking flips,
96.9% allocation changes, margin ratio (extended-version Table 7), and Fig. 6 (binned Gaussian-predicted vs
observed flips; allocation flip rate and median margin ratio).

Every window keeps the clean GIFF pre-window state; only its predictions are perturbed (additive Eq. 3 noise).
Per-household statistics are household-weighted (summed over windows, then divided by the household count).
Outputs (results/mechanism_frozen/): raw.csv.gz (one row per window), summary.csv, flip_calibration.csv.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from sfi.data import TREATMENTS
from sfi.mechanism import FLIP_BINS, frozen_window
from sfi.noise import additive_table
from sfi.parallel import run_pool
from sfi.pipeline import BETA, run_trajectory
from sfi.runner import cached, load_config, out_dir, pipelines, save_provenance, setup_logging, write_csv

HH = ["C_Q", "C_F", "C_A", "flip_comb", "pred_comb", "flip_fair", "pred_fair", "flip_raw", "pred_raw"]


def job(task):
    part, sigma, seed = task
    pipe = pipelines([part])[part]
    clean = cached(f"clean_{part}", lambda: run_trajectory(pipe, pipe.ref, BETA))
    table = additive_table(pipe.ref, sigma, seed)
    rows = []
    for tw in range(pipe.nw):
        st = clean.states[tw]
        if st is None:
            continue
        zs, ng, caps = st
        hids = pipe.windows[tw]
        x0 = np.array([TREATMENTS.index(clean.assign[h]) for h in hids])
        r = frozen_window(pipe.window_matrix(tw, pipe.ref), pipe.window_matrix(tw, table), pipe.window_groups(tw),
                          zs, ng, caps, x0, sigma)
        r.update(partition=part, sigma=sigma, seed=seed, window=tw)
        rows.append(r)
    return rows


def summarize(raw: pd.DataFrame) -> pd.DataFrame:
    g = raw.groupby("sigma")
    out = pd.DataFrame({c: g[c].sum() / g.n.sum() for c in HH})
    out["any_change"] = g.any_change.mean()
    out["allocations"] = g.size()
    out["households"] = g.n.sum()
    out["margin_ratio_median"] = g.margin_ratio.median()
    out["margin_ratio_max"] = g.margin_ratio.max()
    out["share_ratio_below_0.1"] = g.margin_ratio.apply(lambda v: float((v < 0.1).mean()))
    out["one_minus_C_F"] = 1 - out.C_F
    return out.reset_index()


def calibration(raw: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for sigma, d in raw.groupby("sigma"):
        for b in range(len(FLIP_BINS) - 1):
            n = d[f"bin{b}_n"].sum()
            if n:
                rows.append(dict(sigma=sigma, bin_low=FLIP_BINS[b], bin_high=FLIP_BINS[b + 1], households=int(n),
                                 predicted=d[f"bin{b}_pred"].sum() / n, observed=d[f"bin{b}_obs"].sum() / n))
    return pd.DataFrame(rows)


def main() -> None:
    cfg = load_config("mechanism_frozen")
    setup_logging()
    t0 = time.time()
    tasks = [(p, float(s), k) for p in cfg.partitions for s in cfg.sigmas for k in range(cfg.seeds)]
    raw = pd.DataFrame([r for rows in run_pool(job, tasks, cfg.workers, maxtasksperchild=20) for r in rows])
    raw = raw.sort_values(["partition", "sigma", "seed", "window"])
    d = out_dir(cfg)
    write_csv(raw, d / "raw.csv.gz")
    write_csv(summarize(raw), d / "summary.csv")
    write_csv(calibration(raw), d / "flip_calibration.csv")
    save_provenance(cfg, d, t0)
    print(summarize(raw).to_string(index=False, float_format=lambda v: f"{v:.4g}"))


if __name__ == "__main__":
    main()
