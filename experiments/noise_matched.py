"""Fig. 3, extended-version Tables 5-6 and Fig. 5, realistic-noise audit, clipping rates, and stage agreement (Fig. 2b).

For each (partition, sigma, seed), the baseline (beta = 0) and GIFF (beta = .3) decide on the same noisy table over
all 72 windows, each evolving its own state; both final allocations are scored on R^ref (Eq. 4). Stage agreement
compares the noisy GIFF run with the clean GIFF run (C_Q, C_F, C_A of Eqs. 9-11).
Outputs (results/noise_matched/): raw.csv.gz (one row per paired seed), summary.csv (paired-t, Wilcoxon, BH q-values
within each grid), clipping.csv.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from sfi.noise import clipping_rate, make_table, paper_table
from sfi.parallel import run_pool
from sfi.pipeline import BETA, agreement, eval_assignment, run_trajectory
from sfi.runner import cached, factory, load_config, out_dir, pipelines, save_provenance, setup_logging, write_csv
from sfi.stats import bh, paired_summary


def table_for(pipe, noise: str, sigma: float, seed: int) -> pd.DataFrame:
    if noise.startswith("nf:"):
        return make_table(factory(), noise[3:], pipe.partition, sigma, seed)
    return paper_table(pipe.ref, noise, sigma, seed)


def job(task):
    grid, noise, part, sigma, seed = task
    pipe = pipelines([part])[part]
    clean = cached(f"clean_{part}", lambda: run_trajectory(pipe, pipe.ref, BETA, trace=True))
    table = table_for(pipe, noise, sigma, seed)
    tB = run_trajectory(pipe, table, 0.0)
    tI = run_trajectory(pipe, table, BETA, trace=True)
    gB, rB = eval_assignment(pipe, tB.assign)
    gI, rI = eval_assignment(pipe, tI.assign)
    return dict(grid=grid, noise=noise, partition=part, sigma=sigma, seed=seed, G_base=gB, G_giff=gI,
                risk_base=rB, risk_giff=rI, advantage=gB - gI, risk_cost=(rI - rB) / rB,
                C_Q=agreement(clean.raw_best, tI.raw_best), C_F=agreement(clean.fair_best, tI.fair_best),
                C_A=agreement(clean.assign, tI.assign))


def summarize(raw: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (grid, noise, part, sigma), d in raw.groupby(["grid", "noise", "partition", "sigma"]):
        s = paired_summary(d.advantage.to_numpy())
        s.update(grid=grid, noise=noise, partition=part, sigma=sigma, risk_cost=d.risk_cost.mean(),
                 C_Q=d.C_Q.mean(), C_F=d.C_F.mean(), C_A=d.C_A.mean())
        rows.append(s)
    out = pd.DataFrame(rows)
    out["q_t"] = np.nan
    out["q_wilcoxon"] = np.nan
    for idx in out.groupby("grid").groups.values():
        out.loc[idx, "q_t"] = bh(out.loc[idx, "p_t"].to_numpy())
        out.loc[idx, "q_wilcoxon"] = bh(out.loc[idx, "p_wilcoxon"].to_numpy())
    out["negative_after_bh"] = (out["mean"] < 0) & (out.q_t < 0.05) & (out.q_wilcoxon < 0.05)
    cols = ["grid", "noise", "partition", "sigma", "n", "mean", "ci_low", "ci_high", "p_t", "q_t", "p_wilcoxon",
            "q_wilcoxon", "negative_after_bh", "win_rate", "backfire_rate", "risk_cost", "C_Q", "C_F", "C_A"]
    return out[cols].sort_values(["grid", "partition", "sigma"])


def main() -> None:
    cfg = load_config("noise_matched")
    setup_logging()
    t0 = time.time()
    tasks = [(g, spec.noise, p, float(s), k) for g, spec in cfg.grids.items() for p in cfg.partitions
             for s in spec.sigmas for k in range(cfg.seeds)]
    rows = list(run_pool(job, tasks, cfg.workers))
    raw = pd.DataFrame(rows).sort_values(["grid", "partition", "sigma", "seed"])
    d = out_dir(cfg)
    write_csv(raw, d / "raw.csv.gz")
    write_csv(summarize(raw), d / "summary.csv")
    ref = pipelines(list(cfg.partitions)[:1])[cfg.partitions[0]].ref
    sig = sorted({float(s) for g in cfg.grids.values() if g.noise == "additive" for s in g.sigmas})
    clip = pd.DataFrame([dict(sigma=s, clipping_rate=np.mean([clipping_rate(ref, s, k) for k in range(cfg.seeds)]))
                         for s in sig])
    write_csv(clip, d / "clipping.csv")
    save_provenance(cfg, d, t0)


if __name__ == "__main__":
    main()
