"""Metric sensitivity (extended-version Fig. 8): is backfire a peculiarity of Gini?

GIFF optimizes the fairness gain of metric M (negative Gini, negative group-risk variance, maximin, proportional
fairness) and both policies are scored with the same M on the reference table. Objective scales are incomparable, so
the summary reports the mean sign of the paired advantage S_M(GIFF) - S_M(baseline), from -1 to +1.
Outputs (results/metric_sensitivity/): raw.csv.gz, summary.csv.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from sfi.fairness import FAIRNESS
from sfi.noise import additive_table
from sfi.parallel import run_pool
from sfi.pipeline import BETA, group_means, run_trajectory
from sfi.runner import load_config, out_dir, pipelines, save_provenance, setup_logging, write_csv


def job(task):
    metric, part, sigma, seed = task
    pipe = pipelines([part])[part]
    fair = FAIRNESS[metric]
    table = additive_table(pipe.ref, sigma, seed)
    sB = fair(np.array(list(group_means(pipe, run_trajectory(pipe, table, 0.0, fair).assign).values())))
    sI = fair(np.array(list(group_means(pipe, run_trajectory(pipe, table, BETA, fair).assign).values())))
    return dict(metric=metric, partition=part, sigma=sigma, seed=seed, S_base=sB, S_giff=sI, advantage=sI - sB)


def main() -> None:
    cfg = load_config("metric_sensitivity")
    setup_logging()
    t0 = time.time()
    tasks = [(m, p, float(s), k) for m in cfg.metrics for p in cfg.partitions for s in cfg.sigmas
             for k in range(1 if s == 0 else cfg.seeds)]
    raw = pd.DataFrame(list(run_pool(job, tasks, cfg.workers))).sort_values(["metric", "partition", "sigma", "seed"])
    summ = raw.groupby(["metric", "partition", "sigma"]).agg(
        mean_sign=("advantage", lambda v: float(np.sign(v).mean())), mean_advantage=("advantage", "mean"),
        backfire_rate=("advantage", lambda v: float((v < 0).mean())), n=("advantage", "size")).reset_index()
    d = out_dir(cfg)
    write_csv(raw, d / "raw.csv.gz")
    write_csv(summ, d / "summary.csv")
    save_provenance(cfg, d, t0)


if __name__ == "__main__":
    main()
