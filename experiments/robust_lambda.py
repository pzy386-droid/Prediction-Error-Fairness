"""Calibrate the adapted robust-egalitarian candidate (after Lobo et al. 2024) to GIFF's clean risk cost.

For each partition, clean trajectories always deploy the robust candidate with weight lam on the worst-group mean; the
lam whose relative risk cost is closest to GIFF's (Table 2) is kept, so later comparisons are made at matched utility
cost. A coarse grid showed the risk cost jumps between .9 and 1, hence the fine grid below.
Outputs (results/robust_lambda/): robust_lambda.json, robust_lambda_grid.csv.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from sfi.data import TREATMENTS
from sfi.parallel import run_pool
from sfi.pipeline import BETA, eval_assignment, run_trajectory
from sfi.policies import run_policy
from sfi.runner import load_config, out_dir, pipelines, save_provenance, setup_logging, write_csv


def job(task):
    part, lam = task
    pipe = pipelines([part])[part]
    zero = pd.DataFrame(np.zeros((len(pipe.ref), 4)), index=pipe.ref.index, columns=TREATMENTS)
    r = run_policy(pipe, pipe.ref, zero, "robust", "none", 0.0, 0, lam=lam)
    return dict(partition=part, lam=lam, gini=r["gini"], risk=r["risk"], worst=r["worst"])


def main() -> None:
    cfg = load_config("robust_lambda")
    setup_logging()
    t0 = time.time()
    grid = pd.DataFrame(list(run_pool(job, [(p, float(l)) for p in cfg.partitions for l in cfg.lambdas], cfg.workers,
                                      maxtasksperchild=10)))
    best, parts = {}, []
    for p, pipe in pipelines(list(cfg.partitions)).items():
        gB, rB = eval_assignment(pipe, run_trajectory(pipe, pipe.ref, 0.0).assign)
        gI, rI = eval_assignment(pipe, run_trajectory(pipe, pipe.ref, BETA).assign)
        sub = grid[grid.partition == p].copy()
        sub["risk_cost"] = (sub.risk - rB) / rB
        sub["gini_adv"] = gB - sub.gini
        sub["giff_risk_cost"], sub["giff_gini_adv"] = (rI - rB) / rB, gB - gI
        best[p] = float(sub.loc[(sub.risk_cost - sub.giff_risk_cost).abs().idxmin(), "lam"])
        parts.append(sub)
    d = out_dir(cfg)
    write_csv(pd.concat(parts).sort_values(["partition", "lam"]), d / "robust_lambda_grid.csv")
    (d / "robust_lambda.json").write_text(json.dumps(best, indent=1))
    save_provenance(cfg, d, t0)
    print("chosen lambda:", best)


if __name__ == "__main__":
    main()
