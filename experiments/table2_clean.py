"""Table 2: clean (sigma = 0) GIFF trade-off at beta = .3 for the six partitions.

Output: results/table2_clean/table2.csv with baseline and GIFF reference Gini, Gini reduction, and risk cost.
"""
from __future__ import annotations

import time

import pandas as pd

from sfi.pipeline import BETA, eval_assignment, run_trajectory
from sfi.runner import load_config, out_dir, pipelines, save_provenance, setup_logging, write_csv


def main() -> None:
    cfg = load_config("table2_clean")
    setup_logging()
    t0 = time.time()
    rows = []
    for part, pipe in pipelines(list(cfg.partitions)).items():
        gB, rB = eval_assignment(pipe, run_trajectory(pipe, pipe.ref, 0.0).assign)
        gI, rI = eval_assignment(pipe, run_trajectory(pipe, pipe.ref, BETA).assign)
        rows.append(dict(partition=part, gini_base=gB, gini_giff=gI, clean_advantage=gB - gI,
                         gini_reduction_pct=100 * (gB - gI) / gB, risk_base=rB, risk_giff=rI,
                         risk_cost_pct=100 * (rI - rB) / rB))
    d = out_dir(cfg)
    write_csv(pd.DataFrame(rows), d / "table2.csv")
    save_provenance(cfg, d, t0)
    print(pd.DataFrame(rows).to_string(index=False, float_format=lambda v: f"{v:.6f}"))


if __name__ == "__main__":
    main()
