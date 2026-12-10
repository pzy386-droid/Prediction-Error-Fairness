"""Non-GIFF synthetic allocation benchmark (extended-version App. C.9, Table 18); generator in sfi.synthetic.

Each (capacity, noise model, sigma, seed) draws a population and a noise realization; the risk-minimizing baseline and
the fairness candidate decide on the same noisy table. Gates are applied post hoc for every confidence level:
  SFI-C   static two-group margin 4b (extended-version App. A.8)
  SFI-X   five-fold held-out conformal margin on E = D_hat - D_ref within each (capacity, model, sigma, delta) cell
  oracle  D_ref >= 0
Outputs (results/synthetic_benchmark/): raw.csv.gz (instances), gates.csv.gz (instance x delta), summary.csv.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from sfi.gates import conformal_threshold
from sfi.parallel import run_pool
from sfi.runner import load_config, out_dir, save_provenance, setup_logging, write_csv
from sfi.synthetic import N_INDIVIDUALS, certified_margin, instance


def job(task):
    return instance(*task)


def apply_gates(raw: pd.DataFrame, deltas) -> pd.DataFrame:
    out = []
    for delta in deltas:
        g = raw.copy()
        g["delta"] = delta
        g["fold"] = g.seed % 5
        g["rC"] = [certified_margin(s, N_INDIVIDUALS, delta) for s in g.s_max]
        g["rX"] = np.inf
        for _, cell in g.groupby(["cap", "model", "sigma"]):
            for f in range(5):
                test = cell.index[cell.fold == f]
                g.loc[test, "rX"] = conformal_threshold((cell.D_hat - cell.D_ref)[cell.fold != f].to_numpy(), delta)
        nt = ~g.trivial
        g["C_acc"] = (g.D_hat >= g.rC) & nt
        g["X_acc"] = (g.D_hat >= g.rX) & nt
        g["O_acc"] = (g.D_ref >= 0) & nt
        g["ungated_harm"] = nt & (g.D_ref < 0)
        for a in ("C", "X", "O"):
            g[f"{a}_harm"] = g[f"{a}_acc"] & (g.D_ref < 0)
            g[f"{a}_gain"] = np.where(g[f"{a}_acc"], g.D_ref, 0.0)
        g["on_envelope"] = g.max_resid <= g.rC / 4
        g["C_violation"] = g.C_acc & g.on_envelope & (g.D_ref < 0)
        out.append(g)
    return pd.concat(out, ignore_index=True)


def main() -> None:
    cfg = load_config("synthetic_benchmark")
    setup_logging()
    t0 = time.time()
    tasks = [(float(c), m, float(s), k) for c in cfg.capacities for m in cfg.models for s in cfg.sigmas
             for k in range(cfg.seeds)]
    raw = pd.DataFrame(list(run_pool(job, tasks, cfg.workers, chunksize=20, maxtasksperchild=2000)))
    raw = raw.sort_values(["cap", "model", "sigma", "seed"]).reset_index(drop=True)
    gates = apply_gates(raw, list(cfg.deltas))
    keys = ["delta", "model", "cap", "sigma"]
    summ = gates.groupby(keys).agg(
        instances=("seed", "size"), SFI_C_cov=("C_acc", "mean"), SFI_X_cov=("X_acc", "mean"),
        oracle_cov=("O_acc", "mean"),
        SFI_C_harm=("C_harm", "mean"), SFI_X_harm=("X_harm", "mean"), ungated_harm=("ungated_harm", "mean"),
        SFI_C_gain=("C_gain", "mean"), SFI_X_gain=("X_gain", "mean"), oracle_gain=("O_gain", "mean"),
        ungated_gain=("D_ref", "mean"), risk_cost=("risk_cost", "mean"), C_violations=("C_violation", "sum"),
        envelope_coverage=("on_envelope", "mean")).reset_index()
    d = out_dir(cfg)
    write_csv(raw, d / "raw.csv.gz")
    write_csv(gates, d / "gates.csv.gz")
    write_csv(summ, d / "summary.csv")
    save_provenance(cfg, d, t0)


if __name__ == "__main__":
    main()
