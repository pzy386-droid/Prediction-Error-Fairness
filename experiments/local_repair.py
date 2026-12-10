"""Local repairs do not repair the final decision: 50-seed Children ablation (extended-version Table 8 and Fig. 7).

Baseline, GIFF, the action-level LCB (kappa = .1, eta0 = .1), and soft gating (r0 = 1/sqrt(3)) run full trajectories on
the same noisy table; the repairs are re-implemented from the original lcb_soft_gating code on the aliasing-fixed
pipeline. Stage agreements are measured against the clean GIFF run.
Outputs (results/local_repair/): raw.csv.gz, summary.csv (mean Gini, paired advantage over the baseline with 95%
paired-t intervals, C_Q / C_F / C_A, and each repair's paired difference from GIFF).
"""
from __future__ import annotations

import time

import pandas as pd

from sfi.mechanism import repair_trajectory
from sfi.noise import additive_table
from sfi.parallel import run_pool
from sfi.runner import cached, load_config, out_dir, pipelines, save_provenance, setup_logging, write_csv
from sfi.stats import paired_summary

METHODS = ("baseline", "giff", "lcb", "soft")


def job(task):
    part, sigma, seed = task
    pipe = pipelines([part])[part]
    clean = cached(f"clean_{part}", lambda: repair_trajectory(pipe, pipe.ref, 0.0, "giff")[1])
    table = additive_table(pipe.ref, sigma, seed)
    rows = []
    for m in METHODS:
        r, _ = repair_trajectory(pipe, table, sigma, m, clean=clean)
        r.update(partition=part, sigma=sigma, seed=seed, method=m)
        rows.append(r)
    return rows


def summarize(raw: pd.DataFrame) -> pd.DataFrame:
    wide = raw.pivot_table(index=["sigma", "seed"], columns="method", values="gini")
    rows = []
    for (sigma, method), d in raw.groupby(["sigma", "method"]):
        w = wide.loc[sigma]
        adv = paired_summary((w["baseline"] - w[method]).to_numpy())
        vs_giff = paired_summary((w["giff"] - w[method]).to_numpy()) if method != "giff" else {}
        rows.append(dict(sigma=sigma, method=method, gini=d.gini.mean(), risk=d.risk.mean(),
                         advantage=adv["mean"], adv_ci_low=adv["ci_low"], adv_ci_high=adv["ci_high"],
                         minus_giff_gini=vs_giff.get("mean"), minus_giff_ci_low=vs_giff.get("ci_low"),
                         minus_giff_ci_high=vs_giff.get("ci_high"), C_Q=d.C_Q.mean(), C_F=d.C_F.mean(),
                         C_A=d.C_A.mean()))
    return pd.DataFrame(rows)


def main() -> None:
    cfg = load_config("local_repair")
    setup_logging()
    t0 = time.time()
    tasks = [(cfg.partition, float(s), k) for s in cfg.sigmas for k in range(cfg.seeds)]
    raw = pd.DataFrame([r for rows in run_pool(job, tasks, cfg.workers, maxtasksperchild=20) for r in rows])
    raw = raw.sort_values(["sigma", "seed", "method"])
    d = out_dir(cfg)
    write_csv(raw, d / "raw.csv.gz")
    write_csv(summarize(raw), d / "summary.csv")
    save_provenance(cfg, d, t0)
    print(summarize(raw).to_string(index=False, float_format=lambda v: f"{v:.5f}"))


if __name__ == "__main__":
    main()
