"""Full 72-window trajectories of SFI and comparison policies: the SFI-H pilot and the extended-version suites.

Runs (configs/trajectories.yaml)
  sfih_pilot  base / GIFF / SFI-H under the paper's additive noise (the paper reports a five-seed pilot)
  grounded    base, GIFF, SFI-X Setting 2 (expanding window, ACI), adapted HCPI, oracle under data-grounded noise
  ext         adds the adapted external candidates (robust, ua_sample, ua_saa) and SFI-X on top of two of them
  ext_stress  the `ext` suite under i.i.d. noise at sigma = .2
  core        all gates including SFI-C and SFI-X Setting 1 (needs matched_protocol setting1 thresholds)
Per (spec, rms, partition, policy) the summary reports the paired advantage G(base) - G(policy) with a 95% paired-t
interval, the single-trajectory reversal rate (share of seeds with advantage < 0), erosion of GIFF's clean advantage,
relative risk cost, the change in the worst group's risk, and window coverage / harm (per non-trivial window).
Outputs: results/trajectories/<run>_raw.csv.gz and <run>_summary.csv.
"""
from __future__ import annotations

import json
import pickle
import time

import numpy as np
import pandas as pd

from sfi.data import TREATMENTS
from sfi.noise import make_table, paper_table, sd_for
from sfi.parallel import run_pool
from sfi.pipeline import BETA, eval_assignment, run_trajectory
from sfi.policies import SUITES, run_policy
from sfi.runner import ROOT, cached, factory, load_config, out_dir, pipelines, save_provenance, setup_logging, write_csv
from sfi.stats import bh, paired_summary


def job(task):
    suite, spec, part, rms, seed, thr_path, lam_path = task
    pipe = pipelines([part])[part]
    if spec in ("additive", "logit"):
        table = paper_table(pipe.ref, spec, rms, seed)
        SD = pd.DataFrame(np.full((len(pipe.ref), 4), rms), index=pipe.ref.index, columns=TREATMENTS)
    else:
        F = factory()
        table = make_table(F, spec, part, rms, seed)
        SD = pd.DataFrame(sd_for(F, spec, part, rms), index=F.index, columns=TREATMENTS)
    thr = cached("thr", lambda: pickle.loads((ROOT / thr_path).read_bytes()) if (ROOT / thr_path).exists() else {})
    lam = cached("lam", lambda: json.loads((ROOT / lam_path).read_text()) if (ROOT / lam_path).exists() else {})
    out = []
    for name, cand, gate in SUITES[suite]:
        t0 = time.time()
        r = run_policy(pipe, table, SD, cand, gate, rms, seed, thresholds=thr, thr_key=(spec, part, rms),
                       lam=lam.get(part, 0.5))
        r.update(policy=name, spec=spec, partition=part, rms=rms, seed=seed, secs=time.time() - t0)
        out.append(r)
    return out


def clean_advantages(parts) -> dict:
    f = ROOT / "results" / "table2_clean" / "table2.csv"
    if f.exists():
        t = pd.read_csv(f).set_index("partition")
        return t.clean_advantage.to_dict()
    out = {}
    for p, pipe in pipelines(list(parts)).items():
        gB = eval_assignment(pipe, run_trajectory(pipe, pipe.ref, 0.0).assign)[0]
        out[p] = gB - eval_assignment(pipe, run_trajectory(pipe, pipe.ref, BETA).assign)[0]
    return out


def summarize(df: pd.DataFrame, clean: dict) -> pd.DataFrame:
    keys = ["spec", "rms", "partition", "seed"]
    base = df[df.policy == "base"].set_index(keys)
    rows = []
    for (spec, rms, part, pol), g in df.groupby(["spec", "rms", "partition", "policy"]):
        g = g.set_index(keys)
        b = base.loc[g.index]
        s = paired_summary((b.gini - g.gini).to_numpy())
        nt = g.nontriv.sum()
        rows.append(dict(spec=spec, rms=rms, partition=part, policy=pol, n=s["n"], adv=s["mean"], lo=s["ci_low"],
                         hi=s["ci_high"], p=s["p_t"], reversal=s["backfire_rate"], sig_neg=bool(s["ci_high"] < 0),
                         erosion=1 - s["mean"] / clean[part] if pol == "giff" else np.nan,
                         risk_cost=float(((g.risk - b.risk) / b.risk).mean()),
                         worst_change=float((g.worst - b.worst).mean()),
                         coverage=float(g.accepted.sum() / nt) if nt else np.nan,
                         window_harm=float(g.harm.sum() / nt) if nt else np.nan))
    out = pd.DataFrame(rows)
    out["q_bh"] = bh(out.p.to_numpy())
    return out


def main() -> None:
    cfg = load_config("trajectories")
    setup_logging()
    t0 = time.time()
    d = out_dir(cfg)
    clean = clean_advantages(cfg.partitions)
    for name in cfg.run_list:
        r = cfg.runs[name]
        parts = r.get("partitions", cfg.partitions)
        tasks = [(r.suite, sp, p, float(x), k, cfg.thresholds, cfg.robust_lambda) for sp in r.specs for p in parts
                 for x in r.rms for k in range(r.get("seeds", cfg.seeds))]
        rows = [row for out in run_pool(job, tasks, cfg.workers) for row in out]
        raw = pd.DataFrame(rows).sort_values(["spec", "rms", "partition", "seed", "policy"])
        write_csv(raw, d / f"{name}_raw.csv.gz")
        write_csv(summarize(raw, clean), d / f"{name}_summary.csv")
    save_provenance(cfg, d, t0)


if __name__ == "__main__":
    main()
