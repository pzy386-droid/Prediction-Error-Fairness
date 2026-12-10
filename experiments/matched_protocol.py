"""Direct certificate evaluation in the matched protocol: Fig. 4 and extended-version Tables 9-12
(Gini and logit grids, three fairness objectives, and Setting 1 under data-grounded noise).

Blocks (configs/matched_protocol.yaml)
  main          Gini, six partitions, fine additive grid plus stress grid (SFI-C, SFI-X, held-out max, edge-calibrated
                SFI-C, radius multipliers m = .5 / 1 / 2, SFI-H margin, oracle, certificate logs)
  logit         logit stress grid (SFI-C envelope scale sigma / 4)
  cross_metric  variance and maximin on Children, Gender, PrimaryRace (Gini cells come from `main`)
  setting1      data-grounded noise models (extended version); thresholds are saved for trajectories.py (gate sfi_x_s1)
Outputs per block (results/matched_protocol/): <block>_raw.csv.gz (one row per window), <block>_summary.csv (pooled,
descriptive), <block>_seed_level.csv (inferential unit), and setting1_thresholds.pkl.
"""
from __future__ import annotations

import gc
import pickle
import time

import pandas as pd

from sfi.matched import calibrate, seed_level, summarize, threshold_table, window_rows
from sfi.parallel import run_pool
from sfi.pipeline import run_trajectory
from sfi.runner import cached, factory, load_config, out_dir, pipelines, save_provenance, setup_logging, write_csv


def job(task) -> pd.DataFrame:
    noise, metric, part, sigma, seed = task
    pipe = pipelines([part])[part]
    states = cached(f"base_states_{part}", lambda: run_trajectory(pipe, pipe.ref, 0.0).states)
    fac = factory() if noise.startswith("nf:") else None
    return pd.DataFrame(window_rows(pipe, states, noise, sigma, seed, metric, fac))


def main() -> None:
    cfg = load_config("matched_protocol")
    setup_logging()
    t0 = time.time()
    d = out_dir(cfg)
    for name in cfg.run_blocks:
        b = cfg.blocks[name]
        tasks = [(nz, m, p, float(s), k) for nz in b.noises for m in b.metrics for p in b.partitions
                 for s in b.sigmas for k in range(cfg.seeds)]
        if cfg.from_raw:  # recalibrate and resummarize the saved window rows without re-running the windows
            raw = pd.read_csv(d / f"{name}_raw.csv.gz", float_precision="round_trip")
        else:
            raw = pd.concat(list(run_pool(job, tasks, cfg.workers, chunksize=2)), ignore_index=True)
        raw = calibrate(raw.sort_values(["noise", "metric", "partition", "sigma", "seed", "window"]))
        if not cfg.from_raw:
            write_csv(raw, d / f"{name}_raw.csv.gz")
        write_csv(summarize(raw), d / f"{name}_summary.csv")
        write_csv(seed_level(raw), d / f"{name}_seed_level.csv")
        if name == "setting1":
            with open(d / "setting1_thresholds.pkl", "wb") as f:
                pickle.dump(threshold_table(raw), f)
        del raw
        gc.collect()
    save_provenance(cfg, d, t0)


if __name__ == "__main__":
    main()
