"""Why the adapted HCPI-style gate fails where SFI-X does not (extended-version diagnostic).

Per window of base, GIFF, oracle, and HCPI trajectories on the same noisy table, the estimation error of the advantage
E = D_hat - D_ref is split into
  E_window = D_hat - D_ref_zs   current-window prediction error at the decision-time (noisy) state
  E_state  = D_ref_zs - D_ref   error of the group state accumulated from earlier noisy decisions
HCPI's parametric bootstrap only covers E_window; SFI-X calibrates D_hat - D_ref, which includes E_state.
Outputs (results/hcpi_diagnostic/): <partition>_trace.csv.gz and summary.csv.
"""
from __future__ import annotations

import time

import pandas as pd

from sfi.data import TREATMENTS
from sfi.noise import make_table, sd_for
from sfi.policies import DELTA, run_policy
from sfi.runner import factory, load_config, out_dir, pipelines, save_provenance, setup_logging, write_csv

POLICIES = (("giff", "giff", "none"), ("oracle", "giff", "oracle"), ("hcpi", "giff", "hcpi"))


def summarize(tr: pd.DataFrame) -> pd.DataFrame:
    nt = tr[~tr.trivial.astype(bool)].copy()
    nt["harmful"] = nt.accepted.astype(bool) & (nt.D_ref < 0)
    nt["E_window"], nt["E_state"] = nt.D_hat - nt.D_ref_zs, nt.D_ref_zs - nt.D_ref
    rows = []
    for (part, pol), g in nt.groupby(["partition", "policy"]):
        acc = g[g.accepted.astype(bool)]
        r = dict(partition=part, policy=pol, nontrivial_windows=len(g), acceptance=g.accepted.mean(),
                 window_harm=g.harmful.mean(),
                 accepted_harmful_share=float((acc.D_ref < 0).mean()) if len(acc) else None,
                 mean_E_window_accepted=acc.E_window.mean(), mean_E_state_accepted=acc.E_state.mean(),
                 sd_E_window=g.E_window.std(), sd_E_state=g.E_state.std())
        if pol == "hcpi":
            h = g.dropna(subset=["lcb"])
            r.update(lcb_covers_D_ref=float((h.lcb <= h.D_ref).mean()),
                     lcb_covers_D_ref_zs=float((h.lcb <= h.D_ref_zs).mean()),
                     nominal=1 - DELTA, accepted_positive_at_noisy_state=float((acc.D_ref_zs > 0).mean()))
        rows.append(r)
    return pd.DataFrame(rows)


def main() -> None:
    cfg = load_config("hcpi_diagnostic")
    setup_logging()
    t0 = time.time()
    d = out_dir(cfg)
    F = factory()
    traces = []
    for part in cfg.partitions:
        pipe = pipelines([part])[part]
        for seed in range(cfg.seeds):
            table = make_table(F, cfg.spec, part, cfg.rms, seed)
            SD = pd.DataFrame(sd_for(F, cfg.spec, part, cfg.rms), index=F.index, columns=TREATMENTS)
            for name, cand, gate in POLICIES:
                tr = run_policy(pipe, table, SD, cand, gate, cfg.rms, seed, trace=True)["trace"]
                tr.insert(0, "policy", name)
                tr.insert(0, "seed", seed)
                tr.insert(0, "partition", part)
                traces.append(tr)
    tr = pd.concat(traces, ignore_index=True)
    write_csv(tr, d / "trace.csv.gz")
    write_csv(summarize(tr), d / "summary.csv")
    save_provenance(cfg, d, t0)
    print(summarize(tr).T.to_string())


if __name__ == "__main__":
    main()
