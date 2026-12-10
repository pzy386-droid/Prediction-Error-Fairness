"""Fig. 2a / supplement Fig. 1a: bias-deviation order separation in a smooth negative-variance map (Prop. 1).

Output: results/order_separation/order_separation.csv with mean bias, realization SD, the exact bias, and the fitted
log-log orders (paper: 2.033 for |bias| and 1.003 for SD). See sfi.mechanism.order_separation for the map.
"""
from __future__ import annotations

import time

import pandas as pd

from sfi.mechanism import order_separation
from sfi.runner import load_config, out_dir, save_provenance, setup_logging, write_csv


def main() -> None:
    cfg = load_config("order_separation")
    setup_logging()
    t0 = time.time()
    sig = [float(s) for s in cfg.sigmas]
    bias, sd, theo, ob, osd = order_separation(sig, draws=cfg.draws, seed=cfg.seed, n_groups=cfg.n_groups,
                                               deviation=cfg.deviation)
    out = pd.DataFrame(dict(sigma=sig, mean_bias=bias, abs_mean_bias=abs(bias), realization_sd=sd,
                            theoretical_bias=theo, samples=cfg.draws, fitted_bias_order=ob,
                            fitted_dispersion_order=osd))
    d = out_dir(cfg)
    write_csv(out, d / "order_separation.csv")
    save_provenance(cfg, d, t0)
    print(out.to_string(index=False, float_format=lambda v: f"{v:.4g}"))


if __name__ == "__main__":
    main()
