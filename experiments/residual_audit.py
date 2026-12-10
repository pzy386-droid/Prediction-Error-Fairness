"""Realistic error scale from a residual decomposition on observed outcomes (Experiments; extended version).

For households with an observed outcome Y under the treatment they received, with p_hat = R_ref[h, Original]:
  Delta = Var(Y - p_hat) - E[p_hat (1 - p_hat)].
Under classical error (p_hat = p + e): Delta = 2 s^2, so s = sqrt(Delta / 2) (the paper's .069); reading Delta = s^2
without the correction gives sqrt(Delta) (.097). Under a calibrated predictor Delta = 0, so the two moments do not
identify the error; counterfactual entries are never identified. Rows are reported per treatment, risk decile, and
group, with household-bootstrap 95% intervals, plus a logistic recalibration of Y on logit(p_hat).
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from sfi.data import PARTITIONS, TREATMENTS, load_data
from sfi.runner import load_config, out_dir, save_provenance, setup_logging, write_csv


def stats(y: np.ndarray, p: np.ndarray) -> dict:
    r = y - p
    delta = r.var() - np.mean(p * (1 - p))
    return dict(n=len(y), mean_resid=r.mean(), var_resid=r.var(), e_p1p=np.mean(p * (1 - p)), delta=delta,
                s_classical=np.sqrt(max(delta, 0) / 2), s_naive=np.sqrt(max(delta, 0)))


def boot(y: np.ndarray, p: np.ndarray, rng: np.random.Generator, B: int) -> np.ndarray:
    out = np.empty((B, 2))
    for b in range(B):
        i = rng.integers(0, len(y), len(y))
        d = (y[i] - p[i]).var() - np.mean(p[i] * (1 - p[i]))
        out[b] = (np.sqrt(max(d, 0) / 2), np.sqrt(max(d, 0)))
    return np.percentile(out, [2.5, 97.5], axis=0)


def main() -> None:
    cfg = load_config("residual_audit")
    setup_logging()
    t0 = time.time()
    rng = np.random.default_rng(cfg.seed)
    probs, df, _ = load_data()
    p_tab = probs.set_index("HouseholdID")
    p = np.array([p_tab.at[h, o] for h, o in zip(p_tab.index, p_tab.Original)])
    y = p_tab.Outcome.to_numpy(float)

    def row(label: str, level: str, m: np.ndarray) -> dict:
        s = stats(y[m], p[m])
        if m.sum() >= 30:
            ci = boot(y[m], p[m], rng, cfg.bootstrap)
            s.update(classical_lo=ci[0, 0], classical_hi=ci[1, 0], naive_lo=ci[0, 1], naive_hi=ci[1, 1])
        s.update(by=label, level=level)
        return s

    rows = [row("overall", "all", np.ones(len(y), bool))]
    rows += [row("received_treatment", t, (p_tab.Original == t).to_numpy()) for t in TREATMENTS]
    dec = pd.qcut(p, 10, labels=False)
    rows += [row("risk_decile", f"d{d}({p[dec == d].min():.2f}-{p[dec == d].max():.2f})", dec == d) for d in range(10)]
    hh = df.set_index("HouseholdID")
    for part in PARTITIONS:
        g = hh.loc[p_tab.index, part].fillna("Unknown").to_numpy()
        rows += [row(part, str(k), g == k) for k in pd.unique(g)]
    res = pd.DataFrame(rows)
    lp = np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
    X = np.c_[np.ones_like(lp), lp]
    w = np.zeros(2)
    for _ in range(50):  # Newton steps of a logistic recalibration
        mu = 1 / (1 + np.exp(-X @ w))
        w = w + np.linalg.solve(X.T @ (X * (mu * (1 - mu))[:, None]), X.T @ (y - mu))
    d = out_dir(cfg)
    write_csv(res, d / "residual_audit.csv")
    (d / "calibration.txt").write_text(f"intercept={w[0]:.4f} slope={w[1]:.4f}\n")
    save_provenance(cfg, d, t0)
    print(res[["by", "level", "n", "var_resid", "e_p1p", "mean_resid", "s_classical", "s_naive"]].head(5)
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
