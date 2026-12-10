"""Decision-time prediction-error models.

Paper models (Eq. 3 and the logit stress grid) draw noise column by column with numpy's default_rng(seed); this stream
reproduces the submitted figure source at sigma = .1 (backfire rates exactly, mean advantages to within .0002).

Data-grounded models (extended version, `NoiseFactory`) take their scales from the residual decomposition on observed
outcomes (experiments/residual_audit.py), read under classical error (p_hat = p + e):
s^2 = (Var(Y - p_hat) - E[p_hat (1 - p_hat)]) / 2, floored at 0 and shrunk toward the pooled value with N0 households of
prior weight. Only the received treatment is observed, so the scale fitted for treatment t is applied to column t for
every household. Every model is rescaled so that the population RMS of the per-entry SD equals the requested `rms`.

  iid        constant SD
  bin        SD by decile of the entry's own reference prediction (heteroskedastic profile)
  treatment  SD by treatment column (ES, TH, RRH, Prev)
  group      SD by the household's group in the audited partition
  combined   treatment x group (multiplicative), the main data-grounded model
  corr       iid with within-household correlation rho across the four treatments
  logit      additive noise on the logit scale, matched to the requested RMS on the probability scale
A suffix "+cf<m>" inflates counterfactual entries by m (sensitivity); "corr<rho>" sets the correlation.
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd

from .data import TREATMENTS

N0 = 200
EPS = 1e-6


def additive_table(ref: pd.DataFrame, sigma: float, seed: int) -> pd.DataFrame:
    """Eq. (3): R_hat = clip(R_ref + eps), eps ~ N(0, sigma^2) i.i.d. per entry."""
    if sigma == 0:
        return ref.copy()
    rng = np.random.default_rng(seed)
    out = ref.copy()
    for t in TREATMENTS:
        out[t] = np.clip(ref[t].to_numpy() + rng.normal(0.0, sigma, len(ref)), 0.0, 1.0)
    return out


def logit_table(ref: pd.DataFrame, sigma: float, seed: int) -> pd.DataFrame:
    """Logit stress grid: R_hat = sigmoid(logit(R_ref) + eps), eps ~ N(0, sigma^2)."""
    if sigma == 0:
        return ref.copy()
    rng = np.random.default_rng(seed)
    out = ref.copy()
    for t in TREATMENTS:
        p = np.clip(ref[t].to_numpy(), EPS, 1 - EPS)
        out[t] = 1.0 / (1.0 + np.exp(-(np.log(p / (1 - p)) + rng.normal(0.0, sigma, len(ref)))))
    return out


def paper_table(ref: pd.DataFrame, noise: str, sigma: float, seed: int) -> pd.DataFrame:
    """Dispatch for the paper's two noise families ("additive", "logit")."""
    if noise == "additive":
        return additive_table(ref, sigma, seed)
    if noise == "logit":
        return logit_table(ref, sigma, seed)
    raise ValueError(noise)


def clipping_rate(ref: pd.DataFrame, sigma: float, seed: int) -> float:
    """Share of additive-noise predictions that fall outside [0, 1] before clipping."""
    rng = np.random.default_rng(seed)
    out = 0
    for t in TREATMENTS:
        v = ref[t].to_numpy() + rng.normal(0.0, sigma, len(ref))
        out += int(((v < 0) | (v > 1)).sum())
    return out / (len(ref) * len(TREATMENTS))


def _classical_var(y: np.ndarray, p: np.ndarray) -> float:
    d = (y - p).var() - np.mean(p * (1 - p))
    return max(d, 0.0) / 2.0


class NoiseFactory:
    """Data-grounded error models fitted to the observed outcomes of received treatments."""

    def __init__(self, probs: pd.DataFrame, df: pd.DataFrame):
        p_tab = probs.set_index("HouseholdID")
        self.index = p_tab.index
        self.R = p_tab[TREATMENTS].to_numpy(float)
        self.orig = p_tab["Original"].to_numpy()
        phat = np.array([p_tab.at[h, o] for h, o in zip(p_tab.index, p_tab.Original)])
        y = p_tab.Outcome.to_numpy(float)
        self.pooled = _classical_var(y, phat)
        self.var_t: Dict[str, float] = {}
        for t in TREATMENTS:
            m = self.orig == t
            n = m.sum()
            self.var_t[t] = (n * _classical_var(y[m], phat[m]) + N0 * self.pooled) / (n + N0)
        self.edges = np.quantile(phat, np.linspace(0, 1, 11))
        dec = np.clip(np.searchsorted(self.edges, phat, side="right") - 1, 0, 9)
        self.var_bin = np.array([self._shrunk(y[dec == d], phat[dec == d]) for d in range(10)])
        self.hh = df.set_index("HouseholdID").loc[self.index]
        self.y, self.phat = y, phat
        self._gvar: Dict[str, np.ndarray] = {}

    def _shrunk(self, y: np.ndarray, p: np.ndarray) -> float:
        return (len(y) * _classical_var(y, p) + N0 * self.pooled) / (len(y) + N0)

    def group_var(self, part: str) -> np.ndarray:
        if part not in self._gvar:
            g = self.hh[part].fillna("Unknown").to_numpy()
            v = np.empty(len(g))
            for k in pd.unique(g):
                m = g == k
                v[m] = self._shrunk(self.y[m], self.phat[m])
            self._gvar[part] = v
        return self._gvar[part]

    def sd_matrix(self, model: str, part: str, rms: float, cf_mult: float = 1.0) -> np.ndarray:
        n = len(self.index)
        if model in ("iid", "corr", "logit"):
            sd = np.ones((n, 4))
        elif model == "bin":
            dec = np.clip(np.searchsorted(self.edges, self.R, side="right") - 1, 0, 9)
            sd = np.sqrt(self.var_bin[dec])
        elif model == "treatment":
            sd = np.tile(np.sqrt([self.var_t[t] for t in TREATMENTS]), (n, 1))
        elif model == "group":
            sd = np.tile(np.sqrt(self.group_var(part))[:, None], (1, 4))
        elif model == "combined":
            tv = np.array([self.var_t[t] for t in TREATMENTS])
            sd = np.sqrt(np.outer(self.group_var(part) / self.pooled, tv))
        else:
            raise ValueError(model)
        if cf_mult != 1.0:
            cf = np.array([[t != o for t in TREATMENTS] for o in self.orig])
            sd = np.where(cf, sd * cf_mult, sd)
        return sd * (rms / np.sqrt(np.mean(sd ** 2)))

    def table(self, model: str, part: str, rms: float, seed: int, cf_mult: float = 1.0,
              rho: float = 0.6) -> pd.DataFrame:
        """Noisy decision table (indexed by HouseholdID) for one seed; noise is drawn as one (n, 4) matrix."""
        if rms == 0:
            return pd.DataFrame(self.R.copy(), index=self.index, columns=TREATMENTS)
        rng = np.random.default_rng(seed)
        n = len(self.index)
        if model == "corr":
            z = np.sqrt(rho) * rng.normal(size=(n, 1)) + np.sqrt(1 - rho) * rng.normal(size=(n, 4))
            out = self.R + rms * z
        elif model == "logit":
            Rc = np.clip(self.R, 1e-4, 1 - 1e-4)
            slope = Rc * (1 - Rc)  # maps logit noise to the probability scale; match the RMS of the induced SD
            s_logit = rms / np.sqrt(np.mean(slope ** 2))
            out = 1 / (1 + np.exp(-(np.log(Rc / (1 - Rc)) + rng.normal(0, s_logit, size=(n, 4)))))
        else:
            out = self.R + rng.normal(size=(n, 4)) * self.sd_matrix(model, part, rms, cf_mult)
        return pd.DataFrame(np.clip(out, 0, 1), index=self.index, columns=TREATMENTS)

    def describe(self) -> dict:
        return dict(pooled_sd=float(np.sqrt(self.pooled)),
                    treatment_sd={t: float(np.sqrt(v)) for t, v in self.var_t.items()},
                    decile_sd=[float(np.sqrt(v)) for v in self.var_bin])


def parse_spec(spec: str) -> Tuple[str, dict]:
    """'combined', 'combined+cf1.5', 'corr0.3' -> (model, kwargs)."""
    kw: dict = {}
    if "+cf" in spec:
        spec, cf = spec.split("+cf")
        kw["cf_mult"] = float(cf)
    if spec.startswith("corr") and len(spec) > 4:
        kw["rho"] = float(spec[4:])
        spec = "corr"
    return spec, kw


def make_table(F: NoiseFactory, spec: str, part: str, rms: float, seed: int) -> pd.DataFrame:
    model, kw = parse_spec(spec)
    return F.table(model, part, rms, seed, **kw)


def sd_for(F: NoiseFactory, spec: str, part: str, rms: float) -> np.ndarray:
    """Per-entry predictive SD that uncertainty-aware candidates and gates are given (corr/logit use the iid SD)."""
    model, kw = parse_spec(spec)
    if model in ("corr", "logit"):
        model = "iid"
    return F.sd_matrix(model, part, rms, kw.get("cf_mult", 1.0)) if rms > 0 else np.zeros((len(F.index), 4))
