"""Full 72-window trajectories of gated policies (SFI-H, SFI-C, SFI-X settings 1 and 2, oracle, adapted HCPI).

Every policy evolves its own decision-time group state from the same noisy table (paired across policies) and is scored
by the reference final group Gini and mean predicted re-entry. A gated policy builds x^B and a candidate x^C from the
same noisy window and commits x^C only if the gate accepts.

Gates
  none        always deploy the candidate
  oracle      accept iff the reference advantage D_ref > 0 (offline upper bound; not deployable)
  sfi_h       SFI-H, extended-version App. C.8
  sfi_c       SFI-C with the radius of Eqs. (14)-(16)
  sfi_x_s1    SFI-X Setting 1: thresholds from the matched protocol (fixed baseline-history states), transferred
  sfi_x_exp   SFI-X Setting 2: split-conformal quantile of the errors of all PAST windows of this trajectory
  sfi_x_slide Setting 2 with the last 24 windows only
  sfi_x_aci   Setting 2 with adaptive conformal inference, gamma = .05
  hcpi        adapted from Thomas et al. (2015): accept iff the delta-quantile of a parametric bootstrap of the
              advantage is >= 0; uses no reference labels
Setting-2 labels (reference-scored advantages of BOTH candidates) are revealed after each window closes: in simulation
through R_ref, in deployment only through a reference model or off-policy estimates.
"""
from __future__ import annotations

import json
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from .candidates import build_candidate
from .data import TREATMENTS
from .gates import aci_update, bootstrap_advantage, conformal_threshold, sfic_radius, sfih_margin
from .pipeline import Pipeline, eval_assignment, group_means, proportional_counts, solve_window, update_state
from .pipeline import window_fairness as wf

DELTA, GAMMA_ACI, SLIDE = 0.1, 0.05, 24

SUITES = {
    "sfih_pilot": [("base", "base", "none"), ("giff", "giff", "none"), ("sfi_h", "giff", "sfi_h")],
    "grounded": [("base", "base", "none"), ("giff", "giff", "none"), ("sfi_x_exp", "giff", "sfi_x_exp"),
                 ("sfi_x_aci", "giff", "sfi_x_aci"), ("hcpi", "giff", "hcpi"), ("oracle", "giff", "oracle")],
    "core": [("base", "base", "none"), ("giff", "giff", "none"), ("sfi_h", "giff", "sfi_h"), ("sfi_c", "giff", "sfi_c"),
             ("sfi_x_s1", "giff", "sfi_x_s1"), ("sfi_x_exp", "giff", "sfi_x_exp"),
             ("sfi_x_slide", "giff", "sfi_x_slide"), ("sfi_x_aci", "giff", "sfi_x_aci"), ("hcpi", "giff", "hcpi"),
             ("oracle", "giff", "oracle")],
    "ext": [("base", "base", "none"), ("giff", "giff", "none"), ("sfi_x_exp", "giff", "sfi_x_exp"),
            ("hcpi", "giff", "hcpi"), ("robust", "robust", "none"), ("robust_sfi_x_exp", "robust", "sfi_x_exp"),
            ("ua_sample", "ua_sample", "none"), ("ua_saa", "ua_saa", "none"),
            ("ua_saa_sfi_x_exp", "ua_saa", "sfi_x_exp")],
}


def run_policy(pipe: Pipeline, table: pd.DataFrame, SD_tab: pd.DataFrame, cand_kind: str, gate: str, rms: float,
               seed: int, thresholds: Optional[Dict[Tuple, float]] = None, thr_key: Tuple = (),
               lam: float = 0.5, trace: bool = False) -> dict:
    """One trajectory; returns final reference Gini/risk/group means and window-level gate statistics.

    With trace=True the result also holds a per-window DataFrame that separates the estimation error of the advantage
    into current-window error (D_hat - D_ref_zs) and accumulated state error (D_ref_zs - D_ref).
    """
    G = pipe.G
    counts_running = dict(pipe.counts_total)
    zs, ng = np.zeros(G), np.zeros(G)  # decision-time state (noisy values of the chosen treatments)
    zr, nr = np.zeros(G), np.zeros(G)  # reference-evaluated state of the same decisions (labels / oracle only)
    assign: Dict[int, str] = {}
    rng = np.random.default_rng(10_000 + seed)
    errs: list = []
    alpha = DELTA
    nontriv = accepted = harm = 0
    acc_gain = 0.0
    rows = []
    for tw in range(pipe.nw):
        hids = pipe.windows[tw]
        if len(hids) == 0:
            continue
        R_hat, R_ref = pipe.window_matrix(tw, table), pipe.window_matrix(tw, pipe.ref)
        SD = SD_tab.loc[hids].to_numpy()
        gidx = pipe.window_groups(tw)
        caps = proportional_counts(counts_running, len(hids))
        if cand_kind == "base":
            x = solve_window(R_hat, caps)
        else:
            xB = solve_window(R_hat, caps)
            xC = build_candidate(cand_kind, R_hat, SD, gidx, zs, ng, caps, rng, G, lam)
            trivial = bool((xC == xB).all())
            D_hat = wf(zs, ng, gidx, R_hat, xC) - wf(zs, ng, gidx, R_hat, xB)
            D_ref = wf(zr, nr, gidx, R_ref, xC) - wf(zr, nr, gidx, R_ref, xB)
            lcb = np.nan
            if gate == "none":
                ok = True
            elif gate == "oracle":
                ok = D_ref > 0
            elif gate == "sfi_h":
                ok = D_hat >= sfih_margin(rms, DELTA, wf(zs, ng, gidx, R_hat, xB))
            elif gate == "sfi_c":
                ok = D_hat >= 2 * sfic_radius(zs, ng, gidx, R_hat, float(SD.max()), G, DELTA)
            elif gate == "sfi_x_s1":
                ok = D_hat >= (thresholds or {}).get(thr_key + (tw, seed % 5), np.inf)
            elif gate == "sfi_x_exp":
                ok = D_hat >= conformal_threshold(errs, DELTA)
            elif gate == "sfi_x_slide":
                ok = D_hat >= conformal_threshold(errs[-SLIDE:], DELTA)
            elif gate == "sfi_x_aci":
                r = conformal_threshold(errs, alpha)
                ok = D_hat >= r
            elif gate == "hcpi":
                if not trivial:
                    lcb = float(np.quantile(bootstrap_advantage(zs, ng, gidx, R_hat, SD, xC, xB, rng, G), DELTA))
                ok = (not trivial) and lcb >= 0
            else:
                raise ValueError(gate)
            if gate == "sfi_x_aci" and errs:
                alpha = aci_update(alpha, float((D_hat - D_ref) > r), DELTA, GAMMA_ACI)
            errs.append(D_hat - D_ref)  # label revealed after the window closes
            use = ok and not trivial
            if not trivial:
                nontriv += 1
                accepted += int(use)
                harm += int(use and D_ref < 0)
                acc_gain += D_ref if use else 0.0
            if trace:
                D_ref_zs = wf(zs, ng, gidx, R_ref, xC) - wf(zs, ng, gidx, R_ref, xB)
                rows.append(dict(window=tw, trivial=trivial, accepted=use, D_hat=D_hat, D_ref=D_ref,
                                 D_ref_zs=D_ref_zs, lcb=lcb))
            x = xC if use else xB
        for k in caps:
            counts_running[k] = max(0, counts_running[k] - caps[k])
        zs, ng = update_state(zs, ng, gidx, R_hat[np.arange(len(x)), x])
        zr, nr = update_state(zr, nr, gidx, R_ref[np.arange(len(x)), x])
        for h, k in zip(hids, x):
            assign[h] = TREATMENTS[k]
    gini, risk = eval_assignment(pipe, assign)
    means = {str(pipe.groups[g]): v for g, v in group_means(pipe, assign).items()}
    out = dict(gini=gini, risk=risk, worst=max(means.values()), nontriv=nontriv, accepted=accepted, harm=harm,
               acc_gain=acc_gain, group_means=json.dumps(means))
    if trace:
        out["trace"] = pd.DataFrame(rows)
    return out
