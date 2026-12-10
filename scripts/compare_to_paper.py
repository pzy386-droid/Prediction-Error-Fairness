"""Compare every number reported in the paper (and in its extended version) with this repository's results.

    python scripts/compare_to_paper.py     # writes docs/paper_vs_repo.md

Status: "match" when the values agree to the paper's printed precision, "close" within the stated tolerance,
"differs" otherwise, and "not run" when the experiment's output is missing.
"""
from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
PARTS = ["Children", "DisablingCondition", "Ethnicity", "Gender", "PrimaryRace", "VeteranStatus"]
Row = Tuple[str, str, str, str]


def load(path: str) -> Optional[pd.DataFrame]:
    p = RES / path
    return pd.read_csv(p) if p.exists() else None


def fmt(v) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    if isinstance(v, str):
        return v
    a = abs(v)
    return f"{v:.3g}" if a and (a < 1e-3 or a >= 1e3) else f"{v:.4f}".rstrip("0").rstrip(".")


def status(paper: float, repo: Optional[float], tol: float) -> str:
    if repo is None or (isinstance(repo, float) and np.isnan(repo)):
        return "not run"
    half_unit = 0.5 * 10.0 ** Decimal(repr(float(paper))).as_tuple().exponent  # paper's printed precision
    if abs(repo - paper) <= half_unit + 1e-12:
        return "match"
    return "close" if abs(repo - paper) <= tol else "differs"


class Section:
    def __init__(self, title: str, note: str = ""):
        self.title, self.note = title, note
        self.rows: List[Row] = []

    def add(self, what: str, paper: float, get: Callable[[], Optional[float]], tol: float) -> None:
        try:
            repo = get()
        except (KeyError, IndexError, TypeError, AttributeError, ValueError):
            repo = None
        self.rows.append((what, fmt(paper), fmt(repo), status(paper, repo, tol)))

    def text(self, what: str, paper: str, repo: str, st: str) -> None:
        self.rows.append((what, paper, repo, st))

    def md(self) -> str:
        out = [f"## {self.title}", ""]
        if self.note:
            out += [self.note, ""]
        out += ["| Quantity | Paper | Repository | Status |", "|---|---|---|---|"]
        out += [f"| {a} | {b} | {c} | {d} |" for a, b, c, d in self.rows]
        return "\n".join(out) + "\n"


def table2() -> Section:
    s = Section("Table 2: clean trade-off at β = .3")
    t = load("table2_clean/table2.csv")
    paper = {"Children": (.1006, .0491, 51.2, 3.44), "DisablingCondition": (.1624, .0747, 54.0, 4.00),
             "Ethnicity": (.1088, .0424, 61.0, 0.71), "Gender": (.0065, .0001, 97.8, 14.85),
             "PrimaryRace": (.0949, .0351, 63.0, 1.89), "VeteranStatus": (.0440, .0309, 29.8, 1.34)}
    for p, (gb, gi, red, rc) in paper.items():
        row = (lambda c, p=p: float(t.set_index("partition").loc[p, c])) if t is not None else (lambda c: None)
        s.add(f"{p}: G_B", gb, lambda: row("gini_base"), 5e-5)
        s.add(f"{p}: G_I", gi, lambda: row("gini_giff"), 5e-5)
        s.add(f"{p}: Gini reduction (%)", red, lambda: row("gini_reduction_pct"), 0.05)
        s.add(f"{p}: risk cost (%)", rc, lambda: row("risk_cost_pct"), 0.005)
    return s


def fig3() -> Section:
    s = Section("Fig. 3 and supplement Table 1: noise-matched advantage (50 paired seeds)",
                "Paper values come from the submitted figure source `docs/paper_reference/operational_summary.csv`.")
    ref = pd.read_csv(ROOT / "docs/paper_reference/operational_summary.csv").rename(columns={"group": "partition"})
    sm = load("noise_matched/summary.csv")
    st = sm[sm.grid == "stress"].set_index(["partition", "sigma"]) if sm is not None else None
    for _, r in ref[ref.sigma > 0].iterrows():
        key = (r.partition, round(r.sigma, 1))
        get = (lambda c, key=key: float(st.loc[key, c])) if st is not None else (lambda c: None)
        s.add(f"{r.partition}, σ = {r.sigma:g}: mean advantage", r.advantage_mean, lambda: get("mean"), 1e-3)
        s.add(f"{r.partition}, σ = {r.sigma:g}: backfire rate", r.backfire_rate, lambda: get("backfire_rate"), 0.04)
    if st is not None:
        neg = st[st.negative_after_bh].reset_index()
        cells = ", ".join(f"{p} {v:g}" for p, v in zip(neg.partition, neg.sigma))
        s.text("Negative cells after BH (t and Wilcoxon)", "Gender at σ = .3–.8 only", cells or "none",
               "match" if set(neg.partition) == {"Gender"} and sorted(neg.sigma) == [.3, .4, .5, .6, .7, .8]
               else "differs")
        for c, lo, hi in (("C_Q", .580, .580), ("C_F", .401, .543), ("C_A", .512, .535)):
            v = st.xs(0.1, level="sigma")[c]
            s.text(f"σ = .1: {c} range over partitions", f"{lo:.3f}–{hi:.3f}" if lo != hi else f"{lo:.3f}",
                   f"{v.min():.3f}–{v.max():.3f}", "close" if abs(v.min() - lo) < .02 and abs(v.max() - hi) < .02
                   else "differs")
    clip = load("noise_matched/clipping.csv")
    for sig, pv in ((0.1, 3.44), (0.2, 12.73), (0.3, 21.71), (0.4, 30.17), (0.8, 55.28)):
        s.add(f"Clipping rate at σ = {sig:g} (%)", pv,
              lambda sig=sig: float(100 * clip.set_index("sigma").loc[sig, "clipping_rate"]) if clip is not None
              else None, 0.1)
    return s


def realistic() -> Section:
    s = Section("Realistic error scale")
    ra = load("residual_audit/residual_audit.csv")
    o = ra[ra.by == "overall"].iloc[0] if ra is not None else None
    s.add("Var(Y − p̂)", .1765, lambda: float(o.var_resid), 5e-5)
    s.add("E[p̂(1 − p̂)]", .1670, lambda: float(o.e_p1p), 5e-5)
    s.add("mean residual", .006, lambda: float(o.mean_resid), 5e-4)
    s.add("σ, classical reading √(Δ/2)", .069, lambda: float(o.s_classical), 5e-4)
    s.add("σ, uncorrected reading √Δ", .097, lambda: float(o.s_naive), 5e-4)
    sm = load("noise_matched/summary.csv")
    t2 = load("table2_clean/table2.csv")
    if sm is not None and t2 is not None:
        clean = t2.set_index("partition").clean_advantage
        r = sm[sm.grid.isin(["realistic", "heteroskedastic"])].copy()
        r["erosion"] = 1 - r["mean"] / r.partition.map(clean)
        s.text("Erosion of the clean advantage at σ = .069/.097 and heteroskedastic",
               "23–70% in four partitions; VeteranStatus negative in mean; none BH-negative",
               "; ".join(f"{p} {100 * d.erosion.min():.0f}–{100 * d.erosion.max():.0f}%"
                         for p, d in r.groupby("partition")) + f"; BH-negative cells: {int(r.negative_after_bh.sum())}",
               "see text")
    return s


def mechanism() -> Section:
    s = Section("Mechanism (frozen clean pre-window state, 50 seeds, three partitions)")
    m = load("mechanism_frozen/summary.csv")
    at = (lambda c, sig=0.01: float(m.set_index("sigma").loc[sig, c])) if m is not None else (lambda c, sig=0: None)
    s.add("σ = .01: Gaussian-predicted fairness-ranking flips", .0579, lambda: at("pred_fair"), 5e-4)
    s.add("σ = .01: observed fairness-ranking flips (top-two swaps)", .0577, lambda: at("flip_fair"), 5e-4)
    s.add("σ = .01: households whose fairness-best intervention changes (1 − C_F)", .061,
          lambda: at("one_minus_C_F"), 5e-4)
    s.add("σ = .01: allocations that change", .969, lambda: at("any_change"), 2e-3)
    s.add("σ = .01: allocations audited", 10800, lambda: at("allocations"), 0)
    s.add("σ = .01: median margin ratio M/(2B‖Δc‖)", 5.4e-6, lambda: at("margin_ratio_median"), 1e-5)
    s.add("all σ: share of ratios below .1", 1.0, lambda: float(m["share_ratio_below_0.1"].min()), 0)
    o = load("order_separation/order_separation.csv")
    s.add("Order separation: |bias| slope", 2.033, lambda: float(o.fitted_bias_order[0]), 0.03)
    s.add("Order separation: realization-SD slope", 1.003, lambda: float(o.fitted_dispersion_order[0]), 0.03)
    lr = load("local_repair/summary.csv")
    g = (lambda meth, c: float(lr[(lr.method == meth) & np.isclose(lr.sigma, 0.1)][c].iloc[0])) if lr is not None \
        else (lambda meth, c: None)
    for meth, gini, adv, cf in (("giff", .10241, .02626, .401), ("lcb", .10413, .02455, .415),
                                ("soft", .10508, .02360, .450)):
        s.add(f"Local repair, σ = .1, {meth}: mean Gini", gini, lambda meth=meth: g(meth, "gini"), 5e-4)
        s.add(f"Local repair, σ = .1, {meth}: advantage over baseline", adv, lambda meth=meth: g(meth, "advantage"),
              5e-4)
        s.add(f"Local repair, σ = .1, {meth}: C_F", cf, lambda meth=meth: g(meth, "C_F"), 0.01)
    return s


def certificates() -> Section:
    s = Section("Certificates in the matched protocol (δ = .1, six partitions, 50 seeds)",
                "Coverage is the fraction of all windows in which the gate executes a non-trivial intervention. "
                "On a trivial window the two candidates coincide (D̂ = D_ref = 0). The paper's oracle column "
                "counts trivial windows as covered; rows marked \"trivial windows counted\" apply the same "
                "convention to SFI-X (gate decision D̂ ≥ r on every window).")
    m = load("matched_protocol/main_summary.csv")
    at = (lambda c, sig: float(m.set_index("sigma").loc[sig, c])) if m is not None else (lambda c, sig: None)
    for sig, pv in ((0.001, .13444), (0.0025, .04324), (0.005, .01412), (0.0075, .00269), (0.01, .00009)):
        s.add(f"SFI-C coverage, σ = {sig:g}", pv, lambda sig=sig: at("C_cov_all", sig), 0.02)
    s.add("SFI-C envelope coverage, σ = .001", .99056, lambda: at("envelope_coverage", 0.001), 0.01)
    s.add("SFI-C on-envelope violations (all σ)", 0, lambda: float(m.C_violations.sum()), 0)
    s.add("SFI-C coverage on the stress grid σ ≥ .05", 0, lambda: float(m[m.sigma >= .05].C_cov_all.max()), 0)
    lg = load("matched_protocol/logit_summary.csv")
    s.add("SFI-C coverage on the logit grid", 0, lambda: float(lg.C_cov_all.max()), 0)
    for sig, cov, harm in ((0.01, .783, .00088), (0.1, .477, .0108), (0.2, .263, .0180)):
        s.add(f"SFI-X coverage, σ = {sig:g}", cov, lambda sig=sig: at("X_cov_all", sig), 0.05)
        s.add(f"SFI-X coverage, σ = {sig:g}, trivial windows counted", cov, lambda sig=sig: at("X_dec_all", sig), 0.05)
        s.add(f"SFI-X accepted harm, σ = {sig:g}", harm, lambda sig=sig: at("X_harm_all", sig), 0.005)
    s.add("Oracle coverage, σ = .01", .841, lambda: at("oracle_all", 0.01), 0.01)
    s.add("SFI-X held-out maximum, coverage σ = .01", .0220, lambda: at("Xmax_cov_all", 0.01), 0.01)
    s.add("SFI-X held-out maximum, coverage σ = .1", .00023, lambda: at("Xmax_cov_all", 0.1), 0.001)
    sl = load("matched_protocol/main_seed_level.csv")
    s.add("SFI-X worst-partition harm over the grid", .0323, lambda: float(sl.harm_worst_partition.max()), 0.01)
    cm = load("matched_protocol/cross_metric_summary.csv")
    if cm is not None and m is not None:
        grid = sorted(cm.sigma.unique())
        g = m[m.sigma.isin(grid)].assign(metric="gini")
        both = pd.concat([g, cm]).groupby("metric")

        def cmean(col: str, metric: str) -> float:
            return float(both[col].mean()[metric])

        for metric, c, x, o, h in (("gini", .090, .744, .840, .00232), ("variance", .000, .625, .892, .00548),
                                   ("maximin", .042, .809, .920, .00230)):
            s.add(f"Cross-metric {metric}: SFI-C coverage", c, lambda metric=metric: cmean("C_cov_all", metric), 0.02)
            s.add(f"Cross-metric {metric}: SFI-X coverage", x, lambda metric=metric: cmean("X_cov_all", metric), 0.05)
            s.add(f"Cross-metric {metric}: SFI-X coverage, trivial windows counted", x,
                  lambda metric=metric: cmean("X_dec_all", metric), 0.05)
            s.add(f"Cross-metric {metric}: oracle coverage", o, lambda metric=metric: cmean("oracle_all", metric), 0.02)
            s.add(f"Cross-metric {metric}: SFI-X harm", h, lambda metric=metric: cmean("X_harm_all", metric), 0.005)
    return s


def synthetic_and_metrics() -> Section:
    s = Section("Synthetic benchmark (reconstructed generator) and metric sensitivity",
                "The synthetic generator was lost and rebuilt from the paper's description; its numbers are new.")
    sy = load("synthetic_benchmark/summary.csv")
    d = sy[np.isclose(sy.delta, 0.1)] if sy is not None else None
    s.add("SFI-X mean coverage over the grid", .958, lambda: float(d.SFI_X_cov.mean()), 0.05)
    s.add("SFI-X mean harm", .00038, lambda: float(d.SFI_X_harm.mean()), 0.002)
    s.add("SFI-X worst cell harm (< δ)", .026, lambda: float(d.SFI_X_harm.max()), 0.05)
    s.add("SFI-C on-envelope violations", 0, lambda: float(sy.C_violations.sum()), 0)
    for model, sig, pv in (("iid", .20, .0107), ("iid", .24, .0720), ("corr", .20, .0027), ("corr", .24, .0053)):
        s.add(f"Ungated harm, {model}, σ = {sig:g}", pv,
              lambda model=model, sig=sig: float(d[(d.model == model) & np.isclose(d.sigma, sig)].ungated_harm.mean()),
              0.02)
    ms = load("metric_sensitivity/summary.csv")
    for metric, pv in (("gini", -1.0), ("variance", -.16), ("maximin", -.38), ("proportional", -.36)):
        s.add(f"Minimum mean sign at σ = .4, {metric}", pv,
              lambda metric=metric: float(ms[(ms.metric == metric) & np.isclose(ms.sigma, 0.4)].mean_sign.min()), 0.1)
    sp = load("trajectories/sfih_pilot_summary.csv")
    if sp is not None:
        h = sp[sp.policy == "sfi_h"]
        s.text("SFI-H pilot: harmful partition-noise means", "1 of 42 (five seeds)",
               f"{int((h.adv < 0).sum())} of {len(h)} (50 seeds)", "see text")
    return s


def extended_version() -> Section:
    s = Section("Extended-version evidence (residual-fitted noise, Setting 2, adapted baselines)")
    b = load("trajectories/grounded_summary.csv")
    get = (lambda spec, rms, part, pol, c: float(b[(b.spec == spec) & np.isclose(b.rms, rms) & (b.partition == part)
                                                   & (b.policy == pol)][c].iloc[0])) if b is not None else None
    s.add("combined σ = .069: DisablingCondition GIFF reversal", .36,
          lambda: get("combined", .069, "DisablingCondition", "giff", "reversal"), 0.06)
    s.add("combined σ = .069: VeteranStatus GIFF reversal", .58,
          lambda: get("combined", .069, "VeteranStatus", "giff", "reversal"), 0.06)
    s.add("iid σ = .069: DisablingCondition GIFF reversal", .04,
          lambda: get("iid", .069, "DisablingCondition", "giff", "reversal"), 0.06)
    s.add("combined σ = .069: VeteranStatus SFI-X (exp) reversal", .28,
          lambda: get("combined", .069, "VeteranStatus", "sfi_x_exp", "reversal"), 0.06)
    s.add("combined σ = .069: PrimaryRace SFI-X (exp) reversal", .16,
          lambda: get("combined", .069, "PrimaryRace", "sfi_x_exp", "reversal"), 0.06)
    s.add("Setting 2 (exp): maximum window harm", .051, lambda: float(b[b.policy == "sfi_x_exp"].window_harm.max()),
          0.01)
    s.add("HCPI-style gate, combined σ = .069: Gender reversal", 1.0,
          lambda: get("combined", .069, "Gender", "hcpi", "reversal"), 0.05)
    e = load("trajectories/ext_summary.csv")
    es = load("trajectories/ext_stress_summary.csv")
    if e is not None:
        # per noise setting, the maximum over partitions; the range runs over the ext and ext_stress settings
        ee = pd.concat([e, es]) if es is not None else e
        for pol, lo, hi in (("robust", .386, .626), ("ua_sample", .524, .611), ("ua_saa", .446, .524)):
            v = ee[ee.policy == pol].groupby(["spec", "rms"]).window_harm.max()
            s.text(f"Ungated {pol}: range of the per-setting maximum window harm", f"{lo:.3f}–{hi:.3f}",
                   f"{v.min():.3f}–{v.max():.3f}",
                   "match" if abs(v.min() - lo) < 5e-4 and abs(v.max() - hi) < 5e-4
                   else "close" if abs(v.min() - lo) < .02 and abs(v.max() - hi) < .02 else "differs")
        for pol in ("robust_sfi_x_exp", "ua_saa_sfi_x_exp"):
            s.add(f"{pol}: maximum window harm (≤ .03)", .03,
                  lambda pol=pol: float(e[e.policy == pol].window_harm.max()), 0.01)
    m = load("mechanism_frozen/summary.csv")
    s.add("σ = .01: households whose top-two fairness ranking flips", .0577,
          lambda: float(m.set_index("sigma").loc[0.01, "flip_fair"]), 5e-4)
    s.add("σ = .01: households whose assignment changes", .122,
          lambda: float(1 - m.set_index("sigma").loc[0.01, "C_A"]), 0.002)
    return s


def main() -> None:
    secs = [table2(), fig3(), realistic(), mechanism(), certificates(), synthetic_and_metrics(), extended_version()]
    counts = pd.Series([r[3] for s in secs for r in s.rows]).value_counts()
    head = ["# Paper vs. repository", "",
            "Generated by `scripts/compare_to_paper.py` from `results/`. Tolerances are listed in the script; "
            "see `docs/reproducibility.md` for why some numbers differ.", "",
            "Status counts: " + ", ".join(f"{k} {v}" for k, v in counts.items()), ""]
    (ROOT / "docs" / "paper_vs_repo.md").write_text("\n".join(head) + "\n" + "\n".join(s.md() for s in secs),
                                                     encoding="utf-8")
    print(counts.to_string())


if __name__ == "__main__":
    main()
