"""Check the numbers reported in the AAAI-27 paper and its extended version against this repository's results.

    python scripts/compare_to_paper.py     # writes docs/paper_vs_repo.md

The paper's tables are generated from `results/` and its text cites the same files, so every row should read
"match" (equal at the paper's printed precision). "close" means within the stated tolerance, "differs" means
outside it, and "not run" means the experiment's output is missing. The last section compares the rebuilt
pipeline with the figure source of the submitted version, an independent check of the rebuild.
"""
from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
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


def span(v: pd.Series) -> str:
    return f"{v.min():.3f}–{v.max():.3f}".replace("0.", ".")


class Section:
    def __init__(self, title: str, note: str = "", reference: str = "Paper"):
        self.title, self.note, self.reference = title, note, reference
        self.rows: List[Row] = []

    def add(self, what: str, paper: float, get: Callable[[], Optional[float]], tol: float) -> None:
        try:
            repo = get()
        except (KeyError, IndexError, TypeError, AttributeError, ValueError):
            repo = None
        self.rows.append((what, fmt(paper), fmt(repo), status(paper, repo, tol)))

    def text(self, what: str, paper: str, repo: str, ok: bool) -> None:
        self.rows.append((what, paper, repo, "match" if ok else "differs"))

    def md(self) -> str:
        out = [f"## {self.title}", ""]
        if self.note:
            out += [self.note, ""]
        out += [f"| Quantity | {self.reference} | Repository | Status |", "|---|---|---|---|"]
        out += [f"| {a} | {b} | {c} | {d} |" for a, b, c, d in self.rows]
        return "\n".join(out) + "\n"


def table2() -> Section:
    s = Section("Table 2: clean trade-off at β = .3")
    t = load("table2_clean/table2.csv")
    paper = {"Children": (.1006, .0491, 51.2, 3.44), "DisablingCondition": (.1624, .0747, 54.0, 4.00),
             "Ethnicity": (.1088, .0424, 61.0, 0.71), "Gender": (.00653, .00014, 97.8, 14.85),
             "PrimaryRace": (.0949, .0351, 63.0, 1.89), "VeteranStatus": (.0440, .0309, 29.8, 1.34)}
    for p, (gb, gi, red, rc) in paper.items():
        row = (lambda c, p=p: float(t.set_index("partition").loc[p, c])) if t is not None else (lambda c: None)
        s.add(f"{p}: G_B", gb, lambda: row("gini_base"), 5e-5)
        s.add(f"{p}: G_I", gi, lambda: row("gini_giff"), 5e-5)
        s.add(f"{p}: Gini reduction (%)", red, lambda: row("gini_reduction_pct"), 0.05)
        s.add(f"{p}: risk cost (%)", rc, lambda: row("risk_cost_pct"), 0.005)
    return s


def noise_matched() -> Section:
    s = Section("Fig. 3 and the realistic error scale (extended-version Tables 4–6; 50 paired seeds)")
    ra = load("residual_audit/residual_audit.csv")
    o = ra[ra.by == "overall"].iloc[0] if ra is not None else None
    s.add("Var(Y − p̂)", .1765, lambda: float(o.var_resid), 5e-5)
    s.add("E[p̂(1 − p̂)]", .1670, lambda: float(o.e_p1p), 5e-5)
    s.add("mean residual", .0062, lambda: float(o.mean_resid), 5e-5)
    s.add("σ, classical reading √(Δ/2)", .069, lambda: float(o.s_classical), 5e-4)
    s.add("σ, uncorrected reading √Δ", .097, lambda: float(o.s_naive), 5e-4)
    clip = load("noise_matched/clipping.csv")
    for sig, pv in ((0.069, 1.24), (0.097, 3.19)):
        s.add(f"Clipped predictions at σ = {sig:g} (%)", pv,
              lambda sig=sig: float(100 * clip.set_index("sigma").loc[sig, "clipping_rate"]), 0.01)
    sm, t2 = load("noise_matched/summary.csv"), load("table2_clean/table2.csv")
    if sm is None or t2 is None:
        return s
    st = sm[sm.grid == "stress"]
    clean = t2.set_index("partition").clean_advantage
    r = sm[sm.grid.isin(["realistic", "heteroskedastic"])].copy()
    r["erosion"] = 1 - r["mean"] / r.partition.map(clean)
    four = r[r.partition.isin(["Children", "DisablingCondition", "Ethnicity", "PrimaryRace"])].erosion
    vet = r[r.partition == "VeteranStatus"].erosion
    s.text("Erosion at σ = .069/.097 (i.i.d. and heteroskedastic), four partitions", "23–82%",
           f"{100 * four.min():.0f}–{100 * four.max():.0f}%",
           round(100 * four.min()) == 23 and round(100 * four.max()) == 82)
    s.text("Erosion for VeteranStatus (the advantage vanishes)", "about 100%",
           f"{100 * vet.min():.0f}–{100 * vet.max():.0f}%", bool(vet.min() > .8))
    s.add("BH-negative cells at the realistic scales", 0, lambda: float(r.negative_after_bh.sum()), 0)
    b1 = st[np.isclose(st.sigma, 0.1)].set_index("partition").backfire_rate
    pos = b1[b1 > 0]
    s.text("σ = .1: backfire rate, partitions with any backfire", "12–52% in five partitions",
           f"{100 * pos.min():.0f}–{100 * pos.max():.0f}% in {len(pos)} partitions",
           len(pos) == 5 and round(100 * pos.min()) == 12 and round(100 * pos.max()) == 52)
    neg = st[st.negative_after_bh]
    cells = ", ".join(f"{p} {v:g}" for p, v in zip(neg.partition, neg.sigma))
    s.text("Negative cells after BH over 48 tests (t and Wilcoxon)", "Gender, σ = .3–.8", cells or "none",
           set(neg.partition) == {"Gender"} and sorted(neg.sigma.round(1)) == [.3, .4, .5, .6, .7, .8])
    v = st[np.isclose(st.sigma, 0.1)]
    for c, paper in (("C_Q", ".580–.580"), ("C_F", ".401–.543"), ("C_A", ".512–.535")):
        s.text(f"σ = .1: {c} over partitions", paper, span(v[c]), span(v[c]) == paper)
    return s


def mechanism() -> Section:
    s = Section("Mechanism and local repairs (Fig. 2, extended-version Tables 7–8)")
    m = load("mechanism_frozen/summary.csv")
    at = (lambda c, sig=0.01: float(m.set_index("sigma").loc[sig, c])) if m is not None else (lambda c, sig=0: None)
    for sig, pred, obs, cq, cf, ca in ((0.01, .0579, .0577, .973, .939, .878), (0.05, .2191, .2190, .756, .729, .659),
                                       (0.1, .3094, .3087, .580, .578, .556), (0.2, .3844, .3763, .417, .435, .467),
                                       (0.4, .4371, .4047, .291, .331, .402)):
        s.add(f"σ = {sig:g}: predicted top-two fairness-ranking flips (Eq. 8)", pred,
              lambda sig=sig: at("pred_fair", sig), 5e-4)
        s.add(f"σ = {sig:g}: observed top-two fairness-ranking flips", obs, lambda sig=sig: at("flip_fair", sig), 5e-4)
        for c, pv in (("C_Q", cq), ("C_F", cf), ("C_A", ca)):
            s.add(f"σ = {sig:g}: {c}", pv, lambda sig=sig, c=c: at(c, sig), 2e-3)
    s.add("σ = .01: fairness-best intervention changes (1 − C_F)", .061, lambda: at("one_minus_C_F"), 5e-4)
    s.add("σ = .01: households reassigned (1 − C_A)", .122, lambda: 1 - at("C_A"), 5e-4)
    s.add("σ = .01: allocations that change", .969, lambda: at("any_change"), 2e-3)
    s.add("σ = .01: allocations audited", 10800, lambda: at("allocations"), 0)
    s.add("σ = .01: households compared", 2091000, lambda: at("households"), 0)
    s.add("σ = .01: median margin ratio M/(2B‖δc‖)", 5.4e-6, lambda: at("margin_ratio_median"), 1e-7)
    s.add("all σ: share of ratios below .1", 1.0, lambda: float(m["share_ratio_below_0.1"].min()), 0)
    o = load("order_separation/order_separation.csv")
    s.add("Order separation: |bias| slope (theory: 2)", 2, lambda: float(o.fitted_bias_order[0]), 0.05)
    s.add("Order separation: realization-SD slope (theory: 1)", 1, lambda: float(o.fitted_dispersion_order[0]), 0.05)
    lr = load("local_repair/summary.csv")
    g = (lambda meth, c: float(lr[(lr.method == meth) & np.isclose(lr.sigma, 0.1)][c].iloc[0])) if lr is not None \
        else (lambda meth, c: None)
    for meth, gini, adv, cf in (("giff", .1022, .0265, .401), ("lcb", .1041, .0246, .415),
                                ("soft", .1051, .0236, .450)):
        s.add(f"Local repair, σ = .1, {meth}: mean Gini", gini, lambda meth=meth: g(meth, "gini"), 5e-4)
        s.add(f"Local repair, σ = .1, {meth}: advantage over baseline", adv, lambda meth=meth: g(meth, "advantage"),
              5e-4)
        s.add(f"Local repair, σ = .1, {meth}: C_F", cf, lambda meth=meth: g(meth, "C_F"), 0.01)
    if lr is not None:
        w = lr[(lr.sigma > 0) & (lr.sigma <= 0.2) & (lr.method != "baseline")]
        giff_best = bool((w.loc[w.groupby("sigma").gini.idxmin()].method == "giff").all())
        s.text("GIFF has the lowest mean Gini at every σ in (0, .2]", "yes", "yes" if giff_best else "no", giff_best)
    return s


def certificates() -> Section:
    s = Section("Certificates in the matched protocol (Fig. 4, extended-version Tables 9–12; δ = .1)",
                "Coverage is the share of all windows in which a gate executes a non-trivial intervention; the "
                "oracle executes exactly the beneficial non-trivial ones.")
    m = load("matched_protocol/main_summary.csv")
    at = (lambda c, sig: float(m.set_index("sigma").loc[sig, c])) if m is not None else (lambda c, sig: None)
    for sig, pv in ((0.001, .160), (0.0025, .033), (0.005, .000), (0.0075, .000), (0.01, .000)):
        s.add(f"SFI-C coverage, σ = {sig:g}", pv, lambda sig=sig: at("C_cov_all", sig), 0.005)
    s.add("Edge-calibrated SFI-C coverage, σ = .0075", 0, lambda: at("Cedge_cov_all", 0.0075), 0)
    s.add("SFI-C envelope coverage, σ = .001", .9906, lambda: at("envelope_coverage", 0.001), 5e-4)
    s.add("SFI-C coverage, stress grid σ ≥ .05", 0, lambda: float(m[m.sigma >= .05].C_cov_all.max()), 0)
    lg = load("matched_protocol/logit_summary.csv")
    s.add("SFI-C coverage, logit grid", 0, lambda: float(lg.C_cov_all.max()), 0)
    blocks = [load(f"matched_protocol/{b}_summary.csv") for b in ("main", "logit", "cross_metric", "setting1")]
    if all(b is not None for b in blocks):
        s.add("Logged SFI-C decisions", 712800, lambda: float(sum(b.windows.sum() for b in blocks)), 0)
        s.add("SFI-C on-envelope violations", 0, lambda: float(sum(b.C_violations.sum() for b in blocks)), 0)
    for sig, cov, harm in ((0.01, .721, .0007), (0.1, .459, .0140), (0.2, .249, .0215)):
        s.add(f"SFI-X coverage, σ = {sig:g}", cov, lambda sig=sig: at("X_cov_all", sig), 0.005)
        s.add(f"SFI-X harm, σ = {sig:g}", harm, lambda sig=sig: at("X_harm_all", sig), 5e-4)
    s.add("Oracle coverage, σ = .01", .751, lambda: at("O_cov_all", 0.01), 0.005)
    s.add("SFI-X share of oracle coverage, σ = .01", .96, lambda: at("X_cov_all", 0.01) / at("O_cov_all", 0.01), 0.01)
    s.add("SFI-X held-out maximum, coverage σ = .01", .021, lambda: at("Xmax_cov_all", 0.01), 0.005)
    sl = load("matched_protocol/main_seed_level.csv")
    s.add("SFI-X worst-partition harm over the grid", .038, lambda: float(sl.harm_worst_partition.max()), 0.005)
    if lg is not None:
        s.text("SFI-X coverage on the logit grid", ".361–.729", span(lg.X_cov_all), span(lg.X_cov_all) == ".361–.729")
        s.add("SFI-X harm on the logit grid, maximum", .0175, lambda: float(lg.X_harm_all.max()), 5e-4)
    cm = load("matched_protocol/cross_metric_summary.csv")
    if cm is not None and m is not None:
        both = pd.concat([m[m.sigma.isin(sorted(cm.sigma.unique()))].assign(metric="gini"), cm]).groupby("metric")
        ratio = both.X_cov_all.mean() / both.O_cov_all.mean()
        for metric, pv in (("gini", .92), ("maximin", .93), ("variance", .90)):
            s.add(f"Cross-metric {metric}: SFI-X share of oracle coverage", pv,
                  lambda metric=metric: float(ratio[metric]), 0.01)
        cs = load("matched_protocol/cross_metric_seed_level.csv")
        s.add("Cross-metric worst-cell harm", .023, lambda: float(cs.harm_worst_partition.max()), 0.005)
    s1 = load("matched_protocol/setting1_summary.csv")
    if s1 is not None:
        r = s1[np.isclose(s1.sigma, 0.069)].set_index("noise")
        for nz, pv in (("nf:iid", .75), ("nf:treatment", .75), ("nf:combined", .72)):
            s.add(f"Setting 1, {nz[3:]} errors at .069: SFI-X share of oracle coverage", pv,
                  lambda nz=nz: float(r.loc[nz, "X_cov_all"] / r.loc[nz, "O_cov_all"]), 0.01)
        s.add("Setting 1 at .069: SFI-X harm, maximum", .010, lambda: float(r.X_harm_all.max()), 5e-4)
    return s


def trajectories() -> Section:
    s = Section("Trajectories: residual-fitted errors, Setting 2, and adapted baselines "
                "(Table 3, extended-version Tables 13–16)")
    b = load("trajectories/grounded_summary.csv")
    t2 = load("table2_clean/table2.csv")
    get = (lambda spec, rms, part, pol, c: float(b[(b.spec == spec) & np.isclose(b.rms, rms) & (b.partition == part)
                                                   & (b.policy == pol)][c].iloc[0])) if b is not None else None
    s.add("residual-fitted σ = .069: DisablingCondition GIFF reversal", .36,
          lambda: get("combined", .069, "DisablingCondition", "giff", "reversal"), 0.005)
    s.add("i.i.d. σ = .069: DisablingCondition GIFF reversal", .04,
          lambda: get("iid", .069, "DisablingCondition", "giff", "reversal"), 0.005)
    s.add("residual-fitted σ = .069: VeteranStatus GIFF reversal", .58,
          lambda: get("combined", .069, "VeteranStatus", "giff", "reversal"), 0.005)
    s.add("residual-fitted σ = .069: VeteranStatus SFI-X reversal", .28,
          lambda: get("combined", .069, "VeteranStatus", "sfi_x_exp", "reversal"), 0.005)
    s.add("residual-fitted σ = .069: PrimaryRace SFI-X reversal", .16,
          lambda: get("combined", .069, "PrimaryRace", "sfi_x_exp", "reversal"), 0.005)
    s.add("HCPI-style gate, residual-fitted σ = .069: Gender reversal", 1.0,
          lambda: get("combined", .069, "Gender", "hcpi", "reversal"), 0)
    if b is not None and t2 is not None:
        g = b[(b.spec == "combined") & np.isclose(b.rms, .069) & (b.policy == "giff")].set_index("partition").adv
        e3 = (1 - g / t2.set_index("partition").clean_advantage)[["Children", "DisablingCondition", "PrimaryRace"]]
        s.text("residual-fitted σ = .069: erosion for Children, DisablingCondition, PrimaryRace", "30–62%",
               f"{100 * e3.min():.0f}–{100 * e3.max():.0f}%",
               round(100 * e3.min()) == 30 and round(100 * e3.max()) == 62)
        x, gi = b[b.policy == "sfi_x_exp"], b[b.policy == "giff"]
        key = ["spec", "rms", "partition"]
        gain, kept = gi.set_index(key).adv, x.set_index(key).adv
        s.add("Setting 2 SFI-X: mean coverage", .06, lambda: float(x.coverage.mean()), 0.005)
        s.add("Setting 2 SFI-X: maximum coverage", .18, lambda: float(x.coverage.max()), 0.005)
        s.add("Setting 2 SFI-X: maximum window harm", .051, lambda: float(x.window_harm.max()), 5e-4)
        s.add("Setting 2 SFI-X: median share of GIFF's gain kept (GIFF gain > .005)", .72,
              lambda: float((kept / gain)[gain > 0.005].median()), 0.005)
        s.add("Setting 2: added reference risk, SFI-X (%)", 0.27, lambda: float(100 * x.risk_cost.mean()), 0.005)
        s.add("Setting 2: added reference risk, GIFF (%)", 2.86, lambda: float(100 * gi.risk_cost.mean()), 0.005)
        s.add("Setting 2 ACI: maximum window harm", .043,
              lambda: float(b[b.policy == "sfi_x_aci"].window_harm.max()), 5e-4)
    e, es = load("trajectories/ext_summary.csv"), load("trajectories/ext_stress_summary.csv")
    if e is not None and es is not None:
        ee = pd.concat([e, es]).groupby("policy")
        for pol, name, harm in (("giff", "GIFF", .584), ("hcpi", "HCPI-style gate", .163), ("robust", "Robust", .626),
                                ("ua_saa", "Expected gain", .524), ("ua_sample", "Posterior sampling", .611),
                                ("sfi_x_exp", "SFI-X on GIFF", .049), ("robust_sfi_x_exp", "SFI-X on robust", .029),
                                ("ua_saa_sfi_x_exp", "SFI-X on expected gain", .027)):
            s.add(f"{name}: maximum window harm", harm, lambda pol=pol: float(ee.window_harm.max()[pol]), 5e-4)
        s.add("HCPI-style gate: mean coverage", .338, lambda: float(ee.coverage.mean()["hcpi"]), 5e-4)
    return s


def extended() -> Section:
    s = Section("Extended version: metric sensitivity (Fig. 8), SFI-H (Table 17), synthetic benchmark (Table 18)")
    ms = load("metric_sensitivity/summary.csv")
    for metric, pv in (("gini", -.96), ("maximin", -.22), ("proportional", -.28), ("variance", .04)):
        s.add(f"Minimum mean sign at σ = .4, {metric}", pv,
              lambda metric=metric: float(ms[(ms.metric == metric) & np.isclose(ms.sigma, 0.4)].mean_sign.min()),
              0.005)
    sp = load("trajectories/sfih_pilot_summary.csv")
    if sp is not None:
        h = sp[sp.policy == "sfi_h"]
        s.add("SFI-H coverage without noise", .616, lambda: float(h[h.rms == 0].coverage.mean()), 5e-4)
        s.text("SFI-H: negative partition means", "2 of 42", f"{int((h.adv < 0).sum())} of {len(h)}",
               int((h.adv < 0).sum()) == 2 and len(h) == 42)
    sy = load("synthetic_benchmark/summary.csv")
    d = sy[np.isclose(sy.delta, 0.1)] if sy is not None else None
    s.add("Synthetic: instances over three confidence levels", 135000, lambda: float(sy.instances.sum()), 0)
    s.add("Synthetic: SFI-C on-envelope violations", 0, lambda: float(sy.C_violations.sum()), 0)
    s.add("Synthetic: SFI-C coverage at σ = .02", 0, lambda: float(d[np.isclose(d.sigma, .02)].SFI_C_cov.max()), 0)
    s.add("Synthetic: SFI-X mean coverage", .991, lambda: float(d.SFI_X_cov.mean()), 5e-4)
    s.add("Synthetic: SFI-X mean harm", .0002, lambda: float(d.SFI_X_harm.mean()), 5e-5)
    s.add("Synthetic: ungated harm, maximum", .004, lambda: float(d.ungated_harm.max()), 5e-4)
    return s


def rebuild() -> Section:
    s = Section("Rebuild check: Fig. 3 against the submitted version's figure source",
                "The figure source `docs/paper_reference/operational_summary.csv` was produced by the code behind the "
                "submitted version. The rebuilt pipeline reproduces it at σ = .1; higher-noise cells differ mainly "
                "through solver tie-breaking (see `docs/reproducibility.md`).", reference="Submitted source")
    ref = pd.read_csv(ROOT / "docs/paper_reference/operational_summary.csv").rename(columns={"group": "partition"})
    sm = load("noise_matched/summary.csv")
    st = sm[sm.grid == "stress"].set_index(["partition", "sigma"]) if sm is not None else None
    for _, r in ref[ref.sigma > 0].iterrows():
        key = (r.partition, round(r.sigma, 1))
        get = (lambda c, key=key: float(st.loc[key, c])) if st is not None else (lambda c: None)
        s.add(f"{r.partition}, σ = {r.sigma:g}: mean advantage", r.advantage_mean, lambda: get("mean"), 1e-3)
        s.add(f"{r.partition}, σ = {r.sigma:g}: backfire rate", r.backfire_rate, lambda: get("backfire_rate"), 0.04)
    return s


def main() -> None:
    paper = [table2(), noise_matched(), mechanism(), certificates(), trajectories(), extended()]
    check = rebuild()
    pc = pd.Series([r[3] for s in paper for r in s.rows]).value_counts()
    rc = pd.Series([r[3] for r in check.rows]).value_counts()
    head = ["# Paper vs. repository", "",
            "Generated by `scripts/compare_to_paper.py` from `results/`. \"Paper\" is the AAAI-27 camera-ready "
            "version and its extended version (`paper/SFI_extended.pdf`); tolerances are listed in the script.", "",
            f"Paper numbers checked: {int(pc.sum())} ({', '.join(f'{k} {v}' for k, v in pc.items())}).  ",
            f"Rebuild check against the submitted figure source: {int(rc.sum())} values "
            f"({', '.join(f'{k} {v}' for k, v in rc.items())}).", ""]
    text = "\n".join(head) + "\n" + "\n".join(s.md() for s in paper + [check])
    (ROOT / "docs" / "paper_vs_repo.md").write_text(text, encoding="utf-8", newline="\n")
    print("paper:\n" + pc.to_string() + "\nrebuild check:\n" + rc.to_string())


if __name__ == "__main__":
    main()
