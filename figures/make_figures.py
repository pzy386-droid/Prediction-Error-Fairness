"""Regenerate the paper's figures from results/ (vector PDFs plus PNGs for the README).

    python figures/make_figures.py            # every figure whose inputs exist
Figures whose experiment has not been run are skipped with a message.

Text is typeset by LaTeX (newtxtext + Computer Modern math, as in the AAAI paper), so the PDFs embed
Type 1 fonts only. The style follows the AAAI-27 figure rules: text at least 9 pt at print size,
strokes at least 0.5 pt, colors with a 4.5:1 contrast ratio on white, and series that stay
distinguishable in grayscale through markers, line styles, and hatching. Requires a LaTeX installation.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES, OUT = ROOT / "results", ROOT / "figures"
# One palette for the whole paper (Figure 1 uses the same values): baseline, fairness layer, SFI-X, SFI-C / harm,
# prediction noise, and ink for references such as the oracle.
INK, BASE, FAIR, SFIX, HARM, NOISE = "#1F2328", "#2F6DB0", "#A86200", "#0B7A5E", "#C4402A", "#7B5EA7"
COLORS = {"Children": BASE, "DisablingCondition": FAIR, "Ethnicity": SFIX, "Gender": HARM,
          "PrimaryRace": NOISE, "VeteranStatus": "#8C6D46"}
MARKERS = {"Children": "o", "DisablingCondition": "s", "Ethnicity": "^", "Gender": "D",
           "PrimaryRace": "v", "VeteranStatus": "P"}
LABELS = {"Children": "Children", "DisablingCondition": "Disability", "Ethnicity": "Ethnicity", "Gender": "Gender",
          "PrimaryRace": "Race", "VeteranStatus": "Veteran"}
GATE = {"C": ("SFI-C", HARM), "X": ("SFI-X", SFIX), "O": ("reference oracle", INK)}
COL_W, TEXT_W = 3.3, 7.0  # AAAI column and text width in inches; figures are drawn at print size
FS = 9  # minimum text size (pt) for anything inside a figure
mpl.rcParams.update({
    "text.usetex": True, "text.latex.preamble": r"\usepackage{newtxtext}\usepackage{amsmath}",
    "font.family": "serif", "font.size": FS, "axes.titlesize": FS, "axes.labelsize": FS,
    "xtick.labelsize": FS, "ytick.labelsize": FS, "legend.fontsize": FS,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "lines.linewidth": 1.3, "lines.markersize": 3.2, "axes.edgecolor": INK, "text.color": INK,
    "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.titlelocation": "left",
    "hatch.linewidth": 0.6, "legend.handletextpad": 0.5,
})
SIGMA_TICKS = ([0.001, 0.01, 0.1], [".001", ".01", ".1"])


def title(ax, letter: str, text: str) -> None:
    ax.set_title(rf"\textbf{{({letter})}} {text}", pad=3)


def label_end(ax, x, y, text: str, color: str, dy: float = 0.0, ha: str = "left") -> None:
    ax.annotate(text, (x, y), xytext=(3 if ha == "left" else -3, dy), textcoords="offset points", ha=ha,
                va="center", color=color, fontsize=FS)


def need(*paths: str) -> bool:
    missing = [p for p in paths if not (RES / p).exists()]
    if missing:
        print(f"skip: missing {', '.join(missing)}")
    return not missing


def save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=220, facecolor="white")
    plt.close(fig)
    print(f"wrote figures/{name}.pdf and .png")


def fig2_mechanism() -> None:
    """Order separation (left) and stage agreement averaged over partitions (right), one column wide."""
    if not need("order_separation/order_separation.csv", "noise_matched/summary.csv"):
        return
    o = pd.read_csv(RES / "order_separation/order_separation.csv")
    s = pd.read_csv(RES / "noise_matched/summary.csv")
    s = s[s.grid == "stress"]
    fig, ax = plt.subplots(1, 2, figsize=(COL_W, 1.85))
    ax[0].loglog(o.sigma, -o.theoretical_bias, color=INK, lw=0.8, ls=(0, (3, 2)))
    ax[0].loglog(o.sigma, o.realization_sd, "s-", color=BASE, ms=2.8)
    ax[0].loglog(o.sigma, o.abs_mean_bias, "o-", color=FAIR, ms=2.8)
    ax[0].text(0.00092, 1.3e-2, rf"realized $\propto\sigma^{{{o.fitted_dispersion_order[0]:.2f}}}$", color=BASE)
    ax[0].text(0.0045, 1.0e-6, rf"bias $\propto\sigma^{{{o.fitted_bias_order[0]:.2f}}}$", color=FAIR)
    ax[0].set(xlabel=r"noise $\sigma$", ylabel="fairness-score error", ylim=(4e-7, 6e-2), xlim=(8e-4, 0.08),
              yticks=[1e-6, 1e-4, 1e-2])
    ax[0].set_xticks(SIGMA_TICKS[0], SIGMA_TICKS[1])
    ax[0].minorticks_off()
    title(ax[0], "a", "Order separation")
    grid = sorted(s.sigma.unique())
    x = np.r_[0.0, grid]
    for c, col, mk, lab in (("C_Q", NOISE, "s", r"$C_Q$"), ("C_F", FAIR, "o", r"$C_F$"),
                            ("C_A", INK, "^", r"$C_A$")):
        piv = s.pivot(index="sigma", columns="partition", values=c).loc[grid]
        ax[1].fill_between(x, np.r_[1.0, piv.min(axis=1)], np.r_[1.0, piv.max(axis=1)], color=col, alpha=0.14, lw=0)
        ax[1].plot(x, np.r_[1.0, piv.mean(axis=1)], marker=mk, color=col, ms=2.8, lw=1.1, label=lab)
    ax[1].set(xlabel=r"noise $\sigma$", ylabel="agreement", ylim=(0, 1.03), xlim=(-0.02, 0.82),
              xticks=[0, 0.4, 0.8], xticklabels=["0", ".4", ".8"])
    ax[1].legend(frameon=False, loc="upper right", handlelength=1.4, borderaxespad=0.1, labelspacing=0.2)
    title(ax[1], "b", "Stage agreement")
    save(fig, "fig2_mechanism")


def fig3_noise_matched() -> None:
    """Noise-matched advantage per partition with paired 95% intervals and BH-negative cells, one column wide."""
    if not need("noise_matched/summary.csv", "table2_clean/table2.csv"):
        return
    s = pd.read_csv(RES / "noise_matched/summary.csv")
    s = s[s.grid == "stress"]
    t2 = pd.read_csv(RES / "table2_clean/table2.csv").set_index("partition")
    fig, ax = plt.subplots(figsize=(COL_W, 2.25))
    ax.axhspan(-0.02, 0, color=HARM, alpha=0.06, lw=0)
    ax.axhline(0, color=INK, lw=0.6)
    order = ["Ethnicity", "DisablingCondition", "Children", "PrimaryRace", "VeteranStatus", "Gender"]
    for p in order:
        d = s[s.partition == p].sort_values("sigma")
        x, y = np.r_[0.0, d.sigma], np.r_[t2.loc[p, "clean_advantage"], d["mean"]]
        lo, hi = np.r_[y[0], d.ci_low], np.r_[y[0], d.ci_high]
        lw = 1.8 if p == "Gender" else 1.0
        if p == "Gender":  # intervals for every partition are in the extended version; show the one that reverses
            ax.fill_between(x, lo, hi, color=COLORS[p], alpha=0.18, lw=0)
        ax.plot(x, y, marker=MARKERS[p], ms=3.0, lw=lw, color=COLORS[p], label=LABELS[p],
                zorder=3 if p == "Gender" else 2)
        neg = d[d.negative_after_bh]
        ax.plot(neg.sigma, neg["mean"], "x", color=INK, ms=5.5, mew=1.1, zorder=4)
    ax.text(0.015, -0.0105, "backfire", color=HARM, ha="left")
    ax.set(xlabel=r"additive noise $\sigma$", ylabel=r"paired advantage $G_B-G_I$", xlim=(-0.02, 0.82),
           ylim=(-0.013, 0.092), xticks=np.arange(0, 0.81, 0.2), xticklabels=["0", ".2", ".4", ".6", ".8"],
           yticks=[0, 0.03, 0.06, 0.09], yticklabels=["0", ".03", ".06", ".09"])
    ax.legend(ncol=2, frameon=False, loc="upper right", handlelength=1.6, columnspacing=1.0, labelspacing=0.2)
    save(fig, "fig3_noise_matched")


def fig4_reliability() -> None:
    """Gate coverage (non-trivial interventions): homelessness grid, radius multiplier, Setting 1, objectives."""
    if not need("matched_protocol/main_summary.csv", "matched_protocol/cross_metric_summary.csv",
                "matched_protocol/setting1_summary.csv"):
        return
    m = pd.read_csv(RES / "matched_protocol/main_summary.csv").sort_values("sigma")
    fig, ax = plt.subplots(1, 4, figsize=(TEXT_W, 2.15), gridspec_kw={"width_ratios": [1.15, 0.9, 0.95, 1.45]})
    # (a) coverage and harm across the full grid
    a = ax[0]
    a.axhline(0.1, color=INK, lw=0.6, ls=(0, (1, 1.5)))
    a.text(0.0105, 0.125, r"$\delta=.1$", color=INK)
    a.semilogx(m.sigma, m.O_cov_all, color=INK, ls=(0, (3, 2)), lw=1.2)
    a.semilogx(m.sigma, m.X_cov_all, "o-", color=SFIX, ms=3.0)
    a.semilogx(m.sigma, m.C_cov_all, "s-", color=HARM, ms=3.0)
    a.semilogx(m.sigma, m.X_harm_all, color=SFIX, lw=1.0, ls=(0, (1, 1)))
    a.set(xlabel=r"additive noise $\sigma$", ylabel="coverage", ylim=(0, 0.85))
    a.set_xticks(SIGMA_TICKS[0], SIGMA_TICKS[1])
    a.minorticks_off()
    title(a, "a", "Homelessness, Gini")
    # (b) SFI-C radius multiplier
    b = ax[1]
    sm = m[m.sigma <= 0.01]
    for mult, col, ls, mk in (("0.5", "#B8584A", (0, (3, 1.5)), "o"), ("1", HARM, "-", "s"),
                              ("2", "#7E2617", (0, (4, 1.5, 1, 1.5)), "^")):
        b.plot(sm.sigma, sm[f"Cm{mult}_cov_all"], marker=mk, ms=3.0, color=col, ls=ls,
               label=rf"$m={mult.replace('0.', '.')}$")
    b.legend(frameon=False, loc="upper right", handlelength=2.0, labelspacing=0.2, borderaxespad=0.1)
    b.set(xlabel=r"additive noise $\sigma$", ylabel="SFI-C coverage", xticks=[0.001, 0.005, 0.01],
          xticklabels=[".001", ".005", ".01"])
    title(b, "b", r"SFI-C radius $2m\rho_t$")
    xs = np.arange(3)

    def pair_labels(axis, centers, xc, oc):
        for xi, (x1, o1) in zip(centers, zip(xc, oc)):
            axis.text(xi, max(x1, o1) + 0.025, rf"{round(100 * x1 / o1)}\%", ha="center", color=SFIX)

    # (c) Setting 1: data-grounded errors at the fixed state
    c = ax[2]
    s1 = pd.read_csv(RES / "matched_protocol/setting1_summary.csv")
    s1 = s1[np.isclose(s1.sigma, 0.069)].set_index("noise").loc[["nf:iid", "nf:treatment", "nf:combined"]]
    c.bar(xs - 0.18, s1.O_cov_all, 0.34, color="white", edgecolor=INK, lw=0.7, hatch="////")
    c.bar(xs + 0.18, s1.X_cov_all, 0.34, color=SFIX)
    pair_labels(c, xs, s1.X_cov_all, s1.O_cov_all)
    c.set(xticks=xs, ylabel="coverage", ylim=(0, 0.95))
    c.set_xticklabels(["i.i.d.", "treat-\nment", "resid.-\nfitted"])
    title(c, "c", r"Setting 1, $\sigma=.069$")
    # (d) fairness objectives
    d = ax[3]
    cm = pd.read_csv(RES / "matched_protocol/cross_metric_summary.csv")
    both = pd.concat([m[m.sigma.isin(cm.sigma.unique())].assign(metric="gini"), cm])
    agg = both.groupby("metric")[["C_cov_all", "X_cov_all", "O_cov_all"]].mean().loc[["gini", "maximin", "variance"]]
    w = 0.26
    d.bar(xs - w, agg.O_cov_all, w, color="white", edgecolor=INK, lw=0.7, hatch="////")
    d.bar(xs, agg.X_cov_all, w, color=SFIX)
    d.bar(xs + w, agg.C_cov_all, w, color=HARM, edgecolor="white", lw=0, hatch="....")
    pair_labels(d, xs - w / 2, agg.X_cov_all, agg.O_cov_all)
    d.set(xticks=xs, ylim=(0, 0.95))  # same coverage axis as (c)
    d.set_xticklabels(["Gini", "maximin", "variance"])
    title(d, "d", "Fairness objectives")
    from matplotlib.legend_handler import HandlerTuple
    oracle = (mpl.lines.Line2D([], [], color=INK, ls=(0, (3, 2)), lw=1.2),
              mpl.patches.Patch(facecolor="white", edgecolor=INK, hatch="////", lw=0.7))
    sfix = (mpl.lines.Line2D([], [], color=SFIX, marker="o", ms=3.0), mpl.patches.Patch(facecolor=SFIX))
    sfic = (mpl.lines.Line2D([], [], color=HARM, marker="s", ms=3.0),
            mpl.patches.Patch(facecolor=HARM, edgecolor="white", lw=0, hatch="...."))
    harm = mpl.lines.Line2D([], [], color=SFIX, lw=1.0, ls=(0, (1, 1)))
    handles = [oracle, sfix, sfic, harm]
    labels = ["reference oracle", r"SFI-X (\% of oracle above bars)", "SFI-C", "SFI-X harm in (a)"]
    fig.tight_layout(rect=(0, 0.1, 1, 1), w_pad=0.8)
    fig.legend(handles, labels, frameon=False, ncol=4, loc="lower center", handlelength=3.2, columnspacing=1.6,
               borderaxespad=0.2, handler_map={tuple: HandlerTuple(ndivide=None, pad=0.4)})
    fig.savefig(OUT / "fig4_reliability.pdf")
    fig.savefig(OUT / "fig4_reliability.png", dpi=220, facecolor="white")
    plt.close(fig)
    print("wrote figures/fig4_reliability.pdf and .png")


def dec(v: float) -> str:
    """Tick label without a leading zero: .05, .1, 0."""
    s = f"{v:g}"
    return s.replace("0.", ".", 1) if s.startswith("0.") else s.replace("-0.", "$-$.", 1)


def supp_figures() -> None:
    """Appendix figures of the extended version, in the same style as Figs. 2-4."""
    if need("local_repair/summary.csv"):
        lr = pd.read_csv(RES / "local_repair/summary.csv")
        fig, ax = plt.subplots(figsize=(COL_W, 2.0))
        for m, lab, col, mk in (("giff", "GIFF", FAIR, "o"), ("lcb", "action LCB", BASE, "s"),
                                ("soft", "soft gate", NOISE, "^")):
            d = lr[lr.method == m]
            ax.fill_between(d.sigma, d.adv_ci_low, d.adv_ci_high, color=col, alpha=0.10, lw=0)
            ax.plot(d.sigma, d.advantage, marker=mk, ms=3.0, color=col, label=lab)
        ax.set(xlabel=r"additive noise $\sigma$", ylabel=r"advantage $G_B-G_I$", xticks=[0.05, 0.1, 0.15, 0.2],
               xticklabels=[".05", ".1", ".15", ".2"], yticks=[0, 0.02, 0.04, 0.06],
               yticklabels=["0", ".02", ".04", ".06"], ylim=(0, 0.06))
        ax.legend(frameon=False, loc="upper right", handlelength=1.6, labelspacing=0.2)
        save(fig, "supp_local_repair")
    if need("mechanism_frozen/flip_calibration.csv", "mechanism_frozen/summary.csv"):
        fc = pd.read_csv(RES / "mechanism_frozen/flip_calibration.csv")
        ms = pd.read_csv(RES / "mechanism_frozen/summary.csv")
        fig, ax = plt.subplots(1, 2, figsize=(TEXT_W, 2.1), gridspec_kw={"width_ratios": [1.0, 1.0]})
        ax[0].plot([0, 0.5], [0, 0.5], color=INK, lw=0.8, ls=(0, (3, 2)))
        for (s, d), col, mk in zip(fc.groupby("sigma"), (BASE, FAIR, SFIX, HARM, NOISE), "osD^v"):
            ax[0].plot(d.predicted, d.observed, marker=mk, ms=3.0, lw=1.0, color=col, label=rf"$\sigma={dec(s)}$")
        ax[0].set(xlabel="Gaussian-predicted flip probability", ylabel="observed flip rate",
                  xticks=[0, 0.25, 0.5], xticklabels=["0", ".25", ".5"], yticks=[0, 0.25, 0.5],
                  yticklabels=["0", ".25", ".5"])
        ax[0].legend(frameon=False, loc="upper left", handlelength=1.6, labelspacing=0.15)
        title(ax[0], "a", "Ranking flips, frozen states")
        xs = np.arange(len(ms))
        ax[1].bar(xs, ms.any_change, 0.55, color="white", edgecolor=BASE, lw=0.8, hatch="////")
        ax[1].set(xticks=xs, xticklabels=[dec(v) for v in ms.sigma], ylim=(0.9, 1.0), xlabel=r"additive noise $\sigma$",
                  ylabel="allocations changed", yticks=[0.9, 0.95, 1.0], yticklabels=[".90", ".95", "1"])
        a2 = ax[1].twinx()
        a2.semilogy(xs, ms.margin_ratio_median, "D", color=FAIR, ms=4)
        a2.spines["right"].set_visible(True)
        a2.set_ylabel(r"median margin ratio", color=FAIR)
        a2.tick_params(axis="y", colors=FAIR)
        title(ax[1], "b", "Allocation instability")
        save(fig, "supp_mechanism_validation")
    if need("noise_matched/raw.csv.gz"):
        r = pd.read_csv(RES / "noise_matched/raw.csv.gz")
        r = r[(r.grid == "stress") & (r.partition == "Gender")]
        sig = sorted(r.sigma.unique())
        fig, ax = plt.subplots(figsize=(COL_W, 2.0))
        ax.axhline(0, color=INK, lw=0.6)
        vp = ax.violinplot([r[r.sigma == s].advantage * 1e3 for s in sig], positions=range(len(sig)),
                           showextrema=False, widths=0.75)
        for b in vp["bodies"]:
            b.set_facecolor(HARM)
            b.set_alpha(0.18)
            b.set_edgecolor("none")
        ax.boxplot([r[r.sigma == s].advantage * 1e3 for s in sig], positions=range(len(sig)), widths=0.18,
                   showfliers=False, medianprops={"color": HARM, "lw": 1.2}, boxprops={"lw": 0.7},
                   whiskerprops={"lw": 0.7}, capprops={"lw": 0.7})
        ax.set(xticks=range(len(sig)), xticklabels=[dec(s) for s in sig], xlabel=r"additive noise $\sigma$",
               ylabel=r"$G_B-G_I$ ($\times10^{-3}$)")
        save(fig, "supp_gender_distribution")
    if need("metric_sensitivity/summary.csv"):
        ms = pd.read_csv(RES / "metric_sensitivity/summary.csv")
        names = {"gini": "Gini", "maximin": "maximin", "proportional": "proportional", "variance": "variance"}
        ms["row"] = ms.metric.map(names) + ", " + ms.partition.map(LABELS)
        piv = ms.pivot(index="row", columns="sigma", values="mean_sign")
        piv = piv.loc[[f"{names[mt]}, {LABELS[p]}" for mt in names for p in ("Children", "Gender", "PrimaryRace")]]
        fig, ax = plt.subplots(figsize=(COL_W, 3.1))
        ax.imshow(piv.values, cmap="RdBu", vmin=-1, vmax=1, aspect="auto")
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                v = piv.values[i, j]
                ax.text(j, i, dec(round(v, 2)) if v >= 0 else "$-$" + dec(round(-v, 2)), ha="center", va="center",
                        color="white" if abs(v) > 0.6 else INK)
        ax.set(xticks=range(piv.shape[1]), xticklabels=[dec(c) for c in piv.columns], yticks=range(piv.shape[0]),
               yticklabels=piv.index, xlabel=r"additive noise $\sigma$")
        ax.tick_params(length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        save(fig, "supp_metric_sensitivity")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    fig2_mechanism()
    fig3_noise_matched()
    fig4_reliability()
    supp_figures()
