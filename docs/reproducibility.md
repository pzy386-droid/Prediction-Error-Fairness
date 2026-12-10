# Reproducibility notes

This document records what this repository reproduces exactly, what it reproduces closely, what it reconstructs, and why some numbers differ from the submitted paper. `docs/paper_vs_repo.md` gives the number-by-number comparison; all numbers below come from one full run of `scripts/reproduce.py` with the pinned environment (`uv.lock`).

## What happened to the original code

The submitted results were produced by two code bases:

1. **The GIFF homelessness pipeline** (Kumar and Yeoh 2026), with the state-aliasing fix of supplement Sec. 9. It is public, and the data it uses are identical (byte for byte, after line-ending normalization) to the files `scripts/download_data.py` fetches.
2. **The SFI code**: the matched certificate protocol, SFI-C / SFI-X / SFI-H, the window-level certificate logs, the synthetic benchmark, and the cross-metric audit. It ran on a rented cloud instance that was released after submission, and it could not be recovered. Only the submitted figure-source tables survive (`docs/paper_reference/`).

The local-repair ablation and the stage-agreement diagnostics also survive in their original form; they were written before the aliasing fix, so their saved outputs cannot be cited, and this repository re-runs them on the fixed pipeline.

Everything in `src/sfi` is therefore a re-implementation from the paper's equations, validated against the surviving evidence.

## Exactly reproduced

| Result | Paper | This repository |
|---|---|---|
| Table 2, all six partitions (G_B, G_I, Gini reduction, risk cost) | printed values | identical; `tests/test_mechanism_and_data.py` checks Gender |
| Frozen-state mechanism audit at σ = .01 | .0579 predicted vs .0577 observed ranking flips; 96.9% of 10,800 allocations change; median margin ratio 5.4e-6 | .0579, .0577, 96.9%, 10,800, 5.43e-6 |
| Residual decomposition | .1765, .1670, +.006, σ ≈ .069 / .097 | .1765, .1670, +.0062, .0689 / .0974 |
| Clipping rates (σ = .1 to .8) | 3.44% to 55.28% | identical |
| SFI-C envelope coverage at σ = .001; on-envelope violations | .9906; 0 | .9906; 0 |
| SFI-X held-out maximum at σ = .1 | .00023 | .00023 |
| Extended-version numbers (GIFF and SFI-X reversal rates under residual-fitted noise, Setting 2 maximum window harm, HCPI-style Gender reversal, adapted-baseline harm ranges) | extended version | identical to the printed precision |

The exact agreement depends on three choices that the paper does not spell out and that we recovered by matching the surviving outputs:

- Additive noise is drawn treatment column by treatment column from `numpy.random.default_rng(seed)`, seeds 0–49.
- Matched-protocol prior states come from the clean **baseline** trajectory. The clean GIFF trajectory gives an oracle coverage of .67 instead of .841.
- Per-household statistics (flip rates, C_F) are weighted by households rather than averaged over windows.

## Reproduced closely

**Fig. 3 and supplement Table 1 (noise-matched advantage).** For σ ≤ .2, the backfire rates equal the figure source in 22 of 24 cells (the other two differ by .02), and the mean advantages agree to within 5e-6 in every cell except Children at σ = .1 (.02646 against .02626) and a few σ = .2 cells (at most .00007). For σ ≥ .3 the window solver matters. We use exact min-cost flow, while the original used CP-SAT with 8 threads and a 10-second limit. The two solvers break exact ties differently, and trajectories feed decisions forward, so one tie broken differently can change every later window. Mean advantages differ from the figure source by at most .0019, and backfire rates by at most .08 (PrimaryRace at σ = .8: .60 against .52). Three VeteranStatus means change sign (σ = .4, .6, .7), all with |mean| < .0015 and p > .69. As in the paper, Gender is the only partition that is negative after BH correction, at every σ from .3 to .8.

**Local repairs at σ = .1.** Mean Gini, advantage, and C_F agree to within .0002 (GIFF advantage .0265 against .0263, which is the Children cell above).

**SFI-X coverage in the matched protocol.** On a *trivial* window the baseline and the fairness candidate coincide, so D̂ = D_ref = 0. The paper does not say how trivial windows enter the coverage, and the two readings bracket its numbers:

| σ | Paper | Non-trivial interventions only (`X_cov_all`) | Gate decisions on all windows, trivial windows counted (`X_dec_all`) |
|---|---|---|---|
| .01 | .783 | .721 | .794 |
| .1 | .477 | .459 | .518 |
| .2 | .263 | .249 | .300 |

The paper's oracle column counts trivial windows as covered (`oracle_all`, which gives .8415 against .841 at σ = .01). Harm is unaffected by the convention, since a trivial window cannot harm: .0007 / .014 / .022 against .0009 / .011 / .018, and the worst-partition harm over the grid is .038 against .032, far below δ = .1. The gap that remains could not be traced, because the original seed streams and coverage bookkeeping are lost.

**SFI-C coverage.** .160 at σ = .001 (paper .134) and .033 at σ = .0025 (paper .043); it is zero from σ = .005, where the paper still reports .014, .003, and .0001 at σ = .005, .0075, and .01. In both, SFI-C has no on-envelope violation and zero coverage on the stress grid (σ ≥ .05) and on the logit grid.

**Cross-metric certificates (supplement Table 4, Fig. 4d).** The oracle columns match (.837 / .883 / .916 against .840 / .892 / .920 for Gini / variance / maximin) and SFI-X harm agrees to within .001. SFI-X coverage depends strongly on the trivial-window convention here, because 41% of the variance windows and 47% of the maximin windows are trivial (10% for Gini). Counting trivial windows, as the oracle column does, SFI-X covers .755 / .638 / .866 against the paper's .744 / .625 / .809; counting only non-trivial interventions it covers .681 / .421 / .411. SFI-C coverage is .039 / 0 / .043 against .090 / 0 / .042. The Gini row uses the six partitions of the main grid at the five cross-metric scales.

**Metric sensitivity (supplement Fig. 5).** The minimum direction scores at σ = .4 are −.96 (Gini), +.04 (variance), −.22 (maximin), and −.28 (proportional), against −1.00, −.16, −.38, and −.36. Each score is a mean of 50 signs (standard error up to .14), and σ = .4 trajectories depend on solver tie-breaking as in Fig. 3. Unlike the paper, no partition has a negative variance score at σ = .4 in this run. Gender's variance and maximin scores are already −1 at σ = 0.

**SFI-H pilot.** The paper used five seeds; we run 50. Two of the 42 partition-noise means are negative (PrimaryRace and VeteranStatus at σ = .3), neither significant (BH q ≥ .45); the paper reports one of 42.

## Reconstructed (new numbers)

| Component | What the paper specifies | What we had to choose |
|---|---|---|
| Synthetic benchmark (`sfi/synthetic.py`) | two groups, two treatments, 160 individuals, exact capacities of 35/50/65%, risk-minimizing baseline, fairness candidate with weight 4 on the group gap, i.i.d. / heteroskedastic / 0.6-correlated errors, the 4b margin, 500 seeds | the outcome generator; the heteroskedastic and correlated error forms; a SCIP MIP instead of CP-SAT, because CP-SAT could not prove optimality of this formulation within a minute |
| Order-separation map (`mechanism.order_separation`) | a smooth negative-variance map, 100,000 draws at seven scales | K = 12 groups and a deviation of .0725, which reproduce the theoretical-bias column of the figure source exactly. The fitted orders are 2.016 and 1.026, against 2.033 and 1.003. |
| Logit stress grid | R = sigmoid(logit(R^ref) + ε), with SFI-C envelope scale σ/4 | clipping R^ref to [1e-6, 1 − 1e-6] before the logit |
| Edge-calibrated SFI-C, held-out-maximum SFI-X | supplement Sec. 4 | calibration is done per (partition, σ, window) cell for the edge variant, and per (noise, metric, σ) across partitions and windows for the held-out maximum |
| Proportional fairness | Lan et al. (2010) | α = 1 on group success rates 1 − z_k |
| Allocation-margin ratio | M_t / (2 B_t ‖c̃ − c‖∞) | M_t is computed exactly from the cheapest exchange cycle among treatments (every capacity is tight), and B_t = n_t |

**The synthetic benchmark does not reproduce Fig. 4c.** Its clean risk cost is about .025, as in the paper, but its clean fairness gain is about .1 rather than .23, and we found no generator of the specified form that reaches .23. Consequences at δ = .1:

- SFI-C accepts every instance at σ = 0, 78% (i.i.d.) at σ = .005, 3% at σ = .01, and none from σ = .02. The paper accepts every instance through σ = .01.
- SFI-X covers .991 of the grid (paper .958), with mean harm .0002 and worst-cell harm .004; SFI-C has no on-envelope violation.
- The ungated candidate never harms at any σ ≤ .24, whereas the paper reports harm .0107 and .072 for i.i.d. errors at σ = .2 and .24. The reconstruction therefore checks coverage and the absence of false acceptances, but it does not exercise the gates' ability to block a harmful candidate.

## Extended-version experiments

The extended-version experiments (`trajectories` runs `grounded`, `ext`, `ext_stress`; `matched_protocol` block `setting1`; `mechanism_frozen`; `hcpi_diagnostic`) were first run with an earlier version of this code. That version gives per-seed results identical to these modules; the parity checks covered the `grounded` and `ext` suites, Setting 1, the frozen audit, and the local repairs. The external methods are **adapted** for a matched comparison: an HCPI-style bootstrap gate (after Thomas et al. 2015), robust and expected-gain candidates (after Lobo et al. 2024), and posterior sampling (after Devic et al. 2024). They are not the original algorithms. SPIBB was not adapted, because it needs logged data from a deployed baseline.

The HCPI diagnostic consumes random numbers only on non-trivial windows (as in the trajectory suites). Its coverage figures therefore differ slightly from the earlier diagnostic run, which also drew bootstrap samples on trivial windows.

## Known sources of nondeterminism

- **Robust candidate at λ = 1.** The adapted robust candidate solves a MILP with SCIP under a 20-second time limit. For λ = 1 (Gender) the objective has many ties, and some windows hit the limit, so results can depend on machine speed. Every other candidate is solved exactly and deterministically.
- **Library versions.** `uv.lock` pins numpy 2.2.6, pandas 2.3.3, OR-Tools 9.15.6755, and SciPy 1.15. Other versions of numpy's random generator or of OR-Tools may change exact tie-breaking.
- **Re-reading saved results.** `experiments/matched_protocol.py from_raw=true` recalibrates and resummarizes the saved window rows without re-running the windows. It parses them with `float_precision="round_trip"`: pandas' default float parser is not round-trip exact and flips a few gate decisions that sit exactly on a threshold.

## Scope reminders

- All fairness values are relative to the BART reference table `R^ref`. It is model-generated, not ground truth.
- SFI-C's guarantee is one-window and state-conditional. SFI-X's guarantee is marginal over exchangeable calibration episodes. The matched protocol constructs that exchangeability; Setting 2 (past-window calibration) shows what coverage remains without it.
- There is one field pipeline. The synthetic benchmark is an independent known-truth test, not a second field domain.
