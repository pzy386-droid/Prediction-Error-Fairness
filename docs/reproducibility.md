# Reproducibility notes

The AAAI-27 paper and its extended version report the results in `results/`, produced by one full run of `scripts/reproduce.py` in the pinned environment (`uv.lock`). This document records how the paper is built from the repository, how the code relates to the submitted version, which components we had to specify ourselves, and where runs can differ.

## How the paper is built from this repository

- **Figures.** Every data figure in the paper and the extended version (Figs. 2–8) is drawn by `figures/make_figures.py` from `results/`; the PDFs in `figures/` are the files the paper includes.
- **Tables.** The result tables of the extended version are written from the summaries in `results/`.
- **Numbers in the text.** `scripts/compare_to_paper.py` checks 149 numbers from the paper and the extended version against `results/` and writes `docs/paper_vs_repo.md`. All 149 match at the printed precision.

## How the code was built

The submitted version's results came from two code bases:

1. **The GIFF homelessness pipeline** (Kumar and Yeoh 2026), with the state-aliasing fix. It is public, and the data it uses are identical (byte for byte, after line-ending normalization) to the files `scripts/download_data.py` fetches.
2. **The SFI code**: the matched certificate protocol, SFI-C / SFI-X / SFI-H, the window-level certificate logs, the synthetic benchmark, and the cross-metric audit. It ran on a rented cloud instance that was released after submission and could not be recovered. Only the submitted figure-source tables survive (`docs/paper_reference/`).

`src/sfi` re-implements the paper's equations and is validated against the surviving evidence. The camera-ready paper reports this implementation's results. Three choices that the submitted text did not spell out were recovered by matching the surviving outputs:

- Additive noise is drawn treatment column by treatment column from `numpy.random.default_rng(seed)`, seeds 0–49. With this stream the rebuilt pipeline reproduces the submitted backfire rates at σ = .1 exactly, and the mean advantages to within .0002.
- Matched-protocol prior states come from the clean **baseline** trajectory.
- Per-household statistics (flip rates, C_F) are weighted by households rather than averaged over windows.

## Changes from the submitted version

The last section of `docs/paper_vs_repo.md` compares this code with the submitted figure source cell by cell. The camera-ready numbers differ from the submitted ones in these places:

- **Fig. 3 at high noise.** For σ ≥ .3 the window solver matters. We use exact min-cost flow; the original used CP-SAT with 8 threads and a 10-second limit. The two solvers break exact ties differently, and trajectories feed decisions forward, so one tie broken differently can change every later window. Mean advantages differ from the submitted figure source by at most .0019 and backfire rates by at most .08. Three VeteranStatus means change sign (σ = .4, .6, .7), all with |mean| < .0015 and p > .69. In both versions Gender is the only partition that is negative after BH correction, at every σ from .3 to .8.
- **Coverage convention.** On a *trivial* window the baseline and the fairness candidate coincide, so D̂ = D_ref = 0 and no gate decision can harm. The paper now reports coverage as the share of windows with a non-trivial intervention, for SFI-X, SFI-C, and the oracle alike (`X_cov_all`, `C_cov_all`, `O_cov_all`): SFI-X covers .721 against an oracle ceiling of .751 at σ = .01. The submitted oracle column counted trivial windows as covered (.841 here, `oracle_all`), and its SFI-X values (.783 at σ = .01) lie between the two conventions (.721 and .794 here); its exact bookkeeping is lost.
- **SFI-C coverage.** .160 at σ = .001 and .033 at σ = .0025, and zero from σ = .005, where the submitted version still reported .014 or less. In both, SFI-C has no on-envelope violation and zero coverage on the stress and logit grids.
- **Ranking flips.** The submitted text compared the predicted swap rate of each household's clean top-two fairness ranking (.0579) with the rate at which the fairness-best intervention changes for any reason (1 − C_F = .061). The matched observed swap rate is .0577.
- **Metric sensitivity.** The minimum direction scores at σ = .4 are −.96 (Gini), −.22 (maximin), −.28 (proportional), and +.04 (variance); each is a mean of 50 signs with standard error up to .14. No partition has a negative variance score at σ = .4 in this run.
- **SFI-H.** We run 50 seeds instead of five. Two of the 42 partition-noise means are negative (PrimaryRace and VeteranStatus at σ = .3), neither significant (BH q ≥ .45).
- **Synthetic benchmark.** The generator was rebuilt from the paper's description (next section). The paper's Fig. 4c now shows SFI-X under data-grounded errors (Setting 1), and the synthetic benchmark appears in the extended version (Table 18).

## Components we specified

| Component | What the paper specifies | What we chose |
|---|---|---|
| Synthetic benchmark (`sfi/synthetic.py`) | two groups, two treatments, 160 individuals, exact capacities of 35/50/65%, risk-minimizing baseline, fairness candidate with weight 4 on the group gap, i.i.d. / heteroskedastic / 0.6-correlated errors, the 4b margin, 500 seeds | Beta-distributed untreated risk (means .25 and .55, concentration 20) with a uniform treatment effect on [0, .7]; heteroskedastic errors with standard deviations .5σ and 1.5σ by group; a SCIP MIP instead of CP-SAT, because CP-SAT could not prove optimality of this formulation within a minute |
| Order-separation map (`mechanism.order_separation`) | a smooth negative-variance map, 100,000 draws at seven scales | K = 12 groups and a deviation of .0725, which reproduce the theoretical-bias column of the submitted figure source exactly; the fitted orders are 2.016 and 1.026 against the theoretical 2 and 1 |
| Logit stress grid | R = sigmoid(logit(R^ref) + ε), with SFI-C envelope scale σ/4 | clipping R^ref to [1e-6, 1 − 1e-6] before the logit |
| Edge-calibrated SFI-C, held-out-maximum SFI-X | calibrated variants of the two gates | calibration per (partition, σ, window) cell for the edge variant, and per (noise, metric, σ) across partitions and windows for the held-out maximum |
| Proportional fairness | Lan et al. (2010) | α = 1 on group success rates 1 − z_k |
| Allocation-margin ratio | M_t / (2 B_t ‖c̃ − c‖∞) | M_t is computed exactly from the cheapest exchange cycle among treatments (every capacity is tight), and B_t = n_t |

In this generator the clean fairness gain (about .11) is large relative to the errors. SFI-C accepts every instance at σ = 0 and stops accepting by σ = .02, SFI-X covers .991 of instances with mean harm .0002, and SFI-C has no on-envelope violation over 135,000 instances. The ungated candidate rarely harms (at most .004), so the benchmark tests coverage and false acceptance rather than the gates' ability to block a harmful candidate.

## Extended-version experiments

The trajectory suites (`trajectories` runs `grounded`, `ext`, `ext_stress`), Setting 1 (`matched_protocol` block `setting1`), the frozen-state audit (`mechanism_frozen`), and the HCPI diagnostic (`hcpi_diagnostic`) were first run with an earlier version of this code. That version gives per-seed results identical to these modules; the parity checks covered the `grounded` and `ext` suites, Setting 1, the frozen audit, and the local repairs.

The external methods are **adapted** for a matched comparison: an HCPI-style bootstrap gate (after Thomas et al. 2015), robust and expected-gain candidates (after Lobo et al. 2024), and posterior sampling (after Devic et al. 2024). They are not the original algorithms. SPIBB was not adapted, because it needs logged data from a deployed baseline.

The HCPI diagnostic consumes random numbers only on non-trivial windows, as the trajectory suites do.

## Known sources of nondeterminism

- **Robust candidate at λ = 1.** The adapted robust candidate solves a MILP with SCIP under a 20-second time limit. For λ = 1 (Gender) the objective has many ties, and some windows hit the limit, so results can depend on machine speed. Every other candidate is solved exactly and deterministically.
- **Library versions.** `uv.lock` pins numpy 2.2.6, pandas 2.3.3, OR-Tools 9.15.6755, and SciPy 1.15. Other versions of numpy's random generator or of OR-Tools may change exact tie-breaking.
- **Re-reading saved results.** `experiments/matched_protocol.py from_raw=true` recalibrates and resummarizes the saved window rows without re-running the windows. It parses them with `float_precision="round_trip"`: pandas' default float parser is not round-trip exact and flips a few gate decisions that sit exactly on a threshold.

## Scope

- All fairness values are relative to the BART reference table `R^ref`. It is model-generated, not ground truth.
- SFI-C's guarantee is one-window and state-conditional. SFI-X's guarantee is marginal over exchangeable calibration episodes. The matched protocol constructs that exchangeability; Setting 2 (past-window calibration) shows what coverage remains without it.
- There is one field pipeline. The synthetic benchmark is an independent known-truth test, not a second field domain.
