<h1 align="center">When Fairness Interventions Backfire</h1>

<p align="center"><b>A Reliability Theory for Post-Hoc Fair Allocation under Prediction Error</b></p>

<p align="center">
  <b>Ziyang Peng</b><sup>1</sup> · <b>Zihan Zhou</b><sup>2</sup> · <b>Haojun Hu</b><sup>1</sup> · <b>Baixiu Chen</b><sup>3</sup><br>
  <sup>1</sup>South China University of Technology · <sup>2</sup>Peking University · <sup>3</sup>Shanghai International Studies University
</p>

<p align="center">
  <b>AAAI-27 · Main Technical Track</b><br>
  <a href="paper/SFI_extended.pdf"><b>Extended version (PDF)</b></a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#main-results">Main results</a> ·
  <a href="#reproducibility">Reproducibility</a> ·
  <a href="#citation">Citation</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/AAAI-2027-1F4E79" alt="AAAI 2027">
  <img src="https://img.shields.io/badge/python-3.10%E2%80%933.12-3776AB" alt="Python 3.10–3.12">
  <img src="https://img.shields.io/badge/env-uv-5C4EE5" alt="uv">
  <img src="https://img.shields.io/badge/license-MIT-2E8B57" alt="License: MIT">
</p>

---

Post-hoc fairness layers are attractive because they change who receives what without retraining the predictor. We show that this is also their weak point: the fairness layer computes its intervention from the same uncertain predictions that drive the allocation, so prediction error reaches the fairness signal before a capacity-constrained optimizer acts on it.

We ask one sharp question: **is the fairness layer better than a baseline that receives the same noisy predictions and does not intervene?** Our answer has three parts. A **noise-matched evaluation** isolates the harm the fairness layer itself causes. A **bias–deviation theory** explains why debiasing cannot fix it. And **Selective Fairness Intervention (SFI)** builds both complete allocations from the same observation and executes the fairer one only when its estimated advantage clears a reliability margin.

<p align="center">
  <img src="docs/assets/fig1_sfi_architecture.png" width="900" alt="SFI in one decision window. (a) Both policies read the same noisy predictions and group state. (b) A risk-minimizing baseline and a fairness layer solve the same capacity-constrained program and differ only in the fairness term. (c) Projected group means give the estimated advantage. (d) The reliability gate executes the fairness allocation only if the advantage clears a calibrated quantile (SFI-X) or a certified radius (SFI-C); the executed allocation updates the group state for the next window.">
  <br><em><b>Figure 1.</b> SFI in one decision window. (a) Both policies read the same noisy predictions and group state.
  (b) The baseline and the fairness layer solve the same capacity-constrained program and differ only in the fairness term.
  (c) Projected group means give the estimated advantage D̂<sub>t</sub>. (d) SFI executes the fairness allocation only if
  D̂<sub>t</sub> clears a margin: a calibrated quantile (SFI-X, Theorem 2) or a certified radius (SFI-C, Theorem 1).</em>
</p>

## Highlights

| | |
|---|---|
| **96.9%** | of capacity-constrained allocations change at σ = .01, although only **5.8%** of fairness rankings flip |
| **23–82%** | of the clean fairness gain is lost in four of six partitions at the predictor's own error scale |
| **96%** | of the oracle's safe interventions recovered by SFI-X at σ = .01, with harm .0007 against a target of .1 |
| **0** | violations of SFI-C's certificate across 712,800 logged decisions |
| **72%** | of GIFF's final fairness gain kept (median) by SFI-X calibrated only on past windows, at about a tenth of the risk cost |

## Main results

Our testbed is GIFF, a fairness-aware allocation method, on a homelessness services pipeline: 13,940 households, 72 capacity-constrained decision windows, four interventions, six protected-attribute partitions, and 50 paired seeds per noise level. Every policy is scored against the same fixed reference table `R^ref`.

### 1. The fairness gain is real, and fragile

We give the baseline and the fairness-aware policy the same perturbed predictions and score both against the same reference. Only the fairness layer differs, so the noise-matched advantage measures exactly what the intervention causes:

```math
A_s(\sigma) = \mathbb{E}\left[ G_s(x^B_\sigma) - G_s(x^I_\sigma) \right]
```

$`G_s`$ is the group Gini of partition $`s`$; $`A_s(\sigma) > 0`$ favors the intervention, and $`A_s(\sigma) < 0`$ is **relative fairness backfire**.

<p align="center">
  <img src="docs/assets/fig3_noise_matched.png" width="560" alt="Noise-matched GIFF advantage against additive noise for six partitions. Advantages shrink quickly as noise grows; Gender is significantly negative from sigma .3 to .8.">
  <br><em><b>Figure 3.</b> Noise-matched advantage; positive values favor GIFF. Crosses mark cells that stay negative after Benjamini–Hochberg correction over 48 tests.</em>
</p>

- **Without noise, GIFF works.** It cuts the group Gini by 29.8–97.8% across all six partitions, at a cost of 0.71–14.85% in predicted re-entry.
- **At the predictor's own error scale, much of the gain disappears.** We measure that scale on observed outcomes (σ ≈ .07–.10). There the clean advantage shrinks by 23–82% in four partitions and vanishes for VeteranStatus.
- **A single deployment can end less fair than doing nothing.** At σ = .1, five partitions end less fair than the baseline in 12–52% of paired draws. Under errors fitted to the outcome residuals, the rate reaches 36% for DisablingCondition (4% under i.i.d. errors) and 58% for VeteranStatus.
- **Larger errors reverse the mean.** A statistically significant mean reversal takes three to four times the estimated error: Gender's advantage is significantly negative at every σ from .3 to .8, after correction over 48 tests.

### 2. Why: first-order error meets a small margin

For a locally smooth fairness map, we prove that centered prediction noise biases the fairness signal only at second order but perturbs each realization at first order:

```math
\mathbb{E}\left[\hat\phi_c - \phi_c\right] = O(\sigma^2), \qquad \hat\phi_c - \phi_c = O_p(\sigma)
```

Debiasing corrects the smaller term. Decisions move with the larger one, and the constrained optimizer amplifies it.

<p align="center">
  <img src="docs/assets/fig2_mechanism.png" width="600" alt="(a) Mean bias of the fairness score grows like sigma squared and its realization error like sigma, matching the theory. (b) Agreement with the clean run falls at the prediction, fairness-signal, and allocation stages.">
  <br><em><b>Figure 2.</b> (a) Order separation in a smooth negative-variance map. (b) Agreement with the clean run for raw predictions (C<sub>Q</sub>), the fairness signal (C<sub>F</sub>), and the final allocation (C<sub>A</sub>).</em>
</p>

- **Our margin analysis predicts the flips.** At σ = .01, the Gaussian approximation predicts that 5.79% of households swap their top-two fairness ranking; over 2.09 million comparisons we observe 5.77%.
- **The optimizer amplifies them.** 96.9% of 10,800 window allocations change and 12.2% of households receive a different intervention, because competing feasible allocations sit far closer together than the perturbation (median margin ratio 5.4 × 10⁻⁶).
- **So the fix has to act on the allocation.** At σ = .1, an action-level lower confidence bound and a soft gate raise fairness-ranking agreement from .401 to .415 and .450, yet GIFF still has the lowest final Gini (.1022 against .1041 and .1051).

### 3. SFI: decide at the allocation level

SFI builds the baseline allocation $`x_t^B`$ and the fairness-aware allocation $`x_t^I`$ from the same observation and intervenes only when the estimated gain clears a margin $`r_t`$. It works with any candidate generator, fairness functional, and feasible family:

```math
x_t^{\mathrm{SFI}} =
\begin{cases}
x_t^I & \text{if } \hat D_t \ge r_t \\
x_t^B & \text{otherwise}
\end{cases}
\qquad\text{where}\quad \hat D_t = \hat S_t(x_t^I) - \hat S_t(x_t^B)
```

| Variant | Margin | Guarantee |
|---|---|---|
| **SFI-C** | Certified radius from a prediction envelope and a fairness Lipschitz constant | **Theorem 1:** no harm in the current window with probability at least 1 − δ, conditional on the state, under the envelope and Lipschitz conditions |
| **SFI-X** | Split-conformal quantile of the advantage error | **Theorem 2:** P(act and harm) ≤ δ in finite samples, under exchangeable calibration |
| **SFI-H** | Heuristic margin that scales with σ | Falls back at high noise; no certificate |

<p align="center">
  <img src="docs/assets/fig4_reliability.png" width="900" alt="Coverage of the gates at delta .1. (a) SFI-X stays close to the reference oracle at low noise while SFI-C abstains from sigma .005 on. (b) SFI-C coverage for scaled radii. (c) SFI-X reaches 72 to 75 percent of the oracle under data-grounded errors. (d) SFI-X reaches 90 to 93 percent of the oracle for Gini, maximin, and variance.">
  <br><em><b>Figure 4.</b> Coverage of the gates at δ = .1: the share of windows in which a gate executes a non-trivial intervention. Percentages give SFI-X relative to the reference oracle.</em>
</p>

- **SFI-C keeps its certificate.** None of its 712,800 logged decisions violates the guarantee. The price is abstention: the certified radius grows with the number of feasible assignments, so coverage falls from .160 at σ = .001 to zero from σ = .005 on.
- **SFI-X recovers almost all the safe interventions.** By calibrating the one quantity that matters, the error of the estimated advantage, it acts in .721 of windows at σ = .01 against an oracle ceiling of .751 (96%), with harm .0007. Where SFI-C is silent it keeps acting: .459 and .249 of windows at σ = .1 and .2, with harm .014 and .022; the worst partition stays at .038, below δ = .1.
- **It carries across objectives and error models.** SFI-X reaches 92%, 93%, and 90% of the oracle's coverage for the Gini, maximin, and variance objectives, and 72–75% under data-grounded errors at σ = .069, with harm at most .010.
- **It holds up in deployment.** Calibrated only on earlier windows of the same trajectory, SFI-X acts in 6% of windows, keeps window harm at or below .051, and retains a median 72% of GIFF's final fairness gain at 0.27% added risk, against 2.86% for GIFF.
- **Adapted baselines do not control harm.** Robust, expected-gain, posterior-sampling, and HCPI-style candidates (adapted after Lobo et al. 2024, Devic et al. 2024, and Thomas et al. 2015) reach maximum window harm of .163–.626. SFI-X wrapped around GIFF, the robust candidate, or the expected-gain candidate stays at or below .049.

**What the guarantees cover.** Every fairness value and guarantee is relative to the reference table `R^ref`, which is model-generated, because counterfactual outcomes are unobserved. Both theorems concern single decision windows, so we report trajectory-level fairness and utility separately. The evidence comes from one field pipeline with simulated decision-time error, plus a synthetic benchmark with known truth.

## Quick start

You need Python 3.10–3.12 and [uv](https://docs.astral.sh/uv/). No commercial solver is required: OR-Tools provides min-cost flow, CP-SAT, and SCIP.

```bash
uv sync                                     # pinned environment from uv.lock
uv run python scripts/download_data.py      # fetches the data at a pinned commit and verifies SHA-256
uv run pytest                               # 45 tests, a few seconds
```

Reproduce the results:

```bash
uv run python scripts/reproduce.py preset=smoke    # every experiment at small scale, a few minutes
uv run python scripts/reproduce.py                 # paper settings, about 6 hours on a laptop with up to 6 workers
uv run python figures/make_figures.py              # redraw every figure from results/
uv run python scripts/compare_to_paper.py          # check the paper's numbers against results/
```

Each experiment also runs on its own, and any config field can be overridden on the command line:

```bash
uv run python experiments/noise_matched.py seeds=10 workers=4
uv run python experiments/matched_protocol.py from_raw=true   # recalibrate saved window rows without re-running them
```

Experiments use at most 6 worker processes (`SFI_MAX_WORKERS`), check free memory before starting a pool (about 0.9 GB per worker), and never run two pools at once. Every output folder records the resolved `config.yaml` and an `environment.json` with package versions and the git commit. `results/` already holds the summaries and per-seed tables of the full run, so the figures and the comparison can be regenerated without re-running any experiment.

The data are not redistributed; see [`data/README.md`](data/README.md).

## Reproducibility

**The paper is generated from this repository.** Every data figure in the paper and its extended version (Figs. 2–8) is a file in [`figures/`](figures/), drawn by `figures/make_figures.py` from `results/`, and the extended version's result tables are written from the same files. [`scripts/compare_to_paper.py`](scripts/compare_to_paper.py) checks the numbers cited in the text against `results/` and writes [`docs/paper_vs_repo.md`](docs/paper_vs_repo.md): **all 149 match at the printed precision.**

`src/sfi` is a clean implementation of the paper's equations. We audit it against the public GIFF pipeline and against the figure source of the submitted version, whose backfire rates it reproduces exactly at σ = .1. [`docs/reproducibility.md`](docs/reproducibility.md) documents the remaining differences, the synthetic benchmark's generator, and the sources of nondeterminism.

## Where each result comes from

Tables 1–3 and Figs. 1–4 are in the paper; Tables 4–18 and Figs. 5–8 are in the [extended version](paper/SFI_extended.pdf).

| Result | Experiment | Output in `results/` |
|---|---|---|
| Table 2: clean trade-off | `table2_clean` | `table2_clean/table2.csv` |
| Fig. 3, Tables 5–6, Fig. 5: noise-matched advantage, BH over 48 tests | `noise_matched` (grids `stress`, `realistic`, `heteroskedastic`) | `noise_matched/summary.csv` |
| Table 4: residual decomposition and the realistic error scale | `residual_audit` | `residual_audit/residual_audit.csv` |
| Fig. 2a: order separation | `order_separation` | `order_separation/order_separation.csv` |
| Fig. 2b: stage agreement C_Q, C_F, C_A | `noise_matched` | `noise_matched/summary.csv` |
| Table 7, Fig. 6: ranking flips, allocation changes, margin ratio | `mechanism_frozen` | `mechanism_frozen/summary.csv`, `flip_calibration.csv` |
| Table 8, Fig. 7: local repairs (action-level LCB, soft gate) | `local_repair` | `local_repair/summary.csv` |
| Fig. 4a–b, Tables 9–10: SFI-C, SFI-X, oracle | `matched_protocol` (blocks `main`, `logit`) | `matched_protocol/main_summary.csv`, `logit_summary.csv` |
| Fig. 4d, Table 11: Gini, maximin, variance | `matched_protocol` (block `cross_metric`) | `matched_protocol/cross_metric_summary.csv` |
| Fig. 4c, Table 12: Setting 1, data-grounded errors | `matched_protocol` (block `setting1`) | `matched_protocol/setting1_summary.csv` |
| Tables 13–14: Setting 2, past-window calibration and ACI | `trajectories` (run `grounded`) | `trajectories/grounded_summary.csv` |
| Table 3, Table 15: adapted baselines | `trajectories` (runs `ext`, `ext_stress`), `robust_lambda` | `trajectories/ext_summary.csv`, `ext_stress_summary.csv` |
| Table 16: why the HCPI-style gate fails | `hcpi_diagnostic` | `hcpi_diagnostic/summary.csv` |
| Fig. 8: other fairness objectives | `metric_sensitivity` | `metric_sensitivity/summary.csv` |
| Table 17: SFI-H | `trajectories` (run `sfih_pilot`) | `trajectories/sfih_pilot_summary.csv` |
| Table 18: synthetic benchmark with known truth | `synthetic_benchmark` | `synthetic_benchmark/summary.csv` |

The external methods are adaptations built for a matched comparison on this pipeline, not the original algorithms.

## Repository layout

```
src/sfi/
  data.py         download, verification, 72-window layout
  pipeline.py     GIFF costs (Eq. 2, aliasing fix), exact min-cost-flow windows, trajectories, reference scoring
  fairness.py     Gini, variance, maximin, proportional fairness; l1-Lipschitz constants
  noise.py        Eq. 3 additive and logit noise; residual-fitted error models
  gates.py        SFI-C radius (Eqs. 14-16), SFI-X conformal margin (Eq. 19), SFI-H margin, bootstrap gate
  candidates.py   GIFF and the adapted external candidates
  policies.py     gated 72-window trajectories (Setting 2 calibration, ACI, oracle)
  matched.py      matched protocol with five-fold seed calibration
  mechanism.py    stage agreement, Eq. 8 flip prediction, allocation margin, local repairs, order separation
  synthetic.py    synthetic two-group benchmark with known truth
  stats.py        paired t, Wilcoxon, Benjamini-Hochberg
  parallel.py     bounded worker pools
  runner.py       configs, caching, provenance
experiments/      one script per result (see the table above)
configs/          one YAML per experiment, each with a `smoke` preset
scripts/          download_data.py, reproduce.py, compare_to_paper.py
results/          summaries and per-seed tables of the full run (window-level logs are regenerated, not tracked)
figures/          make_figures.py and every data figure of the paper (PDF and PNG)
paper/            the extended version with proofs and appendix
tests/            pytest suite (aliasing fix, solver optimality, certificate bounds)
docs/             reproducibility notes, the paper-vs-repository check, README figures
```

## Implementation notes

- **Reference outcomes.** Allocations are scored with the BART prediction table `R^ref` of Kube et al. (2019). It is a fixed, model-generated reference, not ground truth; every fairness value and every SFI guarantee is relative to it.
- **Window solver.** Each window's integer program (one intervention per household, exact proportional capacities) is a transportation problem, which we solve exactly with integer min-cost flow. It has the same optimum as GIFF's CP-SAT model, and a test compares the two.
- **Aliasing fix.** The upstream GIFF helper mutated the caller's group state through an `np.asarray` view. `sfi.pipeline.fairness_gain_row` copies the state; `tests/test_pipeline.py` checks non-mutation and action-permutation equivariance.
- **Noise streams.** Additive noise is drawn treatment column by treatment column with `numpy.random.default_rng(seed)`, seeds 0–49. The residual-fitted models draw one `(n, 4)` matrix per seed.

## Citation

If you use this code or build on the paper, please cite:

```bibtex
@inproceedings{peng2027fairness,
  title     = {When Fairness Interventions Backfire: A Reliability Theory for Post-Hoc Fair Allocation under Prediction Error},
  author    = {Peng, Ziyang and Zhou, Zihan and Hu, Haojun and Chen, Baixiu},
  booktitle = {Proceedings of the 41st AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

Please also cite the data sources listed in [`data/README.md`](data/README.md). The code is released under the MIT License; the data are not.
