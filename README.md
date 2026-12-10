# When Fairness Interventions Backfire

**We show when post-hoc fairness makes an allocation less fair, why it happens, and how to intervene only when it helps.**

Accepted at AAAI-27 · *A Reliability Theory for Post-Hoc Fair Allocation under Prediction Error* · [Extended version with proofs and appendix (PDF)](paper/SFI_extended.pdf)

**Ziyang Peng**<sup>1</sup>, **Zihan Zhou**<sup>2</sup>, **Haojun Hu**<sup>1</sup>, **Baixiu Chen**<sup>3</sup>  
<sup>1</sup>South China University of Technology · <sup>2</sup>Peking University · <sup>3</sup>Shanghai International Studies University

![Python 3.10–3.12](https://img.shields.io/badge/python-3.10%E2%80%933.12-3776AB)
![uv](https://img.shields.io/badge/env-uv-5C4EE5)
![License: MIT](https://img.shields.io/badge/license-MIT-2E8B57)

Post-hoc fairness is attractive because it changes decisions without retraining the predictor. But the intervention is computed from the same uncertain predictions that drive the allocation, so prediction error can reach the fairness signal before a constrained optimizer acts on it.

We isolate that risk with a sharp question: **is the fairness layer better than a baseline that sees the same noisy predictions and does not intervene?** We answer it with a noise-matched evaluation, explain the failure with a bias–deviation theory, and resolve it with **Selective Fairness Intervention (SFI)**, which executes a fairness-aware allocation only when its estimated advantage clears a reliability margin.

<p align="center">
  <img src="docs/assets/paper_fig1_overview.png" width="860" alt="Three panels: a controlled comparison of baseline and fairness policies on shared noisy predictions; the backfire mechanism, where first-order error crosses a small margin; and the SFI gate, which executes the fairness candidate or falls back to the baseline.">
</p>

| | At a glance |
|---|---|
| **96.9%** | of constrained allocations change at σ = .01, while only 5.8% of fairness rankings flip |
| **σ = .3–.8** | Gender's advantage is significantly negative at every level, after correction over 48 tests |
| **0** | on-envelope violations for the certified SFI-C across 1,454,400 logged decisions |
| **93%** | of achievable interventions recovered by SFI-X at σ = .01 (.783 against an oracle ceiling of .841), with harm .00088 |

[Main findings](#main-findings) · [Quick start](#quick-start) · [Reproducibility](#reproducibility) · [Where each result comes from](#where-each-result-comes-from) · [Repository layout](#repository-layout)

## Main findings

### 1. Clean fairness gains erode under noise, and can reverse

We give the baseline and the fairness-aware policy the same perturbed prediction table and score both against the same fixed reference table. Only the fairness layer differs, so the noise-matched advantage isolates what the intervention itself causes:

```math
A_s(\sigma) = \mathbb{E}\left[ G_s(x^B_\sigma) - G_s(x^I_\sigma) \right]
```

$`G_s`$ is the group Gini of partition $`s`$, so $`A_s(\sigma) > 0`$ favors the intervention and $`A_s(\sigma) < 0`$ is relative backfire. Our testbed is GIFF on a homelessness allocation pipeline: 13,940 households, 72 capacity-constrained windows, six attribute partitions, and 50 paired seeds at each noise level.

<p align="center">
  <img src="docs/assets/paper_fig3_noise_matched.png" width="560" alt="Paired advantage of GIFF over the baseline against additive noise, for six partitions. Advantages shrink quickly with noise; Gender stays below zero from sigma .3 to .8.">
  <br><em>Paper Fig. 3. Positive values favor GIFF. Black crosses mark negative cells retained after Benjamini-Hochberg correction over 48 tests.</em>
</p>

- **The clean gain is real.** Without noise, GIFF cuts the Gini by 29.8–97.8% across the six partitions, at a cost of .71–14.85% in predicted re-entry risk.
- **Erosion starts at the model's own error scale.** At σ ≈ .07–.10, measured by a residual decomposition on observed outcomes, the clean advantage falls by 23–70% in four partitions and VeteranStatus turns negative in mean.
- **More noise brings reversal.** Gender, the partition with the smallest clean margin, has a significantly negative advantage at every σ from .3 to .8.

### 2. Why: first-order error meets a small margin

For a locally smooth fairness map, we prove that centered prediction noise creates a second-order mean bias but a first-order realized error:

```math
\mathbb{E}\left[\hat\phi_c - \phi_c\right] = O(\sigma^2), \qquad \hat\phi_c - \phi_c = O_p(\sigma)
```

Debiasing corrects the smaller term. The decision depends on the larger one.

<p align="center">
  <img src="docs/assets/paper_fig2_mechanism.png" width="640" alt="Left: mean bias grows like sigma squared while realization deviation grows like sigma. Right: agreement with the clean run falls at the raw prediction, fairness signal, and allocation stages.">
  <br><em>Paper Fig. 2. (a) Order separation in a smooth negative-variance map. (b) Agreement with the clean run at the prediction, fairness, and allocation stages.</em>
</p>

- **Our margin analysis predicts the flips.** At σ = .01, the Gaussian approximation predicts that .0579 of top-two fairness rankings flip, and we observe .0577.
- **The allocator amplifies them.** 96.9% of 10,800 constrained allocations change, because competing feasible allocations sit far closer together than the perturbation (median margin ratio 5.4 × 10⁻⁶).
- **So the fix has to act on the allocation.** At σ = .1 on Children, an action-level LCB and a soft gate raise fairness-ranking agreement from .401 to .415 and .450, yet final Gini moves from .10241 to .10413 and .10508.

### 3. Our answer: decide at the allocation level

SFI builds both complete candidates from the same observation and intervenes only when the estimated gain clears a margin $`r_t`$. It works with any candidate generator, fairness functional, and feasible family for which uncertainty supplies a valid margin:

```math
x_t^{\mathrm{SFI}} =
\begin{cases}
x_t^I & \text{if } \hat D_t \ge r_t \\
x_t^B & \text{otherwise}
\end{cases}
\qquad\text{where}\quad \hat D_t = \hat S_t(x_t^I) - \hat S_t(x_t^B)
```

| Variant | Margin | What it offers |
|---|---|---|
| **SFI-C** | Certified radius from a prediction envelope and a fairness Lipschitz constant | Theorem 1: one-window no-harm guarantee with probability at least 1 − δ, conditional on the current state |
| **SFI-X** | Split-conformal quantile of the advantage error on exchangeable calibration episodes | Theorem 2: finite-sample marginal guarantee |
| **SFI-H** | Heuristic margin | Fallback behavior at high noise, without a certificate |

<p align="center">
  <img src="docs/assets/paper_fig4_reliability.png" width="680" alt="Four panels of coverage. SFI-C coverage collapses to zero as noise grows, while SFI-X stays close to the reference oracle at low noise on the homelessness pipeline, on a synthetic domain, and across metrics.">
  <br><em>Paper Fig. 4. Coverage is the share of windows in which the gate acts.</em>
</p>

- **SFI-C holds its certificate.** It has zero on-envelope violations across all 1,454,400 logged decisions, and it gets there by abstaining as the worst-case radius grows: coverage falls from .134 at σ = .001 to zero on the stress grid.
- **SFI-X recovers the coverage.** By calibrating the one scalar that matters, the advantage error, it covers .783 at σ = .01 against an oracle ceiling of .841, then .477 and .263 at σ = .1 and .2, with harm .0108 and .0180 against δ = .1.
- **It extends across objectives.** Recalibrated for each of Gini, maximin, and variance, SFI-X covers .744, .809, and .625 against oracle ceilings of .840, .920, and .892.

Every guarantee is stated against `R^ref`, the fixed reference table on which all policies are scored.

## Quick start

You need Python 3.10–3.12 and [uv](https://docs.astral.sh/uv/). There is no commercial solver dependency: OR-Tools provides min-cost flow, CP-SAT, and SCIP.

```bash
uv sync                                     # pinned environment from uv.lock
uv run python scripts/download_data.py      # fetches the data at a pinned commit, verifies SHA-256
uv run pytest                               # 45 tests, a few seconds
```

Then reproduce the results:

```bash
uv run python scripts/reproduce.py preset=smoke    # every experiment at small scale, a few minutes
uv run python scripts/reproduce.py                 # paper settings, about 7 hours on a laptop with up to 6 workers
uv run python figures/make_figures.py              # redraw the figures from results/
uv run python scripts/compare_to_paper.py          # regenerate docs/paper_vs_repo.md
```

Each experiment also runs on its own, and any config field can be overridden on the command line:

```bash
uv run python experiments/noise_matched.py seeds=10 workers=4
uv run python experiments/matched_protocol.py from_raw=true   # recalibrate saved window rows without re-running them
```

Experiments use at most 6 worker processes (`SFI_MAX_WORKERS`), check free memory before starting a pool (about 0.9 GB per worker), and never run two pools at once. Every output folder contains the resolved `config.yaml` and an `environment.json` with package versions and the git commit. `results/` already holds the summaries and per-seed tables of one full run, so the figures and the comparison can be regenerated without re-running anything.

The data are not redistributed; see [`data/README.md`](data/README.md).

## Reproducibility

We rebuilt the SFI stack in `src/sfi` from the paper's equations and audit it number by number against the public GIFF pipeline and the submitted figure sources. One script, [`scripts/compare_to_paper.py`](scripts/compare_to_paper.py), writes the full comparison to [`docs/paper_vs_repo.md`](docs/paper_vs_repo.md). Of 216 compared values, **98 match to the printed precision and 92 fall within tolerance.**

| Result | Paper | This code |
|---|---|---|
| Table 2, all six partitions | printed values | identical |
| Ranking flips at σ = .01, predicted / observed | .0579 / .0577 | .0579 / .0577 |
| Allocations that change at σ = .01 | 96.9% of 10,800 | 96.9% of 10,800 |
| Cells negative after BH correction | Gender, σ = .3–.8 | Gender, σ = .3–.8 |
| Fig. 3 mean advantage, σ ≤ .2 | figure source | within .0002 |
| Oracle coverage at σ = .01 | .841 | .842 |
| SFI-C on-envelope violations | 0 | 0 |
| SFI-X coverage at σ = .01 | .783 | .721–.794, depending on how trivial windows are counted |

[`docs/reproducibility.md`](docs/reproducibility.md) explains the other numbers, which come mainly from solver tie-breaking in high-noise Fig. 3 cells, coverage conventions in the matched protocol, and the synthetic benchmark. That benchmark runs on a new generator built to the paper's specification, so it does not regenerate the numbers in Fig. 4c.

<details>
<summary><b>Figures regenerated by this code</b></summary>

<table>
  <tr>
    <th>Fig. 3, paper</th>
    <th>Fig. 3, this code</th>
  </tr>
  <tr>
    <td><img src="docs/assets/paper_fig3_noise_matched.png" alt="Fig. 3 as printed in the paper"></td>
    <td><img src="figures/fig3_noise_matched.png" alt="Fig. 3 regenerated from results/"></td>
  </tr>
</table>

<p align="center">
  <img src="figures/fig2_mechanism.png" width="680" alt="Fig. 2 regenerated from results/">
  <br><em>Fig. 2, this code.</em>
</p>

<p align="center">
  <img src="figures/fig4_reliability.png" width="780" alt="Fig. 4 regenerated from results/">
  <br><em>Fig. 4, this code. Coverage counts non-trivial interventions; panel (c) shows SFI-X under data-grounded errors (Setting 1).</em>
</p>

Supplement figures are in [`figures/`](figures/).

</details>

## Where each result comes from

| Paper result | Experiment | Output in `results/` |
|---|---|---|
| Table 2: clean trade-off | `table2_clean` | `table2_clean/table2.csv` |
| Fig. 3, supplement Table 1 and Fig. 4: noise-matched advantage, BH over 48 tests | `noise_matched` (grid `stress`) | `noise_matched/summary.csv` |
| Realistic noise (σ = .069 / .097, heteroskedastic profile), clipping rates | `noise_matched` (grids `realistic`, `heteroskedastic`), `residual_audit` | `noise_matched/`, `residual_audit/` |
| Fig. 2a, supplement Fig. 1a: order separation | `order_separation` | `order_separation/order_separation.csv` |
| Fig. 2b and stage agreements C_Q, C_F, C_A | `noise_matched` | `noise_matched/summary.csv` |
| .0579 vs .0577 ranking flips, 96.9% allocation changes, margin ratio, supplement Fig. 3 | `mechanism_frozen` | `mechanism_frozen/summary.csv`, `flip_calibration.csv` |
| Local repairs (LCB, soft gating), supplement Fig. 1b, c | `local_repair` | `local_repair/summary.csv` |
| Table 1 coverage, Fig. 4a, b, supplement Fig. 2 and Tables 2–3: SFI-C, SFI-X, oracle | `matched_protocol` (blocks `main`, `logit`) | `matched_protocol/main_summary.csv` |
| Fig. 4d, supplement Table 4: cross-metric certificates | `matched_protocol` (block `cross_metric`) | `matched_protocol/cross_metric_summary.csv` |
| Supplement Fig. 5: metric sensitivity | `metric_sensitivity` | `metric_sensitivity/summary.csv` |
| Fig. 4c, supplement Sec. 7: synthetic benchmark | `synthetic_benchmark` | `synthetic_benchmark/summary.csv` |
| SFI-H pilot | `trajectories` (run `sfih_pilot`) | `trajectories/sfih_pilot_summary.csv` |

<details>
<summary><b>Extended evaluation beyond the paper</b></summary>

| Question | Experiment | Output |
|---|---|---|
| Residual-fitted (treatment × group) errors | `residual_audit`, `trajectories` (run `grounded`) | `trajectories/grounded_summary.csv` |
| SFI-X calibrated only on past windows (Setting 2: expanding window, ACI) | `trajectories` (run `grounded`) | same |
| SFI-X under data-grounded noise at fixed states (Setting 1) | `matched_protocol` (block `setting1`) | `matched_protocol/setting1_summary.csv` |
| Adapted external candidates: robust and expected-gain (after Lobo et al. 2024), posterior sampling (after Devic et al. 2024), HCPI-style gate (after Thomas et al. 2015) | `robust_lambda`, `trajectories` (runs `ext`, `ext_stress`) | `trajectories/ext_summary.csv` |
| Why the HCPI-style gate fails: current-window vs accumulated-state error | `hcpi_diagnostic` | `hcpi_diagnostic/summary.csv` |

The external methods are adaptations built for a matched comparison on this pipeline, not the original algorithms.

</details>

## Repository layout

```
src/sfi/
  data.py         download, verification, 72-window layout
  pipeline.py     GIFF costs (Eq. 2, aliasing fix), exact min-cost-flow windows, trajectories, reference scoring
  fairness.py     Gini, variance, maximin, proportional fairness; l1-Lipschitz constants
  noise.py        Eq. 3 additive and logit noise; residual-fitted error models
  gates.py        SFI-C radius (Eqs. 15-17), SFI-X conformal margin (Eq. 20), SFI-H margin (Eq. 14), bootstrap gate
  candidates.py   GIFF and the adapted external candidates
  policies.py     gated 72-window trajectories (Setting 2 calibration, ACI, oracle)
  matched.py      matched protocol with five-fold seed calibration
  mechanism.py    stage agreement, Eq. 8 flip prediction, allocation margin, local repairs, order separation
  synthetic.py    synthetic two-group benchmark (Corollary 1)
  stats.py        paired t, Wilcoxon, Benjamini-Hochberg
  parallel.py     bounded worker pools
  runner.py       configs, caching, provenance
experiments/      one script per result (see the tables above)
configs/          one YAML per experiment, each with a `smoke` preset
scripts/          download_data.py, reproduce.py, compare_to_paper.py
results/          summaries and per-seed tables of the full run (window-level logs are regenerated, not tracked)
figures/          make_figures.py and the generated PDFs and PNGs
tests/            pytest suite (regression tests of supplement Sec. 9, solver optimality, certificate bounds)
docs/             reproducibility notes, the paper-vs-repository comparison, and the paper's figures
```

## Implementation notes

- **Reference outcomes.** Allocations are scored with the BART prediction table `R^ref` of Kube et al. (2019). It is a fixed, model-generated reference, not ground truth; every fairness value and every SFI guarantee is relative to it.
- **Window solver.** Each window's integer program (one intervention per household, exact proportional capacities) is a transportation problem, which we solve exactly with integer min-cost flow. It has the same optimum as GIFF's CP-SAT model, and a test compares the two.
- **Aliasing fix.** The upstream GIFF helper mutated the caller's group state through an `np.asarray` view (supplement Sec. 9). `sfi.pipeline.fairness_gain_row` copies the state; `tests/test_pipeline.py` checks non-mutation and action-permutation equivariance.
- **Noise streams.** The paper's additive noise is drawn column by column with `numpy.random.default_rng(seed)`; this stream reproduces the submitted figure source at σ = .1 (backfire rates exactly, mean advantages to within .0002). The residual-fitted models draw one `(n, 4)` matrix per seed.

## Citation

```bibtex
@inproceedings{peng2027fairness,
  title     = {When Fairness Interventions Backfire: A Reliability Theory for Post-Hoc Fair Allocation under Prediction Error},
  author    = {Peng, Ziyang and Zhou, Zihan and Hu, Haojun and Chen, Baixiu},
  booktitle = {Proceedings of the 41st AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

Please also cite the data sources listed in [`data/README.md`](data/README.md). Code is released under the MIT License; the data are not.
