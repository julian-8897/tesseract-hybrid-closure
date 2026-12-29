# Method and reproduction guide

[Project overview](README.md) · [Forced-flow follow-up](docs/FORCED_PHASE.md)

## Method

For coarse vorticity `ωₙ`, one hybrid step is

```text
ω*      = S_JAX(ωₙ; Δt)
qθ      = C_Torch(ω*; θ)
ωₙ₊₁    = ω* + Δt qθ.
```

`S_JAX` is an Exponax ETDRK2 step. `C_Torch` is a ten-layer periodic CNN that predicts a scalar vorticity tendency. States are float32 arrays with shape `(1, 64, 64)`; `θ` contains 822,977 flattened parameters.

| Tesseract | Image | Framework | Differentiable contract |
|---|---|---|---|
| Coarse solver | `coarse_solver:0.2.0` | JAX/Exponax | `omega → omega_next`; JVP and VJP |
| Scalar closure | `scalar_closure:0.2.0` | PyTorch | `(omega, params_flat) → tendency`; VJP |

Terminology used below: DNS is direct numerical simulation, the fine reference solver; ETDRK2 is the second-order exponential time-differencing scheme; VJP and JVP are vector-Jacobian and Jacobian-vector products, reverse- and forward-mode differentiation; a cotangent is the gradient flowing back through one step. Both Tesseracts also expose `abstract_eval`, which infers shapes and dtypes without running the kernel; the solver adds forward-mode JVP, which the closure does not need.

<p align="center">
  <img src="docs/figures/fig_tesseract_gradient_path.png" width="960" alt="Forward state and tendency flow through separately served JAX solver and PyTorch closure Tesseracts, with reverse closure and solver VJPs reaching all CNN parameters">
</p>

During reverse mode, the closure endpoint uses PyTorch autograd to return VJPs with respect to its input and parameters. The solver endpoint uses `jax.vjp` to propagate the state cotangent through Exponax. `tesseract-jax` composes both operations into the rollout objective. No finite-difference gradient or surrogate backward model is used.

The diagram is available as editable [TikZ](docs/figures/fig_tesseract_gradient_path.tex) and vector [PDF](docs/figures/fig_tesseract_gradient_path.pdf). The [complete training and deployment diagram](docs/figures/fig_hybrid_closure_method.svg) is provided separately.

### Why Tesseract

Without this component boundary, the practical alternatives were a monolithic program that couples the two frameworks' dependency trees and reimplements one component in the other's language, or a hand-written AD tape across the boundary that neither framework owns. Here each component keeps its native framework, dependencies and container, exposes a typed, inspectable derivative contract, and can be instrumented, versioned and replaced without rewriting the other. The reverse path of record implements the same reverse-mode composition training uses: the solver's VJP is `jax.vjp` through Exponax, the closure's VJP is PyTorch autograd over the flattening, and `tesseract-jax` composes them into one objective.

### Why the solver VJP matters

That path is measured, not assumed: zeroing the solver VJP's `omega` cotangent changes a two-step parameter gradient by 39.98% relative, so the solver transpose contributes materially to the parameter gradient. The measurement is pinned at 0.3998 in `tests/test_tesseract_composition.py` and re-measured through the images ([`docs/results/container-optimiser-demo.json`](docs/results/container-optimiser-demo.json)). The matched a-priori baseline fits an instantaneous tendency target without solver gradients. A-posteriori training minimises

```text
L_H(θ) = (1 / (H × 64²)) Σₜ₌₁ᴴ ||ω̂ₜ(θ) − ω̄ₜ^DNS||²₂.
```

For `H > 1`, an early closure prediction affects every later solver state. The matched CNNs share architecture, initialisation, optimiser, update budget, training seeds and flow configuration. The a-priori fit evaluates the CNN on the current state, whereas both rollouts evaluate it after the solver step. The 15.7% difference compares the two complete training procedures. The contribution of the input mismatch has not been isolated.

The [forced-flow benchmark](docs/FORCED_GENERALISATION.md) uses a separate pair of rollout-trained CNN and CNO checkpoints. Both see the post-solver state during training and evaluation.

## Locked evaluation

Every choice below was fixed before any test evaluation, so the reported numbers are out-of-sample. The test split is opened once, at the end of the protocol.

- `256²` Exponax DNS, sharply filtered to `64²` coarse truth.
- Mean-zero Gaussian initial conditions with radial modes `10 ≤ |k| ≤ 32`, rescaled to `|ω|ₘₐₓ = 20`.
- Float32 ETDRK2, `ν = 10⁻³`, `Δt = 0.002`.
- A-posteriori curriculum `1 → 5 → 30`; Adam at `10⁻⁴`; 700 updates.
- Disjoint seeds: train `0–9999`, validation `10000–10031`, test `20000–20031`.
- Model selection on mean 30-step validation MSE before test access.
- One 500-step test rollout per seed; shorter horizons are prefixes of the same trajectory.

![Rollout vorticity-MSE and paired 500-step errors comparing the a-posteriori solver-VJP model with the matched a-priori model and no-closure solver](docs/figures/fig_tesseract_results.svg)

Markers show the 32-seed mean and bands show ±1 population standard deviation. Every point in the paired panel falls below the equal-error line at 500 steps.

| Method | 30 steps | 60 steps | 120 steps | 250 steps | 500 steps |
|---|---:|---:|---:|---:|---:|
| **A-posteriori CNN** | **0.007280 ± 0.001265** | **0.02742 ± 0.00471** | **0.1086 ± 0.0188** | **0.4458 ± 0.0722** | **1.1468 ± 0.1480** |
| A-priori CNN, matched | 0.007622 ± 0.001399 | 0.02980 ± 0.00543 | 0.1235 ± 0.0225 | 0.5234 ± 0.0887 | 1.3602 ± 0.1873 |
| No closure | 0.07776 ± 0.01658 | 0.2777 ± 0.0589 | 0.9048 ± 0.1883 | 2.4622 ± 0.4794 | 4.0516 ± 0.6886 |
| Dynamic Smagorinsky | 0.07796 ± 0.01653 | 0.2723 ± 0.0571 | 0.8541 ± 0.1737 | 2.1910 ± 0.4103 | 3.3942 ± 0.5443 |
| Static Smagorinsky, `Cₛ=0.17` | 0.08806 ± 0.01826 | 0.2956 ± 0.0602 | 0.8682 ± 0.1705 | 2.0365 ± 0.3661 | 2.9443 ± 0.4548 |

The metric averages squared vorticity error over all states in the rollout prefix and all `64²` cells. Exact aggregate and per-seed values, paired wins, protocol details and source hashes are in [`docs/results/final-metrics.json`](docs/results/final-metrics.json).

![Hybrid absolute error, solver-only absolute error, and their signed local difference at step 500 for locked test seed 20000](docs/figures/fig_local_error_reduction.svg)

For the predeclared seed at step 500, panels show hybrid absolute error, solver-only absolute error on the same scale, and their signed difference. Positive green regions are local improvements; brown regions are local regressions. Display limits use the 99.5th percentile for legibility; reported MSE uses every cell without clipping.

## Forced turbulence: generalisation and causal failure diagnosis

To test whether rollout-trained closures generalise outside freely decaying turbulence, we evaluated matched forced-flow CNN (`822,977` params) and three-level periodic CNO (`844,913` params) checkpoints on two-dimensional Kolmogorov flow (`ν = 0.001`, drag `0.1`, mode `4`, amplitude `1.0`, `256²` DNS filtered to `64²`). All runs are tracked with full provenance in [`experiments/`](experiments/).

![Median validation errors for the bare solver, dynamic Smagorinsky, CNN and CNO across 13 forcing, viscosity and mode settings](docs/figures/forced-generalisation.png)

Across 13 one-factor shifts on validation seeds `10016–10023` (416 finite trajectories; full table in [`docs/results/forced-generalisation/scores.csv`](docs/results/forced-generalisation/scores.csv) and interactive explorer in [`notebooks/forced_generalisation.py`](notebooks/forced_generalisation.py)), the frozen CNO beats every alternative on whole-field and small-scale NMSE yet loses all 104 large-scale (shells 0–12) pairs. Extending the nominal flow to 5,000 steps (`T = 10`, with substepped `dt_dns = 0.001` after `dt_dns = 0.002` hit ETDRK2 advective CFL blowup on seeds `10020–10023`) reversed the ranking: the CNN overtook the unfiltered CNO on all eight seeds while unfiltered CNO accumulated `+68%` excess enstrophy and a `2.89` mean-vorticity drift.

![High-pass cutoff curves for large-scale NMSE and spectrum distance alongside shared-state one-step tendency power spectra across nominal, a050 and k8](docs/figures/forced-highpass-ablation.png)

One-step shared-state tendency audits and spectral high-pass ablations ([`docs/FORCED_FAILURE_DIAGNOSIS.md`](docs/FORCED_FAILURE_DIAGNOSIS.md)) isolate the mechanism without retraining:

| Method on `nominal` (8 validation seeds, medians) | 500-step whole-field | 500-step large (0–12) | 500-step small (22–32) | 500-step spec. dist. | 5,000-step `E/E_DNS` | 5,000-step max \|mean(ω)\| | 5,000-step `W1` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bare solver | 0.3974 | 0.0225 | 2.2644 | 0.3074 | 1.022 | `7.05e-7` | **0.303** |
| Dynamic Smagorinsky | 0.3114 | 0.0219 | 1.5545 | 0.2318 | 0.894 | `7.59e-7` | 0.471 |
| CNN (unfiltered) | 0.2609 | 0.0241 | 1.4110 | 0.4665 | 0.950 | `3.96e-1` | 0.419 |
| CNO (unfiltered) | 0.1900 | 0.0540 | **0.8271** | 0.4757 | 1.266 | `2.89e+0` | 2.427 |
| **CNO `hp12` (`k > 12`, frozen)** | **0.1837** | **0.0172** | 0.8677 | **0.1349** | **1.010** | `8.99e-7` | 0.383 |

- **Why unfiltered CNO fails:** true subgrid tendency power in shells `1–12` is only `0.025%` of total (`nominal`), yet the multi-scale U-Net injects `3.7×–23.5×` excess power there (`363×` spike at `k = 4` on `nominal`; `161×` spike at `k = 8` on `k8` producing 68% phase error) plus a `k = 0` bias (`-0.19` to `-0.34`). On late DNS states (`4501–4991`), temporal distribution shift drops high-shell tendency correlation from `0.92` to `0.24` and flips CNO's large-scale enstrophy rate from `-0.258` to `+0.577` (`44×` DNS).
- **Zero-retraining high-pass projection (`cno_hp12`):** zeroing frozen CNO output for `k ≤ 12` beats bare, dynamic Smagorinsky and unfiltered CNN **24/24** on all five metrics across `nominal`, `a050` and `k8`, suppresses mean-vorticity drift and removes the 5,000-step enstrophy runaway **8/8** ([long-horizon fidelity figure](docs/figures/forced-long-fidelity.png)).

Full methodology, `512²` refinement tables and limitations are in [`docs/FORCED_GENERALISATION.md`](docs/FORCED_GENERALISATION.md) and [`docs/FORCED_FAILURE_DIAGNOSIS.md`](docs/FORCED_FAILURE_DIAGNOSIS.md). All 24 remaining forced test seeds (`31008–31031`) stay untouched.

## Evidence through the served images

The image-backed demonstration differentiates a two-step rollout loss through `coarse_solver:0.2.0` and `scalar_closure:0.2.0`, then applies one Adam update.

| Quantity | Verified value |
|---|---:|
| Loss | `0.0008655003 → 0.0008654960` |
| Gradient | 822,977 finite entries |
| Solver VJP calls | `1` |
| Closure VJP calls | `2` |
| Parameter update norm | `0.00462866` |
| Solver-transpose sensitivity | `0.3998` (image-backed) |

The full report is [`docs/results/container-optimiser-demo.json`](docs/results/container-optimiser-demo.json).

![Per-update loss for 500 Adam updates through the served images, and 30-step validation error against the untrained initialisation and the submitted in-process model](docs/figures/fig_served_training.svg)

A separate run performs 500 Adam updates with every training forward evaluation and VJP crossing the two images. It uses one fresh train-split trajectory per update and a fixed two-step objective. The resulting model reduces 30-step MSE by 88.9% on validation seeds `10000–10007` and stays within 15% of the submitted checkpoint on those seeds. The run does not touch the test split.

| | Submitted model | Served training run |
|---|---|---|
| Purpose | Headline benchmark results | Deployment-boundary demonstration |
| Transport | In-process JAX/PyTorch callback and explicit VJP | Two served container images over HTTP |
| Objective | Curriculum `1 → 5 → 30`, 700 updates | Fixed 2-step unroll, 500 updates |
| Seeds | train `0–9999` | one fresh train-split trajectory per update |
| Evidence | `final-metrics.json` | `served-training.json` |

The tracked report is [`docs/results/served-training.json`](docs/results/served-training.json): it records per-seed validation values, image IDs, the git commit and dirty state, the trained checkpoint's SHA-256, and 500 solver / 1,000 closure VJP calls. [`docs/VERIFICATION.md`](docs/VERIFICATION.md) records the commands and known reproducibility limits.

The served transport also carries the headline objective. A further run trains 100 updates at the locked 30-step unroll, the final curriculum stage's length, entirely through the two images: 30-step validation MSE falls from `0.085425` to `0.036354` (57.4%) on the same eight seeds, with 2,900 solver and 3,000 closure VJP calls and every gradient finite. The 700-update in-process model scores `0.008248` on those seeds. The record is [`docs/results/served-training-30unroll.json`](docs/results/served-training-30unroll.json).

<details>
<summary><strong>Validation diagnostics: spectra and endpoint error decomposition</strong></summary>

### Spectral agreement

Radially binned energy and enstrophy spectra are measured on all 32 validation seeds. The mean absolute log-ratio weights shells `1 ≤ k ≤ 32` equally. No diagnostic contributes to model selection or test evaluation.

![Energy spectra and enstrophy relative to filtered DNS at rollout steps 30, 120 and 500, averaged over 32 validation seeds](docs/figures/fig_spectra.svg)

The a-posteriori model is closer to filtered DNS than the matched a-priori model at all three steps. Dynamic Smagorinsky has the lowest step-500 enstrophy log-distance (`0.2787` against `0.3019`), despite substantially worse pointwise error. Spectral shape and trajectory accuracy therefore separate at long rollout.

### Endpoint amplitude and phase

For one model coefficient `a` and reference coefficient `b`,

```text
|a − b|² = (|a| − |b|)² + 2|a||b|(1 − cos(arg a − arg b)).
```

Averaging these terms over seeds and summing all Fourier shells decomposes the **endpoint field MSE at each requested step**. It does not decompose the rollout-prefix metric in the table above.

![Per-shell endpoint squared vorticity error and its amplitude/phase split at steps 30, 120 and 500 for five methods on the validation split](docs/figures/fig_error_decomposition.svg)

At step 500, the a-posteriori endpoint error has amplitude and phase contributions `1.2297` and `1.1461`. Against dynamic Smagorinsky these are 23.8% and 61.1% lower, respectively. Against the matched a-priori CNN they are 19.6% and 12.1% lower. These measurements support a phase-alignment interpretation against the classical baselines, while the matched-CNN difference is mainly amplitude.

Reproduce both diagnostics with `make spectra`, `make spectra-figure` and `make decomposition-figure`. Exact shell values and checkpoint hashes are in [`docs/results/spectra-validation.json`](docs/results/spectra-validation.json).

</details>

## Quickstart

Requirements: Python 3.13, [`uv`](https://docs.astral.sh/uv/), and Docker plus the `tesseract-core` CLI for image-backed commands. `make verify` takes about a minute on a laptop; `make build-tesseracts` needs Docker with a few GB free.

```sh
uv sync --locked
make verify
```

`make verify` runs compilation, Ruff checks, unit tests, the single-step cross-framework gradient smoke, and the rollout-gradient and curriculum smokes. The same gate runs in GitHub Actions.

### Interactive visual walkthrough

[**Open the zero-install browser walkthrough →**](https://julian-8897.github.io/tesseract-hybrid-closure/)

The deployed marimo app uses a precomputed 30-step validation trajectory, so its vorticity fields, rollout errors, energy spectra and enstrophy spectra react immediately in the browser. The data are generated deterministically by `scripts/generate_notebook_demo_data.py` from the digest-verified submitted checkpoint.

For the fully reproducible live path, generate the DNS reference and both rollouts locally:

```sh
# The submitted checkpoint must exist at the default path shown below, or enter
# its downloaded path in the notebook. See the release command in the next section.
make notebook
```

The browser data are tracked and regenerable: the generator verifies the
submitted checkpoint's SHA-256 and refuses to overwrite an existing output set.
To regenerate the fields and metadata, first remove the four tracked files under
`notebooks/public/`, then run:

```sh
uv run python scripts/generate_notebook_demo_data.py
```

The Pages workflow (`.github/workflows/pages.yml`) re-exports and deploys the
browser walkthrough on every push that touches the notebook or its data.

Both walkthroughs use validation seeds only. They do not retrain the closure, access the sealed test split, require Docker, or alter the locked numerical configuration.

```sh
make build-tesseracts
make container-smoke
uv run hybrid-closure demo --images \
  --output artifacts/container-optimiser-demo.json
```

<details>
<summary><strong>Training and held-out evaluation</strong></summary>

The exact submitted parameters are published as a [GitHub release asset](https://github.com/julian-8897/tesseract-hybrid-closure/releases/tag/submission-2026-08-31); no training is needed to reproduce the headline numbers:

```sh
# Download the exact submitted a-posteriori checkpoint (SHA-256
# 8ed5b36f…) and run one 30-step validation seed (~1 min).
curl -L -o stage-unroll-30-updates-700.pkl \
  https://github.com/julian-8897/tesseract-hybrid-closure/releases/download/submission-2026-08-31/stage-unroll-30-updates-700.pkl
shasum -a 256 stage-unroll-30-updates-700.pkl   # 8ed5b36fac902e61…
uv run hybrid-closure evaluate --checkpoint stage-unroll-30-updates-700.pkl \
  --split validation --seeds 10000 --unroll 30
```

The matched a-priori checkpoint is the second release asset (`checkpoint.pkl`, SHA-256 `8862fbd5…`). Retraining from scratch:

```sh
# Reproduce both candidates from the fixed initialisation. Retraining takes
# on the order of an hour of CPU per candidate; the tracked reports under
# docs/results/ already contain every headline and per-seed number, so
# these commands are for provenance, not a prerequisite.
uv run hybrid-closure train \
  --updates-per-stage 100 100 100 --dt 0.002 \
  --vorticity-amplitude 20 \
  --output-dir runs/reproduce-aposteriori-300
uv run hybrid-closure train \
  --updates-per-stage 100 100 500 --dt 0.002 \
  --vorticity-amplitude 20 \
  --output-dir runs/reproduce-aposteriori-700

# Select candidates on validation only.
uv run hybrid-closure final --stage select \
  --selection-output runs/reproduce-final/selection.json \
  --candidate aposteriori-300:runs/reproduce-aposteriori-300/stage-unroll-30.pkl \
  --candidate aposteriori-700:runs/reproduce-aposteriori-700/stage-unroll-30.pkl

# Train the matched a-priori baseline, then open the held-out test split once.
uv run hybrid-closure final --stage apriori evaluate \
  --selection-output runs/reproduce-final/selection.json \
  --apriori-output-dir runs/reproduce-final/apriori-700 \
  --evaluation-output runs/reproduce-final/test-evaluation.json \
  --split test
```

Do not rerun the test stage for model choice. The preserved source reports and checkpoints are gitignored; their paths and SHA-256 digests are recorded in the tracked metrics file. The tracked reports are self-contained: every aggregate, per-seed error and source digest is in `docs/results/` without any checkpoint.

</details>

## Limitations

- All experiments cover two-dimensional periodic turbulence (freely decaying and Kolmogorov-forced). Transfer to three-dimensional or bounded flows is untested.
- Each forced-flow architecture is represented by a single training seed; multi-seed ensemble variance and uncertainty quantification are not yet measured.
- The original forced-flow checkpoints were trained on transient spin-up windows (`t = 0.5`) and lose one-step high-shell correlation (`0.92 → 0.24`) on later flow states (`t = 9–10`).
- The [mixed-window study](docs/FORCED_MIXED.md) used validation seeds only. The unused forced test seeds (`31008–31031`) remain sealed.
- Smagorinsky baselines use fixed formulations rather than tuned coefficients.

## Repository map

- `Makefile`: the verification gate (`make verify`) and the reproduction, diagnostic and figure targets.
- `configs/`: declarative JSON plans for the forced generalisation sweep and causal failure diagnostics.
- `experiments/`: immutable `exp` experiment and run provenance records across all 9 registered studies.
- `scripts/`: deterministic exporters and figure generators for decaying- and forced-flow studies.
- `notebooks/browser_walkthrough.py`: zero-install browser walkthrough deployed to GitHub Pages from precomputed validation data.
- `notebooks/visual_walkthrough.py`: live marimo walkthrough that regenerates the decaying-flow demo from the submitted checkpoint.
- `notebooks/forced_generalisation.py`: interactive marimo explorer for the 14 forced-flow validation settings (no checkpoints required).
- `src/tesseract_hybrid_closure/`: solver, CNN/FNO/CNO closures, VJP bridge, cached DNS generator, generalisation runner and spectral diagnostics.
- `tesseracts/`: the JAX coarse solver and PyTorch closure components.
- `docs/FORCED_GENERALISATION.md` & `docs/FORCED_FAILURE_DIAGNOSIS.md`: forced-flow generalisation map, `512²` refinement check and causal ablation reports.
- `docs/VERIFICATION.md`: measured runs, checks and known defects.
- `docs/results/`: tracked metrics, CSV tables and diagnostic reports; self-contained without checkpoints.
- `docs/figures/`: generated figures and editable diagram sources.
- `runs/`, `outputs/` and `artifacts/`: gitignored provenance (checkpoints, raw run outputs, DNS cache) referenced by path and SHA-256 from `docs/results/` and `experiments/`.

## References

1. Frezat, H., Le Sommer, J., Fablet, R., Balarac, G. & Lguensat, R. *A posteriori learning for quasi-geostrophic turbulence parametrization*. Journal of Advances in Modeling Earth Systems (2022). [arXiv:2204.03911](https://arxiv.org/abs/2204.03911), [doi:10.1029/2022MS003124](https://doi.org/10.1029/2022MS003124).
2. Guan, Y., Chattopadhyay, A., Subel, A. & Hassanzadeh, P. *Stable a posteriori LES of 2D turbulence using convolutional neural networks: Backscattering analysis and generalization to higher Re via transfer learning*. Journal of Computational Physics **458**, 111090 (2022). [arXiv:2102.11400](https://arxiv.org/abs/2102.11400), [doi:10.1016/j.jcp.2022.111090](https://doi.org/10.1016/j.jcp.2022.111090).
3. Shankar, V. et al. *Differentiable turbulence*. [arXiv:2307.03683](https://arxiv.org/abs/2307.03683).
4. Köhler, F. *From Numerical Simulators of PDEs to Neural Emulators and Back*. PhD thesis, Technical University of Munich (2026). [arXiv:2608.24547](https://arxiv.org/abs/2608.24547).
5. Germano, M., Piomelli, U., Moin, P. & Cabot, W. H. *A dynamic subgrid-scale eddy viscosity model*. Physics of Fluids A **3**, 1760–1765 (1991). [doi:10.1063/1.857955](https://doi.org/10.1063/1.857955).
6. Lilly, D. K. *A proposed modification of the Germano subgrid-scale closure method*. Physics of Fluids A **4**, 633–635 (1992). [doi:10.1063/1.858280](https://doi.org/10.1063/1.858280).

## Licence and provenance

Licensed under [Apache-2.0](LICENSE), with copyright attributions in [NOTICE](NOTICE). The repository structure and Tesseract endpoint pattern were adapted from an earlier Apache-2.0 project; see [ATTRIBUTION.md](ATTRIBUTION.md).

The DNS reference and coarse solver use [Exponax](https://github.com/Ceyron/exponax) `NavierStokesVorticity` 0.2.0 by Felix Köhler under the MIT licence. The Smagorinsky baselines follow the Germano–Lilly dynamic subgrid procedure (Germano et al., 1991; Lilly, 1992) specialised to the 2D vorticity equation, with a 2× spectral test filter, global averaging and zero-clipped coefficients.
