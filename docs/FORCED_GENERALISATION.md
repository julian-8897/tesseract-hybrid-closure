# Frozen closures in forced turbulence

How do two rollout-trained closures respond to changes in the forcing and viscosity of a two-dimensional Kolmogorov flow? The comparison uses the same filtered reference for both models and the classical controls on each trajectory.

## Where the CNO improves the flow

The CNO has the lowest median whole-field NMSE over the first 500 steps at **all 13 settings**. It has the highest median large-scale NMSE at every setting. A choice based on whole-field error alone would miss this trade-off.

![Median validation errors for the bare solver, dynamic Smagorinsky, CNN and CNO across 13 forcing, viscosity and mode settings](figures/forced-generalisation.png)

Across eight validation seeds at each of 13 settings, all 416 method trajectories stayed finite. The table counts cases where the CNO produced strictly less error than the named comparison on the same initial field. Each column has 104 pairs and no ties. The same seeds recur in each row of the map, so these counts do not represent 104 independent draws.

| CNO paired wins | CNN | Bare solver | Dynamic Smagorinsky |
|---|---:|---:|---:|
| 30-step MSE | 104 | 104 | 104 |
| Whole-field NMSE, steps 1–500 | 103 | 104 | 104 |
| Whole-field NMSE, steps 251–500 | 102 | 104 | 96 |
| Large scales, shells 0–12, steps 251–500 | 0 | 0 | 0 |
| Small scales, shells 22–32, steps 251–500 | 104 | 104 | 104 |
| Enstrophy spectrum distance, steps 251–500 | 47 | 2 | 0 |

The sole whole-field loss against the CNN over steps 1–500 was at four times the training viscosity on seed 10020 (0.057101 CNO, 0.057092 CNN). At twice the training forcing, the ranking changes with time. The CNO has lower median whole-field error than dynamic Smagorinsky over steps 1–500 (0.1716 versus 0.2400), while dynamic Smagorinsky does better over steps 251–500 (0.2116 versus 0.2222).

### Why the diagnostics disagree

Whole-field NMSE weights each Fourier mode by its contribution to squared field error. Large-scale NMSE normalises by the reference power in shells 0–12 alone. Spectrum distance gives each shell equal weight on a logarithmic scale and discards phase. The CNO can track individual small-scale features better while the classical model matches their shell-averaged power more closely.

To separate one-step correction from accumulated trajectory drift, feed each method the same filtered DNS field. For shell k, measure the additional enstrophy relative to the bare solver step, divided by Δt. The DNS column gives the correction needed to match the next filtered reference. The bare solver contributes zero by construction. These are medians across seeds after averaging the sampled steps within each seed.

| Forced shell at nominal viscosity and amplitude | DNS | Dynamic Smagorinsky | CNN | CNO |
|---|---:|---:|---:|---:|
| 2 | +0.0015 | −0.0029 | −0.0237 | −0.3162 |
| 4 | +0.0225 | −0.0557 | −0.1215 | −0.4323 |
| 6 | +0.0953 | −0.2947 | −0.1598 | −0.4798 |
| 8 | +0.2440 | −0.7754 | −0.0424 | +0.3675 |

The CNO damps the forced shell in 12 of 13 settings where the median DNS correction is positive. Mode 8 is an important exception. There the CNO adds more enstrophy than required, yet still loses all eight large-scale comparisons. Forced-shell damping alone cannot explain the common error pattern. A [follow-up causal diagnosis](FORCED_FAILURE_DIAGNOSIS.md) isolates the low-mode contribution using frozen high-pass tendency projections and 5,000-step physical-fidelity budgets.

## Long-horizon behaviour at 5,000 steps

At the training flow parameters over 5,000 steps (`T = 10`), the initial run at `dt_dns = 0.002` ([20261220T120953Z-b2e8](../experiments/2026-12-20-forced-generalisation/runs/20261220T120953Z-b2e8/run.json)) failed on seed 10020 with a nonfinite 256² reference trajectory. Local diagnostics showed all four remaining seeds (10020–10023) blowing up in the 256² ETDRK2 reference between steps 2,677 and 4,252 after spin-up pushed the advective CFL number past ~0.35–0.42 under explicit RK2 advection. Amending `long` to substep only the 256² reference at `dt_dns = 0.001` (two substeps per coarse `Δt = 0.002`, leaving the 64² solver and frozen checkpoints unchanged) kept all eight 256² references and all 32 coarse trajectories finite ([20261220T140500Z-b428](../experiments/2026-12-20-forced-generalisation/runs/20261220T140500Z-b428/run.json)). Over the shared 500-step prefix, the substepped `long` run matched the `dt_dns = 0.002` `nominal` run within `6.6 × 10⁻⁶` on whole-field NMSE and `1.1 × 10⁻⁴` on spectrum distance across all four methods and eight seeds.

| Method, steps 4501–5000 (medians over 8 seeds) | Whole-field NMSE | Large-scale NMSE (0–12) | Small-scale NMSE (22–32) | Spectrum distance (1–32) | Forced-shell log error |
|---|---:|---:|---:|---:|---:|
| Bare solver | 1.9328 | 1.8212 | 2.4541 | 2.4284 | **0.0991** |
| Dynamic Smagorinsky | **1.7268** | **1.7121** | **1.3048** | 3.2191 | 0.2976 |
| CNN | 1.8665 | 1.7960 | 2.1926 | **0.4376** | 0.3588 |
| CNO | 2.5075 | 2.3223 | 3.3743 | 0.7895 | 0.2549 |

By steps 4501–5000, every method has decorrelated in phase from the reference (two uncorrelated fields of equal power have NMSE near 2.0). At that horizon the rankings reverse relative to 500 steps:

- **Learned closures preserve spectra far better than classical baselines.** Both the CNN (`0.4376`) and the CNO (`0.7895`) beat the bare solver (`2.4284`) and dynamic Smagorinsky (`3.2191`) on enstrophy spectrum distance on all 8 seeds.
- **The CNN overtakes the CNO.** The CNN has strictly lower error than the CNO on all 8 seeds for spectrum distance (`0.4376` vs `0.7895`), whole-field NMSE (`1.8665` vs `2.5075`), large-scale NMSE (`1.7960` vs `2.3223`) and small-scale NMSE (`2.1926` vs `3.3743`). Forced-shell log error is split 4–4 (`0.3588` CNN vs `0.2549` CNO); the bare solver is closest on the forced shell (`0.0991`, beating the CNN 6/8 and the CNO 7/8).
- **Field NMSE in a decorrelated flow rewards damping.** Dynamic Smagorinsky wins `final_high_nmse` on all 8 seeds against every alternative (`1.3048`) despite having the worst spectrum distance (`3.2191`, 0/8 wins), because an under-energetic high-wavenumber field approaches NMSE 1 against an uncorrelated target. Conversely, CNO NMSE values above 2 (`2.5075` whole-field, `3.3743` small-scale) indicate excess long-horizon variance relative to the reference.

## Spatial refinement check (256² versus 512²)

Run [20261220T124602Z-c624](../experiments/2026-12-20-forced-generalisation/runs/20261220T124602Z-c624/run.json) compared the exact cached 256² trajectories (`hit = true`, `initial_max_abs_diff ≤ 5.72 × 10⁻⁶`) against 512² runs at the same `Δt = 0.002` on seeds 10016 and 10017 over 500 steps.

| Case (2-seed median, 256² vs 512²) | 30-step MSE | Whole-field NMSE (1–500) | Whole-field NMSE (251–500) | Large-scale NMSE (251–500) | Small-scale NMSE (251–500) | Spectrum distance (251–500) |
|---|---:|---:|---:|---:|---:|---:|
| Training flow (`nominal`) | `9.53 × 10⁻¹²` | `2.80 × 10⁻⁷` | `6.57 × 10⁻⁷` | `1.94 × 10⁻⁹` | `1.66 × 10⁻⁶` | `4.67 × 10⁻⁵` |
| Quarter viscosity (`nu025`) | `9.98 × 10⁻¹²` | `2.77 × 10⁻⁵` | `6.04 × 10⁻⁵` | `1.77 × 10⁻⁷` | `1.09 × 10⁻⁴` | `4.26 × 10⁻⁴` |

Every reference discrepancy is three to five orders of magnitude smaller than the model errors at those settings (where CNO whole-field NMSE is `0.1900` at `nominal` and `0.2798` at `nu025`, and spectrum distances are `0.23–0.52`). Within these two 500-step checks, the 256² spatial grid does not distort the model rankings. This diagnostic does not test temporal convergence, unresolved modes above 64², or the 5,000-step horizon.

Per-seed results, shared-state transfer rates and the interactive trajectory explorer are in [scores.csv](results/forced-generalisation/scores.csv), [transfer.csv](results/forced-generalisation/transfer.csv) and [forced_generalisation.py](../notebooks/forced_generalisation.py).

## Checkpoint audit

The two models come from separate runs on the same 176 training windows. Each starts at DNS step 250 on a distinct seed from 800 to 975. The curriculum uses 16, 32 and 128 Adam updates at unrolls 1, 5 and 30 respectively, with learning rate 10⁻⁴ and initialisation seed zero.

| Frozen model | Source run | Parameters | SHA-256 prefix |
|---|---|---:|---|
| CNN | [20261211T091613Z-f93a](results/forced-closure-fno-training.json) | 822,977 | `1bed3e65480e` |
| CNO | [20261212T094450Z-88e5](results/forced-closure-cno-training.json) | 844,913 | `1a171f7405e6` |

On 2026-12-20 at `7948198`, both original NPZ files matched the full digests in the CNO training record. Both contained finite float32 parameter vectors of the expected size. The archived training and evaluation JSON matched the tracked records, including the [confirmation](results/forced-closure-cno-confirm-evaluation.json). The checkpoints live in the original run directories under `outputs/` and are absent from Git. The public hackathon release contains different, decaying-flow models.

The training flow has amplitude 1, mode 4, drag 0.1 and viscosity 0.001. The solver uses ETDRK2, Δt = 0.002, float32, a periodic square of side 2π and a 64² grid. Reference fields come from 256² simulations with sharp spectral filtering. The mean-zero initial vorticity occupies modes 10–32 and has peak absolute value 20. Evaluation rolls forward from the initial field, so even at the training parameters the starting time differs from the training windows.

The [training loop](../src/tesseract_hybrid_closure/forced_operator_test.py) uses the [same operator split](../src/tesseract_hybrid_closure/components.py) as evaluation. Both networks see the post-solver field. In the older decaying-flow benchmark, [the a-priori fit](../src/tesseract_hybrid_closure/losses.py) instead takes the pre-step field as input. The effect of that choice would require a separate controlled fit.

## Evidence before the sweep

The [amplitude 1.25 comparison](results/forced-closure-cno-evaluation.json) used validation seeds 10016–10023 for 500 steps. These seeds are suitable for replay and exploratory comparisons. They have already informed model development.

The [amplitude 1.5 confirmation](../experiments/2026-12-12-forced-closure-cno-confirm/experiment.json) used seeds 31000–31007 for 1,500 steps. The CNO reduced median error in shells 22–32 over steps 251–500, yet increased median whole-field and large-scale error over steps 1001–1500. The latter two diagnostics were outside the registered decision rule. A finite trajectory or an accurate spectrum alone cannot establish field accuracy. Both studies used a single trained instance of each model.

## Validation design

The [registered campaign](../experiments/2026-12-20-forced-generalisation/experiment.json) uses the [same eight validation seeds](../configs/forced-generalisation.json) at every setting. Each row varies one condition at a time. The amplitude 1.25 replay enters the map once. The nominal 5,000-step run is a separate long-horizon check (amended to `dns_substeps = 2`, `dt_dns = 0.001`, after the initial `dt_dns = 0.002` run hit a nonfinite 256² reference on seed 10020). It does not increase the sample size of the 500-step comparison. Each simulation starts at step zero.

| Quantity | Definition |
|---|---|
| 30-step MSE | Mean squared vorticity error across cells and steps 1–30 |
| High-shell NMSE | Squared Fourier error summed over shells 22–32 and steps 251–500, divided by reference power over the same modes and times |
| Spectrum distance | Mean absolute log ratio of time-averaged enstrophy in shells 1–32, steps 251–500 |
| Prefix and final NMSE | Ratio of summed error power to summed reference power, for all shells or shells 0–12. Prefix covers steps 1–500. Final covers steps 251–500 for short runs and 4501–5000 for long runs |
| Long-run diagnostics | High-shell NMSE, spectrum distance and absolute log ratio of forced-shell enstrophy over steps 4501–5000 |
| Shared-state rates | Mean shell enstrophy increment relative to one bare solver step, divided by Δt. Start from filtered DNS, sample target steps 251, 261, …, 491 |

Each condition compares the frozen CNN and CNO with the bare solver and the original clipped dynamic Smagorinsky implementation. All four start from identical fields. Time samples within a trajectory are dependent. Each method contributes one scalar per seed to the median. Pair counts use strict comparisons with ties recorded separately. A nonfinite trajectory retains its first failed step and prevents aggregate comparisons for that method in that condition.

### Reproduction

Use the original frozen files from the runs listed above. Set `CNN` and `CNO` to their paths. The runner checks the configured SHA-256 values before computing any trajectory. The tracking CLI creates a new output directory for each invocation. The following commands show the execution order for a separately authorised reproduction with a newly registered experiment ID in `EXPERIMENT`.

```bash
uv sync --locked
cfg=configs/forced-generalisation.json
cache=artifacts/forced-validation-dns
run_cases() {
    exp run "$EXPERIMENT" --config "$cfg" --data "$CNN" --data "$CNO" -- \
      uv run --locked python -m tesseract_hybrid_closure.generalisation \
      --config "$cfg" --cache "$cache" --cnn "$CNN" --cno "$CNO" --case "$@"
}
run_cases replay
uv run python scripts/check_forced_replay.py "$REPLAY_OUTPUT/replay/evaluation.json"
run_cases nominal a050 a075 a150 a200 nu025 nu050 nu200 nu400 k2 k6 k8
run_cases long
exp run "$EXPERIMENT" --config "$cfg" -- \
  uv run --locked python -m tesseract_hybrid_closure.forced_refinement \
  --config "$cfg" --cache "$cache"
```

Set `REPLAY_OUTPUT` to the path printed by the first run. Compare absolute differences before proceeding. Re-running the float32 solver can give small differences even with matching seeds. The cache records the exact data used for each comparison. It checks the seed, split, physical inputs, step count, grid, implementation, library versions, backend, array shapes, dtype, finiteness and digest. A damaged cache entry raises an error. Use a fresh cache directory for a new independent simulation.

The 500-step sweeps (`b533`, `9705`) and refinement check (`c624`) ran serially; the amended 5,000-step run (`b428`) used `--workers 2`, which splits the seed list between two spawned processes. Each process loads its own verified weights and compiles its own solver. All four methods for a given seed stay together. This costs more memory and may oversubscribe CPU threads. The output order always follows the configured seeds.

Each case writes `seeds/<seed>.json` after each completed trajectory and `evaluation.json` after all seeds. For an interrupted campaign, start a fresh tracked run selecting the unfinished cases. The runner reuses verified DNS entries and recomputes every method for the selected cases. The exporter accepts complete successful runs only and rejects duplicated cases.

The refinement diagnostic reads the exact cached 256² trajectories at nominal and quarter viscosity. On seeds 10016 and 10017 it spectrally interpolates each original band-limited field to 512², advances at the same Δt, then filters to 64². The reported discrepancy uses the 512² run as the denominator. This checks spatial sensitivity of the resolved fields at two settings. It cannot establish convergence in time, in unresolved modes or across the full parameter range.
