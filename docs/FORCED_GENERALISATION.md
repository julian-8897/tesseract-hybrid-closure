# Frozen closures in forced turbulence

How do two rollout-trained closures respond to changes in the forcing and viscosity of a two-dimensional Kolmogorov flow? The comparison uses the same filtered reference for both models and the classical controls on each trajectory.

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

The [registered campaign](../experiments/2026-12-20-forced-generalisation/experiment.json) uses the [same eight validation seeds](../configs/forced-generalisation.json) at every setting. Each row varies one condition at a time. The amplitude 1.25 replay enters the map once. The nominal 5,000-step run is a separate long-horizon check. It does not increase the sample size of the 500-step comparison. Each simulation starts at step zero.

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

Each case writes `seeds/<seed>.json` after each completed trajectory and `evaluation.json` after all seeds. For an interrupted campaign, start a fresh tracked run selecting the unfinished cases. The runner reuses verified DNS entries and recomputes every method for the selected cases. Include each complete case only once.

The refinement diagnostic reads the exact cached 256² trajectories at nominal and quarter viscosity. On seeds 10016 and 10017 it spectrally interpolates each original band-limited field to 512², advances at the same Δt, then filters to 64². The reported discrepancy uses the 512² run as the denominator. This checks spatial sensitivity of the resolved fields at two settings. It cannot establish convergence in time, in unresolved modes or across the full parameter range.
