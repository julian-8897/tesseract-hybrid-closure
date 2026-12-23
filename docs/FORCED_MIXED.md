# Does retraining beat filtering the existing model?

The [failure audit](FORCED_FAILURE_DIAGNOSIS.md) identified two problems in forced two-dimensional turbulence. The learned tendency injected spurious power at low wavenumbers, and its high-wavenumber accuracy fell on late flow states. Filtering the frozen CNO already fixed much of the drift. A useful retrain has to earn its extra cost against that inexpensive remedy.

## Validation result

**Keep the frozen filtered CNO for short forecasts.** Retraining reduced long-run spectrum error by 32.2% against that control and won on seven of eight seeds. It also shifted the enstrophy bias from a 10.0% excess to a 12.8% deficit. The registered criteria reject the candidate. The unused forced test seeds remain sealed.

| Model | Spectrum error ↓ | Energy / DNS | Enstrophy / DNS |
|---|---:|---:|---:|
| Dynamic Smagorinsky | **0.2902** | 0.894 | 0.888 |
| Frozen CNO with filter | 0.5092 | **1.010** | 1.100 |
| Retrained CNN | 0.5125 | 1.018 | **1.026** |
| Retrained CNO | 0.3454 | 0.948 | 0.872 |

Each entry is a median over eight seeds for steps 4,501–5,000. Ratios target 1. Spectrum error weights each of shells 1–21 equally in log space. Total enstrophy sums the spectrum through shell 32. A model can improve the shape of the resolved spectrum while losing too much power overall.

| Large-scale NMSE ↓ at 500 steps | Nominal | Half amplitude | Forcing mode 8 |
|---|---:|---:|---:|
| Dynamic Smagorinsky | 0.02187 | 0.03982 | 0.01179 |
| Frozen CNO with filter | **0.01719** | **0.03161** | **0.00812** |
| Retrained CNN | 0.02182 | 0.03849 | 0.01196 |
| Retrained CNO | 0.01804 | 0.03477 | 0.00899 |
| Change from frozen CNO to retrained CNO | +4.90% | +10.01% | +10.68% |

All 64 new rollouts were finite. The retrained CNO beat the matched retrained CNN on median large-scale error in all three short cases. Comparing only those two models would have hidden the regression against the cheaper intervention.

## Replay the decision

The [tracked inputs](results/mixed-hp12) include the per-seed spectra, reference digests, budget ratios and large-scale errors used in the [scoring run](../experiments/2026-12-23-forced-mixed-hp12/runs/20261223T231539Z-68a3/run.json). From the repository root, run the following commands.

```sh
data=docs/results/mixed-hp12
out=$(mktemp -d)
EXP_OUT="$out" uv run --locked python -m tesseract_hybrid_closure.forced_mixed_gate \
  --candidate "$data/candidate" --short-baseline "$data/baseline" --long-baseline "$data/baseline"
cat "$out/metrics.json"
```

The expected result is `gate_passed = 0`. The file `comparison.json` includes every paired score and the individual checks.

## Execution and recovery

The [training run](../experiments/2026-12-23-forced-mixed-hp12/runs/20261223T131753Z-2ecd/run.json) took 32.0 minutes on the Mac mini. The [first evaluation](../experiments/2026-12-23-forced-mixed-hp12/runs/20261223T135148Z-a4b7/run.json) lost its SSH connection. Its tracker status is unknown and its elapsed time includes the delay until manual closure. The three short reports and five complete long seed files survived. The [recovery run](../experiments/2026-12-23-forced-mixed-hp12/runs/20261223T230123Z-714d/run.json) evaluated only 10020, 10022 and 10023 in 14.0 minutes. Both runs used identical checkpoints. We combined the long seed records in seed order and checked the complete set against the archived DNS before scoring. No subset medians enter the comparison.

Charging the interrupted process its entire 18,000-second timeout and 10-second grace period gives a conservative execution estimate of 5 h 46 min including training, recovery and scoring. Actual interrupted execution time is unknown. These durations cover the experiment workflow and cannot establish an inference speedup.

## What changes in training

For each coarse step, let S be the fixed forced ETDRK2 solver, C the CNN or CNO, and P the Fourier projection retaining rounded radial shells above 12. Both networks use the same update during training and evaluation.

```text
ω*    = S(ωₙ)
ωₙ₊₁  = ω* + Δt P Cθ(ω*)
```

The projection removes the learned contribution to mean vorticity. It also blocks direct corrections to the other low shells, even when they would help. Those modes still interact with the corrected high modes through the next solver step. Backpropagation through the rollout therefore includes that indirect effect. This constraint does not enforce energy or enstrophy balance.

Both models start from their original initialisations (seed 0) and see the same 176 training trajectories, one per Adam update at learning rate 0.0001. Even seeds start at step 250, odd seeds at 4,500, in order from 800 through 975. Each stage is balanced between early and late windows. The vorticity MSE spans 1, 5 and 30 steps for 16, 32 and 128 updates respectively. Two fine DNS steps of 0.001 supply each coarse target at intervals of 0.002.

Comparing against the frozen filtered CNO tests the combined change in window selection, training DNS timestep and projection during optimisation. One initialisation cannot establish robustness to training randomness. The late window is a sampling choice. It does not prove statistical stationarity.

## What counts as success

The [registered protocol](../experiments/2026-12-23-forced-mixed-hp12/experiment.json) uses the same eight validation seeds in each case. The 32 case-seed pairs represent eight initial conditions. The cutoff and cases were informed by earlier validation results.

- Every rollout must remain finite.
- Average each enstrophy spectrum over steps 4,501–5,000. For each seed, take the mean absolute log ratio to DNS across shells 1–21. The retrained CNO must lower the median distance by at least 10% against the frozen filtered CNO and win on at least six of eight seeds.
- Median energy and enstrophy ratios to DNS must each lie in [0.90, 1.10].
- In each 500-step case (nominal, half forcing amplitude and forcing mode 8), median large-scale field NMSE over steps 251–500 must stay within 5% of the frozen benchmark or improve.

Shells 1–21 lie inside the solver's dealiasing box. The full spectrum also includes corner shells where the classical solver has almost no nonlinear power. The active-shell score tests a region where dynamic Smagorinsky is competitive. Beating the frozen model alone would not establish superiority over that classical method.

## Reproduce from the repository root

Use the locked Python environment. The scratch check performs one real update per model and writes no checkpoints.

```sh
uv sync --locked
work=$(mktemp -d)
mkdir "$work/smoke"
EXP_OUT="$work/smoke" uv run --locked python -m tesseract_hybrid_closure.forced_mixed --smoke
cat "$work/smoke/smoke.json"
```

For a full reproduction, use fresh output directories. The trainer generates its own training data and writes the checkpoint hashes into the validation plan. Evaluation checks those hashes before loading the models. These commands can take several hours on CPU.

```sh
mkdir "$work/train" "$work/eval" "$work/gate"
EXP_OUT="$work/train" uv run --locked python -m tesseract_hybrid_closure.forced_mixed
EXP_OUT="$work/eval" uv run --locked python -m tesseract_hybrid_closure.forced_diagnostics \
  --config "$work/train/validation.json" --case nominal a050 k8 long \
  --arms cnn_hp12 cno_hp12 --workers 2 --cache "$work/cache" \
  --cnn "$work/train/cnn.npz" --cno "$work/train/cno.npz"
```

The compact [baseline archive](results/mixed-hp12/baseline) contains the required fields from runs [939f](../experiments/2026-12-22-forced-large-scale-diagnosis/runs/20261222T185500Z-939f/run.json) and [3a76](../experiments/2026-12-22-forced-large-scale-diagnosis/runs/20261223T101726Z-3a76/run.json), including DNS digests and full-precision final spectra. To compare a new evaluation against these controls, run the following command.

```sh
base=docs/results/mixed-hp12/baseline
EXP_OUT="$work/gate" uv run --locked python -m tesseract_hybrid_closure.forced_mixed_gate \
  --candidate "$work/eval" --short-baseline "$base" --long-baseline "$base"
cat "$work/gate/metrics.json"
```

A completed comparison writes `gate_passed` as 0 or 1. An incompatible or incomplete set of references raises an error. DNS cache keys include the backend and library versions. If a different numerical environment changes the reference hashes, use the archived inputs to replay the published comparison. A fresh cross-platform comparison requires regenerating the controls on the same references.
