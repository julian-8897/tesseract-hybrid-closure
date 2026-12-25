# Can the mean-conserving CNO sustain a 5,000-step rollout?

**Epoch 3 passed the long-run criteria and failed the joint validation rule.**
Keep the frozen filtered CNO for short forecasts. The new model reproduced
the resolved spectrum more closely while losing accuracy on two short cases.

## Paired validation

Each entry is a median across the same eight validation seeds (10016–10023).
The long columns use steps 4,501–5,000. Distance is the mean absolute log
ratio of window-averaged enstrophy spectra over shells 1–21 relative to DNS.
Energy and enstrophy ratios include shells through 32 and target one.
The final three columns give large-scale field NMSE over steps 251–500 for
the three separate short cases. Lower errors are better.

| Model | Distance | Energy/DNS | Enstrophy/DNS | Nominal | Half amplitude | Mode 8 |
|---|---:|---:|---:|---:|---:|---:|
| Frozen filtered CNO | 0.5092 | 1.010 | 1.100 | 0.01719 | 0.03161 | 0.00812 |
| Dynamic Smagorinsky | 0.2902 | 0.894 | 0.888 | 0.02187 | 0.03982 | 0.01179 |
| Mixed filtered CNN | 0.5125 | 1.018 | 1.026 | 0.02182 | 0.03849 | 0.01196 |
| Mixed filtered CNO | 0.3454 | 0.948 | 0.872 | 0.01804 | 0.03477 | 0.00899 |
| Epoch 1 | 0.4738 | 1.048 | 1.017 | 0.02474 | 0.04799 | 0.01124 |
| Epoch 2 | 0.2123 | 0.842 | 0.926 | 0.02876 | 0.05568 | 0.01063 |
| **Epoch 3 (primary)** | **0.2491** | **0.914** | **1.002** | **0.02693** | **0.04682** | **0.00766** |

All rollouts remained finite. Epoch 3 lowered median distance by 51.1%
against the frozen filtered CNO and won on 8/8 seeds (required 10% and 6/8).
Both ratios lay within 0.90–1.10. Large-scale error rose 56.6% at nominal
forcing and 48.1% at half amplitude, exceeding the 5% allowance in each.
Mode 8 improved by 5.6%.

Two diagnostics qualify the long-run result. Median large-scale field NMSE
reached 1.831 in the final window, so the model lost track of individual
flow structures. Median enstrophy in shells 22–32 was only 20.4% of DNS.
Agreement in total enstrophy therefore hides a small-scale deficit.

Only epoch 3 was eligible. Epoch 1 won 4/8 paired spectrum comparisons.
Epoch 2 won 8/8 but fell below the energy floor. Both failed all three short
checks. The repeated passes change both update count and unroll length, so
one training initialisation cannot isolate the effect of longer unrolling.

## Evidence and replay

The [registration and run records](../experiments/2026-12-24-forced-long-cno/)
include commands, input hashes and metrics. Training at 4a467ab used run
20261224T140809Z-65ed. Validation at 81a3348 used the original DNS recipes,
two workers and the CNO with only the mean tendency removed. Paired scoring
checked DNS lineage against the [previous controls](FORCED_MIXED.md).

| Epoch | Evaluation | Scoring |
|---|---|---|
| 3 | 20261225T053723Z-6319 | 20261225T061359Z-eb5b |
| 1 | 20261225T061416Z-ca2c | 20261225T065010Z-acdc |
| 2 | 20261225T065010Z-2615 | 20261225T072627Z-9fd2 |

The primary runs had a clean tree. Diagnostic runs recorded uncommitted
result archives and tracker records, with unchanged source. Total recorded
time including training was 13,380.451 s of 14,400 s. No test seeds were used.
All three compact replays reproduced the tracked scoring metrics exactly.

```sh
base=docs/results/mixed-hp12
for epoch in 3 1 2; do
  EXP_OUT=$(mktemp -d) uv run --locked python -m tesseract_hybrid_closure.forced_mixed_gate \
    --candidate docs/results/long-cno/epoch-$epoch \
    --short-baseline "$base/baseline" --long-baseline "$base/baseline" \
    --previous-candidate "$base/candidate"
done
```
