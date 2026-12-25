# Does longer training improve the mean-conserving CNO?

Continuing from [epoch 3](FORCED_LONG_CNO.md) reduced matched validation error
at every measured horizon. The 120-step gap more than halved. There is no
clear sign of overfitting on these eight windows. Two short forecasts still
exceeded the registered error limits and late enstrophy exceeded the ceiling.
Epoch 10 failed the joint rule.

![Matched loss trajectories](results/cno-continuation/learning.png)

## Matched windows

The same frozen weights predict 120 steps from DNS states at step 250 for even
seeds and 4,500 for odd seeds. For each seed, take the vorticity MSE over the
first 30, 60 or 120 steps and the full spatial grid. The gap is the validation
median (10016–10023) minus the training median (800–807). These fixed probes
cover eight of the 176 training seeds and one model initialisation.

| Steps | Train 3 | Train 10 | Validation 3 | Validation 10 | Gap 3 | Gap 10 |
|---|---:|---:|---:|---:|---:|---:|
| 30 | 0.05161 | 0.03293 | 0.05323 | 0.03540 | 0.00162 | 0.00247 |
| 60 | 0.14241 | 0.09989 | 0.14541 | 0.10550 | 0.00300 | 0.00561 |
| 120 | 0.32215 | 0.25519 | 0.34859 | 0.26740 | 0.02644 | 0.01221 |

[All 15 measurements](results/cno-continuation/probes.json) include seed-level
values. The shorter gaps widened slightly. At 120 steps the validation median
fell from 0.27678 at epoch 9 to 0.26740 at epoch 10. These measurements do
not establish convergence or separate extra updates from the Adam restart.

## Forecasts from initial conditions

[All three short cases](results/cno-continuation/short.json) remained finite
on all eight seeds. The table gives large-scale NMSE over steps 251–500.

| Case | Frozen filtered CNO | Epoch 3 | Epoch 10 | Change vs frozen |
|---|---:|---:|---:|---:|
| Nominal | 0.01719 | 0.02693 | 0.02043 | +18.8% |
| Half amplitude | 0.03161 | 0.04682 | 0.04106 | +29.9% |
| Mode 8 | 0.00812 | 0.00766 | 0.00693 | −14.6% |

Each case allows at most 5% regression. Separately, nominal MSE over the first
30 steps rose from 0.07598 to 0.09699. This forecast starts at step zero
and uses one DNS substep. The probes start later and use two. The difference
cannot be attributed to starting time alone.

## What survived 5,000 steps?

All eight paired runs stayed finite. Over steps 4,501–5,000, epoch 10
reduced median shell 1–21 enstrophy spectrum distance by 42.6% against
the frozen filtered CNO and won on every seed. The registered rule requires
at least 10% and six wins. The energy ratio passed. The enstrophy ratio
exceeded the upper bound of 1.10 by 0.00135. The narrow miss alone cannot
establish a systematic bias across training initialisations.

| Model | Spectrum distance ↓ | Energy / DNS | Enstrophy / DNS | Large-scale NMSE ↓ |
|---|---:|---:|---:|---:|
| Frozen filtered CNO | 0.50916 | 1.01028 | 1.10026 | 1.85098 |
| Dynamic Smagorinsky | 0.29016 | 0.89357 | 0.88832 | 1.71214 |
| Mixed filtered CNN | 0.51246 | 1.01838 | 1.02619 | 1.71193 |
| Mixed filtered CNO | 0.34543 | 0.94815 | 0.87210 | 1.74843 |
| Epoch 3 | 0.24910 | 0.91358 | 1.00192 | 1.83077 |
| Epoch 10 | 0.29246 | 0.93744 | 1.10135 | 1.87626 |

Spectrum distance rose 17.4% from epoch 3 despite lower matched-window
loss. The separate diagnostic for shells 22–32 improved from 20.4% to
53.8% of DNS enstrophy. The model still underrepresents those small scales
while total enstrophy is high. Only epochs 3 and 10 bracket the continuation
on this evaluation, so the results do not locate an optimal stopping point.

## Provenance

[Registration and commands](../experiments/2026-12-25-forced-cno-continuation/)
record the continuation. Smoke 20261225T074618Z-7405 at 41a5c0f checked exact
next-update equality after restoring weights and Adam. Training at 1297cba
started from the epoch 3 weights of 20261224T140809Z-65ed, reset Adam once at
0.0001 and used seven passes over 800–975 in order with 120-step unrolls.

Training run 20261225T074851Z-e958 remains marked failed (exit 124). The
training timer was paused to transfer six minutes from the validation reserve
within the ten-hour allocation. It expired on resumption after the final
files were written. All 14 checkpoint hashes, seed sequences, optimiser counts
and next seeds were checked. The exported weights equal the saved parameters
at update 1,232 exactly. The final probe matches the recorded metrics.

Validation 20261225T170811Z-48ec at 1297cba timed out (124) after the three
short cases and long seeds 10016–10021. The evaluation used the epoch 10
weights checked against validation.json. No test seeds were accessed.
The first three runs consumed 35,900.900 of 36,000 seconds.

With an additional 900 seconds approved for validation, run
20261225T183124Z-2575 evaluated only long seeds 10022 and 10023.
Run 20261225T183858Z-8c26 combined these with the six completed long
seeds and all three original short cases. Both ran at clean 86d5a75 and
used 449.534 seconds combined. Scoring checked all eight seed identities,
checkpoint digests and paired DNS references. Replaying the
[compact inputs](results/long-cno/epoch-10) reproduced all gate metrics
exactly. Use the following command from the repository root.

```sh
base=docs/results/mixed-hp12
out=$(mktemp -d)
EXP_OUT="$out" uv run --locked python -m tesseract_hybrid_closure.forced_mixed_gate \
  --candidate docs/results/long-cno/epoch-10 \
  --short-baseline "$base/baseline" --long-baseline "$base/baseline" \
  --previous-candidate "$base/candidate"
cat "$out/metrics.json"
```
