# Can spectral corrections improve the frozen CNO?

**The FNO residual passed all long-run checks but failed all three short
forecasts.** All 96 rollouts stayed finite. None of the adapters met the
[registered joint criteria](../experiments/2026-12-26-forced-spectral-adapters/experiment.json).
Keep the frozen filtered CNO as the reference for short forecasts.

![Paired validation and transfer performance](figures/spectral-adapters.png)

## Long-run statistics

Medians over validation seeds 10016–10023 for steps 4,501–5,000.
Distance is the mean absolute log ratio of window-averaged enstrophy
spectra over shells 1–21 relative to DNS. The ratios use shells through 32.
The final column counts lower distances on the same seed than the
[unmodified epoch 10 CNO](FORCED_CONTINUATION.md).

| Model | Distance | Energy / DNS | Enstrophy / DNS | Wins vs epoch 10 |
|---|---:|---:|---:|---:|
| Frozen filtered CNO | 0.50916 | 1.01028 | 1.10026 | |
| Dynamic Smagorinsky | 0.29016 | 0.89357 | 0.88832 | |
| Epoch 10 | 0.29246 | 0.93744 | 1.10135 | |
| Fixed gains | 0.29646 | 0.85682 | 1.02004 | 2/8 |
| Adaptive gains | 0.23894 | 0.89976 | 0.92977 | 5/8 |
| FNO residual | **0.21217** | **0.95941** | **0.99118** | 5/8 |

Each adapter beat the registered frozen filtered control on all eight
seeds and reduced median distance by at least 10%. Both gain models fell
below the 0.90 energy floor, including adaptive gains at 0.899756. The FNO
reduced median distance by 27.5% against epoch 10, yet beat adaptive gains
on only three seeds. On seed 10020 its enstrophy ratio reached 1.565.
The FNO median high-shell (22–32) enstrophy ratio was 0.513. Agreement in
the total still conceals a fine-scale deficit.

## Forecasts and error diagnosis

Median large-scale field NMSE over steps 251–500. The rule allows at most
5% above the frozen filtered CNO in each case. Both gain models passed mode
8 alone. Every adapter increased error relative to epoch 10 on all 24
case-seed pairs. These pairs share eight initial conditions.

| Model | Nominal | Half amplitude | Mode 8 |
|---|---:|---:|---:|
| Frozen filtered CNO | 0.01719 | 0.03161 | 0.00812 |
| Epoch 10 | 0.02043 | 0.04106 | 0.00693 |
| Fixed gains | 0.02106 | 0.04164 | 0.00706 |
| Adaptive gains | 0.02441 | 0.04620 | 0.00738 |
| FNO residual | 0.02313 | 0.04956 | 0.00901 |

[Diagnostic data](results/spectral-adapters/diagnostics.json) retain each
seed's amplitude and phase components. Averaging paired changes preserves
additivity. For nominal forcing the FNO reduced the amplitude contribution
by 0.000757 but increased the phase contribution by 0.003082. At half
amplitude both rose (+0.003197 and +0.005963). Thus phase error accounts
for the nominal regression and most of the half-amplitude regression.

On shared late DNS states, the median absolute error in the summed
enstrophy correction rate for shells 5–6 was 0.07012 for fixed gains,
0.01034 for adaptive gains and 0.03606 for the FNO, versus
[0.08088 for epoch 10](FORCED_NOTCH56.md). The adaptive model corrected
this local error most closely. The FNO had the lowest median rollout
spectrum distance. One-step rates alone do not explain the ordering.

## Protocol and limitations

All adapters start at the same mean-conserving prediction. The epoch 10
parameters are frozen but derivatives through its state input remain active.
For rounded radial shells 1–32, fixed gains multiply each CNO tendency shell
by one plus a learned offset. Adaptive gains compute offsets with a
32→16→32 GELU network given log1p of vorticity power summed per shell.
The residual adds the existing full-band Fourier operator on the same
vorticity input, with its output restricted to shells 1–32. All retain the
CNO corner modes above 32 and remove the mean tendency.

| Adapter | Trainable scalars | Identity initialisation |
|---|---:|---|
| Fixed | 32 | Zero offsets |
| Adaptive | 1,072 | Zero final layer |
| Residual | 840,145 | Zero readout |

Each received 176 Adam updates at 0.001 with seed 0 on identical 120-step
vorticity-MSE windows, training seeds 800–975 in order. Even seeds start at
250 and odd seeds at 4,500, with two DNS substeps per coarse step. Only
final weights were evaluated. One initialisation and a shared learning rate
do not establish which architecture would win after tuning. The validation
set informed this experiment. No sealed test seeds were used.

## Run record and replay

The [tracker](../experiments/2026-12-26-forced-spectral-adapters/runs/) holds
commands and exact inputs. Smoke 20261226T091121Z-411f at e39c01b verified
identity, matching starting losses and a real update for each adapter.
At d6ed14d training 20261226T091459Z-2a03 saved weights and Adam states
locally and evaluation 20261226T135519Z-9ccd ran all three adapters.
Scoring runs 20261226T153700Z-1c3f, 20261226T153700Z-0e03 and
20261226T153700Z-9651 correspond to fixed, adaptive and residual.
The last two recorded untracked score archives from earlier arms, with
unchanged source. All six runs used 23,040.116 of 36,000 Mac mini seconds.
All three compact replays reproduced the tracked metrics exactly.
Checkpoint hashes, DNS reference keys, digests and spectra were checked
against epoch 10 for every seed and case.

```sh
base=docs/results/mixed-hp12
for arm in static adaptive residual; do
  out=$(mktemp -d)
  EXP_OUT="$out" uv run --locked python -m tesseract_hybrid_closure.forced_mixed_gate \
    --candidate "docs/results/spectral-adapters/$arm" --adapter "$arm" \
    --short-baseline "$base/baseline" --long-baseline "$base/baseline" \
    --previous-candidate "$base/candidate"
  cat "$out/metrics.json"
done
```
