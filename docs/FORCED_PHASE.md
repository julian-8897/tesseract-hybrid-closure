# Preserving the parent CNO phase improves short FNO forecasts

The frozen projection reduced both amplitude and phase error relative to
the [CNO + FNO residual](FORCED_ADAPTERS.md) on all 24 short case-seed
pairs. All long-run criteria passed. The nominal and half-amplitude cases
still exceeded the registered limit, so the **joint result is a failure**.

![Large-scale error components](figures/forced-phase.png)

## What changed

At each step let P be the Fourier coefficient of the epoch 10 CNO next
state and D the Fourier coefficient of the FNO residual tendency. Both are
computed from the same post-solver state on the evolving trajectory. In
rounded radial shells 1–12 we replace P + dt D by

```text
|P + dt D| P / |P|.
```

Where P is zero or the shell lies outside 1–12 we keep the usual CNO + FNO
prediction. To avoid subtracting nearly equal magnitudes in float32, the
[implementation](../src/tesseract_hybrid_closure/forced_adapters.py)
uses the equivalent radial tendency along P with scalar coefficient

```text
(2 Re(conj(P) D) + dt |D|²) / (|P + dt D| + |P|).
```

This prevents direct rotation by the residual on each step. The next
solver input still changes, so neither the phase of a separately evolved
CNO trajectory nor the DNS phase is guaranteed.

## Short forecasts

Median large-scale NMSE over steps 251–500. Eight validation seeds
10016–10023 are reused across cases. Each case allows at most 5% above
the frozen filtered control, which is distinct from the epoch 10 parent.

| Case | Filtered control | Epoch 10 | CNO + FNO | Projected | vs FNO | vs control |
|---|---:|---:|---:|---:|---:|---:|
| Nominal | 0.01719 | 0.02043 | 0.02313 | 0.01927 | −16.7% | +12.1% |
| Half amplitude | 0.03161 | 0.04106 | 0.04956 | 0.04477 | −9.7% | +41.6% |
| Mode 8 | 0.00812 | 0.00693 | 0.00901 | 0.00781 | −13.3% | −3.8% |

The projection beat epoch 10 on 8/8 nominal seeds, 0/8 at half amplitude
and 1/8 for mode 8. The remaining gap against the filtered control is
mainly amplitude. Amplitude error increased on all eight seeds in each of
the two failing cases. At half amplitude the mean paired NMSE increase of
0.01256 splits into 0.01088 amplitude and 0.00168 phase. At nominal forcing
the mean amplitude penalty of 0.00266 outweighs a phase gain of 0.00041.
The figure uses means to preserve this additive split. See the
[projected and filtered components](results/spectral-adapters/phase12/components.json)
and [original components](results/spectral-adapters/diagnostics.json).

## Long forecasts

Medians for steps 4,501–5,000. Distance uses shells 1–21, ratios use
shells through 32. All 32 trajectories remained finite.

| Model | Spectrum distance | Energy / DNS | Enstrophy / DNS |
|---|---:|---:|---:|
| Frozen filtered CNO | 0.50916 | 1.01028 | 1.10026 |
| Epoch 10 | 0.29246 | 0.93744 | 1.10135 |
| CNO + FNO | 0.21217 | 0.95941 | 0.99118 |
| Projected | 0.26617 | 0.97572 | 1.01042 |

The projection beat the filtered control on 8/8 seeds and reduced median
distance by 47.7% (required 6/8 and 10%). Both median ratios met the
0.90–1.10 bounds. Individual seeds remain variable. Energy ratios ranged
from 0.593 to 1.211. The projected distance was 25.5% higher at the
median than the unconstrained FNO despite winning five paired comparisons.
The intervention was motivated by these validation seeds, so the results
are exploratory.

## Evidence and replay

The [registration and commands](../experiments/2026-12-27-forced-phase/)
cover evaluation 20261227T065055Z-147c and scoring 20261227T072837Z-13b5.
Both ran at clean 3118b79 and took 2,263.885 Mac mini seconds combined.
No training or test access. The CNO and FNO weights match e958 and 2a03.
All pairs matched on DNS keys, hashes and final spectra. Replaying the
compact inputs reproduced every tracked gate metric exactly.

```sh
base=docs/results/mixed-hp12
out=$(mktemp -d)
EXP_OUT="$out" uv run --locked python -m tesseract_hybrid_closure.forced_mixed_gate \
  --candidate docs/results/spectral-adapters/phase12 --adapter phase12 \
  --short-baseline "$base/baseline" --long-baseline "$base/baseline" \
  --previous-candidate "$base/candidate"
cat "$out/metrics.json"
```
