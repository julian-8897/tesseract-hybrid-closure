# Should the CNO stop correcting shells 5 and 6?

**Keep the original epoch 10 checkpoint unchanged.** Removing both corrections
brought median enstrophy within tolerance, but only three of eight seeds moved
closer to DNS. Energy moved further away on seven seeds. The candidate failed
the [registered joint rule](../experiments/2026-12-26-forced-cno-notch/experiment.json).

![Paired validation by seed](figures/forced-notch56.png)

## Paired results

Medians over validation seeds 10016–10023. Long statistics cover steps
4,501–5,000. The last column counts lower errors or ratios closer to one
relative to the unmodified epoch 10 model on the same seed.

| Quantity | Frozen filtered CNO | Epoch 10 | Exclude 5–6 | Improved seeds |
|---|---:|---:|---:|---:|
| Energy / DNS | 1.01028 | 0.93744 | 0.84079 | 1/8 |
| Enstrophy / DNS | 1.10026 | 1.10135 | 0.94835 | 3/8 |
| Spectrum distance, shells 1–21 | 0.50916 | 0.29246 | 0.28963 | 5/8 |

All rollouts stayed finite. Spectrum distance beat the frozen filtered
control on 8/8 seeds. Energy fell below the 0.90 floor. For steps 251–500,
large-scale NMSE reached 0.02019 nominal, 0.04036 at half amplitude and
0.00686 at forcing mode 8. Only mode 8 met the 5% regression limit against
the frozen control (0.01719, 0.03161 and 0.00812 respectively).

## Why a one-step improvement did not settle the question

On late shared DNS states, the original epoch 10 correction added excess
enstrophy in shells 5 and 6 on every seed. In the saved raw CNO audits,
sum the linear and quadratic correction rates over those shells and subtract
the DNS correction rate. The median absolute difference was 0.08088 per unit
time. Setting the learned rate to zero on these same inputs leaves 0.00208.
This is an exploratory calculation from 50 sampled steps per seed in the
[continuation](FORCED_CONTINUATION.md), runs 48ec and 2575. The model sees
different states when it runs freely.

For each seed we also summed the late model minus DNS spectrum in each band
and divided by that seed's total DNS enstrophy through shell 32. The mean
signed error in shells 5–6 fell from +3.91 to +2.26 percentage points.
The error in shells 0–3 shifted from −1.52 to −4.42 points. Changes outside
the intervention band are consistent with coupled evolution. Neither the
specific transfer mechanism nor the uniqueness of shells 5–6 follows from
one intervention. These validation seeds informed the choice of shells.

## Fourier models

The earlier [full-band FNO](results/forced-closure-fno-evaluation.json)
and [original CNO](results/forced-closure-cno-evaluation.json) shared a
500-step comparison at amplitude 1.25. High-shell field NMSE was 1.5621
for the FNO and 0.9250 for the CNO. Their 30-step MSEs were 0.09403 and
0.05974. The earlier residual models acted only from shell 16 upwards.
None tests a Fourier model on the epoch 10 curriculum and long protocol.
A useful first comparison for a learned Fourier correction is a simple
gain applied separately to each shell. Neither was trained here.

## Reproduction

At clean revision 69efa34 the [evaluation and scoring commands](../experiments/2026-12-26-forced-cno-notch/runs/)
ran as 20261226T063629Z-4656 and 20261226T071311Z-bbd9 in 2,203.474 s
combined. No training or test access. The optional mask removes only the
learned tendency in rounded radial shells 0, 5 and 6. It leaves the coarse
solver state intact. The ablation subtracts the discarded mean before the
float32 FFT to control roundoff. The original hp0 path zeros it in Fourier
space only. This can perturb chaotic trajectories. The saved shared-state
audit still evaluates the raw closure.

The [compact archive](results/long-cno/epoch-10-notch56) reproduced the
tracked gate metrics exactly. Checkpoint hashes and per-seed reference
keys and hashes matched [epoch 10](results/long-cno/epoch-10) in every case.

```sh
base=docs/results/mixed-hp12
out=$(mktemp -d)
EXP_OUT="$out" uv run --locked python -m tesseract_hybrid_closure.forced_mixed_gate \
  --candidate docs/results/long-cno/epoch-10-notch56 --notch56 \
  --short-baseline "$base/baseline" --long-baseline "$base/baseline" \
  --previous-candidate "$base/candidate"
cat "$out/metrics.json"
```
