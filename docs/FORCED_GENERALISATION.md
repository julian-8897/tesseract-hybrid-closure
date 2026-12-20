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
