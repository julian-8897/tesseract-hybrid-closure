# Last session · 2026-12-11

The original matched CNN and four-block full-band FNO comparison is complete.
Experiment `2026-12-11-forced-closure-fno`, run `20261211T091613Z-f93a`
at `800d4ed`, missed the registered gate. It won 8/8 on high-shell vorticity
NMSE and improved the median by 3.04% in shells 22–32, below the 10% target.
The 30-step MSE rose by 30.47%, above the 5% guardrail. Exploratory shells
16–21 improved by 15.98% in median field NMSE. The shared-state correction
showed excessive damping at large scales. See the
[per-seed evaluation](docs/results/forced-closure-fno-evaluation.json).

The targeted follow-up, `2026-12-11-forced-closure-fno-residual` run
`20261211T092727Z-3aef` at `5776de1`, trained an FNO correction on shells 16
and above on top of a fitted linear spectral correction. At forcing amplitude
1.75, it reduced median shells 22–32 field error by 21.62% against the CNN
and by 17.32% against the linear-only arm. All eight paired runs favoured the
FNO on the small-scale metric. The 30-step MSE was 42.88% higher than the CNN,
so the joint decision is a fail. See the
[per-seed evaluation](docs/results/forced-closure-fno-residual-evaluation.json).
An exploratory per-shell check found higher Fourier correlation with DNS on
all eight seeds in each shell from 16 through 23. The median field error was
higher than the CNN in shells 30–32. Across shells 22–32, median absolute
signed-transfer bias on common states fell from 1.155 to 0.191, with an
improvement on every seed.
The figure and checkpoints are local under `artifacts/` and the tracked run's
output directory. No jobs are in flight. A proposed follow-up would retain
the CNN as a frozen base and learn a high-shell FNO residual from early and
late windows. It requires approval for the new architecture and protocol.

The full suite at the first FNO run passed 188 tests with one skip and four
deselected. Three gradient and rollout smoke tests passed. A scratch run
confirmed bit-identical CNN forward output, input and parameter VJPs, and
three-step rollout versus `c4e66c2`.
After adding the targeted residual, the regression suite passed 189 tests
with one skip and four deselected. Checkpoint hashes and per-seed medians were
recomputed for both FNO evaluations.
