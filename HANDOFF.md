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
The saved step-500 snapshot for seed 10024 also separates shells 22–32
using the coarse solver's square advection dealiasing mask. The targeted
FNO reduced band NMSE from 2.176 to 0.940 inside the mask and from 2.308
to 1.707 outside it. On the saved hybrid snapshot (seed 30000), the hybrid
increased error on both sides. These are individual snapshots from
different forcing conditions.
The figure and checkpoints are local under `artifacts/` and the tracked run's
output directory.

The CNN-plus-FNO follow-up `2026-12-11-forced-closure-fno-hybrid` completed as
`20261211T093615Z-f63a` at `7c9b744` in 12 min 40 s. The CNN was frozen and
only the projected FNO residual was trained, using both step-0 and step-250
windows. On forced-only seeds 30000–30007 at amplitude 2.0, all rollouts were
finite and median 30-step MSE fell 0.45%, satisfying the guardrail. Median
shells 22–32 field error rose 4.00%, with zero paired wins. Shared-state
transfer showed that the hybrid removed less enstrophy than the CNN in the
target band, where filtered DNS required more removal. See the
[hybrid result](docs/results/forced-closure-fno-hybrid-evaluation.json).
There are no jobs in flight. A standalone periodic CNO is a proposed
alternative and its experiment requires user approval.

The full suite at the first FNO run passed 188 tests with one skip and four
deselected. Three gradient and rollout smoke tests passed. A scratch run
confirmed bit-identical CNN forward output, input and parameter VJPs, and
three-step rollout versus `c4e66c2`.
After adding the targeted residual, the regression suite passed 189 tests
with one skip and four deselected. Checkpoint hashes and per-seed medians were
recomputed for all FNO evaluations. After adding the hybrid, the suite passed
190 tests with one skip and four deselected. Four focused tests passed,
including bit-identical frozen CNN output and input VJP.
