# Last session · 2026-12-11

The original matched CNN and four-block full-band FNO comparison is complete.
Experiment `2026-12-11-forced-closure-fno`, run `20261211T091613Z-f93a`
at `800d4ed`, missed the registered gate. It won 8/8 on high-shell vorticity
NMSE and improved the median by 3.04% in shells 22–32, below the 10% target.
The 30-step MSE rose by 30.47%, above the 5% guardrail. Exploratory shells
16–21 improved by 15.98% in median field NMSE. The shared-state correction
showed excessive damping at large scales. See the
[per-seed evaluation](docs/results/forced-closure-fno-evaluation.json).

The user approved one targeted follow-up with an 18-minute local cap. It
freezes a diagonal Fourier correction fitted to the same 176 DNS windows,
then trains a zero-readout FNO residual on shells 16 and above with the same
curriculum. At the fresh forcing amplitude 1.75 it compares with the frozen
CNN and the linear-only correction. The registered gate is unchanged.
Protocol `2026-12-11-forced-closure-fno-residual` is ready for execution.

The full suite at the first FNO run passed 188 tests with one skip and four
deselected. Three gradient and rollout smoke tests passed. A scratch run
confirmed bit-identical CNN forward output, input and parameter VJPs, and
three-step rollout versus `c4e66c2`.
