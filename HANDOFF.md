# Last session · 2026-12-11

Runs on `research/forced-closure-pilot` extend the 2D closure to explicitly forced
Kolmogorov flow. The new stepper uses the pinned Exponax ETDRK2 implementation
with mode-4 forcing and linear drag on both grids.

- Transfer pilot `2026-12-11-forced-closure-transfer` completed. Timing run
  `20261211T084235Z-9bd7` used `b2aa459`. The four-seed run
  `20261211T084312Z-9460` used `02facf7` and took 39.2 s across the four seeds
  after imports. See [per-seed evidence](docs/results/forced-closure-transfer-pilot.json).
- All methods completed four 500-step trajectories. Median 30-step vorticity MSE
  was 0.00930 for the frozen CNN, 0.09264 for no closure and 0.09302 for dynamic
  Smagorinsky. Median late-window enstrophy log-distance was 0.25601, 0.31113 and
  0.22960, respectively. On shared DNS states the CNN removed too little
  enstrophy in shells 22–32 for every seed. The 500-step rollouts cover one
  physical time unit from the initial conditions.
- `UV_CACHE_DIR=/tmp/hybrid-closure-uv-cache make lint test` passed with 185
  passed, one skipped and four deselected for the pilot implementation. The
  gradient and rollout smoke tests passed (three tests). The gradient CLI
  wrote a new report in `/tmp`. Both grid resolutions passed the analytical
  shear-mode test. After adding the spectral training arm, compile, lint
  and all three focused forced-flow tests passed.
- Matched training test `2026-12-11-forced-closure-spectral`, run
  `20261211T084640Z-e190` at `bd7ac1f`, completed in 7 min 41 s. The
  checkpoint arrays and log are under
  `outputs/2026-12-11-forced-closure-spectral/20261211T084640Z-e190/`.
  The [training record](docs/results/forced-closure-spectral-training.json)
  contains both digests. They match the saved arrays and the
  [held-out evaluation](docs/results/forced-closure-spectral-evaluation.json).
- The approved test starts both arms at the submitted checkpoint with fresh
  Adam state. Both use the same 64 training seeds and 30-step windows. The
  candidate adds supervision on shells 22–32. On the eight held-out trajectories
  at forcing amplitude 1.5, the candidate was finite on every seed and passed
  the 30-step MSE guardrail. Median enstrophy log-distance improved by 38.19%
  against dynamic Smagorinsky and 4.04% against the matched CNN, below the 10%
  required against each baseline. The registered decision is a fail.
- Final `make lint test` passed with 186 passed, one skipped and four deselected.
  `exp validate` accepted two experiments and three runs. Recomputing the
  medians and gates directly from per-seed scores reproduced the recorded verdict.
  Work is complete for this protocol and there are no jobs in flight. Any
  subsequent loss tuning needs a new protocol and a fresh held-out condition.
