# Last session · 2026-12-12

The periodic convolutional neural operator (CNO) comparison passed its
registered gate. Experiment `2026-12-12-forced-closure-cno`, run
`20261212T094450Z-88e5` at `beeeff2` (clean tree, 16.6 min), trained a
three-level CNO U-Net (`conv_operator.py`, 64²/32²/16², 844,913 parameters)
on the same windows as the FNO comparison. It was evaluated against the frozen
CNN from run `20261211T091613Z-f93a` at forcing amplitude 1.25 on seeds
10016–10023 over 500 steps. Command:

```sh
exp run 2026-12-12-forced-closure-cno -- timeout 1440 uv run python -m \
  tesseract_hybrid_closure.forced_operator_cno \
  --matched-run outputs/2026-12-11-forced-closure-fno/20261211T091613Z-f93a
```

- Median shells 22–32 NMSE was 0.925 against 1.611 for the CNN, a 42.6%
  reduction, with all eight paired wins.
- Median 30-step MSE was 0.0597 against 0.0721, 17.1% lower and lower on all
  eight seeds.
- All rollouts were finite.
- Median late enstrophy log-distance was 1.1% higher, mixed by seed.

Exploratory diagnostics, outside the decision rule:
- Late-window normalised error in shells 0–12 roughly doubled (median 0.02 to
  0.04) and was worse on every seed. Total late-window NMSE over all shells
  fell by about 31%.
- On shared DNS states, the CNO damps the forced shell 4 (median rate −0.49
  against DNS +0.03 and CNN −0.18). In shells 22–32 it removes −1.68 against
  DNS −1.49 and CNN −0.83, a slight over-correction.

The CNN arm reproduced the f93a metrics exactly on five seeds and within
7e-7 on the other three. Results are in
[the evaluation](docs/results/forced-closure-cno-evaluation.json) and
[the training record](docs/results/forced-closure-cno-training.json).
The checkpoint is local in the run's output directory.

Earlier on 2026-12-11, three FNO variants all failed their gates. These
were a full-band FNO, a targeted high-shell FNO, and a CNN plus FNO residual.
Their verdicts are in `exp ls`. Each comparison script also imports the shared
`evaluate_pair`, which now takes a `candidate` name (default `fno`).

There are no jobs in flight. The suite passed 192 tests with one skip at
`beeeff2`, and pre-commit verify including both smokes passed.

## Open decisions and next step

- These seeds were already used to evaluate the full-band FNO, so the pass
  needs confirming on unused data. The proposed confirmation evaluates the
  frozen CNO and CNN checkpoints only, with no retraining. It would use unused
  forced seeds at a fresh forcing amplitude and a longer horizon, to test
  whether forced-mode damping causes drift. This is not yet registered and
  needs approval.
- The user wants to scale the project into a practical research engineering
  product. The leading proposal is a config-driven closure evaluation
  pipeline. It would have cached DNS references, parallel seeds and Tesseract
  as an optional model adapter, with the core kept free of Tesseract imports.
  This is not started.
