# Last session · 2026-12-26

[Three spectral adapters](docs/FORCED_ADAPTERS.md) complete. Experiment 2026-12-26-forced-spectral-adapters used 23,040.116 s including smoke, training 2a03, evaluation 9ccd and three replays of the joint rule. Checkpoints and Adam states remain in outputs/2026-12-26-forced-spectral-adapters/20261226T091459Z-2a03. No jobs running. Keep test seeds sealed.

Only the FNO residual passed the long criteria. All three adapters worsened short forecasts on every paired comparison against epoch 10. The FNO nominal regression is phase-driven. Keep the frozen filtered CNO for short forecasts. Before more training, agree whether the target is statistical simulation or the existing joint objective. No further runs approved.
