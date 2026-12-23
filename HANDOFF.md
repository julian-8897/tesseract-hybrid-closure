# Last session · 2026-12-23

The [mixed-window validation pilot](docs/FORCED_MIXED.md) is complete on `research/mixed-window-closure`. The CNO reduced active-shell distance by 32.2% against filtered frozen CNO (7/8 wins) but failed enstrophy and two short-case criteria. Keep test seeds 31008–31031 sealed. No jobs are in flight.

## Records

[Experiment](experiments/2026-12-23-forced-mixed-hp12/experiment.json) and outputs under `outputs/2026-12-23-forced-mixed-hp12/` locally. Mac mini checkout `~/projects/tesseract-hybrid-closure-generalisation` contains the training and evaluation outputs.

- `20261223T131753Z-2ecd` at `c736a3e` trained both networks.
- `20261223T135148Z-a4b7` at `a946898` lost SSH. Preserved three short cases and five long seeds. The recorded duration includes the delay to manual closure.
- `20261223T230123Z-714d` at `308e3b0` completed the three missing long seeds.
- `20261223T231539Z-68a3` at `5755b85` scored the complete paired archive locally. Replay with the commands in the report.

The six-hour allocation is closed. Any further training or test access requires a new agreed protocol. The next diagnostic I recommend is to localise the enstrophy deficit by shell on the existing validation outputs before considering a loss change. The [previous audit](docs/FORCED_FAILURE_DIAGNOSIS.md) describes the original failure.
