# Last session · 2026-12-20

Completed the paired validation generalisation campaign for the frozen forced-flow CNN and CNO closures (`2026-12-20-forced-generalisation`, verdict `complete`, ~119.1 min aggregate Mac mini wall time across five runs vs 240 min approved budget). All unused forced test seeds (`31008–31031`) remain untouched.

## What ran

Executed on the Mac mini in `~/projects/tesseract-hybrid-closure-generalisation` against the verified frozen checkpoints (`cnn.npz` `1bed3e65480e`, `cno.npz` `1a171f7405e6`) and config `configs/forced-generalisation.json`:

- `20261220T110715Z-b533` (`b42de9f`, 283 s, serial): amplitude 1.25 replay on validation seeds `10016–10023`. Matched archived CNN and CNO metrics (`mse_30`, `high_shell_nmse`, `late_enstrophy_log_distance`, shared-state rates) with `0` max absolute difference across all eight seeds.
- `20261220T111227Z-9705` (`012c7d1`, 3,401 s, serial): remaining 12 500-step conditions (`nominal`, `a050`, `a075`, `a150`, `a200`, `nu025`, `nu050`, `nu200`, `nu400`, `k2`, `k6`, `k8`). All 416 trajectories finite.
- `20261220T120953Z-b2e8` (`324e96e`, 1,322 s, serial, failed): initial 5,000-step nominal run at `dt_dns = 0.002`. Seeds `10016–10019` succeeded; seed `10020` raised `FloatingPointError: nonfinite reference trajectory`. Local diagnostics confirmed 256² ETDRK2 DNS blowup on seeds `10020–10023` between steps 2,677 and 4,252 after spin-up pushed advective CFL to ~0.35–0.42.
- `20261220T124602Z-c624` (`83bdf3d`, 15 s, serial): 512² spatial refinement check on cached 256² references (`nominal`, `nu025`, seeds `10016–10017`, 500 steps).
- `20261220T140500Z-b428` (`4912bf9`, 2,127 s, `--workers 2`): amended 5,000-step nominal run with `dns_substeps = 2` (`dt_dns = 0.001`, coarse solver and frozen closures unchanged at `dt = 0.002`). All 32 trajectories finite.

Export and figure commands (run locally):

```sh
uv run python scripts/collect_forced_generalisation.py \
  experiments/2026-12-20-forced-generalisation/runs/20261220T110715Z-b533/run.json \
  experiments/2026-12-20-forced-generalisation/runs/20261220T111227Z-9705/run.json \
  experiments/2026-12-20-forced-generalisation/runs/20261220T124602Z-c624/run.json \
  experiments/2026-12-20-forced-generalisation/runs/20261220T140500Z-b428/run.json \
  --output docs/results/forced-generalisation
uv run python scripts/generate_generalisation_map.py \
  --scores docs/results/forced-generalisation/scores.csv \
  --output docs/figures/forced-generalisation.png
```

## What it showed

- **500-step sweep (13 settings × 8 seeds):** CNO had the lowest median whole-field NMSE (steps 1–500) at all 13 settings (103/104 paired wins vs CNN, 104/104 vs bare solver and dynamic Smagorinsky) and small-scale NMSE 22–32 (104/104 vs all three), yet won 0/104 on large-scale NMSE 0–12 (steps 251–500) and 0/104 vs dynamic Smagorinsky on enstrophy spectrum distance. Shared-state transfer showed CNO damping the forced shell in 12/13 settings, except mode 8 where it added excess enstrophy (`+0.3675` vs DNS `+0.2440`) while still losing 0/8 on large scales.
- **5,000-step horizon (nominal, steps 4501–5000):** Substepping DNS matched the `dt_dns = 0.002` 500-step prefix within `6.6e-6` whole-field NMSE across all seeds and methods. At steps 4501–5000, both learned closures beat both classical baselines 8/8 on enstrophy spectrum distance (CNN `0.4376`, CNO `0.7895` vs bare `2.4284`, dynamic Smagorinsky `3.2191`), and CNN overtook CNO 8/8 on spectrum distance, whole-field NMSE (`1.8665` vs `2.5075`), large-scale NMSE (`1.7960` vs `2.3223`) and small-scale NMSE (`2.1926` vs `3.3743`). Forced-shell log error was 4/8 each (bare lowest at `0.0991`).
- **512² spatial refinement (500 steps, seeds 10016–10017):** 256² vs 512² `final_total_nmse` was `6.57e-7` (`nominal`) and `6.04e-5` (`nu025`), 3–5 orders of magnitude below model errors.

Tracked artefacts: `docs/FORCED_GENERALISATION.md`, `docs/figures/forced-generalisation.png`, `docs/results/forced-generalisation/{scores,transfer}.csv`, `scripts/collect_forced_generalisation.py`, `scripts/generate_generalisation_map.py`, and `notebooks/forced_generalisation.py`.

## In flight

Nothing is running locally or on the Mac mini.

## Open decisions and next step

- **Mechanism test:** isolate the contribution of predicted low modes (e.g. high-pass filtering the frozen CNO/CNN tendencies during rollout) to determine whether low-wavenumber tendency errors explain both the 500-step large-scale deficit and the 5,000-step CNO variance growth.
- **Branch/packaging:** decide whether to merge `research/closure-generalisation` into `main` (and link `docs/FORCED_GENERALISATION.md` more prominently from `README.md`) or run a targeted follow-up experiment before merging.
