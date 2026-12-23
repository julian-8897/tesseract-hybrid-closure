# Last session · 2026-12-23

Completed Stage 4 causal failure-mode diagnosis and physical-fidelity audit (`2026-12-22-forced-large-scale-diagnosis`, verdict `complete`, ~142.4 min total Mac mini wall time across two runs on validation seeds `10016–10023`). All unused forced test seeds (`31008–31031`) remain untouched.

## What ran

Executed on the Mac mini in `~/projects/tesseract-hybrid-closure-generalisation` with frozen checkpoints (`cnn.npz` `1bed3e65480e`, `cno.npz` `1a171f7405e6`), config `configs/forced-diagnostics.json`, module `tesseract_hybrid_closure.forced_diagnostics`:

- `20261222T185500Z-939f` (`72d5b2d`, 3,039 s / 50.6 min, `--workers 2`): 500-step spectral high-pass ablation (`no_closure`, `dynamic`, `cnn`, `cnn_hp12`, `cno`, `cno_hp0`, `cno_hp4`, `cno_hp8`, `cno_hp12`, `cno_hp16`), amplitude/phase error decomposition and shared-state one-step tendency spectra across `nominal`, `a050` and `k8` (240 finite trajectories).
- `20261223T101726Z-3a76` (`6fd78c7`, 5,508 s / 91.8 min, `--workers 2`, `cache hit=True` on all 8 seeds): 5,000-step `long` (`dns_substeps=2`, `dt_dns=0.001`) physical fidelity and temporal distribution-shift audit (`early_251_491` vs `late_final` 4501–4991) across `no_closure`, `dynamic`, `cnn`, `cnn_hp12`, `cno`, `cno_hp12` (48 finite trajectories).

Figure generation (run locally):

```sh
uv run python scripts/generate_failure_diagnosis_figures.py \
  --run500 outputs/2026-12-22-forced-large-scale-diagnosis/20261222T185500Z-939f \
  --runlong outputs/2026-12-22-forced-large-scale-diagnosis/20261223T101726Z-3a76
```

## What it showed

- **Direct low-mode tendency error causes the 500-step large-scale deficit:** true DNS subgrid tendency power in shells 1–12 is only 0.025% of total (`nominal`). The multi-scale U-Net CNO injects `3.7×` to `23.5×` excess power into shells 1–12 (`NMSE 4.1` at `nominal`, `23.7` at `k8`; `363×` excess at `k=4`, `161×` at `k=8`, creating 68% phase error at `k8`) plus a `k=0` mean-vorticity bias (`-0.19` to `-0.34`).
- **Zero-retraining high-pass projection (`cno_hp12`, zeroing `k ≤ 12`) fixes 500-step large scales and spectra:** across all 24 paired case-seeds (`nominal`, `a050`, `k8`), `cno_hp12` beats bare solver, dynamic Smagorinsky and unfiltered CNN 24/24 on all five metrics (`mse_30`, `prefix_total_nmse`, `final_large_nmse`, `high_shell_nmse`, `late_enstrophy_log_distance`), cutting large-scale NMSE by 2.9–3.8× (`nominal 0.0540 -> 0.0172`, `a050 0.1213 -> 0.0316`, `k8 0.0234 -> 0.0081`) and spectrum distance by 2.8–3.6× (`0.4757 -> 0.1349`), while restoring mean-vorticity conservation (`~1.5e-7`).
- **Three 5,000-step failure modes identified:**
  1. Unfiltered CNO drifts to `max|mean(ω)| = 2.89` (Wasserstein-1 `2.427` vs `0.303` bare).
  2. Temporal distribution shift from transient spin-up (`t = 0.5–1`) to stationary turbulence (`t = 9–10`) cuts high-shell tendency correlation for both models (`0.92 -> 0.24` CNO, `0.84 -> 0.24` CNN) and flips CNO's large-scale enstrophy rate from `-0.258` to `+0.577` (`44×` DNS `+0.013`), causing `+27%` energy and `+68%` enstrophy runaway. `cno_hp12` removes the runaway (`E/E_DNS = 1.010`, `Z/Z_DNS = 1.100`, `max|mean| = 9.0e-7`, `W1 = 0.383`, 8/8 wins vs unfiltered CNO).
  3. Shells `30–32` lie outside Exponax's 2/3 dealiasing box (`|k_x|, |k_y| ≤ 21`), driving bare (`2.43`) and dynamic (`3.22`) 32-shell spectrum distances; in the active interior (`shells 1–21`), dynamic Smagorinsky is `0.290`, CNN `0.417`, `cno_hp12` `0.509`, bare `0.618`, unfiltered CNO `0.887`.

Tracked artefacts: `docs/FORCED_FAILURE_DIAGNOSIS.md`, `docs/figures/forced-highpass-ablation.png`, `docs/figures/forced-long-fidelity.png`, `src/tesseract_hybrid_closure/forced_diagnostics.py`, `tests/test_forced_diagnostics.py`, `configs/forced-diagnostics.json`, `scripts/generate_failure_diagnosis_figures.py`.

## In flight

Nothing is running locally or on the Mac mini.

## Open decisions and next step

- **Retraining on stationary windows with conservation/spectral constraints:** train a high-pass / zero-mean CNO on both transient and stationary forced windows (or test `cno_hp12` on the remaining 10 generalisation settings / P1 shifts) before opening the sealed forced test seeds (`31008–31031`).
- **Consolidating into `main`:** merge `research/closure-generalisation` into `main` and update `README.md` with the forced-flow generalisation and causal failure-diagnosis story for CV / portfolio visibility.
