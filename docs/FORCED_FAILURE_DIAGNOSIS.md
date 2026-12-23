# Why the frozen CNO loses on large scales and how it fails over 5,000 steps

In the [paired generalisation sweep](FORCED_GENERALISATION.md), the frozen Convolutional Neural Operator (CNO) beat the bare solver, dynamic Smagorinsky and the matched CNN on whole-field and small-scale NMSE across 13 500-step settings, yet lost all 104 large-scale (shells 0–12) comparisons and degraded behind the CNN by step 5,000.

Experiment [2026-12-22-forced-large-scale-diagnosis](../experiments/2026-12-22-forced-large-scale-diagnosis/experiment.json) isolates the causal mechanism using the same frozen checkpoints (`cnn.npz` `1bed3e65480e`, `cno.npz` `1a171f7405e6`, zero retraining) on the eight validation seeds (`10016–10023`). All unused forced test seeds (`31008–31031`) remain untouched.

## 1. Direct low-wavenumber tendency error drives the 500-step deficit

On shared filtered DNS states (steps 251–491), the true subgrid tendency `q_DNS = (ω̄_{n+1} − S(ω̄_n)) / Δt` carries almost all of its power in mid and high wavenumbers: on the training flow (`nominal`), shells 1–12 hold only **0.025%** of total subgrid tendency power (`2.34 × 10⁻²` of `93.1`), while shells 22–32 hold `72.4`.

The three-level CNO U-Net (`64²/32²/16²`) reproduces high shells accurately (`corr = 0.917`, `NMSE = 0.184` in shells 22–32 versus CNN `0.841` and `0.308`), but its coarse levels inject large, poorly correlated tendencies into low shells (`k = 0..12`) and violate mean-vorticity conservation (`k = 0`). The strictly local ten-layer CNN has far smaller low-shell power.

![High-pass cutoff curves for large-scale NMSE and spectrum distance alongside shared-state one-step tendency power spectra across nominal, a050 and k8](figures/forced-highpass-ablation.png)

| Case (shared DNS, steps 251–491, 8-seed medians) | Method | Mean bias `mean(q)` | Shells 1–12 power (DNS) | Shells 1–12 NMSE / corr | Forced shell `k_f` power (DNS) | Shells 22–32 NMSE / corr |
|---|---|---:|---:|---:|---:|---:|
| `nominal` (`k_f=4, A=1`) | CNN | `+4.03e-2` | `3.68e-3` (`2.34e-2`) | 1.17 / `-0.035` | `2.44e-3` (`9.09e-5`) | 0.308 / `+0.841` |
| `nominal` (`k_f=4, A=1`) | CNO | `-1.86e-1` | `8.69e-2` (`2.34e-2`) | 4.12 / `+0.156` | `3.30e-2` (`9.09e-5`) | 0.184 / `+0.917` |
| `a050` (`k_f=4, A=0.5`) | CNN | `+3.12e-2` | `2.73e-3` (`2.68e-2`) | 1.10 / `-0.013` | — | 0.362 / `+0.832` |
| `a050` (`k_f=4, A=0.5`) | CNO | `+1.08e-1` | `9.62e-2` (`2.68e-2`) | 3.93 / `+0.209` | — | 0.328 / `+0.893` |
| `k8` (`k_f=8, A=1`) | CNN | `+5.47e-2` | `3.15e-3` (`2.05e-2`) | 1.16 / `-0.040` | `6.45e-5` (`2.73e-3`) | 0.384 / `+0.786` |
| `k8` (`k_f=8, A=1`) | CNO | `-3.42e-1` | `4.84e-1` (`2.05e-2`) | 23.72 / `+0.066` | `4.39e-1` (`2.73e-3`) | 0.215 / `+0.886` |

This resolves the mode-8 exception from the generalisation sweep. At `nominal` and `a050`, unfiltered CNO large-scale error is amplitude-dominated (`0.0310` amplitude vs `0.0210` phase at `nominal`; `0.0794` vs `0.0403` at `a050`) because the forced shell `k = 4` is damped (`363×` excess power, linear enstrophy rate `-0.432` vs DNS `+0.023`). At `k8`, CNO injects `161×` excess tendency power at `k = 8` (`23.5×` total power across shells 1–12, correlation `+0.066`), producing **68% phase error** (`0.0161` phase vs `0.0075` amplitude) despite near-normal large-scale enstrophy (`Z_lg / Z_DNS = 0.975`).

### Causal high-pass ablation (zero retraining)

Projecting the frozen closure tendency onto radial shells `k > k_cut` at every step ([20261222T185500Z-939f](../experiments/2026-12-22-forced-large-scale-diagnosis/runs/20261222T185500Z-939f/run.json), 50.6 min) separates direct low-mode errors from nonlinear triad coupling. On `nominal` and `a050`, large-scale NMSE drops sharply at `k > 4`; on `k8`, phase error barely moves at `k > 4` (`0.0151`) and drops 3.2× at `k > 8` (`0.0047`).

| Case & Arm (8-seed medians, 500 steps) | 30-step MSE | Whole-field (1–500) | Large-scale (0–12) | Amp / Phase split | Small-scale (22–32) | Spectrum dist. | Max \|mean(ω)\| |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`nominal`** Bare / Dynamic | 0.0898 / 0.0901 | 0.3974 / 0.3114 | 0.0225 / 0.0219 | 0.0109/0.0118 · 0.0121/0.0103 | 2.2644 / 1.5545 | 0.3074 / 0.2318 | `~1.6e-7` |
| **`nominal`** CNN / CNN `hp12` | 0.0719 / 0.0719 | 0.2609 / 0.2589 | 0.0241 / 0.0214 | 0.0119/0.0124 · 0.0104/0.0113 | 1.4110 / 1.4062 | 0.4665 / 0.1969 | `3.89e-2` / `1.62e-7` |
| **`nominal`** CNO / **CNO `hp12`** | 0.0592 / **0.0592** | 0.1900 / **0.1837** | 0.0540 / **0.0172** | 0.0310/0.0210 · **0.0086/0.0086** | **0.8271** / 0.8677 | 0.4757 / **0.1349** | `1.31e-1` / `1.48e-7` |
| **`a050`** Bare / Dynamic | 0.0886 / 0.0889 | 0.3770 / 0.3082 | 0.0390 / 0.0398 | 0.0200/0.0200 · 0.0223/0.0183 | 2.0686 / 1.5208 | 0.3241 / 0.2454 | `~1.5e-7` |
| **`a050`** CNN / CNN `hp12` | 0.0717 / 0.0717 | 0.2503 / 0.2470 | 0.0448 / 0.0376 | 0.0219/0.0225 · 0.0193/0.0194 | 1.1841 / 1.1800 | 0.5276 / 0.2292 | `3.37e-2` / `1.44e-7` |
| **`a050`** CNO / **CNO `hp12`** | 0.0584 / **0.0583** | 0.2056 / **0.2045** | 0.1213 / **0.0316** | 0.0794/0.0403 · **0.0158/0.0159** | **0.8302** / 0.9112 | 0.5223 / **0.1625** | `2.31e-1` / `1.64e-7` |
| **`k8`** Bare / Dynamic | 0.0896 / 0.0899 | 0.2651 / 0.2043 | 0.0123 / 0.0118 | 0.0062/0.0063 · 0.0067/0.0054 | 2.4461 / 1.6108 | 0.3396 / 0.1866 | `~2.1e-7` |
| **`k8`** CNN / CNN `hp12` | 0.0723 / 0.0723 | 0.1898 / 0.1880 | 0.0142 / 0.0120 | 0.0071/0.0070 · 0.0059/0.0061 | 1.6273 / 1.6255 | 0.4312 / 0.2146 | `4.75e-2` / `2.28e-7` |
| **`k8`** CNO / **CNO `hp12`** | 0.0582 / **0.0580** | 0.1289 / **0.1193** | 0.0234 / **0.0081** | 0.0075/0.0161 · **0.0040/0.0041** | 0.8709 / **0.8583** | 0.3779 / **0.1339** | `1.10e-1` / `2.02e-7` |

Across all 24 paired case-seeds (`nominal`, `a050`, `k8`), frozen `cno_hp12` beats the bare solver, dynamic Smagorinsky and unfiltered CNN **24/24** on every reported metric (`mse_30`, `prefix_total_nmse`, `final_large_nmse`, `high_shell_nmse`, `late_enstrophy_log_distance`), and beats `cnn_hp12` **24/24** on all four field errors and **22/24** on spectrum distance. Removing spurious low-shell output lets the CNO's more accurate small-scale tendencies improve large-scale trajectory accuracy over every baseline via nonlinear advection. The sole minor trade-off vs unfiltered CNO is a 5–10% increase in `high_shell_nmse` on `nominal` (`0.8677` vs `0.8271`) and `a050` (`0.9112` vs `0.8302`), while `k8` improves 7/8 (`0.8583` vs `0.8709`).

## 2. Long-horizon failure modes at 5,000 steps

Run [20261223T101726Z-3a76](../experiments/2026-12-22-forced-large-scale-diagnosis/runs/20261223T101726Z-3a76/run.json) (91.8 min, reusing cached `dns_substeps = 2` references) tracks conservation, global energy/enstrophy budgets, final-window spectra, vorticity distributions and late-window shared-state tendencies across 5,000 steps (`T = 10`).

![Global enstrophy ratio, final-window enstrophy spectrum and mean-vorticity drift over 5,000 steps across all six arms](figures/forced-long-fidelity.png)

| Arm (steps 4501–5000, 8-seed medians) | Total NMSE | Spec. dist. (1–32) | Spec. dist. (1–21) | Energy ratio `E/E_DNS` | Enstrophy ratio `Z/Z_DNS` | High-k ratio `Z_hi` | Max \|mean(ω)\| | Vorticity `W1` | Excess kurtosis (`DNS 0.84`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Bare solver | 1.9328 | 2.4284 | 0.6178 | 1.022 | 1.123 | 1.449 | `7.05e-7` | **0.303** | 0.41 |
| Dynamic Smagorinsky | **1.7268** | 3.2191 | **0.2902** | 0.894 | 0.888 | 0.296 | `7.59e-7` | 0.471 | 0.33 |
| CNN | 1.8665 | **0.4376** | 0.4165 | 0.950 | **0.998** | 1.208 | `3.96e-1` | 0.419 | 0.65 |
| CNN `hp12` | 1.9361 | 0.4843 | 0.5121 | 0.980 | 1.064 | 1.410 | `1.04e-6` | 0.428 | 0.42 |
| **CNO (unfiltered)** | 2.5075 | 0.7895 | 0.8869 | 1.266 | 1.676 | 2.364 | **`2.89e+0`** | 2.427 | 0.63 |
| **CNO `hp12`** | 1.9153 | 0.4970 | 0.5092 | **1.010** | 1.100 | **1.202** | `8.99e-7` | 0.383 | 1.04 |

Three distinct failure mechanisms emerge by step 5,000:

1. **Mean-vorticity conservation failure (`k = 0`):** unfiltered CNO integrates its `-0.19` to `-0.29` mean-tendency bias into a background vorticity offset of **`2.89`** (64% of DNS vorticity std `4.52`), inflating the Wasserstein-1 vorticity PDF distance to `2.427` and 99th-percentile `|ω|` to `16.33` (DNS `12.81`). Unfiltered CNN leaks a smaller offset (`0.396`). High-pass projection (`hp12`) restores exact conservation (`~10⁻⁶`, matching float32 roundoff).
2. **Temporal distribution shift and large-scale enstrophy runaway:** both networks were trained on transient spin-up windows starting at DNS step 250 (`t = 0.5`). On statistically stationary DNS states at steps 4501–4991 (`t = 9–10`), high-shell tendency correlation drops sharply for both models (`CNO`: `0.917 → 0.237`, `NMSE 0.184 → 0.959`; `CNN`: `0.841 → 0.240`, `NMSE 0.308 → 0.943`). Critically, unfiltered CNO's large-scale (1–12) enstrophy rate **flips sign** from `-0.258` early to **`+0.577`** late (`44×` DNS `+0.013`, tendency `NMSE = 335`), driving `+26.6%` energy and `+67.6%` enstrophy (`+136%` in high shells). Zeroing `k ≤ 12` (`cno_hp12`) eliminates the runaway on all 8 seeds (`E/E_DNS = 1.010`, `Z/Z_DNS = 1.100`, `W1 = 0.383`, beating unfiltered CNO 8/8 on total NMSE, spectrum distance, `W1` and `|E/E_DNS − 1|`).
3. **2/3 dealiasing cliff in shells `30–32`:** Exponax's 2/3 box dealiasing (`|k_x|, |k_y| ≤ 21`) leaves shells `k ≥ 30` with zero nonlinear advection. Without a learned tendency populating those corner modes, `no_closure` and `dynamic` decay to `10⁻¹⁰–10⁻¹²` by step 5,000, dominating the 32-shell log-distance (`2.43` and `3.22`). Restricted to the nonlinearly active interior (`shells 1–21`), dynamic Smagorinsky has the closest long-horizon spectrum (`0.2902`), followed by CNN (`0.4165`), `cno_hp12` (`0.5092`), `cnn_hp12` (`0.5121`), bare (`0.6178`) and unfiltered CNO (`0.8869`).

## Implications for architecture and training

- **Enforce conservation and spectral support by construction:** projecting any closure tendency to zero mean (`k = 0`) and high-pass shells (`k > k_cut`, or training with a scale-separated/spectral loss on low shells) eliminates the CNO's large-scale deficit and long-horizon runaway without losing its small-scale advantage.
- **Train on stationary as well as transient windows:** the drop in shared-state high-shell correlation from `0.92` (`t = 0.5–1`) to `0.24` (`t = 9–10`) shows that even with `hp12`, both frozen checkpoints lose one-step accuracy once the flow leaves its training spin-up regime. Retraining on longer, statistically stationary trajectories (with `hp0`/spectral constraints) is the natural next step before evaluating the sealed forced test seeds (`31008–31031`).

## Reproduction

```sh
uv run python scripts/generate_failure_diagnosis_figures.py \
  --run500 outputs/2026-12-22-forced-large-scale-diagnosis/20261222T185500Z-939f \
  --runlong outputs/2026-12-22-forced-large-scale-diagnosis/20261223T101726Z-3a76
```
