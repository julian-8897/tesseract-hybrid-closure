# Learning a closure for 2D turbulence

A coarse Navier–Stokes solver misses small vortices that influence the larger flow. Can a neural network learn their effect from the errors that accumulate over a simulation?

**Training through the solver reduced 500-step vorticity error by 71.7%** against the solver alone and **15.7%** against the same CNN trained on individual corrections. The comparison covers 32 held-out trajectories of decaying turbulence.

[Interactive walkthrough](https://julian-8897.github.io/tesseract-hybrid-closure/) · [Four-page report](docs/TECHNICAL_WRITEUP.pdf) · [Reproduction guide](REPRODUCING.md)

![Filtered reference, hybrid and coarse solver evolving over 500 steps, with a map of local error reduction](docs/figures/hero_hybrid_rollout.gif)

*One test trajectory (seed 20000). Blue marks where the hybrid is closer to the reference, orange where the solver alone is closer.*

## How the correction works

A JAX/Exponax solver advances vorticity on a 64 × 64 grid. A periodic PyTorch CNN reads the new field and predicts a correction to its rate of change. The corrected field becomes the next solver input. Training compares up to 30 consecutive steps with a filtered 256 × 256 direct numerical simulation (DNS).

The benchmark ran in process. A [separate Docker demonstration](REPRODUCING.md#evidence-through-the-served-images) serves the solver and CNN as independent Tesseracts and propagates gradients through both services to all 822,977 CNN parameters.

## Does the correction hold up beyond training?

![Mean 500-step vorticity MSE ranges from 1.1468 for the rollout-trained CNN to 4.0516 for the solver alone](docs/figures/rollout-benchmark.png)

The rollout-trained CNN beat the offline CNN on **32 of 32** test trajectories at each measured horizon, from 30 to 500 steps. The [locked protocol](REPRODUCING.md#locked-evaluation) fixed the checkpoint using validation data before testing. [Per-seed results](docs/results/final-metrics.json)

## Can a model get the spectrum right and the forecast wrong?

In continuously forced flow, a convolutional neural operator (CNO) reduced small-scale error by [43.4% on eight new test seeds](docs/results/forced-closure-cno-confirm-evaluation.json) relative to a CNN. In a separate [13-setting validation sweep](docs/FORCED_GENERALISATION.md), it lost every large-scale comparison. [Filtering its low-frequency corrections](docs/FORCED_FAILURE_DIAGNOSIS.md) gave a stronger short-forecast baseline.

Adding a Fourier neural operator (FNO) to a retrained CNO improved the long-run distribution of enstrophy across scales. It also increased large-scale phase error. Preserving the CNO’s phase in shells 1–12 improved short forecasts in all 24 paired comparisons against the FNO, at the cost of a 25.5% increase in median spectrum distance.

![Phase preservation lowers short forecast error in all three cases but raises long-run spectrum distance relative to the unrestricted FNO](docs/figures/phase-tradeoff.png)

**The [final comparison](docs/FORCED_PHASE.md) failed the joint criterion.** Nominal and half-amplitude errors exceeded the filtered baseline by 12.1% and 41.6%, above the 5% allowance. These exploratory comparisons reuse eight validation seeds across three cases. Transfer to 3D flows remains untested.

## Run locally

With Python 3.13 and [uv](https://docs.astral.sh/uv/), run the tests and gradient checks without Docker.

```sh
uv sync --locked
make verify
```

[Replay the final comparison](docs/FORCED_PHASE.md#evidence-and-replay) from tracked spectra without weights, or [download the benchmark checkpoint](https://github.com/julian-8897/tesseract-hybrid-closure/releases/tag/submission-2026-08-31) for a [validation rollout](REPRODUCING.md#quickstart).

Originally built for Track 3 of the Tesseract Hackathon 2026. [Apache 2.0](LICENSE) · [Notice](NOTICE) · [Attribution](ATTRIBUTION.md)
