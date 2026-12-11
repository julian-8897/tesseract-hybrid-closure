"""Measure frozen-checkpoint transfer to a continuously forced flow."""

import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path
from statistics import median
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np

from .baselines import smagorinsky_rollout
from .closure import Closure, apply_closure
from .configs import DNSConfig, SolverConfig
from .data import ReferenceTrajectory
from .final_eval import load_candidate_params_with_digest
from .forced_flow import (
    ForcedVorticityStepper,
    KolmogorovForcing,
    forced_reference_generator,
)
from .losses import closure_rollout, no_closure_rollout
from .spectra import coarse_grid_max_wavenumber, radial_spectra, spectral_distance

PILOT_SEEDS = (10000, 10001, 10002, 10003)
PILOT_STEPS = 500
PILOT_WINDOW_START = 251
CHECKPOINT_DIGEST = "8ed5b36fac902e61fcd3a1749f727f6928c93f3b7303e5781f5f66ce86c2e9b7"


def enstrophy_by_shell(states: np.ndarray) -> np.ndarray:
    """Return all shells, including the mean mode for transfer diagnostics."""
    return radial_spectra(states).enstrophy[:, 0, :]


def score_trajectory(prediction: np.ndarray, target: np.ndarray) -> dict:
    """Measure short-horizon MSE and late-window spectrum mismatch."""
    finite_steps = np.isfinite(prediction).all(axis=(1, 2, 3))
    bad_steps = np.flatnonzero(~finite_steps)
    if bad_steps.size:
        return {"finite": False, "first_nonfinite_step": int(bad_steps[0]) + 1}

    shells = slice(1, coarse_grid_max_wavenumber() + 1)
    start = PILOT_WINDOW_START - 1
    spectrum = enstrophy_by_shell(prediction[start:]).mean(axis=0)
    reference = enstrophy_by_shell(target[start:]).mean(axis=0)
    return {
        "finite": True,
        "mse_30": float(np.mean((prediction[:30] - target[:30]) ** 2)),
        "late_enstrophy_log_distance": spectral_distance(
            spectrum[shells], reference[shells]
        ),
        "late_enstrophy_spectrum": spectrum.tolist(),
        "max_abs_mean_vorticity": float(
            np.max(np.abs(prediction.mean(axis=(1, 2, 3))))
        ),
    }


def shared_state_transfer(
    stepper: ForcedVorticityStepper,
    params: jax.Array,
    reference: ReferenceTrajectory,
    *,
    closure: Closure = apply_closure,
) -> dict:
    """Compare enstrophy increments from the same forced base state."""
    indices = np.arange(PILOT_WINDOW_START - 1, PILOT_STEPS, 10)
    preceding = jnp.concatenate(
        (reference.initial_coarse[None], reference.targets[:-1])
    )

    def correct(state: jax.Array) -> tuple[jax.Array, jax.Array]:
        base = stepper(state)
        return base, base + stepper.config.dt * closure(params, base)

    base, prediction = jax.lax.map(correct, preceding[indices])
    base_z = enstrophy_by_shell(np.asarray(base))
    target_z = enstrophy_by_shell(np.asarray(reference.targets[indices]))
    prediction_z = enstrophy_by_shell(np.asarray(prediction))
    dt = stepper.config.dt
    return {
        "steps": (indices + 1).tolist(),
        "reference_mean_rate": ((target_z - base_z).mean(axis=0) / dt).tolist(),
        "cnn_mean_rate": ((prediction_z - base_z).mean(axis=0) / dt).tolist(),
        "cnn_minus_reference_mean_rate": (
            (prediction_z - target_z).mean(axis=0) / dt
        ).tolist(),
    }


def run_pilot(checkpoint: Path, seeds: tuple[int, ...], output: Path) -> None:
    metadata, params, digest = load_candidate_params_with_digest(
        checkpoint, expected_sha256=CHECKPOINT_DIGEST
    )
    coarse_config = SolverConfig(**metadata["solver_config"])
    dns_config = DNSConfig(**metadata["dns_config"])
    forcing = KolmogorovForcing()
    stepper = ForcedVorticityStepper(coarse_config, forcing)
    generate = forced_reference_generator(
        dns_config, forcing, PILOT_STEPS, split="validation"
    )
    rollout = {
        "frozen_cnn": jax.jit(
            lambda state: closure_rollout(stepper, params, state, PILOT_STEPS)
        ),
        "no_closure": jax.jit(
            lambda state: no_closure_rollout(stepper, state, PILOT_STEPS)
        ),
        "dynamic_smagorinsky": jax.jit(
            lambda state: smagorinsky_rollout(stepper, state, PILOT_STEPS, dynamic=True)
        ),
    }
    rows = []
    for seed in seeds:
        started = perf_counter()
        reference = generate(seed)
        target = np.asarray(reference.targets)
        if not np.isfinite(target).all():
            raise FloatingPointError(f"nonfinite DNS reference for seed {seed}")
        scores = {
            name: score_trajectory(np.asarray(run(reference.initial_coarse)), target)
            for name, run in rollout.items()
        }
        transfer = (
            shared_state_transfer(stepper, params, reference)
            if scores["frozen_cnn"]["finite"]
            else None
        )
        row = {
            "seed": seed,
            "methods": scores,
            "reference_late_enstrophy_spectrum": enstrophy_by_shell(
                target[PILOT_WINDOW_START - 1 :]
            )
            .mean(axis=0)
            .tolist(),
            "shared_state_enstrophy_transfer": transfer,
            "wall_seconds": perf_counter() - started,
        }
        rows.append(row)
        print(f"Completed seed {seed} in {row['wall_seconds']:.2f} s", flush=True)

    report = {
        "checkpoint_sha256": digest,
        "forcing": asdict(forcing),
        "coarse_config": asdict(coarse_config),
        "dns_config": asdict(dns_config),
        "num_steps": PILOT_STEPS,
        "late_window_start_step": PILOT_WINDOW_START,
        "per_seed": rows,
    }
    metrics = {"seed_count": len(seeds)}
    for method in rollout:
        scores = [row["methods"][method] for row in rows]
        metrics[f"{method}_finite_count"] = sum(score["finite"] for score in scores)
        if all(score["finite"] for score in scores):
            for key in ("mse_30", "late_enstrophy_log_distance"):
                metrics[f"{method}_median_{key}"] = median(
                    score[key] for score in scores
                )
    for filename, data in (("pilot.json", report), ("metrics.json", metrics)):
        with (output / filename).open("x") as stream:
            json.dump(data, stream, indent=2, allow_nan=False)
            stream.write("\n")
    print(json.dumps(metrics, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--timing-only", action="store_true")
    args = parser.parse_args()
    seeds = PILOT_SEEDS[:1] if args.timing_only else PILOT_SEEDS
    run_pilot(args.checkpoint, seeds, Path(os.environ["EXP_OUT"]))


if __name__ == "__main__":
    main()
