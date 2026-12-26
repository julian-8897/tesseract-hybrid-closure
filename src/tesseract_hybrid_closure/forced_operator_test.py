"""Matched CNN/FNO comparison in the differentiable forced-flow solver."""

import argparse
import io
import os
from collections.abc import Callable
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import optax
import torch

from .closure import Closure, apply_closure, initial_parameters, make_torch_closure
from .configs import DNSConfig, SolverConfig
from .constants import CLOSURE_SEED, LEARNING_RATE, UNROLL_CURRICULUM
from .forced_flow import (
    ForcedVorticityStepper,
    KolmogorovForcing,
    forced_reference_generator,
)
from .forced_pilot import (
    PILOT_STEPS,
    PILOT_WINDOW_START,
    enstrophy_by_shell,
    score_trajectory,
    shared_state_transfer,
)
from .forced_training import TRAIN_START_STEP, write_json
from .fourier_closure import FourierTendencyOperator
from .losses import closure_rollout, vorticity_mse
from .spectra import error_decomposition

STAGE_UPDATES = (16, 32, 128)
FIRST_TRAIN_SEED = 800
HELD_OUT_SEEDS = tuple(range(10016, 10024))
TRAIN_FORCING = KolmogorovForcing()
HELD_OUT_FORCING = KolmogorovForcing(amplitude=1.25)
HIGH_SHELLS = slice(22, 33)
SOLVER_CONFIG = SolverConfig(dt=0.002)
DNS_CONFIG = DNSConfig(dt=0.002, vorticity_amplitude=20)


def train_pair(
    params: dict[str, jax.Array],
    closures: dict[str, Closure],
    *,
    window: Callable[[int], jax.Array] | None = None,
    max_updates: int | None = None,
    first_seed: int = FIRST_TRAIN_SEED,
    learning_rate: float = LEARNING_RATE,
    states: dict[str, optax.OptState] | None = None,
    epochs: tuple[tuple[tuple[int, int], ...], ...] = (
        tuple(zip(UNROLL_CURRICULUM, STAGE_UPDATES, strict=True)),
    ),
    on_epoch: Callable[[int, dict[str, jax.Array], list[dict]], None] | None = None,
) -> list[dict]:
    """Advance independent Adam states through epochs on identical DNS windows."""
    if max_updates is not None and max_updates < 1:
        raise ValueError("max_updates must be positive")
    stepper = ForcedVorticityStepper(SOLVER_CONFIG, TRAIN_FORCING)
    if window is None:
        generate = forced_reference_generator(
            DNS_CONFIG,
            TRAIN_FORCING,
            TRAIN_START_STEP + max(unroll for epoch in epochs for unroll, _ in epoch),
            split="train",
        )

        def window(seed: int) -> jax.Array:
            return generate(seed).targets[TRAIN_START_STEP - 1 :]

    optimiser = optax.adam(learning_rate)
    if states is None:
        states = {name: optimiser.init(value) for name, value in params.items()}

    def make_update(unroll: int, closure: Closure):
        @jax.jit
        def update(params, state, initial, target):
            def objective(candidate):
                prediction = closure_rollout(
                    stepper, candidate, initial, unroll, closure=closure
                )
                return vorticity_mse(prediction, target)

            loss, gradient = jax.value_and_grad(objective)(params)
            increment, next_state = optimiser.update(gradient, state, params)
            next_params = optax.apply_updates(params, increment)
            finite = jnp.isfinite(loss) & jnp.all(jnp.isfinite(gradient))
            finite &= jnp.all(jnp.isfinite(next_params))
            return next_params, next_state, loss, finite

        return update

    history = []
    for epoch_index, epoch in enumerate(epochs, start=1):
        epoch_start = len(history)
        for unroll, count in epoch:
            updates = {
                name: make_update(unroll, closure) for name, closure in closures.items()
            }
            for index in range(1, count + 1):
                seed = first_seed + len(history) - epoch_start
                states_window = window(seed)
                initial = states_window[0]
                target = states_window[1 : unroll + 1]
                row = {"seed": seed, "unroll": unroll}
                for name, update in updates.items():
                    params[name], states[name], loss, finite = update(
                        params[name], states[name], initial, target
                    )
                    if not bool(finite):
                        raise FloatingPointError(
                            f"Nonfinite {name} update on seed {seed}"
                        )
                    row[f"{name}_mse"] = float(loss)
                history.append(row)
                if index == 1 or index % 8 == 0:
                    losses = " · ".join(
                        f"{name} {row[f'{name}_mse']:.5f}" for name in updates
                    )
                    print(
                        f"Unroll {unroll}, update {index}/{count} · {losses}",
                        flush=True,
                    )
                if len(history) == max_updates:
                    return history
        if on_epoch is not None:
            on_epoch(epoch_index, params, history[epoch_start:])
    return history


def score_structure(prediction: np.ndarray, target: np.ndarray) -> dict:
    """Normalise phase-sensitive Fourier errors by DNS power in each shell."""
    start = PILOT_WINDOW_START - 1
    error = error_decomposition(prediction[start:], target[start:])
    amplitude = error.amplitude[:, 0].mean(axis=0)
    phase = error.phase[:, 0].mean(axis=0)
    power = 2 * enstrophy_by_shell(target[start:]).mean(axis=0)
    return {
        "amplitude_error_by_shell": amplitude.tolist(),
        "phase_error_by_shell": phase.tolist(),
        "target_power_by_shell": power.tolist(),
        "high_shell_nmse": float(
            (amplitude + phase)[HIGH_SHELLS].sum() / power[HIGH_SHELLS].sum()
        ),
    }


def evaluate_pair(
    params: dict[str, jax.Array],
    closures: dict[str, Closure],
    output: Path,
    *,
    forcing: KolmogorovForcing = HELD_OUT_FORCING,
    seeds: tuple[int, ...] = HELD_OUT_SEEDS,
    split: str = "validation",
    candidate: str = "fno",
) -> tuple[list[dict], dict]:
    stepper = ForcedVorticityStepper(SOLVER_CONFIG, forcing)
    generate = forced_reference_generator(DNS_CONFIG, forcing, PILOT_STEPS, split=split)

    def make_rollout(closure: Closure):
        return jax.jit(
            lambda p, x: closure_rollout(stepper, p, x, PILOT_STEPS, closure=closure)
        )

    rollouts = {name: make_rollout(closure) for name, closure in closures.items()}
    rows = []
    for seed in seeds:
        started = perf_counter()
        reference = generate(seed)
        target = np.asarray(reference.targets)
        if not np.isfinite(target).all():
            raise FloatingPointError(f"Nonfinite held-out reference on seed {seed}")
        fields = {
            name: np.asarray(run(params[name], reference.initial_coarse))
            for name, run in rollouts.items()
        }
        scores = {}
        for name, prediction in fields.items():
            score = score_trajectory(prediction, target)
            if score["finite"]:
                score.update(score_structure(prediction, target))
                score["shared_state_transfer"] = shared_state_transfer(
                    stepper, params[name], reference, closure=closures[name]
                )
            scores[name] = score
        if seed == seeds[0]:
            with (output / "snapshots.npz").open("xb") as stream:
                steps = np.array([30, 250, 500])
                snapshots = {name: field[steps - 1] for name, field in fields.items()}
                np.savez(
                    stream, seed=seed, steps=steps, dns=target[steps - 1], **snapshots
                )
        rows.append({"seed": seed, "methods": scores})
        print(f"Scored seed {seed} in {perf_counter() - started:.2f} s", flush=True)

    metrics = {"seed_count": len(rows), "passed": False}
    for name in closures:
        scores = [row["methods"][name] for row in rows]
        metrics[f"{name}_finite_count"] = sum(score["finite"] for score in scores)
        if all(score["finite"] for score in scores):
            for key in ("mse_30", "late_enstrophy_log_distance", "high_shell_nmse"):
                metrics[f"{name}_median_{key}"] = median(score[key] for score in scores)
    if all(metrics[f"{name}_finite_count"] == len(rows) for name in closures):
        wins = sum(
            row["methods"][candidate]["high_shell_nmse"]
            < row["methods"]["cnn"]["high_shell_nmse"]
            for row in rows
        )
        metrics[f"{candidate}_high_shell_wins"] = wins
        metrics["passed"] = (
            wins >= 6
            and metrics[f"{candidate}_median_high_shell_nmse"]
            <= 0.9 * metrics["cnn_median_high_shell_nmse"]
            and metrics[f"{candidate}_median_mse_30"]
            <= 1.05 * metrics["cnn_median_mse_30"]
        )
    return rows, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    output = Path(os.environ["EXP_OUT"])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(CLOSURE_SEED)
        model = FourierTendencyOperator().eval()
    params = {
        "cnn": jnp.asarray(initial_parameters()),
        "fno": jnp.asarray(initial_parameters(model)),
    }
    closures = {"cnn": apply_closure, "fno": make_torch_closure(model)}
    counts = {name: p.size for name, p in params.items()}
    print(f"Trainable parameters: {counts}", flush=True)
    history = train_pair(params, closures)

    digests = {}
    for name, value in params.items():
        path = output / f"{name}.npz"
        with path.open("xb") as stream:
            np.savez(stream, params_flat=np.asarray(value))
        payload = path.read_bytes()
        digests[name] = sha256(payload).hexdigest()
        with np.load(io.BytesIO(payload), allow_pickle=False) as checkpoint:
            params[name] = jnp.asarray(checkpoint["params_flat"])
    write_json(
        output / "training.json",
        {
            "parameter_counts": counts,
            "initialisation_seed": CLOSURE_SEED,
            "learning_rate": LEARNING_RATE,
            "train_forcing": asdict(TRAIN_FORCING),
            "solver_config": asdict(SOLVER_CONFIG),
            "dns_config": asdict(DNS_CONFIG),
            "checkpoints_sha256": digests,
            "per_update": history,
        },
    )
    print("Both checkpoints frozen. Starting held-out evaluation.", flush=True)
    rows, metrics = evaluate_pair(params, closures, output)
    write_json(
        output / "evaluation.json",
        {
            "checkpoints_sha256": digests,
            "held_out_forcing": asdict(HELD_OUT_FORCING),
            "num_steps": PILOT_STEPS,
            "late_window_start_step": PILOT_WINDOW_START,
            "per_seed": rows,
            "metrics": metrics,
        },
    )
    write_json(output / "metrics.json", metrics)
    print(metrics, flush=True)


if __name__ == "__main__":
    main()
