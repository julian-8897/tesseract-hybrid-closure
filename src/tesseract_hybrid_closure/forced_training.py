"""Matched fine-tuning experiment on forced 2D turbulence."""

import argparse
import io
import json
import os
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import optax

from .baselines import smagorinsky_rollout
from .configs import DNSConfig, SolverConfig
from .constants import LEARNING_RATE, UNROLL_CURRICULUM
from .final_eval import load_candidate_params_with_digest
from .forced_flow import (
    ForcedVorticityStepper,
    KolmogorovForcing,
    forced_reference_generator,
)
from .forced_pilot import (
    CHECKPOINT_DIGEST,
    PILOT_STEPS,
    PILOT_WINDOW_START,
    score_trajectory,
)
from .losses import closure_rollout, vorticity_mse

TRAIN_SEEDS = tuple(range(700, 764))
HELD_OUT_SEEDS = tuple(range(10008, 10016))
TRAIN_START_STEP = 250
UNROLL = UNROLL_CURRICULUM[-1]
SPECTRAL_WEIGHT = 0.01
SPECTRAL_SHELLS = tuple(range(22, 33))
SPECTRAL_EPSILON = 1e-12
TRAIN_FORCING = KolmogorovForcing()
HELD_OUT_FORCING = KolmogorovForcing(amplitude=1.5)
MATCHED = "matched_cnn"
CANDIDATE = "spectral_cnn"
SMAGORINSKY = "dynamic_smagorinsky"


def shell_masks(size: int) -> jax.Array:
    modes = np.fft.fftfreq(size) * size
    shell = np.rint(np.hypot(modes[:, None], modes[None, :]))
    return jnp.asarray(shell.reshape(-1, 1) == SPECTRAL_SHELLS, dtype=jnp.float32)


def high_shell_enstrophy(trajectory: jax.Array, masks: jax.Array) -> jax.Array:
    coeffs = jnp.fft.fft2(trajectory, axes=(-2, -1)) / trajectory.shape[-1] ** 2
    power = 0.5 * (coeffs.real**2 + coeffs.imag**2)
    return power.reshape(*power.shape[:-2], -1) @ masks


def spectral_loss(
    prediction: jax.Array, target: jax.Array, masks: jax.Array
) -> jax.Array:
    predicted_z = high_shell_enstrophy(prediction, masks)
    target_z = high_shell_enstrophy(target, masks)
    error = jnp.log(predicted_z + SPECTRAL_EPSILON) - jnp.log(
        target_z + SPECTRAL_EPSILON
    )
    return jnp.mean(error**2)


def train_pair(
    initial_params: jax.Array, coarse_config: SolverConfig, dns_config: DNSConfig
) -> tuple[dict, list[dict]]:
    """Fine-tune both arms against each DNS window before advancing the seed."""
    stepper = ForcedVorticityStepper(coarse_config, TRAIN_FORCING)
    generate = forced_reference_generator(
        dns_config, TRAIN_FORCING, TRAIN_START_STEP + UNROLL, split="train"
    )
    masks = shell_masks(coarse_config.num_points)
    optimiser = optax.adam(LEARNING_RATE)

    def make_update(spectral_weight: float):
        @jax.jit
        def update(params, state, initial, target):
            def objective(candidate):
                prediction = closure_rollout(stepper, candidate, initial, UNROLL)
                mse = vorticity_mse(prediction, target)
                if spectral_weight:
                    penalty = spectral_loss(prediction, target, masks)
                    return mse + spectral_weight * penalty, mse
                return mse, mse

            (loss, mse), gradient = jax.value_and_grad(objective, has_aux=True)(params)
            increment, next_state = optimiser.update(gradient, state, params)
            next_params = optax.apply_updates(params, increment)
            finite = jnp.all(jnp.isfinite(gradient)) & jnp.all(
                jnp.isfinite(next_params)
            )
            return next_params, next_state, loss, mse, finite

        return update

    updates = {MATCHED: make_update(0.0), CANDIDATE: make_update(SPECTRAL_WEIGHT)}
    params = dict.fromkeys(updates, initial_params)
    states = {name: optimiser.init(initial_params) for name in updates}
    history = []
    for index, seed in enumerate(TRAIN_SEEDS, 1):
        reference = generate(seed)
        initial = reference.targets[TRAIN_START_STEP - 1]
        target = reference.targets[TRAIN_START_STEP:]
        row = {"seed": seed}
        for name, update in updates.items():
            params[name], states[name], loss, mse, finite = update(
                params[name], states[name], initial, target
            )
            if not bool(finite) or not bool(jnp.isfinite(loss) & jnp.isfinite(mse)):
                raise FloatingPointError(
                    f"nonfinite {name} training update on seed {seed}"
                )
            row[name] = {"loss": float(loss), "mse": float(mse)}
        history.append(row)
        if index == 1 or index % 8 == 0:
            print(
                f"Update {index}/{len(TRAIN_SEEDS)} · seed {seed} · "
                f"matched MSE {row[MATCHED]['mse']:.6f} · "
                f"spectral MSE {row[CANDIDATE]['mse']:.6f}",
                flush=True,
            )
    return params, history


def evaluate_pair(
    params: dict, coarse_config: SolverConfig, dns_config: DNSConfig
) -> tuple[list[dict], dict]:
    """Score each arm and the classical baseline on the same held-out flow."""
    stepper = ForcedVorticityStepper(coarse_config, HELD_OUT_FORCING)
    generate = forced_reference_generator(
        dns_config, HELD_OUT_FORCING, PILOT_STEPS, split="validation"
    )
    run_cnn = jax.jit(lambda p, state: closure_rollout(stepper, p, state, PILOT_STEPS))
    run_smagorinsky = jax.jit(
        lambda state: smagorinsky_rollout(stepper, state, PILOT_STEPS, dynamic=True)
    )
    rows = []
    for seed in HELD_OUT_SEEDS:
        started = perf_counter()
        reference = generate(seed)
        target = np.asarray(reference.targets)
        if not np.isfinite(target).all():
            raise FloatingPointError(f"nonfinite held-out DNS reference on seed {seed}")
        scores = {
            name: score_trajectory(
                np.asarray(run_cnn(p, reference.initial_coarse)), target
            )
            for name, p in params.items()
        }
        scores[SMAGORINSKY] = score_trajectory(
            np.asarray(run_smagorinsky(reference.initial_coarse)), target
        )
        rows.append({"seed": seed, "methods": scores})
        print(
            f"Scored held-out seed {seed} in {perf_counter() - started:.2f} s",
            flush=True,
        )

    methods = (MATCHED, CANDIDATE, SMAGORINSKY)
    metrics = {"seed_count": len(rows)}
    for name in methods:
        scores = [row["methods"][name] for row in rows]
        metrics[f"{name}_finite_count"] = sum(score["finite"] for score in scores)
        if all(score["finite"] for score in scores):
            for key in ("mse_30", "late_enstrophy_log_distance"):
                metrics[f"{name}_median_{key}"] = median(score[key] for score in scores)
    all_finite = all(metrics[f"{name}_finite_count"] == len(rows) for name in methods)
    distance = "median_late_enstrophy_log_distance"
    metrics["passed"] = (
        all_finite
        and all(
            metrics[f"{CANDIDATE}_{distance}"] <= 0.9 * metrics[f"{ref}_{distance}"]
            for ref in (MATCHED, SMAGORINSKY)
        )
        and metrics[f"{CANDIDATE}_median_mse_30"]
        <= 1.05 * metrics[f"{MATCHED}_median_mse_30"]
    )
    return rows, metrics


def write_json(path: Path, payload: dict) -> None:
    with path.open("x") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write("\n")


def run_matched_test(checkpoint: Path, output: Path) -> None:
    metadata, initial, source_digest = load_candidate_params_with_digest(
        checkpoint, expected_sha256=CHECKPOINT_DIGEST
    )
    coarse_config = SolverConfig(**metadata["solver_config"])
    dns_config = DNSConfig(**metadata["dns_config"])
    config = {
        "source_checkpoint_sha256": source_digest,
        "solver_config": asdict(coarse_config),
        "dns_config": asdict(dns_config),
        "train_forcing": asdict(TRAIN_FORCING),
        "training_start_step": TRAIN_START_STEP,
        "training_unroll": UNROLL,
        "learning_rate": LEARNING_RATE,
        "spectral_weight": SPECTRAL_WEIGHT,
        "spectral_shells": SPECTRAL_SHELLS,
        "spectral_epsilon": SPECTRAL_EPSILON,
    }
    params, history = train_pair(initial, coarse_config, dns_config)

    # Freeze and digest both trained arms before generating any held-out reference.
    digests = {}
    for name, trained in params.items():
        destination = output / f"{name}.npz"
        with destination.open("xb") as stream:
            np.savez(stream, params_flat=np.asarray(trained))
        payload = destination.read_bytes()
        digests[name] = sha256(payload).hexdigest()
        with np.load(io.BytesIO(payload), allow_pickle=False) as saved:
            params[name] = jnp.asarray(saved["params_flat"])
    write_json(
        output / "training.json",
        {**config, "checkpoints_sha256": digests, "per_update": history},
    )
    print("Training checkpoints frozen. Starting held-out evaluation.", flush=True)
    rows, metrics = evaluate_pair(params, coarse_config, dns_config)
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
    print(json.dumps(metrics, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    args = parser.parse_args()
    run_matched_test(args.checkpoint, Path(os.environ["EXP_OUT"]))


if __name__ == "__main__":
    main()
