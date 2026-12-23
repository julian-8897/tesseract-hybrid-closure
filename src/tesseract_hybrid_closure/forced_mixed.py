"""Train fresh high-pass CNN and CNO closures on alternating forced DNS windows."""

import argparse
import os
from collections.abc import Callable
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import torch

from .closure import Closure, apply_closure, initial_parameters, make_torch_closure
from .constants import CLOSURE_SEED, LEARNING_RATE, UNROLL_CURRICULUM
from .conv_operator import ConvolutionalTendencyOperator
from .forced_diagnostics import high_pass_tendency, read_diagnostic_plan
from .forced_flow import forced_reference_generator
from .forced_operator_test import (
    DNS_CONFIG,
    FIRST_TRAIN_SEED,
    SOLVER_CONFIG,
    STAGE_UPDATES,
    TRAIN_FORCING,
    train_pair,
)
from .forced_training import write_json

HIGH_PASS_CUTOFF = 12
TRAIN_START_STEPS = (250, 4500)
TRAIN_DNS_SUBSTEPS = 2
TRAIN_DNS_CONFIG = replace(DNS_CONFIG, dt=SOLVER_CONFIG.dt / TRAIN_DNS_SUBSTEPS)
TRAIN_SEEDS = range(FIRST_TRAIN_SEED, FIRST_TRAIN_SEED + sum(STAGE_UPDATES))


def projected_closure(closure: Closure) -> Closure:
    def apply(params: jax.Array, omega: jax.Array) -> jax.Array:
        return high_pass_tendency(closure(params, omega), HIGH_PASS_CUTOFF)

    return apply


def mixed_training_windows(max_unroll: int) -> Callable[[int], jax.Array]:
    """Return the state at the scheduled step followed by max_unroll targets."""
    generators = tuple(
        forced_reference_generator(
            TRAIN_DNS_CONFIG,
            TRAIN_FORCING,
            start + max_unroll,
            split="train",
            substeps=TRAIN_DNS_SUBSTEPS,
        )
        for start in TRAIN_START_STEPS
    )

    def window(seed: int) -> jax.Array:
        if seed not in TRAIN_SEEDS:
            raise ValueError(f"seed {seed} is outside the mixed training schedule")
        parity = seed % 2
        start = TRAIN_START_STEPS[parity]
        return generators[parity](seed).targets[start - 1 :]

    return window


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="run one paired update and write only smoke.json",
    )
    parser.add_argument(
        "--validation-template",
        type=Path,
        default=Path("configs/forced-diagnostics.json"),
    )
    args = parser.parse_args()
    output = Path(os.environ["EXP_OUT"])
    artifacts = (
        ("smoke.json",)
        if args.smoke
        else ("cnn.npz", "cno.npz", "training.json", "metrics.json", "validation.json")
    )
    for filename in artifacts:
        if (output / filename).exists():
            raise FileExistsError(output / filename)
    if not args.smoke:
        validation, _, _ = read_diagnostic_plan(args.validation_template)

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(CLOSURE_SEED)
        model = ConvolutionalTendencyOperator().eval()
    params = {
        "cnn": jnp.asarray(initial_parameters()),
        "cno": jnp.asarray(initial_parameters(model)),
    }
    initial_params = params.copy()
    closures = {
        "cnn": projected_closure(apply_closure),
        "cno": projected_closure(make_torch_closure(model)),
    }
    max_unroll = UNROLL_CURRICULUM[0] if args.smoke else max(UNROLL_CURRICULUM)
    history = train_pair(
        params,
        closures,
        window=mixed_training_windows(max_unroll),
        max_updates=1 if args.smoke else None,
    )
    for row in history:
        row["start_step"] = TRAIN_START_STEPS[row["seed"] % 2]

    metrics = {
        "update_count": len(history),
        "cnn_final_train_mse": history[-1]["cnn_mse"],
        "cno_final_train_mse": history[-1]["cno_mse"],
    }
    if args.smoke:
        changed = {
            name: bool(jnp.any(value != initial_params[name]))
            for name, value in params.items()
        }
        if not all(changed.values()):
            raise RuntimeError("the smoke update did not change both parameter vectors")
        write_json(
            output / "smoke.json",
            {
                "smoke": True,
                **metrics,
                "parameters_changed": changed,
                "per_update": history,
            },
        )
        return

    digests = {}
    for name, value in params.items():
        path = output / f"{name}.npz"
        with path.open("xb") as stream:
            np.savez(stream, params_flat=np.asarray(value))
        digests[name] = sha256(path.read_bytes()).hexdigest()
    write_json(
        output / "training.json",
        {
            "parameter_counts": {name: p.size for name, p in params.items()},
            "initialisation_seed": CLOSURE_SEED,
            "learning_rate": LEARNING_RATE,
            "train_forcing": asdict(TRAIN_FORCING),
            "solver_config": asdict(SOLVER_CONFIG),
            "dns_config": asdict(TRAIN_DNS_CONFIG),
            "dns_substeps": TRAIN_DNS_SUBSTEPS,
            "high_pass_cutoff": HIGH_PASS_CUTOFF,
            "start_step_by_seed_parity": {
                "even": TRAIN_START_STEPS[0],
                "odd": TRAIN_START_STEPS[1],
            },
            "unroll_curriculum": UNROLL_CURRICULUM,
            "stage_updates": STAGE_UPDATES,
            "checkpoints_sha256": digests,
            "per_update": history,
        },
    )
    validation["checkpoints_sha256"] = digests
    write_json(output / "validation.json", validation)
    write_json(output / "metrics.json", metrics)
    print(metrics, flush=True)


if __name__ == "__main__":
    main()
