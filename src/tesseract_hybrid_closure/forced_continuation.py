"""Continue the epoch-three CNO with a single Adam restart and fixed probes."""

import argparse
import json
import os
from functools import cache
from hashlib import sha256
from pathlib import Path
from statistics import median

import jax
import jax.numpy as jnp
import numpy as np
import optax
import torch

from .checkpointing import (
    read_training_checkpoint_with_digest,
    save_training_checkpoint,
)
from .closure import initial_parameters, make_torch_closure
from .constants import CLOSURE_SEED, LEARNING_RATE
from .conv_operator import ConvolutionalTendencyOperator
from .forced_diagnostics import high_pass_tendency
from .forced_flow import ForcedVorticityStepper, forced_reference_generator
from .forced_mixed import (
    TRAIN_DNS_CONFIG,
    TRAIN_DNS_SUBSTEPS,
    TRAIN_SEEDS,
    TRAIN_START_STEPS,
    mixed_training_windows,
)
from .forced_operator_test import (
    HELD_OUT_SEEDS,
    SOLVER_CONFIG,
    TRAIN_FORCING,
    train_pair,
)
from .forced_training import write_json
from .losses import closure_rollout, vorticity_mse

HORIZONS = (30, 60, 120)
HALF = len(TRAIN_SEEDS) // 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    out = Path(os.environ["EXP_OUT"])
    plan = json.loads(args.config.read_text())
    digest = sha256(args.parent.read_bytes()).hexdigest()
    if (
        digest != plan["checkpoints_sha256"]["cno"]
        or tuple(plan["seeds"]) != HELD_OUT_SEEDS
    ):
        raise ValueError("Unexpected parent weights or validation seeds")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(CLOSURE_SEED)
        model = ConvolutionalTendencyOperator().eval()
    with np.load(args.parent) as archive:
        weights = archive["params_flat"]
    if (
        weights.shape != initial_parameters(model).shape
        or weights.dtype != np.float32
        or not np.isfinite(weights).all()
    ):
        raise ValueError("Invalid parent parameters")
    apply = make_torch_closure(model)

    def closure(p, x):
        return high_pass_tendency(apply(p, x), 0)

    stepper = ForcedVorticityStepper(SOLVER_CONFIG, TRAIN_FORCING)

    @jax.jit
    def measure(p, window):
        pred = closure_rollout(stepper, p, window[0], 120, closure=closure)
        return jnp.stack([vorticity_mse(pred[:k], window[1 : k + 1]) for k in HORIZONS])

    train = cache(mixed_training_windows(120))
    generate = forced_reference_generator(
        TRAIN_DNS_CONFIG,
        TRAIN_FORCING,
        max(TRAIN_START_STEPS) + 120,
        split="validation",
        substeps=TRAIN_DNS_SUBSTEPS,
    )

    @cache
    def validation(seed):
        start = TRAIN_START_STEPS[seed % 2]
        return generate(seed).targets[start - 1 : start + 120]

    params = {"cno": jnp.asarray(weights)}
    states = {"cno": optax.adam(LEARNING_RATE).init(params["cno"])}

    def advance(p, s, first, count):
        return train_pair(
            p,
            {"cno": closure},
            window=train,
            states=s,
            first_seed=first,
            epochs=(((120, count),),),
        )

    def probe(directory, completed):
        rows = []
        for split, seeds, window in (
            ("train", TRAIN_SEEDS[:8], train),
            ("validation", HELD_OUT_SEEDS, validation),
        ):
            for seed in seeds:
                losses = np.asarray(measure(params["cno"], window(seed)))
                if not np.isfinite(losses).all():
                    raise FloatingPointError(f"Nonfinite probe on seed {seed}")
                rows.append(
                    dict(
                        split=split,
                        seed=seed,
                        start=TRAIN_START_STEPS[seed % 2],
                        **{
                            f"mse_{k}": float(v)
                            for k, v in zip(HORIZONS, losses, strict=True)
                        },
                    )
                )
        scores = {}
        for k in HORIZONS:
            for split in ("train", "validation"):
                scores[f"{split}_{k}"] = median(
                    r[f"mse_{k}"] for r in rows if r["split"] == split
                )
            scores[f"gap_{k}"] = scores[f"validation_{k}"] - scores[f"train_{k}"]
        write_json(
            directory / "probe.json",
            dict(updates=completed, per_seed=rows, medians=scores),
        )
        print(completed, scores, flush=True)
        return scores

    def save(directory, completed):
        path = save_training_checkpoint(
            directory / "state.pkl",
            dict(
                params=np.asarray(params["cno"]),
                optimiser_state=jax.device_get(states["cno"]),
                updates_since_restart=completed,
                learning_rate=LEARNING_RATE,
                parent_sha256=digest,
                next_seed=TRAIN_SEEDS[completed % len(TRAIN_SEEDS)],
            ),
        )
        return sha256(path.read_bytes()).hexdigest()

    if args.smoke:
        advance(params, states, 800, 1)
        saved, _ = read_training_checkpoint_with_digest(
            out / "state.pkl", expected_sha256=save(out, 1)
        )
        restored = {"cno": jnp.asarray(saved["params"])}
        resumed = {"cno": jax.tree.map(jnp.asarray, saved["optimiser_state"])}
        advance(params, states, 801, 1)
        advance(restored, resumed, saved["next_seed"], 1)
        for a, b in zip(
            jax.tree.leaves((params, states)),
            jax.tree.leaves((restored, resumed)),
            strict=True,
        ):
            np.testing.assert_array_equal(a, b)
        write_json(out / "metrics.json", {"exact_restart": 1})
        return

    metrics = probe(out, 0)
    for half in range(14):
        rows = advance(params, states, TRAIN_SEEDS[half % 2 * HALF], HALF)
        completed = (half + 1) * HALF
        directory = out / f"update_{completed:04d}"
        directory.mkdir()
        state_hash = save(directory, completed)
        write_json(
            directory / "training.json", dict(state_sha256=state_hash, per_update=rows)
        )
        metrics = probe(directory, completed)
    path = out / "cno.npz"
    with path.open("xb") as f:
        np.savez(f, params_flat=np.asarray(params["cno"]))
    plan["checkpoints_sha256"]["cno"] = sha256(path.read_bytes()).hexdigest()
    write_json(out / "validation.json", plan)
    write_json(out / "metrics.json", dict(updates=completed, **metrics))


if __name__ == "__main__":
    main()
