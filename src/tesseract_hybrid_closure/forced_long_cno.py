"""Retrain the forced-flow CNO with progressively longer vorticity rollouts."""

import argparse
import os
from dataclasses import asdict
from functools import cache
from hashlib import sha256
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import torch

from .closure import initial_parameters, make_torch_closure
from .constants import CLOSURE_SEED, LEARNING_RATE, UNROLL_CURRICULUM
from .conv_operator import ConvolutionalTendencyOperator
from .forced_diagnostics import high_pass_tendency
from .forced_mixed import (
    TRAIN_DNS_CONFIG,
    TRAIN_DNS_SUBSTEPS,
    TRAIN_START_STEPS,
    mixed_training_windows,
)
from .forced_operator_test import (
    SOLVER_CONFIG,
    STAGE_UPDATES,
    TRAIN_FORCING,
    train_pair,
)
from .forced_training import write_json

HIGH_PASS_CUTOFF = 0
EPOCHS = (
    tuple(zip(UNROLL_CURRICULUM, STAGE_UPDATES, strict=True)),
    ((60, sum(STAGE_UPDATES)),),
    ((120, sum(STAGE_UPDATES)),),
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="run one real CNO update")
    args = parser.parse_args()
    epochs = (((1, 1),),) if args.smoke else EPOCHS
    output = Path(os.environ["EXP_OUT"])
    output.mkdir(parents=True, exist_ok=True)
    metrics_path = output / "metrics.json"
    for path in (
        metrics_path,
        *(output / f"epoch_{i}" for i in range(1, len(epochs) + 1)),
    ):
        if path.exists():
            raise FileExistsError(path)

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(CLOSURE_SEED)
        model = ConvolutionalTendencyOperator().eval()
    initial = jnp.asarray(initial_parameters(model))
    apply = make_torch_closure(model)

    def closure(params: jax.Array, omega: jax.Array) -> jax.Array:
        return high_pass_tendency(apply(params, omega), HIGH_PASS_CUTOFF)

    summaries = []

    def save_epoch(
        index: int, params: dict[str, jax.Array], history: list[dict]
    ) -> None:
        parameters = params["cno"]
        if args.smoke and not bool(jnp.any(parameters != initial)):
            raise RuntimeError("the smoke update did not change the CNO parameters")
        directory = output / f"epoch_{index}"
        directory.mkdir()
        path = directory / "cno.npz"
        with path.open("xb") as stream:
            np.savez(stream, params_flat=np.asarray(parameters))
        summary = {
            "epoch": index,
            "update_count": len(history),
            "cno_final_train_mse": history[-1]["cno_mse"],
            "checkpoints_sha256": {"cno": sha256(path.read_bytes()).hexdigest()},
        }
        summaries.append(summary)
        for row in history:
            row["start_step"] = TRAIN_START_STEPS[row["seed"] % 2]
        write_json(
            directory / "training.json",
            {
                **summary,
                "smoke": args.smoke,
                "parameter_counts": {"cno": parameters.size},
                "initialisation_seed": CLOSURE_SEED,
                "learning_rate": LEARNING_RATE,
                "optimiser": "Adam",
                "loss": "vorticity_mse",
                "train_forcing": asdict(TRAIN_FORCING),
                "solver_config": asdict(SOLVER_CONFIG),
                "dns_config": asdict(TRAIN_DNS_CONFIG),
                "dns_substeps": TRAIN_DNS_SUBSTEPS,
                "high_pass_cutoff": HIGH_PASS_CUTOFF,
                "stages": [
                    {"unroll": unroll, "updates": updates}
                    for unroll, updates in epochs[index - 1]
                ],
                "per_update": history,
            },
        )

    max_unroll = max(unroll for epoch in epochs for unroll, _ in epoch)
    history = train_pair(
        {"cno": initial},
        {"cno": closure},
        window=cache(mixed_training_windows(max_unroll)),
        epochs=epochs,
        on_epoch=save_epoch,
    )
    write_json(
        metrics_path,
        {
            "update_count": len(history),
            "cno_final_train_mse": history[-1]["cno_mse"],
            **{
                f"epoch_{row['epoch']}_cno_final_train_mse": row["cno_final_train_mse"]
                for row in summaries
            },
        },
    )


if __name__ == "__main__":
    main()
