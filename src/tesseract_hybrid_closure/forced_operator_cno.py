"""Train a periodic CNO against the frozen matched CNN in the forced flow."""

import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import torch

from .closure import apply_closure, initial_parameters, make_torch_closure
from .constants import CLOSURE_SEED, LEARNING_RATE
from .conv_operator import ConvolutionalTendencyOperator
from .forced_operator_residual import load_frozen
from .forced_operator_test import (
    DNS_CONFIG,
    HELD_OUT_FORCING,
    SOLVER_CONFIG,
    TRAIN_FORCING,
    evaluate_pair,
    train_pair,
)
from .forced_pilot import PILOT_STEPS, PILOT_WINDOW_START
from .forced_training import write_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matched-run", required=True, type=Path)
    args = parser.parse_args()
    output = Path(os.environ["EXP_OUT"])
    source = json.loads((args.matched_run / "training.json").read_text())
    cnn, cnn_digest = load_frozen(
        args.matched_run / "cnn.npz", source["checkpoints_sha256"]["cnn"]
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(CLOSURE_SEED)
        model = ConvolutionalTendencyOperator().eval()
    params = {"cno": jnp.asarray(initial_parameters(model))}
    print(f"Trainable CNO parameters: {params['cno'].size}", flush=True)
    history = train_pair(params, {"cno": make_torch_closure(model)})

    path = output / "cno.npz"
    with path.open("xb") as stream:
        np.savez(stream, params_flat=np.asarray(params["cno"]))
    cno, cno_digest = load_frozen(path)
    digests = {"cnn": cnn_digest, "cno": cno_digest}
    write_json(
        output / "training.json",
        {
            "matched_cnn_experiment": args.matched_run.name,
            "parameter_counts": {"cnn": int(cnn.size), "cno": int(cno.size)},
            "initialisation_seed": CLOSURE_SEED,
            "learning_rate": LEARNING_RATE,
            "train_forcing": asdict(TRAIN_FORCING),
            "solver_config": asdict(SOLVER_CONFIG),
            "dns_config": asdict(DNS_CONFIG),
            "checkpoints_sha256": digests,
            "per_update": history,
        },
    )
    print("Matched CNN and CNO frozen. Starting held-out evaluation.", flush=True)
    rows, metrics = evaluate_pair(
        {"cnn": cnn, "cno": cno},
        {"cnn": apply_closure, "cno": make_torch_closure(model)},
        output,
        candidate="cno",
    )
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
