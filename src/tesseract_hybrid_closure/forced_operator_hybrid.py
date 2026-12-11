"""Test a high-shell Fourier residual on a frozen CNN closure."""

import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import torch
from torch.nn.utils import vector_to_parameters

from .closure import (
    ScalarTendencyCNN,
    apply_closure,
    initial_parameters,
    make_torch_closure,
)
from .constants import CLOSURE_SEED, LEARNING_RATE, UNROLL_CURRICULUM
from .forced_flow import (
    FRESH_FORCED_SEEDS,
    ForcedVorticityStepper,
    KolmogorovForcing,
    forced_reference_generator,
)
from .forced_operator_residual import (
    RESIDUAL_START_SHELL,
    add_high_shell_residual,
    load_frozen,
)
from .forced_operator_test import (
    DNS_CONFIG,
    FIRST_TRAIN_SEED,
    SOLVER_CONFIG,
    STAGE_UPDATES,
    TRAIN_FORCING,
    evaluate_pair,
)
from .forced_pilot import PILOT_STEPS, PILOT_WINDOW_START
from .forced_training import TRAIN_START_STEP, write_json
from .fourier_closure import FourierTendencyOperator
from .losses import closure_rollout, vorticity_mse

HELD_OUT_FORCING = KolmogorovForcing(amplitude=2.0)


def frozen_cnn(params: jax.Array):
    """Backpropagate through the fixed CNN to its input field only."""
    with torch.random.fork_rng(devices=[]):
        model = ScalarTendencyCNN().eval().requires_grad_(False)
    vector_to_parameters(torch.tensor(np.asarray(params)), model.parameters())

    def forward(omega):
        with torch.no_grad():
            return model(torch.from_numpy(np.array(omega, copy=True))[None])[0].numpy()

    def transpose(omega, cotangent):
        state = torch.from_numpy(np.array(omega, copy=True))[None].requires_grad_()
        vector = torch.from_numpy(np.array(cotangent, copy=True))[None]
        (gradient,) = torch.autograd.grad(model(state), state, vector)
        return gradient[0].detach().numpy()

    @jax.custom_vjp
    def apply(omega):
        return jax.pure_callback(
            forward,
            jax.ShapeDtypeStruct(omega.shape, jnp.float32),
            omega,
            vmap_method="sequential",
        )

    def apply_fwd(omega):
        return apply(omega), omega

    def apply_bwd(omega, cotangent):
        gradient = jax.pure_callback(
            transpose,
            jax.ShapeDtypeStruct(omega.shape, jnp.float32),
            omega,
            cotangent,
            vmap_method="sequential",
        )
        return (gradient,)

    apply.defvjp(apply_fwd, apply_bwd)
    return apply


def train_hybrid(params: jax.Array, closure) -> tuple[jax.Array, list[dict]]:
    """Fit the residual using both early and late windows at each update."""
    stepper = ForcedVorticityStepper(SOLVER_CONFIG, TRAIN_FORCING)
    generate = forced_reference_generator(
        DNS_CONFIG,
        TRAIN_FORCING,
        TRAIN_START_STEP + max(UNROLL_CURRICULUM),
        split="train",
    )
    optimiser = optax.adam(LEARNING_RATE)
    state = optimiser.init(params)

    def make_update(unroll):
        @jax.jit
        def update(weights, adam, initial, target):
            def objective(candidate):
                def window_loss(window):
                    start, truth = window
                    prediction = closure_rollout(
                        stepper, candidate, start, unroll, closure=closure
                    )
                    return vorticity_mse(prediction, truth)

                pair = jax.lax.map(window_loss, (initial, target))
                return jnp.mean(pair), pair

            (loss, pair), gradient = jax.value_and_grad(objective, has_aux=True)(
                weights
            )
            increment, next_state = optimiser.update(gradient, adam, weights)
            next_params = optax.apply_updates(weights, increment)
            finite = jnp.isfinite(loss) & jnp.all(jnp.isfinite(gradient))
            finite &= jnp.all(jnp.isfinite(next_params))
            return next_params, next_state, pair, finite

        return update

    history = []
    for unroll, count in zip(UNROLL_CURRICULUM, STAGE_UPDATES, strict=True):
        update = make_update(unroll)
        for index in range(1, count + 1):
            seed = FIRST_TRAIN_SEED + len(history)
            reference = generate(seed)
            initial = jnp.stack(
                (reference.initial_coarse, reference.targets[TRAIN_START_STEP - 1])
            )
            target = jnp.stack(
                (
                    reference.targets[:unroll],
                    reference.targets[TRAIN_START_STEP : TRAIN_START_STEP + unroll],
                )
            )
            params, state, pair, finite = update(params, state, initial, target)
            if not bool(finite):
                raise FloatingPointError(f"Nonfinite hybrid update on seed {seed}")
            early, late = map(float, pair)
            history.append(
                {"seed": seed, "unroll": unroll, "early_mse": early, "late_mse": late}
            )
            if index == 1 or index % 8 == 0:
                print(
                    f"Unroll {unroll}, update {index}/{count} · "
                    f"early MSE {early:.5f} · late MSE {late:.5f}",
                    flush=True,
                )
    return params, history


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
        model = FourierTendencyOperator().eval()
        torch.nn.init.zeros_(model.readout.weight)
        torch.nn.init.zeros_(model.readout.bias)
    base = frozen_cnn(cnn)
    residual = add_high_shell_residual(
        make_torch_closure(model), base, SOLVER_CONFIG.num_points
    )
    weights, history = train_hybrid(jnp.asarray(initial_parameters(model)), residual)

    path = output / "fno.npz"
    with path.open("xb") as stream:
        np.savez(stream, params_flat=np.asarray(weights))
    weights, fno_digest = load_frozen(path)
    digests = {"cnn": cnn_digest, "fno": fno_digest}
    write_json(
        output / "training.json",
        {
            "matched_cnn_experiment": args.matched_run.name,
            "checkpoints_sha256": digests,
            "residual_parameters": weights.size,
            "residual_start_shell": RESIDUAL_START_SHELL,
            "train_window_starts": [0, TRAIN_START_STEP],
            "train_forcing": asdict(TRAIN_FORCING),
            "per_update": history,
        },
    )
    print(
        "Matched CNN and FNO residual frozen. Starting held-out evaluation.", flush=True
    )
    rows, metrics = evaluate_pair(
        {"cnn": cnn, "fno": weights},
        {"cnn": apply_closure, "fno": residual},
        output,
        forcing=HELD_OUT_FORCING,
        seeds=tuple(FRESH_FORCED_SEEDS),
        split="forced-validation",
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
