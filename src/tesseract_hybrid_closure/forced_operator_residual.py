"""Targeted Fourier closure with a DNS-fitted linear spectral correction."""

import argparse
import io
import json
import os
from collections.abc import Callable
from dataclasses import asdict
from functools import partial
from hashlib import sha256
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import torch

from .closure import Closure, apply_closure, initial_parameters, make_torch_closure
from .constants import CLOSURE_SEED, UNROLL_CURRICULUM
from .forced_flow import (
    ForcedVorticityStepper,
    KolmogorovForcing,
    forced_reference_generator,
)
from .forced_operator_test import (
    DNS_CONFIG,
    FIRST_TRAIN_SEED,
    SOLVER_CONFIG,
    STAGE_UPDATES,
    TRAIN_FORCING,
    evaluate_pair,
    train_pair,
)
from .forced_pilot import PILOT_STEPS, PILOT_WINDOW_START
from .forced_training import TRAIN_START_STEP, write_json
from .fourier_closure import FourierTendencyOperator

HELD_OUT_FORCING = KolmogorovForcing(amplitude=1.75)
HELD_OUT_SEEDS = tuple(range(10024, 10032))
RESIDUAL_START_SHELL = 16
RELATIVE_RIDGE = 1e-10


def training_windows() -> jax.Array:
    """Cache the same 31-state windows for the fit and backpropagation."""
    generate = forced_reference_generator(
        DNS_CONFIG,
        TRAIN_FORCING,
        TRAIN_START_STEP + max(UNROLL_CURRICULUM),
        split="train",
    )
    windows = []
    for offset in range(sum(STAGE_UPDATES)):
        reference = generate(FIRST_TRAIN_SEED + offset)
        windows.append(np.asarray(reference.targets[TRAIN_START_STEP - 1 :]))
        if (offset + 1) % 32 == 0:
            print(f"Prepared {offset + 1}/{sum(STAGE_UPDATES)} DNS windows", flush=True)
    return jnp.asarray(np.stack(windows))


def fit_gain(windows: jax.Array, stepper: ForcedVorticityStepper) -> jax.Array:
    """Regress the one-step DNS residual on each complex base-state mode."""

    def statistics(window):
        base = jax.vmap(stepper)(window[:-1])
        base_hat = jnp.fft.rfft2(base)
        correction_hat = jnp.fft.rfft2((window[1:] - base) / stepper.config.dt)
        return jnp.sum((base_hat.conj() * correction_hat).real, axis=(0, 1)), jnp.sum(
            jnp.abs(base_hat) ** 2, axis=(0, 1)
        )

    @jax.jit
    def accumulate():
        zeros = jnp.zeros((windows.shape[-1], windows.shape[-1] // 2 + 1), jnp.float32)

        def update(sums, window):
            cross, energy = statistics(window)
            return (sums[0] + cross, sums[1] + energy), None

        (cross, energy), _ = jax.lax.scan(update, (zeros, zeros), windows)
        gain = cross / (energy + RELATIVE_RIDGE * jnp.max(energy))
        return gain.at[0, 0].set(0.0)

    gain = accumulate()
    if not bool(jnp.all(jnp.isfinite(gain))):
        raise FloatingPointError("the linear spectral fit is nonfinite")
    return gain


def linear_correction(gain: jax.Array, omega: jax.Array) -> jax.Array:
    return jnp.fft.irfft2(gain * jnp.fft.rfft2(omega), s=omega.shape[-2:])


def add_high_shell_residual(
    closure: Closure, base: Callable[[jax.Array], jax.Array], size: int
) -> Closure:
    kx, ky = jnp.fft.fftfreq(size) * size, jnp.fft.rfftfreq(size) * size
    high_mask = jnp.rint(jnp.hypot(kx[:, None], ky[None, :])) >= RESIDUAL_START_SHELL

    def residual(params: jax.Array, omega: jax.Array) -> jax.Array:
        learned_hat = jnp.fft.rfft2(closure(params, omega)) * high_mask
        return base(omega) + jnp.fft.irfft2(learned_hat, s=omega.shape[-2:])

    return residual


def build_residual(closure: Closure, gain: jax.Array) -> Closure:
    return add_high_shell_residual(
        closure, partial(linear_correction, gain), gain.shape[0]
    )


def load_frozen(path: Path, expected: str | None = None) -> tuple[jax.Array, str]:
    payload = path.read_bytes()
    digest = sha256(payload).hexdigest()
    if expected is not None and expected != digest:
        raise ValueError(f"Frozen checkpoint hash mismatch: {path}")
    with np.load(io.BytesIO(payload), allow_pickle=False) as save:
        return jnp.asarray(save["params_flat"]), digest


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

    windows = training_windows()
    gain = fit_gain(windows, ForcedVorticityStepper(SOLVER_CONFIG, TRAIN_FORCING))
    print(
        f"Fitted linear gain range [{float(gain.min()):.4g}, {float(gain.max()):.4g}]",
        flush=True,
    )
    operator = make_torch_closure(model)
    params = {"fno": jnp.asarray(initial_parameters(model))}
    history = train_pair(
        params,
        {"fno": build_residual(operator, gain)},
        window=lambda seed: windows[seed - FIRST_TRAIN_SEED],
    )
    params.update(cnn=cnn, linear=gain)
    digests = {"cnn": cnn_digest}
    for name in ("fno", "linear"):
        path = output / f"{name}.npz"
        with path.open("xb") as stream:
            np.savez(stream, params_flat=np.asarray(params[name]))
        params[name], digests[name] = load_frozen(path)
    write_json(
        output / "training.json",
        {
            "matched_cnn_experiment": args.matched_run.name,
            "checkpoints_sha256": digests,
            "number_of_linear_fit_windows": int(windows.shape[0]),
            "residual_start_shell": RESIDUAL_START_SHELL,
            "relative_ridge": RELATIVE_RIDGE,
            "train_forcing": asdict(TRAIN_FORCING),
            "per_update": history,
        },
    )
    print(
        "Candidate, linear gain and matched CNN frozen. Starting held-out evaluation.",
        flush=True,
    )
    rows, metrics = evaluate_pair(
        params,
        {
            "cnn": apply_closure,
            "fno": build_residual(operator, params["linear"]),
            "linear": linear_correction,
        },
        output,
        forcing=HELD_OUT_FORCING,
        seeds=HELD_OUT_SEEDS,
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
