"""Calibrate a frozen epoch 10 CNO in Fourier space on the training split."""

import argparse
import os
from hashlib import sha256
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import torch

from .checkpointing import save_training_checkpoint
from .closure import initial_parameters, make_torch_closure
from .constants import CLOSURE_SEED, COARSE_NUM_POINTS
from .forced_operator_residual import load_frozen
from .forced_operator_test import train_pair
from .forced_training import write_json
from .fourier_closure import FourierTendencyOperator
from .generalisation import load_models

ADAPTERS = ("static", "adaptive", "residual")
LR = 0.001
N = COARSE_NUM_POINTS
K = N // 2
FREQ = np.fft.fftfreq(N) * N
SHELL = np.rint(np.hypot(FREQ[:, None], np.fft.rfftfreq(N)[None, :] * N)).astype(
    np.int32
)
# Index zero is shared by DC and the untouched corners for the adapter only.
INDEX = np.where(SHELL <= K, SHELL, 0)


def adaptive_offsets(p, omega):
    # Parseval power of the full real field, summed over each radial shell.
    spectrum = jnp.fft.rfft2(omega[0], norm="forward")
    power = jnp.abs(spectrum) ** 2 * jnp.asarray([1] + [2] * (K - 1) + [1])
    sums = jnp.bincount(jnp.asarray(INDEX).ravel(), weights=power.ravel(), length=K + 1)
    w1, b1, w2, b2 = jnp.split(p, [512, 528, 1040])
    hidden = jax.nn.gelu(
        w1.reshape(16, K) @ jnp.log1p(sums[1:]) + b1, approximate=False
    )
    return w2.reshape(K, 16) @ hidden + b2


def phase_locked_residual(parent_hat, delta, dt):
    """Return the residual tendency that keeps the parent next-state phase."""
    amplitude = jnp.abs(parent_hat)
    active = (SHELL >= 1) & (SHELL <= 12) & (amplitude > 0)
    direction = parent_hat / jnp.where(active, amplitude, 1)
    # Rationalise (|parent + dt * delta| - |parent|) / dt in float32.
    change = 2 * jnp.real(jnp.conj(parent_hat) * delta) + dt * jnp.abs(delta) ** 2
    denominator = amplitude + jnp.abs(parent_hat + dt * delta)
    radial = change / jnp.where(active, denominator, 1)
    return jnp.where(active, direction * radial, delta)


def build_adapters(parent, cno, *, phase_dt=None):
    """Only adapter vectors are differentiable arguments alongside the state."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(CLOSURE_SEED)
        first = torch.nn.Linear(K, 16)
        torch.manual_seed(CLOSURE_SEED)
        fno = FourierTendencyOperator().eval()
        torch.nn.init.zeros_(fno.readout.weight)
        torch.nn.init.zeros_(fno.readout.bias)
    fourier = make_torch_closure(fno)
    params = {
        "static": jnp.zeros(K, dtype=jnp.float32),
        "adaptive": jnp.concatenate(
            [
                jnp.asarray(initial_parameters(first)),
                jnp.zeros(K * 17, dtype=jnp.float32),
            ]
        ),
        "residual": jnp.asarray(initial_parameters(fno)),
    }

    def bind(name):
        def apply(p, omega):
            base = jnp.fft.rfft2(cno(parent, omega))
            if name in ("residual", "phase12"):
                delta = jnp.fft.rfft2(fourier(p, omega))
                if name == "phase12":
                    parent_hat = jnp.fft.rfft2(omega) + phase_dt * base * (SHELL > 0)
                    delta = phase_locked_residual(parent_hat, delta, phase_dt)
                corrected = base + jnp.where(INDEX > 0, delta, 0)
            else:
                offsets = p if name == "static" else adaptive_offsets(p, omega)
                gains = 1 + jnp.pad(offsets, (1, 0))[INDEX]
                corrected = base * gains
            return jnp.fft.irfft2(corrected * (SHELL > 0), s=(N, N))

        return apply

    closures = {name: bind(name) for name in ADAPTERS}
    if phase_dt is not None:
        closures["phase12"] = bind("phase12")
        params["phase12"] = params["residual"]
    return params, closures


def load_adapters(directory, parent, cno, hashes, *, phase_dt=None):
    params, closures = build_adapters(parent, cno, phase_dt=phase_dt)
    for name in ADAPTERS:
        values, _ = load_frozen(directory / f"{name}.npz", hashes[name])
        if (
            values.shape != params[name].shape
            or values.dtype != jnp.float32
            or not np.isfinite(values).all()
        ):
            raise ValueError(f"Invalid adapter: {name}")
        params[name] = values
    if phase_dt is not None:
        params["phase12"] = params["residual"]
    return params, closures


def main():
    from .forced_diagnostics import high_pass_tendency, read_diagnostic_plan
    from .forced_mixed import TRAIN_SEEDS, mixed_training_windows

    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("config", "cnn", "cno"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    out = Path(os.environ["EXP_OUT"])
    plan, _, arms = read_diagnostic_plan(args.config)
    if tuple(arms) != ADAPTERS:
        raise ValueError("Expected all three adapters")
    frozen, models = load_models(args.cnn, args.cno, plan["checkpoints_sha256"])
    parent = frozen["cno"]
    params, closures = build_adapters(parent, models["cno"])
    initial = params.copy()
    states = {name: optax.adam(LR).init(p) for name, p in params.items()}
    window = mixed_training_windows(120)
    if args.smoke:
        x = window(TRAIN_SEEDS[0])[0]
        expected = high_pass_tendency(models["cno"](parent, x), 0)
        for name, fn in closures.items():
            np.testing.assert_array_equal(fn(params[name], x), expected)
    count = 1 if args.smoke else len(TRAIN_SEEDS)
    rows = train_pair(
        params,
        closures,
        window=window,
        epochs=(((120, count),),),
        states=states,
        learning_rate=LR,
    )
    assert [r["seed"] for r in rows] == list(TRAIN_SEEDS[:count])
    np.testing.assert_array_equal(
        parent, load_frozen(args.cno, plan["checkpoints_sha256"]["cno"])[0]
    )
    metrics = {"updates_per_adapter": count}
    for name, p in params.items():
        if np.array_equal(p, initial[name]) or int(states[name][0].count) != count:
            raise RuntimeError(f"Missing parameter updates for {name}")
        metrics[name + "_parameters"] = int(p.size)
        metrics[name + "_last_train_mse"] = rows[-1][name + "_mse"]
        if not args.smoke:
            path = out / f"{name}.npz"
            with path.open("xb") as f:
                np.savez(f, params_flat=np.asarray(p))
            plan["checkpoints_sha256"][name] = sha256(path.read_bytes()).hexdigest()
    if not args.smoke:
        save_training_checkpoint(
            out / "state.pkl",
            dict(
                params=jax.device_get(params),
                optimiser_state=jax.device_get(states),
                learning_rate=LR,
                updates=count,
                checkpoints_sha256=plan["checkpoints_sha256"],
            ),
        )
        write_json(out / "validation.json", plan)
        write_json(
            out / "training.json",
            dict(per_update=rows, learning_rate=LR, seed=CLOSURE_SEED),
        )
    write_json(out / "metrics.json", metrics)


if __name__ == "__main__":
    main()
