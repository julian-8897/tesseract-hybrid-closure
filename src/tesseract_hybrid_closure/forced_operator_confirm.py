"""Re-evaluate the frozen CNO and CNN on unused forced seeds and a longer horizon."""

import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path
from statistics import median
from time import perf_counter

import jax
import numpy as np
import torch

from .closure import apply_closure, make_torch_closure
from .conv_operator import ConvolutionalTendencyOperator
from .forced_flow import (
    FORCED_TEST_SEEDS,
    ForcedVorticityStepper,
    KolmogorovForcing,
    forced_reference_generator,
)
from .forced_operator_residual import load_frozen
from .forced_operator_test import DNS_CONFIG, SOLVER_CONFIG, score_structure
from .forced_pilot import (
    PILOT_STEPS,
    PILOT_WINDOW_START,
    enstrophy_by_shell,
    score_trajectory,
    shared_state_transfer,
)
from .forced_training import write_json
from .losses import closure_rollout
from .spectra import coarse_grid_max_wavenumber, spectral_distance

CONFIRM_FORCING = KolmogorovForcing(amplitude=1.5)
CONFIRM_SEEDS = tuple(FORCED_TEST_SEEDS[:8])
CONFIRM_STEPS = 1500
LONG_WINDOW_START = 1001
LARGE_SHELLS = slice(0, 13)
FORCED_SHELL_FLOOR = 0.05


def score_long_window(prediction: np.ndarray, target: np.ndarray) -> dict:
    """Spectral statistics far beyond the 30-step training unroll."""
    start = LONG_WINDOW_START - 1
    shells = slice(1, coarse_grid_max_wavenumber() + 1)
    spectrum = enstrophy_by_shell(prediction[start:]).mean(axis=0)
    reference = enstrophy_by_shell(target[start:]).mean(axis=0)
    mode = CONFIRM_FORCING.mode
    # score_structure starts its own window at PILOT_WINDOW_START.
    offset = LONG_WINDOW_START - PILOT_WINDOW_START
    structure = score_structure(prediction[offset:], target[offset:])
    error = np.add(
        structure["amplitude_error_by_shell"], structure["phase_error_by_shell"]
    )
    power = np.asarray(structure["target_power_by_shell"])
    return {
        "long_enstrophy_log_distance": spectral_distance(
            spectrum[shells], reference[shells]
        ),
        "long_forced_shell_log_error": float(
            abs(np.log(spectrum[mode] / reference[mode]))
        ),
        "long_large_shell_nmse": float(
            error[LARGE_SHELLS].sum() / power[LARGE_SHELLS].sum()
        ),
        "long_total_nmse": float(error.sum() / power.sum()),
        "long_enstrophy_spectrum": spectrum.tolist(),
        "long_reference_spectrum": reference.tolist(),
    }


def decide(rows: list[dict]) -> dict:
    metrics = {"seed_count": len(rows), "passed": False}
    names = ("cnn", "cno")
    keys = (
        "mse_30",
        "high_shell_nmse",
        "late_enstrophy_log_distance",
        "long_enstrophy_log_distance",
        "long_forced_shell_log_error",
        "long_large_shell_nmse",
        "long_total_nmse",
    )
    for name in names:
        scores = [row["methods"][name] for row in rows]
        metrics[f"{name}_finite_count"] = sum(score["finite"] for score in scores)
        if all(score["finite"] for score in scores):
            for key in keys:
                metrics[f"{name}_median_{key}"] = median(score[key] for score in scores)
    if any(metrics[f"{name}_finite_count"] < len(rows) for name in names):
        return metrics
    wins = sum(
        row["methods"]["cno"]["high_shell_nmse"]
        < row["methods"]["cnn"]["high_shell_nmse"]
        for row in rows
    )
    metrics["cno_high_shell_wins"] = wins
    cnn = {key: metrics[f"cnn_median_{key}"] for key in keys}
    cno = {key: metrics[f"cno_median_{key}"] for key in keys}
    metrics["replication_passed"] = (
        wins >= 6
        and cno["high_shell_nmse"] <= 0.9 * cnn["high_shell_nmse"]
        and cno["mse_30"] <= 1.05 * cnn["mse_30"]
    )
    metrics["long_horizon_passed"] = cno["long_enstrophy_log_distance"] <= 1.1 * cnn[
        "long_enstrophy_log_distance"
    ] and cno["long_forced_shell_log_error"] <= max(
        1.1 * cnn["long_forced_shell_log_error"], FORCED_SHELL_FLOOR
    )
    metrics["passed"] = metrics["replication_passed"] and metrics["long_horizon_passed"]
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cno-run", required=True, type=Path)
    parser.add_argument("--matched-run", required=True, type=Path)
    args = parser.parse_args()
    output = Path(os.environ["EXP_OUT"])
    expected = json.loads((args.cno_run / "training.json").read_text())
    expected = expected["checkpoints_sha256"]
    params = {}
    digests = {}
    params["cnn"], digests["cnn"] = load_frozen(
        args.matched_run / "cnn.npz", expected["cnn"]
    )
    params["cno"], digests["cno"] = load_frozen(
        args.cno_run / "cno.npz", expected["cno"]
    )
    with torch.random.fork_rng(devices=[]):
        model = ConvolutionalTendencyOperator().eval()
    closures = {"cnn": apply_closure, "cno": make_torch_closure(model)}

    stepper = ForcedVorticityStepper(SOLVER_CONFIG, CONFIRM_FORCING)
    generate = forced_reference_generator(
        DNS_CONFIG, CONFIRM_FORCING, CONFIRM_STEPS, split="forced-test"
    )
    rollouts = {
        name: jax.jit(
            lambda p, x, c=closure: closure_rollout(
                stepper, p, x, CONFIRM_STEPS, closure=c
            )
        )
        for name, closure in closures.items()
    }
    rows = []
    for seed in CONFIRM_SEEDS:
        started = perf_counter()
        reference = generate(seed)
        target = np.asarray(reference.targets)
        if not np.isfinite(target).all():
            raise FloatingPointError(f"Nonfinite confirmation reference on seed {seed}")
        fields = {
            name: np.asarray(run(params[name], reference.initial_coarse))
            for name, run in rollouts.items()
        }
        scores = {}
        for name, prediction in fields.items():
            finite = bool(np.isfinite(prediction).all())
            score = score_trajectory(prediction[:PILOT_STEPS], target[:PILOT_STEPS])
            score["finite"] = finite and score["finite"]
            if score["finite"]:
                score.update(
                    score_structure(prediction[:PILOT_STEPS], target[:PILOT_STEPS])
                )
                score.update(score_long_window(prediction, target))
                score["shared_state_transfer"] = shared_state_transfer(
                    stepper, params[name], reference, closure=closures[name]
                )
            scores[name] = score
        if seed == CONFIRM_SEEDS[0]:
            with (output / "snapshots.npz").open("xb") as stream:
                steps = np.array([30, 500, 1000, 1500])
                snapshots = {name: field[steps - 1] for name, field in fields.items()}
                np.savez(
                    stream, seed=seed, steps=steps, dns=target[steps - 1], **snapshots
                )
        rows.append({"seed": seed, "methods": scores})
        print(f"Scored seed {seed} in {perf_counter() - started:.2f} s", flush=True)

    metrics = decide(rows)
    write_json(
        output / "evaluation.json",
        {
            "checkpoints_sha256": digests,
            "cno_run": args.cno_run.name,
            "matched_cnn_run": args.matched_run.name,
            "forcing": asdict(CONFIRM_FORCING),
            "num_steps": CONFIRM_STEPS,
            "long_window_start_step": LONG_WINDOW_START,
            "per_seed": rows,
            "metrics": metrics,
        },
    )
    write_json(output / "metrics.json", metrics)
    print(metrics, flush=True)


if __name__ == "__main__":
    main()
