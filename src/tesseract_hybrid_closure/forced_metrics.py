"""Paired validation metrics for the frozen forced-flow closures."""

from itertools import combinations
from statistics import median

import numpy as np

from .forced_operator_confirm import LARGE_SHELLS
from .forced_operator_test import HIGH_SHELLS, score_structure
from .forced_pilot import (
    PILOT_STEPS,
    PILOT_WINDOW_START,
    enstrophy_by_shell,
    score_trajectory,
)
from .spectra import coarse_grid_max_wavenumber, spectral_distance


def field_errors(prediction: np.ndarray, target: np.ndarray) -> dict[str, float]:
    """Ratio of time- and shell-summed error power to reference power."""
    error = enstrophy_by_shell(prediction.astype(np.float64) - target).sum(axis=0)
    reference = enstrophy_by_shell(target).sum(axis=0)
    return {
        "total_nmse": float(error.sum() / reference.sum()),
        "large_nmse": float(error[LARGE_SHELLS].sum() / reference[LARGE_SHELLS].sum()),
        "high_nmse": float(error[HIGH_SHELLS].sum() / reference[HIGH_SHELLS].sum()),
    }


def score(prediction: np.ndarray, target: np.ndarray, mode: int) -> dict:
    """Keep 500-step metrics comparable to the original operator comparison."""
    if prediction.shape != target.shape or len(target) < PILOT_STEPS:
        raise ValueError("expected matching trajectories with at least 500 steps")
    bad = np.flatnonzero(~np.isfinite(prediction).all(axis=(1, 2, 3)))
    if bad.size:
        return {"finite": False, "first_nonfinite_step": int(bad[0]) + 1}

    prefix, reference = prediction[:PILOT_STEPS], target[:PILOT_STEPS]
    original = score_trajectory(prefix, reference)
    structure = score_structure(prefix, reference)
    result = {
        "finite": True,
        "mse_30": original["mse_30"],
        "high_shell_nmse": structure["high_shell_nmse"],
        "late_enstrophy_log_distance": original["late_enstrophy_log_distance"],
    }
    for key, value in field_errors(prefix, reference).items():
        if key != "high_nmse":
            result[f"prefix_{key}"] = value

    start = (
        PILOT_WINDOW_START - 1
        if len(target) == PILOT_STEPS
        else len(target) - PILOT_STEPS
    )
    final, truth = prediction[start:], target[start:]
    for key, value in field_errors(final, truth).items():
        if key != "high_nmse" or len(target) > PILOT_STEPS:
            result[f"final_{key}"] = value
    if len(target) > PILOT_STEPS:
        shells = slice(1, coarse_grid_max_wavenumber() + 1)
        model_z = enstrophy_by_shell(final).mean(axis=0)
        truth_z = enstrophy_by_shell(truth).mean(axis=0)
        result["final_enstrophy_log_distance"] = spectral_distance(
            model_z[shells], truth_z[shells]
        )
        result["final_forced_shell_log_error"] = float(
            abs(np.log(model_z[mode] / truth_z[mode]))
        )
    return result


def summarise(rows: list[dict], seeds: list[int]) -> tuple[dict, dict]:
    """Withhold incomplete comparisons. Never average over survivors."""
    if (
        not seeds
        or [row["seed"] for row in rows] != seeds
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("expected each configured seed exactly once, in order")
    metrics = {"seed_count": len(seeds)}
    complete = {}
    for name in rows[0]["methods"]:
        scores = [row["methods"][name] for row in rows]
        count = sum(s["finite"] for s in scores)
        metrics[f"{name}_finite_count"] = count
        if count == len(seeds):
            complete[name] = {}
            for key in sorted(scores[0].keys() - {"finite"}):
                values = [s[key] for s in scores]
                complete[name][key] = np.asarray(values)
                metrics[f"{name}_median_{key}"] = median(values)
    pairs = {}
    for a, b in combinations(complete, 2):
        pairs[f"{a}_vs_{b}"] = {
            key: {
                "wins": int(np.sum(x < complete[b][key])),
                "ties": int(np.sum(x == complete[b][key])),
                "losses": int(np.sum(x > complete[b][key])),
            }
            for key, x in complete[a].items()
        }
    return metrics, pairs
