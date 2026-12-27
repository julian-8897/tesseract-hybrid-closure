"""Evaluate the mixed-window closure validation gate from paired diagnostics."""

from __future__ import annotations

import argparse
import json
import os
from math import isfinite
from pathlib import Path
from statistics import median

import numpy as np

from .spectra import spectral_distance

SEEDS = tuple(range(10016, 10024))
SHORT_CASES = ("nominal", "a050", "k8")
CASES = (*SHORT_CASES, "long")
FROZEN = "frozen_cno_hp12"
CANDIDATES = {"mixed_cnn_hp12": "cnn_hp12", "mixed_cno_hp12": "cno_hp12"}
LONG_CNO = "long_cno_hp0"
NOTCH = {"cno_notch56": "cno_notch56"}
LONG_CANDIDATE = {LONG_CNO: "cno_hp0"}
CONTROLS = {FROZEN: "cno_hp12", "dynamic": "dynamic"}
DISTANCE = "final_enstrophy_log_distance_shells_1_21"
SCORES = (DISTANCE, "final_energy_ratio", "final_enstrophy_ratio", "final_large_nmse")
THRESHOLDS = {
    "min_long_median_distance_reduction": 0.10,
    "min_long_paired_distance_wins": 6,
    "min_long_median_ratio": 0.90,
    "max_long_median_ratio": 1.10,
    "max_short_median_large_nmse_regression": 0.05,
}


def _nonnegative(value: object) -> bool:
    return type(value) in (int, float) and isfinite(value) and value >= 0


def _spectrum(value: list) -> np.ndarray:
    if len(value) < 22 or not all(_nonnegative(x) for x in value):
        raise ValueError("expected a finite non-negative spectrum through shell 21")
    return np.asarray(value)


def _read_case(root: Path, case: str, arms: dict) -> tuple[dict, dict]:
    path = root / case / "diagnostics.json"
    report = json.loads(path.read_text())
    amplitude = 0.5 if case == "a050" else 1.0
    mode = 8 if case == "k8" else 4
    steps, substeps = (5000, 2) if case == "long" else (500, 1)
    if (
        report["case"] != case
        or report["split"] != "validation"
        or report["forcing"]["amplitude"] != amplitude
        or report["forcing"]["mode"] != mode
        or report["steps"] != steps
        or report["dns_substeps"] != substeps
    ):
        raise ValueError(f"{path} does not match the validation case {case}")
    for arm in arms.values():
        base, suffix = arm.split("_", 1) if "_" in arm else (arm, None)
        if arm == "cno_notch56":
            expected = {"base": "cno", "high_pass": 0, "notch56": True}
        else:
            expected = {"base": base, "high_pass": int(suffix[2:]) if suffix else None}
        if report["arms"].get(arm) != expected:
            raise ValueError(f"{path} is missing the expected arm {arm}")

    rows = report["per_seed"]
    seeds = [r["seed"] for r in rows]
    if any(type(seed) is not int for seed in seeds) or sorted(seeds) != list(SEEDS):
        raise ValueError(
            f"{path} must contain validation seeds 10016–10023 exactly once"
        )
    return report, {r["seed"]: r for r in rows}


def _paired_reference(candidate: dict, baseline: dict) -> tuple[dict, np.ndarray]:
    references = {}
    for field in ("key", "sha256"):
        left = candidate.get("reference", {}).get(field)
        right = baseline.get("reference", {}).get(field)
        if left and right and left != right:
            raise ValueError(f"DNS reference {field} mismatch")
        references[field] = {"candidate": left, "baseline": right}

    for field in ("enstrophy_spectrum", "energy_spectrum"):
        left = _spectrum(candidate["dns_final"][field])
        right = _spectrum(baseline["dns_final"][field])
        if not np.array_equal(left, right):
            raise ValueError(f"DNS reference {field} mismatch")
    return references, np.asarray(baseline["dns_final"]["enstrophy_spectrum"])


def _scores(row: dict, arm: str, reference: np.ndarray) -> dict:
    method, fidelity = row["methods"][arm], row["fidelity"][arm]
    if method["finite"] is not True or fidelity["finite"] is not True:
        return {
            "finite": False,
            "first_nonfinite_step": method.get(
                "first_nonfinite_step", fidelity.get("first_nonfinite_step")
            ),
        }
    scores = {
        "final_large_nmse": method["final_large_nmse"],
        "final_energy_ratio": fidelity["final_energy_ratio"],
        "final_enstrophy_ratio": fidelity["final_enstrophy_ratio"],
    }
    if not all(_nonnegative(value) for value in scores.values()):
        return {"finite": False, "invalid_metrics": True}
    try:
        model = _spectrum(fidelity["final_enstrophy_spectrum"])
    except ValueError:
        return {"finite": False, "invalid_metrics": True}
    distance = spectral_distance(model[1:22], reference[1:22])
    if not _nonnegative(distance):
        return {"finite": False, "invalid_metrics": True}
    return {"finite": True, **scores, DISTANCE: distance}


def _decide(method: str, cases: dict, complete: bool) -> dict:
    if not complete:
        return {"passed": False, "all_finite": False}

    long = cases["long"]
    candidate, frozen = (long["medians"][name] for name in (method, FROZEN))
    candidate_distance, frozen_distance = candidate[DISTANCE], frozen[DISTANCE]
    wins = sum(
        row["methods"][method][DISTANCE] < row["methods"][FROZEN][DISTANCE]
        for row in long["per_seed"]
    )
    checks = {
        "long_median_distance": candidate_distance
        <= (1.0 - THRESHOLDS["min_long_median_distance_reduction"]) * frozen_distance,
        "long_paired_distance": wins >= THRESHOLDS["min_long_paired_distance_wins"],
    }
    for metric in ("final_energy_ratio", "final_enstrophy_ratio"):
        checks[f"long_median_{metric}"] = (
            THRESHOLDS["min_long_median_ratio"]
            <= candidate[metric]
            <= THRESHOLDS["max_long_median_ratio"]
        )
    for case in SHORT_CASES:
        medians = cases[case]["medians"]
        checks[f"{case}_median_final_large_nmse"] = (
            medians[method]["final_large_nmse"]
            <= (1.0 + THRESHOLDS["max_short_median_large_nmse_regression"])
            * medians[FROZEN]["final_large_nmse"]
        )
    return {
        "passed": all(checks.values()),
        "all_finite": True,
        "long_paired_distance_wins": wins,
        "checks": checks,
    }


def compare(
    candidate: Path,
    short_baseline: Path,
    long_baseline: Path,
    *,
    previous_candidate: Path | None = None,
    notch56: bool = False,
    adapter: str | None = None,
) -> tuple[dict, dict]:
    """Return the per-seed comparison and flat tracker metrics."""
    candidate_arms = LONG_CANDIDATE if previous_candidate is not None else CANDIDATES
    if notch56:
        candidate_arms = NOTCH
    if adapter:
        candidate_arms = {adapter: adapter}
    sources = {"candidate": str(candidate)}
    if previous_candidate is not None:
        sources["previous_candidate"] = str(previous_candidate)
    sources.update(short_baseline=str(short_baseline), long_baseline=str(long_baseline))
    cases, metrics = {}, {}
    checkpoints = {}
    for case in CASES:
        baseline_root = long_baseline if case == "long" else short_baseline
        candidate_report, candidates = _read_case(candidate, case, candidate_arms)
        baseline_report, baselines = _read_case(baseline_root, case, CONTROLS)
        reports = {"candidate": candidate_report, "baseline": baseline_report}
        if previous_candidate is not None:
            previous_report, previous = _read_case(previous_candidate, case, CANDIDATES)
            reports["previous_candidate"] = previous_report
        condition = {
            field: baseline_report[field]
            for field in ("forcing", "solver", "dns", "dns_substeps", "steps")
        }
        for source, report in reports.items():
            values = report["checkpoints_sha256"]
            if values != checkpoints.setdefault(source, values):
                raise ValueError(
                    f"{case}: {source} checkpoint digests differ across cases"
                )
            for field, value in condition.items():
                if report[field] != value:
                    raise ValueError(f"{case}: {source} and baseline {field} differ")

        per_seed = []
        for seed in SEEDS:
            try:
                lineage, reference = _paired_reference(
                    candidates[seed], baselines[seed]
                )
                if previous_candidate is not None:
                    previous_lineage, _ = _paired_reference(
                        previous[seed], baselines[seed]
                    )
                    for field, values in lineage.items():
                        values["previous_candidate"] = previous_lineage[field][
                            "candidate"
                        ]
            except ValueError as exc:
                raise ValueError(f"{case}, seed {seed}: {exc}") from exc
            methods = {
                **{
                    name: _scores(candidates[seed], arm, reference)
                    for name, arm in candidate_arms.items()
                },
                **{
                    name: _scores(baselines[seed], arm, reference)
                    for name, arm in CONTROLS.items()
                },
            }
            if previous_candidate is not None:
                methods.update(
                    {
                        name: _scores(previous[seed], arm, reference)
                        for name, arm in CANDIDATES.items()
                    }
                )
            per_seed.append({"seed": seed, "reference": lineage, "methods": methods})

        medians = {}
        for name in per_seed[0]["methods"]:
            scores = [row["methods"][name] for row in per_seed]
            count = sum(score["finite"] for score in scores)
            metrics[f"{case}_{name}_finite_count"] = count
            if count == len(SEEDS):
                medians[name] = {
                    metric: median(s[metric] for s in scores) for metric in SCORES
                }
                metrics.update(
                    {f"{case}_{name}_median_{k}": v for k, v in medians[name].items()}
                )
        cases[case] = {
            **condition,
            "per_seed": per_seed,
            "medians": medians,
        }
    complete = all(
        metrics[f"{case}_{name}_finite_count"] == len(SEEDS)
        for case in CASES
        for name in (*candidate_arms, *CONTROLS)
    )
    decisions = {name: _decide(name, cases, complete) for name in candidate_arms}
    primary = LONG_CNO if previous_candidate is not None else "mixed_cno_hp12"
    if notch56:
        primary = "cno_notch56"
    if adapter:
        primary = adapter
    passed = decisions[primary]["passed"]
    metrics["gate_passed"] = int(passed)
    for name, decision in decisions.items():
        metrics[f"{name}_passed"] = int(decision["passed"])
        if decision["all_finite"]:
            metrics[f"{name}_long_paired_distance_wins"] = decision[
                "long_paired_distance_wins"
            ]
            for check, check_passed in decision["checks"].items():
                metrics[f"{name}_passes_{check}"] = int(check_passed)
    return {
        "split": "validation",
        "passed": passed,
        "thresholds": THRESHOLDS,
        "checkpoints_sha256": checkpoints,
        "sources": sources,
        "cases": cases,
        "decisions": decisions,
    }, metrics


def export_diagnostics(
    short_root: Path,
    long_root: Path,
    output: Path,
    *,
    candidate: bool = False,
    long_cno: bool = False,
    notch56: bool = False,
    adapter: str | None = None,
) -> None:
    """Archive only the fields needed to replay the comparison."""
    arms = LONG_CANDIDATE if long_cno else CANDIDATES if candidate else CONTROLS
    if notch56:
        arms = NOTCH
    if adapter:
        arms = {adapter: adapter}
    paths = {case: output / case / "diagnostics.json" for case in CASES}
    for path in paths.values():
        if path.exists():
            raise FileExistsError(path)
    for case in CASES:
        root = long_root if case == "long" else short_root
        report, rows = _read_case(root, case, arms)
        payload = {
            field: report[field]
            for field in (
                "case",
                "split",
                "forcing",
                "solver",
                "dns",
                "dns_substeps",
                "steps",
                "checkpoints_sha256",
            )
        }
        payload["arms"] = {arm: report["arms"][arm] for arm in arms.values()}
        payload["per_seed"] = [
            {
                "seed": seed,
                "reference": {
                    field: value
                    for field, value in row.get("reference", {}).items()
                    if field in {"key", "sha256"}
                },
                "dns_final": {
                    field: row["dns_final"][field]
                    for field in ("enstrophy_spectrum", "energy_spectrum")
                },
                "methods": {
                    arm: {
                        key: value
                        for key, value in row["methods"][arm].items()
                        if key in {"finite", "first_nonfinite_step", "final_large_nmse"}
                    }
                    for arm in arms.values()
                },
                "fidelity": {
                    arm: {
                        key: value
                        for key, value in row["fidelity"][arm].items()
                        if key
                        in {
                            "finite",
                            "first_nonfinite_step",
                            "final_enstrophy_spectrum",
                            "final_energy_ratio",
                            "final_enstrophy_ratio",
                        }
                    }
                    for arm in arms.values()
                },
            }
            for seed, row in rows.items()
        ]
        _write_json(paths[case], payload, compact=True)


def _write_json(path: Path, payload: dict, *, compact: bool = False) -> None:
    data = json.dumps(
        payload,
        indent=None if compact else 2,
        separators=(",", ":") if compact else None,
        allow_nan=False,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as handle:
        handle.write(data + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--short-baseline", type=Path, required=True)
    parser.add_argument("--long-baseline", type=Path, required=True)
    parser.add_argument(
        "--previous-candidate",
        type=Path,
        help="archived mixed-window comparisons when scoring a single CNO hp0 epoch",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--notch56", action="store_true")
    mode.add_argument(
        "--adapter", choices=("static", "adaptive", "residual", "phase12")
    )
    parser.add_argument("--archive-candidate", type=Path)
    args = parser.parse_args()
    output = Path(os.environ["EXP_OUT"])
    report, metrics = compare(
        args.candidate,
        args.short_baseline,
        args.long_baseline,
        previous_candidate=args.previous_candidate,
        notch56=args.notch56,
        adapter=args.adapter,
    )
    comparison_path, metrics_path = output / "comparison.json", output / "metrics.json"
    for path in (comparison_path, metrics_path):
        if path.exists():
            raise FileExistsError(path)
    if args.archive_candidate is not None:
        export_diagnostics(
            args.candidate,
            args.candidate,
            args.archive_candidate,
            candidate=True,
            long_cno=args.previous_candidate is not None,
            notch56=args.notch56,
            adapter=args.adapter,
        )
    _write_json(comparison_path, report)
    _write_json(metrics_path, metrics)


if __name__ == "__main__":
    main()
