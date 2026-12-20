"""Export per-seed evidence from a complete registered campaign, without retraining."""

import argparse
import csv
import json
from dataclasses import asdict, replace
from hashlib import sha256
from pathlib import Path

from tesseract_hybrid_closure.forced_flow import KolmogorovForcing
from tesseract_hybrid_closure.forced_metrics import summarise
from tesseract_hybrid_closure.forced_operator_test import DNS_CONFIG, SOLVER_CONFIG
from tesseract_hybrid_closure.forced_pilot import PILOT_STEPS, PILOT_WINDOW_START
from tesseract_hybrid_closure.generalisation import read_plan

CONFIG = Path("configs/forced-generalisation.json")
METHODS = {"cnn", "cno", "no_closure", "dynamic"}
ERRORS = (
    "mse_30",
    "prefix_total_nmse",
    "prefix_large_nmse",
    "high_shell_nmse",
    "late_enstrophy_log_distance",
    "final_total_nmse",
    "final_large_nmse",
)
LONG_ERRORS = (
    "final_high_nmse",
    "final_enstrophy_log_distance",
    "final_forced_shell_log_error",
)


def check_report(report, name, case, plan, refined):
    forcing = KolmogorovForcing(amplitude=case.amplitude, mode=case.mode)
    expected_dns = replace(
        DNS_CONFIG,
        diffusivity=case.diffusivity,
        dt=DNS_CONFIG.dt / case.dns_substeps,
    )
    if (
        report["steps"] != case.steps
        or report["forcing"] != asdict(forcing)
        or report["dns"] != asdict(expected_dns)
        or report.get("dns_substeps", 1) != case.dns_substeps
    ):
        raise ValueError(f"{name}: flow differs from plan")
    if refined:
        if report["refined_size"] != 512:
            raise ValueError("unexpected refinement grid")
    elif (
        report["case"] != name
        or report["checkpoints_sha256"] != plan["checkpoints_sha256"]
        or report["solver"]
        != asdict(replace(SOLVER_CONFIG, diffusivity=case.diffusivity))
        or report["split"] != "validation"
        or report["final_start"]
        != (
            PILOT_WINDOW_START
            if case.steps == PILOT_STEPS
            else case.steps - PILOT_STEPS + 1
        )
    ):
        raise ValueError(f"{name}: evaluation protocol mismatch")
    for row in report["per_seed"]:
        if set(row["methods"]) != ({"dns256"} if refined else METHODS):
            raise ValueError(f"{name}: incomplete methods")
        if not refined and (
            row["transfer"]["steps"] != list(range(251, 501, 10))
            or set(row["transfer"]["rates"]) != METHODS | {"dns"}
        ):
            raise ValueError(f"{name}: unexpected transfer samples")
        for scores in row["methods"].values():
            keys = set(ERRORS) | (
                set(LONG_ERRORS) if case.steps > PILOT_STEPS else set()
            )
            required = keys if scores["finite"] else {"first_nonfinite_step"}
            if set(scores) - {"finite"} != required:
                raise ValueError(f"{name}: wrong per-seed metrics")
    seeds = plan["refinement"]["seeds"] if refined else plan["seeds"]
    metrics, pairs = summarise(report["per_seed"], seeds)
    if metrics != report["metrics"] or (
        not refined and pairs != report["paired_errors"]
    ):
        raise ValueError(f"{name}: reported aggregates differ from per-seed evidence")
    return {f"{name}_{k}": v for k, v in metrics.items()}


def _check_run_config(
    path: Path, record: dict, plan: dict, cases: dict, batch: dict, refined: bool
):
    saved = path.parent / "config.json"
    if not saved.is_file():
        raise ValueError(f"{record['run_id']}: missing saved config.json")
    if sha256(saved.read_bytes()).hexdigest() != record["config"]["sha256"]:
        raise ValueError(f"{record['run_id']}: config.json digest mismatch")
    run_plan, run_cases = read_plan(saved)
    if (
        run_plan["seeds"] != plan["seeds"]
        or run_plan["checkpoints_sha256"] != plan["checkpoints_sha256"]
        or (refined and run_plan["refinement"] != plan["refinement"])
    ):
        raise ValueError(f"{record['run_id']}: shared plan settings differ")
    for name in batch:
        if run_cases.get(name) != cases[name]:
            raise ValueError(f"{record['run_id']}: case {name} differs from plan")


def collect(records: list[Path], config: Path):
    plan, cases = read_plan(config)
    reports = {}
    for path in records:
        record = json.loads(path.read_text())
        run = record["run_id"]
        if record["status"] != "succeeded":
            raise ValueError(f"{run}: unsuccessful run")
        root = Path(record["output_dir"])
        refined = (root / "refinement.json").is_file()
        if refined:
            batch = json.loads((root / "refinement.json").read_text())
        else:
            batch = {
                p.parent.name: json.loads(p.read_text())
                for p in root.glob("*/evaluation.json")
            }
        _check_run_config(path, record, plan, cases, batch, refined)
        expected = {}
        for name, report in batch.items():
            if (name, refined) in reports:
                raise ValueError(f"{name}: duplicate case")
            expected.update(check_report(report, name, cases[name], plan, refined))
            reports[name, refined] = (run, report)
        if not batch or record["metrics"] != expected:
            raise ValueError(f"{run}: aggregate mismatch with tracker")
    required = {(name, False) for name in cases} | {
        (name, True) for name in plan["refinement"]["cases"]
    }
    if reports.keys() != required:
        raise ValueError(f"campaign coverage mismatch: {required ^ reports.keys()}")
    for name in plan["refinement"]["cases"]:
        base = {
            r["seed"]: r["reference"]["sha256"]
            for r in reports[name, False][1]["per_seed"]
        }
        for row in reports[name, True][1]["per_seed"]:
            if (
                not row["reference"]["hit"]
                or row["reference"]["sha256"] != base[row["seed"]]
            ):
                raise ValueError(f"{name}: refinement used a different reference")
    return reports


def export(reports, output: Path):
    output.mkdir(exist_ok=False, parents=True)
    with (
        (output / "scores.csv").open("x", newline="") as scores,
        (output / "transfer.csv").open("x", newline="") as rates,
    ):
        fields = [
            "run",
            "case",
            "seed",
            "method",
            "dns256_sha256",
            "initial_max_abs_diff",
            "finite",
            "first_nonfinite_step",
            *ERRORS,
            *LONG_ERRORS,
        ]
        score_writer = csv.DictWriter(scores, fieldnames=fields, lineterminator="\n")
        score_writer.writeheader()
        rate_writer = csv.writer(rates, lineterminator="\n")
        rate_writer.writerow(
            ["run", "case", "seed", "method", *[f"k{i}" for i in range(46)]]
        )
        for (name, refined), (run, report) in sorted(reports.items()):
            for row in report["per_seed"]:
                common = dict(run=run, case=name, seed=row["seed"])
                for method, values in row["methods"].items():
                    score_writer.writerow(
                        dict(
                            **common,
                            method=method,
                            dns256_sha256=row["reference"]["sha256"],
                            initial_max_abs_diff=row.get("initial_max_abs_diff"),
                            **values,
                        )
                    )
                if not refined:
                    for method, values in row["transfer"]["rates"].items():
                        if len(values) != 46:
                            raise ValueError(f"{name}: invalid transfer shell count")
                        rate_writer.writerow([run, name, row["seed"], method, *values])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", nargs="+", type=Path, help="exp run.json files")
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export(collect(args.records, args.config), args.output)
