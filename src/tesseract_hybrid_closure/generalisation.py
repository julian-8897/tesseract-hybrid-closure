"""Evaluate configured forced-flow conditions on paired validation seeds."""

import argparse
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from functools import partial
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import torch

from .baselines import dynamic_smagorinsky_tendency, smagorinsky_rollout
from .checkpointing import validate_sha256_digest
from .closure import apply_closure, make_torch_closure, parameter_count
from .constants import VALIDATION_SEED_RANGE
from .conv_operator import ConvolutionalTendencyOperator
from .forced_cache import cached_references
from .forced_flow import ForcedVorticityStepper, KolmogorovForcing
from .forced_metrics import score, summarise
from .forced_operator_residual import load_frozen
from .forced_operator_test import DNS_CONFIG, SOLVER_CONFIG
from .forced_pilot import PILOT_STEPS, PILOT_WINDOW_START, shared_state_transfer
from .forced_training import write_json
from .losses import closure_rollout, no_closure_rollout


@dataclass(frozen=True)
class Case:
    amplitude: float = 1.0
    mode: int = 4
    diffusivity: float = SOLVER_CONFIG.diffusivity
    steps: int = PILOT_STEPS
    dns_substeps: int = 1

    def __post_init__(self):
        if type(self.steps) is not int or self.steps < PILOT_STEPS:
            raise ValueError("each case needs at least 500 steps")
        if type(self.dns_substeps) is not int or self.dns_substeps < 1:
            raise ValueError("dns_substeps must be a positive integer")
        if any(type(x) not in (float, int) for x in (self.amplitude, self.diffusivity)):
            raise ValueError("amplitude and diffusivity must be numbers")
        if type(self.mode) is not int:
            raise ValueError("mode must be an integer")
        # Apply the solver's own bounds before starting any simulation.
        KolmogorovForcing(amplitude=self.amplitude, mode=self.mode)
        replace(
            DNS_CONFIG,
            diffusivity=self.diffusivity,
            dt=DNS_CONFIG.dt / self.dns_substeps,
        )


def read_plan(path: Path) -> tuple[dict, dict[str, Case]]:
    plan = json.loads(path.read_text())
    seeds = plan["seeds"]
    if not seeds or any(
        type(s) is not int or s not in VALIDATION_SEED_RANGE for s in seeds
    ):
        raise ValueError("only validation seeds are permitted")
    if len(set(seeds)) != len(seeds):
        raise ValueError("duplicate seed")
    for name in ("cnn", "cno"):
        validate_sha256_digest(plan["checkpoints_sha256"][name])
    cases = {name: Case(**fields) for name, fields in plan["cases"].items()}
    if any(not name.isidentifier() for name in cases):
        raise ValueError("case names must be identifiers")
    if not cases or len(set(cases.values())) != len(cases):
        raise ValueError("expected distinct cases")
    return plan, cases


def load_models(cnn: Path, cno: Path, expected: dict):
    with torch.random.fork_rng(devices=[]):
        model = ConvolutionalTendencyOperator().eval()
    counts = {
        "cnn": parameter_count(),
        "cno": sum(p.numel() for p in model.parameters()),
    }
    params = {}
    for name, path in (("cnn", cnn), ("cno", cno)):
        p, _ = load_frozen(path, expected[name])
        if (
            p.shape != (counts[name],)
            or p.dtype != jnp.float32
            or not np.isfinite(p).all()
        ):
            raise ValueError(f"invalid {name} parameters")
        params[name] = p
    return params, {"cnn": apply_closure, "cno": make_torch_closure(model)}


def make_rollouts(stepper, closures, steps):
    def learned(closure):
        def checked(p, x):
            # A NaN passed to the Torch callback would abort every other method.
            return jax.lax.cond(jnp.isfinite(x).all(), lambda: closure(p, x), lambda: x)

        return jax.jit(
            lambda p, x: closure_rollout(stepper, p, x, steps, closure=checked)
        )

    return {
        **{name: learned(closure) for name, closure in closures.items()},
        "no_closure": jax.jit(lambda _, x: no_closure_rollout(stepper, x, steps)),
        "dynamic": jax.jit(
            lambda _, x: smagorinsky_rollout(stepper, x, steps, dynamic=True)
        ),
    }


def transfer_rates(stepper, reference, params, closures):
    """Signed shell rates on the same filtered DNS inputs for every correction."""
    rates = {}
    for name, closure in closures.items():
        result = shared_state_transfer(
            stepper, params.get(name), reference, closure=closure
        )
        rates[name] = result["cnn_mean_rate"]
        rates["dns"] = result["reference_mean_rate"]
    rates["no_closure"] = [0.0] * len(rates["dns"])
    return {"steps": result["steps"], "rates": rates}


def evaluate_seeds(
    seeds, *, case_name, case, forcing, solver, dns, checkpoints, cache_dir, progress
) -> list[dict]:
    params, closures = load_models(*checkpoints)
    stepper = ForcedVorticityStepper(solver, forcing)
    generate = cached_references(
        cache_dir, dns, forcing, case.steps, substeps=case.dns_substeps
    )
    rollouts = make_rollouts(stepper, closures, case.steps)
    corrections = {
        **closures,
        "dynamic": lambda _, x: dynamic_smagorinsky_tendency(
            x, domain_extent=solver.domain_extent
        ),
    }
    rows = []
    for seed in seeds:
        started = perf_counter()
        reference, cache = generate(seed)
        target = np.asarray(reference.targets)
        methods = {}
        for name, run in rollouts.items():
            prediction = np.asarray(run(params.get(name), reference.initial_coarse))
            methods[name] = score(prediction, target, case.mode)
        transfer = transfer_rates(stepper, reference, params, corrections)
        row = {
            "seed": seed,
            "reference": cache,
            "methods": methods,
            "transfer": transfer,
        }
        write_json(progress / f"{seed}.json", row)
        rows.append(row)
        print(
            f"{case_name} seed {seed} in {perf_counter() - started:.1f}s, cache hit={cache['hit']}",
            flush=True,
        )

    return rows


def run_case(
    case_name: str, case: Case, plan: dict, args: argparse.Namespace, output: Path
) -> dict:
    seeds = plan["seeds"]
    forcing = KolmogorovForcing(amplitude=case.amplitude, mode=case.mode)
    solver = replace(SOLVER_CONFIG, diffusivity=case.diffusivity)
    dns = replace(
        DNS_CONFIG,
        diffusivity=case.diffusivity,
        dt=DNS_CONFIG.dt / case.dns_substeps,
    )
    progress = output / "seeds"
    progress.mkdir(parents=True)
    evaluate = partial(
        evaluate_seeds,
        case_name=case_name,
        case=case,
        forcing=forcing,
        solver=solver,
        dns=dns,
        checkpoints=(args.cnn, args.cno, plan["checkpoints_sha256"]),
        cache_dir=args.cache,
        progress=progress,
    )
    if args.workers == 1:
        rows = evaluate(seeds)
    else:
        # Spawn independent JAX runtimes. Keep all methods for a seed together.
        batches = [seeds[i :: args.workers] for i in range(args.workers)]
        with ProcessPoolExecutor(
            max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            rows = [row for group in pool.map(evaluate, batches) for row in group]
        rows.sort(key=lambda row: seeds.index(row["seed"]))
    metrics, pairs = summarise(rows, seeds)
    report = {
        "case": case_name,
        "split": "validation",
        "forcing": asdict(forcing),
        "solver": asdict(solver),
        "dns": asdict(dns),
        "dns_substeps": case.dns_substeps,
        "steps": case.steps,
        "final_start": PILOT_WINDOW_START
        if case.steps == PILOT_STEPS
        else case.steps - PILOT_STEPS + 1,
        "checkpoints_sha256": plan["checkpoints_sha256"],
        "per_seed": rows,
        "metrics": metrics,
        "paired_errors": pairs,
    }
    write_json(output / "evaluation.json", report)
    print(json.dumps(metrics, indent=2), flush=True)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--case", nargs="+", required=True)
    parser.add_argument("--cnn", type=Path, required=True)
    parser.add_argument("--cno", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument(
        "--workers", type=int, default=1, help="independent seed processes per case"
    )
    args = parser.parse_args()
    output = Path(os.environ["EXP_OUT"])
    plan, cases = read_plan(args.config)
    if len(set(args.case)) != len(args.case) or set(args.case) - cases.keys():
        parser.error("select distinct cases from the configuration")
    if not 1 <= args.workers <= len(plan["seeds"]):
        parser.error("workers must be between one and the number of seeds")
    metrics = {}
    for name in args.case:
        result = run_case(name, cases[name], plan, args, output / name)
        metrics.update({f"{name}_{k}": v for k, v in result.items()})
    write_json(output / "metrics.json", metrics)


if __name__ == "__main__":
    main()
