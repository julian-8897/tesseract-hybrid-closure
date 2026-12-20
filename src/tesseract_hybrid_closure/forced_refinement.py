"""Check sensitivity of filtered reference fields to spatial refinement only."""

import argparse
import os
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import exponax as ex
import jax
import numpy as np

from .configs import DNSConfig
from .constants import NUM_SPATIAL_DIMS
from .data import band_limited_initial_condition, sharp_spectral_filter
from .forced_cache import cached_references
from .forced_flow import KolmogorovForcing
from .forced_metrics import score, summarise
from .forced_operator_test import DNS_CONFIG
from .forced_pilot import PILOT_STEPS
from .forced_training import write_json
from .generalisation import read_plan


def refined_rollout(dns: DNSConfig, forcing: KolmogorovForcing, steps: int):
    """Double the grid for this diagnostic, leaving the locked DNSConfig intact."""
    size = 2 * dns.num_points
    stepper = ex.stepper.KolmogorovFlowVorticity(
        num_spatial_dims=NUM_SPATIAL_DIMS,
        domain_extent=dns.domain_extent,
        num_points=size,
        dt=dns.dt,
        diffusivity=dns.diffusivity,
        order=dns.order,
        drag=-forcing.drag,
        injection_mode=forcing.mode,
        injection_scale=forcing.amplitude,
    )

    @jax.jit
    def rollout(initial):
        def step(field, _):
            field = stepper(field)
            return field, sharp_spectral_filter(field)

        # Re-sampling random noise at the new resolution would change the flow.
        fine = ex.map_between_resolutions(initial, size)
        _, targets = jax.lax.scan(step, fine, None, length=steps)
        return sharp_spectral_filter(fine), targets

    return rollout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    output = Path(os.environ["EXP_OUT"])
    plan, cases = read_plan(args.config)
    refinement = plan["refinement"]
    seeds = refinement["seeds"]
    if not seeds or len(set(seeds)) != len(seeds) or set(seeds) - set(plan["seeds"]):
        raise ValueError(
            "refinement seeds must be a distinct subset of validation seeds"
        )
    report, metrics = {}, {}
    for name in refinement["cases"]:
        case = cases[name]
        if case.steps != PILOT_STEPS:
            raise ValueError("reference refinement expects the 500-step cases")
        forcing = KolmogorovForcing(amplitude=case.amplitude, mode=case.mode)
        dns = replace(DNS_CONFIG, diffusivity=case.diffusivity)
        coarse = cached_references(args.cache, dns, forcing, case.steps, read_only=True)
        fine = refined_rollout(dns, forcing, case.steps)
        rows = []
        for seed in seeds:
            started = perf_counter()
            reference, cache = coarse(seed)
            initial, target = fine(band_limited_initial_condition(seed, dns))
            target = np.asarray(target)
            if not np.isfinite(target).all():
                raise FloatingPointError(f"nonfinite refined DNS on seed {seed}")
            result = score(np.asarray(reference.targets), target, case.mode)
            row = {
                "seed": seed,
                "reference": cache,
                "initial_max_abs_diff": float(
                    np.max(np.abs(initial - reference.initial_coarse))
                ),
                "methods": {"dns256": result},
            }
            rows.append(row)
            print(
                f"{name} refined seed {seed} in {perf_counter() - started:.1f}s",
                flush=True,
            )
        values, _ = summarise(rows, seeds)
        report[name] = {
            "dns": asdict(dns),
            "refined_size": 2 * dns.num_points,
            "forcing": asdict(forcing),
            "steps": case.steps,
            "per_seed": rows,
            "metrics": values,
        }
        metrics.update({f"{name}_{k}": v for k, v in values.items()})
    write_json(output / "refinement.json", report)
    write_json(output / "metrics.json", metrics)


if __name__ == "__main__":
    main()
