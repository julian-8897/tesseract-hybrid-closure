"""Opt-in Kolmogorov-flow stepping and filtered DNS references."""

from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite

import exponax as ex
import jax
import jax.numpy as jnp

from .configs import DNSConfig, SolverConfig, seed_range_for_split
from .constants import DOMAIN_EXTENT, NUM_SPATIAL_DIMS
from .data import (
    ReferenceTrajectory,
    band_limited_initial_condition,
    sharp_spectral_filter,
)

FRESH_FORCED_SEEDS = range(30000, 30008)
# Forced-only confirmation seeds, disjoint from every locked split.
FORCED_TEST_SEEDS = range(31000, 31032)
FORCED_SPLITS = {
    "forced-validation": FRESH_FORCED_SEEDS,
    "forced-test": FORCED_TEST_SEEDS,
}


@dataclass(frozen=True)
class KolmogorovForcing:
    """Force the first velocity component with amplitude × sin(mode × y)."""

    amplitude: float = 1.0
    mode: int = 4
    drag: float = 0.1

    def __post_init__(self) -> None:
        if not isfinite(self.amplitude) or self.amplitude <= 0:
            raise ValueError("forcing amplitude must be finite and positive")
        if not isfinite(self.drag) or self.drag <= 0:
            raise ValueError("drag must be finite and positive")
        if not isinstance(self.mode, int) or not 1 <= self.mode <= 21:
            raise ValueError(
                "forcing mode must be resolved by the dealiased coarse grid"
            )


class ForcedVorticityStepper:
    """Use the same explicitly forced equation at DNS and LES resolutions."""

    def __init__(
        self, config: SolverConfig | DNSConfig, forcing: KolmogorovForcing
    ) -> None:
        if config.domain_extent != DOMAIN_EXTENT:
            raise ValueError("the forced-flow protocol uses a 2π periodic domain")
        self.config = config
        self._stepper = ex.stepper.KolmogorovFlowVorticity(
            num_spatial_dims=NUM_SPATIAL_DIMS,
            domain_extent=config.domain_extent,
            num_points=config.num_points,
            dt=config.dt,
            diffusivity=config.diffusivity,
            order=config.order,
            drag=-forcing.drag,
            injection_mode=forcing.mode,
            injection_scale=forcing.amplitude,
        )

    def __call__(self, omega: jax.Array) -> jax.Array:
        size = self.config.num_points
        if omega.shape != (1, size, size):
            raise ValueError(f"omega must have shape (1, {size}, {size})")
        if omega.dtype != jnp.float32:
            raise TypeError("omega must have dtype float32")
        return self._stepper(omega)


def forced_reference_generator(
    config: DNSConfig,
    forcing: KolmogorovForcing,
    num_steps: int,
    *,
    split: str,
    substeps: int = 1,
) -> Callable[[int], ReferenceTrajectory]:
    """Compile one scan for all independent trajectories in a split."""
    if num_steps <= 0:
        raise ValueError("num_steps must be positive")
    if type(substeps) is not int or substeps < 1:
        raise ValueError("substeps must be a positive integer")
    allowed_seeds = FORCED_SPLITS.get(split) or seed_range_for_split(split)
    stepper = ForcedVorticityStepper(config, forcing)

    @jax.jit
    def rollout(initial: jax.Array) -> jax.Array:
        def step(state: jax.Array, _: None) -> tuple[jax.Array, jax.Array]:
            next_state = state
            for _ in range(substeps):
                next_state = stepper(next_state)
            return next_state, sharp_spectral_filter(next_state)

        _, targets = jax.lax.scan(step, initial, None, length=num_steps)
        return targets

    def generate(seed: int) -> ReferenceTrajectory:
        if seed not in allowed_seeds:
            raise ValueError(f"seed {seed} is outside the {split!r} split")
        initial = band_limited_initial_condition(seed, config)
        return ReferenceTrajectory(
            initial_coarse=sharp_spectral_filter(initial),
            targets=rollout(initial),
        )

    return generate
