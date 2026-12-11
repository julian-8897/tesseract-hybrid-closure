"""Analytical forcing and drag check at both production resolutions."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tesseract_hybrid_closure.configs import DNSConfig, SolverConfig
from tesseract_hybrid_closure.forced_flow import (
    ForcedVorticityStepper,
    KolmogorovForcing,
)


@pytest.mark.parametrize("config", [SolverConfig(dt=0.002), DNSConfig(dt=0.002)])
def test_forced_stepper_matches_analytical_mode(
    config: SolverConfig | DNSConfig,
) -> None:
    forcing = KolmogorovForcing()
    stepper = ForcedVorticityStepper(config, forcing)
    n = config.num_points
    steps = 100
    initial = jnp.zeros((1, n, n), dtype=jnp.float32)
    result = jax.lax.fori_loop(0, steps, lambda _, state: stepper(state), initial)

    # For one shear mode advection vanishes, so only forcing and linear decay remain.
    y = np.arange(n) * config.domain_extent / n
    k = 2 * np.pi * forcing.mode / config.domain_extent
    decay = forcing.drag + config.diffusivity * k**2
    amplitude = k * forcing.amplitude * np.expm1(-decay * steps * config.dt) / decay
    expected = np.broadcast_to(amplitude * np.cos(k * y), result.shape)

    assert result.dtype == jnp.float32
    assert np.isfinite(result).all()
    np.testing.assert_allclose(result, expected, rtol=1e-4, atol=1e-5)
