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
from tesseract_hybrid_closure.forced_training import (
    SPECTRAL_SHELLS,
    high_shell_enstrophy,
    shell_masks,
    spectral_loss,
)
from tesseract_hybrid_closure.spectra import radial_spectra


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


def test_high_shell_loss_matches_reference_bins_and_has_finite_zero_gradient() -> None:
    fields = jax.random.normal(jax.random.key(0), (3, 1, 64, 64), dtype=jnp.float32)
    masks = shell_masks(64)
    expected = radial_spectra(np.asarray(fields)).enstrophy[..., SPECTRAL_SHELLS]
    np.testing.assert_allclose(high_shell_enstrophy(fields, masks), expected, rtol=1e-5)
    gradient = jax.grad(spectral_loss)(fields, fields, masks)
    np.testing.assert_array_equal(gradient, 0.0)
    perturbed_gradient = jax.grad(spectral_loss)(fields * 1.1, fields, masks)
    assert np.isfinite(perturbed_gradient).all()
    assert np.linalg.norm(perturbed_gradient) > 0


def test_forced_only_seed_ranges_are_disjoint_from_locked_splits() -> None:
    from tesseract_hybrid_closure.configs import seed_range_for_split
    from tesseract_hybrid_closure.forced_flow import (
        FORCED_SPLITS,
        KolmogorovForcing,
        forced_reference_generator,
    )

    locked = set()
    for split in ("train", "validation", "test"):
        locked |= set(seed_range_for_split(split))
    forced = [set(seeds) for seeds in FORCED_SPLITS.values()]
    assert all(seeds.isdisjoint(locked) for seeds in forced)
    assert forced[0].isdisjoint(forced[1])
    generate = forced_reference_generator(
        DNSConfig(), KolmogorovForcing(), 1, split="forced-test"
    )
    with pytest.raises(ValueError, match="outside"):
        generate(30000)
