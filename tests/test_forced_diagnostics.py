"""Numerical invariant tests for forced-flow spectral ablations and diagnostics."""

import jax.numpy as jnp
import numpy as np
import pytest

from tesseract_hybrid_closure.forced_diagnostics import (
    _shell_power_and_cross,
    band_error_decomposition,
    high_pass_tendency,
    physical_fidelity,
)
from tesseract_hybrid_closure.spectra import radial_spectra


def test_high_pass_tendency_zeros_low_shells_preserves_high_shells_and_is_idempotent():
    rng = np.random.default_rng(42)
    field = jnp.asarray(rng.standard_normal((1, 64, 64)), dtype=jnp.float32) + 3.5

    # Cutoff 0 removes only the mean vorticity mode.
    hp0 = high_pass_tendency(field, 0)
    assert hp0.shape == field.shape
    assert hp0.dtype == jnp.float32
    assert np.isfinite(np.asarray(hp0)).all()
    assert abs(float(jnp.mean(hp0))) < 1e-5
    spec_raw = radial_spectra(np.asarray(field)).enstrophy[0]
    spec_hp0 = radial_spectra(np.asarray(hp0)).enstrophy[0]
    assert spec_hp0[0] < 1e-10
    np.testing.assert_allclose(spec_hp0[1:], spec_raw[1:], rtol=1e-5, atol=1e-6)

    # Cutoff 12 zeros shells 0..12 and preserves shells >= 13 exactly.
    hp12 = high_pass_tendency(field, 12)
    spec_hp12 = radial_spectra(np.asarray(hp12)).enstrophy[0]
    assert np.max(spec_hp12[:13]) < 1e-10
    np.testing.assert_allclose(spec_hp12[13:], spec_raw[13:], rtol=1e-5, atol=1e-6)

    # Projection is idempotent.
    np.testing.assert_allclose(
        np.asarray(high_pass_tendency(hp12, 12)),
        np.asarray(hp12),
        rtol=1e-6,
        atol=1e-6,
    )


def test_band_error_decomposition_separates_amplitude_and_phase_exactly():
    x = 2 * np.pi * np.arange(64) / 64
    low = np.cos(4 * x)
    high = np.cos(24 * x)
    target = np.broadcast_to(low + high, (500, 1, 64, 64)).astype(np.float64)

    # Pure amplitude doubling in low mode, pure sign flip (pi phase shift) in high mode.
    pred = np.broadcast_to(2.0 * low - high, (500, 1, 64, 64)).astype(np.float64)
    split = band_error_decomposition(pred, target, start_step=251)

    assert split["large"]["amplitude_nmse"] == pytest.approx(1.0, rel=1e-6)
    assert split["large"]["phase_nmse"] == pytest.approx(0.0, abs=1e-12)
    assert split["large"]["phase_fraction"] == pytest.approx(0.0, abs=1e-12)

    assert split["high"]["amplitude_nmse"] == pytest.approx(0.0, abs=1e-12)
    assert split["high"]["phase_nmse"] == pytest.approx(4.0, rel=1e-6)
    assert split["high"]["phase_fraction"] == pytest.approx(1.0, rel=1e-6)

    assert split["all"]["amplitude_nmse"] + split["all"]["phase_nmse"] == pytest.approx(
        split["all"]["total_nmse"], rel=1e-12
    )


def test_shell_power_and_cross_matches_exact_one_step_enstrophy_increment():
    rng = np.random.default_rng(7)
    omega_star = rng.standard_normal((5, 1, 64, 64)).astype(np.float32)
    q_model = rng.standard_normal((5, 1, 64, 64)).astype(np.float32)
    q_dns = rng.standard_normal((5, 1, 64, 64)).astype(np.float32)
    dt = 0.002

    audit = _shell_power_and_cross(omega_star, q_model, q_dns, dt)
    z_star = radial_spectra(omega_star).enstrophy[:, 0, :33].mean(axis=0)
    z_next = radial_spectra(omega_star + dt * q_model).enstrophy[:, 0, :33].mean(axis=0)
    expected_rate = (z_next - z_star) / dt
    observed_rate = np.add(audit["linear_rate_by_shell"], audit["quad_rate_by_shell"])
    np.testing.assert_allclose(observed_rate, expected_rate, rtol=1e-5, atol=1e-6)


def test_physical_fidelity_invariants_and_nonfinite_handling():
    rng = np.random.default_rng(11)
    target = rng.standard_normal((500, 1, 64, 64)).astype(np.float32)
    target -= target.mean(axis=(-2, -1), keepdims=True)

    exact = physical_fidelity(
        target, target, forcing_mode=4, sample_stride=25, final_start=251
    )
    assert exact["finite"] is True
    assert exact["max_abs_mean_vorticity"] < 1e-6
    assert exact["final_energy_ratio"] == pytest.approx(1.0, rel=1e-12)
    assert exact["final_enstrophy_ratio"] == pytest.approx(1.0, rel=1e-12)
    assert exact["final_distribution"]["wasserstein_1"] == pytest.approx(0.0, abs=1e-12)
    assert len(exact["timeseries"]["steps"]) == 20

    broken = target.copy()
    broken[41, 0, 0, 0] = np.nan
    assert physical_fidelity(
        broken, target, forcing_mode=4, sample_stride=25, final_start=251
    ) == {"finite": False, "first_nonfinite_step": 42}
