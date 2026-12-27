"""Numerical invariant tests for forced-flow spectral ablations and diagnostics."""

import json

import jax.numpy as jnp
import numpy as np
import pytest

from tesseract_hybrid_closure.forced_diagnostics import (
    _shell_power_and_cross,
    band_error_decomposition,
    high_pass_tendency,
    physical_fidelity,
)
from tesseract_hybrid_closure.forced_mixed_gate import (
    CASES,
    DISTANCE,
    LONG_CNO,
    SEEDS,
    compare,
    export_diagnostics,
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

    # Suppress only the mean and the two selected radial shells, preserving phase elsewhere.
    filtered = high_pass_tendency(field, 0, notch56=True)
    freq = np.fft.fftfreq(64) * 64
    shells = np.rint(np.hypot(freq[:, None], freq[None, :]))
    expected = np.fft.fft2(np.asarray(field, dtype=np.float64))
    expected[:, np.isin(shells, [0, 5, 6])] = 0
    np.testing.assert_allclose(
        filtered, np.fft.ifft2(expected).real, atol=1e-6, rtol=1e-6
    )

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


@pytest.fixture
def mixed_gate_inputs(tmp_path):
    roots = tuple(tmp_path / name for name in ("candidate", "short", "long"))
    candidate, short, long = roots
    for case in CASES:
        for root in (candidate, long if case == "long" else short):
            is_candidate = root == candidate
            arms = {
                "cno_hp12": {"base": "cno", "high_pass": 12},
                **(
                    {"cnn_hp12": {"base": "cnn", "high_pass": 12}}
                    if is_candidate
                    else {"dynamic": {"base": "dynamic", "high_pass": None}}
                ),
            }
            report = {
                "case": case,
                "split": "validation",
                "forcing": {
                    "amplitude": 0.5 if case == "a050" else 1.0,
                    "mode": 8 if case == "k8" else 4,
                },
                "solver": {"dt": 0.002},
                "dns": {"dt": 0.001 if case == "long" else 0.002},
                "dns_substeps": 2 if case == "long" else 1,
                "steps": 5000 if case == "long" else 500,
                "arms": arms,
                "checkpoints_sha256": {},
                "per_seed": [],
            }
            for seed in reversed(SEEDS) if is_candidate else SEEDS:
                report["per_seed"].append(
                    {
                        "seed": seed,
                        "reference": {"key": f"key-{seed}", "sha256": f"digest-{seed}"},
                        "dns_final": {
                            "enstrophy_spectrum": [1.0] * 33,
                            "energy_spectrum": [1.0] * 33,
                        },
                        "methods": {
                            arm: {
                                "finite": True,
                                "final_large_nmse": 1.05 if is_candidate else 1.0,
                            }
                            for arm in arms
                        },
                        "fidelity": {
                            arm: {
                                "finite": True,
                                "final_enstrophy_spectrum": [1000.0]
                                + [1.2 if is_candidate and arm == "cno_hp12" else 2.0]
                                * 21
                                + [1000.0] * 11,
                                "final_energy_ratio": 0.9,
                                "final_enstrophy_ratio": 1.1,
                            }
                            for arm in arms
                        },
                    }
                )
            directory = root / case
            directory.mkdir(parents=True)
            (directory / "diagnostics.json").write_text(json.dumps(report))
    return roots


def test_mixed_gate_matches_seeds_and_replays_archived_controls(
    mixed_gate_inputs, tmp_path
):
    candidate, short, long = mixed_gate_inputs
    report, metrics = compare(candidate, short, long)
    assert report["passed"]
    assert metrics["gate_passed"] == 1
    assert metrics["mixed_cno_hp12_long_paired_distance_wins"] == 8
    assert metrics["mixed_cnn_hp12_long_paired_distance_wins"] == 0
    assert metrics[f"long_mixed_cno_hp12_median_{DISTANCE}"] == pytest.approx(
        np.log(1.2)
    )
    long_rows = report["cases"]["long"]["per_seed"]
    assert [row["seed"] for row in long_rows] == list(SEEDS)
    assert set(long_rows[0]["methods"]) == {
        "mixed_cnn_hp12",
        "mixed_cno_hp12",
        "frozen_cno_hp12",
        "dynamic",
    }
    archive = tmp_path / "archive"
    archived_candidate = tmp_path / "archived-candidate"
    export_diagnostics(short, long, archive)
    export_diagnostics(candidate, candidate, archived_candidate, candidate=True)
    with pytest.raises(FileExistsError):
        export_diagnostics(short, long, archive)
    replay, replay_metrics = compare(archived_candidate, archive, archive)
    assert replay["cases"] == report["cases"]
    assert replay_metrics == metrics


def test_long_cno_gate_pairs_and_archives_single_epoch(mixed_gate_inputs, tmp_path):
    previous, short, long = mixed_gate_inputs
    candidate = tmp_path / "epoch-2"
    for case in CASES:
        report = json.loads((previous / case / "diagnostics.json").read_text())
        report["arms"] = {"cno_hp0": {"base": "cno", "high_pass": 0}}
        report["checkpoints_sha256"] = {"cno": "epoch-2"}
        for row in report["per_seed"]:
            for field in ("methods", "fidelity"):
                row[field] = {"cno_hp0": row[field]["cno_hp12"]}
        path = candidate / case / "diagnostics.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(report))

    kwargs = {"previous_candidate": previous}
    report, metrics = compare(candidate, short, long, **kwargs)
    assert report["passed"]
    assert set(report["decisions"]) == {LONG_CNO}
    assert report["checkpoints_sha256"]["candidate"] == {"cno": "epoch-2"}
    assert metrics[f"{LONG_CNO}_long_paired_distance_wins"] == 8
    assert set(report["cases"]["long"]["medians"]) == {
        LONG_CNO,
        "mixed_cnn_hp12",
        "mixed_cno_hp12",
        "frozen_cno_hp12",
        "dynamic",
    }

    archive = tmp_path / "archive"
    export_diagnostics(candidate, candidate, archive, long_cno=True)
    replay, replay_metrics = compare(archive, short, long, **kwargs)
    assert replay["cases"] == report["cases"]
    assert replay_metrics == metrics

    path = previous / "long" / "diagnostics.json"
    previous_report = json.loads(path.read_text())
    previous_report["per_seed"][0]["reference"]["sha256"] = "unpaired"
    path.write_text(json.dumps(previous_report))
    with pytest.raises(
        ValueError, match="long, seed 10023: DNS reference sha256 mismatch"
    ):
        compare(candidate, short, long, **kwargs)


@pytest.mark.parametrize(
    ("case", "changes", "failed_check"),
    [
        ("long", {"spectrum": 2.0}, "long_paired_distance"),
        ("long", {"spectrum": 1.99}, "long_median_distance"),
        ("long", {"ratio": 1.101}, "long_median_final_enstrophy_ratio"),
        ("k8", {"nmse": 1.051}, "k8_median_final_large_nmse"),
        ("nominal", {"finite": False}, "all_finite"),
    ],
)
def test_mixed_gate_rejects_independent_failure_modes(
    mixed_gate_inputs, case, changes, failed_check
):
    candidate, _, _ = mixed_gate_inputs
    path = candidate / case / "diagnostics.json"
    report = json.loads(path.read_text())
    for row in report["per_seed"][: 3 if changes.get("spectrum") == 2.0 else None]:
        fidelity = row["fidelity"]["cno_hp12"]
        if "spectrum" in changes:
            fidelity["final_enstrophy_spectrum"] = [changes["spectrum"]] * 33
        if "ratio" in changes:
            fidelity["final_enstrophy_ratio"] = changes["ratio"]
        if "nmse" in changes:
            row["methods"]["cno_hp12"]["final_large_nmse"] = changes["nmse"]
        if "finite" in changes:
            row["methods"]["cnn_hp12"] = {"finite": False, "first_nonfinite_step": 10}
    path.write_text(json.dumps(report))

    result, metrics = compare(*mixed_gate_inputs)
    decision = result["decisions"]["mixed_cno_hp12"]
    assert not result["passed"]
    assert metrics["gate_passed"] == 0
    if failed_check == "all_finite":
        assert not decision["all_finite"]
    else:
        assert not decision["checks"][failed_check]
        assert sum(not passed for passed in decision["checks"].values()) == 1


def test_mixed_gate_rejects_mismatched_dns_and_seeds(mixed_gate_inputs):
    candidate, _, _ = mixed_gate_inputs
    path = candidate / "long" / "diagnostics.json"
    report = json.loads(path.read_text())
    report["per_seed"][0]["reference"]["sha256"] = "other-digest"
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="DNS reference sha256 mismatch"):
        compare(*mixed_gate_inputs)

    report["per_seed"][0]["seed"] = report["per_seed"][1]["seed"]
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="10016–10023 exactly once"):
        compare(*mixed_gate_inputs)


@pytest.mark.parametrize("source", ["candidate", "baseline"])
def test_mixed_gate_rejects_checkpoint_changes_between_cases(mixed_gate_inputs, source):
    candidate, _, long = mixed_gate_inputs
    root = candidate if source == "candidate" else long
    path = root / "long" / "diagnostics.json"
    report = json.loads(path.read_text())
    report["checkpoints_sha256"] = {"cno": "other-checkpoint"}
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match=f"{source} checkpoint digests differ"):
        compare(*mixed_gate_inputs)


def test_frozen_adapters_start_at_hp0_and_preserve_corner_modes():
    from tesseract_hybrid_closure.forced_adapters import build_adapters

    def base(weight, omega):
        return weight * omega

    x = jnp.asarray(
        np.random.default_rng(42).standard_normal((1, 64, 64)), dtype=jnp.float32
    )
    params, closures = build_adapters(jnp.float32(1), base)
    freq = np.fft.fftfreq(64) * 64
    shell = np.rint(np.hypot(freq[:, None], freq[None, :]))
    for name, fn in closures.items():
        p = params[name]
        np.testing.assert_array_equal(fn(p, x), high_pass_tendency(x, 0))
        y = fn(p + 0.01, x)
        assert y.shape == x.shape and y.dtype == x.dtype and np.isfinite(y).all()
        assert abs(float(y.mean())) < 1e-6
        spec = radial_spectra(np.asarray(y)).enstrophy[0]
        raw = radial_spectra(np.asarray(x)).enstrophy[0]
        np.testing.assert_allclose(spec[33:], raw[33:], rtol=1e-5, atol=1e-7)
        assert not np.array_equal(y, fn(p, x))
    selected = closures["static"](params["static"].at[4].set(-1), x)
    reference = np.fft.fft2(np.asarray(x, dtype=float))
    reference[:, (shell == 0) | (shell == 5)] = 0
    np.testing.assert_allclose(
        selected, np.fft.ifft2(reference).real, rtol=1e-6, atol=1e-6
    )


def test_phase_lock_uses_parent_state_direction_and_full_magnitude():
    from tesseract_hybrid_closure.forced_adapters import phase_locked_residual

    rng = np.random.default_rng(42)
    parent, delta = np.fft.rfft2(rng.normal(size=(2, 1, 64, 64))).astype(np.complex64)
    parent[0, 2, 4] = 0
    parent[0, 0, 3] = 1
    delta[0, 0, 3] = -1000
    dt = 0.002
    locked = np.asarray(
        phase_locked_residual(jnp.asarray(parent), jnp.asarray(delta), dt)
    )
    freq = np.fft.fftfreq(64) * 64
    shell = np.rint(np.hypot(freq[:, None], np.arange(33)))
    active = (shell >= 1) & (shell <= 12) & (np.abs(parent) > 0)
    full = parent.astype(np.complex128) + dt * delta.astype(np.complex128)
    expected = np.abs(full[active]) * np.exp(
        1j * np.angle(parent[active].astype(np.complex128))
    )
    assert locked.dtype == np.complex64 and np.isfinite(locked).all()
    np.testing.assert_array_equal(locked[~active], delta[~active])
    np.testing.assert_allclose(
        (parent + dt * locked)[active], expected, rtol=1e-6, atol=1e-6
    )
