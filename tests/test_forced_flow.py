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


def test_substepped_dns_reference_matches_physical_time_and_isolates_cache(tmp_path):
    from dataclasses import replace

    from tesseract_hybrid_closure.forced_cache import cached_references
    from tesseract_hybrid_closure.forced_flow import forced_reference_generator

    forcing = KolmogorovForcing()
    dns_full = DNSConfig(dt=0.002, vorticity_amplitude=20)
    dns_half = replace(dns_full, dt=0.001)
    steps = 10
    full = forced_reference_generator(dns_full, forcing, steps, split="validation")(
        10016
    )
    sub = forced_reference_generator(
        dns_half, forcing, steps, split="validation", substeps=2
    )(10016)
    np.testing.assert_array_equal(sub.initial_coarse, full.initial_coarse)
    assert sub.targets.shape == full.targets.shape
    assert sub.targets.dtype == jnp.float32
    assert np.isfinite(np.asarray(sub.targets)).all()
    # Both advance to the same physical times t = k * 0.002 over 10 coarse steps.
    np.testing.assert_allclose(
        np.asarray(sub.targets), np.asarray(full.targets), rtol=1e-4, atol=1e-3
    )

    _, info_full = cached_references(tmp_path, dns_full, forcing, steps, substeps=1)(
        10016
    )
    _, info_sub = cached_references(tmp_path, dns_half, forcing, steps, substeps=2)(
        10016
    )
    assert info_full["key"] != info_sub["key"]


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


def test_validation_cache_matches_direct_dns_and_rejects_stale_data(
    tmp_path, monkeypatch
):
    from tesseract_hybrid_closure import forced_cache
    from tesseract_hybrid_closure.forced_cache import cached_references
    from tesseract_hybrid_closure.forced_flow import forced_reference_generator

    dns = DNSConfig(dt=0.002, vorticity_amplitude=20)
    forcing = KolmogorovForcing()
    # Independent float32 FFT executions can differ. Capture the actual DNS
    # result before serialisation so both paths must preserve every bit.
    generated = []

    def capture(*args, **kwargs):
        run = forced_reference_generator(*args, **kwargs)

        def generate(seed):
            generated.append(run(seed))
            return generated[-1]

        return generate

    monkeypatch.setattr(forced_cache, "forced_reference_generator", capture)
    generate = cached_references(tmp_path, dns, forcing, 2)
    read = cached_references(tmp_path, dns, forcing, 2, read_only=True)
    with pytest.raises(FileNotFoundError):
        read(10016)
    first, miss = generate(10016)
    second, hit = read(10016)
    (direct,) = generated
    assert not miss["hit"] and hit["hit"]
    for reference in (first, second):
        np.testing.assert_array_equal(reference.initial_coarse, direct.initial_coarse)
        np.testing.assert_array_equal(reference.targets, direct.targets)
    with pytest.raises(ValueError, match="validation"):
        generate(9999)
    _, other = cached_references(tmp_path, dns, KolmogorovForcing(amplitude=2.0), 2)(
        10016
    )
    assert other["key"] != hit["key"]
    path = tmp_path / f"{hit['key']}.npz"
    with np.load(path, allow_pickle=False) as data:
        payload = dict(data)
    payload["targets"][0, 0, 0, 0] += 1
    np.savez(path, **payload)
    with pytest.raises(ValueError, match="integrity"):
        generate(10016)


def test_validation_scores_keep_time_windows_and_shells_disjoint():
    from tesseract_hybrid_closure.forced_metrics import score

    x = 2 * np.pi * np.arange(64) / 64
    low, high = np.cos(4 * x), np.cos(24 * x)
    target = np.broadcast_to(low + high, (500, 1, 64, 64))
    prediction = target.copy()
    prediction[250:] = high - low
    result = score(prediction, target, 4)
    assert result["mse_30"] == 0
    assert result["high_shell_nmse"] == pytest.approx(0, abs=1e-12)
    assert result["prefix_total_nmse"] == pytest.approx(1.0)
    assert result["final_total_nmse"] == pytest.approx(2.0)
    assert result["final_large_nmse"] == pytest.approx(4.0)

    # In a longer run the last 500 states can have different error and phase
    # from the fixed 500-step prefix. Double only the forced mode's amplitude.
    extended = np.broadcast_to(low + high, (1000, 1, 64, 64))
    changed = extended.copy()
    changed[500:] = 2 * low - high
    long = score(changed, extended, 4)
    assert long["prefix_total_nmse"] == 0
    assert long["final_forced_shell_log_error"] == pytest.approx(np.log(4))
    assert long["final_high_nmse"] == pytest.approx(4.0)
    assert long["final_large_nmse"] == pytest.approx(1.0)
    assert long["final_total_nmse"] == pytest.approx(2.5)

    prediction[397, 0, 0, 0] = np.nan
    assert score(prediction, target, 4) == {
        "finite": False,
        "first_nonfinite_step": 398,
    }


def test_validation_pairs_include_ties_and_never_select_finite_survivors():
    from tesseract_hybrid_closure.forced_metrics import summarise

    def valid(value):
        return {"finite": True, "mse_30": value}

    rows = [
        {"seed": 10016, "methods": {"cnn": valid(1), "cno": valid(1), "bad": valid(0)}},
        {
            "seed": 10017,
            "methods": {"cnn": valid(3), "cno": valid(2), "bad": {"finite": False}},
        },
    ]
    metrics, pairs = summarise(rows, [10016, 10017])
    assert metrics["bad_finite_count"] == 1
    assert "bad_median_mse_30" not in metrics
    assert metrics["cnn_median_mse_30"] == 2
    assert pairs == {"cnn_vs_cno": {"mse_30": {"wins": 0, "losses": 1, "ties": 1}}}
    with pytest.raises(ValueError, match="each configured seed"):
        summarise(rows[:1], [10016, 10017])


def test_refinement_preserves_initial_shear_and_analytical_decay():
    from tesseract_hybrid_closure.forced_refinement import refined_rollout

    dns = DNSConfig(dt=0.002, diffusivity=0.00025)
    forcing = KolmogorovForcing()
    steps = 10
    k = forcing.mode
    y = np.arange(dns.num_points) * dns.domain_extent / dns.num_points
    initial = np.broadcast_to(2 * np.cos(k * y), (1, dns.num_points, dns.num_points))
    start, states = refined_rollout(dns, forcing, steps)(
        jnp.asarray(initial, dtype=jnp.float32)
    )
    decay = forcing.drag + dns.diffusivity * k**2
    t = steps * dns.dt
    amplitude = (
        2 * np.exp(-decay * t) + k * forcing.amplitude * np.expm1(-decay * t) / decay
    )
    coarse = initial[..., ::4, ::4]
    assert states.shape == (steps, 1, 64, 64)
    assert states.dtype == jnp.float32
    assert np.isfinite(states).all()
    np.testing.assert_allclose(start, coarse, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(states[-1], coarse * amplitude / 2, rtol=1e-4, atol=1e-5)


def test_mixed_training_windows_alternate_start_steps_and_use_training_split(
    monkeypatch,
):
    from types import SimpleNamespace

    from tesseract_hybrid_closure import forced_mixed

    generations = []
    sampled = []

    def reference_generator(config, forcing, steps, *, split, substeps):
        generations.append((config.dt, forcing, steps, split, substeps))

        def generate(seed):
            sampled.append((seed, steps))
            return SimpleNamespace(targets=jnp.arange(1, steps + 1))

        return generate

    monkeypatch.setattr(forced_mixed, "forced_reference_generator", reference_generator)
    window = forced_mixed.mixed_training_windows(30)
    assert generations == [
        (0.001, KolmogorovForcing(), 280, "train", 2),
        (0.001, KolmogorovForcing(), 4530, "train", 2),
    ]
    assert list(forced_mixed.TRAIN_SEEDS) == list(range(800, 976))
    for seed, start in ((800, 250), (801, 4500), (974, 250), (975, 4500)):
        np.testing.assert_array_equal(window(seed), np.arange(start, start + 31))
    with pytest.raises(ValueError, match="outside"):
        window(10016)
    assert sampled == [(800, 280), (801, 4530), (974, 280), (975, 4530)]


def test_mixed_closure_filters_tendency_and_backpropagates_through_projection():
    from tesseract_hybrid_closure.forced_mixed import projected_closure

    phase = 2 * np.pi * np.arange(64) / 64
    low = jnp.broadcast_to(jnp.asarray(np.cos(12 * phase), jnp.float32), (1, 64, 64))
    high = jnp.broadcast_to(jnp.asarray(np.cos(13 * phase), jnp.float32), (1, 64, 64))
    project = projected_closure(lambda p, omega: p[0] * omega + p[1] * high)
    params = jnp.array([2.0, 3.0])
    np.testing.assert_allclose(jax.jit(project)(params, low), 3 * high, atol=1e-5)
    gradient = jax.jit(jax.grad(lambda p: jnp.mean(project(p, low) * high)))(params)
    np.testing.assert_allclose(gradient, [0.0, 0.5], atol=1e-6)


def test_long_cno_schedule_and_adam_continuity(monkeypatch):
    import optax

    from tesseract_hybrid_closure import forced_long_cno, forced_operator_test
    from tesseract_hybrid_closure.constants import LEARNING_RATE

    assert forced_long_cno.EPOCHS == (
        ((1, 16), (5, 32), (30, 128)),
        ((60, 176),),
        ((120, 176),),
    )

    def rollout(_stepper, params, initial, unroll, *, closure):
        return jnp.broadcast_to(closure(params, initial), (unroll,))

    def window(seed):
        return jnp.full((121,), seed - 799, dtype=jnp.float32)

    def closure(params, _):
        return params[0]

    monkeypatch.setattr(forced_operator_test, "closure_rollout", rollout)
    closures = {"cno": closure}
    initial = jnp.array([0.5], dtype=jnp.float32)
    default = {"cno": initial}
    explicit = default.copy()
    default_history = forced_operator_test.train_pair(
        default, closures, window=window, max_updates=17
    )
    explicit_history = forced_operator_test.train_pair(
        explicit, closures, window=window, max_updates=17, epochs=forced_long_cno.EPOCHS
    )
    assert default_history == explicit_history
    assert [(row["seed"], row["unroll"]) for row in default_history] == [
        *((seed, 1) for seed in range(800, 816)),
        (816, 5),
    ]
    np.testing.assert_array_equal(default["cno"], explicit["cno"])

    epochs = (((1, 1), (5, 1)), ((60, 2),), ((120, 2),))
    snapshots = []

    def save_epoch(index, params, rows):
        snapshots.append((index, params["cno"], [row["seed"] for row in rows]))

    forced_operator_test.train_pair(
        {"cno": initial}, closures, window=window, epochs=epochs, on_epoch=save_epoch
    )
    optimiser = optax.adam(LEARNING_RATE)
    value, state = initial, optimiser.init(initial)
    for index, (epoch, params, seeds) in enumerate(snapshots, start=1):
        assert epoch == index
        assert seeds == [800, 801]
        for target in (1, 2):
            update, state = optimiser.update(2 * (value - target), state, value)
            value = optax.apply_updates(value, update)
        np.testing.assert_allclose(params, value, atol=1e-7, rtol=0)
    assert len(snapshots) == 3

    # Splitting one pass for frozen probes must preserve both seed order and Adam.
    split = {"cno": initial}
    states = {"cno": optimiser.init(initial)}
    whole = split.copy()
    forced_operator_test.train_pair(
        whole, closures, window=window, epochs=(((120, 4),),)
    )
    for start in (800, 802):
        rows = forced_operator_test.train_pair(
            split,
            closures,
            window=window,
            first_seed=start,
            states=states,
            epochs=(((120, 2),),),
        )
        assert [row["seed"] for row in rows] == [start, start + 1]
    np.testing.assert_array_equal(whole["cno"], split["cno"])
    assert int(states["cno"][0].count) == 4
