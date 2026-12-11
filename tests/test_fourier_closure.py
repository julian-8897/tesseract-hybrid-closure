"""Coverage and differentiation for the experimental full-band closure."""

import jax
import jax.numpy as jnp
import numpy as np
import torch

from tesseract_hybrid_closure.closure import initial_parameters, make_torch_closure
from tesseract_hybrid_closure.configs import SolverConfig
from tesseract_hybrid_closure.forced_operator_test import score_structure
from tesseract_hybrid_closure.fourier_closure import FourierTendencyOperator
from tesseract_hybrid_closure.losses import closure_rollout
from tesseract_hybrid_closure.solver import CoarseVorticityStepper


def test_fno_rollout_routes_gradients_to_high_fourier_modes() -> None:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model = FourierTendencyOperator()
    closure = make_torch_closure(model)
    params = jnp.asarray(initial_parameters(model))
    stepper = CoarseVorticityStepper(SolverConfig(dt=0.002))
    state = jax.random.normal(jax.random.key(19), (1, 64, 64), dtype=jnp.float32)

    def loss(p):
        prediction = closure_rollout(stepper, p, state, 2, closure=closure)
        return jnp.mean(prediction**2)

    value, gradient = jax.value_and_grad(loss)(params)
    assert np.isfinite(value)
    assert gradient.shape == params.shape
    assert np.isfinite(gradient).all()
    start = 0
    for name, parameter in model.named_parameters():
        end = start + parameter.numel()
        if name == "blocks.0.weights":
            modes = np.asarray(gradient[start:end]).reshape(parameter.shape)
            assert np.linalg.norm(modes[24, 0, ...]) > 0
            break
        start = end
    else:
        raise AssertionError("the first block has no learned Fourier weights")


def test_structure_metric_detects_phase_error_with_identical_spectrum() -> None:
    x = np.arange(64) * 2 * np.pi / 64
    wave = np.broadcast_to(np.cos(24 * x), (251, 1, 64, 64))
    score = score_structure(-wave, wave)
    np.testing.assert_allclose(score["high_shell_nmse"], 4.0, rtol=1e-12)
    assert max(score["amplitude_error_by_shell"]) == 0.0


def test_targeted_residual_keeps_the_linear_response_at_large_scales() -> None:
    from tesseract_hybrid_closure.forced_operator_residual import (
        build_residual,
        linear_correction,
    )

    x = jnp.arange(64, dtype=jnp.float32) * (2 * jnp.pi / 64)
    low = jnp.broadcast_to(jnp.cos(4 * x), (1, 64, 64))
    high = jnp.broadcast_to(jnp.cos(24 * x), (1, 64, 64))
    gain = jnp.full((64, 33), -2.0)
    correction = build_residual(lambda p, omega: p * omega, gain)
    result = correction(jnp.float32(3.0), low + high)
    expected = linear_correction(gain, low + high) + 3.0 * high
    np.testing.assert_allclose(result, expected, atol=2e-5, rtol=1e-5)


def test_frozen_cnn_keeps_the_field_gradient() -> None:
    from tesseract_hybrid_closure.closure import apply_closure
    from tesseract_hybrid_closure.forced_operator_hybrid import frozen_cnn

    params = jnp.asarray(initial_parameters())
    state = jax.random.normal(jax.random.key(25), (1, 64, 64), dtype=jnp.float32)
    fixed_output, fixed_pullback = jax.vjp(frozen_cnn(params), state)
    cnn_output, cnn_pullback = jax.vjp(lambda x: apply_closure(params, x), state)
    np.testing.assert_array_equal(fixed_output, cnn_output)
    np.testing.assert_array_equal(fixed_pullback(state)[0], cnn_pullback(state)[0])
