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
