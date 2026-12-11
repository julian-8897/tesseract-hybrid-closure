"""JAX reverse-mode bridge for PyTorch scalar SGS closures."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

import jax
import jax.numpy as jnp
from torch import nn

from .torch_closure import (
    ScalarTendencyCNN,
    initial_parameters,
    parameter_count,
    torch_forward,
    torch_vjp,
)

Closure = Callable[[jax.Array, jax.Array], jax.Array]


def make_torch_closure(model: nn.Module | None = None) -> Closure:
    """Bind a module to the existing flattened-parameter JAX/PyTorch boundary."""
    forward = partial(torch_forward, model=model)
    transpose = partial(torch_vjp, model=model)

    @jax.custom_vjp
    def apply(params_flat: jax.Array, omega: jax.Array) -> jax.Array:
        output_spec = jax.ShapeDtypeStruct(omega.shape, jnp.float32)
        return jax.pure_callback(
            forward, output_spec, params_flat, omega, vmap_method="sequential"
        )

    def apply_fwd(params_flat, omega):
        return apply(params_flat, omega), (params_flat, omega)

    def apply_bwd(residuals, cotangent):
        params_flat, omega = residuals
        result_spec = (
            jax.ShapeDtypeStruct(params_flat.shape, jnp.float32),
            jax.ShapeDtypeStruct(omega.shape, jnp.float32),
        )
        return jax.pure_callback(
            transpose,
            result_spec,
            params_flat,
            omega,
            cotangent,
            vmap_method="sequential",
        )

    apply.defvjp(apply_fwd, apply_bwd)
    return apply


apply_closure = make_torch_closure()

__all__ = [
    "ScalarTendencyCNN",
    "apply_closure",
    "initial_parameters",
    "parameter_count",
]
