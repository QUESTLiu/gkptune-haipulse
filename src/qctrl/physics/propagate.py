"""Piecewise-constant unitary propagation."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from .expm import slot_expm


@jax.jit
def propagate(
    H_d: jnp.ndarray,
    H1: jnp.ndarray,
    H2: jnp.ndarray,
    controls: jnp.ndarray,
    dt: float,
) -> jnp.ndarray:
    """Step through `controls` (shape (N, 2)) with constant `dt`, return final unitary."""
    dim = H_d.shape[0]
    U_init = jnp.eye(dim, dtype=H_d.dtype)

    def step(U, c):
        H = H_d + c[0] * H1 + c[1] * H2
        return slot_expm(-1j * dt * H) @ U, None

    U_final, _ = jax.lax.scan(step, U_init, controls)
    return U_final


def propagate_trace(
    H_d: jnp.ndarray,
    H1: jnp.ndarray,
    H2: jnp.ndarray,
    controls: jnp.ndarray,
    dt: float,
) -> jnp.ndarray:
    """Same as `propagate` but returns the running unitary at each step, shape (N+1, dim, dim)."""
    dim = H_d.shape[0]
    U_init = jnp.eye(dim, dtype=H_d.dtype)

    def step(U, c):
        H = H_d + c[0] * H1 + c[1] * H2
        U_new = slot_expm(-1j * dt * H) @ U
        return U_new, U_new

    _, U_steps = jax.lax.scan(step, U_init, controls)
    return jnp.concatenate([U_init[None], U_steps], axis=0)
