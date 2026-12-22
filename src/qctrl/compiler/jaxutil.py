"""JAX matrix helpers (from analysis/effective_model/effsim.py)."""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp


@partial(jax.checkpoint, static_argnums=(1,))
def _taylor(X, order):
    eye = jnp.eye(X.shape[-1], dtype=X.dtype)
    E = eye + X / order
    for k in range(order - 1, 0, -1):
        E = eye + (X @ E) / k
    return E


def expm_taylor(X, n_sq, order=12):
    """exp(X 2^n_sq) for pre-scaled X (..., c, c): Taylor (Horner) then n_sq squarings."""
    E = _taylor(X, order)
    for _ in range(n_sq):
        E = E @ E
    return E


def prod_tree(E):
    """E (B, N, ...): ordered product E[N-1] ... E[0] along axis 1 by a pairwise tree."""
    while E.shape[1] > 1:
        if E.shape[1] % 2:
            eye = jnp.broadcast_to(jnp.eye(E.shape[-1], dtype=E.dtype), E[:, :1].shape)
            E = jnp.concatenate([E, eye], 1)
        E = E[:, 1::2] @ E[:, 0::2]
    return E[:, 0]
