"""Hybrid qubit-oscillator operators in JAX.

Hilbert ordering is qubit (x) oscillator throughout; the qubit is the LEFT factor.
sigma_z eigenvalues follow |0> -> +1, |1> -> -1.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp


@dataclass(frozen=True)
class HybridOps:
    cutoff: int
    dim: int
    I_q: jnp.ndarray
    I_m: jnp.ndarray
    sx: jnp.ndarray
    sy: jnp.ndarray
    sz: jnp.ndarray
    n_op: jnp.ndarray
    X: jnp.ndarray
    P: jnp.ndarray
    sx_X: jnp.ndarray
    sy_X: jnp.ndarray
    sy_P: jnp.ndarray
    sz_n: jnp.ndarray


def build_ops(cutoff: int, dtype=jnp.complex64) -> HybridOps:
    real_dtype = jnp.zeros(1, dtype=dtype).real.dtype

    I_q = jnp.eye(2, dtype=dtype)
    I_m = jnp.eye(cutoff, dtype=dtype)

    # a (lowering): a[n, n+1] = sqrt(n+1)
    sqrt_diag = jnp.sqrt(jnp.arange(1, cutoff, dtype=real_dtype))
    a = jnp.diag(sqrt_diag, k=1).astype(dtype)
    a_dag = a.conj().T

    n_m = a_dag @ a
    X_m = (a + a_dag) / 2
    P_m = (a - a_dag) / (2j)

    sx_q = jnp.array([[0, 1], [1, 0]], dtype=dtype)
    sy_q = jnp.array([[0, -1j], [1j, 0]], dtype=dtype)
    sz_q = jnp.array([[1, 0], [0, -1]], dtype=dtype)

    return HybridOps(
        cutoff=cutoff,
        dim=2 * cutoff,
        I_q=I_q,
        I_m=I_m,
        sx=jnp.kron(sx_q, I_m),
        sy=jnp.kron(sy_q, I_m),
        sz=jnp.kron(sz_q, I_m),
        n_op=jnp.kron(I_q, n_m),
        X=jnp.kron(I_q, X_m),
        P=jnp.kron(I_q, P_m),
        sx_X=jnp.kron(sx_q, X_m),
        sy_X=jnp.kron(sy_q, X_m),
        sy_P=jnp.kron(sy_q, P_m),
        sz_n=jnp.kron(sz_q, n_m),
    )


def control_h2(ops: HybridOps, phi: float) -> jnp.ndarray:
    """sigma_y (x) Q(phi), where Q(phi) = X cos(phi) + P sin(phi)."""
    return jnp.cos(phi) * ops.sy_X + jnp.sin(phi) * ops.sy_P
