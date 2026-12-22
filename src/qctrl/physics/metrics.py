"""Fidelity and diagnostic metrics.

Two fidelities are exposed and they are NOT the same number:

- `process_fidelity`  = |Tr(U_target_dag U)|^2 / d^2  (the standard "average gate
  process fidelity" form). Use this for SAC reward shaping etc.
- `trace_fidelity`    = |Tr(U_target_dag U)|  / d     (the Hilbert-Schmidt /
  trace fidelity reported by qutip-qtrl as `result.fidelity`). Use this when
  cross-checking against qutip-qtrl outputs.

For unitary U they satisfy `process_fidelity = trace_fidelity^2`.
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp


@jax.jit
def process_fidelity(U: jnp.ndarray, U_target: jnp.ndarray) -> jnp.ndarray:
    """Standard process fidelity: |Tr(U_target_dag U)|^2 / d^2."""
    d = U.shape[0]
    overlap = jnp.einsum("ij,ij->", U_target.conj(), U)
    return (jnp.abs(overlap) ** 2) / (d * d)


@jax.jit
def trace_fidelity(U: jnp.ndarray, U_target: jnp.ndarray) -> jnp.ndarray:
    """Hilbert-Schmidt / trace fidelity: |Tr(U_target_dag U)| / d.

    This is what qutip-qtrl reports as `optimizer.result.fidelity`. For unitary
    U it equals sqrt(process_fidelity).
    """
    d = U.shape[0]
    overlap = jnp.einsum("ij,ij->", U_target.conj(), U)
    return jnp.abs(overlap) / d


@jax.jit
def avg_gate_fidelity(U: jnp.ndarray, U_target: jnp.ndarray) -> jnp.ndarray:
    """(d * F_proc + 1) / (d + 1)."""
    d = U.shape[0]
    return (d * process_fidelity(U, U_target) + 1.0) / (d + 1.0)


@jax.jit
def infidelity(U: jnp.ndarray, U_target: jnp.ndarray) -> jnp.ndarray:
    return 1.0 - process_fidelity(U, U_target)


def subspace_target(U_target: jnp.ndarray, cutoff: int, n_score: int | None = None) -> jnp.ndarray:
    """Target that scores only inputs with Fock n < n_score (qubit x {n < K}).

    trace_fidelity(U, subspace_target(U_t, c, K)) = |Tr(P U_t^dag U P)| / (2K), with P the
    projector on qubit x {n < K} (ancilla first: joint index = q * c + n). The columns
    (inputs) with n >= K are dropped and the rest scaled by c / K so the usual 1/d = 1/(2c)
    normalization becomes 1/(2K). Leakage of a low-n input to n >= K still costs fidelity
    (rows are kept). Works for channel_trace_fidelity too (target enters twice:
    |Tr(P U_t^dag U P)|^2 / (2K)^2 at gamma = 0). n_score None or >= c: U_target unchanged
    (bit-exact old metric).
    """
    if n_score is None or int(n_score) >= int(cutoff):
        return U_target
    n = jnp.arange(2 * int(cutoff)) % int(cutoff)
    w = jnp.where(n < int(n_score), float(cutoff) / float(n_score), 0.0)
    return U_target * w[None, :].astype(U_target.dtype)


def subspace_trace_fidelity(U: jnp.ndarray, U_target: jnp.ndarray, n_score: int) -> jnp.ndarray:
    """|Tr(P U_target^dag U P)| / (2 n_score), P = projector on qubit x {n < n_score}."""
    return trace_fidelity(U, subspace_target(U_target, U.shape[0] // 2, n_score))


@partial(jax.jit, static_argnames=("n_low",))
def leakage_to_high_fock(U: jnp.ndarray, n_low: int) -> jnp.ndarray:
    """Population that leaves Fock < n_low after evolving |q=0, n=0> by U."""
    dim = U.shape[0]
    cutoff = dim // 2
    psi0 = jnp.zeros(dim, dtype=U.dtype).at[0].set(1.0)
    psi = (U @ psi0).reshape(2, cutoff)
    return jnp.sum(jnp.abs(psi[:, n_low:]) ** 2)
