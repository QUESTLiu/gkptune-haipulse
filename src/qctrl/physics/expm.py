"""Accurate matrix exponential for the slot propagators (fixes a JAX float32 error).

jax.scipy.linalg.expm scales A by 2^-s with s = floor(log2(|A|_1 / theta)) (theta = 3.93 for
complex64 Pade-7, 5.37 for complex128 Pade-13). With floor, the scaled norm can be up to
2 theta, outside the Pade bound. In complex64 the error then grows to ~2e-3 per slot just
below |A|_1 = 2 theta * 2^k (e.g. ~7.8: a CS slot at native T, |dt delta n| up to 7.8 at
cutoff 20). Over 200 slots this moved the v35c CS trace F by up to 3.4e-3
(analysis/certify/v35c/f32_probe.log). complex128 Pade-13 stays at ~1e-12.

`expm_accurate` uses ceil (scaled norm <= theta, inside the bound), calls the JAX expm on
the scaled matrix (which then does no squaring) and squares s times itself. Below theta it
is the JAX expm exactly. (Removing the trace first was tried: no better in float32.) Same
cost as JAX expm up to one extra squaring; differentiable (s is piecewise constant).

`set_expm_mode("accurate")` makes `slot_expm` (used by qctrl.physics.propagate, the
sigma_x-block solver with expm_impl "jax", and engine.lindblad_propagator) use it; the
default "jax" keeps the old numbers bit for bit. The mode is read at trace time:
set it before the first jitted call (set_expm_mode clears the JAX caches to be safe).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.scipy.linalg import expm as _jax_expm

_THETA = {"32": 3.925724783138660, "64": 5.371920351148152}  # JAX's own Pade bounds
_MODE = {"expm": "jax"}
EXPM_MODES = ("jax", "accurate")


def expm_accurate(A: jnp.ndarray, max_squarings: int = 16) -> jnp.ndarray:
    """exp(A) for (..., n, n) with ceil scaling (see module doc)."""
    if A.ndim > 2:
        return jax.vmap(lambda M: expm_accurate(M, max_squarings))(
            A.reshape(-1, *A.shape[-2:])
        ).reshape(A.shape)
    wide = A.dtype in (jnp.complex128, jnp.float64)
    theta = _THETA["64" if wide else "32"]
    norm = jax.lax.stop_gradient(jnp.max(jnp.sum(jnp.abs(A), axis=-2)))
    s = jnp.clip(jnp.ceil(jnp.log2(jnp.maximum(norm, 1e-30) / theta)), 0, max_squarings)
    R = _jax_expm(A / (2.0**s).astype(A.dtype), max_squarings=0)  # norm <= theta: no squaring

    def _square(M):
        return jnp.dot(M, M, precision=jax.lax.Precision.HIGHEST)

    def sq(R, i):
        return jax.lax.cond(i < s, _square, lambda M: M, R), None

    R, _ = jax.lax.scan(sq, R, jnp.arange(max_squarings, dtype=s.dtype))
    return R


def set_expm_mode(mode: str) -> None:
    """'jax' (old, default) or 'accurate' for every slot exponential (see module doc)."""
    if mode not in EXPM_MODES:
        raise ValueError(f"expm mode {mode!r} not in {EXPM_MODES}")
    if _MODE["expm"] != mode:
        _MODE["expm"] = mode
        jax.clear_caches()


def get_expm_mode() -> str:
    return _MODE["expm"]


def slot_expm(A: jnp.ndarray) -> jnp.ndarray:
    """exp(A) of one slot generator with the current mode (read at trace time)."""
    return expm_accurate(A) if _MODE["expm"] == "accurate" else _jax_expm(A)
