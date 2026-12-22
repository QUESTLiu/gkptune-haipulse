"""Exact closed-form trace F of a CD pulse (no matrix exponentials, no Fock cutoff).

H_+ = delta a†a + eta s (Ox X + Oy P) with piecewise-constant controls is a driven oscillator:
U_+ = (phase) exp(-i delta T a†a) D(beta), with

    beta = -i (eta s / 2) sum_k dt sinc_k (Ox_k + i Oy_k) exp(i delta t_k),

t_k = slot centre, sinc_k = sin(delta dt / 2) / (delta dt / 2): the exact slot integral of
exp(i delta t). U_- = Pi U_+ Pi, so against the frame target exp(-i delta T a†a) U_CD(x), the
trace F on qubit x {n < K} depends only on e = beta - x:

    F = | mean_{n<K} <n|D(e)|n> |,   <n|D(e)|n> = exp(-|e|^2 / 2) L_n(|e|^2).

This is the same physics as the block solver with an infinite Fock space (tests:
tests/test_cd_exact.py); it is used as a fast training loss. Validation stays on the solver.
"""

from __future__ import annotations

import jax.numpy as jnp


def cd_beta(pulse, dt, drive, drift, delta0, eta):
    """Displacement beta of pulse (n, 2) with slot dt. drive, drift scale the hardware."""
    n = pulse.shape[0]
    d = delta0 * drift
    t = (jnp.arange(n) + 0.5) * dt
    z = pulse[:, 0] + 1j * pulse[:, 1]
    half = d * dt / 2
    return -0.5j * eta * drive * dt * (jnp.sin(half) / half) * jnp.sum(z * jnp.exp(1j * d * t))


def mean_diag_displacement(e, K):
    """mean_{n<K} <n|D(e)|n> (Laguerre recurrence, stable for the small |e| that matter)."""
    a = jnp.abs(e) ** 2
    prev, cur = jnp.ones_like(a), 1.0 - a
    total = prev
    if K > 1:
        total = total + cur
    for n in range(1, K - 1):
        prev, cur = cur, ((2 * n + 1 - a) * cur - n * prev) / (n + 1)
        total = total + cur
    return jnp.exp(-a / 2) * total / K


def cd_trace_F(pulse, dt, x, drive, drift, delta0, eta, K):
    """Trace F of pulse against the frame target U_CD(x) on qubit x {n < K}."""
    return jnp.abs(mean_diag_displacement(cd_beta(pulse, dt, drive, drift, delta0, eta) - x, K))
