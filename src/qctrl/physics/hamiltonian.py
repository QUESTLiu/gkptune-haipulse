"""Hybrid qubit-oscillator Hamiltonians.

Four models registered:

  - eq2_cr_v1 (CR target):
      H_d = Delta * I_q (x) (a_dag a)
      H1  = g_eff * sigma_x (x) X
      H2  = g_eff * sigma_y (x) Q(phi0)

  - cd_v1 (CD target, used by HyPulse for direct conditional displacement):
      H_d = Delta * I_q (x) (a_dag a)
      H1  = sigma_x (x) X        (driven by Omega_x)
      H2  = sigma_x (x) P        (driven by Omega_p)
    sigma_x conditioning matches HyPulse's CD target convention
    (|+><+| ⊗ D(alpha) + |-><-| ⊗ D(-alpha) in the sigma_x eigenbasis).

  - cd_v2 (CD target, standard trapped-ion spin-dependent force):
      H_d = Delta * I_q (x) (a_dag a)
      H1  = eta * sigma_x (x) X  (driven by Omega_x, laser Rabi quadrature)
      H2  = eta * sigma_x (x) P  (driven by Omega_y)
    Equal to cd_v1 with controls Omega = c_cd_v1 / eta.

  - cs_v1 (CS target, Heisenberg controlled-squeezing per Katz et al. PRX Q 4, 030311):
      H_d = Delta * I_q (x) (a_dag a)
      H1  = (eta^2 / 4) * sigma_x (x) S_y    where S_y = i(a^2 - a_dag^2)   (driven by Omega_y)
      H2  = (eta^2 / 4) * sigma_x (x) S_x    where S_x = a^2 + a_dag^2      (driven by Omega_x)
    sigma_x conditioning, matched to U_CS = |+><+| ⊗ S(z) + |-><-| ⊗ S(-z), z = r e^{i*phi}.
    Note channel order in the JSON is [Omega_y, Omega_x] — Omega_y is the FIRST control.

All builders return `(H_d, (H1, H2), ops)`.  Dispatch via `build_hamiltonian(name, ...)`.
"""

from __future__ import annotations

from collections.abc import Callable

import jax.numpy as jnp

from .operators import HybridOps, build_ops, control_h2


def build_model(
    cutoff: int,
    delta: float,
    g_eff: float,
    phi0: float,
    dtype=jnp.complex64,
    **kwargs,  # registry compat: silently ignore extras (e.g. unused 'alpha' for CD)
) -> tuple[jnp.ndarray, tuple[jnp.ndarray, jnp.ndarray], HybridOps]:
    """eq2_cr_v1: hybrid qubit-cavity Hamiltonian used for CR pulse synthesis."""
    ops = build_ops(cutoff, dtype=dtype)
    H_d = delta * ops.n_op
    H1 = g_eff * ops.sx_X
    H2 = g_eff * control_h2(ops, phi0)
    return H_d, (H1, H2), ops


def build_model_cd_v1(
    *,
    cutoff: int,
    delta: float,
    dtype=jnp.complex64,
    **ignored,  # registry compat: swallow eq2_cr_v1-only kwargs (g_eff, phi0)
) -> tuple[jnp.ndarray, tuple[jnp.ndarray, jnp.ndarray], HybridOps]:
    """cd_v1: drift Δ·I⊗a†a + drives σ_x⊗X (Ω_x), σ_x⊗P (Ω_p).

    Single drive frame, σ_x-conditioned cavity drive — what HyPulse uses to GRAPE
    conditional-displacement pulses. The qubit conditioning is in the σ_x eigenbasis
    (paired with the σ_x CD target convention `|+><+| ⊗ D(α) + |-><-| ⊗ D(-α)`).
    No qubit-cavity coupling term (cf. eq2_cr_v1).
    """
    ops = build_ops(cutoff, dtype=dtype)
    H_d = delta * ops.n_op
    H1 = ops.sx_X  # sigma_x (x) X
    H2 = ops.sx @ ops.P  # sigma_x (x) P
    return H_d, (H1, H2), ops


def build_model_cd_v2(
    *,
    cutoff: int,
    delta: float,
    eta: float,
    dtype=jnp.complex64,
    **ignored,
) -> tuple[jnp.ndarray, tuple[jnp.ndarray, jnp.ndarray], HybridOps]:
    """cd_v2: standard trapped-ion spin-dependent force with explicit eta.

    H = Δ a†a + (η Ω_x / 2) σ_x (a + a†) + (η Ω_y / 2) σ_x i(a† − a)
      = Δ a†a + η Ω_x σ_x⊗X + η Ω_y σ_x⊗P        (X, P as in build_ops)

    Controls are the laser Rabi quadratures Ω_x, Ω_y (rad/µs). Same unitaries
    as cd_v1 with controls Ω = c_cd_v1 / η, but an eta error now acts on the
    gate.
    """
    ops = build_ops(cutoff, dtype=dtype)
    H_d = delta * ops.n_op
    H1 = eta * ops.sx_X
    H2 = eta * (ops.sx @ ops.P)
    return H_d, (H1, H2), ops


def build_model_cs_v1(
    *,
    cutoff: int,
    delta: float,
    eta_sq: float | None = None,
    eta: float | None = None,
    dtype=jnp.complex64,
    **ignored,  # registry compat
) -> tuple[jnp.ndarray, tuple[jnp.ndarray, jnp.ndarray], HybridOps]:
    """cs_v1: Heisenberg controlled-squeezing (Katz et al., PRX Q 4, 030311).

    H_d = Δ · I⊗a†a
    H1  = (η²/4) · σ_x ⊗ S_y    where S_y = i(a² − a†²)    (driven by Ω_y)
    H2  = (η²/4) · σ_x ⊗ S_x    where S_x = a² + a†²        (driven by Ω_x)

    Pass either eta_sq directly or eta (will be squared). Channel order matches
    the HyPulse JSON `hamiltonian.controls` = [Omega_y, Omega_x].
    """
    if eta_sq is None:
        if eta is None:
            raise ValueError("cs_v1 requires either eta_sq or eta in builder kwargs")
        eta_sq = float(eta) ** 2
    g_factor = float(eta_sq) / 4.0

    real_dtype = jnp.zeros(1, dtype=dtype).real.dtype
    sqrt_diag = jnp.sqrt(jnp.arange(1, cutoff, dtype=real_dtype))
    a = jnp.diag(sqrt_diag, k=1).astype(dtype)
    a_dag = a.conj().T
    aa = a @ a
    adag_adag = a_dag @ a_dag
    Sx_m = aa + adag_adag  # a² + a†²
    Sy_m = 1j * (aa - adag_adag)  # i(a² − a†²)
    sx_mat = jnp.array([[0.0, 1.0], [1.0, 0.0]], dtype=dtype)

    ops = build_ops(cutoff, dtype=dtype)
    H_d = delta * ops.n_op
    H1 = g_factor * jnp.kron(sx_mat, Sy_m)  # drives Omega_y
    H2 = g_factor * jnp.kron(sx_mat, Sx_m)  # drives Omega_x
    return H_d, (H1, H2), ops


HAMILTONIAN_REGISTRY: dict[str, Callable] = {
    "eq2_cr_v1": build_model,
    "cd_v1": build_model_cd_v1,
    "cd_v2": build_model_cd_v2,
    "cs_v1": build_model_cs_v1,
}


def build_hamiltonian(model_name: str, **kwargs):
    """Dispatch to a registered Hamiltonian builder by name.

    All builders accept (cutoff, delta, dtype, ...) as keyword args and return
    `(H_d, (H1, H2), ops)`. Model-specific kwargs are forwarded unchanged.
    """
    if model_name not in HAMILTONIAN_REGISTRY:
        raise ValueError(
            f"unknown Hamiltonian model {model_name!r}; available: {sorted(HAMILTONIAN_REGISTRY)}"
        )
    return HAMILTONIAN_REGISTRY[model_name](**kwargs)
