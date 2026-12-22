"""Target unitaries for the hybrid qubit-oscillator system."""

from __future__ import annotations

import math
from collections.abc import Callable

import jax.numpy as jnp
import jax.scipy.linalg as jla


def conditional_rotation(theta: float, cutoff: int, dtype=jnp.complex64) -> jnp.ndarray:
    """U = exp(-i*theta * sigma_z (x) a_dag a).

    Block-diagonal in the joint Fock basis under the convention sigma_z|0> = +1, |1> = -1:
    |0><0| (x) exp(-i*theta*n) + |1><1| (x) exp(+i*theta*n).

    Built directly from a phase exponential (the generator is diagonal), not via expm.
    """
    real_dtype = jnp.zeros(1, dtype=dtype).real.dtype
    n = jnp.arange(cutoff, dtype=real_dtype)
    phases_q0 = jnp.exp(-1j * theta * n)
    phases_q1 = jnp.exp(+1j * theta * n)
    diag = jnp.concatenate([phases_q0, phases_q1]).astype(dtype)
    return jnp.diag(diag)


def conditional_rotation_z(
    theta: float, cutoff: int, dtype=jnp.complex64, phi_ratio: float = 0.5
) -> jnp.ndarray:
    """U = CR(theta) x exp(-i phi sigma_z), phi = phi_ratio * theta.

    With the default phi = +theta/2 this is exp(-i theta sigma_z (n + 1/2)), the gate the
    drive reaches at every n (analysis/cr_target/, free-angle GRAPE: phi/theta = 0.497 +- 0.013).
    The qubit Z is tracked in software. Sign as in analysis/cr_target/free_phi_grape.py:
    q = 0 gets exp(-i theta (n + 1/2)), q = 1 gets exp(+i theta (n + 1/2)).
    phi_ratio = 0 is the old target `conditional_rotation`.
    """
    real_dtype = jnp.zeros(1, dtype=dtype).real.dtype
    n = jnp.arange(cutoff, dtype=real_dtype) + float(phi_ratio)
    diag = jnp.concatenate([jnp.exp(-1j * theta * n), jnp.exp(+1j * theta * n)]).astype(dtype)
    return jnp.diag(diag)


def conditional_displacement(alpha, cutoff: int, dtype=jnp.complex64) -> jnp.ndarray:
    """U_CD(alpha) = |+><+| ⊗ D(alpha) + |-><-| ⊗ D(-alpha)  (σ_x conditioned).

    Matches HyPulse's CD convention: the qubit is conditioned in the σ_x eigenbasis
    (|±> = (|0> ± |1>)/√2 with σ_x|±> = ±|±>); the cavity displaces by +α on the
    σ_x=+1 sector and by -α on the σ_x=-1 sector. Together this is the unitary
    U = exp(σ_x ⊗ (α a† − ᾱ a)), built via direct matrix exponentiation.

    Accepts real or complex alpha.
    """
    real_dtype = jnp.zeros(1, dtype=dtype).real.dtype
    sqrt_diag = jnp.sqrt(jnp.arange(1, cutoff, dtype=real_dtype))
    a = jnp.diag(sqrt_diag, k=1).astype(dtype)
    a_dag = a.conj().T
    sx_mat = jnp.array([[0.0, 1.0], [1.0, 0.0]], dtype=dtype)

    alpha_c = complex(alpha)
    generator = alpha_c * jnp.kron(sx_mat, a_dag) - alpha_c.conjugate() * jnp.kron(sx_mat, a)
    return jla.expm(generator)


def conditional_squeezing(
    r: float, cutoff: int, dtype=jnp.complex64, phi: float = 0.0
) -> jnp.ndarray:
    """U_CS = |+><+| ⊗ S(z) + |-><-| ⊗ S(-z), z = r * exp(i*phi)  (σ_x conditioned).

    Matches HyPulse's CS convention. Squeeze operator S(z) follows QuTiP's:
        S(z) = exp[½ (z̄ a² − z a†²)]
    so for σ_x conditioning,
        U_CS = exp(σ_x ⊗ ½ (z̄ a² − z a†²))
    Built via direct matrix exponentiation. Accepts real r and phi (defaults to phi=0).
    """
    real_dtype = jnp.zeros(1, dtype=dtype).real.dtype
    sqrt_diag = jnp.sqrt(jnp.arange(1, cutoff, dtype=real_dtype))
    a = jnp.diag(sqrt_diag, k=1).astype(dtype)
    a_dag = a.conj().T
    sx_mat = jnp.array([[0.0, 1.0], [1.0, 0.0]], dtype=dtype)

    z = float(r) * complex(math.cos(float(phi)), math.sin(float(phi)))
    gen_cavity = 0.5 * (z.conjugate() * (a @ a) - z * (a_dag @ a_dag))
    return jla.expm(jnp.kron(sx_mat, gen_cavity))


TARGET_REGISTRY: dict[str, Callable[..., jnp.ndarray]] = {
    "conditional_rotation": conditional_rotation,
    "conditional_rotation_z": conditional_rotation_z,
    "conditional_displacement": conditional_displacement,
    "conditional_squeezing": conditional_squeezing,
}


def build_target(name: str, cutoff: int, **kwargs) -> jnp.ndarray:
    if name not in TARGET_REGISTRY:
        raise ValueError(f"Unknown target {name!r}. Available: {sorted(TARGET_REGISTRY)}")
    return TARGET_REGISTRY[name](cutoff=cutoff, **kwargs)
