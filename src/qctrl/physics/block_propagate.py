"""Exact sigma_x-block propagation for sigma_x-conditioned gates (CD, CS).

If H = I_q (x) A + sigma_x (x) B (ancilla first, joint index q * c + n), then H is block
diagonal in the sigma_x eigenbasis: H = |+><+| (x) (A + B) + |-><-| (x) (A - B). So the
2c x 2c propagation splits into two c x c ones, U = |+><+| (x) U_+ + |-><-| (x) U_-.

CD (cd_v2): A = delta a†a, B = eta (Omega_x X + Omega_y P). The motional parity
Pi = (-1)^n commutes with a†a and anticommutes with X and P, so H_- = Pi H_+ Pi and
U_- = Pi U_+ Pi: ONE c x c chain gives the full unitary (~8x fewer flops than 2c x 2c).
CS (S_x, S_y are parity-even) has no such shortcut: both blocks are propagated.

CR (eq2_cr_v1): sigma_x X and sigma_y P are not sigma_x-block diagonal, but every term of
H = delta a†a + g (u0 sigma_x X + u1 sigma_y Q(phi0)) flips the ancilla and changes n by +-1
(or neither), so H commutes with Pi = sigma_z (x) (-1)^n, for any phi0, also after truncation.
The two Pi sectors are c x c blocks, so the same two-chain cost as CS. The second sector
equals the first with u1 -> -u1, so there is no parity-style one-chain shortcut for one pulse.

Exact (no approximation): the result equals `propagate` up to float round-off.
"""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np

from .expm import slot_expm


def sigma_x_blocks(H, cutoff: int, tol: float = 1e-6):
    """(H_plus, H_minus) c x c blocks of a sigma_x-block-diagonal H, or None if it is not."""
    H = np.asarray(H)
    c = int(cutoff)
    h00, h01, h10, h11 = H[:c, :c], H[:c, c:], H[c:, :c], H[c:, c:]
    scale = max(1.0, float(np.abs(H).max()))
    if np.abs(h00 - h11).max() > tol * scale or np.abs(h01 - h10).max() > tol * scale:
        return None
    return h00 + h01, h00 - h01


def parity_signs(cutoff: int) -> np.ndarray:
    """(-1)^n, n = 0..c-1."""
    return np.where(np.arange(int(cutoff)) % 2 == 0, 1.0, -1.0)


def _parity_related(Hp, Hm, cutoff: int, tol: float = 1e-6) -> bool:
    s = parity_signs(cutoff)
    scale = max(1.0, float(np.abs(Hp).max()))
    return bool(np.abs(Hm - s[:, None] * Hp * s[None, :]).max() <= tol * scale)


def block_to_full(U_plus: jnp.ndarray, U_minus: jnp.ndarray) -> jnp.ndarray:
    """|+><+| (x) U_+ + |-><-| (x) U_- in the computational (sigma_z) basis, ancilla first."""
    s = 0.5 * (U_plus + U_minus)
    d = 0.5 * (U_plus - U_minus)
    return jnp.block([[s, d], [d, s]])


_PADE7 = (17297280.0, 8648640.0, 1995840.0, 277200.0, 25200.0, 1512.0, 56.0, 1.0)
_THETA7 = 3.925724783138660  # Pade-7 norm bound JAX uses for complex64


def expm_fixed(A: jnp.ndarray, max_squarings: int = 8) -> jnp.ndarray:
    """vmap-friendly matrix exponential of (..., n, n).

    jax.scipy.linalg.expm picks the Pade order with lax.switch and squares inside lax.cond;
    under vmap both become selects, so all Pade orders and all 16 squarings are computed
    (~12x slower on CPU in our test). Here: always Pade-7 (the order JAX uses for complex64
    at the largest norms) after scaling the L1 norm below 3.93 (ceil, at least as accurate
    as JAX), and a fixed-length squaring scan. Valid while ||A||_1 <= 3.93 * 2**max_squarings
    (~1000 for 8; our slots are < ~100).
    """
    n = A.shape[-1]
    norm = jnp.max(jnp.sum(jnp.abs(A), axis=-2), axis=-1)
    s = jnp.clip(jnp.ceil(jnp.log2(jnp.maximum(norm, 1e-30) / _THETA7)), 0, max_squarings)
    A = A / (2.0**s)[..., None, None].astype(A.dtype)
    b = _PADE7
    eye = jnp.eye(n, dtype=A.dtype)
    A2 = A @ A
    A4 = A2 @ A2
    A6 = A4 @ A2
    U = A @ (b[7] * A6 + b[5] * A4 + b[3] * A2 + b[1] * eye)
    V = b[6] * A6 + b[4] * A4 + b[2] * A2 + b[0] * eye
    R = jnp.linalg.solve(V - U, V + U)

    def sq(R, i):
        return jnp.where((i < s)[..., None, None], R @ R, R), None

    R, _ = jax.lax.scan(sq, R, jnp.arange(max_squarings))
    return R


def propagate_blocks(
    Hd_b: jnp.ndarray,
    H1_b: jnp.ndarray,
    H2_b: jnp.ndarray,
    controls: jnp.ndarray,
    dt,
    remat: bool = False,
    expm_impl: str = "jax",
) -> jnp.ndarray:
    """Piecewise-constant propagation of a stack of blocks.

    Hd_b, H1_b, H2_b: (nb, c, c). controls: (N, 2). Returns (nb, c, c).
    remat=True wraps the slot step in jax.checkpoint: the backward pass keeps only the
    carry U_k per slot and recomputes each expm, instead of storing all expm internals.
    expm_impl: "jax" (jax.scipy expm, per block; best without vmap) or "fixed"
    (expm_fixed; use when the solver is vmapped over samples).
    """
    nb, c, _ = Hd_b.shape
    U0 = jnp.broadcast_to(jnp.eye(c, dtype=Hd_b.dtype), (nb, c, c))

    def step(U, ctl):
        A = (-1j * dt * (Hd_b + ctl[0] * H1_b + ctl[1] * H2_b)).astype(U.dtype)
        # jax expm: python loop over blocks, not vmap (vmapped jax expm computes every branch)
        fixed = expm_impl == "fixed"
        E = expm_fixed(A) if fixed else jnp.stack([slot_expm(A[k]) for k in range(nb)])
        return E @ U, None

    if remat:
        step = jax.checkpoint(step)
    U, _ = jax.lax.scan(step, U0, controls)
    return U


def make_block_solver(
    H_d, H1, H2, cutoff: int, remat: bool = False, use_parity: bool = True, expm_impl="jax"
) -> tuple[Callable, dict] | None:
    """Solver (controls, dt, drive, drift) -> full 2c x 2c unitary for
    H = drift * H_d + drive * (u0 H1 + u1 H2), or None if H is not sigma_x-block-diagonal.

    Same unitary as qctrl.physics.propagate(drift*H_d, drive*H1, drive*H2, controls, dt).
    """
    parts = [sigma_x_blocks(M, cutoff) for M in (H_d, H1, H2)]
    if any(p is None for p in parts):
        return None
    dtype = jnp.asarray(H_d).dtype
    parity = use_parity and all(_parity_related(p, m, cutoff) for p, m in parts)
    if parity:
        Hd_b, H1_b, H2_b = (jnp.asarray(p[0][None], dtype=dtype) for p in parts)
        sgn = jnp.asarray(parity_signs(cutoff), dtype=dtype)
    else:
        Hd_b, H1_b, H2_b = (jnp.asarray(np.stack([p, m]), dtype=dtype) for p, m in parts)

    def solve(controls, dt, drive=1.0, drift=1.0):
        Ub = propagate_blocks(
            drift * Hd_b, drive * H1_b, drive * H2_b, controls, dt, remat, expm_impl
        )
        if parity:
            Up = Ub[0]
            Um = sgn[:, None] * Up * sgn[None, :]
        else:
            Up, Um = Ub[0], Ub[1]
        return block_to_full(Up, Um)

    return solve, {"parity": parity, "n_blocks": 1 if parity else 2, "block_dim": int(cutoff)}


def parity_sector_indices(cutoff: int) -> tuple[np.ndarray, np.ndarray]:
    """Joint indices q * c + n of the two sectors of Pi = sigma_z (x) (-1)^n."""
    c = int(cutoff)
    even = (np.arange(2 * c) // c + np.arange(2 * c) % c) % 2 == 0
    return np.flatnonzero(even), np.flatnonzero(~even)


def make_parity_sector_solver(
    H_d, H1, H2, cutoff: int, remat: bool = False, expm_impl: str = "jax", tol: float = 1e-6
) -> tuple[Callable, dict] | None:
    """Solver with the signature of make_block_solver for H that commutes with Pi (CR).

    Returns None if a term of H mixes the two sectors. Same unitary as
    qctrl.physics.propagate(drift*H_d, drive*H1, drive*H2, controls, dt) up to round-off.
    """
    i0, i1 = parity_sector_indices(cutoff)
    Hs = [np.asarray(M) for M in (H_d, H1, H2)]
    for M in Hs:
        if np.abs(M[np.ix_(i0, i1)]).max() > tol * max(1.0, float(np.abs(M).max())):
            return None
    dtype = jnp.asarray(H_d).dtype
    Hd_b, H1_b, H2_b = (
        jnp.asarray(np.stack([M[np.ix_(i0, i0)], M[np.ix_(i1, i1)]]), dtype=dtype) for M in Hs
    )
    order = jnp.asarray(np.argsort(np.concatenate([i0, i1])))
    c = int(cutoff)

    def solve(controls, dt, drive=1.0, drift=1.0):
        Ub = propagate_blocks(
            drift * Hd_b, drive * H1_b, drive * H2_b, controls, dt, remat, expm_impl
        )
        zero = jnp.zeros((c, c), dtype=Ub.dtype)
        U = jnp.block([[Ub[0], zero], [zero, Ub[1]]])  # sector order
        return U[order][:, order]  # back to the joint index

    return solve, {"parity_sectors": True, "n_blocks": 2, "block_dim": c}


def make_full_solver(H_d, H1, H2, remat: bool = False, expm_impl: str = "jax") -> Callable:
    """Reference 2c x 2c solver with the same signature (optionally with slot remat)."""
    Hd, A1, A2 = (jnp.asarray(M)[None] for M in (H_d, H1, H2))

    def solve(controls, dt, drive=1.0, drift=1.0):
        return propagate_blocks(drift * Hd, drive * A1, drive * A2, controls, dt, remat, expm_impl)[
            0
        ]

    return solve
