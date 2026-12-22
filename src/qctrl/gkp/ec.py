"""Ideal GKP error correction: Gaussian displacement noise, Steane-type (q, p) syndromes,
nearest-lattice decoder, logical error per round (numpy only, no pulses).

Units: GKP q, p units (``q = (a + a^dag)/sqrt2``, ``[q, p] = i``); code peaks every
``sqrt(pi)`` in q and p, logical shift ``sqrt(pi)``, stabilizer shift ``2 sqrt(pi)``.

Model of one round (all ideal operations, pure-state Monte-Carlo trajectories)
------------------------------------------------------------------------------
1. Noise: random displacement ``exp(i v q) exp(-i u p)``, ``u, v ~ N(0, sigma^2)``
   independent (shift q by u, p by v).
2. q syndrome: Steane-type measurement of ``q mod sqrt(pi)`` with an ideal SUM gate,
   ideal homodyne and a finite-energy GKP ancilla ``|+_L>`` of parameter ``delta_anc``.
   Exact Kraus operator (diagonal in q):  ``K_m = phi_a(m - q)``, ``m`` real,
   ``int dm K_m^dag K_m = 1``, with ``phi_a`` the normalized q-wavefunction of the
   ancilla (a comb of peaks every sqrt(pi), peak width ~ delta_anc, envelope ~ 1/delta_anc).
   The outcome density is ``p(m) = int |phi_a(m - x)|^2 |psi(x)|^2 dx``, i.e. m = x + y
   with x drawn from the data homodyne density and y from the ancilla density.
   ``delta_anc -> 0`` gives the textbook ideal projective ``q mod sqrt(pi)`` measurement
   (which has infinite back-action energy and cannot be represented at finite cutoff).
   Model name ``"steane"``.
   Alternative ``"modular"``: the textbook ideal measurement of ``q mod sqrt(pi)`` with a
   Gaussian resolution ``sigma_m`` and no envelope, Kraus
   ``K_m(q) = sum_k g(q - m - k sqrt(pi))``, ``|g|^2 = N(0, sigma_m^2)``, m in [0, sqrt(pi)).
   It has no back-action on the conjugate quadrature except shifts by whole stabilizer
   lengths (logically harmless), so it is the clean "ideal syndrome" limit.

   Known limit of both: a measure-and-shift round never removes energy.  Narrowing the
   q peaks spreads p (and vice versa), so the mean photon number grows each round
   (about +5 per round at Delta = 0.3, "steane").  Only one or a few rounds fit in a
   Fock cutoff; repeated finite-energy rounds need a dissipative scheme (sBs, step 3).
3. Decoder (minimum distance): syndrome ``s = m - sqrt(pi) * round(m / sqrt(pi))`` in
   ``[-sqrt(pi)/2, sqrt(pi)/2)``; correct by shifting q by ``-s`` (nearest lattice point).
4. Same for p (done by a quarter turn ``U = exp(-i pi n / 2)``, which maps p -> q).
5. Logical readout: binned Paulis ``Z_bin = sign(cos(sqrt(pi) q))``,
   ``X_bin = sign(cos(sqrt(pi) p))`` (ideal homodyne + nearest-lattice decision).
   Per trajectory we use the exact expectation, error = (1 - <P_bin>)/2.

Fock-space implementation: states are cutoff-N kets.  The diagonal-in-q Kraus is applied
on a q grid via Hermite functions and projected back (``P K P``).  Shifts use the
eigen-decomposition of the truncated q, p operators.  Truncation diagnostics (norm lost
in the projection, tail weight) are returned so cutoff convergence can be checked.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from scipy.special import erfc
from scipy.stats import norm

from .states import (
    SQRT_PI,
    annihilation,
    binned_paulis,
    gkp_position_wavefunction,
    gkp_state,
    hermite_functions,
)

# --------------------------------------------------------------------------- decoder


def nearest_lattice(m, spacing: float = SQRT_PI):
    """Minimum-distance decoder for a 1D lattice ``spacing * Z``.

    Returns ``(s, k)`` with ``m = k * spacing + s`` and ``s`` in ``[-spacing/2, spacing/2)``.
    The correction is a shift by ``-s``.  ``k`` (mod 2 for the square GKP code) says
    whether the corrected state sits on an even (code) or odd (logical-flipped) point.
    """
    m = np.asarray(m, dtype=np.float64)
    k = np.floor(m / spacing + 0.5)
    return m - k * spacing, k.astype(np.int64)


# --------------------------------------------------------------------------- analytic


def p_err_leading(sigma) -> np.ndarray:
    """Leading-order ideal-GKP logical error per quadrature for a Gaussian shift of std
    sigma, perfect syndrome and nearest-lattice decoding:
    ``p = erfc( (sqrt(pi)/2) / (sqrt(2) sigma) ) = 2 Q(sqrt(pi) / (2 sigma))``
    (shift falls past +-sqrt(pi)/2; ignores the return to the next even point)."""
    sigma = np.asarray(sigma, dtype=np.float64)
    return erfc((SQRT_PI / 2) / (np.sqrt(2.0) * sigma))


def p_err_exact(sigma, k_max: int = 20) -> np.ndarray:
    """Exact ideal-GKP logical error per quadrature: probability that a N(0, sigma^2)
    shift rounds to an odd multiple of sqrt(pi)."""
    sigma = np.atleast_1d(np.asarray(sigma, dtype=np.float64))
    out = np.zeros_like(sigma)
    for k in range(-k_max, k_max):
        if k % 2:  # odd lattice index
            lo, hi = (k - 0.5) * SQRT_PI, (k + 0.5) * SQRT_PI
            if lo >= 0:  # use survival functions in the upper tail (no cancellation)
                out += norm.sf(lo / sigma) - norm.sf(hi / sigma)
            else:
                out += norm.cdf(hi / sigma) - norm.cdf(lo / sigma)
    return out


def peak_variance(delta: float) -> float:
    """Variance of one peak of |psi(q)|^2 for the finite-energy code exp(-Delta^2 n)
    (peak amplitude ~ exp(-q^2 / (2 tanh Delta^2)))."""
    return 0.5 * math.tanh(delta**2)


def sigma_eff(sigma, delta: float, meas_var: float):
    """Gaussian-shift estimate of the effective shift per quadrature in the first round:
    ``sigma_eff^2 = sigma^2 + v(Delta) + meas_var`` with v(Delta) the data peak variance
    and ``meas_var`` the syndrome measurement noise variance (``sigma_m^2`` for
    "modular", ``v(Delta_anc)`` for "steane").  Leading-order, first round only."""
    return np.sqrt(np.asarray(sigma) ** 2 + peak_variance(delta) + meas_var)


def per_round_rate(p_after_r, r):
    """Per-round flip probability p from the error after r rounds,
    P_r = (1 - (1 - 2p)^r) / 2 (independent flips)."""
    p_after_r = np.asarray(p_after_r, dtype=np.float64)
    x = np.clip(1.0 - 2.0 * p_after_r, 1e-300, None)
    return 0.5 * (1.0 - x ** (1.0 / r))


# --------------------------------------------------------------------------- simulator


@lru_cache(maxsize=8)
def _quadrature_eig(cutoff: int):
    a = annihilation(cutoff)
    q = (a + a.conj().T) / np.sqrt(2.0)
    p = 1j * (a.conj().T - a) / np.sqrt(2.0)
    lq, vq = np.linalg.eigh(q)
    lp, vp = np.linalg.eigh(p)
    return lq, vq, lp, vp


@lru_cache(maxsize=8)
def _grid(cutoff: int, dx: float):
    """q grid containing 0, and Hermite matrix scaled by sqrt(dx) (cutoff x G)."""
    half = int(math.ceil((math.sqrt(2.0 * cutoff + 1.0) + 8.0) / dx))
    x = dx * np.arange(-half, half + 1)
    h = hermite_functions(cutoff, x) * math.sqrt(dx)
    return x, h, half


@lru_cache(maxsize=16)
def _ancilla_table(delta_anc: float, dx: float):
    """phi_a(y) on y = dx * (-K..K), normalized sum |phi|^2 dx = 1; density for sampling."""
    width = 1.0 / math.sqrt(2.0 * math.tanh(delta_anc**2))  # envelope std of |phi|^2
    kmax = int(math.ceil((9.0 * width + 4.0) / dx))
    y = dx * np.arange(-kmax, kmax + 1)
    phi = gkp_position_wavefunction(y, "+", delta_anc)
    phi = phi / math.sqrt(np.sum(phi**2) * dx)
    dens = phi**2 * dx
    return phi, np.cumsum(dens / dens.sum()), kmax


@lru_cache(maxsize=8)
def _hermite_t(cutoff: int, dx: float) -> np.ndarray:
    return np.ascontiguousarray(_grid(cutoff, dx)[1].T)


def _real_matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a @ b for real a and complex b with one real GEMM (faster than complex GEMM)."""
    t = b.shape[1]
    out = a @ np.concatenate([b.real, b.imag], axis=1)
    return out[:, :t] + 1j * out[:, t:]


def shift_q(c: np.ndarray, u) -> np.ndarray:
    """exp(-i u p) c: shift q by u (per column, u shape (T,))."""
    n = c.shape[0]
    _, _, lp, vp = _quadrature_eig(n)
    return vp @ (np.exp(-1j * np.outer(lp, np.atleast_1d(u))) * (vp.conj().T @ c))


def shift_p(c: np.ndarray, v) -> np.ndarray:
    """exp(+i v q) c: shift p by v (per column)."""
    n = c.shape[0]
    lq, vq, _, _ = _quadrature_eig(n)
    return vq @ (np.exp(1j * np.outer(lq, np.atleast_1d(v))) * (vq.conj().T @ c))


def quarter_turn(c: np.ndarray, sign: int = +1) -> np.ndarray:
    """U = exp(-i sign pi n / 2): for sign=+1 the new q distribution is the old p one."""
    n = np.arange(c.shape[0])
    ph = np.exp(-1j * sign * np.pi / 2 * n)
    return ph[:, None] * c


def _sample_index(cdf_cols: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Sample one index per column from column CDFs (G x T)."""
    u = rng.random(cdf_cols.shape[1]) * cdf_cols[-1]
    return np.minimum((cdf_cols < u[None, :]).sum(axis=0), cdf_cols.shape[0] - 1)


def measure_q_steane(
    c: np.ndarray, rng: np.random.Generator, delta_anc: float, dx: float = 0.02
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Steane-type measurement of q mod sqrt(pi) on each column of c (cutoff x T).

    Returns (post-measurement normalized states, outcomes m, norm kept by the
    truncated projection P K P relative to the exact Kraus action, per trajectory).
    """
    n, t = c.shape
    x, h, half = _grid(n, dx)
    phi, cdf_a, kmax = _ancilla_table(float(delta_anc), dx)
    psi = h.T @ c  # G x T, sum |psi|^2 = norm^2
    dens = np.abs(psi) ** 2
    ix = _sample_index(np.cumsum(dens, axis=0), rng)  # data homodyne sample index
    iy = np.minimum(np.searchsorted(cdf_a, rng.random(t)), cdf_a.size - 1) - kmax  # ancilla
    m_idx = ix + iy  # m = x[0] + m_idx * dx
    m = x[0] + m_idx * dx
    # K_m(x_j) = phi((m_idx - j) dx)
    off = m_idx[None, :] - np.arange(x.size)[:, None]
    valid = np.abs(off) <= kmax
    kraus = np.where(valid, phi[np.clip(off + kmax, 0, 2 * kmax)], 0.0)
    psi2 = kraus * psi
    full = np.sum(np.abs(psi2) ** 2, axis=0)
    c2 = h @ psi2
    kept = np.sum(np.abs(c2) ** 2, axis=0)
    c2 = c2 / np.sqrt(kept)[None, :]
    return c2, m, kept / np.maximum(full, 1e-300)


def measure_q_modular(
    c: np.ndarray,
    rng: np.random.Generator,
    sigma_m: float,
    dx: float = 0.02,
    scale=1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Ideal modular measurement of q mod sqrt(pi) with Gaussian resolution sigma_m.

    Kraus K_m(q) = sum_k g(q - m - k sqrt(pi)) with |g|^2 the N(0, sigma_m^2) density;
    outcome m = (x + y) mod sqrt(pi), x ~ data homodyne density, y ~ N(0, sigma_m^2).
    Returns (post states, outcomes m in [-sqrt(pi)/2, sqrt(pi)/2), norm kept by P K P).

    ``scale`` (float or per-trajectory array, default 1) is a drive mis-scale r of the
    gate that imprints q on the ancilla: the measured quantity becomes ``r q mod sqrt(pi)``
    (a CD of size r*beta measures D(2 r beta) instead of the stabilizer), i.e. the
    Kraus is K_m(q) = sum_k g(r q - m - k sqrt(pi)).
    """
    n, t = c.shape
    x, h, _ = _grid(n, dx)
    r = np.broadcast_to(np.asarray(scale, dtype=np.float64), (t,))
    psi = _real_matmul(_hermite_t(n, dx), c)
    ix = _sample_index(np.cumsum(np.abs(psi) ** 2, axis=0), rng)
    m, _ = nearest_lattice(r * x[ix] + rng.normal(0.0, sigma_m, t))
    # the Kraus only matters where some column has weight: restrict to those grid rows
    amp = np.abs(psi).max(axis=1)
    on = np.nonzero(amp > 1e-13 * amp.max())[0]
    lo, hi = int(on[0]), int(on[-1]) + 1
    d, _ = nearest_lattice(x[lo:hi, None] * r[None, :] - m[None, :])
    # periodic Gaussian sum; d in [-sqrt(pi)/2, sqrt(pi)/2) so image k is at least
    # (|k| - 1/2) sqrt(pi) away: keep images whose weight can exceed 1e-17
    k_max = 0
    while ((k_max + 0.5) * SQRT_PI) ** 2 / (4.0 * sigma_m**2) < 40.0:
        k_max += 1
    kraus = np.exp(-(d**2) / (4.0 * sigma_m**2))
    for k in range(1, k_max + 1):
        kraus += np.exp(-((d + k * SQRT_PI) ** 2) / (4.0 * sigma_m**2))
        kraus += np.exp(-((d - k * SQRT_PI) ** 2) / (4.0 * sigma_m**2))
    kraus *= (2.0 * np.pi * sigma_m**2) ** -0.25
    psi2 = kraus * psi[lo:hi]
    full = np.sum(np.abs(psi2) ** 2, axis=0)
    c2 = _real_matmul(h[:, lo:hi], psi2)
    kept = np.sum(np.abs(c2) ** 2, axis=0)
    c2 = c2 / np.sqrt(kept)[None, :]
    return c2, m, kept / np.maximum(full, 1e-300)


@dataclass
class MemoryResult:
    """Logical error after each round (index r-1 = after r rounds)."""

    p_err: np.ndarray  # mean (1 - <P_bin>)/2 after each round
    p_err_se: np.ndarray  # standard error over trajectories
    syndromes_q: np.ndarray  # (rounds, T) raw outcomes m_q (empty if no correction)
    syndromes_p: np.ndarray
    min_kept: float  # worst norm kept by a truncated Kraus projection
    max_tail: float  # worst population in the top 10 Fock levels
    nbar: np.ndarray  # mean photon number after each round
    settings: dict = field(default_factory=dict)


def run_memory(
    delta: float = 0.3,
    sigma: float = 0.2,
    n_rounds: int = 5,
    n_traj: int = 1000,
    basis: str = "Z",
    cutoff: int = 100,
    model: str = "steane",
    delta_anc: float | None = None,
    sigma_m: float = 0.1,
    correct: bool = True,
    seed: int = 0,
    dx: float = 0.02,
) -> MemoryResult:
    """Prepare |0_L> (basis Z) or |+_L> (basis X), run n_rounds of
    noise -> [q syndrome + correction -> p syndrome + correction], read the binned
    Pauli after every round.  ``correct=False`` is the no-correction baseline
    (noise only).  ``model`` is "steane" (finite-energy ancilla ``delta_anc``, default
    = delta) or "modular" (ideal modular Kraus with resolution ``sigma_m``)."""
    if delta_anc is None:
        delta_anc = delta
    if model == "steane":

        def measure(cc):
            return measure_q_steane(cc, rng, delta_anc, dx)

    elif model == "modular":

        def measure(cc):
            return measure_q_modular(cc, rng, sigma_m, dx)

    else:
        raise ValueError(f"unknown model {model!r}")
    rng = np.random.default_rng(seed)
    lab = {"Z": "0", "X": "+"}[basis]
    c0 = gkp_state(lab, delta, cutoff)
    c = np.repeat(c0[:, None], n_traj, axis=1)
    pb = binned_paulis(cutoff)[basis]
    nvec = np.arange(cutoff)
    p_err, se, nbar = [], [], []
    sq, sp = [], []
    min_kept, max_tail = 1.0, 0.0
    for _ in range(n_rounds):
        u = rng.normal(0.0, sigma, n_traj)
        v = rng.normal(0.0, sigma, n_traj)
        c = shift_p(shift_q(c, u), v)
        if correct:
            c, m, kept = measure(c)
            s, _ = nearest_lattice(m)
            c = shift_q(c, -s)
            sq.append(m)
            min_kept = min(min_kept, float(kept.min()))
            # p syndrome: rotate p -> q, same routine, rotate back
            c = quarter_turn(c, +1)
            c, m, kept = measure(c)
            s, _ = nearest_lattice(m)
            c = shift_q(c, -s)
            c = quarter_turn(c, -1)
            sp.append(m)
            min_kept = min(min_kept, float(kept.min()))
        c = c / np.linalg.norm(c, axis=0)[None, :]
        val = np.real(np.sum(c.conj() * (pb @ c), axis=0))
        e = 0.5 * (1.0 - val)
        p_err.append(e.mean())
        se.append(e.std(ddof=1) / math.sqrt(n_traj) if n_traj > 1 else 0.0)
        pops = np.abs(c) ** 2
        nbar.append(float((nvec @ pops).mean()))
        max_tail = max(max_tail, float(pops[-10:].sum(axis=0).max()))
    return MemoryResult(
        p_err=np.array(p_err),
        p_err_se=np.array(se),
        syndromes_q=np.array(sq),
        syndromes_p=np.array(sp),
        min_kept=min_kept,
        max_tail=max_tail,
        nbar=np.array(nbar),
        settings=dict(
            delta=delta,
            sigma=sigma,
            n_rounds=n_rounds,
            n_traj=n_traj,
            basis=basis,
            cutoff=cutoff,
            model=model,
            delta_anc=delta_anc if model == "steane" else None,
            sigma_m=sigma_m if model == "modular" else None,
            correct=correct,
            seed=seed,
            dx=dx,
        ),
    )
