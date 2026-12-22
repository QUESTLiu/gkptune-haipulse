"""Finite-energy square GKP states, stabilizers and logical Paulis (numpy only).

Conventions
-----------
Oscillator (motional mode) operators, truncated to ``cutoff`` Fock levels:

* ``a`` annihilation, ``n = a^dag a``.
* Displacement ``D(alpha) = exp(alpha a^dag - alpha* a)``.
* Two position conventions appear in the project:

  - CD Hamiltonian (docs/physics.md): ``X = (a + a^dag)/2``, ``P = i(a^dag - a)/2``,
    ``[X, P] = i/2``.  ``D(alpha)`` shifts ``X`` by ``Re(alpha)`` and ``P`` by
    ``Im(alpha)``.  We call these "alpha units".
  - GKP literature: ``q = (a + a^dag)/sqrt2 = sqrt2 X``, ``p = sqrt2 P``, ``[q, p] = i``.

Square GKP code (ideal):

* ``|0_L> ~ sum_k |q = 2k sqrt(pi)>``, ``|1_L> ~ sum_k |q = (2k+1) sqrt(pi)>``.
* Lattice in q units: code peaks every ``sqrt(pi)``; stabilizer length ``2 sqrt(pi)``.
* Same in alpha units (divide by sqrt2): logical shift ``sqrt(pi/2) ~ 1.2533``,
  stabilizer shift ``sqrt(2 pi) ~ 2.5066``.

Operators (all are displacements):

==========  ============================  ==========================
name        alpha-unit form               q, p form
==========  ============================  ==========================
``S_q``     ``D(sqrt(2 pi))``             ``exp(-i 2 sqrt(pi) p)``
``S_p``     ``D(i sqrt(2 pi))``           ``exp(+i 2 sqrt(pi) q)``
``X_L``     ``D(sqrt(pi/2))``             ``exp(-i sqrt(pi) p)``
``Z_L``     ``D(i sqrt(pi/2))``           ``exp(+i sqrt(pi) q)``
``Y_L``     ``D((1+i) sqrt(pi/2))``       ``= i X_L Z_L``
==========  ============================  ==========================

``S_q`` shifts q by one stabilizer length; it is measured (and its outcome is the q
syndrome) by a sigma_x-conditioned CD ``exp(sigma_x (x) (beta a^dag - beta* a))`` with
``beta = sqrt(2 pi)/2 = sqrt(pi/2)``, because the two ancilla branches are displaced by
``+-beta`` and the ancilla phase picks up ``<D(2 beta)>``.

Finite energy: ``|mu_Delta> = N exp(-Delta^2 n) |mu_ideal>`` (Royer/Singh/Girvin 2020;
de Neeve et al. 2022).  In position space (Mehler kernel, ``t = exp(-Delta^2)``) each
peak at ``q_k`` becomes a Gaussian centred at ``q_k / cosh(Delta^2)`` with width
``sqrt(tanh(Delta^2))`` under an envelope ``exp(-tanh(Delta^2) q_k^2 / 2)``.
To leading order in Delta: ``|<S_q>| ~ |<S_p>| ~ exp(-pi Delta^2)`` and
``|<Z_L>|, |<X_L>| ~ exp(-pi Delta^2 / 4)``.  Pauli *displacements* are therefore not
+-1 on finite-energy states; the "binned" Paulis (sign of ``cos(sqrt(pi) q)``, i.e.
the ideal homodyne + nearest-lattice decision) are close to +-1.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.linalg import expm
from scipy.special import eval_genlaguerre, gammaln

SQRT_PI = float(np.sqrt(np.pi))
STAB_ALPHA = float(np.sqrt(2.0 * np.pi))  # stabilizer displacement, alpha units
LOGICAL_ALPHA = float(np.sqrt(np.pi / 2.0))  # logical Pauli displacement, alpha units
CD_BETA_STAB = STAB_ALPHA / 2.0  # per-branch beta of a sigma_x-CD that measures S

_MAX_CUTOFF = 400  # Hermite recurrence stays in double range below this
LOGICAL_LABELS = ("0", "1", "+", "-")


# --------------------------------------------------------------------------- basics
def annihilation(cutoff: int) -> np.ndarray:
    return np.diag(np.sqrt(np.arange(1, cutoff, dtype=np.float64)), k=1).astype(np.complex128)


def number_op(cutoff: int) -> np.ndarray:
    return np.diag(np.arange(cutoff, dtype=np.float64)).astype(np.complex128)


def hermite_functions(n_max: int, x: np.ndarray) -> np.ndarray:
    """Normalized Hermite functions psi_n(x), n = 0..n_max-1, shape (n_max, len(x)).

    psi_n are the Fock states in the q representation (q = (a + a^dag)/sqrt2).
    Stable three-term recurrence.
    """
    x = np.asarray(x, dtype=np.float64)
    out = np.zeros((n_max, x.size))
    out[0] = np.pi**-0.25 * np.exp(-0.5 * x**2)
    if n_max > 1:
        out[1] = np.sqrt(2.0) * x * out[0]
    for n in range(1, n_max - 1):
        out[n + 1] = np.sqrt(2.0 / (n + 1)) * x * out[n] - np.sqrt(n / (n + 1)) * out[n - 1]
    return out


def displacement(alpha: complex, cutoff: int) -> np.ndarray:
    """Exact matrix elements <m|D(alpha)|n>, m, n < cutoff (projected, not unitary).

    Laguerre formula (Cahill & Glauber 1969), m >= n:
        <m|D|n> = sqrt(n!/m!) alpha^(m-n) exp(-|alpha|^2/2) L_n^(m-n)(|alpha|^2)
    and <m|D|n> = sqrt(m!/n!) (-alpha*)^(n-m) exp(-|alpha|^2/2) L_m^(n-m)(|alpha|^2) else.
    Agrees with a padded expm to ~1e-14.  Use for expectation values; for unitary
    evolution inside the truncated space use ``displacement_unitary``.
    """
    alpha = complex(alpha)
    m = np.arange(cutoff)[:, None]
    n = np.arange(cutoff)[None, :]
    if alpha == 0:
        return np.eye(cutoff, dtype=np.complex128)
    x = abs(alpha) ** 2
    lo = np.minimum(m, n)
    d = np.abs(m - n)
    lag = eval_genlaguerre(lo, d, x)
    logpre = 0.5 * (gammaln(lo + 1) - gammaln(lo + d + 1)) - 0.5 * x + d * np.log(abs(alpha))
    ph = np.angle(alpha)
    phase = np.where(m >= n, np.exp(1j * ph * d), (-1.0) ** d * np.exp(-1j * ph * d))
    return np.exp(logpre) * lag * phase


def displacement_unitary(alpha: complex, cutoff: int) -> np.ndarray:
    """expm(alpha a^dag - alpha* a) of the truncated generator (exactly unitary,
    wrong only near the cutoff)."""
    a = annihilation(cutoff)
    return expm(complex(alpha) * a.conj().T - np.conj(complex(alpha)) * a)


# --------------------------------------------------------------------------- states
@lru_cache(maxsize=64)
def _ideal_fock_coeffs(mu: int, cutoff: int) -> np.ndarray:
    """<n | mu_ideal> = sum_k psi_n((2k+mu) sqrt(pi)), n < cutoff (unnormalizable state;
    the sum over k is finite for every n because psi_n decays beyond sqrt(2n+1))."""
    if cutoff > _MAX_CUTOFF:
        raise ValueError(f"cutoff {cutoff} > {_MAX_CUTOFF} not supported")
    x_max = np.sqrt(2.0 * cutoff + 1.0) + 12.0
    k_max = int(np.ceil(x_max / (2.0 * SQRT_PI))) + 1
    q = (2.0 * np.arange(-k_max, k_max + 1) + mu) * SQRT_PI
    q = q[np.abs(q) <= x_max]
    return hermite_functions(cutoff, q).sum(axis=1)


def gkp_unnormalized(mu: int, delta: float, cutoff: int) -> np.ndarray:
    """exp(-Delta^2 n)|mu_ideal> in the Fock basis (common, un-normalized scale for mu=0,1)."""
    c = _ideal_fock_coeffs(int(mu), int(cutoff))
    return (np.exp(-(delta**2) * np.arange(cutoff)) * c).astype(np.complex128)


def gkp_state(logical: str | int = "0", delta: float = 0.3, cutoff: int = 80) -> np.ndarray:
    """Normalized finite-energy square GKP logical state in a ``cutoff``-level Fock space.

    ``logical`` in {"0", "1", "+", "-"} (or 0/1).  |+-> = E_Delta(|0_ideal> +- |1_ideal>),
    i.e. the envelope is applied to the ideal superposition, then normalized.
    """
    lab = str(logical)
    if lab not in LOGICAL_LABELS:
        raise ValueError(f"logical must be one of {LOGICAL_LABELS}, got {logical!r}")
    u0 = gkp_unnormalized(0, delta, cutoff)
    u1 = gkp_unnormalized(1, delta, cutoff)
    v = {"0": u0, "1": u1, "+": u0 + u1, "-": u0 - u1}[lab]
    return v / np.linalg.norm(v)


def gkp_basis(delta: float = 0.3, cutoff: int = 80) -> dict[str, np.ndarray]:
    return {lab: gkp_state(lab, delta, cutoff) for lab in LOGICAL_LABELS}


def gkp_position_wavefunction(x: np.ndarray, logical: str | int, delta: float) -> np.ndarray:
    """Exact q-space wavefunction of exp(-Delta^2 n)|mu_ideal> (no Fock cutoff).

    Mehler kernel sum_n t^n psi_n(x) psi_n(y), t = exp(-Delta^2), evaluated at the ideal
    peaks y = q_k.  Un-normalized (normalize on your grid).  Used as a cutoff-free
    reference in tests.
    """
    lab = str(logical)
    t = np.exp(-(delta**2))
    x = np.asarray(x, dtype=np.float64)
    k_max = int(np.ceil((np.abs(x).max() * np.cosh(delta**2) + 12.0) / (2 * SQRT_PI))) + 2
    ks = np.arange(-k_max, k_max + 1)

    def comb(mu: int) -> np.ndarray:
        y = (2.0 * ks + mu) * SQRT_PI
        X, Y = np.meshgrid(x, y, indexing="ij")
        expo = -((1 + t**2) * (X**2 + Y**2) - 4 * t * X * Y) / (2 * (1 - t**2))
        return np.exp(expo).sum(axis=1)

    if lab == "0":
        return comb(0)
    if lab == "1":
        return comb(1)
    if lab == "+":
        return comb(0) + comb(1)
    if lab == "-":
        return comb(0) - comb(1)
    raise ValueError(f"logical must be one of {LOGICAL_LABELS}, got {logical!r}")


# --------------------------------------------------------------------------- operators
def stabilizers(cutoff: int) -> dict[str, np.ndarray]:
    """S_q = D(sqrt(2 pi)), S_p = D(i sqrt(2 pi)) (cropped exact matrix elements)."""
    return {"S_q": displacement(STAB_ALPHA, cutoff), "S_p": displacement(1j * STAB_ALPHA, cutoff)}


def logical_paulis(cutoff: int) -> dict[str, np.ndarray]:
    """X_L = D(sqrt(pi/2)), Z_L = D(i sqrt(pi/2)), Y_L = D((1+i) sqrt(pi/2)) = i X_L Z_L."""
    return {
        "X": displacement(LOGICAL_ALPHA, cutoff),
        "Z": displacement(1j * LOGICAL_ALPHA, cutoff),
        "Y": displacement((1 + 1j) * LOGICAL_ALPHA, cutoff),
    }


@lru_cache(maxsize=16)
def _binned_z_matrix(cutoff: int, n_grid: int) -> np.ndarray:
    x_max = np.sqrt(2.0 * cutoff + 1.0) + 10.0
    x, dx = np.linspace(-x_max, x_max, n_grid, retstep=True)
    psi = hermite_functions(cutoff, x)
    f = np.sign(np.cos(SQRT_PI * x))
    return (psi * (f * dx)) @ psi.T


def binned_paulis(cutoff: int, n_grid: int = 8001) -> dict[str, np.ndarray]:
    """Ideal-homodyne logical readout operators (nearest-lattice decision).

    Z_bin = sign(cos(sqrt(pi) q)), X_bin = sign(cos(sqrt(pi) p)).  Eigenvalues +-1;
    on good GKP states their expectation is close to +-1.  Matrix elements by
    quadrature over Hermite functions; X_bin = R Z_bin R^dag with R = exp(i pi n / 2)
    (a quarter turn maps q -> p).
    """
    z = _binned_z_matrix(int(cutoff), int(n_grid)).astype(np.complex128)
    r = np.exp(1j * np.pi / 2 * np.arange(cutoff))
    x = (r[:, None] * z) * r.conj()[None, :]
    return {"Z": z, "X": x}


# --------------------------------------------------------------------------- helpers
def expect(op: np.ndarray, state: np.ndarray) -> complex:
    """<psi|op|psi> for a ket, or Tr(op rho) for a density matrix."""
    state = np.asarray(state)
    if state.ndim == 1:
        return complex(np.vdot(state, op @ state))
    return complex(np.trace(op @ state))


def mean_photon(state: np.ndarray) -> float:
    n = np.arange(state.shape[0])
    if state.ndim == 1:
        return float(np.sum(n * np.abs(state) ** 2))
    return float(np.real(np.sum(n * np.diag(state))))


def tail_weight(state: np.ndarray, n_from: int) -> float:
    """Population in Fock levels >= n_from (truncation diagnostic)."""
    return float(np.sum(np.abs(state[n_from:]) ** 2))


def code_summary(delta: float, cutoff: int) -> dict[str, float]:
    """Key numbers for |0_L> and |+_L> at (delta, cutoff)."""
    st = gkp_basis(delta, cutoff)
    S = stabilizers(cutoff)
    L = logical_paulis(cutoff)
    B = binned_paulis(cutoff)
    s0, sp = st["0"], st["+"]
    return {
        "delta": float(delta),
        "cutoff": int(cutoff),
        "nbar": mean_photon(s0),
        "S_q": expect(S["S_q"], s0).real,
        "S_p": expect(S["S_p"], s0).real,
        "Z_L": expect(L["Z"], s0).real,
        "X_L_plus": expect(L["X"], sp).real,
        "Z_bin": expect(B["Z"], s0).real,
        "X_bin_plus": expect(B["X"], sp).real,
        "overlap_01": abs(np.vdot(st["0"], st["1"])),
    }
