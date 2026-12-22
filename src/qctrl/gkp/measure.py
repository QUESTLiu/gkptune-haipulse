"""GKP stabilizer (modular) measurement with a real CD pulse (GKP plan step 1).

Circuit = Fluhmann et al., Nature 566, 513 (2019), Fig. 1d (arXiv 1807.01033), without the
dashed gate-teleportation box:

    ancilla |1>  --R(theta, phi)--[ H -- ctrl-D(+-alpha/2) -- H ]-- readout (+-1, dark = +1)
    oscillator |psi> ------------------------- D(+-alpha/2) -------------------------

The blue box (H, sigma_z-controlled D(+-alpha/2), H) is one sigma_x-conditioned force,
exp(sigma_x (x) (x a^dag - x* a)) with x = alpha/2. That is exactly our cd_v2 CD target
|+><+| (x) D(x) + |-><-| (x) D(-x), so the real CD pulse plays the whole blue box.
R(theta, phi) = cos(theta/2) 1 + i sin(theta/2) (sin(phi) sigma_x + cos(phi) sigma_y)
(Fluhmann's carrier rotation, ideal); theta = 0 for a stabilizer readout.

Conventions (same as Fluhmann and states.py "alpha units"): D(a) = exp(a a^dag - a* a),
X = (a + a^dag)/2 with <a|X|a> = Re a.  S_q = D(l), S_p = D(2 pi i / l), l = sqrt(2 pi).

Outcome probability (ancilla starts in |1>, sigma_x-basis amplitudes c_+, c_-):
    amp(+1) = <1|... = (c_+ U_+ psi - c_- U_- psi) / sqrt 2
    P(+1)   = 1/2 - Re(c_+^* c_- <U_+ psi | U_- psi>)
For theta = 0 (c_+ = -c_- = 1/sqrt 2) and ideal U_+- = D(+-x):
    P(+1) = (1 + Re <D(2x)>) / 2,   <Z> = P(+1) - P(-1) = Re <D(2x)>.
So a stabilizer S = D(l) needs a CD with x = l/2 = sqrt(pi/2) ~ 1.2533 per branch (not 2.51).
For theta = pi/2, phi = 0 (or pi) the readout gives -+Im <D(2x)> instead (sign-sensitive).

Hardware vs pulse: the pulse (controls Omega_x, Omega_y in rad/us, slot dt) is compiled for a
nominal calibration; the hardware (eta, Omega scale, delta) may differ. cd_v2:
    H = delta a^dag a + eta * omega_scale * sigma_x (x) (Omega_x X + Omega_y P).
The software frame removes the turn expected from the *compiled* delta (frame_delta * T), so
an unknown delta leaves a residual turn (delta - frame_delta) T. At nominal ETH delta0 =
2 pi * 10 kHz and T = 100 us the turn is exactly one full turn (frame = identity).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .states import annihilation, displacement, displacement_unitary, gkp_state

ETA0 = 0.05  # ETH nominal Lamb-Dicke factor (configs/env/cd_eth.yaml)
DELTA0 = 2.0 * math.pi * 0.01  # rad/us = 2 pi * 10 kHz (cd_eth.yaml delta_rad_per_us)
L_SQ = math.sqrt(2.0 * math.pi)  # square-code stabilizer length l
X_STAB = L_SQ / 2.0  # CD per-branch displacement for a stabilizer readout (sqrt(pi/2))


@dataclass(frozen=True)
class Hardware:
    """True device parameters seen by the pulse."""

    eta: float = ETA0
    omega_scale: float = 1.0  # true Rabi rate / compiled Rabi rate
    delta: float = DELTA0  # rad/us


def drifted(eta_rel: float = 0.0, delta_khz: float = 0.0, omega_rel: float = 0.0) -> Hardware:
    """Hardware with relative eta / Omega errors and a detuning offset in kHz (step 2 grid,
    docs/physics.md: eta_rel +-0.10 with Omega fixed, delta_khz +-0.2 = +-2 % of 10 kHz)."""
    return Hardware(
        eta=ETA0 * (1.0 + eta_rel),
        omega_scale=1.0 + omega_rel,
        delta=DELTA0 + 2.0 * math.pi * 1e-3 * delta_khz,
    )


@dataclass(frozen=True)
class CDPulse:
    """Piecewise-constant CD pulse; ``omega`` (N, 2) = (Omega_x, Omega_y) in rad/us.

    ``frame_delta`` = detuning the pulse was compiled for (the software frame uses it).
    """

    omega: np.ndarray
    dt: float
    x: complex = X_STAB
    frame_delta: float = DELTA0

    @property
    def T(self) -> float:
        return float(self.dt * len(self.omega))

    def rotated(self, phi: float) -> CDPulse:
        """Laser phase shift by phi: (Omega_x + i Omega_y) -> e^{i phi} (...).

        Exact symmetry of cd_v2 (delta a^dag a is phase invariant): the pulse then makes
        D(e^{i phi} x) per branch, with the same errors rotated. phi = pi/2 turns an S_q
        pulse into an S_p pulse.
        """
        c, s = math.cos(phi), math.sin(phi)
        w = np.asarray(self.omega, dtype=np.float64)
        rot = np.stack([c * w[:, 0] - s * w[:, 1], s * w[:, 0] + c * w[:, 1]], axis=1)
        return CDPulse(rot, self.dt, complex(self.x) * complex(c, s), self.frame_delta)


def _parity(cutoff: int) -> np.ndarray:
    return np.where(np.arange(cutoff) % 2 == 0, 1.0, -1.0)


def cd_blocks(pulse: CDPulse, hw: Hardware, cutoff: int) -> tuple[np.ndarray, np.ndarray]:
    """(U_+, U_-) motional propagators in the ancilla sigma_x = +-1 sectors (frame applied).

    Exact sigma_x-block solution of cd_v2 (see qctrl.physics.block_propagate): in the +
    sector H_+ = delta n + eta*s*(Ox X + Oy P); U_- = Pi U_+ Pi with Pi = (-1)^n.
    """
    a = annihilation(cutoff)
    ad = a.conj().T
    X = (a + ad) / 2.0
    P = 1j * (ad - a) / 2.0
    n = np.arange(cutoff, dtype=np.float64)
    g = hw.eta * hw.omega_scale
    U = np.eye(cutoff, dtype=np.complex128)
    for ox, oy in np.asarray(pulse.omega, dtype=np.float64):
        H = np.diag(hw.delta * n).astype(np.complex128) + g * (ox * X + oy * P)
        lam, V = np.linalg.eigh(H)
        U = (V * np.exp(-1j * lam * pulse.dt)) @ V.conj().T @ U
    frame = np.exp(1j * pulse.frame_delta * pulse.T * n)  # undo the expected free turn
    Up = frame[:, None] * U
    s = _parity(cutoff)
    return Up, s[:, None] * Up * s[None, :]


def ideal_blocks(x: complex, cutoff: int) -> tuple[np.ndarray, np.ndarray]:
    """Ideal CD: U_+- = D(+-x) (truncated-generator expm, exactly unitary)."""
    return displacement_unitary(x, cutoff), displacement_unitary(-x, cutoff)


def ancilla_start(theta: float = 0.0, phi: float = 0.0) -> np.ndarray:
    """R(theta, phi)|1> in the sigma_z basis (|0>, |1>)."""
    sx = np.array([[0, 1], [1, 0]], dtype=np.complex128)
    sy = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
    R = math.cos(theta / 2) * np.eye(2) + 1j * math.sin(theta / 2) * (
        math.sin(phi) * sx + math.cos(phi) * sy
    )
    return R @ np.array([0.0, 1.0], dtype=np.complex128)


@dataclass
class Outcome:
    p_plus: float  # P(+1) (dark, ancilla back in |1>)
    p_minus: float
    post_plus: np.ndarray  # normalized oscillator state after +1
    post_minus: np.ndarray

    @property
    def z(self) -> float:
        return self.p_plus - self.p_minus


def modular_measurement(
    psi: np.ndarray, Up: np.ndarray, Um: np.ndarray, theta: float = 0.0, phi: float = 0.0
) -> Outcome:
    """Fig. 1d circuit on a pure oscillator state ``psi`` (fresh state each shot)."""
    anc = ancilla_start(theta, phi)
    cp = (anc[0] + anc[1]) / math.sqrt(2.0)  # <+|anc>
    cm = (anc[0] - anc[1]) / math.sqrt(2.0)  # <-|anc>
    bp, bm = cp * (Up @ psi), cm * (Um @ psi)
    # readout in sigma_z: <1|+> = 1/sqrt2, <1|-> = -1/sqrt2 ; <0|+-> = 1/sqrt2
    a_plus = (bp - bm) / math.sqrt(2.0)
    a_minus = (bp + bm) / math.sqrt(2.0)
    pp, pm = float(np.vdot(a_plus, a_plus).real), float(np.vdot(a_minus, a_minus).real)

    def _n(v, p):
        return v / math.sqrt(p) if p > 0 else v

    return Outcome(pp, pm, _n(a_plus, pp), _n(a_minus, pm))


def exact_char(psi: np.ndarray, beta: complex) -> complex:
    """<psi|D(beta)|psi> with exact (Laguerre) matrix elements."""
    return complex(np.vdot(psi, displacement(beta, psi.shape[0]) @ psi))


def stabilizer_values(psi: np.ndarray) -> dict[str, complex]:
    """Exact <S_q> = <D(l)>, <S_p> = <D(2 pi i / l)> (square code: both lengths l)."""
    return {"S_q": exact_char(psi, L_SQ), "S_p": exact_char(psi, 1j * 2.0 * math.pi / L_SQ)}


def fluhmann_state(
    r: float = 0.9, length: float = L_SQ, c=(0.5, 1.0, 0.5), cutoff: int = 120
) -> np.ndarray:
    """Fluhmann Eq. (1): |0_L> ~ sum_k c_k D(k l) S(r)|0>, S(r) = exp(r (a^2 - a^dag^2)/2)."""
    from scipy.linalg import expm

    a = annihilation(cutoff)
    sq = expm(0.5 * r * (a @ a - a.conj().T @ a.conj().T))
    vac = np.zeros(cutoff, dtype=np.complex128)
    vac[0] = 1.0
    rket = sq @ vac
    kmax = (len(c) - 1) // 2
    ks = range(-kmax, kmax + 1)
    v = sum(ck * (displacement(k * length, cutoff) @ rket) for k, ck in zip(ks, c, strict=True))
    return v / np.linalg.norm(v)


def measure_gkp(
    delta_gkp: float,
    logical: str,
    which: str,
    cutoff: int,
    pulse: CDPulse | None = None,
    hw: Hardware | None = None,
    theta: float = 0.0,
    phi: float = 0.0,
) -> Outcome:
    """Convenience: finite-energy GKP |logical>, measure S_q (which='q') or S_p ('p').

    pulse None = ideal CD gate. The S_q pulse is used as given; for S_p it is phase-shifted
    by pi/2 (laser phase). The pulse must be the S_q pulse (x real).
    """
    psi = gkp_state(logical, delta_gkp, cutoff)
    phase = 0.0 if which == "q" else math.pi / 2
    if pulse is None:
        Up, Um = ideal_blocks(X_STAB * complex(math.cos(phase), math.sin(phase)), cutoff)
    else:
        Up, Um = cd_blocks(pulse.rotated(phase), hw or Hardware(), cutoff)
    return modular_measurement(psi, Up, Um, theta, phi)


def gate_fidelity_K(Up: np.ndarray, x: complex, K: int, c_true: int = 200) -> float:
    """Trace fidelity of the CD on qubit (x) {n < K} vs the exact D(+-x) (Laguerre elements,
    built at c_true and cropped): F = |Tr_K(D(x)^dag U_+)| / K (both sectors equal)."""
    c = Up.shape[0]
    D = displacement(x, max(c_true, c))[:c, :K]
    return float(abs(np.sum(D.conj() * Up[:, :K])) / K)


def smooth_cd_omega(
    x: complex, T: float, n_slots: int, eta: float = ETA0, delta: float = DELTA0
) -> np.ndarray:
    """Smooth CD pulse (sin^2 envelope, tone at the motional frequency), (n_slots, 2) rad/us.

    In the frame of delta a^dag a the + sector sees eta (Omega_x X + Omega_y P) with
    a -> a e^{-i delta t}; for a linear H the time-ordered product is exactly a displacement
    (up to a phase that is the same in both sectors), D(beta) with
        beta = -i eta / 2 * sum_k w_k int_slot_k e^{i delta t} dt,   w = Omega_x + i Omega_y.
    w_k = c * sin^2(pi t_k / T) e^{-i delta t_k} (t_k = slot midpoint) and the complex c is
    solved so that beta = x exactly for the piecewise-constant pulse. Peak |Omega| ~
    2|x| / (eta T / 2). Used as a warm start for GRAPE (smooth, no spike).
    """
    dt = T / n_slots
    t0 = np.arange(n_slots) * dt
    tm = t0 + dt / 2
    s = np.sin(np.pi * tm / T) ** 2
    if abs(delta) > 0:
        integ = (np.exp(1j * delta * (t0 + dt)) - np.exp(1j * delta * t0)) / (1j * delta)
    else:
        integ = np.full(n_slots, dt, dtype=np.complex128)
    shape = s * np.exp(-1j * delta * tm)
    c = complex(x) / (-0.5j * eta * np.sum(shape * integ))
    w = c * shape
    return np.stack([w.real, w.imag], axis=1)


def _slot_integrals(T: float, n_slots: int, delta: float) -> np.ndarray:
    """int over slot k of e^{i delta t} dt."""
    dt = T / n_slots
    t0 = np.arange(n_slots) * dt
    if abs(delta) == 0:
        return np.full(n_slots, dt, dtype=np.complex128)
    return (np.exp(1j * delta * (t0 + dt)) - np.exp(1j * delta * t0)) / (1j * delta)


def min_jump_cd_omega(
    x: complex, T: float, n_slots: int, eta: float = ETA0, delta: float = DELTA0
) -> np.ndarray:
    """Smoothest CD pulse: minimises sum_k |w_{k+1} - w_k|^2 (w = Omega_x + i Omega_y, with
    w_0 = w_{N+1} = 0, so it starts and ends at zero) under the exact CD condition
    beta(w) = x, beta = -i eta / 2 sum_k w_k I_k (see smooth_cd_omega). Linear constraint +
    quadratic cost: solved exactly, w = mu L^{-1} conj(a), a_k = -i eta I_k / 2, L = the
    (Dirichlet) second-difference matrix. Returns (n_slots, 2) rad/us.
    """
    a = -0.5j * eta * _slot_integrals(T, n_slots, delta)
    L = 2.0 * np.eye(n_slots) - np.eye(n_slots, k=1) - np.eye(n_slots, k=-1)
    v = np.linalg.solve(L, a.conj())
    w = v * (complex(x) / np.dot(a, v))
    return np.stack([w.real, w.imag], axis=1)


def measurement_fidelity(out: Outcome, ref: Outcome) -> float:
    """Fidelity of the full measurement output (outcome + post-measurement oscillator state)
    to a reference (e.g. the ideal drift-free gate), for the same input state:

        F_meas = ( sum_{m = +-1} sqrt(P_m Q_m) |<psi_m | phi_m>| )^2,

    the Uhlmann fidelity of the classical-quantum states sum_m |m><m| (x) P_m |psi_m><psi_m|
    and sum_m |m><m| (x) Q_m |phi_m><phi_m|. F_meas = 1 iff the outcome statistics and both
    post-measurement states agree; it also sees a residual turn of the oscillator, which
    P(+-1) alone cannot see.
    """
    s = 0.0
    for p, q, a, b in (
        (out.p_plus, ref.p_plus, out.post_plus, ref.post_plus),
        (out.p_minus, ref.p_minus, out.post_minus, ref.post_minus),
    ):
        s += math.sqrt(max(p, 0.0) * max(q, 0.0)) * abs(np.vdot(a, b))
    return float(s * s)
