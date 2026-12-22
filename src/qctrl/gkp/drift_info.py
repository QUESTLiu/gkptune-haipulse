"""Drift information in GKP modular measurements (GKP plan step 3).

Circuit and conventions: ``qctrl.gkp.measure`` (Fluhmann 2019 Fig. 1d; ancilla starts in |1>,
+1 = dark = |1>, P(+1) - P(-1) = Re <D(alpha)> for theta = 0).

Key fact used here (exact for cd_v2, piecewise-constant pulse): the + sector Hamiltonian
H_+ = delta n + g (w a^dag + w* a) / 2 (g = eta * omega_scale, w = Omega_x + i Omega_y) is linear,
so after the software frame exp(+i frame_delta T n)

    U_+ = e^{i phase} R D(beta),   U_- = Pi U_+ Pi = e^{i phase} R D(-beta),
    beta = -i g / 2 * sum_k w_k int_slot_k e^{i delta t} dt,
    R = exp(-i (delta - frame_delta) T n).

The outcome only sees <U_+ psi | U_- psi> = <psi | D(-2 beta) | psi> = chi(-2 beta): the residual
turn R cancels (it only moves the post-measurement state). So a fresh-state single shot sees the
drift only through the effective CD displacement 2 beta(eta, Omega, delta):
  * eta, Omega scale beta (only the product eta * Omega enters),
  * delta turns beta by ~ (delta - delta0) * t_c (t_c = pulse centre, T/2 for a symmetric pulse)
    and changes |beta| a little (the min-jump pulse is not a pure tone).
At the stabilizer (2 beta = l) chi has a maximum, so the response is quadratic. Off the peak
(2 beta = l (1 + eps0) e^{i phi0}) it is linear and sign-sensitive.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .measure import DELTA0, ETA0, CDPulse, Hardware, ancilla_start
from .states import displacement


# --------------------------------------------------------------------------- CD displacement
def _slot_integrals_t(dt: float, n_slots: int, delta: float) -> np.ndarray:
    t0 = np.arange(n_slots) * dt
    if abs(delta) == 0:
        return np.full(n_slots, dt, dtype=np.complex128)
    return (np.exp(1j * delta * (t0 + dt)) - np.exp(1j * delta * t0)) / (1j * delta)


def cd_beta(pulse: CDPulse, hw: Hardware) -> complex:
    """Exact per-branch displacement beta of the real pulse on hardware ``hw`` (cd_v2)."""
    w = np.asarray(pulse.omega[:, 0], dtype=np.float64) + 1j * np.asarray(pulse.omega[:, 1])
    integ = _slot_integrals_t(pulse.dt, len(w), hw.delta)
    return complex(-0.5j * hw.eta * hw.omega_scale * np.sum(w * integ))


def residual_turn(pulse: CDPulse, hw: Hardware) -> float:
    """Angle of the residual oscillator turn R = exp(-i angle n) left by an unknown delta."""
    return float((hw.delta - pulse.frame_delta) * pulse.T)


# --------------------------------------------------------------------------- settings
@dataclass(frozen=True)
class Setting:
    """One measurement setting built from the fixed nominal stabilizer pulse.

    scale  : pulse amplitude multiplier -> CD length l * scale (eps0 = scale - 1)
    phi    : extra laser phase -> CD direction turned by phi (q axis: base 0, p axis: base pi/2)
    axis   : "q" (D(l ...)) or "p" (D(i l ...))
    theta, phi_anc : ancilla pre-rotation R(theta, phi_anc) (Fluhmann), theta = 0: Re <D>
    wait_us: split the CD into two halves with a wait in between (lever arm for delta)
    pauli  : CD half as long (alpha = l/2: logical Pauli, needs a KNOWN logical state)
    """

    name: str
    scale: float = 1.0
    phi: float = 0.0
    axis: str = "q"
    theta: float = 0.0
    phi_anc: float = 0.0
    wait_us: float = 0.0
    pauli: bool = False


def setting_pulse(base: CDPulse, s: Setting) -> CDPulse:
    """Pulse for setting ``s`` from the nominal stabilizer pulse ``base`` (x = l/2 real).

    Amplitude scaling, laser phase and a split with a wait are all done on the same hardware:
    the second half after the wait gets the laser phase e^{-i frame_delta wait} so the nominal
    displacement is unchanged (the laser follows the motional frame).
    """
    w = np.asarray(base.omega[:, 0], dtype=np.float64) + 1j * np.asarray(base.omega[:, 1])
    x = complex(base.x)
    f = s.scale * (0.5 if s.pauli else 1.0)
    ph = s.phi + (math.pi / 2 if s.axis == "p" else 0.0)
    w = w * f * np.exp(1j * ph)
    x = x * f * np.exp(1j * ph)
    if s.wait_us > 0:
        n = len(w)
        h = n // 2
        nw = int(round(s.wait_us / base.dt))
        tw = nw * base.dt
        w = np.concatenate(
            [w[:h], np.zeros(nw, dtype=np.complex128), w[h:] * np.exp(-1j * base.frame_delta * tw)]
        )
    return CDPulse(np.stack([w.real, w.imag], axis=1), base.dt, x, base.frame_delta)


def ancilla_coeff(theta: float, phi_anc: float) -> complex:
    """c_+^* c_- for the ancilla R(theta, phi)|1> (sigma_x-basis amplitudes)."""
    anc = ancilla_start(theta, phi_anc)
    cp = (anc[0] + anc[1]) / math.sqrt(2.0)
    cm = (anc[0] - anc[1]) / math.sqrt(2.0)
    return complex(np.conj(cp) * cm)


def char(psi: np.ndarray, alpha: complex) -> complex:
    """chi(alpha) = <psi|D(alpha)|psi> (exact Laguerre matrix elements, cropped)."""
    return complex(np.vdot(psi, displacement(alpha, psi.shape[0]) @ psi))


def p_plus(psis, beta: complex, theta: float = 0.0, phi_anc: float = 0.0) -> np.ndarray:
    """P(+1) = 1/2 - Re(c_+^* c_- chi(-2 beta)) for each state in ``psis`` (fresh each shot)."""
    k = ancilla_coeff(theta, phi_anc)
    D = displacement(-2.0 * complex(beta), psis[0].shape[0])
    return np.array([0.5 - (k * np.vdot(p, D @ p)).real for p in psis])


# --------------------------------------------------------------------------- Fisher information
@dataclass
class Model:
    """P(+1) of a list of settings as a function of drift params (eps_eta, delta_offset_khz).

    The probability is the average over ``psis`` (random unknown logical state each shot), or
    over a known state if one is given per setting (``known``: setting name -> state list).
    """

    base: CDPulse
    settings: list
    psis: list
    known: dict | None = None

    def hw(self, eps: float, dkhz: float, omega_rel: float = 0.0) -> Hardware:
        return Hardware(
            eta=ETA0 * (1.0 + eps),
            omega_scale=1.0 + omega_rel,
            delta=DELTA0 + 2.0 * math.pi * 1e-3 * dkhz,
        )

    def probs(self, eps: float, dkhz: float, psis=None) -> np.ndarray:
        out = []
        for s in self.settings:
            st = psis if psis is not None else (self.known or {}).get(s.name, self.psis)
            b = cd_beta(setting_pulse(self.base, s), self.hw(eps, dkhz))
            out.append(float(np.mean(p_plus(st, b, s.theta, s.phi_anc))))
        return np.array(out)

    def jacobian(self, eps=0.0, dkhz=0.0, h_eps=1e-4, h_khz=1e-3) -> np.ndarray:
        """dP/d(eps, delta_kHz), central differences, shape (n_settings, 2)."""
        je = (self.probs(eps + h_eps, dkhz) - self.probs(eps - h_eps, dkhz)) / (2 * h_eps)
        jd = (self.probs(eps, dkhz + h_khz) - self.probs(eps, dkhz - h_khz)) / (2 * h_khz)
        return np.stack([je, jd], axis=1)


def fisher(p: np.ndarray, jac: np.ndarray, shots) -> np.ndarray:
    """Binomial Fisher matrix sum_s N_s grad P_s grad P_s^T / (P_s (1 - P_s))."""
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1 - 1e-12)
    n = np.broadcast_to(np.asarray(shots, dtype=np.float64), p.shape)
    w = n / (p * (1 - p))
    return (jac * w[:, None]).T @ jac


def crb(F: np.ndarray) -> np.ndarray:
    """Cramer-Rao standard deviations sqrt(diag(F^-1)); inf if F is singular."""
    if np.linalg.cond(F) > 1e12:
        return np.full(F.shape[0], np.inf)
    return np.sqrt(np.diag(np.linalg.inv(F)))


def loglik_grid(counts: np.ndarray, shots, P_grid: np.ndarray) -> np.ndarray:
    """Binomial log-likelihood of ``counts`` (n_settings,) for each grid row of P
    (shape (..., n_settings))."""
    P = np.clip(P_grid, 1e-9, 1 - 1e-9)
    n = np.asarray(shots, dtype=np.float64)
    return (counts * np.log(P) + (n - counts) * np.log(1 - P)).sum(axis=-1)


# --------------------------------------------------------------------------- motional dephasing
def cd_slot_betas(pulse: CDPulse, hw: Hardware) -> np.ndarray:
    """Per-slot displacements b_k (interaction picture of delta n); sum_k b_k = cd_beta."""
    w = np.asarray(pulse.omega[:, 0], dtype=np.float64) + 1j * np.asarray(pulse.omega[:, 1])
    return -0.5j * hw.eta * hw.omega_scale * w * _slot_integrals_t(pulse.dt, len(w), hw.delta)


def p_plus_dephased(
    psis,
    pulse: CDPulse,
    hw: Hardware,
    gamma_hz: float,
    theta: float = 0.0,
    phi_anc: float = 0.0,
    n_samples: int = 300,
    seed: int = 0,
) -> np.ndarray:
    """P(+1) with Markov motional dephasing (coherence of |0>+|1> ~ exp(-2 pi gamma t), i.e.
    a random phase walk with variance 2 * 2 pi gamma per us * 1e-6 per unit time), Monte Carlo.

    Random kicks R(phi) = exp(-i phi n) commute with delta n and act the same in both ancilla
    sectors; pushed through the displacements they give beta_eff = sum_k b_k e^{i Phi_k}
    (Phi_k = phase walked before slot k), so P = 1/2 - Re(c_+^* c_- <chi(-2 beta_eff)>).
    Same ``seed`` -> common random numbers (use for finite differences).
    """
    b = cd_slot_betas(pulse, hw)
    rng = np.random.default_rng(seed)
    var = 2.0 * 2.0 * math.pi * gamma_hz * 1e-6 * pulse.dt  # per slot, t in us
    steps = rng.normal(0.0, math.sqrt(var), size=(n_samples, len(b)))
    Phi = np.cumsum(steps, axis=1) - steps  # phase before slot k
    beff = (b[None, :] * np.exp(1j * Phi)).sum(axis=1)
    k = ancilla_coeff(theta, phi_anc)
    acc = np.zeros(len(psis))
    for be in beff:
        D = displacement(-2.0 * be, psis[0].shape[0])
        acc += np.array([(k * np.vdot(p, D @ p)).real for p in psis])
    return 0.5 - acc / n_samples
