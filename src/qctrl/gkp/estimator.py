"""Drift estimator from GKP modular-measurement counts (GKP plan step 4).

Model (exact for cd_v2, see ``drift_info``): a fresh-state shot of setting s gives
    P_s(+1) = 1/2 - Re(k_s chi(-2 beta_s(eps, delta)))
with beta_s = (1 + eps) beta_s(0, delta) (eps = relative error of the drive product eta * Omega;
eta and Omega cannot be told apart by a CD) and chi = state-averaged characteristic function.

To make grids of P(eps, delta) cheap, chi_j(alpha) of each logical state j is tabulated once on a
polar grid around the q stabilizer (|alpha| ~ l, angle within +-0.8 rad) and interpolated with a
bicubic spline. Two exact symmetries of every square-GKP logical state cover all other alphas:
  * parity:  chi_j(-alpha) = chi_j(alpha) (chi is real),
  * Fourier: chi_j(alpha) = chi_F(j)(-i alpha) with F: 0 <-> +, 1 <-> -  (p axis -> q axis).

Estimator: binomial maximum likelihood on a fine (eps, delta) grid (uniform prior on the grid,
argmax), optionally restricted to a delta window (two-stage use: coarse set first).

Markov motional dephasing (random phase walk, coherence of |0>+|1> ~ exp(-2 pi gamma t)) enters
through beta_eff = sum_k b_k e^{i Phi_k} (``drift_info.p_plus_dephased``); here vectorised over
the grid with common random numbers. Spin T2 is applied as a contrast factor exp(-T / T2)
(rough approximation, as in step 3).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import RectBivariateSpline

from .drift_info import Setting, ancilla_coeff, setting_pulse
from .measure import DELTA0, CDPulse
from .states import displacement

LABELS = ("0", "1", "+", "-")
_FOURIER = {"0": "+", "1": "-", "+": "0", "-": "1"}


# --------------------------------------------------------------------------- chi table
class CharTable:
    """Spline tables of chi_j(alpha) for the four logical states, polar grid near alpha = l."""

    def __init__(
        self,
        states: dict,
        r_range=(0.8, 3.5),
        th_max=0.8,
        dr=0.02,
        dth=0.01,
    ):
        self.r = np.arange(r_range[0], r_range[1] + 1e-9, dr)
        self.th = np.arange(-th_max, th_max + 1e-9, dth)
        c = next(iter(states.values())).shape[0]
        vals = {k: np.empty((len(self.r), len(self.th))) for k in states}
        for i, r in enumerate(self.r):
            for j, t in enumerate(self.th):
                D = displacement(r * np.exp(1j * t), c)
                for k, psi in states.items():
                    vals[k][i, j] = np.vdot(psi, D @ psi).real
        self.vals = vals
        self.states = states
        self.n_exact = 0
        self.spl = {k: RectBivariateSpline(self.r, self.th, v, kx=3, ky=3) for k, v in vals.items()}

    @classmethod
    def from_values(cls, r, th, vals, states: dict | None = None):
        """Rebuild from cached values; ``states`` enables the exact fallback outside the table."""
        self = cls.__new__(cls)
        self.r, self.th, self.vals = np.asarray(r), np.asarray(th), vals
        self.states, self.n_exact = states, 0
        self.spl = {k: RectBivariateSpline(self.r, self.th, v, kx=3, ky=3) for k, v in vals.items()}
        return self

    def chi(self, alpha, weights: dict) -> np.ndarray:
        """Weighted chi sum_j w_j chi_j(alpha) (any shape), via parity + Fourier symmetry."""
        a = np.asarray(alpha, dtype=np.complex128)
        shp = a.shape
        a = a.ravel()
        a = np.where(a.real < 0, -a, a)  # parity
        pax = np.abs(np.angle(a)) > math.pi / 4
        a = np.where(pax, -1j * a, a)  # p region -> q region (swap states)
        a = np.where(a.real < 0, -a, a)
        r, t = np.abs(a), np.angle(a)
        bad = (r < self.r[0]) | (r > self.r[-1]) | (np.abs(t) > self.th[-1])
        if bad.any() and self.states is None:
            raise ValueError(
                f"alpha outside the chi table: |alpha| {r.min():.3f}-{r.max():.3f}, "
                f"angle {np.abs(t).max():.3f}"
            )
        rc, tc = np.clip(r, self.r[0], self.r[-1]), np.clip(t, -self.th[-1], self.th[-1])
        out = np.zeros(a.shape)
        for k, w in weights.items():
            if w == 0:
                continue
            if (~pax).any():
                out[~pax] += w * self.spl[k].ev(rc[~pax], tc[~pax])
            if pax.any():
                out[pax] += w * self.spl[_FOURIER[k]].ev(rc[pax], tc[pax])
        for i in np.flatnonzero(bad):  # rare: exact Laguerre elements
            c = next(iter(self.states.values())).shape[0]
            D = displacement(a[i], c)
            sw = {k: (_FOURIER[k] if pax[i] else k) for k in weights}
            out[i] = sum(
                w * np.vdot(self.states[sw[k]], D @ self.states[sw[k]]).real
                for k, w in weights.items()
            )
        self.n_exact += int(bad.sum())
        return out.reshape(shp)


UNIFORM = {k: 0.25 for k in LABELS}


# --------------------------------------------------------------------------- beta vs delta
def _delta_rad(dhz) -> np.ndarray:
    return DELTA0 + 2.0 * math.pi * 1e-6 * np.asarray(dhz, dtype=np.float64)


def slot_betas_vs_delta(pulse: CDPulse, dhz, eta_rel: float = 0.0) -> np.ndarray:
    """Per-slot displacements b_k(delta) (shape (n_delta, n_slots)), eta = eta0 (1 + eta_rel);
    sum over k = drift_info.cd_beta. ``dhz`` = detuning offsets in Hz."""
    from .measure import ETA0

    w = np.asarray(pulse.omega[:, 0], dtype=np.float64) + 1j * np.asarray(pulse.omega[:, 1])
    d = _delta_rad(np.atleast_1d(dhz))[:, None]
    t0 = np.arange(len(w))[None, :] * pulse.dt
    integ = (np.exp(1j * d * (t0 + pulse.dt)) - np.exp(1j * d * t0)) / (1j * d)
    return -0.5j * ETA0 * (1.0 + eta_rel) * w[None, :] * integ


def phase_walks(n_slots: int, dt: float, gamma_hz: float, n_mc: int, seed: int) -> np.ndarray:
    """exp(i Phi_k) for a Markov phase walk (same convention as drift_info.p_plus_dephased)."""
    rng = np.random.default_rng(seed)
    var = 2.0 * 2.0 * math.pi * gamma_hz * 1e-6 * dt
    steps = rng.normal(0.0, math.sqrt(var), size=(n_mc, n_slots))
    return np.exp(1j * (np.cumsum(steps, axis=1) - steps))


# --------------------------------------------------------------------------- P grids
@dataclass
class Noise:
    """Rough open model: Markov motional dephasing gamma (Hz) by Monte Carlo + spin T2 contrast."""

    gamma_hz: float = 0.0
    t2_spin_us: float | None = None
    n_mc: int = 0
    seed: int = 0

    @property
    def closed(self) -> bool:
        return self.gamma_hz == 0 and self.t2_spin_us is None


def prob_grid(
    base: CDPulse,
    settings: list[Setting],
    table: CharTable,
    eps,
    dhz,
    weights: dict = UNIFORM,
    noise: Noise | None = None,
) -> np.ndarray:
    """P(+1) on the grid eps x dhz for each setting: shape (n_eps, n_delta, n_settings).

    ``eps`` = relative drive (eta * Omega) error, ``dhz`` = detuning offset in Hz.
    With ``noise``: Markov dephasing averaged over ``n_mc`` common random walks per setting
    (seed + setting index), then contrast exp(-T / T2_spin)."""
    eps = np.atleast_1d(np.asarray(eps, dtype=np.float64))
    dhz = np.atleast_1d(np.asarray(dhz, dtype=np.float64))
    noise = noise or Noise()
    out = np.empty((len(eps), len(dhz), len(settings)))
    for si, s in enumerate(settings):
        if s.theta != 0.0 or s.phi_anc != 0.0:
            raise NotImplementedError("theta = 0 only (Im chi carries no information)")
        pulse = setting_pulse(base, s)
        k = ancilla_coeff(s.theta, s.phi_anc)
        b = slot_betas_vs_delta(pulse, dhz)  # (nD, nK)
        scale = 1.0 + eps
        if noise.gamma_hz == 0:
            beta1 = b.sum(axis=1)  # (nD,)
            chi = table.chi(-2.0 * scale[:, None] * beta1[None, :], weights)
        else:
            ph = phase_walks(b.shape[1], pulse.dt, noise.gamma_hz, noise.n_mc, noise.seed + si)
            B = b @ ph.T  # (nD, n_mc)
            chi = np.empty((len(eps), len(dhz)))
            for i, sc in enumerate(scale):
                chi[i] = table.chi(-2.0 * sc * B, weights).mean(axis=1)
        p = 0.5 - (k * chi).real
        if noise.t2_spin_us:
            p = 0.5 + math.exp(-pulse.T / noise.t2_spin_us) * (p - 0.5)
        out[:, :, si] = p
    return out


def prob_points(
    base: CDPulse,
    settings: list[Setting],
    table: CharTable,
    eps,
    dhz,
    weights: dict = UNIFORM,
    noise: Noise | None = None,
) -> np.ndarray:
    """P(+1) at the points (eps[i], dhz[i]) (truths): shape (n_points, n_settings)."""
    eps = np.atleast_1d(np.asarray(eps, dtype=np.float64))
    dhz = np.atleast_1d(np.asarray(dhz, dtype=np.float64))
    noise = noise or Noise()
    out = np.empty((len(eps), len(settings)))
    for si, s in enumerate(settings):
        pulse = setting_pulse(base, s)
        k = ancilla_coeff(s.theta, s.phi_anc)
        b = slot_betas_vs_delta(pulse, dhz) * (1.0 + eps)[:, None]
        if noise.gamma_hz == 0:
            chi = table.chi(-2.0 * b.sum(axis=1), weights)
        else:
            ph = phase_walks(b.shape[1], pulse.dt, noise.gamma_hz, noise.n_mc, noise.seed + si)
            chi = np.concatenate(
                [
                    table.chi(-2.0 * (b[i : i + 256] @ ph.T), weights).mean(axis=1)
                    for i in range(0, len(b), 256)
                ]
            )
        p = 0.5 - (k * chi).real
        if noise.t2_spin_us:
            p = 0.5 + math.exp(-pulse.T / noise.t2_spin_us) * (p - 0.5)
        out[:, si] = p
    return out


# --------------------------------------------------------------------------- estimator
@dataclass
class GridEstimator:
    """Binomial maximum likelihood on a precomputed P grid (n_eps, n_delta, n_settings)."""

    eps: np.ndarray
    dhz: np.ndarray
    P: np.ndarray

    def __post_init__(self):
        p = np.clip(self.P.reshape(-1, self.P.shape[-1]), 1e-9, 1 - 1e-9)
        self._lp, self._lq = np.log(p), np.log1p(-p)

    def loglik(self, counts, shots) -> np.ndarray:
        """(B, n_eps * n_delta) log-likelihood for counts (B, n_settings) of +1 outcomes."""
        c = np.atleast_2d(np.asarray(counts, dtype=np.float64))
        n = np.broadcast_to(np.asarray(shots, dtype=np.float64), c.shape)
        return c @ self._lp.T + (n - c) @ self._lq.T

    def estimate(self, counts, shots, window=None, batch: int = 64, return_ll: bool = False):
        """ML (eps, delta_hz) per row of ``counts``. ``window`` = (centres_hz (B,), half_width):
        only grid points with |delta - centre| <= half_width are allowed (two-stage).
        ``return_ll``: also return the maximum log-likelihood (for profiling a nuisance)."""
        c = np.atleast_2d(np.asarray(counts, dtype=np.float64))
        nD = len(self.dhz)
        dgrid = np.tile(self.dhz, len(self.eps))
        e_out, d_out, l_out = np.empty(len(c)), np.empty(len(c)), np.empty(len(c))
        for i0 in range(0, len(c), batch):
            ll = self.loglik(c[i0 : i0 + batch], shots)
            if window is not None:
                cen = np.asarray(window[0])[i0 : i0 + batch]
                ll = np.where(np.abs(dgrid[None, :] - cen[:, None]) <= window[1], ll, -np.inf)
            idx = ll.argmax(axis=1)
            l_out[i0 : i0 + batch] = ll[np.arange(len(idx)), idx]
            e_out[i0 : i0 + batch] = self.eps[idx // nD]
            d_out[i0 : i0 + batch] = self.dhz[idx % nD]
        if return_ll:
            return e_out, d_out, l_out
        return e_out, d_out


def sample_counts(P: np.ndarray, shots, rng) -> np.ndarray:
    """Binomial(N, P) counts of +1 outcomes, P shape (..., n_settings)."""
    return rng.binomial(np.broadcast_to(np.asarray(shots), P.shape), P)


# --------------------------------------------------------------------------- time cost
@dataclass
class ShotTime:
    """Wall-clock time of one calibration shot on one ion (fresh GKP state every shot), us.

    Defaults are assumptions (not measured ETH numbers): ground-state cooling 1000 us, GKP state
    preparation 1000 us (a few CD rounds with readout and feedback), readout 60 us, classical
    decision 50 us. CD 100 us (native), wait settings add the wait."""

    cool_us: float = 1000.0
    prep_us: float = 1000.0
    readout_us: float = 60.0
    decide_us: float = 50.0

    def shot_us(self, pulse_us: float) -> float:
        return self.cool_us + self.prep_us + pulse_us + self.readout_us + self.decide_us

    def estimate_s(self, pulse_us_per_setting, shots_per_setting) -> float:
        return 1e-6 * sum(
            n * self.shot_us(t)
            for t, n in zip(
                pulse_us_per_setting,
                np.broadcast_to(shots_per_setting, len(pulse_us_per_setting)),
                strict=True,
            )
        )
