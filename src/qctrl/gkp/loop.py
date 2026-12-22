"""Closed calibration loop for the GKP stabilizer CD (GKP plan step 5).

    calibration shots at the CURRENT pulse -> ML estimate of (eta*Omega, delta)
    -> compile a new CD pulse for the estimate -> stabilizer measurement with it

Conventions as in ``measure`` / ``drift_info`` / ``estimator`` (Fluhmann 2019 Fig. 1d, ancilla
starts |1>, +1 = dark = |1>, cd_v2, theta = 0). Drift coordinates are absolute w.r.t. the
nominal ETH hardware: ``eps`` = eta*Omega / (eta0*Omega0) - 1 (a CD only sees the product),
``dhz`` = delta - delta0 in Hz.

Exact facts used (cd_v2, piecewise-constant pulse, see ``drift_info``): any pulse acts as
U_+ = e^{i ph} R D(beta), U_- = Pi U_+ Pi, with beta = cd_beta(pulse, hw) and the residual turn
R = exp(-i (delta - frame_delta) T n). So the effect of (pulse, truth) on the measurement is
fully described by (beta, turn), and ``MeasurementMetric`` maps those to P(+1), the
measurement fidelity F_meas and the post-measurement state fidelity, vs the ideal drift-free
gate D(+-x).

Compiler interface (v37 drops in here): ``compile_cd(x, eta_omega, delta, T) -> CDPulse`` with
eta_omega = eta * Omega_scale (nominal ETA0) and delta in rad/us. The returned pulse's
``frame_delta`` is the delta it was compiled for (the software frame tracks it).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import brentq
from scipy.special import eval_laguerre

from .drift_info import Setting, cd_beta, residual_turn
from .estimator import UNIFORM, CharTable, prob_grid
from .measure import DELTA0, ETA0, X_STAB, CDPulse, Hardware, min_jump_cd_omega
from .states import annihilation, gkp_state

Compiler = Callable[[complex, float, float, float], CDPulse]
LABELS = ("0", "1", "+", "-")


def hw_of(eps: float, dhz: float) -> Hardware:
    """Hardware with drive product eta*Omega = eta0 (1 + eps) and delta = delta0 + 2 pi dhz."""
    return Hardware(eta=ETA0 * (1.0 + eps), omega_scale=1.0, delta=DELTA0 + 2e-6 * math.pi * dhz)


def eps_dhz_of(eta_omega: float, delta: float) -> tuple[float, float]:
    return eta_omega / ETA0 - 1.0, (delta - DELTA0) / (2e-6 * math.pi)


# --------------------------------------------------------------------------- compilers
def compile_cd_exact(
    x: complex, eta_omega: float, delta: float, T: float = 100.0, n_slots: int = 200
) -> CDPulse:
    """Ideal compiler: smoothest pulse that makes D(+-x) exactly on hardware (eta_omega, delta)
    (``min_jump_cd_omega``; the same construction as the step-1 nominal pulse)."""
    w = min_jump_cd_omega(x, T, n_slots, eta=eta_omega, delta=delta)
    return CDPulse(w, T / n_slots, complex(x), delta)


# Default compiler for the loop. Interface for the trained big-CD model (v37): any callable
# compile_cd(x, eta_omega, delta, T) -> CDPulse (frame_delta = told delta) can replace it.
compile_cd: Compiler = compile_cd_exact


@dataclass
class ToldCompiler:
    """Cheap analytic fix of a fixed base pulse (compiled for eta0, delta0): amplitude divided
    by (eta_omega / eta0) and the laser tone shifted by (delta - delta0) (per-slot phase
    e^{-i (delta - delta0) t_k}, t_k = slot midpoint); the software frame tracks delta."""

    base: CDPulse

    def __call__(self, x, eta_omega, delta, T=None) -> CDPulse:
        if T is not None and abs(T - self.base.T) > 1e-9:
            raise ValueError("this compiler cannot change the gate time")
        b = self.base
        w = np.asarray(b.omega[:, 0]) + 1j * np.asarray(b.omega[:, 1])
        tm = (np.arange(len(w)) + 0.5) * b.dt
        ph = complex(x) / complex(b.x)  # also allows a different x (scale + phase)
        w = w * ph * (ETA0 / eta_omega) * np.exp(-1j * (delta - b.frame_delta) * tm)
        return CDPulse(np.stack([w.real, w.imag], axis=1), b.dt, complex(x), delta)


def trace_fid_displacement(d: float, K: int = 45) -> float:
    """Trace fidelity |Tr_K D(d)| / K of a pure displacement error |d| on n < K."""
    s = d * d
    return float(abs(math.exp(-s / 2) * sum(eval_laguerre(n, s) for n in range(K))) / K)


@dataclass
class ResidualCompiler:
    """Compiler with a realistic residual error ("FNO-like"): ``inner`` pulse plus a smooth
    random perturbation (sum of sin(k pi t / T), k = 1..4, random complex weights), scaled so the
    gate trace fidelity on qubit (x) {n < K} at the TOLD hardware is exactly 1 - infid.
    For cd_v2 every pulse error is a displacement error, so this is a random coherent beta
    error of fixed size |d beta|, drawn anew at every compile (not learnable by the loop)."""

    inner: Compiler
    infid: float = 2e-3
    K: int = 45
    seed: int = 0
    rng: np.random.Generator = field(init=False)
    d_target: float = field(init=False)

    def __post_init__(self):
        self.rng = np.random.default_rng(self.seed)
        self.d_target = brentq(
            lambda d: trace_fid_displacement(d, self.K) - (1 - self.infid), 1e-9, 0.2
        )

    def __call__(self, x, eta_omega, delta, T=100.0) -> CDPulse:
        p = self.inner(x, eta_omega, delta, T)
        n = len(p.omega)
        tm = (np.arange(n) + 0.5) / n
        k = np.arange(1, 5)[:, None]
        c = self.rng.normal(size=4) + 1j * self.rng.normal(size=4)
        dw = (c[:, None] * np.sin(np.pi * k * tm[None, :])).sum(axis=0)
        hw = Hardware(eta=eta_omega, omega_scale=1.0, delta=delta)
        unit = CDPulse(np.stack([dw.real, dw.imag], axis=1), p.dt, 0.0, delta)
        db = cd_beta(unit, hw)
        dw = dw * (self.d_target / abs(db))
        w = p.omega[:, 0] + 1j * p.omega[:, 1] + dw
        return CDPulse(np.stack([w.real, w.imag], axis=1), p.dt, p.x, p.frame_delta)


# --------------------------------------------------------------------------- metrics
class MeasurementMetric:
    """P(+1), F_meas and post-measurement state fidelity of the stabilizer measurement for a CD
    with displacement ``beta`` and residual turn ``turn`` (rad), vs the ideal gate D(+-x) with no
    turn, on finite-energy square GKP states (q stabilizer; the p one is the same by symmetry
    for the 4-state average). Displacements via an eigendecomposition of the truncated
    generator (exactly unitary; cutoff ``c`` must be converged)."""

    def __init__(self, delta_gkp: float = 0.30, cutoff: int = 140, x: complex = X_STAB, K=45):
        a = annihilation(cutoff)
        G = a.conj().T - a  # real antisymmetric, D(r) = expm(r G)
        lam, V = np.linalg.eigh(1j * G)  # 1j G Hermitian: G = -i V lam V^dag
        self.lam, self.V, self.Vh = lam, V, V.conj().T
        self.n = np.arange(cutoff)
        self.c, self.K, self.x = cutoff, K, complex(x)
        self.psis = np.stack([gkp_state(k, delta_gkp, cutoff) for k in LABELS], axis=1)
        self.par = np.where(self.n % 2 == 0, 1.0, -1.0)
        self.ref = self._branches(self.x, 0.0)
        self.DxK = self.D(self.x)[:, :K].conj()

    def D(self, beta: complex) -> np.ndarray:
        r, ph = abs(beta), np.angle(beta)
        e = np.exp(1j * ph * self.n)
        Dr = (self.V * np.exp(-1j * self.lam * r)) @ self.Vh
        return e[:, None] * Dr * e.conj()[None, :]

    def _branches(self, beta, turn):
        """Unnormalised post-measurement oscillator states for +1 / -1 (columns = states)."""
        return self._branches_U(np.exp(-1j * turn * self.n)[:, None] * self.D(beta))

    def _branches_U(self, U):
        up = U @ self.psis
        um = self.par[:, None] * (U @ (self.par[:, None] * self.psis))
        return (up + um) / 2.0, (up - um) / 2.0

    def evaluate(self, beta: complex, turn: float) -> dict:
        U = np.exp(-1j * turn * self.n)[:, None] * self.D(beta)
        ap, am = self._branches_U(U)
        rp, rm = self.ref
        pp, pm = (abs(ap) ** 2).sum(0), (abs(am) ** 2).sum(0)
        qp = (abs(rp) ** 2).sum(0)
        op = abs((ap.conj() * rp).sum(0))  # = sqrt(P Q) |<psi|phi>|
        om = abs((am.conj() * rm).sum(0))
        f_meas = (op + om) ** 2
        f_state = (op**2 / np.maximum(pp, 1e-300)) + (om**2 / np.maximum(pm, 1e-300))
        # gate trace fidelity on qubit (x) {n < K}: |Tr_K(D(x)^dag R D(beta))| / K
        g = abs(np.sum(self.DxK * U[:, : self.K])) / self.K
        return {
            "p_plus": pp,
            "dp": pp - qp,
            "f_meas": f_meas,
            "f_state": f_state,
            "gate_f": float(g),
        }


def evaluate_pulse(metric: MeasurementMetric, pulse: CDPulse, eps: float, dhz: float) -> dict:
    hw = hw_of(eps, dhz)
    return metric.evaluate(cd_beta(pulse, hw), residual_turn(pulse, hw))


# --------------------------------------------------------------------------- estimator
@dataclass
class LocalML:
    """Binomial ML of the absolute drift (eps, dhz) from counts taken with settings built
    around the CURRENT pulse (``setting_pulse(current, s)``), on grids centred at the current
    operating point: wide (coarse, +-wide) -> fine (+-fine around the coarse argmax). With
    ``wide=False`` the coarse grid is the narrower tracking window (fallback to wide if the
    argmax hits its edge)."""

    table: CharTable
    settings: list[Setting]
    wide: tuple = (0.12, 250.0, 0.005, 5.0)  # half-width eps, dhz; step eps, dhz
    track: tuple = (0.04, 60.0, 0.0025, 2.0)
    fine: tuple = (0.015, 15.0, 0.0005, 0.5)
    weights: dict = field(default_factory=lambda: dict(UNIFORM))

    def probs(self, pulse: CDPulse, eps, dhz) -> np.ndarray:
        """(len(eps), len(dhz), n_settings) P(+1) for truths on the grid eps x dhz."""
        return prob_grid(pulse, self.settings, self.table, eps, dhz, self.weights)

    def probs_at(self, pulse: CDPulse, eps: float, dhz: float) -> np.ndarray:
        return self.probs(pulse, [eps], [dhz])[0, 0]

    def _argmax(self, pulse, counts, shots, ce, cd, spec):
        he, hd, se, sd = spec
        e = ce + np.arange(-he, he + 1e-12, se)
        d = cd + np.arange(-hd, hd + 1e-12, sd)
        P = np.clip(self.probs(pulse, e, d), 1e-9, 1 - 1e-9)
        ll = (counts * np.log(P) + (shots - counts) * np.log1p(-P)).sum(-1)
        i, j = np.unravel_index(np.argmax(ll), ll.shape)
        edge = i in (0, len(e) - 1) or j in (0, len(d) - 1)
        return float(e[i]), float(d[j]), edge

    def estimate(self, pulse, counts, shots, centre=(0.0, 0.0), wide=True):
        counts = np.asarray(counts, dtype=np.float64)
        e, d, edge = self._argmax(pulse, counts, shots, *centre, self.wide if wide else self.track)
        if edge and not wide:
            e, d, _ = self._argmax(pulse, counts, shots, *centre, self.wide)
        e, d, _ = self._argmax(pulse, counts, shots, e, d, self.fine)
        return e, d


# --------------------------------------------------------------------------- drift truths
@dataclass
class StaticDrift:
    eps: float
    dhz: float

    def __call__(self, t):
        t = np.asarray(t, dtype=np.float64)
        return np.full(t.shape, self.eps), np.full(t.shape, self.dhz)


@dataclass
class SineDrift:
    """eps = a_e sin(2 pi t / P_e + ph_e), dhz = a_d sin(2 pi t / P_d + ph_d); t in s."""

    a_e: float
    a_d: float
    p_e: float
    p_d: float
    ph_e: float = 0.0
    ph_d: float = 0.0

    def __call__(self, t):
        t = np.asarray(t, dtype=np.float64)
        return (
            self.a_e * np.sin(2 * np.pi * t / self.p_e + self.ph_e),
            self.a_d * np.sin(2 * np.pi * t / self.p_d + self.ph_d),
        )


class RandomWalkDrift:
    """Brownian (eps, dhz) on a 1 s grid, rms change s_e, s_d per sqrt(hour), reflected at the
    box +-box_e, +-box_d; start (e0, d0). Linear interpolation between grid points."""

    def __init__(self, s_e, s_d, box_e, box_d, t_max, e0=0.0, d0=0.0, seed=0):
        rng = np.random.default_rng(seed)
        n = int(t_max) + 2
        self.t = np.arange(n, dtype=np.float64)
        k = 1.0 / math.sqrt(3600.0)
        self.e = _reflect(e0 + np.cumsum(np.r_[0, rng.normal(0, s_e * k, n - 1)]), box_e)
        self.d = _reflect(d0 + np.cumsum(np.r_[0, rng.normal(0, s_d * k, n - 1)]), box_d)

    def __call__(self, t):
        t = np.asarray(t, dtype=np.float64)
        return np.interp(t, self.t, self.e), np.interp(t, self.t, self.d)


def _reflect(x, b):
    y = np.mod(x + b, 4 * b)
    return np.where(y > 2 * b, 4 * b - y, y) - b


# --------------------------------------------------------------------------- the loop
@dataclass
class LoopConfig:
    shots: int = 1000  # per setting
    period_s: float = 120.0  # one calibration block every period
    est_time_s: float = 14.1  # dead time of one calibration block (all settings)
    t_max_s: float = 7200.0
    sample_s: float = 10.0  # metric sampled on this grid


def run_tracking(
    drift,
    compiler: Compiler,
    est: LocalML,
    nominal: CDPulse,
    metric_fn,
    cfg: LoopConfig,
    rng: np.random.Generator,
    T: float = 100.0,
) -> dict:
    """One trajectory of the closed loop. Block k occupies [k P, k P + t_est] (dead: no
    stabilizer measurements); its counts are drawn with the truth at the block midpoint and the
    pulse in use; the new pulse is used from the block end. ``metric_fn(pulse, eps, dhz)``."""
    pulse, op = nominal, (0.0, 0.0)
    times = np.arange(0.0, cfg.t_max_s, cfg.sample_s)
    te, td = drift(times)
    starts = np.arange(0.0, cfg.t_max_s, cfg.period_s)
    out = {"t": times, "eps_true": te, "dhz_true": td, "avail": np.ones(len(times), bool)}
    rows = []
    est_log = []
    k_next = 0
    for i, t in enumerate(times):
        while k_next < len(starts) and starts[k_next] + cfg.est_time_s <= t:
            t0 = starts[k_next]
            me, md = drift(t0 + cfg.est_time_s / 2)
            P = est.probs_at(pulse, float(me), float(md))
            counts = rng.binomial(cfg.shots, P)
            e, d = est.estimate(pulse, counts, cfg.shots, centre=op, wide=(k_next == 0))
            est_log.append((t0, float(me), float(md), e, d))
            op = (e, d)
            pulse = compiler(X_STAB, ETA0 * (1 + e), DELTA0 + 2e-6 * math.pi * d, T)
            k_next += 1
        k_cur = int(t // cfg.period_s)
        if k_cur < len(starts) and t < starts[k_cur] + cfg.est_time_s:
            out["avail"][i] = False
        rows.append(metric_fn(pulse, float(te[i]), float(td[i])))
    out["metrics"] = rows
    out["estimates"] = np.array(est_log)
    return out


def run_recalibrate(
    drift, compiler: Compiler, nominal, metric_fn, cfg: LoopConfig, T: float = 100.0
) -> dict:
    """Stop and recalibrate: every period, dead for est_time_s, then PERFECT parameters (truth
    at the block end) and an exact compile, held until the next block."""
    times = np.arange(0.0, cfg.t_max_s, cfg.sample_s)
    te, td = drift(times)
    out = {"t": times, "eps_true": te, "dhz_true": td, "avail": np.ones(len(times), bool)}
    rows, pulse, k_done = [], nominal, -1
    for i, t in enumerate(times):
        k = int(t // cfg.period_s)
        t_end = k * cfg.period_s + cfg.est_time_s
        if t < t_end:
            out["avail"][i] = False
        elif k != k_done:
            e, d = drift(t_end)
            pulse = compiler(X_STAB, ETA0 * (1 + float(e)), DELTA0 + 2e-6 * math.pi * float(d), T)
            k_done = k
        rows.append(metric_fn(pulse, float(te[i]), float(td[i])))
    out["metrics"] = rows
    return out
