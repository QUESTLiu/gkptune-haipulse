"""Continuous sBs QEC with in-loop drift tracking, v2: one ETH noise model, ETH timing,
measurement recoil, direct logical probes, baselines (analysis/gkp_plan/sbs_loop_v2/).

Same sBs round as ``sbs_loop`` (Royer/Singh/Girvin 2020; de Neeve et al. 2022): small CD on
sigma_y, big CD on sigma_x, small CD on sigma_y, then the spin is read in Z and reset; q half
then p half (laser phase + pi/2) = one CYCLE. All gates are exact CDs (cd_v2, Lamb-Dicke):
amplitude / tone setting of fixed smooth exact pulses (``min_jump_cd_omega``); no FNO.

ETH timing (de Neeve 2022 supp. A2: round ~75 us, cycle ~150 us, optical pumping ~10 us):
half = small 5 us + big 50 us + small 5 us + repump 10 us + 5 us gaps = 75 us.

Noise model ``NoiseV2`` (de Neeve 2022 supp. E2 unless marked "assumed"):
  * trap frequency = delta:  delta(t) = delta_slow(t) + mains(t) [truth only, see ``Mains``]
    + white dephasing D[n] at gamma3 = 20 /s (coherence exp(-gamma3 t / 2) = exp(-2 pi g t),
    g = 20 / (4 pi) = 1.59 Hz). mains = 50 Hz harmonics with amplitudes (25, 1, 29, 3, 31) Hz
    at (50, ..., 250) Hz, random phases per run; delta_slow = de Neeve's slow Gaussian spread
    of width 2 pi x 6 Hz (quasi-static per run) or a scenario drift.
  * heating 10 quanta / s: D[a] + D[a^dag] at 10 /s each (exact Gaussian diffusion).
  * recoil: every time the spin is found in |1>_S (= D5/2, the RARE outcome -1 here) it is
    repumped (854 nm), ~2 photons, quadrature kick ||(dq, dp)|| = 0.13 (main text), i.e. a
    random displacement with E|alpha|^2 = 0.13^2 / 2 (q = (a + a^dag)/sqrt 2). The supplement
    writes dq^2 + dp^2 = 0.13; we use the main-text reading (it matches a photon-recoil estimate
    at eta_854 ~ 0.06, eta_393 ~ 0.14); ``recoil_var`` can be changed.
  * spin T2 1.7 ms (docs/physics.md), white, as sigma_z kicks after CD 1 and CD 2.
  * readout ("meas"):
      - ("ideal", flip): projective Z readout with no extra recoil, symmetric flip (bound; a
        single 40Ca+ cannot do this: a bright detection scatters ~1000 photons);
      - ("herald", eff, p_bg): no fluorescence detection at all; the 393 nm photon emitted in
        the repump of |1>_S is detected with efficiency eff, background click p_bg per repump
        window (assumed values). This keeps de Neeve's sequence unchanged.
Probes, estimator tables and the truth use the SAME channels; the estimator's copy can be
mismatched (``NoiseV2.scaled``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import expm

from .drift_info import cd_beta
from .loop import hw_of
from .measure import CDPulse, min_jump_cd_omega
from .sbs_loop import ToldPulseSet, record_index
from .states import binned_paulis, gkp_state

T_HALF_ETH, T_BIG_ETH, T_SMALL_ETH, DT_SLOT = 75.0, 50.0, 5.0, 0.5
MAINS_HZ = (50.0, 100.0, 150.0, 200.0, 250.0)
MAINS_AMP_HZ = (25.0, 1.0, 29.0, 3.0, 31.0)
GAMMA3_HZ = 20.0 / (4.0 * math.pi)
RECOIL_VAR = 0.13**2 / 2.0
M_WIN = 3
# dither fixed IN ADVANCE from the model (Fisher information of the window records x the
# table logical cost, ideal readout, 10 s memory, de Neeve prior 1 % / 6 Hz; NOT from test runs):
# (+-0.5 %, +-6 Hz) is within 1 % of the optimum total cost
DITHER_V2 = ((0.005, 0.0), (-0.005, 0.0), (0.0, 6.0), (0.0, -6.0))
TAU_MEM_S = 10.0  # ONE forgetting rule for every scenario: forget = exp(-T_block / 10 s)
PRIOR = (0.03, 20.0)  # weak prior sigma on (eps, delta Hz), fixed in advance
LABELS = ("0", "1", "+", "-")
_SPIN_W = {
    "X": np.array([[1, 1], [1, -1]], dtype=np.complex128) / math.sqrt(2.0),
    "Y": np.array([[1, 1], [1j, -1j]], dtype=np.complex128) / math.sqrt(2.0),
}


# --------------------------------------------------------------------------- noise
@dataclass(frozen=True)
class NoiseV2:
    gamma_hz: float = GAMMA3_HZ
    t2_us: float | None = 1700.0
    heat_per_s: float = 10.0
    recoil_var: float = RECOIL_VAR
    meas: tuple = ("ideal", 0.01)
    mains_scale: float = 1.0  # truth mains amplitudes x this (estimator: its assumed value)
    delta_slow_sigma_hz: float = 6.0  # de Neeve slow Gaussian spread (truth draws)
    name: str = "eth_v2"

    @property
    def rec_ab(self) -> tuple[float, float]:
        """(a, b) = (P(record -1 | true +1), P(record +1 | true -1))."""
        if self.meas[0] == "ideal":
            return float(self.meas[1]), float(self.meas[1])
        eff, pbg = float(self.meas[1]), float(self.meas[2])
        return pbg, (1.0 - eff) * (1.0 - pbg)

    @property
    def closed(self) -> bool:
        return (
            self.gamma_hz == 0
            and not self.t2_us
            and self.heat_per_s == 0
            and self.recoil_var == 0
            and self.rec_ab == (0.0, 0.0)
            and self.mains_scale == 0
        )

    def scaled(self, f: float) -> NoiseV2:
        """Every noise strength x f (T2 / f, herald efficiency / f): the estimator's mismatched
        copy (f = 1.3: assumes 30 % more noise, 0.7: 30 % less)."""
        if self.meas[0] == "ideal":
            meas = ("ideal", self.meas[1] * f)
        else:
            meas = ("herald", min(1.0, self.meas[1] / f), self.meas[2] * f)
        return replace(
            self,
            gamma_hz=self.gamma_hz * f,
            t2_us=None if not self.t2_us else self.t2_us / f,
            heat_per_s=self.heat_per_s * f,
            recoil_var=self.recoil_var * f,
            meas=meas,
            mains_scale=self.mains_scale * f,
            name=f"{self.name}_x{f:g}",
        )


CLOSED_V2 = NoiseV2(
    gamma_hz=0.0,
    t2_us=None,
    heat_per_s=0.0,
    recoil_var=0.0,
    meas=("ideal", 0.0),
    mains_scale=0.0,
    delta_slow_sigma_hz=6.0,
    name="closed",
)
ETH_V2 = NoiseV2()  # ideal (recoil-free) readout bound, flip 1 %
ETH_V2_H10 = NoiseV2(meas=("herald", 0.10, 1e-3), name="eth_v2_h10")
ETH_V2_H1 = NoiseV2(meas=("herald", 0.01, 1e-3), name="eth_v2_h1")
# all of the 16.4 ms motional T2 white (gamma 9.7 Hz), no mains: bound
ETH_WHITE = NoiseV2(gamma_hz=9.7, mains_scale=0.0, name="eth_white")


# --------------------------------------------------------------------------- mains
@dataclass
class Mains:
    """delta_mains(t) = sum_k s A_k cos(2 pi f_k t + phi_k) (Hz). ``phases`` random per run
    (no line trigger; with a line trigger only the start phase is fixed, which does not change
    the statistics of a continuous multi-second run)."""

    phases: np.ndarray
    scale: float = 1.0
    amps: tuple = MAINS_AMP_HZ
    freqs: tuple = MAINS_HZ

    @classmethod
    def random(cls, rng, scale=1.0):
        return cls(rng.uniform(0, 2 * math.pi, len(MAINS_HZ)), scale)

    def avg(self, t0: float, t1: float) -> float:
        """Mean of delta_mains over [t0, t1] (s), Hz."""
        if self.scale == 0:
            return 0.0
        s = 0.0
        for A, f, ph in zip(self.amps, self.freqs, self.phases, strict=True):
            w = 2 * math.pi * f
            s += A * (math.sin(w * t1 + ph) - math.sin(w * t0 + ph)) / (w * (t1 - t0))
        return self.scale * s


def mains_nodes(scale: float = 1.0, n: int = 64, n_samp: int = 400_000, seed: int = 7):
    """Equal-weight quadrature nodes of the instantaneous mains offset distribution (Hz)."""
    if scale == 0:
        return np.zeros(1), np.ones(1)
    rng = np.random.default_rng(seed)
    ph = rng.uniform(0, 2 * math.pi, (n_samp, len(MAINS_HZ)))
    m = scale * (np.cos(ph) @ np.asarray(MAINS_AMP_HZ))
    q = np.quantile(m, (np.arange(n) + 0.5) / n)
    return q, np.full(n, 1.0 / n)


# --------------------------------------------------------------------------- diffusion
class DiffusionMap:
    """Exact exp(s2 (D[a] + D[a^dag])) (Gaussian random displacement, E|alpha|^2 = s2) times
    white dephasing exp(-var/2 (m - n)^2), on Hermitian density matrices. Both maps act on
    each diagonal rho_{m, m+k} separately (they commute); precomputed per offset k."""

    def __init__(self, c: int, s2: float, deph_var: float = 0.0):
        self.c, self.s2, self.var = c, s2, deph_var
        k = np.arange(c)[:, None]
        m = np.arange(c)[None, :]
        self.valid = (m + k) < c
        self.rows = np.broadcast_to(m, (c, c))
        self.cols = np.minimum(m + k, c - 1)
        E = np.zeros((c, c, c), dtype=np.complex128)
        for kk in range(c):
            n = c - kk
            mm = np.arange(n, dtype=np.float64)
            Lk = np.diag(-(2 * mm + kk + 1))
            if n > 1:
                off_up = np.sqrt((mm[:-1] + 1) * (mm[:-1] + 1 + kk))
                Lk += np.diag(off_up, 1) + np.diag(off_up, -1)
            Ek = expm(s2 * Lk) if s2 > 0 else np.eye(n)
            E[kk, :n, :n] = Ek * math.exp(-0.5 * deph_var * kk * kk)
        self.E = E
        self.trivial = s2 == 0 and deph_var == 0

    def __call__(self, rho: np.ndarray) -> np.ndarray:
        if self.trivial:
            return rho
        G = np.where(self.valid, rho[self.rows, self.cols], 0.0)
        H = np.matmul(self.E, G[:, :, None])[:, :, 0]
        out = np.zeros_like(rho)
        out[self.rows[self.valid], self.cols[self.valid]] = H[self.valid]
        return out + np.triu(out, 1).conj().T


# --------------------------------------------------------------------------- engine
class EngineV2:
    def __init__(
        self,
        noise: NoiseV2 = ETH_V2,
        cutoff: int = 100,
        delta_gkp: float = 0.30,
        t_big_us: float = T_BIG_ETH,
        t_small_us: float = T_SMALL_ETH,
        t_half_us: float = T_HALF_ETH,
        pad: int = 40,
        dither=DITHER_V2,
    ):
        self.noise, self.c, self.delta_gkp, self.t_half_us = noise, cutoff, delta_gkp, t_half_us
        self.dither = tuple(dither)
        d2 = delta_gkp**2
        self.x_big = math.sqrt(math.pi / 2) * math.cosh(d2)
        self.eps_small = math.sqrt(math.pi / 2) * math.sinh(d2) / 2.0
        ns, nb = int(round(t_small_us / DT_SLOT)), int(round(t_big_us / DT_SLOT))
        self.small0 = CDPulse(
            min_jump_cd_omega(1j * self.eps_small, t_small_us, ns), DT_SLOT, 1j * self.eps_small
        )
        self.big0 = CDPulse(min_jump_cd_omega(self.x_big, t_big_us, nb), DT_SLOT, self.x_big)
        self.told_pulses = ToldPulseSet(self.big0, self.small0)
        n = cutoff + pad
        a = np.diag(np.sqrt(np.arange(1, n, dtype=np.float64)), k=1)
        lam, V = np.linalg.eigh(-1j * (a.T - a))
        self.lam, self.Vc = lam, np.ascontiguousarray(V[:cutoff, :])
        self.VcH = np.ascontiguousarray(self.Vc.conj().T)
        self.nn = np.arange(cutoff)
        self.par = np.where(self.nn % 2 == 0, 1.0, -1.0)
        nz = noise
        self.pk = (
            [(1 - math.exp(-T / nz.t2_us)) / 2 for T in (t_small_us, t_big_us)]
            if nz.t2_us
            else [0.0, 0.0]
        )
        ts = t_half_us * 1e-6
        self.deph_var = 2.0 * 2.0 * math.pi * nz.gamma_hz * ts
        self.s_heat = nz.heat_per_s * ts
        self.s_rec = nz.recoil_var
        self.Mp = DiffusionMap(cutoff, self.s_heat, self.deph_var)
        self.Mm = DiffusionMap(cutoff, self.s_heat + self.s_rec, self.deph_var)
        self.rec_a, self.rec_b = nz.rec_ab
        self._pc = {}
        self._B = None

    # ---- operators
    @property
    def B(self):
        if self._B is None:
            self._B = binned_paulis(self.c)
        return self._B

    def Dm(self, alpha: complex) -> np.ndarray:
        r, ph = abs(alpha), np.angle(alpha)
        Dr = (self.Vc * np.exp(1j * r * self.lam)) @ self.VcH
        e = np.exp(1j * ph * self.nn)
        return e[:, None] * Dr * e.conj()[None, :]

    def Dv(self, alpha: complex, v: np.ndarray) -> np.ndarray:
        r, ph = abs(alpha), np.angle(alpha)
        e = np.exp(1j * ph * self.nn)
        w = self.VcH @ (e.conj() * v)
        return e * (self.Vc @ (np.exp(1j * r * self.lam) * w))

    def pulses(self, told_eff):
        key = (round(told_eff[0], 9), round(told_eff[1], 6))
        p = self._pc.get(key)
        if p is None:
            p = self.told_pulses(told_eff)
            self._pc[key] = p
            if len(self._pc) > 20000:
                self._pc.clear()
        return p

    def half_ops(self, told_eff, truth) -> dict:
        """CD displacements / residual turns of one cycle for told (incl. dither) vs truth
        (eps, delta Hz), the motional frame following the told delta."""
        big, small = self.pulses(told_eff)
        hw = hw_of(*truth)
        ddel = hw.delta - big.frame_delta
        bs, bb = cd_beta(small, hw), cd_beta(big, hw)
        rs = np.exp(-1j * ddel * small.T * self.nn)
        rb = np.exp(-1j * ddel * big.T * self.nn)
        used = 2 * small.T + big.T
        ri = np.exp(-1j * ddel * max(self.t_half_us - used, 0.0) * self.nn)
        q = [(bs, rs, "Y"), (bb, rb, "X"), (bs, rs, "Y")]
        p = [(1j * bs, rs, "Y"), (1j * bb, rb, "X"), (1j * bs, rs, "Y")]
        return {"q": q, "p": p, "idle": ri}

    # ---- pure-state truth
    def step_pure(self, psi, ops_ax, r_idle, rng) -> tuple[np.ndarray, int]:
        u0, u1 = psi, np.zeros_like(psi)
        for i, (b, r, P) in enumerate(ops_ax):
            W = _SPIN_W[P]
            e0 = np.conj(W[0, 0]) * u0 + np.conj(W[1, 0]) * u1
            e1 = np.conj(W[0, 1]) * u0 + np.conj(W[1, 1]) * u1
            e0 = r * self.Dv(b, e0)
            e1 = r * self.Dv(-b, e1)
            u0 = W[0, 0] * e0 + W[0, 1] * e1
            u1 = W[1, 0] * e0 + W[1, 1] * e1
            if i < 2 and self.pk[i] > 0 and rng.random() < self.pk[i]:
                u1 = -u1
        p0 = np.vdot(u0, u0).real
        p1 = np.vdot(u1, u1).real
        if rng.random() < p0 / (p0 + p1):
            psi, m = r_idle * u0 / math.sqrt(p0), 1
        else:
            psi, m = r_idle * u1 / math.sqrt(p1), -1
        s2 = self.s_heat + (self.s_rec if m < 0 else 0.0)
        if s2 > 0:
            xi = complex(rng.normal(0, math.sqrt(s2 / 2)), rng.normal(0, math.sqrt(s2 / 2)))
            psi = self.Dv(xi, psi)
            psi = psi / np.linalg.norm(psi)
        if self.deph_var > 0:
            psi = psi * np.exp(-1j * rng.normal(0, math.sqrt(self.deph_var)) * self.nn)
        return psi, m

    def record(self, m: int, rng) -> int:
        """Recorded bit for true outcome m (herald / readout map)."""
        if m > 0:
            return -1 if (self.rec_a > 0 and rng.random() < self.rec_a) else 1
        return 1 if (self.rec_b > 0 and rng.random() < self.rec_b) else -1

    # ---- density matrices (probes, estimator)
    def half_kraus(self, ops_ax, r_idle) -> list:
        """[(weight, K_+, K_-)] over spin-kick patterns for one half."""
        Ds = []
        for b, r, P in ops_ax:
            D = self.Dm(b)
            Dp = r[:, None] * D
            Dmn = r[:, None] * (self.par[:, None] * D * self.par[None, :])
            Ds.append((Dp, Dmn, _SPIN_W[P]))
        # step 0 from M = (I, 0)
        Dp, Dmn, W = Ds[0]
        e0, e1 = np.conj(W[0, 0]) * Dp, np.conj(W[0, 1]) * Dmn
        Ms = [(1.0, W[0, 0] * e0 + W[0, 1] * e1, W[1, 0] * e0 + W[1, 1] * e1)]
        for i in (1, 2):
            if self.pk[i - 1] > 0:
                p = self.pk[i - 1]
                Ms = [(w * (1 - p), M0, M1) for w, M0, M1 in Ms] + [
                    (w * p, M0, -M1) for w, M0, M1 in Ms
                ]
            Dp, Dmn, W = Ds[i]
            new = []
            for w, M0, M1 in Ms:
                e0 = Dp @ (np.conj(W[0, 0]) * M0 + np.conj(W[1, 0]) * M1)
                e1 = Dmn @ (np.conj(W[0, 1]) * M0 + np.conj(W[1, 1]) * M1)
                new.append((w, W[0, 0] * e0 + W[0, 1] * e1, W[1, 0] * e0 + W[1, 1] * e1))
            Ms = new
        return [(w, r_idle[:, None] * M0, r_idle[:, None] * M1) for w, M0, M1 in Ms]

    def cycle_kraus(self, told_eff, truth) -> dict:
        ops = self.half_ops(told_eff, truth)
        return {ax: self.half_kraus(ops[ax], ops["idle"]) for ax in ("q", "p")}

    def branch(self, rho, Kl) -> tuple[np.ndarray, np.ndarray]:
        rp = sum(w * (Kp @ rho @ Kp.conj().T) for w, Kp, _ in Kl)
        rm = sum(w * (Km @ rho @ Km.conj().T) for w, _, Km in Kl)
        return self.Mp(rp), self.Mm(rm)

    def channel(self, rho, Kl) -> np.ndarray:
        a, b = self.branch(rho, Kl)
        return a + b

    def code_mixture(self) -> np.ndarray:
        vs = [gkp_state(lab, self.delta_gkp, self.c) for lab in LABELS]
        return sum(np.outer(v, v.conj()) for v in vs) / 4

    def rec_map(self, P: np.ndarray, n_bits: int) -> np.ndarray:
        a, b = self.rec_a, self.rec_b
        if a == 0 and b == 0:
            return P
        F = np.array([[1 - a, b], [a, 1 - b]])  # F[obs, true], index 0 = +1, 1 = -1
        T = P.reshape((2,) * n_bits)
        for ax in range(n_bits):
            T = np.moveaxis(np.tensordot(F, T, axes=([1], [ax])), 0, ax)
        return T.reshape(-1)

    def window_probs(self, Ks: list, burn_cycles: int = 5, n_rounds: int = M_WIN) -> np.ndarray:
        """Stationary window-record probabilities (n_classes, 4^M) (as ``sbs_loop``)."""
        rho = self.code_mixture()

        def evolve(r, K):
            for _ in range(n_rounds):
                for ax in ("q", "p"):
                    r = self.channel(r, K[ax])
            return r / np.trace(r).real

        for _ in range(burn_cycles):
            for K in Ks:
                rho = evolve(rho, K)
        out = []
        for K in Ks:
            br = [rho]
            for _ in range(n_rounds):
                for ax in ("q", "p"):
                    nb = []
                    for r in br:
                        nb.extend(self.branch(r, K[ax]))
                    br = nb
            P = np.array([np.trace(r).real for r in br])
            out.append(self.rec_map(P / P.sum(), 2 * n_rounds))
            rho = evolve(rho, K)
        return np.array(out)

    def memory_error(self, K: dict, n_rounds: int = 10) -> float:
        """Table proxy (as v1): logical error per cycle from an n-cycle memory at a FIXED
        mismatch, fresh |0_L>, |+_L>."""
        res = []
        for lab, P in (("0", "Z"), ("+", "X")):
            v = gkp_state(lab, self.delta_gkp, self.c)
            rho = np.outer(v, v.conj())
            e0 = np.trace(self.B[P] @ rho).real
            for _ in range(n_rounds):
                for ax in ("q", "p"):
                    rho = self.channel(rho, K[ax])
            en = (-1) ** n_rounds * np.trace(self.B[P] @ rho).real / np.trace(rho).real
            ratio = max(en / e0, 1e-12)
            res.append(min(0.5, (1.0 - ratio ** (1.0 / n_rounds)) / 2.0))
        return float(np.mean(res))


def mains_convolve(gd: np.ndarray, T: np.ndarray, gd_out: np.ndarray, scale: float, axis=1):
    """Average a table over the mains offset distribution along its delta axis (cubic spline
    in delta): T_out(delta) = E_m T(delta + m)."""
    nodes, w = mains_nodes(scale)
    cs = CubicSpline(gd, T, axis=axis)
    out = 0.0
    for m, wi in zip(nodes, w, strict=True):
        out = out + wi * cs(np.clip(gd_out + m, gd[0], gd[-1]))
    return np.asarray(out)


# --------------------------------------------------------------------------- slow drifts
@dataclass
class Static2:
    e: float
    d: float

    def __call__(self, t):
        return (self.e, self.d)


@dataclass
class Ramp2:
    e0: float
    d0: float
    rate_e: float
    rate_d: float

    def __call__(self, t):
        return (self.e0 + self.rate_e * t, self.d0 + self.rate_d * t)


# --------------------------------------------------------------------------- controllers
class FixedV2:
    name, needs_records, ff = "fixed", False, False

    def told_offset(self, k, t, slow):
        return (0.0, 0.0), (0.0, 0.0)

    def update(self, k, rec):
        pass


class OracleV2(FixedV2):
    """Told the true SLOW drift (not the mains / white noise), no dither."""

    name = "oracle"

    def told_offset(self, k, t, slow):
        return tuple(slow), (0.0, 0.0)


class OracleFF(OracleV2):
    """Oracle + feed-forward of the true mains offset per half (bound: what mains costs)."""

    name, ff = "oracle_ff", True


class RecalV2(FixedV2):
    """Periodic stop-and-recalibrate: every ``period_s`` of QEC, stop for ``dead_s``; told =
    true slow drift at the end of the calibration + Gaussian error ``sigma`` (default perfect).
    Lab time t counts dead time; probes are only placed in up time."""

    name = "recal"

    def __init__(self, period_s, dead_s, drift, sigma=(0.0, 0.0), seed=0):
        self.P, self.Dd, self.drift, self.sigma = period_s, dead_s, drift, sigma
        self.rng = np.random.default_rng(seed)
        self._cal = {}

    def up(self, t) -> bool:
        return (t % (self.P + self.Dd)) >= self.Dd

    def told_offset(self, k, t, slow):
        i = int(t // (self.P + self.Dd))
        if i not in self._cal:
            tc = i * (self.P + self.Dd) + self.Dd
            tr = self.drift(tc)
            err = self.rng.normal(0, 1, 2) * np.asarray(self.sigma)
            self._cal[i] = (tr[0] + err[0], tr[1] + err[1])
        return self._cal[i], (0.0, 0.0)


class OursV2:
    """Dither (4 classes, one per window) + block ML on the stationary window model of the
    mismatch; block log-likelihoods mapped to an absolute (eps, delta) grid with that block's
    told value and summed with forgetting exp(-T_block / tau_mem) (ONE rule for all
    scenarios); told <- argmax after every block (same as ``sbs_loop.OursAbs``)."""

    name, needs_records, ff = "ours", True, False

    def __init__(
        self, fe, fd, logP, dither, block=250, forget=1.0, prior=PRIOR, ge_abs=None, gd_abs=None
    ):
        self.fe, self.fd, self.logP, self.dither = fe, fd, logP, tuple(dither)
        self.block, self.forget = block, forget
        self.E = np.arange(-0.08, 0.08 + 1e-9, 5e-4) if ge_abs is None else ge_abs
        self.Dg = np.arange(-50.0, 50.0 + 1e-9, 0.25) if gd_abs is None else gd_abs
        self.acc = np.zeros((len(self.E), len(self.Dg)))
        # weak Gaussian prior on the absolute drift (never forgotten): stops wild first-block
        # jumps; broad enough for the stress scenario
        self.logprior = -0.5 * (
            (self.E[:, None] / prior[0]) ** 2 + (self.Dg[None, :] / prior[1]) ** 2
        )
        self.told = (0.0, 0.0)
        self.counts = np.zeros((logP.shape[2], logP.shape[3]))
        self.n = 0
        self.history = []

    def told_offset(self, k, t, slow):
        return self.told, self.dither[k % len(self.dither)]

    def update(self, k, rec):
        self.counts[k % len(self.dither), record_index(rec)] += 1
        self.n += 1
        if self.n < self.block:
            return
        ll = np.einsum("ijkq,kq->ij", self.logP, self.counts.astype(np.float32))
        r = (1.0 + self.E) / (1.0 + self.told[0]) - 1.0
        ie = np.clip(np.rint((r - self.fe[0]) / (self.fe[1] - self.fe[0])), 0, len(self.fe) - 1)
        dd = self.Dg - self.told[1]
        idd = np.clip(np.rint((dd - self.fd[0]) / (self.fd[1] - self.fd[0])), 0, len(self.fd) - 1)
        self.acc = self.forget * self.acc + ll[ie.astype(int)[:, None], idd.astype(int)[None, :]]
        i, j = np.unravel_index(np.argmax(self.acc + self.logprior), self.acc.shape)
        self.told = (float(self.E[i]), float(self.Dg[j]))
        self.history.append((k, self.told))
        self.counts[:] = 0
        self.n = 0


class SPSAV2:
    """Model-free (Google-style black box) on the same syndromes: minimise the recorded -1
    (click) rate over the told (eps, delta) with SPSA, constant gains (tracking). One
    iteration = ``n_eval`` windows at theta + c Delta, then ``n_eval`` at theta - c Delta."""

    name, needs_records, ff = "spsa", True, False

    def __init__(self, a=1.0, n_eval=100, c=(0.005, 6.0), max_step=(0.005, 6.0), seed=0):
        self.a, self.n_eval, self.c = a, n_eval, np.asarray(c, dtype=float)
        self.max_step = np.asarray(max_step, dtype=float)
        self.theta = np.zeros(2)
        self.rng = np.random.default_rng(seed)
        self.delta = self.rng.choice([-1.0, 1.0], 2)
        self.phase, self.cnt, self.y = 0, 0, [0.0, 0.0]
        self.history = []

    @property
    def told(self):
        return (float(self.theta[0]), float(self.theta[1]))

    def told_offset(self, k, t, slow):
        s = 1.0 if self.phase == 0 else -1.0
        off = s * self.c * self.delta
        return self.told, (float(off[0]), float(off[1]))

    def update(self, k, rec):
        self.y[self.phase] += float(np.mean(np.asarray(rec) < 0))
        self.cnt += 1
        if self.cnt < self.n_eval:
            return
        self.y[self.phase] /= self.n_eval
        self.cnt = 0
        if self.phase == 0:
            self.phase = 1
            return
        g = (self.y[0] - self.y[1]) / (2.0 * self.delta)
        step = np.clip(-self.a * g * 100.0, -1.0, 1.0) * self.c
        step = np.clip(step, -self.max_step, self.max_step)
        self.theta = np.clip(self.theta + step, [-0.08, -50.0], [0.08, 50.0])
        self.history.append((k, self.told))
        self.delta = self.rng.choice([-1.0, 1.0], 2)
        self.phase, self.y = 0, [0.0, 0.0]


# --------------------------------------------------------------------------- runner
@dataclass
class RunLog:
    t: list = field(default_factory=list)
    slow: list = field(default_factory=list)
    told: list = field(default_factory=list)
    det_true: list = field(default_factory=list)
    det_rec: list = field(default_factory=list)


def compose2(told, off):
    return (1.0 + told[0]) * (1.0 + off[0]) - 1.0, told[1] + off[1]


def run_v2(
    e: EngineV2,
    ctrl,
    slow,
    mains: Mains,
    n_cycles: int,
    rng,
    probes=None,
    log_every_windows: int = 250,
    on_window=None,
):
    """One continuous run. Truth per half: (eps, delta) = slow(t) + mains average over the half
    (off any grid). The pure-state running oscillator (and its sampled outcomes / records) is
    simulated only if the controller needs records; probes (``ProbeSet``) get the same per-half
    channels. ``on_window(k, slow, told_eff)`` is called once per window (cross-checks)."""
    th = e.t_half_us * 1e-6
    tc = 2 * th
    n_win = n_cycles // M_WIN
    need = getattr(ctrl, "needs_records", False)
    psi = gkp_state("0", e.delta_gkp, e.c) if need else None
    log = RunLog()
    dt_acc = dr_acc = 0.0
    n_acc = 0
    starts = probes.starts if probes is not None else []
    for k in range(n_win):
        cyc0 = k * M_WIN
        t = cyc0 * tc
        if not need and probes is not None and not probes.busy:
            nxt = probes._next
            if nxt >= len(starts) or starts[nxt] >= cyc0 + M_WIN:
                continue  # nothing to simulate in this window
        if isinstance(ctrl, RecalV2) and not ctrl.up(t):
            continue
        sl = slow(t + 0.5 * M_WIN * tc)
        told, off = ctrl.told_offset(k, t, sl)
        told_eff = compose2(told, off)
        if on_window is not None:
            on_window(k, sl, told_eff)
        rec = np.empty(2 * M_WIN, dtype=np.int64)
        j = 0
        for r in range(M_WIN):
            cyc = cyc0 + r
            on = probes.begin_cycle(cyc) if probes is not None else False
            for h, ax in enumerate(("q", "p")):
                t0 = (2 * cyc + h) * th
                tr = slow(t0 + 0.5 * th)
                dm = mains.avg(t0, t0 + th)
                truth = (tr[0], tr[1] + dm)
                te = (told_eff[0], told_eff[1] + dm) if ctrl.ff else told_eff
                ops = e.half_ops(te, truth)
                if on:
                    Kl = e.half_kraus(ops[ax], ops["idle"])
                    probes.apply(lambda rho, Kl=Kl: e.channel(rho, Kl))
                if need:
                    psi, m = e.step_pure(psi, ops[ax], ops["idle"], rng)
                    rec[j] = e.record(m, rng)
                    dt_acc += m < 0
                    dr_acc += rec[j] < 0
                    j += 1
            if on:
                probes.end_cycle(cyc)
        if need:
            ctrl.update(k, rec)
            n_acc += 2 * M_WIN
        if (k + 1) % log_every_windows == 0 or k == 0:
            log.t.append(t)
            log.slow.append(tuple(map(float, sl)))
            log.told.append(tuple(map(float, told)))
            log.det_true.append(dt_acc / max(n_acc, 1))
            log.det_rec.append(dr_acc / max(n_acc, 1))
            dt_acc = dr_acc = 0.0
            n_acc = 0
    return log
