"""Continuous sBs QEC with drift tracking from its own syndromes and recompiling in the loop.

 known nominal (eta0, Omega0, delta0) -> a hidden drift -> sBs rounds keep
running on the SAME logical state (no fresh state, QEC never stopped) -> estimate eta*Omega and
delta from those syndromes only -> recompile the CD pulses with the estimate, in the loop.

Building blocks reused from ``track`` (sBs round with the spin measured, Royer/Singh/Girvin
2020; de Neeve 2022) and ``track_loop`` (dither classes, stationary window model, step 3):

* Round (alpha units, spin starts |0>_Z, measured in Z, reset): small CD on sigma_y,
  big CD on sigma_x, small CD on sigma_y; q half round then p half round (laser phase + pi/2).
  x_B = sqrt(pi/2) cosh(Delta^2) (= 1.2584 at Delta 0.30), eps_s = sqrt(pi/2) sinh(Delta^2) / 2
  (= 0.0565). Every CD acts exactly as R D(+-beta) per branch (cd_v2, ``drift_info.cd_beta``).
* The big CD comes from a COMPILER (``FNOSet``: v43-CDbig through the Switchboard, or
  ``ToldPulseSet``: amplitude / tone setting of the FNO nominal pulse). The small CDs (20 us) are
  outside the FNO's trained gate time (0.7-2 x 100 us), so they are always the EXACT stand-in
  (smoothest exact pulse ``min_jump_cd_omega``, set to the told values).
* Noise (``SbsNoise``), the same physics in the truth (unravelled, pure-state trajectories) and
  in the estimator (density matrices): white spin dephasing T2 during the CDs as sigma_z kicks
  after the first small CD and after the big CD (a kick after the last CD does not change the
  Z outcome); Markov motional dephasing gamma and heating lumped once per half round (random
  turn exp(-i theta n), Var theta = 2 * 2 pi gamma t_half; Gaussian kick, E|xi|^2 = rate *
  t_half, 3x3 Gauss-Hermite points in both truth and model); symmetric readout flip of the
  recorded outcome.

Estimator ``OursAbs`` (replaces the step-3 "mirror" guard): every block of windows gives a
multinomial log-likelihood over the MISMATCH grid (stationary window model, 4 dither classes);
it is mapped to an ABSOLUTE drift grid with the told values used in that block and added with
forgetting factor ``forget``. Blocks taken at different told values break the +-delta mirror
symmetry of plain sBs outcomes, so the sign is found without a heuristic.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import RectBivariateSpline, RegularGridInterpolator

from .drift_info import cd_beta
from .loop import ToldCompiler, hw_of
from .measure import DELTA0, ETA0, CDPulse, min_jump_cd_omega
from .states import binned_paulis, gkp_state

T_HALF_US = 230.0  # assumed (track README): CDs 140 + readout 60 + decision 10 + reset 20 us
T_ROUND_S = 2 * T_HALF_US * 1e-6
M_WIN = 3
DITHER = ((0.01, 0.0), (-0.01, 0.0), (0.0, 5.0), (0.0, -5.0))
Q_EPS, Q_HZ = 5e-4, 0.25  # truth quantisation in trajectories (as step 3)
LABELS = ("0", "1", "+", "-")
_SPIN_W = {
    "X": np.array([[1, 1], [1, -1]], dtype=np.complex128) / math.sqrt(2.0),
    "Y": np.array([[1, 1], [1j, -1j]], dtype=np.complex128) / math.sqrt(2.0),
}


def delta_of_hz(dhz: float) -> float:
    return DELTA0 + 2e-6 * math.pi * dhz


def mismatch(truth, told) -> tuple[float, float]:
    return (1.0 + truth[0]) / (1.0 + told[0]) - 1.0, truth[1] - told[1]


def compose(told, off) -> tuple[float, float]:
    return (1.0 + told[0]) * (1.0 + off[0]) - 1.0, told[1] + off[1]


# --------------------------------------------------------------------------- noise
@dataclass(frozen=True)
class SbsNoise:
    gamma_hz: float = 0.0  # Markov motional dephasing (coherence of |0>+|1> ~ exp(-2 pi g t))
    t2_us: float | None = None  # white spin T2 during the CDs
    heat_per_s: float = 0.0  # quanta / s
    readout: float = 0.0  # symmetric flip of the recorded outcome

    @property
    def closed(self) -> bool:
        return self.gamma_hz == 0 and not self.t2_us and self.heat_per_s == 0 and self.readout == 0


CLOSED = SbsNoise()
# ETH (docs/physics.md: heating 10 /s, spin T2 1.7 ms) with the motional dephasing split as
# in de Neeve 2022 supp. E2: white part D[n] at 20 /s = gamma 20 / (4 pi) = 1.59 Hz; the slow
# rest of the 16.4 ms Ramsey T2 is trap-frequency drift = delta drift, which the loop tracks.
# Readout 1 % assumed (as fno_detect).
ETH_SPLIT = SbsNoise(gamma_hz=20.0 / (4 * math.pi), t2_us=1700.0, heat_per_s=10.0, readout=0.01)
# Literal reading: all of the 16.4 ms motional T2 white (gamma 9.7 Hz). Not compatible with GKP
# EC (noise.py); run only as a side check.
ETH_LITERAL = SbsNoise(gamma_hz=9.7, t2_us=1700.0, heat_per_s=10.0, readout=0.01)


# --------------------------------------------------------------------------- compilers
@dataclass
class ToldPulseSet:
    """Big + small CD pulses for told (eps, dhz) by amplitude / tone setting of fixed bases."""

    big0: CDPulse
    small0: CDPulse
    name: str = "told"

    def __call__(self, told) -> tuple[CDPulse, CDPulse]:
        eo, d = ETA0 * (1.0 + told[0]), delta_of_hz(told[1])
        return (
            ToldCompiler(self.big0)(self.big0.x, eo, d),
            ToldCompiler(self.small0)(self.small0.x, eo, d),
        )


@dataclass
class FNOSet:
    """Big CD from the FNO compiler (x_B, told eta*Omega, told delta, T = 100 us); small CD =
    exact stand-in (min-jump pulse set to told values, the FNO is not trained at 20 us)."""

    fno: object
    small0: CDPulse
    x_big: float
    name: str = "fno"
    _cache: dict = field(default_factory=dict, repr=False)

    def __call__(self, told) -> tuple[CDPulse, CDPulse]:
        key = (round(told[0], 7), round(told[1], 5))
        if key not in self._cache:
            eo, d = ETA0 * (1.0 + told[0]), delta_of_hz(told[1])
            big = self.fno(self.x_big, eo, d, 100.0)
            small = ToldCompiler(self.small0)(self.small0.x, eo, d)
            self._cache[key] = (big, small)
            if len(self._cache) > 5000:
                self._cache.pop(next(iter(self._cache)))
        return self._cache[key]


# --------------------------------------------------------------------------- engine
class SbsEngine:
    """sBs half-round Kraus maps for given pulses + the noise model (truth and estimator)."""

    def __init__(
        self,
        cutoff: int = 100,
        delta_gkp: float = 0.30,
        t_small_us: float = 20.0,
        t_half_us: float = T_HALF_US,
        noise: SbsNoise = CLOSED,
        pad: int = 40,
    ):
        self.c, self.delta_gkp, self.noise, self.pad = cutoff, delta_gkp, noise, pad
        self.t_half_us = t_half_us
        d2 = delta_gkp**2
        self.x_big = math.sqrt(math.pi / 2) * math.cosh(d2)
        self.eps_small = math.sqrt(math.pi / 2) * math.sinh(d2) / 2.0
        n_s = max(2, int(round(t_small_us / 0.5)))
        self.small0 = CDPulse(
            min_jump_cd_omega(1j * self.eps_small, t_small_us, n_s),
            t_small_us / n_s,
            1j * self.eps_small,
        )
        # generator eigensystem for D(alpha) (exactly unitary at cutoff + pad, cropped)
        n = cutoff + pad
        a = np.diag(np.sqrt(np.arange(1, n, dtype=np.float64)), k=1)
        lam, V = np.linalg.eigh(-1j * (a.T - a))
        self._eig = (lam, V[:cutoff, :])
        # spin kicks: after small CD 1 and after the big CD
        if noise.t2_us:
            pk = [(1 - math.exp(-T / noise.t2_us)) / 2 for T in (t_small_us, 100.0)]
            self.patterns = [(0, 0), (1, 0), (0, 1), (1, 1)]
            self.p_weights = np.array(
                [
                    (pk[0] if k0 else 1 - pk[0]) * (pk[1] if k1 else 1 - pk[1])
                    for k0, k1 in self.patterns
                ]
            )
        else:
            self.patterns, self.p_weights = [(0, 0)], np.array([1.0])
        t_s = t_half_us * 1e-6
        self.deph_var = 2.0 * 2.0 * math.pi * noise.gamma_hz * t_s
        nn = np.arange(cutoff)
        self._n_anti = 0.5 * ((2 * nn[:, None] + 1) + (2 * nn[None, :] + 1))
        self.deph_mask = np.exp(-0.5 * self.deph_var * (nn[:, None] - nn[None, :]) ** 2)
        if noise.heat_per_s > 0:
            s = math.sqrt(noise.heat_per_s * t_s / 2.0)
            z, w = np.polynomial.hermite_e.hermegauss(3)
            w = w / w.sum()
            self.heat = [
                (wi * wj, self.D(s * complex(zi, zj)))
                for zi, wi in zip(z, w, strict=True)
                for zj, wj in zip(z, w, strict=True)
            ]
            self.heat_w = np.array([h[0] for h in self.heat])
        else:
            self.heat, self.heat_w = [], np.array([1.0])
        self._B = None

    # ---- operators
    def D(self, alpha: complex) -> np.ndarray:
        lam, Vc = self._eig
        r, ph = abs(alpha), np.angle(alpha)
        Dr = (Vc * np.exp(1j * r * lam)) @ Vc.conj().T
        e = np.exp(1j * ph * np.arange(self.c))
        return e[:, None] * Dr * e.conj()[None, :]

    @property
    def B(self):
        if self._B is None:
            self._B = binned_paulis(self.c)
        return self._B

    def half_kraus(self, big: CDPulse, small: CDPulse, axis: str, truth) -> list:
        """[(K_+, K_-) per kick pattern] for one half round at true drift ``truth``; the motional
        frame tracks the told delta = ``big.frame_delta`` (all pulses made for the same told)."""
        c = self.c
        hw = hw_of(*truth)
        ddel = hw.delta - big.frame_delta
        rot = 0.0 if axis == "q" else math.pi / 2
        steps = [(small, "Y"), (big, "X"), (small, "Y")]
        U, t_used = [], 0.0
        for pul, pauli in steps:
            p = pul.rotated(rot)
            beta = cd_beta(p, hw)
            r = np.exp(-1j * ddel * p.T * np.arange(c))[:, None]
            U.append((r * self.D(beta), r * self.D(-beta), _SPIN_W[pauli]))
            t_used += p.T
        r_idle = np.exp(-1j * ddel * max(self.t_half_us - t_used, 0.0) * np.arange(c))[:, None]
        out = []
        for kicks in self.patterns:
            M = np.zeros((2, c, c), dtype=np.complex128)
            M[0] = np.eye(c)
            for i, (Up, Um, W) in enumerate(U):
                e = [sum(np.conj(W[s, k]) * M[s] for s in range(2)) for k in range(2)]
                e = [Up @ e[0], Um @ e[1]]
                M = np.stack([W[s, 0] * e[0] + W[s, 1] * e[1] for s in range(2)])
                if i < 2 and kicks[i]:
                    M[1] = -M[1]
            out.append((r_idle * M[0], r_idle * M[1]))
        return out

    def round_kraus(self, pulses, truth) -> dict:
        big, small = pulses
        return {ax: self.half_kraus(big, small, ax, truth) for ax in ("q", "p")}

    # ---- density-matrix maps (estimator)
    def motional(self, rho: np.ndarray) -> np.ndarray:
        """Dephasing (exact) then heating as the Lindblad map rho + s2 (a^dag rho a + a rho
        a^dag - {n + 1/2, rho}), s2 = rate * t_half (= the Gauss-Hermite kicks of the truth to
        first order in s2 ~ 2e-3; the difference is O(s2^2 n^2) ~ 1e-4)."""
        if self.deph_var > 0:
            rho = rho * self.deph_mask
        if self.heat:
            s2 = self.noise.heat_per_s * self.t_half_us * 1e-6
            sq = np.sqrt(np.arange(1, self.c, dtype=np.float64))
            out = rho * (1.0 - s2 * self._n_anti)
            out[:-1, :-1] += s2 * sq[:, None] * rho[1:, 1:] * sq[None, :]
            out[1:, 1:] += s2 * sq[:, None] * rho[:-1, :-1] * sq[None, :]
            rho = out
        return rho

    def branch(self, rho: np.ndarray, Kpat: list) -> tuple[np.ndarray, np.ndarray]:
        """Unnormalised post-outcome states (+1, -1) of one half round (+ motional noise)."""
        outs = []
        for m in (0, 1):
            r = sum(
                w * (K[m] @ rho @ K[m].conj().T) for w, K in zip(self.p_weights, Kpat, strict=True)
            )
            outs.append(self.motional(r))
        return outs[0], outs[1]

    def channel(self, rho: np.ndarray, Kpat: list) -> np.ndarray:
        r = sum(
            w * (K[m] @ rho @ K[m].conj().T)
            for w, K in zip(self.p_weights, Kpat, strict=True)
            for m in (0, 1)
        )
        return self.motional(r)

    def code_mixture(self) -> np.ndarray:
        vs = [gkp_state(lab, self.delta_gkp, self.c) for lab in LABELS]
        return sum(np.outer(v, v.conj()) for v in vs) / 4

    def window_probs(self, Ks: list, burn_cycles: int = 5, n_rounds: int = M_WIN) -> np.ndarray:
        """Stationary window-record probabilities (n_classes, 4^M) of a long run cycling over the
        classes (round Kraus dicts ``Ks``), one class per window; recorded outcomes include the
        readout flip. Same as ``track.window_probs_stationary`` plus noise."""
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
            P = self.flip_records(P / P.sum(), 2 * n_rounds)
            out.append(P)
            rho = evolve(rho, K)
        return np.array(out)

    def flip_records(self, P: np.ndarray, n_bits: int) -> np.ndarray:
        r = self.noise.readout
        if r <= 0:
            return P
        F = np.array([[1 - r, r], [r, 1 - r]])
        T = P.reshape((2,) * n_bits)
        for ax in range(n_bits):
            T = np.moveaxis(np.tensordot(F, T, axes=([1], [ax])), 0, ax)
        return T.reshape(-1)

    def memory_error(self, K: dict, n_rounds: int = 10) -> float:
        """Logical error per round from an n-round memory (density matrix, outcomes averaged,
        Pauli frame (-1)^r, nearest-lattice binned Paulis): mean over |0> (Z), |+> (X) of
        (1 - (s <P>_n / <P>_0)^(1/n)) / 2."""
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


# --------------------------------------------------------------------------- Kraus cache
class KCache:
    def __init__(self, engine: SbsEngine, size: int = 3000):
        self.e, self.size, self.d, self.misses = engine, size, OrderedDict(), 0

    def get(self, comp, told_eff, truth) -> dict:
        key = (comp.name, round(told_eff[0], 7), round(told_eff[1], 5), truth)
        if key in self.d:
            self.d.move_to_end(key)
            return self.d[key]
        self.misses += 1
        K = self.e.round_kraus(comp(told_eff), truth)
        self.d[key] = K
        if len(self.d) > self.size:
            self.d.popitem(last=False)
        return K


# --------------------------------------------------------------------------- tables
def fine_logP(ge, gd, S, step_e: float = 5e-4, step_d: float = 0.25):
    """Spline the stationary window table S (n_e, n_d, 4, 64) on the mismatch grid to a fine
    grid; returns (fe, fd, log P) float32."""
    fe = np.arange(ge[0], ge[-1] + 1e-9, step_e)
    fd = np.arange(gd[0], gd[-1] + 1e-9, step_d)
    F = np.empty((len(fe), len(fd), S.shape[2], S.shape[3]), dtype=np.float64)
    for k in range(S.shape[2]):
        for q in range(S.shape[3]):
            F[:, :, k, q] = RectBivariateSpline(ge, gd, S[:, :, k, q])(fe, fd)
    F = np.clip(F, 1e-12, None)
    F /= F.sum(axis=-1, keepdims=True)
    return fe, fd, np.log(F).astype(np.float32)


class LTable:
    def __init__(self, ge, gd, L):
        self.f = RegularGridInterpolator((ge, gd), np.clip(L, 0.0, 0.5))
        self.ge, self.gd = np.asarray(ge), np.asarray(gd)

    def __call__(self, r, dd) -> float:
        r = float(np.clip(r, self.ge[0], self.ge[-1]))
        dd = float(np.clip(dd, self.gd[0], self.gd[-1]))
        return float(self.f((r, dd)))


# --------------------------------------------------------------------------- drifts
@dataclass
class Static:
    e: float
    d: float

    def __call__(self, t):
        return (self.e, self.d)


@dataclass
class Ramp:
    rate_e: float  # per s
    rate_d: float  # Hz per s

    def __call__(self, t):
        return (self.rate_e * t, self.rate_d * t)


class RandomWalk:
    """Gaussian random walk from 0: after time t the rms is sig_e * sqrt(t / t_ref), etc.
    Piecewise linear between knots every ``dt_knot`` s."""

    def __init__(self, sig_e, sig_d, t_ref, t_max, seed, dt_knot=0.1):
        rng = np.random.default_rng(seed)
        n = int(math.ceil(t_max / dt_knot)) + 2
        s = math.sqrt(dt_knot / t_ref)
        self.tk = np.arange(n) * dt_knot
        self.e = np.concatenate([[0], np.cumsum(rng.normal(0, sig_e * s, n - 1))])
        self.d = np.concatenate([[0], np.cumsum(rng.normal(0, sig_d * s, n - 1))])

    def __call__(self, t):
        return (float(np.interp(t, self.tk, self.e)), float(np.interp(t, self.tk, self.d)))


def quant(truth) -> tuple[float, float]:
    return (round(truth[0] / Q_EPS) * Q_EPS, round(truth[1] / Q_HZ) * Q_HZ)


# --------------------------------------------------------------------------- controllers
class Fixed:
    name = "fixed"

    def __init__(self, comp):
        self.comp = comp

    def told_offset(self, k, truth):
        return (0.0, 0.0), (0.0, 0.0)

    def update(self, k, rec):
        pass


class Oracle(Fixed):
    name = "oracle"

    def told_offset(self, k, truth):
        return tuple(truth), (0.0, 0.0)


class OursAbs:
    """Dither (4 classes, one per window) + block ML; block likelihoods (stationary model of
    the mismatch) are mapped to an absolute drift grid with the told of each block and summed
    with forgetting ``forget`` per block. told <- argmax after every block."""

    name = "ours"

    def __init__(self, comp, fe, fd, logP, block=250, forget=0.8, ge_abs=None, gd_abs=None):
        self.comp, self.fe, self.fd, self.logP = comp, fe, fd, logP
        self.block, self.forget = block, forget
        self.E = np.arange(-0.08, 0.08 + 1e-9, 5e-4) if ge_abs is None else ge_abs
        self.Dg = np.arange(-50.0, 50.0 + 1e-9, 0.25) if gd_abs is None else gd_abs
        self.acc = np.zeros((len(self.E), len(self.Dg)))
        self.told = (0.0, 0.0)
        self.counts = np.zeros((logP.shape[2], logP.shape[3]))
        self.n = 0
        self.history = []

    def told_offset(self, k, truth):
        return self.told, DITHER[k % len(DITHER)]

    def update(self, k, rec):
        self.counts[k % len(DITHER), record_index(rec)] += 1
        self.n += 1
        if self.n < self.block:
            return
        ll = np.einsum("ijkq,kq->ij", self.logP, self.counts.astype(np.float32))
        r = (1.0 + self.E) / (1.0 + self.told[0]) - 1.0
        ie = np.clip(np.rint((r - self.fe[0]) / (self.fe[1] - self.fe[0])), 0, len(self.fe) - 1)
        dd = self.Dg - self.told[1]
        idd = np.clip(np.rint((dd - self.fd[0]) / (self.fd[1] - self.fd[0])), 0, len(self.fd) - 1)
        self.acc = self.forget * self.acc + ll[ie.astype(int)[:, None], idd.astype(int)[None, :]]
        i, j = np.unravel_index(np.argmax(self.acc), self.acc.shape)
        self.told = (float(self.E[i]), float(self.Dg[j]))
        self.history.append((k, self.told))
        self.counts[:] = 0
        self.n = 0


class GuardAdapter:
    """The step-3 controller (``track_loop.Ours``: trust region + mirror guard) in this loop."""

    name = "guard"

    def __init__(self, comp, inner):
        self.comp, self.inner = comp, inner

    def told_offset(self, k, truth):
        return self.inner.told_offset(k, truth)

    def update(self, k, rec):
        self.inner.update(k, rec, None)


def record_index(outcomes) -> int:
    bits = (1 - np.asarray(outcomes)) // 2
    return int(bits @ (2 ** np.arange(bits.shape[-1] - 1, -1, -1)))


# --------------------------------------------------------------------------- trajectory
def run_trajectory(
    ctrl,
    drift,
    n_windows: int,
    cache: KCache,
    rng: np.random.Generator,
    label: str = "0",
    Ltab: LTable | None = None,
    log_every: int = 10,
    logical_every: int = 50,
    shadow: bool = False,
    probe_t: float | None = None,
) -> dict:
    """One continuous run (pure state, sampled outcomes, the same logical state throughout).

    Per window (3 rounds): truth = drift(t mid) (quantised), told / dither from the
    controller, pulses from its compiler, outcomes sampled (+ noise unravelled), controller
    update. Logged every ``log_every`` windows: t, truth, told, L (logical error per round from
    ``Ltab`` at the mismatch actually played, incl. dither), detection rate. Every
    ``logical_every`` windows: s <P_bin> of the trajectory (P = Z for label 0, X for +).

    ``shadow``: also evolve a density matrix through the unconditional channel of the SAME
    pulses (told / dither sequence of this trajectory, outcomes averaged): s <P_bin> of it is a
    low-variance logical metric for "these pulses on the same logical state". It ignores the
    correlation between the controller's choices and the particular outcomes.
    ``probe_t``: a second shadow started as a FRESH code state at time ``probe_t`` (a logical
    probe stored after the loop has converged; the running oscillator state is untouched)."""
    e = cache.e
    c = e.c
    psi = gkp_state(label, e.delta_gkp, c)
    Pop = e.B["Z" if label in ("0", "1") else "X"]
    s0 = 1.0 if label in ("0", "+") else -1.0
    tw = M_WIN * T_ROUND_S
    noisy = not e.noise.closed
    nn = np.arange(c)
    log = {k: [] for k in ("t", "truth", "told", "L", "det")}
    logi = {"t": [], "rounds": [], "P": [], "P_shadow": []}
    rho = np.outer(psi, psi.conj()) if shadow else None
    rho2, r2_start = None, 0
    logi["P_probe"], logi["rounds_probe"] = [], []
    det_acc, L_acc, n_acc = 0.0, 0.0, 0
    n_rounds = 0
    for k in range(n_windows):
        t = k * tw
        truth = quant(drift(t + 0.5 * tw))
        told, off = ctrl.told_offset(k, truth)
        told_eff = compose(told, off)
        K = cache.get(ctrl.comp, told_eff, truth)
        if shadow and probe_t is not None and rho2 is None and t >= probe_t:
            v0 = gkp_state(label, e.delta_gkp, c)
            rho2, r2_start = np.outer(v0, v0.conj()), n_rounds
        rec = np.empty(2 * M_WIN, dtype=np.int64)
        j = 0
        for _ in range(M_WIN):
            for ax in ("q", "p"):
                Kp = K[ax]
                if shadow:
                    rho = e.channel(rho, Kp)
                    rho = rho / np.trace(rho).real
                    if rho2 is not None:
                        rho2 = e.channel(rho2, Kp)
                        rho2 = rho2 / np.trace(rho2).real
                ip = 0 if len(Kp) == 1 else rng.choice(len(Kp), p=e.p_weights)
                A, Bv = Kp[ip][0] @ psi, Kp[ip][1] @ psi
                pa, pb = np.vdot(A, A).real, np.vdot(Bv, Bv).real
                if rng.random() < pa / (pa + pb):
                    psi, m = A / math.sqrt(pa), 1
                else:
                    psi, m = Bv / math.sqrt(pb), -1
                if noisy:
                    if e.deph_var > 0:
                        psi = psi * np.exp(-1j * rng.normal(0, math.sqrt(e.deph_var)) * nn)
                    if e.heat:
                        psi = e.heat[rng.choice(len(e.heat), p=e.heat_w)][1] @ psi
                        psi = psi / np.linalg.norm(psi)
                    if e.noise.readout and rng.random() < e.noise.readout:
                        m = -m
                rec[j] = m
                j += 1
        n_rounds += M_WIN
        ctrl.update(k, rec)
        if Ltab is not None:
            r_eff, dd_eff = mismatch(truth, told_eff)
            L_acc += Ltab(r_eff, dd_eff)
        det_acc += float(np.mean(rec < 0))
        n_acc += 1
        if (k + 1) % log_every == 0:
            log["t"].append(t)
            log["truth"].append(truth)
            log["told"].append(told)
            log["L"].append(L_acc / n_acc)
            log["det"].append(det_acc / n_acc)
            det_acc, L_acc, n_acc = 0.0, 0.0, 0
        if (k + 1) % logical_every == 0 or k == 0:
            val = s0 * (-1) ** n_rounds * np.vdot(psi, Pop @ psi).real
            logi["t"].append(t + tw)
            logi["rounds"].append(n_rounds)
            logi["P"].append(float(val))
            if shadow:
                vs = s0 * (-1) ** n_rounds * np.trace(Pop @ rho).real
                logi["P_shadow"].append(float(vs))
            if rho2 is not None:
                nr = n_rounds - r2_start
                logi["P_probe"].append(float(s0 * (-1) ** nr * np.trace(Pop @ rho2).real))
                logi["rounds_probe"].append(nr)
    out = {k: np.asarray(v) for k, v in log.items()}
    out["logical"] = {k: np.asarray(v) for k, v in logi.items()}
    out["history"] = getattr(ctrl, "history", [])
    return out
