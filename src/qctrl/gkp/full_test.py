"""GKP full test (``analysis/gkp_plan/gkp_full_test/``): in-situ recalibration of the running
sBs loop on the real-ion (beyond Lamb-Dicke) big CD made by the unified compiler uni_v5.

Pieces
  * ``EffGrid``   big sBs CD of the TOLD-dependent uni_v5 pulse in the effective ion model,
                  tensor Chebyshev interpolation over (told eta*Omega e_t, told delta d_t,
                  true drive scale a = 1 + e_true, true - told delta m_d); the free motional turn of
                  m_d is taken out before interpolating (as ``general_big.NodeInterp``). Sector
                  form (parity sz (-1)^n): V = diag(S_0, S_1). Spin flips inside the big CD:
                  V_flip,k = W_k V with W_k = R_k Z R_k^dag computed at the nominal pulse
                  (told = 0, a = 1) for every m_d node (exact for V, flip branch approx.).
  * ``EngineEFT`` sBs engine (sbs_v2 noise model, small CDs exact Lamb-Dicke as before) with
                  the big CD from ``EffGrid``: pure-state truth and Kraus channels for probes.
  * ``DriftFT``   published drift: delta = shared first-calibration error + ETH linear ramp
                  (|rate| <= 1.8 Hz/min, Fluehmann 2019) + random walk 0.3 Hz/sqrt(s) (Berkeley
                  40Ca+, sigma 21-30 Hz over 2 h, arXiv:2509.18423); eta*Omega = Oxford +-0.2 %
                  8-min sinusoid, -0.05 %/h (Ballance 2016).
  * ``OursF``     grid Bayes filter tracker: OursV3's likelihood (window tables at 8 noise-scale
                  nodes, learned scale s) but a random-walk PREDICT step (process noise q_e,
                  q_d per sqrt(s)) instead of exponential forgetting, and the (eps, delta) prior
                  only at t = 0 (the lab calibration accuracy), never anchored afterwards.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter

from .sbs_loop import record_index
from .sbs_v2 import _SPIN_W, EngineV2, NoiseV2
from .sbs_v3_noise import PRIOR_LOGS_SIGMA, spline_weights

TWO_PI = 2.0 * math.pi


# --------------------------------------------------------------------------- drift
OXF_AMP, OXF_PERIOD, OXF_SLOPE = 0.002, 480.0, -0.0005 / 3600.0
ETH_RATE_HZ_S = 1.8 / 60.0
WALK_HZ_RTS = 0.3


@dataclass
class DriftFT:
    t_grid: np.ndarray
    d_walk: np.ndarray
    rate_d: float
    phase_e: float
    r0: float = 0.0
    d0: float = 0.0
    walk: float = WALK_HZ_RTS
    # optional extra eta*Omega drift (all zero = the original drift)
    oxf: float = 1.0  # scale of the Oxford wobble + slope
    rate_e: float = 0.0  # linear eta*Omega ramp (fraction per s)
    e_walk: np.ndarray | None = None  # eta*Omega random walk on t_grid (fraction)
    syd_amp: float = 0.0  # Sydney-like bounded oscillation amplitude (fraction)
    syd_period: float = 54.0
    syd_phase: float = 0.0

    def __call__(self, t: float) -> tuple[float, float]:
        w = TWO_PI / OXF_PERIOD
        e = OXF_AMP * (math.sin(w * t + self.phase_e) - math.sin(self.phase_e)) + OXF_SLOPE * t
        e *= self.oxf
        if self.rate_e:
            e += self.rate_e * t
        if self.e_walk is not None:
            e += float(np.interp(t, self.t_grid, self.e_walk))
        if self.syd_amp:
            ws = TWO_PI / self.syd_period
            e += self.syd_amp * (math.sin(ws * t + self.syd_phase) - math.sin(self.syd_phase))
        d = self.rate_d * t + float(np.interp(t, self.t_grid, self.d_walk))
        return (e + self.r0, d + self.d0)


def drift_ft(seed: int, t_run: float, cal_sd_hz: float, dt: float = 0.05,
             walk: float = WALK_HZ_RTS) -> DriftFT:  # fmt: skip
    """Seeded drift (paired across rows): ramp / phase rng 5000 + seed (as noise_sweep.drift_of),
    walk rng 5500 + seed, first calibration error d0 = N(0,1) (rng 13000 + seed, the SAME
    normal for 10 and 20 Hz, as noise_sweep_v3.CalModel.first) x cal_sd_hz; r0 = 0."""
    rng = np.random.default_rng(5000 + seed)
    ph = float(rng.uniform(0, TWO_PI))
    u = float(rng.uniform(-1.0, 1.0))
    n = int(math.ceil(t_run / dt)) + 2
    tg = np.arange(n) * dt
    st = np.random.default_rng(5500 + seed).normal(0.0, walk * math.sqrt(dt), n - 1)
    dw = np.concatenate([[0.0], np.cumsum(st)])
    z = np.random.default_rng(13000 + seed).normal(0.0, 1.0, 2)
    return DriftFT(tg, dw, u * ETH_RATE_HZ_S, ph, 0.0, float(z[1] * cal_sd_hz), walk)


# eta*Omega drift scenarios. The delta path, the Oxford phase and the first
# calibration normals are those of ``drift_ft`` (paired with the 1-h test); r0 = z[0] x sd_r is the
# lab's first eta*Omega calibration error (same normal as noise_sweep_v3.CalModel.first).
PNT_RATE = (0.005 / 3600.0, 0.015 / 3600.0)  # (b) |ramp| uniform 0.5-1.5 %/h, random sign
PNT_WALK = 1e-4  # (b) eta*Omega random walk per sqrt(s) (0.6 % rms after 1 h)
SYD_AMP, SYD_PERIOD = 0.005, 54.0  # (c) Valahu et al. 2026 SM: 0.5 % oscillation, 54 s


def drift_omega(seed: int, t_run: float, cal_sd_hz: float, scen: str, sd_r: float = 0.0,
                dt: float = 0.05) -> DriftFT:  # fmt: skip
    """``drift_ft`` + eta*Omega scenario: 'a' Oxford (unchanged wobble + slope), 'b' pointing
    (Oxford + ramp 0.5-1.5 %/h random sign + walk 1e-4/sqrt(s); rng 5100 / 5600 + seed),
    'c' Sydney (no Oxford; 0.5 % sinusoid, 54 s, random phase rng 5200 + seed). r0 = z0 x sd_r."""
    d = drift_ft(seed, t_run, cal_sd_hz, dt)
    z = np.random.default_rng(13000 + seed).normal(0.0, 1.0, 2)
    d.r0 = float(z[0] * sd_r)
    if scen == "a":
        pass
    elif scen == "b":
        rng = np.random.default_rng(5100 + seed)
        sgn = 1.0 if rng.random() < 0.5 else -1.0
        d.rate_e = sgn * float(rng.uniform(*PNT_RATE))
        st = np.random.default_rng(5600 + seed).normal(
            0.0, PNT_WALK * math.sqrt(dt), len(d.t_grid) - 1
        )
        d.e_walk = np.concatenate([[0.0], np.cumsum(st)])
    elif scen == "c":
        d.oxf = 0.0
        d.syd_amp, d.syd_period = SYD_AMP, SYD_PERIOD
        d.syd_phase = float(np.random.default_rng(5200 + seed).uniform(0, TWO_PI))
    else:
        raise ValueError(scen)
    return d


# --------------------------------------------------------------------------- big CD grid
def cheb(n: int, lo: float, hi: float) -> np.ndarray:
    if n == 1:
        return np.array([0.5 * (lo + hi)])
    x = np.cos(math.pi * (np.arange(n) + 0.5) / n)
    return np.sort(0.5 * (lo + hi) + 0.5 * (hi - lo) * x)


def sector_index(c: int) -> list[np.ndarray]:
    """Positions of the two parity sectors (sz (-1)^n = +1, -1) in the 2c (sz +1, sz -1) x Fock
    vector (same as effsim.EffSim.idx)."""
    nn = np.r_[np.arange(c), np.arange(c)]
    sz = np.r_[np.ones(c), -np.ones(c)]
    par = sz * (-1.0) ** nn
    return [np.where(par > 0)[0], np.where(par < 0)[0]]


class EffGrid:
    """Interpolated big CD (see module doc). npz keys: et, dt, a, md (nodes; e_t fraction,
    Hz, true drive scale, Hz), V (n_et, n_dt, n_a, n_md, 2, c, c) sector stacks with the m_d turn
    removed, W (n_md, n_flip, 2, c, c) flip corrections (turn removed the same way), T (us)."""

    def __init__(self, path, lru: int = 64):
        z = np.load(path)
        self.et, self.dt = z["et"], z["dt"]
        self.a, self.md = z["a"], z["md"]
        self.V = np.ascontiguousarray(z["V"])
        self.W = np.ascontiguousarray(z["W"]) if "W" in z.files else None
        self.T = float(z["T"])
        self.c = self.V.shape[-1]
        self.idx = sector_index(self.c)
        nn2 = np.r_[np.arange(self.c), np.arange(self.c)].astype(float)
        self.nsec = np.stack([nn2[i] for i in self.idx])  # (2, c) Fock number per position
        # p half: laser phase + pi/2 = mode rotation R = exp(i pi/2 n) (checked in tests)
        self.rot = np.exp(0.5j * math.pi * self.nsec)
        self.n_flip = 0 if self.W is None else self.W.shape[1]
        self.lru = int(lru)
        self._told = {}  # (e_t, d_t) -> (n_a, n_md, 2, c, c)
        self._a = {}  # (e_t, d_t) -> (a key, (n_md, 2, c, c) complex128)
        self._bw = {k: _bary(getattr(self, k)) for k in ("et", "dt", "a", "md")}

    def _w(self, name, x, tol=1e-9):
        nodes = getattr(self, name)
        lo, hi = nodes.min(), nodes.max()
        if not (lo - tol <= x <= hi + tol):
            lbl = dict(et="told eps", dt="told delta", a="true drive scale", md="true - told delta")
            raise ValueError(f"{lbl[name]} = {x:.6g} outside the grid [{lo:.6g}, {hi:.6g}]")
        return _lagr(nodes, self._bw[name], x)

    def told_stack(self, e_t: float, d_t: float) -> np.ndarray:
        """(n_a, n_md, 2, c, c) at told (e_t, d_t) (LRU cache)."""
        key = (round(e_t, 9), round(d_t, 6))
        st = self._told.get(key)
        if st is None:
            w = (self._w("et", e_t)[:, None] * self._w("dt", d_t)[None, :]).ravel()
            Vf = self.V.reshape(-1, *self.V.shape[2:])
            st = np.tensordot(w.astype(self.V.dtype), Vf, axes=(0, 0))
            if len(self._told) >= self.lru:
                self._told.pop(next(iter(self._told)))
                self._a.pop(next(iter(self._a)), None)
            self._told[key] = st
        return st

    def a_stack(self, e_t: float, d_t: float, a: float) -> np.ndarray:
        """(2, n_md, c, c) complex64 at told (e_t, d_t) and true drive scale a (a rounded to
        1e-6; cached per told value)."""
        key = (round(e_t, 9), round(d_t, 6))
        ak = round(a, 6)
        hit = self._a.get(key)
        if hit is not None and hit[0] == ak:
            return hit[1]
        st = self.told_stack(e_t, d_t)
        out = np.tensordot(self._w("a", ak).astype(st.dtype), st, axes=(0, 0))
        out = np.ascontiguousarray(np.swapaxes(out, 0, 1))
        self._a[key] = (ak, out)
        return out

    def md_weights(self, m_d: float) -> tuple[np.ndarray, np.ndarray]:
        w = self._w("md", m_d)
        turn = np.exp(-1j * TWO_PI * 1e-6 * m_d * self.T * self.nsec)  # (2, c), put back
        return w, turn

    def big(self, stack, m_d: float, ax: str = "q") -> BigCD:
        w, turn = self.md_weights(m_d)
        return BigCD(stack, w, turn, ax == "p", self, m_d)

    def sectors(self, stack, m_d: float, ax: str = "q") -> np.ndarray:
        """(2, c, c) big CD of half ``ax`` at m_d (told frame)."""
        return self.big(stack, m_d, ax).sectors()

    def flips(self, m_d: float, ax: str = "q") -> np.ndarray:
        """(n_flip, 2, c, c) flip corrections W_k (told frame turn as V)."""
        w, turn = self.md_weights(m_d)
        Wk = np.tensordot(w.astype(self.W.dtype), self.W, axes=(0, 0)).astype(np.complex128)
        Wk = turn[None, :, :, None] * Wk * np.conj(turn)[None, :, None, :]
        if ax == "p":
            Wk = self.rot[None, :, :, None] * Wk * np.conj(self.rot)[None, :, None, :]
        return Wk

    def full(self, S: np.ndarray) -> np.ndarray:
        c = self.c
        U = np.zeros((2 * c, 2 * c), dtype=np.complex128)
        for s, i in enumerate(self.idx):
            U[np.ix_(i, i)] = S[s]
        return U


def _bary(nodes) -> np.ndarray:
    x = np.asarray(nodes, float)
    d = x[:, None] - x[None, :]
    np.fill_diagonal(d, 1.0)
    return 1.0 / d.prod(axis=1)


def _lagr(nodes, bw, x) -> np.ndarray:
    """Lagrange weights at x (barycentric form; exact at a node)."""
    dx = x - np.asarray(nodes, float)
    hit = np.abs(dx) < 1e-12
    if hit.any():
        return hit.astype(float)
    t = bw / dx
    return t / t.sum()


@dataclass
class BigCD:
    """Big CD of one half, applied lazily: S = turn R (sum_j w_j st_j) R^dag (st (2, n_md, c, c)
    complex64 nodes of m_d, w their Lagrange weights; R = mode rotation of the p half)."""

    st: np.ndarray
    w: np.ndarray
    turn: np.ndarray
    p: bool
    grid: EffGrid
    md: float

    def sectors(self) -> np.ndarray:
        S = np.einsum("j,sjab->sab", self.w, self.st.astype(np.complex128))
        if self.p:
            r = self.grid.rot
            S = r[:, :, None] * S * np.conj(r)[:, None, :]
        return self.turn[:, :, None] * S

    def apply(self, v0: np.ndarray, v1: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(u0, u1) -> big CD (u0, u1) (spin sz +1 / -1 components, Fock)."""
        idx = self.grid.idx
        c = self.grid.c
        v = np.concatenate([v0, v1])
        out = np.empty_like(v)
        r = self.grid.rot
        w32 = self.w.astype(np.complex64)
        n = len(self.w)
        for s, i in enumerate(idx):
            x = v[i]
            if self.p:
                x = np.conj(r[s]) * x
            Y = (self.st[s].reshape(n * c, c) @ x.astype(np.complex64)).reshape(n, c)
            y = (w32 @ Y).astype(np.complex128)
            if self.p:
                y = r[s] * y
            out[i] = self.turn[s] * y
        return out[:c], out[c:]


# --------------------------------------------------------------------------- engine
class EngineEFT(EngineV2):
    """sbs_v2 engine with the big CD from ``EffGrid`` (uni_v5 pulse at the told value, true
    drive scale and true delta). truth / told = (eta*Omega error, delta Hz); the told value is
    what the compiler receives (incl. dither); the ion feels (1 + e_true) x command."""

    def __init__(self, grid: EffGrid, noise: NoiseV2, t_pad: float = 25.0, m_small: float = 1.0,
                 **kw):  # fmt: skip
        super().__init__(noise=noise, cutoff=grid.c, t_big_us=grid.T, t_half_us=grid.T + t_pad,
                         **kw)  # fmt: skip
        self.grid = grid
        if m_small != 1.0:
            from .noise_sweep import scale_small

            scale_small(self, m_small)
        self.idx = grid.idx
        n = grid.n_flip
        self.flip_w = np.full(n, 1.0 / n) if n else np.zeros(0)

    # -- big CD
    def big(self, told_eff, truth, ax) -> BigCD:
        st = self.grid.a_stack(told_eff[0], told_eff[1], 1.0 + truth[0])
        return self.grid.big(st, truth[1] - told_eff[1], ax)

    def half_ops(self, told_eff, truth) -> dict:
        """Small CDs (Lamb-Dicke, set to the told values as in sbs_v2) and the idle turn; the Lamb-Dicke big
        CD of EngineV2 is not computed (the big CD comes from ``big``)."""
        from .drift_info import cd_beta
        from .loop import hw_of

        big, small = self.pulses(told_eff)
        hw = hw_of(*truth)
        ddel = hw.delta - big.frame_delta
        bs = cd_beta(small, hw)
        rs = np.exp(-1j * ddel * small.T * self.nn)
        used = 2 * small.T + self.grid.T
        ri = np.exp(-1j * ddel * max(self.t_half_us - used, 0.0) * self.nn)
        return {
            "q": [(bs, rs, "Y"), None, (bs, rs, "Y")],
            "p": [(1j * bs, rs, "Y"), None, (1j * bs, rs, "Y")],
            "idle": ri,
        }

    def half_ops_eft(self, told_eff, truth) -> dict:
        ops = self.half_ops(told_eff, truth)
        ops["big_q"] = self.big(told_eff, truth, "q")
        ops["big_p"] = self.big(told_eff, truth, "p")
        ops["md"] = truth[1] - told_eff[1]
        return ops

    def _apply_sec(self, S, u0, u1):
        v = np.concatenate([u0, u1])
        out = np.empty_like(v)
        for s, i in enumerate(self.idx):
            out[i] = S[s] @ v[i]
        c = self.c
        return out[:c], out[c:]

    def _small(self, u0, u1, b, r, P):
        """Spin-P conditional displacement D(+b) / D(-b) (both components in one matmul pair:
        D(-b) = parity D(b) parity)."""
        W = _SPIN_W[P]
        e0 = np.conj(W[0, 0]) * u0 + np.conj(W[1, 0]) * u1
        e1 = np.conj(W[0, 1]) * u0 + np.conj(W[1, 1]) * u1
        ab, ph = abs(b), np.angle(b)
        e = np.exp(1j * ph * self.nn)
        X = np.empty((self.c, 2), dtype=np.complex128)
        X[:, 0] = np.conj(e) * e0
        X[:, 1] = np.conj(e) * (self.par * e1)
        Y = self.Vc @ (np.exp(1j * ab * self.lam)[:, None] * (self.VcH @ X))
        d0 = r * (e * Y[:, 0])
        d1 = r * (self.par * (e * Y[:, 1]))
        return W[0, 0] * d0 + W[0, 1] * d1, W[1, 0] * d0 + W[1, 1] * d1

    def step_pure_eft(self, psi, ops, ax, rng):
        (b0, r0, P0), _, (b2, r2, P2) = ops[ax]
        u0, u1 = self._small(psi, np.zeros_like(psi), b0, r0, P0)
        if self.pk[0] > 0 and rng.random() < self.pk[0]:
            u1 = -u1
        u0, u1 = ops[f"big_{ax}"].apply(u0, u1)
        if self.pk[1] > 0 and self.grid.n_flip and rng.random() < self.pk[1]:
            k = int(rng.integers(self.grid.n_flip))
            Wk = self.grid.flips(ops["md"], ax)[k]
            u0, u1 = self._apply_sec(Wk, u0, u1)
        u0, u1 = self._small(u0, u1, b2, r2, P2)
        p0 = np.vdot(u0, u0).real
        p1 = np.vdot(u1, u1).real
        r_idle = ops["idle"]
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

    # -- Kraus (probes)
    def kraus_eft(self, ops, ax) -> list:
        """[(weight, K_+, K_-)] of half ax: small CD (flip after, pk[0]) - big CD (one flip
        inside with pk[1], n_flip equal-weight times) - small CD - idle turn."""
        from .general_big import EngineGB

        c = self.c
        (b0, r0, P0), _, (b2, r2, P2) = ops[ax]
        eye = np.eye(c, dtype=np.complex128)
        zero = np.zeros((c, c), dtype=np.complex128)
        M0, M1 = EngineGB._apply(eye, zero, *EngineGB._op(self, b0, r0, P0))
        Ms = [(1.0, M0, M1)]
        if self.pk[0] > 0:
            p = self.pk[0]
            Ms = [(1 - p, M0, M1), (p, M0, -M1)]
        V = self.grid.full(ops[f"big_{ax}"].sectors())
        Vs = [(1.0, V)]
        if self.pk[1] > 0 and self.grid.n_flip:
            p1 = self.pk[1]
            Wk = self.grid.flips(ops["md"], ax)
            Vs = [(1 - p1, V)] + [(p1 * w, self.grid.full(Wk[k]) @ V)
                                  for k, w in enumerate(self.flip_w)]  # fmt: skip
        op2 = EngineGB._op(self, b2, r2, P2)
        out = []
        for w, A0, A1 in Ms:
            for wv, Vm in Vs:
                B0 = Vm[:c, :c] @ A0 + Vm[:c, c:] @ A1
                B1 = Vm[c:, :c] @ A0 + Vm[c:, c:] @ A1
                C0, C1 = EngineGB._apply(B0, B1, *op2)
                out.append((w * wv, ops["idle"][:, None] * C0, ops["idle"][:, None] * C1))
        return out


# --------------------------------------------------------------------------- tracker
class OursF:
    """Grid Bayes filter (see module doc). Same likelihood tables and noise-scale nodes as
    ``sbs_v3_noise.OursV3``; per block: L_i += block log-likelihood (mapped from the mismatch
    tables with that block's told value); every ``predict_every`` blocks: random-walk predict
    (Gaussian blur of the posterior with s.d. q x sqrt(elapsed), per scale node, in
    probability space). Prior N(0, prior) on (eps, delta) only at t = 0."""

    name, needs_records, ff = "oursF", True, False

    def __init__(self, fe, fd, logPs, s_nodes, dither, s0, block, t_block_s, q=(2e-4, 0.3),
                 prior=(0.01, 20.0), predict_every=10, ge_abs=None, gd_abs=None,
                 n_s_fine=71, lim=None):  # fmt: skip
        self.fe, self.fd, self.logPs, self.dither = fe, fd, list(logPs), tuple(dither)
        self.s_nodes = np.asarray(s_nodes, dtype=float)
        self.block, self.t_block = int(block), float(t_block_s)
        self.q = tuple(float(x) for x in q)
        self.E = np.arange(-0.03, 0.03 + 1e-9, 5e-4) if ge_abs is None else np.asarray(ge_abs)
        self.Dg = np.arange(-230.0, 230.0 + 1e-9, 0.5) if gd_abs is None else np.asarray(gd_abs)
        self.lim = lim
        ls = np.log(self.s_nodes)
        self.ls_fine = np.linspace(ls[0], ls[-1], n_s_fine) if len(ls) > 1 else ls.copy()
        self.s_fine = np.exp(self.ls_fine)
        self.W = spline_weights(ls, self.ls_fine) if len(ls) > 1 else np.ones((1, 1))
        lp0 = -0.5 * ((self.E[:, None] / prior[0]) ** 2 + (self.Dg[None, :] / prior[1]) ** 2)
        self.L = np.repeat(lp0[None], len(self.s_nodes), axis=0).astype(np.float32)
        self.logprior_s = -0.5 * ((self.ls_fine - math.log(s0)) / PRIOR_LOGS_SIGMA) ** 2
        self.s0, self.s_hat = float(s0), float(s0)
        self.told = (0.0, 0.0)
        self.counts = np.zeros((self.logPs[0].shape[2], self.logPs[0].shape[3]))
        self.n = 0
        self.n_blocks = 0
        self.predict_every = int(predict_every)
        self.history = []

    def told_offset(self, k, t, slow):
        return self.told, self.dither[k % len(self.dither)]

    def _mapped_index(self):
        r = (1.0 + self.E) / (1.0 + self.told[0]) - 1.0
        ie = np.clip(np.rint((r - self.fe[0]) / (self.fe[1] - self.fe[0])), 0, len(self.fe) - 1)
        dd = self.Dg - self.told[1]
        idd = np.clip(np.rint((dd - self.fd[0]) / (self.fd[1] - self.fd[0])), 0, len(self.fd) - 1)
        return ie.astype(int), idd.astype(int)

    def _predict(self, dt_s: float):
        se = self.q[0] * math.sqrt(dt_s) / (self.E[1] - self.E[0])
        sd = self.q[1] * math.sqrt(dt_s) / (self.Dg[1] - self.Dg[0])
        if se <= 0 and sd <= 0:
            return
        top = float(self.L.max())
        P = np.exp(self.L - top)
        for i in range(len(P)):
            P[i] = gaussian_filter(P[i], (se, sd), mode="constant", truncate=4.0)
        self.L = (np.log(np.maximum(P, 1e-30)) + top).astype(np.float32)

    def update(self, k, rec):
        self.counts[k % len(self.dither), record_index(rec)] += 1
        self.n += 1
        if self.n < self.block:
            return
        ie, idd = self._mapped_index()
        c32 = self.counts.astype(np.float32)
        for i, lp in enumerate(self.logPs):
            ll = np.einsum("ijkq,kq->ij", lp, c32)
            self.L[i] += ll[ie[:, None], idd[None, :]]
        self.n_blocks += 1
        if self.n_blocks % self.predict_every == 0:
            self._predict(self.predict_every * self.t_block)
        tot = np.tensordot(self.W, self.L, axes=(1, 0))
        tot += self.logprior_s[:, None, None]
        a, i, j = np.unravel_index(np.argmax(tot), tot.shape)
        self.told = (float(self.E[i]), float(self.Dg[j]))
        self.s_hat = float(self.s_fine[a])
        self.history.append((k, self.told, self.s_hat))
        self.counts[:] = 0
        self.n = 0
        # keep the numbers bounded (common shift does not change the argmax or the spline)
        self.L -= float(self.L.max())
