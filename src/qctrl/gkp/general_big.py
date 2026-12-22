"""sBs QEC loop with the BIG CD given as a general spin x motion unitary (beyond Lamb-Dicke,
carrier, spin flips: anything a real-ion model produces). Used by
``analysis/gkp_plan/bigcd_real/``.

Everything else is ``sbs_v2.EngineV2`` (de Neeve noise model, ETH timing, small sBs CDs as
exact Lamb-Dicke CDs set to the told hardware, residual frame turns, heating / recoil /
white dephasing per half). Only the big CD changes:

* ``big(ax, dhz_true) -> (V, flips)``: V (2c x 2c) is the big CD of half ``ax`` ("q" or "p")
  at the TRUE detuning offset ``dhz_true`` (Hz), written in the frame that follows the TOLD
  delta (V = exp(+i delta_told T n) U_true), basis (spin 0 = sz +1, spin 1 = sz -1) x Fock,
  ancilla first. ``flips`` = list of single sigma_z-flip versions (flip at equally spaced
  times inside the gate, equal weights), or [] / None.
* spin T2 inside the big CD: with probability ``pk[1]`` one sigma_z flip at a uniformly
  random time (the flip list); after the first small CD: ``pk[0]`` (as EngineV2).

Logical metric (``probe``): a fresh |0_L> (Z_bin) and |+_L> (X_bin), n cycles of the
unconditional channel, decoded value P(n) = (-1)^n <P_bin> (``probes.probe_eps``).
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

from .probes import probe_eps
from .sbs_v2 import _SPIN_W, ETH_V2, EngineV2, Mains, NoiseV2
from .states import gkp_state

CHECKPOINTS = (0, 1, 2, 5, 10, 20, 40)


def cd_unitary_ld(Dp: np.ndarray, Dm: np.ndarray, P: str = "X") -> np.ndarray:
    """W diag(D(+b), D(-b)) W^dag for a Pauli-P conditional displacement (2c x 2c)."""
    W = _SPIN_W[P]
    c = Dp.shape[0]
    V = np.zeros((2 * c, 2 * c), dtype=np.complex128)
    for s in range(2):
        for t in range(2):
            V[s * c : (s + 1) * c, t * c : (t + 1) * c] = (
                W[s, 0] * np.conj(W[t, 0]) * Dp + W[s, 1] * np.conj(W[t, 1]) * Dm
            )
    return V


def _apply_block(V: np.ndarray, M0: np.ndarray, M1: np.ndarray, c: int):
    return (
        V[:c, :c] @ M0 + V[:c, c:] @ M1,
        V[c:, :c] @ M0 + V[c:, c:] @ M1,
    )


class EngineGB(EngineV2):
    """EngineV2 with a general big-CD unitary from ``big`` (see module doc)."""

    def __init__(
        self,
        big: Callable,
        noise: NoiseV2 = ETH_V2,
        cutoff: int = 100,
        t_big_us: float = 100.0,
        t_half_us: float = 125.0,
        m_small: float = 1.0,
        **kw,
    ):
        super().__init__(noise=noise, cutoff=cutoff, t_big_us=t_big_us, t_half_us=t_half_us, **kw)
        self.big = big
        if m_small != 1.0:
            from .noise_sweep import scale_small

            scale_small(self, m_small)

    def _op(self, b, r, P):
        D = self.Dm(b)
        return r[:, None] * D, r[:, None] * (self.par[:, None] * D * self.par[None, :]), _SPIN_W[P]

    @staticmethod
    def _apply(M0, M1, Dp, Dmn, W):
        e0 = Dp @ (np.conj(W[0, 0]) * M0 + np.conj(W[1, 0]) * M1)
        e1 = Dmn @ (np.conj(W[0, 1]) * M0 + np.conj(W[1, 1]) * M1)
        return W[0, 0] * e0 + W[0, 1] * e1, W[1, 0] * e0 + W[1, 1] * e1

    def half_kraus_gb(self, ops_ax, r_idle, V, flips) -> list:
        """[(weight, K_+, K_-)] for one half: small CD (kick pk[0] after) - general big CD
        (one flip inside with pk[1]) - small CD - idle turn."""
        c = self.c
        eye = np.eye(c, dtype=np.complex128)
        zero = np.zeros((c, c), dtype=np.complex128)
        (b0, r0, P0), _, (b2, r2, P2) = ops_ax
        M0, M1 = self._apply(eye, zero, *self._op(b0, r0, P0))
        Ms = [(1.0, M0, M1)]
        if self.pk[0] > 0:
            p = self.pk[0]
            Ms = [(1 - p, M0, M1), (p, M0, -M1)]
        p1 = self.pk[1]
        flips = list(flips or [])
        new = []
        for w, A0, A1 in Ms:
            if p1 > 0 and flips:
                new.append((w * (1 - p1), *_apply_block(V, A0, A1, c)))
                for Vf in flips:
                    new.append((w * p1 / len(flips), *_apply_block(Vf, A0, A1, c)))
            else:
                new.append((w, *_apply_block(V, A0, A1, c)))
        op2 = self._op(b2, r2, P2)
        out = []
        for w, A0, A1 in new:
            C0, C1 = self._apply(A0, A1, *op2)
            out.append((w, r_idle[:, None] * C0, r_idle[:, None] * C1))
        return out

    def kraus(self, told_eff, truth, ax: str) -> list:
        """Kraus list of half ``ax`` for told (eps, Hz) and truth (eps, Hz) (small CDs, frame),
        big CD from ``self.big(ax, truth[1])``."""
        ops = self.half_ops(told_eff, truth)
        V, flips = self.big(ax, truth[1])
        return self.half_kraus_gb(ops[ax], ops["idle"], V, flips)


def probe(
    e: EngineGB,
    told_eff: tuple[float, float],
    truth: tuple[float, float],
    mains: Mains | None = None,
    start_cycle: int = 0,
    n_cycles: int = 40,
    checkpoints=CHECKPOINTS,
    kraus_cache: dict | None = None,
) -> dict:
    """Fresh |0_L>, |+_L> through n_cycles of the loop starting at ``start_cycle`` (sets the
    mains phase). truth = static (eps, Hz) + the mains average of each half. Returns the decoded
    values at the checkpoints and the per-cycle logical error of each probe (probe_eps)."""
    th = e.t_half_us * 1e-6
    rhos = {}
    for lab in ("0", "+"):
        v = gkp_state(lab, e.delta_gkp, e.c)
        rhos[lab] = np.outer(v, v.conj())
    Pn = {"0": [], "+": []}
    cps = sorted(set(c for c in checkpoints if c <= n_cycles) | {n_cycles})

    def val(rho, lab, n):
        B = e.B["Z" if lab == "0" else "X"]
        return float((-1) ** n * np.trace(B @ rho).real / np.trace(rho).real)

    for lab in rhos:
        Pn[lab].append(val(rhos[lab], lab, 0))
    for k in range(n_cycles):
        cyc = start_cycle + k
        for h, ax in enumerate(("q", "p")):
            dm = 0.0
            if mains is not None:
                t0 = (2 * cyc + h) * th
                dm = mains.avg(t0, t0 + th)
            tr = (truth[0], truth[1] + dm)
            key = (ax, round(tr[1], 9))
            Kl = None if kraus_cache is None else kraus_cache.get(key)
            if Kl is None:
                Kl = e.kraus(told_eff, tr, ax)
                if kraus_cache is not None and mains is None:
                    kraus_cache[key] = Kl
            for lab in rhos:
                r = e.channel(rhos[lab], Kl)
                rhos[lab] = r / np.trace(r).real
        if (k + 1) in cps:
            for lab in rhos:
                Pn[lab].append(val(rhos[lab], lab, k + 1))
    eps = {lab: probe_eps(cps, Pn[lab]) for lab in rhos}
    return {
        "n": cps,
        "P0": Pn["0"],
        "Pp": Pn["+"],
        "eps0": eps["0"],
        "epsp": eps["+"],
        "eps": 0.5 * (eps["0"] + eps["+"]),
    }


def lagrange_weights(nodes: np.ndarray, x: float) -> np.ndarray:
    nodes = np.asarray(nodes, float)
    w = np.ones(len(nodes))
    for i in range(len(nodes)):
        for j in range(len(nodes)):
            if i != j:
                w[i] *= (x - nodes[j]) / (nodes[i] - nodes[j])
    return w


class NodeInterp:
    """Big CD at any true detuning offset by polynomial (Lagrange) interpolation between gates
    computed at Chebyshev nodes (Hz). ``mats[ax]`` = array (n_nodes, 1 + n_flip, 2c, 2c).

    With ``T_us`` given, the free motional turn exp(-i 2 pi d T n) of the offset d is taken out
    (left factor, both spin blocks) before interpolating and put back after: at high n this
    turn is many radians across the node range and a low-degree polynomial cannot follow it."""

    def __init__(self, nodes_hz, mats: dict, T_us: float | None = None):
        self.nodes = np.asarray(nodes_hz, float)
        lo, hi = self.nodes.min(), self.nodes.max()
        self.lo, self.hi = lo, hi
        self.T = T_us
        if T_us is not None:
            c2 = next(iter(mats.values())).shape[-1]
            self.nn = np.tile(np.arange(c2 // 2, dtype=float), 2)
            mats = {ax: self._turn(self.nodes, M, +1) for ax, M in mats.items()}
        self.mats = mats

    def _turn(self, d, M, sign):
        ph = np.exp(sign * 2j * math.pi * 1e-6 * np.outer(np.atleast_1d(d), self.nn) * self.T)
        if M.ndim == 4:
            return ph[:, None, :, None] * M
        return ph[0][None, :, None] * M

    def __call__(self, ax: str, dhz: float):
        if not (self.lo - 1e-9 <= dhz <= self.hi + 1e-9):
            raise ValueError(
                f"true detuning offset {dhz:.2f} Hz outside the nodes [{self.lo}, {self.hi}]"
            )
        w = lagrange_weights(self.nodes, dhz)
        M = np.tensordot(w, self.mats[ax], axes=(0, 0))
        if self.T is not None:
            M = self._turn(dhz, M, -1)
        return M[0], list(M[1:])


def cheb_nodes(n: int, lo: float, hi: float) -> np.ndarray:
    x = np.cos(math.pi * (np.arange(n) + 0.5) / n)
    return np.sort(0.5 * (lo + hi) + 0.5 * (hi - lo) * x)
