"""Batched JAX simulator of the effective model for training (Phase B): CR and big CD.

Physics (closed, told hw = true hw): eff.ResFit + eff.DerivTerm, interpolated over the told (eta,
delta) table of build_table.py with Lagrange weights; CR in the Stark-compensation frame. Told
Omega is compensated exactly by the commanded amplitude, so the simulator works with the tone
amplitudes the ion sees, A_k (rad/us, Omega_k = 2 |A_k|).

Exact symmetry used for speed: with tones k = +-1 the effective H conserves the parity
sigma_z (-1)^n (every allowed element has s + m even), and so do both targets. So the 2c x 2c
problem splits into two c x c sectors.

Pulse (smooth by construction, zero at both ends): per control u(t) = w(t) sum_j c_j B_j(t / T),
B_j = cubic B-splines (uniform, the two end splines dropped), w = 5 % sin^2 edge window.
Peak cap: CR: A_+-1 = h u / sqrt(1 + u^2) (real, 2 controls = the two tones);
big CD: z = h w / sqrt(1 + |w|^2), w = u_1 + i u_2, A_+1 = z, A_-1 = -conj(z) (balanced tones);
h = cap / 2, so Omega_k < cap always.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import jax.scipy.linalg  # noqa: F401
import numpy as np
from scipy.interpolate import BSpline

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

T_NATIVE = {"CR": 300.0, "CDbig": 100.0}
EDGE = 0.05


# --------------------------------------------------------------------------- basis
def window(x):
    """5 % sin^2 edge window on x = t / T in [0, 1]."""
    x = np.clip(np.asarray(x, float), 0, 1)
    e = np.ones_like(x)
    a = x < EDGE
    e[a] = np.sin(0.5 * np.pi * x[a] / EDGE) ** 2
    b = x > 1 - EDGE
    e[b] = np.sin(0.5 * np.pi * (1 - x[b]) / EDGE) ** 2
    return e


def dwindow(x):
    x = np.clip(np.asarray(x, float), 0, 1)
    d = np.zeros_like(x)
    a = x < EDGE
    d[a] = np.pi / EDGE * np.sin(0.5 * np.pi * x[a] / EDGE) * np.cos(0.5 * np.pi * x[a] / EDGE)
    b = x > 1 - EDGE
    d[b] = (
        -np.pi
        / EDGE
        * np.sin(0.5 * np.pi * (1 - x[b]) / EDGE)
        * np.cos(0.5 * np.pi * (1 - x[b]) / EDGE)
    )
    return d


class Basis:
    """kb free coefficients per control; values / d/dx at points x in [0, 1]."""

    def __init__(self, kb: int):
        self.kb = int(kb)
        n_all = self.kb + 2
        inner = np.linspace(0, 1, n_all - 2)
        self.t = np.r_[[0.0] * 3, inner, [1.0] * 3]
        self.n_all = n_all

    def _design(self, x, nu=0):
        x = np.clip(np.asarray(x, float), 0, 1)
        out = np.zeros((len(x), self.n_all))
        for j in range(self.n_all):
            c = np.zeros(self.n_all)
            c[j] = 1.0
            out[:, j] = BSpline(self.t, c, 3, extrapolate=False)(x, nu)
        return np.nan_to_num(out)[:, 1:-1]

    def mats(self, x):
        """(Bw, dBw/dx) with the window: u(x) = Bw @ c."""
        B, dB = self._design(x), self._design(x, 1)
        w, dw = window(x), dwindow(x)
        return w[:, None] * B, dw[:, None] * B + w[:, None] * dB

    def u_of_t(self, coef, T):
        """Continuous u(t) (n, 2) for coef (kb, 2): for the full-model test."""
        coef = np.asarray(coef, float)

        def f(t):
            Bw, _ = self.mats(np.asarray(t, float) / T)
            return Bw @ coef

        return f


def cap_map(gate, u, h):
    """u (..., 2) real -> A (..., 2) complex tone amplitudes."""
    if gate == "CR":
        a = h * u / jnp.sqrt(1.0 + u**2)
        return a.astype(complex)
    w = u[..., 0] + 1j * u[..., 1]
    z = h * w / jnp.sqrt(1.0 + jnp.real(w * jnp.conj(w)))
    return jnp.stack([z, -jnp.conj(z)], -1)


def cap_map_np(gate, u, h):
    u = np.asarray(u, float)
    if gate == "CR":
        return (h * u / np.sqrt(1 + u**2)).astype(complex)
    w = u[..., 0] + 1j * u[..., 1]
    z = h * w / np.sqrt(1 + np.abs(w) ** 2)
    return np.stack([z, -np.conj(z)], -1)


def inv_cap_np(gate, A, h, clip=0.97):
    """Tone amplitudes -> u (inverse of cap_map; |A| clipped to clip * h)."""
    A = np.asarray(A)
    if gate == "CR":
        a = np.clip(np.real(A), -clip * h, clip * h) / h
        return a / np.sqrt(1 - a**2)
    z = A[..., 0]
    r = np.minimum(np.abs(z), clip * h) / h
    zz = np.where(np.abs(z) > 0, z / np.maximum(np.abs(z), 1e-300), 0) * r
    w = zz / np.sqrt(1 - r**2)
    return np.stack([w.real, w.imag], -1)


# --------------------------------------------------------------------------- simulator
def lagrange_w(nodes, x):
    """(B,) -> (B, n) Lagrange weights (JAX)."""
    nodes = jnp.asarray(nodes)
    n = len(nodes)
    ws = []
    for i in range(n):
        w = jnp.ones_like(x)
        for j in range(n):
            if i != j:
                w = w * (x - nodes[j]) / (nodes[i] - nodes[j])
        ws.append(w)
    return jnp.stack(ws, -1)


class EffSim:
    """Batched effective model for one gate from a build_table.py table."""

    def __init__(self, table_path, K: int, N: int = 200, kb: int = 24, cap: float = 1.7):
        z = np.load(table_path, allow_pickle=True)
        self.info = json.loads(str(z["info"]))
        self.gate = self.info["gate"]
        c = self.c = int(self.info["c"])
        self.K, self.N, self.cap, self.h = int(K), int(N), float(cap), 0.5 * float(cap)
        if self.h > float(self.info["R"]) + 1e-9:
            raise ValueError(f"cap {cap} beyond the fit range 2R = {2 * self.info['R']}")
        self.deg = int(self.info["deg"])
        self.bal = bool(self.info["balanced"])
        self.etas, self.dels = jnp.asarray(z["etas"]), jnp.asarray(z["dels"])
        # sectors: parity sz (-1)^n
        nn = np.r_[np.arange(c), np.arange(c)]
        sz = np.r_[np.ones(c), -np.ones(c)]
        par = sz * (-1.0) ** nn
        self.idx = [np.where(par > 0)[0], np.where(par < 0)[0]]
        self.nn = nn
        assert all(len(i) == c for i in self.idx)

        def sec(X):  # (..., d, d) -> (..., 2, c, c)
            X = np.asarray(X)
            out = np.stack([X[..., i[:, None], i[None, :]] for i in self.idx], -3)
            off = np.abs(X[..., self.idx[0][:, None], self.idx[1][None, :]]).max()
            assert off < 1e-9, f"parity broken {off}"
            return out

        self.S = jnp.asarray(sec(z["S"]))  # (ne, nd, k, 2, c, c)
        self.G = jnp.asarray(sec(z["G"]))  # (ne, nd, k, l, 2, c, c)
        self.D1 = jnp.asarray(sec(z["D1"]))
        self.D2 = jnp.asarray(sec(z["D2"]))
        self.C = jnp.asarray(sec(z["C"]))  # (ne, nd, nmon, 2, c, c)
        U, Vv, al = z["U"], z["V"], z["allowed"]
        keep = al & (np.abs(U) + np.abs(Vv) <= self.deg)
        U = np.where(keep, U, 0) + self.deg
        Vv = np.where(keep, Vv, 0) + self.deg
        self.U = jnp.asarray(np.stack([U[i[:, None], i[None, :]] for i in self.idx]))
        self.V = jnp.asarray(np.stack([Vv[i[:, None], i[None, :]] for i in self.idx]))
        self.keep = jnp.asarray(np.stack([keep[i[:, None], i[None, :]] for i in self.idx]))
        mons = np.asarray(z["mons"])
        self.mi, self.mj = jnp.asarray(mons[:, 0]), jnp.asarray(mons[:, 1])
        self.nsec = jnp.asarray(np.stack([nn[i] for i in self.idx]).astype(float))  # (2, c)
        # score columns (qubit x n < K) per sector, and the n < 4 subset
        self.cols = []
        self.cols4 = []
        for i in self.idx:
            pos = np.where(nn[i] < K)[0]
            self.cols.append(pos)
            self.cols4.append(np.where(nn[i] < 4)[0])
        assert len(self.cols[0]) == len(self.cols[1]) == K
        self.cols = jnp.asarray(np.stack(self.cols))
        self.cols4 = jnp.asarray(np.stack(self.cols4))
        self.basis = Basis(kb)
        x = (np.arange(N) + 0.5) / N
        Bw, dBw = self.basis.mats(x)
        self.Bw, self.dBw = jnp.asarray(Bw), jnp.asarray(dBw)
        # target pieces
        self.a = np.diag(np.sqrt(np.arange(1, c)), 1)

    # ------------------------------------------------------------------ physics
    def hw_mats(self, s_eta, s_delta):
        """Interpolated arrays for a batch of told (eta, delta) scales."""
        we = lagrange_w(self.etas, s_eta * self.info["eta0"])
        wd = lagrange_w(self.dels, s_delta * self.info["delta0"])
        w = we[:, :, None] * wd[:, None, :]  # (B, ne, nd)

        def it(X):
            return jnp.einsum("bij,ij...->b...", w.astype(X.dtype), X)

        return dict(S=it(self.S), G=it(self.G), D1=it(self.D1), D2=it(self.D2), C=it(self.C),
                    delta=s_delta * self.info["delta0"])  # fmt: skip

    def _pw(self, z):
        deg = self.deg
        pos = jnp.cumprod(jnp.concatenate([jnp.ones(1, z.dtype), jnp.full(deg, z)]))
        neg = jnp.cumprod(jnp.concatenate([jnp.ones(1, z.dtype), jnp.full(deg, jnp.conj(z))]))
        return jnp.concatenate([neg[::-1], pos[1:]])

    def heff(self, m, A, Ad):
        """One sample, one slot: (2, c, c) sector Hamiltonians. m = hw_mats of that sample."""
        H = m["delta"] * jax.vmap(jnp.diag)(self.nsec).astype(complex)
        lin = jnp.einsum("k,ksij->sij", A, m["S"])
        H = H + lin + jnp.conj(jnp.swapaxes(lin, -1, -2))
        H = H + jnp.einsum("k,l,klsij->sij", jnp.conj(A), A, m["G"])
        p = jnp.real(A[0] * jnp.conj(A[0]))
        q = jnp.real(A[1] * jnp.conj(A[1]))
        if self.bal:
            p = q = 0.5 * (p + q)
        w = (p**self.mi * q**self.mj).astype(complex)
        L = jnp.where(self.keep, self._pw(A[0])[self.U] * self._pw(A[1])[self.V], 0.0)
        H = H + L * jnp.einsum("n,nsij->sij", w, m["C"])
        Hd = jnp.einsum("k,l,klsij->sij", Ad, jnp.conj(A), m["D1"])
        Hd = Hd + jnp.einsum("k,l,klsij->sij", jnp.conj(Ad), A, m["D2"])
        H = H + 0.5 * (Hd + jnp.conj(jnp.swapaxes(Hd, -1, -2)))
        return 0.5 * (H + jnp.conj(jnp.swapaxes(H, -1, -2)))

    def pulse(self, coef, T):
        """coef (B, kb, 2) -> A, Adot (B, N, 2) at slot midpoints."""
        u = jnp.einsum("nj,bjc->bnc", self.Bw, coef)
        ud = jnp.einsum("nj,bjc->bnc", self.dBw, coef) / T[:, None, None]
        A, Ad = jax.jvp(lambda v: cap_map(self.gate, v, self.h), (u,), (ud,))
        return A, Ad

    def propagate(self, coef, T, s_eta, s_delta):
        """-> U (B, 2, c, c)."""
        m = self.hw_mats(s_eta, s_delta)
        A, Ad = self.pulse(coef, T)
        dt = T / self.N

        def one(mb, Ab, Adb, dtb):
            def step(Uc, x):
                H = self.heff(mb, x[0], x[1])
                E = jax.vmap(jax.scipy.linalg.expm)(-1j * dtb * H)
                return jnp.einsum("sij,sjk->sik", E, Uc), None

            step = jax.checkpoint(step)
            U0 = jnp.broadcast_to(jnp.eye(self.c, dtype=complex), (2, self.c, self.c))
            Uc, _ = jax.lax.scan(step, U0, (Ab, Adb))
            return Uc

        return jax.vmap(one)(m, A, Ad, dt)

    def heff_batch(self, m, A, Ad):
        """All samples and slots at once, written as batched matmuls (no big broadcasts):
        A, Ad (B, n, 2) -> H (B, n, 2, c, c)."""
        B, n = A.shape[:2]
        c = self.c
        cc = 2 * c * c
        H = m["delta"][:, None, None] * self.nsec[None]  # (B, 2, c)
        H = jax.vmap(jax.vmap(jnp.diag))(H).astype(complex)[:, None]  # (B, 1, 2, c, c)
        lin = jnp.matmul(A, m["S"].reshape(B, 2, cc)).reshape(B, n, 2, c, c)
        H = H + lin + jnp.conj(jnp.swapaxes(lin, -1, -2))
        AA = (jnp.conj(A)[..., :, None] * A[..., None, :]).reshape(B, n, 4)
        H = H + jnp.matmul(AA, m["G"].reshape(B, 4, cc)).reshape(B, n, 2, c, c)
        p = jnp.real(A[..., 0] * jnp.conj(A[..., 0]))
        q = jnp.real(A[..., 1] * jnp.conj(A[..., 1]))
        if self.bal:
            p = q = 0.5 * (p + q)
        w = (p[..., None] ** self.mi * q[..., None] ** self.mj).astype(complex)  # (B, n, nmon)
        nm = w.shape[-1]
        Cw = jnp.matmul(w, m["C"].reshape(B, nm, cc)).reshape(B, n, 2, c, c)
        pw = jax.vmap(jax.vmap(self._pw))
        L = jnp.where(self.keep, pw(A[..., 0])[..., self.U] * pw(A[..., 1])[..., self.V], 0.0)
        H = H + L * Cw
        DA = (Ad[..., :, None] * jnp.conj(A)[..., None, :]).reshape(B, n, 4)
        DB = (jnp.conj(Ad)[..., :, None] * A[..., None, :]).reshape(B, n, 4)
        Hd = jnp.matmul(DA, m["D1"].reshape(B, 4, cc)) + jnp.matmul(DB, m["D2"].reshape(B, 4, cc))
        Hd = Hd.reshape(B, n, 2, c, c)
        H = H + 0.5 * (Hd + jnp.conj(jnp.swapaxes(Hd, -1, -2)))
        return 0.5 * (H + jnp.conj(jnp.swapaxes(H, -1, -2)))

    def propagate_fast(self, coef, T, s_eta, s_delta, n_sq=6, order=12, nblk=4):
        """Same as propagate, GPU-friendly: slot exponentials in parallel (fixed scaling and
        squaring, Taylor order `order`, no control flow), product by a pairwise tree; slots in
        nblk checkpointed blocks to bound memory. ||H dt|| <= ~6.2 for both gates here (CR c30
        at T 2x, CDbig c80); 2^-6 scaling keeps the norm <= 0.19 up to ||H dt|| 12, Taylor
        error < 1e-15."""
        m = self.hw_mats(s_eta, s_delta)
        A, Ad = self.pulse(coef, T)
        dt = T / self.N
        B, N = A.shape[:2]
        Ab = jnp.moveaxis(A.reshape(B, nblk, N // nblk, 2), 1, 0)
        Adb = jnp.moveaxis(Ad.reshape(B, nblk, N // nblk, 2), 1, 0)

        @jax.checkpoint
        def block(x):
            H = self.heff_batch(m, x[0], x[1])
            X = (-1j * dt / 2.0**n_sq)[:, None, None, None, None] * H
            return prod_tree(expm_taylor(X, n_sq, order))  # (B, 2, c, c)

        Ublk = jax.lax.map(block, (Ab, Adb))  # (nblk, B, 2, c, c)
        return prod_tree(jnp.moveaxis(Ublk, 0, 1))

    def max_step_norm(self, coef, T, s_eta, s_delta):
        """Largest 1-norm of H dt over slots and samples (propagate_fast needs <= ~12)."""
        m = self.hw_mats(s_eta, s_delta)
        A, Ad = self.pulse(coef, T)
        H = self.heff_batch(m, A, Ad)
        n1 = jnp.max(jnp.sum(jnp.abs(H), axis=-2), axis=-1)  # (B, N, 2)
        return float(jnp.max(n1 * (T / self.N)[:, None, None]))

    # ------------------------------------------------------------------ targets / score
    def target_np(self, x, T, s_delta):
        """(2, c, K) target columns per sector (model frame, told delta)."""
        c = self.c
        n = np.arange(c)
        delta = s_delta * self.info["delta0"]
        if self.gate == "CR":
            ph = np.r_[np.exp(-1j * x * (n + 0.5)), np.exp(1j * x * (n + 0.5))]
            Ut = np.diag(ph)
        else:
            from scipy.linalg import expm

            D = expm(x * (self.a.T - self.a))
            Dh = D.conj().T
            Ut = 0.5 * np.block([[D + Dh, D - Dh], [D - Dh, D + Dh]])
        Uf = np.exp(-1j * delta * T * self.nn)[:, None] * Ut
        cols = np.asarray(self.cols)
        return np.stack([Uf[i[:, None], i[cols[s]][None, :]] for s, i in enumerate(self.idx)])

    def score(self, U, tgt):
        """U (B, 2, c, c), tgt (B, 2, c, K) -> (F_K, F_4) (B,)."""
        ix = jnp.broadcast_to(self.cols[None, :, None, :], (U.shape[0], 2, self.c, self.K))
        out = jnp.take_along_axis(U, ix, -1)
        ov = jnp.sum(jnp.conj(tgt) * out, axis=-2)  # (B, 2, K)
        F = jnp.abs(jnp.sum(ov, axis=(1, 2))) / (2 * self.K)
        sel = jnp.asarray(np.isin(np.asarray(self.cols), np.asarray(self.cols4)))
        n4 = int(np.asarray(self.cols4).size)
        F4 = jnp.abs(jnp.sum(jnp.where(sel[None], ov, 0.0), axis=(1, 2))) / n4
        return F, F4

    def u_cont(self, coef, T):
        """Continuous tone amplitudes A(t) (n, 2) for the full-model test (numpy)."""
        uf = self.basis.u_of_t(coef, T)
        return lambda t: cap_map_np(self.gate, uf(t), self.h)


from functools import partial  # noqa: E402


@partial(jax.checkpoint, static_argnums=(1,))
def _taylor(X, order):
    eye = jnp.eye(X.shape[-1], dtype=X.dtype)
    E = eye + X / order
    for k in range(order - 1, 0, -1):
        E = eye + (X @ E) / k
    return E


def expm_taylor(X, n_sq, order=12):
    """exp(X 2^n_sq) for pre-scaled X (..., c, c): Taylor (Horner) then n_sq squarings."""
    E = _taylor(X, order)
    for _ in range(n_sq):
        E = E @ E
    return E


def prod_tree(E):
    """E (B, N, ...): ordered product E[N-1] ... E[0] along axis 1 by a pairwise tree."""
    while E.shape[1] > 1:
        if E.shape[1] % 2:
            eye = jnp.broadcast_to(jnp.eye(E.shape[-1], dtype=E.dtype), E[:, :1].shape)
            E = jnp.concatenate([E, eye], 1)
        E = E[:, 1::2] @ E[:, 0::2]
    return E[:, 0]


def T_of(gate, T_frac):
    return T_NATIVE[gate] * np.asarray(T_frac)


__all__ = ["EffSim", "Basis", "cap_map", "cap_map_np", "inv_cap_np", "T_of", "math"]
